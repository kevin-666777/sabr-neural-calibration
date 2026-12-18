"""
train.py
========
Training, prediction, timing and hyperparameter sensitivity analysis.

Loss functions (TrainConfig.loss):
    'param'  : parameter MSE in y space
    'iv'     : plug predicted parameters into the differentiable Hagan formula; MSE vs true (clean) IVs
If arb_weight > 0, a physics-informed static-arbitrage penalty for a single maturity is added. Call prices are
rebuilt from the predicted smile on a wide strike grid, and two conditions are penalized: negative risk-neutral
density (butterfly arbitrage) and a call price that is not decreasing in strike (call-spread arbitrage).
Calendar arbitrage involves two maturities and is handled by ``train_pair_model``.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, fields, replace

import numpy as np
import torch
import torch.nn as nn

from .sabr import hagan_vol_torch, black_call_torch


@dataclass
class TrainConfig:
    loss: str = "param"          # 'param' | 'iv'
    arb_weight: float = 0.0      # weight of the single-maturity static-arbitrage penalty (butterfly + call spread)
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 512
    max_epochs: int = 200
    patience: int = 15           # early stopping
    lr_patience: int = 5         # ReduceLROnPlateau
    lr_factor: float = 0.5
    min_lr: float = 1e-6
    seed: int = 0
    device: str | None = None
    verbose: int = 10            # print every N epochs (0 = silent)


TRAIN_KEYS = {f.name for f in fields(TrainConfig)}


def get_device(pref=None):
    """Training device: CUDA if available, otherwise CPU.

    The network is tiny (~30k parameters); on Apple Silicon the MPS dispatch overhead usually outweighs
    the gain, so CPU training is typically faster and more stable. MPS is only used as the "GPU" row in the speed comparison (see accelerator_device).
    """
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def accelerator_device():
    """Return an available GPU device (cuda / mps), or None."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return None


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class FastLoader:
    """Batch iterator that slices whole tensors directly.

    torch's DataLoader + TensorDataset fetches samples one by one and then stacks them, which is slow when
    everything is already in memory. Here we do one random permutation per epoch and slice batches, ~10x faster.
    During training the incomplete last batch is dropped (BatchNorm fails on a batch of size 1).
    """

    def __init__(self, tensors, batch_size, shuffle, drop_last):
        self.tensors = tensors
        self.n = len(tensors[0])
        self.bs = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self):
        return self.n // self.bs if self.drop_last else -(-self.n // self.bs)

    def __iter__(self):
        idx = torch.randperm(self.n) if self.shuffle else None
        for b in range(len(self)):
            sl = slice(b * self.bs, min((b + 1) * self.bs, self.n))
            if idx is None:
                yield [t[sl] for t in self.tensors]
            else:
                yield [t[idx[sl]] for t in self.tensors]


def make_loader(split, batch_size, shuffle):
    tensors = [torch.as_tensor(split[k]) for k in ("x", "y", "iv_clean", "K", "T", "F")]
    return FastLoader(tensors, batch_size, shuffle=shuffle, drop_last=shuffle)


def subset(split, n, seed=0):
    """Random subset of a split (for quick hyperparameter experiments)."""
    if n is None or n >= len(split["x"]):
        return split
    idx = np.random.default_rng(seed).choice(len(split["x"]), n, replace=False)
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(split["x"]) else v)
            for k, v in split.items()}


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
class SABRLoss:
    def __init__(self, cfg: TrainConfig, y_tf, beta, arb_moneyness=None):
        self.cfg = cfg
        self.y_tf = y_tf
        self.beta = beta
        # Penalty range is much wider than the training grid (0.7-1.3): Hagan most often breaks down at low strikes
        m = np.linspace(0.2, 3.0, 120) if arb_moneyness is None else arb_moneyness
        self.arb_m = torch.as_tensor(m, dtype=torch.float32)

    def __call__(self, out, batch):
        x, y, iv, K, T, F = batch
        cfg = self.cfg
        parts = {"param": nn.functional.mse_loss(out, y)}
        need_params = cfg.loss == "iv" or cfg.arb_weight > 0
        if need_params:
            alpha, rho, nu = self.y_tf.from_y_torch(out)
            Fc, Tc = F[:, None], T[:, None]
            iv_pred = hagan_vol_torch(K, Fc, Tc, alpha, self.beta, rho, nu)
            parts["iv"] = torch.mean(((iv_pred - iv) * 100.0) ** 2)  # units: (vol %)^2
            if cfg.arb_weight > 0:
                parts["arb"] = self._arb_penalty(Fc, Tc, alpha, rho, nu)

        if cfg.loss == "param":
            total = parts["param"]
        elif cfg.loss == "iv":
            total = parts["iv"]
        else:
            raise ValueError(cfg.loss)
        if cfg.arb_weight > 0:
            total = total + cfg.arb_weight * parts["arb"]
        return total, parts

    def _arb_penalty(self, F, T, alpha, rho, nu):
        m = self.arb_m.to(F.device)
        Kf = F * m[None, :]
        ivf = hagan_vol_torch(Kf, F, T, alpha, self.beta, rho, nu)
        C = black_call_torch(Kf, F, T, ivf)
        dK = Kf[:, 1:2] - Kf[:, 0:1]
        dens = (C[:, 2:] - 2.0 * C[:, 1:-1] + C[:, :-2]) / dK**2 * F  # normalized by F -> dimensionless
        butterfly = torch.relu(-dens).mean()                            # density must be >= 0
        slope = (C[:, 1:] - C[:, :-1]) / dK                             # dC/dK must lie in [-1, 0]
        call_spread = (torch.relu(slope) + torch.relu(-1.0 - slope)).mean()
        return butterfly + call_spread

    def calendar_penalty(self, out1, out2, K, T1, T2, F):
        """Relative decrease of total implied variance from T1 to T2 > T1 (zero when there is no calendar arbitrage)."""
        Fc = F[:, None]
        a1, r1, n1 = self.y_tf.from_y_torch(out1)
        a2, r2, n2 = self.y_tf.from_y_torch(out2)
        w1 = hagan_vol_torch(K, Fc, T1[:, None], a1, self.beta, r1, n1) ** 2 * T1[:, None]
        w2 = hagan_vol_torch(K, Fc, T2[:, None], a2, self.beta, r2, n2) ** 2 * T2[:, None]
        return (torch.relu(w1 - w2) / (w1.detach() + 1e-12)).mean()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_loader(model, loader, loss_fn, device):
    model.eval()
    tot, n = 0.0, 0
    sq_param, sq_iv, n_iv = 0.0, 0.0, 0
    for batch in loader:
        batch = [b.to(device) for b in batch]
        out = model(batch[0])
        loss, _ = loss_fn(out, batch)
        bs = len(out)
        tot += loss.item() * bs
        sq_param += ((out - batch[1]) ** 2).mean().item() * bs
        # Always record IV RMSE regardless of the loss, so models can be compared on the same footing
        alpha, rho, nu = loss_fn.y_tf.from_y_torch(out)
        iv_pred = hagan_vol_torch(batch[3], batch[5][:, None], batch[4][:, None], alpha,
                                  loss_fn.beta, rho, nu)
        sq_iv += ((iv_pred - batch[2]) ** 2).sum().item()
        n_iv += iv_pred.numel()
        n += bs
    return tot / n, sq_param / n, 1e4 * np.sqrt(sq_iv / n_iv)


def train_model(model, splits, y_tf, beta, cfg: TrainConfig | None = None, **overrides):
    """Train and return (best model, history). history is a dict of per-epoch metric lists."""
    cfg = replace(cfg or TrainConfig(), **overrides)
    torch.manual_seed(cfg.seed)
    device = get_device(cfg.device)
    model = model.to(device)

    train_loader = make_loader(splits["train"], cfg.batch_size, shuffle=True)
    val_loader = make_loader(splits["val"], 4096, shuffle=False)
    loss_fn = SABRLoss(cfg, y_tf, beta)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.min_lr)

    hist = {k: [] for k in ("train_loss", "val_loss", "val_param_mse", "val_iv_rmse_bp", "lr", "epoch_time")}
    best, best_state, bad = np.inf, None, 0
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        run, n = 0.0, 0
        for batch in train_loader:
            batch = [b.to(device) for b in batch]
            opt.zero_grad(set_to_none=True)
            loss, _ = loss_fn(model(batch[0]), batch)
            if not torch.isfinite(loss):
                continue  # rare numerical issue in the IV loss: skip this batch
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += loss.item() * len(batch[0])
            n += len(batch[0])
        val_loss, val_pm, val_iv = evaluate_loader(model, val_loader, loss_fn, device)
        sched.step(val_loss)

        hist["train_loss"].append(run / max(n, 1))
        hist["val_loss"].append(val_loss)
        hist["val_param_mse"].append(val_pm)
        hist["val_iv_rmse_bp"].append(val_iv)
        hist["lr"].append(opt.param_groups[0]["lr"])
        hist["epoch_time"].append(time.perf_counter() - t0)

        if val_loss < best - 1e-7:
            best, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if cfg.verbose and (epoch % cfg.verbose == 0 or epoch == 1):
            print(f"epoch {epoch:4d} | train {hist['train_loss'][-1]:.5f} | val {val_loss:.5f} "
                  f"| val IV RMSE {val_iv:6.2f} bp | lr {hist['lr'][-1]:.1e} "
                  f"| {hist['epoch_time'][-1]:.1f}s")
        if bad >= cfg.patience:
            if cfg.verbose:
                print(f"Early stopping at epoch {epoch} (best val {best:.5f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.nanargmin(hist["val_loss"]) + 1)
    hist["device"] = str(device)
    return model, hist


# ---------------------------------------------------------------------------
# Training on maturity pairs with a calendar-arbitrage penalty
# ---------------------------------------------------------------------------
_PAIR_KEYS = ("x1", "x2", "y", "iv1_clean", "iv2_clean", "K", "T1", "T2", "F")


def _pair_loss(model, batch, loss_fn, cal_weight):
    x1, x2, y, iv1, iv2, K, T1, T2, F = batch
    out1, out2 = model(x1), model(x2)
    l1, _ = loss_fn(out1, (x1, y, iv1, K, T1, F))
    l2, _ = loss_fn(out2, (x2, y, iv2, K, T2, F))
    cal = loss_fn.calendar_penalty(out1, out2, K, T1, T2, F)
    return 0.5 * (l1 + l2) + cal_weight * cal, cal, out1, out2


def train_pair_model(model, pair_splits, y_tf, beta, cfg: TrainConfig | None = None, cal_weight=10.0, **overrides):
    """Train on pairs of smiles (same parameters, maturities T1 < T2) with a calendar-arbitrage penalty.

    loss = 0.5 * (L(smile 1) + L(smile 2)) + cal_weight * calendar_penalty
    where L is the usual single-smile loss selected by cfg.loss (plus the static penalty if cfg.arb_weight > 0).
    Returns (best model, history) with the same history keys as ``train_model`` plus ``val_calendar_%``.
    """
    cfg = replace(cfg or TrainConfig(), **overrides)
    torch.manual_seed(cfg.seed)
    device = get_device(cfg.device)
    model = model.to(device)
    loss_fn = SABRLoss(cfg, y_tf, beta)

    def loader(split, bs, shuffle):
        return FastLoader([torch.as_tensor(split[k]) for k in _PAIR_KEYS], bs, shuffle=shuffle, drop_last=shuffle)

    train_loader = loader(pair_splits["train"], cfg.batch_size, True)
    val_loader = loader(pair_splits["val"], 4096, False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=cfg.lr_factor, patience=cfg.lr_patience, min_lr=cfg.min_lr)

    hist = {k: [] for k in ("train_loss", "val_loss", "val_param_mse", "val_iv_rmse_bp", "val_calendar_%",
                            "lr", "epoch_time")}
    best, best_state, bad = np.inf, None, 0
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.perf_counter()
        model.train()
        run, n = 0.0, 0
        for batch in train_loader:
            batch = [b.to(device) for b in batch]
            opt.zero_grad(set_to_none=True)
            loss, _, _, _ = _pair_loss(model, batch, loss_fn, cal_weight)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run += loss.item() * len(batch[0])
            n += len(batch[0])

        model.eval()
        tot, m, sq_param, sq_iv, n_iv, n_viol = 0.0, 0, 0.0, 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = [b.to(device) for b in batch]
                x1, x2, y, iv1, iv2, K, T1, T2, F = batch
                loss, _, out1, out2 = _pair_loss(model, batch, loss_fn, cal_weight)
                bs = len(x1)
                tot += loss.item() * bs
                sq_param += 0.5 * (((out1 - y) ** 2).mean().item() + ((out2 - y) ** 2).mean().item()) * bs
                a1, r1, n1 = y_tf.from_y_torch(out1)
                a2, r2, n2 = y_tf.from_y_torch(out2)
                v1 = hagan_vol_torch(K, F[:, None], T1[:, None], a1, beta, r1, n1)
                v2 = hagan_vol_torch(K, F[:, None], T2[:, None], a2, beta, r2, n2)
                sq_iv += ((v1 - iv1) ** 2).sum().item() + ((v2 - iv2) ** 2).sum().item()
                n_iv += v1.numel() + v2.numel()
                n_viol += int(((v2 ** 2 * T2[:, None]) < (v1 ** 2 * T1[:, None])).any(dim=1).sum().item())
                m += bs
        val_loss = tot / m
        sched.step(val_loss)

        hist["train_loss"].append(run / max(n, 1))
        hist["val_loss"].append(val_loss)
        hist["val_param_mse"].append(sq_param / m)
        hist["val_iv_rmse_bp"].append(1e4 * np.sqrt(sq_iv / n_iv))
        hist["val_calendar_%"].append(100.0 * n_viol / m)
        hist["lr"].append(opt.param_groups[0]["lr"])
        hist["epoch_time"].append(time.perf_counter() - t0)

        if val_loss < best - 1e-7:
            best, bad = val_loss, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if cfg.verbose and (epoch % cfg.verbose == 0 or epoch == 1):
            print(f"epoch {epoch:4d} | train {hist['train_loss'][-1]:.5f} | val {val_loss:.5f} "
                  f"| val IV RMSE {hist['val_iv_rmse_bp'][-1]:6.2f} bp | val calendar violations "
                  f"{hist['val_calendar_%'][-1]:5.2f}% | {hist['epoch_time'][-1]:.1f}s")
        if bad >= cfg.patience:
            if cfg.verbose:
                print(f"Early stopping at epoch {epoch} (best val {best:.5f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_epoch"] = int(np.nanargmin(hist["val_loss"]) + 1)
    hist["device"] = str(device)
    return model, hist


# ---------------------------------------------------------------------------
# Prediction and timing
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_params(model, x, y_tf, device=None, batch_size=8192):
    device = device or next(model.parameters()).device
    model.eval()
    outs = []
    for i in range(0, len(x), batch_size):
        xb = torch.as_tensor(x[i:i + batch_size], dtype=torch.float32, device=device)
        outs.append(model(xb).cpu().numpy())
    return y_tf.from_y(np.concatenate(outs))


@torch.no_grad()
def time_inference(model, x, device, n_single=500, n_repeat=20):
    """Return dict(batch_ms_per_smile, single_ms_per_smile).

    * batch : one forward pass over the whole test set, averaged per smile -- calibrating a whole book
    * single: latency of calibrating one smile at a time -- directly comparable to per-smile LM
    """
    device = torch.device(device)
    m = copy.deepcopy(model).to(device).eval()
    xb = torch.as_tensor(x, dtype=torch.float32, device=device)
    for _ in range(3):  # warm-up
        m(xb[:1024])
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_repeat):
        m(xb)
    _sync(device)
    batch_ms = 1e3 * (time.perf_counter() - t0) / (n_repeat * len(xb))

    xs = xb[:n_single]
    _sync(device)
    t0 = time.perf_counter()
    for i in range(len(xs)):
        m(xs[i:i + 1])
    _sync(device)
    single_ms = 1e3 * (time.perf_counter() - t0) / len(xs)
    return dict(batch_ms_per_smile=batch_ms, single_ms_per_smile=single_ms)


# ---------------------------------------------------------------------------
# Hyperparameter sensitivity
# ---------------------------------------------------------------------------
def sensitivity_analysis(model_cls, base_model_kwargs, splits, y_tf, beta, variations,
                         base_train_cfg: TrainConfig, n_train=None, eval_fn=None):
    """One-at-a-time sensitivity analysis: vary one hyperparameter at a time, keep the rest at the baseline.

    variations: {"hidden_dims": [...], "dropout": [...], "lr": [...], ...}
    Keys that belong to TrainConfig go to the training config; all others go to the model constructor.
    Returns list[dict]; each dict has the hyperparameter name, value, best val metrics, training time, etc.
    """
    tr = dict(splits, train=subset(splits["train"], n_train))
    results = []
    for name, values in variations.items():
        for v in values:
            mk = dict(base_model_kwargs)
            tk = {}
            (tk if name in TRAIN_KEYS else mk)[name] = v
            torch.manual_seed(base_train_cfg.seed)
            model = model_cls(**mk)
            t0 = time.perf_counter()
            model, hist = train_model(model, tr, y_tf, beta, base_train_cfg, verbose=0, **tk)
            row = dict(hyperparameter=name, value=str(v),
                       best_val_param_mse=float(np.min(hist["val_param_mse"])),
                       best_val_iv_rmse_bp=float(np.min(hist["val_iv_rmse_bp"])),
                       epochs=len(hist["val_loss"]), train_time_s=time.perf_counter() - t0)
            if eval_fn is not None:
                row.update(eval_fn(model))
            results.append(row)
            print(f"{name:>12} = {str(v):<16} val param MSE {row['best_val_param_mse']:.4f} | "
                  f"val IV RMSE {row['best_val_iv_rmse_bp']:.2f} bp | {row['epochs']} epochs")
    return results


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------
def save_checkpoint(path, model, model_kwargs, history):
    torch.save({"state_dict": model.state_dict(), "model_kwargs": model_kwargs,
                "history": history, "class": type(model).__name__}, path)


def load_checkpoint(path, model_cls, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = model_cls(**ck["model_kwargs"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck["history"]
