"""
data.py
=======
Synthetic SABR dataset: generation, filtering, feature/target transforms and splitting.

Pipeline:
    1. Randomly sample (sigma_ATM, rho, nu, T, F) and back out alpha from sigma_ATM
    2. Generate clean IVs with the Hagan formula on a fixed moneyness grid K/F
    3. Add noise (larger in the wings) to mimic market quote errors
    4. Filter: drop samples with unreasonable IVs or a negative risk-neutral density
    5. Split into train / val / test and standardize features and targets
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

from .sabr import hagan_vol_np, density_np, alpha_from_atm_vol

PARAM_NAMES = ["alpha", "rho", "nu"]


@dataclass
class DataConfig:
    beta: float = 0.5                      # fixed beta (0.5 is common in rates markets)
    moneyness: np.ndarray = field(default_factory=lambda: np.linspace(0.7, 1.3, 15))
    F_range: tuple = (0.02, 0.06)           # forward rate 2%-6%
    T_range: tuple = (0.25, 3.0)            # time to maturity (years)
    sigma_atm_range: tuple = (0.15, 0.50)   # lognormal ATM vol, used to control the scale of alpha
    rho_range: tuple = (-0.8, 0.8)
    nu_range: tuple = (0.1, 0.8)
    noise_bp: float = 25.0                  # IV noise std at ATM, in vol bp (0.25% vol)
    noise_wing_mult: float = 2.0            # wing noise multiplier: sd = base * (1 + mult*|ln K/F|)
    density_tol: float = 0.0                # minimum allowed risk-neutral density (normalized by F)

    def to_dict(self):
        d = asdict(self)
        d["moneyness"] = list(np.round(self.moneyness, 6))
        return d


# ---------------------------------------------------------------------------
# 1-3. Sampling + generation + noise
# ---------------------------------------------------------------------------
def sample_parameters(n, cfg: DataConfig, rng):
    """Sample SABR parameters and market state. alpha is backed out from the ATM vol so smile levels are realistic."""
    F = rng.uniform(*cfg.F_range, n)
    T = rng.uniform(*cfg.T_range, n)
    sigma_atm = rng.uniform(*cfg.sigma_atm_range, n)
    rho = rng.uniform(*cfg.rho_range, n)
    nu = rng.uniform(*cfg.nu_range, n)
    alpha = alpha_from_atm_vol(sigma_atm, F, T, cfg.beta, rho, nu)
    return dict(alpha=alpha, rho=rho, nu=nu, T=T, F=F, sigma_atm=sigma_atm)


def generate_smiles(p, cfg: DataConfig, rng):
    """Generate clean and noisy IVs on the moneyness grid."""
    F = p["F"][:, None]
    K = F * cfg.moneyness[None, :]
    iv_clean = hagan_vol_np(K, F, p["T"][:, None], p["alpha"][:, None], cfg.beta,
                            p["rho"][:, None], p["nu"][:, None])
    sd = cfg.noise_bp * 1e-4 * (1.0 + cfg.noise_wing_mult * np.abs(np.log(cfg.moneyness)))[None, :]
    iv_noisy = iv_clean + sd * rng.standard_normal(iv_clean.shape)
    return K, iv_clean, iv_noisy


def add_noise(iv_clean, cfg: DataConfig, noise_bp, rng):
    """Re-noise existing clean IVs at a given noise level (for the noise-robustness analysis)."""
    sd = noise_bp * 1e-4 * (1.0 + cfg.noise_wing_mult * np.abs(np.log(cfg.moneyness)))[None, :]
    return iv_clean + sd * rng.standard_normal(iv_clean.shape)


# ---------------------------------------------------------------------------
# 4. Filtering
# ---------------------------------------------------------------------------
def validity_mask(p, iv_clean, iv_noisy, cfg: DataConfig):
    """Return (mask, reasons). reasons counts how many samples were dropped for each reason (for the report)."""
    finite = np.isfinite(iv_clean).all(1) & np.isfinite(iv_noisy).all(1)
    in_range = (iv_noisy > 0.01).all(1) & (iv_clean < 2.0).all(1)
    _, dens = density_np(p["F"], p["T"], p["alpha"], cfg.beta, p["rho"], p["nu"],
                         m_lo=0.6, m_hi=1.45, n=121)
    dens_ok = np.nan_to_num(dens * p["F"][:, None], nan=-1.0).min(1) >= cfg.density_tol
    mask = finite & in_range & dens_ok
    reasons = {
        "non_finite": int((~finite).sum()),
        "iv_out_of_range": int((finite & ~in_range).sum()),
        "negative_density": int((finite & in_range & ~dens_ok).sum()),
        "kept": int(mask.sum()),
    }
    return mask, reasons


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def generate_dataset(n, cfg: DataConfig | None = None, seed=0, oversample=1.15):
    """Generate n valid samples (oversample first, filter, then truncate to n)."""
    cfg = cfg or DataConfig()
    rng = np.random.default_rng(seed)
    m = int(n * oversample)
    p = sample_parameters(m, cfg, rng)
    K, iv_clean, iv_noisy = generate_smiles(p, cfg, rng)
    mask, reasons = validity_mask(p, iv_clean, iv_noisy, cfg)
    idx = np.flatnonzero(mask)[:n]
    if len(idx) < n:
        raise RuntimeError(f"Not enough valid samples: {len(idx)} < {n}; increase oversample")
    out = {k: v[idx] for k, v in p.items()}
    out.update(K=K[idx], iv_clean=iv_clean[idx], iv_noisy=iv_noisy[idx])
    out["params"] = np.stack([out["alpha"], out["rho"], out["nu"]], axis=1)
    reasons["sampled"] = m
    return out, reasons


def split_indices(n, frac=(0.70, 0.15, 0.15), seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(frac[0] * n)
    n_va = int(frac[1] * n)
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


# ---------------------------------------------------------------------------
# 5. Features and targets
# ---------------------------------------------------------------------------
def build_features(iv, T, F):
    """Input features = [M IVs, T, log F]. The moneyness grid is fixed, so it is not an explicit input."""
    return np.column_stack([iv, T, np.log(F)]).astype(np.float64)


class Standardizer:
    """Simple z-score standardization (fit on the training set only)."""

    def fit(self, x):
        self.mean = x.mean(0)
        self.std = x.std(0) + 1e-12
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, z):
        return z * self.std + self.mean


class ParamTransform:
    """SABR parameters <-> network output space y.

    y = standardize([log alpha, atanh rho, log nu])

    This lets the last layer stay a plain, unconstrained Linear layer, while the inverse
    transform alpha = exp(.), rho = tanh(.), nu = exp(.) automatically gives alpha>0, |rho|<1, nu>0.
    alpha also spans about an order of magnitude, so taking the log balances its errors.
    """

    RHO_MAX = 0.999

    def fit(self, params):
        u = self._to_u(params)
        self.mean = u.mean(0)
        self.std = u.std(0)
        return self

    @staticmethod
    def _to_u(params):
        a, r, v = params[:, 0], params[:, 1], params[:, 2]
        return np.column_stack([np.log(a), np.arctanh(np.clip(r, -0.999999, 0.999999)), np.log(v)])

    def to_y(self, params):
        return (self._to_u(params) - self.mean) / self.std

    def from_y(self, y):
        u = np.clip(y, -8, 8) * self.std + self.mean
        return np.column_stack([np.exp(u[:, 0]),
                                np.clip(np.tanh(u[:, 1]), -self.RHO_MAX, self.RHO_MAX),
                                np.exp(u[:, 2])])

    def from_y_torch(self, y):
        import torch

        mean = torch.as_tensor(self.mean, dtype=y.dtype, device=y.device)
        std = torch.as_tensor(self.std, dtype=y.dtype, device=y.device)
        u = torch.clamp(y, -8.0, 8.0) * std + mean
        alpha = torch.exp(u[:, 0:1])
        rho = torch.clamp(torch.tanh(u[:, 1:2]), -self.RHO_MAX, self.RHO_MAX)
        nu = torch.exp(u[:, 2:3])
        return alpha, rho, nu


def prepare_splits(ds, seed=0):
    """Return a dict of split, standardized arrays together with (x_scaler, y_transform)."""
    tr, va, te = split_indices(len(ds["T"]), seed=seed)
    X = build_features(ds["iv_noisy"], ds["T"], ds["F"])
    x_scaler = Standardizer().fit(X[tr])
    y_tf = ParamTransform().fit(ds["params"][tr])

    def pack(idx):
        return dict(
            idx=idx,
            x=x_scaler.transform(X[idx]).astype(np.float32),
            y=y_tf.to_y(ds["params"][idx]).astype(np.float32),
            params=ds["params"][idx],
            iv_clean=ds["iv_clean"][idx].astype(np.float32),
            iv_noisy=ds["iv_noisy"][idx],
            K=ds["K"][idx].astype(np.float32),
            T=ds["T"][idx].astype(np.float32),
            F=ds["F"][idx].astype(np.float32),
        )

    return dict(train=pack(tr), val=pack(va), test=pack(te)), x_scaler, y_tf


# ---------------------------------------------------------------------------
# 6. Maturity pairs (for calendar-arbitrage checks and the calendar penalty)
# ---------------------------------------------------------------------------
def generate_pair_dataset(n, cfg: DataConfig | None = None, seed=0, gap_range=(1.0 / 24.0, 0.25)):
    """Generate n pairs of smiles of the SAME underlying and SAME SABR parameters at two maturities T1 < T2.

    T2 = T1 + gap with gap ~ U[gap_range]. Each smile gets its own independent quote noise, exactly as if the
    two expiries were quoted and calibrated separately. Returns a dict of arrays.
    """
    cfg = cfg or DataConfig()
    rng = np.random.default_rng(seed)
    p = sample_parameters(n, cfg, rng)
    gap = rng.uniform(gap_range[0], gap_range[1], n)
    T1 = rng.uniform(cfg.T_range[0], cfg.T_range[1] - gap_range[1], n)
    T2 = T1 + gap
    # alpha is backed out at T1 and then kept: the two maturities share one parameter set
    alpha = alpha_from_atm_vol(p["sigma_atm"], p["F"], T1, cfg.beta, p["rho"], p["nu"])
    F = p["F"]
    K = F[:, None] * cfg.moneyness[None, :]
    sd = cfg.noise_bp * 1e-4 * (1.0 + cfg.noise_wing_mult * np.abs(np.log(cfg.moneyness)))[None, :]
    out = dict(F=F, K=K, T1=T1, T2=T2, params=np.stack([alpha, p["rho"], p["nu"]], axis=1))
    for tag, T in (("1", T1), ("2", T2)):
        clean = hagan_vol_np(K, F[:, None], T[:, None], alpha[:, None], cfg.beta, p["rho"][:, None], p["nu"][:, None])
        out[f"iv{tag}_clean"] = clean
        out[f"iv{tag}_noisy"] = clean + sd * rng.standard_normal(clean.shape)
    ok = np.ones(n, bool)
    for k in ("iv1_clean", "iv2_clean", "iv1_noisy", "iv2_noisy"):
        ok &= np.isfinite(out[k]).all(1) & (out[k] > 0.01).all(1)
    return {k: v[ok] for k, v in out.items()}


def pack_pairs(pairs, x_scaler, y_tf, idx=None):
    """Network inputs and targets for a pair dataset, using the scalers fitted on the main training set."""
    idx = np.arange(len(pairs["F"])) if idx is None else idx
    d = dict(
        x1=x_scaler.transform(build_features(pairs["iv1_noisy"][idx], pairs["T1"][idx], pairs["F"][idx])).astype(np.float32),
        x2=x_scaler.transform(build_features(pairs["iv2_noisy"][idx], pairs["T2"][idx], pairs["F"][idx])).astype(np.float32),
        y=y_tf.to_y(pairs["params"][idx]).astype(np.float32),
        params=pairs["params"][idx],
    )
    for k in ("iv1_clean", "iv2_clean", "K", "T1", "T2", "F"):
        d[k] = pairs[k][idx].astype(np.float32)
    d["iv1_noisy"], d["iv2_noisy"] = pairs["iv1_noisy"][idx], pairs["iv2_noisy"][idx]
    return d


def prepare_pair_splits(pairs, x_scaler, y_tf, frac=(0.70, 0.15, 0.15), seed=0):
    """Split a pair dataset into train / val / test and build the network inputs."""
    tr, va, te = split_indices(len(pairs["F"]), frac, seed)
    return dict(train=pack_pairs(pairs, x_scaler, y_tf, tr), val=pack_pairs(pairs, x_scaler, y_tf, va),
                test=pack_pairs(pairs, x_scaler, y_tf, te))
