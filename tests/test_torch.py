"""PyTorch-dependent tests (skipped automatically if PyTorch is not installed)."""
import numpy as np
import pytest

from sabr_nn.sabr import hagan_vol_np

F, T, BETA, RHO, NU = 0.04, 1.0, 0.5, -0.3, 0.5
torch = pytest.importorskip("torch")


def test_torch_matches_numpy():
    from sabr_nn.sabr import hagan_vol_torch

    K = F * np.linspace(0.5, 1.6, 23)[None, :]
    v_np = hagan_vol_np(K, F, T, 0.06, BETA, RHO, NU)
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    v_t = hagan_vol_torch(t(K), t([[F]]), t([[T]]), t([[0.06]]), BETA, t([[RHO]]), t([[NU]])).numpy()
    assert np.allclose(v_np, v_t, rtol=1e-12, atol=1e-14)


def test_torch_gradients_including_atm():
    from sabr_nn.sabr import hagan_vol_torch

    K = torch.tensor([[0.028, 0.036, 0.04, 0.044, 0.052]], dtype=torch.float64)
    Fc = torch.tensor([[F]], dtype=torch.float64)
    Tc = torch.tensor([[1.5]], dtype=torch.float64)
    p = [torch.tensor([[v]], dtype=torch.float64, requires_grad=True) for v in (0.06, -0.4, 0.5)]
    assert torch.autograd.gradcheck(lambda a, r, n: hagan_vol_torch(K, Fc, Tc, a, BETA, r, n), p)


def test_model_forward_shapes():
    from sabr_nn.model import SABRCalibrationNN, SABRCalibrationCNN

    x = torch.randn(8, 17)
    assert SABRCalibrationNN(17).eval()(x).shape == (8, 3)
    assert SABRCalibrationCNN(15, 2).eval()(x).shape == (8, 3)


def test_arbitrage_penalties_and_pair_training():
    from sabr_nn.data import DataConfig, generate_dataset, prepare_splits, generate_pair_dataset, prepare_pair_splits
    from sabr_nn.model import SABRCalibrationNN
    from sabr_nn.train import TrainConfig, SABRLoss, train_pair_model

    cfg = DataConfig()
    ds, _ = generate_dataset(3000, cfg, seed=0)
    _, x_scaler, y_tf = prepare_splits(ds, seed=0)
    ps = prepare_pair_splits(generate_pair_dataset(3000, cfg, seed=1), x_scaler, y_tf, seed=0)
    tr = {k: torch.as_tensor(v[:256]) for k, v in ps["train"].items() if k != "params"}
    loss_fn = SABRLoss(TrainConfig(loss="iv", arb_weight=1.0), y_tf, cfg.beta)

    # true parameters at both maturities: no calendar arbitrage, zero penalty
    y = tr["y"]
    assert loss_fn.calendar_penalty(y, y, tr["K"], tr["T1"], tr["T2"], tr["F"]).item() == 0.0
    # swapping the maturities must give a positive penalty with a usable gradient
    out = y.clone().requires_grad_(True)
    pen = loss_fn.calendar_penalty(out, out, tr["K"], tr["T2"], tr["T1"], tr["F"])
    pen.backward()
    assert pen.item() > 0 and torch.isfinite(out.grad).all() and out.grad.abs().sum() > 0
    # single-maturity loss with the static penalty is finite and has both parts
    total, parts = loss_fn(y, (tr["x1"], y, tr["iv1_clean"], tr["K"], tr["T1"], tr["F"]))
    assert torch.isfinite(total) and parts["arb"].item() >= 0

    model, hist = train_pair_model(SABRCalibrationNN(17), ps, y_tf, cfg.beta,
                                   TrainConfig(loss="param", max_epochs=2, verbose=0), cal_weight=1000.0)
    assert len(hist["val_loss"]) == 2 and np.isfinite(hist["val_loss"]).all()
    assert 0.0 <= hist["val_calendar_%"][-1] <= 100.0
