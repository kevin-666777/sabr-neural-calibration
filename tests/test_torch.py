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
