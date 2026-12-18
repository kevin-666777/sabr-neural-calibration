"""
evaluate.py
===========
Evaluation metrics for calibration results (pure NumPy, independent of the training framework).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PARAM_NAMES
from .sabr import hagan_vol_np, density_np, black_call_np


def smile_from_params(params, K, F, T, beta):
    return hagan_vol_np(K, np.asarray(F)[:, None], np.asarray(T)[:, None], params[:, 0:1], beta,
                        params[:, 1:2], params[:, 2:3])


def iv_rmse_per_sample_bp(params, K, F, T, iv_ref, beta):
    """Per-smile IV RMSE (vol bp)."""
    iv = smile_from_params(params, K, F, T, beta)
    return 1e4 * np.sqrt(np.mean((iv - iv_ref) ** 2, axis=1))


def butterfly_violation_rate(params, F, T, beta, m_lo=0.2, m_hi=3.0, n=301):
    """Fraction of samples whose risk-neutral density goes negative over a wide strike range (butterfly arbitrage)."""
    _, d = density_np(F, T, params[:, 0], beta, params[:, 1], params[:, 2], m_lo, m_hi, n)
    return float((np.nan_to_num(d * np.asarray(F)[:, None], nan=-1.0).min(1) < 0).mean())


def static_arbitrage_rates(params, F, T, beta, m_lo=0.2, m_hi=3.0, n=301):
    """Static no-arbitrage checks for one maturity, in percent of parameter sets that violate each condition.

    With undiscounted call prices C(K) rebuilt from the calibrated smile:
      butterfly    : convexity in strike,        d2C/dK2 >= 0   (non-negative risk-neutral density)
      call_spread  : monotonicity in strike,     -1 <= dC/dK <= 0
      wing (Lee)   : total variance sigma^2 T must grow slower than 2 |ln(K/F)| at extreme strikes
    The price bounds (F-K)+ <= C <= F hold automatically for any finite positive implied vol, so they are
    reported only through `bad_iv` (non-finite or non-positive implied vol somewhere on the grid).
    Calendar arbitrage involves two maturities and is checked by `calendar_violation_rate`.
    """
    F = np.asarray(F, dtype=float)
    T = np.asarray(T, dtype=float)
    m = np.linspace(m_lo, m_hi, n)[None, :]
    K = F[:, None] * m
    with np.errstate(all="ignore"):
        iv = hagan_vol_np(K, F[:, None], T[:, None], params[:, 0:1], beta, params[:, 1:2], params[:, 2:3])
        C = black_call_np(K, F[:, None], T[:, None], iv)
        dK = K[:, 1:2] - K[:, 0:1]
        slope = (C[:, 1:] - C[:, :-1]) / dK
        dens = (C[:, 2:] - 2.0 * C[:, 1:-1] + C[:, :-2]) / dK**2 * F[:, None]
        m_far = np.array([0.02, 0.05, 20.0, 50.0])[None, :]
        w_far = hagan_vol_np(F[:, None] * m_far, F[:, None], T[:, None], params[:, 0:1], beta,
                             params[:, 1:2], params[:, 2:3]) ** 2 * T[:, None]
    bad_iv = ~np.isfinite(iv).all(1) | (np.nan_to_num(iv, nan=-1.0) <= 0).any(1)
    butterfly = np.nan_to_num(dens, nan=-1.0).min(1) < 0
    spread = (np.nan_to_num(slope, nan=1.0) > 1e-9).any(1) | (np.nan_to_num(slope, nan=-2.0) < -1.0 - 1e-9).any(1)
    wing = (np.nan_to_num(w_far / np.abs(np.log(m_far)), nan=9.0) >= 2.0).any(1)
    return {"butterfly_%": 100 * butterfly.mean(), "call_spread_%": 100 * spread.mean(),
            "bad_iv_%": 100 * bad_iv.mean(), "wing_%": 100 * wing.mean(),
            "any_static_%": 100 * (butterfly | spread | bad_iv | wing).mean()}


def calendar_violation_rate(params1, params2, T1, T2, F, beta, moneyness):
    """Percent of maturity pairs (T1 < T2, same underlying) with calendar arbitrage on the strike grid.

    For a fixed forward and no discounting, absence of calendar-spread arbitrage requires the total implied
    variance w(K, T) = sigma(K, T)^2 T to be non-decreasing in T at every strike.
    """
    F = np.asarray(F, dtype=float)
    K = F[:, None] * np.asarray(moneyness)[None, :]
    w1 = smile_from_params(params1, K, F, T1, beta) ** 2 * np.asarray(T1)[:, None]
    w2 = smile_from_params(params2, K, F, T2, beta) ** 2 * np.asarray(T2)[:, None]
    return float(100 * (np.nan_to_num(w2 - w1, nan=-1.0) < 0).any(1).mean())


def param_metrics(true, pred):
    """Per-parameter RMSE / MAE, plus alpha relative error (alpha scales with F, so relative error is more intuitive)."""
    err = pred - true
    rows = {}
    for j, name in enumerate(PARAM_NAMES):
        rows[name] = {"RMSE": np.sqrt(np.mean(err[:, j] ** 2)), "MAE": np.mean(np.abs(err[:, j]))}
    rows["alpha"]["MAPE_%"] = 100 * np.mean(np.abs(err[:, 0]) / true[:, 0])
    return pd.DataFrame(rows).T


def summary_row(name, true, pred, split, beta, extra=None):
    """One summary row: parameter errors + fit error vs clean and noisy IVs + butterfly-arbitrage violation rate."""
    err = pred - true
    row = {"method": name}
    for j, p in enumerate(PARAM_NAMES):
        row[f"RMSE_{p}"] = np.sqrt(np.mean(err[:, j] ** 2))
    row["alpha_MAPE_%"] = 100 * np.mean(np.abs(err[:, 0]) / true[:, 0])
    row["IV_RMSE_vs_clean_bp"] = np.sqrt(np.mean(
        iv_rmse_per_sample_bp(pred, split["K"], split["F"], split["T"], split["iv_clean"], beta) ** 2))
    row["IV_RMSE_vs_noisy_bp"] = np.sqrt(np.mean(
        iv_rmse_per_sample_bp(pred, split["K"], split["F"], split["T"], split["iv_noisy"], beta) ** 2))
    row["butterfly_violation_%"] = 100 * butterfly_violation_rate(pred, split["F"], split["T"], beta)
    if extra:
        row.update(extra)
    return row
