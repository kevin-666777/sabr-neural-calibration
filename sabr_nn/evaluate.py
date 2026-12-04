"""
evaluate.py
===========
Evaluation metrics for calibration results (pure NumPy, independent of the training framework).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import PARAM_NAMES
from .sabr import hagan_vol_np, density_np


def smile_from_params(params, K, F, T, beta):
    return hagan_vol_np(K, np.asarray(F)[:, None], np.asarray(T)[:, None], params[:, 0:1], beta,
                        params[:, 1:2], params[:, 2:3])


def iv_rmse_per_sample_bp(params, K, F, T, iv_ref, beta):
    """Per-smile IV RMSE (vol bp)."""
    iv = smile_from_params(params, K, F, T, beta)
    return 1e4 * np.sqrt(np.mean((iv - iv_ref) ** 2, axis=1))


def arb_violation_rate(params, F, T, beta, m_lo=0.2, m_hi=3.0, n=301):
    """Fraction of samples whose risk-neutral density goes negative over a wide strike range."""
    _, d = density_np(F, T, params[:, 0], beta, params[:, 1], params[:, 2], m_lo, m_hi, n)
    return float((np.nan_to_num(d * np.asarray(F)[:, None], nan=-1.0).min(1) < 0).mean())


def param_metrics(true, pred):
    """Per-parameter RMSE / MAE, plus alpha relative error (alpha scales with F, so relative error is more intuitive)."""
    err = pred - true
    rows = {}
    for j, name in enumerate(PARAM_NAMES):
        rows[name] = {"RMSE": np.sqrt(np.mean(err[:, j] ** 2)), "MAE": np.mean(np.abs(err[:, j]))}
    rows["alpha"]["MAPE_%"] = 100 * np.mean(np.abs(err[:, 0]) / true[:, 0])
    return pd.DataFrame(rows).T


def summary_row(name, true, pred, split, beta, extra=None):
    """One summary row: parameter errors + fit error vs clean and noisy IVs + arbitrage violation rate."""
    err = pred - true
    row = {"method": name}
    for j, p in enumerate(PARAM_NAMES):
        row[f"RMSE_{p}"] = np.sqrt(np.mean(err[:, j] ** 2))
    row["alpha_MAPE_%"] = 100 * np.mean(np.abs(err[:, 0]) / true[:, 0])
    row["IV_RMSE_vs_clean_bp"] = np.sqrt(np.mean(
        iv_rmse_per_sample_bp(pred, split["K"], split["F"], split["T"], split["iv_clean"], beta) ** 2))
    row["IV_RMSE_vs_noisy_bp"] = np.sqrt(np.mean(
        iv_rmse_per_sample_bp(pred, split["K"], split["F"], split["T"], split["iv_noisy"], beta) ** 2))
    row["arb_violation_%"] = 100 * arb_violation_rate(pred, split["F"], split["T"], beta)
    if extra:
        row.update(extra)
    return row
