"""
calibrate_lm.py
===============
Traditional calibration benchmark: Levenberg-Marquardt nonlinear least squares, one smile at a time

    min_{alpha, rho, nu}  sum_i ( sigma_market(K_i) - sigma_SABR(K_i; alpha, rho, nu) )^2

For a fair comparison we also solve in the unconstrained space u = (log alpha, atanh rho, log nu),
so LM (which does not support constraints) still returns valid parameters.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares

from .sabr import hagan_vol_np


def _to_u(p):
    return np.array([np.log(p[0]), np.arctanh(np.clip(p[1], -0.999, 0.999)), np.log(p[2])])


def _from_u(u):
    u = np.clip(u, -30, 30)
    return np.array([np.exp(u[0]), np.tanh(u[1]), np.exp(u[2])])


def default_initial_guess(K, iv, F, beta):
    """Simple heuristic initial guess: alpha from the leading ATM-vol term, rho=0, nu=0.5."""
    atm = np.interp(F, K, iv)
    return np.array([atm * F ** (1 - beta), 0.0, 0.5])


def calibrate_one(K, iv, F, T, beta, x0=None, max_nfev=2000):
    """Calibrate one smile; returns (params, n_function_evals, success)."""
    x0 = default_initial_guess(K, iv, F, beta) if x0 is None else np.asarray(x0, float)

    def resid(u):
        a, r, v = _from_u(u)
        return hagan_vol_np(K, F, T, a, beta, r, v) - iv

    res = least_squares(resid, _to_u(x0), method="lm", max_nfev=max_nfev, xtol=1e-12, ftol=1e-12)
    return _from_u(res.x), res.nfev, res.success


def calibrate_batch(K, iv, F, T, beta, x0=None, verbose=False):
    """Calibrate a batch of smiles one by one (this is exactly why the traditional method is slow: no batching).

    Returns dict(params, time_per_smile_ms, nfev, success).
    """
    n = len(F)
    params = np.zeros((n, 3))
    nfev = np.zeros(n, int)
    ok = np.zeros(n, bool)
    t0 = time.perf_counter()
    for i in range(n):
        guess = None if x0 is None else x0[i]
        params[i], nfev[i], ok[i] = calibrate_one(K[i], iv[i], F[i], T[i], beta, guess)
        if verbose and (i + 1) % 200 == 0:
            print(f"  LM {i + 1}/{n}")
    elapsed = time.perf_counter() - t0
    return dict(params=params, time_per_smile_ms=1e3 * elapsed / n, nfev=nfev, success=ok)
