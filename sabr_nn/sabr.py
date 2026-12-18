"""
sabr.py
=======
Analytical part of the SABR model:

* Hagan et al. (2002) lognormal (Black) implied-volatility approximation
    - ``hagan_vol_np``    : NumPy version, vectorized; used for data generation and LM calibration
    - ``hagan_vol_torch`` : PyTorch version, fully differentiable; used for the IV-MSE loss
* Black formula and risk-neutral density check (Breeden-Litzenberger), used for
    - data filtering (dropping samples where the Hagan approximation breaks down / density < 0)
    - the physics-informed static-arbitrage penalties

All functions broadcast: parameters have shape (N, 1), strikes have shape (N, M) or (1, M).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

_Z_EPS = 1e-4  # for |z| below this, use a Taylor expansion of z / x(z) to avoid 0/0


# ---------------------------------------------------------------------------
# NumPy version
# ---------------------------------------------------------------------------
def _x_of_z_np(z, rho):
    """x(z) = ln( (sqrt(1-2 rho z+z^2) + z - rho) / (1-rho) ), numerically stable form (see torch version)."""
    w = z - rho
    s = np.sqrt(w**2 + 1.0 - rho**2)
    num = np.where(w >= 0, s + np.maximum(w, 0.0), (1.0 - rho**2) / (s - np.minimum(w, 0.0)))
    return np.log(num / (1.0 - rho))


def hagan_vol_np(K, F, T, alpha, beta, rho, nu):
    """Hagan (2002) lognormal implied-volatility approximation.

    sigma_B(K) = alpha / [ (FK)^{(1-b)/2} (1 + (1-b)^2/24 L^2 + (1-b)^4/1920 L^4) ]
                 * z / x(z)
                 * [ 1 + ( (1-b)^2/24 * alpha^2/(FK)^{1-b}
                         + rho*b*nu*alpha / (4 (FK)^{(1-b)/2})
                         + (2-3rho^2)/24 * nu^2 ) T ]
    where L = ln(F/K), z = nu/alpha (FK)^{(1-b)/2} L,
    x(z) = ln( (sqrt(1-2 rho z + z^2) + z - rho) / (1-rho) ).
    """
    K = np.asarray(K, dtype=float)
    F = np.asarray(F, dtype=float)
    T = np.asarray(T, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    rho = np.asarray(rho, dtype=float)
    nu = np.asarray(nu, dtype=float)

    omb = 1.0 - beta
    L = np.log(F / K)
    fk = (F * K) ** (omb / 2.0)  # (FK)^{(1-b)/2}

    denom = fk * (1.0 + omb**2 / 24.0 * L**2 + omb**4 / 1920.0 * L**4)
    z = nu / alpha * fk * L

    small = np.abs(z) < _Z_EPS
    z_safe = np.where(small, _Z_EPS, z)
    x = _x_of_z_np(z_safe, rho)
    zx = np.where(small, 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho**2) / 12.0 * z**2, z_safe / x)

    corr = 1.0 + (
        omb**2 / 24.0 * alpha**2 / fk**2
        + rho * beta * nu * alpha / (4.0 * fk)
        + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    ) * T
    return alpha / denom * zx * corr


def black_call_np(K, F, T, sigma):
    """Undiscounted Black call price C = F N(d1) - K N(d2)."""
    sqT = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sqT**2) / sqT
    d2 = d1 - sqT
    return F * ndtr(d1) - K * ndtr(d2)


def density_np(F, T, alpha, beta, rho, nu, m_lo=0.5, m_hi=1.6, n=161):
    """Breeden-Litzenberger: approximate the risk-neutral density by second differences of call prices from Hagan IVs.

    Returns (K, density), both of shape (N, n-2). A negative density means the Hagan approximation
    produces butterfly arbitrage for that parameter set.
    """
    F = np.asarray(F, dtype=float).reshape(-1, 1)
    m = np.linspace(m_lo, m_hi, n)[None, :]
    K = F * m
    iv = hagan_vol_np(K, F, np.asarray(T).reshape(-1, 1), np.asarray(alpha).reshape(-1, 1),
                      beta, np.asarray(rho).reshape(-1, 1), np.asarray(nu).reshape(-1, 1))
    with np.errstate(all="ignore"):
        C = black_call_np(K, F, np.asarray(T).reshape(-1, 1), iv)
    dK = K[:, 1:2] - K[:, 0:1]
    dens = (C[:, 2:] - 2.0 * C[:, 1:-1] + C[:, :-2]) / dK**2
    return K[:, 1:-1], dens


def alpha_from_atm_vol(sigma_atm, F, T, beta, rho, nu):
    """Approximately back out alpha from a target ATM vol (leading term + fixed-point correction).

    At the money, sigma_ATM ~ alpha / F^{1-b} * [1 + (...) T], so start from the leading term
    alpha0 = sigma_ATM * F^{1-b} and divide by the correction factor for a few iterations.
    """
    omb = 1.0 - beta
    a = sigma_atm * F**omb
    for _ in range(5):
        corr = 1.0 + (
            omb**2 / 24.0 * a**2 / F ** (2 * omb)
            + rho * beta * nu * a / (4.0 * F**omb)
            + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
        ) * T
        a = sigma_atm * F**omb / corr
    return a


def sabr_mc_smile(F0, T, alpha, beta, rho, nu, moneyness, n_paths=200_000, n_steps=400, seed=0):
    """Monte Carlo check of the Hagan formula: Euler steps for F (absorbed at 0), exact lognormal steps for vol,
    then invert MC call prices to Black IVs. Returns MC implied vols at the given moneyness points."""
    from scipy.optimize import brentq

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    F = np.full(n_paths, float(F0))
    s = np.full(n_paths, float(alpha))
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)
        F = np.maximum(F + s * np.maximum(F, 0.0) ** beta * np.sqrt(dt) * z1, 0.0)
        s = s * np.exp(-0.5 * nu**2 * dt + nu * np.sqrt(dt) * z2)
    ivs = []
    for m in np.atleast_1d(moneyness):
        K = m * F0
        C = np.maximum(F - K, 0.0).mean()
        ivs.append(brentq(lambda v: black_call_np(K, F0, T, v) - C, 1e-4, 5.0))
    return np.array(ivs)


# ---------------------------------------------------------------------------
# PyTorch version (differentiable)
# ---------------------------------------------------------------------------
def hagan_vol_torch(K, F, T, alpha, beta, rho, nu):
    """Same formula as ``hagan_vol_np``, implemented in torch so it can be backpropagated through.

    Note: torch.where differentiates BOTH branches, so near ATM z must be replaced by a safe value first,
    otherwise the 0/0 in z/x(z) produces NaN gradients.
    """
    import torch

    omb = 1.0 - beta
    L = torch.log(F / K)
    fk = (F * K) ** (omb / 2.0)

    denom = fk * (1.0 + omb**2 / 24.0 * L**2 + omb**4 / 1920.0 * L**4)
    z = nu / alpha * fk * L

    small = z.abs() < _Z_EPS
    z_safe = torch.where(small, torch.full_like(z, _Z_EPS), z)
    # Numerically stable form: w = z - rho, sqrt(1-2rho z+z^2) = sqrt(w^2 + 1 - rho^2) = s.
    # For w < 0, s + w suffers cancellation; use the identity s + w = (1 - rho^2) / (s - w) instead.
    # Both branches are clamped first so each side of torch.where stays finite (otherwise backprop gives NaN).
    w = z_safe - rho
    s = torch.sqrt(w**2 + 1.0 - rho**2)
    num = torch.where(w >= 0, s + torch.clamp(w, min=0.0), (1.0 - rho**2) / (s - torch.clamp(w, max=0.0)))
    x = torch.log(num / (1.0 - rho))
    zx = torch.where(small, 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho**2) / 12.0 * z**2, z_safe / x)

    corr = 1.0 + (
        omb**2 / 24.0 * alpha**2 / fk**2
        + rho * beta * nu * alpha / (4.0 * fk)
        + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    ) * T
    return alpha / denom * zx * corr


def _norm_cdf_torch(x):
    import torch

    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def black_call_torch(K, F, T, sigma):
    import torch

    sqT = sigma * torch.sqrt(T)
    d1 = (torch.log(F / K) + 0.5 * sqT**2) / sqT
    d2 = d1 - sqT
    return F * _norm_cdf_torch(d1) - K * _norm_cdf_torch(d2)
