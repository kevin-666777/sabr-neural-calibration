"""
plots.py
========
All figures required by the project (matplotlib). Colors are assigned per method and stay fixed across figures.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .data import PARAM_NAMES
from .sabr import hagan_vol_np

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TRUE_COLOR = "#3a3a3a"
GREEK = {"alpha": "α", "rho": "ρ", "nu": "ν"}

_color_map: dict[str, str] = {}


def color_of(name):
    """The same method name gets the same color in every figure (assigned in order of first appearance)."""
    if name not in _color_map:
        _color_map[name] = PALETTE[len(_color_map) % len(PALETTE)]
    return _color_map[name]


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#3a3a3a",
        "xtick.color": "#6b6b6b", "ytick.color": "#6b6b6b", "lines.linewidth": 2,
        "legend.frameon": False, "font.size": 10,
    })


# ---------------------------------------------------------------------------
# 1. Understanding the model
# ---------------------------------------------------------------------------
def plot_parameter_effects(F=0.04, T=1.0, beta=0.5, base=(0.06, -0.3, 0.5)):
    """Vary alpha / rho / nu one at a time to see how the smile level, slope and curvature change."""
    m = np.linspace(0.6, 1.4, 81)
    K = F * m
    a0, r0, n0 = base
    sweeps = {"alpha": [0.04, 0.06, 0.08], "rho": [-0.6, 0.0, 0.6], "nu": [0.2, 0.5, 0.9]}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=False)
    for ax, (name, vals) in zip(axes, sweeps.items()):
        for i, v in enumerate(vals):
            a, r, n = a0, r0, n0
            if name == "alpha":
                a = v
            elif name == "rho":
                r = v
            else:
                n = v
            ax.plot(m, 100 * hagan_vol_np(K, F, T, a, beta, r, n), color=PALETTE[i],
                    label=f"{GREEK[name]} = {v}")
        ax.set_title(f"Varying {GREEK[name]} (others fixed)")
        ax.set_xlabel("K / F")
        ax.legend()
    axes[0].set_ylabel("Implied vol (%)")
    fig.tight_layout()
    return fig


def plot_mc_check(moneyness, iv_mc, iv_hagan, title=""):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(moneyness, 100 * iv_hagan, color=PALETTE[0], label="Hagan formula")
    ax.plot(moneyness, 100 * iv_mc, "o", ms=8, color=PALETTE[1], markeredgecolor="white",
            label="Monte Carlo")
    ax.set_xlabel("K / F")
    ax.set_ylabel("Implied vol (%)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Data
# ---------------------------------------------------------------------------
def plot_dataset_overview(ds, moneyness, n_show=40, seed=0):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    for ax, name in zip(axes[:3], PARAM_NAMES):
        ax.hist(ds[name], bins=60, color=PALETTE[0], edgecolor="white", linewidth=0.5)
        ax.set_title(f"Distribution of {GREEK[name]}")
        ax.grid(axis="x", visible=False)
    ax = axes[3]
    for i in rng.choice(len(ds["T"]), n_show, replace=False):
        ax.plot(moneyness, 100 * ds["iv_clean"][i], color=PALETTE[0], lw=1, alpha=0.35)
    ax.set_title(f"{n_show} random clean smiles")
    ax.set_xlabel("K / F")
    ax.set_ylabel("IV (%)")
    fig.tight_layout()
    return fig


def plot_noise_example(moneyness, iv_clean, iv_noisy):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(moneyness, 100 * iv_clean, color=TRUE_COLOR, label="Clean IV (Hagan)")
    ax.plot(moneyness, 100 * iv_noisy, "o", ms=8, color=PALETTE[1], markeredgecolor="white",
            label="Noisy \"market quotes\"")
    ax.set_xlabel("K / F")
    ax.set_ylabel("IV (%)")
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
def plot_training_curves(hists: dict):
    """Left: each model's train/val loss (its own objective). Right: val IV RMSE on a common scale."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for name, h in hists.items():
        c = color_of(name)
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], color=c, lw=1.2, ls="--", alpha=0.8)
        axes[0].plot(ep, h["val_loss"], color=c, label=name)
        axes[0].axvline(h["best_epoch"], color=c, lw=0.8, ls=":")
        axes[1].plot(ep, h["val_iv_rmse_bp"], color=c, label=name)
    axes[0].set_yscale("log")
    axes[0].set_title("Loss (solid = val, dashed = train, dotted = best epoch)")
    axes[0].set_xlabel("epoch")
    axes[1].set_yscale("log")
    axes[1].set_title("Validation IV RMSE (bp, common scale)")
    axes[1].set_xlabel("epoch")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------
def plot_true_vs_pred(true, preds: dict, n_points=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(true), min(n_points, len(true)), replace=False)
    fig, axes = plt.subplots(len(preds), 3, figsize=(12, 3.5 * len(preds)), squeeze=False)
    for r, (name, pred) in enumerate(preds.items()):
        for j, p in enumerate(PARAM_NAMES):
            ax = axes[r, j]
            t, q = true[idx, j], pred[idx, j]
            ax.scatter(t, q, s=4, alpha=0.3, color=color_of(name), linewidths=0)
            lo, hi = min(t.min(), q.min()), max(t.max(), q.max())
            ax.plot([lo, hi], [lo, hi], color=TRUE_COLOR, lw=1)
            rmse = np.sqrt(np.mean((pred[:, j] - true[:, j]) ** 2))
            ax.set_title(f"{name}: {GREEK[p]}  (RMSE {rmse:.4f})", fontsize=10)
            ax.set_xlabel(f"True {GREEK[p]}")
            ax.set_ylabel(f"Predicted {GREEK[p]}")
    fig.tight_layout()
    return fig


def plot_error_histograms(true, preds: dict, bins=80):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for j, p in enumerate(PARAM_NAMES):
        ax = axes[j]
        errs = {n: pr[:, j] - true[:, j] for n, pr in preds.items()}
        lim = np.percentile(np.abs(np.concatenate(list(errs.values()))), 99.5)
        edges = np.linspace(-lim, lim, bins)
        for name, e in errs.items():
            ax.hist(e, bins=edges, histtype="step", lw=1.8, color=color_of(name), label=name)
        ax.axvline(0, color=TRUE_COLOR, lw=0.8)
        ax.set_title(f"{GREEK[p]} error (predicted − true)")
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_iv_fits(split, preds: dict, moneyness, beta, idx):
    """A few test samples: (noisy) market quotes, the true smile, and smiles from each method's predicted parameters."""
    n = len(idx)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False)
    m_fine = np.linspace(moneyness.min(), moneyness.max(), 100)
    for k, i in enumerate(idx):
        ax = axes[k // cols, k % cols]
        F, T = split["F"][i], split["T"][i]
        a, r, v = split["params"][i]
        ax.plot(m_fine, 100 * hagan_vol_np(F * m_fine, F, T, a, beta, r, v), color=TRUE_COLOR,
                lw=2.5, label="True parameters")
        for name, pred in preds.items():
            pa, pr, pv = pred[i]
            ax.plot(m_fine, 100 * hagan_vol_np(F * m_fine, F, T, pa, beta, pr, pv), color=color_of(name),
                    lw=1.5, ls="--", label=name)
        ax.plot(moneyness, 100 * split["iv_noisy"][i], "o", ms=6, color="#9c9c9c",
                markeredgecolor="white", label="Market quotes (noisy)")
        ax.set_title(f"T={T:.2f}, ρ={r:.2f}, ν={v:.2f}", fontsize=10)
        ax.set_xlabel("K / F")
        ax.set_ylabel("IV (%)")
    for k in range(n, rows * cols):
        axes[k // cols, k % cols].axis("off")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_rho_nu_tradeoff(true, preds: dict, n_points=4000, seed=0):
    """rho error vs nu error: a clear relationship means the two partly substitute for each other within a finite
    strike window (identifiability). The relationship can be symmetric (large |rho error| with large |nu error| of
    either sign), which the signed correlation misses, so the correlation of absolute errors is reported as well."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(true), min(n_points, len(true)), replace=False)
    fig, axes = plt.subplots(1, len(preds), figsize=(4.6 * len(preds), 3.8), squeeze=False)
    for ax, (name, pred) in zip(axes[0], preds.items()):
        er, ev = pred[idx, 1] - true[idx, 1], pred[idx, 2] - true[idx, 2]
        ax.scatter(er, ev, s=4, alpha=0.3, color=color_of(name), linewidths=0)
        e_rho, e_nu = pred[:, 1] - true[:, 1], pred[:, 2] - true[:, 2]
        c = np.corrcoef(e_rho, e_nu)[0, 1]
        c_abs = np.corrcoef(np.abs(e_rho), np.abs(e_nu))[0, 1]
        ax.set_title(f"{name}\ncorr(errors) = {c:.2f}, corr(|errors|) = {c_abs:.2f}", fontsize=10)
        ax.set_xlabel("ρ error")
        ax.set_ylabel("ν error")
    fig.tight_layout()
    return fig


def plot_error_vs_feature(true, pred, feature, feature_name, name, bins=12):
    """Bin by a feature (e.g. T) and show how each parameter's RMSE changes."""
    edges = np.quantile(feature, np.linspace(0, 1, bins + 1))
    centers = 0.5 * (edges[1:] + edges[:-1])
    which = np.clip(np.digitize(feature, edges[1:-1]), 0, bins - 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for j, p in enumerate(PARAM_NAMES):
        rmse = [np.sqrt(np.mean((pred[which == b, j] - true[which == b, j]) ** 2)) for b in range(bins)]
        axes[j].plot(centers, rmse, "o-", color=color_of(name), ms=6)
        axes[j].set_title(f"{GREEK[p]} RMSE vs {feature_name}")
        axes[j].set_xlabel(feature_name)
    fig.tight_layout()
    return fig


def plot_sensitivity(df, metric="best_val_iv_rmse_bp", ylabel="best val IV RMSE (bp)"):
    names = list(dict.fromkeys(df["hyperparameter"]))
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axes[0], names):
        sub = df[df["hyperparameter"] == name]
        ax.bar(range(len(sub)), sub[metric], color=PALETTE[0], width=0.6)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub["value"], rotation=30, ha="right", fontsize=8)
        ax.set_title(name)
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel(ylabel)
    fig.tight_layout()
    return fig


def plot_noise_robustness(noise_levels, curves: dict, ylabel):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name, ys in curves.items():
        ax.plot(noise_levels, ys, "o-", ms=7, color=color_of(name), label=name)
    ax.set_xlabel("IV noise std at ATM (bp)")
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    return fig
