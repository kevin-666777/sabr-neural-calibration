"""Builds main.ipynb from the cell list below. Run from the repository root: python tools/build_notebook.py"""
import json
import sys

cells = []


def md(s):
    cells.append(("markdown", s.strip("\n")))


def code(s):
    cells.append(("code", s.strip("\n")))


# =============================================================================
md(r"""
# Deep Learning Calibration of the SABR Model

**Goal**: train a feed-forward neural network that takes an implied-volatility smile as input and returns the SABR parameters $(\alpha, \rho, \nu)$ in **a single forward pass**, replacing the traditional per-smile nonlinear least-squares (Levenberg–Marquardt) calibration.

### Structure of this notebook

| Section | Content |
|---|---|
| 1 | The SABR model and the Hagan formula, validated with Monte Carlo |
| 2 | Synthetic data: parameter sampling, noise, filtering, feature/target transforms |
| 3 | Network architecture |
| 4 | Baseline training (parameter-MSE loss) |
| 5 | IV-MSE loss and hybrid loss (differentiable Hagan formula) |
| 6 | Test-set evaluation: scatter plots, error histograms, IV fits, identifiability |
| 7 | Speed and accuracy vs. Levenberg–Marquardt |
| 8 | Robustness to noise |
| 9 | Hyperparameter sensitivity analysis |
| 10 | Extensions: physics-informed no-arbitrage loss, CNN, multiple maturities |
| 11 | Conclusions and limitations |

### Code layout

All reusable functions live in the `sabr_nn` package; the notebook only calls them and presents the results:

```
sabr_nn/
├── sabr.py           # Hagan formula (NumPy + differentiable PyTorch), Black formula, risk-neutral density, MC check
├── data.py           # data generation, filtering, feature/target transforms, splitting
├── model.py          # SABRCalibrationNN (baseline MLP), SABRCalibrationCNN
├── train.py          # losses, training loop (early stopping), prediction, timing, hyperparameter sensitivity
├── calibrate_lm.py   # Levenberg–Marquardt benchmark
├── evaluate.py       # evaluation metrics
└── plots.py          # all figures
main.ipynb            # this notebook
```

### How to run

* Dependencies: `pip install -r requirements.txt` (NumPy, SciPy, pandas, matplotlib, PyTorch; on Apple Silicon PyTorch ships with MPS support).
* `RETRAIN = False` loads the trained models from `results/` and only recomputes the evaluation and figures (a few minutes). Set `RETRAIN = True` to retrain everything from scratch.
* A full run should take roughly 15–30 minutes on an M-series Mac CPU, about half of it for the hyperparameter sensitivity analysis. Set `RUN_SENSITIVITY = False` to get through the main pipeline first.
* Figures are saved to `figures/` and tables to `results/`, ready for the report and presentation.
""")

code(r"""
import os, time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from sabr_nn import sabr
from sabr_nn.sabr import hagan_vol_np, hagan_vol_torch, sabr_mc_smile, density_np
from sabr_nn.data import DataConfig, generate_dataset, prepare_splits, add_noise, build_features, PARAM_NAMES
from sabr_nn.model import SABRCalibrationNN, SABRCalibrationCNN, count_parameters
from sabr_nn.train import TrainConfig, train_model, predict_params, time_inference, sensitivity_analysis
from sabr_nn.train import save_checkpoint, load_checkpoint, get_device, accelerator_device
from sabr_nn.calibrate_lm import calibrate_batch
from sabr_nn.evaluate import summary_row, param_metrics, iv_rmse_per_sample_bp, arb_violation_rate
from sabr_nn.plots import *

# ---------------- Global settings ----------------
RETRAIN = False           # True: retrain everything from scratch; False: load trained models from results/
RUN_SENSITIVITY = True    # hyperparameter sensitivity analysis (slow)
N_SAMPLES = 200_000       # dataset size
N_LM = 1000               # number of test smiles calibrated with LM (one at a time, so keep it moderate)
SEED = 42

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
np.random.seed(SEED); torch.manual_seed(SEED)
set_style()
pd.set_option("display.float_format", lambda v: f"{v:.4g}")

def savefig(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")

print("torch", torch.__version__, "| training device:", get_device(), "| GPU timing device:", accelerator_device())
""")

# =============================================================================
md(r"""
---
## 1. The SABR model and the Hagan formula

### 1.1 The model

The SABR (Stochastic Alpha Beta Rho) model describes a forward $F_t$ and its stochastic volatility $\sigma_t$:

$$
dF_t = \sigma_t F_t^{\beta}\, dW_t^1, \qquad
d\sigma_t = \nu\, \sigma_t\, dW_t^2, \qquad
dW_t^1 dW_t^2 = \rho\, dt, \qquad \sigma_0 = \alpha .
$$

| Parameter | Meaning | Main effect on the smile |
|---|---|---|
| $\alpha$ | initial volatility level | overall **level** (ATM vol) |
| $\beta \in [0,1]$ | CEV elasticity, sets the backbone | affects the slope together with $\rho$; usually **fixed in advance** |
| $\rho$ | correlation between the forward and its volatility | **slope** (skew) |
| $\nu$ | vol of vol | **curvature** of the smile |

**About $\beta$**: $\beta$ and $\rho$ affect the smile slope in very similar ways, and calibrating both at once makes the parameters unstable. Market practice is therefore to fix $\beta$ beforehand from market convention or backbone estimates. We use $\beta = 0.5$, which is common in rates markets, and the network only outputs $(\alpha, \rho, \nu)$.

### 1.2 The Hagan et al. (2002) implied-volatility approximation

SABR has no closed-form option price, but Hagan et al. used singular perturbation expansions to derive an approximation for the Black implied volatility:

$$
\sigma_B(K) = \frac{\alpha}{(FK)^{\frac{1-\beta}{2}}\left[1 + \frac{(1-\beta)^2}{24}\ln^2\frac{F}{K} + \frac{(1-\beta)^4}{1920}\ln^4\frac{F}{K}\right]}
\cdot \frac{z}{x(z)} \cdot
\left[1 + \left(\frac{(1-\beta)^2}{24}\frac{\alpha^2}{(FK)^{1-\beta}} + \frac{\rho\beta\nu\alpha}{4(FK)^{\frac{1-\beta}{2}}} + \frac{2-3\rho^2}{24}\nu^2\right)T\right]
$$

$$
z = \frac{\nu}{\alpha}(FK)^{\frac{1-\beta}{2}}\ln\frac{F}{K}, \qquad
x(z) = \ln\frac{\sqrt{1-2\rho z+z^2}+z-\rho}{1-\rho}.
$$

Two implementation details (see `sabr.py`):

1. **At the money, $z \to 0$ and $z/x(z)$ is 0/0.** We replace it with the Taylor expansion $z/x(z) \approx 1 - \tfrac{\rho}{2}z + \tfrac{2-3\rho^2}{12}z^2$.
2. **Deep out of the money, $\sqrt{\cdot}+z-\rho$ suffers catastrophic cancellation.** We rewrite it in a stable form using the identity $(s + w)(s - w) = 1-\rho^2$ with $w=z-\rho$.

The figure below shows which feature of the smile each parameter controls:
""")

code(r"""
fig = plot_parameter_effects(F=0.04, T=1.0, beta=0.5, base=(0.06, -0.3, 0.5))
savefig(fig, "01_parameter_effects"); plt.show()
""")

md(r"""
$\alpha$ mostly shifts the whole curve up or down; $\rho$ controls the tilt ($\rho<0$ gives higher vols at low strikes, the negative skew typical of rates and equity markets); $\nu$ lifts both wings and adds curvature.

**This already hints at the main difficulty of calibration**: within a finite strike window, "negative $\rho$ + large $\nu$" and "less negative $\rho$ + small $\nu$" can produce very similar smiles. In other words, $\rho$ and $\nu$ are only partly **identifiable**. Section 6 analyses this in detail.

### 1.3 Validating the Hagan formula with Monte Carlo

The Hagan formula is only an approximation and degrades when $\nu^2 T$ is large. We simulate the SABR dynamics with Monte Carlo (Euler steps for $F$ with absorption at 0, exact lognormal steps for $\sigma$), invert the call prices to Black IVs, and compare with the Hagan formula:
""")

code(r"""
m_check = np.array([0.7, 0.85, 1.0, 1.15, 1.3])
F0, beta = 0.04, 0.5
cases = {"Mild: T=1, ν=0.5, ρ=-0.3": (1.0, -0.3, 0.5),
         "Stressed: T=3, ν=0.8, ρ=-0.6": (3.0, -0.6, 0.8)}
rows = []
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
for ax, (title, (T_, r_, n_)) in zip(axes, cases.items()):
    a_ = sabr.alpha_from_atm_vol(0.3, F0, T_, beta, r_, n_)
    iv_h = hagan_vol_np(F0 * m_check, F0, T_, a_, beta, r_, n_)
    iv_mc = sabr_mc_smile(F0, T_, a_, beta, r_, n_, m_check, n_paths=200_000, n_steps=400, seed=SEED)
    ax.plot(m_check, 100 * iv_h, color=PALETTE[0], label="Hagan")
    ax.plot(m_check, 100 * iv_mc, "o", ms=8, color=PALETTE[1], markeredgecolor="white", label="Monte Carlo")
    ax.set_title(title); ax.set_xlabel("K / F"); ax.set_ylabel("IV (%)"); ax.legend()
    rows.append(pd.Series(1e4 * (iv_h - iv_mc), index=[f"K/F={m}" for m in m_check], name=title))
savefig(fig, "02_mc_check"); plt.show()
print("Hagan − MC (vol bp):"); display(pd.DataFrame(rows).round(1))
""")

md(r"""
**Result.** For the mild parameters the Hagan formula and Monte Carlo agree closely: within a few bp near the money and about 30 bp at $K/F = 0.7$. For the stressed parameters the picture is very different: Hagan sits **above** MC everywhere, by roughly 5 vol points at $K/F = 0.7$, about 2.5 vol points at the money and about 1 vol point at $K/F = 1.3$ (see the table). The gap is largest at low strikes, where the forward gets close to zero and absorption matters, which is exactly the regime that the small-time expansion behind the Hagan formula does not capture.

**What this means for the project**: our "true labels" are generated by the Hagan formula, so the network learns **the inverse of the Hagan formula**, not the inverse of the SABR model itself. The stressed case ($T = 3$, $
u = 0.8$) lies **inside** our sampling ranges, so a corner of the training set has labels that are several vol points away from true SABR prices. All accuracy numbers below measure how well the network inverts the Hagan formula; they say nothing about this model error.

---
## 2. Synthetic data generation

### 2.1 Design

Because the data are synthetic, we know the **true parameters** behind every smile and can directly measure "predicted vs. true parameters". This is impossible with real market data.

| Variable | Sampling | Notes |
|---|---|---|
| $F$ | $U[2\%, 6\%]$ | forward rate level |
| $T$ | $U[0.25, 3]$ years | time to maturity, used as an input feature |
| $\sigma_{ATM}$ | $U[15\%, 50\%]$ | sample the ATM vol first, then **back out** $\alpha$ |
| $\rho$ | $U[-0.8, 0.8]$ | |
| $\nu$ | $U[0.1, 0.8]$ | |
| $\beta$ | fixed at 0.5 | |

**Why not sample $\alpha$ directly?** The sensible size of $\alpha$ depends on $F$ and $\beta$ (at the money, $\sigma_{ATM} \approx \alpha / F^{1-\beta}$). Sampling $\alpha$ uniformly would produce many unrealistic smiles with vols of 3% or 300%. Sampling $\sigma_{ATM}$ first and backing out $\alpha$ with the fixed-point iteration in `alpha_from_atm_vol` keeps every smile at a realistic level.

**Input grid**: 15 equally spaced points of $K/F \in [0.7, 1.3]$ (a typical number of liquid quotes per expiry).

**Noise**: real quotes carry bid-ask and interpolation errors, which are worse deep out of the money. We add Gaussian noise to the IVs with standard deviation

$$\text{sd}(K) = 25\,\text{bp} \times \left(1 + 2\left|\ln\tfrac{K}{F}\right|\right),$$

i.e. 0.25% vol at the money and about 0.4% in the wings.

**Filtering**: we drop samples whose IVs are non-finite or out of a reasonable range, or whose **risk-neutral density** (computed with the Breeden–Litzenberger formula) **is negative**, a sign that the Hagan approximation has broken down.
""")

code(r"""
cfg = DataConfig()
t0 = time.perf_counter()
ds, filter_stats = generate_dataset(N_SAMPLES, cfg, seed=SEED)
print(f"Generated {N_SAMPLES:,} smiles in {time.perf_counter() - t0:.1f}s")
print("Filter statistics:", filter_stats)
print("Moneyness grid:", np.round(cfg.moneyness, 3))
""")

code(r"""
fig = plot_dataset_overview(ds, cfg.moneyness)
savefig(fig, "03_dataset_overview"); plt.show()
fig = plot_noise_example(cfg.moneyness, ds["iv_clean"][0], ds["iv_noisy"][0])
plt.title("One sample: clean IV vs. noisy \"market quotes\""); savefig(fig, "04_noise_example"); plt.show()
""")

md(r"""
The distribution of $\alpha$ is not uniform because it is backed out from $\sigma_{ATM}$ and $F$ ($\alpha \approx \sigma_{ATM}\sqrt{F}$), which is exactly what we want.

Within our parameter ranges there are essentially no negative-density samples on the training grid $[0.7, 1.3]$. Over a **wider strike range**, however (especially at low strikes), the Hagan formula can break down. Here is an extreme parameter set:
""")

code(r"""
F_, T_, r_, n_ = 0.04, 5.0, -0.7, 1.2
a_ = sabr.alpha_from_atm_vol(0.35, F_, T_, cfg.beta, r_, n_)
K_, dens_ = density_np(np.array([F_]), np.array([T_]), np.array([a_]), cfg.beta, np.array([r_]), np.array([n_]),
                       m_lo=0.05, m_hi=3.0, n=600)
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.plot(K_[0] / F_, dens_[0] * F_, color=PALETTE[0])
ax.axhline(0, color="#3a3a3a", lw=0.8)
ax.fill_between(K_[0] / F_, dens_[0] * F_, 0, where=dens_[0] < 0, color=PALETTE[1], alpha=0.4,
                label="negative density = butterfly arbitrage")
ax.set_xlabel("K / F"); ax.set_ylabel("risk-neutral density × F"); ax.legend()
ax.set_title(f"Hagan approximation breaking down (T={T_}, ρ={r_}, ν={n_})")
savefig(fig, "05_negative_density"); plt.show()
print(f"Share of true parameter sets with negative density on the wide range K/F in [0.2, 3]: "
      f"{100 * arb_violation_rate(ds['params'][:20000], ds['F'][:20000], ds['T'][:20000], cfg.beta):.2f}%")
""")

md(r"""
This is the motivation for the physics-informed no-arbitrage loss (Section 10).

### 2.2 Feature and target transforms

**Input features** (17 dimensions): the 15 noisy IVs + $T$ + $\log F$. The moneyness grid is fixed (identical for every sample), so it is not an input. All features are z-score standardized with the training-set mean and standard deviation.

**Targets**: the network does not predict $(\alpha, \rho, \nu)$ directly, but

$$y = \text{standardize}\big(\log\alpha,\ \operatorname{atanh}\rho,\ \log\nu\big).$$

Benefits:

1. The output layer can stay a plain **Linear (unconstrained)** layer. The inverse transforms $\alpha = e^{(\cdot)}$, $\rho = \tanh(\cdot)$, $\nu = e^{(\cdot)}$ **automatically guarantee** $\alpha>0,\ |\rho|<1,\ \nu>0$, so the network can never output invalid parameters, and plugging them into the Hagan formula never produces NaN.
2. $\alpha$ spans almost an order of magnitude; in log space relative errors are treated equally.
3. After standardization the three targets have the same scale, so no single parameter dominates the parameter MSE.

The data are split 70% / 15% / 15% into train / validation / test. Standardization statistics are fitted **on the training set only** to avoid information leakage.
""")

code(r"""
splits, x_scaler, y_tf = prepare_splits(ds, seed=SEED)
for k, v in splits.items():
    print(f"{k:>5}: x {v['x'].shape}, y {v['y'].shape}")
test = splits["test"]
INPUT_DIM = splits["train"]["x"].shape[1]
N_STRIKES = len(cfg.moneyness)
""")

# =============================================================================
md(r"""
---
## 3. Network architecture

The baseline is a standard feed-forward design:

```
input (17) → [Linear 128 → ReLU → BatchNorm → Dropout 0.2]
           → [Linear 128 → ReLU → BatchNorm → Dropout 0.2]
           → [Linear  64 → ReLU → BatchNorm → Dropout 0.2]
           → Linear 3 (unconstrained; outputs α, ρ, ν in y space)
```

Notes:

* Each hidden block is Linear → ReLU → BatchNorm → Dropout.
* **Dropout is not necessarily helpful for regression**: it injects noise into the outputs, while our training set is large and there is hardly any overfitting. Whether to keep BatchNorm and Dropout is tested experimentally in the sensitivity analysis of Section 9.
* The network has only about 30k parameters, so inference is extremely cheap, which is what makes "instant calibration" possible.
""")

code(r"""
MLP_KW = dict(input_dim=INPUT_DIM, hidden_dims=(128, 128, 64), dropout=0.2, batchnorm=True, activation="relu")
print(SABRCalibrationNN(**MLP_KW))
print("Trainable parameters:", count_parameters(SABRCalibrationNN(**MLP_KW)))
""")

code(r"""
def get_or_train(name, model_cls, model_kwargs, splits=splits, **train_kw):
    # Load the checkpoint if RETRAIN=False and it exists; otherwise train and save
    path = f"results/{name}.pt"
    if not RETRAIN and os.path.exists(path):
        m, h = load_checkpoint(path, model_cls)
        print(f"[{name}] loaded (best epoch {h['best_epoch']})")
        return m, h
    torch.manual_seed(SEED)
    m = model_cls(**model_kwargs)
    t0 = time.perf_counter()
    m, h = train_model(m, splits, y_tf, cfg.beta, TrainConfig(seed=SEED, **train_kw))
    h["train_time_s"] = time.perf_counter() - t0
    print(f"[{name}] trained in {h['train_time_s']:.0f}s, best epoch {h['best_epoch']}")
    save_checkpoint(path, m, model_kwargs, h)
    return m.cpu().eval(), h

models, hists, preds = {}, {}, {}
""")

# =============================================================================
md(r"""
---
## 4. Baseline: parameter-MSE loss

The first loss directly minimizes the error between predicted and true parameters:

$$L_{\text{param}} = \frac{1}{N}\sum_{i=1}^N \big\|y_i - \hat y_i\big\|^2 .$$

The error is computed in the **transformed, standardized y space**, i.e. an equally weighted MSE on $(\log\alpha, \operatorname{atanh}\rho, \log\nu)$.

**Training setup**:

* Adam, initial learning rate $10^{-3}$, batch size 512
* `ReduceLROnPlateau`: halve the learning rate when the validation loss has not improved for 5 epochs
* **Early stopping**: stop when the validation loss has not improved for 15 epochs, and restore the best validation weights
* Gradient clipping (norm 5) against occasional large gradients
""")

code(r"""
NAME = "NN · param loss"
models[NAME], hists[NAME] = get_or_train("nn_param", SABRCalibrationNN, MLP_KW, loss="param")
""")

# =============================================================================
md(r"""
---
## 5. IV-MSE loss and hybrid loss

### 5.1 Why define the loss in IV space

The parameter MSE has a fundamental problem: **a large parameter error does not imply a large pricing error**. Because $\rho$ and $\nu$ are only partly identifiable, two fairly different parameter sets can produce almost the same smile. What matters to a trader is how well the smile is fitted, i.e. whether option prices are right.

The second loss **plugs the predicted parameters back into the Hagan formula** and compares in IV space:

$$L_{\text{IV}} = \frac{1}{N M}\sum_{i=1}^N\sum_{j=1}^M \Big(\sigma_{IV}(K_j;\theta_i) - \sigma_{SABR}(K_j;\hat\theta_i)\Big)^2 .$$

Here $\sigma_{IV}(K_j;\theta_i)$ are the **clean** IVs (without noise) generated from the true parameters, measured in vol % in the implementation. This requires the Hagan formula to be **differentiable with respect to the parameters**, so `sabr.py` contains a PyTorch version whose gradients are computed by autograd.

**Hybrid loss**: $L = L_{\text{param}} + \lambda L_{\text{IV}}$. The parameter term provides a stable supervision signal, while the IV term focuses the model on the pricing error that actually matters.

### 5.2 Numerical pitfalls of a differentiable Hagan formula

In backpropagation, `torch.where(cond, A, B)` **differentiates both branches**. If $z / x(z)$ were computed directly at the money, the 0/0 in the discarded branch would produce NaN gradients even though the Taylor branch is selected, and those NaNs would contaminate the whole batch. The fix is to replace $z$ with a safe value before computing $z / x(z)$.

Below, `torch.autograd.gradcheck` (double precision) verifies the gradients, **including an exactly at-the-money point**, and we check that the PyTorch and NumPy versions agree numerically:
""")

code(r"""
torch.manual_seed(0)
Kt = torch.tensor([[0.028, 0.036, 0.04, 0.044, 0.052]], dtype=torch.float64)    # includes K = F (ATM)
Ft = torch.tensor([[0.04]], dtype=torch.float64); Tt = torch.tensor([[1.5]], dtype=torch.float64)
a = torch.tensor([[0.06]], dtype=torch.float64, requires_grad=True)
r = torch.tensor([[-0.4]], dtype=torch.float64, requires_grad=True)
n = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)

ok = torch.autograd.gradcheck(lambda a, r, n: hagan_vol_torch(Kt, Ft, Tt, a, cfg.beta, r, n), (a, r, n))
v_t = hagan_vol_torch(Kt, Ft, Tt, a, cfg.beta, r, n).detach().numpy()
v_n = hagan_vol_np(Kt.numpy(), 0.04, 1.5, 0.06, cfg.beta, -0.4, 0.5)
print("gradcheck passed:", ok)
print("max |torch − numpy|:", np.abs(v_t - v_n).max())
""")

code(r"""
NAME = "NN · IV loss"
models[NAME], hists[NAME] = get_or_train("nn_iv", SABRCalibrationNN, MLP_KW, loss="iv")

NAME = "NN · hybrid loss"
models[NAME], hists[NAME] = get_or_train("nn_hybrid", SABRCalibrationNN, MLP_KW, loss="hybrid", iv_weight=10.0)
""")

md(r"""
### 5.3 Training curves

* Left: each model's train (dashed) and validation (solid) loss on **its own objective**; the dotted vertical line marks the epoch chosen by early stopping. Values of different losses are not directly comparable.
* Right: validation IV RMSE (bp) on a **common scale**, so the three models can be compared.

Things to look for: whether the train and validation curves stay close (Dropout makes the train loss higher, which is normal); whether the loss drops in steps when the learning rate decays; and whether the IV-loss model reaches a lower IV RMSE.
""")

code(r"""
fig = plot_training_curves(hists)
savefig(fig, "06_training_curves"); plt.show()
display(pd.DataFrame({k: {"best epoch": h["best_epoch"], "total epochs": len(h["val_loss"]),
                          "best val IV RMSE (bp)": min(h["val_iv_rmse_bp"]),
                          "seconds per epoch": np.mean(h["epoch_time"])} for k, h in hists.items()}).T)
""")

md(r"""
**Observations.**

* **The training loss lies above the validation loss** for every model (dashed above solid). This is not a bug: Dropout is active during training and switched off at evaluation, so the training loss is measured on a deliberately "noisier" network. It is the first hint that Dropout is costing accuracy.
* **The validation IV RMSE is very jumpy**, moving between roughly 35 and 80 bp from one epoch to the next, especially early on. This is the typical symptom of BatchNorm and Dropout used together (the BatchNorm statistics are estimated on dropped-out activations during training but on full activations at evaluation).
* Because the validation curve is so noisy, **early stopping triggers relatively early**: the parameter-loss model ran about 105 epochs (best epoch about 90), while the IV-loss and hybrid models stopped after about 57 and 68 epochs (best epochs about 42 and 53). The IV-based models were still improving slowly when they stopped.
* On the common scale, the IV-loss and hybrid models end at a lower IV RMSE than the parameter-loss model, as expected, but none of them gets anywhere near the noise level. Section 9 shows that most of this gap is caused by Dropout.
""")

# =============================================================================
md(r"""
---
## 6. Test-set evaluation

All metrics are computed on the **test set, which was never used for training or model selection**. For each model we report:

* RMSE of each parameter, plus the relative error (MAPE) of $\alpha$. Since $\alpha$ scales with $F$, relative error is more intuitive.
* **IV RMSE vs clean**: distance between the smile generated from the predicted parameters and the true smile. This measures calibration accuracy **in the model sense**.
* **IV RMSE vs noisy**: distance to the noisy quotes. Its theoretical floor is roughly the noise level itself (about 25–40 bp); values far below that indicate fitting the noise.
* **arb violation %**: share of predicted parameter sets with negative density over the wide strike range $[0.2F, 3F]$.
""")

code(r"""
for name, m in models.items():
    preds[name] = predict_params(m, test["x"], y_tf)

# The last row "(true params)" is a reference: the same metrics computed with the true parameters
# (zero parameter error; IV vs noisy ≈ pure noise level)
summary = pd.DataFrame([summary_row(n, test["params"], p, test, cfg.beta) for n, p in preds.items()]
                       + [summary_row("(true params)", test["params"], test["params"], test, cfg.beta)]).set_index("method")
display(summary)
summary.to_csv("results/test_summary_nn.csv")
""")

code(r"""
for name, p in preds.items():
    print(name); display(param_metrics(test["params"], p))
""")

md(r"""
**Reading the summary table.**

| Model | RMSE α | RMSE ρ | RMSE ν | IV RMSE vs clean | IV RMSE vs noisy |
|---|---|---|---|---|---|
| NN · param loss | 0.0009 | **0.078** | **0.059** | 39.8 bp | 47.8 bp |
| NN · IV loss | 0.0019 | 0.160 | 0.159 | 34.3 bp | 44.1 bp |
| NN · hybrid loss | 0.0018 | 0.148 | 0.145 | **31.8 bp** | **42.1 bp** |
| (true params) | 0 | 0 | 0 | 0 | 33.5 bp |

* **There is a clear trade-off between parameter accuracy and smile accuracy.** The parameter-loss model has by far the best parameters (ρ and ν errors about half those of the other two) but the worst smile fit; the IV-based losses fit the smile better while their parameters are much worse. This is the identifiability problem from Section 1 showing up in the numbers: there are directions in parameter space along which the smile barely changes, and a loss defined on the smile does not care where along those directions it ends up.
* **The "(true params)" row gives the noise floor**: even the true parameters are 33.5 bp away from the noisy quotes. All networks sit **above** this floor (42–48 bp), so they are **underfitting**, not fitting the noise. The IV error versus the clean smile (32–40 bp) is essentially model error of the network, not noise.
* **α is easy in every model** (relative error 1–2%), because it is pinned down by the ATM level.
""")

md(r"""
### 6.1 True vs. predicted parameters

The closer the points are to the diagonal, the better.
""")

code(r"""
fig = plot_true_vs_pred(test["params"], preds)
savefig(fig, "07_true_vs_pred"); plt.show()
""")

md(r"""
**Observations.**

* **α** lies on the diagonal for all three models.
* **Parameter loss**: ρ and ν follow the diagonal well, with visible **shrinkage at the ends of the range**: predictions for ρ near ±0.8 are pulled towards zero, small ν (0.1–0.2) is over-predicted and ν near 0.8 is under-predicted. This is what a network trained with MSE should do: it estimates the conditional mean $E[\theta \mid \text{smile}]$, and near the edges of the prior the conditional mean is pulled inwards.
* **IV and hybrid loss**: the ν panels are almost **flat**: whatever the true ν, the prediction lands around 0.4–0.5, i.e. close to the middle of the sampling range. These models have essentially stopped trying to identify ν and use ρ (and α) to fit the smile instead; ρ scatter widens visibly for ρ > 0.3. The IV loss gives very little gradient along the direction in which ν and ρ compensate each other, so ν drifts to wherever it does least damage on average.
""")

md(r"""
### 6.2 Error distributions

Check whether the distributions are centred at 0 (unbiased) and how heavy the tails are.
""")

code(r"""
fig = plot_error_histograms(test["params"], preds)
savefig(fig, "08_error_histograms"); plt.show()
""")

md(r"""
### 6.3 IV fits

Six random test samples: noisy market quotes (grey dots), the true smile (black solid line) and the smiles generated from each model's predicted parameters (dashed).
""")

code(r"""
rng = np.random.default_rng(SEED)
show_idx = rng.choice(len(test["x"]), 6, replace=False)
fig = plot_iv_fits(test, preds, cfg.moneyness, cfg.beta, show_idx)
savefig(fig, "09_iv_fits"); plt.show()
""")

md(r"""
All models reproduce the shape of the smile (slope and curvature) well; the visible differences are a few tens of bp. Two patterns are worth noting. The parameter-loss smile is sometimes **shifted in level** relative to the truth (a small α error moves the whole curve), which explains its higher IV RMSE despite better ρ and ν. The IV-based models track the level better but can miss the **curvature in the wings** (e.g. the low-strike end for strongly positive ρ), which is where a wrong ν shows up.
""")

md(r"""
### 6.4 Identifiability: are the $\rho$ and $\nu$ errors correlated?

If the $\rho$ error and the $\nu$ error are clearly correlated, the network is "compensating" an error in one parameter with the other, which is evidence that the two partly substitute for each other within a finite strike window. This correlation may differ between models trained on parameter MSE and on IV MSE: the IV loss only cares whether the smile matches and places no constraint on drift along the "equivalent direction" in parameter space.
""")

code(r"""
fig = plot_rho_nu_tradeoff(test["params"], preds)
savefig(fig, "10_rho_nu_tradeoff"); plt.show()
""")

md(r"""
The **shape** of these clouds is more informative than the signed correlation. For the parameter-loss model the errors form a round blob: ρ and ν errors are roughly independent. For the IV-loss and hybrid models the cloud has an **hourglass** shape: large ν errors (in either direction) come together with large ρ errors (in either direction). Because the pattern is symmetric, the signed correlation is close to zero and does not capture it, which is why the correlation of absolute errors is shown as well. The hourglass is the visual signature of the ρ–ν identifiability problem: once the network gets ν wrong, ρ has to move to compensate in order to keep the smile right.
""")

md(r"""
### 6.5 How errors vary with maturity

At short maturities the effect of $\nu$ on the smile (which scales with $\nu^2 T$) is weak, so **$\nu$ should be harder to identify at short maturities**; at long maturities the error of the Hagan approximation itself grows. RMSE binned by $T$:
""")

code(r"""
best_name = summary.drop("(true params)")["IV_RMSE_vs_clean_bp"].idxmin()
print("Best model by IV RMSE:", best_name)
fig = plot_error_vs_feature(test["params"], preds[best_name], test["T"], "T (years)", best_name)
savefig(fig, "11_error_vs_T"); plt.show()
""")

md(r"""
* **α error grows almost linearly with maturity** (from about 0.0007 at short maturities to about 0.0026 at 3 years). The reason is the time-correction term in the Hagan formula, $[1 + (\ldots\alpha^2\ldots + \ldots\rho\nu\alpha\ldots + \ldots\nu^2\ldots)T]$: as $T$ grows, the ATM level depends more and more on ρ and ν as well, so errors in ρ and ν leak into α.
* **ρ and ν errors are roughly flat in T** (within about 0.14–0.16). ν is slightly worse at short maturities, in line with the expectation that its effect scales with $\nu^2 T$, but the effect is small for this model: the dominant source of ν error is the identifiability issue described above, not maturity.
""")

# =============================================================================
md(r"""
---
## 7. Comparison with Levenberg–Marquardt

### 7.1 The traditional method

For **each** smile we solve

$$\min_{\alpha,\rho,\nu}\sum_i \big(\sigma_{\text{market}}(K_i) - \sigma_{SABR}(K_i;\alpha,\rho,\nu)\big)^2$$

with `scipy.optimize.least_squares(method="lm")`. For fairness, LM also works in the unconstrained space $(\log\alpha, \operatorname{atanh}\rho, \log\nu)$. The initial guess is a simple heuristic: $\alpha$ from the ATM vol, $\rho=0$, $\nu=0.5$.

We test two variants:

* **LM (heuristic initial guess)**: the standard approach.
* **NN + LM**: the network's prediction is used as the LM initial guess, i.e. "the network provides a good starting point and LM refines it". In practice this is often the most useful combination.

LM receives the same **noisy** quotes as the network.
""")

code(r"""
lm_idx = np.arange(N_LM)
lm_split = {k: (v[lm_idx] if isinstance(v, np.ndarray) and len(v) == len(test["x"]) else v) for k, v in test.items()}
K64, F64, T64 = lm_split["K"].astype(float), lm_split["F"].astype(float), lm_split["T"].astype(float)

print("LM (heuristic initial guess)...")
lm_res = calibrate_batch(K64, lm_split["iv_noisy"], F64, T64, cfg.beta)
print(f"  {lm_res['time_per_smile_ms']:.2f} ms/smile, mean function evals {lm_res['nfev'].mean():.1f}, success rate {lm_res['success'].mean():.1%}")

print("NN + LM (network prediction as initial guess)...")
nnlm_res = calibrate_batch(K64, lm_split["iv_noisy"], F64, T64, cfg.beta, x0=preds[best_name][lm_idx])
print(f"  {nnlm_res['time_per_smile_ms']:.2f} ms/smile, mean function evals {nnlm_res['nfev'].mean():.1f}, success rate {nnlm_res['success'].mean():.1%}")
""")

code(r"""
# ----- Timing: NN on CPU / GPU -----
timing = {"CPU": time_inference(models[best_name], test["x"], "cpu")}
acc = accelerator_device()
if acc is not None:
    timing[f"GPU ({acc.type.upper()})"] = time_inference(models[best_name], test["x"], acc)
display(pd.DataFrame(timing).T)
""")

code(r"""
# ----- Speed comparison table -----
p_true = lm_split["params"]
def rmse_alpha(p): return np.sqrt(np.mean((p[:, 0] - p_true[:, 0]) ** 2))

speed_rows = [
    {"Method": "Levenberg–Marquardt", "Time per smile (ms)": lm_res["time_per_smile_ms"],
     "RMSE (α)": rmse_alpha(lm_res["params"])},
]
for dev, t in timing.items():
    speed_rows.append({"Method": f"Neural Network ({dev}) · single", "Time per smile (ms)": t["single_ms_per_smile"],
                       "RMSE (α)": rmse_alpha(preds[best_name][lm_idx])})
    speed_rows.append({"Method": f"Neural Network ({dev}) · batch", "Time per smile (ms)": t["batch_ms_per_smile"],
                       "RMSE (α)": rmse_alpha(preds[best_name][lm_idx])})
speed_rows.append({"Method": "NN + LM refinement", "Time per smile (ms)": nnlm_res["time_per_smile_ms"] + timing["CPU"]["single_ms_per_smile"],
                   "RMSE (α)": rmse_alpha(nnlm_res["params"])})
speed = pd.DataFrame(speed_rows).set_index("Method")
speed["Speed-up vs LM"] = speed.loc["Levenberg–Marquardt", "Time per smile (ms)"] / speed["Time per smile (ms)"]
display(speed); speed.to_csv("results/speed_table.csv")
""")

md(r"""
"Single" is the latency of calibrating one smile at a time and is directly comparable to per-smile LM. "Batch" is the cost per smile when the whole test set goes through the network at once, which corresponds to re-calibrating a large book of thousands of smiles at once.

**Results.**

* **LM** needs about 0.93 ms per smile.
* **Network on CPU**: 0.037 ms for a single smile (about **25× faster**) and 0.0003 ms per smile in batch mode (about **3,200× faster**).
* **Network on GPU (MPS)**: in batch mode it is the fastest of all (about 4,100× faster than LM), but for **a single smile it takes 0.91 ms, no faster than LM**. Every GPU call has a fixed launch and synchronisation overhead that dwarfs the actual computation for a network this small; the GPU only pays off when many smiles are processed together.
* **NN + LM** brings **no speed-up** (about 1.0 ms vs 0.93 ms). The simple heuristic initial guess is already good enough for LM to converge in about a dozen function evaluations, and most of the time per smile is fixed Python and SciPy overhead rather than iterations.

### 7.2 Accuracy comparison (on the same N_LM test samples)
""")

code(r"""
cmp_preds = {"LM": lm_res["params"], best_name: preds[best_name][lm_idx], "NN + LM": nnlm_res["params"]}
cmp = pd.DataFrame([summary_row(n, p_true, p, lm_split, cfg.beta) for n, p in cmp_preds.items()]).set_index("method")
display(cmp); cmp.to_csv("results/lm_vs_nn_accuracy.csv")

fig = plot_true_vs_pred(p_true, cmp_preds)
savefig(fig, "12_lm_vs_nn_scatter"); plt.show()
fig = plot_error_histograms(p_true, cmp_preds)
savefig(fig, "13_lm_vs_nn_errors"); plt.show()
""")

md(r"""
**Results** (same 1,000 test smiles, 25 bp noise):

| Method | RMSE α | RMSE ρ | RMSE ν | IV RMSE vs clean | IV RMSE vs noisy |
|---|---|---|---|---|---|
| LM | **0.0007** | 0.186 | **0.073** | **15.4 bp** | 29.8 bp |
| NN · hybrid loss | 0.0018 | **0.149** | 0.143 | 31.9 bp | 42.9 bp |
| NN + LM | 0.0007 | 0.185 | 0.073 | 15.4 bp | 29.8 bp |

For comparison, the parameter-loss network from Section 6 reaches ρ RMSE 0.078 and ν RMSE 0.059 on the full test set, **better than LM on both**.

**How to read this:**

* **LM fits the noisy quotes more closely than the true parameters do** (29.8 bp vs the 33.5 bp floor). This is exactly what least squares does with 3 parameters and 15 quotes: the expected residual is $\sigma\sqrt{(M-p)/M} = 33.5\sqrt{12/15} \approx 30$ bp, which matches the observed 29.8 bp almost perfectly. LM therefore absorbs part of the noise into the parameters.
* **Where the noise goes**: α is pinned down by the ATM level, so LM recovers it very well. ρ is the parameter that absorbs the noise. The error histograms show that LM's ρ errors are **very concentrated around zero but have heavy tails**: most smiles are calibrated almost perfectly, while a minority land far away (up to ±0.8), and these outliers drive its RMSE of 0.186. The network's errors have a wider core but much thinner tails. A robust metric (median absolute error) would rank LM much better on ρ than the RMSE does; reporting both is the honest summary.
* **The network acts as a regularised estimator.** It has seen hundreds of thousands of noisy smiles, implicitly learned the parameter prior and the noise structure, and predicts something close to $E[\theta \mid \text{smile}]$. It never produces LM's catastrophic ρ outliers, but it also never achieves LM's precision on well-behaved smiles.
* **NN + LM converges to exactly the same solution as LM** (identical numbers): the least-squares problem has a single dominant minimum that LM finds from either starting point, so a better initial guess changes neither the answer nor (Section 7.1) the time.
* In practice the choice depends on the goal. If you need to **reproduce market quotes exactly** (e.g. pricing exotics consistently with vanillas), use LM. If you care about **stable parameters** that do not jump when a few quotes are noisy (e.g. parameter time series for risk management and hedging), the network has the edge.

---
## 8. Robustness to noise

We keep the trained network fixed (it was trained with 25 bp noise), evaluate it on test data at different noise levels, and compare with LM. This answers a practical question: **when market data quality deteriorates, which method degrades more?**

With zero noise LM should recover the parameters exactly in theory (the data come from the Hagan formula itself), whereas the network has an inherent approximation error. As the noise grows, the relative advantage may flip.
""")

code(r"""
noise_levels = [0, 10, 25, 50, 100]
n_lm_noise = min(300, N_LM)
rng_noise = np.random.default_rng(SEED + 1)
curves_rho, curves_iv = {best_name: [], "LM": []}, {best_name: [], "LM": []}
for nb in noise_levels:
    ivn = add_noise(test["iv_clean"].astype(float), cfg, nb, rng_noise)
    xn = x_scaler.transform(build_features(ivn, test["T"].astype(float), test["F"].astype(float))).astype(np.float32)
    p_nn = predict_params(models[best_name], xn, y_tf)
    sub = slice(0, n_lm_noise)
    p_lm = calibrate_batch(K64[sub], ivn[sub], F64[sub], T64[sub], cfg.beta)["params"]
    for name, p, pt, k, f, t in [(best_name, p_nn, test["params"], test["K"], test["F"], test["T"]),
                                 ("LM", p_lm, test["params"][sub], K64[sub], F64[sub], T64[sub])]:
        curves_rho[name].append(np.sqrt(np.mean((p[:, 1] - pt[:, 1]) ** 2)))
        iv_ref = test["iv_clean"][sub] if name == "LM" else test["iv_clean"]
        curves_iv[name].append(np.sqrt(np.mean(iv_rmse_per_sample_bp(p, k, f, t, iv_ref, cfg.beta) ** 2)))
    print(f"noise {nb:>3} bp | ρ RMSE: NN {curves_rho[best_name][-1]:.4f}, LM {curves_rho['LM'][-1]:.4f} "
          f"| IV RMSE vs clean: NN {curves_iv[best_name][-1]:.1f} bp, LM {curves_iv['LM'][-1]:.1f} bp")

fig = plot_noise_robustness(noise_levels, curves_rho, "ρ RMSE")
savefig(fig, "14_noise_rho"); plt.show()
fig = plot_noise_robustness(noise_levels, curves_iv, "IV RMSE vs clean smile (bp)")
savefig(fig, "15_noise_iv"); plt.show()
""")

md(r"""
**This is one of the key results of the project.**

* **ρ RMSE**: LM goes from exactly 0 without noise to about 0.11 at 10 bp, 0.21 at 25 bp and 0.34 at 100 bp. The network is almost flat: about 0.145 without noise and still only about 0.17 at 100 bp. **The two curves cross at roughly 15 bp of noise.** Below that LM is better; above it the network is better, and at 100 bp its ρ error is about half of LM's.
* **IV RMSE vs the clean smile**: LM's error grows linearly with the noise (about 0.6 × the noise level), while the network has a **floor of about 28 bp** even without noise. That floor is the network's own approximation error. As noise grows the gap narrows (28 bp at 0 noise vs about 8 bp at 100 bp), but on smile accuracy LM stays ahead at every noise level tested.
* **Interpretation**: the network trades precision for robustness. It is a poor choice for clean data, where an exact solver is unbeatable, but its parameter estimates degrade far more gracefully as data quality deteriorates. Reducing the 28 bp floor (Section 9) would move the crossover point further to the left.
""")

# =============================================================================
md(r"""
---
## 9. Hyperparameter sensitivity analysis

We use a **one-at-a-time** design: starting from the baseline architecture, we change one hyperparameter at a time, keep the others fixed, and look at the validation metrics. This is much cheaper than a full grid search and makes the role of each hyperparameter easier to interpret.

To save time we use 50k training samples, at most 60 epochs, patience 8, and the hybrid loss throughout. The conclusions are **relative**; the final models are still trained on the full data.

| Hyperparameter | Values |
|---|---|
| width/depth `hidden_dims` | (64,64), (128,128,64) [baseline], (256,256,128), (256,256,256,128) |
| `dropout` | 0, 0.1, 0.2 [baseline], 0.3 |
| `batchnorm` | True [baseline], False |
| activation `activation` | relu [baseline], silu, tanh |
| learning rate `lr` | 3e-4, 1e-3 [baseline], 3e-3 |
| `batch_size` | 256, 512 [baseline], 2048 |
""")

code(r"""
sens_path = "results/sensitivity.csv"
if RUN_SENSITIVITY and (RETRAIN or not os.path.exists(sens_path)):
    variations = {
        "hidden_dims": [(64, 64), (128, 128, 64), (256, 256, 128), (256, 256, 256, 128)],
        "dropout": [0.0, 0.1, 0.2, 0.3],
        "batchnorm": [True, False],
        "activation": ["relu", "silu", "tanh"],
        "lr": [3e-4, 1e-3, 3e-3],
        "batch_size": [256, 512, 2048],
    }
    base_cfg = TrainConfig(loss="hybrid", iv_weight=10.0, max_epochs=60, patience=8, lr_patience=3, seed=SEED)
    t0 = time.perf_counter()
    sens = pd.DataFrame(sensitivity_analysis(SABRCalibrationNN, MLP_KW, splits, y_tf, cfg.beta,
                                             variations, base_cfg, n_train=50_000))
    print(f"Sensitivity analysis took {(time.perf_counter() - t0) / 60:.1f} minutes")
    sens.to_csv(sens_path, index=False)
elif os.path.exists(sens_path):
    sens = pd.read_csv(sens_path)
else:
    sens = None

if sens is not None:
    display(sens.round(4))
    fig = plot_sensitivity(sens); savefig(fig, "16_sensitivity_iv"); plt.show()
    fig = plot_sensitivity(sens, "best_val_param_mse", "best val param MSE"); savefig(fig, "17_sensitivity_param"); plt.show()
""")

md(r"""
**Results** (best validation IV RMSE; baseline architecture = 43.5 bp):

| Change from baseline | Val IV RMSE | Val param MSE |
|---|---|---|
| **dropout = 0** | **22.1 bp** | **0.124** |
| dropout = 0.1 | 35.3 bp | 0.227 |
| dropout = 0.3 | 51.0 bp | 0.345 |
| hidden_dims = (256, 256, 128) | 30.9 bp | 0.239 |
| hidden_dims = (256, 256, 256, 128) | 39.8 bp | 0.254 |
| hidden_dims = (64, 64) | 44.9 bp | 0.331 |
| batchnorm = False | 58.2 bp | 0.411 |
| activation = tanh / silu | 38.2 / 46.4 bp | 0.320 / 0.320 |
| lr = 3e-3 / 3e-4 | 67.2 / 46.6 bp | 0.342 / 0.315 |
| batch_size = 256 / 2048 | 40.1 / 46.9 bp | 0.310 / 0.322 |

* **Dropout is the single most harmful component of the baseline architecture.** Performance improves monotonically as dropout decreases, and removing it halves both the IV error (43.5 → 22.1 bp) and the parameter error (0.31 → 0.12). It is also the only configuration (together with tanh) that used the full 60-epoch budget, i.e. it was still improving when training stopped. This confirms the point made in Section 3: with 200k training samples there is essentially no overfitting to prevent, and dropout only injects noise into a precise regression.
* **BatchNorm, on the other hand, is essential**: without it the IV error rises to 58 bp and training stops after only 15 epochs.
* **Width helps, depth does not**: going to (256, 256, 128) gives a solid gain (30.9 bp), while adding a fourth layer gives less. Capacity is a secondary bottleneck; the main one is dropout.
* **Learning rate 3e-3 is too high** (training becomes unstable and stops after 9 epochs). Batch size and activation make differences of a few bp.
* **Caveat**: each configuration is trained once, on 50k samples, with validation curves that are themselves noisy (Section 5.3). Differences of a few bp (activation, batch size) are within run-to-run noise; only the effects of dropout, BatchNorm, width and the high learning rate are clearly larger than that.

> **Recommendation**: the natural final model is the baseline with `dropout = 0` and `hidden_dims = (256, 256, 128)`, retrained on the full data.

---
## 10. Extensions

### 10.1 Physics-informed no-arbitrage loss

Section 2 showed that over a wide strike range the Hagan formula can produce a **negative risk-neutral density**, i.e. butterfly arbitrage. By Breeden–Litzenberger, the density is the second derivative of the call price with respect to strike:

$$p(K) = \frac{\partial^2 C(K)}{\partial K^2} \ge 0 .$$

On 120 points of $K/F\in[0.2, 3.0]$ we compute Hagan IVs from the predicted parameters → Black prices → second differences, and penalize negative density:

$$L = L_{\text{hybrid}} + \lambda_{\text{arb}} \cdot \frac{1}{N\cdot M'}\sum_{i,j} \max\big(0,\, -F_i\,\hat p_i(K_j)\big).$$

Note that the penalty range is **much wider** than the input grid $[0.7, 1.3]$: we want the network to produce arbitrage-free parameters even in the extrapolation region it never "sees". There is a **trade-off**: a small share of the true parameters themselves violate no-arbitrage over the wide range (an inherent flaw of the Hagan approximation), so forcing violations to zero may cost some closeness to the true parameters.
""")

code(r"""
NAME = "NN · hybrid + no-arb"
models[NAME], hists[NAME] = get_or_train("nn_hybrid_arb", SABRCalibrationNN, MLP_KW,
                                         loss="hybrid", iv_weight=10.0, arb_weight=1.0)
preds[NAME] = predict_params(models[NAME], test["x"], y_tf)
arb_cmp = pd.DataFrame([summary_row(n, test["params"], preds[n], test, cfg.beta) for n in ["NN · hybrid loss", NAME]]
                       + [summary_row("(true params)", test["params"], test["params"], test, cfg.beta)]).set_index("method")
display(arb_cmp[["RMSE_alpha", "RMSE_rho", "RMSE_nu", "IV_RMSE_vs_clean_bp", "arb_violation_%"]])
""")

md(r"""
**Results.** The penalty lowers the violation rate only slightly, from 0.66% to 0.58%, at a negligible cost (IV RMSE 31.8 → 32.2 bp; parameter errors essentially unchanged).

The more interesting number is the reference row: **the true parameters violate no-arbitrage in 1.82% of cases**, more than any network. Even without a penalty, all networks produce fewer arbitrageable parameter sets than the truth (param loss 1.5%, IV loss 0.59%, hybrid 0.66%). The reason is the shrinkage seen in Section 6: networks pull extreme parameters (especially large ν) towards the middle of the range, and those extreme values are exactly where the Hagan formula breaks down. The penalty therefore has very little left to fix.

So in this setting the no-arbitrage loss is **not harmful but also not very useful**; the networks are already "safer" than the labels. The penalty would matter more with wider parameter ranges (longer maturities, higher ν). The underlying problem is the Hagan approximation itself: a thorough fix would be the arbitrage-free SABR formulas of Antonov–Konikov–Spector, or PDE methods.

### 10.2 Convolutional layers over the whole smile

A fully connected network treats the 15 IVs as 15 unrelated features. But a smile is an **ordered curve** with local structure (slope, curvature) between neighbouring strikes. 1D convolutions are a natural way to extract such local patterns, effectively letting the network learn its own "finite-difference operators".

Architecture: `smile (1×15) → Conv1d(32, k=3) → ReLU → Conv1d(64, k=3) → ReLU → flatten`, concatenated with $(T, \log F)$ and fed to an MLP head `128 → 64 → 3`.
""")

code(r"""
CNN_KW = dict(n_strikes=N_STRIKES, n_scalar=INPUT_DIM - N_STRIKES, channels=(32, 64), kernel_size=3,
              head_dims=(128, 64), dropout=0.1)
print("CNN trainable parameters:", count_parameters(SABRCalibrationCNN(**CNN_KW)))
NAME = "CNN · hybrid loss"
models[NAME], hists[NAME] = get_or_train("cnn_hybrid", SABRCalibrationCNN, CNN_KW, loss="hybrid", iv_weight=10.0)
preds[NAME] = predict_params(models[NAME], test["x"], y_tf)

final = pd.DataFrame([summary_row(n, test["params"], p, test, cfg.beta) for n, p in preds.items()]).set_index("method")
display(final); final.to_csv("results/test_summary_all.csv")
fig = plot_training_curves({k: hists[k] for k in ["NN · hybrid loss", "CNN · hybrid loss"]})
savefig(fig, "18_cnn_vs_mlp_curves"); plt.show()
""")

md(r"""
**Results.** The CNN is the **best model on every metric** among those trained with the hybrid loss:

| Model (hybrid loss) | RMSE α | RMSE ρ | RMSE ν | IV RMSE vs clean |
|---|---|---|---|---|
| MLP (baseline architecture) | 0.0018 | 0.148 | 0.145 | 31.8 bp |
| CNN | **0.0016** | **0.135** | **0.122** | **25.5 bp** |

Its validation curve is also smoother and it keeps improving for longer (best epoch about 73 vs about 53 for the MLP).

**Caveat for a fair comparison**: the CNN differs from the MLP in more than the convolutions. It uses **dropout 0.1 instead of 0.2 and no BatchNorm**, and it has roughly four times as many parameters (the checkpoint is about 565 KB vs 129 KB). Section 9 showed that lower dropout and more width each help on their own, so part of the CNN's advantage is probably due to these differences rather than to the convolutions. A clean comparison would match dropout and parameter count.
""")

md(r"""
### 10.3 Multiple maturities / shared features

Our design **already is a single model shared across maturities**: time to maturity $T$ is an input feature, and one network with one set of weights serves every maturity from 3 months to 3 years, instead of one network per maturity. The error-by-$T$ plot in Section 6.5 shows how the model performs across maturities.

A further extension (can be listed as future work in the report): **feed all smiles of the same underlying on the same day together**, have the network output the term structure of parameters $\{(\alpha_k, \rho_k, \nu_k)\}_{k=1}^{n_T}$, and add a regularization term in the loss for smooth variation of the parameters in $T$. This shares information across maturities and could ease the difficulty of identifying $\nu$ at short maturities.

---
## 11. Conclusions and limitations

### Main findings

1. **Speed**: the network calibrates a smile about **25× faster** than LM one at a time on a CPU (0.037 vs 0.93 ms) and about **3,000–4,000× faster** in batch mode. A GPU only helps in batch mode; for single smiles its call overhead makes it no faster than LM.
2. **Robust parameters under noise**: with 25 bp of quote noise, the parameter-loss network estimates ρ and ν **more accurately than LM** (ρ RMSE 0.078 vs 0.186, ν RMSE 0.059 vs 0.073). LM absorbs the noise into ρ and occasionally produces large outliers; the network behaves like a regularised estimator. In the noise sweep, the network's ρ error is almost flat while LM's grows steadily, with a crossover at about 15 bp.
3. **But LM fits smiles better**: LM's IV error against the clean smile is 15 bp versus 32–40 bp for the networks, and the network has an error floor of about 28 bp even on noise-free data.
4. **The loss function determines which kind of accuracy you get**: the parameter MSE gives the best parameters, the IV MSE gives better smiles but lets ν collapse towards the middle of its range. This is the ρ–ν identifiability problem made visible (hourglass-shaped error cloud).
5. **The baseline architecture underfits because of Dropout**: removing it halves the validation IV error (43.5 → 22.1 bp), whereas BatchNorm is essential. The convolutional network (with less dropout) is the best model trained, at 25.5 bp.
6. **The no-arbitrage penalty has little to do here**: the networks already produce fewer arbitrageable parameter sets (0.6–1.5%) than the true labels (1.8%), because they shrink extreme parameters.

### Next steps

* Retrain the MLP with `dropout = 0` and `hidden_dims = (256, 256, 128)` on the full data; the sensitivity analysis suggests the IV error could roughly halve, which would also move the noise crossover with LM to lower noise levels.
* Compare the CNN and MLP at equal dropout and parameter count to isolate the benefit of convolutions.
* Report a robust metric (median absolute error) next to RMSE, since LM's RMSE is driven by a minority of outliers.

### Limitations

* **Labels come from the Hagan approximation**: the network learns the inverse of the Hagan formula, which deviates from the true SABR model by several vol points where $\nu^2 T$ is large, especially at low strikes (Section 1.3). That region lies inside our sampling ranges.
* **Domain shift between synthetic and real data**: real smiles may not follow SABR exactly, and real noise is more complex (non-Gaussian, liquidity-dependent). Out-of-distribution performance must be checked before using real data.
* **Fixed moneyness grid**: real quotes come at irregular strikes and must first be interpolated onto the training grid, which introduces its own error.
* **Unreliable outside the training range**: if parameters or $T$ fall outside the sampled ranges, the network's extrapolation is not guaranteed, whereas LM has no such problem. In practice one should check whether inputs lie inside the training distribution.
* **Fixed $\beta$**: to support different $\beta$ values across markets, $\beta$ could be added as an input feature (not an output) and the network retrained.
""")

# =============================================================================
nb = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for i, (kind, src) in enumerate(cells):
    lines = src.split("\n")
    source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    cell = {"cell_type": kind, "id": f"cell-{i:03d}", "metadata": {}, "source": source}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    nb["cells"].append(cell)

out = sys.argv[1] if len(sys.argv) > 1 else "main.ipynb"
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"wrote {out} with {len(cells)} cells")
