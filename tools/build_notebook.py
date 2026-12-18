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
| 5 | IV-MSE loss (differentiable Hagan formula) |
| 6 | Test-set evaluation: scatter plots, error histograms, IV fits, identifiability |
| 7 | Speed and accuracy vs. Levenberg–Marquardt |
| 8 | Robustness to noise |
| 9 | Hyperparameter sensitivity analysis |
| 10 | Extensions: static no-arbitrage conditions (butterfly, call spread, wings, calendar) and penalties, CNN, multiple maturities |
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
* `RETRAIN = False` loads the trained models from `results/` (any model without a saved checkpoint is trained and saved) and only recomputes the evaluation and figures (a few minutes). Set `RETRAIN = True` to retrain everything from scratch.
* Training everything from scratch (`RETRAIN = True`) took about an hour on an M-series Mac CPU, most of it for the two convolutional networks. Set `RUN_SENSITIVITY = False` to skip the hyperparameter study.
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
from sabr_nn.data import generate_pair_dataset, prepare_pair_splits, pack_pairs
from sabr_nn.model import SABRCalibrationNN, SABRCalibrationCNN, count_parameters
from sabr_nn.train import TrainConfig, train_model, predict_params, time_inference, sensitivity_analysis
from sabr_nn.train import save_checkpoint, load_checkpoint, get_device, accelerator_device, train_pair_model
from sabr_nn.calibrate_lm import calibrate_batch
from sabr_nn.evaluate import summary_row, param_metrics, iv_rmse_per_sample_bp
from sabr_nn.evaluate import butterfly_violation_rate, static_arbitrage_rates, calendar_violation_rate, smile_from_params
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
      f"{100 * butterfly_violation_rate(ds['params'][:20000], ds['F'][:20000], ds['T'][:20000], cfg.beta):.2f}%")
""")

md(r"""
Negative density is **butterfly arbitrage**, one of several static no-arbitrage conditions. Section 10.1 lists all of them, checks each one, and tests penalties for them.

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
## 5. IV-MSE loss

### 5.1 Why define the loss in IV space

The parameter MSE has a fundamental problem: **a large parameter error does not imply a large pricing error**. Because $\rho$ and $\nu$ are only partly identifiable, two fairly different parameter sets can produce almost the same smile. What matters to a trader is how well the smile is fitted, i.e. whether option prices are right.

The second loss **plugs the predicted parameters back into the Hagan formula** and compares in IV space:

$$L_{\text{IV}} = \frac{1}{N M}\sum_{i=1}^N\sum_{j=1}^M \Big(\sigma_{IV}(K_j;\theta_i) - \sigma_{SABR}(K_j;\hat\theta_i)\Big)^2 .$$

Here $\sigma_{IV}(K_j;\theta_i)$ are the **clean** IVs (without noise) generated from the true parameters, measured in vol % in the implementation. This requires the Hagan formula to be **differentiable with respect to the parameters**, so `sabr.py` contains a PyTorch version whose gradients are computed by autograd.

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

""")

md(r"""
### 5.3 Training curves

* Left: each model's train (dashed) and validation (solid) loss on **its own objective**; the dotted vertical line marks the epoch chosen by early stopping. Values of different losses are not directly comparable.
* Right: validation IV RMSE (bp) on a **common scale**, so the two models can be compared.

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
* Because the validation curve is so noisy, **early stopping triggers relatively early**: the parameter-loss model ran about 105 epochs (best epoch about 90), while the IV-loss model stopped after about 57 epochs (best epoch about 42).
* On the common scale, the IV-loss model ends at a slightly lower IV RMSE than the parameter-loss model, as expected, but neither gets close to the noise level.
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
| NN · param loss | **0.0009** | **0.078** | **0.059** | 39.8 bp | 47.8 bp |
| NN · IV loss | 0.0019 | 0.160 | 0.159 | **34.3 bp** | **44.1 bp** |
| (true params) | 0 | 0 | 0 | 0 | 33.5 bp |

* **There is a clear trade-off between parameter accuracy and smile accuracy.** The parameter-loss model has by far the better parameters (ρ and ν errors about half those of the IV-loss model) but the worse smile fit. This is the identifiability problem from Section 1 showing up in the numbers: there are directions in parameter space along which the smile barely changes, and a loss defined on the smile does not care where along those directions it ends up.
* **The "(true params)" row gives the noise floor**: even the true parameters are 33.5 bp away from the noisy quotes. Both networks sit **above** this floor (44–48 bp), so they are **underfitting**, not fitting the noise. The IV error versus the clean smile (34–40 bp) is essentially model error of the network, not noise.
* **α is easy for both models** (relative error 1–2%), because it is pinned down by the ATM level.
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

* **α** lies on the diagonal for both models.
* **Parameter loss**: ρ and ν follow the diagonal well, with visible **shrinkage at the ends of the range**: predictions for ρ near ±0.8 are pulled towards zero, small ν (0.1–0.2) is over-predicted and ν near 0.8 is under-predicted. This is what a network trained with MSE should do: it estimates the conditional mean $E[\theta \mid \text{smile}]$, and near the edges of the prior the conditional mean is pulled inwards.
* **IV loss**: the ν panel is almost **flat**: whatever the true ν, the prediction lands around 0.4–0.5, i.e. close to the middle of the sampling range. This model has essentially stopped trying to identify ν and uses ρ (and α) to fit the smile instead. The IV loss gives very little gradient along the direction in which ν and ρ compensate each other, so ν drifts to wherever it does least damage on average.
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
The **shape** of these clouds is more informative than the signed correlation. For the parameter-loss model the errors form a compact cloud. For the IV-loss model the cloud has an **hourglass** shape: large ν errors (in either direction) come together with large ρ errors (in either direction). Because the pattern is symmetric, the signed correlation is close to zero (0.06 for both models) and does not capture it, which is why the correlation of absolute errors is shown as well (0.54 for the parameter loss, 0.62 for the IV loss). The hourglass is the visual signature of the ρ–ν identifiability problem: once the network gets ν wrong, ρ has to move to compensate in order to keep the smile right.
""")

md(r"""
### 6.5 How errors vary with maturity

At short maturities the effect of $\nu$ on the smile (which scales with $\nu^2 T$) is weak, so **$\nu$ should be harder to identify at short maturities**; at long maturities the error of the Hagan approximation itself grows. RMSE binned by $T$:
""")

code(r"""
NN_NAMES = ["NN · param loss", "NN · IV loss"]   # the two loss options of the project description
MAIN = "NN · param loss"                          # used where a single network is needed (timing, LM initial guess)
fig = plot_error_vs_feature(test["params"], preds[MAIN], test["T"], "T (years)", MAIN)
savefig(fig, "11_error_vs_T"); plt.show()
""")

md(r"""
* **α error** rises from about 0.0008 at one year to 0.0012 at three years. The time-correction term in the Hagan formula, $[1 + (\ldots\alpha^2\ldots + \ldots\rho\nu\alpha\ldots + \ldots\nu^2\ldots)T]$, makes the ATM level depend more on ρ and ν as $T$ grows, so errors in ρ and ν leak into α.
* **ρ error** is roughly flat in T (0.076–0.083).
* **ν error** decreases slowly with maturity (0.062 → 0.056), in line with the expectation that the effect of ν on the smile scales with $\nu^2 T$.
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
nnlm_res = calibrate_batch(K64, lm_split["iv_noisy"], F64, T64, cfg.beta, x0=preds[MAIN][lm_idx])
print(f"  {nnlm_res['time_per_smile_ms']:.2f} ms/smile, mean function evals {nnlm_res['nfev'].mean():.1f}, success rate {nnlm_res['success'].mean():.1%}")
""")

code(r"""
# ----- Timing: NN on CPU / GPU -----
# Both networks have the same architecture, so inference time does not depend on the loss used for training.
timing = {"CPU": time_inference(models[MAIN], test["x"], "cpu")}
acc = accelerator_device()
if acc is not None:
    timing[f"GPU ({acc.type.upper()})"] = time_inference(models[MAIN], test["x"], acc)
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
                       "RMSE (α)": rmse_alpha(preds[MAIN][lm_idx])})
    speed_rows.append({"Method": f"Neural Network ({dev}) · batch", "Time per smile (ms)": t["batch_ms_per_smile"],
                       "RMSE (α)": rmse_alpha(preds[MAIN][lm_idx])})
speed_rows.append({"Method": "NN + LM refinement", "Time per smile (ms)": nnlm_res["time_per_smile_ms"] + timing["CPU"]["single_ms_per_smile"],
                   "RMSE (α)": rmse_alpha(nnlm_res["params"])})
speed = pd.DataFrame(speed_rows).set_index("Method")
speed["Speed-up vs LM"] = speed.loc["Levenberg–Marquardt", "Time per smile (ms)"] / speed["Time per smile (ms)"]
display(speed); speed.to_csv("results/speed_table.csv")
""")

md(r"""
"Single" is the latency of calibrating one smile at a time and is directly comparable to per-smile LM. "Batch" is the cost per smile when the whole test set goes through the network at once, which corresponds to re-calibrating a large book of thousands of smiles at once.

**Results.**

* **LM** needs about 0.90 ms per smile.
* **Network on CPU**: 0.039 ms for a single smile (about **23× faster**) and 0.0002 ms per smile in batch mode (about **4,000× faster**).
* **Network on GPU (MPS)**: in batch mode it is the fastest of all (about 22,000× faster than LM in this run), but for **a single smile it takes 0.29 ms, about seven times longer than on the CPU**. Every GPU call has a fixed launch and synchronisation overhead that dwarfs the actual computation for a network this small; the GPU only pays off when many smiles are processed together. The GPU timings are also the least stable: over four runs of this notebook the batch speed-up ranged from about 4,000× to 22,000× and the single-smile time from 0.26 to 0.88 ms, while the LM and CPU timings stayed within about 10%.
* **NN + LM** brings **no real speed-up** (0.84 ms vs 0.90 ms). The simple heuristic initial guess is already good enough for LM to converge in about a dozen function evaluations, and most of the time per smile is fixed Python and SciPy overhead rather than iterations.

### 7.2 Accuracy comparison (on the same N_LM test samples)
""")

code(r"""
cmp_preds = {"LM": lm_res["params"], **{n: preds[n][lm_idx] for n in NN_NAMES}, "NN + LM": nnlm_res["params"]}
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
| LM | **0.0007** | 0.186 | 0.073 | **15.4 bp** | 29.8 bp |
| NN · param loss | 0.0009 | **0.081** | **0.058** | 40.4 bp | 48.6 bp |
| NN · IV loss | 0.0019 | 0.160 | 0.157 | 34.7 bp | 45.0 bp |
| NN + LM | 0.0007 | 0.185 | 0.073 | 15.4 bp | 29.8 bp |

**How to read this:**

* **The parameter-loss network estimates ρ and ν better than LM**, with less than half of LM's ρ RMSE. LM is better on α and much better on the smile itself.
* **LM fits the noisy quotes more closely than the true parameters do** (29.8 bp vs the 33.5 bp floor). This is exactly what least squares does with 3 parameters and 15 quotes: the expected residual is $\sigma\sqrt{(M-p)/M} = 33.5\sqrt{12/15} \approx 30$ bp. LM therefore absorbs part of the noise into the parameters.
* **Where the noise goes**: α is pinned down by the ATM level, so LM recovers it very well. ρ is the parameter that absorbs the noise. LM's ρ errors are **very concentrated around zero but have heavy tails**: its median absolute ρ error (0.031) is as good as the parameter-loss network's (0.033), but its mean absolute error (0.095 vs 0.053) and RMSE are much worse, because a minority of smiles land far from the truth.
* **The network acts as a regularised estimator.** It has seen many noisy smiles, implicitly learned the parameter prior and the noise structure, and predicts something close to $E[\theta \mid \text{smile}]$. It does not produce LM's large ρ outliers, but it also does not reach LM's precision on well-behaved smiles.
* **NN + LM converges to the same solution as LM**: the least-squares problem has a single dominant minimum that LM finds from either starting point.
* In practice the choice depends on the goal. To **reproduce market quotes** (e.g. pricing exotics consistently with vanillas), use LM. For **stable parameters** that do not jump when a few quotes are noisy (e.g. parameter time series for risk management and hedging), the parameter-loss network has the edge.

---
## 8. Robustness to noise

We keep the trained networks fixed (they were trained with 25 bp noise), evaluate them on test data at different noise levels, and compare with LM. This answers a practical question: **when market data quality deteriorates, which method degrades more?**

With zero noise LM should recover the parameters exactly in theory (the data come from the Hagan formula itself), whereas the network has an inherent approximation error. As the noise grows, the relative advantage may flip.
""")

code(r"""
noise_levels = [0, 10, 25, 50, 100]
n_lm_noise = min(300, N_LM)
rng_noise = np.random.default_rng(SEED + 1)
curves_rho = {n: [] for n in NN_NAMES + ["LM"]}
curves_iv = {n: [] for n in NN_NAMES + ["LM"]}
for nb in noise_levels:
    ivn = add_noise(test["iv_clean"].astype(float), cfg, nb, rng_noise)
    xn = x_scaler.transform(build_features(ivn, test["T"].astype(float), test["F"].astype(float))).astype(np.float32)
    sub = slice(0, n_lm_noise)
    cases = [(n, predict_params(models[n], xn, y_tf), test["params"], test["K"], test["F"], test["T"], test["iv_clean"])
             for n in NN_NAMES]
    p_lm = calibrate_batch(K64[sub], ivn[sub], F64[sub], T64[sub], cfg.beta)["params"]
    cases.append(("LM", p_lm, test["params"][sub], K64[sub], F64[sub], T64[sub], test["iv_clean"][sub]))
    for name, p, pt, k, f, t, iv_ref in cases:
        curves_rho[name].append(np.sqrt(np.mean((p[:, 1] - pt[:, 1]) ** 2)))
        curves_iv[name].append(np.sqrt(np.mean(iv_rmse_per_sample_bp(p, k, f, t, iv_ref, cfg.beta) ** 2)))
    print(f"noise {nb:>3} bp | ρ RMSE: " + ", ".join(f"{n} {curves_rho[n][-1]:.3f}" for n in curves_rho)
          + " | IV RMSE vs clean (bp): " + ", ".join(f"{n} {curves_iv[n][-1]:.1f}" for n in curves_iv))

fig = plot_noise_robustness(noise_levels, curves_rho, "ρ RMSE")
savefig(fig, "14_noise_rho"); plt.show()
fig = plot_noise_robustness(noise_levels, curves_iv, "IV RMSE vs clean smile (bp)")
savefig(fig, "15_noise_iv"); plt.show()
""")

md(r"""
**This is one of the key results of the project.**

| Noise (ATM) | ρ RMSE: LM | param-loss NN | IV-loss NN | IV RMSE vs clean: LM | param-loss NN | IV-loss NN |
|---|---|---|---|---|---|---|
| 0 bp | 0.000 | 0.054 | 0.158 | 0.0 bp | 35.3 bp | 31.3 bp |
| 10 bp | 0.114 | 0.059 | 0.159 | 6.6 bp | 36.0 bp | 31.8 bp |
| 25 bp | 0.202 | 0.078 | 0.160 | 15.9 bp | 39.8 bp | 34.3 bp |
| 50 bp | 0.225 | 0.116 | 0.164 | 29.9 bp | 50.7 bp | 42.0 bp |
| 100 bp | 0.337 | 0.177 | 0.180 | 60.7 bp | 83.4 bp | 65.3 bp |

* **ρ RMSE**: LM recovers ρ exactly without noise, but already at 10 bp its error (0.114) is about twice that of the parameter-loss network (0.059), and the network stays ahead at every higher noise level. The network's error does grow with noise (0.054 → 0.177), but more slowly than LM's. The IV-loss network is almost insensitive to noise (0.158 → 0.180) because its error is dominated by the identifiability problem, not by noise; it overtakes LM only from about 25 bp.
* **IV RMSE vs the clean smile**: LM is the most accurate at every noise level. Both networks have a **floor of 31–35 bp** even without noise, which is their own approximation error. At 100 bp the IV-loss network (65 bp) is close to LM (61 bp), while the parameter-loss network (83 bp) is clearly worse.
* **Interpretation**: the networks trade smile accuracy for robust parameters. An exact solver is unbeatable on clean data; with noisy quotes the parameter-loss network gives the most reliable ρ and ν.
""")

# =============================================================================
md(r"""
---
## 9. Hyperparameter sensitivity analysis

We use a **one-at-a-time** design: starting from the baseline architecture, we change one hyperparameter at a time, keep the others fixed, and look at the validation metrics. This is much cheaper than a full grid search and makes the role of each hyperparameter easier to interpret.

To save time we use 50k training samples, at most 60 epochs, patience 8, and the parameter loss throughout. The conclusions are **relative**; the final models are still trained on the full data.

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
sens_path = "results/sensitivity_param.csv"
if RUN_SENSITIVITY and (RETRAIN or not os.path.exists(sens_path)):
    variations = {
        "hidden_dims": [(64, 64), (128, 128, 64), (256, 256, 128), (256, 256, 256, 128)],
        "dropout": [0.0, 0.1, 0.2, 0.3],
        "batchnorm": [True, False],
        "activation": ["relu", "silu", "tanh"],
        "lr": [3e-4, 1e-3, 3e-3],
        "batch_size": [256, 512, 2048],
    }
    base_cfg = TrainConfig(loss="param", max_epochs=60, patience=8, lr_patience=3, seed=SEED)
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
**Results** (best validation values; baseline = (128,128,64), dropout 0.2, BatchNorm, ReLU, lr 1e-3, batch 512):

| Change from baseline | Val param MSE | Val IV RMSE |
|---|---|---|
| *baseline* | 0.0614 | 46.9 bp |
| hidden_dims = (64, 64) | 0.0629 | 57.2 bp |
| hidden_dims = (256, 256, 128) | **0.0603** | 33.0 bp |
| hidden_dims = (256, 256, 256, 128) | 0.0606 | 37.0 bp |
| dropout = 0 | 0.0610 | **31.6 bp** |
| dropout = 0.1 / 0.3 | 0.0607 / 0.0625 | 34.8 / 57.9 bp |
| batchnorm = False | 0.0617 | 56.4 bp |
| activation = silu / tanh | 0.0615 / 0.0610 | 46.6 / 47.7 bp |
| lr = 3e-4 / 3e-3 | 0.0621 / 0.0608 | 46.2 / 45.6 bp |
| batch_size = 256 / 2048 | 0.0626 / 0.0617 | 50.6 / 48.2 bp |

* **The parameter MSE (the training objective) barely moves**: all runs lie between 0.060 and 0.063, a spread of about 4%. The hyperparameters have almost no effect on how well ρ and ν are recovered. A plausible reading is that parameter accuracy is limited by the information in a noisy 15-point smile rather than by the network; this was not tested directly.
* **The smile error moves a lot**, from 32 to 58 bp.
* **Network size**: width helps the smile fit (57.2 → 46.9 → 33.0 bp going from 6k to 28k to 105k parameters), while a fourth layer does not (37.0 bp).
* **Dropout hurts the smile fit monotonically** (31.6 bp without it, 57.9 bp at 0.3). With this much data there is little overfitting to prevent.
* **BatchNorm helps the smile fit** (56.4 bp without it).
* Activation and learning rate change the results by about 1 bp, batch size by a few bp.
* **Caveat**: each configuration is trained once and the validation IV RMSE is noisy from epoch to epoch (Section 5.3), so differences of a few bp are within run-to-run noise.

> **Recommendation**: removing dropout and using `hidden_dims = (256, 256, 128)` should improve the smile fit at no cost in parameter accuracy. This configuration has not been trained on the full data.
""")

md(r"""
---
## 10. Extensions

### 10.1 Static no-arbitrage conditions

A calibrated smile is only usable if the option prices it implies cannot be combined into a riskless profit. "No arbitrage" is a **set** of conditions, not a single one. For undiscounted call prices $C(K, T)$ on a forward $F$, with total implied variance $w(K, T) = \sigma_{\text{imp}}(K, T)^2\, T$:

| Condition | Requirement | Trade that exploits a violation | Needs |
|---|---|---|---|
| **Butterfly** | $\partial^2 C / \partial K^2 \ge 0$ (the risk-neutral density is non-negative) | butterfly spread with negative cost | one smile |
| **Call spread** | $-1 \le \partial C / \partial K \le 0$ | vertical spread with negative cost, or worth more than its maximum payoff | one smile |
| **Price bounds** | $(F - K)^+ \le C \le F$ | the option against the forward | one smile |
| **Wing growth** (Lee, 2004) | $w(K, T) < 2\,\lvert \ln(K/F) \rvert$ as $K \to 0$ or $\infty$ | implied by the above at extreme strikes | one smile |
| **Calendar** | $w(K, T_1) \le w(K, T_2)$ for $T_1 < T_2$ | calendar spread with negative cost | two maturities |

Two remarks on what can go wrong in our setting:

* The network outputs SABR parameters and prices come from the Hagan formula through Black's formula. Any finite, positive implied volatility gives a Black price inside the price bounds, so **that condition holds by construction**; we only report whether the implied volatility is finite and positive.
* The first four conditions concern **one smile**. The calendar condition links **two maturities**, and our network calibrates every maturity independently, so nothing in the architecture enforces it.

#### (a) Conditions for a single maturity

Checked on a wide strike range, $K/F \in [0.2, 3]$ (the training grid is $[0.7, 1.3]$); the wing condition is checked at $K/F \in \{0.02, 0.05, 20, 50\}$. Entries are the percentage of calibrated parameter sets that violate each condition. The row for the true parameters shows how often the Hagan formula itself is at fault.
""")

code(r"""
arb_sets = {"(true params)": (test["params"], slice(None)), "LM": (lm_res["params"], lm_idx)}
arb_sets.update({n: (preds[n], slice(None)) for n in NN_NAMES})

def static_table(sets):
    rows = {n: static_arbitrage_rates(p, test["F"][i].astype(float), test["T"][i].astype(float), cfg.beta)
            for n, (p, i) in sets.items()}
    return pd.DataFrame(rows).T.astype(float).round(2)

display(static_table(arb_sets))
""")

md(r"""
#### (b) Calendar arbitrage: two maturities

The calendar condition cannot be checked on one smile. We therefore build **pairs**: the same underlying and the same true SABR parameters, quoted at two maturities $T_1 < T_2$, each with its own independent noise, and **each calibrated separately**, exactly as a desk would calibrate two expiries. A pair violates the condition if $w(K, T_2) < w(K, T_1)$ at any of the 15 quoted strikes.

The true parameters never violate it here (same parameters, longer maturity), so every violation below is created by the calibration reacting to noise. The closer the two maturities, the smaller the true gap in total variance and the easier it is for noise to reverse the order, so we test gaps of one and three months. The row "noisy quotes" applies the same test directly to the raw quotes without any model.
""")

code(r"""
def calendar_table(nets, gaps=(1 / 12, 0.25), n_pairs=20000, n_lm=1000, refs=True):
    # Percent of maturity pairs with calendar arbitrage, for each calibration method and maturity gap
    out = {}
    for gap in gaps:
        pr = generate_pair_dataset(n_pairs, cfg, seed=SEED + 100, gap_range=(gap, gap))
        pk = pack_pairs(pr, x_scaler, y_tf)
        F_, T1_, T2_ = pr["F"], pr["T1"], pr["T2"]
        col = {}
        if refs:
            col["(true params)"] = calendar_violation_rate(pr["params"], pr["params"], T1_, T2_, F_, cfg.beta, cfg.moneyness)
            w1, w2 = pr["iv1_noisy"] ** 2 * T1_[:, None], pr["iv2_noisy"] ** 2 * T2_[:, None]
            col["noisy quotes (no model)"] = 100 * float((w2 < w1).any(1).mean())
            s = slice(0, n_lm)
            lm1 = calibrate_batch(pr["K"][s], pr["iv1_noisy"][s], F_[s], T1_[s], cfg.beta)["params"]
            lm2 = calibrate_batch(pr["K"][s], pr["iv2_noisy"][s], F_[s], T2_[s], cfg.beta)["params"]
            col[f"LM ({n_lm} pairs)"] = calendar_violation_rate(lm1, lm2, T1_[s], T2_[s], F_[s], cfg.beta, cfg.moneyness)
        for n, m in nets.items():
            p1, p2 = predict_params(m, pk["x1"], y_tf), predict_params(m, pk["x2"], y_tf)
            col[n] = calendar_violation_rate(p1, p2, T1_, T2_, F_, cfg.beta, cfg.moneyness)
        out[f"gap {round(12 * gap)}m: calendar violations %"] = col
    return pd.DataFrame(out).astype(float).round(2)

cal_base = calendar_table({n: models[n] for n in NN_NAMES})
display(cal_base)
""")

md(r"""
#### (c) Penalties in the loss (physics-informed training)

Two penalties are tested, one for each kind of condition.

**Static penalty for one maturity (butterfly + call spread).** Call prices are rebuilt from the predicted parameters on 120 strikes with $K/F \in [0.2, 3]$ and the loss becomes

$$\mathcal{L} = \mathcal{L}_{\text{IV}} + \lambda_{\text{static}} \Big( \underbrace{\text{mean}\big[\max(0, -F\,\partial_{KK} C)\big]}_{\text{butterfly}} + \underbrace{\text{mean}\big[\max(0, \partial_K C) + \max(0, -1 - \partial_K C)\big]}_{\text{call spread}} \Big), \qquad \lambda_{\text{static}} = 1 .$$

**Calendar penalty for two maturities.** The network is trained on pairs of smiles $(T_1 < T_2)$ that share their true parameters. It is applied to each smile separately, and the loss adds the relative amount by which total variance decreases:

$$\mathcal{L} = \tfrac12\big(\mathcal{L}(T_1) + \mathcal{L}(T_2)\big) + \lambda_{\text{cal}}\; \text{mean}\!\left[\frac{\max\big(0,\; w(K, T_1) - w(K, T_2)\big)}{w(K, T_1)}\right].$$

The pairs have gaps $T_2 - T_1 \sim U[2\text{ weeks}, 3\text{ months}]$, where violations actually occur. Training on pairs changes the training data as well as the loss, so the penalised networks are compared with a **control trained on the same pairs with $\lambda_{\text{cal}} = 0$**; the difference isolates the penalty.

The penalty term is small in absolute size (of order $10^{-5}$ for the unpenalised networks), so the weight has to be large to matter, and there is no natural scale for it. We therefore train a **sweep $\lambda_{\text{cal}} \in \{1, 10, 100, 1000\}$** for each of the two losses and look at the trade-off between calendar violations and accuracy.
""")

code(r"""
# Static penalty (single maturity): butterfly + call spread
NAME = "NN · IV + static penalty"
models[NAME], hists[NAME] = get_or_train("nn_iv_static", SABRCalibrationNN, MLP_KW, loss="iv", arb_weight=1.0)
preds[NAME] = predict_params(models[NAME], test["x"], y_tf)

# Calendar penalty: train on maturity pairs, sweeping the penalty weight (0 = control)
CAL_WEIGHTS = [0, 1, 10, 100, 1000]
pairs = generate_pair_dataset(100_000, cfg, seed=SEED + 1)
pair_splits = prepare_pair_splits(pairs, x_scaler, y_tf, seed=SEED)
print("pairs train / val / test:", *(len(pair_splits[k]["F"]) for k in ("train", "val", "test")))

def get_or_train_pair(name, loss, cal_weight):
    path = f"results/{name}.pt"
    if not RETRAIN and os.path.exists(path):
        m, h = load_checkpoint(path, SABRCalibrationNN)
        print(f"[{name}] loaded (best epoch {h['best_epoch']})")
        return m, h
    torch.manual_seed(SEED)
    m = SABRCalibrationNN(**MLP_KW)
    t0 = time.perf_counter()
    m, h = train_pair_model(m, pair_splits, y_tf, cfg.beta, TrainConfig(seed=SEED, loss=loss, verbose=0),
                            cal_weight=float(cal_weight))
    h["train_time_s"] = time.perf_counter() - t0
    print(f"[{name}] trained in {h['train_time_s']:.0f}s, best epoch {h['best_epoch']}, "
          f"val calendar violations {h['val_calendar_%'][h['best_epoch'] - 1]:.2f}%")
    save_checkpoint(path, m, MLP_KW, h)
    return m.cpu().eval(), h

# (display name, checkpoint name, loss, lambda_cal); the lambda = 0 checkpoints are the controls
PAIR_MODELS = [(f"NN · {lab}, pairs, λ_cal={w}", f"nn_{loss}_pairs" if w == 0 else f"nn_{loss}_cal{w}", loss, w)
               for loss, lab in (("param", "param"), ("iv", "IV")) for w in CAL_WEIGHTS]
for NAME, fname, loss, cw in PAIR_MODELS:
    models[NAME], hists[NAME] = get_or_train_pair(fname, loss, cw)
    preds[NAME] = predict_params(models[NAME], test["x"], y_tf)
""")

code(r"""
# Everything in one table: accuracy on the usual test set, static conditions, calendar condition
ARB_NAMES = NN_NAMES + ["NN · IV + static penalty"] + [n for n, *_ in PAIR_MODELS]
acc = pd.DataFrame([summary_row(n, test["params"], preds[n], test, cfg.beta) for n in ARB_NAMES]).set_index("method")
stat = static_table({n: (preds[n], slice(None)) for n in ARB_NAMES})
cal_all = pd.concat([cal_base.loc[[i for i in cal_base.index if i not in NN_NAMES]],
                     calendar_table({n: models[n] for n in ARB_NAMES}, refs=False)])
arb_cmp = (acc[["RMSE_rho", "RMSE_nu", "alpha_MAPE_%", "IV_RMSE_vs_clean_bp"]]
           .join(stat[["butterfly_%", "call_spread_%", "wing_%"]]).join(cal_all.loc[ARB_NAMES]))
arb_cmp.round(3).to_csv("results/arbitrage_table.csv")
cal_all.to_csv("results/calendar_table.csv")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    display(arb_cmp.round(3))
""")

code(r"""
# Trade-off of the calendar penalty: violations (1-month gap) against smile error, one line per loss
col_cal = [c for c in arb_cmp.columns if c.startswith("gap 1m")][0]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, ycol, ylab in ((axes[0], "IV_RMSE_vs_clean_bp", "IV RMSE vs clean smile (bp, log scale)"),
                       (axes[1], "RMSE_rho", "RMSE of ρ")):
    for k, (loss, lab) in enumerate((("param", "parameter loss"), ("iv", "IV loss"))):
        names = [n for n, _, l, _ in PAIR_MODELS if l == loss]
        ax.plot(arb_cmp.loc[names, col_cal], arb_cmp.loc[names, ycol], "o-", lw=2, ms=8, color=PALETTE[k],
                markeredgecolor="white", label=lab)
        for n, w in zip(names, CAL_WEIGHTS):
            ax.annotate(f"λ={w}", (arb_cmp.loc[n, col_cal], arb_cmp.loc[n, ycol]), textcoords="offset points",
                        xytext=(6, 6), fontsize=8)
    ax.axvline(cal_all.loc[[i for i in cal_all.index if i.startswith("LM")][0], col_cal], color="gray", ls="--", lw=1,
               label="LM (violations only)")
    ax.set_xlabel("calendar violations, 1-month gap (%)"); ax.set_ylabel(ylab); ax.legend()
axes[0].set_yscale("log")
fig.suptitle("Calendar penalty: fewer violations against accuracy, as the weight λ_cal grows")
savefig(fig, "19_calendar_tradeoff"); plt.show()
""")

md(r"""
**Results for the single-maturity conditions.**

* **Call spread: no violations at all**, for the true parameters, LM and every network. **Wing condition:** rare (0.33% for the true parameters, 0.4% for LM, 0.26% and 0.02% for the two networks). The only single-maturity condition that fails at a material rate is the **butterfly** condition: 1.82% for the true parameters, 3.0% for LM, 1.50% for the parameter-loss network and 0.59% for the IV-loss network.
* The true parameters violate the butterfly condition more often than either network. These violations come from the Hagan approximation at extreme parameters (large $\nu^2 T$), and the networks shrink extreme parameters towards the middle of the range.
* **The static penalty has no measurable effect**: butterfly violations 0.59% without it and 0.58% with it, and the same accuracy within the variation between two training runs (IV RMSE 34.3 vs 33.3 bp). Only $\lambda_{\text{static}} = 1$ was tested.

**Results for the calendar condition (no penalty).**

* The true parameters never violate it, so every violation is caused by noise. The raw noisy quotes violate it in **41.6%** of pairs one month apart and 2.3% of pairs three months apart.
* Any calibration removes most of this: LM 4.7%, parameter-loss network 6.4%, IV-loss network 3.0% at one month; all at or below 0.12% at three months. Calibrating each maturity separately, the networks are in the same range as LM.

**Results for the calendar penalty** (violations for pairs one month apart; $\lambda_{\text{cal}} = 0$ is the control):

| $\lambda_{\text{cal}}$ | Param loss: violations | IV RMSE | $\alpha$ rel. error | IV loss: violations | IV RMSE | butterfly |
|---|---|---|---|---|---|---|
| 0 | 6.65% | 43 bp | 1.1% | 3.20% | 36 bp | 0.61% |
| 1 | 6.06% | 81 bp | 1.6% | 3.32% | 35 bp | 0.64% |
| 10 | 5.74% | 265 bp | 5.5% | 2.64% | 40 bp | 0.62% |
| 100 | 5.46% | 593 bp | 14.1% | 2.26% | 47 bp | 1.63% |
| 1000 | 2.38% | 948 bp | 26.5% | 0.36% | 141 bp | 5.30% |

* **The controls match the networks trained on single smiles** (ρ RMSE 0.078 and 0.155, calendar violations 6.65% and 3.20% against 6.4% and 3.0%), so the differences below come from the penalty and not from the change of training data.
* **With the parameter loss the penalty mostly does harm.** Up to $\lambda_{\text{cal}} = 100$ the violations fall only from 6.65% to 5.46%, while the smile error grows from 43 to 593 bp and the relative error of $\alpha$ from 1% to 14%. Even the smallest weight nearly doubles the smile error.
* **With the IV loss there is a real but expensive trade-off.** $\lambda_{\text{cal}} = 10$ lowers the violations from 3.2% to 2.6% for 4 bp of smile error. Bringing them down to 0.4% costs a smile error of 141 bp, roughly doubles the ρ and ν errors, and raises the butterfly violations from 0.6% to 5.3%: one condition is traded for another.
* **No weight reduces the violations substantially without a clear loss of accuracy.** At a three-month gap all networks are already at or below 0.12%, so there is nothing for the penalty to fix.

**Interpretation.** The violations are caused by the independent noise in the two smiles, and the network sees one smile at a time. It cannot make its two estimates agree with each other, because it never observes the other maturity. The only way it can satisfy the penalty is to distort its output systematically as a function of $T$ so that total variance is pushed apart, which is consistent with the steadily growing bias in $\alpha$. This explanation was not tested separately. It suggests that a penalty in the loss is the wrong place to enforce the calendar condition for a network that calibrates each maturity on its own; the natural fix is to **calibrate all maturities of an underlying jointly** (Section 10.3).
""")

md(r"""
### 10.2 Convolutional network

The 15 implied volatilities are an ordered sequence in strike, so a 1-D convolution can look at local shape (level, slope, curvature) before the dense layers. To compare like with like, the CNN is trained with each of the two losses.
""")

code(r"""
CNN_KW = dict(n_strikes=N_STRIKES, n_scalar=INPUT_DIM - N_STRIKES, channels=(32, 64), kernel_size=3,
              head_dims=(128, 64), dropout=0.1)
print("CNN trainable parameters:", count_parameters(SABRCalibrationCNN(**CNN_KW)))
# Train the CNN with each of the two losses, so it can be compared like-for-like with the MLP
for NAME, fname, loss in [("CNN · param loss", "cnn_param", "param"), ("CNN · IV loss", "cnn_iv", "iv")]:
    models[NAME], hists[NAME] = get_or_train(fname, SABRCalibrationCNN, CNN_KW, loss=loss)
    preds[NAME] = predict_params(models[NAME], test["x"], y_tf)

final = pd.DataFrame([summary_row(n, test["params"], p, test, cfg.beta) for n, p in preds.items()]).set_index("method")
display(final); final.to_csv("results/test_summary_all.csv")
display(final.loc[["NN · param loss", "CNN · param loss", "NN · IV loss", "CNN · IV loss"],
                  ["RMSE_alpha", "RMSE_rho", "RMSE_nu", "IV_RMSE_vs_clean_bp"]])
fig = plot_training_curves({k: hists[k] for k in ["NN · param loss", "CNN · param loss", "NN · IV loss", "CNN · IV loss"]})
savefig(fig, "18_cnn_vs_mlp_curves"); plt.show()
""")

md(r"""
**Results** (test set):

| Loss | Model | RMSE α | RMSE ρ | RMSE ν | IV RMSE vs clean |
|---|---|---|---|---|---|
| Parameter | MLP | 0.0009 | 0.078 | 0.059 | 39.8 bp |
| Parameter | CNN | 0.0009 | 0.078 | 0.059 | 38.2 bp |
| IV | MLP | 0.0019 | 0.160 | 0.159 | 34.3 bp |
| IV | CNN | **0.0017** | **0.148** | **0.139** | **26.7 bp** |

* **With the parameter loss the CNN brings no improvement**: the ρ and ν errors are the same to three decimals, and the smile error is 1.6 bp lower.
* **With the IV loss the CNN is clearly better**: the smile error falls from 34.3 to 26.7 bp (the best of all networks), and the ρ and ν errors fall by 7% and 12%.
* This matches Section 9: parameter accuracy under the parameter loss does not respond to more capacity, whereas the smile fit does.

**Caveat for a fair comparison**: the CNN differs from the MLP in more than the convolutions. It uses **dropout 0.1 instead of 0.2 and no BatchNorm**, and it has about five times as many parameters (138,051 vs 27,907). Section 9 showed that less dropout and more width improve the smile fit on their own, so the gain cannot be attributed to the convolutions. The CNN is also much slower to train (about 14 and 19 minutes vs about one minute on a CPU).
""")

md(r"""
### 10.3 Multiple maturities / shared features

Our design **already is a single model shared across maturities**: time to maturity $T$ is an input feature, and one network with one set of weights serves every maturity from 3 months to 3 years, instead of one network per maturity. The error-by-$T$ plot in Section 6.5 shows how the model performs across maturities.

A further extension (can be listed as future work in the report): **feed all smiles of the same underlying on the same day together**, have the network output the term structure of parameters $\{(\alpha_k, \rho_k, \nu_k)\}_{k=1}^{n_T}$, and add a regularization term in the loss for smooth variation of the parameters in $T$. This shares information across maturities and could ease the difficulty of identifying $\nu$ at short maturities.

---
## 11. Conclusions and limitations

### Main findings

1. **Speed**: the network calibrates a smile about **23× faster** than LM one at a time on a CPU and thousands of times faster in batch mode. A GPU only helps in batch mode; for single smiles its call overhead makes it about seven times slower than the CPU.
2. **Robust parameters under noise**: with 25 bp of quote noise, the parameter-loss network estimates ρ and ν **more accurately than LM** (ρ RMSE 0.078 vs 0.186, ν RMSE 0.059 vs 0.073). LM absorbs the noise into ρ and occasionally produces large outliers; the network behaves like a regularised estimator. In the noise sweep the parameter-loss network has the lower ρ error at every noise level from 10 bp upwards.
3. **But LM fits smiles better**: LM's IV error against the clean smile is 15 bp versus 34–40 bp for the networks, which keep an error of 31–35 bp even on noise-free data.
4. **The loss function determines which kind of accuracy you get**: the parameter MSE gives the best parameters, the IV MSE gives a somewhat better smile fit but lets ν collapse towards the middle of its range. This is the ρ–ν identifiability problem made visible (hourglass-shaped error cloud).
5. **Architecture**: under the parameter loss, parameter accuracy is almost insensitive to the hyperparameters (validation MSE 0.060–0.063), while the smile fit improves without Dropout and with wider layers. A CNN brings no gain under the parameter loss and a clear gain under the IV loss (26.7 vs 34.3 bp), although that comparison is confounded.
6. **No-arbitrage**: of the static conditions, the call-spread condition is never violated and the wing condition rarely; the ones that fail are the **butterfly** condition (0.6–1.5% for the networks, 3.0% for LM, 1.8% for the true parameters, which points to the Hagan formula) and, for close maturities, the **calendar** condition (3–6% for the networks and 4.7% for LM at a one-month gap, against 42% for the raw noisy quotes). **Penalties in the loss did not help**: the static penalty had no measurable effect, and the calendar penalty lowers the violations only by distorting the fit.

### Next steps

* Train the configuration recommended by the sensitivity analysis on the full data.
* Compare the CNN and MLP at equal dropout and parameter count to isolate the benefit of convolutions.
* Repeat the experiments over several seeds and report confidence intervals.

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
