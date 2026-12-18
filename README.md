# Deep Learning Calibration of the SABR Model

**Learning the inverse map from implied-volatility smiles to SABR parameters, and what it costs in accuracy, identifiability and robustness compared with Levenberg–Marquardt.**

Zizhe Zhou

---

## Abstract

Calibrating a stochastic volatility model means solving a nonlinear least-squares problem for every smile, every time the market moves. We study the alternative of learning the inverse map directly: a neural network takes an observed implied-volatility smile and returns the SABR parameters $(\alpha, \rho, \nu)$ in a single forward pass. Networks are trained on 200,000 synthetic smiles generated with the Hagan et al. (2002) approximation and perturbed with strike-dependent quote noise. Two loss functions are compared, a parameter MSE and an implied-volatility MSE through a differentiable Hagan formula, and both are benchmarked against per-smile Levenberg–Marquardt (LM) calibration.

The network calibrates a smile **23× faster than LM one at a time and about 4,000× faster in batch**. Under 25 bp of quote noise, the network trained on parameter MSE estimates the correlation $\rho$ with less than half of LM's error (RMSE 0.078 vs. 0.186), and it keeps this advantage at every noise level from 10 bp upwards. LM, however, reproduces the smile itself more accurately (15 bp vs. 34–40 bp), and the networks retain an error of 31–35 bp even on noise-free data. The choice of loss decides which kind of accuracy is obtained: the IV loss fits smiles somewhat better but lets $\nu$ collapse towards the middle of its range, a direct manifestation of the $\rho$–$\nu$ identifiability problem. In a hyperparameter study, parameter accuracy is almost insensitive to the architecture, while the smile fit improves by a third without Dropout or with wider layers. All static no-arbitrage conditions are checked: butterfly and calendar arbitrage occur in a few percent of calibrations, for the networks and for LM alike, and penalty terms in the loss do not remove them without damaging the fit.

---

## Key results

Test set: 30,000 held-out smiles, 25 bp ATM quote noise. LM benchmark on the first 1,000 test smiles.

| Method | RMSE α | RMSE ρ | RMSE ν | MAE ρ | MAE ν | IV RMSE vs. clean smile | Time per smile |
|---|---|---|---|---|---|---|---|
| Levenberg–Marquardt | **0.0007** | 0.186 | 0.073 | 0.095 | 0.053 | **15.4 bp** | 0.90 ms |
| NN · parameter loss | 0.0009 | **0.078** | **0.059** | **0.053** | **0.045** | 39.8 bp | 0.039 ms single, 0.0002 ms batch (CPU) |
| NN · IV loss | 0.0019 | 0.160 | 0.159 | 0.111 | 0.133 | 34.3 bp | ″ |
| CNN · parameter loss | 0.0009 | 0.078 | 0.059 | 0.053 | 0.044 | 38.2 bp | — |
| CNN · IV loss | 0.0017 | 0.148 | 0.139 | 0.101 | 0.111 | 26.7 bp | — |
| *(true parameters)* | 0 | 0 | 0 | 0 | 0 | 0 | — |

The noise floor, i.e. the distance between the true smile and the noisy quotes, is 33.5 bp.

<p align="center">
  <img src="figures/14_noise_rho.png" width="48%">
  <img src="figures/15_noise_iv.png" width="48%">
</p>

*Left: error in ρ as a function of quote noise. From 10 bp of noise upwards the parameter-loss network is more accurate than LM. Right: error against the clean smile. LM stays more accurate at every noise level tested, while the networks have an approximation floor of 31–35 bp.*

---

## 1. Motivation and related work

The SABR model (Hagan et al., 2002) is the market standard for interest-rate and FX volatility smiles. Each expiry of each underlying is calibrated separately, and books are re-calibrated intraday, so the number of nonlinear least-squares problems solved per day is large. Optimisers such as Levenberg–Marquardt also return parameters that can jump between neighbouring calibrations when quotes are noisy.

Neural networks have been proposed to move the cost of calibration offline. **Hernandez (2017)** trained a network to map market quotes directly to model parameters (the *inverse map*, the approach taken here). **Horvath, Muguruza & Tomas (2021)** argued for the opposite, two-step approach: learn the forward pricing map with a network, then calibrate with a classical optimiser. **McGhee (2018)** built a neural representation of SABR prices that goes beyond the Hagan approximation. This project studies the inverse-map approach for SABR in detail, focusing on three questions that are often left implicit:

1. **Which accuracy does the network deliver?** It can be accurate in the parameters or in the smile, and the two do not coincide.
2. **How does it behave under quote noise** compared with an exact optimiser?
3. **Which architectural choices matter?** The baseline is compared against several variants in a one-at-a-time sensitivity study.

## 2. Method

### 2.1 Model

$$dF_t = \sigma_t F_t^{\beta}\,dW^1_t,\qquad d\sigma_t = \nu\,\sigma_t\,dW^2_t,\qquad d\langle W^1,W^2\rangle_t=\rho\,dt,\qquad \sigma_0=\alpha.$$

$\beta = 0.5$ is fixed, following market practice for rates. Implied volatilities are computed with the Hagan et al. (2002) lognormal expansion, implemented in NumPy and as a **fully differentiable PyTorch function**. Two details make the PyTorch version usable as a loss:

* **At the money**, $z/x(z)$ is replaced by its Taylor expansion. The argument is first substituted with a safe value, because `torch.where` differentiates both branches and would otherwise propagate NaN gradients from 0/0.
* **Deep out of the money**, $\sqrt{1-2\rho z+z^2}+z-\rho$ suffers catastrophic cancellation. It is rewritten using $(s+w)(s-w)=1-\rho^2$ with $w=z-\rho$.

Gradients are verified with `torch.autograd.gradcheck`, including an exactly at-the-money strike.

**Validation against Monte Carlo** (`figures/02_mc_check.png`). For moderate parameters ($T=1$, $\nu=0.5$) the Hagan formula and a 200k-path Monte Carlo simulation agree closely: within a few bp near the money and about 30 bp at $K/F=0.7$. For stressed parameters ($T=3$, $\nu=0.8$, $\rho=-0.6$), Hagan overstates implied volatility by about **5 vol points at $K/F=0.7$** and about 2.5 vol points at the money. This regime lies inside the training distribution, which bounds what any network trained on Hagan labels can achieve in the model sense (Section 4).

### 2.2 Data

| Variable | Distribution | Comment |
|---|---|---|
| Forward $F$ | $U[2\%, 6\%]$ | |
| Maturity $T$ | $U[0.25, 3]$ years | network input |
| ATM vol $\sigma_{ATM}$ | $U[15\%, 50\%]$ | $\alpha$ is backed out from $\sigma_{ATM}$, so that smile levels are realistic |
| $\rho$ | $U[-0.8, 0.8]$ | |
| $\nu$ | $U[0.1, 0.8]$ | |

* **Inputs**: implied vols at 15 strikes $K/F\in[0.7,1.3]$, plus $T$ and $\log F$, standardised on the training set.
* **Quote noise**: Gaussian with standard deviation $25\,\text{bp}\times(1+2|\ln K/F|)$, i.e. larger in the wings.
* **Filtering**: samples are discarded when the Breeden–Litzenberger risk-neutral density is negative.
* **Split**: 200,000 smiles, 70/15/15 train/validation/test.

### 2.3 Networks and losses

**Target parametrisation.** The network predicts $y=\text{standardise}(\log\alpha,\ \operatorname{atanh}\rho,\ \log\nu)$ through an unconstrained linear output layer. The inverse transform guarantees valid parameters ($\alpha,\nu>0$, $|\rho|<1$) without clipping, so predicted parameters can always be fed back into the pricing formula.

**Architectures.**

* **Baseline MLP**: $17 \to 128 \to 128 \to 64 \to 3$; each hidden block is Linear → ReLU → BatchNorm → Dropout(0.2); about 30k parameters.
* **CNN**: two 1-D convolutional layers over the strike dimension, concatenated with $(T,\log F)$, followed by an MLP head.

**Losses.** One network is trained with each of the two losses:

| Loss | Definition |
|---|---|
| Parameter | MSE in $y$-space |
| IV | $\frac{1}{NM}\sum_{i,j}\big(\sigma_{\text{Hagan}}(K_j;\theta_i)-\sigma_{\text{Hagan}}(K_j;\hat\theta_i)\big)^2$ against the *clean* smile, backpropagated through the differentiable Hagan formula |
| + static penalty (extension) | IV + $\lambda\cdot\text{mean}\big[\max(0,-F\,\partial_{KK}\hat C)+\max(0,\partial_K\hat C)+\max(0,-1-\partial_K\hat C)\big]$: butterfly and call-spread violations of the *predicted* smile on $K/F\in[0.2,3]$, far beyond the input grid |
| + calendar penalty (extension) | trained on pairs of smiles at maturities $T_1<T_2$: $\tfrac12\big(L(T_1)+L(T_2)\big)+\lambda_{\text{cal}}\cdot\text{mean}\big[\max(0,\hat w(T_1)-\hat w(T_2))/\hat w(T_1)\big]$ with total variance $w=\sigma^2T$ |

**Training.** Adam (learning rate $10^{-3}$, batch size 512), ReduceLROnPlateau, early stopping on validation loss (patience 15), gradient clipping.

**Benchmark.** `scipy.optimize.least_squares(method="lm")` on each noisy smile. It is solved in the same unconstrained parameter space, starting from a heuristic initial guess: $\alpha$ from the ATM level, $\rho=0$, $\nu=0.5$.

## 3. Results

All numbers refer to a single training run (seed 42) on an Apple Silicon laptop.

### 3.1 Parameter accuracy versus smile accuracy

<p align="center"><img src="figures/07_true_vs_pred.png" width="80%"></p>

The two losses give opposite rankings:

* The **parameter-loss** network recovers $\rho$ and $\nu$ best, better than LM on both RMSE and MAE, but fits the smile worst.
* The **IV-loss** network fits the smile somewhat better (34.3 vs. 39.8 bp), but its $\nu$ predictions collapse to roughly 0.4–0.5 regardless of the true value (flat panel in the figure) and its $\rho$ and $\nu$ errors are two to three times larger. A smile-space loss provides almost no gradient along directions in parameter space that leave the smile unchanged, so $\nu$ settles wherever it does the least damage on average.
* **Both networks sit above the noise floor** (44–48 bp against the noisy quotes vs. 33.5 bp for the true parameters). They are therefore underfitting, not fitting the noise.
* **Shrinkage at the edges of the prior.** In the parameter-loss model, extreme $\rho$ values are pulled towards zero, small $\nu$ is over-predicted and large $\nu$ is under-predicted. This is the expected behaviour of an estimator of $E[\theta\mid\text{smile}]$.

For this problem the parameter loss is the better choice overall: the IV loss gains little on the smile and loses a lot on the parameters.

### 3.2 The ρ–ν identifiability problem

<p align="center"><img src="figures/10_rho_nu_tradeoff.png" width="70%"></p>

For the parameter-loss network, the errors in $\rho$ and $\nu$ form a compact cloud. For the IV-loss network the cloud is **hourglass-shaped**: a large $\nu$ error in either direction comes with a large $\rho$ error in either direction. Because the pattern is symmetric, the signed correlation of the errors is close to zero (0.06 for both models) and does not capture it. The correlation of the *absolute* errors is 0.54 for the parameter loss and 0.62 for the IV loss: smiles that are hard for $\rho$ are also hard for $\nu$ in both models, more strongly under the IV loss. Within a 0.7–1.3 strike window, skew and curvature can be traded against each other while leaving the smile nearly unchanged.

**Maturity dependence** (`figures/11_error_vs_T.png`, parameter-loss network):

* The $\alpha$ error rises from about 0.0008 at one year to 0.0012 at three years. The time-correction term of the Hagan formula mixes $\rho$ and $\nu$ into the ATM level, more so at long maturities.
* The $\rho$ error is roughly flat in $T$; the $\nu$ error falls slowly with $T$ (0.062 to 0.056), as the effect of $\nu$ grows with $\nu^2T$.

### 3.3 Comparison with Levenberg–Marquardt

<p align="center"><img src="figures/13_lm_vs_nn_errors.png" width="85%"></p>

| | Time per smile | Speed-up vs. LM |
|---|---|---|
| Levenberg–Marquardt | 0.899 ms | 1× |
| NN, CPU, one smile at a time | 0.039 ms | 23× |
| NN, CPU, batch | 0.00022 ms | 4,082× |
| NN, GPU (Apple MPS), one smile at a time | 0.288 ms | 3.1× |
| NN, GPU (Apple MPS), batch | 0.000041 ms | 21,998× |
| NN initial guess + LM refinement | 0.844 ms | 1.1× |

**Speed.**

* A GPU only pays off in batch mode. For a network of this size, the fixed kernel-launch and synchronisation cost outweighs the computation itself: a single smile takes 0.29 ms on the GPU, about seven times longer than on the CPU (0.039 ms).
* The GPU timings are the least stable. Over four runs of the timing code the batch speed-up ranged from about 4,000× to 22,000× and the single-smile time from 0.26 to 0.88 ms, while the LM and CPU timings stayed within about 10%.
* Warm-starting LM from the network's prediction gives neither a real speed-up nor a different answer: LM already converges in about 12 function evaluations from a simple heuristic guess, and the run time is dominated by fixed overhead.

**Accuracy.**

* **LM overfits the quotes.** Its residual against the noisy quotes (29.8 bp) is *below* the 33.5 bp noise floor. This matches the least-squares expectation $\sigma\sqrt{(M-p)/M}=33.5\sqrt{12/15}\approx 30$ bp for 3 parameters and 15 quotes: LM absorbs part of the noise into the parameters.
* **ρ is where that noise goes.** LM's $\rho$ errors are sharply concentrated at zero but heavy-tailed. Its median absolute $\rho$ error (0.031) is as good as the parameter-loss network's (0.033), but its mean absolute error (0.095 vs. 0.053) and RMSE (0.186 vs. 0.078) are much worse, because a minority of smiles is calibrated far from the truth.

The network therefore behaves as a **regularised estimator**: it does not match LM on well-behaved smiles, but it does not produce LM's large outliers.

### 3.4 Robustness to quote noise

The trained networks were evaluated, without retraining, on test smiles with 0–100 bp of noise (figures at the top).

| Noise (ATM) | ρ RMSE: LM | NN, param. | NN, IV | IV RMSE vs. clean: LM | NN, param. | NN, IV |
|---|---|---|---|---|---|---|
| 0 bp | **0.000** | 0.054 | 0.158 | **0.0 bp** | 35.3 bp | 31.3 bp |
| 10 bp | 0.114 | **0.059** | 0.159 | **6.6 bp** | 36.0 bp | 31.8 bp |
| 25 bp | 0.202 | **0.078** | 0.160 | **15.9 bp** | 39.8 bp | 34.3 bp |
| 50 bp | 0.225 | **0.116** | 0.164 | **29.9 bp** | 50.7 bp | 42.0 bp |
| 100 bp | 0.337 | **0.177** | 0.180 | **60.7 bp** | 83.4 bp | 65.3 bp |

* **ρ error.** LM recovers $\rho$ exactly on clean data, but at 10 bp its error is already about twice that of the parameter-loss network, which stays ahead at every higher level. The network's error also grows with noise, but more slowly. The IV-loss network is almost insensitive to noise because its error is dominated by identifiability, not noise.
* **Smile error.** LM is the most accurate at every noise level; the networks keep a floor of 31–35 bp.

**Practical reading:** an exact optimiser is preferable for clean data and whenever quotes must be reproduced, e.g. pricing exotics consistently with vanillas. A learned calibrator is preferable when fast, stable parameters are needed from noisy quotes, e.g. for parameter time series feeding risk and hedging.

### 3.5 Hyperparameter sensitivity

<p align="center"><img src="figures/17_sensitivity_param.png" width="90%"><br><img src="figures/16_sensitivity_iv.png" width="90%"></p>

Each hyperparameter is varied one at a time around the baseline (50k training smiles, parameter loss). Best validation values:

| Change | Val. parameter MSE | Val. IV RMSE |
|---|---|---|
| *baseline*: (128, 128, 64), dropout 0.2, BatchNorm | 0.0614 | 46.9 bp |
| hidden layers (64, 64) | 0.0629 | 57.2 bp |
| hidden layers (256, 256, 128) | **0.0603** | 33.0 bp |
| hidden layers (256, 256, 256, 128) | 0.0606 | 37.0 bp |
| dropout 0 | 0.0610 | **31.6 bp** |
| dropout 0.1 / 0.3 | 0.0607 / 0.0625 | 34.8 / 57.9 bp |
| BatchNorm off | 0.0617 | 56.4 bp |
| activation SiLU / tanh | 0.0615 / 0.0610 | 46.6 / 47.7 bp |
| learning rate 3e-4 / 3e-3 | 0.0621 / 0.0608 | 46.2 / 45.6 bp |
| batch size 256 / 2048 | 0.0626 / 0.0617 | 50.6 / 48.2 bp |

* **Parameter accuracy barely moves.** The parameter MSE, which is the training objective, stays between 0.060 and 0.063 across all runs. A plausible reading is that the accuracy of $\rho$ and $\nu$ is limited by the information in a noisy 15-point smile rather than by the network; this was not tested directly.
* **Smile accuracy moves a lot**, from 32 to 58 bp.
* **Network size.** Width helps the smile fit (57 → 47 → 33 bp from 6k to 28k to 105k parameters); a fourth layer does not.
* **Dropout hurts the smile fit monotonically; BatchNorm helps it.**

Each configuration was trained once and the validation IV RMSE is noisy, so differences of a few bp are within run-to-run noise.

### 3.6 Extensions

#### Static no-arbitrage conditions

No-arbitrage is a set of conditions. With undiscounted call prices $C(K,T)$ and total implied variance $w=\sigma_{\text{imp}}^2T$:

| Condition | Requirement | Concerns |
|---|---|---|
| Butterfly | $\partial^2C/\partial K^2\ge0$ (non-negative density; Breeden & Litzenberger, 1978) | one smile |
| Call spread | $-1\le\partial C/\partial K\le0$ | one smile |
| Price bounds | $(F-K)^+\le C\le F$ (holds by construction: prices come from Black's formula) | one smile |
| Wing growth | $w<2\,\lvert\ln(K/F)\rvert$ at extreme strikes (Lee, 2004) | one smile |
| Calendar | $w(K,T_1)\le w(K,T_2)$ for $T_1<T_2$ (Gatheral & Jacquier, 2014) | two maturities |

Single-smile conditions are checked on $K/F\in[0.2,3]$. For the calendar condition, pairs of smiles with the same true parameters at two maturities receive independent noise and are calibrated separately. Entries are the share of calibrations that violate each condition.

| Calibration | Butterfly | Call spread | Wing | Calendar, 1-month gap | Calendar, 3-month gap |
|---|---|---|---|---|---|
| True parameters | 1.82% | 0 | 0.33% | 0 | 0 |
| Noisy quotes, no model | – | – | – | 41.6% | 2.28% |
| Levenberg–Marquardt | 3.0% | 0 | 0.4% | 4.7% | 0.1% |
| NN · parameter loss | 1.50% | 0 | 0.26% | 6.4% | 0.12% |
| NN · IV loss | 0.59% | 0 | 0.02% | 3.0% | 0.02% |
| NN · IV loss + static penalty | 0.58% | 0 | 0.01% | 3.4% | 0.03% |

* **Butterfly arbitrage is a defect of the Hagan formula**: the true parameters violate it more often than either network, because the networks shrink extreme parameters. **Calendar arbitrage is caused by noise**: the true parameters never violate it, raw quotes one month apart do so in 42% of pairs, and any calibration brings this down to 3–6%, the networks being in the same range as LM.
* **The static penalty had no measurable effect** (0.59% → 0.58%, $\lambda=1$ only).
* **The calendar penalty gives no useful trade-off.** Weight sweep, with a control trained on the same pairs at $\lambda_{\text{cal}}=0$:

| $\lambda_{\text{cal}}$ | Param loss: calendar (1 m) | IV RMSE | α rel. error | IV loss: calendar (1 m) | IV RMSE | Butterfly |
|---|---|---|---|---|---|---|
| 0 | 6.65% | 43.3 bp | 1.1% | 3.20% | 35.5 bp | 0.61% |
| 1 | 6.06% | 81.0 bp | 1.6% | 3.32% | 35.0 bp | 0.64% |
| 10 | 5.74% | 265 bp | 5.5% | 2.64% | 39.9 bp | 0.62% |
| 100 | 5.46% | 593 bp | 14.1% | 2.26% | 47.5 bp | 1.63% |
| 1000 | 2.38% | 948 bp | 26.5% | 0.36% | 141 bp | 5.30% |

<p align="center"><img src="figures/19_calendar_tradeoff.png" width="90%"></p>

A plausible reading, not tested separately: the violations come from independent noise in the two smiles, and the network sees one smile at a time, so it can only satisfy the penalty by biasing its output as a function of $T$ (the error in α grows steadily). Enforcing the calendar condition requires calibrating the maturities of an underlying jointly.

#### Convolutional network

The CNN was trained with each loss. Under the parameter loss it brings no improvement (same $\rho$ and $\nu$ errors, 38.2 vs. 39.8 bp on the smile). Under the IV loss it is clearly better (26.7 vs. 34.3 bp, the best smile fit of all networks). This comparison is **confounded**, however: the CNN also uses less dropout (0.1), no BatchNorm and about 5× more parameters (138,051 vs. 27,907), and Section 3.5 shows that lower dropout and greater width improve the smile fit on their own.

## 4. Limitations

* **Hagan labels.** The network learns to invert the Hagan *approximation*, not SABR itself. In the stressed corner of the training range the two differ by several vol points (Section 2.1). Training on Monte Carlo, PDE or arbitrage-free SABR prices (Antonov, Konikov & Spector, 2013; McGhee, 2018) would remove this bias.
* **Synthetic data only.** Real smiles are not exactly SABR, quote noise is neither Gaussian nor independent across strikes, and real strikes are irregular and must be interpolated onto the training grid. Out-of-distribution behaviour on market data has not been tested.
* **No extrapolation guarantee.** Outside the sampled parameter ranges the network's output is unconstrained by data, whereas LM is not affected.
* **Single seed.** The sensitivity study and all comparisons come from single runs, without confidence intervals.
* **Unequal LM comparison.** LM accuracy is measured on 1,000 test smiles and network accuracy on all 30,000. Both are random draws from the same distribution.
* **Arbitrage tests.** The calendar test uses pairs with identical true parameters, whereas real term structures have parameters that change with maturity. Each penalty weight was trained once.
* **Fixed β.** The setup is restricted to $\beta=0.5$.

## 5. Next steps

1. Train the MLP without dropout and with width (256, 256, 128) on the full data. The sensitivity study suggests this should improve the smile fit at no cost in parameter accuracy.
2. Compare the CNN and the MLP at matched dropout and parameter count, to isolate the effect of convolutions.
3. Report robust error metrics (median, quantiles) alongside RMSE, and confidence intervals over several seeds.
4. Calibrate several maturities of an underlying jointly, so that the calendar condition can be enforced.
5. Train on Monte Carlo or PDE labels, and test on market smiles.

## 6. Reproducing the results

```bash
git clone https://github.com/kevin-666777/sabr-neural-calibration.git
cd sabr-neural-calibration
pip install -r requirements.txt
pytest -q                      # unit tests (PyTorch tests are skipped if torch is missing)
jupyter lab main.ipynb         # full study
```

* `main.ipynb` loads the trained checkpoints in `results/` by default (`RETRAIN = False`) and re-runs every evaluation and figure in a few minutes.
* Set `RETRAIN = True` to train all models from scratch. This took about an hour on an Apple Silicon laptop CPU, most of it for the two convolutional networks.
* The notebook is generated from `tools/build_notebook.py`, so text and code can be edited in one place.

## 7. Repository structure

```
sabr_nn/                  Python package
  sabr.py                 Hagan formula (NumPy + differentiable PyTorch), Black, density, Monte Carlo
  data.py                 synthetic data, filtering, feature/target transforms, splits
  model.py                SABRCalibrationNN (MLP), SABRCalibrationCNN
  train.py                losses (parameter / IV / arbitrage penalties), training on single smiles and on maturity pairs, timing, sensitivity study
  calibrate_lm.py         Levenberg–Marquardt benchmark
  evaluate.py             metrics and static no-arbitrage checks
  plots.py                figures
main.ipynb                end-to-end study with discussion of every result
tests/                    unit tests
results/                  trained checkpoints (*.pt) and result tables (*.csv)
figures/                  all figures used above
tools/build_notebook.py   source of main.ipynb
```

## 8. Citation

```bibtex
@misc{zhou2026sabrnn,
  author = {Zhou, Zizhe},
  title  = {Deep Learning Calibration of the SABR Model},
  year   = {2026},
  url    = {https://github.com/kevin-666777/sabr-neural-calibration}
}
```

## References

* Antonov, A., Konikov, M. & Spector, M. (2013). SABR spreads its wings. *Risk*, August 2013.
* Breeden, D. T. & Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621–651.
* Gatheral, J. & Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, 14(1), 59–71.
* Hagan, P. S., Kumar, D., Lesniewski, A. S. & Woodward, D. E. (2002). Managing smile risk. *Wilmott Magazine*, September 2002, 84–108.
* Hernandez, A. (2017). Model calibration with neural networks. *Risk*, 2017.
* Horvath, B., Muguruza, A. & Tomas, M. (2021). Deep learning volatility: a deep neural network perspective on pricing and calibration in (rough) volatility models. *Quantitative Finance*, 21(1), 11–27. arXiv:1908.08806.
* Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*, 14(3), 469–480.
* McGhee, W. A. (2018). An artificial neural network representation of the SABR stochastic volatility model. SSRN 3288882; published in *Journal of Computational Finance*.

## Acknowledgements

This work started as a course project for Computational Finance at NYU Tandon School of Engineering.

## License

MIT — see [LICENSE](LICENSE).
