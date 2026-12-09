# Deep Learning Calibration of the SABR Model

**Learning the inverse map from implied-volatility smiles to SABR parameters, and what it costs in accuracy, identifiability and robustness compared with Levenberg–Marquardt.**

Zizhe Zhou

---

## Abstract

Calibrating a stochastic volatility model means solving a nonlinear least-squares problem for every smile, every time the market moves. We study the alternative of learning the inverse map directly: a neural network takes an observed implied-volatility smile and returns the SABR parameters $(\alpha, \rho, \nu)$ in a single forward pass. Networks are trained on 200,000 synthetic smiles generated with the Hagan et al. (2002) approximation and perturbed with strike-dependent quote noise. Four loss functions are compared: parameter MSE, implied-volatility MSE through a differentiable Hagan formula, a hybrid of the two, and a physics-informed no-arbitrage penalty. All are benchmarked against per-smile Levenberg–Marquardt (LM) calibration.

The network calibrates a smile **25× faster than LM one at a time and about 3,000× faster in batch**. Under 25 bp of quote noise, a network trained on parameter MSE estimates the correlation $\rho$ with less than half of LM's error (RMSE 0.078 vs. 0.186). Its error is also nearly flat as noise grows, crossing LM's at roughly 15 bp. LM, however, reproduces the smile itself more accurately (15 bp vs. 32–40 bp), and the network retains a ~28 bp error floor even on noise-free data. The choice of loss decides which kind of accuracy is obtained: IV-space losses fit smiles better but let $\nu$ collapse towards the middle of its range. This is a direct manifestation of the $\rho$–$\nu$ identifiability problem. An ablation shows that Dropout is the main cause of underfitting in the baseline architecture, and that removing it halves the validation error.

---

## Key results

Test set: 30,000 held-out smiles, 25 bp ATM quote noise. LM benchmark on the first 1,000 test smiles.

| Method | RMSE α | RMSE ρ | RMSE ν | IV RMSE vs. clean smile | Time per smile |
|---|---|---|---|---|---|
| Levenberg–Marquardt | **0.0007** | 0.186 | 0.073 | **15.4 bp** | 0.93 ms |
| NN · parameter loss | 0.0009 | **0.078** | **0.059** | 39.8 bp | 0.037 ms (single, CPU) |
| NN · IV loss | 0.0019 | 0.160 | 0.159 | 34.3 bp | ″ |
| NN · hybrid loss | 0.0018 | 0.148 | 0.145 | 31.8 bp | 0.0003 ms (batch, CPU) |
| NN · hybrid + no-arbitrage | 0.0017 | 0.149 | 0.142 | 32.2 bp | ″ |
| CNN · hybrid loss | 0.0016 | 0.135 | 0.122 | 25.5 bp | ″ |
| *(true parameters)* | 0 | 0 | 0 | 0 | — |

The noise floor, i.e. the distance between the true smile and the noisy quotes, is 33.5 bp.

<p align="center">
  <img src="figures/14_noise_rho.png" width="48%">
  <img src="figures/15_noise_iv.png" width="48%">
</p>

*Left: error in ρ as a function of quote noise. The network is nearly insensitive to noise while LM degrades steadily; the curves cross at about 15 bp. Right: error against the clean smile. LM stays more accurate at every noise level tested, while the network has an approximation floor of about 28 bp.*

---

## 1. Motivation and related work

The SABR model (Hagan et al., 2002) is the market standard for interest-rate and FX volatility smiles. Each expiry of each underlying is calibrated separately, and books are re-calibrated intraday, so the number of nonlinear least-squares problems solved per day is large. Optimisers such as Levenberg–Marquardt also return parameters that can jump between neighbouring calibrations when quotes are noisy.

Neural networks have been proposed to move the cost of calibration offline. **Hernandez (2017)** trained a network to map market quotes directly to model parameters (the *inverse map*, the approach taken here). **Horvath, Muguruza & Tomas (2021)** argued for the opposite, two-step approach: learn the forward pricing map with a network, then calibrate with a classical optimiser. **McGhee (2018)** built a neural representation of SABR prices that goes beyond the Hagan approximation. This project studies the inverse-map approach for SABR in detail, focusing on three questions that are often left implicit:

1. **Which accuracy does the network deliver?** It can be accurate in the parameters or in the smile, and the two do not coincide.
2. **How does it behave under quote noise** compared with an exact optimiser?
3. **Which architectural choices matter?** The baseline is compared against several variants in a one-at-a-time ablation.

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

**Losses.**

| Loss | Definition |
|---|---|
| Parameter | MSE in $y$-space |
| IV | $\frac{1}{NM}\sum_{i,j}\big(\sigma_{\text{Hagan}}(K_j;\theta_i)-\sigma_{\text{Hagan}}(K_j;\hat\theta_i)\big)^2$ against the *clean* smile, backpropagated through the differentiable Hagan formula |
| Hybrid | Parameter + 10 × IV. The weight 10 was set by hand and not tuned; at this weight the IV term is several times larger than the parameter term, so the hybrid model behaves much like the IV model. |
| No-arbitrage | Hybrid + $\lambda\cdot\text{mean}\big(\max(0,-F\,\hat p(K))\big)$, where $\hat p$ is the Breeden–Litzenberger density of the *predicted* smile on $K/F\in[0.2,3]$, far beyond the input grid |

**Training.** Adam (learning rate $10^{-3}$, batch size 512), ReduceLROnPlateau, early stopping on validation loss (patience 15), gradient clipping.

**Benchmark.** `scipy.optimize.least_squares(method="lm")` on each noisy smile. It is solved in the same unconstrained parameter space, starting from a heuristic initial guess: $\alpha$ from the ATM level, $\rho=0$, $\nu=0.5$.

## 3. Results

All numbers refer to a single training run (seed 42) on an Apple Silicon laptop.

### 3.1 Parameter accuracy versus smile accuracy

<p align="center"><img src="figures/07_true_vs_pred.png" width="80%"></p>

The table above shows a clear **trade-off**:

* The **parameter-loss** network recovers $\rho$ and $\nu$ best, but fits the smile worst.
* The **IV-based losses** fit the smile better, but their $\nu$ predictions collapse to roughly 0.4–0.5 regardless of the true value (flat panels in the figure). A smile-space loss provides almost no gradient along directions in parameter space that leave the smile unchanged, so $\nu$ settles wherever it does the least damage on average.
* **All networks sit above the noise floor** (42–48 bp against the noisy quotes vs. 33.5 bp for the true parameters). They are therefore underfitting, not fitting the noise.
* **Shrinkage at the edges of the prior.** In the parameter-loss model, extreme $\rho$ values are pulled towards zero, small $\nu$ is over-predicted and large $\nu$ is under-predicted. This is the expected behaviour of an estimator of $E[\theta\mid\text{smile}]$.

### 3.2 The ρ–ν identifiability problem

<p align="center"><img src="figures/10_rho_nu_tradeoff.png" width="85%"></p>

For the parameter-loss network, the errors in $\rho$ and $\nu$ form a compact cloud. For the IV-based networks the cloud is **hourglass-shaped**: a large $\nu$ error in either direction comes with a large $\rho$ error in either direction. Because the pattern is symmetric, the signed correlation of the errors is close to zero (0.06 for all three models) and does not capture it. The correlation of the *absolute* errors is 0.54, 0.62 and 0.57 for the parameter, IV and hybrid losses: smiles that are hard for $\rho$ are also hard for $\nu$ in every model, most strongly under the IV loss. Within a 0.7–1.3 strike window, skew and curvature can be traded against each other while leaving the smile nearly unchanged.

**Maturity dependence** (`figures/11_error_vs_T.png`):

* The $\alpha$ error grows almost linearly with $T$, from 0.0007 to 0.0026. The time-correction term of the Hagan formula mixes $\alpha$, $\rho$ and $\nu$ into the ATM level, so errors in $\rho$ and $\nu$ leak into $\alpha$ at long maturities.
* The $\rho$ and $\nu$ errors are approximately flat in $T$.

### 3.3 Comparison with Levenberg–Marquardt

<p align="center"><img src="figures/13_lm_vs_nn_errors.png" width="85%"></p>

| | Time per smile | Speed-up vs. LM |
|---|---|---|
| Levenberg–Marquardt | 0.935 ms | 1× |
| NN, CPU, one smile at a time | 0.037 ms | 25× |
| NN, CPU, batch | 0.00029 ms | 3,216× |
| NN, GPU (Apple MPS), one smile at a time | 0.913 ms | 1.0× |
| NN, GPU (Apple MPS), batch | 0.00023 ms | 4,082× |
| NN initial guess + LM refinement | 1.015 ms | 0.9× |

**Speed.**

* A GPU only pays off in batch mode. For a network of this size, the fixed kernel-launch and synchronisation cost of a single call is as large as an entire LM calibration.
* Warm-starting LM from the network's prediction gives neither a speed-up nor a different answer: NN+LM converges to exactly the LM solution, starting from a simple heuristic guess is already sufficient, and the run time is dominated by fixed overhead.

**Accuracy.**

* **LM overfits the quotes.** Its residual against the noisy quotes (29.8 bp) is *below* the 33.5 bp noise floor. This matches the least-squares expectation $\sigma\sqrt{(M-p)/M}=33.5\sqrt{12/15}\approx 30$ bp for 3 parameters and 15 quotes: LM absorbs part of the noise into the parameters.
* **ρ is where that noise goes.** LM's $\rho$ errors are sharply concentrated at zero but heavy-tailed, and a minority of smiles is calibrated far from the truth. The network's errors have a wider core and much thinner tails.

The network therefore behaves as a **regularised estimator**: it never matches LM on well-behaved smiles, but it does not produce LM's large outliers. LM also returns arbitrageable parameter sets more often: 3.0% vs. 0.6% for the network on the wide-strike density test.

### 3.4 Robustness to quote noise

The trained network was evaluated, without retraining, on test smiles with 0–100 bp of noise (figures at the top).

* **ρ error.** LM's error grows from 0 (exact recovery on clean data) to 0.34 at 100 bp. The network stays between 0.145 and 0.17. The crossover lies at about 15 bp.
* **Smile error.** LM's error grows linearly, at about 0.6× the noise level; the network keeps a floor of about 28 bp.

**Practical reading:** an exact optimiser is preferable for clean data and whenever quotes must be reproduced, e.g. pricing exotics consistently with vanillas. A learned calibrator is preferable when parameter *stability* matters, e.g. for parameter time series feeding risk and hedging.

### 3.5 Ablation

<p align="center"><img src="figures/16_sensitivity_iv.png" width="90%"></p>

Each hyperparameter is varied one at a time around the baseline (50k training smiles, hybrid loss). Best validation IV RMSE; baseline 43.5 bp:

| Change | Val. IV RMSE | Change | Val. IV RMSE |
|---|---|---|---|
| **dropout 0** | **22.1 bp** | BatchNorm off | 58.2 bp |
| dropout 0.1 | 35.3 bp | width (256, 256, 128) | 30.9 bp |
| dropout 0.3 | 51.0 bp | depth (256, 256, 256, 128) | 39.8 bp |
| learning rate 3e-3 | 67.2 bp | tanh activation | 38.2 bp |

* **Dropout is the main source of underfitting.** Performance improves monotonically as the dropout rate decreases, and removing dropout halves both the IV error and the parameter MSE (0.31 → 0.12). The dropout-free model was also the only one still improving when the 60-epoch budget ran out. Even with 50k training smiles there is little overfitting to prevent, and dropout only injects noise into a precise regression.
* **BatchNorm is essential.**
* **Additional width helps, additional depth does not.**

Each configuration was trained once, so differences of a few bp are within run-to-run noise.

### 3.6 Extensions

* **No-arbitrage penalty.** The penalty reduces the share of arbitrageable predictions only from 0.66% to 0.58%, at negligible cost (+0.5 bp IV RMSE). The reason is that the networks already produce *fewer* arbitrageable parameter sets than the ground truth (0.6–1.5% vs. 1.8%): by shrinking extreme parameters, they avoid the region where the Hagan expansion breaks down. The penalty would matter more with wider parameter ranges.
* **Convolutional network.** The CNN is the best model trained, with 25.5 bp IV RMSE vs. 31.8 bp for the MLP and lower parameter errors throughout. This comparison is **confounded**, however: the CNN also uses less dropout (0.1), no BatchNorm and about 5× more parameters (138,051 vs. 27,907), and Section 3.5 shows that lower dropout and greater width help on their own.

## 4. Limitations

* **Hagan labels.** The network learns to invert the Hagan *approximation*, not SABR itself. In the stressed corner of the training range the two differ by several vol points (Section 2.1). Training on Monte Carlo, PDE or arbitrage-free SABR prices (Antonov, Konikov & Spector, 2013; McGhee, 2018) would remove this bias.
* **Synthetic data only.** Real smiles are not exactly SABR, quote noise is neither Gaussian nor independent across strikes, and real strikes are irregular and must be interpolated onto the training grid. Out-of-distribution behaviour on market data has not been tested.
* **No extrapolation guarantee.** Outside the sampled parameter ranges the network's output is unconstrained by data, whereas LM is not affected.
* **Single seed.** The ablation and all comparisons come from single runs, without confidence intervals.
* **Unequal LM comparison.** LM accuracy is measured on 1,000 test smiles and network accuracy on all 30,000. Both are random draws from the same distribution.
* **Fixed β.** The setup is restricted to $\beta=0.5$.

## 5. Next steps

1. Retrain the MLP without dropout and with width (256, 256, 128) on the full data. The ablation suggests this should roughly halve the smile error and move the noise crossover with LM to lower noise levels.
2. Compare the CNN and the MLP at matched dropout and parameter count, to isolate the effect of convolutions.
3. Report robust error metrics (median, quantiles) alongside RMSE, and confidence intervals over several seeds.
4. Train on Monte Carlo or PDE labels, and test on market smiles.

## 6. Reproducing the results

```bash
git clone https://github.com/kevin-666777/sabr-neural-calibration.git
cd sabr-neural-calibration
pip install -r requirements.txt
pytest -q                      # unit tests (PyTorch tests are skipped if torch is missing)
jupyter lab main.ipynb         # full study
```

* `main.ipynb` loads the trained checkpoints in `results/` by default (`RETRAIN = False`) and re-runs every evaluation and figure in a few minutes.
* Set `RETRAIN = True` to train all models from scratch. This takes about 15–30 minutes on an Apple Silicon laptop CPU, about half of it for the ablation.
* The notebook is generated from `tools/build_notebook.py`, so text and code can be edited in one place.

## 7. Repository structure

```
sabr_nn/                  Python package
  sabr.py                 Hagan formula (NumPy + differentiable PyTorch), Black, density, Monte Carlo
  data.py                 synthetic data, filtering, feature/target transforms, splits
  model.py                SABRCalibrationNN (MLP), SABRCalibrationCNN
  train.py                losses (parameter / IV / hybrid / no-arbitrage), training, timing, ablation
  calibrate_lm.py         Levenberg–Marquardt benchmark
  evaluate.py             metrics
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
* Hagan, P. S., Kumar, D., Lesniewski, A. S. & Woodward, D. E. (2002). Managing smile risk. *Wilmott Magazine*, September 2002, 84–108.
* Hernandez, A. (2017). Model calibration with neural networks. *Risk*, 2017.
* Horvath, B., Muguruza, A. & Tomas, M. (2021). Deep learning volatility: a deep neural network perspective on pricing and calibration in (rough) volatility models. *Quantitative Finance*, 21(1), 11–27. arXiv:1908.08806.
* McGhee, W. A. (2018). An artificial neural network representation of the SABR stochastic volatility model. SSRN 3288882; published in *Journal of Computational Finance*.

## Acknowledgements

This work started as a course project for Computational Finance at NYU Tandon School of Engineering.

## License

MIT — see [LICENSE](LICENSE).
