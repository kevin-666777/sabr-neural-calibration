"""
sabr_nn
=======
Deep-learning calibration of the SABR stochastic volatility model.

A feed-forward (or convolutional) network maps an observed implied-volatility smile directly
to the SABR parameters (alpha, rho, nu), replacing per-smile nonlinear least squares.

Modules
-------
sabr          Hagan (2002) implied volatility (NumPy + differentiable PyTorch), Black formula,
              risk-neutral density, Monte Carlo validation
data          synthetic data generation, filtering, feature/target transforms, splits
model         SABRCalibrationNN (MLP) and SABRCalibrationCNN
train         losses, training loop with early stopping, prediction, timing, sensitivity analysis
calibrate_lm  Levenberg-Marquardt benchmark
evaluate      evaluation metrics
plots         figures

``model`` and ``train`` require PyTorch; all other modules depend only on NumPy / SciPy / pandas /
matplotlib, so the analytical parts can be used without a deep-learning stack.
"""

__version__ = "1.0.0"
