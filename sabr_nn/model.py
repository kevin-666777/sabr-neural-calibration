"""
model.py
========
Calibration networks:

* ``SABRCalibrationNN``  -- baseline feed-forward network (Linear -> ReLU -> BatchNorm -> Dropout) x3,
  with an unconstrained Linear(., 3) output layer. Outputs live in y space (see data.ParamTransform),
  so parameter constraints are enforced automatically by the inverse transform.
* ``SABRCalibrationCNN`` -- 1D convolutions process the whole smile at once,
  then are concatenated with the scalar features (T, log F) and fed to an MLP head.
"""
from __future__ import annotations

import torch
import torch.nn as nn

_ACT = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU, "tanh": nn.Tanh}


class SABRCalibrationNN(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 128, 64), dropout=0.2,
                 batchnorm=True, activation="relu"):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(_ACT[activation]())
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 3))  # -> (alpha, rho, nu) in y space
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SABRCalibrationCNN(nn.Module):
    """The first n_strikes columns of x are the IV grid; the remaining columns are scalar features."""

    def __init__(self, n_strikes, n_scalar=2, channels=(32, 64), kernel_size=3,
                 head_dims=(128, 64), dropout=0.1, activation="relu"):
        super().__init__()
        self.n_strikes = n_strikes
        act = _ACT[activation]
        convs = []
        c_in = 1
        for c in channels:
            convs += [nn.Conv1d(c_in, c, kernel_size, padding=kernel_size // 2), act()]
            c_in = c
        self.conv = nn.Sequential(*convs)
        layers = []
        prev = c_in * n_strikes + n_scalar
        for h in head_dims:
            layers += [nn.Linear(prev, h), act()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 3))
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        smile = x[:, : self.n_strikes].unsqueeze(1)          # (B, 1, M)
        scalars = x[:, self.n_strikes:]                       # (B, n_scalar)
        h = self.conv(smile).flatten(1)                       # (B, C*M)
        return self.head(torch.cat([h, scalars], dim=1))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
