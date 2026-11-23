"""Planner network (numpy, torch-free)."""

from __future__ import annotations

import numpy as np


class PlannerNet:
    def __init__(self, geom_dim: int, state_dim: int, horizon: int,
                 hidden: int = 64, amplitude: float = 1.0, seed: int = 0):
        self.geom_dim = int(geom_dim)
        self.state_dim = int(state_dim)
        self.horizon = int(horizon)
        self.hidden = int(hidden)
        self.amplitude = float(amplitude)
        self.seed = int(seed)
        self.base_dim = self.geom_dim + self.state_dim
        rng = np.random.default_rng(self.seed)
        scale1 = 1.0 / np.sqrt(max(1, self.base_dim))
        self.W1_base = rng.standard_normal((self.hidden, self.base_dim)) * scale1
        self.b1 = np.zeros(self.hidden, dtype=np.float64)
        scale2 = 1.0 / np.sqrt(max(1, self.hidden))
        self.W2 = rng.standard_normal((self.horizon, self.hidden)) * scale2
        self.b2 = np.zeros(self.horizon, dtype=np.float64)
        self.W1_nu = None
        self.nu_dim = None

    def forward(self, geom, state, nu=None):
        geom = np.asarray(geom, dtype=np.float64)
        state = np.asarray(state, dtype=np.float64)
        input_1d = geom.ndim == 1 and state.ndim == 1 and (nu is None or np.asarray(nu).ndim == 1)

        if geom.ndim == 1:
            geom = geom[:, None]
        if state.ndim == 1:
            state = state[:, None]
        B = geom.shape[1]
        if state.shape[1] == 1 and B > 1:
            state = np.repeat(state, B, axis=1)
        if geom.shape[1] == 1 and B > 1:
            geom = np.repeat(geom, B, axis=1)

        x = np.vstack([geom, state])

        if nu is not None:
            nu = np.asarray(nu, dtype=np.float64)
            if nu.ndim == 1:
                nu = nu[:, None]
            if nu.shape[1] == 1 and B > 1:
                nu = np.repeat(nu, B, axis=1)
            if self.W1_nu is None:
                self.nu_dim = nu.shape[0]
                rng = np.random.default_rng(self.seed + 999)
                scale = 1.0 / np.sqrt(max(1, self.base_dim + self.nu_dim))
                self.W1_nu = rng.standard_normal((self.hidden, self.nu_dim)) * scale
            W1 = np.hstack([self.W1_base, self.W1_nu])
            x = np.vstack([x, nu])
        else:
            W1 = self.W1_base

        h = np.tanh(W1 @ x + self.b1[:, None])
        out = np.tanh(self.W2 @ h + self.b2[:, None]) * self.amplitude
        if input_1d:
            return out[:, 0]
        return out

    def __call__(self, geom, state, nu=None):
        return self.forward(geom, state, nu=nu)
