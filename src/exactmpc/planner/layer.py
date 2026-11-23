"""Differentiable exact MPC layer (numpy, torch-free)."""

from __future__ import annotations

import numpy as np

from ..baselines.optnet_layer import OptNetLayer
from ..exact.price import price_gradient
from ..exact.solver import ExactQP


class ExactMPCLayer:
    def __init__(self, P, G, Qth, Hth, h0=None, q0=None, tol: float = 1e-9):
        self.P = np.asarray(P, dtype=np.float64)
        self.G = np.asarray(G, dtype=np.float64)
        self.Qth = np.asarray(Qth, dtype=np.float64)
        self.Hth = np.asarray(Hth, dtype=np.float64)
        self.h0 = None if h0 is None else np.asarray(h0, dtype=np.float64)
        self.q0 = None if q0 is None else np.asarray(q0, dtype=np.float64)
        self.tol = float(tol)
        self.layer = OptNetLayer(self.P, self.G, tol=self.tol)
        self.qp = self.layer.qp

    def _q_h(self, theta2):
        theta2 = np.asarray(theta2, dtype=np.float64)
        q = self.Qth @ theta2
        if self.q0 is not None:
            q0 = self.q0
            if q0.ndim == 1:
                q0 = q0[:, None]
            q = q + q0
        h = self.Hth @ theta2
        if self.h0 is not None:
            h0 = self.h0
            if h0.ndim == 1:
                h0 = h0[:, None]
            h = h + h0
        return q, h

    def forward(self, theta):
        theta_arr = np.asarray(theta, dtype=np.float64)
        input_1d = theta_arr.ndim == 1
        theta2 = theta_arr.reshape(-1, 1) if input_1d else np.asarray(theta_arr, dtype=np.float64)
        q, h = self._q_h(theta2)
        u, res = self.layer.forward(q, h)
        u = np.asarray(u, dtype=np.float64)
        if u.ndim == 1:
            u = u[:, None]
        price = np.asarray(res.price, dtype=np.float64).ravel()
        if input_1d:
            return u[:, 0], (price[0] if price.size else 0.0), res
        return u, price, res

    def backward(self, grad_u, theta):
        theta_arr = np.asarray(theta, dtype=np.float64)
        grad_u_arr = np.asarray(grad_u, dtype=np.float64)
        input_1d = theta_arr.ndim == 1
        theta2 = theta_arr.reshape(-1, 1) if input_1d else np.asarray(theta_arr, dtype=np.float64)
        B = theta2.shape[1]
        gu2 = grad_u_arr.reshape(-1, 1) if grad_u_arr.ndim == 1 else np.asarray(grad_u_arr, dtype=np.float64)
        if gu2.shape[1] == 1 and B > 1:
            gu2 = np.repeat(gu2, B, axis=1)
        q, h = self._q_h(theta2)
        grad_q, grad_h = self.layer.backward(gu2, q, h)
        grad_theta = self.Qth.T @ grad_q + self.Hth.T @ grad_h
        if input_1d:
            grad_theta = grad_theta[:, 0]
        return grad_theta

    def price_grad(self, theta):
        theta_arr = np.asarray(theta, dtype=np.float64)
        input_1d = theta_arr.ndim == 1
        theta2 = theta_arr.reshape(-1, 1) if input_1d else np.asarray(theta_arr, dtype=np.float64)
        q, h = self._q_h(theta2)
        u, res = self.layer.forward(q, h)
        u = np.asarray(u, dtype=np.float64)
        if u.ndim == 1:
            u = u[:, None]
        pg = price_gradient(self.qp, res, self.Qth, self.Hth)
        if input_1d:
            pg = pg[:, 0]
        return pg
