"""OptNet-style differentiable QP layer (numpy, torch-free)."""

from __future__ import annotations

import numpy as np

from ..exact.solver import ExactQP


class OptNetLayer:
    def __init__(self, P, G, tol: float = 1e-9):
        self.P = np.asarray(P, dtype=np.float64)
        self.G = np.asarray(G, dtype=np.float64)
        self.tol = float(tol)
        self.qp = ExactQP(self.P, self.G, tol=self.tol)
        self.n = self.P.shape[0]
        self.kappa = self.G.shape[0]

    def forward(self, q, h):
        q_arr = np.asarray(q, dtype=np.float64)
        h_arr = np.asarray(h, dtype=np.float64)
        q1d = q_arr.ndim == 1
        h1d = h_arr.ndim == 1
        q2 = q_arr.reshape(self.n, -1) if q1d else np.asarray(q_arr, dtype=np.float64)
        h2 = h_arr.reshape(self.kappa, -1) if h1d else np.asarray(h_arr, dtype=np.float64)
        res = self.qp.solve(q2, h2)
        u = res.u
        if q1d and u.shape[1] == 1:
            u = u[:, 0]
        return u, res

    def backward(self, grad_u, q, h):
        q_arr = np.asarray(q, dtype=np.float64)
        h_arr = np.asarray(h, dtype=np.float64)
        gu_arr = np.asarray(grad_u, dtype=np.float64)
        q1d = q_arr.ndim == 1
        h1d = h_arr.ndim == 1
        g1d = gu_arr.ndim == 1
        q2 = q_arr.reshape(self.n, -1) if q1d else np.asarray(q_arr, dtype=np.float64)
        h2 = h_arr.reshape(self.kappa, -1) if h1d else np.asarray(h_arr, dtype=np.float64)
        gu2 = gu_arr.reshape(self.n, -1) if g1d else np.asarray(gu_arr, dtype=np.float64)

        B = max(q2.shape[1], h2.shape[1], gu2.shape[1])
        if q2.shape[1] == 1 and B > 1:
            q2 = np.repeat(q2, B, axis=1)
        if h2.shape[1] == 1 and B > 1:
            h2 = np.repeat(h2, B, axis=1)
        if gu2.shape[1] == 1 and B > 1:
            gu2 = np.repeat(gu2, B, axis=1)

        res = self.qp.solve(q2, h2)
        nu = res.nu

        grad_q2 = np.zeros((self.n, B), dtype=np.float64)
        grad_h2 = np.zeros((self.kappa, B), dtype=np.float64)

        for b in range(B):
            active = np.where(nu[:, b] > self.tol)[0]
            gu = gu2[:, b]
            if active.size == 0:
                try:
                    x = np.linalg.solve(self.P, gu)
                except np.linalg.LinAlgError:
                    x = np.linalg.lstsq(self.P, gu, rcond=None)[0]
                grad_q2[:, b] = -x
                continue
            J = active
            m = J.size
            K = np.zeros((self.n + m, self.n + m), dtype=np.float64)
            K[: self.n, : self.n] = self.P
            K[: self.n, self.n :] = self.G[J].T
            K[self.n :, : self.n] = self.G[J]
            rhs = np.concatenate([gu, np.zeros(m)])
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
            grad_q2[:, b] = -sol[: self.n]
            grad_h2[J, b] = sol[self.n :]

        if q1d and grad_q2.shape[1] == 1:
            grad_q_out = grad_q2[:, 0]
        else:
            grad_q_out = grad_q2
        if h1d and grad_h2.shape[1] == 1:
            grad_h_out = grad_h2[:, 0]
        else:
            grad_h_out = grad_h2
        return grad_q_out, grad_h_out
