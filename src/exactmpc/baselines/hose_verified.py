"""Hose et al. verified-NN helpers (numerical, torch-free).

Provides feasibility check, QP cost, shifted candidate, and verified selection.
Imitation network itself is out of scope.
"""

from __future__ import annotations

import numpy as np


def is_feasible(G, h, u, tol: float = 1e-9) -> bool:
    G = np.asarray(G, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64).ravel()
    u = np.asarray(u, dtype=np.float64).ravel()
    if G.size == 0:
        return True
    return bool(np.all(G @ u <= h + tol))


def qp_cost(P, q, u) -> float:
    P = np.asarray(P, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).ravel()
    u = np.asarray(u, dtype=np.float64).ravel()
    return float(0.5 * (u @ (P @ u)) + q @ u)


def shifted_candidate(u_prev, terminal_u, f: int, nu: int) -> np.ndarray:
    u_prev = np.asarray(u_prev, dtype=np.float64).ravel()
    n = f * nu
    out = np.zeros(n, dtype=np.float64)
    # shift: drop first nu, append terminal
    if u_prev.size >= nu:
        out[: (f - 1) * nu] = u_prev[nu : nu + (f - 1) * nu]
    else:
        out[: (f - 1) * nu] = 0.0
    tu = np.asarray(terminal_u, dtype=np.float64).ravel()
    if tu.size == 1:
        tu = np.full(nu, tu.item(), dtype=np.float64)
    out[(f - 1) * nu :] = tu
    return out


def verified_select(u_hat, u_shift, u_exact, P, q, G, h, margin: float = 0.0):
    u_hat = None if u_hat is None else np.asarray(u_hat, dtype=np.float64).ravel()
    u_shift = None if u_shift is None else np.asarray(u_shift, dtype=np.float64).ravel()
    # feasibility/cost for u_hat
    hat_ok = (u_hat is not None) and np.all(np.isfinite(u_hat)) and is_feasible(G, h, u_hat)
    exact_ok = (u_exact is not None)
    if exact_ok:
        ue = np.asarray(u_exact, dtype=np.float64).ravel()
        if not np.all(np.isfinite(ue)):
            exact_ok = False
    if hat_ok:
        cost_hat = qp_cost(P, q, u_hat)
        cost_shift = (qp_cost(P, q, u_shift) if (u_shift is not None and np.all(np.isfinite(u_shift))) else np.inf)
        if cost_hat <= cost_shift + margin:
            return u_hat, "naive"
    # fallback
    if exact_ok:
        return np.asarray(u_exact, dtype=np.float64).ravel(), "exact"
    if u_shift is not None and np.all(np.isfinite(u_shift)) and is_feasible(G, h, u_shift):
        return u_shift, "shift"
    if u_hat is not None and np.all(np.isfinite(u_hat)):
        return u_hat, "naive"
    return np.array([], dtype=np.float64), "none"
