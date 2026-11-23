"""Wrappers for OSQP and DAQP with a uniform API.

qpOASES is not available in this environment and is intentionally not
implemented (no stub). Use ``solve_osqp`` / ``solve_daqp`` instead.
"""

from __future__ import annotations

import time

import numpy as np
import osqp
import scipy.sparse as sp
import daqp


def _as_float64(a):
    return np.asarray(a, dtype=np.float64)


def solve_osqp(P, q, G, h, *, x0=None, eps_abs=1e-8, eps_rel=1e-8,
               max_iter=10000, polish=True, verbose=False):
    P = _as_float64(P)
    q = _as_float64(q).ravel()
    G = _as_float64(G)
    h = _as_float64(h).ravel()
    n = P.shape[0]
    P = 0.5 * (P + P.T)
    m = G.shape[0] if G.ndim == 2 else 0
    if G.size == 0:
        G = np.zeros((0, n), dtype=np.float64)
        h = np.zeros(0, dtype=np.float64)
        m = 0

    Psp = sp.csc_matrix(P)
    Asp = sp.csc_matrix(G) if m > 0 else sp.csc_matrix((0, n))
    l = np.full(m, -np.inf, dtype=np.float64)
    u = h.astype(np.float64, copy=True)

    t0 = time.perf_counter()
    solver = osqp.OSQP()
    solver.setup(P=Psp, q=q, A=Asp, l=l, u=u,
                eps_abs=float(eps_abs), eps_rel=float(eps_rel),
                max_iter=int(max_iter), polish=bool(polish), verbose=bool(verbose))
    if x0 is not None:
        solver.warm_start(x=_as_float64(x0).ravel())
    res = solver.solve()
    elapsed = time.perf_counter() - t0

    status = str(res.info.status)
    iters = int(getattr(res.info, "iter", 0) or 0)
    if status == "solved":
        u_sol = np.asarray(res.x, dtype=np.float64).ravel().copy()
    else:
        u_sol = np.full(n, np.nan, dtype=np.float64)
    return u_sol, float(elapsed), int(iters), status


def solve_daqp(P, q, G, h, *, x0=None, primal_tol=1e-8, dual_tol=1e-12,
               iter_limit=10000, verbose=False):
    P = _as_float64(P)
    q = _as_float64(q).ravel()
    G = _as_float64(G)
    h = _as_float64(h).ravel()
    n = P.shape[0]
    P = 0.5 * (P + P.T)
    if G.size == 0:
        G = np.zeros((0, n), dtype=np.float64)
        h = np.zeros(0, dtype=np.float64)
    m = G.shape[0]

    blower = np.full(m, -np.inf, dtype=np.float64)

    t0 = time.perf_counter()
    x, fval, exitflag, info = daqp.solve(
        P, q, G, h, blower=blower,
        primal_tol=float(primal_tol), dual_tol=float(dual_tol),
        iter_limit=int(iter_limit),
        primal_start=None if x0 is None else _as_float64(x0).ravel(),
    )
    elapsed = time.perf_counter() - t0

    if exitflag == 1:
        status = "solved"
    elif exitflag == -1:
        status = "primal infeasible"
    else:
        status = f"exitflag {exitflag}"

    iters = 0
    if isinstance(info, dict):
        iters = int(info.get("iterations", 0) or 0)
    else:
        iters = int(getattr(info, "iterations", 0) or 0)

    if status == "solved":
        u_sol = np.asarray(x, dtype=np.float64).ravel().copy()
    else:
        u_sol = np.full(n, np.nan, dtype=np.float64)
    return u_sol, float(elapsed), int(iters), status
