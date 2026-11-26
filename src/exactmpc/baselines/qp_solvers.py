"""Wrappers for OSQP, DAQP and Clarabel with a uniform API.

STATUS: IMPLEMENTED (covered by tests/test_qp_solvers.py).

The three external solvers are *optional* imports: a package that is not installed
disables only its own wrapper (``HAS_OSQP`` / ``HAS_DAQP`` / ``HAS_CLARABEL`` are
False) and the corresponding tests skip; the rest of ``exactmpc`` keeps working.

qpOASES is not available in this environment and is intentionally not implemented
(no stub).

API: every wrapper returns ``(u, elapsed_seconds, iterations, status)`` with
``status == "solved"`` on success and ``u`` filled with NaN otherwise.
All wrappers work in float64.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

try:  # pragma: no cover - import guard exercised through the flags below
    import osqp as _osqp
    _OSQP_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover
    _osqp = None
    _OSQP_IMPORT_ERROR = exc

try:
    import daqp as _daqp
    _DAQP_IMPORT_ERROR: Exception | None = None
except Exception as exc:
    _daqp = None
    _DAQP_IMPORT_ERROR = exc

try:
    import clarabel as _clarabel
    _CLARABEL_IMPORT_ERROR: Exception | None = None
except Exception as exc:
    _clarabel = None
    _CLARABEL_IMPORT_ERROR = exc

HAS_OSQP = _osqp is not None
HAS_DAQP = _daqp is not None
HAS_CLARABEL = _clarabel is not None


def _as_float64(a):
    return np.asarray(a, dtype=np.float64)


def _require(value, name, error):
    if value is None:
        raise RuntimeError(
            f"{name} is not available in this environment ({error}). "
            f"Install it (pip install {name.lower()}) or check the HAS_* flag "
            f"before calling this solver."
        )


def _osqp_major_version() -> int:
    version = str(getattr(_osqp, "__version__", "0"))
    try:
        return int(version.split(".")[0])
    except (ValueError, IndexError):  # pragma: no cover
        return 0


def solve_osqp(P, q, G, h, *, x0=None, eps_abs=1e-8, eps_rel=1e-8,
               max_iter=10000, polish=True, verbose=False):
    """OSQP (ADMM, operator splitting) on min 1/2 u'Pu + q'u  s.t.  G u <= h."""
    _require(_osqp, "osqp", _OSQP_IMPORT_ERROR)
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

    settings = dict(eps_abs=float(eps_abs), eps_rel=float(eps_rel),
                    max_iter=int(max_iter), verbose=bool(verbose))
    # OSQP >= 1.0 renamed the option "polish" to "polishing".
    settings["polishing" if _osqp_major_version() >= 1 else "polish"] = bool(polish)

    t0 = time.perf_counter()
    solver = _osqp.OSQP()
    solver.setup(P=Psp, q=q, A=Asp, l=l, u=u, **settings)
    if x0 is not None:
        solver.warm_start(x=_as_float64(x0).ravel())
    try:
        res = solver.solve(raise_error=False)
    except TypeError:  # pragma: no cover - old OSQP has no raise_error keyword
        res = solver.solve()
    elapsed = time.perf_counter() - t0

    status = str(res.info.status)
    iters = int(getattr(res.info, "iter", 0) or 0)
    if status.lower().startswith("solved") and res.x is not None:
        u_sol = np.asarray(res.x, dtype=np.float64).ravel().copy()
    else:
        u_sol = np.full(n, np.nan, dtype=np.float64)
    return u_sol, float(elapsed), int(iters), status


def solve_daqp(P, q, G, h, *, x0=None, primal_tol=1e-8, dual_tol=1e-12,
               iter_limit=10000, verbose=False):
    """DAQP (dual active set) on min 1/2 u'Pu + q'u  s.t.  G u <= h."""
    _require(_daqp, "daqp", _DAQP_IMPORT_ERROR)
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
    x, fval, exitflag, info = _daqp.solve(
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

    if isinstance(info, dict):
        iters = int(info.get("iterations", 0) or 0)
    else:
        iters = int(getattr(info, "iterations", 0) or 0)

    if status == "solved":
        u_sol = np.asarray(x, dtype=np.float64).ravel().copy()
    else:
        u_sol = np.full(n, np.nan, dtype=np.float64)
    return u_sol, float(elapsed), int(iters), status


def solve_clarabel(P, q, G, h, *, x0=None, tol_gap_abs=1e-9, tol_feas=1e-9,
                   max_iter=10000, verbose=False):
    """Clarabel (interior point, homogeneous self-dual) on min 1/2 u'Pu + q'u  s.t. G u <= h.

    The formulation is a conic problem with a non-negative cone over the constraint
    rows, so the inequalities are ``G u <= h`` exactly as in the other wrappers.
    """
    _require(_clarabel, "clarabel", _CLARABEL_IMPORT_ERROR)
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

    def _csc(mat):
        csc = sp.csc_matrix(mat)
        csc.sort_indices()
        return csc

    Pc = _csc(P)
    Ac = _csc(G)
    cones = [_clarabel.NonnegativeConeT(m)] if m > 0 else []
    settings = _clarabel.DefaultSettings()
    settings.verbose = bool(verbose)
    settings.tol_gap_abs = float(tol_gap_abs)
    settings.tol_gap_rel = float(tol_gap_abs)
    settings.tol_feas = float(tol_feas)
    settings.max_iter = int(max_iter)

    t0 = time.perf_counter()
    try:
        # Clarabel >= 0.9 accepts scipy CSC matrices directly
        solver = _clarabel.DefaultSolver(Pc, q, Ac, h, cones, settings)
    except TypeError:  # pragma: no cover - older Clarabel wants its own CSCMatrix
        C = _clarabel.CSCMatrix
        solver = _clarabel.DefaultSolver(C(Pc), q, C(Ac), h, cones, settings)
    sol = solver.solve()
    elapsed = time.perf_counter() - t0

    status = str(sol.status)
    iters = int(getattr(sol, "iterations", 0) or 0)
    if "Solved" in status and not np.any(np.isnan(np.asarray(sol.x, dtype=np.float64))):
        u_sol = np.asarray(sol.x, dtype=np.float64).ravel().copy()
    else:
        u_sol = np.full(n, np.nan, dtype=np.float64)
    return u_sol, float(elapsed), int(iters), status
