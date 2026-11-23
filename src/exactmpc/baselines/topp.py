"""Time-optimal path tracking (TOPP) along a discretized path.

Uses scipy SLSQP with squared-speed variables b_i = dot{s}_i^2.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize


def solve_topp(path: np.ndarray, v_max: float, a_max: float, *,
               v_min: float = 0.0, a_min: Optional[float] = None,
               max_iter: int = 200) -> dict:
    path = np.asarray(path, dtype=np.float64)
    if path.ndim != 2:
        raise ValueError("path must be 2D (N, d)")
    N, d = path.shape
    if N < 2:
        raise ValueError("path must contain at least 2 points")
    if a_min is None:
        a_min = -a_max

    # cumulative arc length
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)  # (N-1,)
    s = np.concatenate([[0.0], np.cumsum(seg)])  # (N,)

    # tangents q'(s) and second derivatives q''(s) via finite differences
    qp = np.zeros((N, d), dtype=np.float64)
    qpp = np.zeros((N, d), dtype=np.float64)

    for i in range(N):
        if i == 0:
            ds = s[1] - s[0]
            if ds > 0:
                qp[i] = (path[1] - path[0]) / ds
            if N > 2:
                ds2 = s[2] - s[0]
                if ds2 > 0:
                    qpp[i] = (qp[1] - qp[0]) / max(s[1]-s[0], 1e-12)  # rough
        elif i == N - 1:
            ds = s[-1] - s[-2]
            if ds > 0:
                qp[i] = (path[-1] - path[-2]) / ds
        else:
            ds_f = s[i + 1] - s[i]
            ds_b = s[i] - s[i - 1]
            ds_tot = s[i + 1] - s[i - 1]
            if ds_tot > 0:
                qp[i] = (path[i + 1] - path[i - 1]) / ds_tot
            # second derivative central
            if ds_tot > 0:
                # (qp[i+1]-qp[i-1])/(s[i+1]-s[i-1]) approximated with available
                pass
    # compute qpp more consistently using finite differences of qp along s
    for i in range(N):
        if i == 0:
            if N >= 2 and (s[1]-s[0]) > 0:
                qpp[i] = (qp[1]-qp[0]) / (s[1]-s[0])
        elif i == N - 1:
            if (s[-1]-s[-2]) > 0:
                qpp[i] = (qp[-1]-qp[-2]) / (s[-1]-s[-2])
        else:
            denom = s[i+1]-s[i-1]
            if denom > 0:
                qpp[i] = (qp[i+1]-qp[i-1]) / denom

    # tangent norms
    qp_norm = np.linalg.norm(qp, axis=1)  # (N,)

    # bounds for b_i
    den = np.where(qp_norm > 0, qp_norm ** 2, 1.0)
    lb = np.where(qp_norm > 0, (v_min ** 2) / den, 0.0)
    lb = np.maximum(lb, 0.0)
    # if qp_norm==0, upper large
    upper = np.where(qp_norm > 0, (v_max ** 2) / np.where(qp_norm > 0, qp_norm ** 2, 1.0), 1e12)
    # clip lower <= upper
    upper = np.maximum(upper, lb + 1e-12)
    bounds = [(float(lb[i]), float(upper[i])) for i in range(N)]

    # initial guess
    x0 = np.clip(0.5 * upper, lb, upper)
    x0 = np.where(np.isfinite(x0), x0, 1.0)
    x0 = np.maximum(x0, lb + 1e-9)

    def objective(b):
        times = 2.0 * seg / (np.sqrt(np.maximum(b[:-1], 1e-30)) + np.sqrt(np.maximum(b[1:], 1e-30)))
        return float(np.sum(times))

    constraints = []
    # acceleration constraints per segment
    for i in range(N - 1):
        ds = seg[i]
        if ds <= 0:
            continue
        tani = qp[i]
        qppi = qpp[i]
        for k in range(d):
            def make_ub(i, k, ds, tani, qppi):
                def fun(b):
                    accel = tani[k] * (b[i + 1] - b[i]) / (2.0 * ds) + qppi[k] * b[i]
                    return a_max - accel
                return fun
            def make_lb(i, k, ds, tani, qppi):
                def fun(b):
                    accel = tani[k] * (b[i + 1] - b[i]) / (2.0 * ds) + qppi[k] * b[i]
                    return accel - a_min
                return fun
            constraints.append({"type": "ineq", "fun": make_ub(i, k, ds, tani, qppi)})
            constraints.append({"type": "ineq", "fun": make_lb(i, k, ds, tani, qppi)})

    try:
        res = minimize(objective, x0, method="SLSQP", bounds=bounds,
                       constraints=constraints, options={"maxiter": int(max_iter), "ftol": 1e-12})
    except Exception as exc:
        return {"b": np.full(N, np.nan), "times": np.full(N - 1, np.nan),
                "total_time": float("nan"), "feasible": False, "message": str(exc)}

    b = np.asarray(res.x, dtype=np.float64)
    # project to bounds
    b = np.clip(b, lb, upper)
    b = np.maximum(b, 0.0)
    times = 2.0 * seg / (np.sqrt(np.maximum(b[:-1], 1e-30)) + np.sqrt(np.maximum(b[1:], 1e-30)))
    total = float(np.sum(times))

    # feasibility check
    feasible = bool(res.success)
    # check bounds
    if np.any(b < lb - 1e-7) or np.any(b > upper + 1e-7):
        feasible = False
    # check acceleration constraints
    for i in range(N - 1):
        ds = seg[i]
        if ds <= 0:
            continue
        for k in range(d):
            accel = qp[i, k] * (b[i + 1] - b[i]) / (2.0 * ds) + qpp[i, k] * b[i]
            if accel > a_max + 1e-6 or accel < a_min - 1e-6:
                feasible = False
    # check velocity bounds
    if np.any(b < -1e-9) or np.any(b > upper + 1e-6):
        feasible = False

    message = str(res.message) if hasattr(res, "message") else ""
    if not feasible:
        message = message or "infeasible"

    if not feasible:
        return {"b": b, "times": times, "total_time": total, "feasible": False, "message": message}

    return {"b": b, "times": times, "total_time": total, "feasible": True, "message": message}
