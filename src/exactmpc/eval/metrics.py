"""Metrics.

STATUS: certificate_summary IMPLEMENTED. Contour error, cycle time and violation counters are
STUBS to be added with the planner (hypotheses H3, H4).
"""

from __future__ import annotations

import numpy as np

from ..exact.solver import ExactResult


def _as_points(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("input must be 2D")
    # Prefer (N, d) when N >= d; transpose if rows look like features.
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr


def certificate_summary(res: ExactResult) -> dict:
    """Worst-case certificate residuals over the batch (H1 thresholds: all <= 1e-9)."""
    ok = res.found
    f = lambda a: float(np.nanmax(a[ok])) if ok.any() else float("nan")
    return {
        "samples": int(ok.size),
        "found": int(ok.sum()),
        "primal_violation_max": f(res.primal_violation),
        "dual_violation_max": f(res.dual_violation),
        "complementarity_max": f(res.complementarity),
        "stationarity_max": f(res.stationarity),
        "relative_gap_max": f(res.gap),
        "distinct_active_sets": len({tuple(np.where(res.active[:, b])[0]) for b in np.where(ok)[0]}),
    }


def contour_error(predicted: np.ndarray, reference: np.ndarray) -> dict:
    """Contour error between two point sets.

    Accepts (N, d) or (d, N); prefers (N, d) when N >= d. If point counts
    differ, uses nearest-neighbour distances.
    """
    P = _as_points(predicted)
    R = _as_points(reference)
    if P.shape[1] != R.shape[1]:
        raise ValueError("predicted and reference must have the same dimension")
    if P.shape[0] == 0 or R.shape[0] == 0:
        return {"max": float("nan"), "mean": float("nan"), "rms": float("nan")}

    if P.shape[0] == R.shape[0]:
        diffs = P - R
        dists = np.linalg.norm(diffs, axis=1)
    else:
        # nearest neighbour (brute force)
        dists = np.empty(P.shape[0], dtype=np.float64)
        for i in range(P.shape[0]):
            d = np.linalg.norm(R - P[i], axis=1)
            dists[i] = float(np.min(d))
    return {
        "max": float(np.max(dists)),
        "mean": float(np.mean(dists)),
        "rms": float(np.sqrt(np.mean(dists ** 2))),
    }


def cycle_time(segment_times: np.ndarray) -> float:
    st = np.asarray(segment_times, dtype=np.float64).ravel()
    if st.size == 0:
        return 0.0
    if np.any(np.isnan(st)):
        return float("nan")
    return float(np.sum(st))


def limit_violations(G: np.ndarray, h: np.ndarray, u: np.ndarray, tol: float = 1e-9) -> dict:
    G = np.asarray(G, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64).ravel()
    u = np.asarray(u, dtype=np.float64)
    if u.ndim == 1:
        u = u[:, None]
    if G.ndim != 2 or G.shape[1] != u.shape[0]:
        raise ValueError("shape mismatch between G and u")
    if h.shape[0] != G.shape[0]:
        raise ValueError("shape mismatch between G and h")
    viol = G @ u - h[:, None]  # (m, B)
    over = np.maximum(0.0, viol)
    count = int(np.sum(over > tol))
    maxv = float(np.max(over)) if over.size else 0.0
    return {"count": count, "max_violation": maxv}
