"""Planner loss (numpy, torch-free)."""

from __future__ import annotations

import numpy as np


def _contour_value(ce) -> float:
    if isinstance(ce, dict):
        if "max" in ce:
            return float(ce["max"])
        if "mean" in ce:
            return float(ce["mean"])
        # fallback: max of values
        vals = [v for v in ce.values() if np.isscalar(v)]
        return float(np.max(vals)) if vals else 0.0
    arr = np.asarray(ce, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.max(arr))


def _scalar_or_sum(ct) -> float:
    arr = np.asarray(ct, dtype=float)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 0:
        return float(arr)
    return float(np.sum(arr))


def _price_value(price) -> float:
    arr = np.asarray(price, dtype=float).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 0.0
    return float(np.mean(finite))


def planner_loss(contour_error, cycle_time, price, *, lam: float = 1.0,
                 w_contour: float = 1.0, w_cycle: float = 1.0) -> float:
    ce = _contour_value(contour_error)
    ct = _scalar_or_sum(cycle_time)
    pr = _price_value(price)
    return float(w_contour * ce + w_cycle * ct + lam * pr)
