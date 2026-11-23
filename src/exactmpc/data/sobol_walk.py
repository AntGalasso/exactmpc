"""Quasi-random point generation and Hit-and-Run sampling for polytopes.

Provides Sobol sequences, Chebyshev centers, and Hit-and-Run sampling for sets
of the form ``{x : A x <= b}``, with optional multiprocessing.
"""

from __future__ import annotations

import multiprocessing
from typing import Optional

import numpy as np
from scipy.optimize import linprog
from scipy.stats import qmc


def _as_float64(a):
    return np.asarray(a, dtype=np.float64)


def sobol_points(n: int, d: int, *, seed: int = 0, scramble: bool = True,
                 bounds: Optional[tuple[np.ndarray, np.ndarray]] = None) -> np.ndarray:
    n = int(n)
    d = int(d)
    if n < 0 or d <= 0:
        raise ValueError("n must be >= 0 and d must be > 0")
    sampler = qmc.Sobol(d=d, scramble=bool(scramble), seed=int(seed))
    pts = sampler.random(n)
    pts = np.asarray(pts, dtype=np.float64)
    if bounds is not None:
        lo = _as_float64(bounds[0]).ravel()
        hi = _as_float64(bounds[1]).ravel()
        if lo.shape != (d,) or hi.shape != (d,):
            raise ValueError("bounds arrays must have shape (d,)")
        pts = lo[None, :] + pts * (hi - lo)[None, :]
    return np.asarray(pts, dtype=np.float64)


def chebyshev_center(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    A = _as_float64(A)
    b = _as_float64(b).ravel()
    if A.ndim != 2:
        raise ValueError("A must be 2D")
    m, d = A.shape
    if b.shape != (m,):
        raise ValueError("b must have shape (m,)")

    if m == 0:
        return np.zeros(d, dtype=np.float64), float("inf")

    norms = np.linalg.norm(A, axis=1)
    # variables: x (d) + r
    c = np.zeros(d + 1, dtype=np.float64)
    c[-1] = -1.0
    A_ub = np.hstack([A, norms[:, None]]).astype(np.float64)
    b_ub = b.astype(np.float64)
    bounds = [(None, None)] * d + [(0.0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise ValueError(f"polytope is empty or unbounded: {res.message}")
    center = np.asarray(res.x[:d], dtype=np.float64).copy()
    radius = float(res.x[d])
    if not np.isfinite(radius):
        raise ValueError("polytope is unbounded")
    return center, radius


def _feasible(A, b, x, tol=1e-9):
    return bool(np.all(A @ x <= b + tol))


def hit_and_run(A: np.ndarray, b: np.ndarray, x0: np.ndarray, n_samples: int, *,
               burnin: int = 100, thin: int = 1, seed: int = 0) -> np.ndarray:
    A = _as_float64(A)
    b = _as_float64(b).ravel()
    x0 = _as_float64(x0).ravel()
    n_samples = int(n_samples)
    burnin = int(burnin)
    thin = int(thin)
    if A.ndim != 2:
        raise ValueError("A must be 2D")
    m, d = A.shape
    if b.shape != (m,):
        raise ValueError("b must have shape (m,)")
    if x0.shape != (d,):
        raise ValueError("x0 must have shape (d,)")
    if n_samples < 0:
        raise ValueError("n_samples must be >= 0")
    if thin <= 0:
        raise ValueError("thin must be > 0")
    if burnin < 0:
        raise ValueError("burnin must be >= 0")
    if not _feasible(A, b, x0):
        raise ValueError("x0 is not feasible for the polytope")

    rng = np.random.default_rng(int(seed))
    x = x0.copy()
    samples = np.empty((n_samples, d), dtype=np.float64)
    collected = 0
    it = 0
    while collected < n_samples:
        direction = rng.standard_normal(d)
        nd = np.linalg.norm(direction)
        if nd == 0:
            continue
        direction = direction / nd

        # compute allowed lambda range for x + lambda*direction
        Ax = A @ x
        Ad = A @ direction
        lam_min = -np.inf
        lam_max = np.inf
        for i in range(m):
            resid = b[i] - Ax[i]
            if Ad[i] > 0:
                lam_max = min(lam_max, resid / Ad[i])
            elif Ad[i] < 0:
                lam_min = max(lam_min, resid / Ad[i])
            else:
                if resid < -1e-12:
                    raise RuntimeError("infeasible state")
        if not np.isfinite(lam_min) or not np.isfinite(lam_max) or lam_min >= lam_max:
            raise ValueError("polytope is unbounded along sampled direction")
        lam = rng.uniform(lam_min, lam_max)
        x = x + lam * direction
        it += 1
        if it > burnin and (it - burnin) % thin == 0:
            samples[collected] = x
            collected += 1
    return samples


def _worker_hit_and_run(args):
    A, b, x0, n_chunk, burnin, thin, seed = args
    return hit_and_run(A, b, x0, n_chunk, burnin=burnin, thin=thin, seed=seed)


def sample_polytope(A: np.ndarray, b: np.ndarray, n_samples: int, *, x0=None,
                   burnin: int = 100, thin: int = 1, seed: int = 0,
                   n_jobs: int = 1) -> np.ndarray:
    A = _as_float64(A)
    b = _as_float64(b).ravel()
    n_samples = int(n_samples)
    if n_samples < 0:
        raise ValueError("n_samples must be >= 0")
    if x0 is None:
        x0, _ = chebyshev_center(A, b)
    else:
        x0 = _as_float64(x0).ravel()
    if not _feasible(A, b, x0):
        raise ValueError("x0 is not feasible for the polytope")

    n_jobs = int(n_jobs)
    if n_jobs <= 1 or n_samples == 0:
        return hit_and_run(A, b, x0, n_samples, burnin=burnin, thin=thin, seed=seed)

    n_jobs = min(n_jobs, n_samples)
    sizes = []
    base = n_samples // n_jobs
    rem = n_samples % n_jobs
    for i in range(n_jobs):
        sizes.append(base + (1 if i < rem else 0))

    tasks = []
    for i, sz in enumerate(sizes):
        if sz > 0:
            tasks.append((A, b, x0, sz, burnin, thin, int(seed) + i * 9973))

    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=n_jobs) as pool:
        results = pool.map(_worker_hit_and_run, tasks)
    out = np.concatenate(results, axis=0) if results else np.empty((0, A.shape[1]), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)
