"""Guard sets as H-polytopes {x : G x <= h}.

Used by the detector (WP3/WP4) for admissible regions.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


class GuardSet:
    def __init__(self, G: np.ndarray, h: np.ndarray):
        G = np.asarray(G, dtype=np.float64)
        h = np.asarray(h, dtype=np.float64).ravel()
        if G.ndim != 2:
            raise ValueError("G must be 2D")
        if h.ndim != 1:
            raise ValueError("h must be 1D")
        if G.shape[0] != h.shape[0]:
            raise ValueError("G and h must have the same number of rows")
        if G.shape[0] < 1:
            raise ValueError("at least one constraint is required")
        if G.shape[1] < 1:
            raise ValueError("dimension must be >= 1")
        self._G = G
        self._h = h

    @classmethod
    def from_box(cls, lo, hi) -> "GuardSet":
        lo = np.asarray(lo, dtype=np.float64).ravel()
        hi = np.asarray(hi, dtype=np.float64).ravel()
        if lo.shape != hi.shape:
            raise ValueError("lo and hi must have the same shape")
        n = lo.shape[0]
        G = np.vstack([np.eye(n), -np.eye(n)])
        h = np.concatenate([hi, -lo])
        return cls(G, h)

    @property
    def G(self) -> np.ndarray:
        return self._G

    @property
    def h(self) -> np.ndarray:
        return self._h

    @property
    def n(self) -> int:
        return self._G.shape[1]

    def contains(self, x, tol: float = 1e-9) -> bool:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        # x: (n, B)
        if x.shape[0] != self.n:
            raise ValueError("x dimension mismatch")
        vals = self._G @ x - self._h[:, None]
        ok = np.all(vals <= tol, axis=0)
        if ok.shape == (1,):
            return bool(ok[0])
        return bool(ok.all()) if ok.ndim == 0 else ok

    def support(self, d) -> float:
        d = np.asarray(d, dtype=np.float64).ravel()
        if d.shape[0] != self.n:
            raise ValueError("direction dimension mismatch")
        c = -d
        res = linprog(c, A_ub=self._G, b_ub=self._h, bounds=[(None, None)] * self.n, method="highs")
        if not res.success:
            raise ValueError(f"support LP failed: {res.message}")
        return float(-res.fun)

    def intersect(self, other: "GuardSet") -> "GuardSet":
        if self.n != other.n:
            raise ValueError("dimension mismatch")
        G = np.vstack([self._G, other.G])
        h = np.concatenate([self._h, other.h])
        return GuardSet(G, h)

    def sample(self, n_points: int, *, seed: int = 0) -> np.ndarray:
        n_points = int(n_points)
        if n_points < 0:
            raise ValueError("n_points must be >= 0")
        if n_points == 0:
            return np.empty((0, self.n), dtype=np.float64)
        from exactmpc.data.sobol_walk import sample_polytope
        pts = sample_polytope(self._G, self._h, n_points, seed=int(seed), n_jobs=1)
        return np.asarray(pts, dtype=np.float64)

    def bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.empty(self.n, dtype=np.float64)
        hi = np.empty(self.n, dtype=np.float64)
        for i in range(self.n):
            e = np.zeros(self.n, dtype=np.float64)
            e[i] = 1.0
            hi[i] = self.support(e)
            lo[i] = -self.support(-e)
        return lo, hi
