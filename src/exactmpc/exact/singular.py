"""Singular Hessian (P >= 0): over-actuated axes, zero input weight (contribution C4).

STATUS: IMPLEMENTED (gate G2). Exact solver by enumeration of active sets for P >= 0,
with a restricted-QP solve per candidate, exact minimum-norm selection on the optimal
face and a float64 KKT certificate. Covered by tests/test_singular.py and
experiments/h5_singular_case.py.

Problem:  min 1/2 u'Pu + q'u   s.t.  G u <= h,   P = P' >= 0, G in R^{kappa x n}.

Why the naive KKT least-squares is not enough
---------------------------------------------
With P >= 0 the KKT matrix M_J = [[P, G_J'], [G_J, 0]] is singular (its null space has
dimension >= n - rank(P) + ...), so the solution of M_J [u; nu_J] = [-q; h_J] is not
unique and ``lstsq`` returns *a* point of the optimal face, not the minimum-norm one.
On the ill-conditioned dual-drive instance (P ~ 1e-10, only the first input step bounded)
that arbitrary point had norm ~1e3 and its stationarity residual (P u) crossed the
certificate tolerance even though the face itself was flat: the misses came from exactly
this, a candidate that was optimal in cost but not the minimum-norm representative. H5
now runs the same singular Hessian on a nondimensionalised plant with every input step
bounded (see experiments/h5_singular_case.py), where the same rule returns an O(1) point.

Solve used here (restricted QP, exact minimum norm)
---------------------------------------------------
For a candidate J let u_p be the minimum-norm solution of G_J u = h_J (u_p in
range(G_J')), and Z an orthonormal basis of null(G_J). Every feasible-on-J point is
u = u_p + Z t, and the QP restricted to that affine set is

    min_t 1/2 t'(Z'PZ)t + (Z'(P u_p + q))'t   ->   H t = -g,  H = Z'PZ, g = Z'(P u_p + q).

The minimizers are the solutions of H t = -g (no need to invert H): t* is their
minimum-norm solution, H^+ (-g). Since u_p is orthogonal to range(Z), minimising ||t||
minimises ||u||, so u* = u_p + Z t* is the minimum-norm point of the optimal face for
this J. The multipliers come from the normal equations on the active rows,

    nu_J = pinv(G_J')(-(P u* + q)),

and the candidate is accepted only with primal, dual (nu >= 0), stationarity and
complementarity residuals within tolerance, all computed in float64 on the *original*
data. If g has a component outside range(H) the restricted QP is unbounded along that
direction: the candidate is rejected (a genuinely unbounded problem stays unbounded,
never silently "certified").
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .solver import ExactResult


def _null_space(M: np.ndarray, rcond: float) -> np.ndarray:
    """Orthonormal basis (columns) of the null space of M."""
    if M.size == 0:
        return np.eye(M.shape[1] if M.ndim == 2 else 0)
    _, s, vt = np.linalg.svd(M, full_matrices=True)
    if s.size == 0 or s[0] == 0:
        return vt.T.copy()
    rank = int(np.sum(s > rcond * s[0]))
    return vt[rank:].T.copy()


class ExactSingularQP:
    """Fixed (P, G) with P >= 0; precomputes spectral factors and per-set factors."""

    def __init__(self, P, G, tol: float = 1e-10, rcond: float = 1e-12, max_active=None):
        P = 0.5 * (np.asarray(P, float) + np.asarray(P, float).T)
        self.P = P
        self.G = np.asarray(G, float)
        self.tol = float(tol)
        self.rcond = float(rcond)
        self.n = P.shape[0]
        self.kappa = self.G.shape[0]
        if max_active is None:
            max_active = min(self.kappa, self.n)
        self.max_active = int(max_active)

        # spectral decomposition P = V Lambda V' (V: range(P), N: null(P))
        w, V = np.linalg.eigh(P)
        order = np.argsort(w)[::-1]
        w, V = w[order], V[:, order]
        if w.size and np.max(w) > 0:
            pos = w > (rcond * float(np.max(w)))
        else:
            pos = np.zeros(w.shape, bool)
        self.V = V[:, pos]
        self.Lambda = w[pos]
        self.r = self.V.shape[1]
        self.N = V[:, ~pos]
        if self.r > 0:
            self.Pplus = self.V @ np.diag(1.0 / self.Lambda) @ self.V.T
        else:
            self.Pplus = np.zeros((self.n, self.n))

        # candidate subsets J (sorted tuples), sizes 0..max_active
        self._subsets: list[tuple[int, ...]] = []
        for size in range(0, self.max_active + 1):
            for J in combinations(range(self.kappa), size):
                self._subsets.append(tuple(J))

        # per-candidate factorisations (depends only on the fixed G and P)
        self._prep: dict[tuple[int, ...], dict] = {}
        for J in self._subsets:
            self._prep[J] = self._prepare(J)

    # ------------------------------------------------------------------ helpers
    @property
    def n_candidates(self) -> int:
        return len(self._subsets)

    def _prepare(self, J: tuple[int, ...]) -> dict:
        """Precompute the restricted-QP operators for one active set."""
        s = len(J)
        GJ = self.G[list(J), :] if s else np.zeros((0, self.n))
        if s:
            U, sv, Vt = np.linalg.svd(GJ, full_matrices=True)
            rank = int(np.sum(sv > self.rcond * sv[0])) if sv.size and sv[0] > 0 else 0
            Gp = (Vt[:rank].T / sv[:rank]) @ U[:, :rank].T     # n x s (pinv)
            Z = Vt[rank:].T.copy()                             # n x k, null(GJ)
        else:
            Gp = np.zeros((self.n, 0))
            Z = np.eye(self.n)
        H = Z.T @ self.P @ Z
        H = 0.5 * (H + H.T)
        if H.size:
            ew, EV = np.linalg.eigh(H)
            keep = ew > (self.rcond * max(float(np.max(np.abs(ew))), 0.0)) if ew.size else np.zeros(0, bool)
            Hpinv = (EV[:, keep] / ew[keep]) @ EV[:, keep].T if np.any(keep) else np.zeros_like(H)
            # projector onto the orthogonal complement of range(H): detects recession
            Hcomp = np.eye(H.shape[0]) - Hpinv @ H
        else:
            Hpinv = np.zeros((0, 0))
            Hcomp = np.zeros((0, 0))
        if s:
            A = GJ.T                                            # n x s
            Ap = np.linalg.pinv(A, rcond=self.rcond)            # s x n (pinv)
        else:
            Ap = np.zeros((0, self.n))
        return {"GJ": GJ, "Gp": Gp, "Z": Z, "Hpinv": Hpinv, "Hcomp": Hcomp, "Ap": Ap}

    def _solve_subset(self, J, q, h):
        """Restricted-QP solution for every column of q, h.

        Returns u (n, B), nu (s, B), and boolean masks: ``consistent`` (the equality
        system and the restricted stationarity are solvable) and ``bounded`` (no
        recession direction of the restricted QP).
        """
        pr = self._prep[J]
        s = len(J)
        B = q.shape[1]
        GJ, Gp, Z, Hpinv, Hcomp, Ap = (pr["GJ"], pr["Gp"], pr["Z"], pr["Hpinv"],
                                       pr["Hcomp"], pr["Ap"])
        hJ = h[list(J), :] if s else np.zeros((0, B))
        u_p = Gp @ hJ                                  # n x B
        if s:
            eq = GJ @ u_p - hJ
            eq_norm = np.linalg.norm(eq, axis=0) / (1.0 + np.linalg.norm(hJ, axis=0))
            consistent = eq_norm <= max(self.tol, 1e-12)
        else:
            consistent = np.ones(B, bool)

        grad = self.P @ u_p + q                        # n x B
        g = Z.T @ grad                                 # k x B
        rec = np.linalg.norm(Hcomp @ g, axis=0) / (1.0 + np.linalg.norm(g, axis=0))
        bounded = rec <= max(self.tol, 1e-12)

        t = -(Hpinv @ g)
        u = u_p + Z @ t
        nu = -(Ap @ (self.P @ u + q)) if s else np.zeros((0, B))
        return u, nu, consistent & bounded, consistent, bounded

    # -------------------------------------------------------------------- solve
    def solve(self, q, h) -> ExactResult:
        q = np.asarray(q, float)
        h = np.asarray(h, float)
        if q.ndim == 1:
            q = q[:, None]
        if h.ndim == 1:
            h = h[:, None]
        B = max(q.shape[1], h.shape[1])
        q = np.repeat(q, B, axis=1) if q.shape[1] == 1 else q
        h = np.repeat(h, B, axis=1) if h.shape[1] == 1 else h
        tol = self.tol
        k = self.kappa

        best_price = np.full(B, np.inf)
        best_norm = np.full(B, np.inf)
        best_u = np.full((self.n, B), np.nan)
        best_nu = np.zeros((k, B))
        best_J: list[tuple[int, ...] | None] = [None] * B
        found = np.zeros(B, bool)

        V_unc = -0.5 * np.einsum("ib,ij,jb->b", q, self.Pplus, q)

        for J in self._subsets:
            u_c, nu_sub, ok, _cons, _bounded = self._solve_subset(J, q, h)
            if not np.any(ok):
                continue
            slack = self.G @ u_c - h                     # k x B
            pv = np.maximum(0.0, slack.max(axis=0)) if k else np.zeros(B)
            nu_full = np.zeros((k, B))
            if J:
                nu_full[list(J), :] = nu_sub
            dv = np.maximum(0.0, -nu_full.min(axis=0)) if k else np.zeros(B)
            stat = np.max(np.abs(self.P @ u_c + q + self.G.T @ nu_full), axis=0)
            comp = np.max(np.abs(nu_full * slack), axis=0) if k else np.zeros(B)
            V = 0.5 * np.einsum("ib,ij,jb->b", u_c, self.P, u_c) + np.einsum("ib,ib->b", q, u_c)
            price = V - V_unc
            norms = np.linalg.norm(u_c, axis=0)

            valid = (ok & np.isfinite(price) & (pv <= tol) & (dv <= tol)
                     & (stat <= tol) & (comp <= tol))
            if not np.any(valid):
                continue
            for b in np.flatnonzero(valid):
                better = False
                if not found[b]:
                    better = True
                elif price[b] < best_price[b] - 1e-12:
                    better = True
                elif abs(price[b] - best_price[b]) <= 1e-9 and norms[b] < best_norm[b] - 1e-12:
                    better = True
                elif (abs(price[b] - best_price[b]) <= 1e-9
                      and abs(norms[b] - best_norm[b]) <= 1e-12
                      and (best_J[b] is None or J < best_J[b])):
                    better = True
                if better:
                    found[b] = True
                    best_price[b] = price[b]
                    best_norm[b] = norms[b]
                    best_u[:, b] = u_c[:, b]
                    best_nu[:, b] = nu_full[:, b]
                    best_J[b] = J

        u = best_u.copy()
        nu = best_nu.copy()
        u[:, ~found] = np.nan
        nu[:, ~found] = np.nan
        price = np.where(found, best_price, np.nan)

        slack = self.G @ u - h if k else np.zeros((0, B))
        pv = np.full(B, np.nan)
        dv = np.full(B, np.nan)
        comp = np.full(B, np.nan)
        stat = np.full(B, np.nan)
        gap = np.full(B, np.nan)
        for b in np.flatnonzero(found):
            ub, nub = u[:, b], nu[:, b]
            sl = self.G @ ub - h[:, b]
            pv[b] = max(0.0, float(np.max(sl))) if k else 0.0
            dv[b] = max(0.0, float(-np.min(nub))) if k else 0.0
            comp[b] = float(np.max(np.abs(nub * sl))) if k else 0.0
            stat[b] = float(np.max(np.abs(self.P @ ub + q[:, b] + self.G.T @ nub)))
            Vb = 0.5 * (ub @ self.P @ ub) + q[:, b] @ ub
            gnu = q[:, b] + self.G.T @ nub
            # weak duality: Vb >= -h'nu - 1/2 (q+G'nu)' P+ (q+G'nu) for every feasible nu
            dual_val = -h[:, b] @ nub - 0.5 * float(gnu @ self.Pplus @ gnu)
            gap[b] = abs(Vb - dual_val) / max(1.0, abs(Vb))

        return ExactResult(
            u=u,
            nu=nu,
            active=np.nan_to_num(nu) > 0,
            price=price,
            found=found,
            primal_violation=pv,
            dual_violation=dv,
            complementarity=comp,
            stationarity=stat,
            gap=gap,
            subsets_checked=self.n_candidates,
        )


def solve_exact_singular(P, q, G, h, tol: float = 1e-10, rcond: float = 1e-12,
                         max_active=None) -> ExactResult:
    qp = ExactSingularQP(P, G, tol=tol, rcond=rcond, max_active=max_active)
    return qp.solve(q, h)
