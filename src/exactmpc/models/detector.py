"""Zero-trust neural active-set detector and exact certified candidate evaluation.

STATUS: IMPLEMENTED. Covered by tests/test_detector.py (P > 0, P >= 0, 0% certified
suboptimality, beam search, fallback path, telemetry).

Idea. The constrained QP

    min 1/2 u'Pu + q'u     s.t.    G u <= h,     P >= 0, G in R^{kappa x n}

has a closed-form solution for every *guessed* active set J (Lin & Liang style). The
combinatorial difficulty is only in guessing J. A network proposes a distribution over
active sets; every proposal is then *certified* in float64 by the KKT conditions, and the
first certified candidate is returned. The network can therefore only make the solver
slower (more candidates to check), never wrong: the returned point is always a KKT point
of the problem, checked with

    max(G u - h) <= 1e-10,  min(nu_J) >= -1e-10,
    ||P u + q + G_J' nu_J||_inf <= 1e-10,  |nu_J' (G_J u - h_J)| <= 1e-10.

Candidate order. (1) the previous active set J_{t-1} (temporal persistence), (2) the top-K
network candidates, in log-likelihood order, (3) an exact reference solve (DAQP, then
Clarabel, then SLSQP) whose tight set is refined and certified; that sample is appended to
a hard-negative buffer (DAgger style) for retraining.

Everything that produces a number used for a certificate runs in float64; torch is used
only for the network forward pass.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

# --------------------------------------------------------------------------------------
# Certification tolerances (spec: all 1e-10)
# --------------------------------------------------------------------------------------
PRIMAL_TOL = 1e-10
DUAL_TOL = 1e-10
STATIONARITY_TOL = 1e-10
COMPLEMENTARITY_TOL = 1e-10

try:  # the detector module needs torch; the rest of exactmpc does not
    import torch
    from torch import nn

    HAS_TORCH = True
except Exception:  # pragma: no cover - exercised only without torch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

_Module = nn.Module if HAS_TORCH else object


def _require_torch() -> None:
    if not HAS_TORCH:
        raise ImportError(
            "PyTorch is required for exactmpc.models.detector (pip install torch). "
            "The exact solver itself only needs numpy/scipy."
        )


# --------------------------------------------------------------------------------------
# KKT certificate
# --------------------------------------------------------------------------------------
@dataclass
class KKTCertificate:
    """Residuals of a candidate point, in the original units of (G, h)."""

    primal: float
    dual: float
    stationarity: float
    complementarity: float
    gap: float
    objective: float
    ok: bool

    def as_dict(self) -> dict:
        return {
            "primal": self.primal,
            "dual": self.dual,
            "stationarity": self.stationarity,
            "complementarity": self.complementarity,
            "gap": self.gap,
            "objective": self.objective,
            "ok": self.ok,
        }


def certify(P, G, q, h, u, nu, *,
            primal_tol: float = PRIMAL_TOL,
            dual_tol: float = DUAL_TOL,
            stationarity_tol: float = STATIONARITY_TOL,
            complementarity_tol: float = COMPLEMENTARITY_TOL) -> KKTCertificate:
    """Check the KKT conditions of (u, nu) for min 1/2 u'Pu + q'u s.t. G u <= h.

    All arithmetic in float64. The duality gap |V_p - V_d| / max(1, |V_p|) is a rigorous
    bound on the suboptimality of the candidate: at a KKT point it is zero.
    """
    P = np.asarray(P, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64).ravel()
    h = np.asarray(h, dtype=np.float64).ravel()
    u = np.asarray(u, dtype=np.float64).ravel()
    nu = np.asarray(nu, dtype=np.float64).ravel()
    kappa = G.shape[0]

    slack = G @ u - h
    primal = float(np.max(slack)) if kappa else 0.0
    dual = float(max(0.0, -np.min(nu))) if kappa else 0.0
    stationarity = float(np.max(np.abs(P @ u + q + G.T @ nu))) if u.size else 0.0
    complementarity = float(np.max(np.abs(nu * slack))) if kappa else 0.0
    vp = float(0.5 * u @ P @ u + q @ u)
    vd = float(-h @ nu - 0.5 * u @ P @ u)
    gap = abs(vp - vd) / max(1.0, abs(vp))
    ok = (primal <= primal_tol and dual <= dual_tol
          and stationarity <= stationarity_tol and complementarity <= complementarity_tol)
    return KKTCertificate(primal, dual, stationarity, complementarity, gap, vp, bool(ok))


# --------------------------------------------------------------------------------------
# Exact evaluation of a single active-set candidate
# --------------------------------------------------------------------------------------
class KKTCandidateEvaluator:
    """Evaluate a proposed active set J in O(kappa n + |J|^2 n) float64 work.

    ``P^{-1}`` (or the spectral factors of a singular P) is cached once, so the per
    candidate cost is one small ``|J| x |J|`` solve plus one matrix-vector product.

    P > 0      : u = u* - P^{-1} G_J' nu_J with S_J nu_J = r_J,  S_J = G_J P^{-1} G_J'.
    P >= 0     : the KKT system [[P, G_J'], [G_J, 0]] [u; nu_J] = [-q; h_J] is solved in
                 least squares and the minimum-norm point on the optimal face is selected
                 (null(P) cap null(G_J)), exactly as in exactmpc.exact.singular.
    Degenerate J (G_J rank deficient / LICQ failure): the small system is singular or the
    residual test fails, and the candidate is rejected -- never silently accepted.
    """

    def __init__(self, P, G, *, rcond: float = 1e-12, tol: float = PRIMAL_TOL,
                 dual_tol: float = DUAL_TOL, stationarity_tol: float = STATIONARITY_TOL,
                 complementarity_tol: float = COMPLEMENTARITY_TOL):
        P = np.asarray(P, dtype=np.float64)
        self.P = 0.5 * (P + P.T)
        self.G = np.asarray(G, dtype=np.float64)
        self.n, self.kappa = self.P.shape[0], self.G.shape[0]
        self.rcond = float(rcond)
        self.tol = float(tol)
        self.dual_tol = float(dual_tol)
        self.stationarity_tol = float(stationarity_tol)
        self.complementarity_tol = float(complementarity_tol)

        d = np.linalg.norm(self.G, axis=1)
        d[d == 0.0] = 1.0
        self.row_scale = d
        self.Gn = self.G / d[:, None]

        w, V = np.linalg.eigh(self.P)
        wmax = float(np.max(w)) if w.size else 0.0
        self.singular = bool(w.size == 0 or wmax <= 0.0 or np.min(w) <= rcond * max(wmax, 1.0))
        self.eigenvalues = w
        if self.singular:
            pos = w > rcond * max(wmax, 1.0) if wmax > 0 else np.zeros(w.shape, bool)
            self.V = V[:, pos]
            self.Lambda = w[pos]
            self.N = V[:, ~pos]
            self.Pinv = (self.V @ np.diag(1.0 / self.Lambda) @ self.V.T
                         if self.Lambda.size else np.zeros_like(self.P))
        else:
            self.V = self.N = None
            self.Lambda = w
            self.Pinv = np.linalg.inv(self.P)
        self._subset_cache: dict[tuple[int, ...], np.ndarray | None] = {}
        self._null_cache: dict[tuple[int, ...], np.ndarray] = {}

    # -- helpers -----------------------------------------------------------------
    def _factor(self, J: tuple[int, ...]) -> np.ndarray | None:
        """Cached inverse of S_J = G_J P^{-1} G_J' (normalised rows); None if singular."""
        if J in self._subset_cache:
            return self._subset_cache[J]
        Sinv = None
        if J:
            GnJ = self.Gn[list(J)]
            S = GnJ @ self.Pinv @ GnJ.T
            S = 0.5 * (S + S.T)
            try:
                if np.min(np.linalg.eigvalsh(S)) > self.rcond:
                    Sinv = np.linalg.inv(S)
            except np.linalg.LinAlgError:  # pragma: no cover - defensive
                Sinv = None
        self._subset_cache[J] = Sinv
        return Sinv

    def _null_of(self, J: tuple[int, ...]) -> np.ndarray:
        if J in self._null_cache:
            return self._null_cache[J]
        s = len(J)
        if s == 0:
            GJ = np.zeros((0, self.n))
            M = self.P.copy()
        else:
            GJ = self.G[list(J), :]
            M = np.block([[self.P, GJ.T], [GJ, np.zeros((s, s))]])
        m = M.shape[1]
        _, sv, vt = np.linalg.svd(M, full_matrices=True)
        if sv.size == 0 or sv[0] == 0.0:
            Z = vt.T.copy()
        else:
            rank = int(np.sum(sv > self.rcond * sv[0]))
            Z = vt[rank:].T.copy()
        self._null_cache[J] = Z
        return Z

    def _certificate(self, J, q, h, u, nu):
        return certify(self.P, self.G, q, h, u, nu,
                       primal_tol=self.tol, dual_tol=self.dual_tol,
                       stationarity_tol=self.stationarity_tol,
                       complementarity_tol=self.complementarity_tol)

    # -- public ------------------------------------------------------------------
    def evaluate(self, J: Sequence[int], q, h) -> tuple[np.ndarray, np.ndarray, KKTCertificate]:
        """Return (u, nu, certificate) for the proposed active set J (indices into G)."""
        J = tuple(sorted({int(j) for j in J}))
        if any(j < 0 or j >= self.kappa for j in J):
            raise ValueError("active-set index out of range")
        q = np.asarray(q, dtype=np.float64).ravel()
        h = np.asarray(h, dtype=np.float64).ravel()
        if self.singular:
            return self._evaluate_singular(J, q, h)
        return self._evaluate_pd(J, q, h)

    def _evaluate_pd(self, J, q, h):
        ustar = -self.Pinv @ q
        nu = np.zeros(self.kappa, dtype=np.float64)
        if not J:
            u = ustar
        else:
            Sinv = self._factor(J)
            if Sinv is None:  # G_J not linearly independent -> LICQ fails
                u = ustar
                cert = self._certificate(J, q, h, u, nu)
                return u, nu, _failed(cert)
            idx = list(J)
            rJ = self.Gn[idx] @ ustar - h[idx] / self.row_scale[idx]
            eta = Sinv @ rJ
            u = ustar - self.Pinv @ (self.Gn[idx].T @ eta)
            nu[idx] = eta / self.row_scale[idx]
        cert = self._certificate(J, q, h, u, nu)
        return u, nu, cert

    def _evaluate_singular(self, J, q, h):
        s = len(J)
        idx = list(J)
        if s == 0:
            M = self.P.copy()
            rhs = -q
        else:
            GJ = self.G[idx, :]
            M = np.block([[self.P, GJ.T], [GJ, np.zeros((s, s))]])
            rhs = np.concatenate([-q, h[idx]])
        # least squares with one step of iterative refinement
        x0, *_ = np.linalg.lstsq(M, rhs, rcond=self.rcond)
        res = M @ x0 - rhs
        dx, *_ = np.linalg.lstsq(M, res, rcond=self.rcond)
        x0 = x0 - dx
        res = M @ x0 - rhs
        consistent = np.linalg.norm(res) / (1.0 + np.linalg.norm(rhs)) <= 1e-9
        Z = self._null_of(J)
        Zu = Z[: self.n, :]
        if Z.shape[1] > 0 and Zu.shape[1] > 0:
            t, *_ = np.linalg.lstsq(Zu, -x0[: self.n], rcond=self.rcond)
            x = x0 + Z @ t
        else:
            x = x0
        u = x[: self.n]
        nu = np.zeros(self.kappa, dtype=np.float64)
        if s:
            nu[idx] = x[self.n:]
        cert = self._certificate(J, q, h, u, nu)
        if not consistent:
            cert = _failed(cert)
        return u, nu, cert

    def is_kkt(self, u, nu, q, h) -> KKTCertificate:
        """Certify an externally supplied point (u, nu) for this QP."""
        return self._certificate((), np.asarray(q, float), np.asarray(h, float),
                                 np.asarray(u, float), np.asarray(nu, float))


def _failed(cert: KKTCertificate) -> KKTCertificate:
    cert.ok = False
    return cert


# --------------------------------------------------------------------------------------
# Constraint features (numpy, float64)
# --------------------------------------------------------------------------------------
class ConstraintFeatureBuilder:
    """Scale-invariant per-constraint features for the detectors.

    For every row j of G the network sees the slack of that row at the *unconstrained*
    optimum u* = -P^{+}q, normalised by the size of u*, so the features do not depend on
    the units of the problem. ``prev_active`` (the active set at the previous MPC step)
    enters as a binary feature: temporal persistence is information the network can use.

    F = 10 features per constraint (see ``n_features`` and ``build``).
    """

    n_features = 10

    def __init__(self, P, G):
        P = np.asarray(P, dtype=np.float64)
        P = 0.5 * (P + P.T)
        self.G = np.asarray(G, dtype=np.float64)
        self.n, self.kappa = P.shape[0], self.G.shape[0]
        d = np.linalg.norm(self.G, axis=1)
        d[d == 0.0] = 1.0
        self.row_scale = d
        self.Gn = self.G / d[:, None]
        w, V = np.linalg.eigh(P)
        wmax = float(np.max(w)) if w.size else 0.0
        pos = w > 1e-12 * max(wmax, 1.0) if wmax > 0 else np.zeros(w.shape, bool)
        if pos.all():
            self.Pinv = np.linalg.inv(P)
        elif pos.any():
            Vp = V[:, pos]
            self.Pinv = Vp @ np.diag(1.0 / w[pos]) @ Vp.T
        else:
            self.Pinv = np.zeros_like(P)

    def build(self, q, h, prev_active=None) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).ravel()
        h = np.asarray(h, dtype=np.float64).ravel()
        ustar = -self.Pinv @ q
        m = 1.0 + float(np.linalg.norm(ustar))
        s = (self.Gn @ ustar - h / self.row_scale) / m
        feat = np.empty((self.kappa, self.n_features), dtype=np.float64)
        feat[:, 0] = np.clip(s, -1e3, 1e3)
        feat[:, 1] = np.tanh(s)
        feat[:, 2] = np.clip((self.Gn @ ustar) / m, -1e3, 1e3)
        feat[:, 3] = np.clip((h / self.row_scale) / m, -1e3, 1e3)
        feat[:, 4] = np.log1p(self.row_scale)
        feat[:, 5] = np.clip(self.Gn @ (q / max(1e-300, np.linalg.norm(q) or 1.0)), -1.0, 1.0)
        if prev_active is None:
            feat[:, 6] = 0.0
        else:
            pa = np.asarray(prev_active).ravel().astype(bool)
            feat[:, 6] = pa[: self.kappa].astype(np.float64)
        feat[:, 7] = np.log1p(self.kappa) / 10.0
        # One-step dual active-set refinement: solve the equality-constrained QP on the
        # rows violated at u* (at most n of them, deepest violation first). Its multipliers
        # reveal which of those rows are genuinely active -- a per-constraint network cannot
        # deduce that from the individual slacks alone.
        viol = np.where(s > 0.0)[0]
        if viol.size:
            order = viol[np.argsort(-s[viol])][: max(1, min(self.n, viol.size))]
            GJ = self.Gn[order]
            S = GJ @ self.Pinv @ GJ.T
            S = 0.5 * (S + S.T)
            try:
                eta, *_ = np.linalg.lstsq(S, s[order], rcond=1e-12)
            except np.linalg.LinAlgError:  # pragma: no cover - defensive
                eta = np.zeros(order.size)
            u1 = ustar - self.Pinv @ (GJ.T @ eta)
            m1 = 1.0 + float(np.linalg.norm(u1))
            feat[:, 8] = np.clip((self.Gn @ u1 - h / self.row_scale) / m1, -1e3, 1e3)
            feat[:, 9] = 0.0
            feat[order, 9] = np.sign(eta) * np.log1p(np.abs(eta))
        else:
            feat[:, 8] = feat[:, 0]
            feat[:, 9] = 0.0
        return feat

    def build_batch(self, qs, hs, prevs=None) -> np.ndarray:
        out = [self.build(q, h, None if prevs is None else prevs[i])
               for i, (q, h) in enumerate(zip(qs, hs))]
        return np.stack(out, axis=0) if out else np.zeros((0, self.kappa, self.n_features))


# --------------------------------------------------------------------------------------
# Candidate generation
# --------------------------------------------------------------------------------------
def topk_candidates(logits, k: int, max_uncertain: int = 12) -> list[list[int]]:
    """Beam search over the ``max_uncertain`` constraints closest to p = 1/2.

    Deterministic decisions (p > 1/2 active, p < 1/2 inactive) form the base set; the
    beam branches on include/exclude for the genuinely uncertain rows, scoring each
    partial assignment by its Bernoulli log-likelihood. Duplicate active sets are merged
    and the K highest-scoring distinct sets are returned, best first.
    """
    logits = np.asarray(logits, dtype=np.float64).ravel()
    kappa = logits.size
    k = int(max(1, min(int(k), 2 ** min(kappa, 16))))
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    base = {int(j) for j in np.where(probs > 0.5)[0]}
    n_unc = int(min(max_uncertain, kappa))
    order = np.argsort(np.abs(probs - 0.5))[:n_unc]
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    log1mp = np.log(np.clip(1.0 - probs, 1e-12, 1.0))

    beams: dict[frozenset, float] = {frozenset(base): 0.0}
    for j in order:
        j = int(j)
        nxt: dict[frozenset, float] = {}
        for s, score in beams.items():
            a = frozenset(s | {j})
            v = score + logp[j]
            if v > nxt.get(a, -np.inf):
                nxt[a] = v
            b = frozenset(s - {j})
            v = score + log1mp[j]
            if v > nxt.get(b, -np.inf):
                nxt[b] = v
        beams = dict(sorted(nxt.items(), key=lambda kv: -kv[1])[:k])
    ranked = sorted(beams.items(), key=lambda kv: -kv[1])
    out: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for s, _score in ranked:
        key = tuple(sorted(s))
        if key in seen:
            continue
        seen.add(key)
        out.append(list(key))
        if len(out) >= k:
            break
    return out


# --------------------------------------------------------------------------------------
# Telemetry
# --------------------------------------------------------------------------------------
@dataclass
class Telemetry:
    """Per-run counters. Every field is measured, none is hardcoded."""

    n_samples: int = 0
    top1_hits: int = 0
    topk_hits: int = 0
    persistence_hits: int = 0
    fallbacks: int = 0
    not_found: int = 0
    candidates_checked: int = 0
    latencies_s: list[float] = field(default_factory=list)
    suboptimality: list[float] = field(default_factory=list)
    candidates_available: int = 0

    def add(self, *, hit_rank: int, persistence_hit: bool, fallback: bool,
            found: bool, checked: int, latency_s: float, gap: float, n_candidates: int):
        self.n_samples += 1
        if found:
            if hit_rank == 1:
                self.top1_hits += 1
            if hit_rank >= 1:
                self.topk_hits += 1
            self.suboptimality.append(float(gap))
        else:
            self.not_found += 1
        if persistence_hit:
            self.persistence_hits += 1
        if fallback:
            self.fallbacks += 1
        self.candidates_checked += int(checked)
        self.candidates_available += int(n_candidates)
        self.latencies_s.append(float(latency_s))

    @staticmethod
    def _pct(values, q):
        if not values:
            return float("nan")
        return float(np.percentile(np.asarray(values, dtype=np.float64), q))

    def summary(self) -> dict:
        n = max(self.n_samples, 1)
        lat_ms = [1e3 * v for v in self.latencies_s]
        return {
            "n_samples": self.n_samples,
            "top1_hit_rate": self.top1_hits / n,
            "topk_hit_rate": self.topk_hits / n,
            "persistence_hit_rate": self.persistence_hits / n,
            "fallback_rate": self.fallbacks / n,
            "not_found_rate": self.not_found / n,
            "avg_candidates_checked": self.candidates_checked / n,
            "avg_candidates_available": self.candidates_available / n,
            "max_suboptimality": max(self.suboptimality) if self.suboptimality else float("nan"),
            "latency_ms_p50": self._pct(lat_ms, 50),
            "latency_ms_p95": self._pct(lat_ms, 95),
            "latency_ms_p99": self._pct(lat_ms, 99),
            "latency_ms_mean": float(np.mean(lat_ms)) if lat_ms else float("nan"),
        }


# --------------------------------------------------------------------------------------
# Zero-trust exact solver
# --------------------------------------------------------------------------------------
class ZeroTrustExactSolver:
    """Neural proposal + exact KKT certification + exact fallback.

    Usage
    -----
    >>> solver = ZeroTrustExactSolver(P, G, topk=8)
    >>> out = solver.solve(q, h, model=detector, prev_active=J_prev)
    >>> out["u"], out["nu"], out["active"], out["certified"]

    ``model`` is any callable mapping features (kappa, F) to logits (kappa,)
    (a torch ``nn.Module`` from this module, or ``None`` to use persistence + fallback
    only). No candidate is ever returned without a passing KKT certificate.
    """

    def __init__(self, P, G, *, topk: int = 8, max_uncertain: int = 12,
                 tol: float = PRIMAL_TOL, rcond: float = 1e-12,
                 use_reference: bool = True, hard_negative_limit: int = 20000):
        self.evaluator = KKTCandidateEvaluator(P, G, rcond=rcond, tol=tol)
        self.features = ConstraintFeatureBuilder(P, G)
        self.topk = int(topk)
        self.max_uncertain = int(max_uncertain)
        self.use_reference = bool(use_reference)
        self.hard_negative_limit = int(hard_negative_limit)
        self.hard_negatives: list[dict] = []
        self.telemetry = Telemetry()

    # -- construction helpers -----------------------------------------------------
    @classmethod
    def from_mpc(cls, mpc, **kwargs) -> "ZeroTrustExactSolver":
        """Build from an ``exactmpc.mpc.CondensedMPC`` (fixed P, G)."""
        return cls(mpc.P, mpc.G, **kwargs)

    @property
    def kappa(self) -> int:
        return self.evaluator.kappa

    @property
    def n(self) -> int:
        return self.evaluator.n

    # -- neural logits ------------------------------------------------------------
    def logits(self, feat, model=None) -> np.ndarray | None:
        if model is None:
            return None
        feat = np.asarray(feat, dtype=np.float64)
        if HAS_TORCH and isinstance(model, nn.Module):
            model.eval()
            with torch.no_grad():
                x = torch.as_tensor(feat, dtype=torch.float32).unsqueeze(0)
                out = model(x)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                return out.reshape(-1).to(torch.float64).cpu().numpy()
        out = model(feat)
        return np.asarray(out, dtype=np.float64).ravel()

    # -- reference (exact) solve ---------------------------------------------------
    def reference_solve(self, q, h):
        """Public exact reference solve: (J, u, nu, certificate) or None.

        Used by the data factory to label samples (never by the fast path).
        """
        return self._reference_active_set(q, h)

    def _reference_active_set(self, q, h):
        """Exact reference solve; returns (J, u, nu, certificate) or None."""
        from ..baselines import (HAS_CLARABEL, HAS_DAQP, solve_clarabel, solve_daqp,
                                 solve_slsqp)

        u_ref = None
        statuses = {}
        if HAS_DAQP:
            try:
                u_try, _, _, st = solve_daqp(self.evaluator.P, q, self.evaluator.G, h)
                statuses["daqp"] = st
                if st == "solved":
                    u_ref = u_try
            except Exception as exc:  # pragma: no cover - solver specific failures
                statuses["daqp"] = f"error: {exc}"
        if u_ref is None and HAS_CLARABEL:
            try:
                u_try, _, _, st = solve_clarabel(self.evaluator.P, q, self.evaluator.G, h)
                statuses["clarabel"] = st
                if "Solved" in st:
                    u_ref = u_try
            except Exception as exc:  # pragma: no cover
                statuses["clarabel"] = f"error: {exc}"
        if u_ref is None:
            try:
                u_try, _, ok = solve_slsqp(self.evaluator.P, q, self.evaluator.G, h)
                statuses["slsqp"] = "solved" if ok else "failed"
                if ok:
                    u_ref = u_try
            except Exception as exc:  # pragma: no cover
                statuses["slsqp"] = f"error: {exc}"
        if u_ref is None or np.any(np.isnan(u_ref)):
            return None

        G, n = self.evaluator.G, self.evaluator.n
        scale = 1.0 + float(np.max(np.abs(h))) if h.size else 1.0
        tol_active = 1e-8 * scale
        tight = [int(j) for j in np.where(h - G @ u_ref <= tol_active)[0]]
        if len(tight) > n:  # more tight rows than the dimension cannot satisfy LICQ
            tight = tight[:n]
        J = list(tight)
        best = None
        for _ in range(len(J) + 1):
            if len(J) > n:
                J = J[:n]
            u, nu, cert = self.evaluator.evaluate(J, q, h)
            if cert.ok:
                best = (list(J), u, nu, cert)
                break
            idx = [i for i in J if nu[i] < 0.0]
            if not idx:
                break
            # drop the most negative multiplier and retry (dual active-set refinement)
            J = [i for i in J if i != idx[int(np.argmin(nu[idx]))]]
        if best is not None:
            return best
        # last resort: certify the raw reference point
        nu0 = np.zeros(self.evaluator.kappa)
        cert = self.evaluator.is_kkt(u_ref, nu0, q, h)
        if cert.ok:
            return ([], u_ref, nu0, cert)
        return None

    # -- main entry point ----------------------------------------------------------
    def solve(self, q, h, *, model=None, prev_active=None, feat=None) -> dict:
        """Solve one QP. Returns u, nu, active, certificate, telemetry fields."""
        q = np.asarray(q, dtype=np.float64).ravel()
        h = np.asarray(h, dtype=np.float64).ravel()
        if feat is None:
            feat = self.features.build(q, h, prev_active)
        else:
            feat = np.asarray(feat, dtype=np.float64)
        t0 = time.perf_counter()

        candidates: list[tuple[list[int], str]] = []
        if prev_active is not None:
            Jp = [int(j) for j in np.where(np.asarray(prev_active).ravel()[: self.kappa])[0]]
            candidates.append((Jp, "persistence"))

        logits = self.logits(feat, model)
        nn_candidates = topk_candidates(logits, self.topk, self.max_uncertain) if logits is not None else []
        candidates.extend((J, "network") for J in nn_candidates)

        # dedupe while preserving the required order (persistence, then top-K)
        seen: set[tuple[int, ...]] = set()
        ordered: list[tuple[list[int], str]] = []
        for J, src in candidates:
            key = tuple(sorted(J))
            if key in seen:
                continue
            seen.add(key)
            ordered.append((list(key), src))

        checked = 0
        hit_rank = 0
        persistence_hit = False
        fallback = False
        for rank, (J, src) in enumerate(ordered, start=1):
            checked += 1
            u, nu, cert = self.evaluator.evaluate(J, q, h)
            if cert.ok:
                hit_rank = rank
                persistence_hit = bool(src == "persistence")
                break
        else:
            u = nu = None
            cert = None

        if cert is None and self.use_reference:
            fallback = True
            ref = self._reference_active_set(q, h)
            checked += 1
            if ref is not None:
                J, u, nu, cert = ref
                hit_rank = 0
                self._push_hard_negative(feat, J)
            else:
                elapsed = time.perf_counter() - t0
                self.telemetry.add(hit_rank=0, persistence_hit=False, fallback=True,
                                   found=False, checked=checked, latency_s=elapsed,
                                   gap=float("nan"), n_candidates=len(ordered))
                return {
                    "u": np.full(self.n, np.nan),
                    "nu": np.full(self.kappa, np.nan),
                    "active": np.zeros(self.kappa, dtype=bool),
                    "certified": False,
                    "certificate": None,
                    "active_set": [],
                    "source": "none",
                    "candidates_checked": checked,
                    "latency_ms": 1e3 * elapsed,
                }

        elapsed = time.perf_counter() - t0
        active = np.abs(nu) > 0.0
        active &= np.abs(self.evaluator.G @ u - h) <= max(cert.primal, 1e-12) + 1e-12
        self.telemetry.add(hit_rank=hit_rank, persistence_hit=persistence_hit,
                           fallback=fallback, found=True, checked=checked,
                           latency_s=elapsed, gap=cert.gap,
                           n_candidates=len(ordered))
        return {
            "u": u,
            "nu": nu,
            "active": active,
            "certified": bool(cert.ok),
            "certificate": cert,
            "active_set": [int(j) for j in np.where(active)[0]],
            "source": "fallback" if fallback else ("persistence" if persistence_hit else "network"),
            "candidates_checked": checked,
            "latency_ms": 1e3 * elapsed,
        }

    def _push_hard_negative(self, feat, J):
        if len(self.hard_negatives) >= self.hard_negative_limit:
            return
        self.hard_negatives.append({
            "features": np.asarray(feat, dtype=np.float64).copy(),
            "active_set": np.asarray(sorted(J), dtype=np.int64),
        })

    def solve_batch(self, qs, hs, *, model=None, prevs=None, feats=None) -> list[dict]:
        out = []
        for i, (q, h) in enumerate(zip(qs, hs)):
            out.append(self.solve(q, h, model=model,
                                  prev_active=None if prevs is None else prevs[i],
                                  feat=None if feats is None else feats[i]))
        return out

    def summary(self) -> dict:
        return self.telemetry.summary()

    def reset_telemetry(self) -> None:
        self.telemetry = Telemetry()

    def save_hard_negatives(self, path) -> int:
        """Persist the hard negatives as .npz (features are dense; sets are padded)."""
        import os

        if not self.hard_negatives:
            np.savez(os.fspath(path), features=np.zeros((0, self.kappa, 1)),
                     active_idx=np.zeros((0, 0), dtype=np.int64))
            return 0
        max_a = max(len(h["active_set"]) for h in self.hard_negatives)
        idx = np.full((len(self.hard_negatives), max_a), -1, dtype=np.int64)
        for i, h in enumerate(self.hard_negatives):
            idx[i, : len(h["active_set"])] = h["active_set"]
        feats = np.stack([h["features"] for h in self.hard_negatives], axis=0)
        os.makedirs(os.path.dirname(os.fspath(path)) or ".", exist_ok=True)
        np.savez(os.fspath(path), features=feats, active_idx=idx)
        return len(self.hard_negatives)


# --------------------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------------------
RESNET_PRESETS: dict[str, dict[str, int]] = {
    "100K": {"hidden": 224, "blocks": 1},
    "1M": {"hidden": 512, "blocks": 2},
    "10M": {"hidden": 1600, "blocks": 2},
    "50M": {"hidden": 3500, "blocks": 2},
}

TRANSFORMER_PRESETS: dict[str, dict[str, int]] = {
    "100K": {"d_model": 64, "layers": 2, "nhead": 4},
    "1M": {"d_model": 128, "layers": 4, "nhead": 4},
    "10M": {"d_model": 256, "layers": 8, "nhead": 8},
    "50M": {"d_model": 448, "layers": 16, "nhead": 8},
}

SSM_PRESETS: dict[str, dict[str, int]] = {
    "100K": {"d_model": 96, "layers": 2},
    "1M": {"d_model": 192, "layers": 4},
    "10M": {"d_model": 384, "layers": 8},
    "50M": {"d_model": 640, "layers": 16},
}


def count_parameters(model) -> int:
    """Number of trainable scalar parameters."""
    if HAS_TORCH and isinstance(model, nn.Module):
        return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    total = 0
    for value in vars(model).values():
        if HAS_TORCH and isinstance(value, nn.Module):
            total += count_parameters(value)
        elif HAS_TORCH and isinstance(value, (nn.Parameter,)):
            total += int(value.numel())
        elif HAS_TORCH and isinstance(value, (nn.ModuleList, nn.Sequential)):
            total += sum(count_parameters(m) for m in value)
    return total


class _RMSNorm(_Module):
    """Root-mean-square layer norm (no mean subtraction)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        _require_torch()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


def _norm(dim: int, kind: str):
    if kind == "rms":
        return _RMSNorm(dim)
    if kind == "layer":
        return nn.LayerNorm(dim)
    raise ValueError(f"unknown norm {kind!r}")


class _ResBlock(_Module):
    """Pre-norm residual MLP block: x + W2 SiLU(W1 Norm(x))."""

    def __init__(self, hidden: int, norm: str = "rms", dropout: float = 0.0):
        super().__init__()
        _require_torch()
        self.norm = _norm(hidden, norm)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        h = self.fc1(self.norm(x))
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class ResNetActiveSetDetector(_Module):
    """Residual MLP over per-constraint features.

    Input  (B, kappa, F) -> logits (B, kappa).
    Presets: 100K / 1M / 10M / 50M parameters (see ``RESNET_PRESETS``); pass
    ``preset=`` or explicit ``hidden`` / ``blocks``.
    """

    def __init__(self, feature_dim: int = 10, hidden: int = 224, blocks: int = 1,
                 norm: str = "rms", dropout: float = 0.0, preset: str | None = None):
        super().__init__()
        _require_torch()
        if preset is not None:
            if preset not in RESNET_PRESETS:
                raise ValueError(f"unknown preset {preset!r}; use one of {list(RESNET_PRESETS)}")
            hidden = RESNET_PRESETS[preset]["hidden"]
            blocks = RESNET_PRESETS[preset]["blocks"]
        self.feature_dim = int(feature_dim)
        self.hidden = int(hidden)
        self.n_blocks = int(blocks)
        self.inp = nn.Linear(self.feature_dim, self.hidden)
        self.inp_norm = _norm(self.hidden, norm)
        self.blocks = nn.ModuleList([_ResBlock(self.hidden, norm, dropout)
                                     for _ in range(self.n_blocks)])
        self.out_norm = _norm(self.hidden, norm)
        self.head = nn.Linear(self.hidden, 1)

    def forward(self, x):
        h = self.inp_norm(self.inp(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h)).squeeze(-1)


class _SinusoidalPositional(_Module):
    def __init__(self, dim: int, max_len: int = 4096):
        super().__init__()
        _require_torch()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-np.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.shape[1]].unsqueeze(0).to(x.dtype)


class HorizonTransformerDetector(_Module):
    """Pre-LN Transformer encoder over MPC horizon steps.

    Constraints are grouped into ``n_steps`` blocks of ``block_size`` rows; one token per
    horizon step, so attention cost is O(n_steps^2 * d) instead of O(kappa^2).
    Input (B, kappa, F) -> logits (B, kappa), with ``n_steps * block_size >= kappa``.
    """

    def __init__(self, feature_dim: int = 10, block_size: int = 8, n_steps: int = 16,
                 d_model: int = 128, nhead: int = 4, layers: int = 4,
                 dim_feedforward: int | None = None, dropout: float = 0.0,
                 preset: str | None = None):
        super().__init__()
        _require_torch()
        if preset is not None:
            if preset not in TRANSFORMER_PRESETS:
                raise ValueError(f"unknown preset {preset!r}")
            cfg = TRANSFORMER_PRESETS[preset]
            d_model, layers, nhead = cfg["d_model"], cfg["layers"], cfg["nhead"]
        self.block_size = int(block_size)
        self.n_steps = int(n_steps)
        self.d_model = int(d_model)
        ff = int(dim_feedforward or 4 * d_model)
        self.inp = nn.Linear(self.block_size * feature_dim, d_model)
        self.pos = _SinusoidalPositional(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(layers), enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.block_size)

    def forward(self, x):
        B, kappa, F = x.shape
        pad = self.n_steps * self.block_size - kappa
        if pad < 0:
            raise ValueError(
                f"kappa={kappa} exceeds n_steps*block_size="
                f"{self.n_steps * self.block_size}; increase n_steps"
            )
        if pad:
            x = torch.cat([x, x.new_zeros(B, pad, F)], dim=1)
        tok = self.inp(x.reshape(B, self.n_steps, self.block_size * F))
        tok = self.pos(tok)
        h = self.encoder(tok)
        logits = self.head(self.out_norm(h)).reshape(B, self.n_steps * self.block_size)
        return logits[:, :kappa]


class _GatedDepthwiseConv(_Module):
    """Gated depthwise convolution over the step axis: O(N * d * k)."""

    def __init__(self, dim: int, kernel: int = 3):
        super().__init__()
        _require_torch()
        self.conv = nn.Conv1d(dim, 2 * dim, kernel_size=kernel, padding=kernel // 2, groups=dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):  # x (B, N, d)
        B, N, d = x.shape
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B, N, 2d)
        a, b = y.chunk(2, dim=-1)
        return self.proj(a * torch.sigmoid(b))


class _SelectiveRecurrence(_Module):
    """Linear-time gated recurrence y_t = a_t * y_{t-1} + (1 - a_t) * x_t."""

    def __init__(self, dim: int):
        super().__init__()
        _require_torch()
        self.log_decay = nn.Parameter(torch.zeros(dim))
        self.gate = nn.Linear(dim, dim)

    def forward(self, x):  # x (B, N, d)
        a = torch.sigmoid(self.log_decay)  # (d,), broadcasts over the batch
        gate = torch.sigmoid(self.gate(x))
        y = x[:, 0]
        ys = [y]
        for t in range(1, x.shape[1]):
            y = a * y + (1.0 - a) * gate[:, t] * x[:, t]
            ys.append(y)
        return torch.stack(ys, dim=1)


class _SSMBlock(_Module):
    def __init__(self, dim: int, norm: str = "rms", kernel: int = 3):
        super().__init__()
        _require_torch()
        self.norm = _norm(dim, norm)
        self.conv = _GatedDepthwiseConv(dim, kernel)
        self.ssm = _SelectiveRecurrence(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.SiLU(), nn.Linear(2 * dim, dim))

    def forward(self, x):
        h = self.norm(x)
        h = self.ssm(self.conv(h))
        return x + self.mlp(self.norm(h))


class SSMHorizonDetector(_Module):
    """Linear-time sequence model (gated depthwise conv + linear recurrence).

    One token per MPC step, O(N) in the horizon length and O(N) memory apart from the
    recurrence stack. Input (B, kappa, F) -> logits (B, kappa).
    """

    def __init__(self, feature_dim: int = 10, block_size: int = 8, n_steps: int = 16,
                 d_model: int = 192, layers: int = 2, kernel: int = 3,
                 norm: str = "rms", preset: str | None = None):
        super().__init__()
        _require_torch()
        if preset is not None:
            if preset not in SSM_PRESETS:
                raise ValueError(f"unknown preset {preset!r}")
            cfg = SSM_PRESETS[preset]
            d_model, layers = cfg["d_model"], cfg["layers"]
        self.block_size = int(block_size)
        self.n_steps = int(n_steps)
        self.d_model = int(d_model)
        self.inp = nn.Linear(self.block_size * feature_dim, d_model)
        self.pos = _SinusoidalPositional(d_model)
        self.blocks = nn.ModuleList([_SSMBlock(d_model, norm, kernel) for _ in range(int(layers))])
        self.out_norm = _norm(d_model, norm)
        self.head = nn.Linear(d_model, self.block_size)

    def forward(self, x):
        B, kappa, F = x.shape
        pad = self.n_steps * self.block_size - kappa
        if pad < 0:
            raise ValueError(
                f"kappa={kappa} exceeds n_steps*block_size="
                f"{self.n_steps * self.block_size}; increase n_steps"
            )
        if pad:
            x = torch.cat([x, x.new_zeros(B, pad, F)], dim=1)
        tok = self.pos(self.inp(x.reshape(B, self.n_steps, self.block_size * F)))
        for blk in self.blocks:
            tok = blk(tok)
        logits = self.head(self.out_norm(tok)).reshape(B, self.n_steps * self.block_size)
        return logits[:, :kappa]


ARCHITECTURES = {
    "resnet": ResNetActiveSetDetector,
    "transformer": HorizonTransformerDetector,
    "ssm": SSMHorizonDetector,
}
PRESETS = {"resnet": RESNET_PRESETS, "transformer": TRANSFORMER_PRESETS, "ssm": SSM_PRESETS}


def build_detector(arch: str = "resnet", param_scale: str = "100K", *,
                   feature_dim: int | None = None, kappa: int | None = None,
                   block_size: int = 8, **kwargs):
    """Factory: architecture + parameter preset, sized for a given kappa."""
    if feature_dim is None:
        feature_dim = ConstraintFeatureBuilder.n_features
    arch = arch.lower()
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown arch {arch!r}; use one of {list(ARCHITECTURES)}")
    if arch == "resnet":
        return ResNetActiveSetDetector(feature_dim=feature_dim, preset=param_scale, **kwargs)
    n_steps = int(kwargs.pop("n_steps", int(np.ceil((kappa or 1) / block_size))))
    cls = ARCHITECTURES[arch]
    return cls(feature_dim=feature_dim, block_size=block_size, n_steps=n_steps,
               preset=param_scale, **kwargs)


def predict_logits(model, features, *, batch_size: int = 64) -> np.ndarray:
    """Run the detector on a numpy feature array (B, kappa, F) -> logits (B, kappa)."""
    _require_torch()
    model.eval()
    feats = np.asarray(features, dtype=np.float32)
    out = []
    with torch.no_grad():
        for start in range(0, feats.shape[0], batch_size):
            x = torch.as_tensor(feats[start:start + batch_size])
            out.append(model(x).to(torch.float64).cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, feats.shape[1]))
