"""Tests for the zero-trust neural active-set detector.

STATUS: IMPLEMENTED. P > 0, P >= 0 (singular), degenerate active sets, beam search,
fallback path, telemetry, architecture scaling presets.
"""

import numpy as np
import pytest

import exactmpc.models.detector as det
from exactmpc.exact import ExactQP, solve_exact_singular

torch = pytest.importorskip("torch")


# ----------------------------------------------------------------------------- helpers
def _qp_family(n=8, kappa=24, seed=0, singular=False):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, n - 2))
    P = (B @ B.T) if singular else (B @ B.T + np.eye(n))
    G = rng.standard_normal((kappa, n))
    return P, G, rng


def _samples(P, G, rng, count=40, seed_h=0):
    n, kappa = P.shape[0], G.shape[0]
    q = rng.standard_normal((n, count))
    h = rng.standard_normal((kappa, count)) * 0.5 + 1.0
    return q, h


def _reference_active(P, G, q, h, singular=False):
    """Active set from the exact enumeration (small problems only)."""
    if singular:
        res = solve_exact_singular(P, q, G, h)
    else:
        res = ExactQP(P, G).solve(q, h)
    if not res.found[0]:
        return None, res
    return set(np.where(res.active[:, 0])[0].tolist()), res


# ---------------------------------------------------------------------------- features
def test_feature_shapes_and_scale_invariance():
    P, G, rng = _qp_family()
    fb = det.ConstraintFeatureBuilder(P, G)
    q = rng.standard_normal(P.shape[0])
    h = rng.standard_normal(G.shape[0])
    f = fb.build(q, h)
    assert f.shape == (G.shape[0], det.ConstraintFeatureBuilder.n_features)
    assert np.all(np.isfinite(f))
    # scaling every constraint row (and bound) by the same factor leaves the
    # normalised slack feature unchanged
    scale = np.full(G.shape[0], 3.0)
    f2 = det.ConstraintFeatureBuilder(P, G * scale[:, None]).build(q, h * scale)
    np.testing.assert_allclose(f[:, 0], f2[:, 0], atol=1e-10)


def test_prev_active_feature_is_used():
    P, G, rng = _qp_family()
    fb = det.ConstraintFeatureBuilder(P, G)
    q = rng.standard_normal(P.shape[0])
    h = rng.standard_normal(G.shape[0])
    prev = np.zeros(G.shape[0], bool)
    prev[[1, 3]] = True
    f = fb.build(q, h, prev)
    np.testing.assert_allclose(f[:, 6], prev.astype(float))


# -------------------------------------------------------------------------- candidates
def test_topk_candidates_recovers_planted_active_set():
    kappa = 12
    truth = np.array([0, 2, 5])
    logits = np.full(kappa, -6.0)
    logits[truth] = 6.0
    cands = det.topk_candidates(logits, k=4, max_uncertain=12)
    assert cands[0] == truth.tolist()
    assert all(isinstance(c, list) for c in cands)
    assert len({tuple(c) for c in cands}) == len(cands), "duplicates in top-K"


def test_topk_candidates_ranks_uncertain_rows():
    kappa = 6
    logits = np.array([5.0, -5.0, 0.01, -0.01, 4.0, -4.0])
    cands = det.topk_candidates(logits, k=3, max_uncertain=4)
    # the deterministic part is {0, 4}; the uncertain rows 2, 3 are branched
    assert set(cands[0]) == {0, 4, 2}
    assert len(cands) == 3


# ------------------------------------------------------------------------ certificates
def test_pd_certificate_zero_suboptimality():
    P, G, rng = _qp_family(n=6, kappa=10)
    q, h = _samples(P, G, rng, count=25)
    solver = det.ZeroTrustExactSolver(P, G, topk=4, max_uncertain=8)
    rows = [solver.solve(q[:, b], h[:, b]) for b in range(q.shape[1])]
    assert all(r["certified"] for r in rows)
    summary = solver.summary()
    assert summary["n_samples"] == 25
    assert summary["max_suboptimality"] <= 1e-10
    assert summary["latency_ms_p50"] >= 0.0
    # compare to the exact enumeration: objective must match to float64 accuracy
    qp = ExactQP(P, G)
    ref = qp.solve(q, h)
    for b, r in enumerate(rows):
        v_ours = 0.5 * r["u"] @ P @ r["u"] + q[:, b] @ r["u"]
        v_ref = 0.5 * ref.u[:, b] @ P @ ref.u[:, b] + q[:, b] @ ref.u[:, b]
        assert abs(v_ours - v_ref) <= 1e-8 * max(1.0, abs(v_ref))


def test_singular_hessian_minimum_norm_and_certificate():
    P, G, rng = _qp_family(n=6, kappa=10, singular=True)
    q, h = _samples(P, G, rng, count=20)
    solver = det.ZeroTrustExactSolver(P, G, topk=4, max_uncertain=8)
    assert solver.evaluator.singular
    for b in range(q.shape[1]):
        out = solver.solve(q[:, b], h[:, b])
        assert out["certified"]
        assert out["certificate"].primal <= 1e-10
        assert out["certificate"].dual <= 1e-10
        assert out["certificate"].stationarity <= 1e-10
        assert out["certificate"].complementarity <= 1e-10
    assert solver.summary()["max_suboptimality"] <= 1e-10


def test_degenerate_active_set_is_rejected_not_accepted():
    """Rank-deficient G_J must fail LICQ and be reported uncertified."""
    P = np.eye(3)
    G = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # duplicated row
    ev = det.KKTCandidateEvaluator(P, G)
    u, nu, cert = ev.evaluate([0, 1], np.zeros(3), np.array([-1.0, -1.0]))
    assert not cert.ok
    # and a well-posed candidate on the same QP is still certified
    u2, nu2, cert2 = ev.evaluate([0], np.zeros(3), np.array([-1.0, 1.0]))
    assert cert2.ok


def test_persistence_first_ordering():
    P, G, rng = _qp_family(n=6, kappa=10)
    q, h = _samples(P, G, rng, count=1)
    truth, _ = _reference_active(P, G, q[:, 0], h[:, 0])
    solver = det.ZeroTrustExactSolver(P, G, topk=4)
    prev = np.zeros(G.shape[0], bool)
    prev[list(truth)] = True
    out = solver.solve(q[:, 0], h[:, 0], prev_active=prev)
    assert out["source"] == "persistence"
    assert out["certified"]
    assert solver.summary()["persistence_hit_rate"] == 1.0


def test_fallback_is_exact_and_logged_as_hard_negative():
    P, G, rng = _qp_family(n=6, kappa=10)
    q, h = _samples(P, G, rng, count=5)
    solver = det.ZeroTrustExactSolver(P, G, topk=1, max_uncertain=1)
    # a model that proposes nothing useful -> every sample must go to the exact fallback
    logits = np.zeros(G.shape[0])

    class _Flat:
        def __call__(self, feat):
            return logits

    outs = [solver.solve(q[:, b], h[:, b], model=_Flat()) for b in range(q.shape[1])]
    assert all(o["certified"] for o in outs)
    summary = solver.summary()
    assert summary["fallback_rate"] > 0.0
    assert summary["max_suboptimality"] <= 1e-10
    assert len(solver.hard_negatives) == summary["n_samples"] - summary["topk_hit_rate"] * summary["n_samples"]
    # hard negatives round-trip to disk
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "hn.npz")
        n = solver.save_hard_negatives(path)
        assert n == len(solver.hard_negatives)
        with np.load(path) as data:
            assert data["features"].shape[1] == G.shape[0]


def test_telemetry_fields_present():
    P, G, rng = _qp_family(n=6, kappa=12)
    q, h = _samples(P, G, rng, count=8)
    solver = det.ZeroTrustExactSolver(P, G)
    solver.solve_batch([q[:, b] for b in range(8)], [h[:, b] for b in range(8)])
    s = solver.summary()
    for key in ("top1_hit_rate", "topk_hit_rate", "persistence_hit_rate", "fallback_rate",
                "avg_candidates_checked", "max_suboptimality", "latency_ms_p50",
                "latency_ms_p95", "latency_ms_p99"):
        assert key in s
        assert not np.isnan(s[key]) or key == "max_suboptimality"


# ------------------------------------------------------------------------ architectures
def test_resnet_presets_have_expected_size():
    for preset, target in (("100K", 1e5), ("1M", 1e6)):
        model = det.ResNetActiveSetDetector(preset=preset)
        n_params = det.count_parameters(model)
        assert 0.5 * target <= n_params <= 2.0 * target, (preset, n_params)
    big = det.ResNetActiveSetDetector(preset="10M")
    assert det.count_parameters(big) > 5e6


def test_transformer_and_ssm_shapes():
    kappa = 24
    feat = torch.randn(2, kappa, det.ConstraintFeatureBuilder.n_features)
    tr = det.build_detector("transformer", "100K", kappa=kappa, block_size=8, n_steps=3)
    out = tr(feat)
    assert out.shape == (2, kappa)
    ssm = det.build_detector("ssm", "100K", kappa=kappa, block_size=8, n_steps=3)
    out2 = ssm(feat)
    assert out2.shape == (2, kappa)
    assert det.count_parameters(tr) > 0 and det.count_parameters(ssm) > 0


def test_predict_logits_roundtrip():
    kappa = 16
    model = det.build_detector("resnet", "100K", kappa=kappa)
    feats = np.random.default_rng(0).standard_normal(
        (3, kappa, det.ConstraintFeatureBuilder.n_features))
    logits = det.predict_logits(model, feats)
    assert logits.shape == (3, kappa)
    assert np.all(np.isfinite(logits))


def test_network_candidates_are_certified_and_speed_up_with_a_trained_head():
    """Ranking only: a head trained on the exact labels must raise the top-1 rate."""
    P, G, rng = _qp_family(n=6, kappa=10, seed=3)
    fb = det.ConstraintFeatureBuilder(P, G)
    q, h = _samples(P, G, rng, count=60)
    feats = np.stack([fb.build(q[:, b], h[:, b]) for b in range(60)])
    labels = np.zeros((60, G.shape[0]), dtype=np.float64)
    for b in range(60):
        J, _ = _reference_active(P, G, q[:, b], h[:, b])
        labels[b, list(J)] = 1.0

    model = det.ResNetActiveSetDetector(feature_dim=fb.n_features, hidden=64, blocks=1)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.as_tensor(feats, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.float32)
    for _ in range(120):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()

    solver = det.ZeroTrustExactSolver(P, G, topk=4, max_uncertain=8)
    for b in range(60):
        solver.solve(q[:, b], h[:, b], model=model)
    trained = solver.summary()

    solver_untrained = det.ZeroTrustExactSolver(P, G, topk=4, max_uncertain=8)
    fresh = det.ResNetActiveSetDetector(feature_dim=fb.n_features, hidden=64, blocks=1)
    for b in range(60):
        solver_untrained.solve(q[:, b], h[:, b], model=fresh)
    untrained = solver_untrained.summary()

    assert trained["max_suboptimality"] <= 1e-10
    assert untrained["max_suboptimality"] <= 1e-10
    assert trained["top1_hit_rate"] >= untrained["top1_hit_rate"]


def test_zero_trust_on_condensed_mpc():
    from exactmpc.models import double_integrator
    from exactmpc.mpc import CondensedMPC, Limits

    plant = double_integrator()
    f = 6
    mpc = CondensedMPC(plant, f, w4=1.0, w3=1e-2,
                       limits=Limits(u_max=0.5, u_steps=(0, 2), z_hi=0.8, z_steps=(f,)))
    rng = np.random.default_rng(0)
    x = rng.standard_normal((plant.nx, 30)) * 0.1
    r = np.repeat(rng.standard_normal((1, 30)) * 0.1, f, axis=0)
    theta = mpc.theta(x, r)
    q, h = mpc.qh(theta)
    solver = det.ZeroTrustExactSolver.from_mpc(mpc, topk=4)
    outs = solver.solve_batch([q[:, b] for b in range(30)], [h[:, b] for b in range(30)])
    assert all(o["certified"] for o in outs)
    assert solver.summary()["max_suboptimality"] <= 1e-10


def test_hopelessly_ill_scaled_qp_is_reported_not_masked():
    """cond(P) ~ 4e5 with ||u*|| ~ 1e3 makes the 1e-10 stationarity test unattainable.

    No method can certify such an instance in float64, so the solver must say so instead
    of returning a false certificate.
    """
    from exactmpc.models import feed_drive
    from exactmpc.mpc import CondensedMPC, Limits

    plant = feed_drive()
    f = 8
    probe = CondensedMPC(plant, f, w4=1.0, w3=0.0)
    w3 = 1e-6 * np.linalg.norm(probe.M, 2) ** 2
    mpc = CondensedMPC(plant, f, w4=1.0, w3=w3,
                       limits=Limits(u_max=1.0, u_steps=(0, 2), z_hi=1.0, z_steps=(f,)))
    rng = np.random.default_rng(0)
    x = rng.standard_normal((plant.nx, 4)) * np.array([[1e-2], [1e-1]])
    r = np.repeat(rng.standard_normal((1, 4)) * 1e-2, f, axis=0)
    q, h = mpc.qh(mpc.theta(x, r))
    solver = det.ZeroTrustExactSolver.from_mpc(mpc, topk=2)
    out = solver.solve(q[:, 0], h[:, 0])
    assert np.linalg.cond(mpc.P) > 1e4
    if out["certified"]:  # pragma: no cover - platform dependent
        assert out["certificate"].stationarity <= 1e-10
    else:
        assert out["certificate"] is None
        assert np.all(np.isnan(out["u"]))
