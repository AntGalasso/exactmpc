import numpy as np
import pytest

from exactmpc.baselines import solve_osqp, solve_daqp, solve_slsqp


def _random_qp(rng, n=4, m=6):
    A = rng.standard_normal((n, n))
    P = A.T @ A + np.eye(n)
    q = rng.standard_normal(n)
    G = rng.standard_normal((m, n))
    x0 = -np.linalg.solve(P, q)
    h = np.abs(G @ x0) + 1.0
    return P, q, G, h


def test_random_convex_qp_matches_slsqp():
    rng = np.random.default_rng(0)
    for _ in range(5):
        P, q, G, h = _random_qp(rng)
        ref, _, _ = solve_slsqp(P, q, G, h)
        for solver in (solve_osqp, solve_daqp):
            u, elapsed, iters, status = solver(P, q, G, h)
            assert status == "solved"
            assert np.allclose(u, ref, atol=1e-5)
            assert elapsed >= 0
            assert iters >= 0


def test_unconstrained():
    rng = np.random.default_rng(1)
    n = 4
    A = rng.standard_normal((n, n))
    P = A.T @ A + np.eye(n)
    q = rng.standard_normal(n)
    G = np.zeros((0, n))
    h = np.zeros(0)
    expected = -np.linalg.solve(P, q)
    for solver in (solve_osqp, solve_daqp):
        u, elapsed, iters, status = solver(P, q, G, h)
        assert status == "solved"
        assert np.allclose(u, expected, atol=1e-6)
        assert elapsed >= 0
        assert iters >= 0


def test_infeasible():
    P = np.eye(2)
    q = np.zeros(2)
    G = np.array([[1.0, 0.0], [-1.0, 0.0]])
    h = np.array([-1.0, -2.0])
    for solver in (solve_osqp, solve_daqp):
        u, elapsed, iters, status = solver(P, q, G, h)
        assert status != "solved"
        assert np.all(np.isnan(u))
        assert elapsed >= 0
        assert iters >= 0


def test_warm_start():
    rng = np.random.default_rng(2)
    P, q, G, h = _random_qp(rng)
    x0 = np.zeros(P.shape[0])
    for solver in (solve_osqp, solve_daqp):
        u, elapsed, iters, status = solver(P, q, G, h, x0=x0)
        assert status == "solved"
        assert np.all(np.isfinite(u))
        assert elapsed >= 0
        assert iters >= 0
