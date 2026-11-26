import numpy as np
import pytest

from exactmpc.baselines import (HAS_CLARABEL, HAS_DAQP, HAS_OSQP, solve_clarabel,
                                solve_daqp, solve_osqp, solve_slsqp)
import exactmpc.baselines.qp_solvers as qp_solvers


def _available():
    out = []
    if HAS_OSQP:
        out.append(pytest.param(solve_osqp, id="osqp"))
    if HAS_DAQP:
        out.append(pytest.param(solve_daqp, id="daqp"))
    if HAS_CLARABEL:
        out.append(pytest.param(solve_clarabel, id="clarabel"))
    return out


SOLVERS = _available()


def _random_qp(rng, n=4, m=6):
    A = rng.standard_normal((n, n))
    P = A.T @ A + np.eye(n)
    q = rng.standard_normal(n)
    G = rng.standard_normal((m, n))
    x0 = -np.linalg.solve(P, q)
    h = np.abs(G @ x0) + 1.0
    return P, q, G, h


def _is_solved(status):
    return str(status).lower().startswith("solved")


@pytest.mark.parametrize("solver", SOLVERS)
def test_random_convex_qp_matches_slsqp(solver):
    rng = np.random.default_rng(0)
    for _ in range(5):
        P, q, G, h = _random_qp(rng)
        ref, _, _ = solve_slsqp(P, q, G, h)
        u, elapsed, iters, status = solver(P, q, G, h)
        assert _is_solved(status), status
        assert np.allclose(u, ref, atol=1e-5)
        assert elapsed >= 0
        assert iters >= 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_unconstrained(solver):
    rng = np.random.default_rng(1)
    n = 4
    A = rng.standard_normal((n, n))
    P = A.T @ A + np.eye(n)
    q = rng.standard_normal(n)
    G = np.zeros((0, n))
    h = np.zeros(0)
    expected = -np.linalg.solve(P, q)
    u, elapsed, iters, status = solver(P, q, G, h)
    assert _is_solved(status), status
    assert np.allclose(u, expected, atol=1e-6)
    assert elapsed >= 0
    assert iters >= 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_infeasible(solver):
    P = np.eye(2)
    q = np.zeros(2)
    G = np.array([[1.0, 0.0], [-1.0, 0.0]])
    h = np.array([-1.0, -2.0])
    u, elapsed, iters, status = solver(P, q, G, h)
    assert not _is_solved(status)
    assert np.all(np.isnan(u))
    assert elapsed >= 0
    assert iters >= 0


@pytest.mark.parametrize("solver", SOLVERS)
def test_warm_start(solver):
    rng = np.random.default_rng(2)
    P, q, G, h = _random_qp(rng)
    x0 = np.zeros(P.shape[0])
    u, elapsed, iters, status = solver(P, q, G, h, x0=x0)
    assert _is_solved(status), status
    assert np.all(np.isfinite(u))
    assert elapsed >= 0
    assert iters >= 0


def test_solver_availability_flags_match_imports():
    assert HAS_OSQP == (qp_solvers._osqp is not None)
    assert HAS_DAQP == (qp_solvers._daqp is not None)
    assert HAS_CLARABEL == (qp_solvers._clarabel is not None)


@pytest.mark.parametrize("name,func,flag", [
    ("osqp", solve_osqp, "_osqp"),
    ("daqp", solve_daqp, "_daqp"),
    ("clarabel", solve_clarabel, "_clarabel"),
])
def test_missing_solver_raises_clean_error(monkeypatch, name, func, flag):
    """A missing optional solver must raise a clear RuntimeError, not an ImportError at import."""
    monkeypatch.setattr(qp_solvers, flag, None)
    P = np.eye(2)
    with pytest.raises(RuntimeError, match=name):
        func(P, np.zeros(2), np.ones((2, 2)), np.ones(2))
