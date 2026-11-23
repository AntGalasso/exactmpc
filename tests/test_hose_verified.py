import numpy as np

from exactmpc.baselines import is_feasible, qp_cost, shifted_candidate, verified_select


def test_is_feasible():
    G = np.array([[1.0, 0.0], [-1.0, 0.0]])
    h = np.array([0.5, -0.5])
    assert is_feasible(G, h, np.array([0.5, 0.0]))
    assert not is_feasible(G, h, np.array([1.0, 0.0]))


def test_shifted_candidate_shape():
    u_prev = np.arange(12, dtype=float)
    out = shifted_candidate(u_prev, terminal_u=99.0, f=3, nu=2)
    assert out.shape == (6,)
    assert np.allclose(out[4:], [99.0, 99.0])


def test_verified_select_naive():
    P = np.eye(4)
    q = np.zeros(4)
    G = np.zeros((0, 4))
    h = np.array([])
    u_hat = np.array([0.1, 0.1, 0.1, 0.1])
    u_shift = np.array([0.5, 0.5, 0.5, 0.5])
    u_exact = np.array([0.2, 0.2, 0.2, 0.2])
    res, tag = verified_select(u_hat, u_shift, u_exact, P, q, G, h)
    assert tag == "naive"
    np.testing.assert_allclose(res, u_hat)


def test_verified_select_exact():
    P = np.eye(4)
    q = np.zeros(4)
    G = np.array([[1.0, 0, 0, 0]])
    h = np.array([0.05])
    u_hat = np.array([1.0, 0.0, 0.0, 0.0])  # infeasible
    u_shift = np.array([0.0, 0.0, 0.0, 0.0])
    u_exact = np.array([0.0, 0.0, 0.0, 0.0])
    res, tag = verified_select(u_hat, u_shift, u_exact, P, q, G, h)
    assert tag == "exact"
