import numpy as np

from exactmpc.models import Plant
from exactmpc.mpc import CondensedMPC


def test_condense_multi_mpc_cost():
    A = np.array([[1.0, 0.1], [0.0, 1.0]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0], [0.0, 1.0]])
    plant = Plant("mo", A, B, C, 0.1)
    mpc = CondensedMPC(plant, f=4, w4=2.0, w3=0.3)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2)
    r = rng.standard_normal(4 * 2)
    u = rng.standard_normal(4 * 1)
    theta = mpc.theta(x, r)
    q, _ = mpc.qh(theta)
    qp_cost = 0.5 * u @ mpc.P @ u + q[:, 0] @ u + mpc.constant(theta)[0]
    e = r - mpc.O @ x - mpc.M @ u
    direct = 2.0 * (e @ e) + 0.3 * (u @ u)
    np.testing.assert_allclose(qp_cost, direct, rtol=1e-10)


def test_condense_multi_output_simulation():
    A = np.array([[1.0, 0.1], [0.0, 1.0]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0], [0.0, 1.0]])
    plant = Plant("mo", A, B, C, 0.1)
    from exactmpc.mpc import condense
    f = 5
    O, M = condense(plant, f)
    assert O.shape == (f * 2, 2)
    assert M.shape == (f * 2, f * 1)
    x0 = np.array([0.3, -0.1])
    u = np.arange(f, dtype=float)
    x = x0.copy()
    zs = []
    for k in range(f):
        x = A @ x + B @ np.array([u[k]])
        zs.append(C @ x)
    zs = np.array(zs).ravel()
    np.testing.assert_allclose(O @ x0 + M @ u, zs, atol=1e-12)
