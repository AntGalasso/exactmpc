import numpy as np

from exactmpc.models import Plant
from exactmpc.mpc import condense


def test_condense_multi_output():
    A = np.array([[1.0, 0.2], [0.0, 1.0]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0], [0.0, 1.0]])
    plant = Plant("mo", A, B, C, 0.1)
    f = 6
    O, M = condense(plant, f)
    assert O.shape == (f * 2, 2)
    assert M.shape == (f * 2, f * 1)
    x0 = np.array([0.3, -0.1])
    u = np.arange(f, dtype=float)
    # simulate
    x = x0.copy()
    zs = []
    for k in range(f):
        x = A @ x + B @ np.array([u[k]])
        zs.append(C @ x)
    zs = np.array(zs).ravel()
    np.testing.assert_allclose(O @ x0 + M @ u, zs, atol=1e-12)


def test_condensed_mpc_rejects_multi_output():
    A = np.eye(2)
    B = np.eye(2)
    C = np.eye(2)
    plant = Plant("mo2", A, B, C, 0.1)
    from exactmpc.mpc import CondensedMPC
    try:
        CondensedMPC(plant, f=3)
    except NotImplementedError as e:
        assert "single-output" in str(e) or "ny" in str(e)
    else:
        raise AssertionError("expected NotImplementedError")
