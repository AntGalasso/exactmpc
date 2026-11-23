import numpy as np

from exactmpc.planner import ExactMPCLayer


def _setup():
    rng = np.random.default_rng(0)
    P = np.array([[2.0, 0.5], [0.5, 1.0]])
    G = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    Qth = rng.standard_normal((2, 3))
    Hth = rng.standard_normal((3, 3))
    h0 = np.array([1.0, 1.0, 1.0])
    q0 = np.array([0.0, 0.0])
    layer = ExactMPCLayer(P, G, Qth, Hth, h0=h0, q0=q0)
    theta = np.array([0.1, -0.2, 0.3])
    return layer, theta


def test_backward_finite_diff():
    layer, theta = _setup()
    u, price, res = layer.forward(theta)
    assert res.found[0]
    grad_u = np.array([1.0, 0.0])
    g = layer.backward(grad_u, theta)
    eps = 1e-5
    fd = np.zeros(3)
    for i in range(3):
        tp = theta.copy(); tp[i] += eps
        tm = theta.copy(); tm[i] -= eps
        up, _, _ = layer.forward(tp)
        um, _, _ = layer.forward(tm)
        fd[i] = (up[0] - um[0]) / (2 * eps)
    np.testing.assert_allclose(g, fd, atol=1e-4)


def test_price_grad_finite_diff():
    layer, theta = _setup()
    u, price, res = layer.forward(theta)
    pg = layer.price_grad(theta)
    eps = 1e-5
    fd = np.zeros(3)
    for i in range(3):
        tp = theta.copy(); tp[i] += eps
        tm = theta.copy(); tm[i] -= eps
        _, pp, _ = layer.forward(tp)
        _, pm, _ = layer.forward(tm)
        fd[i] = (pp - pm) / (2 * eps)
    np.testing.assert_allclose(pg, fd, atol=1e-4)


def test_batch():
    layer, theta = _setup()
    Th = np.column_stack([theta, theta * 0.5])
    u, price, res = layer.forward(Th)
    assert u.shape == (2, 2)
    assert price.shape == (2,)
    g = layer.backward(np.ones((2, 2)), Th)
    assert g.shape == (3, 2)
    pg = layer.price_grad(Th)
    assert pg.shape == (3, 2)
