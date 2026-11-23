import numpy as np

from exactmpc.baselines import OptNetLayer


def test_optnet_forward_backward_finite_diff():
    P = np.array([[2.0, 0.5], [0.5, 1.0]])
    G = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    layer = OptNetLayer(P, G)
    q = np.array([0.3, -0.2])
    h = np.array([0.5, 0.4, 0.6, 0.3])
    u, res = layer.forward(q, h)
    assert res.found[0]
    # loss = sum u^2
    grad_u = 2 * u  # (n,) if u 1D? u shape (n,) due to squeeze
    gu = np.asarray(grad_u, dtype=float).reshape(-1)
    gq, gh = layer.backward(gu, q, h)
    # finite differences for q
    eps = 1e-5
    fd_q = np.zeros(2)
    for i in range(2):
        qp = q.copy(); qp[i] += eps
        qm = q.copy(); qm[i] -= eps
        up, _ = layer.forward(qp, h)
        um, _ = layer.forward(qm, h)
        fd_q[i] = (np.sum((up.ravel())**2) - np.sum((um.ravel())**2)) / (2 * eps)
    np.testing.assert_allclose(gq.ravel(), fd_q, atol=1e-4)
    # finite differences for h
    fd_h = np.zeros(4)
    for i in range(4):
        hp = h.copy(); hp[i] += eps
        hm = h.copy(); hm[i] -= eps
        up, _ = layer.forward(q, hp)
        um, _ = layer.forward(q, hm)
        fd_h[i] = (np.sum((up.ravel())**2) - np.sum((um.ravel())**2)) / (2 * eps)
    np.testing.assert_allclose(gh.ravel(), fd_h, atol=1e-4)
