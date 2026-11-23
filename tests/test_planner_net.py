import numpy as np

from exactmpc.planner import PlannerNet


def test_planner_net_shape_bounded():
    net = PlannerNet(geom_dim=3, state_dim=2, horizon=5, amplitude=0.7, seed=1)
    geom = np.array([0.1, 0.2, 0.3])
    state = np.array([0.4, 0.5])
    out = net(geom, state)
    assert out.shape == (5,)
    assert np.all(out >= -0.7 - 1e-12)
    assert np.all(out <= 0.7 + 1e-12)


def test_planner_net_batch():
    net = PlannerNet(geom_dim=3, state_dim=2, horizon=5, seed=2)
    geom = np.random.default_rng(0).standard_normal((3, 4))
    state = np.random.default_rng(1).standard_normal((2, 4))
    out = net(geom, state)
    assert out.shape == (5, 4)


def test_planner_net_deterministic():
    a = PlannerNet(3, 2, 4, seed=5)
    b = PlannerNet(3, 2, 4, seed=5)
    g = np.array([0.1, 0.2, 0.3]); s = np.array([0.4, 0.5])
    np.testing.assert_allclose(a(g, s), b(g, s))


def test_planner_net_nu():
    net = PlannerNet(3, 2, 4, seed=3)
    g = np.array([0.1, 0.2, 0.3]); s = np.array([0.4, 0.5]); nu = np.array([0.6, 0.7])
    out = net(g, s, nu=nu)
    assert out.shape == (4,)
