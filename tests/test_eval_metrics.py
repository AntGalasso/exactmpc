import numpy as np

from exactmpc.eval import contour_error, cycle_time, limit_violations


def test_contour_error_zero():
    a = np.array([[0., 0.], [1., 1.], [2., 2.]])
    res = contour_error(a, a.copy())
    assert res["max"] == 0.0
    assert res["mean"] == 0.0
    assert res["rms"] == 0.0


def test_contour_error_transpose():
    a = np.array([[0., 1., 2.], [0., 1., 2.]])  # (2,3) -> (3,2)
    b = a.T.copy()
    res = contour_error(a, b)
    assert res["max"] == 0.0


def test_cycle_time():
    st = np.array([0.1, 0.2, 0.3])
    assert abs(cycle_time(st) - 0.6) < 1e-12
    assert np.isnan(cycle_time(np.array([0.1, np.nan])))


def test_limit_violations():
    G = np.array([[1., 0.], [-1., 0.]])
    h = np.array([0.5, -0.5])  # x <= 0.5, -x <= -0.5 => x>=0.5 => x=0.5
    u = np.array([1.0, 0.0])
    res = limit_violations(G, h, u)
    assert res["count"] >= 1
    assert res["max_violation"] > 0
    u2 = np.array([0.5, 0.0])
    res2 = limit_violations(G, h, u2)
    assert res2["count"] == 0
