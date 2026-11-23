import numpy as np
import pytest

from exactmpc.baselines import solve_topp


def test_linear_1d():
    path = np.linspace(0, 1, 11).reshape(-1, 1)
    res = solve_topp(path, v_max=1.0, a_max=1.0)
    assert res["feasible"] is True
    assert np.isfinite(res["total_time"])
    assert res["b"].shape == (11,)
    assert res["times"].shape == (10,)


def test_acceleration_limit():
    path = np.linspace(0, 1, 21).reshape(-1, 1)
    res = solve_topp(path, v_max=2.0, a_max=0.5)
    assert res["feasible"] is True
    assert np.all(res["b"] >= -1e-9)


def test_n_less_than_2():
    with pytest.raises(ValueError):
        solve_topp(np.array([[0.0]]), v_max=1.0, a_max=1.0)


def test_determinism():
    path = np.linspace(0, 1, 11).reshape(-1, 1)
    r1 = solve_topp(path, v_max=1.0, a_max=1.0)
    r2 = solve_topp(path, v_max=1.0, a_max=1.0)
    assert r1["total_time"] == r2["total_time"]
