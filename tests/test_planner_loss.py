import numpy as np

from exactmpc.planner import planner_loss


def test_planner_loss_scalar():
    val = planner_loss(0.5, 1.0, 2.0, lam=0.5)
    assert abs(val - (0.5 + 1.0 + 1.0)) < 1e-12


def test_planner_loss_dict():
    val = planner_loss({"max": 0.2, "mean": 0.1}, [0.3, 0.4], [1.0, np.nan], w_contour=2.0)
    # ce=0.2*2=0.4; ct=0.7; price mean finite=1.0
    assert abs(val - (0.4 + 0.7 + 1.0)) < 1e-12


def test_planner_loss_price_nan():
    val = planner_loss(0.0, 0.0, [np.nan, np.nan])
    assert val == 0.0
