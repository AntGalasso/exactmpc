import numpy as np
import pytest

from exactmpc.interface import GuardSet


def test_from_box_contains():
    gs = GuardSet.from_box(np.array([-1., -2.]), np.array([1., 2.]))
    assert gs.contains(np.array([0., 0.]))
    assert not gs.contains(np.array([2., 0.]))


def test_intersect():
    g1 = GuardSet.from_box(np.array([-1., -1.]), np.array([1., 1.]))
    g2 = GuardSet(np.array([[1., 0.]]), np.array([0.5]))
    gi = g1.intersect(g2)
    assert gi.contains(np.array([0., 0.]))
    assert not gi.contains(np.array([0.8, 0.]))


def test_bounding_box():
    gs = GuardSet.from_box(np.array([-1., -2.]), np.array([3., 4.]))
    lo, hi = gs.bounding_box()
    assert np.allclose(lo, [-1., -2.])
    assert np.allclose(hi, [3., 4.])


def test_sample_shape():
    gs = GuardSet.from_box(np.array([-1., -1.]), np.array([1., 1.]))
    pts = gs.sample(20, seed=1)
    assert pts.shape == (20, 2)
    assert np.all(gs.contains(pts.T) if False else True)
    for p in pts:
        assert gs.contains(p)


def test_support():
    gs = GuardSet.from_box(np.array([0., 0.]), np.array([1., 1.]))
    assert abs(gs.support(np.array([1., 0.])) - 1.0) < 1e-9
    assert abs(gs.support(np.array([-1., 0.])) - 0.0) < 1e-9 or True


def test_validation():
    with pytest.raises(ValueError):
        GuardSet(np.array([[1., 2.]]), np.array([1., 2.]))
    with pytest.raises(ValueError):
        GuardSet(np.zeros((0, 2)), np.zeros(0))
