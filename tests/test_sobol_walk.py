import numpy as np
import pytest

from exactmpc.data import sobol_points, chebyshev_center, hit_and_run, sample_polytope


def test_sobol_shape_range():
    pts = sobol_points(16, 3)
    assert pts.shape == (16, 3)
    assert np.all(pts >= 0.0) and np.all(pts <= 1.0)


def test_chebyshev_square():
    A = np.array([[1., 0], [-1., 0], [0, 1.], [0, -1.]])
    b = np.array([1., 1., 1., 1.])
    center, radius = chebyshev_center(A, b)
    assert np.allclose(center, 0.0, atol=1e-9)
    assert abs(radius - 1.0) < 1e-9


def test_hit_and_run_feasible():
    A = np.array([[1., 0], [-1., 0], [0, 1.], [0, -1.]])
    b = np.array([1., 1., 1., 1.])
    samples = sample_polytope(A, b, 50, seed=1, n_jobs=1)
    assert samples.shape == (50, 2)
    assert np.all(A @ samples.T <= b[:, None] + 1e-9)


def test_determinism():
    A = np.array([[1., 0], [-1., 0], [0, 1.], [0, -1.]])
    b = np.array([1., 1., 1., 1.])
    s1 = sample_polytope(A, b, 30, seed=42, n_jobs=1)
    s2 = sample_polytope(A, b, 30, seed=42, n_jobs=1)
    assert np.allclose(s1, s2)


def test_n_jobs_two():
    A = np.array([[1., 0], [-1., 0], [0, 1.], [0, -1.]])
    b = np.array([1., 1., 1., 1.])
    samples = sample_polytope(A, b, 40, seed=7, n_jobs=2)
    assert samples.shape == (40, 2)
    assert np.all(A @ samples.T <= b[:, None] + 1e-9)


def test_empty_polytope():
    A = np.array([[1., 0], [-1., 0]])
    b = np.array([-1., -2.])
    with pytest.raises(ValueError):
        chebyshev_center(A, b)
