from __future__ import annotations

import numpy as np

from secondserve.kinematics.cameras import look_at, triangulate


def _cams():
    target = np.array([0.0, 0.0, 1.0])
    return [look_at(np.array([0.0, 6.0, 1.2]), target), look_at(np.array([6.0, 0.0, 1.2]), target)]


def test_projection_puts_the_target_at_the_image_centre_and_x_to_the_right() -> None:
    cam = look_at(np.array([0.0, 6.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    uv, depth = cam.project(np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]))
    assert np.allclose(uv[0], [960, 540]) and np.isclose(depth[0], 6.0)
    assert uv[1, 1] < 540  # higher in the world is up in the image


def test_two_views_triangulate_noise_free_points_exactly() -> None:
    cams = _cams()
    X = np.random.default_rng(0).uniform([-0.5, -0.5, 0.0], [0.5, 0.5, 2.0], (50, 3))
    uv = np.stack([c.project(X)[0] for c in cams])
    Xh = triangulate(cams, uv, np.ones((2, 50), bool))
    assert np.allclose(Xh, X, atol=1e-8)


def test_a_point_seen_by_one_camera_is_not_reconstructed() -> None:
    cams = _cams()
    X = np.array([[0.1, 0.2, 1.0]])
    uv = np.stack([c.project(X)[0] for c in cams])
    assert np.isnan(triangulate(cams, uv, np.array([[True], [False]]))).all()
