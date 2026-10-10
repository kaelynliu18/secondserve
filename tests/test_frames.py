"""Known-answer tests for the lab-to-world conversion."""

import numpy as np

from secondserve.datasets.frames import R_LAB_XFWD_TO_WORLD, lab_to_world


def test_rotation_is_proper() -> None:
    assert np.allclose(R_LAB_XFWD_TO_WORLD @ R_LAB_XFWD_TO_WORLD.T, np.eye(3))
    assert np.isclose(np.linalg.det(R_LAB_XFWD_TO_WORLD), 1.0)


def test_lab_forward_becomes_world_y_and_up_stays_up() -> None:
    lab = np.array([[1000.0, 0, 0], [0, 0, 1000.0], [0, 1000.0, 0]])  # mm
    world = lab_to_world(lab, scale=0.001)
    assert np.allclose(world[0], [0, 1, 0])  # forward (direction of play) -> +y
    assert np.allclose(world[1], [0, 0, 1])  # up stays up
    assert np.allclose(world[2], [-1, 0, 0])  # lab +y -> world -x
    assert np.allclose(np.cross(world[2] * -1, world[0]), world[1])  # x cross y = z


def test_batch_shape_is_kept() -> None:
    pts = np.random.default_rng(0).normal(size=(5, 7, 3))
    out = lab_to_world(pts, scale=1.0)
    assert out.shape == pts.shape
    assert np.allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(pts, axis=-1))
