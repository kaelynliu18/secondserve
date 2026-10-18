"""Known answers for the 2D serve measures' geometry helpers."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from serve_features_2d import angle_deg, joint_angle_deg  # noqa: E402


def test_line_angle_image_coordinates():
    """Image y points down: a line rising to the right is +45 degrees."""
    a = np.array([0.0, 0.0])
    assert np.isclose(angle_deg(a, np.array([10.0, 0.0])), 0.0)
    assert np.isclose(angle_deg(a, np.array([10.0, -10.0])), 45.0)
    assert np.isclose(angle_deg(a, np.array([10.0, 10.0])), -45.0)
    # direction does not matter for a line: b -> a gives the same angle
    assert np.isclose(angle_deg(np.array([10.0, -10.0]), a), 45.0)


def test_joint_angle():
    b = np.array([0.0, 0.0])
    assert np.isclose(joint_angle_deg(np.array([0.0, -1.0]), b, np.array([0.0, 1.0])), 180.0)
    assert np.isclose(joint_angle_deg(np.array([0.0, -1.0]), b, np.array([1.0, 0.0])), 90.0)
