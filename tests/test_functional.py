"""Known-answer tests for functional joint centres."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from secondserve.kinematics.functional import cluster_poses, score_centre, sphere_centre

RNG = np.random.default_rng(7)


def _two_segment_motion(T: int = 200, hinge: bool = False):
    """Segment A moves freely; B rotates about a joint at c_A (in A) = c_B (in B)."""
    cA, cB = np.array([0.0, 0.05, -0.30]), np.array([0.01, 0.0, 0.25])
    t = np.linspace(0, 2 * np.pi, T)
    RA = Rotation.from_rotvec(
        np.column_stack([0.3 * np.sin(t), 0.2 * np.cos(2 * t), 0.5 * t])
    ).as_matrix()
    tA = np.column_stack([0.2 * t, np.sin(t), 1 + 0.1 * np.cos(t)])
    if hinge:
        rel = Rotation.from_rotvec(np.outer(0.9 + 0.8 * np.sin(3 * t), [0, 1.0, 0])).as_matrix()
    else:
        rel = Rotation.from_rotvec(
            np.column_stack([0.8 * np.sin(2 * t), 0.6 * np.cos(3 * t), 0.4 * np.sin(t)])
        ).as_matrix()
    RB = RA @ rel
    joint = np.einsum("tij,j->ti", RA, cA) + tA
    tB = joint - np.einsum("tij,j->ti", RB, cB)
    return RA, tA, RB, tB, cA, cB, joint


def test_cluster_poses_recover_known_rigid_motion() -> None:
    RA, tA, *_ = _two_segment_motion()
    shape = RNG.normal(0, 0.05, (4, 3))
    pts = np.einsum("tij,kj->tki", RA, shape) + tA[:, None]
    R, t, ref = cluster_poses(pts)
    rebuilt = np.einsum("tij,kj->tki", R, ref) + t[:, None]
    assert np.max(np.abs(rebuilt - pts)) < 1e-9
    # Relative rotations between frames match the truth regardless of the local frame.
    assert np.allclose(R[5] @ R[0].T, RA[5] @ RA[0].T, atol=1e-9)


def test_score_recovers_ball_joint_centre() -> None:
    RA, tA, RB, tB, cA, cB, _ = _two_segment_motion()
    eA, eB, rms = score_centre(RA, tA, RB, tB)
    assert np.allclose(eA, cA, atol=1e-5) and np.allclose(eB, cB, atol=1e-5)
    assert rms < 1e-5


def test_score_on_hinge_lands_on_axis_near_prior() -> None:
    RA, tA, RB, tB, cA, cB, joint = _two_segment_motion(hinge=True)
    eA, _, rms = score_centre(RA, tA, RB, tB, prior=joint + 0.003)
    assert rms < 1e-4
    axis_A = np.array([0, 1.0, 0])  # hinge axis is B's (and, at rel=I, A's) y axis
    off = eA - cA
    assert np.linalg.norm(off - (off @ axis_A) * axis_A) < 1e-4  # on the axis
    assert abs(off @ axis_A) < 0.01  # and held near the prior (3 mm off) along it


def test_sphere_centre_known_answer() -> None:
    RA, tA, RB, tB, cA, cB, _ = _two_segment_motion()
    marker_in_B = np.array([0.03, -0.02, -0.12])
    marker = np.einsum("tij,j->ti", RB, marker_in_B) + tB
    c, r, rms = sphere_centre(RA, tA, marker)
    assert np.allclose(c, cA, atol=1e-6)
    assert np.isclose(r, np.linalg.norm(marker_in_B - cB), atol=1e-6) and rms < 1e-6


def test_functional_axis_recovers_hinge_axis() -> None:
    from secondserve.kinematics.functional import functional_axis

    RA, _, RB, _, _, _, _ = _two_segment_motion(hinge=True)
    axis, frac = functional_axis(RA, RB)
    assert abs(abs(axis @ np.array([0, 1.0, 0])) - 1) < 1e-6 and frac > 0.999
