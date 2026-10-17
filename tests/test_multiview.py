from __future__ import annotations

import mujoco
import numpy as np

from secondserve.kinematics.cameras import look_at
from secondserve.kinematics.multiview import (
    Keypoint,
    fit_multiview,
    joint_angle_error,
    keypoint_positions,
    project_all,
)
from tests.test_tracking import _kin_model, _smooth_motion


def _toy_keypoints(m: mujoco.MjModel) -> list[Keypoint]:
    """Two off-axis points per segment, so every rotation (twist too) is visible."""
    kps = []
    for b in range(1, m.nbody):
        name = m.body(b).name
        kps += [Keypoint(f"{name}_a", name, (0.06, 0.03, -0.05)),
                Keypoint(f"{name}_b", name, (-0.03, 0.06, -0.10))]  # fmt: skip
    return kps


def _two_phones():
    target = np.array([0.0, 0.0, 1.0])
    return [look_at(np.array([0.0, 6.0, 1.2]), target),  # front, across the y axis
            look_at(np.array([6.0, 0.0, 1.2]), target)]  # side  # fmt: skip


def _disturbed_start(m: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    """q, 5 cm off at the pelvis and 5 degrees off on every joint dof."""
    rng = np.random.default_rng(0)
    q0 = q.copy()
    q0[:3] += 0.05
    dq = np.zeros(m.nv)
    dq[6:] = np.radians(5.0) * rng.choice([-1.0, 1.0], m.nv - 6)
    mujoco.mj_integratePos(m, q0, dq, 1.0)
    return q0


def test_two_noise_free_views_recover_a_known_motion_exactly() -> None:
    """Known answer: project a toy motion into two cameras, start frame 0 from a disturbed
    pose and fit from the 2D points alone. With a negligible prior the fit is exact."""
    m = _kin_model()
    q_true = _smooth_motion(m, T=30)
    kps = _toy_keypoints(m)
    cams = _two_phones()
    uv, vis = project_all(cams, keypoint_positions(m, q_true, kps))
    assert vis.all()
    res = fit_multiview(m, cams, kps, uv, vis, _disturbed_start(m, q_true[0]),
                        prior_px_per_rad=1e-3)  # fmt: skip
    err = np.degrees(np.abs(joint_angle_error(m, res.qpos, q_true)))
    assert err.max() < 1e-3 and res.reproj_rms.max() < 1e-3
    assert np.abs(res.qpos[:, :3] - q_true[:, :3]).max() < 1e-5


def test_default_prior_bias_is_far_below_the_one_degree_bar() -> None:
    """The default prior pulls toward a constant-velocity prediction, so only accelerations
    are resisted. On the toy motion at 120 Hz the bias is at most about 0.07 degrees
    (measured 2026-10-16), against the M4 bar of 1 degree mean."""
    m = _kin_model()
    q_true = _smooth_motion(m, T=30)
    kps = _toy_keypoints(m)
    cams = _two_phones()
    uv, vis = project_all(cams, keypoint_positions(m, q_true, kps))
    res = fit_multiview(m, cams, kps, uv, vis, _disturbed_start(m, q_true[0]))
    err = np.degrees(np.abs(joint_angle_error(m, res.qpos, q_true)))
    assert err.max() < 0.1 and err.mean() < 0.02


def test_a_point_seen_by_one_camera_still_counts() -> None:
    """Hide every keypoint from the side camera in one frame: the front view and the prior
    still give a finite fit with small reprojection error in the front view."""
    m = _kin_model()
    q_true = _smooth_motion(m, T=3)
    kps = _toy_keypoints(m)
    cams = _two_phones()
    uv, vis = project_all(cams, keypoint_positions(m, q_true, kps))
    vis[1, 1] = False
    res = fit_multiview(m, cams, kps, uv, vis, q_true[0])
    assert np.isfinite(res.qpos).all() and res.reproj_rms[1] < 0.5
