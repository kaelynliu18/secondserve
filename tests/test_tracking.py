"""Known-answer tests for the tracking simulation."""

from __future__ import annotations

import mujoco
import numpy as np

from secondserve.athlete.mjcf import to_mjcf
from secondserve.sim.tracking import (
    Reference,
    build_sim_model,
    dof_names,
    foot_contacts,
    joint_angle_error,
    run_computed_torque,
    torque_ceilings_from_reference,
)
from tests.test_body_model import _toy_segments


def _kin_model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(to_mjcf(_toy_segments(), "toy"))


def _smooth_motion(m: mujoco.MjModel, T: int = 120, rate: float = 120.0) -> np.ndarray:
    t = np.arange(T) / rate
    q = np.zeros((T, m.nq))
    q[:, 2], q[:, 3] = 1.2, 1.0
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            q[:, m.jnt_qposadr[j]] = 0.3 * np.sin(2 * np.pi * (0.5 + 0.1 * j) * t)
        elif m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
            ang = 0.4 * np.sin(2 * np.pi * 0.7 * t)
            q[:, m.jnt_qposadr[j] : m.jnt_qposadr[j] + 4] = np.column_stack(
                [np.cos(ang / 2), np.sin(ang / 2), 0 * t, 0 * t]
            )
    return q


def test_reference_interpolation_hits_frames() -> None:
    m = _kin_model()
    q = _smooth_motion(m)
    ref = Reference.from_qpos(m, q, 120.0)
    for f in (0, 10, 57):
        qi, _, _ = ref.at(m, f / 120.0)
        assert np.allclose(qi, q[f], atol=1e-9)


def test_joint_angle_error_known_answer() -> None:
    m = _kin_model()
    q = _smooth_motion(m)[:3]
    assert np.allclose(joint_angle_error(m, q, q), 0, atol=1e-6)
    q2 = q.copy()
    q2[:, m.joint("r_knee_y").qposadr[0]] += np.pi / 2
    err = joint_angle_error(m, q2, q)
    assert np.isclose(err.max(), np.pi / 2, atol=1e-6)
    assert np.sum(err > 1e-6) == len(q)  # only the knee, every frame


def test_unlimited_computed_torque_tracks_with_full_help() -> None:
    m = _kin_model()
    q = _smooth_motion(m)
    ref = Reference.from_qpos(m, q, 120.0)
    ceilings = {n: 1e4 for n in dof_names(m) if not n.startswith("root_")}
    sim = build_sim_model(_toy_segments(), ceilings, {}, timestep=1 / 1200)
    ro = run_computed_torque(sim, ref, helper=1.0)
    assert not ro.fell and len(ro.qpos) == len(q)
    # Sanity bound: well under a degree. The remaining ~0.1 deg comes from finite-difference
    # reference velocities and accelerations at 120 Hz.
    assert np.degrees(joint_angle_error(sim, ro.qpos, q)).mean() < 0.5
    assert np.abs(ro.qpos[:, :3] - q[:, :3]).max() < 1e-3


def test_foot_contacts_touch_the_floor_at_their_lowest() -> None:
    m = _kin_model()
    q = _smooth_motion(m)
    q[:, 2] = 1.0 + 0.1 * np.sin(np.linspace(0, 6, len(q)))
    segs = _toy_segments()
    cont = foot_contacts(m, q, segs, touch_percentile=0.0)
    sim = build_sim_model(segs, {}, cont, timestep=0.002)
    d = mujoco.MjData(sim)
    gid = [sim.geom(n).id for n, _, _ in cont["r_foot"]]
    low = np.full(len(gid), np.inf)
    for qq in q:
        d.qpos[:] = qq
        mujoco.mj_kinematics(sim, d)
        low = np.minimum(low, d.geom_xpos[gid, 2] - sim.geom_size[gid, 0])
    assert np.allclose(low, 0.0, atol=1e-6)


def test_sloped_floor_is_z_equals_minus_slope_y() -> None:
    sim = build_sim_model(_toy_segments(), {}, {}, timestep=0.002, floor_slope=0.08)
    d = mujoco.MjData(sim)
    mujoco.mj_forward(sim, d)
    normal = d.geom_xmat[sim.geom("floor").id].reshape(3, 3)[:, 2]
    assert np.allclose(normal, np.array([0, 0.08, 1]) / np.hypot(0.08, 1), atol=1e-9)
    # Distance from the plane to a point on z = -0.08 y is zero.
    p = np.array([0.3, 2.0, -0.16])
    assert abs(normal @ (p - d.geom_xpos[sim.geom("floor").id])) < 1e-9


def test_standing_calibration_puts_a_still_foot_flat_on_the_floor() -> None:
    """A foot that stands still and flat, then slides along rolled 17 degrees onto one edge:
    calibrating each sphere on its own lowest frame leaves the standing foot on one edge;
    the standing calibration puts all four spheres on the floor while it stands."""
    m = _kin_model()
    rate = 100.0
    q = np.zeros((120, m.nq))
    q[:, 3] = 1.0  # upright
    q[:, 2] = 1.0
    ankle = m.joint("r_ankle_x").qposadr[0]
    q[60:, ankle] = 0.3
    q[60:, 2] = 0.97
    q[60:, 0] = np.arange(60) / rate  # 1 m/s: never standing still
    segs = _toy_segments()

    def standing_heights(cont: dict) -> np.ndarray:
        sim = build_sim_model(segs, {}, cont, timestep=0.002)
        d = mujoco.MjData(sim)
        d.qpos[:] = q[0]
        mujoco.mj_kinematics(sim, d)
        gid = [sim.geom(n).id for n, _, _ in cont["r_foot"]]
        return d.geom_xpos[gid, 2] - sim.geom_size[gid, 0]

    extremes = standing_heights(foot_contacts(m, q, segs, touch_percentile=0.0))
    standing = standing_heights(foot_contacts(m, q, segs, rate_hz=rate))
    assert extremes.max() > 0.005
    assert np.allclose(standing, 0.0, atol=1e-6)


def test_ceilings_until_frame_ignore_later_motion() -> None:
    """Known answer: a violent swing after frame 60 sets the whole-clip ceilings but not
    the ones counted up to frame 60, which match the calm first half alone."""
    m = _kin_model()
    q = _smooth_motion(m, T=120)
    t = np.arange(120) / 120.0
    j = next(j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE)
    q[60:, m.jnt_qposadr[j]] += 2.0 * np.sin(2 * np.pi * 6 * (t[60:] - t[60])) ** 2
    ref = Reference.from_qpos(m, q, 120.0)
    calm = Reference.from_qpos(m, q[:62], 120.0)
    whole = torque_ceilings_from_reference(m, ref)
    early = torque_ceilings_from_reference(m, ref, until_frame=55)
    alone = torque_ceilings_from_reference(m, calm, until_frame=55)
    name = dof_names(m)[m.jnt_dofadr[j]]
    assert whole[name] > 2 * early[name]
    assert all(np.isclose(early[k], alone[k], rtol=1e-6) for k in early)
