"""Known-answer tests for segment frames, the generated body, joint angles and inverse dynamics."""

from __future__ import annotations

import mujoco
import numpy as np

from secondserve.athlete.mjcf import BALL_JOINTS, BodySegment, to_mjcf
from secondserve.athlete.segments import (
    TREE,
    SegmentPoses,
    frame_from_x_y,
    frame_from_z_y,
    harrington_hip_centres,
)
from secondserve.sim.inverse_dynamics import inverse_dynamics, lowpass, poses_to_qpos


def _balls(m: mujoco.MjModel) -> list[str]:
    """Ball joints that exist in this model (the racket grip only exists with a racket)."""
    names = {m.joint(i).name for i in range(m.njnt)}
    return sorted(j for j in BALL_JOINTS if j in names)


def test_frames_are_right_handed_and_orthonormal() -> None:
    rng = np.random.default_rng(1)
    for make in (frame_from_z_y, frame_from_x_y):
        r = make(rng.normal(size=(20, 3)), rng.normal(size=(20, 3)))
        assert np.allclose(np.einsum("tji,tjk->tik", r, r), np.eye(3), atol=1e-12)
        assert np.allclose(np.linalg.det(r), 1.0)


def test_harrington_known_answer() -> None:
    # Pelvis facing +x, left = +y, up = +z; PW = 0.25 m, PD = 0.15 m.
    lasi, rasi = np.array([[0, 0.125, 1.0]]), np.array([[0, -0.125, 1.0]])
    lpsi, rpsi = np.array([[-0.15, 0.05, 1.0]]), np.array([[-0.15, -0.05, 1.0]])
    r_hip, l_hip = harrington_hip_centres(lasi, rasi, lpsi, rpsi)
    back, down, lat = 0.24 * 0.15 + 0.0099, 0.30 * 0.25 + 0.0109, 0.33 * 0.25 + 0.0073
    assert np.allclose(r_hip[0], [-back, -lat, 1.0 - down])
    assert np.allclose(l_hip[0], [-back, lat, 1.0 - down])


def _toy_segments(mass: float = 70.0) -> list[BodySegment]:
    """A plausible standing body built by hand: limbs hang along -z."""
    off = {
        "lumbar": [0, 0, 0.1], "thorax": [0, 0, 0.25], "head": [0, 0, 0.25],
        "r_upper_arm": [0, -0.18, 0.45],
        "l_upper_arm": [0, 0.18, 0.45], "r_forearm": [0, 0, -0.3], "l_forearm": [0, 0, -0.3],
        "r_hand": [0, 0, -0.26], "l_hand": [0, 0, -0.26], "r_thigh": [0, -0.09, 0],
        "l_thigh": [0, 0.09, 0], "r_shank": [0, 0, -0.43], "l_shank": [0, 0, -0.43],
        "r_foot": [0, 0, -0.42], "l_foot": [0, 0, -0.42],
    }  # fmt: skip
    segs = []
    for name, parent, joint in TREE:
        end = np.array([0.15, 0, 0]) if name.endswith("foot") else np.array([0, 0, -0.3])
        if name in ("lumbar", "thorax", "head", "pelvis"):
            end = np.array([0, 0, 0.25])
        m = mass / len(TREE)
        segs.append(
            BodySegment(name, parent, joint, np.array(off.get(name, [0, 0, 0]), float), end, m,
                        end / 2, np.full(3, 0.01 * m))
        )  # fmt: skip
    return segs


def _model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(to_mjcf(_toy_segments(), "toy"))


def test_generated_model_compiles_with_expected_dofs_and_mass() -> None:
    m = _model()
    assert m.nv == 6 + 3 * (len(TREE) - 1)
    assert np.isclose(m.body_subtreemass[m.body("pelvis").id], 70.0)


def _poses_from_qpos(m: mujoco.MjModel, qpos: np.ndarray, rate: float) -> SegmentPoses:
    d = mujoco.MjData(m)
    names = [s for s, _, _ in TREE]
    rot = {n: np.zeros((len(qpos), 3, 3)) for n in names}
    org = {n: np.zeros((len(qpos), 3)) for n in names}
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for n in names:
            rot[n][t] = d.body(n).xmat.reshape(3, 3)
            org[n][t] = d.body(n).xpos
    return SegmentPoses(rot, org, org, rate)


def test_joint_angles_recovered_from_known_motion() -> None:
    m = _model()
    t = np.linspace(0, 1, 200)
    rng = np.random.default_rng(2)
    qpos = np.zeros((len(t), m.nq))
    qpos[:, :3] = np.stack([0.3 * t, 0.1 * np.sin(3 * t), 1.0 + 0.05 * t], -1)
    yaw = 1.5 * t
    qpos[:, 3:7] = np.stack([np.cos(yaw / 2), 0 * t, 0 * t, np.sin(yaw / 2)], -1)
    amp, freq = rng.uniform(0.2, 1.2, m.nq - 7), rng.uniform(0.5, 2, m.nq - 7)
    qpos[:, 7:] = amp * np.sin(2 * np.pi * freq * t[:, None])  # hinges; balls set below
    # Ball joints (shoulders): a large rotation, past every Euler singularity.
    ball = [m.joint(j).qposadr[0] for j in _balls(m)]
    for k, adr in enumerate(ball):
        ang, axis = 2.5 * t, np.array([1.0, 1.0 + k, 0.5]) / np.linalg.norm([1.0, 1.0 + k, 0.5])
        qpos[:, adr : adr + 4] = np.column_stack([np.cos(ang / 2), np.outer(np.sin(ang / 2), axis)])
    rec = poses_to_qpos(m, _poses_from_qpos(m, qpos, 200.0))
    assert np.allclose(rec[:, :3], qpos[:, :3], atol=1e-9)
    quats = [3] + ball
    for adr in quats:
        dots = np.abs(np.sum(rec[:, adr : adr + 4] * qpos[:, adr : adr + 4], axis=1))
        assert np.allclose(dots, 1.0, atol=1e-9)
    hinge = [
        m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    ]
    assert np.max(np.abs(rec[:, hinge] - qpos[:, hinge])) < 1e-6


def test_inverse_dynamics_static_and_free_fall() -> None:
    m = _model()
    T, rate = 50, 100.0
    qpos = np.zeros((T, m.nq))
    qpos[:, 2], qpos[:, 3] = 1.0, 1.0
    static = inverse_dynamics(m, qpos, rate)
    assert np.allclose(static.qfrc[:, :3], [0, 0, 70.0 * 9.81], atol=1e-6)
    t = np.arange(T) / rate
    qpos[:, 2] = 1.0 - 0.5 * 9.81 * t**2  # whole body in free fall: no external force needed
    fall = inverse_dynamics(m, qpos, rate)
    assert np.max(np.abs(fall.qfrc[2:-2, :3])) < 1e-6 * 70 * 9.81


def test_lowpass_keeps_slow_and_removes_fast() -> None:
    t = np.arange(0, 2, 1 / 360)
    slow, fast = np.sin(2 * np.pi * 2 * t), 0.5 * np.sin(2 * np.pi * 80 * t)
    x = (slow + fast)[:, None]
    y = lowpass(x, 360, 20)[:, 0]
    assert np.max(np.abs(y[50:-50] - slow[50:-50])) < 0.02


def test_lowpass_fills_gaps() -> None:
    x = np.sin(np.linspace(0, 3, 300))[:, None]
    x[100:105] = np.nan
    y = lowpass(x, 360, 20)
    assert np.isfinite(y).all()
    assert np.max(np.abs(y[100:105, 0] - np.sin(np.linspace(0, 3, 300))[100:105])) < 1e-3


def test_de_leva_values_match_table_4() -> None:
    from secondserve.athlete.anthropometry import DE_LEVA_MALE as D
    from secondserve.athlete.anthropometry import TRUNK_PARTS

    # Spot values read from de Leva (1996) Table 4, male column.
    assert (D["thigh"].mass_frac, D["thigh"].com_frac) == (0.1416, 0.4095)
    assert (D["shank"].com_frac, D["shank"].r_sagittal) == (0.4395, 0.251)  # KJC-AJC row
    assert D["upper_arm"].r_longitudinal == 0.158
    assert np.isclose(D["middle_trunk"].com_frac, 1 - 0.4502)
    limbs = ("upper_arm", "forearm", "hand", "thigh", "shank", "foot")
    total = sum(2 * D[k].mass_frac for k in limbs) + D["head"].mass_frac
    total += sum(D[v].mass_frac for v in TRUNK_PARTS.values())
    assert np.isclose(total, 1.0)


def test_anatomical_limbs_have_the_expected_axes() -> None:
    """Decision 019: elbow flexion + pronation, wrist flexion + deviation, knee flexion only;
    everything else unchanged; a functional axis vector replaces the named axis."""
    from secondserve.athlete.mjcf import ANATOMICAL_AXES, make_anatomical

    segs = make_anatomical(_toy_segments())
    knee = next(s for s in segs if s.joint == "r_knee")
    knee.axis_vecs = {"y": np.array([0.0, 0.8, 0.6])}
    m = mujoco.MjModel.from_xml_string(to_mjcf(segs, "toy"))
    hinges = {m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == 3}
    for joint, axes in ANATOMICAL_AXES.items():
        assert {h for h in hinges if h.startswith(f"{joint}_")} == {
            f"{joint}_{a.lower()}" for a in axes
        }
    assert {"r_ankle_x", "r_ankle_y", "r_ankle_z", "r_hip_x", "lumbar_z"} <= hinges
    assert np.allclose(m.joint("r_knee_y").axis, [0.0, 0.8, 0.6])
