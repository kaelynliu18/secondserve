"""Joint angles from segment poses, and the inverse-dynamics check.

`poses_to_qpos` gives the generalised coordinates of the body in `athlete.mjcf` from
marker-derived segment frames: the root takes the pelvis pose, each hinge triple takes
the intrinsic Euler decomposition of the child frame relative to its parent.
`inverse_dynamics` differentiates qpos and runs `mj_inverse`; the force it needs on the
root's translational dofs, minus the measured ground reaction force, is the residual.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

from secondserve.athlete.mjcf import BALL_JOINTS
from secondserve.athlete.segments import TREE, SegmentPoses

G = 9.81


def lowpass(x: np.ndarray, rate_hz: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Zero-lag Butterworth low-pass along axis 0. NaN gaps are linearly filled first.

    x: (T, ...) any units. Returns the same shape. `order` is the total (forward plus
    backward) order, so each pass uses order / 2.
    """
    x = np.array(x, dtype=float)
    flat = x.reshape(x.shape[0], -1)
    t = np.arange(flat.shape[0])
    for j in range(flat.shape[1]):
        bad = np.isnan(flat[:, j])
        if bad.all():
            continue
        if bad.any():
            flat[bad, j] = np.interp(t[bad], t[~bad], flat[~bad, j])
    b, a = butter(order // 2, cutoff_hz / (rate_hz / 2))
    return filtfilt(b, a, flat, axis=0).reshape(x.shape)


def poses_to_qpos(
    model: mujoco.MjModel, poses: SegmentPoses, extra: list[tuple[str, str, str]] = ()
) -> np.ndarray:
    """(T, nq) qpos for `model` from segment poses (world frame, metres, radians).

    extra: (segment, parent, joint) beyond `TREE`, such as the racket's grip; each must be
    a ball joint. A body's own fixed orientation in its parent (`quat` in the XML) is
    taken out, so the joint carries only the rotation on top of it.
    """
    T = poses.n_frames
    qpos = np.zeros((T, model.nq))
    root = model.joint("root").qposadr[0]
    qpos[:, root : root + 3] = poses.origin["pelvis"]
    qpos[:, root + 3 : root + 7] = _continuous_quat(poses.rot["pelvis"])
    for name, parent, joint in [*TREE, *extra]:
        if parent is None:
            continue
        rel = np.einsum("tji,tjk->tik", poses.rot[parent], poses.rot[name])
        body_q = model.body(name).quat  # w, x, y, z
        body_r = Rotation.from_quat(body_q[[1, 2, 3, 0]]).as_matrix()
        rel = np.einsum("ji,tjk->tik", body_r, rel)
        if joint in BALL_JOINTS:
            adr = model.joint(joint).qposadr[0]
            qpos[:, adr : adr + 4] = _continuous_quat(rel)
            continue
        # The model's hinges for this joint, in kinematic order. A reduced (anatomical) joint
        # takes the closest decomposition: its own axes first, the missing ones last and
        # dropped; inverse kinematics then refines the fit.
        hinges = sorted(
            (j for j in range(model.njnt) if model.joint(j).name.startswith(f"{joint}_")),
            key=lambda j: model.jnt_qposadr[j],
        )
        axes = "".join(model.joint(j).name[-1].upper() for j in hinges)
        order = axes + "".join(a for a in "XYZ" if a not in axes)
        angles = np.unwrap(Rotation.from_matrix(rel).as_euler(order), axis=0)
        for k, j in enumerate(hinges):
            qpos[:, model.jnt_qposadr[j]] = angles[:, k]
    return qpos


def _continuous_quat(rot: np.ndarray) -> np.ndarray:
    """(T, 4) MuJoCo quaternions (w, x, y, z) for rotations (T, 3, 3), sign kept continuous."""
    quat = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]
    flip = np.cumprod(np.sign(np.sum(quat[1:] * quat[:-1], axis=1)))
    quat[1:] *= flip[:, None]
    return quat


def joint_centre_error(model: mujoco.MjModel, qpos: np.ndarray, poses: SegmentPoses) -> np.ndarray:
    """(T, n_segments) distance between model and marker-derived segment origins, metres."""
    data = mujoco.MjData(model)
    names = [s for s, _, _ in TREE]
    err = np.zeros((qpos.shape[0], len(names)))
    for t in range(qpos.shape[0]):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        for k, n in enumerate(names):
            err[t, k] = np.linalg.norm(data.body(n).xpos - poses.origin[n][t])
    return err


@dataclass
class InverseResult:
    """Inverse-dynamics output, frames 1..T-2 of the input (central differences).

    qfrc: (T-2, nv) generalised force needed, N or N m. The first 3 entries are the
        world-frame force on the root.
    com: (T-2, 3) whole-body centre of mass, world frame, metres.
    com_acc: (T-2, 3) CoM acceleration from the model, m/s^2.
    frames: (T-2,) indices into the input frames.
    """

    qfrc: np.ndarray
    com: np.ndarray
    com_acc: np.ndarray
    frames: np.ndarray


def inverse_dynamics(model: mujoco.MjModel, qpos: np.ndarray, rate_hz: float) -> InverseResult:
    """Run mj_inverse along a qpos trajectory sampled at `rate_hz`."""
    T, dt = qpos.shape[0], 1.0 / rate_hz
    qvel = np.zeros((T, model.nv))
    for t in range(1, T - 1):
        mujoco.mj_differentiatePos(model, qvel[t], 2 * dt, qpos[t - 1], qpos[t + 1])
    qvel[0], qvel[-1] = qvel[1], qvel[-2]
    qacc = np.gradient(qvel, dt, axis=0)
    data = mujoco.MjData(model)
    frames = np.arange(1, T - 1)
    qfrc = np.zeros((len(frames), model.nv))
    com = np.zeros((len(frames), 3))
    for i, t in enumerate(frames):
        data.qpos[:], data.qvel[:], data.qacc[:] = qpos[t], qvel[t], qacc[t]
        mujoco.mj_inverse(model, data)
        qfrc[i] = data.qfrc_inverse
        com[i] = data.subtree_com[model.body("pelvis").id]
    total_mass = float(model.body_subtreemass[model.body("pelvis").id])
    # Newton: root force = m (a_com - g); recover a_com from it as a self-consistency output.
    com_acc = qfrc[:, :3] / total_mass + np.array([0.0, 0.0, -G])
    return InverseResult(qfrc, com, com_acc, frames)
