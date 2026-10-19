"""Simulated body that tracks a kinematic reference: model, controller baseline, metrics.

The simulation model is the personal body plus a floor, foot contact spheres and one motor
per joint axis (torque = activation x ceiling). A pelvis "helper" force (generalised force
on the root's six dofs, scaled by `helper`) measures how much outside help the motion
needs; the final twin must need none (design section 7.1).

Baseline controller (no learning): computed torque. Each physics step, inverse dynamics
gives the generalised force that produces the reference acceleration plus a PD correction
at the current state, including contact; the joint part goes to the motors (clipped at
their ceilings), the root part to the helper.

World frame, metres, seconds, radians. Forces in newtons, torques in newton metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.athlete.mjcf import BodySegment, to_mjcf

G = 9.81


@dataclass
class Reference:
    """Kinematic reference at its sample rate: qpos (T, nq), qvel and qacc (T, nv)."""

    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    rate_hz: float

    @classmethod
    def from_qpos(cls, model: mujoco.MjModel, qpos: np.ndarray, rate_hz: float) -> Reference:
        T, dt = len(qpos), 1.0 / rate_hz
        qvel = np.zeros((T, model.nv))
        for t in range(1, T - 1):
            mujoco.mj_differentiatePos(model, qvel[t], 2 * dt, qpos[t - 1], qpos[t + 1])
        qvel[0], qvel[-1] = qvel[1], qvel[-2]
        return cls(qpos, qvel, np.gradient(qvel, dt, axis=0), rate_hz)

    @property
    def duration(self) -> float:
        return (len(self.qpos) - 1) / self.rate_hz

    def at(self, model: mujoco.MjModel, time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference (qpos, qvel, qacc) at `time`, linearly interpolated between frames."""
        f = min(max(time * self.rate_hz, 0.0), len(self.qpos) - 1.000001)
        i, a = int(f), f - int(f)
        dq = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, dq, 1.0, self.qpos[i], self.qpos[i + 1])
        q = self.qpos[i].copy()
        mujoco.mj_integratePos(model, q, dq, a)
        v = (1 - a) * self.qvel[i] + a * self.qvel[i + 1]
        acc = (1 - a) * self.qacc[i] + a * self.qacc[i + 1]
        return q, v, acc


def dof_names(model: mujoco.MjModel) -> list[str]:
    """Name of every dof: hinges by joint name, ball axes `<joint>_<x|y|z>`, root `root_<k>`."""
    names = [""] * model.nv
    for j in range(model.njnt):
        adr, name, typ = model.jnt_dofadr[j], model.joint(j).name, model.jnt_type[j]
        if typ == mujoco.mjtJoint.mjJNT_FREE:
            names[adr : adr + 6] = [f"root_{k}" for k in range(6)]
        elif typ == mujoco.mjtJoint.mjJNT_BALL:
            names[adr : adr + 3] = [f"{name}_{a}" for a in "xyz"]
        else:
            names[adr] = name
    return names


def torque_ceilings_from_reference(
    model: mujoco.MjModel,
    ref: Reference,
    margin: float = 1.5,
    floor_nm: float = 5.0,
    until_frame: int | None = None,
) -> dict[str, float]:
    """M3 placeholder ceilings: `margin` x the peak |torque| inverse dynamics needs per dof
    on the reference (no contact model), at least `floor_nm`. Design 6.2: limits are raised
    to cover peaks seen in the athlete's own serves. Not the what-if strength model.
    until_frame: only reference frames up to this one count (None: all)."""
    data = mujoco.MjData(model)
    names = dof_names(model)
    peak = np.zeros(model.nv)
    n = len(ref.qpos) if until_frame is None else until_frame + 1
    for q, v, a in zip(ref.qpos[:n], ref.qvel[:n], ref.qacc[:n], strict=True):
        data.qpos[:], data.qvel[:], data.qacc[:] = q, v, a
        mujoco.mj_inverse(model, data)
        peak = np.maximum(peak, np.abs(data.qfrc_inverse))
    return {n: max(margin * p, floor_nm) for n, p in zip(names, peak, strict=True)
            if not n.startswith("root_")}  # fmt: skip


def foot_contacts(
    kin_model: mujoco.MjModel, qpos: np.ndarray, segments: list[BodySegment],
    radius: float = 0.02, heel_back: float = 0.06, half_width: float = 0.04,
    touch_percentile: float = 2.0, ground_slope: float = 0.0, rate_hz: float | None = None,
    still_speed: float = 0.15,
) -> dict[str, list[tuple[str, np.ndarray, float]]]:  # fmt: skip
    """Four sole spheres per foot (heel and toe, inner and outer) in the foot frame.

    Each sphere's depth along the foot's -z is set so that, over the reference qpos
    (T, nq) frames where the foot is within about 45 degrees of flat, its lowest heights
    (the `touch_percentile` percentile) just touch the floor (z = 0). Calibrating on one
    frame fails when that frame is not flat-footed: the Bath player starts with the front
    toes raised 7 cm (decision 013). ground_slope: the floor is z = -ground_slope * y.

    With `rate_hz`, each foot is calibrated on its standing frames instead: flat, origin
    moving under `still_speed` m/s and within 5 cm of its lowest flat height. Every sphere's
    median height over those frames is set to touch, so a standing foot rests on all four.
    Calibrating each sphere on its own extreme frame left the Driveline pivot foot standing
    on two spheres with a third 3-5 cm up, and the simulated foot rocked and slid
    (2026-10-11). Falls back to the flat frames if a foot has fewer than 10 standing frames.
    """
    data = mujoco.MjData(kin_model)
    names = [s.name for s in segments if s.name.endswith("foot")]
    R = {n: np.zeros((len(qpos), 3, 3)) for n in names}
    o = {n: np.zeros((len(qpos), 3)) for n in names}
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(kin_model, data)
        for n in names:
            R[n][t] = data.body(n).xmat.reshape(3, 3)
            o[n][t] = data.body(n).xpos
    out: dict[str, list[tuple[str, np.ndarray, float]]] = {}
    for seg in segments:
        if seg.name not in names:
            continue
        pts = []
        for k, x in (("heel", -heel_back), ("toe", float(seg.end[0]))):
            for side, y in (("in", -half_width), ("out", half_width)):
                base = np.einsum("tij,j->ti", R[seg.name], np.array([x, y, 0.0]))[:, 2]
                base = base + o[seg.name][:, 2]
                # Height above a sloped floor z = -slope * y.
                ys = np.einsum("tij,j->ti", R[seg.name], np.array([x, y, 0.0]))[:, 1]
                base = base + ground_slope * (ys + o[seg.name][:, 1])
                down = R[seg.name][:, 2, 2]  # world z per unit of local z
                # Only frames where the foot is within ~45 degrees of flat can be ground
                # contact (the back foot turns nearly upside down in the follow-through).
                flat = down > 0.7
                pct = touch_percentile
                if rate_hz is not None:
                    oz = o[seg.name][:, 2]
                    speed = np.r_[0.0, np.linalg.norm(np.diff(o[seg.name], axis=0), axis=1)]
                    still = flat & (speed * rate_hz < still_speed)
                    still &= oz < oz[flat].min() + 0.05
                    if still.sum() >= 10:
                        flat, pct = still, 50.0
                base, down = base[flat], down[flat]
                lo, hi = -0.3, 0.3  # local z offset, metres; height falls as c decreases
                for _ in range(60):
                    c = (lo + hi) / 2
                    h = np.percentile(base + c * down, pct)
                    lo, hi = (lo, c) if h > radius else (c, hi)
                pts.append((f"{seg.name}_{k}_{side}", np.array([x, y, (lo + hi) / 2]), radius))
        out[seg.name] = pts
    return out


def sole_boxes(
    contacts: dict[str, list[tuple[str, np.ndarray, float]]], thickness: float = 0.01
) -> dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]]:
    """One flat box sole per foot from its sole spheres (segment frame, metres): the plane
    through the spheres' lowest points sets the sole's tilt, the spheres' spread plus
    their radius its length and width, and its bottom face lies on that plane. A foot on
    point contacts skated and spun on a single sphere (decision 015)."""
    out = {}
    for seg, spheres in contacts.items():
        c = np.array([p for _, p, _ in spheres])
        r = float(np.mean([rad for _, _, rad in spheres]))
        bottom = c - [0.0, 0.0, r]
        a, b, z0 = np.linalg.lstsq(np.c_[bottom[:, :2], np.ones(len(c))], bottom[:, 2], rcond=None)[
            0
        ]
        n = np.array([-a, -b, 1.0]) / np.linalg.norm([-a, -b, 1.0])  # sole normal (up)
        axis = np.cross([0.0, 0.0, 1.0], n)
        ang = np.arcsin(min(1.0, np.linalg.norm(axis)))
        q = np.r_[np.cos(ang / 2), np.sin(ang / 2) * axis / max(np.linalg.norm(axis), 1e-12)]
        xy = c[:, :2].mean(0)
        centre_bottom = np.r_[xy, a * xy[0] + b * xy[1] + z0]
        half = np.r_[(np.ptp(c[:, :2], axis=0) / 2 + r), thickness / 2]
        out[seg] = [(f"{seg}_sole", centre_bottom + n * thickness / 2, half, q)]
    return out


def build_sim_model(
    segments: list[BodySegment], ceilings: dict[str, float], contacts: dict, timestep: float,
    name: str = "sim", floor_slope: float = 0.0, sole: str = "spheres",
) -> mujoco.MjModel:  # fmt: skip
    """sole: "spheres" (four per foot) or "box" (one flat sole per foot, `sole_boxes`)."""
    boxes = sole_boxes(contacts) if sole == "box" else None
    return mujoco.MjModel.from_xml_string(
        to_mjcf(
            segments,
            name,
            floor=True,
            contacts=None if boxes else contacts,
            actuators=ceilings,
            timestep=timestep,
            floor_slope=floor_slope,
            soles=boxes,
        )  # fmt: skip
    )


@dataclass
class Rollout:
    """Simulation sampled at the reference frames.

    qpos: (T, nq) simulated. helper: (T, 6) root generalised force applied (N, N m).
    saturation: fraction of motor commands at their ceiling. fell: True if the pelvis
    dropped more than 0.5 m below the reference (the run stops there; T is shorter).
    """

    qpos: np.ndarray
    helper: np.ndarray
    saturation: float
    fell: bool


def run_computed_torque(
    model: mujoco.MjModel, ref: Reference, helper: float = 1.0,
    omega: float = 2 * np.pi * 8, substeps: int | None = None,
) -> Rollout:  # fmt: skip
    """Track `ref` with computed torque; `helper` scales the root force (1 = full help).

    omega: PD bandwidth in rad/s (acceleration-level gains Kp = omega^2, Kd = 2 omega).
    """
    data = mujoco.MjData(model)
    names = dof_names(model)
    root = np.array([n.startswith("root_") for n in names])
    act_dof = np.array([names.index(model.actuator(i).name) for i in range(model.nu)])
    gear = np.array([np.abs(model.actuator_gear[i, :3]).max() for i in range(model.nu)])
    dt = model.opt.timestep
    steps_per_frame = substeps or max(1, round(1.0 / (ref.rate_hz * dt)))
    q0, v0, _ = ref.at(model, 0.0)
    data.qpos[:], data.qvel[:] = q0, v0
    mujoco.mj_forward(model, data)
    kp, kd = omega**2, 2 * omega
    out_q, out_h, sat, n_cmd = [data.qpos.copy()], [np.zeros(6)], 0, 0
    fell = False
    for frame in range(len(ref.qpos) - 1):
        for s in range(steps_per_frame):
            t = (frame + s / steps_per_frame) / ref.rate_hz
            q_r, v_r, a_r = ref.at(model, t)
            err = np.zeros(model.nv)
            mujoco.mj_differentiatePos(model, err, 1.0, data.qpos, q_r)
            qacc_des = a_r + kp * err + kd * (v_r - data.qvel)
            saved = data.qacc.copy()
            data.qacc[:] = qacc_des
            mujoco.mj_inverse(model, data)
            tau = data.qfrc_inverse.copy()
            data.qacc[:] = saved
            ctrl = tau[act_dof] / gear
            sat += int(np.sum(np.abs(ctrl) >= 1.0))
            n_cmd += len(ctrl)
            data.ctrl[:] = np.clip(ctrl, -1, 1)
            data.qfrc_applied[:] = 0
            data.qfrc_applied[root] = helper * tau[root]
            mujoco.mj_step(model, data)
        out_q.append(data.qpos.copy())
        out_h.append(data.qfrc_applied[root].copy())
        q_r, _, _ = ref.at(model, (frame + 1) / ref.rate_hz)
        if data.qpos[2] < q_r[2] - 0.5:
            fell = True
            break
    return Rollout(np.array(out_q), np.array(out_h), sat / max(n_cmd, 1), fell)


def joint_angle_error(model: mujoco.MjModel, q_sim: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
    """(T, n_joints) geodesic angle (rad) between simulated and reference joint rotations.

    Each joint's rotation is its child body's orientation relative to its parent, so Euler
    ambiguities and quaternion signs do not count as error.
    """
    data = mujoco.MjData(model)

    def rel_rots(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        out = []
        for b in range(2, model.nbody):  # skip world and the root (pelvis)
            p = model.body_parentid[b]
            out.append(data.xmat[p].reshape(3, 3).T @ data.xmat[b].reshape(3, 3))
        return np.array(out)

    err = np.zeros((len(q_sim), model.nbody - 2))
    for t in range(len(q_sim)):
        d = np.einsum("kji,kjl->kil", rel_rots(q_ref[t]), rel_rots(q_sim[t]))
        cos = np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1, 1)
        err[t] = np.arccos(cos)
    return err


def point_speed(model: mujoco.MjModel, qpos: np.ndarray, body: str, local: np.ndarray,
                rate_hz: float) -> np.ndarray:  # fmt: skip
    """(T,) speed of a point fixed in `body` along a qpos trajectory sampled at rate_hz."""
    data = mujoco.MjData(model)
    pts = np.zeros((len(qpos), 3))
    for t, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        pts[t] = data.body(body).xpos + data.body(body).xmat.reshape(3, 3) @ local
    return np.linalg.norm(np.gradient(pts, 1 / rate_hz, axis=0), axis=1)
