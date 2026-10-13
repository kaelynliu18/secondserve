"""Hit the analytic ball with a simulated (or recorded) racket at contact (design section 7.3).

Joins the tracking simulation to `secondserve.ball`: the racket's impact-point velocity just
before contact and its face normal go into `ball.impact`. World frame, z up, metres, seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.ball.model import impact

# Ball at contact on a serve: near the top of the toss, dropping slowly. Spin from the toss
# is small next to what the strings impart and is neglected.
TOSS_BALL_VEL = np.array([0.0, 0.0, -1.0])


@dataclass
class RacketAtContact:
    """point: (3,) impact point, metres. velocity: (3,) its velocity just before contact, m/s.
    normal: (3,) unit face normal on the side the racket moves toward (the hitting face)."""

    point: np.ndarray
    velocity: np.ndarray
    normal: np.ndarray


def racket_at_contact(
    m: mujoco.MjModel, qpos: np.ndarray, t: np.ndarray, t_contact: float,
    body: str, local: np.ndarray, face_axis: int = 0, qvel: np.ndarray | None = None,
) -> RacketAtContact:  # fmt: skip
    """Racket state at `t_contact` from a pose sequence. qpos: (T, nq), t: (T,) seconds,
    uniformly spaced, at least two frames on each side of contact. `body`, `local`: the racket
    body and the impact point in its frame; `face_axis`: the body-frame axis normal to the
    string bed (x for the Bath racket).

    Differences are taken in joint space: centred joint velocities at the two frames around
    contact, interpolated to the contact time, and the pose advanced from the earlier frame to
    the contact time; the point's velocity then comes from the body Jacobian. At 90 Hz the
    racket head turns about 20 degrees per frame near contact, so differencing the head
    position instead would cut the speed and tilt its direction. With `qvel` (T, nv), the
    recorded joint velocities replace the differences."""
    i = int(np.clip(np.searchsorted(t, t_contact) - 1, 1, len(t) - 3))
    dt = t[i + 1] - t[i]
    w = float(np.clip((t_contact - t[i]) / dt, 0.0, 1.0))
    qd = []
    for k in (i, i + 1):
        v = np.zeros(m.nv)
        if qvel is not None:
            v[:] = qvel[k]
        else:
            mujoco.mj_differentiatePos(m, v, 2 * dt, qpos[k - 1], qpos[k + 1])
        qd.append(v)
    qvel = (1 - w) * qd[0] + w * qd[1]
    q = qpos[i].copy()
    mujoco.mj_integratePos(m, q, 0.5 * (qd[0] + qvel), w * dt)
    d = mujoco.MjData(m)
    d.qpos[:] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    b = m.body(body).id
    R = d.xmat[b].reshape(3, 3)
    point = d.xpos[b] + R @ local
    jacp = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jacp, None, point, b)
    vel = jacp @ qvel
    n = R[:, face_axis] / np.linalg.norm(R[:, face_axis])
    if n @ vel < 0:
        n = -n
    return RacketAtContact(point, vel, n)


def hit(racket: RacketAtContact, ball_vel: np.ndarray = TOSS_BALL_VEL) -> dict:
    """Ball off the strings: velocity (3,) m/s, spin (3,) rad/s, speed m/s, elevation (rad,
    above horizontal) and the angle between the racket path and the face normal (rad)."""
    v, w = impact(ball_vel, np.zeros(3), racket.velocity, racket.normal)
    speed = float(np.linalg.norm(v))
    cos_face = racket.velocity @ racket.normal / np.linalg.norm(racket.velocity)
    return {
        "velocity": v,
        "spin": w,
        "speed": speed,
        "elevation": float(np.arcsin(v[2] / speed)),
        "face_to_path": float(np.arccos(np.clip(cos_face, -1, 1))),
    }
