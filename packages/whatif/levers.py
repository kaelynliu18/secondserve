"""Technique levers as physical limits on the twin's joints (decision 023, design 8.1).

A lever narrows joint ranges in the simulation model and leaves the tracking target alone, so
the body has to find its own way round the limit, like a player serving with a brace. Applied
to the environment's private model after strength is set, so every arm of an experiment has the
same strength.

"knee:S": both knees may flex only the share S of the recording's dip, measured from the angle
at the experiment's start. "wrist": the hitting wrist's hinges stay between their angles at the
start and at contact, which takes out the lay-back and snap before contact.
"""

from __future__ import annotations

import mujoco
import numpy as np

# Joint-limit stiffness of a lever: time constant (s), damping ratio. MuJoCo's default (0.02) is
# soft enough that a swinging wrist went 20 degrees through its limit (Bath 39, 2026-11-04).
STIFF_LIMIT = (0.004, 1.0)


def _hinge(m: mujoco.MjModel, name: str) -> tuple[int, int]:
    j = m.joint(name)
    m.jnt_solref[j.id] = STIFF_LIMIT
    return j.id, int(j.qposadr[0])


def apply_lever(
    m: mujoco.MjModel, ref_qpos: np.ndarray, spec: str, start_frame: int, contact_frame: int
) -> dict[str, tuple[float, float]]:
    """Narrow `m`'s joint ranges in place; returns the new ranges, radians, per joint.

    ref_qpos: (T, nq) recorded joint angles, radians. start_frame, contact_frame: frames of the
    experiment's start and of ball contact. Flexion is positive on the knee's y hinge.
    """
    kind, _, value = spec.partition(":")
    out: dict[str, tuple[float, float]] = {}
    if kind == "knee":
        share = float(value)
        for name in ("r_knee_y", "l_knee_y"):
            jid, adr = _hinge(m, name)
            q = ref_qpos[:, adr]
            start = q[start_frame]
            hi = start + share * (q[start_frame : contact_frame + 1].max() - start)
            m.jnt_range[jid] = (m.jnt_range[jid][0], hi)
            out[name] = tuple(m.jnt_range[jid])
    elif kind == "wrist":
        for name in ("r_wrist_y", "r_wrist_x"):
            jid, adr = _hinge(m, name)
            a, b = ref_qpos[start_frame, adr], ref_qpos[contact_frame, adr]
            m.jnt_range[jid] = (min(a, b), max(a, b))
            out[name] = tuple(m.jnt_range[jid])
    else:
        raise ValueError(f"unknown lever {spec!r}")
    return out
