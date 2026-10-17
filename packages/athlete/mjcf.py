"""Generate a personal MuJoCo body from segment poses and body mass.

Each segment is one MuJoCo body whose frame is the segment frame of `segments.py`
(x anterior, y left, z proximal). Child bodies sit at a fixed offset in the parent frame
with identity orientation, so at qpos = 0 every segment is parallel to its parent. Each
joint is three hinges about the body's own axes, applied in `EULER_ORDER`, except the
joints in `BALL_JOINTS`, which are quaternion ball joints; the root is a
free joint on the pelvis. Inertia comes from `anthropometry.py` with lengths measured
from the subject's markers, so geometry is for display and contact only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from secondserve.athlete.anthropometry import DE_LEVA_MALE, TRUNK_PARTS
from secondserve.athlete.segments import TREE, SegmentPoses

# Intrinsic hinge order per joint. Chosen so the middle (gimbal-lock) angle stays small in
# a serve or pitch: e.g. the shoulder abducts first and twists last.
EULER_ORDER: dict[str, str] = {
    "lumbar": "YXZ", "thoracic": "YXZ", "neck": "YXZ",
    "r_elbow": "YXZ", "l_elbow": "YXZ", "r_wrist": "YXZ", "l_wrist": "YXZ",
    "r_hip": "YXZ", "l_hip": "YXZ", "r_knee": "YXZ", "l_knee": "YXZ",
    "r_ankle": "YXZ", "l_ankle": "YXZ",
}  # fmt: skip

# The shoulder's range in a throw or serve (elevation past 90 degrees in the follow-
# through) crosses every Euler order's singularity, so it is a ball joint (decision 010).
# The racket's grip on the hand is also a ball joint: players let the racket pivot in the
# fingers (up to about 30 degrees over a Bath serve, decision 013).
BALL_JOINTS = {"r_shoulder", "l_shoulder", "grip"}

# Anatomical limb joints (decision 019), as in gait and upper-limb models (OpenSim, SKEL):
# elbow = flexion then forearm pronation about the forearm's long axis, wrist = flexion and
# radial-ulnar deviation, knee = flexion. The three-hinge limbs let an elbow or knee bend
# sideways, which two cameras cannot tell from a twisted upper arm or thigh: per limb, 9
# axes against the 7 numbers the views give (two joint positions and the hand's or foot's
# orientation). With these, an arm has 3 + 2 + 2 = 7 axes and a leg 3 + 1 + 3 = 7 (the ankle
# keeps three: heel and toe points show the foot's whole orientation).
ANATOMICAL_AXES: dict[str, str] = {
    "r_elbow": "YZ", "l_elbow": "YZ", "r_wrist": "YX", "l_wrist": "YX",
    "r_knee": "Y", "l_knee": "Y",
}  # fmt: skip

_PARAMS_KEY = {"upper_arm": "upper_arm", "forearm": "forearm", "hand": "hand", "thigh": "thigh"}
_PARAMS_KEY.update({"shank": "shank", "foot": "foot", "head": "head"})


@dataclass
class BodySegment:
    """Fixed geometry of one segment, in its own frame (metres, kg, kg m^2)."""

    name: str
    parent: str | None
    joint: str
    offset: np.ndarray  # (3,) origin in the parent frame
    end: np.ndarray  # (3,) distal end point in this frame
    mass: float
    com: np.ndarray  # (3,) centre of mass in this frame
    inertia: np.ndarray  # (3,) principal moments about the CoM, along x, y, z
    provenance: dict[str, str] = field(default_factory=dict)
    quat: np.ndarray | None = None  # (4,) w x y z orientation in the parent; None = identity
    axes: str | None = None  # hinge axes in order (e.g. "YZ"); None = EULER_ORDER[joint]
    # axis letter -> (3,) unit direction in this segment's frame, for a hinge that does not
    # point along the frame axis it is named after (a measured functional axis)
    axis_vecs: dict[str, np.ndarray] | None = None


def _median_local(rot: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Median over frames of world vectors `vec` (T, 3) expressed in frames `rot` (T, 3, 3)."""
    return np.nanmedian(np.einsum("tji,tj->ti", rot, vec), axis=0)


def build_segments(poses: SegmentPoses, mass_kg: float) -> list[BodySegment]:
    """Fixed segment geometry and inertia from a trial's poses and the body mass."""
    out = []
    for name, parent, joint in TREE:
        rot, org = poses.rot[name], poses.origin[name]
        offset = (
            np.zeros(3)
            if parent is None
            else _median_local(poses.rot[parent], org - poses.origin[parent])
        )
        end = _median_local(rot, poses.end[name] - org)
        length = float(np.linalg.norm(end))
        kind = name.split("_", 1)[-1]
        if name in TRUNK_PARTS:
            p = DE_LEVA_MALE[TRUNK_PARTS[name]]
            m, com = p.mass_frac * mass_kg, p.com_frac * end
        elif name == "head":
            m, com, p = DE_LEVA_MALE["head"].mass_frac * mass_kg, end.copy(), DE_LEVA_MALE["head"]
        else:
            p = DE_LEVA_MALE[_PARAMS_KEY[kind]]
            m, com = p.mass_frac * mass_kg, p.com_frac * end
        if kind == "foot":  # foot's long axis is x
            radii = (p.r_longitudinal, p.r_sagittal, p.r_transverse)
        else:
            radii = (p.r_transverse, p.r_sagittal, p.r_longitudinal)
        inertia = m * (np.array(radii) * length) ** 2
        out.append(
            BodySegment(name, parent, joint, offset, end, m, com, inertia,
                        {"length": "fitted from markers", "mass": "default, de Leva 1996",
                         "inertia": "default, de Leva 1996 radii x fitted length"})
        )  # fmt: skip
    return out


def make_anatomical(segments: list[BodySegment]) -> list[BodySegment]:
    """Give the limb joints their anatomical axes (`ANATOMICAL_AXES`), in place; returns
    the list."""
    for s in segments:
        if s.joint in ANATOMICAL_AXES:
            s.axes = ANATOMICAL_AXES[s.joint]
    return segments


def _f(v) -> str:
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def _scale(gear: str, tau: float) -> str:
    return " ".join(f"{float(g) * tau:.6g}" for g in gear.split())


def to_mjcf(
    segments: list[BodySegment],
    model_name: str,
    floor: bool = False,
    sites: dict[str, list[tuple[str, np.ndarray]]] | None = None,
    contacts: dict[str, list[tuple[str, np.ndarray, float]]] | None = None,
    actuators: dict[str, float] | None = None,
    timestep: float = 0.002,
    floor_slope: float = 0.0,
    soles: dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]] | None = None,
) -> str:
    """MJCF text for the body.

    floor: add a ground plane. floor_slope: the plane is z = -floor_slope * y (a pitching
        mound falls toward +y, the throw direction); 0 is level.
    sites: segment -> [(marker name, (3,) position in the segment frame, metres)]; each
        becomes a site named `m_<marker>`, used as a virtual marker by inverse kinematics.
    contacts: segment -> [(name, (3,) position in the segment frame, radius)]; contact
        spheres (the only geoms that collide, with `soles`).
    soles: segment -> [(name, (3,) centre, (3,) half sizes, (4,) quat)] in the segment
        frame; flat box soles, an alternative to the spheres.
    actuators: dof name -> torque ceiling (N m). Hinges are named `<joint>_<axis>`, ball
        joint axes `<joint>_<x|y|z>` too. Each becomes a motor with ctrl in [-1, 1] and
        gear equal to its ceiling, so torque = activation x ceiling.
    """
    children: dict[str | None, list[BodySegment]] = {}
    for s in segments:
        children.setdefault(s.parent, []).append(s)

    def body(s: BodySegment, depth: int) -> list[str]:
        ind = "  " * depth
        quat = "" if s.quat is None else f' quat="{_f(s.quat)}"'
        lines = [f'{ind}<body name="{s.name}" pos="{_f(s.offset)}"{quat}>']
        if s.joint == "weld":
            pass  # rigidly attached to the parent
        elif s.parent is None:
            lines.append(f'{ind}  <freejoint name="root"/>')
        elif s.joint in BALL_JOINTS:
            lines.append(f'{ind}  <joint name="{s.joint}" type="ball"/>')
        else:
            for axis in (s.axes or EULER_ORDER[s.joint]).lower():
                vec = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}[axis]
                if s.axis_vecs and axis in s.axis_vecs:
                    vec = _f(s.axis_vecs[axis] / np.linalg.norm(s.axis_vecs[axis]))
                lines.append(f'{ind}  <joint name="{s.joint}_{axis}" type="hinge" axis="{vec}"/>')
        lines.append(
            f'{ind}  <inertial pos="{_f(s.com)}" mass="{s.mass:.6g}" '
            f'diaginertia="{_f(s.inertia)}"/>'
        )
        radius = 0.02 if s.name.endswith(("hand", "foot")) else 0.04
        lines.append(
            f'{ind}  <geom name="{s.name}_geom" type="capsule" fromto="0 0 0 {_f(s.end)}" '
            f'size="{radius}" contype="0" conaffinity="0" group="1"/>'
        )
        for cname, pos, rad in (contacts or {}).get(s.name, []):
            lines.append(
                f'{ind}  <geom name="{cname}" type="sphere" pos="{_f(pos)}" size="{rad:.4g}" '
                f'group="2" friction="1.0 0.02 0.002"/>'
            )
        for cname, pos, half, q in (soles or {}).get(s.name, []):
            lines.append(
                f'{ind}  <geom name="{cname}" type="box" pos="{_f(pos)}" size="{_f(half)}" '
                f'quat="{_f(q)}" group="2" friction="1.0 0.02 0.002"/>'
            )
        for marker, pos in (sites or {}).get(s.name, []):
            lines.append(f'{ind}  <site name="m_{marker}" pos="{_f(pos)}" size="0.008" group="3"/>')
        for c in children.get(s.name, []):
            lines += body(c, depth + 1)
        lines.append(f"{ind}</body>")
        return lines

    tilt = -np.arctan(floor_slope)  # rotation about x taking +z to the plane normal
    floor_quat = f"{np.cos(tilt / 2):.8g} {np.sin(tilt / 2):.8g} 0 0"
    floor_geom = (
        f'    <geom name="floor" type="plane" size="30 30 0.1" quat="{floor_quat}" '
        'friction="1.0 0.02 0.002"/>'
    )
    world = [floor_geom] if floor else []
    motors = []
    for dof, tau in (actuators or {}).items():
        joint, axis = dof.rsplit("_", 1)
        if joint in BALL_JOINTS:
            gear = {"x": "1 0 0", "y": "0 1 0", "z": "0 0 1"}[axis]
            gear_s = _scale(gear, tau)
            motors.append(
                f'    <motor name="{dof}" joint="{joint}" gear="{gear_s}" ctrlrange="-1 1"/>'
            )
        else:
            motors.append(
                f'    <motor name="{dof}" joint="{dof}" gear="{tau:.6g}" ctrlrange="-1 1"/>'
            )
    actuator_block = ["  <actuator>", *motors, "  </actuator>"] if motors else []
    root = children[None][0]
    xml = [
        f'<mujoco model="{model_name}">',
        '  <compiler angle="radian" inertiafromgeom="false"/>',
        f'  <option timestep="{timestep:.6g}" gravity="0 0 -9.81"/>',
        "  <worldbody>",
        *world,
        *body(root, 2),
        "  </worldbody>",
        *actuator_block,
        "</mujoco>",
    ]
    return "\n".join(xml) + "\n"
