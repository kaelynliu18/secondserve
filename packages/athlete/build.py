"""One call from Driveline markers to a personal body and its joint-angle trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.athlete.mjcf import BodySegment, build_segments, make_anatomical, to_mjcf
from secondserve.athlete.segments import (
    DRIVELINE_MARKER_SEGMENT,
    SegmentPoses,
    driveline_segments,
)
from secondserve.kinematics.ik import fit_ik, virtual_markers
from secondserve.sim.inverse_dynamics import lowpass, poses_to_qpos

METHODS = ("direct", "ik")
# Racket markers are rigid and define the outcome (head speed at contact); weighting them
# up makes the hand's soft-tissue markers absorb the racket-hand mismatch (decision 013).
RACKET_MARKER_WEIGHT = 5.0
# The hand markers sit a few centimetres from the wrist, so they barely hold it; with the
# racket on a ball grip, the wrist drifted 200+ degrees from its anatomical start (Bath 60,
# 72). Metres of marker error per radian of wrist change, as `fit_ik`'s prior_weight.
WRIST_PRIOR = 0.1


@dataclass
class FittedBody:
    """model: MuJoCo body with virtual-marker sites. qpos: (T, nq) joint angles.
    marker_rms: (T,) RMS marker error of qpos, metres."""

    model: mujoco.MjModel
    qpos: np.ndarray
    poses: SegmentPoses
    segments: list[BodySegment]
    marker_rms: np.ndarray


def fit_driveline_body(
    markers: np.ndarray, names: list[str], rate_hz: float, mass_kg: float,
    cutoff_hz: float, method: str = "ik", name: str = "body", anatomical: bool = False,
) -> FittedBody:  # fmt: skip
    """Low-pass markers, build segment poses and the body, then fit joint angles.

    method "direct": each joint angle from its two marker-derived segment frames.
    method "ik": whole-body inverse kinematics, started from the direct solution.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    mk = lowpass(markers, rate_hz, cutoff_hz)
    poses = driveline_segments(mk, names, rate_hz)
    segs = build_segments(poses, mass_kg)
    if anatomical:
        make_anatomical(segs)
    sites = virtual_markers(mk, names, DRIVELINE_MARKER_SEGMENT, poses)
    model = mujoco.MjModel.from_xml_string(to_mjcf(segs, name, sites=sites))
    qpos = poses_to_qpos(model, poses)
    fit = fit_ik(model, mk, names, qpos, max_iter=0 if method == "direct" else 20)
    return FittedBody(model, fit.qpos, poses, segs, fit.marker_rms)


def bath_defaults(markers: np.ndarray) -> tuple[float, float]:
    """(height_m, mass_kg) population defaults for an unmeasured Bath player.

    Height: standing head-marker centroid in the first 20 frames plus 0.10 m to the
    vertex (estimate). Mass: BMI 23 kg/m^2 at that height (population default).
    """
    from secondserve.datasets import bath

    head = np.nanmedian(markers[:20, bath.SEGMENTS["head"], 2])
    height = float(head + 0.10)
    return height, 23.0 * height**2


def fit_bath_body(
    markers: np.ndarray, rate_hz: float, mass_kg: float, cutoff_hz: float,
    method: str = "ik", name: str = "bath", anatomical: bool = False,
) -> tuple[FittedBody, BathBodyKinematics]:  # noqa: F821  # fmt: skip
    """Bath serve: functional joint centres, 16-segment body plus welded racket, joint angles.
    anatomical: limb joints with anatomical axes (`mjcf.ANATOMICAL_AXES`, decision 019)."""
    from secondserve.athlete.bath_body import (
        MARKER_NAMES,
        MARKER_SEGMENT,
        bath_kinematics,
        racket_segment,
    )

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    mk = lowpass(markers, rate_hz, cutoff_hz)
    kin = bath_kinematics(mk, rate_hz)
    segs = build_segments(kin.poses, mass_kg)
    if anatomical:
        make_anatomical(segs)
        # Each flexion hinge along its measured functional axis, in the child's frame: the
        # segment frames square their y axis against their own long axis, which left the
        # knee hinge 8-11 degrees off the knee's real axis.
        child = {s.joint: s for s in segs}
        for joint, axis_world in kin.hinge_axes.items():
            s = child[joint]
            s.axis_vecs = {"y": kin.poses.rot[s.name][kin.ref_frame].T @ axis_world}
    racket, quat = racket_segment(kin)
    racket.quat = quat
    poses = kin.poses
    poses.rot["racket"], poses.origin["racket"] = kin.racket_rot, kin.racket_origin
    poses.end["racket"] = kin.head_point
    sites = virtual_markers(mk, MARKER_NAMES, MARKER_SEGMENT, poses)
    model = mujoco.MjModel.from_xml_string(to_mjcf(segs + [racket], name, sites=sites))
    qpos = poses_to_qpos(model, poses, extra=[("racket", "r_hand", "grip")])
    racket_w = {n: RACKET_MARKER_WEIGHT for n, seg in MARKER_SEGMENT.items() if seg == "racket"}
    fit = fit_ik(model, mk, MARKER_NAMES, qpos, max_iter=0 if method == "direct" else 20,
                 weights=racket_w, joint_prior={"r_wrist": WRIST_PRIOR})  # fmt: skip
    return FittedBody(model, fit.qpos, poses, segs + [racket], fit.marker_rms), kin
