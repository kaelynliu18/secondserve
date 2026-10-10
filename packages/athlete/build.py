"""One call from Driveline markers to a personal body and its joint-angle trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.athlete.mjcf import BodySegment, build_segments, to_mjcf
from secondserve.athlete.segments import (
    DRIVELINE_MARKER_SEGMENT,
    SegmentPoses,
    driveline_segments,
)
from secondserve.kinematics.ik import fit_ik, virtual_markers
from secondserve.sim.inverse_dynamics import lowpass, poses_to_qpos

METHODS = ("direct", "ik")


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
    cutoff_hz: float, method: str = "ik", name: str = "body",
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
    sites = virtual_markers(mk, names, DRIVELINE_MARKER_SEGMENT, poses)
    model = mujoco.MjModel.from_xml_string(to_mjcf(segs, name, sites=sites))
    qpos = poses_to_qpos(model, poses)
    fit = fit_ik(model, mk, names, qpos, max_iter=0 if method == "direct" else 20)
    return FittedBody(model, fit.qpos, poses, segs, fit.marker_rms)
