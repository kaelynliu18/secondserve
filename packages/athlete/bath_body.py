"""Personal body for a Bath serve from unnamed marker clusters (decision 008 marker map).

Joint centres are functional (`kinematics/functional.py`): SCoRE between neighbouring
rigid clusters, and a sphere fit for each ankle (one marker per foot swings around it).
Anatomical axes are set once at a reference frame (the ready stance, frame 0) and then
carried rigidly by each cluster, so every segment's frame moves with its own markers. Limb
flexion axes (knees, elbows, right wrist) are functional: the dominant axis of each
joint's relative rotation over the clip. Taking the knee axis from the pelvis was wrong for
a turned-out back leg and produced an impossible 60 degree ankle twist (decision 014).

This player is right-handed (M1 tests), so the hitting side maps to the model's right
(`r_`) and the tossing side to the left (`l_`). The racket hangs from the right hand by a
ball grip joint; its mass properties are population defaults until the athlete's racket
is known.

Known limits, recorded in decision 013: the tossing forearm and hand form one cluster, so
the left wrist is held by the IK prior; one marker per foot leaves foot roll to the prior;
the lumbar segment has a single marker.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from secondserve.athlete.mjcf import BodySegment
from secondserve.athlete.segments import SegmentPoses, frame_from_x_y, frame_from_z_y
from secondserve.datasets import bath
from secondserve.kinematics.functional import (
    cluster_poses,
    functional_axis,
    score_centre,
    sphere_centre,
)

MARKER_NAMES = [f"b{i:02d}" for i in range(bath.N_MARKERS)]
REF_FRAME = 0
# Racket marker shape change allowed around contact before the contact data is flagged.
# Away from contact the shape holds to about 1 mm; at impact some trials jump 20 to 110 mm
# (tracking glitches), which makes the measured head speed there unreliable (decision 013).
RACKET_CONTACT_TOL = 0.015

# Bath cluster -> model segment ("hit" = right, "free" = left for this player).
_CLUSTER_SEGMENT = {
    "head": "head", "thorax": "thorax", "pelvis": "pelvis",
    "hit_upper_arm": "r_upper_arm", "hit_forearm": "r_forearm", "hit_hand": "r_hand",
    "free_upper_arm": "l_upper_arm", "free_forearm_hand": "l_forearm",
    "hit_thigh": "r_thigh", "hit_shank": "r_shank", "free_thigh": "l_thigh",
    "free_shank": "l_shank",
}  # fmt: skip

# Marker -> segment for inverse kinematics. Shoulder markers ride on the scapula, which
# the model folds into the thorax.
MARKER_SEGMENT: dict[str, str] = {}
for _c, _seg in _CLUSTER_SEGMENT.items():
    for _i in bath.SEGMENTS[_c]:
        MARKER_SEGMENT[MARKER_NAMES[_i]] = _seg
MARKER_SEGMENT.update({
    MARKER_NAMES[bath.SEGMENTS["hit_shoulder"][0]]: "thorax",
    MARKER_NAMES[bath.SEGMENTS["free_shoulder"][0]]: "thorax",
    MARKER_NAMES[bath.SEGMENTS["lower_back"][0]]: "lumbar",
    MARKER_NAMES[bath.SEGMENTS["hit_foot"][0]]: "r_foot",
    MARKER_NAMES[bath.SEGMENTS["free_foot"][0]]: "l_foot",
})  # fmt: skip
for _i in bath.SEGMENTS["racket"]:
    MARKER_SEGMENT[MARKER_NAMES[_i]] = "racket"

# Population-default racket (strung, 27 in): mass 0.315 kg, balance 0.32 m from the butt,
# swingweight 320 kg cm^2 about an axis 0.10 m from the butt, polar 14 kg cm^2. Replace
# with the athlete's own racket. Grip: butt 0.07 m behind the hand-cluster centre.
RACKET = {"mass": 0.315, "balance": 0.32, "length": 0.686, "swingweight": 0.0320,
          "polar": 0.0014, "butt_behind_hand": 0.07}  # fmt: skip


@dataclass
class BathBodyKinematics:
    """poses: segment poses for the 16-segment tree (world frame, metres).
    racket_rot, racket_origin: (T, 3, 3), (T, 3) racket frame (x face normal toward the
    hitting side, z from head to butt, origin at the butt). head_point: (T, 3) impact-point
    proxy (midpoint of the two head-side markers, from the rigid racket fit). joint_rms:
    functional fit quality per joint, metres."""

    poses: SegmentPoses
    racket_rot: np.ndarray
    racket_origin: np.ndarray
    head_point: np.ndarray
    joint_rms: dict[str, float]
    racket_shape_dev: np.ndarray  # (T,) max change in racket inter-marker distance, metres
    # Functional hinge axes (unit, world frame at frame `ref_frame`), joint -> axis; used
    # as the anatomical body's hinge directions (decision 019).
    hinge_axes: dict[str, np.ndarray] = field(default_factory=dict)
    ref_frame: int = 0

    def racket_contact_ok(self, contact_frame: int, tol: float = RACKET_CONTACT_TOL) -> bool:
        """True if the racket markers stay rigid within `tol` over +-2 frames of contact."""
        k = contact_frame
        return bool(self.racket_shape_dev[max(k - 2, 0) : k + 3].max() < tol)


def _local(R: np.ndarray, t: np.ndarray, world: np.ndarray) -> np.ndarray:
    return np.einsum("tji,tj->ti", R, world - t)


def _world(R: np.ndarray, t: np.ndarray, local: np.ndarray) -> np.ndarray:
    return np.einsum("tij,j->ti", R, local) + t


def bath_kinematics(markers: np.ndarray, rate_hz: float = bath.RATE_HZ) -> BathBodyKinematics:
    """Segment poses from Bath markers (T, 75, 3), world frame, metres, already filtered."""
    S = bath.SEGMENTS
    P = {c: cluster_poses(markers[:, S[c]])[:2] for c in _CLUSTER_SEGMENT}
    P["racket"] = cluster_poses(markers[:, S["racket"]])[:2]
    rms: dict[str, float] = {}

    def joint(a: str, b: str, name: str) -> np.ndarray:
        cA, cB, r = score_centre(*P[a], *P[b])
        rms[name] = r
        return 0.5 * (_world(*P[a], cA) + _world(*P[b], cB))

    r_hip, l_hip = joint("pelvis", "hit_thigh", "r_hip"), joint("pelvis", "free_thigh", "l_hip")
    r_knee = joint("hit_thigh", "hit_shank", "r_knee")
    l_knee = joint("free_thigh", "free_shank", "l_knee")
    r_sh, l_sh = (
        joint("thorax", "hit_upper_arm", "r_shoulder"),
        joint("thorax", "free_upper_arm", "l_shoulder"),
    )
    r_elb = joint("hit_upper_arm", "hit_forearm", "r_elbow")
    l_elb = joint("free_upper_arm", "free_forearm_hand", "l_elbow")
    r_wr = joint("hit_forearm", "hit_hand", "r_wrist")
    neck = joint("thorax", "head", "neck")
    lumbar = joint("pelvis", "thorax", "lumbar")
    ankles = {}
    for side, shank, foot in (("r", "hit_shank", "hit_foot"), ("l", "free_shank", "free_foot")):
        c, _, r = sphere_centre(*P[shank], markers[:, S[foot][0]])
        rms[f"{side}_ankle"] = r
        ankles[side] = _world(*P[shank], c)
    # Left wrist: the forearm-hand cluster's most distal marker from the elbow, at the
    # reference frame, carried by that cluster.
    fh = markers[:, S["free_forearm_hand"]]
    far = int(np.argmax(np.linalg.norm(fh[REF_FRAME] - l_elb[REF_FRAME], axis=1)))
    l_wr = _world(*P["free_forearm_hand"], _local(*P["free_forearm_hand"], fh[:, far])[REF_FRAME])
    head_c = markers[:, S["head"]].mean(axis=1)
    thoracic = 0.5 * (lumbar + neck)
    hand_end = markers[:, S["hit_hand"]].mean(axis=1)
    l_hand_end = l_wr + 0.08 * (l_wr - l_elb) / np.linalg.norm(l_wr - l_elb, axis=1, keepdims=True)

    origin = {
        "pelvis": 0.5 * (r_hip + l_hip), "lumbar": lumbar, "thorax": thoracic, "head": neck,
        "r_upper_arm": r_sh, "r_forearm": r_elb, "r_hand": r_wr,
        "l_upper_arm": l_sh, "l_forearm": l_elb, "l_hand": l_wr,
        "r_thigh": r_hip, "r_shank": r_knee, "r_foot": ankles["r"],
        "l_thigh": l_hip, "l_shank": l_knee, "l_foot": ankles["l"],
    }  # fmt: skip
    end = {
        "pelvis": lumbar, "lumbar": thoracic, "thorax": neck, "head": head_c,
        "r_upper_arm": r_elb, "r_forearm": r_wr, "r_hand": hand_end,
        "l_upper_arm": l_elb, "l_forearm": l_wr, "l_hand": l_hand_end,
        "r_thigh": r_knee, "r_shank": ankles["r"], "r_foot": markers[:, S["hit_foot"][0]],
        "l_thigh": l_knee, "l_shank": ankles["l"], "l_foot": markers[:, S["free_foot"][0]],
    }  # fmt: skip

    # Anatomical frames at the reference frame, then carried by each segment's cluster.
    k = REF_FRAME
    pelvis_ref = frame_from_z_y((lumbar - origin["pelvis"])[k : k + 1], (l_hip - r_hip)[k : k + 1])[
        0
    ]
    thorax_ref = frame_from_z_y((neck - thoracic)[k : k + 1], (l_sh - r_sh)[k : k + 1])[0]
    y_trunk, y_pelvis = thorax_ref[:, 1], pelvis_ref[:, 1]

    def hinge_y(a: str, b: str, name: str, toward: np.ndarray) -> np.ndarray:
        # Functional flexion axis (decision 014): the dominant axis of b's rotation
        # relative to a, signed to point to the subject's left like `toward`.
        axis, frac = functional_axis(P[a][0], P[b][0], k)
        rms[f"{name}_axis_frac"] = 1.0 - frac  # share of rotation off the axis
        w = P[a][0][k] @ axis
        return w if w @ toward >= 0 else -w

    knee_r = hinge_y("hit_thigh", "hit_shank", "r_knee", y_pelvis)
    knee_l = hinge_y("free_thigh", "free_shank", "l_knee", y_pelvis)
    elbow_r = hinge_y("hit_upper_arm", "hit_forearm", "r_elbow", y_trunk)
    elbow_l = hinge_y("free_upper_arm", "free_forearm_hand", "l_elbow", y_trunk)
    wrist_r = hinge_y("hit_forearm", "hit_hand", "r_wrist", y_trunk)
    ref_rot = {"pelvis": pelvis_ref, "thorax": thorax_ref}
    # The hand's lateral axis is the forearm's (the elbow axis), so the two frames start
    # without a twist the two-hinge wrist cannot carry. Taken from the wrist's own
    # functional axis it set them 44-108 degrees apart about the forearm, and the wrist
    # angles flipped by up to 125 degrees in one frame at contact (Bath 54, 60, 72, 108).
    # The wrist hinge still points along that functional axis (`hinge_axes`).
    for seg, yh in (("head", y_trunk), ("r_upper_arm", elbow_r), ("r_forearm", elbow_r),
                    ("r_hand", elbow_r), ("l_upper_arm", elbow_l), ("l_forearm", elbow_l),
                    ("r_thigh", knee_r), ("r_shank", knee_r), ("l_thigh", knee_l),
                    ("l_shank", knee_l)):  # fmt: skip
        z = (end[seg] - origin[seg])[k] if seg == "head" else (origin[seg] - end[seg])[k]
        ref_rot[seg] = frame_from_z_y(z[None], yh[None])[0]
    rot = {}
    for cluster, seg in _CLUSTER_SEGMENT.items():
        Rc = P[cluster][0]
        rot[seg] = Rc @ (Rc[k].T @ ref_rot[seg])
    rot["l_hand"] = rot["l_forearm"]
    left = rot["pelvis"][..., 1] + rot["thorax"][..., 1]
    rot["lumbar"] = frame_from_z_y(thoracic - lumbar, left)
    # One marker per foot leaves foot roll unobserved. A serve barely rolls the feet, so the
    # foot's lateral axis is kept horizontal (decision 013); taking it from the shank tipped
    # the sole up to 9 cm into the floor when the heel rose.
    for side in ("r", "l"):
        y_h = rot[f"{side}_shank"][..., 1].copy()
        y_h[:, 2] = 0.0
        rot[f"{side}_foot"] = frame_from_x_y(end[f"{side}_foot"] - origin[f"{side}_foot"], y_h)
    poses = SegmentPoses(rot, origin, end, rate_hz)

    # Racket from a rigid fit of its three markers (throat 0, head sides 1 and 2) to their
    # reference shape, so a glitch on one marker at impact is spread over the fit instead
    # of moving the head point directly.
    Rr, tr = P["racket"]
    ref = cluster_poses(markers[:, S["racket"]])[2]
    head_local = 0.5 * (ref[1] + ref[2])
    long_local = ref[0] - head_local  # head -> throat, toward the butt
    frame_local = frame_from_z_y(
        long_local[None], np.cross(long_local, np.cross(ref[1] - ref[0], ref[2] - ref[0]))[None]
    )[0]
    racket_rot = Rr @ frame_local
    head_point = _world(Rr, tr, head_local)
    hand_c = markers[:, S["hit_hand"]].mean(axis=1)
    zr = racket_rot[..., 2]
    # Butt: the hand-cluster centre projected on the long axis, moved toward the butt.
    proj = np.median(np.sum((hand_c - head_point) * zr, axis=1))
    butt = head_point + (proj + RACKET["butt_behind_hand"]) * zr
    rk = markers[:, S["racket"]]
    shape = np.stack(
        [np.linalg.norm(rk[:, i] - rk[:, j], axis=1) for i, j in ((0, 1), (0, 2), (1, 2))], 1
    )
    shape_dev = np.abs(shape - np.median(shape, axis=0)).max(axis=1)
    hinge_axes = {"r_knee": knee_r, "l_knee": knee_l, "r_elbow": elbow_r, "l_elbow": elbow_l,
                  "r_wrist": wrist_r}  # fmt: skip
    return BathBodyKinematics(poses, racket_rot, butt, head_point, rms, shape_dev, hinge_axes, k)


def racket_segment(kin: BathBodyKinematics) -> tuple[BodySegment, np.ndarray]:
    """Racket body on the right hand: (segment in the racket frame, quat in the hand frame).

    The racket hangs from a ball "grip" joint at the butt; `quat` is its mean orientation
    in the hand, and the joint carries the rest. Mass properties are the population
    defaults in RACKET; the head point is measured.
    """
    Rh, oh = kin.poses.rot["r_hand"], kin.poses.origin["r_hand"]
    offset = np.median(_local(Rh, oh, kin.racket_origin), axis=0)
    rel = np.einsum("tji,tjk->tik", Rh, kin.racket_rot)
    # Average relative rotation (chordal mean via SVD of the summed matrices).
    U, _, Vt = np.linalg.svd(rel.sum(axis=0))
    rel_mean = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    quat = Rotation.from_matrix(rel_mean).as_quat()[[3, 0, 1, 2]]
    head = np.median(_local(kin.racket_rot, kin.racket_origin, kin.head_point), axis=0)
    m, bal = RACKET["mass"], RACKET["balance"]
    i_trans = RACKET["swingweight"] - m * (bal - 0.10) ** 2  # parallel axis to the CoM
    seg = BodySegment(
        "racket",
        "r_hand",
        "grip",
        offset,
        head,
        m,
        np.array([0, 0, -bal]),
        np.array([i_trans, i_trans, RACKET["polar"]]),
        {"mass": "default racket", "inertia": "default racket", "head": "measured"},
    )
    return seg, quat
