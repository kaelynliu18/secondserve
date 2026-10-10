"""Segment poses from markers: the kinematic input to the body model.

Every segment frame is right-handed with x anterior, y to the subject's left and z along
the segment toward its proximal end (up when standing in the anatomical position). The
frame origin is the segment's proximal joint centre (the pelvis origin is the midpoint of
the hip joint centres). All arrays are in the world frame, metres.

The 16-segment tree follows design pass 1 (SMPL-like layout, two trunk segments above
the pelvis).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# (segment, parent, joint at the segment origin). Order is parent before child.
TREE: list[tuple[str, str | None, str]] = [
    ("pelvis", None, "root"),
    ("lumbar", "pelvis", "lumbar"),
    ("thorax", "lumbar", "thoracic"),
    ("head", "thorax", "neck"),
    ("r_upper_arm", "thorax", "r_shoulder"),
    ("r_forearm", "r_upper_arm", "r_elbow"),
    ("r_hand", "r_forearm", "r_wrist"),
    ("l_upper_arm", "thorax", "l_shoulder"),
    ("l_forearm", "l_upper_arm", "l_elbow"),
    ("l_hand", "l_forearm", "l_wrist"),
    ("r_thigh", "pelvis", "r_hip"),
    ("r_shank", "r_thigh", "r_knee"),
    ("r_foot", "r_shank", "r_ankle"),
    ("l_thigh", "pelvis", "l_hip"),
    ("l_shank", "l_thigh", "l_knee"),
    ("l_foot", "l_shank", "l_ankle"),
]
SEGMENT_NAMES = [s for s, _, _ in TREE]


@dataclass
class SegmentPoses:
    """Per-frame segment poses.

    rot: segment -> (T, 3, 3), columns are the segment x, y, z axes in world coordinates.
    origin: segment -> (T, 3), proximal joint centre in world coordinates, metres.
    end: segment -> (T, 3), distal end point (child joint centre, fingertip marker, toe,
        or head centroid), metres. Used for segment lengths and inertia.
    rate_hz: sample rate.
    """

    rot: dict[str, np.ndarray]
    origin: dict[str, np.ndarray]
    end: dict[str, np.ndarray]
    rate_hz: float

    @property
    def n_frames(self) -> int:
        return next(iter(self.origin.values())).shape[0]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame_from_z_y(z_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Right-handed frame (T, 3, 3) with z exact and y as close to `y_hint` as possible.

    z_axis, y_hint: (T, 3) world vectors, any length.
    """
    z = _unit(z_axis)
    x = _unit(np.cross(y_hint, z))
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def frame_from_x_y(x_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Right-handed frame (T, 3, 3) with x exact and y as close to `y_hint` as possible."""
    x = _unit(x_axis)
    z = _unit(np.cross(x, y_hint))
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def harrington_hip_centres(
    lasi: np.ndarray, rasi: np.ndarray, lpsi: np.ndarray, rpsi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Hip joint centres (right, left), (T, 3) each, from pelvic markers.

    Regression of Harrington et al. (2007), J. Biomech. 40:595-602, in metres:
    posterior 0.24*PD + 0.0099, inferior 0.30*PW + 0.0109, lateral 0.33*PW + 0.0073,
    measured from the mid-ASIS point, with PW the inter-ASIS width and PD the mid-ASIS to
    mid-PSIS depth. Coefficients transcribed from the paper; population regression.
    """
    mid_asis = (lasi + rasi) / 2
    mid_psis = (lpsi + rpsi) / 2
    pw = np.linalg.norm(lasi - rasi, axis=-1, keepdims=True)
    pd = np.linalg.norm(mid_asis - mid_psis, axis=-1, keepdims=True)
    r = frame_from_x_y(mid_asis - mid_psis, lasi - rasi)
    ant, left, up = r[..., 0], r[..., 1], r[..., 2]
    base = mid_asis - (0.24 * pd + 0.0099) * ant - (0.30 * pw + 0.0109) * up
    lat = (0.33 * pw + 0.0073) * left
    return base - lat, base + lat


# Segment each Driveline marker is rigidly attached to, for inverse kinematics. The
# acromion marker sits on the scapula, which this model folds into the thorax. The lumbar
# segment carries no markers; inverse kinematics places it through its prior.
DRIVELINE_MARKER_SEGMENT: dict[str, str] = {
    "C7": "thorax", "CLAV": "thorax", "STRN": "thorax", "T10": "thorax", "RBAK": "thorax",
    "LSHO": "thorax", "RSHO": "thorax",
    "LFHD": "head", "RFHD": "head", "LBHD": "head", "RBHD": "head",
    "LASI": "pelvis", "RASI": "pelvis", "LPSI": "pelvis", "RPSI": "pelvis",
}  # fmt: skip
for _s in ("L", "R"):
    _x = _s.lower()
    DRIVELINE_MARKER_SEGMENT.update({
        f"{_s}UPA": f"{_x}_upper_arm", f"{_s}ELB": f"{_x}_upper_arm",
        f"{_s}MELB": f"{_x}_upper_arm",
        f"{_s}FRM": f"{_x}_forearm", f"{_s}WRA": f"{_x}_forearm", f"{_s}WRB": f"{_x}_forearm",
        f"{_s}FIN": f"{_x}_hand",
        f"{_s}THI": f"{_x}_thigh", f"{_s}KNE": f"{_x}_thigh", f"{_s}MKNE": f"{_x}_thigh",
        f"{_s}TIB": f"{_x}_shank", f"{_s}ANK": f"{_x}_shank", f"{_s}MANK": f"{_x}_shank",
        f"{_s}HEE": f"{_x}_foot", f"{_s}TOE": f"{_x}_foot",
    })  # fmt: skip


def driveline_segments(markers: np.ndarray, names: list[str], rate_hz: float) -> SegmentPoses:
    """Segment poses from Driveline's 45-marker set.

    markers: (T, 45, 3) world frame, metres, in `names` order.
    Joint centres: hips by Harrington regression; knee, ankle, elbow and wrist as marker
    midpoints; shoulder 6 cm below the acromion marker along the thorax axis; lumbar joint
    at the centroid of the four pelvic markers; thoracic joint at the T10-sternum midpoint;
    neck at the C7-clavicle midpoint. The lumbar frame points from the lumbar to the
    thoracic joint, with its left axis halfway between the pelvis's and the thorax's.
    """
    m = {n: markers[:, i] for i, n in enumerate(names)}
    r_hip, l_hip = harrington_hip_centres(m["LASI"], m["RASI"], m["LPSI"], m["RPSI"])
    pelvis_centre = (m["LASI"] + m["RASI"] + m["LPSI"] + m["RPSI"]) / 4
    neck = (m["C7"] + m["CLAV"]) / 2
    rot, origin, end = {}, {}, {}

    pelvis_rot = frame_from_x_y(
        (m["LASI"] + m["RASI"] - m["LPSI"] - m["RPSI"]) / 2, m["LASI"] - m["RASI"]
    )
    rot["pelvis"], origin["pelvis"], end["pelvis"] = pelvis_rot, (r_hip + l_hip) / 2, pelvis_centre

    mid_trunk = (m["T10"] + m["STRN"]) / 2
    thorax_up = neck - mid_trunk
    thorax_ant = (m["CLAV"] + m["STRN"] - m["C7"] - m["T10"]) / 2
    torso_rot = frame_from_z_y(thorax_up, np.cross(thorax_up, thorax_ant))
    rot["thorax"], origin["thorax"], end["thorax"] = torso_rot, mid_trunk, neck
    left = pelvis_rot[..., 1] + torso_rot[..., 1]
    rot["lumbar"] = frame_from_z_y(mid_trunk - pelvis_centre, left)
    origin["lumbar"], end["lumbar"] = pelvis_centre, mid_trunk

    head_c = (m["LFHD"] + m["RFHD"] + m["LBHD"] + m["RBHD"]) / 4
    head_ant = (m["LFHD"] + m["RFHD"] - m["LBHD"] - m["RBHD"]) / 2
    rot["head"] = frame_from_x_y(head_ant, m["LFHD"] - m["RFHD"])
    origin["head"], end["head"] = neck, head_c

    for s, sgn in (("r", 1.0), ("l", -1.0)):
        S = s.upper()
        # sgn * (medial - lateral) points to the subject's left for both sides.
        shoulder = m[f"{S}SHO"] - 0.06 * torso_rot[..., 2]
        elbow = (m[f"{S}ELB"] + m[f"{S}MELB"]) / 2
        wrist = (m[f"{S}WRA"] + m[f"{S}WRB"]) / 2
        hip = r_hip if s == "r" else l_hip
        knee = (m[f"{S}KNE"] + m[f"{S}MKNE"]) / 2
        ankle = (m[f"{S}ANK"] + m[f"{S}MANK"]) / 2

        rot[f"{s}_upper_arm"] = frame_from_z_y(
            shoulder - elbow, sgn * (m[f"{S}MELB"] - m[f"{S}ELB"])
        )
        origin[f"{s}_upper_arm"], end[f"{s}_upper_arm"] = shoulder, elbow
        # Radial marker (WRA) is lateral in the anatomical position.
        rot[f"{s}_forearm"] = frame_from_z_y(elbow - wrist, sgn * (m[f"{S}WRB"] - m[f"{S}WRA"]))
        origin[f"{s}_forearm"], end[f"{s}_forearm"] = elbow, wrist
        rot[f"{s}_hand"] = frame_from_z_y(wrist - m[f"{S}FIN"], sgn * (m[f"{S}WRB"] - m[f"{S}WRA"]))
        origin[f"{s}_hand"], end[f"{s}_hand"] = wrist, m[f"{S}FIN"]

        rot[f"{s}_thigh"] = frame_from_z_y(hip - knee, sgn * (m[f"{S}MKNE"] - m[f"{S}KNE"]))
        origin[f"{s}_thigh"], end[f"{s}_thigh"] = hip, knee
        rot[f"{s}_shank"] = frame_from_z_y(knee - ankle, sgn * (m[f"{S}MANK"] - m[f"{S}ANK"]))
        origin[f"{s}_shank"], end[f"{s}_shank"] = knee, ankle
        rot[f"{s}_foot"] = frame_from_x_y(m[f"{S}TOE"] - m[f"{S}HEE"], rot[f"{s}_shank"][..., 1])
        origin[f"{s}_foot"], end[f"{s}_foot"] = ankle, m[f"{S}TOE"]

    return SegmentPoses(rot, origin, end, rate_hz)
