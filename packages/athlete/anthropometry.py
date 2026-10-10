"""Segment inertial parameters as fractions of body mass and segment length.

Values from de Leva (1996), "Adjustments to Zatsiorsky-Seluyanov's segment inertia
parameters", J. Biomech. 29(9):1223-1230, Table 4, male column. Checked value by value
against a scan of the table on 2026-10-10 (decision 010). They are population defaults
(tagged `default` in athlete.json). The row used for each segment is the one whose
endpoints match ours (noted per entry).

Fields: mass fraction of body mass; CoM position as a fraction of segment length from
the proximal joint; radii of gyration as fractions of segment length about the
sagittal (flexion, body y), transverse (ab/adduction, body x) and longitudinal (body z)
axes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SegmentParams:
    mass_frac: float
    com_frac: float
    r_sagittal: float
    r_transverse: float
    r_longitudinal: float


DE_LEVA_MALE: dict[str, SegmentParams] = {
    # Head: vertex to cervicale row (alternative endpoints).
    "head": SegmentParams(0.0694, 0.5002, 0.303, 0.315, 0.261),
    # Whole trunk, cervicale to mid-hip row (alternative endpoints). Not used by the
    # 16-segment body, which splits the trunk into the three parts below.
    "trunk": SegmentParams(0.4346, 0.5138, 0.328, 0.306, 0.169),
    "upper_arm": SegmentParams(0.0271, 0.5772, 0.285, 0.269, 0.158),
    "forearm": SegmentParams(0.0162, 0.4574, 0.276, 0.265, 0.121),
    "hand": SegmentParams(0.0061, 0.7900, 0.628, 0.513, 0.401),
    "thigh": SegmentParams(0.1416, 0.4095, 0.329, 0.329, 0.149),
    # Shank: knee joint centre to ankle joint centre row, matching our endpoints.
    "shank": SegmentParams(0.0433, 0.4395, 0.251, 0.246, 0.102),
    # Foot: heel to toe tip. Our foot runs ankle centre to toe marker, so its CoM and
    # radii are approximate (foot is 1.4% of body mass).
    "foot": SegmentParams(0.0137, 0.4415, 0.257, 0.245, 0.124),
    # Trunk parts. de Leva measures their CoM from the cranial end: UPT suprasternale to
    # xiphoid 29.99%, MPT xiphoid to omphalion 45.02%, LPT omphalion to mid-hip 61.15%.
    # Our segments run caudal to cranial, so com_frac below is 1 minus those values.
    "upper_trunk": SegmentParams(0.1596, 1 - 0.2999, 0.716, 0.454, 0.659),
    "middle_trunk": SegmentParams(0.1633, 1 - 0.4502, 0.482, 0.383, 0.468),
    "lower_trunk": SegmentParams(0.1117, 1 - 0.6115, 0.615, 0.551, 0.587),
}

# Our trunk segments and the de Leva part each one stands for. Endpoints differ somewhat:
# our pelvis runs mid-hip to the pelvic-marker centroid (LPT runs to the omphalion), our
# lumbar segment to the T10-sternum midpoint (MPT to the xiphoid), our thorax to the
# C7-clavicle midpoint (UPT to the suprasternale).
TRUNK_PARTS = {"pelvis": "lower_trunk", "lumbar": "middle_trunk", "thorax": "upper_trunk"}
