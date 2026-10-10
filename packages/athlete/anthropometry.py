"""Segment inertial parameters as fractions of body mass and segment length.

Values transcribed from de Leva (1996), "Adjustments to Zatsiorsky-Seluyanov's segment
inertia parameters", J. Biomech. 29(9):1223-1230, Table 4, male. They are population
defaults (tagged `default` in athlete.json). Check them against the paper before any
result depends on a single value.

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
    "head": SegmentParams(0.0694, 0.5002, 0.303, 0.315, 0.261),
    "trunk": SegmentParams(0.4346, 0.5138, 0.328, 0.306, 0.169),
    "upper_arm": SegmentParams(0.0271, 0.5772, 0.285, 0.269, 0.158),
    "forearm": SegmentParams(0.0162, 0.4574, 0.276, 0.265, 0.121),
    "hand": SegmentParams(0.0061, 0.7900, 0.628, 0.513, 0.401),
    "thigh": SegmentParams(0.1416, 0.4095, 0.329, 0.329, 0.149),
    "shank": SegmentParams(0.0433, 0.4459, 0.255, 0.249, 0.103),
    "foot": SegmentParams(0.0137, 0.4415, 0.257, 0.245, 0.124),
}

# de Leva's trunk split into lower (LPT 11.17%, our pelvis), middle (MPT 16.33%, our
# lumbar segment) and upper (UPT 15.96%, our thorax) parts. The split CoMs and radii are
# not used: each part puts its CoM at its midpoint and reuses the whole-trunk radii scaled
# to its own length (an approximation).
PELVIS_MASS_FRAC = 0.1117
LUMBAR_MASS_FRAC = 0.1633
THORAX_MASS_FRAC = 0.1596
