"""Lab-to-world conversion shared by the public dataset loaders.

World frame (CLAUDE.md): z up, metres, +y in the direction of play (serve or throw),
x = y cross z. Both public labs use z up with +x in the direction of play, so the
conversion is a rotation of +90 degrees about z plus a unit scale. The lab origin is
kept: neither lab has a court, so positions are not relative to a baseline.
"""

from __future__ import annotations

import numpy as np

# Rows map lab axes to world axes: world = R @ lab.  world x = -lab y, world y = lab x.
R_LAB_XFWD_TO_WORLD = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def lab_to_world(points: np.ndarray, scale: float) -> np.ndarray:
    """Convert lab points with +x forward and z up to the world frame.

    points: (..., 3) float, lab frame, lab units.
    scale: lab units to metres (0.001 for mm, 1.0 for m).
    Returns (..., 3) float, world frame, metres.
    """
    return (np.asarray(points, dtype=float) * scale) @ R_LAB_XFWD_TO_WORLD.T
