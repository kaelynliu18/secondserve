"""Loader for the Bath tennis serve dataset (Durlind, Martinez-Hernandez and Assaf, 2025).

Source: https://researchdata.bath.ac.uk/1454/ (DOI 10.15125/BATH-01454), CC BY 4.0.
Expected layout under `root` (default `data/public/bath_serve/raw/`):

    Spatio-Temporal Serve Data/4D_<id>.mat   one serve each, variable `Serves3D`
    Data Labels.xlsx                         outcome (In/Out/Net) and landing X, Y

Raw facts, checked by opening the files on 2026-10-10:
- `Serves3D` is (75, 3, 301) float64: markers, lab xyz, frames. Millimetres, z up.
- 180 fps (from the dataset page), so 301 frames span 1.667 s. No missing values.
- 42 serves; serve 115 has no label. All serves appear to come from one right-handed
  player (head height and foot positions are the same in every file).
- The serve goes toward lab +x (the racket's horizontal velocity at peak speed points
  along +x in every swing trial).
- **There are no marker names.** `SEGMENTS` below was inferred from rigid clusters
  (markers whose pairwise distances stay constant) and from where each cluster sits on
  the body. It is an inference, not the authors' labelling.
- Racket markers in trials 1 and 6 (and 50, borderline) are not rigid: the median
  change in distance between racket markers is 11 to 25 mm, against about 1 mm
  elsewhere, which points to label swaps or gap-filling. They load, with `racket_ok` False.
- Trials 86 and 95 show no swing inside the window (racket peak under 15 m/s, at the
  last frame). They load, with `has_swing` False.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from secondserve.datasets.frames import lab_to_world
from secondserve.paths import DATA_DIR

DEFAULT_ROOT = DATA_DIR / "public" / "bath_serve" / "raw"
RATE_HZ = 180.0
N_MARKERS = 75
N_FRAMES = 301
MIN_SWING_SPEED = 15.0  # m/s; a real serve's racket markers exceed this before the last frame
RACKET_RIGID_TOL = 0.010  # m; median sd of racket inter-marker distances for a usable racket

# Inferred marker indices per body segment (see module docstring). "hit" is the racket
# arm (the right side for this right-handed player), "free" is the tossing side.
SEGMENTS: dict[str, list[int]] = {
    "racket": [0, 1, 2],
    "head": [3, 4, 5, 6],
    "thorax": [7, 10, 27],
    "hit_shoulder": [8],
    "free_shoulder": [9],
    "free_upper_arm": [11, 12, 13, 14, 15, 16, 17, 18, 19],
    "free_forearm_hand": [20, 21, 22, 23, 24, 25, 26],
    "hit_upper_arm": [28, 29, 30, 31, 32, 33, 34, 35],
    "hit_forearm": [36, 37, 38, 39],
    "hit_hand": [40, 41, 42, 43],
    "lower_back": [44],
    "pelvis": [45, 46, 47, 48, 49, 50],
    "hit_thigh": [51, 52, 53, 54, 55],
    "hit_shank": [56, 57, 58, 59, 60, 61],
    "hit_foot": [62],
    "free_thigh": [63, 64, 65, 66],
    "free_shank": [67, 68, 69, 70, 71, 72, 73],
    "free_foot": [74],
}

# Segment-centroid links for stick-figure drawing.
LINKS: list[tuple[str, str]] = [
    ("head", "thorax"),
    ("thorax", "hit_shoulder"),
    ("thorax", "free_shoulder"),
    ("hit_shoulder", "hit_upper_arm"),
    ("hit_upper_arm", "hit_forearm"),
    ("hit_forearm", "hit_hand"),
    ("hit_hand", "racket"),
    ("free_shoulder", "free_upper_arm"),
    ("free_upper_arm", "free_forearm_hand"),
    ("thorax", "lower_back"),
    ("lower_back", "pelvis"),
    ("pelvis", "hit_thigh"),
    ("hit_thigh", "hit_shank"),
    ("hit_shank", "hit_foot"),
    ("pelvis", "free_thigh"),
    ("free_thigh", "free_shank"),
    ("free_shank", "free_foot"),
]


@dataclass
class BathServe:
    """One serve.

    markers: (T, 75, 3) float, world frame, metres, sampled at `rate_hz`.
    outcome: "In", "Out", "Net", or None if unlabelled.
    landing_xy: landing coordinates from the label sheet, units and origin undocumented
        by the authors (values look like metres); None unless outcome is "In".
    contact_frame: frame of peak racket-marker speed, used as the contact estimate.
    has_swing: False when the racket never reaches MIN_SWING_SPEED before the last frame.
    racket_ok: False when the racket markers are not rigid (see module docstring).
    """

    trial_id: int
    markers: np.ndarray
    rate_hz: float
    outcome: str | None
    landing_xy: tuple[float, float] | None
    contact_frame: int
    has_swing: bool
    racket_ok: bool

    def segment_centroid(self, name: str) -> np.ndarray:
        """(T, 3) world-frame centroid of a segment's markers, metres."""
        return self.markers[:, SEGMENTS[name]].mean(axis=1)


def racket_speed(markers: np.ndarray, rate_hz: float = RATE_HZ) -> np.ndarray:
    """(T-1,) speed of the racket-marker centroid in m/s, by forward difference."""
    c = markers[:, SEGMENTS["racket"]].mean(axis=1)
    return np.linalg.norm(np.diff(c, axis=0), axis=-1) * rate_hz


def rigidity(markers: np.ndarray, indices: list[int]) -> float:
    """Median over marker pairs of the sd over time of their distance, metres.

    markers: (T, M, 3) metres. A rigid segment gives a value near zero.
    """
    p = markers[:, indices]
    d = np.linalg.norm(p[:, :, None] - p[:, None], axis=-1)
    iu = np.triu_indices(len(indices), 1)
    return float(np.median(d.std(axis=0)[iu]))


def list_trial_ids(root: Path = DEFAULT_ROOT) -> list[int]:
    """Serve ids with a MAT file under `root`, ascending."""
    folder = root / "Spatio-Temporal Serve Data"
    ids = [
        int(m.group(1)) for p in folder.glob("4D_*.mat") if (m := re.match(r"4D_(\d+)$", p.stem))
    ]
    return sorted(ids)


def load_labels(root: Path = DEFAULT_ROOT) -> dict[int, tuple[str, tuple[float, float] | None]]:
    """Outcome and landing point per serve id, from `Data Labels.xlsx`."""
    import openpyxl

    sheet = openpyxl.load_workbook(root / "Data Labels.xlsx", read_only=True, data_only=True).active
    labels: dict[int, tuple[str, tuple[float, float] | None]] = {}
    for serve, outcome, x, y in sheet.iter_rows(min_row=3, max_col=4, values_only=True):
        if serve is None:
            continue
        outcome = str(outcome).strip()
        landing = (float(x), float(y)) if isinstance(x, (int, float)) else None
        labels[int(serve)] = (outcome, landing)
    return labels


def convert_raw(raw: np.ndarray) -> np.ndarray:
    """Raw `Serves3D` (75, 3, T) lab mm -> (T, 75, 3) world frame, metres."""
    if raw.ndim != 3 or raw.shape[0] != N_MARKERS or raw.shape[1] != 3:
        raise ValueError(f"expected (75, 3, T) array, got {raw.shape}")
    return lab_to_world(raw.transpose(2, 0, 1), scale=0.001)


def load_trial(trial_id: int, root: Path = DEFAULT_ROOT, labels: dict | None = None) -> BathServe:
    """Load one serve by id. Raises FileNotFoundError if the file is missing."""
    path = root / "Spatio-Temporal Serve Data" / f"4D_{trial_id}.mat"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see docs/datasets.md for the download")
    markers = convert_raw(sio.loadmat(path)["Serves3D"])
    labels = load_labels(root) if labels is None else labels
    outcome, landing = labels.get(trial_id, (None, None))
    speed = racket_speed(markers)
    contact = int(speed.argmax())
    has_swing = bool(speed.max() >= MIN_SWING_SPEED and contact < len(speed) - 1)
    racket_ok = rigidity(markers, SEGMENTS["racket"]) < RACKET_RIGID_TOL
    return BathServe(trial_id, markers, RATE_HZ, outcome, landing, contact, has_swing, racket_ok)


def load_all(root: Path = DEFAULT_ROOT) -> list[BathServe]:
    """Every serve under `root`, ascending id."""
    labels = load_labels(root)
    return [load_trial(i, root, labels) for i in list_trial_ids(root)]
