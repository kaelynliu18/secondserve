"""Loader for Driveline OpenBiomechanics pitching (C3D markers plus metadata).

Source: https://github.com/drivelineresearch/openbiomechanics, release `dataset-v1`.
Data licence CC BY-NC-SA 4.0 with a professional-organisation exclusion (docs/licenses.md).
Expected layout under `root` (default `data/public/driveline/`):

    c3d/c3d/<user>/<filename_new>                    one pitch per C3D
    openbiomechanics/baseball_pitching/data/metadata.csv
    openbiomechanics/baseball_pitching/data/poi/poi_metrics.csv

Raw facts, checked by opening the files on 2026-10-10:
- 411 fastball trials from 100 pitchers, plus 100 static `*_model.c3d` files (unused).
- 360 Hz, units metres, z up. Lab +x points from second base to home plate (the throw
  direction), +y toward first base (Driveline README, "Global Coordinate System").
- 45 Plug-in-Gait style markers; some files carry 3 extra (LIC, RIC, ...), and marker
  order differs between files, so markers are selected by name in `MARKERS` order.
  Some files prefix every label with `Skeleton_001_`; prefixes are stripped.
- One trial has a few NaN samples (max 0.3% of values); they are kept as NaN.
- Throwing hand: 328 right, 83 left (`p_throws` in the POI table).
- C3D files carry no events. Event times (peak knee height, 10% and 100% foot contact,
  max external rotation, ball release, max internal rotation) are in the full-signal
  joint-angle table, seconds from the C3D's first frame (`load_events`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from secondserve.datasets.frames import lab_to_world
from secondserve.paths import DATA_DIR

DEFAULT_ROOT = DATA_DIR / "public" / "driveline"
RATE_HZ = 360.0
MPH_TO_MPS = 0.44704

MARKERS: list[str] = [
    "C7", "CLAV", "STRN", "T10", "RBAK",
    "LFHD", "RFHD", "LBHD", "RBHD",
    "LSHO", "LUPA", "LELB", "LMELB", "LFRM", "LWRA", "LWRB", "LFIN",
    "RSHO", "RUPA", "RELB", "RMELB", "RFRM", "RWRA", "RWRB", "RFIN",
    "LASI", "RASI", "LPSI", "RPSI",
    "LTHI", "LKNE", "LMKNE", "LTIB", "LANK", "LMANK", "LHEE", "LTOE",
    "RTHI", "RKNE", "RMKNE", "RTIB", "RANK", "RMANK", "RHEE", "RTOE",
]  # fmt: skip

# Marker links for stick-figure drawing.
LINKS: list[tuple[str, str]] = [
    ("C7", "CLAV"), ("CLAV", "STRN"), ("C7", "T10"),
    ("LFHD", "RFHD"), ("RFHD", "RBHD"), ("RBHD", "LBHD"), ("LBHD", "LFHD"),
    ("CLAV", "LSHO"), ("LSHO", "LELB"), ("LELB", "LWRA"), ("LWRA", "LFIN"),
    ("CLAV", "RSHO"), ("RSHO", "RELB"), ("RELB", "RWRA"), ("RWRA", "RFIN"),
    ("LASI", "RASI"), ("RASI", "RPSI"), ("RPSI", "LPSI"), ("LPSI", "LASI"),
    ("LASI", "LKNE"), ("LKNE", "LANK"), ("LANK", "LHEE"), ("LHEE", "LTOE"), ("LANK", "LTOE"),
    ("RASI", "RKNE"), ("RKNE", "RANK"), ("RANK", "RHEE"), ("RHEE", "RTOE"), ("RANK", "RTOE"),
    ("T10", "LPSI"), ("T10", "RPSI"),
]  # fmt: skip


@dataclass
class DrivelinePitch:
    """One pitch.

    markers: (T, 45, 3) float, world frame, metres, sampled at `rate_hz`; order is
        `MARKERS`; NaN where the marker was missing.
    pitch_speed_mps: radar pitch speed from metadata, m/s.
    throws: "R" or "L".
    """

    session_pitch: str
    user: int
    markers: np.ndarray
    rate_hz: float
    pitch_speed_mps: float
    mass_kg: float
    height_m: float
    throws: str

    def marker(self, name: str) -> np.ndarray:
        """(T, 3) world-frame trajectory of one named marker, metres."""
        return self.markers[:, MARKERS.index(name)]


def _data_dir(root: Path) -> Path:
    return root / "openbiomechanics" / "baseball_pitching" / "data"


def load_index(root: Path = DEFAULT_ROOT):
    """Metadata joined with throwing hand: one row per pitch (pandas DataFrame)."""
    import pandas as pd

    meta = pd.read_csv(_data_dir(root) / "metadata.csv")
    poi = pd.read_csv(
        _data_dir(root) / "poi" / "poi_metrics.csv", usecols=["session_pitch", "p_throws"]
    )
    index = meta.merge(poi, on="session_pitch", how="left", validate="one_to_one")
    if index["p_throws"].isna().any():
        raise ValueError("pitches without a throwing hand in poi_metrics.csv")
    return index


def normalise_label(label: str) -> str:
    """Strip a `Skeleton_NNN_` or `subject:` prefix from a C3D marker label."""
    return re.sub(r"^(Skeleton_\d+_|[^:]*:)", "", label.strip())


def read_c3d_markers(path: Path) -> tuple[np.ndarray, float]:
    """Read a C3D: returns ((T, 45, 3) lab-frame metres in MARKERS order, rate in Hz)."""
    import ezc3d

    c3d = ezc3d.c3d(str(path))
    point = c3d["parameters"]["POINT"]
    units = point["UNITS"]["value"][0].strip()
    scale = {"m": 1.0, "mm": 0.001}.get(units)
    if scale is None:
        raise ValueError(f"{path.name}: unexpected point units {units!r}")
    labels = [normalise_label(s) for s in point["LABELS"]["value"]]
    missing = [m for m in MARKERS if m not in labels]
    if missing:
        raise ValueError(f"{path.name}: missing markers {missing}")
    xyz = c3d["data"]["points"][:3]  # (3, M, T)
    sel = xyz[:, [labels.index(m) for m in MARKERS], :].transpose(2, 1, 0) * scale
    return sel, float(point["RATE"]["value"][0])


def load_pitch(row, root: Path = DEFAULT_ROOT) -> DrivelinePitch:
    """Load one pitch from a row of `load_index`. Raises FileNotFoundError if missing."""
    path = root / "c3d" / "c3d" / f"{int(row.user):06d}" / row.filename_new
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see docs/datasets.md for the download")
    lab, rate = read_c3d_markers(path)
    if rate != RATE_HZ:
        raise ValueError(f"{path.name}: rate {rate} Hz, expected {RATE_HZ}")
    return DrivelinePitch(
        session_pitch=str(row.session_pitch),
        user=int(row.user),
        markers=lab_to_world(lab, scale=1.0),
        rate_hz=rate,
        pitch_speed_mps=float(row.pitch_speed_mph) * MPH_TO_MPS,
        mass_kg=float(row.session_mass_kg),
        height_m=float(row.session_height_m),
        throws=str(row.p_throws),
    )


EVENTS = ("pkh_time", "fp_10_time", "fp_100_time", "MER_time", "BR_time", "MIR_time")


def load_events(root: Path = DEFAULT_ROOT):
    """Event times in seconds from the first C3D frame, one row per session_pitch."""
    import pandas as pd

    path = root / "full_sig" / "joint_angles.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; see docs/datasets.md")
    ev = pd.read_csv(path, usecols=["session_pitch", *EVENTS])
    return ev.drop_duplicates("session_pitch").set_index("session_pitch")
