"""Render one marker clip per public dataset to media/ for a visual check (M1).

Usage: uv run python scripts/render_public_clips.py [--bath-trial 58] [--driveline-row 0]
"""

from __future__ import annotations

import argparse

import numpy as np

from secondserve.datasets import bath, driveline
from secondserve.paths import MEDIA_DIR
from secondserve.plots import animate_stick


def render_bath(trial_id: int) -> None:
    s = bath.load_trial(trial_id)
    names = list(bath.SEGMENTS)
    centroids = np.stack([s.segment_centroid(n) for n in names], axis=1)
    links = [(names.index(a), names.index(b)) for a, b in bath.LINKS]
    out = animate_stick(
        centroids, links, MEDIA_DIR / f"m1_bath_serve_{trial_id}.gif", s.rate_hz,
        f"Bath serve {trial_id} ({s.outcome}); segment centroids, inferred map",
        highlight=[names.index("racket")], markers=s.markers,
    )  # fmt: skip
    print(f"{out.relative_to(MEDIA_DIR.parent)}  contact estimate frame {s.contact_frame}")


def render_driveline(row_number: int) -> None:
    row = driveline.load_index().iloc[row_number]
    p = driveline.load_pitch(row)
    links = [(driveline.MARKERS.index(a), driveline.MARKERS.index(b)) for a, b in driveline.LINKS]
    fin = driveline.MARKERS.index("RFIN" if p.throws == "R" else "LFIN")
    out = animate_stick(
        p.markers, links, MEDIA_DIR / f"m1_driveline_{p.session_pitch}.gif", p.rate_hz,
        f"Driveline {p.session_pitch}, {p.throws}HP, {p.pitch_speed_mps:.1f} m/s",
        highlight=[fin], step=4,
    )  # fmt: skip
    print(f"{out.relative_to(MEDIA_DIR.parent)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bath-trial", type=int, default=58)
    parser.add_argument("--driveline-row", type=int, default=0)
    args = parser.parse_args()
    render_bath(args.bath_trial)
    render_driveline(args.driveline_row)


if __name__ == "__main__":
    main()
