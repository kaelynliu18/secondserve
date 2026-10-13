"""Shaded 3D clip of a twin run, with the recording as a translucent ghost.

Usage:
    uv run python scripts/render_twin.py --clip bath:39 --run runs/optim/bath_39_scored
    uv run python scripts/render_twin.py --clip bath:39            # the recording alone

Writes media/m3_twin_<clip>[_<tag>].gif. Slow motion: --slow times slower than real time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from train_tracker import load_clip  # noqa: E402

from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.render import render_frames, save_gif  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    p.add_argument("--run", type=Path, default=None, help="optimise_clip output folder")
    p.add_argument("--slow", type=float, default=3.0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--size", type=int, default=420)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    clip = load_clip(a.clip)
    racket = clip.racket_head if a.clip.startswith("bath") else None  # pitch: hand, not racket
    if a.run:
        res = np.load(a.run / "result.npz")
        t, q = res["t"], res["qpos"]
        ghost = np.array([clip.ref.at(clip.sim, tk)[0] for tk in t])
    else:
        rate = clip.ref.rate_hz
        q, ghost = clip.ref.qpos, None
        t = np.arange(len(q)) / rate
    # One frame per 1 / (fps x slow) s of motion, so playback is `slow` times real time.
    keep = np.searchsorted(t, np.arange(t[0], t[-1], 1.0 / (a.fps * a.slow)))
    keep = np.unique(np.clip(keep, 0, len(t) - 1))
    frames = render_frames(clip.sim, q[keep], racket=racket,
                           ghost=None if ghost is None else ghost[keep],
                           size=(a.size, a.size))  # fmt: skip
    name = f"m3_twin_{a.clip.split(':')[0]}{('_' + a.tag) if a.tag else ''}.gif"
    print(save_gif(frames, MEDIA_DIR / name, a.fps))


if __name__ == "__main__":
    main()
