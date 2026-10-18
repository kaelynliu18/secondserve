"""Find serve-like moments in a long video: frames where a wrist is well above the head.

Runs the whole-body detector on every `--every`-th frame and prints the times where either
wrist is higher in the image than the top of the head by more than half a head-to-hip
length, merged into events. Input: a video file. Output: event times (s from the first
frame) and a contact sheet of one frame per event for a visual check.

Usage: uv run python scripts/find_overheads.py VIDEO [--every 6] [--sheet out.jpg]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from secondserve.capture.video import iter_frames  # noqa: E402
from secondserve.perception.keypoints2d import WholeBodyDetector  # noqa: E402

NAMES = ["nose", "l_wrist", "r_wrist", "l_hip", "r_hip"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--every", type=int, default=6, help="look at every n-th frame")
    p.add_argument("--sheet", default=None, help="contact sheet path (jpg)")
    a = p.parse_args()
    det = WholeBodyDetector()
    hits = []
    for k, (t, f) in enumerate(iter_frames(a.video)):
        if k % a.every:
            continue
        d = det(f, NAMES)
        nose, lw, rw, lh, rh = d.uv
        if not np.isfinite(d.uv).all() or d.score.min() < 0.3:
            continue
        trunk = (lh[1] + rh[1]) / 2 - nose[1]  # pixels, image y grows downward
        top = min(lw[1], rw[1])
        if trunk > 20 and nose[1] - top > 0.5 * trunk:
            hits.append((t, f, d.uv[:, 0].mean(), d.uv[:, 1].mean(), trunk))
    events: list[list] = []
    for h in hits:
        if events and h[0] - events[-1][-1][0] < 1.0:
            events[-1].append(h)
        else:
            events.append([h])
    print(f"{len(events)} overhead events in {a.video}")
    tiles = []
    for ev in events:
        t, f, u, v, trunk = ev[len(ev) // 2]
        print(
            f"  {ev[0][0]:7.2f}-{ev[-1][0]:7.2f} s  "
            f"player height in image about {2.6 * trunk:.0f} px"
        )
        s = int(3 * trunk)
        y0, x0 = max(0, int(v) - s), max(0, int(u) - s)
        crop = cv2.resize(f[y0 : int(v) + s, x0 : int(u) + s], (240, 240))
        cv2.putText(crop, f"{t:.1f}s", (6, 22), 0, 0.7, (0, 255, 255), 2)
        tiles.append(crop)
    if a.sheet and tiles:
        while len(tiles) % 6:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)]
        cv2.imwrite(a.sheet, np.vstack(rows))


if __name__ == "__main__":
    main()
