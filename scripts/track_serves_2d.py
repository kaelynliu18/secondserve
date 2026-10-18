"""Track one server's 2D joints densely around each serve in a single-camera video.

Input: a video and a serves table (CSV with overhead_start_s, overhead_end_s per serve, as
written for the SwingVision clips). For each serve, every frame from 1.5 s before the
overhead moment to 1.0 s after it goes through the whole-body detector; the server is the
tallest person in frame. Screen recordings repeat frames (a 30 fps video recorded at 60 fps),
so a frame identical to the previous one is dropped and each kept frame is a real video
frame.

Output (npz): per serve, t (N,) s from the start of the video, uv (N, K, 2) pixels and
score (N, K), keypoints in WHOLEBODY order.

Usage: uv run python scripts/track_serves_2d.py VIDEO SERVES_CSV OUT_NPZ
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages"))

from secondserve.capture.video import iter_frames  # noqa: E402
from secondserve.perception.keypoints2d import WHOLEBODY, WholeBodyDetector  # noqa: E402

BEFORE_S, AFTER_S = 1.5, 1.0
SAME_FRAME = 0.3  # mean grey-level change below this: a repeated frame


def main() -> None:
    video, table, out = sys.argv[1:4]
    serves = list(csv.DictReader(open(table)))
    det = WholeBodyDetector()
    idx = [WHOLEBODY[n] for n in WHOLEBODY]
    result = {}
    for s in serves:
        t0 = float(s["overhead_start_s"]) - BEFORE_S
        t1 = float(s["overhead_end_s"]) + AFTER_S
        ts, uvs, scs, prev = [], [], [], None
        for t, f in iter_frames(video, max(0.0, t0), t1):
            g = cv2.cvtColor(cv2.resize(f, (490, 308)), cv2.COLOR_BGR2GRAY).astype(float)
            if prev is not None and np.abs(g - prev).mean() < SAME_FRAME:
                continue
            prev = g
            kp, sc = det._model(f)
            if len(kp) == 0:
                continue
            j = int(np.argmax([np.ptp(k[:23, 1]) for k in kp]))
            ts.append(t)
            uvs.append(kp[j][idx])
            scs.append(sc[j][idx])
        k = s["serve"]
        result[f"t_{k}"], result[f"uv_{k}"] = np.array(ts), np.array(uvs)
        result[f"score_{k}"] = np.array(scs)
        print(f"serve {k}: {len(ts)} distinct frames over {t1 - t0:.1f} s", flush=True)
    np.savez(out, names=np.array(list(WHOLEBODY)), **result)


if __name__ == "__main__":
    main()
