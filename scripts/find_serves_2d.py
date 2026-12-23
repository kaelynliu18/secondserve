"""Find one player's serves in a long single-camera video (SwingVision screen recordings).

The player is picked by the colour of their top when several people are in frame: each
detected person's trunk (the shoulder-hip box) is sampled and scored for the requested colour
(white: bright and unsaturated; red: hue near red). A serve is a run of frames where that
player's higher wrist is above the head by more than half the head-to-hip length, merged
when less than 1 s apart.

Output: a CSV of serves (start and end of the overhead moment, s from the video start, and
the court side as the player's horizontal position in the image) and a contact sheet with
one frame per serve plus the speed label region 1.2 s later, for reading SwingVision's type
and speed by eye.

Usage: uv run python scripts/find_serves_2d.py VIDEO OUT_CSV SHEET_JPG [--shirt white|red]
"""

from __future__ import annotations

import argparse
import csv

import cv2
import numpy as np

from secondserve.capture.video import iter_frames
from secondserve.perception.keypoints2d import WHOLEBODY, WholeBodyDetector

N = {n: i for i, n in enumerate(WHOLEBODY)}
IDX = [WHOLEBODY[n] for n in WHOLEBODY]


def shirt_score(img: np.ndarray, uv: np.ndarray, shirt: str) -> float:
    """How well the trunk colour matches `shirt`. img BGR uint8; uv (K, 2) in WHOLEBODY order."""
    pts = uv[[N["l_shoulder"], N["r_shoulder"], N["r_hip"], N["l_hip"]]].astype(np.int32)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, pts, 1)
    if mask.sum() < 20:
        return -np.inf
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[mask > 0].astype(float)
    h, s, v = hsv[:, 0], hsv[:, 1] / 255, hsv[:, 2] / 255
    if shirt == "white":
        return float(np.mean(v - s))
    if shirt == "blue":  # navy to grey-blue tops: blue hue, any saturation, not bright white
        blue = (h > 90) & (h < 130)
        return float(np.mean(blue * (0.3 + s) * (1.2 - v)))
    red = (h < 10) | (h > 170)
    return float(np.mean(red * s * v))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("out_csv")
    p.add_argument("sheet")
    p.add_argument("--shirt", choices=("white", "red", "blue"), default="white")
    p.add_argument("--every", type=int, default=2, help="analyse every n-th distinct frame")
    a = p.parse_args()
    det = WholeBodyDetector()
    prev, n_distinct = None, 0
    hits, frames = [], {}
    for t, f in iter_frames(a.video):
        g = cv2.cvtColor(cv2.resize(f, (294, 185)), cv2.COLOR_BGR2GRAY).astype(float)
        if prev is not None and np.abs(g - prev).mean() < 0.3:
            continue
        prev = g
        n_distinct += 1
        if n_distinct % a.every:
            continue
        frames[round(t, 2)] = cv2.resize(f, (735, 461))
        kp, sc = det._model(f)
        if len(kp) == 0:
            continue
        cands = [k for k in range(len(kp)) if np.ptp(kp[k][:23, 1]) > 0.08 * f.shape[0]]
        if not cands:
            continue
        j = max(cands, key=lambda k: shirt_score(f, kp[k][IDX], a.shirt))
        uv = kp[j][IDX]
        head = uv[N["nose"], 1]
        trunk = (uv[N["l_hip"], 1] + uv[N["r_hip"], 1]) / 2 - head
        top = min(uv[N["l_wrist"], 1], uv[N["r_wrist"], 1])
        if trunk > 20 and head - top > 0.5 * trunk:
            hits.append((t, float(np.mean(uv[:23, 0])) / f.shape[1]))
    serves: list[list] = []
    for h in hits:
        if serves and h[0] - serves[-1][-1][0] < 1.0:
            serves[-1].append(h)
        else:
            serves.append([h])
    serves = [s for s in serves if len(s) >= 2]  # one stray frame is not a serve
    print(f"{len(serves)} serves found in {a.video}")
    times = sorted(frames)
    tiles = []
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["serve", "overhead_start_s", "overhead_end_s", "x_in_image",
                    "swingvision_type", "swingvision_speed_mph"])  # fmt: skip
        for i, s in enumerate(serves, 1):
            t0, t1 = s[0][0], s[-1][0]
            x = float(np.median([h[1] for h in s]))
            w.writerow([i, f"{t0:.2f}", f"{t1:.2f}", f"{x:.2f}", "", ""])
            near = lambda tt: frames[min(times, key=lambda z: abs(z - tt))]  # noqa: E731
            pose = near((t0 + t1) / 2).copy()
            cv2.putText(pose, f"{i}: {t0:.1f}s", (10, 34), 0, 1.0, (0, 255, 255), 2)
            lab = near(t1 + 1.2)
            H, W = lab.shape[:2]
            lab = cv2.resize(lab[int(0.10 * H):int(0.30 * H), int(0.84 * W):int(0.99 * W)],
                             (230, 461))  # fmt: skip
            tiles.append(np.hstack([pose, lab]))
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[k : k + 2]) for k in range(0, len(tiles), 2)]
        cv2.imwrite(a.sheet, np.vstack(rows))


if __name__ == "__main__":
    main()
