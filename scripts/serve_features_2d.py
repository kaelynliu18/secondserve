"""2D technique measures per serve from one camera, and how they rank against serve speed.

Input: the npz from track_serves_2d.py and the serves CSV (with a relative speed per serve).
Everything is measured in the image (pixels, y down) and scaled by the player's size in
that serve (median shoulder-centre to ankle-centre distance while standing, "body lengths",
BL), so distance from the camera cancels. Angles are 2D projections: comparable between
serves filmed from the same camera position, not true 3D joint angles.

Events: the toss arm peaks first and the hitting arm later, so the hitting side is the wrist
whose highest point comes later. Trophy = the toss wrist's highest point; contact = the
hitting wrist's highest point (an approximation: at about 30 fps the true contact falls
between frames).

Output: a table of measures per serve, Spearman rank correlation of each with speed, and a
figure. With few serves this is exploratory: at n = 8 a correlation needs |rho| above about
0.74 to reach p < 0.05.

Usage: uv run python scripts/serve_features_2d.py KEYPOINTS_NPZ SERVES_CSV [--fig PATH]
"""

from __future__ import annotations

import argparse
import csv

import numpy as np
from scipy.signal import savgol_filter
from scipy.stats import spearmanr


def angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle of the image line a -> b from horizontal, degrees, in (-90, 90]. a, b: (..., 2)."""
    d = b - a
    ang = np.degrees(np.arctan2(-d[..., 1], d[..., 0]))  # y down: flip so up is positive
    return (ang + 90) % 180 - 90


def joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """2D angle at b between b -> a and b -> c, degrees (180 = straight). (..., 2) each."""
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def measures(t: np.ndarray, uv: np.ndarray, names: list[str]) -> dict[str, float]:
    """One serve's measures. t: (N,) s; uv: (N, K, 2) pixels, image y down."""
    # SwingVision playback jumps between rallies: a sudden change in where the player is or
    # how big they are is a cut. Keep only the stretch between the cuts around the serve.
    cx, h = uv[:, :23, 0].mean(1), np.ptp(uv[:, :23, 1], axis=1)
    cut = np.where((np.abs(np.diff(cx)) > 0.3 * h[1:]) | (np.abs(np.diff(h)) > 0.25 * h[1:]))[0]
    lo = max([c + 1 for c in cut if c < 0.4 * len(t)], default=0)
    hi = min([c + 1 for c in cut if c > 0.6 * len(t)], default=len(t))
    t, uv = t[lo:hi], uv[lo:hi]
    P = {n: uv[:, i] for i, n in enumerate(names)}
    mid = lambda a, b: (P[a] + P[b]) / 2  # noqa: E731
    sh, hip, ank = mid("l_shoulder", "r_shoulder"), mid("l_hip", "r_hip"), mid("l_ankle", "r_ankle")
    # the lower foot (larger image y): after contact one foot kicks up behind, which must not
    # count as jump height
    low_foot = np.maximum(P["l_ankle"][:, 1], P["r_ankle"][:, 1])
    stand = t <= t[0] + 0.5
    L = float(np.median(np.linalg.norm(sh[stand] - ank[stand], axis=1)))
    floor = float(np.median(ank[stand, 1]))
    win = min(7, len(t) - (1 - len(t) % 2))
    sm = lambda x: savgol_filter(x, win, 2, axis=0)  # noqa: E731
    wl, wr = sm(P["l_wrist"][:, 1]), sm(P["r_wrist"][:, 1])
    hit, toss = ("r", "l") if np.argmin(wr) > np.argmin(wl) else ("l", "r")
    wh, wt = (wr, wl) if hit == "r" else (wl, wr)
    k_c, k_t = int(np.argmin(wh)), int(np.argmin(wt))
    v = np.gradient(sm(P[f"{hit}_wrist"]), t, axis=0)
    hip_up = -np.gradient(sm(hip[:, 1]), t)
    seg = slice(min(k_t, k_c), k_c + 1)
    knees = np.minimum(joint_angle_deg(P["l_hip"], P["l_knee"], P["l_ankle"]),
                       joint_angle_deg(P["r_hip"], P["r_knee"], P["r_ankle"]))  # fmt: skip
    pre = slice(0, k_c + 1)
    drive = (t >= t[k_c] - 0.6) & (t <= t[k_c])  # the leg drive happens in the last 0.6 s
    sep = angle_deg(P["l_shoulder"], P["r_shoulder"]) - angle_deg(P["l_hip"], P["r_hip"])
    return {
        "reach_at_contact_bl": (floor - wh[k_c]) / L,
        "jump_bl": (floor - float(np.min(sm(low_foot)[seg]))) / L,
        "deepest_knee_deg": float(np.percentile(knees[pre], 5)),  # robust to one bad frame
        "shoulder_tilt_trophy_deg": float(abs(angle_deg(P["l_shoulder"], P["r_shoulder"])[k_t])),
        "separation_trophy_deg": float(abs((sep[k_t] + 90) % 180 - 90)),
        "trophy_to_contact_s": float(t[k_c] - t[k_t]),
        "peak_wrist_speed_bl_s": float(np.max(np.linalg.norm(v[seg], axis=1))) / L,
        "leg_drive_before_contact_s": float(t[k_c] - t[drive][int(np.argmax(hip_up[drive]))]),
        "hitting_side": hit,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("npz")
    p.add_argument("csv")
    p.add_argument("--fig", default=None)
    a = p.parse_args()
    d = np.load(a.npz)
    names = [str(n) for n in d["names"]]
    rows = list(csv.DictReader(open(a.csv)))
    out = []
    for r in rows:
        k = r["serve"]
        m = measures(d[f"t_{k}"], d[f"uv_{k}"], names)
        m["serve"], m["type"] = int(k), r["swingvision_type"]
        m["speed"] = float(r["swingvision_speed_mph"])
        out.append(m)
    keys = [k for k in out[0] if k not in ("serve", "type", "speed", "hitting_side")]
    print("serve type  speed  " + "  ".join(k[:14] for k in keys))
    for m in sorted(out, key=lambda m: -m["speed"]):
        print(f"{m['serve']:5d} {m['type']:5s} {m['speed']:5.0f}  "
              + "  ".join(f"{m[k]:14.2f}" for k in keys) + f"  ({m['hitting_side']})")  # fmt: skip
    speed = np.array([m["speed"] for m in out])
    print(f"\nSpearman rank correlation with speed (n = {len(out)}):")
    rho = {}
    for k in keys:
        r_, pv = spearmanr([m[k] for m in out], speed)
        rho[k] = r_
        print(f"  {k:28s} rho {r_:+.2f}  p {pv:.2f}")
    if a.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
        order = sorted(keys, key=lambda k: rho[k])
        ax.barh(range(len(order)), [rho[k] for k in order], color="#2F5A8A")
        ax.axvline(0.74, color="#A8461F", ls="--", lw=1)
        ax.axvline(-0.74, color="#A8461F", ls="--", lw=1)
        ax.set_yticks(range(len(order)), [k.replace("_", " ") for k in order], fontsize=8)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("Spearman rho with SwingVision speed (dashed: p = 0.05 at n = 8)")
        ax.set_title(f"Which 2D measures rank with serve speed ({len(out)} serves, one camera)",
                     fontsize=9)  # fmt: skip
        fig.tight_layout()
        fig.savefig(a.fig)
        print("figure:", a.fig)


if __name__ == "__main__":
    main()
