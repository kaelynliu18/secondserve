"""Capture-design study: how much 3D accuracy do two phones (front + side) lose against three?

Ground truth: joint centres and end points of the fitted body on a public recording (Bath
serve, Driveline pitch). They are projected into virtual 1080p phones 6 m from the player,
given realistic 2D tracking errors, hidden when behind the torso, and triangulated back.

2D error model (assumptions, stated so they can be changed): Gaussian keypoint noise of
`--px` pixels (racket head 1.5x), plus 0.15 px per pixel of image motion within one 1/240 s
frame (motion blur), a 2% chance per keypoint of a 30 px gross error, and per-camera
calibration error of 1 cm and 0.3 degrees. Gaps of up to 0.1 s are interpolated; longer gaps
count as lost. Trajectories are then smoothed at 12 Hz.

Usage:
    uv run python scripts/camera_study.py --clip bath:39
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.kinematics.cameras import Camera, look_at, triangulate  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402

JOINTS = [
    "pelvis", "thorax", "head", "r_upper_arm", "r_forearm", "r_hand", "l_upper_arm",
    "l_forearm", "l_hand", "r_thigh", "r_shank", "r_foot", "l_thigh", "l_shank", "l_foot",
]  # fmt: skip
SEGMENTS = {  # name: (from, to) keypoints
    "trunk": ("pelvis", "head_top"), "R upper arm": ("r_upper_arm", "r_forearm"),
    "R forearm": ("r_forearm", "r_hand"), "R hand to tip": ("r_hand", "tip"),
    "L upper arm": ("l_upper_arm", "l_forearm"), "R thigh": ("r_thigh", "r_shank"),
    "R shank": ("r_shank", "r_foot"), "L thigh": ("l_thigh", "l_shank"),
    "L shank": ("l_shank", "l_foot"),
}  # fmt: skip


def keypoints(clip) -> tuple[list[str], np.ndarray]:
    """Names and (T, K, 3) world positions: body origins (joint centres), head top and the
    tip (racket head on the serve, ball hand end on the pitch)."""
    m, d = clip.sim, mujoco.MjData(clip.sim)
    tip = clip.racket_head or clip.end_points["ball"]
    head = clip.end_points["head"]
    names = JOINTS + ["head_top", "tip"]
    out = []
    for q in clip.ref.qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        row = [d.body(b).xpos.copy() for b in JOINTS]
        for body, local in (head, tip):
            row.append(d.body(body).xpos + d.body(body).xmat.reshape(3, 3) @ local)
        out.append(row)
    return names, np.array(out)


def perturb(cam: Camera, rng: np.random.Generator, pos_m: float, rot_deg: float) -> Camera:
    """The camera the reconstruction believes in: calibration off by pos_m and rot_deg."""
    dR = Rotation.from_rotvec(rng.normal(0, np.radians(rot_deg), 3)).as_matrix()
    R = dR @ cam.R
    c = cam.centre + rng.normal(0, pos_m, 3)
    return Camera(R, -R @ c, cam.f, cam.cx, cam.cy, cam.width, cam.height)


def hidden(cam: Camera, X: np.ndarray, names: list[str]) -> np.ndarray:
    """(T, K) True where a keypoint is behind the torso as this camera sees it."""
    ix = {n: i for i, n in enumerate(names)}
    quad = [ix["l_upper_arm"], ix["r_upper_arm"], ix["r_thigh"], ix["l_thigh"]]
    uv, depth = cam.project(X)
    out = np.zeros(X.shape[:2], bool)
    for t in range(len(X)):
        poly = uv[t, quad]
        torso_depth = depth[t, quad].mean()
        for k in range(X.shape[1]):
            if k in quad or depth[t, k] < torso_depth + 0.05:
                continue
            p, inside = uv[t, k], False
            for i in range(4):  # ray casting
                a, b = poly[i], poly[(i + 1) % 4]
                if (a[1] > p[1]) != (b[1] > p[1]):
                    x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                    inside ^= p[0] < x
            out[t, k] = inside
    return out


def reconstruct(true_cams, X, names, rate, rng, px, gross=0.02):
    T, K, _ = X.shape
    seen_cams = [perturb(c, rng, 0.01, 0.3) for c in true_cams]
    uv_all, valid_all = [], []
    for cam in true_cams:
        uv, _ = cam.project(X)
        speed = np.linalg.norm(np.gradient(uv, axis=0), axis=-1) * rate / 240.0  # px per 1/240 s
        sigma = px * np.where(np.array(names) == "tip", 1.5, 1.0)[None, :] + 0.15 * speed
        noisy = uv + rng.normal(size=uv.shape) * sigma[..., None]
        bad = rng.random((T, K)) < gross
        noisy[bad] += rng.normal(0, 30, (bad.sum(), 2))
        inside = (
            (noisy[..., 0] >= 0)
            & (noisy[..., 0] < cam.width)
            & (noisy[..., 1] >= 0)
            & (noisy[..., 1] < cam.height)
        )
        uv_all.append(noisy)
        valid_all.append(inside & ~hidden(cam, X, names))
    uv_all, valid_all = np.stack(uv_all), np.stack(valid_all)
    Xh = np.stack([triangulate(seen_cams, uv_all[:, t], valid_all[:, t]) for t in range(T)])
    lost = np.zeros((T, K), bool)
    for k in range(K):  # interpolate short gaps; long gaps are lost
        ok = ~np.isnan(Xh[:, k, 0])
        if ok.sum() < 2:
            lost[:, k] = True
            continue
        idx = np.arange(T)
        for j in range(3):
            Xh[:, k, j] = np.interp(idx, idx[ok], Xh[ok, k, j])
        run = 0
        for t in range(T):
            run = run + 1 if not ok[t] else 0
            if run > 0.1 * rate:
                lost[t - run + 1 : t + 1, k] = True
    b, a = butter(2, 12.0 / (rate / 2))
    return filtfilt(b, a, Xh, axis=0), lost, valid_all


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    p.add_argument("--px", type=float, default=4.0, help="2D keypoint noise, pixels at 1080p")
    p.add_argument("--seeds", type=int, default=5)
    a = p.parse_args()
    clip = load_clip(a.clip)
    names, X = keypoints(clip)
    ix = {n: i for i, n in enumerate(names)}
    c = X[:, ix["pelvis"]].mean(0)
    target = np.array([c[0], c[1], 1.0])
    front = look_at(target + [0, 6.0, 0.2], target)  # ahead of the player, toward the net/plate
    side = look_at(target + [6.0, 0, 0.2], target)  # from the side
    rear = look_at(target + [-4.2, -4.2, 0.5], target)
    layouts = {"2 phones: front + side": [front, side],
               "3 phones: + rear-left 45 deg": [front, side, rear]}  # fmt: skip
    rate = clip.ref.rate_hz
    tc = clip.contact_frame
    swing = slice(max(0, tc - int(0.3 * rate)), min(len(X), tc + int(0.05 * rate)))
    print(f"{a.clip}: {len(X)} frames at {rate:.0f} Hz, 2D noise {a.px} px, {a.seeds} seeds")
    for name, cams in layouts.items():
        pos, ang, angs, lost_frac, vis = (
            [],
            {s: [] for s in SEGMENTS},
            {s: [] for s in SEGMENTS},
            [],
            [],
        )
        for seed in range(a.seeds):
            Xh, lost, valid = reconstruct(cams, X, names, rate, np.random.default_rng(seed), a.px)
            err = np.linalg.norm(Xh - X, axis=-1)
            pos.append(np.nanmedian(np.where(lost, np.nan, err)) * 1000)
            lost_frac.append(lost.mean())
            vis.append(valid.mean())
            for s, (u, v) in SEGMENTS.items():
                d0 = X[:, ix[v]] - X[:, ix[u]]
                d1 = Xh[:, ix[v]] - Xh[:, ix[u]]
                cosang = np.sum(d0 * d1, -1) / (
                    np.linalg.norm(d0, axis=-1) * np.linalg.norm(d1, axis=-1)
                )
                e = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
                ok = ~(lost[:, ix[u]] | lost[:, ix[v]])
                ang[s].append(np.mean(e[ok]))
                okw = ok[swing]
                angs[s].append(np.mean(e[swing][okw]) if okw.any() else np.nan)
        print(f"\n{name}: median 3D error {np.mean(pos):.0f} mm, "
              f"keypoints visible {np.mean(vis):.0%}, "
              f"lost (gap > 0.1 s) {np.mean(lost_frac):.1%}")  # fmt: skip
        head = f"  {'segment direction error (deg)':30s} {'whole clip':>10s}"
        print(head + f" {'last 0.3 s to contact':>22s}")
        for s in SEGMENTS:
            print(f"  {s:30s} {np.mean(ang[s]):10.1f} {np.nanmean(angs[s]):22.1f}")


if __name__ == "__main__":
    main()
