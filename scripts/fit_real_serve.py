"""One real serve from one phone to 3D motion (decision 021): the single-camera fit on video.

Inputs: a video (a SwingVision screen recording), its court file from mark_court.py (camera
from the court corners), the serves table from find_serves_2d.py, the serve number, the
player's height and shirt colour. Steps:

1. Track the player's 2D joints on every distinct frame around the serve (picked by shirt
   colour), in the picture's pixels (black bars removed).
2. Body: a Bath body scaled to the player's height (a first personal body).
3. Start: the mean of the Bath training serves aligned at contact (contact = the hitting
   wrist's highest point in the image), placed where the player's feet stand on the court
   (feet pixels to the ground through the court homography).
4. Fit: per-frame fit pulled toward that start, then the whole-serve fit with floor contact
   and the weak serve prior (as tested in m4_synthetic_fit.py, decision 021).

Outputs (in data/sessions/...): <video>.serve<N>.npz with t, qpos and the 2D input; a check
image strip of the fitted skeleton drawn on the video frames (media/archive). No ground truth
exists for real video: the check is reprojection error and the overlay.

Usage: uv run python scripts/fit_real_serve.py VIDEO SERVES_CSV SERVE --height 1.626
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from find_serves_2d import shirt_score  # noqa: E402
from m4_synthetic_fit import (  # noqa: E402
    anchor_prior,
    detector_keypoints,
    planted_feet,
    serve_prior,
)

from secondserve.capture.video import iter_frames  # noqa: E402
from secondserve.kinematics.cameras import Camera  # noqa: E402
from secondserve.kinematics.multiview import (  # noqa: E402
    Keypoint,
    fit_batch,
    fit_multiview,
    keypoint_positions,
    project_all,
)
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.perception.keypoints2d import WHOLEBODY, WholeBodyDetector  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402

BEFORE_S, AFTER_S = 1.5, 0.8
MIN_SCORE = 1.0  # rtmlib keypoint confidence below this counts as not seen


def at_baseline(uv: np.ndarray, Hg: np.ndarray) -> bool:
    """Whether a person's ankles (uv (K>=17, 2) picture pixels, COCO order) stand where a server
    stands: within 7 m of the centre line and from 4 m behind to 2 m inside the near baseline,
    through the ground-to-picture homography Hg (3, 3)."""
    ankle = uv[[15, 16]].mean(0)
    g = np.linalg.solve(Hg, np.array([ankle[0], ankle[1], 1.0]))
    x, y = g[:2] / g[2]
    return abs(x) < 7.0 and -4.0 < y < 2.0


def track(video, t0, t1, top, bottom, shirt, Hg=None):
    """(t (N,), uv (N, K, 2) picture pixels, score (N, K), racket (N, 2) box centre in
    picture pixels or NaN) for the player on distinct frames; the racket is the detected box
    nearest the right wrist, within one body height. With Hg (ground-to-picture homography),
    only people standing at the near baseline count, so a spectator in the same colour can't
    be picked."""
    from secondserve.perception.racket import RacketDetector

    det = WholeBodyDetector()
    rdet = RacketDetector()
    rk = []
    idx = [WHOLEBODY[n] for n in WHOLEBODY]
    ts, uvs, scs, prev = [], [], [], None
    for t, f in iter_frames(video, t0, t1):
        f = f[top:bottom]
        g = cv2.cvtColor(cv2.resize(f, (490, 276)), cv2.COLOR_BGR2GRAY).astype(float)
        if prev is not None and np.abs(g - prev).mean() < 0.3:
            continue
        prev = g
        kp, sc = det._model(f)
        if len(kp) == 0:
            continue
        big = [k for k in range(len(kp)) if np.ptp(kp[k][:23, 1]) > 0.08 * f.shape[0]]
        if Hg is not None:
            big = [k for k in big if at_baseline(kp[k], Hg)]
        if not big:
            continue
        j = max(big, key=lambda k: shirt_score(f, kp[k][idx], shirt))
        ts.append(t)
        uvs.append(kp[j][idx])
        scs.append(sc[j][idx])
        wrist = kp[j][WHOLEBODY["r_wrist"]]
        tall = np.ptp(kp[j][:23, 1])
        near = [b for b in rdet(f) if np.linalg.norm(b.centre - wrist) < tall]
        rk.append(near[0].centre if near else np.full(2, np.nan))
    return np.array(ts), np.array(uvs), np.array(scs), np.array(rk)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("serves_csv")
    p.add_argument("serve", type=int)
    p.add_argument("--height", type=float, required=True, help="player's height, m")
    p.add_argument("--shirt", default="white", choices=("white", "red", "blue"))
    p.add_argument("--court", default=None, help="court json (default: next to the video)")
    p.add_argument(
        "--at-baseline",
        action="store_true",
        help="only track people standing at the near baseline (for spectators in the shirt colour)",
    )
    p.add_argument("--prior-serves", default="1,3,4,5,6,29,50,51,52,53")
    p.add_argument(
        "--prior-weight",
        type=float,
        default=5.0,
        help="serve prior, px per rad (5 matched 13 real serves 40%% closer than 20)",
    )
    p.add_argument("--tag", default="", help="suffix for the output file")
    p.add_argument("--no-racket", action="store_true", help="ignore the racket detector")
    p.add_argument(
        "--smooth-scale",
        type=float,
        default=16.0,
        help="multiply the whole-serve smoothness: real detections are noisier than "
        "synthetic (16: wobble 1.47 to 0.44 deg, video 8.3 to 10.7 px, twin v5)",
    )
    p.add_argument(
        "--twin-run",
        default=None,
        help="optimise_clip run dir of a twin built on this serve: its physically "
        "possible motion becomes the start and the guide (root included)",
    )
    p.add_argument("--twin-weight", type=float, default=10.0, help="twin guide, px per rad")
    p.add_argument(
        "--physics",
        type=float,
        default=1.0,
        help="ground-force feasibility, px per m/s^2 (0: off; 1: twin v6)",
    )
    p.add_argument("--twin-root", type=float, default=200.0, help="twin guide, px per m")
    a = p.parse_args()
    video = Path(a.video)
    court = json.loads(Path(a.court or video.with_suffix(".court.json")).read_text())
    top, bottom = court["picture_rows"]
    w, h = court["picture_size"]
    c = court["camera"]
    cam = Camera(np.array(c["R_world_to_camera"]), np.array(c["t"]), c["f_px"], c["cx"], c["cy"],
                 w, h)  # fmt: skip
    Hg = np.array(court["homography_ground_to_picture"])
    row = next(r for r in csv.DictReader(open(a.serves_csv)) if int(r["serve"]) == a.serve)
    t0 = float(row["overhead_start_s"]) - BEFORE_S
    t1 = float(row["overhead_end_s"]) + AFTER_S
    t, uv_all, sc_all, rk_all = track(
        str(video), max(0.0, t0), t1, top, bottom, a.shirt, Hg if a.at_baseline else None
    )
    # SwingVision playback cuts between rallies: keep the stretch between the cuts around
    # the serve (a sudden jump in where the player is or how big)
    cx, hh = uv_all[:, :23, 0].mean(1), np.ptp(uv_all[:, :23, 1], axis=1)
    cut = np.where((np.abs(np.diff(cx)) > 0.3 * hh[1:]) | (np.abs(np.diff(hh)) > 0.25 * hh[1:]))[0]
    mid = int(np.searchsorted(t, float(row["overhead_start_s"])))
    lo = max([k + 1 for k in cut if k < mid], default=0)
    hi = min([k + 1 for k in cut if k >= mid], default=len(t))
    t, uv_all, sc_all, rk_all = t[lo:hi], uv_all[lo:hi], sc_all[lo:hi], rk_all[lo:hi]
    fps = 1.0 / float(np.median(np.diff(t)))
    print(f"serve {a.serve}: {len(t)} distinct frames, about {fps:.0f} fps")

    spec = f"bath:39:anat:h{a.height}"
    clip = load_clip(spec)
    m = clip.sim
    names = list(WHOLEBODY)
    kps = [k for k in detector_keypoints(clip) if k.name in WHOLEBODY]
    col = [names.index(k.name) for k in kps]
    uv = uv_all[:, col][None]  # (1, T, K, 2)
    vis = (sc_all[:, col] > MIN_SCORE)[None]
    if not a.no_racket:
        # the racket box centre sits about halfway along the racket (grip to head centre)
        rb, rl = clip.racket_head
        kps.append(Keypoint("racket_mid", rb, tuple(0.55 * np.asarray(rl))))
        ok = ~np.isnan(rk_all[:, 0])
        uv = np.concatenate([uv, np.nan_to_num(rk_all)[None, :, None]], axis=2)
        vis = np.concatenate([vis, ok[None, :, None]], axis=2)
        print(f"racket seen in {ok.mean() * 100:.0f}% of frames")
    print(f"{len(kps)} keypoints; seen {vis.mean() * 100:.0f}% of keypoint-frames")

    # contact: the right wrist's highest point in the picture (right-handed server)
    wr = uv_all[:, names.index("r_wrist"), 1]
    tc_user = float(t[int(np.argmin(wr))])
    # the racket's highest point in the picture, within 0.2 s of the wrist's, is closer to ball
    # contact than the wrist's (the wrist peaks as the racket is still whipping up)
    near = (np.abs(t - tc_user) < 0.2) & ~np.isnan(rk_all[:, 1])
    if near.sum() >= 3:
        k = np.where(near)[0][int(np.argmin(rk_all[near, 1]))]
        print(f"contact: wrist peak {tc_user:.3f} s, racket peak {t[k]:.3f} s (used)")
        tc_user = float(t[k])
    tc_bath = clip.contact_frame / clip.ref.rate_hz
    t_bath = t - tc_user + tc_bath
    q_prior = serve_prior(spec, [int(x) for x in a.prior_serves.split(",")], t_bath, m)

    # where the feet stand: heels and toes in the first 0.3 s, through the court homography
    feet = [names.index(n) for n in names if n.endswith(("heel", "toe_in", "toe_out"))]
    early = t < t[0] + 0.3
    px = uv_all[early][:, feet].reshape(-1, 2)
    gp = (np.linalg.inv(Hg) @ np.column_stack([px, np.ones(len(px))]).T).T
    feet_xy = np.median(gp[:, :2] / gp[:, 2:3], axis=0)
    d = mujoco.MjData(m)
    d.qpos[:] = q_prior[0]
    mujoco.mj_kinematics(m, d)
    prior_feet = np.mean([d.body(b).xpos[:2] for b in ("l_foot", "r_foot")], axis=0)
    q_start = q_prior[0].copy()
    q_start[:2] += feet_xy - prior_feet
    print(f"player stands at x {feet_xy[0]:+.2f} m, y {feet_xy[1]:+.2f} m (court frame)")
    q_tgt = anchor_prior(q_prior, q_start)

    root_w = 0.0
    if a.twin_run:
        # physics loop: the twin's motion (sampled at this serve's frames) replaces the lab
        # serve as start and guide; the video still decides wherever it is reliable
        from overlay_twin import interp_q

        run = np.load(Path(a.twin_run) / "result.npz")
        rel = np.clip(t - t[0], run["t"][0], run["t"][-1])
        q_twin = interp_q(m, run["t"], run["qpos"], rel)
        q_tgt, q_prior = q_twin, q_twin
        root_w = a.twin_root
        a.prior_weight = a.twin_weight
        print(f"guided by the twin in {a.twin_run}")
    cams = [cam]
    res = fit_multiview(m, cams, kps, uv, vis, q_tgt[0], prior_px_per_rad=2.0,
                        limit_px_per_rad=200.0, robust_px=5.0, q_target=q_tgt)  # fmt: skip
    floor = planted_feet(m, kps, uv, vis, fps=fps)
    # smoothness acts on per-frame acceleration, which grows with the frame interval squared:
    # the same motion at 30 fps has 64x the per-frame acceleration of 240 fps
    smooth = 150.0 * (fps / 240) ** 2 * a.smooth_scale
    physics = None
    if a.physics > 0:
        soles = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                 and m.body(m.geom_bodyid[g]).name.endswith("_foot")]  # fmt: skip
        physics = {"t": t, "px": a.physics, "soles": soles}
    res = fit_batch(m, cams, kps, uv, vis, res.qpos, smooth_px=smooth,
                    robust_px=5.0, limit_px_per_rad=200.0, floor=floor, floor_px_per_m=2000.0,
                    q_prior=q_prior, prior_px_per_rad=a.prior_weight,
                    prior_root_px_per_m=root_w, physics=physics)  # fmt: skip
    rms = float(np.nanmedian(res.reproj_rms))
    print(f"reprojection error: median {rms:.1f} px per frame (picture {w} px wide)")

    out = video.with_suffix(f".serve{a.serve}{a.tag}.npz")
    np.savez(out, t=t, qpos=res.qpos, uv=uv_all, score=sc_all, spec=spec, fps=fps,
             tc_user=tc_user, racket=rk_all)  # fmt: skip
    print("saved", out)

    # check strip: fitted skeleton (blue) and detections (orange) on six frames
    X = keypoint_positions(m, res.qpos, kps)
    pr, _ = project_all(cams, X)
    pairs = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("l_shoulder", "l_hip"),
             ("r_shoulder", "r_hip"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
             ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("l_hip", "l_knee"),
             ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]  # fmt: skip
    kix = {k.name: i for i, k in enumerate(kps)}
    pick = np.linspace(0, len(t) - 1, 6).astype(int)
    frames = {}
    for tt, f in iter_frames(str(video), t[0] - 0.01, t[-1] + 0.05):
        for k in pick:
            if k not in frames and abs(tt - t[k]) < 1e-3:
                frames[k] = f[top:bottom].copy()
    tiles = []
    for k in pick:
        img = frames.get(k)
        if img is None:
            continue
        for a_, b_ in pairs:
            for P, colr in ((uv_all[k][[names.index(a_), names.index(b_)]], (40, 160, 255)),
                            (pr[0, k][[kix[a_], kix[b_]]], (255, 120, 40))):  # fmt: skip
                cv2.line(img, tuple(map(int, P[0])), tuple(map(int, P[1])), colr, 5)
        cx_, cy_ = uv_all[k][:23].mean(0).astype(int)
        s_ = int(1.1 * np.ptp(uv_all[k][:23, 1]))
        crop = img[max(0, cy_ - s_) : cy_ + s_, max(0, cx_ - s_) : cx_ + s_]
        crop = cv2.resize(crop, (360, 360))
        cv2.putText(crop, f"{t[k] - tc_user:+.2f}s", (8, 28), 0, 0.8, (0, 255, 255), 2)
        tiles.append(crop)
    strip = MEDIA_DIR / "archive" / f"real_serve{a.serve}{a.tag}_fit.jpg"
    cv2.imwrite(str(strip), np.hstack(tiles))
    print("check:", strip, "(orange: detected joints, blue: fitted 3D body projected)")


if __name__ == "__main__":
    main()
