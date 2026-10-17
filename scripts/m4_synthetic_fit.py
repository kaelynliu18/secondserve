"""M4 synthetic test: recover a known serve's joint angles from two virtual phones.

Ground truth: the Bath serve's fitted joint angles (the M3 kinematic reference), resampled
to 240 fps. Keypoints a 2D pose detector gives (shoulders, elbows, wrists, hand tips, hips,
knees, ankles, heels, toes, neck, head top) plus the racket butt and head are projected into
two 1080p phones, front and side, 6 m away (the layout of `camera_study.py`), and the body is
fitted back from the 2D points alone (`kinematics.multiview`). Known cameras and body
proportions; frame 0 starts 5 degrees off on every joint and 5 cm off at the pelvis.

M4 acceptance (KICKOFF.md): synthetic joint error under 1 degree. Also reported with 2D
noise (`--px`), for information. Writes media/m4_synthetic_fit.png.

Usage:
    uv run python scripts/m4_synthetic_fit.py            # noise-free
    uv run python scripts/m4_synthetic_fit.py --px 4     # 4 px Gaussian keypoint noise
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from train_tracker import load_clip  # noqa: E402

from secondserve.kinematics.cameras import look_at  # noqa: E402
from secondserve.kinematics.multiview import (  # noqa: E402
    Keypoint,
    fit_multiview,
    joint_angle_error,
    joint_rotation_error,
    keypoint_positions,
    project_all,
)
from secondserve.paths import MEDIA_DIR  # noqa: E402

FPS = 240.0


def detector_keypoints(clip) -> list[Keypoint]:
    """Points a whole-body 2D detector reports, as points fixed in our segments."""
    m = clip.sim
    kps = [Keypoint("neck", "head")]
    for s in "rl":
        joints = (("shoulder", "upper_arm"), ("elbow", "forearm"), ("wrist", "hand"),
                  ("hip", "thigh"), ("knee", "shank"), ("ankle", "foot"))  # fmt: skip
        kps += [Keypoint(f"{s}_{j}", f"{s}_{b}") for j, b in joints]
        body, local = clip.end_points[f"{s}_hand"]
        kps.append(Keypoint(f"{s}_hand_tip", body, tuple(local)))
        for part in ("heel", "toe"):  # midpoint of the inner and outer sole points
            g = [m.geom(f"{s}_foot_{part}_{side}").id for side in ("in", "out")]
            kps.append(Keypoint(f"{s}_{part}", f"{s}_foot", tuple(m.geom_pos[g].mean(axis=0))))
    body, local = clip.end_points["head"]
    kps.append(Keypoint("head_top", body, tuple(local)))
    kps += [Keypoint("racket_butt", "racket"),
            Keypoint("racket_head", clip.racket_head[0], tuple(clip.racket_head[1]))]  # fmt: skip
    return kps


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="bath:39")
    p.add_argument("--px", type=float, default=0.0, help="2D keypoint noise, pixels")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    clip = load_clip(a.clip)
    m = clip.sim
    t = np.arange(0.0, clip.ref.duration, 1.0 / FPS)
    q_true = np.array([clip.ref.at(m, tk)[0] for tk in t])
    kps = detector_keypoints(clip)
    X = keypoint_positions(m, q_true, kps)
    c = q_true[:, :3].mean(axis=0)
    target = np.array([c[0], c[1], 1.0])
    cams = [look_at(target + [0, 6.0, 0.2], target), look_at(target + [6.0, 0, 0.2], target)]
    uv, vis = project_all(cams, X)
    rng = np.random.default_rng(a.seed)
    if a.px > 0:
        uv = uv + rng.normal(0.0, a.px, uv.shape)
    q0 = q_true[0].copy()
    q0[:3] += 0.05
    dq = np.zeros(m.nv)
    dq[6:] = np.radians(5.0) * rng.choice([-1.0, 1.0], m.nv - 6)
    mujoco.mj_integratePos(m, q0, dq, 1.0)
    res = fit_multiview(m, cams, kps, uv, vis, q0)
    # Joint error as the angle between fitted and true joint rotations (child relative to
    # parent): a three-hinge joint can reach one rotation with different angle triples.
    err = np.degrees(joint_rotation_error(m, res.qpos, q_true))  # (T, B)
    bodies = [m.body(b).name for b in range(1, m.nbody) if m.body_parentid[b] != 0]
    by_group = {b: float(np.sqrt(np.mean(err[:, k] ** 2))) for k, b in enumerate(bodies)}
    raw = np.degrees(np.abs(joint_angle_error(m, res.qpos, q_true)))
    mean_abs = float(np.mean(err))
    rms = float(np.sqrt(np.mean(err**2)))
    pel = 100 * float(np.sqrt(np.mean(np.sum((res.qpos[:, :3] - q_true[:, :3]) ** 2, axis=1))))
    print(f"{a.clip}: {len(t)} frames at {FPS:.0f} fps, {len(kps)} keypoints, 2 phones, "
          f"noise {a.px} px; visible {vis.mean() * 100:.1f}% of keypoint-views")  # fmt: skip
    print(f"raw hinge-angle difference (parametrisation-dependent): mean {raw.mean():.2f} deg")
    print(f"joint rotation error: mean {mean_abs:.3f} deg, RMS {rms:.3f} deg, worst frame-dof "
          f"{np.abs(err).max():.2f} deg; pelvis position RMS {pel:.2f} cm; reprojection "
          f"RMS {np.nanmean(res.reproj_rms):.2f} px")  # fmt: skip
    for g, v in sorted(by_group.items(), key=lambda x: -x[1]):
        print(f"  {g:14s} {v:6.3f} deg RMS")
    print(f"M4 synthetic bar (under 1 deg): {'PASS' if rms < 1.0 else 'FAIL'} on RMS")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    gs = sorted(by_group, key=lambda g: -by_group[g])
    ax[0].barh(gs[::-1], [by_group[g] for g in gs[::-1]], color="#2F5A8A")
    ax[0].axvline(1.0, color="#A8461F", ls="--", lw=1)
    ax[0].set_xlabel("joint rotation error, RMS (deg), by child segment")
    ax[0].set_title(f"Per joint, two phones, noise {a.px:g} px")
    ax[1].plot(t, np.sqrt(np.mean(err**2, axis=1)), color="#2F5A8A", lw=1)
    ax[1].axvline(clip.contact_frame / clip.ref.rate_hz, color="#888", ls=":", lw=1)
    ax[1].axhline(1.0, color="#A8461F", ls="--", lw=1)
    ax[1].set_xlabel("time (s); dotted: ball contact")
    ax[1].set_ylabel("RMS over joints (deg)")
    ax[1].set_title("Over the serve")
    fig.tight_layout()
    tag = "" if a.px == 0 else f"_px{a.px:g}"
    out = MEDIA_DIR / f"m4_synthetic_fit{tag}.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
