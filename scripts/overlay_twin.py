"""Draw the twin on the player's own video: the honest check of a one-phone twin.

For each real frame of the serve, the twin's pose at that moment (from an optimise_clip.py
run on a real: clip) is projected through the camera placed from the court corners and drawn
over the frame: twin in blue, the 3D serve it was built from in grey, and the joint finder's
2D points in orange. Writes a slowed-down GIF and prints the twin's pixel distance from the
detected joints (median per frame).

Usage: uv run python scripts/overlay_twin.py REAL_NPZ RUN_DIR VIDEO --mass 56.7 [--out x.gif]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from m4_synthetic_fit import detector_keypoints  # noqa: E402

from secondserve.capture.video import iter_frames  # noqa: E402
from secondserve.kinematics.cameras import Camera  # noqa: E402
from secondserve.kinematics.multiview import keypoint_positions  # noqa: E402
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.perception.keypoints2d import WHOLEBODY  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402

PAIRS = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("l_shoulder", "l_hip"),
         ("r_shoulder", "r_hip"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
         ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("l_hip", "l_knee"),
         ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"),
         ("l_ankle", "l_heel"), ("r_ankle", "r_heel")]  # fmt: skip


def interp_q(m, t_src, q_src, t):
    """qpos at times t from samples (t_src, q_src), via MuJoCo's tangent-space difference."""
    out = np.zeros((len(t), m.nq))
    for k, tk in enumerate(t):
        i = int(np.clip(np.searchsorted(t_src, tk) - 1, 0, len(t_src) - 2))
        a = float(np.clip((tk - t_src[i]) / (t_src[i + 1] - t_src[i]), 0, 1))
        dq = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, dq, 1.0, q_src[i], q_src[i + 1])
        q = q_src[i].copy()
        mujoco.mj_integratePos(m, q, dq, a)
        out[k] = q
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("real_npz")
    p.add_argument("run_dir")
    p.add_argument("video")
    p.add_argument("--mass", type=float, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--slow", type=float, default=3.0)
    a = p.parse_args()
    spec = f"real:{a.real_npz}" + (f":m{a.mass}" if a.mass else "")
    clip = load_clip(spec)
    m = clip.sim
    r = np.load(a.real_npz)
    t_vid, uv_det = r["t"], r["uv"]
    run = np.load(Path(a.run_dir) / "result.npz")
    t0 = t_vid[0]  # reference time 0 is the first video frame of the serve
    court = json.loads(Path(a.video).with_suffix(".court.json").read_text())
    c = court["camera"]
    w, h = court["picture_size"]
    cam = Camera(np.array(c["R_world_to_camera"]), np.array(c["t"]), c["f_px"], c["cx"], c["cy"],
                 w, h)  # fmt: skip
    top, bottom = court["picture_rows"]
    kps = [k for k in detector_keypoints(clip) if k.name in WHOLEBODY]
    kix = {k.name: i for i, k in enumerate(kps)}
    names = list(WHOLEBODY)
    inside = (t_vid - t0 >= run["t"][0]) & (t_vid - t0 <= run["t"][-1])
    tv = t_vid[inside]
    q_twin = interp_q(m, run["t"], run["qpos"], tv - t0)
    t_ref = np.arange(len(clip.ref.qpos)) / clip.ref.rate_hz
    q_ref = interp_q(m, t_ref, clip.ref.qpos, tv - t0)
    uv_twin, _ = cam.project(keypoint_positions(m, q_twin, kps))
    uv_ref, _ = cam.project(keypoint_positions(m, q_ref, kps))
    det = uv_det[inside][:, [names.index(k.name) for k in kps]]
    err = np.median(np.linalg.norm(uv_twin - det, axis=-1), axis=1)
    print(f"twin vs detected joints: median {np.median(err):.1f} px per frame "
          f"(90th percentile frame {np.percentile(err, 90):.1f} px)")  # fmt: skip
    frames, k = [], 0
    cx, cy = det[:, :, 0].mean(), det[:, :, 1].mean()
    s = int(0.9 * np.ptp(det[:, :, 1]))
    for tt, f in iter_frames(a.video, tv[0] - 0.005, tv[-1] + 0.02):
        if k >= len(tv):
            break
        if abs(tt - tv[k]) > 1e-3:
            continue
        img = f[top:bottom].copy()
        for P, colr, wd in ((det[k], (40, 160, 255), 4), (uv_ref[k], (170, 170, 170), 5),
                            (uv_twin[k], (255, 110, 40), 6)):  # fmt: skip
            for a_, b_ in PAIRS:
                if a_ in kix and b_ in kix:
                    u, v = P[kix[a_]], P[kix[b_]]
                    cv2.line(img, (int(u[0]), int(u[1])), (int(v[0]), int(v[1])), colr, wd)
        crop = img[max(0, int(cy) - s) : int(cy) + s, max(0, int(cx) - s) : int(cx) + s]
        crop = cv2.resize(crop, (420, 420))
        frames.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        k += 1
    out = Path(a.out) if a.out else MEDIA_DIR / "archive" / "twin_overlay.gif"
    fps = 1.0 / float(np.median(np.diff(tv)))
    frames[0].save(out, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(1000 * a.slow / fps))  # fmt: skip
    print(f"{len(frames)} frames -> {out} (blue twin, grey 3D serve, orange detected joints)")


if __name__ == "__main__":
    main()
