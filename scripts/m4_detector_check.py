"""M4: how accurate are RTMW's 2D keypoints? Detector run on rendered images with known truth.

The Bath serve's recorded motion drives the SMPL-X body (`secondserve.mesh`), rendered from
the two virtual phones of `m4_synthetic_fit.py` (front and side, 6 m, 1920 x 1080, plain
grey body on a light background). RTMW finds the keypoints; they are compared with the
SMPL-X joints projected through the same cameras (shoulders, elbows, wrists, hips, knees,
ankles). A rendered, untextured body is not real video, so the result is an indication of
detector error, not a measurement on footage. Writes media/m4_detector_check.png (overlay).

Usage:
    uv run python scripts/m4_detector_check.py --frames 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.kinematics.cameras import Camera, look_at  # noqa: E402
from secondserve.mesh import J, Smplx, calibrate, retarget  # noqa: E402
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.perception.keypoints2d import WholeBodyDetector  # noqa: E402
from secondserve.render import _set_mesh_vertices, _vertex_normals, mesh_scene_model  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402

# Our keypoint name -> SMPL-X joint used as truth.
TRUTH = {f"{s}_{n}": J[f"{s}_{j}"] for s in "lr" for n, j in (
    ("shoulder", "shoulder"), ("elbow", "elbow"), ("wrist", "wrist"), ("hip", "hip"),
    ("knee", "knee"), ("ankle", "ankle"))}  # fmt: skip


def render_from(cam: Camera, faces: np.ndarray, verts: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 RGB image of the mesh as `cam` sees it (pinhole, same intrinsics)."""
    m, parts = mesh_scene_model(faces, verts, ghost=False)
    m.vis.global_.offwidth, m.vis.global_.offheight = cam.width, cam.height
    m.vis.global_.fovy = float(np.degrees(2 * np.arctan(cam.height / 2 / cam.f)))
    d = mujoco.MjData(m)
    n = _vertex_normals(verts, faces)
    for name, idx, _ in parts:
        _set_mesh_vertices(m, name, verts[idx], n[idx])
    mujoco.mj_forward(m, d)
    fwd = cam.R[2]  # camera looks along +z_cam
    target = cam.centre + 6.0 * fwd
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = target
    c.distance = 6.0
    c.azimuth = float(np.degrees(np.arctan2(fwd[1], fwd[0])))
    c.elevation = float(np.degrees(np.arcsin(fwd[2])))
    r = mujoco.Renderer(m, cam.height, cam.width)
    r.update_scene(d, c)
    img = r.render().copy()
    r.close()
    bg = np.all(img < 4, axis=-1)
    img[bg] = (236, 239, 243)
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="bath:39")
    p.add_argument("--frames", type=int, default=12)
    a = p.parse_args()
    clip = load_clip(a.clip)
    m = clip.sim
    q = clip.ref.qpos[np.linspace(0, len(clip.ref.qpos) - 1, a.frames).astype(int)]
    model = Smplx.load()
    fit = calibrate(model, m, clip.ref.qpos)
    verts, joints, _ = retarget(model, fit, m, q)
    c = q[:, :3].mean(axis=0)
    target = np.array([c[0], c[1], 1.0])
    cams = {"front": look_at(target + [0, 6.0, 0.2], target),
            "side": look_at(target + [6.0, 0, 0.2], target)}  # fmt: skip
    det = WholeBodyDetector()
    names = list(TRUTH)
    err = {n: [] for n in names}
    shown = None
    for k in range(len(q)):
        for cname, cam in cams.items():
            img = render_from(cam, model.faces, verts[k])
            d = det(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), names)
            truth, _ = cam.project(joints[k, [TRUTH[n] for n in names]])
            for i, n in enumerate(names):
                err[n].append(d.uv[i] - truth[i])
            if k == int(0.85 * len(q)) and cname == "front":
                shown = (img, d.uv, truth)
    print(f"{a.clip}: {len(q)} frames x 2 phones; pixel error, detector vs projected SMPL-X joint")
    print(f"{'keypoint':12s} {'median |e|':>10s} {'90th pct':>9s} {'mean offset (x, y)':>20s}")
    allabs = []
    for n in names:
        e = np.array(err[n])
        ok = ~np.isnan(e).any(axis=1)
        mag = np.linalg.norm(e[ok], axis=1)
        allabs.append(mag)
        print(f"{n:12s} {np.median(mag):9.1f}  {np.percentile(mag, 90):8.1f}  "
              f"({e[ok, 0].mean():+6.1f}, {e[ok, 1].mean():+6.1f})")  # fmt: skip
    allabs = np.concatenate(allabs)
    med, p90 = np.median(allabs), np.percentile(allabs, 90)
    print(f"all: median {med:.1f} px, 90th percentile {p90:.1f} px")
    if shown is not None:
        img, uv, truth = shown
        out = img.copy()
        for (u, v), (tu, tv) in zip(uv, truth, strict=True):
            cv2.circle(out, (int(tu), int(tv)), 6, (60, 60, 60), 2)
            if np.isfinite(u):
                cv2.circle(out, (int(u), int(v)), 5, (47, 90, 168), -1)
        ys, xs = np.where(np.any(img != (236, 239, 243), axis=-1))
        crop = out[max(ys.min() - 60, 0) : ys.max() + 60, max(xs.min() - 160, 0) : xs.max() + 160]
        path = MEDIA_DIR / "m4_detector_check.png"
        cv2.imwrite(str(path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        print(path)


if __name__ == "__main__":
    main()
