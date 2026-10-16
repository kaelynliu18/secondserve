"""Shaded 3D clip of a twin run, with the recording as a translucent ghost.

Usage:
    uv run python scripts/render_twin.py --clip bath:39 --run runs/optim/bath_39_scored
    uv run python scripts/render_twin.py --clip bath:39            # the recording alone
    uv run python scripts/render_twin.py --clip bath:39 --capsules # the capsule mannequin
    uv run python scripts/render_twin.py --clip bath:39 --run ... --clothes  # clothed body

The body is the SMPL-X mesh (`secondserve.mesh`), a glowing blue hologram with the recording
as a faint white ghost (--clothes for the clothed look), when `data/models/smplx/` has the model,
otherwise the capsule mannequin. The mesh's shape and trunk alignment are calibrated on the
recording, and the racket is drawn in the mesh's hand (it can sit a few centimetres from
the simulated hand; the physics is unchanged). Writes media/m3_twin_<clip>[_<tag>].gif.
Slow motion: --slow times slower than real time.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from train_tracker import load_clip  # noqa: E402

from secondserve.mesh import (  # noqa: E402
    MATCH,
    SMPLX_DIR,
    Smplx,
    calibrate,
    clothing_labels,
    clothing_offsets,
    retarget,
)
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.render import render_frames, render_mesh_frames, save_gif  # noqa: E402


def mesh_frames(clip, q, ghost, racket, size, clothes=False):
    """Frames with the SMPL-X body (blue hologram, or clothed); the racket follows the mesh's
    right hand."""
    model = Smplx.load()
    fit = calibrate(model, clip.sim, clip.ref.qpos)
    print(f"SMPL-X fit: mean joint error {fit.err_cm:.1f} cm over the calibration poses")
    level = np.allclose(clip.sim.geom("floor").quat, (1, 0, 0, 0))
    fz = float(clip.sim.geom("floor").pos[2]) if level else None  # toes stay on a level floor
    verts, joints, ours = retarget(model, fit, clip.sim, q, fz)
    gverts = None if ghost is None else retarget(model, fit, clip.sim, ghost, fz)[0]
    rackets = None
    if racket:
        d = mujoco.MjData(clip.sim)
        w = [i for i, (sj, _) in enumerate(MATCH) if sj == "r_wrist"][0]
        rackets = []
        for k, qk in enumerate(q):
            d.qpos[:] = qk
            mujoco.mj_kinematics(clip.sim, d)
            R = d.body(racket[0]).xmat.reshape(3, 3)
            butt = d.body(racket[0]).xpos.copy()
            shift = joints[k, 21] - ours[k, w]  # SMPL-X right wrist minus ours
            rackets.append((butt + shift, butt + R @ racket[1] + shift, R))
    fl = clip.sim.geom("floor")
    if not clothes:
        return render_mesh_frames(model.faces, verts, gverts, rackets, size=size,
                                  floor=(fl.pos.copy(), fl.quat.copy()), hologram=True)  # fmt: skip
    labels = clothing_labels(model)
    return render_mesh_frames(model.faces, verts, gverts, rackets, size=size,
                              floor=(fl.pos.copy(), fl.quat.copy()),
                              labels=labels,
                              offsets=clothing_offsets(model, labels))  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    p.add_argument("--run", type=Path, default=None, help="optimise_clip output folder")
    p.add_argument("--slow", type=float, default=3.0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--size", type=int, default=420)
    p.add_argument("--tag", default="")
    p.add_argument("--capsules", action="store_true", help="capsule mannequin, not SMPL-X")
    p.add_argument("--clothes", action="store_true", help="clothed SMPL-X, not the hologram")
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
    g = None if ghost is None else ghost[keep]
    if a.capsules or not (SMPLX_DIR / "SMPLX_NEUTRAL.npz").exists():
        frames = render_frames(clip.sim, q[keep], racket=racket, ghost=g, size=(a.size, a.size))
    else:
        frames = mesh_frames(clip, q[keep], g, racket, (a.size, a.size), a.clothes)
    name = f"m3_twin_{a.clip.split(':')[0]}{('_' + a.tag) if a.tag else ''}.gif"
    print(save_gif(frames, MEDIA_DIR / name, a.fps))


if __name__ == "__main__":
    main()
