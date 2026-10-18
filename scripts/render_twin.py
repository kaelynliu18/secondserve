"""3D clip of a twin run: stick figures of the simulated twin (blue) and the recording (grey).

Usage:
    uv run python scripts/render_twin.py --clip bath:39 --run runs/optim/bath_39_scored
    uv run python scripts/render_twin.py --clip bath:39            # the recording alone
    uv run python scripts/render_twin.py --clip bath:39 --run ... --solid  # capsule bodies
    uv run python scripts/render_twin.py --clip bath:39 --run ... --mesh   # SMPL-X hologram

Default: each dot is a simulated joint centre (plus hand, foot, head and racket ends), each
line a body segment: the same joints the optimiser compares with the recording, so any gap
is a real difference in motion. --solid draws the simulated capsule bodies; --mesh an SMPL-X
body posed from the joint angles (display only, for the M7 viewer), which cannot line up
exactly with the simulated body (user, 2026-10-17). Writes media/m3_twin_<clip>[_<tag>].gif.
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


def stick_points(
    clip, q: np.ndarray, racket
) -> tuple[np.ndarray, list[tuple[int, int]], list[int]]:
    """(T, N, 3) world points: every body's origin (its joint centre) plus the hand, foot and
    head ends; the links between them; and the indices of links to highlight (none: the
    racket is drawn as a racket by `racket_shape`)."""
    m, d = clip.sim, mujoco.MjData(clip.sim)
    bodies = list(range(1, m.nbody))
    ends = [clip.end_points[k] for k in ("r_hand", "l_hand", "r_foot", "l_foot", "head")
            if k in clip.end_points]  # fmt: skip
    pts = []
    for qk in q:
        d.qpos[:] = qk
        mujoco.mj_kinematics(m, d)
        row = [d.xpos[b].copy() for b in bodies]
        row += [d.body(b).xpos + d.body(b).xmat.reshape(3, 3) @ np.asarray(loc) for b, loc in ends]
        pts.append(row)
    # Trunk as a box (shoulder line, hip line and the two sides) instead of spokes from the
    # spine, so shoulder and hip turn and tilt read at a glance; the spine stays inside it.
    ix = {m.body(b).name: i for i, b in enumerate(bodies)}
    box = {"l_upper_arm", "r_upper_arm", "l_thigh", "r_thigh"}
    links = [(bodies.index(m.body_parentid[b]), bodies.index(b)) for b in bodies
             if m.body_parentid[b] in bodies
             and not (m.body(b).name in box and ix.keys() >= box)]  # fmt: skip
    if ix.keys() >= box:
        links += [(ix["l_upper_arm"], ix["r_upper_arm"]), (ix["l_thigh"], ix["r_thigh"]),
                  (ix["l_upper_arm"], ix["l_thigh"]), (ix["r_upper_arm"], ix["r_thigh"])]  # fmt: skip
    for k, (b, _) in enumerate(ends):
        links.append((bodies.index(m.body(b).id), len(bodies) + k))
    return np.array(pts), links, []


# Racket outline (metres): an oval head of a standard frame, 34 x 26 cm, and a throat that
# starts 13 cm below the head.
HEAD_HALF_LENGTH, HEAD_HALF_WIDTH, THROAT = 0.17, 0.13, 0.13


def racket_shape(clip, q: np.ndarray, racket) -> list[list[np.ndarray]] | None:
    """Per frame, the racket as polylines (world frame, metres): the handle (butt to throat),
    the throat (two lines meeting at the handle's end) and the head (closed oval in the string
    plane, centred on the racket head point). None without a racket."""
    if not racket:
        return None
    m, d = clip.sim, mujoco.MjData(clip.sim)
    body, local = racket
    th = np.linspace(0.0, 2 * np.pi, 33)
    out = []
    for qk in q:
        d.qpos[:] = qk
        mujoco.mj_kinematics(m, d)
        R = d.body(body).xmat.reshape(3, 3)
        butt = d.body(body).xpos.copy()
        c = butt + R @ np.asarray(local)
        u = (c - butt) / np.linalg.norm(c - butt)  # along the racket, toward the head
        v = R[:, 1] - (R[:, 1] @ u) * u  # across the face, in the string plane
        v /= np.linalg.norm(v)
        a, b = HEAD_HALF_LENGTH, HEAD_HALF_WIDTH
        head = c + np.outer(np.cos(th), a * u) + np.outer(np.sin(th), b * v)
        apex = c - (a + THROAT) * u
        sides = [c + a * np.cos(np.pi + s_) * u + b * np.sin(np.pi + s_) * v for s_ in (-0.6, 0.6)]
        out.append([np.array([butt, apex]), np.array([sides[0], apex, sides[1]]), head])
    return out


def stick_frames(clip, q, ghost, racket, size, slow_start=210.0, slow_end=260.0):
    """Stick figures in 3D: the twin in blue, the recording in grey, racket in orange, the
    trunk as a shaded shoulder-hip box; the view follows the pelvis and turns slowly from
    behind the server toward their side, so depth and shoulder and hip turn read."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    P, links, hot = stick_points(clip, q, racket)
    names = [clip.sim.body(b).name for b in range(1, clip.sim.nbody)]
    corners = ("l_upper_arm", "r_upper_arm", "r_thigh", "l_thigh")
    trunk = [names.index(n) for n in corners] if set(corners) <= set(names) else None
    G = None if ghost is None else stick_points(clip, ghost, racket)[0]
    RP = racket_shape(clip, q, racket)
    RG = None if ghost is None else racket_shape(clip, ghost, racket)
    half = 0.85  # metres either side of the pelvis; height shown: 0 to 2.6 m (racket overhead)
    frames = []
    for k in range(len(P)):
        fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
        ax = fig.add_subplot(projection="3d")
        cx, cy = P[k, 0, 0], P[k, 0, 1]
        for X, col, lw, alpha in ((G, "#9AA3AF", 4.0, 0.8), (P, "#2F5A8A", 4.0, 1.0)):
            if X is None:
                continue
            for i, (a, b) in enumerate(links):
                c = "#D9822B" if i in hot else col
                ax.plot(*X[k, [a, b]].T, color=c, lw=lw, alpha=alpha, solid_capstyle="round")
            if trunk is not None:  # shoulders and hips as one shaded plane
                ax.add_collection3d(Poly3DCollection([X[k, trunk]], color=col, alpha=0.3 * alpha,
                                                     linewidths=0))  # fmt: skip
            ax.scatter(*X[k].T, s=14, color=col, alpha=alpha, depthshade=False)
        for shape, alpha in ((RG, 0.45), (RP, 1.0)):
            if shape is not None:
                for line in shape[k]:
                    ax.plot(*line.T, color="#D9822B", lw=3.0, alpha=alpha, solid_capstyle="round")
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_zlim(0.0, 2.6)
        ax.set_box_aspect((2 * half, 2 * half, 2.6), zoom=1.35)
        ax.view_init(
            elev=8, azim=slow_start + (slow_end - slow_start) * k / max(len(P) - 1, 1) - 90
        )
        ax.set_axis_off()
        xx, yy = np.meshgrid([cx - half, cx + half], [cy - half, cy + half])
        ax.plot_surface(xx, yy, np.zeros_like(xx), color="#E3E6EA", alpha=0.6)
        fig.subplots_adjust(0, 0, 1, 1)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    return frames


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    p.add_argument("--run", type=Path, default=None, help="optimise_clip output folder")
    p.add_argument("--slow", type=float, default=3.0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--size", type=int, default=420)
    p.add_argument("--tag", default="")
    p.add_argument(
        "--solid",
        action="store_true",
        help="the simulated body's capsules instead of stick figures",
    )
    p.add_argument("--mesh", action="store_true",
                   help="SMPL-X hologram (display mesh posed from the joint angles); default: the "
                        "simulated body itself")  # fmt: skip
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
    if not a.mesh and not a.solid:
        frames = stick_frames(clip, q[keep], g, racket, (a.size, a.size))
    elif not a.mesh or not (SMPLX_DIR / "SMPLX_NEUTRAL.npz").exists():
        frames = render_frames(clip.sim, q[keep], racket=racket, ghost=g, size=(a.size, a.size))
    else:
        frames = mesh_frames(clip, q[keep], g, racket, (a.size, a.size), a.clothes)
    name = f"m3_twin_{a.clip.split(':')[0]}{('_' + a.tag) if a.tag else ''}.gif"
    print(save_gif(frames, MEDIA_DIR / name, a.fps))


if __name__ == "__main__":
    main()
