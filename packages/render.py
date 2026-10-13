"""Shaded 3D renders of the twin with MuJoCo's own renderer (a step up from stick figures).

Display only: a copy of the simulation model gets body-sized limbs and colours, the racket a
strung head, the scene a key light with shadows and a plain floor (no court). Physics is
untouched, so any pose sequence for the model (simulated or recorded) can be drawn. The
recording can be overlaid as a translucent ghost. World frame, z up, metres.
"""

from __future__ import annotations

import copy
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

# Capsule radius (m) and colour by segment-name keyword; first match wins. Mannequin
# proportions for an adult, not measured on the athlete.
SKIN = (0.85, 0.66, 0.53, 1.0)
SHIRT = (0.16, 0.33, 0.62, 1.0)
SHORTS = (0.13, 0.14, 0.18, 1.0)
SHOE = (0.94, 0.94, 0.92, 1.0)
LOOK = [
    ("thorax", 0.125, SHIRT), ("lumbar", 0.11, SHIRT), ("pelvis", 0.115, SHORTS),
    ("head", 0.095, SKIN), ("upper_arm", 0.047, SHIRT), ("forearm", 0.038, SKIN),
    ("hand", 0.03, SKIN), ("thigh", 0.068, SHORTS), ("shank", 0.048, SKIN),
    ("foot", 0.04, SHOE), ("racket", 0.013, (0.1, 0.1, 0.1, 1.0)),
]  # fmt: skip
GHOST = (0.55, 0.75, 1.0, 0.28)
FLOOR = (0.78, 0.79, 0.8, 1.0)
# Racket head: semi-axes (m) of the frame and string bed, centred on the impact point,
# in the racket frame (x face normal, y across the face, z along the handle).
RACKET_RIM = np.array([0.009, 0.135, 0.165])
RACKET_STRINGS = np.array([0.011, 0.122, 0.152])


def display_model(m: mujoco.MjModel) -> mujoco.MjModel:
    """Copy of `m` with body-sized, coloured capsules and a light floor. Kinematics only."""
    d = copy.deepcopy(m)
    for g in range(d.ngeom):
        if d.geom_group[g] == 1:
            name = d.body(d.geom_bodyid[g]).name
            for key, radius, rgba in LOOK:
                if key in name:
                    d.geom_size[g, 0] = radius
                    d.geom_rgba[g] = rgba
                    break
        elif d.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            d.geom_rgba[g] = FLOOR
    d.vis.quality.shadowsize = 4096
    d.vis.headlight.ambient[:] = 0.35
    d.vis.headlight.diffuse[:] = 0.45
    return d


def _add_ellipsoid(scn: mujoco.MjvScene, pos, mat, size, rgba) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ELLIPSOID, size,
                        pos, mat.reshape(-1), np.asarray(rgba, np.float32))  # fmt: skip
    scn.ngeom += 1


def _racket_head(scn, d: mujoco.MjData, racket: tuple[str, np.ndarray], alpha: float = 1.0):
    body, local = racket
    R = d.body(body).xmat.reshape(3, 3)
    centre = d.body(body).xpos + R @ local
    _add_ellipsoid(scn, centre, R, RACKET_RIM, (0.08, 0.08, 0.1, alpha))
    _add_ellipsoid(scn, centre, R, RACKET_STRINGS, (0.9, 0.92, 0.55, 0.85 * alpha))


def render_frames(
    m: mujoco.MjModel,
    qpos: np.ndarray,
    racket: tuple[str, np.ndarray] | None = None,
    ghost: np.ndarray | None = None,
    size: tuple[int, int] = (480, 480),
    azimuth: tuple[float, float] = (120.0, 170.0),
    elevation: float = -10.0,
    distance: float = 4.0,
) -> list[np.ndarray]:
    """One RGB frame (H, W, 3) uint8 per row of qpos (T, nq). ghost: (T, nq) poses drawn
    translucent (the recording). The camera follows the pelvis and turns from azimuth[0] to
    azimuth[1] degrees over the clip, so the motion is seen from more than one side. The
    look-at point follows the pelvis, smoothed over about a third of a second."""
    dm = display_model(m)
    w, h = size
    dm.vis.global_.offwidth, dm.vis.global_.offheight = max(w, 640), max(h, 480)
    r = mujoco.Renderer(dm, h, w)
    d, gd = mujoco.MjData(dm), mujoco.MjData(dm)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[1] = 1
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = distance, elevation
    centre = np.median(qpos[:, :3], axis=0)
    follow = qpos[:, :2].copy()
    k_smooth = max(1, len(qpos) // 15)
    kernel = np.ones(k_smooth) / k_smooth
    pad = np.pad(follow, ((k_smooth, k_smooth), (0, 0)), mode="edge")
    follow = np.stack([np.convolve(pad[:, j], kernel, "same")[k_smooth:-k_smooth]
                       for j in range(2)], 1)  # fmt: skip
    frames = []
    T = len(qpos)
    for k in range(T):
        d.qpos[:] = qpos[k]
        mujoco.mj_forward(dm, d)
        cam.lookat[:] = (follow[k, 0], follow[k, 1], 1.15)
        cam.azimuth = azimuth[0] + (azimuth[1] - azimuth[0]) * k / max(T - 1, 1)
        r.update_scene(d, cam, opt)
        scn = r.scene
        if ghost is not None:
            gd.qpos[:] = ghost[k]
            mujoco.mj_forward(dm, gd)
            n0 = scn.ngeom
            mujoco.mjv_addGeoms(dm, gd, opt, mujoco.MjvPerturb(),
                                mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)  # fmt: skip
            for i in range(n0, scn.ngeom):
                scn.geoms[i].rgba[:] = GHOST
            if racket:
                _racket_head(scn, gd, racket, alpha=0.3)
        if racket:
            _racket_head(scn, d, racket)
        if scn.nlight < len(scn.lights):  # key light from above and in front, with shadows
            lt = scn.lights[scn.nlight]
            lt.pos[:] = (centre[0] + 2.0, centre[1] + 3.0, 6.0)
            lt.dir[:] = -np.array([2.0, 3.0, 5.0]) / np.linalg.norm([2.0, 3.0, 5.0])
            lt.diffuse[:] = 0.6
            lt.ambient[:] = 0.0
            lt.specular[:] = 0.2
            lt.castshadow = 1
            lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            scn.nlight += 1
        frames.append(_background(r.render()))
    r.close()
    return frames


def _background(img: np.ndarray) -> np.ndarray:
    """Replace the renderer's black backdrop with a soft vertical gradient."""
    h = img.shape[0]
    top, bottom = np.array([236, 239, 243]), np.array([200, 205, 212])
    grad = (top + (bottom - top) * np.linspace(0, 1, h)[:, None]).astype(np.uint8)
    sky = np.all(img < 4, axis=-1)
    out = img.copy()
    out[sky] = np.broadcast_to(grad[:, None, :], img.shape)[sky]
    return out


def save_gif(frames: list[np.ndarray], path: Path, fps: float) -> Path:
    """Write frames as a looping GIF at `fps` frames per second."""
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps),
                 loop=0, optimize=True)  # fmt: skip
    return path
