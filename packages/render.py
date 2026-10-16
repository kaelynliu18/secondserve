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


def _background(img: np.ndarray, top=(236, 239, 243), bottom=(200, 205, 212)) -> np.ndarray:
    """Replace the renderer's black backdrop with a vertical gradient (RGB, 0-255)."""
    h = img.shape[0]
    top, bottom = np.array(top), np.array(bottom)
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


# -- SMPL-X mesh body (secondserve.mesh) -------------------------------------------------
BODY_RGBA = (0.80, 0.62, 0.50, 1.0)  # warm matte "clay", until the M7 viewer's look
# Clothing colours by region (secondserve.mesh.CLOTHES order): skin, shirt, shorts, shoes,
# hair, sole.
CLOTHES_RGBA = [(0.80, 0.62, 0.50, 1.0), (0.93, 0.93, 0.91, 1.0), (0.13, 0.18, 0.32, 1.0),
                (0.96, 0.96, 0.95, 1.0), (0.16, 0.12, 0.10, 1.0),
                (0.22, 0.24, 0.28, 1.0)]  # fmt: skip
MESH_GHOST = (0.45, 0.70, 1.0, 0.22)
# Hologram look (user's choice, 2026-10-16): the twin a glowing translucent blue, the
# recording a faint white ghost, on a dark backdrop.
HOLO_RGBA = (0.16, 0.42, 0.85, 0.55)
HOLO_GHOST = (0.85, 0.88, 0.95, 0.2)
# Clothed hologram, by region (secondserve.mesh.CLOTHES order: skin, shirt, shorts, shoes,
# hair, sole): garments deeper and more opaque than the skin so the body reads as dressed.
HOLO_CLOTHES = [
    HOLO_RGBA, (0.10, 0.32, 0.78, 0.93), (0.07, 0.22, 0.62, 0.95),
    (0.30, 0.60, 1.0, 0.8), (0.10, 0.28, 0.70, 0.8), (0.45, 0.75, 1.0, 0.9),
]  # fmt: skip
HOLO_FLOOR = (0.04, 0.06, 0.10, 1.0)
HOLO_SKY = ((6, 10, 22), (14, 24, 44))
HANDLE_RGBA = (0.1, 0.1, 0.12, 1.0)


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.zeros_like(v)
    for i in range(3):
        np.add.at(out, f[:, i], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def mesh_scene_model(
    faces: np.ndarray, v0: np.ndarray, ghost: bool,
    floor: tuple[np.ndarray, np.ndarray] | None = None,
    labels: np.ndarray | None = None,
    hologram: bool = False,
) -> tuple[mujoco.MjModel, list[tuple[str, np.ndarray, np.ndarray]]]:  # fmt: skip
    """Display-only model: a floor (pos, quat; level at z = 0 by default, or copied from the
    simulation model so a pitching mound keeps its slope), the body as one mesh per clothing
    region (labels: (F,) region per face, or None for one clay mesh) and optionally a
    translucent ghost mesh. hologram: glowing blue body (garments in deeper blues when labels
    are given) and a white ghost.
    Returns the model and its parts: (mesh name, vertex indices into
    the full body, faces in those indices). Vertices are written in world coordinates each
    frame (`_set_mesh_vertices`)."""
    s = mujoco.MjSpec()
    fl = s.worldbody.add_geom()
    fl.type, fl.size = mujoco.mjtGeom.mjGEOM_PLANE, [30, 30, 0.1]
    fl.rgba = HOLO_FLOOR if hologram else FLOOR
    if floor is not None:
        fl.pos, fl.quat = floor[0], floor[1]
    parts = []
    regions = [(0, BODY_RGBA, faces)] if labels is None else [
        (r, CLOTHES_RGBA[r], faces[labels == r]) for r in range(len(CLOTHES_RGBA))
        if (labels == r).any()
    ]  # fmt: skip
    for r, _, fr in regions:
        idx, local = np.unique(fr, return_inverse=True)
        parts.append((f"body{r}", idx, local.reshape(-1, 3)))
    if ghost:
        parts.append(("ghost", np.arange(len(v0)), faces))
    for name, idx, fr in parts:
        mat = s.add_material()
        mat.name, mat.specular, mat.shininess = f"m_{name}", 0.3, 0.4
        if hologram:
            mat.rgba = HOLO_GHOST if name == "ghost" else (
                HOLO_RGBA if labels is None else HOLO_CLOTHES[int(name[4:])])  # fmt: skip
            mat.emission = 0.3 if name == "ghost" else 0.15
        else:
            mat.rgba = MESH_GHOST if name == "ghost" else (
                BODY_RGBA if labels is None else CLOTHES_RGBA[int(name[4:])])  # fmt: skip
        me = s.add_mesh()
        me.name, me.uservert, me.userface = name, v0[idx].ravel(), fr.ravel()
        g = s.worldbody.add_geom()
        g.name, g.type, g.meshname, g.material = name, mujoco.mjtGeom.mjGEOM_MESH, name, mat.name
        g.contype = g.conaffinity = 0
    m = s.compile()
    for name, _, _ in parts:
        g = m.geom(name).id
        m.geom_pos[g], m.geom_quat[g] = 0.0, (1, 0, 0, 0)  # vertices are given in world
        m.geom_rbound[g] = 10.0
    m.vis.quality.shadowsize = 4096
    m.vis.headlight.ambient[:] = 0.35
    m.vis.headlight.diffuse[:] = 0.45
    m.stat.extent, m.stat.center = 3.0, v0.mean(axis=0)
    return m, parts


def _set_mesh_vertices(m, name: str, v: np.ndarray, normals: np.ndarray) -> None:
    """Write world-frame vertices (n, 3) and unit normals (n, 3) into mesh `name`."""
    mid = m.mesh(name).id
    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
    m.mesh_vert[a : a + n] = v
    na = m.mesh_normaladr[mid]
    m.mesh_normal[na : na + n] = normals


def _add_capsule(scn, a, b, radius, rgba) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))  # fmt: skip
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
    scn.ngeom += 1


def render_mesh_frames(
    faces: np.ndarray,
    verts: np.ndarray,
    ghost: np.ndarray | None = None,
    rackets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    size: tuple[int, int] = (480, 480),
    azimuth: tuple[float, float] = (120.0, 170.0),
    elevation: float = -10.0,
    distance: float = 4.0,
    floor: tuple[np.ndarray, np.ndarray] | None = None,
    labels: np.ndarray | None = None,
    offsets: dict[int, np.ndarray] | None = None,
    hologram: bool = False,
) -> list[np.ndarray]:
    """RGB frames of a skinned body. verts, ghost: (T, V, 3) world metres. rackets: per
    frame (butt (3,), head centre (3,), rotation (3, 3) with x the face normal) or None.
    labels: (F,) clothing region per face (`mesh.clothing_labels`), or None for plain clay.
    offsets: region -> (V,) distance (m) that region stands off the skin
    (`mesh.clothing_offsets`), so clothes are not painted on. hologram: the twin as a
    glowing translucent blue body (clothed in deeper blues when labels are given), the ghost
    white, on a dark backdrop."""
    m, parts = mesh_scene_model(faces, verts[0], ghost is not None, floor, labels, hologram)
    w, h = size
    m.vis.global_.offwidth, m.vis.global_.offheight = max(w, 640), max(h, 480)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = distance, elevation
    pelvis = verts.mean(axis=1)[:, :2]
    k_s = max(1, len(verts) // 15)
    pad = np.pad(pelvis, ((k_s, k_s), (0, 0)), mode="edge")
    follow = np.stack([np.convolve(pad[:, j], np.ones(k_s) / k_s, "same")[k_s:-k_s]
                       for j in range(2)], 1)  # fmt: skip
    centre = verts[:, :, :2].mean(axis=(0, 1))
    frames = []
    T = len(verts)
    for k in range(T):
        # A fresh context per frame uploads the moved mesh: re-uploading one mesh into a
        # live context (mjr_uploadMesh) stopped MuJoCo's built-in shapes from drawing.
        # Normals from the whole body, so the clothing regions shade without seams.
        bn = _vertex_normals(verts[k], faces)
        for name, idx, _ in parts:
            if name != "ghost":
                off = (offsets or {}).get(int(name[4:]))
                v = verts[k][idx] if off is None else verts[k][idx] + off[idx, None] * bn[idx]
                _set_mesh_vertices(m, name, v, bn[idx])
        if ghost is not None:
            # 1 cm outside its surface, so where twin and recording agree the ghost tints
            # the body evenly instead of the two surfaces flickering through each other.
            gn = _vertex_normals(ghost[k], faces)
            _set_mesh_vertices(m, "ghost", ghost[k] + 0.01 * gn, gn)
        r = mujoco.Renderer(m, h, w)
        cam.lookat[:] = (follow[k, 0], follow[k, 1], 1.15)
        cam.azimuth = azimuth[0] + (azimuth[1] - azimuth[0]) * k / max(T - 1, 1)
        r.update_scene(d, cam)
        scn = r.scene
        if rackets is not None and rackets[k] is not None:
            butt, head, R = rackets[k]
            neck = head - (RACKET_RIM[2] + 0.005) * (head - butt) / np.linalg.norm(head - butt)
            _add_capsule(scn, butt, neck, 0.014, HANDLE_RGBA)
            _add_ellipsoid(scn, head, R, RACKET_RIM, (0.08, 0.08, 0.1, 1.0))
            _add_ellipsoid(scn, head, R, RACKET_STRINGS, (0.9, 0.92, 0.55, 0.85))
        if scn.nlight < len(scn.lights):
            lt = scn.lights[scn.nlight]
            lt.pos[:] = (centre[0] + 2.0, centre[1] + 3.0, 6.0)
            lt.dir[:] = -np.array([2.0, 3.0, 5.0]) / np.linalg.norm([2.0, 3.0, 5.0])
            lt.diffuse[:], lt.ambient[:], lt.specular[:] = 0.6, 0.0, 0.2
            lt.castshadow = 0 if hologram else 1
            lt.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
            scn.nlight += 1
        img = r.render()
        frames.append(_background(img, *HOLO_SKY) if hologram else _background(img))
        r.close()
    return frames
