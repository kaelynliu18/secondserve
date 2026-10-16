"""SMPL-X body mesh driven by the twin's segment orientations (display only).

The SMPL-X model (Pavlakos et al. 2019; gated, non-commercial, `docs/licenses.md`) is read
from `data/models/smplx/SMPLX_NEUTRAL.npz` and skinned here in numpy (linear blend skinning
with pose corrective blend shapes), with no SMPL-X package.

Retargeting. Our segment frames (`athlete/segments.py`) share one convention: x anterior,
y to the subject's left, z along the segment toward its proximal end. For each SMPL-X bone
we build the frame our segment would have in SMPL-X's rest pose (T-pose, palms down), from
the rest joint positions and that convention; the bone's global rotation at time t is then
our segment rotation times the inverse of that rest frame. Trunk and head rest frames are
calibrated on a standing pose instead (`standing_rest`). Bones we lack (the three spine
joints, neck, collars, fingers) are interpolated or held at a relaxed pose. Body
proportions (a few shape coefficients) are fitted to our joint centres, and the mesh is
placed so its hip-centre midpoint sits on our pelvis origin. The limbs therefore inherit
our joint angles exactly; the mesh does not feed back into the physics.

Frames: everything here is in our world frame (z up, metres) unless a name says `smpl`.
SMPL-X's own frame is x left, y up, z forward; W maps it to ours (body facing +x).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from secondserve.paths import DATA_DIR

SMPLX_DIR = DATA_DIR / "models" / "smplx"
W = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # SMPL-X -> world axes

J = {  # SMPL-X joint indices used here
    "pelvis": 0, "l_hip": 1, "r_hip": 2, "spine1": 3, "l_knee": 4, "r_knee": 5, "spine2": 6,
    "l_ankle": 7, "r_ankle": 8, "spine3": 9, "l_foot": 10, "r_foot": 11, "neck": 12,
    "l_collar": 13, "r_collar": 14, "head": 15, "l_shoulder": 16, "r_shoulder": 17,
    "l_elbow": 18, "r_elbow": 19, "l_wrist": 20, "r_wrist": 21, "jaw": 22, "l_eye": 23,
    "r_eye": 24, "l_middle1": 28, "r_middle1": 43,
}  # fmt: skip
FWD, DOWN = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])
# Our segment -> (SMPL-X joint it drives, (proximal, distal) joints giving its z axis or
# None for an x-primary segment, x-axis hint in the rest pose). Forearm and hand x is the
# palm side, which faces down in SMPL-X's rest pose.
BONES = {
    "pelvis": ("pelvis", ("spine1", "pelvis"), FWD),
    "thorax": ("spine3", ("neck", "spine3"), FWD),
    "head": ("head", None, FWD),  # x-primary (face direction), level in the rest pose
    **{f"{s}_thigh": (f"{s}_hip", (f"{s}_hip", f"{s}_knee"), FWD) for s in "lr"},
    **{f"{s}_shank": (f"{s}_knee", (f"{s}_knee", f"{s}_ankle"), FWD) for s in "lr"},
    **{f"{s}_foot": (f"{s}_ankle", None, FWD) for s in "lr"},
    **{f"{s}_upper_arm": (f"{s}_shoulder", (f"{s}_shoulder", f"{s}_elbow"), FWD) for s in "lr"},
    **{f"{s}_forearm": (f"{s}_elbow", (f"{s}_elbow", f"{s}_wrist"), DOWN) for s in "lr"},
    **{f"{s}_hand": (f"{s}_wrist", (f"{s}_wrist", f"{s}_middle1"), DOWN) for s in "lr"},
}
# Bones without a segment: (SMPL-X joint, segment A, segment B, fraction from A to B).
# The spine bends evenly from pelvis to thorax (our lumbar segment is not used: driving
# SMPL-X's spine joints from two differently defined trunk segments kinked the ribcage).
BLENDED = [("spine1", "pelvis", "thorax", 1 / 3), ("spine2", "pelvis", "thorax", 2 / 3),
           ("neck", "thorax", "head", 0.5)]  # fmt: skip
FOLLOW = {"l_collar": "thorax", "r_collar": "thorax", "l_foot": "l_foot", "r_foot": "r_foot",
          "jaw": "head", "l_eye": "head", "r_eye": "head"}  # fmt: skip
# Joint correspondences (SMPL-X joint, our body whose origin is that joint centre), used for
# shape fitting, placement and the fit check.
MATCH = [("l_hip", "l_thigh"), ("r_hip", "r_thigh"), ("l_knee", "l_shank"),
         ("r_knee", "r_shank"), ("l_ankle", "l_foot"), ("r_ankle", "r_foot"),
         ("l_shoulder", "l_upper_arm"), ("r_shoulder", "r_upper_arm"),
         ("l_elbow", "l_forearm"), ("r_elbow", "r_forearm"), ("l_wrist", "l_hand"),
         ("r_wrist", "r_hand"), ("neck", "head")]  # fmt: skip


@dataclass
class Smplx:
    """SMPL-X arrays rotated into our world axes. v_template (V, 3), shapedirs (V, 3, B),
    posedirs (V, 3, 486), j_regressor (55, V), weights (V, 55), parents (55,), faces (F, 3),
    hand_mean (2, 15, 3) relaxed finger axis-angles (left, right), SMPL-X frame."""

    v_template: np.ndarray
    shapedirs: np.ndarray
    posedirs: np.ndarray
    j_regressor: np.ndarray
    weights: np.ndarray
    parents: np.ndarray
    faces: np.ndarray
    hand_mean: np.ndarray

    @staticmethod
    def load(path: Path = SMPLX_DIR / "SMPLX_NEUTRAL.npz", n_betas: int = 4) -> Smplx:
        """n_betas: shape coefficients kept. The first few carry stature and build; more of
        them let the fit bend the body into odd shapes to chase a few centimetres."""
        z = np.load(path, allow_pickle=True)
        rot = lambda a: np.einsum("ij,vj...->vi...", W, a)  # noqa: E731
        parents = z["kintree_table"][0].astype(np.int64)
        parents[0] = -1
        hm = np.stack([z["hands_meanl"], z["hands_meanr"]]).reshape(2, 15, 3)
        return Smplx(rot(z["v_template"].astype(float)),
                     rot(z["shapedirs"][:, :, :n_betas].astype(float)),
                     rot(z["posedirs"].astype(float)), z["J_regressor"].astype(float),
                     z["weights"].astype(float), parents, z["f"].astype(np.int64),
                     hm.astype(float))  # fmt: skip

    def rest_joints(self, betas: np.ndarray) -> np.ndarray:
        """(55, 3) rest-pose joint centres, world axes, metres."""
        return self.j_regressor @ (self.v_template + self.shapedirs @ betas)

    def pose_joints(self, betas: np.ndarray, glob: np.ndarray, root: np.ndarray) -> np.ndarray:
        """(55, 3) posed joint centres only (cheap; see `pose`)."""
        j_rest = self.rest_joints(betas)
        joints = np.empty((len(self.parents), 3))
        joints[0] = root
        for j in range(1, len(self.parents)):
            p = self.parents[j]
            joints[j] = joints[p] + glob[p] @ (j_rest[j] - j_rest[p])
        return joints

    def pose(self, betas: np.ndarray, glob: np.ndarray, root: np.ndarray):
        """Skin one frame. glob: (55, 3, 3) global bone rotations (world, relative to the rest
        pose); root: (3,) world position of the pelvis joint. Returns vertices (V, 3) and
        joints (55, 3), world frame, metres."""
        v_shaped = self.v_template + self.shapedirs @ betas
        j_rest = self.j_regressor @ v_shaped
        par = self.parents
        local = np.empty_like(glob)
        local[0] = glob[0]
        local[1:] = np.einsum("jba,jbc->jac", glob[par[1:]], glob[1:])
        # Pose correctives are defined on local rotations in SMPL-X's own axes.
        local_smpl = np.einsum("ba,jbc,cd->jad", W, local, W)
        feat = (local_smpl[1:] - np.eye(3)).reshape(-1)
        v_posed = v_shaped + self.posedirs @ feat
        joints = np.empty((len(par), 3))
        joints[0] = root
        for j in range(1, len(par)):
            p = par[j]
            joints[j] = joints[p] + glob[p] @ (j_rest[j] - j_rest[p])
        trans = joints - np.einsum("jab,jb->ja", glob, j_rest)
        A = np.einsum("vj,jab->vab", self.weights, glob)
        t = self.weights @ trans
        return np.einsum("vab,vb->va", A, v_posed) + t, joints


def rest_frames(
    model: Smplx, betas: np.ndarray, tweak: dict[str, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Our segment frame (3, 3), columns x y z in world axes, in SMPL-X's rest pose.
    tweak: segment -> rotation vector (rad) of a fixed correction, from `calibrate`."""
    jr = model.rest_joints(betas)
    out = {}
    for seg, (_, zdef, xhint) in BONES.items():
        if zdef is None:  # head and feet: x-primary frames, level in the rest pose
            out[seg] = np.eye(3)
            continue
        z = jr[J[zdef[0]]] - jr[J[zdef[1]]]
        z /= np.linalg.norm(z)
        x = xhint - (xhint @ z) * z
        x /= np.linalg.norm(x)
        out[seg] = np.stack([x, np.cross(z, x), z], axis=1)
    for seg, rv in (tweak or {}).items():
        out[seg] = Rotation.from_rotvec(rv).as_matrix() @ out[seg]
    return out


def global_rotations(model: Smplx, rest: dict[str, np.ndarray],
                     rot: dict[str, np.ndarray]) -> np.ndarray:  # fmt: skip
    """(55, 3, 3) global bone rotations for one frame from our segment rotations `rot`
    (segment -> (3, 3), world)."""
    n = len(model.parents)
    glob = np.full((n, 3, 3), np.nan)
    for seg, (joint, _, _) in BONES.items():
        glob[J[joint]] = rot[seg] @ rest[seg].T
    for joint, a, b, f in BLENDED:
        ga, gb = glob[J[BONES[a][0]]], glob[J[BONES[b][0]]]
        glob[J[joint]] = Slerp([0, 1], Rotation.from_matrix([ga, gb]))(f).as_matrix()
    for joint, seg in FOLLOW.items():
        glob[J[joint]] = glob[J[BONES[seg][0]]]
    for k in (0, 1):  # fingers, left then right: relaxed pose relative to the hand
        first = 25 + 15 * k
        for i in range(15):
            j = first + i
            loc = W @ Rotation.from_rotvec(model.hand_mean[k, i]).as_matrix() @ W.T
            glob[j] = glob[model.parents[j]] @ loc
    assert not np.isnan(glob).any()
    return glob


def body_frames(m: mujoco.MjModel, qpos: np.ndarray) -> tuple[dict, dict]:
    """Segment rotations (T, 3, 3) and origins (T, 3) of our body for a pose sequence."""
    d = mujoco.MjData(m)
    segs = list(BONES)
    R = {s: np.empty((len(qpos), 3, 3)) for s in segs}
    P = {s: np.empty((len(qpos), 3)) for s in segs}
    for k, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for s in segs:
            R[s][k] = d.body(s).xmat.reshape(3, 3)
            P[s][k] = d.body(s).xpos
    return R, P


@dataclass
class Fit:
    """Body shape (n_betas,) and the rest frame of each segment (segment -> (3, 3)) used for
    retargeting. err_cm: mean joint error over the calibration poses."""

    betas: np.ndarray
    rest: dict[str, np.ndarray]
    err_cm: float


def standing_rest(model: Smplx, betas: np.ndarray, pelvis_tweak: np.ndarray,
                  R0: dict[str, np.ndarray]) -> dict[str, np.ndarray]:  # fmt: skip
    """Rest frames with the trunk and head calibrated on a standing pose R0 (segment ->
    (3, 3)): there the thorax is given the pelvis's rotation and the head the thorax's, so a
    person standing upright gets a straight SMPL-X spine and neck. Our trunk and head frames
    are defined from markers differently from SMPL-X's joints (about 40 degrees apart), so
    matching them by geometry bent the spine. pelvis_tweak: rotation vector (rad) applied to
    the pelvis rest frame."""
    rest = rest_frames(model, betas, {"pelvis": pelvis_tweak})
    rest["thorax"] = rest["pelvis"] @ R0["pelvis"].T @ R0["thorax"]
    rest["head"] = rest["thorax"] @ R0["thorax"].T @ R0["head"]
    return rest


def _placed_joints(model, betas, rest, R, P, k):
    glob = global_rotations(model, rest, {s: R[s][k] for s in R})
    jr = model.rest_joints(betas)
    root = P["pelvis"][k] - glob[0] @ (0.5 * (jr[J["l_hip"]] + jr[J["r_hip"]]) - jr[J["pelvis"]])
    return model.pose_joints(betas, glob, root)


def calibrate(model: Smplx, m: mujoco.MjModel, qpos: np.ndarray, n: int = 12) -> Fit:
    """Fit body shape and the pelvis's rest-frame tilt so SMPL-X's joint centres match ours
    (MATCH) over `n` poses spread through `qpos` (T, nq); trunk and head are calibrated on
    the first pose, which must be a standing one (`standing_rest`). Least squares, with
    penalties keeping the shape near the population mean (coefficients are in standard
    deviations) and the pelvis correction small. Our neck point (C7-clavicle midpoint)
    sits lower than SMPL-X's neck joint, so it is weighted down."""
    sample = qpos[np.linspace(0, len(qpos) - 1, n).astype(int)]
    R, P = body_frames(m, sample)
    R0 = {s: R[s][0] for s in R}
    ours = np.stack([P[seg] for _, seg in MATCH], axis=1)
    idx = [J[sj] for sj, _ in MATCH]
    nb = model.shapedirs.shape[2]
    w = np.array([0.3 if sj == "neck" else 1.0 for sj, _ in MATCH])[:, None]

    def resid(x):
        rest = standing_rest(model, x[:nb], x[nb:], R0)
        r = [(w * (_placed_joints(model, x[:nb], rest, R, P, k)[idx] - ours[k])).ravel()
             for k in range(len(sample))]  # fmt: skip
        return np.r_[np.concatenate(r), 0.15 * x[:nb], 0.1 * x[nb:]]

    sol = least_squares(resid, np.zeros(nb + 3))
    err = np.linalg.norm(sol.fun[: -len(sol.x)].reshape(-1, 3), axis=1).mean() * 100
    betas = sol.x[:nb]
    return Fit(betas, standing_rest(model, betas, sol.x[nb:], R0), float(err))


def bend_toes(model: Smplx, betas: np.ndarray, glob: np.ndarray, root: np.ndarray,
              floor_z: float, max_deg: float = 60.0) -> np.ndarray:  # fmt: skip
    """Bend each SMPL-X toe bone up (about the foot's lateral axis, at most max_deg) until the
    toes no longer go below floor_z (world z, metres). Our foot is one rigid segment, so when
    the heel lifts its toes would pivot into the floor where a real foot bends at the toes.
    Returns the adjusted glob (55, 3, 3); the heel and the rest of the body are unchanged."""
    glob = glob.copy()
    for s in "lr":
        toe = J[f"{s}_foot"]
        idx = np.where(model.weights[:, toe] > 0.5)[0]
        v, j = model.pose(betas, glob, root)
        if v[idx, 2].min() >= floor_z:
            continue
        axis = glob[J[f"{s}_ankle"]] @ np.array([0.0, 1.0, 0.0])  # foot's lateral axis
        # Smallest bend that clears the floor; if none does, the one keeping the toes highest
        # (no bend included: the sole under the toe joint drops whichever way it turns).
        degs = np.arange(-max_deg, max_deg + 1e-9, 2.0)
        Rs = Rotation.from_rotvec(np.radians(degs)[:, None] * axis).as_matrix()
        low = np.array([((v[idx] - j[toe]) @ Rb.T + j[toe])[:, 2].min() for Rb in Rs])
        ok = np.where(low >= floor_z)[0]
        pick = ok[np.argmin(np.abs(degs[ok]))] if len(ok) else int(np.argmax(low))
        glob[toe] = Rs[pick] @ glob[toe]
    return glob


def retarget(model: Smplx, fit: Fit, m: mujoco.MjModel, qpos: np.ndarray,
             floor_z: float | None = None):  # fmt: skip
    """Mesh for each pose of our body. qpos (T, nq). floor_z: floor height (world z, m) to
    keep the toes above (`bend_toes`), or None. Returns vertices (T, V, 3), SMPL-X joints
    (T, 55, 3) and our matching joint centres (T, len(MATCH), 3), world, metres."""
    R, P = body_frames(m, qpos)
    betas, rest = fit.betas, fit.rest
    jr = model.rest_joints(betas)
    hip_mid_rest = 0.5 * (jr[J["l_hip"]] + jr[J["r_hip"]]) - jr[J["pelvis"]]
    verts, joints = [], []
    for k in range(len(qpos)):
        glob = global_rotations(model, rest, {s: R[s][k] for s in R})
        root = P["pelvis"][k] - glob[0] @ hip_mid_rest
        if floor_z is not None:
            glob = bend_toes(model, betas, glob, root, floor_z)
        v, j = model.pose(betas, glob, root)
        verts.append(v)
        joints.append(j)
    ours = np.stack([P[seg] for _, seg in MATCH], axis=1)
    return np.array(verts), np.array(joints), ours


def joint_error(joints: np.ndarray, ours: np.ndarray) -> np.ndarray:
    """(T, len(MATCH)) distance (m) between SMPL-X joints and our joint centres."""
    idx = [J[sj] for sj, _ in MATCH]
    return np.linalg.norm(joints[:, idx] - ours, axis=-1)


# Clothing regions for display, from the dominant skinning joint of each vertex and its
# position in the rest pose. Labels index CLOTHES.
CLOTHES = ("skin", "shirt", "shorts", "shoes", "hair", "sole")


def clothing_labels(model: Smplx, sleeve: float = 0.5, leg: float = 0.45) -> np.ndarray:
    """(F,) region of each face (CLOTHES): a short-sleeved shirt (sleeve: share of the upper
    arm covered), shorts (leg: share of the thigh covered), shoes with soles, hair and skin.
    Each face is classed by its centre in the rest pose, cut along straight lines (waist,
    hems), so the edges are clean; the body part comes from the dominant skinning joint."""
    v = model.v_template
    jr = model.rest_joints(np.zeros(model.shapedirs.shape[2]))
    f = model.faces
    c = v[f].mean(axis=1)  # face centres
    dom = model.weights[f].sum(axis=1).argmax(axis=1)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    down = n[:, 2] / np.linalg.norm(n, axis=1)  # z of the face normal
    lab = np.zeros(len(f), np.int64)
    trunk = np.isin(dom, [J[k] for k in ("pelvis", "spine1", "spine2", "spine3", "l_collar",
                                          "r_collar", "l_hip", "r_hip")])  # fmt: skip
    waist = jr[J["pelvis"], 2] + 0.45 * (jr[J["spine1"], 2] - jr[J["pelvis"], 2])

    def along(a: str, b: str) -> np.ndarray:  # position along bone a->b, 0 at a, 1 at b
        d = jr[J[b]] - jr[J[a]]
        return (c - jr[J[a]]) @ d / (d @ d)

    lab[trunk & (c[:, 2] >= waist)] = 1
    lab[trunk & (c[:, 2] < waist)] = 2
    for s in "lr":
        arm = dom == J[f"{s}_shoulder"]
        lab[arm & (along(f"{s}_shoulder", f"{s}_elbow") < sleeve)] = 1
        thigh = np.isin(dom, [J[f"{s}_hip"], J[f"{s}_knee"]])
        hem = jr[J[f"{s}_hip"], 2] + leg * (jr[J[f"{s}_knee"], 2] - jr[J[f"{s}_hip"], 2])
        lab[thigh & (c[:, 2] >= hem)] = 2
        lab[thigh & (c[:, 2] < hem)] = 0
        foot = np.isin(dom, [J[f"{s}_ankle"], J[f"{s}_foot"]])
        lab[foot] = 3
        lab[foot & (down < -0.3)] = 5  # sole: foot faces that point downward
    head = np.isin(dom, [J["head"], J["jaw"], J["l_eye"], J["r_eye"]])
    eyes_z = 0.5 * (jr[J["l_eye"], 2] + jr[J["r_eye"], 2])
    crown = c[:, 2] > eyes_z + 0.035
    back = (c[:, 0] < jr[J["head"], 0] - 0.03) & (c[:, 2] > jr[J["head"], 2] - 0.02)
    lab[head & (crown | back)] = 4
    return lab


def clothing_offsets(model: Smplx, labels: np.ndarray, sleeve: float = 0.5,
                     leg: float = 0.45) -> dict[int, np.ndarray]:  # fmt: skip
    """How far each clothing region stands off the skin, per vertex (V,) metres, keyed by
    region (CLOTHES index): fabric hangs looser toward its hems, the shirt sits over the
    shorts' waistband, and shoes get some bulk. Applied along the posed body's normals, so
    the garments are loose shells that move with the body (not simulated cloth)."""
    v = model.v_template
    jr = model.rest_joints(np.zeros(model.shapedirs.shape[2]))
    z = v[:, 2]
    chest = jr[J["spine3"], 2]
    waist = jr[J["pelvis"], 2] + 0.45 * (jr[J["spine1"], 2] - jr[J["pelvis"], 2])
    dom = model.weights.argmax(axis=1)
    out = {}
    # Loose athletic fit (user, 2026-10-16: "not skin tight"). Shirt: 2 cm at the chest, 7 cm at
    # the hem; sleeves 2 cm at the shoulder, 6 at the hem.
    shirt = 0.02 + 0.05 * np.clip((chest - z) / (chest - waist), 0.0, 1.0)
    for s in "lr":
        d = jr[J[f"{s}_elbow"]] - jr[J[f"{s}_shoulder"]]
        t = np.clip((v - jr[J[f"{s}_shoulder"]]) @ d / (d @ d) / sleeve, 0.0, 1.0)
        arm = dom == J[f"{s}_shoulder"]
        shirt[arm] = 0.02 + 0.04 * t[arm]
    out[CLOTHES.index("shirt")] = shirt
    # Shorts: 3 cm at the waist, 8 cm at the leg hems.
    hip_z = jr[J["l_hip"], 2]
    hem_z = hip_z + leg * (jr[J["l_knee"], 2] - hip_z)
    out[CLOTHES.index("shorts")] = 0.03 + 0.05 * np.clip((hip_z - z) / (hip_z - hem_z), 0.0, 1.0)
    out[CLOTHES.index("shoes")] = np.full(len(v), 0.008)
    out[CLOTHES.index("sole")] = np.full(len(v), 0.012)
    return out
