"""Multi-view body fit: joint angles straight from 2D keypoints in calibrated cameras.

Each keypoint is a point fixed in a body segment (`Keypoint`: body name and local offset).
Per frame, Levenberg-Marquardt minimises the reprojection error in pixels over every camera
that sees the point, with a weak prior pulling each joint toward the previous frame's
solution extrapolated at constant velocity (so directions the cameras cannot see stay put
instead of wandering, without making fast joints lag). The
Jacobian is analytic: MuJoCo's point Jacobian (3, nv) times the derivative of the pinhole
projection (2, 3). No triangulation step: a point seen by one camera still constrains the
fit along that camera's image plane.

World frame: z up, metres. Image coordinates: pixels. qpos follows the MuJoCo model.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.kinematics.cameras import Camera


@dataclass(frozen=True)
class Keypoint:
    """A point fixed in body `body` at `local` (3,), metres, in the body frame."""

    name: str
    body: str
    local: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class FitResult:
    """qpos: (T, nq). reproj_rms: (T,) RMS reprojection error per frame over the observed
    keypoints, pixels."""

    qpos: np.ndarray
    reproj_rms: np.ndarray


def keypoint_positions(model: mujoco.MjModel, qpos: np.ndarray, kps: list[Keypoint]) -> np.ndarray:
    """(T, K, 3) world positions of the keypoints over qpos (T, nq), metres."""
    d = mujoco.MjData(model)
    ids = [model.body(k.body).id for k in kps]
    loc = np.array([k.local for k in kps])
    out = np.zeros((len(qpos), len(kps), 3))
    for t, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        R = d.xmat[ids].reshape(-1, 3, 3)
        out[t] = d.xpos[ids] + np.einsum("kij,kj->ki", R, loc)
    return out


def project_all(cams: list[Camera], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X: (T, K, 3) world points -> uv (C, T, K, 2) pixels and visible (C, T, K): in front of
    the camera and inside the image."""
    uv, vis = [], []
    for c in cams:
        p, depth = c.project(X)
        inside = (
            (p[..., 0] >= 0) & (p[..., 0] < c.width) & (p[..., 1] >= 0) & (p[..., 1] < c.height)
        )
        uv.append(p)
        vis.append(inside & (depth > 0.1))
    return np.stack(uv), np.stack(vis)


def fit_multiview(
    model: mujoco.MjModel,
    cams: list[Camera],
    kps: list[Keypoint],
    uv: np.ndarray,
    valid: np.ndarray,
    q0: np.ndarray,
    prior_px_per_rad: float = 2.0,
    damping: float = 1e-3,
    max_iter: int = 30,
    tol: float = 1e-9,
    limit_px_per_rad: float = 0.0,
    q_target: np.ndarray | None = None,
) -> FitResult:
    """Fit qpos frame by frame to 2D keypoints.

    uv: (C, T, K, 2) pixels; valid: (C, T, K) bool, False where a camera does not see a
    keypoint. q0: (nq,) starting pose for frame 0; each later frame starts from the
    constant-velocity prediction from the frames before it.
    prior_px_per_rad: pixels of reprojection error equivalent to 1 rad of joint change
    from that prediction (weak: about 0.03 px per degree). Frame 0 has no previous frame:
    q0 is only its starting point, held by a 1000x weaker prior, so a wrong q0 does not
    bias the fit.
    limit_px_per_rad: soft joint limits; a limited hinge outside `model.jnt_range` costs
    this many pixels per radian beyond the limit (0: off).
    q_target: (T, nq) or None. When given, every frame starts from and is pulled toward
    q_target[t] (full prior weight, frame 0 included) instead of the constant-velocity
    prediction: the second pass of fit, smooth over time, refit (`fit_smooth_refit`).
    """
    C, T, K, _ = uv.shape
    d = mujoco.MjData(model)
    ids = [model.body(k.body).id for k in kps]
    loc = np.array([k.local for k in kps])
    joint_dofs = np.array(
        [model.jnt_dofadr[j] + i for j in range(model.njnt) if model.jnt_type[j] != 0
         for i in range({1: 3, 2: 1, 3: 1}[int(model.jnt_type[j])])]
    )  # fmt: skip
    nv = model.nv
    jp = np.zeros((3, nv))
    lim = [j for j in range(model.njnt) if model.jnt_type[j] == 3 and model.jnt_limited[j]]
    lim_q = np.array([model.jnt_qposadr[j] for j in lim], int)
    lim_d = np.array([model.jnt_dofadr[j] for j in lim], int)
    lim_lo, lim_hi = model.jnt_range[lim].T if lim else (np.zeros(0), np.zeros(0))

    def residual(q: np.ndarray, t: int, q_prev: np.ndarray):
        w = prior_px_per_rad if (t > 0 or q_target is not None) else 1e-3 * prior_px_per_rad
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        R = d.xmat[ids].reshape(-1, 3, 3)
        X = d.xpos[ids] + np.einsum("kij,kj->ki", R, loc)
        rows_r, rows_J = [], []
        jac = []
        for k in range(K):
            mujoco.mj_jac(model, d, jp, None, X[k], ids[k])
            jac.append(jp.copy())
        for c, cam in enumerate(cams):
            xc = X @ cam.R.T + cam.t
            for k in np.where(valid[c, t])[0]:
                x, y, z = xc[k]
                p = cam.f * np.array([x / z, y / z]) + np.array([cam.cx, cam.cy])
                dp = (cam.f / z) * np.array([[1.0, 0.0, -x / z], [0.0, 1.0, -y / z]])
                rows_r.append(p - uv[c, t, k])
                rows_J.append(dp @ cam.R @ jac[k])
        e = np.zeros(nv)
        mujoco.mj_differentiatePos(model, e, 1.0, q_prev, q)
        r = np.concatenate([np.concatenate(rows_r), w * e[joint_dofs]])
        Jp = np.zeros((len(joint_dofs), nv))
        Jp[np.arange(len(joint_dofs)), joint_dofs] = w
        J = np.vstack([np.vstack(rows_J), Jp])
        if limit_px_per_rad > 0 and len(lim):
            over = np.minimum(q[lim_q] - lim_lo, 0.0) + np.maximum(q[lim_q] - lim_hi, 0.0)
            Jl = np.zeros((len(lim), nv))
            Jl[np.arange(len(lim)), lim_d] = limit_px_per_rad * (over != 0)
            r = np.concatenate([r, limit_px_per_rad * over])
            J = np.vstack([J, Jl])
        return r, J, len(rows_r)

    def solve(q_start: np.ndarray, t: int, q_prev: np.ndarray):
        q = q_start.copy()
        r, J, n = residual(q, t, q_prev)
        cost, lam = float(r @ r), damping
        for _ in range(max_iter):
            g, H = J.T @ r, J.T @ J
            while True:
                floor = 1e-6 * np.trace(H) / nv + 1e-12
                dq = -np.linalg.solve(H + lam * np.diag(np.diag(H) + floor), g)
                q_new = q.copy()
                mujoco.mj_integratePos(model, q_new, dq, 1.0)
                r_new, J_new, n = residual(q_new, t, q_prev)
                if r_new @ r_new < cost:
                    q, r, J, cost = q_new, r_new, J_new, float(r_new @ r_new)
                    lam = max(lam / 10, 1e-12)
                    break
                lam *= 10
                if lam > 1e8:
                    return q, r, n
            if np.linalg.norm(dq) < tol:
                break
        return q, r, n

    qpos = np.zeros((T, model.nq))
    rms = np.zeros(T)
    q_pred = q0.copy()
    vel = np.zeros(nv)
    for t in range(T):
        if q_target is not None:
            q_pred = q_target[t]
        q, r, n = solve(q_pred, t, q_pred)
        qpos[t] = q
        rms[t] = float(np.sqrt(np.mean(r[: 2 * n] ** 2))) if n else np.nan
        if t > 0:
            mujoco.mj_differentiatePos(model, vel, 1.0, qpos[t - 1], q)
        q_pred = q.copy()
        mujoco.mj_integratePos(model, q_pred, vel, 1.0)  # constant-velocity prediction
    return FitResult(qpos, rms)


def joint_angle_error(model: mujoco.MjModel, qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """(T, n_joint_dofs) joint-angle differences (rad) between two qpos sequences (T, nq),
    root excluded."""
    joint_dofs = np.array(
        [model.jnt_dofadr[j] + i for j in range(model.njnt) if model.jnt_type[j] != 0
         for i in range({1: 3, 2: 1, 3: 1}[int(model.jnt_type[j])])]
    )  # fmt: skip
    e = np.zeros(model.nv)
    out = []
    for a, b in zip(qa, qb, strict=True):
        mujoco.mj_differentiatePos(model, e, 1.0, b, a)
        out.append(e[joint_dofs].copy())
    return np.array(out)


def joint_rotation_error(model: mujoco.MjModel, qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """(T, B) angle (rad) between the two poses' joint rotations, one column per body with
    a parent other than the world (child relative to parent). Independent of how a joint is
    parametrised: a three-hinge (Euler) joint can reach one rotation with different angle
    triples, which `joint_angle_error` would count as error."""
    bodies = [b for b in range(1, model.nbody) if model.body_parentid[b] != 0]
    da, db = mujoco.MjData(model), mujoco.MjData(model)
    out = np.zeros((len(qa), len(bodies)))
    for t, (a, b) in enumerate(zip(qa, qb, strict=True)):
        da.qpos[:], db.qpos[:] = a, b
        mujoco.mj_kinematics(model, da)
        mujoco.mj_kinematics(model, db)
        for k, body in enumerate(bodies):
            p = model.body_parentid[body]
            ra = da.xmat[p].reshape(3, 3).T @ da.xmat[body].reshape(3, 3)
            rb = db.xmat[p].reshape(3, 3).T @ db.xmat[body].reshape(3, 3)
            c = (np.trace(ra.T @ rb) - 1.0) / 2.0
            out[t, k] = np.arccos(np.clip(c, -1.0, 1.0))
    return out


def smooth_qpos(
    model: mujoco.MjModel, qpos: np.ndarray, rate_hz: float, cutoff_hz: float
) -> np.ndarray:
    """Zero-phase low-pass of a pose trajectory (T, nq): each frame's offset from frame 0
    (tangent space, so ball and free joints are handled), filtered, then re-applied."""
    from scipy.signal import butter, filtfilt

    T, nv = len(qpos), model.nv
    d = np.zeros((T, nv))
    for t in range(T):
        mujoco.mj_differentiatePos(model, d[t], 1.0, qpos[0], qpos[t])
    b, a = butter(2, cutoff_hz / (rate_hz / 2))
    d = filtfilt(b, a, d, axis=0)
    out = np.zeros_like(qpos)
    for t in range(T):
        out[t] = qpos[0]
        mujoco.mj_integratePos(model, out[t], d[t], 1.0)
    return out


def fit_smooth_refit(
    model: mujoco.MjModel, cams: list[Camera], kps: list[Keypoint], uv: np.ndarray,
    valid: np.ndarray, q0: np.ndarray, rate_hz: float, cutoff_hz: float = 12.0,
    passes: int = 2, prior_px_per_rad: float = 20.0, limit_px_per_rad: float = 200.0,
) -> FitResult:  # fmt: skip
    """Frame-by-frame fit, then `passes` rounds of: smooth the joint trajectories over time
    (`smooth_qpos`), refit every frame pulled toward the smoothed motion. Noise in one frame
    is averaged with its neighbours instead of flipping a joint into a different pose that
    projects almost the same."""
    res = fit_multiview(model, cams, kps, uv, valid, q0, prior_px_per_rad=prior_px_per_rad,
                        limit_px_per_rad=limit_px_per_rad)  # fmt: skip
    for _ in range(passes):
        target = smooth_qpos(model, res.qpos, rate_hz, cutoff_hz)
        res = fit_multiview(model, cams, kps, uv, valid, q0, prior_px_per_rad=prior_px_per_rad,
                            limit_px_per_rad=limit_px_per_rad, q_target=target)  # fmt: skip
    return res
