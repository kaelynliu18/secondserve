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
    robust_px: float = 0.0,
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
    robust_px: Cauchy loss scale per keypoint view, pixels (0: plain least squares). A wild
    detection then pulls with a weight that fades, instead of flipping a joint.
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
        if robust_px > 0 and rows_r:  # IRLS: rows scaled by sqrt of the Cauchy weight
            e2 = np.array([v @ v for v in rows_r])
            w_k = np.sqrt(1.0 / (1.0 + e2 / robust_px**2))
            rows_r = [v * wk for v, wk in zip(rows_r, w_k, strict=True)]
            rows_J = [m_ * wk for m_, wk in zip(rows_J, w_k, strict=True)]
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


def _frame_rows(model, d, cams, ids, loc, uv_t, valid_t, q, jp, out=None):
    """Reprojection residuals (2n,) pixels and their Jacobian (2n, nv) for one frame, plus
    the keypoint-view each row pair belongs to, (n,) indices into a flattened (C, K). If
    `out` is a dict, the keypoints' world positions (K, 3) and Jacobians (K, 3, nv) go in it
    as "X" and "jac"."""
    d.qpos[:] = q
    mujoco.mj_kinematics(model, d)
    mujoco.mj_comPos(model, d)
    K = len(ids)
    R = d.xmat[ids].reshape(-1, 3, 3)
    X = d.xpos[ids] + np.einsum("kij,kj->ki", R, loc)
    jac = np.zeros((K, 3, model.nv))
    for k in range(K):
        mujoco.mj_jac(model, d, jp, None, X[k], ids[k])
        jac[k] = jp
    if out is not None:
        out["X"], out["jac"] = X, jac
    rs, Js, which = [], [], []
    for c, cam in enumerate(cams):
        xc = X @ cam.R.T + cam.t
        for k in np.where(valid_t[c])[0]:
            x, y, z = xc[k]
            p = cam.f * np.array([x / z, y / z]) + np.array([cam.cx, cam.cy])
            dp = (cam.f / z) * np.array([[1.0, 0.0, -x / z], [0.0, 1.0, -y / z]])
            rs.append(p - uv_t[c, k])
            Js.append(dp @ cam.R @ jac[k])
            which.append(c * K + k)
    if not rs:
        return np.zeros(0), np.zeros((0, model.nv)), np.zeros(0, int)
    return np.concatenate(rs), np.vstack(Js), np.array(which)


def _physics_rows(model, d, q, ph, build, rows, cols, vals, rhs, total, row):
    """Ground-force feasibility residuals for fit_batch (see its `physics` argument)."""
    T, nv = q.shape[0], model.nv
    t_sec = np.asarray(ph["t"], float)
    w, mu = float(ph["px"]), float(ph.get("mu", 0.8))
    fmax, air = float(ph.get("fmax", 4 * 9.81)), float(ph.get("air_m", 0.03))
    soles = list(ph.get("soles", []))
    rad = model.geom_size[soles, 0] if soles else np.zeros(0)
    com, Jc, low = np.zeros((T, 3)), np.zeros((T, 3, nv)), np.zeros(T)
    jc = np.zeros((3, nv))
    for k in range(T):
        d.qpos[:] = q[k]
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        com[k] = d.subtree_com[1]
        mujoco.mj_jacSubtreeCom(model, d, jc, 1)
        Jc[k] = jc
        low[k] = float(np.min(d.geom_xpos[soles, 2] - rad)) if soles else 0.0
    ez = np.array([0.0, 0.0, 1.0])
    # acceleration over about `span_s` either side: over one 4 ms frame (240 fps) a 1 mm
    # wobble of the centre of mass reads as 23 g, so the stencil must be wider than the noise
    span = float(ph.get("span_s", 0.04))
    s_ = max(1, int(round(span / float(np.median(np.diff(t_sec))))))
    for k in range(s_, T - s_):
        h1, h2 = t_sec[k] - t_sec[k - s_], t_sec[k + s_] - t_sec[k]
        coef = (2 / (h1 * (h1 + h2)), -2 / (h1 * h2), 2 / (h2 * (h1 + h2)))
        f = coef[0] * com[k - s_] + coef[1] * com[k] + coef[2] * com[k + s_] + 9.81 * ez
        terms = []  # (residual m/s^2, gradient of the residual with respect to f)
        if low[k] > air:
            terms += [(f[i], np.eye(3)[i]) for i in range(3)]
        else:
            if f[2] < 0:
                terms.append((f[2], ez))
            if f[2] > fmax:
                terms.append((f[2] - fmax, ez))
            hz = float(np.hypot(f[0], f[1]))
            if hz > mu * max(f[2], 0.0) and hz > 1e-9:
                g_ = np.array([f[0] / hz, f[1] / hz, -mu if f[2] > 0 else 0.0])
                terms.append((hz - mu * max(f[2], 0.0), g_))
        for r_, g_ in terms:
            total += float((w * r_) ** 2)
            if build:
                for i, cf in zip((k - s_, k, k + s_), coef, strict=True):
                    jr = w * cf * (g_ @ Jc[i])
                    nz = np.nonzero(jr)[0]
                    rows.append(np.full(len(nz), row))
                    cols.append(i * nv + nz)
                    vals.append(jr[nz])
                rhs.append(np.array([w * r_]))
                row += 1
    return total, row


def fit_batch(
    model: mujoco.MjModel, cams: list[Camera], kps: list[Keypoint], uv: np.ndarray,
    valid: np.ndarray, q_init: np.ndarray, smooth_px: float = 50.0, robust_px: float = 10.0,
    limit_px_per_rad: float = 200.0, iters: int = 20, damping: float = 1e-2,
    floor: tuple[np.ndarray, np.ndarray] | None = None, floor_px_per_m: float = 0.0,
    q_prior: np.ndarray | None = None, prior_px_per_rad: float = 0.0,
    prior_root_px_per_m: float = 0.0,
    physics: dict | None = None,
) -> FitResult:  # fmt: skip
    """Fit the whole motion at once (bundle-adjustment style), starting from q_init (T, nq).

    physics (off by default): the motion must be one a body can produce. From the centre of
    mass's acceleration (second difference over the frame times), the ground force per unit
    mass it needs is f = a + g_up. With no sole on the floor (lowest sole point higher than
    `air_m`), f must be zero (only gravity acts in the air); on the floor the feet can push but
    not pull (f_z >= 0), at most `fmax` (m/s^2, default 4 g), and sideways only within
    friction (|f_xy| <= mu f_z). Violations cost `px` pixels per m/s^2. Keys: t (T,) frame
    times in s (required), px, mu (0.8), fmax, air_m (0.03), soles (sole sphere geom ids),
    span_s (0.04: half-width of the acceleration stencil).

    Optional single-camera aids (off by default):
    floor = (planted (T, K) bool, height (K,) m): a planted keypoint's height is pulled to its
    height when standing (z = 0 is the floor), and no keypoint may go below the floor; weight
    `floor_px_per_m` pixels of cost per metre. q_prior (T, nq): a weak pull of the joint angles
    (not the root) toward a prior motion, `prior_px_per_rad` pixels per radian; with
    `prior_root_px_per_m` > 0 the root is pulled too (position in px per metre, orientation
    at `prior_px_per_rad`), as when the prior is a physics twin's motion.

    Cost = robust reprojection error (Cauchy, scale `robust_px` pixels per keypoint view: a
    wild detection's pull fades instead of growing) + `smooth_px` x each dof's acceleration
    (second difference between frames, rad or m per frame^2) + soft joint limits. Sparse
    Gauss-Newton with Levenberg damping on per-frame tangent steps; the cost is evaluated
    exactly, so the linearised acceleration term only steers the steps. uv: (C, T, K, 2)
    pixels, valid: (C, T, K)."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    C, T, K, _ = uv.shape
    nv = model.nv
    d = mujoco.MjData(model)
    ids = [model.body(k.body).id for k in kps]
    loc = np.array([k.local for k in kps])
    jp = np.zeros((3, nv))
    lim = [j for j in range(model.njnt) if model.jnt_type[j] == 3 and model.jnt_limited[j]]
    lim_q = np.array([model.jnt_qposadr[j] for j in lim], int)
    lim_d = np.array([model.jnt_dofadr[j] for j in lim], int)
    lim_lo, lim_hi = model.jnt_range[lim].T if lim else (np.zeros(0), np.zeros(0))
    q = q_init.copy()

    def accel(q):
        v = np.zeros((T - 1, nv))
        for t in range(T - 1):
            mujoco.mj_differentiatePos(model, v[t], 1.0, q[t], q[t + 1])
        return v[1:] - v[:-1]  # (T-2, nv), centred on frames 1..T-2

    def cost_and_system(q, build: bool):
        rows, cols, vals, rhs = [], [], [], []
        total = 0.0
        row = 0
        for t in range(T):
            fr = {}
            r, J, which = _frame_rows(model, d, cams, ids, loc, uv[:, t], valid[:, t], q[t], jp,
                                      fr)  # fmt: skip
            if floor is not None and floor_px_per_m > 0:
                planted, h0 = floor
                z = fr["X"][:, 2]
                on = planted[t]
                fr_r = np.where(on, z - h0, np.minimum(z, 0.0))  # planted: at h0; else not below
                act = np.nonzero(on | (z < 0))[0]
                total += float(np.sum((floor_px_per_m * fr_r[act]) ** 2))
                if build and len(act):
                    Jz = floor_px_per_m * fr["jac"][act, 2, :]
                    nz = np.nonzero(Jz)
                    rows.append(row + nz[0])
                    cols.append(t * nv + nz[1])
                    vals.append(Jz[nz])
                    rhs.append(floor_px_per_m * fr_r[act])
                    row += len(act)
            if q_prior is not None and prior_px_per_rad > 0:
                dv = np.zeros(nv)
                mujoco.mj_differentiatePos(model, dv, 1.0, q_prior[t], q[t])
                wv = np.full(nv, prior_px_per_rad)
                wv[:3] = prior_root_px_per_m
                if prior_root_px_per_m <= 0:
                    wv[:6] = 0.0
                use = np.nonzero(wv)[0]
                pr = wv[use] * dv[use]
                total += float(np.sum(pr**2))
                if build:
                    rows.append(row + np.arange(len(use)))
                    cols.append(t * nv + use)
                    vals.append(wv[use])
                    rhs.append(pr)
                    row += len(use)
            if len(r):
                e2 = r[0::2] ** 2 + r[1::2] ** 2
                total += float(np.sum(robust_px**2 * np.log1p(e2 / robust_px**2)))
                if build:
                    w = np.repeat(np.sqrt(1.0 / (1.0 + e2 / robust_px**2)), 2)  # IRLS weights
                    Jw, rw = J * w[:, None], r * w
                    nz = np.nonzero(Jw)
                    rows.append(row + nz[0])
                    cols.append(t * nv + nz[1])
                    vals.append(Jw[nz])
                    rhs.append(rw)
                    row += len(r)
            if len(lim):
                over = np.minimum(q[t, lim_q] - lim_lo, 0.0) + np.maximum(q[t, lim_q] - lim_hi, 0.0)
                total += float(np.sum((limit_px_per_rad * over) ** 2))
                if build:
                    hit = np.nonzero(over)[0]
                    rows.append(row + np.arange(len(hit)))
                    cols.append(t * nv + lim_d[hit])
                    vals.append(np.full(len(hit), limit_px_per_rad))
                    rhs.append(limit_px_per_rad * over[hit])
                    row += len(hit)
        if physics is not None and physics.get("px", 0.0) > 0:
            total, row = _physics_rows(model, d, q, physics, build, rows, cols, vals, rhs,
                                       total, row)  # fmt: skip
        a = accel(q)
        total += float(np.sum((smooth_px * a) ** 2))
        if not build:
            return total, None, None
        for t in range(1, T - 1):
            for i, coef in ((t - 1, 1.0), (t, -2.0), (t + 1, 1.0)):
                rows.append(row + np.arange(nv))
                cols.append(i * nv + np.arange(nv))
                vals.append(np.full(nv, smooth_px * coef))
            rhs.append(smooth_px * a[t - 1])
            row += nv
        A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                              shape=(row, T * nv))  # fmt: skip
        return total, A, np.concatenate(rhs)

    cost, A, b = cost_and_system(q, True)
    lam = damping
    for _ in range(iters):
        N = (A.T @ A).tocsc()
        g = A.T @ b
        diag = N.diagonal()
        while True:
            step = -spsolve(N + sparse.diags(lam * (diag + 1e-9)), g).reshape(T, nv)
            q_new = q.copy()
            for t in range(T):
                mujoco.mj_integratePos(model, q_new[t], step[t], 1.0)
            new_cost, _, _ = cost_and_system(q_new, False)
            if new_cost < cost:
                q, cost = q_new, new_cost
                lam = max(lam / 3, 1e-6)
                break
            lam *= 4
            if lam > 1e6:
                break
        if lam > 1e6 or np.abs(step).max() < 1e-7:
            break
        cost, A, b = cost_and_system(q, True)
    rms = np.zeros(T)
    for t in range(T):
        r, _, _ = _frame_rows(model, d, cams, ids, loc, uv[:, t], valid[:, t], q[t], jp)
        rms[t] = float(np.sqrt(np.mean(r**2))) if len(r) else np.nan
    return FitResult(q, rms)
