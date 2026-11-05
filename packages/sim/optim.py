"""Direct trajectory optimisation of a tracking clip (decision 016).

Instead of a learned policy, each window of the clip gets open-loop corrections to the
computed-torque controller's joint targets: one smooth curve per actuated joint, linear
between `knots` evenly spaced control points, in policy action units (x `action_scale` rad).
Separable CMA-ES tunes them to minimise joint-angle error against the recording, plus a
pelvis-position term and a penalty for falling. Optional terms (off by default) make the
twin move like the recording rather than only pass through its poses: joint-velocity error,
foot-position error (feet planted where the recording plants them), foot slip (horizontal
foot speed while the recording's foot is planted), sole contact (a sole point the recording
has on the floor may not hover above it) and the step-to-step change in the actions (no
chattering targets). Windows overlap: each starts from the state
the previous window's best solution reached after `step_s`, so the stitched rollout is one
continuous simulation with no resets and no helper.

The candidates of one CMA-ES generation are independent, so with `workers` > 1 they run in
separate processes, each with its own copy of the environment (built by a picklable
`make_env`). Every rollout starts from an explicit state, so results do not depend on which
process ran it.

All times in seconds, angles in radians, world frame (z up, metres).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.sim.env import TrackingEnv


@dataclass
class OptimConfig:
    window_s: float = 0.3
    step_s: float = 0.2  # committed part of each window; the rest is look-ahead
    knots: int = 5
    pop: int = 24
    gens: int = 300
    sigma0: float = 0.3
    seed: int = 0
    pelvis_weight: float = 10.0  # per m^2 of pelvis position error, against rad^2 of joints
    fall_weight: float = 5.0  # x (1 - share of the window completed)^2
    vel_weight: float = 0.0  # per (rad/s)^2 of joint-velocity error
    foot_weight: float = 0.0  # per m^2 of foot position error (both feet)
    smooth_weight: float = 0.0  # per (action unit / s)^2 of action change
    slip_weight: float = 0.0  # per (m/s)^2 of foot slip while the recording's foot is planted
    sole_weight: float = 0.0  # per m^2 of hover, summed over the recording's grounded soles
    # per rad^2 of pelvis orientation error. Joint angles are relative to the parent, so
    # without it the whole body could face the wrong way at no cost: the serve twin reached
    # contact with the hips 40 degrees under-rotated (2026-10-16).
    pelvis_rot_weight: float = 0.0
    # per m^2 of upper-body position error (shoulders, elbows, wrists, racket grip, head;
    # body origins relative to the pelvis, as in root-relative MPJPE). Joint-angle error
    # weighs every joint alike, so a trunk tilt that moves the whole arm cost no more than a
    # wrist: the one-camera twin under-copied the trunk tilt by 8-20 deg in the drive and its
    # hitting hand ended about 30 cm off the video (2026-10-19).
    upper_weight: float = 0.0
    # What-ifs (decision 023): reward racket-head speed at contact, as a share of `speed_ref`
    # (m/s), in any window that reaches `contact_t` (s). 0.01 is worth 0.01 rad^2 of joints.
    speed_weight: float = 0.0
    contact_t: float | None = None
    speed_ref: float = 1.0
    workers: int = 1  # processes evaluating a generation's candidates in parallel


# Bodies whose origins (shoulder, elbow, wrist, racket grip, neck) the upper-body term scores.
UPPER_BODIES = ("thorax", "head", "r_upper_arm", "r_forearm", "r_hand", "racket",
                "l_upper_arm", "l_forearm", "l_hand")  # fmt: skip

# The recording's foot counts as planted when its origin (the ankle) is below this height
# (m) and slower than this speed (m/s); Bath standing ankles sit 6-11 cm up.
PLANTED_Z, PLANTED_SPEED = 0.13, 0.3
# A sole sphere counts as on the floor in the recording within this height (m).
SOLE_ON_FLOOR = 0.01


def sep_cma_es(
    f: Callable[[np.ndarray], float], x0: np.ndarray, sigma0: float, pop: int, gens: int,
    rng: np.random.Generator, log: Callable[[int, float, float], None] | None = None,
    f_batch: Callable[[np.ndarray], Sequence[float]] | None = None,
) -> tuple[np.ndarray, float, list[float]]:  # fmt: skip
    """Minimise f with separable (diagonal) CMA-ES (Ros and Hansen 2008). Returns the best
    point seen, its value and the per-generation best values. x0 is always evaluated, so the
    result is never worse than the start. f_batch: optional (pop, n) -> (pop,) evaluation of
    a whole generation (for example in parallel); it must agree with f."""
    n = len(x0)
    mu = pop // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w**2)
    cs = (mueff + 2) / (n + mueff + 5)
    ds = 1 + 2 * max(0.0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    cc = 4 / (n + 4)
    c1 = 2 / ((n + 1.3) ** 2 + mueff) * (n + 2) / 3
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff) * (n + 2) / 3)
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, sigma, d = x0.astype(float).copy(), sigma0, np.ones(n)
    ps, pc = np.zeros(n), np.zeros(n)
    best_x, best_f = m.copy(), float(f(m))
    hist = []
    for g in range(gens):
        z = rng.standard_normal((pop, n))
        xs = m + sigma * d * z
        fs = np.array(f_batch(xs) if f_batch is not None else [f(x) for x in xs], dtype=float)
        order = np.argsort(fs)
        if fs[order[0]] < best_f:
            best_x, best_f = xs[order[0]].copy(), float(fs[order[0]])
        zw = w @ z[order[:mu]]
        m = m + sigma * d * zw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * zw
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * d * zw
        d2 = (1 - c1 - cmu) * d**2 + c1 * pc**2 + cmu * (w @ (d * z[order[:mu]]) ** 2)
        d = np.sqrt(np.maximum(d2, 1e-12))
        sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1))
        hist.append(best_f)
        if log is not None:
            log(g, best_f, sigma)
    return best_x, best_f, hist


def actions(x: np.ndarray, n_act: int, knots: int, n_steps: int) -> np.ndarray:
    """(n_steps, n_act) policy actions, linear between `knots` control points per joint."""
    w = x.reshape(n_act, knots)
    s = np.linspace(0.0, 1.0, n_steps)
    k = np.linspace(0.0, 1.0, knots)
    return np.stack([np.interp(s, k, w[j]) for j in range(n_act)], axis=1)


def set_state(env: TrackingEnv, t: float, qpos: np.ndarray, qvel: np.ndarray) -> None:
    """Put `env` at time `t` in state (qpos, qvel); helper stays at its current level."""
    env.reset(start_frame=min(int(round(t * env.ref.rate_hz)), len(env.ref.qpos) - 1))
    env.time = t
    env.d.qpos[:], env.d.qvel[:] = qpos, qvel
    mujoco.mj_forward(env.m, env.d)


def upper_mse(xpos: np.ndarray, xpos_ref: np.ndarray, ids: list[int], pelvis: int) -> float:
    """Mean squared distance (m^2) between the bodies `ids` of two poses, each measured from
    its own pelvis. xpos, xpos_ref: (nbody, 3) world frame, metres. 0 when ids is empty."""
    if not ids:
        return 0.0
    d = (xpos[ids] - xpos[pelvis]) - (xpos_ref[ids] - xpos_ref[pelvis])
    return float(np.mean(np.sum(d**2, axis=1)))


def rollout(
    env: TrackingEnv, t0: float, q0: np.ndarray, v0: np.ndarray, acts: np.ndarray,
    racket_speed: bool = False,
) -> dict:  # fmt: skip
    """Run `acts` from state (q0, v0) at t0. Returns times, qpos, qvel (one row per control
    step completed), per-step joint MSE (rad^2), pelvis error (m), joint-velocity MSE
    ((rad/s)^2), mean squared foot position error (m^2), squared horizontal foot speed summed
    over the feet the recording has planted ((m/s)^2), squared hover (m^2) summed over the
    sole spheres the recording has on the floor, mean squared upper-body position error
    relative to the pelvis (m^2; UPPER_BODIES that exist), and whether it fell. With
    `racket_speed`, also the racket head's speed per step (m/s; "racket_head" end point)."""
    set_state(env, t0, q0, v0)
    ts, qs, vs, jerr, perr, verr, ferr, slip, rerr = [], [], [], [], [], [], [], [], []
    feet = [env.m.body(b).id for b in ("l_foot", "r_foot")]
    names = {env.m.body(i).name for i in range(env.m.nbody)}
    upper = [env.m.body(b).id for b in UPPER_BODIES if b in names]
    pelvis = env.m.body("pelvis").id
    uerr = []
    rd = mujoco.MjData(env.m)
    prev = prev_r = None
    fl = env.m.geom("floor").id
    soles = [g for g in range(env.m.ngeom) if env.m.geom_bodyid[g] in feet
             and env.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]  # fmt: skip
    rad = env.m.geom_size[soles, 0]
    hover = []
    speeds = []
    if racket_speed:
        head_body, head_local = env.end_points["racket_head"]
        head = env.m.body(head_body).id
        jacp = np.zeros((3, env.m.nv))
    fell = False
    for a in acts:
        _, _, done, info = env.step(a)
        if info.get("unstable"):
            fell = True
            break
        q_r, v_r = env._ref_state(env.time)
        e = np.zeros(env.m.nv)
        mujoco.mj_differentiatePos(env.m, e, 1.0, env.d.qpos, q_r)
        ts.append(env.time)
        if racket_speed:
            point = env.d.xpos[head] + env.d.xmat[head].reshape(3, 3) @ head_local
            mujoco.mj_jac(env.m, env.d, jacp, None, point, head)
            speeds.append(float(np.linalg.norm(jacp @ env.d.qvel)))
        qs.append(env.d.qpos.copy())
        vs.append(env.d.qvel.copy())
        jerr.append(float(np.mean(e[env.joint_dofs] ** 2)))
        perr.append(float(np.linalg.norm(env.d.qpos[:3] - q_r[:3])))
        rerr.append(float(np.sum(e[3:6] ** 2)))  # free joint: dofs 3-5 are the rotation
        verr.append(float(np.mean((env.d.qvel[env.joint_dofs] - v_r[env.joint_dofs]) ** 2)))
        rd.qpos[:] = q_r
        mujoco.mj_kinematics(env.m, rd)
        ferr.append(float(np.mean(np.sum((env.d.xpos[feet] - rd.xpos[feet]) ** 2, axis=1))))
        uerr.append(upper_mse(env.d.xpos, rd.xpos, upper, pelvis))
        cur, cur_r = env.d.xpos[feet].copy(), rd.xpos[feet].copy()
        if prev is None:
            slip.append(0.0)
        else:
            sp = np.linalg.norm(cur[:, :2] - prev[:, :2], axis=1) / env.ctrl_dt
            sp_r = np.linalg.norm(cur_r - prev_r, axis=1) / env.ctrl_dt
            planted = (cur_r[:, 2] < PLANTED_Z) & (sp_r < PLANTED_SPEED)
            slip.append(float(np.sum(sp[planted] ** 2)))
        prev, prev_r = cur, cur_r
        n, p0 = env.d.geom_xmat[fl].reshape(3, 3)[:, 2], env.d.geom_xpos[fl]
        h = (env.d.geom_xpos[soles] - p0) @ n - rad
        h_r = (rd.geom_xpos[soles] - p0) @ n - rad
        hover.append(float(np.sum(np.maximum(h, 0.0)[h_r < SOLE_ON_FLOOR] ** 2)))
        if done:
            fell = bool(info.get("terminated"))
            break
    return {"t": np.array(ts), "qpos": np.array(qs), "qvel": np.array(vs),
            "joint_mse": np.array(jerr), "pelvis_err": np.array(perr),
            "vel_mse": np.array(verr), "foot_mse": np.array(ferr), "slip": np.array(slip),
            "hover": np.array(hover), "pelvis_rot": np.array(rerr), "upper_mse": np.array(uerr),
            "racket_speed": np.array(speeds), "fell": fell}  # fmt: skip


def fine_replay(
    env: TrackingEnv, window: dict, knots: int, t_lo: float, t_hi: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Replay one optimised window (an entry of `optimise_clip`'s "windows") and return the
    physics-step states between t_lo and t_hi: t (N,) s, qpos (N, nq), qvel (N, nv). Used where
    the control rate is too coarse, such as racket speed at ball contact."""
    acts = actions(np.asarray(window["x"]), env.n_act, knots, window["n_steps"])
    env.substep_log = []
    try:
        rollout(env, window["t0"], np.asarray(window["q0"]), np.asarray(window["v0"]), acts)
        log = [s for s in env.substep_log if t_lo - 1e-9 <= s[0] <= t_hi + 1e-9]
    finally:
        env.substep_log = None
    return (np.array([s[0] for s in log]), np.array([s[1] for s in log]),
            np.array([s[2] for s in log]))  # fmt: skip


def window_cost(
    out: dict, n_steps: int, cfg: OptimConfig, acts: np.ndarray | None = None,
    ctrl_dt: float = 1.0,
) -> float:  # fmt: skip
    """Tracking cost of one window rollout; acts (n_steps, n_act) for the smoothness term."""
    done = len(out["joint_mse"]) / n_steps
    if not len(out["joint_mse"]):
        return 1.0 + cfg.fall_weight
    track = np.mean(out["joint_mse"]) + cfg.pelvis_weight * np.mean(out["pelvis_err"] ** 2)
    if cfg.vel_weight:
        track += cfg.vel_weight * np.mean(out["vel_mse"])
    if cfg.foot_weight:
        track += cfg.foot_weight * np.mean(out["foot_mse"])
    if cfg.slip_weight:
        track += cfg.slip_weight * np.mean(out["slip"])
    if cfg.pelvis_rot_weight:
        track += cfg.pelvis_rot_weight * np.mean(out["pelvis_rot"])
    if cfg.sole_weight:
        track += cfg.sole_weight * np.mean(out["hover"])
    if cfg.upper_weight:
        track += cfg.upper_weight * np.mean(out["upper_mse"])
    if cfg.smooth_weight and acts is not None and len(acts) > 1:
        track += cfg.smooth_weight * np.mean((np.diff(acts, axis=0) / ctrl_dt) ** 2)
    if cfg.speed_weight:
        near = np.abs(out["t"] - cfg.contact_t) <= 1.5 * ctrl_dt
        if near.any():
            track -= cfg.speed_weight * out["racket_speed"][near].max() / cfg.speed_ref
    return float(track + cfg.fall_weight * (1.0 - done) ** 2)


_WORKER_ENV: TrackingEnv | None = None


def _init_worker(make_env: Callable[[], TrackingEnv]) -> None:
    global _WORKER_ENV
    _WORKER_ENV = make_env()


def _worker_cost(args: tuple) -> float:
    x, t0, q0, v0, n_steps, cfg = args
    env = _WORKER_ENV
    acts = actions(x, env.n_act, cfg.knots, n_steps)
    out = rollout(env, t0, q0, v0, acts, cfg.speed_weight > 0)
    return window_cost(out, n_steps, cfg, acts, env.ctrl_dt)


def optimise_clip(
    env: TrackingEnv, cfg: OptimConfig, t_start: float = 0.0, t_end: float | None = None,
    log: Callable[[str], None] = print, make_env: Callable[[], TrackingEnv] | None = None,
) -> dict:  # fmt: skip
    """Optimise the clip window by window from the recorded state at `t_start`. Returns the
    stitched rollout (t, qpos, qvel, joint_mse, pelvis_err), per-window solutions and costs,
    and whether and when it fell. With cfg.workers > 1, `make_env` (picklable, building an
    environment identical to `env`) gives each worker process its own copy."""
    if cfg.workers > 1:
        if make_env is None:
            raise ValueError("workers > 1 needs make_env")
        with ProcessPoolExecutor(cfg.workers, initializer=_init_worker,
                                 initargs=(make_env,)) as pool:  # fmt: skip
            return _optimise(env, cfg, t_start, t_end, log, pool)
    return _optimise(env, cfg, t_start, t_end, log, None)


def _optimise(
    env: TrackingEnv, cfg: OptimConfig, t_start: float, t_end: float | None,
    log: Callable[[str], None], pool: ProcessPoolExecutor | None,
) -> dict:  # fmt: skip
    t_end = env.ref.duration - env.ctrl_dt if t_end is None else t_end
    rng = np.random.default_rng(cfg.seed)
    q0, v0 = env._ref_state(t_start)
    t0 = t_start
    parts, sols = [], []
    while t0 < t_end - 1e-9:
        win = min(cfg.window_s, t_end - t0)
        n_steps = max(1, int(round(win / env.ctrl_dt)))
        last = t0 + cfg.step_s >= t_end - 1e-9
        n_keep = n_steps if last else max(1, int(round(cfg.step_s / env.ctrl_dt)))

        def f(x: np.ndarray, t0=t0, q0=q0, v0=v0, n_steps=n_steps) -> float:
            acts = actions(x, env.n_act, cfg.knots, n_steps)
            out = rollout(env, t0, q0, v0, acts, cfg.speed_weight > 0)
            return window_cost(out, n_steps, cfg, acts, env.ctrl_dt)

        batch = None
        if pool is not None:

            def batch(xs, t0=t0, q0=q0, v0=v0, n_steps=n_steps):
                jobs = [(x, t0, q0, v0, n_steps, cfg) for x in xs]
                return list(pool.map(_worker_cost, jobs))

        x0 = np.zeros(env.n_act * cfg.knots)
        f0 = f(x0)
        x, fx, _ = sep_cma_es(f, x0, cfg.sigma0, cfg.pop, cfg.gens, rng, f_batch=batch)
        out = rollout(env, t0, q0, v0, actions(x, env.n_act, cfg.knots, n_steps))
        keep = {k: (v[:n_keep] if isinstance(v, np.ndarray) else v) for k, v in out.items()}
        parts.append(keep)
        sols.append({"t0": t0, "q0": q0, "v0": v0, "n_steps": n_steps, "x": x, "cost": fx,
                     "cost_zero": f0})  # fmt: skip
        err = np.degrees(np.sqrt(np.mean(keep["joint_mse"]))) if len(keep["joint_mse"]) else np.nan
        log(f"window {t0:.3f}-{t0 + win:.3f} s: cost {f0:.4f} -> {fx:.4f}, "
            f"joint error {err:.1f} deg over the kept part")  # fmt: skip
        if len(keep["t"]) < n_keep:
            break  # fell inside the kept part: stop here
        t0, q0, v0 = keep["t"][-1], keep["qpos"][-1], keep["qvel"][-1]
    keys = ("t", "qpos", "qvel", "joint_mse", "pelvis_err")
    joined = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    joined["fell"] = bool(len(joined["t"]) == 0 or joined["t"][-1] < t_end - 2 * env.ctrl_dt)
    joined["windows"] = sols
    return joined
