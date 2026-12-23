"""Track one public clip by direct optimisation (decision 016): no learned policy, no helper.

Usage:
    uv run python scripts/optimise_clip.py --clip bath:39 --gens 2 --start 0.70 --end 0.75
    uv run python scripts/optimise_clip.py --clip bath:39 --env stance_kappa=16 ...

Writes runs/optim/<clip>_<tag>/ (not in git): result.npz (t, qpos, joint_mse, pelvis_err),
meta.json (settings, per-window costs, summary). Summary: share of the window completed,
joint-angle error (deg) overall and by thirds, kinetic-chain timing (time of peak angular
speed of pelvis, thorax, upper arm, forearm, hand on the hitting side, simulated vs recorded,
within 0.3 s before contact to 0.1 s after) and racket-head (or ball-hand) speed at contact
(joint velocities through the body Jacobian at the physics step, from replaying the window
that covers contact; result.npz keeps those states as contact_t/qpos/qvel).
A stick-figure clip goes to media/ with --gif.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.plots import animate_stick  # noqa: E402
from secondserve.results import git_state  # noqa: E402
from secondserve.sim.clips import (
    ground_reference,  # noqa: E402
    load_clip,  # noqa: E402
)
from secondserve.sim.env import (  # noqa: E402
    EnvConfig,
    TrackingEnv,
    parse_env,  # noqa: E402
)
from secondserve.sim.hit import racket_at_contact  # noqa: E402
from secondserve.sim.optim import OptimConfig, fine_replay, optimise_clip  # noqa: E402
from secondserve.whatif.levers import apply_lever  # noqa: E402

CHAIN = ("pelvis", "thorax", "{s}_upper_arm", "{s}_forearm", "{s}_hand")


def build_env(
    clip_spec: str, ground_ref: bool, env_kw: dict, seed: int, lever: str = "",
    lever_start_s: float = 0.0,
) -> TrackingEnv:  # fmt: skip
    """The tracking environment for a clip spec; module-level so worker processes can
    rebuild it (see OptimConfig.workers). A `lever` (`whatif.levers`) goes on after strength
    is set, measured from `lever_start_s`."""
    clip = load_clip(clip_spec)
    if ground_ref:  # tracking target only; the joint angles are the recording's
        clip = replace(clip, ref=ground_reference(clip.sim, clip.ref))
    env = TrackingEnv(clip.sim, clip.ref, clip.end_points, config=EnvConfig(**env_kw), seed=seed)
    if lever:
        start = int(round(lever_start_s * clip.ref.rate_hz))
        apply_lever(env.m, clip.ref.qpos, lever, start, clip.contact_frame)
    return env


def contact_states(env, clip, res: dict, knots: int) -> dict | None:
    """Physics-step states (t, qpos, qvel) within 20 ms of contact, from replaying the
    windows whose committed part covers that span, or None if the run did not get there.
    Each window is replayed only over its committed part (up to the next window's start):
    past that is look-ahead, which the next window replaced. Picking the window that starts
    before the span replayed look-ahead whenever a window boundary fell inside it, and the
    check below rightly failed (2026-10-16). Checks the replay reproduces the saved
    control-step states."""
    tc = clip.contact_frame / clip.ref.rate_hz
    t = res["t"]
    lo, hi = tc - 0.02, tc + 0.02
    if not len(t) or t[-1] < hi:
        return None
    wins = res["windows"]
    parts = []
    for i, w in enumerate(wins):
        end = wins[i + 1]["t0"] if i + 1 < len(wins) else t[-1]
        a, b = max(lo, w["t0"]), min(hi, end)
        if a > b:
            continue
        tf, qf, vf = fine_replay(env, w, knots, a, b)
        if parts and len(tf) and abs(tf[0] - parts[-1][0][-1]) < 1e-9:  # shared boundary state
            tf, qf, vf = tf[1:], qf[1:], vf[1:]
        parts.append((tf, qf, vf))
    tf, qf, vf = (np.concatenate([p[i] for p in parts]) for i in range(3))
    for k in np.where((t >= lo) & (t <= hi))[0]:
        j = int(np.argmin(np.abs(tf - t[k])))
        if abs(tf[j] - t[k]) < 1e-6 and not np.allclose(qf[j], res["qpos"][k], atol=1e-8):
            raise RuntimeError("fine replay does not reproduce the optimised rollout")
    return {"t": tf, "qpos": qf, "qvel": vf}


def summarise(clip, env, res: dict, t_start: float, t_end: float,
              fine: dict | None = None) -> dict:  # fmt: skip
    """Metrics of the stitched rollout against the recording (see module docstring). Racket
    speed at contact uses `fine` (physics-step states around contact) when given."""
    m = env.m
    t, qs = res["t"], res["qpos"]
    err = np.degrees(np.sqrt(res["joint_mse"]))
    thirds = np.array_split(err, 3)
    tip = clip.racket_head or clip.end_points["ball"]
    side = "l" if tip[0].startswith("l_") else "r"
    chain = [c.format(s=side) for c in CHAIN]
    tc = clip.contact_frame / clip.ref.rate_hz
    d, rd = mujoco.MjData(m), mujoco.MjData(m)
    sim_w, ref_w = [], []
    for k, tk in enumerate(t):
        q_r, v_r = env._ref_state(tk)
        for data, q, v in ((d, qs[k], res["qvel"][k]), (rd, q_r, v_r)):
            data.qpos[:], data.qvel[:] = q, v
            mujoco.mj_forward(m, data)
        w = np.zeros(6)
        row_s, row_r = [], []
        for b in chain:
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, m.body(b).id, w, 0)
            row_s.append(np.linalg.norm(w[:3]))
            mujoco.mj_objectVelocity(m, rd, mujoco.mjtObj.mjOBJ_BODY, m.body(b).id, w, 0)
            row_r.append(np.linalg.norm(w[:3]))
        sim_w.append(row_s)
        ref_w.append(row_r)
    sim_w, ref_w = np.array(sim_w), np.array(ref_w)
    near = (t >= tc - 0.3) & (t <= tc + 0.1)
    chain_t = {}
    if near.any():
        tn = t[near]
        for j, b in enumerate(chain):
            chain_t[b] = {"sim_s": float(tn[np.argmax(sim_w[near, j])]),
                          "ref_s": float(tn[np.argmax(ref_w[near, j])])}  # fmt: skip
    speed = {}
    src = fine or (res if len(t) > 3 and t[1] < tc < t[-2] else None)
    if src is not None:
        ts = src["t"]
        ref_q = np.array([env._ref_state(tk)[0] for tk in ts])
        ref_v = np.array([env._ref_state(tk)[1] for tk in ts])
        for name, q, v in (("sim", src["qpos"], src["qvel"]), ("ref", ref_q, ref_v)):
            r = racket_at_contact(m, q, ts, tc, *tip, qvel=v)
            speed[name] = float(np.linalg.norm(r.velocity))
    span = t_end - t_start
    return {
        "completed": float((t[-1] - t_start) / span) if len(t) else 0.0,
        "fell": res["fell"],
        "joint_error_deg": float(np.sqrt(np.mean(res["joint_mse"]))) * 180 / np.pi,
        "joint_error_deg_by_third": [float(np.mean(x)) if len(x) else None for x in thirds],
        "pelvis_error_m_mean": float(np.mean(res["pelvis_err"])),
        "chain_peak_times": chain_t,
        "tip_speed_at_contact_mps": speed,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    p.add_argument("--env", nargs="*", default=[])
    p.add_argument("--start", type=float, default=0.0, help="fraction of the clip")
    p.add_argument("--end", type=float, default=1.0, help="fraction of the clip")
    p.add_argument("--window", type=float, default=0.3)
    p.add_argument("--step", type=float, default=0.2)
    p.add_argument("--knots", type=int, default=5)
    p.add_argument("--pop", type=int, default=24)
    p.add_argument("--gens", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--vel-weight", type=float, default=0.0)
    p.add_argument("--foot-weight", type=float, default=0.0)
    p.add_argument("--smooth-weight", type=float, default=0.0)
    p.add_argument("--slip-weight", type=float, default=0.0)
    p.add_argument("--sole-weight", type=float, default=0.0)
    p.add_argument("--pelvis-rot-weight", type=float, default=0.0)
    p.add_argument(
        "--upper-weight",
        type=float,
        default=0.0,
        help="per m^2 of upper-body position error relative to the pelvis",
    )
    p.add_argument("--pelvis-weight", type=float, default=10.0)
    p.add_argument("--speed-weight", type=float, default=0.0,
                   help="reward racket speed at contact (decision 023)")  # fmt: skip
    p.add_argument("--lever", default="", help="whatif.levers spec, e.g. knee:0.5 or wrist")
    p.add_argument("--from-contact", type=float, default=None,
                   help="start this many seconds before contact (overrides --start)")  # fmt: skip
    p.add_argument("--to-contact", type=float, default=None,
                   help="end this many seconds after contact (overrides --end)")  # fmt: skip
    p.add_argument(
        "--ground-ref",
        action="store_true",
        help="track the reference with planted soles on the floor (ground_reference)",
    )
    p.add_argument("--workers", type=int, default=1, help="parallel processes per generation")
    p.add_argument("--tag", default="")
    p.add_argument("--gif", action="store_true")
    a = p.parse_args()
    commit, dirty = git_state()
    env_kw = parse_env(a.env)
    clip = load_clip(a.clip)
    if a.ground_ref:  # tracking target only; the joint angles are the recording's
        clip = replace(clip, ref=ground_reference(clip.sim, clip.ref))
    T = clip.ref.duration
    tc = clip.contact_frame / clip.ref.rate_hz
    if a.from_contact is not None:
        a.start = (tc - a.from_contact) / T
    if a.to_contact is not None:
        a.end = (tc + a.to_contact) / T
    lever_start = a.start * T
    env = build_env(a.clip, a.ground_ref, env_kw, a.seed, a.lever, lever_start)
    assert env.helper_scale == 0.0
    t_start, t_end = a.start * T, min(a.end * T, T - env.ctrl_dt)
    speed_ref = 1.0
    if a.speed_weight:
        speed_ref = float(np.linalg.norm(racket_at_contact(
            clip.sim, clip.ref.qpos, np.arange(len(clip.ref.qpos)) / clip.ref.rate_hz, tc,
            *clip.racket_head).velocity))  # fmt: skip
    cfg = OptimConfig(window_s=a.window, step_s=a.step, knots=a.knots, pop=a.pop, gens=a.gens,
                      seed=a.seed, vel_weight=a.vel_weight, foot_weight=a.foot_weight,
                      smooth_weight=a.smooth_weight, slip_weight=a.slip_weight,
                      sole_weight=a.sole_weight, pelvis_weight=a.pelvis_weight,
                      pelvis_rot_weight=a.pelvis_rot_weight, upper_weight=a.upper_weight,
                      speed_weight=a.speed_weight, contact_t=tc if a.speed_weight else None,
                      speed_ref=speed_ref, workers=a.workers)  # fmt: skip
    out = Path("runs/optim") / (a.clip.replace(":", "_") + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    make_env = partial(build_env, a.clip, a.ground_ref, env_kw, a.seed, a.lever, lever_start)
    res = optimise_clip(env, cfg, t_start, t_end, log=lambda s: print(s, flush=True),
                        make_env=make_env)  # fmt: skip
    # Save the rollout first, so a failure in the contact replay below cannot lose the run.
    np.savez(out / "result.npz", t=res["t"], qpos=res["qpos"], qvel=res["qvel"],
             joint_mse=res["joint_mse"], pelvis_err=res["pelvis_err"])  # fmt: skip
    fine = contact_states(env, clip, res, cfg.knots)
    summary = summarise(clip, env, res, t_start, t_end, fine)
    print(json.dumps(summary, indent=2))
    np.savez(out / "result.npz", t=res["t"], qpos=res["qpos"], qvel=res["qvel"],
             joint_mse=res["joint_mse"], pelvis_err=res["pelvis_err"],
             **({f"contact_{k}": v for k, v in fine.items()} if fine else {}))  # fmt: skip
    windows = [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in w.items()}
               for w in res["windows"]]  # fmt: skip
    meta = {"clip": a.clip, "ground_ref": a.ground_ref, "env": env_kw, "optim": asdict(cfg),
            "lever": a.lever,
            "start": a.start, "end": a.end,
            "commit": commit, "dirty": dirty, "summary": summary,
            "windows": windows}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    if a.gif and len(res["t"]):
        m, d, rd = env.m, mujoco.MjData(env.m), mujoco.MjData(env.m)
        bodies = list(range(1, m.nbody))
        links = [(bodies.index(m.body_parentid[b]), bodies.index(b)) for b in bodies
                 if m.body_parentid[b] in bodies]  # fmt: skip
        P, R = [], []
        for tk, q in zip(res["t"], res["qpos"], strict=True):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            rd.qpos[:] = env._ref_state(tk)[0]
            mujoco.mj_kinematics(m, rd)
            P.append(d.xpos[bodies].copy())
            R.append(rd.xpos[bodies].copy())
        title = (f"{a.clip}: direct optimisation, no helper\n"
                 f"{t_start:.2f}-{res['t'][-1]:.2f} s, joint error "
                 f"{summary['joint_error_deg']:.1f} deg")  # fmt: skip
        name = f"m3_optim_{a.clip.split(':')[0]}{('_' + a.tag) if a.tag else ''}.gif"
        print(animate_stick(np.array(P), links, MEDIA_DIR / name, env.cfg.control_hz, title,
                            step=1, markers=np.array(R)))  # fmt: skip


if __name__ == "__main__":
    main()
