"""Train a tracking policy on one public clip (M3). CPU tiny config first, always.

Usage:
    uv run python scripts/train_tracker.py --clip bath:39 --config tiny
    uv run python scripts/train_tracker.py --clip bath:39 --config full --workers 32
    uv run python scripts/train_tracker.py --clip driveline:1031_2 --config tiny

Writes runs/<clip>_<config>/ (not in git): log.jsonl, policy.pt, eval.json. Evaluation is a
deterministic rollout from the first frame with the pelvis helper at zero: survival
fraction, mean joint-angle error (deg), helper, and racket-head speed at contact.
"""

from __future__ import annotations

import argparse
import functools
import json
import platform
import time

import numpy as np
import torch

from secondserve.paths import REPO_ROOT
from secondserve.sim.clips import Clip, bath_clip, driveline_clip
from secondserve.sim.env import EnvConfig, TrackingEnv
from secondserve.sim.ppo import ActorCritic, PPOConfig, RunningNorm, train
from secondserve.sim.tracking import joint_angle_error, point_speed

CONFIGS = {
    # Runs end to end on a laptop CPU in a few minutes; checks the pipeline, not quality.
    "tiny": PPOConfig(
        n_envs=4, n_workers=0, rollout_steps=64, total_steps=8_192, minibatches=4, hidden=(64, 64)
    ),  # fmt: skip
    # A few minutes to an hour on a laptop: does learning start at all?
    "medium": PPOConfig(
        n_envs=32,
        n_workers=8,
        rollout_steps=64,
        total_steps=2_000_000,
        minibatches=8,
        hidden=(256, 256),
    ),  # fmt: skip
    # Single-clip tracking; size to be confirmed on the GPU VM before a long run.
    "full": PPOConfig(
        n_envs=128,
        n_workers=32,
        rollout_steps=64,
        total_steps=100_000_000,
        minibatches=8,
        hidden=(512, 256),
    ),  # fmt: skip
}


def load_clip(spec: str) -> Clip:
    """`bath:39`, `driveline:1031_2`; optional fields pick the sole and its contact
    dimension, and the sole calibration (`extremes` or `standing`, see `foot_contacts`), e.g.
    `bath:39:box:4` or `driveline:1031_2:spheres:3:standing` (defaults: spheres, 3, extremes).
    A trailing `:anat` builds the body with anatomical limb joints (decision 019), e.g.
    `bath:39:anat`. A field `h1.626` scales a Bath body and motion to that standing height
    in metres (a first personal body for a filmed player), e.g. `bath:39:anat:h1.626`."""
    if spec.startswith("real:"):  # real:<npz from fit_real_serve.py>[:m56.7][:s0.2]
        from secondserve.sim.clips import real_clip

        path, *opts = spec[5:].split(":")
        num = {o[0]: float(o[1:]) for o in opts if o[:1] in "ms" and o[1:2].isdigit()}
        return real_clip(path, mass_kg=num.get("m"), strength_after_contact_s=num.get("s"))
    kind, ident, *rest = spec.split(":")
    anatomical = "anat" in rest
    height = next((float(r[1:]) for r in rest if r.startswith("h") and r[1:2].isdigit()), None)
    rest = [r for r in rest if r != "anat" and not (r.startswith("h") and r[1:2].isdigit())]
    sole = rest[0] if rest else "spheres"
    condim = int(rest[1]) if len(rest) > 1 else 3
    calib = rest[2] if len(rest) > 2 else "extremes"
    if kind == "bath":
        return bath_clip(int(ident), sole, condim, calib, anatomical, height)
    if kind == "driveline":
        return driveline_clip(ident, sole, condim, calib, anatomical)
    raise ValueError(f"unknown clip kind {kind!r}")


def make_env(seed: int, spec: str, env_kw: dict | None = None) -> TrackingEnv:
    c = load_clip(spec)
    return TrackingEnv(c.sim, c.ref, c.end_points, config=EnvConfig(**(env_kw or {})), seed=seed)


def parse_env(items: list[str]) -> dict:
    """`key=value` pairs -> EnvConfig overrides; values parsed as JSON (true, 2.0, ...),
    and `root_bandwidth_hz=2` becomes root_bandwidth = 2 pi x 2 rad/s."""
    out = {}
    for item in items:
        key, val = item.split("=", 1)
        v = json.loads(val)
        if key == "root_bandwidth_hz":
            key, v = "root_bandwidth", 2 * np.pi * v
        if key not in EnvConfig.__dataclass_fields__:
            raise SystemExit(f"unknown EnvConfig field {key!r}")
        out[key] = v
    return out


def evaluate(
    clip: Clip, env: TrackingEnv, net: ActorCritic, norm: RunningNorm, helper: float = 0.0
) -> dict:
    """Deterministic rollout from frame 0 with the helper at `helper` (0 for the twin)."""
    saved = env.helper_scale
    env.helper_scale = helper
    obs = env.reset(start_frame=0)
    qs, times, done, info = [env.d.qpos.copy()], [env.time], False, {}
    while not done:
        obs, _, done, info = env.step(net.act(norm(obs[None]), deterministic=True)[0])
        qs.append(env.d.qpos.copy())
        times.append(env.time)
    env.helper_scale = saved
    qs = np.array(qs)
    frames = np.round(np.array(times) * clip.ref.rate_hz).astype(int)
    q_ref = clip.ref.qpos[frames]
    err = np.degrees(joint_angle_error(clip.sim, qs, q_ref))
    out = {
        "eval_survival": float(times[-1] / clip.ref.duration),
        "eval_fell": bool(info.get("terminated", False)),
        "eval_joint_err_deg": float(err.mean()),
    }
    if clip.racket_head is not None and frames[-1] > clip.contact_frame:
        k = int(np.argmin(np.abs(frames - clip.contact_frame)))
        dt = 1.0 / env.cfg.control_hz
        v_sim = point_speed(clip.sim, qs, *clip.racket_head, 1.0 / dt)[k]
        v_ref = point_speed(clip.sim, clip.ref.qpos, *clip.racket_head, clip.ref.rate_hz)
        out["eval_racket_speed_sim"] = float(v_sim)
        out["eval_racket_speed_ref"] = float(v_ref[clip.contact_frame])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", default="bath:39")
    parser.add_argument("--config", choices=list(CONFIGS), default="tiny")
    parser.add_argument("--workers", type=int, default=None, help="override worker processes")
    parser.add_argument("--steps", type=int, default=None, help="override total steps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ground-support", action="store_true",
                        help="feet carry the root load in the control law (EnvConfig)")  # fmt: skip
    parser.add_argument("--env", nargs="*", default=[], metavar="KEY=VALUE",
                        help="EnvConfig overrides, e.g. stance_kappa=1")  # fmt: skip
    parser.add_argument("--tag", default="", help="suffix for the run directory")
    parser.add_argument("--helper-start", type=float, default=None, help="initial helper level")
    args = parser.parse_args()
    cfg = CONFIGS[args.config]
    if args.workers is not None:
        cfg.n_workers = args.workers
    if args.steps is not None:
        cfg.total_steps = args.steps
    cfg.seed = args.seed
    if args.helper_start is not None:
        cfg.helper_start = args.helper_start
    suffix = ("" if args.seed == 0 else f"_seed{args.seed}") + (
        "_gs" if args.ground_support else ""
    )
    suffix += f"_{args.tag}" if args.tag else ""
    env_kw = parse_env(args.env) | ({"ground_support": True} if args.ground_support else {})
    run_dir = REPO_ROOT / "runs" / f"{args.clip.replace(':', '_')}_{args.config}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    clip = load_clip(args.clip)
    env_cfg = EnvConfig(**env_kw)
    eval_env = TrackingEnv(clip.sim, clip.ref, clip.end_points, config=env_cfg, seed=10_000)
    from secondserve.results import git_state

    commit, dirty = git_state()
    meta = {"clip": args.clip, "config": args.config, "seed": args.seed,
            "ground_support": args.ground_support, "env": env_kw, "commit": commit,
            "dirty": dirty, "machine": platform.machine(), "platform": platform.platform(),
            "processor": platform.processor()}  # fmt: skip
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log_f = (run_dir / "log.jsonl").open("w")
    t0 = time.time()

    current_helper = [1.0]

    def log(stats: dict) -> None:
        current_helper[0] = stats.get("helper", current_helper[0])
        stats["wall_s"] = round(time.time() - t0, 1)
        log_f.write(json.dumps(stats) + "\n")
        log_f.flush()
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})

    def save(n: ActorCritic, z: RunningNorm, update: int, name: str = "policy.pt") -> None:
        torch.save({"net": n.state_dict(), "norm_mean": z.mean, "norm_var": z.var,
                    "norm_count": z.count, "config": vars(cfg), "clip": args.clip,
                    "update": update}, run_dir / name)  # fmt: skip

    net, norm = train(
        functools.partial(make_env, spec=args.clip, env_kw=env_kw), cfg, log,
        evaluate=lambda n, z, u: {
            **evaluate(clip, eval_env, n, z),
            **{f"{k}_at_train_helper": v for k, v in evaluate(
                clip, eval_env, n, z, helper=current_helper[0]).items()},
        },
        eval_every=10,
        checkpoint=lambda n, z, u: save(n, z, u, "checkpoint.pt"), checkpoint_every=50,
    )  # fmt: skip
    save(net, norm, -1)
    final = {**evaluate(clip, eval_env, net, norm), **meta}
    (run_dir / "eval.json").write_text(json.dumps(final, indent=2) + "\n")
    print("final eval (helper 0):", final)


if __name__ == "__main__":
    main()
