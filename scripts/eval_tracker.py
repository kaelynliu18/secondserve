"""Evaluate a trained tracking policy with the pelvis helper at zero (M3, rows 8 and 9).

Usage:
    uv run python scripts/eval_tracker.py runs/bath_39_full            # print only
    uv run python scripts/eval_tracker.py runs/bath_39_full --write    # also write results

Row 8 (tracking error) is written only if the policy survives the whole clip with no
helper; otherwise the row records the failure (survival fraction) instead of a joint error
computed over the easy early frames, which would flatter a policy that falls. Row 9
(racket-head speed at contact) needs a serve clip and survival past contact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from train_tracker import evaluate  # noqa: E402

from secondserve.results import write_result  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402
from secondserve.sim.env import EnvConfig, TrackingEnv  # noqa: E402
from secondserve.sim.ppo import ActorCritic, PPOConfig, RunningNorm  # noqa: E402


def load_policy(run_dir: Path, obs_dim: int, act_dim: int) -> tuple[ActorCritic, RunningNorm, dict]:
    ck = torch.load(run_dir / "policy.pt", weights_only=False)
    cfg = PPOConfig(**{k: v for k, v in ck["config"].items() if k in PPOConfig.__annotations__})
    cfg.hidden = tuple(cfg.hidden)
    net = ActorCritic(obs_dim, act_dim, cfg)
    net.load_state_dict(ck["net"])
    norm = RunningNorm(obs_dim)
    norm.mean, norm.var = ck["norm_mean"], ck["norm_var"]
    return net, norm, ck


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--write", action="store_true", help="write rows 8 and 9")
    args = parser.parse_args()
    meta = (
        json.loads((args.run_dir / "meta.json").read_text())
        if (args.run_dir / "meta.json").exists()
        else {}
    )
    clip_spec = (
        meta.get("clip") or torch.load(args.run_dir / "policy.pt", weights_only=False)["clip"]
    )
    clip = load_clip(clip_spec)
    env_kw = meta.get("env") or {"ground_support": meta.get("ground_support", False)}
    env_cfg = EnvConfig(**env_kw)
    env = TrackingEnv(clip.sim, clip.ref, clip.end_points, config=env_cfg, seed=10_000)
    net, norm, _ = load_policy(args.run_dir, env.obs_dim, env.n_act)
    out = evaluate(clip, env, net, norm)
    print(json.dumps(out, indent=2))
    if not args.write:
        return
    tag = f"{clip_spec}, seed {meta.get('seed', '?')}, {meta.get('machine', '?')}"
    survived = out["eval_survival"] > 0.99 and not out["eval_fell"]
    if survived:
        write_result(8, "mean joint-angle error, no helper", clip_spec, out["eval_joint_err_deg"],
                     "deg", notes=f"{tag}; whole clip survived")  # fmt: skip
    else:
        write_result(8, "fraction of clip survived, no helper", clip_spec, out["eval_survival"],
                     "fraction", notes=f"{tag}; fell, so no joint error reported")  # fmt: skip
    if "eval_racket_speed_sim" in out and survived:
        err = out["eval_racket_speed_sim"] / out["eval_racket_speed_ref"] - 1
        write_result(9, "racket-head speed at contact, error", clip_spec, float(100 * err), "%",
                     notes=f"{tag}; sim {out['eval_racket_speed_sim']:.1f} vs ref "
                           f"{out['eval_racket_speed_ref']:.1f} m/s")  # fmt: skip
    print("results written; run `make results`")


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
