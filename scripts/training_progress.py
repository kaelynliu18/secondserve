"""Show a training run's progress: where it is, time left, and the no-helper test results.

Usage:
    uv run python scripts/training_progress.py                  # latest run
    uv run python scripts/training_progress.py runs/bath_39_full --plot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from secondserve.paths import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, nargs="?")
    parser.add_argument("--plot", action="store_true", help="write progress.png in the run")
    args = parser.parse_args()
    run = (
        args.run_dir
        or max((REPO_ROOT / "runs").glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime).parent
    )
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    last = rows[-1]
    first = rows[min(2, len(rows) - 1)]
    rate = (last["steps"] - first["steps"]) / max(last["wall_s"] - first["wall_s"], 1e-9)
    total = _total_steps(run)
    left_h = (total - last["steps"]) / rate / 3600 if total else float("nan")
    evals = [r for r in rows if "eval_survival" in r]
    print(f"run: {run.name}")
    print(f"progress: {last['steps'] / 1e6:.1f}M of {total / 1e6:.0f}M steps "
          f"({100 * last['steps'] / total:.0f}%), {last['wall_s'] / 60:.0f} min elapsed, "
          f"about {left_h:.1f} h left at {rate:,.0f} steps/s")  # fmt: skip
    print(f"helper force: {100 * last['helper']:.0f}% (lowered only while most episodes succeed)")
    if "action_mean_abs" in last:
        print(f"policy output size: mean |action| {last['action_mean_abs']:.2f} "
              "(should stay well below 1; near 1 means saturation)")  # fmt: skip
    print(f"training episodes: {last['ep_len']:.0f} control steps on average before falling "
          "or reaching the end of the clip")  # fmt: skip
    print("\nno-helper test (every 10 updates): goal = 100% survived, joint error under 5 deg")
    print(f"{'steps':>8} {'helper':>7} {'survived':>9} {'joint err':>10}   "
          f"{'at training helper: survived':>28}")  # fmt: skip
    stride = max(1, len(evals) // 15)
    for r in evals[::stride] + (
        [evals[-1]] if evals and evals[-1] is not evals[::stride][-1] else []
    ):
        steps, helper, surv = r["steps"] / 1e6, 100 * r["helper"], 100 * r["eval_survival"]
        at = r.get("eval_survival_at_train_helper")
        at_s = f"{100 * at:27.0f}%" if at is not None else ""
        print(f"{steps:7.1f}M {helper:6.0f}% {surv:8.0f}% {r['eval_joint_err_deg']:9.1f}°   {at_s}")
    if args.plot and evals:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = [r["steps"] / 1e6 for r in evals]
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        ax[0].plot(x, [100 * r["eval_survival"] for r in evals], ".", ms=3, label="survived (%)")
        xs, hs = [r["steps"] / 1e6 for r in rows], [100 * r["helper"] for r in rows]
        ax[0].plot(xs, hs, "-", c="0.6", label="helper force (%)")
        ax[0].set_xlabel("steps (millions)")
        ax[0].legend(fontsize=8)
        ax[1].plot(x, [r["eval_joint_err_deg"] for r in evals], ".", ms=3)
        ax[1].axhline(5, c="#d1495b", ls="--", lw=1, label="target 5 deg")
        ax[1].set_xlabel("steps (millions)")
        ax[1].set_ylabel("joint error over survived frames (deg)")
        ax[1].legend(fontsize=8)
        fig.suptitle(f"{run.name}: no-helper test", fontsize=10)
        fig.tight_layout()
        fig.savefig(run / "progress.png", dpi=90)
        print(f"\nplot: {run / 'progress.png'}")


def _total_steps(run: Path) -> int:
    name = run.name
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from train_tracker import CONFIGS

    for key, cfg in CONFIGS.items():
        if f"_{key}" in name:
            return cfg.total_steps
    return 0


if __name__ == "__main__":
    main()
