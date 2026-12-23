"""Speed-order test: does the twin put a session's serves in the same order as SwingVision?

For each serve, the twin's racket-head speed is its peak over the physics-step states saved
around contact (about +-20 ms; `contact_t` in the run). The 3D serve's speed at contact (from
the run's meta, about 30 fps differences) is shown for comparison only. The twin never sees
the labels; SwingVision speeds are used only as a relative order (rank correlation), within the
session. First and second serves are also tested separately, because the gap between them
alone would give a high correlation over all serves.

Usage: uv run python scripts/speed_order.py data/sessions/swingvision/serves_kaelyn_day2.csv \
    "runs/optim/real_data/sessions/swingvision/kaelyn_day2_serve{n}_v6.npz_m56.7_s0.2_v8" \
    --exclude 9 --plot media/m5_speed_order.png
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.sim.clips import load_clip  # noqa: E402
from secondserve.sim.hit import racket_at_contact  # noqa: E402


def twin_peak_speed(run_dir: Path) -> float:
    """Peak racket-head speed (m/s) over the run's physics-step states around contact."""
    meta = json.loads((run_dir / "meta.json").read_text())
    res = np.load(run_dir / "result.npz")
    clip = load_clip(meta["clip"])
    ts, q, v = res["contact_t"], res["contact_qpos"], res["contact_qvel"]
    speeds = [np.linalg.norm(racket_at_contact(clip.sim, q, ts, tk, *clip.racket_head,
                                               qvel=v).velocity)
              for tk in ts[1:-2]]  # fmt: skip
    return float(max(speeds))


def pairs_in_order(x: np.ndarray, y: np.ndarray) -> float:
    """Share of pairs with different y that x orders the same way (0.5 = chance)."""
    ok = n = 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if y[i] != y[j]:
                n += 1
                ok += (x[i] - x[j]) * (y[i] - y[j]) > 0
    return ok / n if n else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("run_pattern", help="run directory with {n} for the serve number")
    p.add_argument("--exclude", type=int, nargs="*", default=[])
    p.add_argument("--plot", type=Path, default=None)
    a = p.parse_args()

    rows = []
    for r in csv.DictReader(a.csv.open()):
        n = int(r["serve"])
        run = Path(a.run_pattern.format(n=n))
        if n in a.exclude or not (run / "result.npz").exists():
            print(f"serve {n}: skipped ({'excluded' if n in a.exclude else 'no run'})")
            continue
        meta = json.loads((run / "meta.json").read_text())
        rows.append({
            "serve": n, "first_second": r["first_second"], "in_out": r["in_out"],
            "mph": float(r["swingvision_speed_mph"]), "twin": twin_peak_speed(run),
            "ref_3d": meta["summary"].get("tip_speed_at_contact_mps", {}).get("ref", np.nan),
            "fell": meta["summary"]["fell"],
        })  # fmt: skip
    for r in rows:
        print(f"serve {r['serve']:2d} ({r['first_second']}, {r['in_out']}): "
              f"SwingVision {r['mph']:.0f} mph, twin {r['twin']:.1f} m/s, "
              f"3D {r['ref_3d']:.1f} m/s{', FELL' if r['fell'] else ''}")  # fmt: skip

    out = {}
    groups = {
        "all": rows,
        "first serves": [r for r in rows if r["first_second"] == "1"],
        "second serves": [r for r in rows if r["first_second"] == "2"],
    }
    for name, sel in groups.items():
        if len(sel) < 3:
            continue
        y = np.array([r["mph"] for r in sel])
        for src in ("twin", "ref_3d"):
            x = np.array([r[src] for r in sel])
            rho, pval = spearmanr(x, y)
            out[f"{name}, {src}"] = (len(sel), rho, pval, pairs_in_order(x, y))
    print("\nrank correlation with SwingVision (n, Spearman rho, p, share of pairs in order)")
    for k, (n, rho, pval, po) in out.items():
        print(f"  {k:28s} n={n:2d}  rho={rho:+.2f}  p={pval:.3f}  pairs {po:.2f}")
    firsts = [r["twin"] for r in rows if r["first_second"] == "1"]
    seconds = [r["twin"] for r in rows if r["first_second"] == "2"]
    if firsts and seconds:
        sep = np.mean([f > s for f in firsts for s in seconds])
        print(f"  twin first faster than second, share of pairs: {sep:.2f}")

    if a.plot:
        fig, ax = plt.subplots(figsize=(5, 4))
        for fs, colour, label in (("1", "C0", "first serve"), ("2", "C1", "second serve")):
            sel = [r for r in rows if r["first_second"] == fs]
            ax.scatter([r["mph"] for r in sel], [r["twin"] for r in sel], c=colour, label=label)
            for r in sel:
                ax.annotate(str(r["serve"]), (r["mph"], r["twin"]), fontsize=8,
                            xytext=(3, 3), textcoords="offset points")  # fmt: skip
        ax.set_xlabel("SwingVision speed (mph, relative only)")
        ax.set_ylabel("twin racket-head speed at contact (m/s)")
        ax.set_title("Speed order: twin vs SwingVision, one session")
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.plot, dpi=150)
        print(f"plot -> {a.plot}")


if __name__ == "__main__":
    main()
