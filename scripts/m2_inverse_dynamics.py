"""M2: build each Driveline pitcher's body, fit joint angles, run the inverse-dynamics check.

For every pitch with force-plate data: markers -> segment poses -> personal MuJoCo body
-> qpos -> mj_inverse. The pelvis residual is the root force the motion needs minus the
measured ground reaction force, in the forward (world y) and vertical (z) directions,
as a fraction of body weight. Lateral force is left out because its sign convention could
not be confirmed (decision 009).

Protocol fixed before the run (decision 009): markers and plate forces both low-passed at
20 Hz (Driveline's own kinematics cutoff); residual RMS reported over three windows.

Writes results/m2/driveline_residuals.csv, results/m2/summary.json and figures in media/.
Usage: uv run python scripts/m2_inverse_dynamics.py [--limit N]
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from secondserve.athlete.build import METHODS, fit_driveline_body  # noqa: E402
from secondserve.athlete.segments import TREE  # noqa: E402
from secondserve.datasets import driveline  # noqa: E402
from secondserve.paths import MEDIA_DIR, REPO_ROOT  # noqa: E402
from secondserve.results import git_state  # noqa: E402
from secondserve.sim.inverse_dynamics import (  # noqa: E402
    G,
    inverse_dynamics,
    joint_centre_error,
    lowpass,
)

CUTOFF_HZ = 20.0
TARGET = 0.10  # fraction of body weight (KICKOFF.md, M2)
OUT_DIR = REPO_ROOT / "results" / "m2"
FP_CSV = driveline.DEFAULT_ROOT / "full_sig" / "force_plate.csv"


def run_pitch(
    row, plates: pd.DataFrame, cutoff_hz: float = CUTOFF_HZ, method: str = "direct"
) -> tuple[dict, dict]:
    p = driveline.load_pitch(row)
    weight = p.mass_kg * G
    body = fit_driveline_body(
        p.markers, driveline.MARKERS, p.rate_hz, p.mass_kg, cutoff_hz, method, p.session_pitch
    )
    model, qpos, poses = body.model, body.qpos, body.poses
    res = inverse_dynamics(model, qpos, p.rate_hz)
    t = res.frames / p.rate_hz

    def plate(col: str) -> np.ndarray:
        return lowpass(np.interp(t, plates.time, plates[col]), p.rate_hz, cutoff_hz)

    # Plate x: rear + = toward home (lab +x), lead + = toward second base (README, and
    # confirmed by momentum in 11 of 11 sampled pitches). Lab +x is world +y.
    grf_fwd = plate("rear_force_x") - plate("lead_force_x")
    grf_up = plate("rear_force_z") + plate("lead_force_z")
    resid = np.stack([res.qfrc[:, 1] - grf_fwd, res.qfrc[:, 2] - grf_up], -1) / weight
    mag = np.linalg.norm(resid, axis=1)

    ev = {k: float(plates[k].iloc[0]) for k in ("pkh_time", "fp_10_time", "fp_100_time", "BR_time")}
    windows = {
        "windup": (t >= ev["pkh_time"]) & (t < ev["fp_10_time"]),
        "delivery": (t >= ev["fp_100_time"]) & (t <= ev["BR_time"]),
        "whole": np.ones_like(t, bool),
    }
    out = {
        "session_pitch": p.session_pitch,
        "user": p.user,
        "throws": p.throws,
        "mass_kg": p.mass_kg,
    }
    for w, k in windows.items():
        out[f"rms_{w}"] = float(np.sqrt(np.mean(mag[k] ** 2))) if k.any() else np.nan
        out[f"peak_{w}"] = float(mag[k].max()) if k.any() else np.nan
    out["marker_rms_median_mm"] = float(np.median(body.marker_rms) * 1000)
    err = joint_centre_error(model, qpos, poses)
    out["joint_err_median_mm"] = float(np.median(err) * 1000)
    out["joint_err_arm_median_mm"] = float(
        np.median(err[:, [i for i, (s, _, _) in enumerate(TREE) if "arm" in s or "hand" in s]])
        * 1000
    )
    out["plate_vertical_impulse_ratio"] = float(
        np.trapezoid(grf_up, t) / np.trapezoid(res.qfrc[:, 2], t)
    )
    trace = {"t": t, "need_fwd": res.qfrc[:, 1] / weight, "need_up": res.qfrc[:, 2] / weight,
             "grf_fwd": grf_fwd / weight, "grf_up": grf_up / weight, **ev}  # fmt: skip
    return out, trace


def plot_trace(trace: dict, name: str, tag: str = "") -> None:
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    for a, k, lab in ((ax[0], "up", "vertical"), (ax[1], "fwd", "forward (toward home)")):
        a.plot(trace["t"], trace[f"need_{k}"], label="needed by the motion (inverse dynamics)")
        a.plot(trace["t"], trace[f"grf_{k}"], "k", lw=1, label="measured, force plates")
        for e, s in (
            ("pkh_time", "peak knee"),
            ("fp_100_time", "foot plant"),
            ("BR_time", "release"),
        ):
            a.axvline(trace[e], c="0.6", ls="--", lw=0.8)
            a.text(trace[e], a.get_ylim()[1], s, fontsize=7, va="top")
        a.set_ylabel(f"{lab} force / BW")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].set_xlabel("time (s)")
    fig.suptitle(f"M2 inverse-dynamics check, Driveline {name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA_DIR / f"m2_residual_{name}{tag}.png", dpi=90)
    plt.close(fig)


def plot_hist(df: pd.DataFrame, tag: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1.5, 61)
    for w in ("windup", "delivery", "whole"):
        ax.hist(df[f"rms_{w}"].dropna(), bins=bins, histtype="step", lw=1.5, label=w)
    ax.axvline(TARGET, c="#d1495b", ls="--", label="target 0.10")
    ax.set_xlabel("pelvis residual force, RMS / body weight")
    ax.set_ylabel("pitches")
    ax.legend()
    ax.set_title(f"M2 residuals across {len(df)} Driveline pitches", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA_DIR / f"m2_residual_hist{tag}.png", dpi=90)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="first N pitches only (smoke test)")
    parser.add_argument(
        "--method", choices=METHODS, default="direct",
        help="joint-angle fit; 'direct' is the original protocol, others write to "
        "results/m2/method_<name>/",
    )  # fmt: skip
    parser.add_argument(
        "--cutoff", type=float, default=CUTOFF_HZ,
        help="filter cutoff in Hz; anything but the default is a post-hoc sensitivity run "
        "and writes to results/m2/sensitivity/ without figures",
    )  # fmt: skip
    args = parser.parse_args()
    commit, dirty = git_state()  # before this run writes any tracked output
    primary = args.cutoff == CUTOFF_HZ and args.method == "direct"
    if args.method != "direct":
        out_dir = OUT_DIR / f"method_{args.method}"
    else:
        out_dir = OUT_DIR if primary else OUT_DIR / "sensitivity" / f"cutoff_{args.cutoff:g}hz"
    plates = pd.read_csv(FP_CSV)
    groups = plates.groupby("session_pitch")
    index = driveline.load_index()
    index = index[index.session_pitch.isin(groups.groups)]
    skipped = len(driveline.load_index()) - len(index)
    if args.limit:
        index = index.iloc[: args.limit]
    rows, example = [], None
    for row in index.itertuples():
        out, trace = run_pitch(row, groups.get_group(row.session_pitch), args.cutoff, args.method)
        rows.append(out)
        if example is None:
            example = (trace, row.session_pitch)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "driveline_residuals.csv", index=False, float_format="%.4f")
    if primary or args.method != "direct":
        tag = "" if primary else f"_{args.method}"
        plot_trace(*example, tag)
        plot_hist(df, tag)
    summary = {
        "pitches": len(df),
        "pitches_without_plates": skipped,
        "cutoff_hz": args.cutoff,
        "primary_protocol": primary,
        "method": args.method,
        "target_fraction_bw": TARGET,
        "commit": commit,
        "dirty": dirty,
    }
    for w in ("windup", "delivery", "whole"):
        col = df[f"rms_{w}"].dropna()
        summary[w] = {
            "median_rms": round(float(col.median()), 4),
            "p10_rms": round(float(col.quantile(0.1)), 4),
            "p90_rms": round(float(col.quantile(0.9)), 4),
            "fraction_under_target": round(float((col < TARGET).mean()), 4),
        }
    summary["marker_rms_median_mm"] = round(float(df.marker_rms_median_mm.median()), 1)
    summary["joint_err_median_mm"] = round(float(df.joint_err_median_mm.median()), 1)
    summary["joint_err_arm_median_mm"] = round(float(df.joint_err_arm_median_mm.median()), 1)
    summary["plate_vertical_impulse_ratio_median"] = round(
        float(df.plate_vertical_impulse_ratio.median()), 3
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
