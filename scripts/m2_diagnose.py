"""M2 diagnosis: where the Driveline pelvis residual comes from.

Uses the primary M2 protocol (20 Hz, forward + vertical; decision 009) and splits the
residual (needed root force minus plate force, / body weight) five ways:

1. Slow vs fast: low-pass at SPLIT_HZ (bias, plate coverage, mass errors) and the rest
   (oscillation from differentiated marker noise).
2. Direction: vertical vs forward, signed means.
3. Segments: each segment's contribution m_i * a_i / BW to the fast part, from the
   model's forward kinematics, and the same computed directly from markers.
4. Plate coverage: plate force vs needed force at peak knee height, where the
   body is close to static.
5. Sensitivity: change in the delivery-window mean residual when inertial parameters move
   by plausible amounts.

Writes results/m2/diagnosis.json and media/m2_diagnosis.png.
Usage: uv run python scripts/m2_diagnose.py [--every 4]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from m2_inverse_dynamics import CUTOFF_HZ, FP_CSV, OUT_DIR  # noqa: E402

from secondserve.athlete.build import METHODS, fit_driveline_body  # noqa: E402
from secondserve.athlete.mjcf import build_segments, to_mjcf  # noqa: E402
from secondserve.athlete.segments import TREE  # noqa: E402
from secondserve.datasets import driveline  # noqa: E402
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.results import git_state  # noqa: E402
from secondserve.sim.inverse_dynamics import G, inverse_dynamics, lowpass  # noqa: E402

SPLIT_HZ = 4.0
WINDOWS = {"windup": ("pkh_time", "fp_10_time"), "delivery": ("fp_100_time", "BR_time")}
NAMES = [s for s, _, _ in TREE]
# Ensemble time axis: piecewise-linear between events, 0 = pkh, 1 = foot plant, 2 = release.
GRID = np.linspace(-0.5, 2.5, 301)


def segment_accels(model, qpos, poses, segs, rate) -> tuple[np.ndarray, np.ndarray]:
    """(T, S, 3) CoM accelerations per segment: model forward kinematics, and marker-direct."""
    data = mujoco.MjData(model)
    T = qpos.shape[0]
    chain = np.zeros((T, len(NAMES), 3))
    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        for k, n in enumerate(NAMES):
            chain[t, k] = data.body(n).xipos
    direct = np.stack(
        [poses.origin[s.name] + np.einsum("tij,j->ti", poses.rot[s.name], s.com) for s in segs], 1
    )
    dt = 1 / rate
    acc = lambda x: np.gradient(np.gradient(x, dt, axis=0), dt, axis=0)  # noqa: E731
    return acc(chain), acc(direct)


def event_time_axis(t: np.ndarray, ev: dict) -> np.ndarray:
    pkh, fp, br = ev["pkh_time"], ev["fp_100_time"], ev["BR_time"]
    knots_t = [pkh - 0.5 * (fp - pkh), pkh, fp, br, br + 0.5 * (br - fp)]
    return np.interp(t, knots_t, [-0.5, 0, 1, 2, 2.5], left=np.nan, right=np.nan)


def analyse(row, plates: pd.DataFrame, sensitivity: bool, method: str) -> dict:
    p = driveline.load_pitch(row)
    W, rate = p.mass_kg * G, p.rate_hz
    body = fit_driveline_body(p.markers, driveline.MARKERS, rate, p.mass_kg, CUTOFF_HZ, method)
    model, qpos, poses, segs = body.model, body.qpos, body.poses, body.segments
    res = inverse_dynamics(model, qpos, rate)
    t = res.frames / rate
    pl = {c: lowpass(np.interp(t, plates.time, plates[c]), rate, CUTOFF_HZ) for c in
          ("rear_force_x", "lead_force_x", "rear_force_z", "lead_force_z")}  # fmt: skip
    grf = np.stack(
        [pl["rear_force_x"] - pl["lead_force_x"], pl["rear_force_z"] + pl["lead_force_z"]], -1
    )
    need = res.qfrc[:, 1:3]
    resid = (need - grf) / W  # (T, 2): forward, vertical
    slow = lowpass(resid, rate, SPLIT_HZ)
    fast = resid - slow
    ev = {k: float(plates[k].iloc[0]) for k in ("pkh_time", "fp_10_time", "fp_100_time", "BR_time")}
    out: dict = {"session_pitch": p.session_pitch}

    chain_a, direct_a = segment_accels(model, qpos, poses, segs, rate)
    masses = np.array([s.mass for s in segs])
    contrib_chain = chain_a[1:-1, :, 1:3] * masses[None, :, None] / W  # forward, vertical
    contrib_direct = direct_a[1:-1, :, 1:3] * masses[None, :, None] / W
    direct_need = contrib_direct.sum(1) + np.array([0, 1.0])  # + weight, in BW
    direct_resid = direct_need - grf / W

    for w, (a, b) in WINDOWS.items():
        k = (t >= ev[a]) & (t <= ev[b])

        def mag(x: np.ndarray, k: np.ndarray = k) -> float:
            return float(np.sqrt(np.mean(np.sum(x[k] ** 2, axis=1))))

        out[f"{w}_rms_total"] = mag(resid)
        out[f"{w}_rms_slow"] = mag(slow)
        out[f"{w}_rms_fast"] = mag(fast)
        out[f"{w}_mean_fwd"] = float(resid[k, 0].mean())
        out[f"{w}_mean_up"] = float(resid[k, 1].mean())
        out[f"{w}_rms_fast_fwd"] = float(np.sqrt(np.mean(fast[k, 0] ** 2)))
        out[f"{w}_rms_fast_up"] = float(np.sqrt(np.mean(fast[k, 1] ** 2)))
        out[f"{w}_rms_total_direct"] = mag(direct_resid)
        for i, n in enumerate(NAMES):
            hp = contrib_chain[:, i] - lowpass(contrib_chain[:, i], rate, SPLIT_HZ)
            out[f"{w}_seg_fast_{n}"] = float(np.sqrt(np.mean(np.sum(hp[k] ** 2, axis=1))))
    # Plate coverage near static: +-25 ms around peak knee height, vertical only.
    k = np.abs(t - ev["pkh_time"]) <= 0.025
    out["pkh_plate_over_need_up"] = float(np.mean(grf[k, 1]) / np.mean(need[k, 1]))
    out["pkh_plate_over_weight_up"] = float(np.mean(grf[k, 1]) / W)

    if sensitivity:
        base = out["delivery_mean_up"], out["delivery_mean_fwd"]
        for label, change in _PERTURB.items():
            segs2 = build_segments(poses, p.mass_kg)
            change(segs2, p.mass_kg)
            m2 = mujoco.MjModel.from_xml_string(to_mjcf(segs2, "x"))
            r2 = inverse_dynamics(m2, qpos, rate)
            r2v = (r2.qfrc[:, 1:3] - grf) / W
            kk = (t >= ev["fp_100_time"]) & (t <= ev["BR_time"])
            out[f"sens_{label}_d_up"] = float(r2v[kk, 1].mean() - base[0])
            out[f"sens_{label}_d_fwd"] = float(r2v[kk, 0].mean() - base[1])

    x = event_time_axis(t, ev)
    ok = ~np.isnan(x)
    out["_curve"] = {
        "fwd": np.interp(GRID, x[ok], resid[ok, 0], left=np.nan, right=np.nan),
        "up": np.interp(GRID, x[ok], resid[ok, 1], left=np.nan, right=np.nan),
        "slow_up": np.interp(GRID, x[ok], slow[ok, 1], left=np.nan, right=np.nan),
    }
    return out


def _move_mass(segs, frm: str, to: list[str], frac: float) -> None:
    by = {s.name: s for s in segs}
    dm = by[frm].mass * frac
    by[frm].mass -= dm
    by[frm].inertia *= (by[frm].mass) / (by[frm].mass + dm)
    for n in to:
        old = by[n].mass
        by[n].mass += dm / len(to)
        by[n].inertia *= by[n].mass / old


def _arm_mass(segs) -> float:
    return sum(x.mass for x in segs if "arm" in x.name or "hand" in x.name)


def _shift_com(segs, name: str, dz: float) -> None:
    by = {s.name: s for s in segs}
    by[name].com = by[name].com + np.array([0, 0, dz])


_PERTURB = {
    "thorax_mass_-10pct_to_legs": lambda s, m: _move_mass(
        s, "thorax", ["r_thigh", "l_thigh"], 0.10
    ),
    "thorax_com_up_3cm": lambda s, m: _shift_com(s, "thorax", 0.03),
    "thorax_com_down_3cm": lambda s, m: _shift_com(s, "thorax", -0.03),
    "arm_mass_+20pct_from_thorax": lambda s, m: _move_mass(
        s, "thorax", ["r_upper_arm", "r_forearm", "r_hand", "l_upper_arm", "l_forearm", "l_hand"],
        0.2 * _arm_mass(s) / next(x for x in s if x.name == "thorax").mass,
    ),
}  # fmt: skip


def plot(curves: list[dict], df: pd.DataFrame, tag: str = "") -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for key, lab, c in (("up", "vertical", "C0"), ("fwd", "forward", "C1")):
        arr = np.array([cv[key] for cv in curves])
        med, lo, hi = (np.nanpercentile(arr, q, axis=0) for q in (50, 25, 75))
        ax[0].plot(GRID, med, c=c, label=f"{lab}, median")
        ax[0].fill_between(GRID, lo, hi, color=c, alpha=0.2, label=f"{lab}, IQR")
    slow = np.nanmedian(np.array([cv["slow_up"] for cv in curves]), axis=0)
    ax[0].plot(GRID, slow, "k--", lw=1, label=f"vertical, slow part (<{SPLIT_HZ:g} Hz)")
    for x, s in ((0, "peak knee"), (1, "foot plant"), (2, "release")):
        ax[0].axvline(x, c="0.6", ls=":")
        ax[0].text(x, ax[0].get_ylim()[1], s, fontsize=7, va="top")
    ax[0].axhspan(-0.1, 0.1, color="#d1495b", alpha=0.08)
    ax[0].set_xlabel("event-normalised time")
    ax[0].set_ylabel("residual / BW (needed minus plates)")
    ax[0].set_title(f"Residual over the pitch, {len(curves)} pitches", fontsize=10)
    ax[0].legend(fontsize=7)

    parts = ["rms_slow", "rms_fast", "rms_total"]
    xs = np.arange(len(parts))
    for j, w in enumerate(WINDOWS):
        ax[1].bar(xs + 0.38 * j, [df[f"{w}_{q}"].median() for q in parts], 0.38, label=w)
    ax[1].set_xticks(xs + 0.19, ["slow (bias)", "fast (oscillation)", "total"])
    ax[1].axhline(0.1, c="#d1495b", ls="--", lw=1)
    ax[1].set_ylabel("median RMS / BW")
    ax[1].set_title("Error budget by frequency", fontsize=10)
    ax[1].legend(fontsize=8)

    seg = sorted(NAMES, key=lambda n: -df[f"delivery_seg_fast_{n}"].median())
    ax[2].barh(seg[::-1], [df[f"delivery_seg_fast_{n}"].median() for n in seg[::-1]], color="0.4")
    ax[2].set_xlabel("median RMS of fast m*a / BW, delivery")
    ax[2].set_title("Which segments oscillate", fontsize=10)
    fig.tight_layout()
    fig.savefig(MEDIA_DIR / f"m2_diagnosis{tag}.png", dpi=90)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=int, default=4, help="analyse every Nth pitch")
    parser.add_argument(
        "--sens-every", type=int, default=4, help="sensitivity on every Nth analysed"
    )
    parser.add_argument("--method", choices=METHODS, default="direct")
    args = parser.parse_args()
    commit, dirty = git_state()  # before this run writes any tracked output
    tag = "" if args.method == "direct" else f"_{args.method}"
    plates = pd.read_csv(FP_CSV)
    groups = plates.groupby("session_pitch")
    index = driveline.load_index()
    index = index[index.session_pitch.isin(groups.groups)].iloc[:: args.every]
    rows, curves = [], []
    for i, row in enumerate(index.itertuples()):
        out = analyse(
            row, groups.get_group(row.session_pitch), i % args.sens_every == 0, args.method
        )
        curves.append(out.pop("_curve"))
        rows.append(out)
    df = pd.DataFrame(rows)
    plot(curves, df, tag)
    med = lambda c: round(float(df[c].median()), 3)  # noqa: E731
    summary: dict = {"pitches": len(df), "split_hz": SPLIT_HZ, "cutoff_hz": CUTOFF_HZ,
                     "commit": commit, "dirty": dirty, "method": args.method}  # fmt: skip
    for w in WINDOWS:
        summary[w] = {
            q: med(f"{w}_{q}")
            for q in ("rms_total", "rms_slow", "rms_fast", "rms_fast_fwd", "rms_fast_up",
                      "mean_fwd", "mean_up", "rms_total_direct")
        }  # fmt: skip
        summary[w]["segments_fast"] = {
            n: med(f"{w}_seg_fast_{n}")
            for n in sorted(NAMES, key=lambda n: -df[f"{w}_seg_fast_{n}"].median())
        }
    summary["plates_at_peak_knee"] = {
        "plate_over_needed_vertical": med("pkh_plate_over_need_up"),
        "plate_over_bodyweight_vertical": med("pkh_plate_over_weight_up"),
    }
    sens_cols = [c for c in df.columns if c.startswith("sens_")]
    summary["sensitivity_delivery_mean_change_bw"] = {
        c[5:]: round(float(df[c].dropna().median()), 4) for c in sens_cols
    }
    summary["sensitivity_pitches"] = int(df[sens_cols[0]].notna().sum()) if sens_cols else 0
    (OUT_DIR / f"diagnosis{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
