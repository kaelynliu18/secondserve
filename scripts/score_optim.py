"""Score a direct-optimisation run (decision 016) on scoreboard rows 8 and 9, and hit the ball.

Usage:
    uv run python scripts/score_optim.py runs/optim/bath_39_lookahead            # print only
    uv run python scripts/score_optim.py runs/optim/bath_39_lookahead --write    # write rows

Same survival rule as `eval_tracker.py`, fixed before any result: row 8 reports the mean
joint-angle error only if the twin completes the whole clip without falling; otherwise it
reports the fraction completed, and the joint error goes in the notes. Row 9 (racket-head
speed at contact) needs a serve and survival past contact.

Ball: on a serve, the simulated and the recorded racket each hit a ball dropping at 1 m/s
(`secondserve.sim.hit`), so the ball speeds can be compared. Bath has no radar, so neither is
checked against a measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.results import write_result  # noqa: E402
from secondserve.sim.clips import load_clip, make_env  # noqa: E402
from secondserve.sim.hit import hit, racket_at_contact  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--code-commit", default=None,
                   help="commit of the run's code, if its meta lacks one")  # fmt: skip
    a = p.parse_args()
    meta = json.loads((a.run_dir / "meta.json").read_text())
    res = np.load(a.run_dir / "result.npz")
    s = meta["summary"]
    spec = meta["clip"]
    clip = load_clip(spec)
    t_contact = clip.contact_frame / clip.ref.rate_hz
    t = res["t"]
    past_contact = len(t) > 1 and t[-1] > t_contact
    # A pitch clip passes the throwing hand as its "racket head" so the tip metrics work;
    # only a serve has a racket and a ball to hit (row 9 is the serve's, decision 011).
    serve = spec.startswith("bath")

    ball = {}
    if serve and past_contact:
        env = make_env(0, spec, meta["env"])
        if "contact_t" in res:  # physics-step states around contact (newer runs)
            ts, sim_q, sim_v = res["contact_t"], res["contact_qpos"], res["contact_qvel"]
        else:  # older runs: control-step poses only, about 5-8% low at 90 Hz
            ts, sim_q, sim_v = t, res["qpos"], None
        ref = [env._ref_state(tk) for tk in ts]
        ref_q, ref_v = np.array([x[0] for x in ref]), np.array([x[1] for x in ref])
        if sim_v is None:
            ref_v = None  # same estimator on both sides
        for name, q, v in (("sim", sim_q, sim_v), ("ref", ref_q, ref_v)):
            r = racket_at_contact(clip.sim, q, ts, t_contact, *clip.racket_head, qvel=v)
            ball[name] = {**hit(r), "racket_speed": float(np.linalg.norm(r.velocity))}
        # Check of the estimator: the recording at its own 180 Hz with its own velocities.
        rt = np.arange(len(clip.ref.qpos)) / clip.ref.rate_hz
        rv = np.array([env._ref_state(tk)[1] for tk in rt])
        r = racket_at_contact(clip.sim, clip.ref.qpos, rt, t_contact, *clip.racket_head, qvel=rv)
        ball["ref at 180 Hz"] = {**hit(r), "racket_speed": float(np.linalg.norm(r.velocity))}
    for name, b in ball.items():
        print(f"{name}: racket {b['racket_speed']:.1f} m/s, ball {b['speed']:.1f} m/s, "
              f"elevation {np.degrees(b['elevation']):+.1f} deg, face to path "
              f"{np.degrees(b['face_to_path']):.0f} deg")  # fmt: skip

    complete = s["completed"] > 0.99 and not s["fell"]
    code = a.code_commit or meta.get("commit", "unknown")
    tag = (f"direct optimisation (decision 016), no helper, run {a.run_dir.name}, "
           f"code {code}")  # fmt: skip
    o = meta["optim"]
    terms = ("smooth_weight", "vel_weight", "foot_weight", "slip_weight", "sole_weight",
             "pelvis_rot_weight", "upper_weight")  # fmt: skip
    extras = [f"{k} {o[k]:g}" for k in terms if o.get(k)]
    if o.get("pelvis_weight", 10.0) != 10.0:
        extras.append(f"pelvis_weight {o['pelvis_weight']:g}")
    if meta.get("ground_ref"):
        extras.insert(0, "grounded target")
    if extras:
        tag += f" ({', '.join(extras)})"
    err = s["joint_error_deg"]
    third = ", ".join(f"{x:.1f}" for x in s["joint_error_deg_by_third"])
    sp = s.get("tip_speed_at_contact_mps", {})
    if not serve and "sim" in sp:
        tag += f"; ball-hand speed at release {sp['sim']:.1f} vs {sp['ref']:.1f} m/s"
    if complete:
        row8 = ("mean joint-angle error, no helper", err, "deg",
                f"{tag}; whole clip; by thirds {third} deg")  # fmt: skip
    else:
        row8 = ("fraction of clip survived, no helper", s["completed"], "fraction",
                f"{tag}; fell, so no joint error reported; over the completed part "
                f"{err:.1f} deg (by thirds {third})")  # fmt: skip
    print("row 8:", row8)
    row9 = None
    if serve and past_contact and "sim" in sp:
        e9 = sp["sim"] / sp["ref"] - 1
        note = f"{tag}; sim {sp['sim']:.1f} vs ref {sp['ref']:.1f} m/s"
        if ball:
            note += (
                f"; ball off the strings (analytic, e_A 0.4, not radar-checked) "
                f"{ball['sim']['speed']:.1f} vs {ball['ref']['speed']:.1f} m/s"
            )
        row9 = ("racket-head speed at contact, error", 100 * e9, "%", note)
        print("row 9:", row9)
    if a.write:
        if meta["start"] != 0.0 or meta["end"] != 1.0:
            raise SystemExit("run covers part of the clip only; not written")
        if meta.get("dirty"):
            raise SystemExit("run came from uncommitted code; not written")
        write_result(8, row8[0], spec, row8[1], row8[2], notes=row8[3])
        if row9:
            write_result(9, row9[0], spec, row9[1], row9[2], notes=row9[3])
        print("results written; run `make results`")


if __name__ == "__main__":
    main()
