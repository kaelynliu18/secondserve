"""Whole-chain test with known truth: Bath motion capture -> virtual phone -> one-phone 3D fit
(`m4_synthetic_fit.py --save`) -> twin (`optimise_clip.py --clip real:<npz>`), each layer
scored against the motion capture.

Per run: root-relative MPJPE of the 3D fit and of the twin against the truth (joint centres
of the human bodies, as `research_metrics.py`), and racket-head speed at the true contact:
the truth at its own 180 Hz with its own velocities, the 3D fit by differences at the phone's
frame rate (what the video alone gives), and the twin from its physics-step states.

Usage: uv run python scripts/chain_metrics.py RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from research_metrics import joints  # noqa: E402

from secondserve.sim.clips import load_clip, make_env  # noqa: E402
from secondserve.sim.hit import racket_at_contact  # noqa: E402


def mpjpe_mm(m, q, q_true) -> float:
    """Root-relative mean joint-centre error (mm) between two (T, nq) pose sequences."""
    a, b = joints(m, q), joints(m, q_true)
    names = [m.body(i).name for i in range(1, m.nbody) if m.body(i).name != "racket"]
    p = names.index("pelvis")
    return 1000 * float(
        np.linalg.norm((a - a[:, p : p + 1]) - (b - b[:, p : p + 1]), axis=-1).mean()
    )


def score(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    npz_path = meta["clip"].split(":")[1]
    fit = np.load(npz_path)
    truth = load_clip(str(fit["spec"]))
    m = truth.sim
    tc = truth.contact_frame / truth.ref.rate_hz
    res = np.load(run / "result.npz")
    t = res["t"]
    q_true = np.array([truth.ref.at(m, tk)[0] for tk in t])
    q_fit = np.array([np.interp(t, fit["t"], fit["q_fit"][:, k]) for k in range(m.nq)]).T
    env = make_env(0, str(fit["spec"]), {})
    rt = np.arange(len(truth.ref.qpos)) / truth.ref.rate_hz
    rv = np.array([env._ref_state(tk)[1] for tk in rt])
    v_true = racket_at_contact(m, truth.ref.qpos, rt, tc, *truth.racket_head, qvel=rv)
    v_fit = racket_at_contact(m, fit["q_fit"], fit["t"], tc, *truth.racket_head)
    v_twin = racket_at_contact(m, res["contact_qpos"], res["contact_t"], tc, *truth.racket_head,
                               qvel=res["contact_qvel"])  # fmt: skip
    speed = {k: float(np.linalg.norm(v.velocity)) for k, v in
             (("truth", v_true), ("fit", v_fit), ("twin", v_twin))}  # fmt: skip
    return {
        "run": run.name,
        "fps": float(fit["fps"]),
        "finished": not meta["summary"]["fell"],
        "fit_mpjpe_mm": mpjpe_mm(m, normalise(m, q_fit), q_true),
        "twin_mpjpe_mm": mpjpe_mm(m, res["qpos"], q_true),
        "racket_truth_mps": speed["truth"],
        "racket_fit_err_pct": 100 * (speed["fit"] / speed["truth"] - 1),
        "racket_twin_err_pct": 100 * (speed["twin"] / speed["truth"] - 1),
    }


def normalise(m, q: np.ndarray) -> np.ndarray:
    """Unit quaternions for the free and ball joints after linear interpolation."""
    import mujoco

    q = q.copy()
    for j in range(m.njnt):
        a = m.jnt_qposadr[j]
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a += 3
        elif m.jnt_type[j] != mujoco.mjtJoint.mjJNT_BALL:
            continue
        q[:, a : a + 4] /= np.linalg.norm(q[:, a : a + 4], axis=1, keepdims=True)
    return q


def main() -> None:
    rows = [score(Path(p)) for p in sys.argv[1:]]
    print(f"{'run':44s} {'fps':>5s} fin  3D mm  twin mm  racket m/s  3D err  twin err")
    for r in rows:
        print(f"{r['run']:44s} {r['fps']:5.0f} {'yes' if r['finished'] else 'NO ':3s} "
              f"{r['fit_mpjpe_mm']:6.1f} {r['twin_mpjpe_mm']:8.1f} {r['racket_truth_mps']:10.1f} "
              f"{r['racket_fit_err_pct']:+6.1f}% {r['racket_twin_err_pct']:+7.1f}%")  # fmt: skip
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
