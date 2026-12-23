"""Research-standard tracking metrics for optimise_clip runs, against the original recording.

Physics-based motion imitation (e.g. UHC, PHC) reports success rate, MPJPE (root-relative),
G-MPJPE (global), PA-MPJPE (after a per-frame similarity alignment), and velocity and
acceleration errors at 30 fps; biomechanics reports joint-angle RMSE in degrees. Joints are
every body origin of the human model (joint centres; the racket is excluded), world frame.
The reference is the recording as loaded, not the grounded tracking target.

Usage:
    uv run python scripts/research_metrics.py runs/optim/bath_39_grounded_smooth_clean ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.kinematics.multiview import joint_angle_error  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402


def joints(m: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    """(T, J, 3) body-origin positions of the human bodies (racket excluded), metres."""
    d = mujoco.MjData(m)
    ids = [b for b in range(1, m.nbody) if m.body(b).name != "racket"]
    out = np.zeros((len(q), len(ids), 3))
    for t, qt in enumerate(q):
        d.qpos[:] = qt
        mujoco.mj_kinematics(m, d)
        out[t] = d.xpos[ids]
    return out


def procrustes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (J, 3) aligned to b (J, 3) by the best rotation, scale and translation."""
    ma, mb = a.mean(0), b.mean(0)
    a0, b0 = a - ma, b - mb
    u, s, vt = np.linalg.svd(a0.T @ b0)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
        s[-1] *= -1
    r = u @ vt
    scale = s.sum() / (a0**2).sum()
    return scale * a0 @ r + mb


def at_30fps(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(T, J, 3) positions resampled to 30 fps over the run's time span."""
    tt = np.arange(t[0], t[-1], 1.0 / 30.0)
    flat = x.reshape(len(t), -1)
    return np.stack([np.interp(tt, t, flat[:, k]) for k in range(flat.shape[1])], 1).reshape(
        len(tt), *x.shape[1:]
    )


def metrics(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    clip = load_clip(meta["clip"])
    m = clip.sim
    r = np.load(run / "result.npz")
    t, q = r["t"], r["qpos"]
    ref = np.array([clip.ref.at(m, tk)[0] for tk in t])
    js, jr = joints(m, q), joints(m, ref)
    pel = [m.body(b).name for b in range(1, m.nbody) if m.body(b).name != "racket"].index("pelvis")
    g = np.linalg.norm(js - jr, axis=-1).mean()
    rr = np.linalg.norm((js - js[:, pel : pel + 1]) - (jr - jr[:, pel : pel + 1]), axis=-1).mean()
    pa = np.mean(
        [np.linalg.norm(procrustes(a, b) - b, axis=-1).mean() for a, b in zip(js, jr, strict=True)]
    )
    s30, r30 = at_30fps(t, js), at_30fps(t, jr)
    vel = np.linalg.norm(np.diff(s30, axis=0) - np.diff(r30, axis=0), axis=-1).mean()
    acc = np.linalg.norm(np.diff(s30, 2, axis=0) - np.diff(r30, 2, axis=0), axis=-1).mean()
    ang = np.degrees(np.sqrt(np.mean(joint_angle_error(m, q, ref) ** 2)))
    s = meta["summary"]
    return {
        "run": run.name,
        "success": bool(s["completed"] > 0.99 and not s["fell"]),
        "mpjpe_mm": 1000 * rr,
        "g_mpjpe_mm": 1000 * g,
        "pa_mpjpe_mm": 1000 * pa,
        "vel_err_mm_per_frame": 1000 * vel,
        "acc_err_mm_per_frame2": 1000 * acc,
        "joint_angle_rmse_deg": ang,
    }


def main() -> None:
    rows = [metrics(Path(p)) for p in sys.argv[1:]]
    cols = ["success", "mpjpe_mm", "g_mpjpe_mm", "pa_mpjpe_mm", "vel_err_mm_per_frame",
            "acc_err_mm_per_frame2", "joint_angle_rmse_deg"]  # fmt: skip
    print(f"{'run':52s} " + " ".join(f"{c[:14]:>14s}" for c in cols))
    for r in rows:
        print(f"{r['run']:52s} " + " ".join(
            f"{str(r[c]):>14s}" if c == "success" else f"{r[c]:14.1f}" for c in cols))  # fmt: skip
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
