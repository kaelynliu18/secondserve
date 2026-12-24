"""How much outside help does a recording itself demand? (decision 016)

For every frame, inverse dynamics on the recorded motion gives the force and torque the
pelvis must receive; the feet supply what they can while the recording has them on the
ground (friction-limited, at most 3 BW, see `TrackingEnv._ground_support`). What is left
over is help no body could give itself: in flight it should be zero, since an airborne body
cannot change its momentum except through gravity. Large leftovers mean the recorded motion
(or the body model) is not physically consistent there, so a twin cannot follow it exactly.

Usage:
    uv run python scripts/consistency_check.py --clip bath:39

Prints a summary by phase and writes media/m3_consistency_<clip>.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402
from secondserve.sim.env import EnvConfig, G, TrackingEnv  # noqa: E402


def leftover_help(clip) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(T,) times s, leftover pelvis force / body weight, leftover torque / (body weight x m),
    and (T,) bool: any foot on the ground in the recording."""
    env = TrackingEnv(clip.sim, clip.ref, clip.end_points,
                      EnvConfig(ground_support=True, support_follows_recording=True))  # fmt: skip
    m, d = env.m, env.d
    w = env.mass * G
    force, torque, ground = [], [], []
    for f in range(len(clip.ref.qpos)):
        d.qpos[:], d.qvel[:], d.qacc[:] = clip.ref.qpos[f], clip.ref.qvel[f], clip.ref.qacc[f]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        n = d.geom_xmat[env._floor].reshape(3, 3)[:, 2]
        p0 = d.geom_xpos[env._floor]
        touching = []
        for g in env._soles:
            c, body = d.geom_xpos[g] - m.geom_size[g][0] * n, int(m.geom_bodyid[g])
            if env._rec_contact[body][f] and (c - p0) @ n < env.cfg.recorded_contact_tol:
                touching.append((c, body))
        flags = m.opt.disableflags
        m.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONTACT
        mujoco.mj_inverse(m, d)
        m.opt.disableflags = flags
        left = env._ground_support(d.qfrc_inverse.copy(), touching)[env.root]
        force.append(np.linalg.norm(left[:3]) / w)
        torque.append(np.linalg.norm(left[3:]) / w)
        ground.append(any(v[f] for v in env._rec_contact.values()))
    t = np.arange(len(force)) / clip.ref.rate_hz
    return t, np.array(force), np.array(torque), np.array(ground)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", required=True)
    a = p.parse_args()
    clip = load_clip(a.clip)
    t, fo, to, ground = leftover_help(clip)
    b, aa = butter(2, min(10.0 / (clip.ref.rate_hz / 2), 0.99))
    fs, ts = filtfilt(b, aa, fo), filtfilt(b, aa, to)  # slow part: what a twin must absorb
    tc = clip.contact_frame / clip.ref.rate_hz
    print(f"{a.clip}: leftover outside help the recording demands (median / 90th percentile)")
    print("  force in body weights; torque in body weight x metres; '10 Hz' = slow part")
    phases = {"on the ground": ground, "in flight": ~ground,
              "last 0.3 s before contact": (t >= tc - 0.3) & (t <= tc)}  # fmt: skip
    for name, mask in phases.items():
        if not mask.any():
            print(f"  {name:28s} (no frames)")
            continue
        print(f"  {name:28s} {mask.mean():4.0%} of frames | force {np.median(fo[mask]):.2f} / "
              f"{np.percentile(fo[mask], 90):.2f} (10 Hz {np.median(fs[mask]):.2f}) | torque "
              f"{np.median(to[mask]):.2f} / {np.percentile(to[mask], 90):.2f} "
              f"(10 Hz {np.median(ts[mask]):.2f})")  # fmt: skip
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for axis, raw, slow, label in ((ax[0], fo, fs, "force (BW)"), (ax[1], to, ts, "torque (BW m)")):
        axis.plot(t, raw, color="0.75", lw=0.8, label="as recorded")
        axis.plot(t, slow, color="C0", lw=1.6, label="10 Hz")
        axis.axvline(tc, color="C3", ls="--", lw=1, label="ball contact / release")
        for k in np.flatnonzero(~ground):
            axis.axvspan(t[k] - 0.5 / clip.ref.rate_hz, t[k] + 0.5 / clip.ref.rate_hz,
                         color="C1", alpha=0.08, lw=0)  # fmt: skip
        axis.set_ylabel(label)
    ax[0].set_title(f"{a.clip}: outside help the recording demands (orange: in flight)")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[1].set_xlabel("time (s)")
    fig.tight_layout()
    out = MEDIA_DIR / f"m3_consistency_{a.clip.split(':')[0]}.png"
    fig.savefig(out, dpi=120)
    print(out)


if __name__ == "__main__":
    main()
