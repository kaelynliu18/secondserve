"""The four twin measures for one version (docs/twin_versions.md), from a real-serve fit and
an optimise_clip.py run on it: 3D serve vs video (px), twin vs 3D serve (deg), twin wobble
above 6 Hz (joints deg, pelvis mm), twin vs video (px), finished, racket speed at contact; and
for the drive (0.6 s before contact to just after) the hitting arm's distance from the video
(shoulder, elbow, wrist; px) and the twin's sideways trunk-tilt error against the 3D (deg).

Usage: uv run python scripts/twin_metrics.py REAL_NPZ RUN_DIR VIDEO --mass 56.7
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).parent))
from m4_synthetic_fit import detector_keypoints  # noqa: E402
from overlay_twin import interp_q  # noqa: E402

from secondserve.kinematics.cameras import Camera  # noqa: E402
from secondserve.kinematics.multiview import keypoint_positions  # noqa: E402
from secondserve.perception.keypoints2d import WHOLEBODY  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402


def wobble(m, t, q):
    """RMS of joint angles and pelvis position above 6 Hz (deg, mm), on a 120 Hz grid."""
    tn = np.arange(t[0], t[-1], 1 / 120)
    adr = [m.jnt_qposadr[k] for k in range(m.njnt) if m.jnt_type[k] == 3]
    Q = np.column_stack([np.interp(tn, t, q[:, a]) for a in adr])
    P = np.column_stack([np.interp(tn, t, q[:, i]) for i in range(3)])
    b, a = butter(2, 6 / 60)
    return (float(np.degrees(np.sqrt(np.mean((Q - filtfilt(b, a, Q, axis=0)) ** 2)))),
            float(1000 * np.sqrt(np.mean((P - filtfilt(b, a, P, axis=0)) ** 2))))  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("real_npz")
    p.add_argument("run_dir")
    p.add_argument("video")
    p.add_argument("--mass", type=float, default=None)
    a = p.parse_args()
    clip = load_clip(f"real:{a.real_npz}" + (f":m{a.mass}" if a.mass else ""))
    m = clip.sim
    r = np.load(a.real_npz)
    run = np.load(Path(a.run_dir) / "result.npz")
    meta = json.loads((Path(a.run_dir) / "meta.json").read_text())["summary"]
    court = json.loads(Path(a.video).with_suffix(".court.json").read_text())
    c = court["camera"]
    cam = Camera(np.array(c["R_world_to_camera"]), np.array(c["t"]), c["f_px"], c["cx"], c["cy"],
                 *court["picture_size"])  # fmt: skip
    kps = [k for k in detector_keypoints(clip) if k.name in WHOLEBODY]
    names = list(WHOLEBODY)
    t_vid = r["t"]
    det = r["uv"][:, [names.index(k.name) for k in kps]]
    rel = t_vid - t_vid[0]
    inside = (rel >= run["t"][0]) & (rel <= run["t"][-1])
    t_ref = np.arange(len(clip.ref.qpos)) / clip.ref.rate_hz
    q_ref = interp_q(m, t_ref, clip.ref.qpos, rel[inside])
    q_twin = interp_q(m, run["t"], run["qpos"], rel[inside])

    def px(q):
        uv, _ = cam.project(keypoint_positions(m, q, kps))
        return float(np.median(np.median(np.linalg.norm(uv - det[inside], axis=-1), axis=1)))

    tc = float(r["tc_user"])
    drive = (t_vid[inside] >= tc - 0.6) & (t_vid[inside] <= tc + 0.05)
    arm = [i for i, k in enumerate(kps) if k.name in ("r_shoulder", "r_elbow", "r_wrist")]
    uv_twin, _ = cam.project(keypoint_positions(m, q_twin[drive], kps))
    arm_px = float(np.median(np.linalg.norm(uv_twin[:, arm] - det[inside][drive][:, arm], axis=-1)))
    tilt = [m.jnt_qposadr[m.joint(j).id] for j in ("lumbar_x", "thoracic_x")]
    tilt_deg = float(np.degrees(np.median(np.abs(q_twin[drive][:, tilt] - q_ref[drive][:, tilt]))))

    jw, pw = wobble(m, run["t"], run["qpos"])
    # outside force the 3D serve needs (inverse dynamics, no contact model), body weights
    import mujoco

    dd, need = mujoco.MjData(m), []
    for q_, v_, a_ in zip(clip.ref.qpos, clip.ref.qvel, clip.ref.qacc, strict=True):
        dd.qpos[:], dd.qvel[:], dd.qacc[:] = q_, v_, a_
        mujoco.mj_inverse(m, dd)
        need.append(dd.qfrc_inverse[:3].copy())
    need = np.array(need) / (clip.mass_kg * 9.81)
    side95 = float(np.percentile(np.hypot(need[:, 0], need[:, 1]), 95))
    vert = [round(float(x), 2) for x in np.percentile(need[:, 2], [5, 95])]
    sp = meta.get("tip_speed_at_contact_mps", {})
    print(json.dumps({
        "3d_vs_video_px": round(px(q_ref), 1),
        "twin_follows_3d_deg": round(meta["joint_error_deg"], 2),
        "wobble_joints_deg": round(jw, 2), "wobble_pelvis_mm": round(pw, 1),
        "twin_vs_video_px": round(px(q_twin), 1), "finished": not meta["fell"],
        "drive_hitting_arm_vs_video_px": round(arm_px, 1),
        "drive_trunk_tilt_error_deg": round(tilt_deg, 1),
        "3d_sideways_force_bw_95": round(side95, 2),
        "3d_vertical_force_bw_5_95": vert,
        "racket_speed_twin_mps": round(sp.get("sim", float("nan")), 1),
        "racket_speed_3d_mps": round(sp.get("ref", float("nan")), 1),
    }))  # fmt: skip


if __name__ == "__main__":
    main()
