"""M4 synthetic test: recover a known serve's joint angles from two virtual phones.

Ground truth: the Bath serve's fitted joint angles (the M3 kinematic reference), resampled
to 240 fps. Keypoints a whole-body 2D detector gives (shoulders, elbows, wrists, hand tips,
thumb and little-finger bases, hips, knees, ankles, heels, both sides of the toes, neck,
head top, nose, ears) plus three racket points (butt, head, a tape mark on the side of the
frame, as the design plans for racket pose) are projected into
two 1080p phones, front and side, 6 m away (the layout of `camera_study.py`), and the body is
fitted back from the 2D points alone (`kinematics.multiview`). Known cameras and body
proportions; frame 0 starts 5 degrees off on every joint and 5 cm off at the pelvis.

M4 acceptance (KICKOFF.md): synthetic joint error under 1 degree. Reported per joint and with
the trunk as one unit: how the bend divides between the lumbar and thoracic joints cannot
be seen from outside the body, by any camera. Also reported with 2D
noise (`--px`), for information. Writes media/m4_synthetic_fit.png.

Usage:
    uv run python scripts/m4_synthetic_fit.py            # noise-free
    uv run python scripts/m4_synthetic_fit.py --px 4     # 4 px Gaussian keypoint noise
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from secondserve.capture.calibration import calibrate_from_body, height_lengths  # noqa: E402
from secondserve.kinematics.cameras import look_at  # noqa: E402
from secondserve.kinematics.multiview import (  # noqa: E402
    Keypoint,
    fit_batch,
    fit_multiview,
    fit_smooth_refit,
    joint_angle_error,
    joint_rotation_error,
    keypoint_positions,
    project_all,
)
from secondserve.paths import MEDIA_DIR  # noqa: E402
from secondserve.sim.clips import load_clip  # noqa: E402

FPS = 240.0


def detector_keypoints(clip) -> list[Keypoint]:
    """Points a whole-body 2D detector reports, as points fixed in our segments."""
    m = clip.sim
    kps = [Keypoint("neck", "head")]
    for s in "rl":
        joints = (("shoulder", "upper_arm"), ("elbow", "forearm"), ("wrist", "hand"),
                  ("hip", "thigh"), ("knee", "shank"), ("ankle", "foot"))  # fmt: skip
        kps += [Keypoint(f"{s}_{j}", f"{s}_{b}") for j, b in joints]
        body, local = clip.end_points[f"{s}_hand"]
        local = np.asarray(local)
        kps.append(Keypoint(f"{s}_hand_tip", body, tuple(local)))
        # Thumb and little-finger bases: either side of the palm, 60% of the way to the tip.
        for name, dy in (("thumb", 0.035), ("pinky", -0.035)):
            kps.append(Keypoint(f"{s}_{name}", body, tuple(0.6 * local + [0.0, dy, 0.0])))
        g = m.geom(f"{s}_foot_heel_in").id, m.geom(f"{s}_foot_heel_out").id
        kps.append(Keypoint(f"{s}_heel", f"{s}_foot", tuple(m.geom_pos[list(g)].mean(axis=0))))
        for side in ("in", "out"):  # big-toe and little-toe side of the forefoot
            kps.append(Keypoint(f"{s}_toe_{side}", f"{s}_foot",
                                tuple(m.geom_pos[m.geom(f"{s}_foot_toe_{side}").id])))  # fmt: skip
    body, local = clip.end_points["head"]
    local = np.asarray(local)
    kps += [Keypoint("head_top", body, tuple(local)),
            Keypoint("nose", body, tuple(0.5 * local + [0.10, 0.0, 0.0])),
            Keypoint("r_ear", body, tuple(0.5 * local + [0.0, -0.08, 0.0])),
            Keypoint("l_ear", body, tuple(0.5 * local + [0.0, 0.08, 0.0]))]  # fmt: skip
    rb, rl = clip.racket_head
    rl = np.asarray(rl)
    kps += [Keypoint("racket_butt", "racket"), Keypoint("racket_head", rb, tuple(rl)),
            Keypoint("racket_side_tape", rb, tuple(rl + [0.0, 0.12, 0.0]))]  # fmt: skip
    return kps


def start_from_triangulation(model, cams, uv0, vis0, ix) -> np.ndarray:
    """A first-frame pose from data only: pelvis at the triangulated hip midpoint, facing the
    way the hips point (y to the left hip, z up), every joint at zero (straight limbs)."""
    from secondserve.kinematics.cameras import triangulate

    X = triangulate(cams, uv0, vis0)
    lh, rh = X[ix["l_hip"]], X[ix["r_hip"]]
    y = lh - rh
    y[2] = 0.0
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, 1.0])
    x = np.cross(y, z)
    from scipy.spatial.transform import Rotation

    q0 = np.zeros(model.nq)
    for j in range(model.njnt):
        if model.jnt_type[j] in (0, 1):  # free and ball joints: identity quaternion
            adr = model.jnt_qposadr[j] + (3 if model.jnt_type[j] == 0 else 0)
            q0[adr] = 1.0
    q0[:3] = (lh + rh) / 2
    q0[3:7] = Rotation.from_matrix(np.stack([x, y, z], axis=1)).as_quat()[[3, 0, 1, 2]]
    return q0


def joint_centres(model, q: np.ndarray) -> np.ndarray:
    """(T, J, 3) human body origins (joint centres; racket excluded), pelvis first, metres."""
    d = mujoco.MjData(model)
    ids = [b for b in range(1, model.nbody) if model.body(b).name != "racket"]
    out = np.zeros((len(q), len(ids), 3))
    for t, qt in enumerate(q):
        d.qpos[:] = qt
        mujoco.mj_kinematics(model, d)
        out[t] = d.xpos[ids]
    return out


def trunk_error(model, qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """(T,) angle (rad) between the two poses' thorax orientations relative to the pelvis."""
    da, db = mujoco.MjData(model), mujoco.MjData(model)
    p, th = model.body("pelvis").id, model.body("thorax").id
    out = []
    for a, b in zip(qa, qb, strict=True):
        da.qpos[:], db.qpos[:] = a, b
        mujoco.mj_kinematics(model, da)
        mujoco.mj_kinematics(model, db)
        ra = da.xmat[p].reshape(3, 3).T @ da.xmat[th].reshape(3, 3)
        rb = db.xmat[p].reshape(3, 3).T @ db.xmat[th].reshape(3, 3)
        out.append(np.arccos(np.clip((np.trace(ra.T @ rb) - 1.0) / 2.0, -1.0, 1.0)))
    return np.array(out)


def planted_feet(m, kps, uv, vis, window_s: float = 0.2, still_px: float = 10.0,
                 fps: float = FPS):  # fmt: skip
    """(planted (T, K) bool, standing height (K,) m) from the images alone: a heel or toe
    point is planted when, smoothed over `window_s`, it moves less than `still_px` in every
    camera that sees it. Standing height: the sole sphere radius (the point is the sphere's
    centre)."""
    from scipy.ndimage import uniform_filter1d

    T, K = uv.shape[1], len(kps)
    feet = [k for k, kp in enumerate(kps) if kp.name.endswith(("heel", "toe_in", "toe_out"))]
    w = max(3, int(window_s * fps))
    planted = np.zeros((T, K), bool)
    for k in feet:
        ok = np.ones(T, bool)
        for c in range(uv.shape[0]):
            sm = uniform_filter1d(uv[c, :, k], max(3, int(0.13 * fps)) | 1, axis=0)  # ~0.13 s
            span = np.zeros(T)
            for t0 in range(T):
                seg = sm[max(0, t0 - w // 2) : t0 + w // 2 + 1]
                span[t0] = np.ptp(seg, axis=0).max()
            ok &= span < still_px
        planted[:, k] = ok
    sole = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
            and m.body(m.geom_bodyid[g]).name.endswith("_foot")]  # fmt: skip
    h0 = np.full(K, float(np.median(m.geom_size[sole, 0])) if sole else 0.02)
    return planted, h0


def serve_prior(clip_spec: str, serves: list[int], t: np.ndarray, m) -> np.ndarray:
    """(T, nq): per frame, the mean joint angles of other Bath serves at the same time
    relative to ball contact (root taken from the first of them; the prior ignores the root).
    Built from serves other than the one being fitted."""
    base = clip_spec.split(":")
    own = int(base[1])
    tc = None
    qs = []
    for sid in serves:
        if sid == own:
            continue
        c = load_clip(":".join([base[0], str(sid)] + base[2:]))
        if c.sim.nq != m.nq:
            continue
        tc_i = c.contact_frame / c.ref.rate_hz
        qs.append((c, tc_i))
    clip = load_clip(clip_spec)
    tc = clip.contact_frame / clip.ref.rate_hz
    c0, tc0 = qs[0]  # root from a training serve, never the test serve's truth
    out = np.array([c0.ref.at(c0.sim, min(max(tk - tc + tc0, 0.0), c0.ref.duration))[0]
                    for tk in t])  # fmt: skip
    for k, tk in enumerate(t):
        rows = [c.ref.at(c.sim, min(max(tk - tc + tci, 0.0), c.ref.duration))[0][7:]
                for c, tci in qs]  # fmt: skip
        out[k, 7:] = np.mean(rows, axis=0)
    print(f"serve prior from {len(qs)} other serves")
    return out


def anchor_prior(q_prior: np.ndarray, q_start: np.ndarray) -> np.ndarray:
    """The prior motion moved and turned about the vertical so its first frame's pelvis sits
    at q_start's position and heading (the player's start pose, known from the standing
    frames); joint angles unchanged."""
    from scipy.spatial.transform import Rotation as Rot

    def quat_wxyz(q):
        return Rot.from_quat([q[4], q[5], q[6], q[3]])

    yaw = lambda r: r.as_euler("ZYX")[0]  # noqa: E731
    dz = yaw(quat_wxyz(q_start)) - yaw(quat_wxyz(q_prior[0]))
    turn = Rot.from_euler("z", dz)
    out = q_prior.copy()
    p0 = q_prior[0, :3]
    out[:, :3] = turn.apply(q_prior[:, :3] - p0) + q_start[:3]
    for k in range(len(out)):
        x, y, z, w = (turn * quat_wxyz(q_prior[k])).as_quat()
        out[k, 3:7] = [w, x, y, z]
    return out


def serve_measures(clip, q: np.ndarray, t: np.ndarray) -> dict[str, float]:
    """What the speed ranking leans on, from a (T, nq) motion: trunk rotation range up to
    contact (deg, heading of the chest's left-right axis in the horizontal plane), deepest
    knee bend (deg of flexion, either knee, before contact) and racket-head height at
    contact (m)."""
    m, d = clip.sim, mujoco.MjData(clip.sim)
    tc = clip.contact_frame / clip.ref.rate_hz
    yaw, knee, head = [], [], None
    for tk, qk in zip(t, q, strict=True):
        d.qpos[:] = qk
        mujoco.mj_kinematics(m, d)
        y = d.body("thorax").xmat.reshape(3, 3)[:, 1]
        yaw.append(np.arctan2(y[1], y[0]))
        if tk <= tc:
            for s_ in "lr":
                a_ = d.body(f"{s_}_thigh").xpos - d.body(f"{s_}_shank").xpos
                b_ = d.body(f"{s_}_foot").xpos - d.body(f"{s_}_shank").xpos
                c_ = a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_))
                knee.append(180.0 - np.degrees(np.arccos(np.clip(c_, -1, 1))))
        if head is None and tk >= tc and clip.racket_head is not None:
            body, local = clip.racket_head
            head = float((d.body(body).xpos + d.body(body).xmat.reshape(3, 3) @ local)[2])
    yaw = np.degrees(np.unwrap(np.array(yaw)))[t <= tc]
    return {"trunk_turn_range_deg": float(np.ptp(yaw)), "deepest_knee_bend_deg": max(knee),
            "contact_height_m": head if head is not None else float("nan")}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clip", default="bath:39")
    p.add_argument("--px", type=float, default=0.0, help="2D keypoint noise, pixels")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prior", type=float, default=2.0, help="px of error per rad of change")
    p.add_argument("--limits", type=float, default=0.0, help="soft joint-limit weight, px/rad")
    p.add_argument("--refit", type=int, default=0, help="smooth-and-refit passes (0: off)")
    p.add_argument(
        "--outliers",
        type=float,
        default=0.0,
        help="share of keypoint views replaced by a wild detection 30-90 px off",
    )
    p.add_argument(
        "--batch",
        action="store_true",
        help="then fit the whole serve at once (robust, smooth; fit_batch)",
    )
    p.add_argument("--smooth-px", type=float, default=50.0)
    p.add_argument(
        "--self-calib",
        action="store_true",
        help="calibrate the phones from the body keypoints instead of using the true "
        "cameras, and start from a pose built from triangulated hips",
    )
    p.add_argument("--robust-px", type=float, default=10.0)
    p.add_argument(
        "--scale-from",
        choices=("racket", "height"),
        default="racket",
        help="self-calib scale: true racket length, or limb shares of height",
    )
    p.add_argument("--refit-hz", type=float, default=12.0)
    p.add_argument(
        "--view",
        choices=("two", "behind", "side", "corner"),
        default="two",
        help="two phones (front and side), or ONE phone: behind and above the server where "
        "SwingVision sits (7 m back, 1 m to the left, 3 m up), or at the side",
    )
    p.add_argument(
        "--smooth-hz",
        type=float,
        default=0.0,
        help="low-pass the 2D keypoints over time before fitting (0: off)",
    )
    p.add_argument("--floor", type=float, default=0.0,
                   help="planted feet on the floor, px per m (0: off); planted = the foot "
                   "point barely moves in the image over 0.2 s")  # fmt: skip
    p.add_argument("--serve-prior", type=float, default=0.0,
                   help="pull toward the mean of other Bath serves aligned at contact, px per "
                   "rad (0: off)")  # fmt: skip
    p.add_argument(
        "--prior-serves",
        default="1,3,4,5,6,29,50,51,52,53",
        help="Bath serves the prior is built from (never the test serve)",
    )
    p.add_argument("--save", default=None, help="save t, fitted and true qpos (npz)")
    p.add_argument(
        "--result",
        action="store_true",
        help="record MPJPE on scoreboard row 1 (needs --view behind, the decision 021 test)",
    )
    p.add_argument(
        "--fps",
        type=float,
        default=FPS,
        help="frame rate of the virtual phone (the truth is sampled at it; no blur)",
    )
    p.add_argument(
        "--physics",
        type=float,
        default=0.0,
        help="ground-force feasibility in the whole-serve fit, px per m/s^2 (0: off)",
    )
    p.add_argument("--init-prior", action="store_true",
                   help="start every frame from the serve prior, its root moved to the "
                   "player's start position and heading (needs --serve-prior)")  # fmt: skip
    a = p.parse_args()
    clip = load_clip(a.clip)
    m = clip.sim
    t = np.arange(0.0, clip.ref.duration, 1.0 / a.fps)
    q_true = np.array([clip.ref.at(m, tk)[0] for tk in t])
    kps = detector_keypoints(clip)
    X = keypoint_positions(m, q_true, kps)
    c = q_true[:, :3].mean(axis=0)
    target = np.array([c[0], c[1], 1.0])
    cams = {
        "two": [look_at(target + [0, 6.0, 0.2], target), look_at(target + [6.0, 0, 0.2], target)],
        "behind": [look_at(target + [-1.0, -7.0, 2.0], target)],
        "side": [look_at(target + [6.0, 0, 0.2], target)],
        # back corner on the racket side, 45 degrees between behind and side, fence height
        "corner": [look_at(target + [5.0, -5.0, 2.0], target)],
    }[a.view]
    uv, vis = project_all(cams, X)
    rng = np.random.default_rng(a.seed)
    if a.px > 0:
        uv = uv + rng.normal(0.0, a.px, uv.shape)
    if a.outliers > 0:
        wild = rng.random(uv.shape[:3]) < a.outliers
        ang = rng.uniform(0, 2 * np.pi, wild.sum())
        rad = rng.uniform(30, 90, wild.sum())
        uv[wild] += np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    if a.smooth_hz > 0:  # zero-phase Butterworth along time, per camera and keypoint
        from scipy.signal import butter, filtfilt

        b, aa = butter(2, a.smooth_hz / (a.fps / 2))
        uv = filtfilt(b, aa, uv, axis=1)
    q0 = q_true[0].copy()
    q0[:3] += 0.05
    dq = np.zeros(m.nv)
    dq[6:] = np.radians(5.0) * rng.choice([-1.0, 1.0], m.nv - 6)
    mujoco.mj_integratePos(m, q0, dq, 1.0)
    if a.self_calib:
        names = [k.name for k in kps]
        ix = {n: i for i, n in enumerate(names)}
        true_len = np.linalg.norm(X[:, ix["racket_butt"]] - X[:, ix["racket_head"]], axis=-1)
        feet = tuple([ix[n] for n in names if n.startswith(f"{s_}_") and
                      n.endswith(("heel", "toe_in", "toe_out"))] for s_ in "lr")  # fmt: skip
        sizes = ((cams[0].width, cams[0].height), (cams[1].width, cams[1].height))
        known = (ix["racket_butt"], ix["racket_head"], float(np.median(true_len)))
        if a.scale_from == "height":
            height = float(np.sqrt(clip.mass_kg / 23.0))  # Bath default: BMI 23 at height
            known = height_lengths(names, height)
        head_kps, stance = [ix["neck"], ix["head_top"]], slice(0, int(0.3 * a.fps))
        cal = calibrate_from_body(uv, vis, (cams[0].f, cams[1].f), sizes, known, feet,
                                  head_kps, stance)  # fmt: skip
        est = list(cal.cams)
        dist_true = np.linalg.norm(cams[0].centre - cams[1].centre)
        dist_est = np.linalg.norm(est[0].centre - est[1].centre)

        def ang(c):
            return np.degrees(np.arccos(np.clip(c[0].R[2] @ c[1].R[2], -1, 1)))

        h_est = f"{est[0].centre[2]:.2f}, {est[1].centre[2]:.2f}"
        h_true = f"{cams[0].centre[2]:.2f}, {cams[1].centre[2]:.2f}"
        print(f"scale from {a.scale_from}: size error {(dist_est / dist_true - 1) * 100:+.1f}%")
        print(f"self-calibration: inliers {cal.inlier_share * 100:.0f}%; phone spacing "
              f"{dist_est:.3f} m vs {dist_true:.3f} m; angle between views {ang(est):.2f} vs "
              f"{ang(cams):.2f} deg; phone heights {h_est} m vs {h_true} m")  # fmt: skip
        cams = est
        q0 = start_from_triangulation(m, cams, uv[:, 0], vis[:, 0], ix)
    floor, q_prior = None, None
    if a.floor > 0:
        floor = planted_feet(m, kps, uv, vis, fps=a.fps)
        print(f"floor: planted foot-point frames {floor[0].mean() * 100:.0f}%")
    if a.serve_prior > 0:
        q_prior = serve_prior(a.clip, [int(x) for x in a.prior_serves.split(",")], t, m)
    physics = None
    if a.physics > 0:
        soles = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                 and m.body(m.geom_bodyid[g]).name.endswith("_foot")]  # fmt: skip
        physics = {"t": t, "px": a.physics, "soles": soles}
    q_tgt = None
    if a.init_prior and q_prior is not None:
        q_tgt = anchor_prior(q_prior, q0)
    if q_tgt is not None:
        res = fit_multiview(m, cams, kps, uv, vis, q_tgt[0], prior_px_per_rad=a.prior,
                            limit_px_per_rad=a.limits, robust_px=a.robust_px,
                            q_target=q_tgt)  # fmt: skip
    elif a.refit:
        res = fit_smooth_refit(m, cams, kps, uv, vis, q0, a.fps, a.refit_hz, a.refit, a.prior,
                               a.limits)  # fmt: skip
    else:
        res = fit_multiview(m, cams, kps, uv, vis, q0, prior_px_per_rad=a.prior,
                            limit_px_per_rad=a.limits,
                            robust_px=a.robust_px if a.batch else 0.0)  # fmt: skip
    if a.batch:
        res = fit_batch(m, cams, kps, uv, vis, res.qpos, smooth_px=a.smooth_px,
                        robust_px=a.robust_px, limit_px_per_rad=a.limits or 200.0,
                        floor=floor, floor_px_per_m=a.floor, q_prior=q_prior,
                        prior_px_per_rad=a.serve_prior, physics=physics)  # fmt: skip
    # Joint error as the angle between fitted and true joint rotations (child relative to
    # parent): a three-hinge joint can reach one rotation with different angle triples.
    err = np.degrees(joint_rotation_error(m, res.qpos, q_true))  # (T, B)
    bodies = [m.body(b).name for b in range(1, m.nbody) if m.body_parentid[b] != 0]
    by_group = {b: float(np.sqrt(np.mean(err[:, k] ** 2))) for k, b in enumerate(bodies)}
    raw = np.degrees(np.abs(joint_angle_error(m, res.qpos, q_true)))
    # How the bend between pelvis and chest divides between the lumbar and thoracic joints
    # is invisible from outside the body; the trunk as one unit (pelvis to thorax) is not.
    split = [k for k, b in enumerate(bodies) if b in ("lumbar", "thorax")]
    seen = [k for k in range(len(bodies)) if k not in split]
    trunk = np.degrees(trunk_error(m, res.qpos, q_true))
    by_group["trunk (one unit)"] = float(np.sqrt(np.mean(trunk**2)))
    rms_seen = float(np.sqrt(np.mean(np.concatenate([err[:, seen].ravel(), trunk]) ** 2)))
    mean_abs = float(np.mean(err))
    rms = float(np.sqrt(np.mean(err**2)))
    pel = 100 * float(np.sqrt(np.mean(np.sum((res.qpos[:, :3] - q_true[:, :3]) ** 2, axis=1))))
    print(f"{a.clip}: {len(t)} frames at {a.fps:.0f} fps, {len(kps)} keypoints, view {a.view}, "
          f"noise {a.px} px; visible {vis.mean() * 100:.1f}% of keypoint-views")  # fmt: skip
    print(f"raw hinge-angle difference (parametrisation-dependent): mean {raw.mean():.2f} deg")
    print(f"joint rotation error: mean {mean_abs:.3f} deg, RMS {rms:.3f} deg, worst frame-dof "
          f"{np.abs(err).max():.2f} deg; pelvis position RMS {pel:.2f} cm; reprojection "
          f"RMS {np.nanmean(res.reproj_rms):.2f} px")  # fmt: skip
    for g, v in sorted(by_group.items(), key=lambda x: -x[1]):
        print(f"  {g:14s} {v:6.3f} deg RMS")
    print(f"all joints with the trunk as one unit: RMS {rms_seen:.3f} deg")
    js, jt = joint_centres(m, res.qpos), joint_centres(m, q_true)
    pel = 0
    mpjpe = (
        1000
        * np.linalg.norm((js - js[:, pel : pel + 1]) - (jt - jt[:, pel : pel + 1]), axis=-1).mean()
    )
    print(f"MPJPE (root-relative joint centres): {mpjpe:.1f} mm")
    if a.save:
        # spec, qpos and tc_user let the fit load as a real clip (`real:<npz>`) for the twin.
        np.savez(a.save, t=t, q_fit=res.qpos, q_true=q_true, qpos=res.qpos, spec=a.clip,
                 tc_user=clip.contact_frame / clip.ref.rate_hz, fps=a.fps)  # fmt: skip
    sf, st = serve_measures(clip, res.qpos, t), serve_measures(clip, q_true, t)
    for k in sf:
        print(f"  {k:24s} fit {sf[k]:7.3f}  true {st[k]:7.3f}  error {sf[k] - st[k]:+.3f}")
    if a.result:
        if a.view != "behind":
            raise SystemExit("--result records the one-phone-behind test only")
        from secondserve.results import write_result

        diff = {k: sf[k] - st[k] for k in sf}
        note = (
            f"one virtual 1080p phone behind and above the server (SwingVision spot), "
            f"{a.fps:.0f} fps, {a.px:g} px noise, {a.outliers * 100:g}% wild detections; "
            f"whole-serve fit, floor {a.floor:g} px/m, serve prior {a.serve_prior:g} px/rad "
            f"(serves {a.prior_serves}), physics {a.physics:g}, start from the prior; best case: "
            f"true camera and limb lengths; trunk turn {diff['trunk_turn_range_deg']:+.1f} deg, "
            f"deepest knee {diff['deepest_knee_bend_deg']:+.1f} deg (decision 021)"
        )
        write_result(1, "MPJPE, one phone behind", a.clip, mpjpe, "mm", notes=note)
    print(
        f"M4 synthetic bar (under 1 deg): every joint {'PASS' if rms < 1.0 else 'FAIL'} "
        f"({rms:.2f}); trunk as one unit {'PASS' if rms_seen < 1.0 else 'FAIL'} ({rms_seen:.2f})"
    )

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    gs = sorted(by_group, key=lambda g: -by_group[g])
    ax[0].barh(gs[::-1], [by_group[g] for g in gs[::-1]], color="#2F5A8A")
    ax[0].axvline(1.0, color="#A8461F", ls="--", lw=1)
    ax[0].set_xlabel("joint rotation error, RMS (deg), by child segment")
    ax[0].set_title(f"Per joint, view {a.view}, noise {a.px:g} px")
    ax[1].plot(t, np.sqrt(np.mean(np.column_stack([err[:, seen], trunk]) ** 2, axis=1)),
               color="#2F5A8A", lw=1.2, label="all joints, trunk as one unit")  # fmt: skip
    ax[1].plot(t, np.sqrt(np.mean(err[:, split] ** 2, axis=1)), color="#888", lw=1, ls="-.",
               label="lumbar/thoracic split (unobservable)")  # fmt: skip
    ax[1].legend(fontsize=8, loc="upper left")
    ax[1].axvline(clip.contact_frame / clip.ref.rate_hz, color="#888", ls=":", lw=1)
    ax[1].axhline(1.0, color="#A8461F", ls="--", lw=1)
    ax[1].set_xlabel("time (s); dotted: ball contact")
    ax[1].set_ylabel("RMS over joints (deg)")
    ax[1].set_title("Over the serve")
    fig.tight_layout()
    tag = ("" if a.px == 0 else f"_px{a.px:g}") + ("" if a.view == "two" else f"_{a.view}")
    out = MEDIA_DIR / f"m4_synthetic_fit{tag}.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
