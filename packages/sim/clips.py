"""Build tracking clips (simulation model + reference + end points) from public data."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.athlete.build import bath_defaults, fit_bath_body, fit_driveline_body
from secondserve.datasets import bath, driveline
from secondserve.sim.env import EnvConfig, TrackingEnv
from secondserve.sim.inverse_dynamics import lowpass
from secondserve.sim.tracking import (
    Reference,
    build_sim_model,
    foot_contacts,
    torque_ceilings_from_reference,
)

TRACK_CUTOFF_HZ = 40.0  # decision 013
# With one marker per foot, Bath foot pitch is inferred and flips quickly when the foot
# rolls onto the toes: the raw reference had the back ankle at 48 rad/s, which blew up the
# simulation at push-off. Ankle angles are low-passed harder (decision 014).
BATH_ANKLE_CUTOFF_HZ = 12.0
# 1/900 s reproduces the Bath serve as well as 1/1800 (full-help computed torque: joint
# error 0.064 vs 0.051 deg, racket speed at contact equal to 0.01 m/s) at half the cost.
SIM_TIMESTEP = 1 / 900

# M3 placeholder minimum ceilings, N m per kg of body mass. Contact-free inverse dynamics
# underestimates stance joints (it never sees body weight on the feet), so legs and trunk
# get a floor. Not the strength model the what-if engine will use (design 6.2, 6.4).
CEILING_FLOOR_NM_PER_KG = {
    ("hip", "knee", "ankle", "lumbar", "thoracic"): 2.0,
    ("shoulder", "elbow", "neck"): 0.5,
    ("wrist", "grip"): 0.3,
}


# The hand is a light link between the forearm and a heavy racket; under exploration noise
# the wrist and grip dofs went numerically unstable (20 of 30 random episodes). A small
# armature and passive damping on those dofs, integrated implicitly, fixed it (3 of 30) and
# leave tracking unchanged (decision 014). Both are small next to the racket's inertia about
# the grip (swing ~0.017 kg m^2); a real grip is compliant and damped anyway.
HAND_ARMATURE = 0.001  # kg m^2
HAND_DAMPING = 0.05  # N m s / rad


def _stabilise_hands(sim: mujoco.MjModel) -> None:
    for j in range(sim.njnt):
        name = sim.joint(j).name
        if name.startswith(("r_wrist", "l_wrist", "grip")):
            adr = sim.jnt_dofadr[j]
            n = 3 if sim.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1
            sim.dof_armature[adr : adr + n] = HAND_ARMATURE
            sim.dof_damping[adr : adr + n] = HAND_DAMPING
    sim.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST


# Joint ranges (design 6.2: "range-of-motion clip plus a small margin"). The public clips
# are their own range-of-motion data: each joint may move over the range it uses in the
# clip plus this margin. Without limits, stance ankles spun through 260 degrees about the
# shin while the body tried to stand still; real joints stop at ligaments and bone.
RANGE_MARGIN = np.radians(20.0)


def apply_joint_ranges(sim: mujoco.MjModel, qpos: np.ndarray, margin: float = RANGE_MARGIN) -> None:
    """Limit every hinge to [min, max] of its angle over `qpos` (T, nq) +- `margin` (rad),
    and every ball joint to its largest rotation from the zero pose + `margin` (at most
    pi). The free root is left unlimited."""
    for j in range(sim.njnt):
        adr, kind = sim.jnt_qposadr[j], sim.jnt_type[j]
        if kind == mujoco.mjtJoint.mjJNT_HINGE:
            lo, hi = qpos[:, adr].min() - margin, qpos[:, adr].max() + margin
        elif kind == mujoco.mjtJoint.mjJNT_BALL:
            w = np.clip(np.abs(qpos[:, adr]), 0.0, 1.0)
            lo, hi = 0.0, min(np.pi, float((2 * np.arccos(w)).max()) + margin)
        else:
            continue
        sim.jnt_limited[j] = 1
        sim.jnt_range[j] = (lo, hi)


def set_sole_condim(sim: mujoco.MjModel, condim: int) -> None:
    """MuJoCo contact dimension for soles and floor: 3 is sliding friction only; 4 adds
    torsional friction (the friction attribute's second value, 0.02 m), 6 also rolling.
    With 3, a foot on one sphere spun freely (up to 15 rad/s) while the recorded foot stood
    still; 4 raised the trained pitch policy from 41% to 58% of the clip (decision 015)."""
    for g in range(sim.ngeom):
        if sim.geom_group[g] == 2 or sim.geom(g).name == "floor":
            sim.geom_condim[g] = condim


def ground_reference(sim: mujoco.MjModel, ref: Reference, max_shift: float = 0.03,
                     cutoff_hz: float = 3.0, planted_speed: float = 0.3) -> Reference:  # fmt: skip
    """The reference with its root moved along z so the lowest sole sphere of a planted foot
    touches the floor. A foot counts as planted when its origin moves slower than
    `planted_speed` m/s and its lowest sphere is within 5 cm of the floor. The shift is
    interpolated across frames with no planted foot, low-passed at `cutoff_hz` and clipped to
    `max_shift` m. Why: the Bath serve has one marker per foot, so the recorded soles drift
    1.5 cm above to 4 cm below the floor while standing; a twin told to track that cannot
    stand on its feet (light contact, flicker, sliding). Joint angles are unchanged.
    Heights are measured normal to the floor plane (a sloped mound works too)."""
    d = mujoco.MjData(sim)
    fl = sim.geom("floor").id
    mujoco.mj_kinematics(sim, d)
    n, p0 = d.geom_xmat[fl].reshape(3, 3)[:, 2].copy(), d.geom_xpos[fl].copy()
    feet = [sim.body(b).id for b in ("l_foot", "r_foot")]
    spheres = [[g for g in range(sim.ngeom) if sim.geom_bodyid[g] == f
                and sim.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE] for f in feet]  # fmt: skip
    T = len(ref.qpos)
    low, org = np.full((T, 2), np.inf), np.zeros((T, 2, 3))
    for t, q in enumerate(ref.qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(sim, d)
        for k, (f, gs) in enumerate(zip(feet, spheres, strict=True)):
            org[t, k] = d.xpos[f]
            low[t, k] = min((d.geom_xpos[g] - p0) @ n - sim.geom_size[g, 0] for g in gs)
    speed = np.linalg.norm(np.gradient(org, 1.0 / ref.rate_hz, axis=0), axis=-1)
    planted = (speed < planted_speed) & (low < 0.05)
    has = planted.any(axis=1)
    if not has.any():
        return ref
    shift = -np.where(planted, low, np.inf).min(axis=1)  # lowest planted sole to the floor
    t = np.arange(T)
    shift = np.interp(t, t[has], shift[has])
    shift = np.clip(lowpass(shift[:, None], ref.rate_hz, cutoff_hz)[:, 0], -max_shift, max_shift)
    qpos = ref.qpos.copy()
    qpos[:, :3] += shift[:, None] * n  # root moves along the floor normal
    return Reference.from_qpos(sim, qpos, ref.rate_hz)


@dataclass
class Clip:
    """sim: MuJoCo model with floor, soles and motors. kin: kinematic model (with marker
    sites). ref: reference on `sim`'s generalised coordinates. end_points: name -> (body,
    local point) tracked by the reward. racket_head: (body, local point) or None.
    contact_frame: reference frame of ball contact (serve) or release (pitch)."""

    name: str
    sim: mujoco.MjModel
    kin: mujoco.MjModel
    ref: Reference
    end_points: dict[str, tuple[str, np.ndarray]]
    racket_head: tuple[str, np.ndarray] | None
    contact_frame: int
    mass_kg: float


def _apply_floors(ceilings: dict[str, float], mass_kg: float) -> dict[str, float]:
    out = {}
    for dof, tau in ceilings.items():
        floor = 0.0
        for keys, per_kg in CEILING_FLOOR_NM_PER_KG.items():
            if any(k in dof for k in keys):
                floor = per_kg * mass_kg
        out[dof] = max(tau, floor)
    return out


def bath_clip(
    trial_id: int,
    sole: str = "spheres",
    condim: int = 3,
    sole_calib: str = "extremes",
    anatomical: bool = False,
    height_m: float | None = None,
    mass_kg: float | None = None,
    motion: tuple[np.ndarray, float, int] | None = None,
    name: str | None = None,
    strength_after_contact_s: float | None = None,
) -> Clip:
    """A Bath serve as a tracking clip (right-handed player; racket on the right hand).
    anatomical: anatomical limb joints (decision 019). height_m: scale the lab player's body
    and motion uniformly to this standing height (a first personal body for a filmed player
    of that height; mass follows from the same BMI default unless `mass_kg` is given).
    motion: (qpos (T, nq) on this body, rate Hz, contact frame) replaces the lab serve as the
    reference, so the clip tracks a filmed player's own serve on the scaled body.
    strength_after_contact_s: only the reference up to this long after contact sets the
    strength ceilings (None: the whole clip)."""
    s = bath.load_trial(trial_id)
    if height_m is not None:
        s = dataclasses.replace(s, markers=s.markers * (height_m / bath_defaults(s.markers)[0]))
    _, mass = bath_defaults(s.markers)
    if mass_kg is not None:
        mass = mass_kg
    body, _ = fit_bath_body(s.markers, s.rate_hz, mass, TRACK_CUTOFF_HZ, anatomical=anatomical)
    rate_hz, contact_frame = s.rate_hz, s.contact_frame
    if motion is not None:
        body.qpos, rate_hz, contact_frame = motion
    ankle = [body.model.joint(f"{side}_ankle_{a}").qposadr[0] for side in "rl" for a in "xyz"]
    body.qpos[:, ankle] = lowpass(body.qpos[:, ankle], rate_hz, BATH_ANKLE_CUTOFF_HZ)
    ref = Reference.from_qpos(body.model, body.qpos, rate_hz)
    until = None
    if strength_after_contact_s is not None:
        until = contact_frame + round(strength_after_contact_s * rate_hz)
    ceilings = _apply_floors(torque_ceilings_from_reference(body.model, ref, until_frame=until),
                             mass)  # fmt: skip
    contacts = foot_contacts(
        body.model,
        body.qpos,
        body.segments,
        rate_hz=rate_hz if sole_calib == "standing" else None,
    )
    name = name or f"bath_{trial_id}"
    sim = build_sim_model(body.segments, ceilings, contacts, SIM_TIMESTEP, name, sole=sole)
    _stabilise_hands(sim)
    apply_joint_ranges(sim, ref.qpos)
    set_sole_condim(sim, condim)
    racket = next(x for x in body.segments if x.name == "racket")
    seg = {x.name: x for x in body.segments}
    end_points = {
        "racket_head": ("racket", racket.end),
        "r_hand": ("r_hand", seg["r_hand"].end), "l_hand": ("l_hand", seg["l_hand"].end),
        "r_foot": ("r_foot", seg["r_foot"].end), "l_foot": ("l_foot", seg["l_foot"].end),
        "head": ("head", seg["head"].end),
    }  # fmt: skip
    return Clip(name, sim, body.model, ref, end_points, ("racket", racket.end),
                contact_frame, mass)  # fmt: skip


def resample_motion(model: mujoco.MjModel, t: np.ndarray, qpos: np.ndarray,
                    rate_hz: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(t_new, qpos_new) at a steady `rate_hz` from motion sampled at times t (s, possibly
    uneven, as from a screen recording): cubic splines for hinge angles and positions, slerp
    for ball and free-joint orientations (MuJoCo quaternions are w, x, y, z)."""
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, Slerp

    tn = np.arange(t[0], t[-1], 1.0 / rate_hz)
    tn = tn[tn <= t[-1]]  # float steps can land a hair past the end (serve 3: 2.7833 s at 120 Hz)
    out = np.zeros((len(tn), model.nq))
    for j in range(model.njnt):
        a = model.jnt_qposadr[j]
        typ = model.jnt_type[j]
        if typ == mujoco.mjtJoint.mjJNT_FREE:
            out[:, a : a + 3] = CubicSpline(t, qpos[:, a : a + 3])(tn)
            qa = a + 3
        elif typ == mujoco.mjtJoint.mjJNT_BALL:
            qa = a
        else:
            out[:, a] = CubicSpline(t, qpos[:, a])(tn)
            continue
        quat = qpos[:, qa : qa + 4]
        r = Rotation.from_quat(np.column_stack([quat[:, 1:], quat[:, :1]]))
        xyzw = Slerp(t, r)(tn).as_quat()
        out[:, qa : qa + 4] = np.column_stack([xyzw[:, 3:], xyzw[:, :3]])
    return tn, out


# Smoothing of one-camera motion before the twin tracks it (Hz). Depth from one view jitters
# frame to frame: unfiltered, the player's first real serve had the pelvis moving at up to
# 13.6 m/s and needing up to 50 body weights of outside force (2026-10-19). The pelvis is
# filtered hardest; limbs keep enough bandwidth for the arm whip.
REAL_ROOT_POS_HZ, REAL_ROOT_ROT_HZ, REAL_JOINT_HZ = 4.0, 6.0, 8.0


def smooth_motion(model: mujoco.MjModel, qpos: np.ndarray, rate_hz: float) -> np.ndarray:
    """(T, nq) qpos smoothed: zero-lag low-pass of the root position, orientations
    (quaternions filtered component-wise and renormalised, sign-aligned first) and hinge
    angles, at REAL_ROOT_POS_HZ, REAL_ROOT_ROT_HZ and REAL_JOINT_HZ."""
    out = qpos.copy()
    for j in range(model.njnt):
        a = model.jnt_qposadr[j]
        typ = model.jnt_type[j]
        if typ == mujoco.mjtJoint.mjJNT_FREE:
            out[:, a : a + 3] = lowpass(qpos[:, a : a + 3], rate_hz, REAL_ROOT_POS_HZ)
            qa, hz = a + 3, REAL_ROOT_ROT_HZ
        elif typ == mujoco.mjtJoint.mjJNT_BALL:
            qa, hz = a, REAL_JOINT_HZ
        else:
            out[:, a] = lowpass(qpos[:, a], rate_hz, REAL_JOINT_HZ)
            continue
        quat = qpos[:, qa : qa + 4].copy()
        for k in range(1, len(quat)):  # q and -q are the same rotation: keep one hemisphere
            if quat[k] @ quat[k - 1] < 0:
                quat[k] = -quat[k]
        f = lowpass(quat, rate_hz, hz)
        out[:, qa : qa + 4] = f / np.linalg.norm(f, axis=1, keepdims=True)
    return out


def real_clip(
    npz_path: str,
    mass_kg: float | None = None,
    rate_hz: float = 120.0,
    strength_after_contact_s: float | None = None,
) -> Clip:
    """A filmed player's serve (the npz from scripts/fit_real_serve.py) as a tracking clip on
    their scaled body: single-frame glitches removed (3-frame median), resampled to a steady
    `rate_hz`, then smoothed (smooth_motion). strength_after_contact_s: see bath_clip; the
    one-camera landing is the worst-seen part and set a 15 N m/kg hip ceiling (2026-10-19)."""
    from pathlib import Path

    r = np.load(npz_path)
    spec = str(r["spec"])  # e.g. bath:39:anat:h1.626, the body the motion was fitted on
    fields = spec.split(":")
    height = next((float(f[1:]) for f in fields if f.startswith("h") and f[1:2].isdigit()), None)
    base = bath_clip(int(fields[1]), anatomical="anat" in fields, height_m=height)
    from scipy.signal import medfilt

    q = np.array(r["qpos"])
    for k in range(q.shape[1]):
        q[:, k] = medfilt(q[:, k], 3)
    tn, qn = resample_motion(base.sim, r["t"], q, rate_hz)
    qn = smooth_motion(base.sim, qn, rate_hz)
    contact = int(np.argmin(np.abs(tn - float(r["tc_user"]))))
    return bath_clip(int(fields[1]), anatomical="anat" in fields, height_m=height,
                     mass_kg=mass_kg, motion=(qn, rate_hz, contact),
                     name=f"real_{Path(npz_path).stem}",
                     strength_after_contact_s=strength_after_contact_s)  # fmt: skip


def mound_slope(markers: np.ndarray, throws: str, foot_plant_frame: int) -> float:
    """Ground slope s (floor z = -s y) from the heels: rear heel on the rubber in the first
    30 frames, lead heel at foot plant. Marker height above the surface cancels.
    markers: (T, 45, 3) world frame, metres (Driveline order)."""
    rear, lead = ("R", "L") if throws == "R" else ("L", "R")
    rh = markers[:30, driveline.MARKERS.index(f"{rear}HEE")]
    lh = markers[foot_plant_frame, driveline.MARKERS.index(f"{lead}HEE")]
    z_r, y_r = np.nanmedian(rh[:, 2]), np.nanmedian(rh[:, 1])
    return float((z_r - lh[2]) / (lh[1] - y_r))


def driveline_clip(
    session_pitch: str,
    sole: str = "spheres",
    condim: int = 3,
    sole_calib: str = "extremes",
    anatomical: bool = False,
) -> Clip:
    """A Driveline pitch as a tracking clip. The ball is the throwing hand's end point
    (decision 003); `contact_frame` is ball release (Driveline's BR event)."""
    index = driveline.load_index()
    row = index[index.session_pitch == session_pitch].iloc[0]
    p = driveline.load_pitch(row)
    ev = driveline.load_events().loc[session_pitch]
    body = fit_driveline_body(p.markers, driveline.MARKERS, p.rate_hz, p.mass_kg,
                              TRACK_CUTOFF_HZ, "ik", session_pitch, anatomical)  # fmt: skip
    ref = Reference.from_qpos(body.model, body.qpos, p.rate_hz)
    ceilings = _apply_floors(torque_ceilings_from_reference(body.model, ref), p.mass_kg)
    fp = int(round(ev.fp_100_time * p.rate_hz))
    slope = mound_slope(p.markers, p.throws, fp)
    contacts = foot_contacts(
        body.model,
        body.qpos,
        body.segments,
        ground_slope=slope,
        rate_hz=p.rate_hz if sole_calib == "standing" else None,
    )
    sim = build_sim_model(body.segments, ceilings, contacts, SIM_TIMESTEP,
                          f"driveline_{session_pitch}", floor_slope=slope, sole=sole)  # fmt: skip
    _stabilise_hands(sim)
    apply_joint_ranges(sim, ref.qpos)
    set_sole_condim(sim, condim)
    seg = {x.name: x for x in body.segments}
    hand = "r_hand" if p.throws == "R" else "l_hand"
    end_points = {
        "ball": (hand, seg[hand].end),
        "r_hand": ("r_hand", seg["r_hand"].end), "l_hand": ("l_hand", seg["l_hand"].end),
        "r_foot": ("r_foot", seg["r_foot"].end), "l_foot": ("l_foot", seg["l_foot"].end),
        "head": ("head", seg["head"].end),
    }  # fmt: skip
    release = int(round(ev.BR_time * p.rate_hz))
    return Clip(f"driveline_{session_pitch}", sim, body.model, ref, end_points,
                (hand, seg[hand].end), release, p.mass_kg)  # fmt: skip


def load_clip(spec: str) -> Clip:
    """`bath:39`, `driveline:1031_2`; optional fields pick the sole and its contact
    dimension, and the sole calibration (`extremes` or `standing`, see `foot_contacts`), e.g.
    `bath:39:box:4` or `driveline:1031_2:spheres:3:standing` (defaults: spheres, 3, extremes).
    A trailing `:anat` builds the body with anatomical limb joints (decision 019), e.g.
    `bath:39:anat`. A field `h1.626` scales a Bath body and motion to that standing height
    in metres (a first personal body for a filmed player), e.g. `bath:39:anat:h1.626`."""
    if spec.startswith("real:"):  # real:<npz from fit_real_serve.py>[:m56.7][:s0.2]
        path, *opts = spec[5:].split(":")
        num = {o[0]: float(o[1:]) for o in opts if o[:1] in "ms" and o[1:2].isdigit()}
        return real_clip(path, mass_kg=num.get("m"), strength_after_contact_s=num.get("s"))
    kind, ident, *rest = spec.split(":")
    anatomical = "anat" in rest
    height = next((float(r[1:]) for r in rest if r.startswith("h") and r[1:2].isdigit()), None)
    rest = [r for r in rest if r != "anat" and not (r.startswith("h") and r[1:2].isdigit())]
    sole = rest[0] if rest else "spheres"
    condim = int(rest[1]) if len(rest) > 1 else 3
    calib = rest[2] if len(rest) > 2 else "extremes"
    if kind == "bath":
        return bath_clip(int(ident), sole, condim, calib, anatomical, height)
    if kind == "driveline":
        return driveline_clip(ident, sole, condim, calib, anatomical)
    raise ValueError(f"unknown clip kind {kind!r}")


def make_env(seed: int, spec: str, env_kw: dict | None = None) -> TrackingEnv:
    """A tracking environment for the clip named by `spec` (see load_clip)."""
    c = load_clip(spec)
    return TrackingEnv(c.sim, c.ref, c.end_points, config=EnvConfig(**(env_kw or {})), seed=seed)
