"""Tracking environment: a policy drives the personal body to follow one reference clip.

DeepMimic-style (Peng et al. 2018) on our body:
- Action: PD-target offsets (tangent space) added to the next reference pose for every
  joint dof. Joint torque is
  PD to the target, clipped at each dof's ceiling, so torque = activation x ceiling.
  With `ground_support`, the feet carry as much of the root load as unilateral,
  friction-limited contact allows, and the matching torques go to the joints. A pelvis
  "helper" (residual force control, Yuan and Kitani 2020) is automatic: the root part the
  feet cannot supply, up to a cap of `helper_scale` x (3 BW force, 1 BW m torque). The cap,
  not the force, is scaled, so the helper level is a physical limit (an earlier version
  scaled the demanded force, which still reached 0.7 BW on average at scale 0.05). The training
  curriculum lowers to zero; the twin is evaluated with it at zero (design section 7.1).
- Observation: pelvis height, gravity direction and velocities in the pelvis frame,
  joint positions and velocities, clip phase, and the tangent-space error to the next
  reference pose.
- Reward in [0, 1] before the helper penalty: weighted exp-kernels on joint pose, joint
  velocity, end points (racket head, hands, feet, head) and centre of mass.
- Episodes start at a random reference frame and end early when the pelvis or an end
  point drifts more than `term_dist` from the reference.

World frame, metres, seconds, radians.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.optimize import nnls

from secondserve.sim.strength import SpeedCurve, limit_ctrl, strength_for_motion
from secondserve.sim.tracking import Reference, dof_names

G = 9.81


@dataclass
class EnvConfig:
    control_hz: float = 90.0
    ct_bandwidth: float = 2 * np.pi * 8  # rad/s, computed-torque feedback (Kp = w^2, Kd = 2w)
    root_bandwidth: float | None = None  # rad/s for the pelvis dofs; None: ct_bandwidth
    action_scale: float = 0.15  # rad of target offset per unit action (inside computed torque)
    helper_force_cap_bw: float = 3.0  # cap on the helper force, body weights
    helper_torque_cap_bw_m: float = 1.0  # cap on the helper torque, body weight x metres
    term_dist: float = 0.5
    ground_support: bool = False  # feet carry the root load in the control law; experimental
    support_mu: float = 0.8  # friction coefficient assumed when sharing load between soles
    support_cap_bw: float = 3.0  # most total ground force the control law may ask the feet for
    # Stance stiffness: extra joint stiffness kappa x ceiling (N m per rad) on these dofs, with
    # damping 2 sqrt(K I) integrated implicitly as joint damping (see `_stance_gains`).
    stance_kappa: float = 0.0
    stance_keys: tuple[str, ...] = ("hip", "knee", "ankle", "lumbar", "thoracic")
    # Stance-aware stiffness: on a leg whose foot is on the ground, these dofs get
    # stance_leg_scale x the stiffness. Springs toward the recorded angles on a planted leg
    # pushed the foot 5-13 cm off its spot within 0.13 s (policy-off probe, 2026-10-11).
    stance_leg_scale: float = 1.0
    # Same for the ankle dofs of a foot on the ground. With one marker per foot (Bath) the
    # recorded ankle angle is noisy, and the stance spring toward it rocked the planted foot:
    # it turned at 100-125 deg/s in contact against 35 in the recording, and the soles skidded
    # (2026-10-16). A low scale lets the ground, not the noise, set a planted foot's angle.
    stance_ankle_scale: float = 1.0
    # Foot plant: a sole sphere that the recording has on the floor (within `plant_on_floor`
    # m) but the twin holds above it is pressed down by that leg's own hip, knee and ankle
    # torques (J^T F on the leg dofs only, clipped at the motor ceilings like every other
    # torque; no force on the root, so no outside help). Stiffness in body weights per metre
    # of hover, critically damped for a 5 kg effective foot mass. The front foot hovered
    # 1-3 cm over the floor while the recording stood on it (2026-10-16). 0 disables.
    plant_gain_bw_per_m: float = 0.0
    plant_on_floor: float = 0.01
    # Extra rotor inertia (kg m^2) on the ankle dofs. The foot (1.5 kg, about 0.003 kg m^2)
    # chattered on the floor: with the policy and helper off the standing foot was airborne
    # 19% of the first 0.4 s; 0.02 cut that to 5% (probe, 2026-10-11). Same device as the
    # hands' armature (decision 014).
    ankle_armature: float = 0.0
    # Practice near the hard parts: with this probability a training reset starts up to
    # `fail_lead` seconds before a recently recorded fall instead of at a uniform frame.
    # Adaptive, so no per-clip tuning (the serve stalled at the toss, the pitch at foot
    # plant; uniform starts rarely practised those moments).
    # Experimental strength floor (N m per kg body mass) on hip, knee and ankle motors; 0 keeps
    # the clip's ceilings. The serve's recorded leg drive needs about 2.5 N m/kg at the back
    # hip and knee, above the 2.0 placeholder floor (clips.CEILING_FLOOR_NM_PER_KG).
    leg_floor_nm_per_kg: float = 0.0
    # Feet carry the body only while the recording has them on the ground: a sole point within
    # `recorded_contact_tol` metres of the floor in the reference pose. Read from the player's
    # own recording, so a serve that leaves the ground before contact gets a take-off and one
    # that stays planted does not; no serve style is assumed.
    # Strength that covers the player's own recording: raise any motor whose ceiling is below
    # `own_need_margin` x the peak torque the recording needs with the feet carrying the body
    # during recorded contact (inverse dynamics, torques low-passed at 10 Hz). 0 disables.
    # The contact-free placeholder ignored body weight on the legs: the Bath serve's jump needs
    # 3.2 N m/kg at the back knee against a 2.0 ceiling (2026-10-12). Design 6.2.
    own_need_margin: float = 0.0
    # Only the recording's need up to this time (seconds from the clip start) sets the
    # ceilings; None uses the whole clip. On the one-camera serve the landing (worst seen by
    # one camera) asked for 793 N m of root torque, set a 15 N m/kg hip ceiling, and the twin
    # leaned on that strength from the setup on (2026-10-19).
    own_need_until_s: float | None = None
    # Strength that fades with joint speed (design 6.4, `strength.py`): the ceiling becomes the
    # strength at rest, set so the recording's torques stay reachable at the recording's speeds.
    # Needs own_need_margin > 0. Top speed per dof: omega_max_margin x the recording's peak,
    # at least omega_max_floor rad/s (about 2300 deg/s). Not measured on the player. Lower
    # values read the recording as near top speed and asked for a 15-18 N m/kg knee at
    # rest on Bath 39 (floor 20, margin 1.2; 2026-11-04, decision 023).
    speed_strength: bool = False
    omega_max_margin: float = 2.0
    omega_max_floor: float = 40.0
    # What-ifs: strength is exactly own_need_margin x the recording's need, at least
    # strength_floor N m/kg, instead of never below the placeholder ceilings. Those floors
    # gave the wrist 1.2 N m/kg (about 80 N m), far above its need, which a speed reward spends
    # (Bath 39, 2026-11-04, decision 023).
    strength_from_need: bool = False
    strength_floor: float = 0.1
    # Dofs (name contains any key) the optimiser's offsets cannot move: they keep following the
    # recording. The grip is a racket held in the hand, not a muscle; with offsets a speed reward
    # spun it for 6 of its 10.6 m/s gain (Bath 39, 2026-11-04).
    frozen_action_keys: tuple[str, ...] = ()
    # Dofs held firm on the recording (name contains any key): the optimiser cannot move them
    # and their ceilings are multiplied by `firm_scale`, with no speed fade, so they follow the
    # recorded motion and add nothing it does not. For the grip in what-ifs: limiting one joint
    # let the racket pivot in the hand make up 1.8-3.1 m/s it never makes in the recording
    # (Bath 39, 2026-11-05). A modelling choice, not a strength measurement.
    firm_keys: tuple[str, ...] = ()
    firm_scale: float = 20.0
    firm_bandwidth: float = 2 * np.pi * 16  # rad/s: feedback on firm dofs, past the swing's speed
    # Diagnostic only, not a strength model: multiply the ceilings of the dofs whose names
    # contain any of `strength_test_keys` (all dofs when empty) by `strength_test_scale`,
    # after `own_need_margin`. Stance stiffness is left as it was, so only strength changes.
    # Used to ask whether the twin is strength-limited (2026-10-18).
    strength_test_scale: float = 1.0
    strength_test_keys: tuple[str, ...] = ()
    support_follows_recording: bool = False
    recorded_contact_tol: float = 0.03
    fail_focus: float = 0.0
    fail_lead: float = 0.3
    stance_leg_keys: tuple[str, ...] = ("hip", "knee")
    # Contact friction: MuJoCo's default pyramidal cone with impratio 1 lets contacts slip
    # under load; the elliptic cone with a higher impratio grips harder (MuJoCo docs).
    elliptic_cone: bool = False
    impratio: float = 1.0
    weights: dict[str, float] = field(
        default_factory=lambda: {"pose": 0.5, "vel": 0.05, "end": 0.25, "com": 0.2}
    )
    kernels: dict[str, float] = field(
        default_factory=lambda: {"pose": 2.0, "vel": 0.1, "end": 20.0, "com": 10.0}
    )


class TrackingEnv:
    """One environment instance. `reset` and `step` return numpy arrays (no gym needed)."""

    def __init__(
        self, model: mujoco.MjModel, ref: Reference, end_points: dict[str, tuple[str, np.ndarray]],
        config: EnvConfig | None = None, seed: int = 0,
    ) -> None:  # fmt: skip
        self.cfg = config or EnvConfig()
        contact = self.cfg.elliptic_cone or self.cfg.impratio != 1.0
        legs = self.cfg.leg_floor_nm_per_kg > 0
        own = self.cfg.own_need_margin > 0
        if self.cfg.stance_kappa > 0 or contact or self.cfg.ankle_armature or legs or own:
            model = copy.deepcopy(model)  # damping or options change below; keep the caller's
        if self.cfg.elliptic_cone:
            model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model.opt.impratio = self.cfg.impratio
        if legs:
            mass = float(model.body_subtreemass[model.body("pelvis").id])
            floor = self.cfg.leg_floor_nm_per_kg * mass
            for i in range(model.nu):
                if any(k in model.actuator(i).name for k in ("hip", "knee", "ankle")):
                    g = model.actuator_gear[i, :3]
                    peak = np.abs(g).max()
                    if 0 < peak < floor:
                        model.actuator_gear[i, :3] = g * (floor / peak)
        if self.cfg.ankle_armature:
            for j in range(model.njnt):
                if "ankle" in model.joint(j).name:
                    model.dof_armature[model.jnt_dofadr[j]] += self.cfg.ankle_armature
        self.m, self.ref = model, ref
        self.d = mujoco.MjData(model)
        self.rng = np.random.default_rng(seed)
        names = dof_names(model)
        self.root = np.array([n.startswith("root_") for n in names])
        self.joint_dofs = np.where(~self.root)[0]
        keys = tuple(self.cfg.frozen_action_keys) + tuple(self.cfg.firm_keys)
        self._frozen = np.array([any(k in n for k in keys) for n in names], dtype=bool)
        fk = self.cfg.firm_keys
        self._firm = np.array(
            [bool(fk) and any(k in n for k in fk) and not n.startswith("root_") for n in names],
            dtype=bool,
        )  # joint dofs only: the pelvis has no motor to hold it
        self.act_dof = np.array([names.index(model.actuator(i).name) for i in range(model.nu)])
        self.ceiling = np.array([np.abs(model.actuator_gear[i, :3]).max() for i in range(model.nu)])
        self.substeps = max(1, round(1.0 / (self.cfg.control_hz * model.opt.timestep)))
        self.ctrl_dt = self.substeps * model.opt.timestep
        self.end_points = end_points
        self.mass = float(model.body_subtreemass[model.body("pelvis").id])
        # No help unless asked for: training sets the level every update. A default of 1
        # silently put the helper into ad-hoc diagnostic rollouts (2026-10-11).
        self.helper_scale = 0.0
        self.n_act = len(self.joint_dofs)
        self.time = 0.0
        self._fails: list[float] = []  # recent fall times, seconds (last 200)
        # Set to a list to record (time s, qpos, qvel) after every physics step.
        self.substep_log: list | None = None
        self._ref_d = mujoco.MjData(model)
        self._soles = {g for g in range(model.ngeom) if model.geom_group[g] == 2}
        self._floor = next((g for g in range(model.ngeom) if model.geom(g).name == "floor"), None)
        self._stiff, self._k, self._c = self._stance_gains(names)
        self._rec_contact = self._recorded_contact() if self.cfg.support_follows_recording else None
        self._plant = self._plant_setup(names) if self.cfg.plant_gain_bw_per_m > 0 else None
        if self.cfg.speed_strength and self.cfg.own_need_margin <= 0:
            raise ValueError("speed_strength needs own_need_margin > 0")
        self._speed_curve = SpeedCurve()
        if self.cfg.own_need_margin > 0:
            self._raise_to_own_need()
        if self.cfg.strength_test_scale != 1.0:
            keys = self.cfg.strength_test_keys
            pick = np.array([not keys or any(k in names[i] for k in keys) for i in self.act_dof])
            scale = np.where(pick, self.cfg.strength_test_scale, 1.0)
            self.m.actuator_gear[:, :3] *= scale[:, None]
            self.ceiling = self.ceiling * scale
        if self.cfg.firm_keys:
            firm = np.array([any(k in names[i] for k in self.cfg.firm_keys) for i in self.act_dof])
            scale = np.where(firm, self.cfg.firm_scale, 1.0)
            self.m.actuator_gear[:, :3] *= scale[:, None]
            self.ceiling = self.ceiling * scale
            if self.cfg.speed_strength:  # a firm hold does not fade with speed
                self.omega_0 = np.where(firm, 1e6, self.omega_0)
        self._damp0 = self.m.dof_damping[self._stiff] - self._c  # damping without the spring's
        self._leg = np.array([
            n[0] if n[:2] in ("r_", "l_") and any(k in n for k in self.cfg.stance_leg_keys)
            else "" for n in (names[i] for i in self._stiff)
        ])  # fmt: skip
        self._ankle = np.array([
            n[0] if n[:2] in ("r_", "l_") and "ankle" in n else ""
            for n in (names[i] for i in self._stiff)
        ])  # fmt: skip
        self._foot_body = {
            side: self.m.body(f"{side}_foot").id for side in "rl"
            if mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_foot") >= 0
        }  # fmt: skip
        self.obs_dim = len(self._observe())

    def _stance_gains(self, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stiffness K = kappa x ceiling on stance dofs, damping C = 2 sqrt(K I) with I the
        dof's own inertia at the first reference pose (critically damped when the limb swings
        free), added to MuJoCo joint damping so it is integrated implicitly. The computed-
        torque gains scale with the free-floating inertia, which for a foot is tiny: a
        standing ankle had about 2 N m per rad and the feet rolled; explicit stiffness of this
        size on a 1 kg foot blew up within 0.02 s (decision 015)."""
        empty = np.zeros(0, int), np.zeros(0), np.zeros(0)
        if self.cfg.stance_kappa <= 0:
            return empty
        idx = np.array(
            [i for i in self.joint_dofs if any(k in names[i] for k in self.cfg.stance_keys)]
        )
        if not len(idx):
            return empty
        ceil = dict(zip(self.act_dof.tolist(), self.ceiling, strict=True))
        k = self.cfg.stance_kappa * np.array([ceil[i] for i in idx])
        d = mujoco.MjData(self.m)
        d.qpos[:] = self.ref.qpos[0]
        mujoco.mj_forward(self.m, d)
        full = np.zeros((self.m.nv, self.m.nv))
        mujoco.mj_fullM(self.m, d, full)
        c = 2 * np.sqrt(k * np.diag(full)[idx])
        self.m.dof_damping[idx] += c
        return idx, k, c

    def _recorded_contact(self) -> dict[int, np.ndarray] | None:
        """Per foot body id, (T,) bool over reference frames: True while any of its sole geoms
        comes within `recorded_contact_tol` m of the floor plane in the recorded pose."""
        if self._floor is None:
            return None
        m, d = self.m, mujoco.MjData(self.m)
        feet = sorted({int(m.geom_bodyid[g]) for g in self._soles})
        out = {b: np.zeros(len(self.ref.qpos), bool) for b in feet}
        for f, q in enumerate(self.ref.qpos):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            n = d.geom_xmat[self._floor].reshape(3, 3)[:, 2]
            p0 = d.geom_xpos[self._floor]
            for g in self._soles:
                down = (
                    m.geom_size[g][0]
                    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                    else (m.geom_size[g][2])
                )
                if (d.geom_xpos[g] - p0) @ n - down < self.cfg.recorded_contact_tol:
                    out[int(m.geom_bodyid[g])][f] = True
        return out

    def _plant_setup(self, names: list[str]) -> dict | None:
        """For the foot plant: sole sphere ids, (T, n) bool of which the recording has on the
        floor, and per sphere the joint dofs of its leg (hip, knee, ankle)."""
        if self._floor is None:
            return None
        m, d = self.m, mujoco.MjData(self.m)
        soles = sorted(g for g in self._soles if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE)
        on = np.zeros((len(self.ref.qpos), len(soles)), bool)
        for f, q in enumerate(self.ref.qpos):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            n = d.geom_xmat[self._floor].reshape(3, 3)[:, 2]
            h = (d.geom_xpos[soles] - d.geom_xpos[self._floor]) @ n - m.geom_size[soles, 0]
            on[f] = h < self.cfg.plant_on_floor
        legs = []
        for g in soles:
            side = m.body(m.geom_bodyid[g]).name[0]
            legs.append(np.array([i for i, nm in enumerate(names) if nm.startswith(f"{side}_")
                                  and any(k in nm for k in ("hip", "knee", "ankle"))]))  # fmt: skip
        return {"soles": soles, "on": on, "legs": legs}

    def _plant_torque(self, t: float) -> np.ndarray:
        """Leg torques (nv,) bringing hovering feet down onto the floor (see
        `plant_gain_bw_per_m`). Per foot: the hip, knee and ankle accelerations (least squares)
        that move the mean of its hovering soles' bottom points straight down, without turning
        the foot, at (k h + c v) / 5 kg; torques = the leg's own mass matrix times those. A
        force pushed through the leg (J^T F) spun the light foot instead: at a stance frame of
        the serve it sent the toes down at 145 m/s^2 and the heel up at 30 (2026-10-16).
        Uses the current kinematics and mass matrix in self.d."""
        tau = np.zeros(self.m.nv)
        pl = self._plant
        f = min(int(round(t * self.ref.rate_hz)), len(self.ref.qpos) - 1)
        k = self.cfg.plant_gain_bw_per_m * self.mass * G
        c = 2.0 * np.sqrt(k * 5.0)
        n = self.d.geom_xmat[self._floor].reshape(3, 3)[:, 2]
        p0 = self.d.geom_xpos[self._floor]
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        M = None
        feet: dict[int, list] = {}
        for i, g in enumerate(pl["soles"]):
            if not pl["on"][f, i]:
                continue
            p = self.d.geom_xpos[g] - self.m.geom_size[g, 0] * n  # bottom of the sphere
            if (p - p0) @ n > 0.0:
                feet.setdefault(int(self.m.geom_bodyid[g]), []).append((p, i))
        for body, pts in feet.items():
            p = np.mean([x[0] for x in pts], axis=0)
            h = (p - p0) @ n
            mujoco.mj_jac(self.m, self.d, jp, jr, p, body)
            vn = (jp @ self.d.qvel) @ n
            a = max(k * h + c * vn, 0.0) / 5.0  # press only, never pull up
            if a == 0.0:
                continue
            if M is None:
                M = np.zeros((self.m.nv, self.m.nv))
                mujoco.mj_fullM(self.m, self.d, M)
            leg = pl["legs"][pts[0][1]]
            J6 = np.vstack([jr[:, leg], jp[:, leg]])
            qacc = np.linalg.lstsq(J6, np.r_[np.zeros(3), -a * n], rcond=None)[0]
            tau[leg] += M[np.ix_(leg, leg)] @ qacc
        return tau

    def _raise_to_own_need(self) -> None:
        """Raise actuator gears (the model is a private copy) so each ceiling covers
        `own_need_margin` x the recording's peak need; stance stiffness is rescaled to match."""
        from scipy.signal import butter, filtfilt

        m, d = self.m, mujoco.MjData(self.m)
        contact = self._rec_contact or self._recorded_contact()
        taus = []
        # The stance spring's damping sits in dof_damping (a control-law device, compensated by
        # its +C v_ref term); inverse dynamics would bill it to the muscles, so remove it here.
        damping = m.dof_damping.copy()
        m.dof_damping[self._stiff] -= self._c
        for f in range(len(self.ref.qpos)):
            d.qpos[:], d.qvel[:], d.qacc[:] = self.ref.qpos[f], self.ref.qvel[f], self.ref.qacc[f]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            n = d.geom_xmat[self._floor].reshape(3, 3)[:, 2]
            p0 = d.geom_xpos[self._floor]
            touching = []
            for g in self._soles:
                c = d.geom_xpos[g] - m.geom_size[g][0] * n
                if (
                    contact[int(m.geom_bodyid[g])][f]
                    and (c - p0) @ n < self.cfg.recorded_contact_tol
                ):
                    touching.append((c, int(m.geom_bodyid[g])))
            flags = m.opt.disableflags
            m.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONTACT
            mujoco.mj_inverse(m, d)
            m.opt.disableflags = flags
            saved, self.d = self.d, d  # _ground_support reads Jacobians from self.d
            try:
                # capped at support_cap_bw like the control law: uncapped, a few noisy frames
                # asked for over 10 BW and set 12-16 N m/kg knee ceilings
                taus.append(self._ground_support(d.qfrc_inverse.copy(), touching))
            finally:
                self.d = saved
        m.dof_damping[:] = damping
        b, a = butter(2, min(10.0 / (self.ref.rate_hz / 2), 0.99))
        signed = filtfilt(b, a, np.array(taus), axis=0)
        omega = self.ref.qvel  # unfiltered: 10 Hz would cut the swing's peak speeds
        if self.cfg.own_need_until_s is not None:
            last = int(self.cfg.own_need_until_s * self.ref.rate_hz) + 1
            signed, omega = signed[:last], omega[:last]
        signed, omega = signed[:, self.act_dof], omega[:, self.act_dof]
        if self.cfg.speed_strength:
            self.omega_0 = np.maximum(
                self.cfg.omega_max_margin * np.abs(omega).max(axis=0), self.cfg.omega_max_floor
            )
            m.actuator_ctrlrange[:] = [-self._speed_curve.eccentric_max,
                                       self._speed_curve.eccentric_max]  # fmt: skip
            need = strength_for_motion(signed, omega, self.omega_0, self._speed_curve)
        else:
            need = np.abs(signed).max(axis=0)
        want = self.cfg.own_need_margin * need
        if self.cfg.strength_from_need:
            scale = np.maximum(want, self.cfg.strength_floor * self.mass) / self.ceiling
        else:
            scale = np.maximum(1.0, want / self.ceiling)
        m.actuator_gear[:, :3] *= scale[:, None]
        self.ceiling = self.ceiling * scale
        if len(self._stiff):  # stiffness is kappa x ceiling: keep that ratio
            m.dof_damping[self._stiff] -= self._c
            self._stiff, self._k, self._c = self._stance_gains(dof_names(m))

    def _stiff_scale(self, bodies_touching: set[int]) -> np.ndarray | float:
        """Per stiff dof scale: `stance_leg_scale` on the hip and knee dofs and
        `stance_ankle_scale` on the ankle dofs of a leg whose foot
        touches the ground, 1 elsewhere. Updates the implicit damping to match."""
        if self.cfg.stance_leg_scale == 1.0 and self.cfg.stance_ankle_scale == 1.0:
            return 1.0
        planted = {side for side, b in self._foot_body.items() if b in bodies_touching}
        s = np.where(np.isin(self._leg, list(planted)), self.cfg.stance_leg_scale, 1.0)
        s = np.where(np.isin(self._ankle, list(planted)), self.cfg.stance_ankle_scale, s)
        self.m.dof_damping[self._stiff] = self._damp0 + s * self._c
        return s

    # -- reference helpers ------------------------------------------------------------
    def _ref_state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        q, v, _ = self.ref.at(self.m, t)
        return q, v

    def _points(self, data: mujoco.MjData) -> np.ndarray:
        out = []
        for body, local in self.end_points.values():
            out.append(data.body(body).xpos + data.body(body).xmat.reshape(3, 3) @ local)
        return np.array(out)

    # -- core API -----------------------------------------------------------------------
    def reset(self, start_frame: int | None = None) -> np.ndarray:
        last = len(self.ref.qpos) - 2
        f = int(self.rng.integers(0, max(last - 5, 1))) if start_frame is None else start_frame
        if start_frame is None and self._fails and self.rng.random() < self.cfg.fail_focus:
            t = self._fails[int(self.rng.integers(len(self._fails)))]
            t -= self.rng.uniform(0.0, self.cfg.fail_lead)
            f = int(np.clip(round(t * self.ref.rate_hz), 0, max(last - 5, 0)))
        self.time = f / self.ref.rate_hz
        q, v = self._ref_state(self.time)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:], self.d.qvel[:] = q, v
        mujoco.mj_forward(self.m, self.d)
        self.helper_used = np.zeros(6)
        return self._observe()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.clip(action, -1.0, 1.0)
        offset = np.zeros(self.m.nv)
        offset[self.joint_dofs] = self.cfg.action_scale * a
        offset[self._frozen] = 0.0
        t_next = self.time + self.ctrl_dt
        bad_before = self._bad_count()
        helper_f = 0.0
        for k in range(self.substeps):
            tau = self._computed_torque(self.time + k * self.m.opt.timestep, offset)
            if self.cfg.speed_strength:
                self.d.ctrl[:] = limit_ctrl(
                    tau[self.act_dof], self.d.qvel[self.act_dof], self.ceiling, self.omega_0,
                    self._speed_curve,
                )  # fmt: skip
            else:
                self.d.ctrl[:] = np.clip(tau[self.act_dof] / self.ceiling, -1.0, 1.0)
            helper = self._cap_helper(tau[self.root], self.helper_scale)
            helper_f += np.linalg.norm(helper[:3]) / self.substeps
            self.d.qfrc_applied[:] = 0.0
            self.d.qfrc_applied[self.root] = helper
            mujoco.mj_step(self.m, self.d)
            if self.substep_log is not None:
                self.substep_log.append(
                    (self.time + (k + 1) * self.m.opt.timestep, self.d.qpos.copy(),
                     self.d.qvel.copy())
                )  # fmt: skip
        self.time = t_next
        self.helper_used = helper
        if self._bad_count() > bad_before:
            # MuJoCo reset the state after a numerical blow-up; end the episode instead of
            # continuing from the reset pose.
            return (
                self._observe(),
                0.0,
                True,
                {
                    "terminated": True,
                    "truncated": False,
                    "unstable": True,
                    "pose_err": float("nan"),
                    "helper_bw": float("nan"),
                },
            )
        reward, info = self._reward()
        info["helper_bw"] = float(helper_f / (self.mass * G))  # mean over the control step
        done = info["terminated"] or self.time >= self.ref.duration - self.ctrl_dt
        if info["terminated"]:
            self._fails = (self._fails + [self.time])[-200:]
        info["truncated"] = done and not info["terminated"]
        return self._observe(), reward, done, info

    def _bad_count(self) -> int:
        W = mujoco.mjtWarning
        return sum(
            self.d.warning[w].number for w in (W.mjWARN_BADQPOS, W.mjWARN_BADQVEL, W.mjWARN_BADQACC)
        )

    # -- reward and observation -----------------------------------------------------------
    def _computed_torque(self, t: float, offset: np.ndarray | None = None) -> np.ndarray:
        """Generalised force (nv,) that gives the reference acceleration plus PD feedback at
        the current state, from rigid-body inverse dynamics without contact. Joint part:
        feed-forward for the motors; root part: the force the helper may supply. The ground
        acts only in the forward simulation: inverse dynamics with soft contact produced
        large contact forces whenever the desired motion pressed a foot into the floor and
        blew up both the serve and a toy test (decision 014)."""
        q_r, v_r, a_r = self.ref.at(self.m, t)
        # Sole contact points the simulator has now (from the last forward pass; mj_inverse
        # below runs without contact and clears the list): (world point, body id).
        touching = []
        for c in self.d.contact[: self.d.ncon]:
            for g in (int(c.geom1), int(c.geom2)):
                if g in self._soles:
                    touching.append((c.pos.copy(), int(self.m.geom_bodyid[g])))
        e = np.zeros(self.m.nv)
        mujoco.mj_differentiatePos(self.m, e, 1.0, self.d.qpos, q_r)
        if offset is not None:
            e += offset  # the policy's target offset, turned into torque by the model
        w = self.cfg.ct_bandwidth
        saved = self.d.qacc.copy()
        flags = self.m.opt.disableflags
        self.m.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONTACT
        try:
            fb = w * w * e + 2 * w * (v_r - self.d.qvel)
            wr = self.cfg.root_bandwidth
            if wr is not None:  # softer pelvis feedback: stiff root demands swamped the legs
                fb[self.root] = wr * wr * e[self.root] + 2 * wr * (v_r - self.d.qvel)[self.root]
            if self._firm.any():  # stiff hold on the recording: a slow loop let the racket pivot
                wf, f_ = self.cfg.firm_bandwidth, self._firm
                fb[f_] = wf * wf * e[f_] + 2 * wf * (v_r - self.d.qvel)[f_]
            self.d.qacc[:] = a_r + fb
            mujoco.mj_inverse(self.m, self.d)
            tau = self.d.qfrc_inverse.copy()
        finally:
            self.m.opt.disableflags = flags
            self.d.qacc[:] = saved
        if len(self._stiff):  # spring toward the target; -C v is the implicit joint damping
            s = self._stiff_scale({b for _, b in touching})
            tau[self._stiff] += s * (self._k * e[self._stiff] + self._c * v_r[self._stiff])
        if self.cfg.ground_support:
            if self._rec_contact is not None:
                f = min(int(round(t * self.ref.rate_hz)), len(self.ref.qpos) - 1)
                touching = [(p, b) for p, b in touching if self._rec_contact[b][f]]
            tau = self._ground_support(tau, touching)
        if self._plant is not None:
            tau += self._plant_torque(t)
        return tau

    def _ground_support(
        self, tau: np.ndarray, touching: list[tuple[np.ndarray, int]], cap: bool = True
    ) -> np.ndarray:
        """Let the feet carry the root load: choose contact forces f at the sole contact
        points in `touching` ((world point, body id) from the simulator), unilateral and inside a
        linearised friction cone of `support_mu`, that best supply the root part of `tau`
        (non-negative least squares, lightly regularised, total capped), and move their
        effect onto the joints: tau - J^T f. The root part left over is what the
        ground cannot supply; it is the helper's share. Without this the contact-free
        inverse sized stance-leg torques by the free-floating mass matrix, so one unit of
        action bought about 1-2 N m at the ankles against tens needed to stand (decision
        014). Uses the kinematics `mj_inverse` just computed. tau: (nv,), returned (nv,)."""
        if self._floor is None or not touching:
            return tau
        n = self.d.geom_xmat[self._floor].reshape(3, 3)[:, 2]
        # Only points the simulator has in contact: a sole merely near the floor may be
        # lifting off, and loading it spun the light foot.
        pts = [p for p, _ in touching]
        bodies = [b for _, b in touching]
        t1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        mu = self.cfg.support_mu
        edges = np.array([n + mu * t1, n - mu * t1, n + mu * t2, n - mu * t2]).T  # (3, 4)
        jac = np.zeros((3 * len(pts), self.m.nv))
        jp = np.zeros((3, self.m.nv))
        for k, (p, b) in enumerate(zip(pts, bodies, strict=True)):
            mujoco.mj_jac(self.m, self.d, jp, None, p, b)
            jac[3 * k : 3 * k + 3] = jp
        basis = np.kron(np.eye(len(pts)), edges)  # (3K, 4K): f = basis @ lam, lam >= 0
        a = jac[:, self.root].T @ basis  # (6, 4K)
        reg = 1e-3 * np.sqrt(np.mean(a**2))  # spreads load, keeps the solution unique
        lam, _ = nnls(np.vstack([a, reg * np.eye(a.shape[1])]),
                      np.r_[tau[self.root], np.zeros(a.shape[1])])  # fmt: skip
        f = basis @ lam
        # Cap the total: once the body drifts, the root feedback can demand forces no foot
        # could make (226,000 N in one rollout), which turned into violent leg torques.
        total = np.linalg.norm(f.reshape(-1, 3).sum(0))
        limit = self.cfg.support_cap_bw * self.mass * G
        if cap and total > limit:
            f *= limit / total
        return tau - jac.T @ f

    def _cap_helper(self, h: np.ndarray, scale: float = 1.0) -> np.ndarray:
        """Cap the helper's force and torque; an uncapped helper chasing reference artefacts
        reached 200,000 N and blew up the simulation (decision 014)."""
        if not h.any():
            return h
        w = self.mass * G
        f, t = np.linalg.norm(h[:3]), np.linalg.norm(h[3:])
        cf, ct = (
            scale * self.cfg.helper_force_cap_bw * w,
            scale * self.cfg.helper_torque_cap_bw_m * w,
        )
        return np.r_[h[:3] * min(1.0, cf / max(f, 1e-9)), h[3:] * min(1.0, ct / max(t, 1e-9))]

    def _reward(self) -> tuple[float, dict]:
        q_r, v_r = self._ref_state(self.time)
        rd = self._ref_d
        rd.qpos[:], rd.qvel[:] = q_r, v_r
        mujoco.mj_kinematics(self.m, rd)
        mujoco.mj_comPos(self.m, rd)
        mujoco.mj_kinematics(self.m, self.d)
        err = np.zeros(self.m.nv)
        mujoco.mj_differentiatePos(self.m, err, 1.0, self.d.qpos, q_r)
        pose = float(np.sum(err[self.joint_dofs] ** 2))
        vel = float(np.sum((v_r - self.d.qvel)[self.joint_dofs] ** 2))
        pts, pts_r = self._points(self.d), self._points(rd)
        end = float(np.mean(np.sum((pts - pts_r) ** 2, axis=1)))
        com = float(np.sum((self.d.subtree_com[1] - rd.subtree_com[1]) ** 2))
        k, w = self.cfg.kernels, self.cfg.weights
        r = (w["pose"] * np.exp(-k["pose"] * pose) + w["vel"] * np.exp(-k["vel"] * vel)
             + w["end"] * np.exp(-k["end"] * end) + w["com"] * np.exp(-k["com"] * com))  # fmt: skip
        drift = max(np.linalg.norm(self.d.qpos[:3] - q_r[:3]),
                    float(np.max(np.linalg.norm(pts - pts_r, axis=1))))  # fmt: skip
        return float(r), {"terminated": bool(drift > self.cfg.term_dist), "pose_err": pose}

    def _observe(self) -> np.ndarray:
        d = self.d
        R = d.xmat[self.m.body("pelvis").id].reshape(3, 3)
        up = R.T @ np.array([0.0, 0.0, 1.0])
        lin = R.T @ d.qvel[:3]
        ang = d.qvel[3:6]  # free joint angular velocity is already in the body frame
        q_r, _ = self._ref_state(self.time + self.ctrl_dt)
        err = np.zeros(self.m.nv)
        mujoco.mj_differentiatePos(self.m, err, 1.0, d.qpos, q_r)
        root_err = R.T @ err[:3]
        phase = self.time / self.ref.duration
        return np.concatenate([
            [d.qpos[2], phase, np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase),
             self.helper_scale],
            up, lin, ang, d.qpos[7:], d.qvel[self.joint_dofs], err[self.joint_dofs], root_err,
            err[3:6],  # root rotation error, already in the pelvis frame
        ]).astype(np.float32)  # fmt: skip


def parse_env(items: list[str]) -> dict:
    """`key=value` pairs -> EnvConfig overrides; values parsed as JSON (true, 2.0, ...),
    and `root_bandwidth_hz=2` becomes root_bandwidth = 2 pi x 2 rad/s."""
    out = {}
    for item in items:
        key, val = item.split("=", 1)
        v = json.loads(val)
        if key == "root_bandwidth_hz":
            key, v = "root_bandwidth", 2 * np.pi * v
        if key not in EnvConfig.__dataclass_fields__:
            raise SystemExit(f"unknown EnvConfig field {key!r}")
        out[key] = v
    return out
