"""Tracking environment: a policy drives the personal body to follow one reference clip.

DeepMimic-style (Peng et al. 2018) on our body:
- Action: PD-target offsets (tangent space) added to the next reference pose for every
  joint dof. Joint torque is
  PD to the target, clipped at each dof's ceiling, so torque = activation x ceiling.
  A pelvis "helper" (residual force control, Yuan and Kitani 2020) is automatic, not a
  policy output: a soft PD toward the reference pelvis pose plus gravity compensation,
  scaled by `helper_scale`, which is annealed to zero during training; the twin is
  evaluated with it at zero (design section 7.1). A helper the policy had to learn to use
  gave almost no support early on (decision 014).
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

from dataclasses import dataclass, field

import mujoco
import numpy as np

from secondserve.sim.tracking import Reference, dof_names

G = 9.81


@dataclass
class EnvConfig:
    control_hz: float = 90.0
    action_scale: float = 0.5  # rad of PD-target offset per unit action
    pd_bandwidth: float = 40.0  # rad/s; Kp = I w^2, Kd = 2 I w per dof (critically damped)
    helper_bandwidth: float = 10.0  # rad/s, pelvis PD of the automatic helper
    term_dist: float = 0.5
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
        self.m, self.ref, self.cfg = model, ref, config or EnvConfig()
        self.d = mujoco.MjData(model)
        self.rng = np.random.default_rng(seed)
        names = dof_names(model)
        self.root = np.array([n.startswith("root_") for n in names])
        self.joint_dofs = np.where(~self.root)[0]
        self.act_dof = np.array([names.index(model.actuator(i).name) for i in range(model.nu)])
        self.ceiling = np.array([np.abs(model.actuator_gear[i, :3]).max() for i in range(model.nu)])
        # Gains scaled by each dof's effective inertia (mass-matrix diagonal at the first
        # reference pose), so light distal segments (hand, racket) get the same bandwidth
        # as the trunk. Gains proportional to torque ceilings were unstable on them at this
        # timestep.
        tmp = mujoco.MjData(model)
        tmp.qpos[:] = ref.qpos[0]
        mujoco.mj_forward(model, tmp)
        full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, tmp, full)
        inertia = np.diag(full)[self.act_dof]
        w = self.cfg.pd_bandwidth
        self.kp, self.kd = inertia * w**2, 2 * inertia * w
        # Damping is integrated implicitly (joint damping + implicitfast): explicit damping
        # went unstable once the helper lifted the feet and the floating base made distal
        # joints far lighter than their mass-matrix diagonal. The explicit part
        # (Kp e + Kd v_ref) is clipped at the ceiling; the implicit -Kd qdot part is not,
        # but it only dissipates energy (decision 014).
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.dof_damping[self.act_dof] = self.kd
        self.substeps = max(1, round(1.0 / (self.cfg.control_hz * model.opt.timestep)))
        self.ctrl_dt = self.substeps * model.opt.timestep
        self.end_points = end_points
        self.mass = float(model.body_subtreemass[model.body("pelvis").id])
        self.helper_scale = 1.0
        self.n_act = len(self.joint_dofs)
        self.root_inertia = np.diag(full)[3:6]
        self.time = 0.0
        self._ref_d = mujoco.MjData(model)
        self.obs_dim = len(self._observe())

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
        self.time = f / self.ref.rate_hz
        q, v = self._ref_state(self.time)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:], self.d.qvel[:] = q, v
        mujoco.mj_forward(self.m, self.d)
        self.helper_used = np.zeros(6)
        return self._observe()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        a = np.clip(action, -1.0, 1.0)
        t_next = self.time + self.ctrl_dt
        q_tgt, v_tgt = self._ref_state(t_next)
        offset = np.zeros(self.m.nv)
        offset[self.joint_dofs] = self.cfg.action_scale * a
        q_ref_next = q_tgt.copy()
        mujoco.mj_integratePos(self.m, q_tgt, offset, 1.0)
        err = np.zeros(self.m.nv)
        bad_before = self._bad_count()
        for _ in range(self.substeps):
            helper = self._helper(q_ref_next, v_tgt)
            mujoco.mj_differentiatePos(self.m, err, 1.0, self.d.qpos, q_tgt)
            tau = self.kp * err[self.act_dof] + self.kd * v_tgt[self.act_dof]
            self.d.ctrl[:] = np.clip(tau / self.ceiling, -1.0, 1.0)
            self.d.qfrc_applied[:] = 0.0
            self.d.qfrc_applied[self.root] = helper
            mujoco.mj_step(self.m, self.d)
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
                },
            )
        reward, info = self._reward()
        info["helper_bw"] = float(np.linalg.norm(helper[:3]) / (self.mass * G))
        done = info["terminated"] or self.time >= self.ref.duration - self.ctrl_dt
        info["truncated"] = done and not info["terminated"]
        return self._observe(), reward, done, info

    def _bad_count(self) -> int:
        W = mujoco.mjtWarning
        return sum(
            self.d.warning[w].number for w in (W.mjWARN_BADQPOS, W.mjWARN_BADQVEL, W.mjWARN_BADQACC)
        )

    # -- reward and observation -----------------------------------------------------------
    def _helper(self, q_ref: np.ndarray, v_ref: np.ndarray) -> np.ndarray:
        """Pelvis generalised force (world-frame force, body-frame torque), scaled."""
        if self.helper_scale == 0.0:
            return np.zeros(6)
        e = np.zeros(self.m.nv)
        mujoco.mj_differentiatePos(self.m, e, 1.0, self.d.qpos, q_ref)
        w = self.cfg.helper_bandwidth
        dv = v_ref[:6] - self.d.qvel[:6]
        force = self.mass * (w**2 * e[:3] + 2 * w * dv[:3] + np.array([0.0, 0.0, G]))
        torque = self.root_inertia * (w**2 * e[3:6] + 2 * w * dv[3:6])
        return self.helper_scale * np.r_[force, torque]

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
