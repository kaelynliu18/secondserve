"""Tracking environment and PPO: shapes, determinism, termination, and a known-answer task."""

from __future__ import annotations

import copy

import mujoco
import numpy as np

from secondserve.sim.env import EnvConfig, TrackingEnv
from secondserve.sim.ppo import PPOConfig, RunningNorm, train
from secondserve.sim.tracking import Reference, build_sim_model, dof_names, foot_contacts
from tests.test_body_model import _toy_segments
from tests.test_tracking import _kin_model, _smooth_motion


def _env(seed: int = 0, config: EnvConfig | None = None, ceiling: float = 200.0) -> TrackingEnv:
    kin = _kin_model()
    q = _smooth_motion(kin, T=60)
    q[:, 2] = 0.95  # standing height for the toy body (legs ~0.85 m, soles below)
    ref = Reference.from_qpos(kin, q, 120.0)
    segs = _toy_segments()
    ceil = {n: ceiling for n in dof_names(kin) if not n.startswith("root_")}
    sim = build_sim_model(segs, ceil, foot_contacts(kin, q, segs), timestep=1 / 1200)
    ends = {"l_hand": ("l_hand", np.array([0, 0, -0.3])), "r_foot": ("r_foot", np.zeros(3))}
    return TrackingEnv(sim, ref, ends, config=config, seed=seed)


def test_env_shapes_and_deterministic_reset() -> None:
    env = _env()
    o1 = env.reset(start_frame=0)
    assert o1.shape == (env.obs_dim,) and o1.dtype == np.float32
    a = np.zeros(env.n_act)
    o, r, d, info = env.step(a)
    assert o.shape == o1.shape and np.isfinite(o).all() and np.isfinite(r)
    o2 = env.reset(start_frame=0)
    assert np.allclose(o1, o2)


def test_env_terminates_when_pushed_away() -> None:
    env = _env()
    env.reset(start_frame=0)
    env.helper_scale = 0.0
    env.d.qvel[0] = 5.0  # shove the pelvis sideways at 5 m/s
    a = np.zeros(env.n_act)
    done, n = False, 0
    while not done and n < 200:
        _, _, done, info = env.step(a)
        n += 1
    assert info["terminated"]


class _Bandit:
    """Known answer: reward is highest at action = 0.3 in every dimension."""

    obs_dim, n_act = 3, 2

    def __init__(self, seed: int) -> None:
        self.helper_scale = 1.0

    def reset(self) -> np.ndarray:
        return np.zeros(3, np.float32)

    def step(self, a: np.ndarray):
        return np.zeros(3, np.float32), float(-np.sum((a - 0.3) ** 2)), True, {}


def test_ppo_learns_a_bandit() -> None:
    cfg = PPOConfig(n_envs=16, rollout_steps=16, total_steps=16 * 16 * 60, epochs=4,
                    minibatches=4, lr=3e-3, hidden=(16,), init_log_std=-0.5)  # fmt: skip
    net, norm = train(_Bandit, cfg, log=lambda s: None)
    a = net.act(norm(np.zeros((1, 3))), deterministic=True)[0]
    assert np.allclose(a, 0.3, atol=0.1), a


def test_running_norm_matches_batch_statistics() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, (1000, 4))
    n = RunningNorm(4)
    for chunk in np.array_split(x, 7):
        n.update(chunk)
    assert np.allclose(n.mean, x.mean(0), atol=1e-3) and np.allclose(n.var, x.var(0), rtol=1e-2)


def test_every_joint_dof_has_a_motor() -> None:
    env = _env()
    assert env.m.nu == len(env.joint_dofs)
    assert sorted(env.act_dof.tolist()) == env.joint_dofs.tolist()


def test_uncapped_full_helper_holds_the_pelvis_exactly() -> None:
    # Computed torque with its whole root part applied by the helper (ground support off,
    # so the helper is not sharing the load with the feet) and torque ceilings that do not
    # bind: the pelvis follows the reference.
    cfg = EnvConfig(helper_force_cap_bw=1e3, helper_torque_cap_bw_m=1e3, ground_support=False)
    env = _env(config=cfg, ceiling=1e4)
    env.reset(start_frame=0)
    env.helper_scale = 1.0
    for _ in range(20):
        _, _, _, info = env.step(np.zeros(env.n_act))
        q_r, _ = env._ref_state(env.time)
        assert not info.get("unstable")
        assert np.linalg.norm(env.d.qpos[:3] - q_r[:3]) < 0.01


def test_helper_respects_its_cap() -> None:
    env = _env()  # the toy's hard swinging needs more than the 3 BW default cap
    env.reset(start_frame=0)
    env.helper_scale = 1.0
    for _ in range(5):
        _, _, _, info = env.step(np.zeros(env.n_act))
        assert info["helper_bw"] <= env.cfg.helper_force_cap_bw + 1e-9


def test_unstable_step_ends_the_episode() -> None:
    env = _env()
    env.reset(start_frame=0)
    env.d.qvel[:] = 1e12  # force a numerical blow-up
    _, r, done, info = env.step(np.zeros(env.n_act))
    assert done and info.get("unstable") and r == 0.0


class _ZeroIsBest:
    """Known answer: any action away from zero is penalised, with noisy rewards."""

    obs_dim, n_act = 4, 8

    def __init__(self, seed: int) -> None:
        self.helper_scale = 1.0
        self.rng = np.random.default_rng(seed)

    def reset(self) -> np.ndarray:
        return self.rng.normal(size=4).astype(np.float32)

    def step(self, a: np.ndarray):
        r = float(1.0 - 0.1 * np.sum(a**2) + 0.5 * self.rng.normal())
        return self.reset(), r, True, {}


def test_ppo_keeps_outputs_near_a_zero_optimum() -> None:
    # Sanity check only: outputs stay near the optimum (zero) under noisy rewards and small
    # exploration noise. It does NOT reproduce the saturation seen on the tracker (the old
    # tanh design passes it too); that is checked on the real clip (decision 014).
    cfg = PPOConfig(n_envs=16, rollout_steps=16, total_steps=16 * 16 * 80, epochs=5,
                    minibatches=4, hidden=(32, 32), init_log_std=-2.3,
                    final_log_std=-3.2)  # fmt: skip
    net, norm = train(_ZeroIsBest, cfg, log=lambda s: None)
    obs = np.random.default_rng(1).normal(size=(64, 4))
    a = net.act(norm(obs), deterministic=True)
    assert np.abs(a).mean() < 0.2 and np.abs(a).max() < 1.0, np.abs(a).mean()


def _standing_env(ground_support: bool) -> TrackingEnv:
    """The toy body holding its first pose still, soles calibrated onto the floor."""
    kin = _kin_model()
    q = np.repeat(_smooth_motion(kin, T=60)[:1], 120, axis=0)
    q[:, 2] = 0.95
    ref = Reference.from_qpos(kin, q, 120.0)
    segs = _toy_segments()
    ceil = {n: 200.0 for n in dof_names(kin) if not n.startswith("root_")}
    sim = build_sim_model(segs, ceil, foot_contacts(kin, q, segs), timestep=1 / 1200)
    ends = {"r_foot": ("r_foot", np.zeros(3)), "l_foot": ("l_foot", np.zeros(3))}
    return TrackingEnv(sim, ref, ends, config=EnvConfig(ground_support=ground_support))


def test_ground_support_carries_body_weight_in_stance() -> None:
    # Known answer: standing still, the feet must supply the whole root load (body weight),
    # leaving the helper nothing; without ground support the root needs the full weight.
    weight = None
    for support in (False, True):
        env = _standing_env(support)
        env.reset(start_frame=0)
        if support:  # settle onto the floor, so the soles are in the contact list
            env.helper_scale = 0.0
            for _ in range(3):
                env.step(np.zeros(env.n_act))
        weight = env.mass * 9.81
        root_force = np.linalg.norm(env._computed_torque(env.time)[env.root][:3])
        if support:
            assert root_force < 0.02 * weight, root_force / weight
        else:
            assert abs(root_force - weight) < 0.05 * weight, root_force / weight


def test_ground_support_lets_the_body_stand_without_help() -> None:
    env = _standing_env(True)
    env.reset(start_frame=0)
    env.helper_scale = 0.0
    for _ in range(90):  # one second
        _, _, done, info = env.step(np.zeros(env.n_act))
        assert not done, info
    q_r, _ = env._ref_state(env.time)
    assert np.linalg.norm(env.d.qpos[:3] - q_r[:3]) < 0.02


def test_helper_scale_limits_the_force_in_body_weights() -> None:
    # The helper level scales the cap (3 BW at level 1), not the demanded force: at level 0.1
    # the applied force can never exceed 0.3 BW, however large the demand.
    env = _env()
    env.reset(start_frame=0)
    env.helper_scale = 0.1
    for _ in range(10):
        _, _, done, info = env.step(np.zeros(env.n_act))
        assert info["helper_bw"] <= 0.1 * env.cfg.helper_force_cap_bw + 1e-9
        if done:
            break


def test_stance_stiffness_damps_a_copy_of_the_model() -> None:
    base = _env()
    before = base.m.dof_damping.copy()
    env = TrackingEnv(base.m, base.ref, base.end_points, config=EnvConfig(stance_kappa=1.0))
    assert np.array_equal(base.m.dof_damping, before)  # the caller's model is untouched
    names = dof_names(env.m)
    legs = [i for i in env.joint_dofs if "knee" in names[i]]
    assert len(legs) and np.all(env.m.dof_damping[legs] > before[legs])
    ceil = dict(zip(env.act_dof.tolist(), env.ceiling, strict=True))
    k = dict(zip(env._stiff.tolist(), env._k, strict=True))
    assert all(np.isclose(k[i], 1.0 * ceil[i]) for i in legs)


def test_contact_options_apply_to_a_copy_of_the_model() -> None:
    env = _env(config=EnvConfig(elliptic_cone=True, impratio=10.0))
    assert env.m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and env.m.opt.impratio == 10.0
    caller = copy.deepcopy(env.m)
    caller.opt.cone, caller.opt.impratio = mujoco.mjtCone.mjCONE_PYRAMIDAL, 1.0
    TrackingEnv(caller, env.ref, env.end_points, EnvConfig(elliptic_cone=True, impratio=10.0))
    assert caller.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL and caller.opt.impratio == 1.0


def test_stance_leg_scale_softens_only_the_planted_leg() -> None:
    env = _env(config=EnvConfig(stance_kappa=4.0, stance_leg_scale=0.25))
    names = dof_names(env.m)
    s = env._stiff_scale({env.m.body("r_foot").id})
    stiff = [names[i] for i in env._stiff]
    for n, x in zip(stiff, np.broadcast_to(s, len(stiff)), strict=True):
        planted = n.startswith("r_") and ("hip" in n or "knee" in n)
        assert x == (0.25 if planted else 1.0), n
    assert np.allclose(env.m.dof_damping[env._stiff], env._damp0 + s * env._c)


def test_ankle_armature_applies_to_a_copy_of_the_model() -> None:
    env = _env(config=EnvConfig(ankle_armature=0.02))
    caller = copy.deepcopy(env.m)
    for j in range(caller.njnt):
        caller.dof_armature[caller.jnt_dofadr[j]] = 0.0
    e2 = TrackingEnv(caller, env.ref, env.end_points, EnvConfig(ankle_armature=0.02))
    ankle = [e2.m.jnt_dofadr[j] for j in range(e2.m.njnt) if "ankle" in e2.m.joint(j).name]
    assert ankle and np.allclose(e2.m.dof_armature[ankle], 0.02)
    assert np.allclose(caller.dof_armature, 0.0)


def test_fail_focus_starts_practice_just_before_recorded_falls() -> None:
    env = _env(config=EnvConfig(fail_focus=1.0, fail_lead=0.05))
    env._fails = [0.3]
    rate = env.ref.rate_hz
    for _ in range(20):
        env.reset()
        assert 0.3 - 0.05 - 1 / rate <= env.time <= 0.3 + 1 / rate
    plain = _env(config=EnvConfig())
    plain._fails = [0.3]
    starts = set()
    for _ in range(20):
        plain.reset()
        starts.add(round(plain.time, 3))
    assert len(starts) > 5  # uniform starts when fail_focus is 0


def test_leg_floor_raises_only_weak_leg_motors() -> None:
    env = _env(ceiling=50.0, config=EnvConfig(leg_floor_nm_per_kg=3.0))
    mass = float(env.m.body_subtreemass[env.m.body("pelvis").id])
    for i in range(env.m.nu):
        name, c = env.m.actuator(i).name, env.ceiling[i]
        leg = any(k in name for k in ("hip", "knee", "ankle"))
        assert np.isclose(c, max(50.0, 3.0 * mass)) if leg else np.isclose(c, 50.0), name


def test_recorded_contact_follows_the_recording() -> None:
    """Feet count as on the ground only while the recorded pose puts them there."""
    kin = _kin_model()
    q = _smooth_motion(kin, T=60)
    q[:, 2] = 0.95
    q[:, 7:] = q[0, 7:]  # standing still
    q[40:, 2] = 1.20  # the recorded body leaves the ground for the last 20 frames
    ref = Reference.from_qpos(kin, q, 120.0)
    segs = _toy_segments()
    ceil = {n: 200.0 for n in dof_names(kin) if not n.startswith("root_")}
    sim = build_sim_model(segs, ceil, foot_contacts(kin, q[:40], segs), timestep=1 / 1200)
    ends = {"r_foot": ("r_foot", np.zeros(3))}
    env = TrackingEnv(
        sim, ref, ends, EnvConfig(ground_support=True, support_follows_recording=True)
    )
    flags = np.array(list(env._rec_contact.values()))
    assert flags[:, :35].any(axis=0).all()
    assert not flags[:, 45:].any()


def test_own_need_raises_weak_motors_and_never_lowers() -> None:
    weak = _env(ceiling=1.0, config=EnvConfig(ground_support=True, own_need_margin=1.5))
    base = _env(ceiling=1.0, config=EnvConfig(ground_support=True))
    assert (weak.ceiling >= base.ceiling - 1e-9).all()
    assert (weak.ceiling > base.ceiling + 1e-6).any()  # 1 N m cannot carry the toy body
    strong = _env(ceiling=1e6, config=EnvConfig(ground_support=True, own_need_margin=1.5))
    assert np.allclose(strong.ceiling, 1e6)


def test_own_need_until_only_counts_the_need_up_to_that_time() -> None:
    """A shorter window can only lower the raised ceilings, never below the base ones."""
    cfg = dict(ground_support=True, own_need_margin=1.5)
    whole = _env(ceiling=1.0, config=EnvConfig(**cfg))
    early = _env(ceiling=1.0, config=EnvConfig(**cfg, own_need_until_s=0.05))
    base = _env(ceiling=1.0, config=EnvConfig(ground_support=True))
    assert (early.ceiling <= whole.ceiling + 1e-9).all()
    assert (early.ceiling >= base.ceiling - 1e-9).all()
    late = _env(ceiling=1.0, config=EnvConfig(**cfg, own_need_until_s=10.0))
    assert np.allclose(late.ceiling, whole.ceiling)


def test_foot_plant_presses_hovering_soles_down_with_leg_torques_only() -> None:
    """Known answer: the reference pose has the soles on the floor; lift the body 2 cm and
    the plant gives torque on the leg dofs only (none on the root, so no outside help), and
    that torque, with the pelvis held, brings each hovering foot down toward the floor. On
    the floor: no torque."""
    env = _env(config=EnvConfig(plant_gain_bw_per_m=10.0))
    names = dof_names(env.m)
    q, _ = env._ref_state(0.0)
    env.d.qpos[:], env.d.qvel[:] = q, 0.0
    mujoco.mj_forward(env.m, env.d)
    pl = env._plant
    on = pl["on"][0]
    assert on.any()
    h = [env.d.geom_xpos[g, 2] - env.m.geom_size[g, 0] for g in pl["soles"]]
    assert max(h[i] for i in np.where(on)[0]) < 0.01 + 1e-9
    env.d.qpos[2] = q[2] + 0.02
    mujoco.mj_forward(env.m, env.d)
    tau = env._plant_torque(0.0)
    legs = np.array([any(k in n for k in ("hip", "knee", "ankle")) for n in names])
    assert np.abs(tau[~legs]).max() == 0.0 and np.abs(tau[legs]).max() > 0.0
    # With the pelvis held (in the twin the other foot and the ground carry it) the leg
    # torques J^T F accelerate each sole along F: J M^-1 J^T is positive definite.
    M = np.zeros((env.m.nv, env.m.nv))
    mujoco.mj_fullM(env.m, env.d, M)
    qacc = np.zeros(env.m.nv)
    qacc[~env.root] = np.linalg.solve(M[np.ix_(~env.root, ~env.root)], tau[~env.root])
    jp = np.zeros((3, env.m.nv))
    by_foot: dict[int, list[float]] = {}
    for i in np.where(on)[0]:
        g = pl["soles"][i]
        p = env.d.geom_xpos[g] - [0.0, 0.0, env.m.geom_size[g, 0]]
        mujoco.mj_jac(env.m, env.d, jp, None, p, int(env.m.geom_bodyid[g]))
        by_foot.setdefault(int(env.m.geom_bodyid[g]), []).append((jp @ qacc)[2])
    for acc in by_foot.values():  # the toy's straight legs cannot lower a foot level
        assert np.mean(acc) < 0.0
    env.d.qpos[2] = q[2] - 0.01  # soles pressed into the floor: nothing to do
    mujoco.mj_forward(env.m, env.d)
    assert np.abs(env._plant_torque(0.0)).max() == 0.0


def test_frozen_dofs_ignore_the_action() -> None:
    def final(action: float, keys: tuple[str, ...]) -> np.ndarray:
        env = _env(config=EnvConfig(frozen_action_keys=keys))
        env.reset(start_frame=0)
        for _ in range(3):
            env.step(np.full(env.n_act, action))
        return env.d.qpos.copy()

    np.testing.assert_array_equal(final(1.0, ("",)), final(0.0, ("",)))
    assert not np.array_equal(final(1.0, ()), final(0.0, ()))


def test_firm_dofs_follow_the_recording_more_closely() -> None:
    # Pelvis held by an uncapped helper and ceilings that never bind (the toy body is unstable
    # once they do), so only the feedback differs: firm dofs' faster loop stays nearer the
    # recording (0.18 vs 0.44 deg mean on this toy, 2026-12-23).
    def tracking_error(cfg: EnvConfig) -> float:
        env = _env(config=cfg, ceiling=1e4)
        env.reset(start_frame=0)
        env.helper_scale = 1.0
        err = []
        for _ in range(20):
            _, _, done, info = env.step(np.zeros(env.n_act))
            assert not done and not info.get("unstable")
            q_ref, _ = env._ref_state(env.time)
            e = np.zeros(env.m.nv)
            mujoco.mj_differentiatePos(env.m, e, 1.0, env.d.qpos, q_ref)
            err.append(np.abs(e[env.act_dof]).mean())
        return float(np.mean(err))

    held = dict(helper_force_cap_bw=1e3, helper_torque_cap_bw_m=1e3, ground_support=False)
    frozen = tracking_error(EnvConfig(frozen_action_keys=("",), **held))
    firm = tracking_error(EnvConfig(firm_keys=("",), **held))
    assert firm < 0.5 * frozen


def test_key_lists_from_the_command_line_work() -> None:
    # --env passes JSON, so key fields arrive as lists, not tuples
    env = _env(config=EnvConfig(frozen_action_keys=["l_"], firm_keys=["r_"]))
    assert env._frozen.any() and env._firm.any()
