from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from secondserve.sim.clips import bath_clip, ground_reference
from secondserve.sim.env import EnvConfig, TrackingEnv
from secondserve.sim.tracking import Reference


@pytest.mark.data
def test_grounding_puts_planted_soles_on_the_floor_whatever_the_recorded_height(
    bath_serves,
) -> None:
    """Known answer: the same serve recorded 1 cm higher grounds to the same root height
    while standing (first 0.5 s), and the joint angles are never changed."""
    clip = bath_clip(39)
    g = ground_reference(clip.sim, clip.ref)
    lifted = clip.ref.qpos.copy()
    lifted[:, 2] += 0.01  # with the 1.5 cm recorded hover, inside the 3 cm cap
    g2 = ground_reference(clip.sim, Reference.from_qpos(clip.sim, lifted, clip.ref.rate_hz))
    stand = slice(0, int(0.5 * clip.ref.rate_hz))
    assert np.allclose(g2.qpos[stand, 2], g.qpos[stand, 2], atol=0.002)
    assert np.allclose(g.qpos[:, 3:], clip.ref.qpos[:, 3:])
    assert np.abs(g.qpos[:, 2] - clip.ref.qpos[:, 2]).max() <= 0.03 + 1e-9


@pytest.mark.data
def test_foot_plant_lowers_each_hovering_foot_level_on_the_serve_body(bath_serves) -> None:
    """Serve body (bent knees), body lifted 2 cm at two stance frames, pelvis held: every
    sole the recording has on the floor accelerates down, none turns up (a force pushed
    through the leg sent the toes down and the heel up)."""
    clip = bath_clip(39)
    clip = replace(clip, ref=ground_reference(clip.sim, clip.ref))
    cfg = EnvConfig(plant_gain_bw_per_m=10.0, support_follows_recording=True)
    env = TrackingEnv(clip.sim, clip.ref, clip.end_points, config=cfg)
    m, d = env.m, env.d
    jp = np.zeros((3, m.nv))
    for t in (0.3, 0.9):
        q, _ = env._ref_state(t)
        d.qpos[:], d.qvel[:] = q, 0.0
        d.qpos[2] += 0.02
        mujoco.mj_forward(m, d)
        tau = env._plant_torque(t)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        j = ~env.root
        qacc = np.zeros(m.nv)
        qacc[j] = np.linalg.solve(M[np.ix_(j, j)], tau[j])
        f = int(round(t * clip.ref.rate_hz))
        acc = []
        for i, g in enumerate(env._plant["soles"]):
            if env._plant["on"][f, i]:
                p = d.geom_xpos[g] - [0.0, 0.0, m.geom_size[g, 0]]
                mujoco.mj_jac(m, d, jp, None, p, int(m.geom_bodyid[g]))
                acc.append((jp @ qacc)[2])
        assert acc and max(acc) < 0.0
