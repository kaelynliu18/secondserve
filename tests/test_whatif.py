"""Known answers for the what-if objective and levers."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from secondserve.sim.optim import OptimConfig, window_cost
from secondserve.whatif.levers import apply_lever


def _out(speeds: list[float], t: list[float]) -> dict:
    n = len(t)
    zeros = np.zeros(n)
    return {"joint_mse": zeros, "pelvis_err": zeros, "t": np.array(t),
            "racket_speed": np.array(speeds)}  # fmt: skip


def test_speed_term_rewards_a_faster_racket_near_contact() -> None:
    cfg = OptimConfig(speed_weight=0.1, contact_t=0.5, speed_ref=30.0)
    t = [0.48, 0.5, 0.52]
    assert window_cost(_out([0, 30, 0], t), 3, cfg, ctrl_dt=0.02) == pytest.approx(-0.1)
    assert window_cost(_out([0, 33, 0], t), 3, cfg, ctrl_dt=0.02) == pytest.approx(-0.11)


def test_speed_term_ignores_a_window_that_misses_contact() -> None:
    cfg = OptimConfig(speed_weight=0.1, contact_t=0.9, speed_ref=30.0)
    assert window_cost(_out([50, 50, 50], [0.1, 0.2, 0.3]), 3, cfg, ctrl_dt=0.1) == 0.0


def test_fast_racket_away_from_contact_earns_nothing() -> None:
    cfg = OptimConfig(speed_weight=0.1, contact_t=0.5, speed_ref=30.0)
    t = [0.1, 0.5, 0.9]
    assert window_cost(_out([99, 30, 99], t), 3, cfg, ctrl_dt=0.02) == pytest.approx(-0.1)


def _model() -> mujoco.MjModel:
    joints = "".join(
        f'<joint name="{n}" type="hinge" axis="0 1 0" limited="true" range="-1 2"/>'
        for n in ("r_knee_y", "l_knee_y", "r_wrist_y", "r_wrist_x")
    )
    return mujoco.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian"/><worldbody><body>{joints}<geom size="0.1"/></body>'
        "</worldbody></mujoco>"
    )


def test_knee_lever_allows_the_share_of_the_dip_from_the_start() -> None:
    m = _model()
    q = np.zeros((5, 4))
    q[:, 0] = [0.9, 0.2, 1.0, 1.2, 0.5]  # start at frame 1, peak 1.2: half the dip is 0.7
    apply_lever(m, q, "knee:0.5", start_frame=1, contact_frame=4)
    np.testing.assert_allclose(m.jnt_range[m.joint("r_knee_y").id], [-1.0, 0.7])
    np.testing.assert_allclose(m.jnt_range[m.joint("l_knee_y").id], [-1.0, 0.0])


def test_wrist_lever_keeps_the_wrist_between_start_and_contact() -> None:
    m = _model()
    q = np.zeros((5, 4))
    q[:, 2] = [0.0, 0.1, -1.0, -1.4, -0.5]
    apply_lever(m, q, "wrist", start_frame=1, contact_frame=4)
    np.testing.assert_allclose(m.jnt_range[m.joint("r_wrist_y").id], [-0.5, 0.1])


def test_lever_limit_stops_a_driven_joint() -> None:
    xml = """<mujoco><compiler angle="radian"/><option timestep="0.00111" gravity="0 0 0"/>
    <worldbody><body><joint name="r_wrist_y" type="hinge" axis="0 1 0" limited="true"
    range="-3 3"/><joint name="r_wrist_x" type="hinge" axis="1 0 0" limited="true" range="-3 3"/>
    <inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/></body></worldbody>
    <actuator><motor joint="r_wrist_y" gear="5"/></actuator></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    q = np.zeros((3, 2))
    q[2, 0] = 0.5
    apply_lever(m, q, "wrist", start_frame=0, contact_frame=2)
    d = mujoco.MjData(m)
    peak = 0.0
    for _ in range(900):
        d.ctrl[0] = 1.0
        mujoco.mj_step(m, d)
        peak = max(peak, d.qpos[0])
    assert peak < 0.5 + np.radians(3.0)


def test_unknown_lever_is_refused() -> None:
    with pytest.raises(ValueError):
        apply_lever(_model(), np.zeros((2, 4)), "toss", 0, 1)
