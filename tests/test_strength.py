"""Known answers for the speed-dependent strength model."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from secondserve.sim.strength import SpeedCurve, limit_ctrl, strength_for_motion

CURVE = SpeedCurve()


def test_curve_known_values() -> None:
    # Hand-computed: g(0.25) = 0.75 / (1 + 4 * 0.25) = 0.375.
    x = np.array([0.0, 0.25, 1.0, 1.5])
    np.testing.assert_allclose(CURVE.factor(x), [1.0, 0.375, 0.0, 0.0])


def test_curve_falls_with_speed_and_levels_off_lengthening() -> None:
    g = CURVE.factor(np.linspace(-20.0, 1.0, 2001))
    assert np.all(np.diff(g) <= 1e-12)
    assert g[0] == pytest.approx(CURVE.eccentric_max, abs=0.01)
    assert g.max() < CURVE.eccentric_max


def test_curve_slope_is_continuous_at_rest() -> None:
    h = 1e-6
    above = (CURVE.factor(h) - 1.0) / h
    below = (1.0 - CURVE.factor(-h)) / h
    assert above == pytest.approx(-(1.0 + CURVE.gamma), rel=1e-3)
    assert below == pytest.approx(above, rel=1e-3)


def test_torque_against_motion_is_limited_like_lengthening() -> None:
    ctrl = limit_ctrl(
        np.array([100.0]), np.array([-5.0]), np.array([10.0]), np.array([10.0]), CURVE
    )
    assert 1.0 < ctrl[0] < CURVE.eccentric_max


def _spin_up(limited: bool, steps: int = 4000) -> float:
    """Final speed of a free hinge at full torque, rad/s."""
    xml = """<mujoco><option timestep="0.001" gravity="0 0 0"/><worldbody><body>
    <joint name="j" type="hinge" axis="0 1 0"/>
    <inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
    </body></worldbody><actuator><motor joint="j" gear="10" ctrlrange="-2 2"/></actuator>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    ceiling, top = np.array([10.0]), np.array([30.0])
    for _ in range(steps):
        want = np.array([1000.0])
        d.ctrl[:] = limit_ctrl(want, d.qvel, ceiling, top, CURVE) if limited else 1.0
        mujoco.mj_step(m, d)
    return float(d.qvel[0])


def test_a_joint_cannot_pass_its_top_speed() -> None:
    assert _spin_up(limited=False) == pytest.approx(400.0, rel=0.01)  # 10 N m / 0.1 kg m2 x 4 s
    final = _spin_up(limited=True)
    assert 29.0 < final <= 30.0


def test_strength_covers_the_motion_at_its_speeds() -> None:
    # 10 N m at rest needs 10; 6 N m at x = 0.25 needs 6 / 0.375 = 16.
    tau = np.array([[10.0], [6.0]])
    omega = np.array([[0.0], [5.0]])
    top = np.array([20.0])
    tau_0 = strength_for_motion(tau, omega, top, CURVE)
    assert tau_0[0] == pytest.approx(16.0)
    ctrl = limit_ctrl(tau, omega, tau_0, top, CURVE)
    np.testing.assert_allclose(ctrl * tau_0, tau)


def test_noise_near_top_speed_cannot_set_a_huge_strength() -> None:
    tau_0 = strength_for_motion(np.array([[1.0]]), np.array([[19.9]]), np.array([20.0]), CURVE)
    assert tau_0[0] == pytest.approx(10.0)
