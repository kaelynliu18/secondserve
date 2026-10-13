"""Hand-computed known answers for the ball impact and flight model."""

from __future__ import annotations

import numpy as np
import pytest

from secondserve.ball.model import (
    NET_Y,
    BallParams,
    ImpactParams,
    fly,
    impact,
    in_service_box,
)

B = BallParams()
NO_FRICTION_LIMIT = ImpactParams(friction=1e9)


def test_serve_impact_ball_at_rest() -> None:
    # Design 7.3: v_in = 0, V = 40 m/s, e_A = 0.4 -> v_out = 1.4 * 40 = 56 m/s along n.
    v, w = impact(np.zeros(3), np.zeros(3), np.array([0, 40.0, 0]), np.array([0, 1.0, 0]))
    assert np.allclose(v, [0, 56.0, 0])
    assert np.allclose(w, 0)


def test_incoming_ball_adds_e_times_v_in() -> None:
    # Ball arriving at 10 m/s against the face: 0.4 * 10 + 1.4 * 40 = 60 m/s.
    v, _ = impact(
        np.array([0, -10.0, 0]), np.zeros(3), np.array([0, 40.0, 0]), np.array([0, 1.0, 0])
    )
    assert np.allclose(v, [0, 60.0, 0])


def test_ball_not_approaching_is_an_error() -> None:
    with pytest.raises(ValueError):
        impact(np.array([0, 50.0, 0]), np.zeros(3), np.array([0, 40.0, 0]), np.array([0, 1.0, 0]))


def test_brushing_impact_leaves_rolling_with_hand_computed_spin() -> None:
    # Racket moves 40 m/s along n (+y) and 10 m/s up the face (+z); ball at rest.
    # Grip (e_T = 0): v_t' = alpha/(1+alpha) * 10, spin = 10 / ((1+alpha) R).
    a, R = B.inertia_factor, B.radius
    v, w = impact(np.zeros(3), np.zeros(3), np.array([0, 40.0, 10.0]), np.array([0, 1.0, 0]),
                  strings=NO_FRICTION_LIMIT)  # fmt: skip
    assert np.isclose(v[1], 56.0)
    assert np.isclose(v[2], a / (1 + a) * 10.0)
    assert np.isclose(np.linalg.norm(w), 10.0 / ((1 + a) * R))
    # Topspin for a ball going +y with the racket brushing up: w along -x.
    assert w[0] < 0 and np.isclose(abs(w[0]), np.linalg.norm(w))
    # Contact point leaves with zero sliding velocity relative to the racket.
    u = v - np.array([0, 40.0, 10.0]) + np.cross(w, -R * np.array([0, 1.0, 0]))
    assert abs(u[2]) < 1e-9


def test_friction_caps_tangential_impulse() -> None:
    strings = ImpactParams(friction=0.01)
    v, _ = impact(np.zeros(3), np.zeros(3), np.array([0, 40.0, 10.0]), np.array([0, 1.0, 0]),
                  strings=strings)  # fmt: skip
    assert np.isclose(v[2], 0.01 * 56.0)  # |J_t| = mu * J_n


def test_vacuum_flight_is_a_parabola() -> None:
    v0 = np.array([0, 20.0, 5.0])
    f = fly(np.array([0, 0, 2.0]), v0, np.zeros(3), drag=False, lift=False)
    # Hand-computed: z(t) = 2 + 5t - 4.905 t^2 = R  ->  t = (5 + sqrt(25 + 4*4.905*(2-R)))/9.81
    t = (5 + np.sqrt(25 + 4 * 4.905 * (2 - B.radius))) / 9.81
    assert np.isclose(f.landing[1], 20.0 * t, atol=1e-6)
    assert np.isclose(f.t[-1], t, atol=1e-6)


def test_drag_gives_the_right_terminal_speed() -> None:
    f = fly(np.array([0, 0, 500.0]), np.zeros(3), np.zeros(3), lift=False, t_max=30.0)
    v_term = np.sqrt(2 * B.mass * 9.81 / (B.air_density * B.drag_coefficient * B.area))
    assert np.isclose(np.linalg.norm(f.vel[-1]), v_term, rtol=1e-3)


def test_energy_only_decreases_with_drag_and_lift() -> None:
    f = fly(np.array([0, 0, 2.8]), np.array([0, 50.0, -3.0]), np.array([-300.0, 0, 0]))
    e = 0.5 * np.sum(f.vel**2, axis=1) + 9.81 * f.pos[:, 2]
    assert np.all(np.diff(e) <= 1e-9)


def test_topspin_lands_shorter_than_flat() -> None:
    p0, v0 = np.array([0, 0, 2.8]), np.array([0, 45.0, -2.0])
    flat = fly(p0, v0, np.zeros(3))
    top = fly(p0, v0, np.array([-300.0, 0, 0]))
    assert top.landing[1] < flat.landing[1]


def test_net_clearance_and_service_box() -> None:
    # Vacuum, launched level from 3 m at 40 m/s: at the net z = 3 - 4.905 (y/40)^2.
    f = fly(np.array([0.5, 0, 3.0]), np.array([-0.5, 40.0, 0]), np.zeros(3), drag=False, lift=False)
    z_net = 3.0 - 4.905 * (NET_Y / 40.0) ** 2
    assert np.isclose(f.net_clearance, z_net - B.radius - 0.914, atol=1e-6)
    assert in_service_box(np.array([-2.0, 15.0, 0])) and not in_service_box(
        np.array([2.0, 15.0, 0])
    )
    assert not in_service_box(np.array([-2.0, 19.0, 0])) and not in_service_box(None)
