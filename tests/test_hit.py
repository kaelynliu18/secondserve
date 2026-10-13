from __future__ import annotations

import mujoco
import numpy as np

from secondserve.ball.model import DEFAULT_STRINGS
from secondserve.sim.hit import RacketAtContact, hit, racket_at_contact

_XML = """<mujoco><worldbody><body name="racket"><freejoint/>
<geom type="box" size="0.01 0.1 0.15" mass="0.3"/></body></worldbody></mujoco>"""


def test_racket_state_from_poses_has_known_velocity_and_face() -> None:
    m = mujoco.MjModel.from_xml_string(_XML)
    # Racket turned 90 deg about z, so its x axis (face normal) points along world +y,
    # moving at 30 m/s along -y: the hitting face is the -y side.
    quat = np.array([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])
    t = np.arange(5) / 200.0
    qpos = np.array([np.r_[0.0, -30.0 * tk, 2.5, quat] for tk in t])
    local = np.array([0.0, 0.0, 0.1])
    r = racket_at_contact(m, qpos, t, 0.011, "racket", local)
    assert np.allclose(r.velocity, [0, -30, 0])
    assert np.allclose(r.normal, [0, -1, 0])
    assert np.allclose(r.point, [0, -30 * 0.011, 2.6])


def test_swinging_racket_velocity_is_close_at_a_coarse_frame_rate() -> None:
    """Racket head on a 0.9 m arc at 33 rad/s (30 m/s), sampled at 90 Hz: the head turns
    about 20 degrees per frame. Velocity direction must be within 1 degree, size within 2%."""
    m = mujoco.MjModel.from_xml_string(_XML)
    w, radius, tc = 33.0, 0.9, 0.0503
    t = np.arange(10) / 90.0
    qpos = []
    for tk in t:
        a = w * tk  # rotation about world x; body z points from the pivot to the head
        quat = np.array([np.cos(a / 2), np.sin(a / 2), 0, 0])
        qpos.append(np.r_[0.0, 0.0, 0.0, quat])
    r = racket_at_contact(m, np.array(qpos), t, tc, "racket", np.array([0, 0, radius]))
    a = w * tc
    true_v = w * radius * np.array([0, -np.cos(a), -np.sin(a)])
    cos = r.velocity @ true_v / np.linalg.norm(r.velocity) / np.linalg.norm(true_v)
    assert np.degrees(np.arccos(min(cos, 1.0))) < 1.0
    assert abs(np.linalg.norm(r.velocity) / np.linalg.norm(true_v) - 1) < 0.02


def test_square_hit_on_a_dropping_ball_gives_the_apparent_cor_speed() -> None:
    e = DEFAULT_STRINGS.e_apparent
    r = RacketAtContact(np.zeros(3), np.array([0.0, 30.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    out = hit(r)
    assert np.isclose(out["velocity"][1], (1 + e) * 30.0)  # normal: v_out = e v_in + (1+e) V
    assert out["face_to_path"] < 1e-9
    assert abs(out["velocity"][2]) < 1.0  # grip only slows the drop
