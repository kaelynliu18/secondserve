"""Analytic racket-ball impact and ball flight to the first bounce (design section 7.3).

All vectors are world frame (z up, +y from the server's baseline toward the net), metres,
seconds, radians. Spin vectors are angular velocity in rad/s.

Impact. The string bed is treated through its apparent coefficient of restitution e_A,
measured by firing a ball at a free racket, so racket recoil is already inside e_A and the
racket velocity used is its pre-impact velocity at the impact point. Along the string-bed
normal n, in the racket's frame the ball's normal velocity reverses and scales by e_A;
back in the world frame this gives v_out = e_A v_in + (1 + e_A) V_racket (Cross). Along the
face, the contact point's sliding velocity reverses and scales by a tangential coefficient
e_T (e_T = 0: the ball leaves rolling on the strings), limited by Coulomb friction mu times
the normal impulse; the same impulse sets the outgoing spin.

Flight. m dv/dt = m g - 0.5 rho C_D A |v| v + 0.5 rho C_L A |v| (w_hat x v), with C_L
proportional to the spin parameter S = R |w| / |v|. Spin decay in flight is neglected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

G = np.array([0.0, 0.0, -9.81])


@dataclass(frozen=True)
class BallParams:
    """Ball and air constants, SI units. Provenance per field in the comments.

    Values from Cross and Lindsey, measured on new balls (free flight, 128 shots):
    mass and diameter averages, C_D = 0.507 +/- 0.024 independent of speed and spin.
    lift_slope: C_L = lift_slope * S. Cross and Lindsey report C_L of 0.1 to 0.3 for S of
    0.14 to 0.53 without publishing the fit; 0.6 lies inside that range. Default, to be
    calibrated. inertia_factor: I = alpha m R^2 for a hollow rubber ball (thin shell 2/3,
    solid 2/5); 0.55 is a population default.
    """

    mass: float = 0.0580
    radius: float = 0.06568 / 2
    drag_coefficient: float = 0.507
    lift_slope: float = 0.6
    air_density: float = 1.21
    inertia_factor: float = 0.55

    @property
    def area(self) -> float:
        return float(np.pi * self.radius**2)


@dataclass(frozen=True)
class ImpactParams:
    """String-bed parameters. e_A 0.4 is the design's starting value (conventional rackets
    0.3 to 0.5), to be fitted per racket and impact location. e_T and mu are defaults."""

    e_apparent: float = 0.4
    e_tangential: float = 0.0
    friction: float = 0.4


DEFAULT_BALL = BallParams()
DEFAULT_STRINGS = ImpactParams()


def impact(
    ball_vel: np.ndarray,
    ball_spin: np.ndarray,
    racket_vel: np.ndarray,
    normal: np.ndarray,
    ball: BallParams = DEFAULT_BALL,
    strings: ImpactParams = DEFAULT_STRINGS,
) -> tuple[np.ndarray, np.ndarray]:
    """Outgoing ball velocity and spin, (3,) each.

    ball_vel, ball_spin: ball just before impact (m/s, rad/s).
    racket_vel: velocity of the racket at the impact point just before impact (m/s).
    normal: string-bed normal pointing out of the hitting face, toward where the ball goes.
    """
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    rel = np.asarray(ball_vel, float) - np.asarray(racket_vel, float)
    rel_n = float(rel @ n)
    if rel_n >= 0:
        raise ValueError("ball is not approaching the hitting face")
    m, R, alpha = ball.mass, ball.radius, ball.inertia_factor
    # Normal: relative normal velocity reverses, scaled by e_A.
    jn = m * (1 + strings.e_apparent) * (-rel_n)
    # Tangential: sliding velocity of the contact point (at -R n from the ball centre).
    r_c = -R * n
    u = rel + np.cross(ball_spin, r_c)
    u_t = u - (u @ n) * n
    # Impulse that makes u_t' = -e_T u_t, using du_t = J_t (1 + 1/alpha) / m.
    jt = -(1 + strings.e_tangential) * m * alpha / (1 + alpha) * u_t
    jt_max = strings.friction * jn
    if np.linalg.norm(jt) > jt_max:
        jt *= jt_max / np.linalg.norm(jt)
    v_out = np.asarray(ball_vel, float) + (jn * n + jt) / m
    w_out = np.asarray(ball_spin, float) + np.cross(r_c, jt) / (alpha * m * R**2)
    return v_out, w_out


@dataclass
class Flight:
    """t: (N,) s. pos, vel: (N, 3). landing: (3,) position at the bounce, or None if the
    ball has not landed within the time limit. net_clearance: height above the net top at
    the net plane (m), None if the ball never reaches it."""

    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    landing: np.ndarray | None
    net_clearance: float | None


# Court (ITF): baseline to net 11.885 m, net 0.914 m high at the centre, service line
# 6.40 m beyond the net, singles half-width 4.115 m.
NET_Y = 11.885
NET_HEIGHT_CENTRE = 0.914
SERVICE_LINE_Y = NET_Y + 6.40
SINGLES_HALF_WIDTH = 4.115


def fly(
    pos0: np.ndarray, vel0: np.ndarray, spin: np.ndarray,
    ball: BallParams = DEFAULT_BALL, drag: bool = True, lift: bool = True,
    t_max: float = 3.0,
) -> Flight:  # fmt: skip
    """Integrate flight from pos0/vel0 with constant spin until the ball touches z = radius."""
    k = 0.5 * ball.air_density * ball.area / ball.mass
    w = np.asarray(spin, float)
    w_norm = float(np.linalg.norm(w))
    w_hat = w / w_norm if w_norm > 0 else np.zeros(3)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        v = y[3:]
        speed = float(np.linalg.norm(v))
        a = G.copy()
        if drag:
            a -= k * ball.drag_coefficient * speed * v
        if lift and w_norm > 0 and speed > 0:
            cl = ball.lift_slope * ball.radius * w_norm / speed
            a += k * cl * speed * np.cross(w_hat, v)
        return np.concatenate([v, a])

    def ground(_t: float, y: np.ndarray) -> float:
        return y[2] - ball.radius

    ground.terminal, ground.direction = True, -1
    sol = solve_ivp(rhs, (0, t_max), np.concatenate([pos0, vel0]), events=ground,
                    rtol=1e-9, atol=1e-9, max_step=0.005, dense_output=True)  # fmt: skip
    landing = sol.y_events[0][0][:3] if len(sol.t_events[0]) else None
    net_clearance = None
    ys = sol.y[1]
    if ys.max() >= NET_Y > ys[0]:
        idx = int(np.argmax(ys >= NET_Y))
        lo, hi = sol.t[idx - 1], sol.t[idx]
        for _ in range(60):  # bisection on the dense solution for y = NET_Y
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if sol.sol(mid)[1] < NET_Y else (lo, mid)
        net_clearance = float(sol.sol(hi)[2] - ball.radius - NET_HEIGHT_CENTRE)
    return Flight(sol.t, sol.y[:3].T, sol.y[3:].T, landing, net_clearance)


def in_service_box(landing: np.ndarray | None, deuce: bool = True) -> bool:
    """True if a serve lands in the correct box. Deuce (server right of centre, +x) serves
    to the box at x < 0; ad serves to x > 0. Lines count as in (ball radius ignored)."""
    if landing is None:
        return False
    x, y = float(landing[0]), float(landing[1])
    in_depth = NET_Y <= y <= SERVICE_LINE_Y
    in_width = (-SINGLES_HALF_WIDTH <= x <= 0) if deuce else (0 <= x <= SINGLES_HALF_WIDTH)
    return in_depth and in_width
