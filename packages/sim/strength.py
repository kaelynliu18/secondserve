"""Joint strength that fades with joint speed (design section 6.4).

A muscle pulls less the faster it shortens (Hill 1938) and more while it is being stretched.
At joint level the ceiling is tau_max(omega) = tau_0 g(x), with x = omega sign(tau) / omega_0
the joint's speed in the direction the torque acts, as a share of its top unloaded speed:

    x >= 1:     g = 0                                  too fast to add anything
    0 <= x < 1: g = (1 - x) / (1 + gamma x)            shortening, Hill's hyperbola
    x < 0:      g = 1 + (g_ecc - 1) (-x) / (-x + k)    lengthening, levels off at g_ecc

k makes the slope continuous at x = 0. gamma = F0 / a; Hill's a / F0 of about 0.25 gives 4.
Population defaults, not measured on the player: no dynamometer in the capture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpeedCurve:
    """gamma: Hill curvature, dimensionless. eccentric_max: g while lengthening fast, g_ecc."""

    gamma: float = 4.0
    eccentric_max: float = 1.4

    def factor(self, x: np.ndarray) -> np.ndarray:
        """g(x), same shape as x. x: speed in the torque's direction / omega_0."""
        x = np.asarray(x, float)
        k = (self.eccentric_max - 1.0) / (1.0 + self.gamma)
        short = (1.0 - x) / (1.0 + self.gamma * np.clip(x, 0.0, None))
        long = 1.0 + (self.eccentric_max - 1.0) * (-x) / (k - x)
        return np.where(x >= 1.0, 0.0, np.where(x >= 0.0, short, long))


def limit_ctrl(
    tau: np.ndarray, omega: np.ndarray, ceiling: np.ndarray, omega_0: np.ndarray, curve: SpeedCurve
) -> np.ndarray:
    """Motor activation (n,) for wanted torques, held inside the speed-dependent ceiling.

    tau: (n,) wanted torque, N m. omega: (n,) joint speed, rad/s. ceiling: (n,) tau_0, N m.
    omega_0: (n,) top speed, rad/s. Lengthening strength above tau_0 needs activation above 1,
    so the motors' ctrlrange must allow eccentric_max.
    """
    g = curve.factor(omega * np.sign(tau) / omega_0)
    return np.clip(tau / ceiling, -g, g)


def strength_for_motion(
    tau: np.ndarray,
    omega: np.ndarray,
    omega_0: np.ndarray,
    curve: SpeedCurve,
    min_factor: float = 0.1,
) -> np.ndarray:
    """(n,) tau_0 in N m that lets the joints make torques `tau` at speeds `omega`.

    tau, omega: (T, n), N m and rad/s, signed. The peak of |tau| / g over the motion, so a
    torque made at speed counts for more than the same torque at rest. `min_factor` bounds g
    from below, because near top speed a small noisy torque would otherwise set a huge tau_0.
    """
    g = np.maximum(curve.factor(omega * np.sign(tau) / omega_0), min_factor)
    return (np.abs(tau) / g).max(axis=0)
