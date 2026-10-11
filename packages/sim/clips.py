"""Build tracking clips (simulation model + reference + end points) from public data."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from secondserve.athlete.build import bath_defaults, fit_bath_body
from secondserve.datasets import bath
from secondserve.sim.tracking import (
    Reference,
    build_sim_model,
    foot_contacts,
    torque_ceilings_from_reference,
)

TRACK_CUTOFF_HZ = 40.0  # decision 013
SIM_TIMESTEP = 1 / 1800

# M3 placeholder minimum ceilings, N m per kg of body mass. Contact-free inverse dynamics
# underestimates stance joints (it never sees body weight on the feet), so legs and trunk
# get a floor. Not the strength model the what-if engine will use (design 6.2, 6.4).
CEILING_FLOOR_NM_PER_KG = {
    ("hip", "knee", "ankle", "lumbar", "thoracic"): 2.0,
    ("shoulder", "elbow", "neck"): 0.5,
    ("wrist", "grip"): 0.3,
}


@dataclass
class Clip:
    """sim: MuJoCo model with floor, soles and motors. kin: kinematic model (with marker
    sites). ref: reference on `sim`'s generalised coordinates. end_points: name -> (body,
    local point) tracked by the reward. racket_head: (body, local point) or None.
    contact_frame: reference frame of ball contact (serve) or release (pitch)."""

    name: str
    sim: mujoco.MjModel
    kin: mujoco.MjModel
    ref: Reference
    end_points: dict[str, tuple[str, np.ndarray]]
    racket_head: tuple[str, np.ndarray] | None
    contact_frame: int
    mass_kg: float


def _apply_floors(ceilings: dict[str, float], mass_kg: float) -> dict[str, float]:
    out = {}
    for dof, tau in ceilings.items():
        floor = 0.0
        for keys, per_kg in CEILING_FLOOR_NM_PER_KG.items():
            if any(k in dof for k in keys):
                floor = per_kg * mass_kg
        out[dof] = max(tau, floor)
    return out


def bath_clip(trial_id: int) -> Clip:
    """A Bath serve as a tracking clip (right-handed player; racket on the right hand)."""
    s = bath.load_trial(trial_id)
    _, mass = bath_defaults(s.markers)
    body, _ = fit_bath_body(s.markers, s.rate_hz, mass, TRACK_CUTOFF_HZ)
    ref = Reference.from_qpos(body.model, body.qpos, s.rate_hz)
    ceilings = _apply_floors(torque_ceilings_from_reference(body.model, ref), mass)
    contacts = foot_contacts(body.model, body.qpos, body.segments)
    sim = build_sim_model(body.segments, ceilings, contacts, SIM_TIMESTEP, f"bath_{trial_id}")
    racket = next(x for x in body.segments if x.name == "racket")
    seg = {x.name: x for x in body.segments}
    end_points = {
        "racket_head": ("racket", racket.end),
        "r_hand": ("r_hand", seg["r_hand"].end), "l_hand": ("l_hand", seg["l_hand"].end),
        "r_foot": ("r_foot", seg["r_foot"].end), "l_foot": ("l_foot", seg["l_foot"].end),
        "head": ("head", seg["head"].end),
    }  # fmt: skip
    return Clip(f"bath_{trial_id}", sim, body.model, ref, end_points, ("racket", racket.end),
                s.contact_frame, mass)  # fmt: skip
