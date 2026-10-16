from __future__ import annotations

import numpy as np
import pytest

from secondserve.sim.clips import bath_clip, ground_reference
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
