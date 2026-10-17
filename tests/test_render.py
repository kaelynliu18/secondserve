from __future__ import annotations

import mujoco

from secondserve.render import SHIRT, display_model

_XML = """<mujoco><worldbody><geom name="floor" type="plane" size="5 5 .1"/>
<body name="thorax"><freejoint/><geom type="capsule" fromto="0 0 0 0 0 .4" size=".04"
group="1"/><geom name="sole" type="sphere" size=".02" group="2"/></body></worldbody></mujoco>"""


def test_display_model_resizes_body_geoms_only_and_leaves_the_original_alone() -> None:
    m = mujoco.MjModel.from_xml_string(_XML)
    d = display_model(m)
    body_geom, sole = 1, 2
    assert d.geom_size[body_geom, 0] > 0.1 and tuple(d.geom_rgba[body_geom]) == SHIRT
    assert d.geom_size[sole, 0] == m.geom_size[sole, 0]  # contact geoms untouched
    assert m.geom_size[body_geom, 0] == 0.04  # the simulation model is not modified
    assert d.nq == m.nq and d.nbody == m.nbody  # same poses drive both


def test_render_frames_draws_every_frame() -> None:
    """Regression: the renderer was closed inside the frame loop, so any clip longer than one
    frame failed ("render cannot be called after close")."""
    from secondserve.render import render_frames
    from tests.test_tracking import _kin_model, _smooth_motion

    m = _kin_model()
    q = _smooth_motion(m, T=3)
    frames = render_frames(m, q, ghost=q, size=(64, 48))
    assert len(frames) == 3 and all(f.shape == (48, 64, 3) for f in frames)
