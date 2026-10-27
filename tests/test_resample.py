"""Known answers for resampling uneven real-clip motion onto a fixed grid."""

import mujoco
import numpy as np

from secondserve.sim.clips import resample_motion

XML = """<mujoco><worldbody><body><freejoint/><geom size="0.1"/>
<body><joint type="ball"/><geom size="0.1"/>
<body><joint type="hinge"/><geom size="0.1"/></body></body></body></worldbody></mujoco>"""


def test_grid_stays_inside_the_clip_when_its_length_is_a_whole_number_of_steps():
    # Serve 3's clip: 7.55 to 10.3333 s, exactly 334 steps at 120 Hz; float arange overshot.
    m = mujoco.MjModel.from_xml_string(XML)
    t = np.linspace(7.55, 10 + 1 / 3, 84)
    q = np.tile(np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0.0]), (len(t), 1))
    q[:, 2] = t  # height rises linearly with time
    tn, qn = resample_motion(m, t, q, 120.0)
    assert tn[0] == t[0] and tn[-1] <= t[-1]
    assert np.allclose(np.diff(tn), 1 / 120)
    assert np.allclose(qn[:, 2], tn)  # a linear signal comes back exactly
    assert np.allclose(qn[:, 3:7], [1, 0, 0, 0])  # identity orientation stays identity
