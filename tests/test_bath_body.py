"""Bath serve body on real data (skipped without the dataset)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from secondserve.athlete.build import bath_defaults, fit_bath_body

CUTOFF = 40.0


@pytest.mark.data
def test_bath_body_fits_every_usable_serve(bath_serves) -> None:
    for s in bath_serves:
        if not (s.has_swing and s.racket_ok):
            continue
        _, mass = bath_defaults(s.markers)
        body, kin = fit_bath_body(s.markers, s.rate_hz, mass, CUTOFF)
        assert np.median(body.marker_rms) < 0.020, s.trial_id
        # Guard against a wrong marker-to-segment assignment, which shows up as several
        # centimetres. Raised from an untested 15 mm to 25 mm after measuring all serves:
        # medians 5 to 9 mm, worst 18 mm (neck, serve 53, the noisiest trial).
        for name in ("r_knee", "l_knee", "r_elbow", "r_wrist", "neck"):
            assert kin.joint_rms[name] < 0.025, (s.trial_id, name)
        # The welded racket reproduces the measured head speed at contact.
        m, d = body.model, mujoco.MjData(body.model)
        head_local = next(x for x in body.segments if x.name == "racket").end
        k = s.contact_frame
        pts = []
        for q in body.qpos[k - 1 : k + 2]:
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            pts.append(d.body("racket").xpos + d.body("racket").xmat.reshape(3, 3) @ head_local)
        v_model = np.linalg.norm(pts[2] - pts[0]) * s.rate_hz / 2
        v_mark = np.linalg.norm(kin.head_point[k + 1] - kin.head_point[k - 1]) * s.rate_hz / 2
        assert abs(v_model / v_mark - 1) < 0.03, (s.trial_id, v_model, v_mark)
