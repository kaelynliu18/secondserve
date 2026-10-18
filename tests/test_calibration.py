from __future__ import annotations

import numpy as np

from secondserve.capture.calibration import calibrate_from_body
from secondserve.kinematics.multiview import keypoint_positions, project_all
from tests.test_multiview import _kin_model, _smooth_motion, _toy_keypoints, _two_phones


def test_two_phones_recovered_from_the_body_alone() -> None:
    """Known answer: two cameras 90 degrees apart see a toy body moving; from the keypoints
    alone (plus one known length) the calibration recovers their spacing and the angle
    between their views. The floor estimate is not checked here: the toy's foot points sit
    on swinging legs, not on soles at rest; it is checked on the serve in
    scripts/m4_synthetic_fit.py --self-calib."""
    m = _kin_model()
    q = _smooth_motion(m, T=120)
    kps = _toy_keypoints(m)
    names = [k.name for k in kps]
    ix = {n: i for i, n in enumerate(names)}
    cams = _two_phones()
    X = keypoint_positions(m, q, kps)
    uv, vis = project_all(cams, X)
    length = float(np.linalg.norm(X[0, ix["thorax_a"]] - X[0, ix["thorax_b"]]))
    cal = calibrate_from_body(
        uv, vis, (cams[0].f, cams[1].f), ((1920, 1080), (1920, 1080)),
        (ix["thorax_a"], ix["thorax_b"], length),
        ([ix["l_foot_a"], ix["l_foot_b"]], [ix["r_foot_a"], ix["r_foot_b"]]),
        [ix["head_a"], ix["head_b"]], slice(0, 30),
    )  # fmt: skip
    a, b = cal.cams
    true_gap = np.linalg.norm(cams[0].centre - cams[1].centre)
    assert abs(np.linalg.norm(a.centre - b.centre) - true_gap) < 0.01 * true_gap
    angle = np.degrees(np.arccos(np.clip(a.R[2] @ b.R[2], -1, 1)))
    true_angle = np.degrees(np.arccos(np.clip(cams[0].R[2] @ cams[1].R[2], -1, 1)))
    assert abs(angle - true_angle) < 0.5


def test_height_lengths_and_median_scale() -> None:
    """Limb lengths from height follow Winter's shares; with several known lengths the scale
    is their median, so one wrong length does not move it."""
    from secondserve.capture.calibration import height_lengths

    names = ["l_knee", "l_ankle", "r_knee", "r_ankle", "nose"]
    got = height_lengths(names, 1.80)
    assert got == [(0, 1, 0.246 * 1.80), (2, 3, 0.246 * 1.80)]

    m = _kin_model()
    q = _smooth_motion(m, T=120)
    kps = _toy_keypoints(m)
    ix = {k.name: i for i, k in enumerate(kps)}
    cams = _two_phones()
    X = keypoint_positions(m, q, kps)
    uv, vis = project_all(cams, X)
    a, b = ix["thorax_a"], ix["thorax_b"]
    length = float(np.linalg.norm(X[0, a] - X[0, b]))
    args = ((cams[0].f, cams[1].f), ((1920, 1080), (1920, 1080)))
    rest = (([ix["l_foot_a"], ix["l_foot_b"]], [ix["r_foot_a"], ix["r_foot_b"]]),
            [ix["head_a"], ix["head_b"]], slice(0, 30))  # fmt: skip
    one = calibrate_from_body(uv, vis, *args, (a, b, length), *rest)
    many = calibrate_from_body(uv, vis, *args, [(a, b, length)] * 2 + [(a, b, 3 * length)], *rest)
    assert abs(many.scale - one.scale) < 1e-9
