"""Known answer: a court drawn by a known camera is found again from its lines alone."""

import cv2
import numpy as np

from secondserve.capture.court import court_segments, fit_court
from secondserve.kinematics.cameras import look_at


def _draw_court(cam, w, h):
    img = np.full((h, w, 3), (150, 110, 60), np.uint8)  # blue-ish court
    for x0, y0, x1, y1 in court_segments():
        s = np.linspace(0, 1, 200)
        pts = np.column_stack([x0 + s * (x1 - x0), y0 + s * (y1 - y0), np.zeros(200)])
        uv, depth = cam.project(pts)
        uv = uv[depth > 0].astype(np.int32)
        cv2.polylines(img, [uv.reshape(-1, 1, 2)], False, (245, 245, 245), 4, cv2.LINE_AA)
    cv2.rectangle(
        img, (int(0.2 * w), int(0.5 * h)), (int(0.27 * w), int(0.85 * h)), (60, 60, 60), -1
    )  # a player standing on the lines
    return img


def test_camera_recovered_from_court_lines():
    w, h = 1920, 1080
    true = look_at(
        np.array([2.5, -6.0, 3.5]), np.array([0.0, 8.0, 0.0]), hfov_deg=70, width=w, height=h
    )
    fit = fit_court(_draw_court(true, w, h))
    assert fit.score > 0.8
    assert abs(fit.camera.f - true.f) / true.f < 0.03
    assert np.linalg.norm(fit.camera.centre - true.centre) < 0.15  # metres
    ang = np.degrees(np.arccos(np.clip((np.trace(fit.camera.R @ true.R.T) - 1) / 2, -1, 1)))
    assert ang < 1.0
