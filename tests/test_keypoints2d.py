from __future__ import annotations

import numpy as np
import pytest

from secondserve.perception.keypoints2d import DET_ONNX, POSE_ONNX, WHOLEBODY


def test_wholebody_indices_are_distinct_and_in_range() -> None:
    idx = list(WHOLEBODY.values())
    assert len(set(idx)) == len(idx) and min(idx) >= 0 and max(idx) < 133
    # left/right pairs map to different points
    for name in WHOLEBODY:
        if name.startswith("l_"):
            assert WHOLEBODY[name] != WHOLEBODY["r_" + name[2:]]


@pytest.mark.data
@pytest.mark.skipif(
    not (DET_ONNX.exists() and POSE_ONNX.exists()), reason="RTMW models not downloaded"
)
def test_blank_frame_returns_named_points_of_the_right_shape() -> None:
    from secondserve.perception.keypoints2d import WholeBodyDetector

    d = WholeBodyDetector()(np.zeros((480, 640, 3), np.uint8), ["l_wrist", "r_heel"])
    assert d.names == ["l_wrist", "r_heel"] and d.uv.shape == (2, 2) and d.score.shape == (2,)


def test_racket_detector_runs_when_model_present():
    """Smoke test: the racket detector loads and returns a list on a blank frame (no
    racket in it). Skips when the model is not downloaded (data/ is local only)."""
    import pytest

    from secondserve.perception.racket import MODEL, RacketDetector

    if not MODEL.exists():
        pytest.skip("YOLOX-s not downloaded")
    out = RacketDetector()(np.full((480, 640, 3), 120, np.uint8))
    assert out == []
