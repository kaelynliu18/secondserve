"""2D whole-body keypoints from an image: a thin adapter around RTMW (OpenMMLab) via rtmlib.

RTMW returns the 133 COCO-WholeBody points: 17 body, 6 foot, 68 face, 21 per hand. This
module keeps the ones the multi-view fit uses (`kinematics.multiview`), under our names, with
the detector's confidence. Models are the ONNX files in `data/models/rtmw/` (see
`docs/licenses.md`); nothing is downloaded here.

Image coordinates: pixels, x right, y down, origin at the top-left corner.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from secondserve.paths import DATA_DIR

MODEL_DIR = DATA_DIR / "models" / "rtmw"
DET_ONNX = MODEL_DIR / "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx"
POSE_ONNX = MODEL_DIR / "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx"

# Our keypoint name -> COCO-WholeBody index. Hands: 91 + i (left), 112 + i (right), with
# i = 0 wrist, 2 thumb base (MCP), 9 middle-finger base, 17 little-finger base, 12 middle tip.
WHOLEBODY = {
    "nose": 0, "l_ear": 3, "r_ear": 4,
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8, "l_wrist": 9, "r_wrist": 10,
    "l_hip": 11, "r_hip": 12, "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
    "l_toe_in": 17, "l_toe_out": 18, "l_heel": 19, "r_toe_in": 20, "r_toe_out": 21, "r_heel": 22,
    "l_thumb": 91 + 2, "l_pinky": 91 + 17, "l_hand_tip": 91 + 12,
    "r_thumb": 112 + 2, "r_pinky": 112 + 17, "r_hand_tip": 112 + 12,
}  # fmt: skip


@dataclass
class Detection:
    """uv: (K, 2) pixels and score: (K,) detector confidence, in `names` order; NaN where
    no person was found."""

    names: list[str]
    uv: np.ndarray
    score: np.ndarray


class WholeBodyDetector:
    """RTMW-x whole-body keypoints (384 x 288 input) on the person found by YOLOX-m, CPU."""

    def __init__(self, det: Path = DET_ONNX, pose: Path = POSE_ONNX) -> None:
        from rtmlib import Wholebody

        if not (det.exists() and pose.exists()):
            raise FileNotFoundError(f"RTMW models not found in {MODEL_DIR}; see docs/licenses.md")
        mode = Wholebody.MODE["performance"]
        self._model = Wholebody(det=str(det), det_input_size=mode["det_input_size"],
                                pose=str(pose), pose_input_size=mode["pose_input_size"],
                                backend="onnxruntime", device="cpu")  # fmt: skip

    def __call__(self, image_bgr: np.ndarray, names: list[str] | None = None) -> Detection:
        """Keypoints of the most confident person in an (H, W, 3) uint8 BGR image."""
        names = list(WHOLEBODY) if names is None else names
        kp, sc = self._model(image_bgr)
        if len(kp) == 0:
            return Detection(names, np.full((len(names), 2), np.nan), np.full(len(names), np.nan))
        best = int(np.argmax(sc.mean(axis=1)))
        idx = [WHOLEBODY[n] for n in names]
        return Detection(names, kp[best, idx].astype(float), sc[best, idx].astype(float))
