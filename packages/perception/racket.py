"""Find the tennis racket in a video frame (the body joint finder does not see it).

YOLOX-s trained on COCO (80 everyday object classes, one of them "tennis racket"), run with
ONNX Runtime on the CPU. Input: a BGR image of any size; it is letterboxed to 640 x 640 the
way YOLOX was trained (scaled to fit, padded with grey 114, raw 0-255 BGR). Output: racket
boxes in the image's own pixels with a confidence; the caller picks the one held by the
player (nearest the hitting wrist).

Pixels: x right, y down.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from secondserve.paths import REPO_ROOT

MODEL = REPO_ROOT / "data" / "models" / "yolox" / "yolox_s.onnx"
RACKET_CLASS = 38  # COCO class index of "tennis racket"
SIZE = 640
STRIDES = (8, 16, 32)


@dataclass
class RacketBox:
    """box: (x0, y0, x1, y1) pixels; centre: (2,) pixels; score: object x class confidence."""

    box: np.ndarray
    centre: np.ndarray
    score: float


class RacketDetector:
    def __init__(self, model: Path = MODEL) -> None:
        import onnxruntime as ort

        if not model.exists():
            raise FileNotFoundError(f"{model} missing; see docs/licenses.md (YOLOX-s)")
        self._s = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        grids, strides = [], []
        for st in STRIDES:
            n = SIZE // st
            yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack([xx, yy], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), st))
        self._grid = np.concatenate(grids).astype(np.float32)
        self._stride = np.concatenate(strides).astype(np.float32)

    def __call__(self, img: np.ndarray, min_score: float = 0.15) -> list[RacketBox]:
        """Racket boxes in `img` (BGR uint8), best first, after non-maximum suppression."""
        h, w = img.shape[:2]
        r = min(SIZE / h, SIZE / w)
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
        pad[: int(h * r), : int(w * r)] = cv2.resize(img, (int(w * r), int(h * r)))
        x = pad.transpose(2, 0, 1)[None].astype(np.float32)
        out = self._s.run(None, {self._s.get_inputs()[0].name: x})[0][0]
        xy = (out[:, :2] + self._grid) * self._stride
        wh = np.exp(out[:, 2:4]) * self._stride
        score = out[:, 4] * out[:, 5 + RACKET_CLASS]
        keep = score > min_score
        if not keep.any():
            return []
        xy, wh, score = xy[keep] / r, wh[keep] / r, score[keep]
        boxes = np.column_stack([xy - wh / 2, xy + wh / 2])
        idx = cv2.dnn.NMSBoxes(
            [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes],
            score.tolist(), min_score, 0.45,
        )  # fmt: skip
        idx = np.array(idx).reshape(-1)
        res = [RacketBox(boxes[i], xy[i], float(score[i])) for i in idx]
        return sorted(res, key=lambda b: -b.score)
