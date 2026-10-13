"""Virtual phone cameras for capture-design studies: pinhole projection and multi-view
triangulation (linear DLT). World frame: z up, metres; image coordinates in pixels.

Used to ask, before any filming, how much 3D accuracy a camera layout loses (for example two
phones, front and side, against three), by projecting known 3D motion into virtual cameras,
adding realistic 2D errors and reconstructing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    """Pinhole camera. R: (3, 3) world-to-camera rotation, t: (3,) translation so that
    x_cam = R x_world + t; camera looks along +z_cam, image x right, y down. f, cx, cy: pixels."""

    R: np.ndarray
    t: np.ndarray
    f: float
    cx: float
    cy: float
    width: int = 1920
    height: int = 1080

    @property
    def P(self) -> np.ndarray:
        """(3, 4) projection matrix K [R | t]."""
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])
        return K @ np.hstack([self.R, self.t[:, None]])

    @property
    def centre(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """X: (..., 3) world points -> (..., 2) pixels and (...,) depth along the view (m)."""
        xc = X @ self.R.T + self.t
        depth = xc[..., 2]
        uv = self.f * xc[..., :2] / depth[..., None] + np.array([self.cx, self.cy])
        return uv, depth


def look_at(position: np.ndarray, target: np.ndarray, hfov_deg: float = 65.0,
            width: int = 1920, height: int = 1080) -> Camera:  # fmt: skip
    """Camera at `position` (m) aimed at `target`, world z up, given horizontal field of view."""
    z = target - position
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)  # image down
    R = np.stack([x, y, z])
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return Camera(R, -R @ position, f, width / 2, height / 2, width, height)


def triangulate(cams: list[Camera], uv: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear (DLT) triangulation. uv: (C, N, 2) pixels per camera, valid: (C, N) bool.
    Returns (N, 3) world points; NaN where fewer than two cameras see the point."""
    C, N = valid.shape
    out = np.full((N, 3), np.nan)
    Ps = [c.P for c in cams]
    for n in range(N):
        rows = []
        for c in range(C):
            if valid[c, n]:
                u, v = uv[c, n]
                rows += [u * Ps[c][2] - Ps[c][0], v * Ps[c][2] - Ps[c][1]]
        if len(rows) >= 4:
            _, _, vt = np.linalg.svd(np.array(rows))
            X = vt[-1]
            out[n] = X[:3] / X[3]
    return out
