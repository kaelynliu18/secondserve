"""Two-phone calibration from the player: no court or checkerboard needed.

The same body keypoints seen by both phones over many frames are the calibration pattern:
1. relative pose of phone B to phone A from the essential matrix (OpenCV, RANSAC), given each
   phone's focal length (from its video metadata);
2. scale from known lengths (the racket, or limb lengths from the player's height via
   `height_lengths`): two-view geometry recovers the layout only up to scale;
3. a world frame: z up is perpendicular to the line between the two feet while the player
   stands (both feet on the ground, so that line is level), with its roll about that line set
   by the direction from the feet to the head; origin at the feet; +y horizontal toward the
   front phone (the direction of play when it stands in front of the server). A plane fitted
   through the feet tilted by several degrees: two feet are nearly a line, and the test
   player's front toes are raised.

Pixels: x right, y down. Cameras use `kinematics.cameras.Camera` (x_cam = R x_world + t).
World frame: z up, metres; origin under the player's starting stance, not the court's centre
mark (there may be no court in view).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from secondserve.kinematics.cameras import Camera, triangulate

# Segment length as a share of standing height, joint centre to joint centre (Winter,
# Biomechanics and Motor Control of Human Movement, 4th ed., 2009, fig. 4.1). Population
# averages: one person's limbs differ by a few percent, so the scale is the median over all
# of them. A scale error makes the whole body and its speeds uniformly too big or small.
WINTER_SHARE = {("shoulder", "elbow"): 0.186, ("elbow", "wrist"): 0.146,
                ("hip", "knee"): 0.245, ("knee", "ankle"): 0.246}  # fmt: skip


def height_lengths(names: list[str], height_m: float) -> list[tuple[int, int, float]]:
    """(keypoint i, keypoint j, metres) for each limb segment, both sides, from the player's
    standing height. names: keypoint names with "l_" / "r_" prefixes (e.g. "l_knee")."""
    ix = {n: i for i, n in enumerate(names)}
    out = []
    for s in "lr":
        for (a, b), share in WINTER_SHARE.items():
            if f"{s}_{a}" in ix and f"{s}_{b}" in ix:
                out.append((ix[f"{s}_{a}"], ix[f"{s}_{b}"], share * height_m))
    if not out:
        raise ValueError("no limb keypoints named like 'l_knee' to scale from")
    return out


@dataclass
class TwoViewCalibration:
    """cams: (front, side) in the world frame. inlier_share: share of correspondences the
    essential-matrix RANSAC kept. scale: metres per unit of the two-view reconstruction."""

    cams: tuple[Camera, Camera]
    inlier_share: float
    scale: float


def intrinsics(f: float, width: int, height: int) -> np.ndarray:
    """(3, 3) pinhole matrix, principal point at the image centre."""
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def relative_pose(uv_a: np.ndarray, uv_b: np.ndarray, Ka: np.ndarray, Kb: np.ndarray,
                  inlier_px: float = 6.0):  # fmt: skip
    """Pose of camera B relative to A from N >= 8 correspondences (N, 2) pixels:
    x_B = R x_A + t with |t| = 1. Robust estimation with MAGSAC (plain RANSAC chose wrong
    poses, off by 24-38 degrees, at 6 px noise with 3% wild detections; MAGSAC stayed within
    0.5 degrees). inlier_px: threshold, pixels. Returns R (3, 3), t (3,), inlier mask (N,)."""
    na = cv2.undistortPoints(uv_a.reshape(-1, 1, 2).astype(np.float64), Ka, None)
    nb = cv2.undistortPoints(uv_b.reshape(-1, 1, 2).astype(np.float64), Kb, None)
    E, mask = cv2.findEssentialMat(na, nb, np.eye(3), method=cv2.USAC_MAGSAC, prob=0.9999,
                                   threshold=inlier_px / max(Ka[0, 0], Kb[0, 0]))  # fmt: skip
    _, R, t, mask2 = cv2.recoverPose(E, na, nb, np.eye(3), mask=mask)
    return R, t.ravel(), mask2.ravel() > 0


def calibrate_from_body(
    uv: np.ndarray, valid: np.ndarray, f: tuple[float, float],
    size: tuple[tuple[int, int], tuple[int, int]],
    known: tuple[int, int, float] | list[tuple[int, int, float]],
    feet: tuple[list[int], list[int]], head: list[int], stance_frames: slice,
) -> TwoViewCalibration:  # fmt: skip
    """Calibrate two phones from keypoints.

    uv: (2, T, K, 2) pixels, camera 0 the front phone; valid: (2, T, K). f: focal lengths,
    pixels. size: (width, height) per phone. known: (keypoint i, keypoint j, metres) for a
    distance that stays fixed (racket butt to head, or a body length), or a list of them
    (e.g. `height_lengths`), scale then the median over the list. feet: two lists of
    keypoint indices on the soles (heels, toes), left foot then right foot; head: keypoints
    at the top of the body (neck, head top);
    stance_frames: frames where the player stands still (the start of the serve)."""
    Ka, Kb = (intrinsics(f[c], *size[c]) for c in (0, 1))
    both = valid[0] & valid[1]
    R, t, inl = relative_pose(uv[0][both], uv[1][both], Ka, Kb)
    camA = Camera(np.eye(3), np.zeros(3), f[0], *Ka[:2, 2], *size[0])
    camB = Camera(R, t, f[1], *Kb[:2, 2], *size[1])
    T, K = valid.shape[1:]
    X = np.stack([triangulate([camA, camB], uv[:, k], valid[:, k]) for k in range(T)])
    known = [known] if isinstance(known, tuple) else known
    scale = float(np.median([length / np.nanmedian(np.linalg.norm(X[:, i] - X[:, j], axis=-1))
                             for i, j, length in known]))  # fmt: skip
    X = X * scale
    # Up: perpendicular to the level line between each foot's lowest point (whatever part of
    # a foot touches the floor is at floor level; a raised toe is not), rolled toward the head.
    # Lowest depends on up, so iterate from the feet-to-head direction.
    st = X[stance_frames]
    head_c = np.nanmean(st[:, head].reshape(-1, 3), axis=0)
    n = head_c - np.nanmean(st[:, feet[0] + feet[1]].reshape(-1, 3), axis=0)
    n /= np.linalg.norm(n)
    for _ in range(5):
        low = []
        for f_ in feet:
            P = st[:, f_].reshape(-1, 3)
            P = P[~np.isnan(P).any(axis=1)]
            h = P @ n
            low.append(P[h <= np.percentile(h, 20)].mean(axis=0))
        left, right = low
        across = (left - right) / np.linalg.norm(left - right)
        c0 = (left + right) / 2
        n = head_c - c0
        n -= (n @ across) * across
        n /= np.linalg.norm(n)
    centre_a = -camA.R.T @ camA.t * scale  # front phone centre in the A frame, scaled
    fwd = centre_a - c0
    y = fwd - (fwd @ n) * n
    y /= np.linalg.norm(y)
    x = np.cross(y, n)
    Rw = np.stack([x, y, n])  # rows: world axes in the A frame -> world = Rw (p - c0)
    cams = []
    for cam in (camA, camB):
        # x_cam = R p_A + t s with p_A = Rw^T w + c0 (in scaled A coordinates)
        Rc = cam.R @ Rw.T
        tc = cam.R @ c0 + cam.t * scale
        cams.append(Camera(Rc, tc, cam.f, cam.cx, cam.cy, cam.width, cam.height))
    return TwoViewCalibration((cams[0], cams[1]), float(inl.mean()), float(scale))
