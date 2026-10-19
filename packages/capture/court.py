"""Place one phone from the tennis court's lines (decision 021).

A full-court view (a SwingVision setup) shows the court's painted lines, whose layout is fixed
by the rules. Matching the lines seen in a frame to that layout gives the ground plane's
homography, and from it the camera's focal length, rotation and position.

1. White line pixels: bright, unsaturated, and thin (a white top-hat keeps 5 cm lines and
   drops large bright areas such as walls and sky).
2. Straight lines: probabilistic Hough segments, merged into long lines and split into the
   "across" family (baselines, service lines) and the "along" family (sidelines, centre line)
   by direction.
3. Matching: every choice of two across lines and two along lines in the image, assigned in
   order to two across and two along court lines, gives four intersections and so a
   homography. Each is scored by how many white pixels the whole projected court covers; the
   best wins.
4. Camera: with square pixels and the principal point at the image centre, the homography
   fixes the focal length (its two ground axes must be perpendicular), the rotation and the
   position; a final least-squares pass refines focal length, rotation and position on the
   white pixels near each projected line.

World frame (CLAUDE.md): z up, metres; origin at the centre mark of the near baseline, +y
toward the net, +x to the right looking at the net. Image: pixels, x right, y down.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from secondserve.kinematics.cameras import Camera

# ITF court, metres. Lines as (x0, y0, x1, y1) on the ground.
HALF_DOUBLES, HALF_SINGLES = 5.485, 4.115
LENGTH, SERVICE = 23.77, 6.40
NET_Y = LENGTH / 2
ACROSS = {  # y of each line running across the court
    "near_baseline": 0.0,
    "near_service": NET_Y - SERVICE,
    "far_service": NET_Y + SERVICE,
    "far_baseline": LENGTH,
}
ALONG = {  # x of each line running along the court
    "left_doubles": -HALF_DOUBLES,
    "left_singles": -HALF_SINGLES,
    "centre": 0.0,
    "right_singles": HALF_SINGLES,
    "right_doubles": HALF_DOUBLES,
}


def court_segments() -> list[tuple[float, float, float, float]]:
    """Every painted court line as a ground segment (x0, y0, x1, y1), metres."""
    segs = []
    for name, y in ACROSS.items():
        half = HALF_DOUBLES if "baseline" in name else HALF_SINGLES
        segs.append((-half, y, half, y))
    for name, x in ALONG.items():
        if name == "centre":
            segs.append((0.0, ACROSS["near_service"], 0.0, ACROSS["far_service"]))
        else:
            segs.append((x, 0.0, x, LENGTH))
    return segs


def white_line_mask(img: np.ndarray) -> np.ndarray:
    """(H, W) uint8 0/1: thin bright unsaturated pixels. img: BGR uint8."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(9, int(0.012 * img.shape[1]) | 1)  # wider than a court line, odd
    tophat = cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))
    m = (tophat > 40) & (hsv[..., 1] < 70) & (hsv[..., 2] > 150)
    return m.astype(np.uint8)


def _lines(mask: np.ndarray) -> list[np.ndarray]:
    """Long straight lines in the mask as (a, b, c) with a x + b y + c = 0, a^2 + b^2 = 1."""
    h, w = mask.shape
    segs = cv2.HoughLinesP(mask * 255, 1, np.pi / 720, threshold=80,
                           minLineLength=int(0.08 * w), maxLineGap=int(0.02 * w))  # fmt: skip
    if segs is None:
        return []
    lines = []
    for x0, y0, x1, y1 in segs.reshape(-1, 4):
        d = np.array([x1 - x0, y1 - y0], float)
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        lines.append((np.array([n[0], n[1], -(n[0] * x0 + n[1] * y0)]), np.hypot(*d)))
    # merge near-duplicates: same direction within 1.5 deg and within 1% of the width
    merged: list[list] = []
    for ln, length in sorted(lines, key=lambda z: -z[1]):
        if ln[1] < 0 or (ln[1] == 0 and ln[0] < 0):
            ln = -ln
        for m in merged:
            if (
                abs(m[0][:2] @ ln[:2]) > np.cos(np.radians(2.5))
                and abs(m[0][2] - ln[2]) < 0.015 * w
            ):
                break
        else:
            merged.append([ln, length])
    return [m[0] for m in merged]


def _meet(a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    p = np.cross(a, b)
    return None if abs(p[2]) < 1e-9 else p[:2] / p[2]


def _score(H: np.ndarray, mask: np.ndarray, samples: np.ndarray) -> float:
    """Share of points sampled along the projected court lines that land on white pixels."""
    p = (H @ samples.T).T
    if np.any(p[:, 2] <= 0):
        return 0.0
    uv = np.round(p[:, :2] / p[:, 2:3]).astype(int)
    h, w = mask.shape
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if ok.mean() < 0.5:
        return 0.0
    hit = mask[uv[ok, 1], uv[ok, 0]]
    return float(hit.sum()) / len(samples)


def _precision(H: np.ndarray, mask: np.ndarray, tol: int) -> float:
    """Share of the white line pixels inside the projected court (doubles area plus a margin)
    that lie on a projected court line."""
    h, w = mask.shape
    drawn = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in court_segments():
        p = (H @ np.array([[x0, y0, 1.0], [x1, y1, 1.0]]).T).T
        if np.any(p[:, 2] <= 0):
            return 0.0
        a, b = (p[:, :2] / p[:, 2:3]).astype(np.int64)
        cv2.line(drawn, tuple(int(v) for v in a), tuple(int(v) for v in b), 1, 2 * tol)
    m = 1.0
    hull = (H @ np.array([[-HALF_DOUBLES - m, -m, 1], [HALF_DOUBLES + m, -m, 1],
                          [HALF_DOUBLES + m, LENGTH + m, 1], [-HALF_DOUBLES - m, LENGTH + m, 1]],
                         float).T).T  # fmt: skip
    if np.any(hull[:, 2] <= 0):
        return 0.0
    poly = np.zeros((h, w), np.uint8)
    cv2.fillPoly(poly, [(hull[:, :2] / hull[:, 2:3]).astype(np.int32)], 1)
    inside = mask & poly
    n = inside.sum()
    return float((inside & drawn).sum()) / n if n else 0.0


def _samples(n: int = 40) -> np.ndarray:
    pts = []
    for x0, y0, x1, y1 in court_segments():
        s = np.linspace(0, 1, n)
        pts.append(np.column_stack([x0 + s * (x1 - x0), y0 + s * (y1 - y0), np.ones(n)]))
    return np.vstack(pts)


@dataclass
class CourtFit:
    """camera: in the court world frame; homography: (3, 3) ground (x, y, 1) to pixels;
    score: share of projected court-line samples on white pixels."""

    camera: Camera
    homography: np.ndarray
    score: float


def plausible(cam: Camera) -> bool:
    """A phone filming a court: above the ground (0.5 to 20 m up), a phone lens (20 to 100
    degrees across), within 40 m of the court's centre, and the court's corners spread over at
    least a fifth of the image width (a collapsed court can fit a few bright lines perfectly)."""
    c = cam.centre
    hfov = 2 * np.degrees(np.arctan(cam.width / 2 / cam.f))
    if not (0.5 < c[2] < 20 and 20 < hfov < 100):
        return False
    if np.linalg.norm(c[:2] - [0.0, NET_Y]) > 40:
        return False
    corners = np.array([[x, y, 0.0] for x in (-HALF_DOUBLES, HALF_DOUBLES) for y in (0.0, LENGTH)])
    uv, depth = cam.project(corners)
    if not (np.all(depth > 0) and np.ptp(uv[:, 0]) > 0.2 * cam.width):
        return False
    # the singles half the player serves from (baseline to service line) is in the picture
    near = np.array([[x, y, 0.0] for x in (-HALF_SINGLES, HALF_SINGLES)
                     for y in (0.0, NET_Y - SERVICE)])  # fmt: skip
    uv, _ = cam.project(near)
    m = 0.1
    return bool(
        np.all(
            (uv[:, 0] > -m * cam.width)
            & (uv[:, 0] < (1 + m) * cam.width)
            & (uv[:, 1] > -m * cam.height)
            & (uv[:, 1] < (1 + m) * cam.height)
        )
    )


def homography_from_lines(img: np.ndarray, max_lines: int = 12) -> tuple[np.ndarray, float]:
    """Best ground-to-image homography by matching image lines to court lines. Every pair of
    long image lines may play the across role and any other pair the along role (a steep
    camera angle makes a sideline look nearly horizontal, so direction alone cannot tell)."""
    mask = white_line_mask(img)
    h, w = mask.shape
    tol = max(5, int(0.004 * w)) | 1  # pixels: line width plus Hough and lens slop
    small = cv2.dilate(mask, np.ones((tol, tol), np.uint8))
    lines = _lines(mask)[:max_lines]
    cands: list[tuple[float, np.ndarray]] = []
    samples = _samples()
    a_names, l_names = list(ACROSS), list(ALONG)
    worlds = []
    for ma, mb in combinations(range(4), 2):
        for na, nb in combinations(range(5), 2):
            for xs in ((ALONG[l_names[na]], ALONG[l_names[nb]]),
                       (ALONG[l_names[nb]], ALONG[l_names[na]])):  # fmt: skip
                worlds.append(np.array([(x, ACROSS[a_names[m]]) for m in (ma, mb) for x in xs],
                                       np.float32))  # fmt: skip
    best, best_s = None, -1.0
    pairs = list(combinations(range(len(lines)), 2))
    for p1 in pairs:
        for p2 in pairs:
            if set(p1) & set(p2):
                continue
            pts = [_meet(lines[i], lines[j]) for i in p1 for j in p2]
            if any(p is None for p in pts):
                continue
            pts = np.array(pts, np.float32)
            if np.any(np.abs(pts[:, 0] - w / 2) > 1.5 * w) or np.any(
                np.abs(pts[:, 1] - h / 2) > 1.5 * h
            ):
                continue
            for world in worlds:
                H = cv2.getPerspectiveTransform(world, pts)
                s = _score(H, small, samples)
                if s > 0.4 and plausible(camera_from_homography(H, w, h)):
                    cands.append((s, H))
    # Rerank the strongest by both directions: coverage (projected court on white) times
    # precision (white line pixels on the court explained by the projected court). Clutter
    # lines (walls, net tape, fences) let a wrong match cover well; it then leaves the real
    # court lines unexplained.
    cands.sort(key=lambda c: -c[0])
    for s, H in cands[:400]:
        cam = camera_from_homography(H, w, h)
        if not plausible(cam):  # includes the mirror-image match under the ground
            continue
        sc = s * _precision(H, mask, tol)
        if sc > best_s:
            best, best_s = H, sc
    if best is None:
        raise ValueError("no court lines found")
    return best, best_s


def camera_from_homography(H: np.ndarray, width: int, height: int) -> Camera:
    """Pinhole camera from a ground homography, principal point at the image centre."""
    cx, cy = width / 2, height / 2
    Hc = np.linalg.inv(np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])) @ H
    h1, h2 = Hc[:, 0], Hc[:, 1]
    # r1 . r2 = 0 with K = diag(f, f, 1): (h1x h2x + h1y h2y) / f^2 + h1z h2z = 0
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2])
    if not np.isfinite(f2) or f2 <= 0:  # fall back to equal column lengths
        f2 = (h2[0] ** 2 + h2[1] ** 2 - h1[0] ** 2 - h1[1] ** 2) / (h1[2] ** 2 - h2[2] ** 2)
    f = float(np.sqrt(abs(f2)))
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    r1, r2, t = Kinv @ Hc[:, 0], Kinv @ Hc[:, 1], Kinv @ Hc[:, 2]
    lam = 2.0 / (np.linalg.norm(r1) + np.linalg.norm(r2))
    r1, r2, t = r1 * lam, r2 * lam, t * lam
    if t[2] < 0:  # the court must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return Camera(R, t, f, cx, cy, width, height)


def refine(cam: Camera, img: np.ndarray) -> Camera:
    """Least-squares refinement of focal length, rotation and position: projected court lines
    pulled onto the white line pixels within 12 px of them."""
    mask = white_line_mask(img)
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5).astype(float)
    samples = _samples(80)
    world = np.column_stack([samples[:, 0], samples[:, 1], np.zeros(len(samples))])

    def unpack(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix()
        return Camera(R, x[3:6], float(x[6]), cam.cx, cam.cy, cam.width, cam.height)

    def resid(x):
        c = unpack(x)
        uv, _ = c.project(world)
        u = np.clip(uv[:, 0], 0, cam.width - 1)
        v = np.clip(uv[:, 1], 0, cam.height - 1)
        d = map_coordinates(dist, [v, u], order=1)  # bilinear: smooth in sub-pixel moves
        return np.minimum(d, 12.0)  # far misses count the same: robust to occlusion

    x0 = np.concatenate([Rotation.from_matrix(cam.R).as_rotvec(), cam.t, [cam.f]])
    sol = least_squares(resid, x0, diff_step=1e-4, max_nfev=200)
    return unpack(sol.x)


def fit_court(img: np.ndarray) -> CourtFit:
    """The camera that sees `img` (BGR, the video area only, no black bars)."""
    H, s = homography_from_lines(img)
    cam = camera_from_homography(H, img.shape[1], img.shape[0])
    cam = refine(cam, img)
    return CourtFit(cam, H, s)
