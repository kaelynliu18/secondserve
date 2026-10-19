"""Mark court corners on one frame of a video, once per recording (decision 021, option A).

A window shows a frame with the next corner to click named at the top. Click it, or press S
to skip it when it is hidden or off screen; press U to undo the last click and Q to finish
early. At least four corners are needed, not all on one line. The corners and the ground
homography they give are saved next to the video as <video>.court.json, with the reprojection
error of each click.

Usage: uv run python scripts/mark_court.py VIDEO [--t 2.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from secondserve.capture.court import ACROSS, ALONG, court_segments
from secondserve.capture.video import iter_frames

# (name, x, y) in metres, court world frame; in the order a player sees them from behind
CORNERS = [
    ("NEAR baseline x LEFT singles sideline", ALONG["left_singles"], ACROSS["near_baseline"]),
    ("NEAR baseline x RIGHT singles sideline", ALONG["right_singles"], ACROSS["near_baseline"]),
    ("NEAR service line x LEFT singles sideline", ALONG["left_singles"], ACROSS["near_service"]),
    ("NEAR service line x CENTRE line (the T)", ALONG["centre"], ACROSS["near_service"]),
    ("NEAR service line x RIGHT singles sideline", ALONG["right_singles"], ACROSS["near_service"]),
    ("FAR baseline x LEFT singles sideline", ALONG["left_singles"], ACROSS["far_baseline"]),
    ("FAR baseline x RIGHT singles sideline", ALONG["right_singles"], ACROSS["far_baseline"]),
]


def video_area(img: np.ndarray) -> tuple[int, int]:
    """Rows (top, bottom) of the picture inside black bars, as in a screen recording."""
    rows = np.where(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean(1) > 8)[0]
    return int(rows.min()), int(rows.max()) + 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--t", type=float, default=2.0, help="time of the frame to mark, s")
    a = p.parse_args()
    frame = next(f for _, f in iter_frames(a.video, a.t))
    top, bottom = video_area(frame)
    img = frame[top:bottom]
    scale = min(1.0, 1600 / img.shape[1])
    view = cv2.resize(img, None, fx=scale, fy=scale)
    clicks: list[tuple[int, tuple[float, float] | None]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(CORNERS):
            clicks.append((len(clicks), (x / scale, y / scale)))

    win = "Mark the court: click the named corner, S skip, U undo, Q done"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        show = view.copy()
        for k, uv in clicks:
            if uv is not None:
                c = (int(uv[0] * scale), int(uv[1] * scale))
                cv2.circle(show, c, 7, (0, 0, 255), -1)
                cv2.putText(show, str(k + 1), (c[0] + 8, c[1] - 8), 0, 0.7, (0, 0, 255), 2)
        msg = (f"{len(clicks) + 1}/{len(CORNERS)}: click {CORNERS[len(clicks)][0]}"
               if len(clicks) < len(CORNERS) else "All done: press Q")  # fmt: skip
        cv2.rectangle(show, (0, 0), (show.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(show, msg, (10, 28), 0, 0.75, (255, 255, 255), 2)
        cv2.imshow(win, show)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("s"), ord("S")) and len(clicks) < len(CORNERS):
            clicks.append((len(clicks), None))
        elif key in (ord("u"), ord("U")) and clicks:
            clicks.pop()
        elif key in (ord("q"), ord("Q")) or len(clicks) == len(CORNERS) and key != 255:
            break
    cv2.destroyAllWindows()
    used = [(CORNERS[k], uv) for k, uv in clicks if uv is not None]
    if len(used) < 4:
        raise SystemExit(f"need at least 4 corners, got {len(used)}")
    world = np.array([[c[1], c[2]] for c, _ in used], np.float64)
    px = np.array([uv for _, uv in used], np.float64)
    H, _ = cv2.findHomography(world, px, 0)
    proj = (H @ np.column_stack([world, np.ones(len(world))]).T).T
    err = np.linalg.norm(proj[:, :2] / proj[:, 2:3] - px, axis=1)
    out = {
        "video": str(a.video), "frame_time_s": a.t, "picture_rows": [top, bottom],
        "picture_size": [img.shape[1], img.shape[0]],
        "corners": [{"name": c[0], "world_m": [c[1], c[2]], "pixel": list(uv)} for c, uv in used],
        "homography_ground_to_picture": H.tolist(),
        "click_error_px": err.round(1).tolist(),
    }  # fmt: skip
    path = Path(a.video).with_suffix(".court.json")
    path.write_text(json.dumps(out, indent=1))
    check = img.copy()
    for x0, y0, x1, y1 in court_segments():
        q = (H @ np.array([[x0, y0, 1.0], [x1, y1, 1.0]]).T).T
        if np.all(q[:, 2] > 0):
            u, v = (q[:, :2] / q[:, 2:3]).astype(int)
            cv2.line(check, (int(u[0]), int(u[1])), (int(v[0]), int(v[1])), (0, 0, 255), 3)
    cv2.imwrite(str(Path(a.video).with_suffix(".court.jpg")), check)
    print(f"saved {path} ({len(used)} corners, click error up to {err.max():.1f} px)")
    print(f"check the drawn court on {Path(a.video).with_suffix('.court.jpg')}")


if __name__ == "__main__":
    main()
