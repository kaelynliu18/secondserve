"""Quick-look figures and clips for visual checks. Writes to media/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402


def animate_stick(
    points: np.ndarray,
    links: list[tuple[int, int]],
    path: Path,
    rate_hz: float,
    title: str,
    highlight: list[int] | None = None,
    step: int = 2,
    slow_motion: float = 4.0,
    markers: np.ndarray | None = None,
) -> Path:
    """Write a GIF of a stick figure in the world frame.

    points: (T, N, 3) float, world frame, metres; the joints that `links` connect by index.
    markers: optional (T, M, 3) raw markers drawn as small dots.
    highlight: indices into `points` drawn in the accent colour (e.g. the racket).
    step: draw every `step`-th frame. slow_motion: playback slower than real time by this factor.
    """
    frames = range(0, points.shape[0], step)
    allp = points.reshape(-1, 3)
    lo, hi = np.nanmin(allp, axis=0), np.nanmax(allp, axis=0)
    mid, half = (lo + hi) / 2, max(hi[:2] - lo[:2]) / 2 + 0.2

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")

    def draw(k: int) -> None:
        ax.cla()
        ax.set_xlim(mid[0] - half, mid[0] + half)
        ax.set_ylim(mid[1] - half, mid[1] + half)
        ax.set_zlim(0, max(hi[2], 2 * half))
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m), direction of play")
        ax.set_zlabel("z (m)")
        ax.view_init(elev=12, azim=-35)
        p = points[k]
        if markers is not None:
            ax.scatter(*markers[k].T, s=2, c="0.6")
        for a, b in links:
            ax.plot(*np.stack([p[a], p[b]]).T, c="0.15", lw=1.5)
        if highlight:
            ax.scatter(*p[highlight].T, s=25, c="#d1495b")
        ax.set_title(f"{title}\nt = {k / rate_hz:.3f} s (frame {k})", fontsize=9)

    anim = FuncAnimation(fig, draw, frames=frames)
    fps = max(1, round(rate_hz / step / slow_motion))
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=72)
    plt.close(fig)
    return path
