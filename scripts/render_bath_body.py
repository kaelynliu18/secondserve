"""Render the fitted Bath body (model joints) over the raw markers for a visual check (M3).

Usage: uv run python scripts/render_bath_body.py [--trial 58]
"""

from __future__ import annotations

import argparse

import mujoco
import numpy as np

from secondserve.athlete.build import bath_defaults, fit_bath_body
from secondserve.athlete.segments import TREE
from secondserve.datasets import bath
from secondserve.paths import MEDIA_DIR
from secondserve.plots import animate_stick


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", type=int, default=58)
    args = parser.parse_args()
    s = bath.load_trial(args.trial)
    _, mass = bath_defaults(s.markers)
    body, _ = fit_bath_body(s.markers, s.rate_hz, mass, 40.0)
    m, d = body.model, mujoco.MjData(body.model)
    names = [n for n, _, _ in TREE] + ["racket_head"]
    head_local = next(x for x in body.segments if x.name == "racket").end
    pts = np.zeros((len(body.qpos), len(names), 3))
    for t, q in enumerate(body.qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        for k, n in enumerate(names[:-1]):
            pts[t, k] = d.body(n).xpos
        pts[t, -1] = d.body("racket").xpos + d.body("racket").xmat.reshape(3, 3) @ head_local
    links = [(names.index(p), names.index(c)) for c, p, _ in TREE if p is not None]
    links.append((names.index("r_hand"), names.index("racket_head")))
    out = animate_stick(
        pts, links, MEDIA_DIR / f"m3_bath_body_{args.trial}.gif", s.rate_hz,
        f"Bath serve {args.trial}: fitted body (lines) over markers (dots)",
        highlight=[names.index("racket_head")], markers=s.markers,
    )  # fmt: skip
    print(out.relative_to(MEDIA_DIR.parent))


if __name__ == "__main__":
    main()
