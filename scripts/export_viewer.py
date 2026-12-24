"""Export a twin run and its 3D serve for the interactive 3D viewer (three.js page).

Writes JSON: t (s from the first frame), contact (s), links and trunk corner indices, and per
frame the stick points (world frame, metres, z up) and racket outline of the twin and of the
3D serve it was built from, sampled at the twin's frames.

Usage: uv run python scripts/export_viewer.py CLIP_SPEC RUN_DIR OUT_JSON
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import render_twin as rt  # noqa: E402
from overlay_twin import interp_q  # noqa: E402

from secondserve.sim.clips import load_clip  # noqa: E402


def main() -> None:
    spec, run_dir, out = sys.argv[1:4]
    clip = load_clip(spec)
    m = clip.sim
    run = np.load(Path(run_dir) / "result.npz")
    t, q_twin = run["t"], run["qpos"]
    t_ref = np.arange(len(clip.ref.qpos)) / clip.ref.rate_hz
    q_ref = interp_q(m, t_ref, clip.ref.qpos, t)
    P, links, _ = rt.stick_points(clip, q_twin, clip.racket_head)
    G, _, _ = rt.stick_points(clip, q_ref, clip.racket_head)
    RP = rt.racket_shape(clip, q_twin, clip.racket_head)
    RG = rt.racket_shape(clip, q_ref, clip.racket_head)
    names = [m.body(b).name for b in range(1, m.nbody)]
    trunk = [names.index(n) for n in ("l_upper_arm", "r_upper_arm", "r_thigh", "l_thigh")]

    def r3(a):
        return np.round(np.asarray(a), 3).tolist()

    data = {"t": r3(t - t[0]), "contact": round(clip.contact_frame / clip.ref.rate_hz - t[0], 3),
            "links": links, "trunk": trunk, "twin": r3(P), "serve": r3(G),
            "racket_twin": [[r3(x) for x in fr] for fr in RP],
            "racket_serve": [[r3(x) for x in fr] for fr in RG]}  # fmt: skip
    Path(out).write_text(json.dumps(data, separators=(",", ":")))
    print(f"{len(t)} frames -> {out}")


if __name__ == "__main__":
    main()
