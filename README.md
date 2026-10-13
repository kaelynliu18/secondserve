# SecondServe

SecondServe turns phone video of a tennis serve into a physics-based digital twin of the
player, simulates candidate technique changes under the player's own strength limits, and
says which single change to make first for a goal, starting with ball speed. The output that
matters is the ranking: "fix this first". Capstone project; see `docs/design.md` for the full
design and `KICKOFF.md` for scope and build order.

## Status

- M0 scaffold, M1 public data: passed. M2 physics body: closed as not met (pelvis residual
  0.16-0.48 BW against a 0.10 BW target; decisions 009, 010).
- M3 tracking and ball: passed, design quality targets not met (closed 2026-10-13). A
  personal physics body reproduces a public serve (Bath) and pitch (Driveline) with no
  outside help, tracked by direct optimisation (decision 016). Pitch: whole clip at 7.2 deg
  mean joint error. Serve: through ball contact, 98% of the clip, 10.3 deg (target 5),
  racket-head speed at contact 6% low (target 5%). The analytic ball model is joined to the
  simulated racket. Renders show the twin as an SMPL-X body.
- Next: M4, kinematics from two phones (decision 017).

## Scoreboard

The current scoreboard is in [RESULTS.md](RESULTS.md), generated from `results/*.json`.
Rows 8 and 9 (M3) are measured; the rest are "not yet measured".

## Latest demo clip

`media/m3_twin_bath.gif`: the serve twin in 3D (solid) against the recording (translucent).
Index of clips: `media/README.md`.

## How to run

Requires macOS or Linux, [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python 3.11
itself.

```
make check     # install the locked environment, lint, run tests, verify the scoreboard
make results   # regenerate RESULTS.md after adding results/*.json
```

Datasets and session recordings live in `data/` and are not in git. `docs/licenses.md` lists
each dataset and where to get it.
