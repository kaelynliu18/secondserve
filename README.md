# SecondServe

SecondServe turns phone video of a tennis serve into a physics-based digital twin of the
player, simulates candidate technique changes under the player's own strength limits, and
says which single change to make first for a goal, starting with ball speed. The output that
matters is the ranking: "fix this first". Capstone project; see `docs/design.md` for the full
design and `KICKOFF.md` for scope and build order.

## Status

- M0 scaffold, M1 public data: passed. M2 physics body: closed as not met (pelvis residual
  0.16-0.48 BW against a 0.10 BW target; decisions 009, 010).
- M3 tracking and ball: passed (closed 2026-10-13, follow-up 2026-10-16). A personal
  physics body reproduces a public tennis serve (Bath) with no outside help, tracked by
  direct optimisation (decision 016) toward a grounded copy of the recording with a
  smoothness cost (decision 018). Serve: the whole serve, no fall, 5.1 deg mean joint error
  (target 5), arm chain on the recording's timing; racket-head speed at contact 12% low
  (target 5%), with the hips about 40 deg under-rotated at contact. The same settings,
  untuned, take the validation pitch (Driveline) from 7.2 to 4.5 deg. The analytic ball model
  is joined to the simulated racket. Renders show the twin as an SMPL-X body hologram.
- Next: M4, kinematics from two phones (decision 017).

## Scoreboard

The current scoreboard is in [RESULTS.md](RESULTS.md), generated from `results/*.json`.
Rows 8 and 9 (M3) are measured; the rest are "not yet measured".

## Latest demo clip

`media/m3_twin_bath.gif`: the serve twin's simulated body against the recording (translucent copy of the same body).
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
