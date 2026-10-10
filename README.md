# SecondServe

SecondServe turns phone video of a tennis serve into a physics-based digital twin of the
player, simulates candidate technique changes under the player's own strength limits, and
says which single change to make first for a goal, starting with ball speed. The output that
matters is the ranking: "fix this first". Capstone project; see `docs/design.md` for the full
design and `KICKOFF.md` for scope and build order.

## Status

Milestone M0 (scaffold). No pipeline stages yet.

## Scoreboard

The current scoreboard is in [RESULTS.md](RESULTS.md), generated from `results/*.json`.
Every row is "not yet measured".

## Latest demo clip

None yet. Clips go in `media/`, one per milestone.

## How to run

Requires macOS or Linux, [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python 3.11
itself.

```
make check     # install the locked environment, lint, run tests, verify the scoreboard
make results   # regenerate RESULTS.md after adding results/*.json
```

Datasets and session recordings live in `data/` and are not in git. `docs/licenses.md` lists
each dataset and where to get it.
