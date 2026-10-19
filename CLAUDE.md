# SecondServe: working rules for Claude Code

SecondServe turns phone video of a tennis serve into a physics twin, simulates technique
changes and ranks which single change to make first for ball speed. **The ranking is the
product**: favour choices that keep the ranking right over ones that polish absolute numbers.

Source of truth: `KICKOFF.md` (brief) wins over `docs/design.md` (design). If they disagree,
follow the brief and tell the user about the conflict.

## Commands

```
make setup     # uv sync --frozen: install the locked env (Python 3.11, .venv/)
make test      # uv run pytest
make lint      # ruff check + ruff format --check
make results   # regenerate RESULTS.md from results/*.json
make check     # fresh-clone gate: setup, lint, test, scoreboard up to date
```

Run anything else with `uv run <cmd>`. Add dependencies with `uv add <pkg>` (ask first if heavy)
and commit the updated `uv.lock`.

## Code layout

- Source lives in `packages/` and is imported as `secondserve` (`from secondserve.results import
  write_result`). Subpackages (`datasets`, `sim`, ...) are created when a milestone needs them.
- `scripts/` one-off runners and `make_results.py`. `tests/` pytest. `third_party/` pinned
  external code, never edited. `data/` is local only and never committed.
- Layout and milestones: KICKOFF.md sections 3 and 8.

## World frame and units

- One world frame: **z up, metres, seconds, radians**. Origin at the centre mark of the
  baseline. Axes (right-handed): +y from the server's baseline toward the net along the court
  centre line, +x completes the frame (x = y × z), +z up.
- Public lab datasets have no court. Each loader documents how its lab frame maps into ours
  (rotation, translation, unit scale) and has a unit test for it. Bath and Driveline: lab
  +x (direction of play) -> world +y, lab origin kept (`datasets/frames.py`, `docs/datasets.md`).
- Tests marked `data` skip when `data/public/` is missing, so a fresh clone stays green.
- Convert at the boundary where data enters. Nothing downstream handles mm, degrees or y-up.
- Every array's frame, units and shape go in its docstring, e.g. `(T, J, 3) float, world
  frame, metres`.
- Degrees appear only in reports and on the scoreboard, converted at print time.

## Engineering rules

- **One task at a time.** State the task's input, output and metric before writing code.
- **Plan first.** Anything beyond a small edit: show a short plan and wait for a go-ahead.
- **Synthetic ground truth before real data.** Every estimator gets a known-answer test before
  it touches real recordings.
- **Inspect, do not assume.** Before writing a loader, open the data and report its actual
  structure, units, frame rate and marker names. Read third-party code before wrapping it.
- **Wrap, do not fork.** Third-party research code goes in `third_party/` at a pinned version
  and is never edited. Write thin adapters in `packages/`.
- **Never change a metric threshold or a test to make something pass.** If a target looks
  wrong, stop and say so.
- **Never fabricate.** No invented data, results, citations or numbers. If a file is missing or
  a run failed, say so plainly. Results are only written by `write_result`, which records the
  real commit and dirty flag.
- **Report what you verified.** End every task with: what you ran, what passed, what you did
  not verify and why.
- **Visual checks count.** Each pipeline stage writes a short overlay clip or plot to `media/`.
  Name the file the user should look at.
- **CPU first.** The dev machine is an Apple Silicon Mac with no NVIDIA GPU. Every training or
  heavy-model script must run end to end on CPU with a tiny config (`--config tiny`) before it
  goes to the Google Cloud GPU VM. The user starts the VM. Tests never assume CUDA.
- **Ask before anything expensive:** downloads over 1 GB, training over 30 minutes, new heavy
  dependencies, GPU VM time, or anything needing an account, licence or payment.
- **Licences.** SMPL family, some weights and the Driveline data are gated or non-commercial.
  Never work around a gate; tell the user what to download and where to put it. Every dataset
  and model goes in `docs/licenses.md`.
- **Small, readable code.** Type hints, docstrings, no speculative abstractions. A boring
  script that works beats a framework.

## Scope

MVP: any player (demoed on the user), one goal (ball speed), one-phone capture (decision 021),
personal MuJoCo body, tracking policy, analytic ball, lever sweep, simple mesh viewer,
scoreboard.

Out of scope until the MVP works. Do not start without asking: Gaussian-splat avatar,
match-a-pro mode, free-search optimisation, muscle models, any web backend or accounts.

## Scoreboard

- `RESULTS.md` is generated from `results/*.json` by `scripts/make_results.py`. Never edit it
  by hand. `make check` fails if it is stale.
- One JSON per cell: `row, metric, dataset, value, unit, commit, dirty, date, notes`. Write it
  with `secondserve.results.write_result`, never by hand.
- Unmeasured rows stay "not yet measured". Bad results are recorded anyway, with notes.
- Test fixtures live in `tests/fixtures/`, never in `results/`.

## Git

Local commits are fine. **The remote is not.**

Never, without asking and getting a clear yes in this conversation (one yes covers one push):
- `git push` in any form, including tags and new branches;
- creating or merging PRs, releases or issues (e.g. `gh`), or creating the GitHub repo;
- force-pushing, rewriting pushed history, or changing remotes.

Only suggest a push at a checkpoint: a milestone passed its acceptance criteria, or a
substantial piece of one is done with tests green, scoreboard regenerated and the log written.
At most once per session unless asked. To ask, give: branch and commits, what changed (2-3
lines), test status and scoreboard rows that moved, anything unverified or risky. Then wait.

Local hygiene:
- One branch per milestone (`m1-public-data`), not `main`.
- Commit at natural stopping points with clear messages. **No attribution trailers**: no
  `Co-Authored-By: Claude`, no "Generated with Claude Code". Claude is not a contributor.
- Never commit videos (except short clips in `media/`), datasets, weights, checkpoints or
  secrets. Check `git status` before every commit and keep `.gitignore` current.
- Only small `results/*.json`, plots and short demo clips go in the repo.

## When to stop and ask

- Anything in the Git section above.
- A choice that changes scope, build order or a metric definition.
- Tennis or coaching judgement: lever definitions, what counts as a fault, exercises. The user
  is the domain expert.
- Tried twice and still stuck: say what was tried and what seems wrong.
- Something in the design looks incorrect or infeasible.

Otherwise keep going without checking in on every step.

## Documentation to keep current (part of finishing a task)

- `README.md`: pitch, current scoreboard, latest demo clip, how to run.
- `docs/design.md`: propose edits; never rewrite silently.
- `docs/decisions/NNN-title.md`: context, options, choice, why. One per real decision.
- `docs/log/YYYY-MM-DD.md`: end of each session: tried, worked, failed, numbers, one figure,
  next step. Draft only; the user edits.
- `docs/licenses.md`: every dataset and model with licence and source.
- `media/`: one short demo clip per milestone.
