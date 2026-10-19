# SecondServe: kickoff brief for Claude Code

You are the engineering partner on SecondServe, a capstone project. I am the sole developer and a competitive tennis player with about ten years of experience. Read this whole brief and `docs/design.md` before doing anything. Then follow "First session" at the bottom.

## 1. What we are building

SecondServe turns phone video of a tennis serve into a physics-based digital twin of the player, simulates candidate technique changes, and says which single change to make first for a goal (start with ball speed).

The product's only real output is a ranking: "fix this first". So the thing that must be accurate is the ranking, not the absolute numbers. Keep that in mind in every design choice.

The full design is in `docs/design.md`. If this brief and the design disagree, this brief wins, and you tell me about the conflict.

## 2. MVP scope

In scope:
- Any player (demoed on me), one goal (ball speed).
- One-phone capture (for example a SwingVision setup behind or at the back corner of the court), single-view kinematics with floor contact, a serve pose prior and the court for camera placement, tracked racket (decision 021, which replaced two phones, decision 017). The two-phone pipeline stays as a validation tool.
- Personal MuJoCo body, a tracking policy that reproduces the serve, an analytic ball impact and flight model.
- Lever sweep: edit one technique feature, re-simulate under torque limits, rank.
- A simple mesh viewer with before and after.
- Benchmarks and a results scoreboard (section 6).

Out of scope until the MVP works. Do not start these without asking:
- Gaussian-splat avatar, match-a-pro mode, free-search optimisation, muscle models, any web backend or accounts.

## 3. Build order

Work on these in order. Each one is a milestone with acceptance criteria. Do not start the next until the current one passes or I say to move on.

- **M0 Scaffold.** Repo layout, `CLAUDE.md`, `.gitignore`, environment setup, test runner, docs skeleton, empty scoreboard. Accept: fresh clone installs and tests run green with one command.
- **M1 Public data.** Loaders and a basic 3D marker viewer for the Bath tennis serve dataset and Driveline OpenBiomechanics pitching. Accept: every trial loads, units and axes are documented and unit-tested, one clip per dataset renders to `media/`.
- **M2 Physics body.** Generate a MuJoCo humanoid scaled to a subject from marker data, fit joint angles, run the inverse-dynamics check. Accept: residual force on the pelvis reported per trial; target under 10% of body weight.
- **M3 Tracking and ball.** A policy tracks a public serve and a public pitch in simulation. Analytic ball impact and flight implemented with a hand-computed test case. Accept: tracking error and outcome error written to the scoreboard.
- **M4 Kinematics from one phone.** Camera placement from the court, single-view body fit and racket pose. Synthetic one-camera test on held-out lab serves first, then my real footage. Accept (decision 021): synthetic MPJPE at most 50 mm with trunk rotation and knee bend within 10 degrees and contact height within 5 cm; on real footage, reprojection under 3 px and serve-to-serve consistency.
- **M5 Join.** My serve reproduced in simulation, plus known-answer tests (for example, restricted knee motion should lower ball speed). Accept: held-out ball speed error and known-answer sign accuracy on the scoreboard.
- **M6 Ranking.** Lever sweep, same-day ranking stability, comparison against a generic checklist baseline and against my blind expert annotations. Accept: all three on the scoreboard.
- **M7 Viewer.** three.js mesh viewer with before and after overlay and a scrubber.

M1 to M3 need no camera data, so start there while I organise the first capture session.

## 4. Engineering rules

- **One task at a time.** Each task has an input, an output and a metric. State all three before you write code.
- **Plan first.** For anything beyond a small edit, show me a short plan and wait for my go-ahead.
- **Synthetic ground truth before real data.** Every estimator gets a test with a known answer before it touches real recordings.
- **Inspect, do not assume.** Before writing a loader, open the data and report its actual structure, units, frame rate and marker names. The same goes for third-party code: read it before wrapping it.
- **One world frame.** z up, metres, seconds, radians. Origin and axes documented in `CLAUDE.md`. Every array's frame and units go in its docstring. Convert at the boundary where data enters.
- **Wrap, do not fork.** Third-party research code lives in `third_party/` at a pinned version and is never edited. Write thin adapters.
- **Never change a metric threshold or a test to make something pass.** If a target looks wrong, stop and tell me.
- **Never fabricate.** No invented data, results, citations or numbers. If a file is missing or a run failed, say so plainly.
- **Report what you verified.** End every task with: what you ran, what passed, what you did not verify and why.
- **Visual checks count.** Each pipeline stage writes a short overlay clip or plot to `media/`. Tell me which file to look at.
- **Ask before anything expensive.** Downloads over 1 GB, training runs over 30 minutes, new heavy dependencies, or anything that needs an account, licence or payment.
- **Licences.** Some assets are research-only or registration-gated (SMPL family, some model weights, the Driveline data is non-commercial). Do not try to work around a gate. Tell me what to download and where to put it. Keep a `docs/licenses.md` table of every dataset and model we use.
- **Small, readable code.** Type hints, docstrings, no speculative abstractions. Prefer a boring script that works over a framework.

## 5. Git rules (read carefully)

You may commit locally. You may not touch the remote without my explicit approval each time.

**Never, without asking first and getting a clear yes in this conversation:**
- `git push` in any form, including pushing tags or new branches.
- Creating or merging pull requests, releases or issues on GitHub (for example with `gh`).
- Force-pushing, rewriting pushed history, or changing remotes.

One approval covers one push. It does not carry over to the next one.

**When to even suggest a push.** Only at a meaningful checkpoint:
- a milestone from section 3 has met its acceptance criteria, or
- a substantial, coherent piece of a milestone is finished, with tests green, the scoreboard regenerated and the log entry written.

Do not suggest pushing for work in progress, small fixes, refactors, doc tweaks or a single passing test. Expect to propose a push a few times per milestone at most, and never more than once per working session unless I ask. If I have not asked and no checkpoint has been reached, do not bring it up.

**How to ask.** Give me one short summary and then wait:
- branch name and the commits that would go up,
- what changed, in two or three lines,
- test status and the scoreboard rows that moved,
- anything unverified or risky.

**Local hygiene.**
- Work on a branch per milestone (`m1-public-data`), not directly on `main`.
- Commit locally at natural stopping points with clear messages. Local commits do not need my approval.
- Never commit videos, datasets, model weights, checkpoints or secrets. Keep `.gitignore` current and check `git status` before every commit.
- Only small result files (`results/*.json`), plots and short demo clips go in the repo.

## 6. Benchmarks and the scoreboard

`RESULTS.md` is generated by a script from `results/*.json`. Nobody edits it by hand. Every row records the commit hash, dataset, metric, value and date. Cells stay "not yet measured" until a run produces them.

Rows to build toward:
1. Kinematics error against ground truth on a public high-speed sports dataset.
2. Ablation: joint-angle error with and without the physics tracker.
3. Simulated versus measured throw speed across Driveline pitchers (error and correlation).
4. My serve: ball speed error on held-out serves.
5. Ranking stability across same-day captures.
6. Sign accuracy on known-answer technique changes.
7. Top-pick agreement with blind expert annotation, against a generic checklist baseline.

If a result is bad, record it anyway. A negative result with an honest analysis is a deliverable.

## 7. Documentation you maintain

Keeping these current is part of finishing a task, not a separate chore.

- `README.md`: one-paragraph pitch, current scoreboard, latest demo clip, how to run.
- `docs/design.md`: the design document. Propose edits; do not rewrite it silently.
- `docs/decisions/NNN-title.md`: one short note per real decision: context, options, choice, why.
- `docs/log/YYYY-MM-DD.md`: at the end of each working session, draft an entry: what we tried, what worked, what failed, numbers, one figure, next step. I will edit it.
- `docs/licenses.md`: datasets and models with licence and source.
- `media/`: one short demo clip per milestone.

Write these so I can build a progress presentation straight from them: timeline, scoreboard, clips, decisions, and one failure worth explaining.

## 8. Repository layout

```
secondserve/
  CLAUDE.md
  README.md  RESULTS.md
  docs/        design.md  decisions/  log/  licenses.md
  packages/
    datasets/    public data loaders
    capture/     sync, calibration, session validation
    perception/  masks, keypoints, body init (adapters)
    kinematics/  multi-view fit, racket pose, events, levers
    bodymodel/   BodyModel interface and implementations
    athlete/     athlete.json schema, MuJoCo XML generator
    sim/         env, rewards, tracking, rollouts
    ball/        impact and flight
    whatif/      lever edits, sweeps, ranking
    viewer/      three.js app
  scripts/       make_results.py and one-off runners
  results/       small JSON outputs
  media/         demo clips and plots
  tests/
  third_party/   pinned, never edited
  data/          not in git
```

Create packages when a milestone needs them, not all up front.

## 9. When to stop and ask me

- Anything in section 5.
- A choice that changes scope, the build order, or a metric definition.
- Tennis or coaching judgement: lever definitions, what counts as a fault, exercise choices. I am the domain expert here; ask me.
- You have tried twice and are still stuck. Tell me what you tried and what you think is wrong.
- Something in the design looks incorrect or infeasible.

Otherwise, keep going without checking in on every step.

## 10. First session

Do these in order.

1. Read `docs/design.md` and this brief. Tell me in under ten lines what you understand the MVP to be, and list anything unclear or contradictory.
2. Ask me what you need to know about my setup: operating system, GPU, Python environment preference, and whether a GitHub remote exists yet.
3. Propose a plan for M0 and wait for my go-ahead.
4. On approval, do M0. As part of it:
   - write a `CLAUDE.md` under 200 lines that captures the rules in sections 4, 5 and 9 plus the commands to install, test and regenerate the scoreboard;
   - show me a proposed `.claude/settings.json` that makes `git push` always prompt, and let me decide whether to add it;
   - create the docs skeleton, the empty scoreboard and its generator script.
5. Draft the first `docs/log/` entry and stop. Do not start M1 until I say so.
