# SecondServe

SecondServe turns phone video of a tennis serve into a 3D, physics-simulated twin of the
player, then tests technique changes on the twin to see what each one does to racket speed.

![Physics twin serving on its own (blue) against the lab recording (grey)](media/m3_twin_bath_readme.gif)

## Pipeline

```mermaid
flowchart LR
  A[Phone video<br/>one camera behind the server] --> B[Court calibration<br/>OpenCV line detection + homography]
  A --> C[Detection<br/>YOLOX person + racket,<br/>RTMW 133 keypoints, ONNX Runtime]
  B --> D[Whole-serve 3D fit<br/>sparse Gauss-Newton]
  C --> D
  D --> E[Physics twin<br/>MuJoCo body, windowed CMA-ES<br/>under the player's own strength]
  E --> F[Ball model<br/>racket-ball impact]
  E --> G[What-ifs<br/>technique change as a joint limit,<br/>re-optimise for racket speed]
```

| Stage | Code |
| --- | --- |
| Court calibration | `packages/capture/court.py` |
| Person, racket and keypoint detection | `packages/perception/` |
| 3D fit | `packages/kinematics/`, `scripts/fit_real_serve.py` |
| Physics twin | `packages/sim/`, `scripts/optimise_clip.py` |
| What-ifs | `packages/whatif/` |

## Results

Full scoreboard: [RESULTS.md](RESULTS.md), generated from `results/*.json`. Each result records
the commit it came from.

**Video to 3D, against lab motion capture (row 1).** A real phone video has no ground truth, so
the 3D fit is measured on public lab serves (Bath tennis serve dataset, marker motion capture).
Each serve is seen through a simulated phone behind the server, with 6 px detector noise and 3%
wild detections. Joint position error over the whole serve: **29.9 mm mean** over 5 serves (28.2 to
31.7 mm); on the 4 serves never used for tuning, 28.2 to 30.9 mm. This is a best case: the true
camera and limb lengths are given.

**Physics twin, against the lab recording (rows 8 and 9).** The twin serves on its own under
physics, with no outside force holding it up. Mean joint-angle error 5.2 to 6.0 deg, and
racket-head speed at contact within 3.5% (mean absolute error), over the same 5 serves.

**Player's own serves.** 23 serves from SwingVision screen recordings, from two sessions. Every
serve has a 3D fit and a twin, each scored against the video it came from:

| Measure | Median over 23 serves |
| --- | --- |
| 3D fit vs video (reprojection) | 5.8 px |
| Twin vs video, under physics | 16.4 px |
| Twin finishes the serve without falling | 21 of 23 |

Details: `docs/twin_versions.md`. The player's footage and overlays stay local.

**What-ifs, against known answers.** A technique change is applied as a joint limit and the
twin re-optimises its serve for racket speed. On lab serve 39, limiting a joint costs speed, as
it should: holding the wrist lowers racket speed by 5.9% (4.7 standard errors, 5 seeds), and
halving the knee bend lowers it by 3.6% (3.6 standard errors, 10 seeds).

## How to run

Requires macOS or Linux, [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python 3.11
itself. Everything runs on a laptop CPU.

```
make check     # fresh clone: install the locked environment, lint, test, verify the scoreboard
make fit3d     # video to 3D on 5 lab serves, writes scoreboard row 1 (about 6 min a serve)
make twin      # physics twins of the same serves, rows 8 and 9 (hours on a CPU)
make results   # regenerate RESULTS.md
```

`fit3d` and `twin` need the Bath dataset in `data/public/`. Datasets and recordings are not in
git; `docs/licenses.md` lists each dataset, its licence and where to get it. Script index:
`scripts/README.md`.

## Limits

- 30 fps phone video holds about one frame in the last 30 ms before contact, so the player's
  racket and ball speed are not measured from it.
- Trunk turn is the weakest angle from one camera behind the server: off by up to 19 deg on
  the lab serves.
- Strength comes from the recorded serve itself, not from a measured player.
- The what-if test covers one lab serve and two changes that restrict a joint.

Design: `docs/design.md`. Decisions: `docs/decisions/`. Scope and build order: `KICKOFF.md`.
