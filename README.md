# SecondServe

SecondServe builds a physics-simulated twin of a tennis player from one phone video of their
serve. The twin is a MuJoCo body with weight, joint limits and the player's own strength, and it
serves on its own under physics, with no outside force holding it up. Because it obeys physics,
you can change its technique and see what happens to racket speed.

![Physics twin serving on its own (blue) against the lab recording (grey)](media/m3_twin_bath_readme.gif)

## How it works

```mermaid
flowchart LR
  A[Phone video<br/>one camera behind the server] --> B[Court calibration<br/>OpenCV line detection + homography]
  A --> C[Detection<br/>YOLOX person + racket,<br/>RTMW 133 keypoints, ONNX Runtime]
  B --> D[Video to 3D<br/>whole-serve sparse Gauss-Newton fit]
  C --> D
  D --> E[Physics twin<br/>MuJoCo body, windowed CMA-ES<br/>under the player's own strength]
  E --> F[What-ifs<br/>technique change as a joint limit,<br/>re-optimise for racket speed]
```

1. **Video to 3D.** Find the court, the player, the racket and 133 body keypoints in each frame,
   then solve for the 3D motion of the whole serve that best explains what one camera saw.
2. **Physics twin.** A simulated body reproduces that motion with its own muscles, staying
   balanced under gravity. Strength fades as a joint turns faster, as real muscle does.
3. **What-ifs.** Limit a joint (stiffer wrist, less knee bend) and let the twin re-optimise its
   serve for racket speed.

## Results

Full scoreboard: [RESULTS.md](RESULTS.md), generated from `results/*.json`
## Code

| Stage | Code |
| --- | --- |
| Court calibration | `packages/capture/court.py` |
| Person, racket and keypoint detection | `packages/perception/` |
| Video to 3D | `packages/kinematics/`, `scripts/fit_real_serve.py` |
| Physics twin | `packages/sim/`, `scripts/optimise_clip.py` |
| What-ifs | `packages/whatif/` |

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

Design: `docs/design.md`. Decisions: `docs/decisions/`.
