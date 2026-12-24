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

Each stage is tested on two sets of serves. Lab serves (public Bath dataset, marker motion
capture) have the true motion, so errors are in millimetres and degrees. Serves imported from SwingVision have no motion capture, so they are scored against calculated metrics.

| | Lab serves (true motion known) | Player's own serves (video only) |
| --- | --- | --- |
| **Physics twin** | joint angles within 5.2 to 6.0 deg; racket speed at contact within 3.5% | 16.4 px from the video (median); 21 of 23 finish the serve without falling |
| **Video to 3D** | 29.9 mm mean error |
| **What-ifs** | known answers reproduced: holding the wrist costs 5.9% of racket speed, halving the knee bend 3.6% | |

- **Physics twin:** the twin copies the lab's own recording, which tests the physics
  stage on its own. 5 serves. Scoreboard rows 8 and 9.
- **Video to 3D:** each serve is seen through a phone behind the server,
  with 6 px detector noise and 3% wild detections.
- **Player's own serves:** two SwingVision sessions, the full chain from video to 3D to twin.
  Details in `docs/twin_versions.md`; the footage stays local.
- **What-ifs:** lab serve 39. Limiting a joint should cost speed, and it does, by 4.7 and 3.6
  standard errors (5 and 10 seeds).

Full scoreboard: [RESULTS.md](RESULTS.md), generated from `results/*.json`, each result tied to
the commit it came from.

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
