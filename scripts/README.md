# Scripts

Runners for each stage of the pipeline, in the order a serve goes through them. The reusable
code they call lives in `packages/` (imported as `secondserve`). Every script's docstring has
its usage line.

## Pipeline on a player's video

| Stage | Script | What it does |
| --- | --- | --- |
| 1 Capture | `find_serves_2d.py` | Finds one player's serves in a SwingVision recording |
| 1 Capture | `mark_court.py` | Camera from clicked court corners, when automatic court detection fails |
| 1 Capture | `label_serves.py` | Local page: one clip per serve; the player labels side, type, aim and result |
| 2–3 2D and 3D | `fit_real_serve.py` | 2D keypoints and racket, then the whole-serve 3D fit, for one serve |
| 4 Twin | `optimise_clip.py` | MuJoCo twin by windowed CMA-ES (also used for lab clips) |
| Check | `twin_metrics.py` | Twin vs video (px), 3D vs video, wobble, drive-arm distance |
| Check | `overlay_twin.py` | Draws the twin on the player's own video |
| View | `render_twin.py`, `export_viewer.py` | Stick-figure clip; export for the 3D viewer |

## Lab tests with known truth (Bath motion capture)

| Script | What it measures |
| --- | --- |
| `m4_synthetic_fit.py` | One-phone 3D fit on a virtual phone (`make fit3d`, scoreboard row 1) |
| `chain_metrics.py` | The whole chain, from virtual phone to twin, at 30 and 240 fps |
| `score_optim.py` | Twin tracking error and racket speed (`make twin`, rows 8 and 9) |
| `research_metrics.py` | Standard tracking metrics for twin runs |
| `m4_detector_check.py` | 2D keypoint detector accuracy on rendered images |
| `consistency_check.py` | How much outside force a recording itself demands |
| `camera_study.py` | Capture design: two or three phones (decision 017) |

## Earlier milestones and the baseline

| Script | Purpose |
| --- | --- |
| `train_tracker.py`, `eval_tracker.py`, `training_progress.py` | PPO tracking policy (decisions 014–016); the baseline that CMA-ES replaced |
| `m2_inverse_dynamics.py`, `m2_diagnose.py` | M2 physics-body check on Driveline pitches |
| `render_public_clips.py`, `render_bath_body.py` | M1 and M3 visual checks |
| `serve_features_2d.py`, `speed_order.py` | 2D technique measures; twin speed order vs SwingVision (not used as proof) |
| `make_results.py` | Regenerates `RESULTS.md` from `results/*.json` |
