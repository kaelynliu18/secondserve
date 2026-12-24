# Media

The minimum set of figures that shows the process and the progress, one per step. Superseded
clips and figures from earlier experiments are in `archive/` (local only, not in git; older
versions stay in the git history).

| File | Step | Shows |
| --- | --- | --- |
| `m1_bath_serve_58.gif` | M1 data | A public lab-recorded serve (motion-capture markers): the input the twin was built against |
| `m2_residual_1031_2_ik.png` | M2 body | Physics check of a personal body: ground force the recorded motion needs against the force plates |
| `m3_consistency_bath.png` | M3 data check | The recorded serve needs outside force no body can make during the jump: the data, not the twin, is at fault there |
| `m3_twin_bath.gif` | M3 twin | The twin (blue stick figure: simulated joint centres) serving on its own against the recording (grey) |
| `m3_twin_bath_readme.gif` | M3 twin | README demo: the twin (blue) serving lab serve 39 under fading strength against the recording (grey) |
| `m4_input_views.png` | M4 input | What the two phones see: the 2D points the 3D fit takes, exact and with realistic noise |
| `m4_detector_check.png` | M4 joint finder | RTMW's detected joints (blue) against the true joints (grey circles) on a rendered body |
| `m4_synthetic_fit.png` | M4 3D fit | Two virtual phones: joint error per joint and over the serve |
| `m4_synthetic_fit_px6.png` | M4 3D fit | Two virtual phones with 6 px detector noise |
| `m4_synthetic_fit_px6_behind.png` | M4 3D fit | One phone behind (the SwingVision spot), 6 px noise: joint error per joint and over the serve |
| `m4_synthetic_fit_px6_side.png` | M4 3D fit | One phone at the side, 6 px noise |
| `m4_synthetic_fit_px6_corner.png` | M4 3D fit | One phone at the back corner, 6 px noise |

Regenerate: `scripts/render_twin.py` (twin clip; `--solid` and `--mesh` for other looks),
`scripts/m4_synthetic_fit.py`, `scripts/m4_detector_check.py`, `scripts/consistency_check.py`.
