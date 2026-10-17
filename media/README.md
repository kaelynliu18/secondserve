# Media

One short clip or plot per pipeline stage. In the stick-figure simulation clips, lines are the
simulated body and dots are the recording. In the 3D clips (`m3_twin_*`), the blue stick figure is
the simulated twin (its joint centres, the joints the optimiser compares) and the grey one the
recording; `render_twin.py --solid` draws the simulated capsule bodies, and `--mesh` an SMPL-X
hologram: a
display mesh (non-commercial licence, `docs/licenses.md`) posed from the joint angles, which
cannot line up exactly with the simulated body.

| File | Stage | Shows |
| --- | --- | --- |
| `m1_bath_serve_58.gif` | M1 public data | Bath serve markers, trial 58 |
| `m1_driveline_1031_2.gif` | M1 public data | Driveline pitch markers, pitch 1031_2 |
| `m2_residual_1031_2_ik.png` | M2 physics check | Ground force the motion needs against the force plates, one pitch (current fitting method) |
| `m2_residual_hist_ik.png` | M2 physics check | Residual across 403 pitches (current fitting method) |
| `m2_diagnosis_ik.png` | M2 physics check | Where the residual comes from (current fitting method) |
| `m2_residual_1031_2.png`, `m2_residual_hist.png`, `m2_diagnosis.png` | M2 physics check | Same, before the fitting fixes of decision 010 |
| `m3_bath_body_39.gif`, `m3_bath_body_58.gif` | M3 body fit | Serve body posed frame by frame from the markers (no physics) |
| `m3_serve_nohelp_through_contact.gif` | M3 tracking | Serve under physics, no helper: through ball contact (1.47 s), falls at 1.51 of 1.67 s |
| `m3_pitch_nohelp_ct4.gif` | M3 tracking | Pitch under physics, no helper: falls at 1.19 of 1.52 s |
| `m3_consistency_bath.png`, `m3_consistency_driveline.png` | M3 recording check | Outside force and torque the recorded motion needs beyond what the feet can give, frame by frame (decision 016) |
| `m3_twin_bath.gif` | **M3 demo (current)** | Serve twin in 3D against the recording (ghost): grounded target and smoothness cost (decision 018), no helper, whole serve, 5.1 deg |
| `m3_twin_driveline.gif` | M3 validation | Pitch twin in 3D against the recording, same settings as the serve: whole clip, no helper, 4.5 deg |
| `m3_optim_bath_lookahead.gif` | M3 tracking (stick figure) | Serve by direct optimisation with look-ahead windows, no helper: 98% of the clip, through ball contact (decision 016) |

`archive/` (not in git) holds superseded experiment clips from earlier controller versions.
