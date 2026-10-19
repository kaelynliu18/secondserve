# The player's twin, version by version

One serve (SwingVision, 18 October practice, serve 2, ad side), one camera, about 30
frames per second. Every version is judged on the same four measures (targets set before the
iterations): the 3D serve's match to the video, how closely the twin follows that 3D serve,
how steady the twin is, and whether it finishes the serve. GIFs are in `media/archive/`
(local: the player's own footage).

| Measure | Target |
| --- | --- |
| 3D serve vs video (median per frame) | under 10 px (about 1.5% of the player's height) |
| Twin vs 3D serve, joint angles | at or under the lab twin, 5.1 deg |
| Twin wobble above 6 Hz | at or under the lab twin: joints 1.0 deg, pelvis 1.2 mm |
| Twin vs video (median per frame) | as close to the 3D serve's match as possible |
| Completes the serve with no outside help | always |

| Version | What changed | 3D vs video | Twin follows 3D | Wobble (joints, pelvis) | Twin vs video | Finished | Racket speed at contact (twin / 3D) | GIF |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v0 | First run: 3D serve straight into the twin | 14.7 px | 12.0 deg | n/a | n/a | No: fell at 1.4 s of 2.8 s | n/a | none |
| v1 | 3D serve smoothed before the twin (pelvis 4 Hz, orientation 6 Hz, joints 8 Hz; single-frame glitches removed): unsmoothed, the pelvis moved at up to 13.6 m/s | 12.2 px | 5.8 deg | 1.42 deg, 2.9 mm | 34.8 px | Yes | 14.7 / 16.7 m/s | `twin_kaelyn_serve2.gif`, `twin_overlay_v1.gif` |
| v2 | 3D serve fitted with the serve prior 4 times weaker (5 instead of 20 px per rad): on 13 serves it matched the video 40% closer | 8.4 px | 7.9 deg | 2.11 deg, 2.8 mm | 33.5 px | No: fell at 94%, in the landing | 21.1 / 20.5 m/s | `twin_overlay_v2.gif` |
| v3 | Racket tracked in the video (YOLOX-s box nearest the hand, a racket point in the 3D fit); twin commands penalised 3 times more for jerkiness (smoothness 1e-3) | 8.3 px | 5.7 deg | 1.86 deg, 3.0 mm | 23.5 px | Yes | 12.5 / 10.3 m/s at the estimated contact frame (peak near contact 23 m/s: the contact estimate is early) | `twin_overlay_v3.gif` |
| v4a | v3 with the twin's commands penalised 3 times more again (3e-3) | 8.3 px | 6.2 deg | 1.93 deg, 2.8 mm | 27.8 px | Yes | (30 fps: not used to judge) | none |
| v4b | v3 with the pelvis tied 3 times tighter to the 3D serve (weight 10) | 8.3 px | 7.2 deg | 1.92 deg, 2.7 mm | 29.7 px | Yes | (30 fps: not used to judge) | none |

Finding after v4: the twin's wobble was already in its input. The weaker prior (v2 on) let the
joint finder's frame-to-frame jitter into the 3D serve (input wobble 1.47-1.63 deg against
0.72 with the strong prior, arms worst), and the twin copied it; smoothing the twin's
commands (v4a) or tying its pelvis (v4b) could not remove it. The 3D fit's smoothness over
time was set on synthetic detections; real detections are noisier. Smoothness 4x: video
10.6 px, input wobble 0.99 deg; 16x: 10.7 px, 0.44 deg (below lab motion capture, 1.68).

Racket speed at the contact frame is not used to judge versions: at about 30 fps the fastest
moment falls between frames (the racket's and the wrist's highest points land on the same
frame on serve 2), so it waits for higher-frame-rate footage.
| v5 | 3D fit smoothness 16x (real detections are noisier than synthetic); twin as v3 | 6.4 px | 5.3 deg | 1.03 deg, 1.9 mm | 22.1 px | Through contact + 0.2 s; fell in the landing | (30 fps: not used to judge) | `twin_overlay_v5.gif` |

Decision after v5 (2026-10-19): the working twin covers the serve through contact plus a short
margin, because everything that affects the ball happens by contact; the landing (worst seen
by one camera: the kick-back leg and the feet meeting the floor) is a known gap, fixed later.
| v6 | Physics-consistent 3D fit: the centre of mass may only accelerate as the feet allow (no support in the air, push not pull, at most 4 g, sideways within friction; acceleration over 40 ms). Sideways force the 3D needs: 4.22 to 1.57 body weights (95th percentile) | 5.5 px | 4.3 deg | 0.75 deg, 1.5 mm | setup 22.9, drive to contact 30.4, landing 39.0 px (v5: 17.9, 37.6, fell) | Yes, landing included | (30 fps: not used to judge) | `twin_overlay_v6.gif` |

v6 needs realistic strength: lower-trunk ceiling 296 N m (about 5 N m/kg) against 773 (13.6 N m/kg) for v5, because the 3D no longer asks for impossible trunk motion. On held-out lab serves the physics term is neutral (one phone behind, MPJPE mean 28.6 to 27.7 mm).
