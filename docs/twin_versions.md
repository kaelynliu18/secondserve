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
| v7 | Strength counted only up to 0.2 s after contact (`real:<npz>:m56.7:s0.2` plus `own_need_until_s`), for both the starting ceilings and the own-need raise. In v6 the landing (worst seen by one camera; 793 N m of twist from nowhere) set the right-hip ceiling at 852 N m, 14.9 N m/kg, and the twin leaned on it from the setup on | 5.5 px | 4.8 deg (thirds 2.3 / 4.3 / 6.6; v6 2.3 / 3.7 / 5.8) | 0.79 deg, 1.5 mm | 33.4 px (v6 31.4, same tool) | Yes, landing included | (30 fps: not used to judge) | none |

| v8 | Upper-body position cost in the optimiser (`--upper-weight 1.5`): thorax, head, both arms, hands and racket scored by position relative to the pelvis, so a trunk-tilt error that moves the whole arm costs more than a wrist error. Same strength as v7 | 5.5 px | 4.97 deg | 0.82 deg, 1.4 mm | 14.7 px (v7 33.4) | Yes, landing included | (30 fps: not used to judge; 16.1 / 18.0 m/s, v7 14.8) | `twin_overlay_v8.gif` |

v8 drive measures (0.6 s before contact to just after): hitting arm (shoulder, elbow, wrist) vs
video 51.2 to 18.2 px, sideways trunk-tilt error vs the 3D serve 8.3 to 5.3 deg. Weights tried:

| Upper weight | Twin follows 3D | Wobble (joints) | Twin vs video | Drive arm vs video | Drive tilt error | Racket (twin / 3D) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 (v7) | 4.8 deg | 0.79 deg | 33.4 px | 51.2 px | 8.3 deg | 14.8 / 18.0 m/s |
| 1.5 (v8) | 4.97 deg | 0.82 deg | 14.7 px | 18.2 px | 5.3 deg | 16.1 / 18.0 m/s |
| 2 | 5.34 deg | 0.88 deg | 15.7 px | 17.1 px | 7.9 deg | 17.3 / 18.0 m/s |
| 3 | 5.17 deg | 0.89 deg | 14.4 px | 17.1 px | 7.2 deg | 17.3 / 18.0 m/s |
| 10 | 6.51 deg | 1.03 deg | 16.3 px | 16.1 px | 5.5 deg | 16.3 / 18.0 m/s |

1.5 is the only weight that keeps the joint (5.1 deg) and wobble (1.0 deg) targets. The tilt
error is not monotone in the weight, so part of the spread between weights is optimiser noise.
Lab check, Bath serve 39 (motion capture, tuned-on serve), weight 3: MPJPE 62.1 to 35.1 mm,
racket speed at contact -11.8% to -2.2%, joint-angle error 5.1 to 6.0 deg.

v7 strength the twin uses (peak, N m/kg; 56.7 kg): right hip 14.9 to 3.0, right knee 4.2 to 3.0, left hip
6.6 to 4.0, left ankle 2.6 to 2.0; trunk unchanged (lower trunk 5.2, upper-trunk turn 4.1). The
hand's fastest moment now falls on the 3D serve's (v6: 0.11 s late). Reference points: lab twins
on motion-capture serves (Bath 39 and 2, about 71 kg) use 2.2-3.9 at the hips and knees, 2.0-2.6
at the ankles and 4.6-5.3 at the lower trunk; women's maximal drop jumps peak at hip 1.8,
knee 2.0, ankle 1.6 (Deng et al. 2025, Front. Bioeng. Biotechnol., doi 10.3389/fbioe.2025.1653751,
18 collegiate volleyball players). Still high: the front (left) knee, 7.3 N m/kg, set by the leg
drive 0.33 s before contact (2.2 body weights through the feet with the knee about 33 cm off the
force line). Knee bend lies mostly along the camera's line of sight from behind, so the depth of
the 3D knee is the next thing to check.

13-serve check of the v6 3D fit (same session, fit-time reprojection over all joints, median px
per frame): 9.7, 10.0, 10.8, 10.8, 10.9, 16.5, 10.3, 11.8, 13.1, 10.1, 11.9, 12.6, 12.6. Twelve of 13
within 9.7-13.1 px; serve 6 is the outlier.

Current twin recipe (v8), from a `fit_real_serve.py` npz; `TC` is the serve's contact time in
the clip (seconds from its start) plus 0.2:

```
uv run python scripts/optimise_clip.py --clip "real:<npz>:m<kg>:s0.2" --ground-ref \
  --env ground_support=true stance_kappa=16 root_bandwidth=12.566370614359172 \
  ct_bandwidth=25.132741 ankle_armature=0.02 support_follows_recording=true \
  own_need_margin=1.2 action_scale=0.3 own_need_until_s=TC \
  --window 0.5 --step 0.2 --knots 7 --gens 300 --smooth-weight 1e-3 --pelvis-weight 3 --upper-weight 1.5 --workers 8
```

v6 on four more serves (same session, v6 settings, standard metrics):

| Serve | 3D vs video | Twin follows 3D | Wobble (joints, pelvis) | Twin vs video | Finished | Sideways force the 3D needs (95th pct) |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 5.5 px | 4.3 deg | 0.75 deg, 1.5 mm | 31.4 px | Yes | 1.57 BW |
| 1 | 4.9 px | 4.3 deg | 0.85 deg, 1.8 mm | 30.3 px | Yes | 2.47 BW |
| 4 | 5.9 px | 3.9 deg | 0.85 deg, 1.7 mm | 38.9 px | Yes | 1.27 BW |
| 7 | 7.2 px | 4.6 deg | 0.83 deg, 1.7 mm | 29.2 px | Yes | 3.25 BW |
| 8 | 7.6 px | 4.5 deg | 0.96 deg, 1.7 mm | 31.2 px | Yes | 3.52 BW |

All five finish and meet the joint and wobble targets; pelvis wobble (1.5-1.8 mm) misses 1.2 mm on
all. Serves 7 and 8 still ask for over 3 body weights sideways: the physics term is weaker there.

v8 on all 13 serves of the session (v6 3D fits, `kaelyn_day2_serveN_v6.npz`, v8 recipe, strength
window to contact + 0.2 s):

| Serve | 3D vs video | Twin follows 3D | Wobble (joints, pelvis) | Twin vs video | Drive arm vs video | Finished |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 4.9 px | 5.08 deg | 0.92 deg, 1.6 mm | 18.5 px (v6 30.3) | 16.5 px | Yes |
| 2 | 5.5 px | 4.97 deg | 0.82 deg, 1.4 mm | 14.7 px (v6 31.4) | 18.2 px | Yes |
| 3 | 6.0 px | 4.92 deg | 0.83 deg, 1.5 mm | 22.2 px | 21.3 px | Yes |
| 4 | 5.9 px | 4.35 deg | 0.86 deg, 1.5 mm | 16.2 px (v6 38.9) | 18.3 px | Yes |
| 5 | 5.7 px | 4.26 deg | 0.83 deg, 1.4 mm | 15.8 px | 16.5 px | Yes |
| 6 | 11.4 px | 7.28 deg | 1.26 deg, 2.3 mm | 30.4 px | 23.0 px | Yes |
| 7 | 7.2 px | 4.56 deg | 0.84 deg, 1.8 mm | 18.0 px (v6 29.2) | 18.6 px | Yes |
| 8 | 7.6 px | 4.74 deg | 0.93 deg, 1.7 mm | 22.4 px (v6 31.2) | 16.8 px | Yes |
| 9 | 8.8 px | 5.28 deg | 1.05 deg, 2.0 mm | 22.1 px | 24.0 px | Yes |
| 10 | 4.9 px | 3.72 deg | 0.82 deg, 1.4 mm | 15.8 px | 13.8 px | Yes |
| 11 | 6.8 px | 5.53 deg | 0.90 deg, 1.5 mm | 19.4 px | 19.7 px | Yes |
| 12 | 7.4 px | 5.27 deg | 1.09 deg, 1.7 mm | 16.6 px | 26.1 px | Yes |
| 13 | 7.2 px | 5.48 deg | 1.05 deg, 2.0 mm | 20.7 px | 30.0 px | Yes |

All 13 finish. Twin vs video 15-22 px on 12 of 13 (serve 6, whose 3D fit is the worst, 30 px).
Joint target (5.1 deg) missed on 6 serves (1, 6, 9, 11, 12, 13; all but serve 6 by under
0.5 deg); wobble target (1.0 deg) on 4 (6, 9, 12, 13). Pelvis wobble 1.4-2.3 mm (target 1.2).

Speed order (`scripts/speed_order.py`, labels by the user, SwingVision speeds relative only):
the twin's peak racket-head speed at contact does not rank the serves. All 13: rho -0.44;
first serves (7): -0.25; second serves (6): +0.15. The twin gives the slice second serves a
higher racket speed than the flat first serves in 79% of pairs (ball speed is not racket speed
alone: a slice brushes the ball). The 3D serve the twin copies does no better (-0.37), and the
2D video measures near contact do not rank them either: at about 30 fps the racket near contact
falls between frames. Figure: `media/m4_speed_order_swingvision.png`.

## Whole chain with known truth (Bath, one virtual phone behind)

Bath held-out serves rebuilt from one virtual phone (6 px noise, 3% wild detections, the
decision 021 fit) at 30 and 240 fps, then a v8 twin on each fit (strength window to contact +
0.2 s), all scored against the motion capture (`scripts/chain_metrics.py`, code 6200193 and
e00fece; 60 and 120 fps fits made, twins not run). Racket-head speed at the true contact:

| Serve | fps | 3D MPJPE | Twin MPJPE | True racket | 3D error | Twin error |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 30 | 27.8 mm | 39.8 mm | 26.1 m/s | -21.4% | -24.5% |
| 2 | 240 | 23.7 mm | 40.8 mm | 26.1 m/s | +2.5% | -0.6% |
| 45 | 30 | 37.2 mm | 48.4 mm | 25.1 m/s | -18.0% | -16.6% |
| 45 | 240 | 31.8 mm | 49.8 mm | 25.1 m/s | -20.2% | -10.6% |
| 93 | 30 | 32.1 mm | 49.9 mm | 29.1 m/s | -25.4% | -26.8% |
| 93 | 240 | 26.6 mm | 52.2 mm | 29.1 m/s | -1.4% | -17.9% |
| 108 | 30 | 38.4 mm | 53.9 mm | 33.1 m/s | -41.3% | -44.6% |
| 108 | 240 | 30.0 mm | 51.6 mm | 33.1 m/s | -29.3% | -26.8% |

Physics does not recover racket speed the video misses: the twin's error follows its 3D
input's at both frame rates, and the twin's body error (40-54 mm) is above its input's. Only a
better 3D input helps. Sampling the truth itself at the phone rate costs -8 to -50% at 30 fps
and under 3% at 240, so at 240 the loss is the fit's. The truth in these runs is the Bath
reference before decision 022 (hitting-arm angle flips); the fits are re-run on the corrected
reference.

On the corrected reference (decision 022, code ed70077), the one-phone fits alone, racket-head
speed at the true contact (scratch scorer on `--save` fits; the twins are not re-run yet):

| Serve | True racket (old truth) | 240 fps fit (old) | 30 fps fit (old) |
| --- | --- | --- | --- |
| 2 | 26.1 m/s (26.1) | +7.3% (+2.5) | -21.0% (-21.4) |
| 45 | 25.1 m/s (25.1) | -8.0% (-20.2) | -20.2% (-18.0) |
| 93 | 31.6 m/s (29.1) | -4.6% (-1.4) | -31.4% (-25.4) |
| 108 | 29.4 m/s (33.1) | +3.5% (-29.3) | -32.1% (-41.3) |

The corrected truth now matches the racket head's speed taken straight from the markers at
180 Hz (e.g. 108: 29.6 m/s from markers, 29.4 truth; 54: 31.2 against 23.2 before), and the
truth sampled at 240 fps is within 1% of it on all eight serves checked (before: up to +102%,
from the wrist flips). Held-out mean miss at 240 fps 13.4% to 5.9%. At 30 fps sampling alone
still costs 9-19% and the fit about 10 more. On dev serves 39, 54, 60, 72 at 240 fps, more
temporal smoothing (600 against 150 px) was worse on all four, so it stays at 150; dev serve
72 still misses by 24% and has the worst body fit (40 mm).

## Decision 022 re-runs (commit b6bd1d5)

Lab twins (plain body, `bath_N_upper15_d022`, same recipe as `upper15`), scoreboard rows 8-9.
Ball: the analytic hit off the twin's racket vs off the recorded racket (not radar-checked).

| Serve | Joint error (old -> new) | Racket speed error (old -> new) | Twin ball vs ref ball (old -> new) |
| --- | --- | --- | --- |
| 39 | 5.87 -> 5.62 deg | +3.4 -> +4.9% | 39.2 vs 39.3 -> 40.6 vs 39.4 m/s |
| 2 | 4.95 -> 4.74 deg | -0.7 -> -3.2% | 29.1 vs 30.4 -> 27.8 vs 30.4 m/s |
| 45 | 5.22 -> 5.17 deg | -4.7 -> -6.1% | 29.1 vs 31.2 -> 28.6 vs 31.3 m/s |
| 93 | 5.59 -> 5.48 deg | -1.5 -> +1.8% | 36.2 vs 37.8 -> 36.9 vs 38.0 m/s |
| 108 | 5.08 -> 5.00 deg | +0.8 -> +1.9% | 34.7 vs 35.3 -> 33.8 vs 35.3 m/s |

Joint error lower on all 5, but each column is against its own truth (old twin vs old
reference, new vs corrected), so this is not like for like. Racket speed error larger on 4 of 5
(mean |error| 2.2 -> 3.6%). Ball error also larger (mean |error| 3.4 -> 5.5%). Net: the fix did
not improve the lab twins' numbers. Row 8 MPJPE cells were not re-run.

Correction: this section and commit a0c1885 first said the ball went from 25-75% slow to within
3-9%, crediting a corrected racket face. That was an artefact: the "old" balls came from
replaying the old runs' joint angles on the new body, whose hand frame changed. The old values
above are the ones recorded at d90af6d, on the body they were solved on.

Player, v9 3D fits (decision-022 body) and v8 twin recipe, all 13 finish:

| Measure (mean over 13) | v8 | v9 | v9 better on |
| --- | --- | --- | --- |
| 3D vs video | 6.9 px | 6.2 px | 7 |
| Twin follows 3D | 5.03 deg | 4.87 deg | 6 |
| Wobble, joints | 0.94 deg | 0.91 deg | 5 |
| Twin vs video | 19.5 px | 17.5 px | 10 |
| Drive arm vs video | 20.2 px | 17.4 px | 9 |

Twin vs video 14.5-23.2 px on all 13: serve 6 30.4 -> 20.1, drive arm on 12 and 13 26-30 ->
17-19 px. Speed order vs SwingVision still not reproduced (rho -0.27, first serves -0.44); kept
for the record only, not as proof. The 3D fit's wrist and forearm twist often sit at their
limits (poorly seen at 30 fps from behind).

## Strength that fades with joint speed (decision 023, commit 438984d)

Same lab recipe as `upper15_d022` plus `speed_strength=true` (`bath_N_upper15_speed`), scoreboard
rows 8-9. All 5 finish with no falls. Ball: analytic, not radar-checked.

| Serve | Joint error (constant -> fading) | Racket speed error | Ball vs recorded racket's ball |
| --- | --- | --- | --- |
| 39 | 5.62 -> 5.96 deg | +4.9 -> -1.6% | +3.0 -> -9.9% |
| 2 | 4.74 -> 5.27 deg | -3.2 -> -7.0% | -8.6 -> -11.5% |
| 45 | 5.17 -> 5.22 deg | -6.1 -> -5.4% | -8.6 -> -6.7% |
| 93 | 5.48 -> 5.72 deg | +1.8 -> +2.8% | -2.9 -> +3.9% |
| 108 | 5.00 -> 5.69 deg | +1.9 -> -0.7% | -4.2 -> -6.2% |

Joint error worse on all 5 (mean 5.20 -> 5.58 deg), mostly in the last third. Racket speed error
about the same (mean |error| 3.6 -> 3.5%), and now mostly low instead of evenly spread. Ball error
worse (5.5 -> 7.7%). The small cost of a stricter body. Whether the limit binds near contact was
not measured, and the player's twins are not re-run yet.

## What-if known-answer test, stiff limits, five seeds (2026-11-05, commit 9f3ef57)

Lab serve 39, anatomical body, strength exactly the serve's need with fading, optimiser cannot
act on the grip, speed weight 0.02, contact -1.0 s to +0.1 s. Recording 30.93 m/s. All 15 finish.

| Arm | Racket speed at contact, m/s (mean, SD) | Change vs control | Joint error, deg |
| --- | --- | --- | --- |
| Control | 30.20, 0.96 | | 7.07 to 7.39 |
| Knee dip halved | 30.39, 0.97 | +0.19 (SE 0.61), +0.6% | 8.20 to 8.83 |
| Wrist held between start and contact angles | 31.53, 0.52 | +1.34 (SE 0.49), +4.4% | 7.45 to 7.68 |

**Failed.** Passing needed both levers to lower speed by more than the noise. Limits held on the
one seed of each lever checked: within 0.6 deg on the knees and 2 deg on the wrist. Held-out serves
not run. Girard et al. 2007 report restricted knees lower ball speed (p < 0.001; abstract only,
effect size not read), so the knee result disagrees with measurement. No study of a restricted
wrist was found, and the wrist lever still allows 27 deg of the recorded snap, so that known answer
is weaker.

Mean contribution to racket speed along its direction at contact, m/s:

| Group | Control | Knee | Wrist |
| --- | --- | --- | --- |
| Root | 3.5 | 3.1 | 3.3 |
| Trunk | 1.8 | 0.7 | 0.4 |
| Shoulder | 7.9 | 8.8 | 8.3 |
| Elbow | 4.2 | 4.8 | 8.0 |
| Wrist | 12.6 | 11.0 | 8.1 |
| Grip | 0.3 | 2.1 | 3.4 |

Reading, not yet tested: root and trunk do lose speed under the knee lever, as they should, and
other joints replace it. The grip is the clearest case: it gains 1.8 and 3.1 m/s although the
optimiser cannot act on it (recording 0.3). A contribution is not a counterfactual, so removing it
does not predict the speed with the grip held. Also unresolved: right knee strength 566 N m,
8 N m/kg; pelvis still dips to 0.833 m under the knee lever (control 0.785, recording 0.764). The
twin also reaches its speed differently from the recording: shoulder_z 8.8 vs 12.6 m/s.

## What-if known-answer test, grip held firm, five seeds (2026-12-23, commit 17f3eb2)

Same set-up as the 2026-11-05 test (lab serve 39, anatomical body, own-need fading strength, speed
weight 0.02, contact -1.0 s to +0.1 s), plus the grip held firm on the recording (`firm_keys`:
20x strength, no speed fade, 16 Hz feedback). Recording 30.93 m/s. All 15 runs finish, none fall,
all at a clean commit.

| Arm | Racket speed at contact, m/s (mean, SD) | Change vs control | Joint error, deg |
| --- | --- | --- | --- |
| Control | 30.35, 0.68 | | 7.03 to 7.18 |
| Knee dip halved | 29.52, 0.92 | -0.84 (SE 0.51), -2.8% | 8.13 to 8.88 |
| Wrist held between start and contact angles | 28.56, 0.51 | -1.80 (SE 0.38), -5.9% | 6.93 to 7.45 |

Per seed (0-4): control 30.43 30.78 29.69 29.66 31.21; knee 29.98 30.48 29.63 29.47 28.02;
wrist 28.62 27.92 29.16 28.19 28.90.

Grip now within 0.2 deg of the recording on every run (was the main substitute last time).
Limits held on all 10 lever runs: knees within 0.8 deg, wrist within 2.5 deg.

**Wrist passes; knee not settled.** Both levers now lower speed, the direction the known answers
give (last time both raised it). The wrist drop is 4.7 SE. The knee drop is 1.6 SE: the right
direction, but five seeds cannot tell it from noise. "More than the noise" was never given a
number, and none is chosen here after seeing the result. Not measured: contributions by body
part, held-out serves, other top speeds and curvature (decision 023 asks for those).

## Player twins on all 23 labelled SwingVision serves (2026-12-23)

v9 3D fit, v8 twin recipe, 56.7 kg. Day 1 (3:37 PM recording, navy top, automatic court,
`--at-baseline`) serves 1-8 and day 2 serves 14-15 built at ed6db70; day 2 serves 1-13 reused from
b6bd1d5 (later commits change only off-by-default options). All clean. Scored with
`scripts/twin_metrics.py`.

| Measure | Median | Range |
| --- | --- | --- |
| 3D serve vs video, px | 5.8 | 3.9 to 13.9 |
| Twin follows 3D, deg | 4.8 | 2.9 to 12.6 |
| Twin vs video, px | 16.4 | 9.3 to 64.9 |
| Wobble, joints deg / pelvis mm | 0.89 / 1.5 | 0.58 to 2.07 / 1.0 to 2.5 |
| Finished | 21 of 23 | |

Not finished: day 1 serve 6 fell at 93% of the serve; day 2 serve 15 fell at 30% (its 3D fit is
also the worst, 13.9 px; serve 14 is next at 11.5 px and is the worst finished twin, 39.7 px). The 21
that finished: twin vs video 9.3 to 39.7 px, median 16.4; without serve 14, 9.3 to 23.2. Racket speeds at 30 fps
are not compared (the video holds about one frame in the last 30 ms before contact).

### Knee settled with ten seeds (2026-12-24)

Pass bar set before these runs, by the user: a drop of at least 2 SE. Seeds 5-9 added for the
control and the knee (code unchanged since 17f3eb2; later commits are docs only).

| Arm | Racket speed at contact, m/s (mean, SD, 10 seeds) | Change vs control |
| --- | --- | --- |
| Control | 30.60, 0.70 | |
| Knee dip halved | 29.50, 0.65 | -1.10 (SE 0.30), -3.6%, 3.6 SE |

Per seed (5-9): control 30.33 30.42 32.00 30.46 30.99; knee 29.63 29.67 29.48 28.89 29.70. All
finish, none fall; knees within 0.6 deg of the limit, grip within 0.2 deg.

**Passed on serve 39: both levers lower speed beyond 2 SE** (wrist -5.9% at 4.7 SE over 5
seeds). This matches Girard et al. 2007 on the knee in direction only; size not compared. Not
yet run: held-out serves, other top speeds and curvature (decision 023), the player's serves.
