# 018: Grounded tracking target and smoothness cost (M3 follow-up)

Date: 2026-10-16. Status: accepted (user approved the run for the scoreboard, then chose it
over a hip-orientation variant after watching both side by side).

## Context

The M3 serve twin (decision 016) looked wobbly and seemed to float. Measured against the
recording: joint jitter 1.53 deg against 0.49, soles skidding at a median 34 cm/s while
touching the floor (the recording's own soles move about 3 cm/s while standing), and a foot
the recording has planted held more than 1 cm up in 36% of frames. Causes: the Bath serve
has one marker per foot, so the recorded soles hover about 1.5 cm while standing and later
dip up to 4 cm into the floor; and the optimiser's cost scored only joint angles, pelvis
position and falling, so jerky corrections and shuffling feet cost nothing.

## Options tried

Short pilot runs on the serve's stance (0-0.65 s) or swing, 100-150 generations each, scored
on joint error, wobble, planted-foot lift, sole skid, contact flicker, and peak speed and
timing of each link of the chain. All options are in the code, off by default.

| Option | Effect |
| --- | --- |
| Smoothness cost on the corrections (`smooth_weight`) | Best single change: wobble 0.93 to 0.38 deg, slip and flicker down, joint error down |
| Grounded target (`ground_reference`, `--ground-ref`) | Planted soles on the floor; joint error and flicker down further |
| Lower pelvis-position weight (10 to 3) | Joint error down; less pelvis-driven foot shuffling |
| Joint-velocity, foot-position, foot-slip, sole-hover costs | Each worse on joint error, slip or flicker |
| Softer planted ankle (`stance_ankle_scale`) | Foot turned more freely (60 to 149 deg/s); no gain |
| Elliptic friction cone, higher impratio, stiffer contact | No change in skid |
| Controller foot plant (`plant_gain_bw_per_m`) | J^T F through the leg spun the foot; a level push fixed that but more than doubled flicker in the optimiser |
| Pelvis-orientation cost (`pelvis_rot_weight` 1) | Hips at contact 65 against 63 deg (was 25), racket -2.4%; but joint error 6.3 deg, feet up 29% of frames, skid 25 cm/s |

## Choice

Grounded target, smoothness weight 3e-4, pelvis weight 3. Full serve from committed code,
reproduced exactly: whole serve with no fall, joint error 5.1 deg (1.8 / 2.5 / 8.0 by
thirds), wobble 0.65 deg, planted foot up 19% of frames, sole skid 15 cm/s. Arm-chain peaks
on the recording's timing (forearm 1909 against 2145 deg/s; the old twin's was 6197).

## Why

The grounded target fixes the data, not the physics: it lowers the whole recorded body (at
most 3 cm, along the floor normal, low-passed at 3 Hz) only so the planted soles touch the
floor, leaves every joint angle unchanged, and scores are still taken against the original
recording. The smoothness cost asks for nothing the recording does not show; a real player's
motor commands do not chatter. The user judged the result by eye and preferred the smoother
whole motion to the variant with the hips right at contact (memory: smoothness over a single
moment's angle).

## Known gaps

- Hips 40 deg under-rotated at ball contact; racket-head speed 12% low. Recheck when the
  ranking (M5-M6) shows whether this changes which fix comes first.
- Front foot still lifts up to 3 cm at 0.27-0.44 s and 0.89-1.06 s. Expected to go away at
  the source with the player's own capture, which tracks heel and toe points (M4).
- Chosen on one clip; the pitch is re-run with the same optimiser settings as a check that
  they are not tuned to the serve.
