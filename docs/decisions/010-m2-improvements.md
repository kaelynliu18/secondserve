# 010: M2 improvements and what each one bought

Date: 2026-10-10. Status: done. M2 recorded as not met, revisit if needed (decision 009).

Same protocol as decision 009 throughout (20 Hz, forward + vertical, 403 Driveline
pitches). Median pelvis residual RMS / body weight; p90 in brackets.

| Step | Fit | Wind-up | Delivery | Whole | Marker RMS |
| --- | --- | --- | --- | --- | --- |
| Baseline (decision 009) | direct | 0.311 (0.50) | 1.392 (2.04) | 0.729 (1.00) | 25 mm |
| 1. Whole-body IK | IK | 0.157 (0.66) | 0.559 (1.02) | 0.787 (**25.7**) | 11 mm |
| 1b. Shoulders as ball joints | IK | 0.157 (0.71) | 0.560 (1.01) | 0.396 (1.49) | 11 mm |
| 2. Trunk split (lumbar + thorax) | IK | 0.161 (0.57) | 0.494 (0.93) | 0.381 (1.41) | 10.5 mm |
| 3. de Leva rows fixed | IK | 0.159 (0.58) | 0.507 (0.94) | 0.382 (1.41) | 10.5 mm |
| 4. Robust IK solver (decision 013) | IK | 0.157 (0.28) | 0.483 (0.71) | 0.355 (0.49) | 10.5 mm |
| 3, for comparison | direct | 0.251 (0.42) | 1.243 (1.79) | 0.616 (0.81) | 20 mm |

Pitches under the 10% target after step 3: wind-up 2.2%, delivery 0%, whole 0%. After
step 4: wind-up 3.2%, delivery 0%, whole 0%.

Step 4 came later, from M3: the Gauss-Newton IK diverged on some frames, and replacing it
with Levenberg-Marquardt (decision 013) removed most of the tail. The "wind-up tail"
listed below as still to look at was mostly that divergence.

## What each step did

1. **Whole-body inverse kinematics** (`kinematics/ik.py`): all joint angles fitted to all
   markers at once with fixed segment lengths, instead of chaining per-segment frames.
   Halved the wind-up residual and cut delivery by 60%. It removed the delivery's
   systematic vertical bias (-0.27 to -0.03 BW), which was a chain artefact, not soft
   tissue as decision 009 guessed. Arm joint-centre error fell from 27 to 6 mm.
1b. **Ball shoulders.** The IK exposed gimbal lock: the throwing shoulder's middle Euler
   angle passes 90 degrees in the follow-through (98 to 117 degrees seen), and the angles
   flipped by pi or 2 pi, giving spikes of hundreds of BW in 182 pitches. Quaternion ball
   joints remove the singularity. Medians in the windows did not change; the whole-trial
   tail did.
2. **Trunk split** into lumbar and thorax, as de Leva's middle and upper trunk. Delivery
   0.56 to 0.49; wind-up unchanged.
3. **de Leva check.** All transcribed values match Table 4 (male), read from a scan of
   the paper. Two endpoint mismatches were real errors and are fixed: the trunk parts had
   used whole-trunk radii and a 50% CoM (the middle trunk's sagittal radius is 48.2%, not
   32.8%; the upper trunk's CoM is 30% from the top); the shank used the
   knee-to-lateral-malleolus row instead of knee-to-ankle-centre. Effect on the root
   residual is small, as the sensitivity test predicted; it matters for joint torques.
   Harrington's hip regression matches the published first equation set.
4. **Bath in-air check: not run.** At contact this player's front foot is on the ground
   (median -0.2 cm) and the back foot is 13 cm up. In 12 of 40 swing trials both foot
   markers lift by 3 cm or more for 50 to 170 ms just after contact, but the front toe
   marker rises only 3.5 to 8 cm while the ankle rises 13 to 17 cm, which fits the foot
   rolling onto the toe as well as a hop. One marker per foot cannot tell them apart, so
   there is no phase where zero ground force can be assumed. The Bath body is still needed
   for M3 and will be built there.

## What remains (IK, after step 3; `results/m2/diagnosis_ik.json`, 101 pitches)

| | Wind-up | Delivery |
| --- | --- | --- |
| Total RMS | 0.161 | 0.516 |
| Slow part (< 4 Hz) | 0.093 | 0.128 |
| Fast part (> 4 Hz) | 0.120 | 0.466 |
| Mean, vertical | +0.047 | -0.117 |
| Mean, forward | -0.046 | -0.076 |

- The slow part (bias) is now at or near 10% in both windows.
- The delivery is dominated by fast, repeatable oscillation. Top segments (RMS of fast
  m*a / BW): throwing upper arm 0.32, lead thigh 0.23, throwing hand 0.22, lumbar 0.21,
  thorax 0.20. These are the segments with the largest soft-tissue mass and the fastest
  motion, so wobbling soft tissue on rigid segments remains the leading explanation.
- The wind-up p90 (0.58) is a tail of pitches still to look at.
