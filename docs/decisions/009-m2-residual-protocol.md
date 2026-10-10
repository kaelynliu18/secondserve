# 009: M2 residual protocol, and the result against the 10% target

Date: 2026-10-10. Status: closed. **M2 recorded as not met** (user, 2026-10-10): target kept at RMS < 10% BW, 0-2% of pitches pass after decision 010. Moved on to M3; revisit if the body model causes problems downstream.

## Protocol (fixed before the full run)

- Body per pitcher: 15 segments, design pass 1 (three hinges per joint), lengths from
  markers, mass and inertia from de Leva 1996 (`athlete/mjcf.py`).
- Markers and plate forces both low-passed at 20 Hz, Driveline's own kinematics cutoff;
  the same cutoff on both avoids a known artefact in inverse dynamics.
- Residual = root force the motion needs (`mj_inverse`) minus measured ground force,
  forward and vertical only. Plate x signs from the Driveline README (rear + = toward
  home, lead + = toward second base), confirmed by momentum in 11 of 11 sampled pitches.
  Lateral is excluded: its sign was inconsistent across pitches.
- Reported per pitch as RMS / body weight over wind-up (peak knee to 10% foot contact),
  delivery (foot plant to release) and the whole trial: `results/m2/`.

## Result (403 pitches with plate data; 8 have none)

| Window | Median RMS | p10-p90 | Under 10% |
| --- | --- | --- | --- |
| Wind-up | 0.31 BW | 0.19-0.50 | 0% |
| Delivery | 1.39 BW | 0.97-2.04 | 0% |
| Whole | 0.73 BW | 0.55-1.01 | 0% |

Post-hoc, clearly labelled: lower cutoffs (6 to 15 Hz, `results/m2/sensitivity/`)
reduce but do not fix it (6 Hz: wind-up 0.19, delivery 0.85). Window-mean residual
(impulse) on a 101-pitch sample: wind-up 0.08 BW, delivery 0.33 BW.

## What this says

- The body model and inverse dynamics are right on average in the wind-up (mean 0.08 BW)
  and pass the synthetic tests (static, free fall, exact joint-angle recovery).
- The RMS is dominated by 10 to 20 Hz oscillation that twice-differentiated marker data
  puts into the torso and arm accelerations. Rigid segments do not model soft tissue.
- The plates do not see the whole body at the start of each trial (see the diagnosis
  below; an earlier version of this note wrongly put the gap at peak knee height).
- Delivery has a real systematic gap (plates read about 0.27 BW more vertical force than
  the model needs). Candidates: torso mass and CoM placement, no clavicle joint (arm
  joint-centre error 27 mm median), lead-foot impact.

## Options for the user

1. Keep RMS < 10% as the target: M2 fails on Driveline. Record it and move on to M3.
2. Define the M2 gate as window-mean residual in the wind-up (passes at 0.08 BW), report
   RMS alongside. This is a metric change and needs the user's yes.
3. Spend more time on residual reduction (mass and CoM adjustment, clavicle joint)
   before M3.

## Diagnosis (`scripts/m2_diagnose.py`, 101 pitches, `results/m2/diagnosis.json`)

Figure: `media/m2_diagnosis.png`. Residual = needed minus plates, / BW, median over pitches.

| | Wind-up | Delivery |
| --- | --- | --- |
| Total RMS | 0.33 | 1.38 |
| Slow part (< 4 Hz) RMS | 0.14 | 0.30 |
| Fast part (> 4 Hz) RMS | 0.26 | 1.21 |
| Signed mean, vertical | +0.05 | -0.27 |
| Signed mean, forward | -0.06 | +0.07 |
| Total RMS, segment CoMs straight from markers (no model chain) | 0.23 | 0.92 |

1. **Most of the error is fast (> 4 Hz)**: 88% of the delivery mean-square, 64% of the
   wind-up's.
2. **It is systematic, not random.** The median over 101 pitches has the same shape in
   almost every pitch: +1.1 BW at foot plant, -1.1 BW midway to release, +1.4 BW after
   release. Random noise would average out.
3. **Not a time offset.** A global plate-marker lag fitted on half the pitchers is 0 ms;
   the held-out half is unchanged (0.78 BW at 0 and at the fitted lag).
4. **Where the fast part comes from (delivery, RMS of m*a / BW)**: torso 0.48, throwing-side
   upper arm 0.33, thighs 0.32 and 0.26, hand 0.22, head 0.20. Everything else is under 0.17.
5. **The rigid model chain adds about a third.** Computing each segment's CoM directly from
   its markers gives 0.92 BW in delivery instead of 1.38, and 0.23 instead of 0.33 in the
   wind-up. Pelvis orientation noise is carried up the chain to the torso, head and arms.
6. **Inertial parameters cannot explain the delivery bias.** Plausible changes (10% of
   torso mass to the legs, torso CoM +-3 cm, 20% more arm mass) move the delivery vertical
   mean by 0.01 to 0.02 BW, against a bias of 0.27 BW. In velocity terms the bias is
   0.33 m/s of vertical CoM velocity over the 0.13 s delivery. Cause still open; the
   lead-foot impact on soft tissue is the leading candidate.
7. **Plate coverage**: 8% of the vertical impulse goes missing between trial start and peak
   knee height; in the first 100 ms the plates read 40% of the needed force. After peak
   knee the plates agree with the motion within 2% of impulse per phase, and at peak knee
   itself they read 1.04x what is needed.
