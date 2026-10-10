# 009: M2 residual protocol, and the result against the 10% target

Date: 2026-10-10. Status: protocol accepted; **pass/fail definition needs the user**.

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
- The plates do not see the whole body: median 91% of the vertical impulse the motion
  needs, about 63% of body weight at peak knee height. Wind-up residual cannot reach 10%
  on these plates.
- Delivery has a real systematic gap (plates read about 0.27 BW more vertical force than
  the model needs). Candidates: torso mass and CoM placement, no clavicle joint (arm
  joint-centre error 27 mm median), lead-foot impact.

## Options for the user

1. Keep RMS < 10% as the target: M2 fails on Driveline. Record it and move on to M3.
2. Define the M2 gate as window-mean residual in the wind-up (passes at 0.08 BW), report
   RMS alongside. This is a metric change and needs the user's yes.
3. Spend more time on residual reduction (mass and CoM adjustment, clavicle joint)
   before M3.
