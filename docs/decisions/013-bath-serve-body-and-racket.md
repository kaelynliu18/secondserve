# 013: Bath serve body, racket model and filtering for M3

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Filtering for tracking references: 40 Hz, not 20 Hz

Peak racket-head speed near contact over 37 usable Bath serves (median), by low-pass cutoff:
unfiltered 31.3 m/s; 40 Hz 98.8%; 30 Hz 96.6%; 20 Hz 91.1%; 12 Hz 81.1%. A 20 Hz filter
alone would cost more than the 8% ball-speed target. M3 tracking references (serve and
pitch) use 40 Hz. M2's force-balance protocol stays at 20 Hz (decision 009). For the
athlete's 240 fps data the cutoff will be chosen per marker by residual analysis (Winter),
not by habit.

## Body from unnamed clusters

- Joint centres are functional: SCoRE between neighbouring rigid clusters, a sphere fit for
  each ankle (one marker per foot). Known-answer tests: `tests/test_functional.py`.
- Fit quality over 37 serves (median RMS of the two segments' estimates): knees 5 to 7 mm,
  right wrist 6, neck 9, right elbow 9, hips 14, left elbow 19, lumbar 24, shoulders 25 to
  40 mm. Shoulders and lumbar are not fixed-centre joints (scapula, spine), as expected.
- Anatomical axes are set at the ready stance (frame 0) and carried by each cluster.
- Mass and height are population defaults (height from the head markers plus 0.10 m,
  BMI 23): 1.75 m and 70.8 kg for this player.
- Limits: the tossing forearm and hand are one cluster (left wrist held by the IK prior);
  one marker per foot (foot roll held by the prior); one lumbar marker.

## Racket

- The racket hangs from the right hand by a ball "grip" joint, not a weld. Its orientation
  in the hand changes by about 30 degrees over a serve and by 5 to 80 degrees in the last
  50 ms before contact: players let the racket pivot in the fingers. A weld gave up to 6%
  head-speed error.
- Racket markers are weighted 5x in the whole-body IK: they are rigid and define the
  outcome, so the hand's soft-tissue markers absorb the racket-hand mismatch.
- Racket pose and head point come from a rigid fit of its three markers (throat and two
  head sides). At impact some trials' racket markers stop being rigid (inter-marker
  distances jump 20 to 114 mm against about 1 mm elsewhere): tracking glitches. 11 of 37
  serves are flagged `racket_contact_ok` False (tolerance 15 mm over +-2 frames):
  2, 3, 4, 5, 45, 51, 52, 53, 54, 57, 58.
- Result: model racket-head speed at contact matches the rigid-fit reference within 0.4%
  on the 26 clean serves and within 1.0% on the flagged ones.
- Mass properties are population defaults (0.315 kg, balance 0.32 m, swingweight
  320 kg cm^2, polar 14 kg cm^2) until the athlete's racket is known.

## Inverse kinematics solver

The Gauss-Newton IK diverged on several Bath frames near contact (marker errors to 400 mm)
and had no damping on directions the markers cannot see (a wrist twist drifted to 900 rad
in a synthetic test). It is now Levenberg-Marquardt (steps that raise the cost are
rejected), with a damping floor, run from the direct estimate and from the previous frame's
solution (the latter kept only if clearly better). It is about 2x slower.

## Feet and ground contact (simulation)

- Foot roll is unobserved (one marker per foot); the foot's lateral axis is kept horizontal.
- Sole contact spheres (heel and toe, inner and outer) are placed so each just touches the
  floor at its lowest heights over the clip (2nd percentile, frames where the foot is
  within ~45 degrees of flat). Calibrating on frame 0 failed: this player starts with the
  front toes raised 7 cm, which put the soles up to 9 cm into the floor later and made
  inverse dynamics infer contact forces of 15 body weights.
- Remaining limit: with one marker per foot the reference feet float 2 to 5 cm above the
  floor for much of the stance, so the reference gets little ground support. Computed
  torque with full help then needs a helper force of 1.6 BW RMS; without help it falls
  in 0.14 s. A learned policy has to absorb this.
- Capture requirement for the athlete's own data (M4): heel, big-toe and small-toe
  keypoints per foot, so foot pose and ground contact are observed, not inferred.

## Computed-torque baseline (Bath serve 39)

With unlimited torque and full help, the simulated body tracks the reference to 0.05 deg
mean joint error and 0.3 mm at the pelvis, with or without the floor. Racket-head speed
at contact 30.2 m/s against 31.0 m/s in the reference (2.6% low, still to explain).
