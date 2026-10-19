# 021: One phone replaces two as the capture (M4)

Date: 2026-10-18. Status: accepted by the user, after the one-phone test below passed the bar
set before it was run. Supersedes decision 017 (two phones) as the product capture; the
two-phone pipeline stays as a validation tool.

## Context

Two phones on tripods, a clap and a reset between blocks was too much setup: the user found it
high friction for themselves, so it would be for customers. The stronger reason (user,
2026-10-19): many players already film with SwingVision from the middle of the back fence (over
500,000 by the user's estimate, the user among them; the last official public figure found is
10,000+ monthly users in 2022, so the number is to confirm). Building on footage players
already record means no new setup, and their past sessions become input. The cost of one view is depth: what moves
toward or away from the camera is not measured, only inferred.

## Pass bar (set before the test)

On Bath lab serves with known 3D, one virtual 1080p phone, 6 px keypoint noise plus 3% wild
detections: MPJPE at most 50 mm, and the measures the ranking leans on within: trunk rotation
range 10 degrees, deepest knee bend 10 degrees, racket-head height at contact 5 cm.

## Test (scripts/m4_synthetic_fit.py --view behind|side|corner)

The two-phone whole-serve fit (decision 020) run with one camera, then with three aids:
planted feet held on the floor (planted = the foot point barely moves in the image over 0.2 s);
a weak pull (20 px per rad) toward the mean joint angles of 10 other Bath serves at the same
time relative to contact; and every frame started from that mean motion, moved to the
player's start position and heading. Settings developed on serve 39, then run unchanged on
held-out serves 2, 45, 93 and 108.

| Held-out serves | MPJPE | Trunk turn | Knee | Contact height |
| --- | --- | --- | --- | --- |
| Two phones (serve 39, reference) | 13 mm | +4.6 deg | +0.5 deg | -1.4 cm |
| One phone, plain fit (serve 39) | 112-134 mm | up to +33 deg | up to -15 deg | within |
| One phone at the side, with aids | 33-41 mm | within 9 deg | within 5 deg | within 2 cm |
| One phone behind (SwingVision spot), with aids | 25-32 mm | 3 of 4 (one +11.6 deg) | within 7 deg | within 2.4 cm |

Without the serve-shaped start, the trunk flipped between its two mirror-image readings
during the fastest rotation (up to 117 degrees off for about 0.1 s); seen from behind, that
rotation is almost all toward or away from the camera.

## Choice and why

One phone. It passes the bar on held-out serves; the side view on every measure, the
SwingVision view on all but one serve's trunk rotation. Setup friction decides whether players
use the app at all, and the ranking depends on relative changes more than absolute accuracy.

## Caveats (best case, to remove next)

- The fit is given the true camera. Next: place the phone from the court lines (a full-court
  view shows the court's known dimensions).
- It is given the true limb lengths; from height alone they are about 5% off (decision 020).
- The pose prior comes from the same lab player's other serves, which flatters the result for
  a different player. A prior from many players is needed, and it must stay weak so that the
  twin follows each player's own style.
- Noise is synthetic; real detections on a fast arm may be worse.
- Licences: if a learned one-camera 3D model is added later, the strong ones depend on SMPL
  (non-commercial).
