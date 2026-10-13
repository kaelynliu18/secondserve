# 016: Track the serve by direct optimisation, not a learned policy (M3)

Date: 2026-10-12. Status: accepted (user approved the switch after the feasibility study).

## Context

The goal is a twin whose technique matches one player's recording (joint angles and the
timing of the kinetic chain) with no outside help, so that technique changes can be ranked.
Ball or racket speed matters less: suggestions are relative.

Two days of work on the learned tracker (decisions 014, 015: computed-torque control plus a
PPO residual policy) improved completion a great deal (pitch 6% to about 70%), but on the
Bath serve the policy bought completion by leaving the recorded technique: the runs that got
through ball contact were 15-23 degrees off in the swing, with the racket at 22-25 against
31 m/s. With the policy switched off, controller fixes alone produced almost all the gains;
the policy added about 6 points on the pitch and none on the serve.

A literature search found that the closest prior work, individual-specific torque-driven
simulations of elite cricket bowlers (Felton, King and Yeadon, Loughborough, 2020 and 2023),
matches and then optimises one athlete's technique by optimising the timing of joint torque
activations directly, with no trial-and-error learning.

## Feasibility study (Bath serve, swing 70-93% of the clip, helper off)

Open-loop corrections to the controller's joint targets, five spline knots per joint, tuned
by separable CMA-ES to minimise joint-angle error against the recording:

| Approach | Joint error | Racket head at contact | Arm chain timing | Compute |
| --- | --- | --- | --- | --- |
| Learned policy (best runs) | 15-23 deg | 22-25 vs 31 m/s | - | hours |
| Controller only | 16.8 deg | - | - | - |
| Direct optimisation | 10.9-11.5 deg | 29.9 vs 31.0 m/s | peaks within 0.01 s | 10-20 min |
| Direct leg torques as well | 11.5 deg | - | - | 20 min |
| Diagnostic: strength 3x the recording's need | 7.3 deg | - | - | 7 min |

Even at three times the strength the recording needs, hips and lower trunk stay at their
limits 83-100% of the swing: following the recording there seems to need forces no joint can
make, most likely during the jump, when an airborne body cannot change its overall spin.
That points at the recording (one marker per foot, a force-plate mismatch of 0.16-0.48 BW on
the pitches, 40-70% noise in the leg accelerations), not at the method.

## Options

1. Keep the learned policy and push it with more training and reward shaping.
2. Direct optimisation of the whole serve in overlapping windows, learned policy kept as a
   fallback. Chosen.
3. Bounded helper force with a ranking-stability check. Still the fallback if the twin cannot
   follow the player's own capture.

## Choice and why

Option 2: it optimises the quantity the product needs (technique accuracy) directly instead
of hoping a reward produces it; it matches the arm chain and racket speed far better; it is
cheap enough for a laptop; and the same machinery is what a what-if needs (re-optimise with
one technique feature changed), as in the cricket work.

Alongside it, a physical-consistency check per recording reports how much outside force and
torque the recorded motion itself demands, frame by frame, so that the twin's error can be
split into "twin" and "recording". The player's own capture should pass that check before it
is trusted.

## Consequences

- New module `secondserve.sim.optim` (separable CMA-ES, windowed shooting) and scripts
  `scripts/optimise_clip.py` and `scripts/consistency_check.py`.
- The learned-policy code stays; decisions 014 and 015 remain the record of how the
  controller underneath was made to carry the body without help.
- Strength limits still need a reviewed model before ranking; the user's priority is a smooth,
  accurate chain over strength.
