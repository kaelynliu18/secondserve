# 015: A physical helper limit, joint ranges and stance stiffness (M3)

Date: 2026-10-11. Status: accepted (user chose to make the twin carry its own weight).

## What was wrong

The 100M-step serve run (decision 014 design) stalled at 55M steps: with no helper the body
completed 12-15% of the serve; with the helper "level" at 0.05-0.10 it completed all of it.
Measured on that checkpoint, the helper level was not a physical quantity. It multiplied the
pelvis force the control law demanded, and that demand grows large as soon as the body
drifts, so at level 0.05 the helper still pushed 0.69 BW on average (peak 2.3 BW) and did
about 480 J of positive work, more than the racket head's kinetic energy at contact (about
150 J). The feet pushed at most 0.8-0.9 BW. Earlier progress reports ("whole serve at 10%
help") described a body largely held up from outside.

Two more findings, from a ladder of tests with the policy switched off and no helper:

- The body model had no joint range limits (0 of 43 joints). Standing still, the ankles
  turned 260 degrees about the shin within 0.1 s.
- The computed-torque gains scale with each dof's free-floating inertia. A foot is about
  1 kg, so a standing ankle had about 2 N m per rad of stiffness and the feet rolled.

## Changes

1. **Helper level scales the cap, not the force.** Level 1 allows 3 BW (and 1 BW m of
   torque); level 0.1 allows at most 0.3 BW whatever the demand. The applied force is logged
   every update in BW (`helper_bw_mean`, `helper_bw_p95`).
2. **Joint ranges from the clip** (design 6.2: range-of-motion data plus a margin). Each hinge
   may move over the range it uses in the clip plus 20 degrees; ball joints up to their
   largest rotation plus 20 degrees. For the athlete, a range-of-motion capture replaces this.
3. **Ground support** (`ground_support`): the feet carry the pelvis load in the control law,
   at the soles the simulator has in contact, within friction, capped at 3 BW.
4. **Softer pelvis feedback** (`root_bandwidth`, 2 Hz instead of 8 Hz). At 8 Hz a few
   centimetres of drift demanded thousands of newtons.
5. **Stance stiffness** (`stance_kappa`): hips, knees, ankles and trunk get extra stiffness
   kappa x ceiling per rad, with damping 2 sqrt(K I) for the free-swinging limb added to
   MuJoCo joint damping so it is integrated implicitly. The same stiffness with explicit
   damping blew up the 1 kg foot within 0.02 s.

## Evidence (policy off, no helper)

| Test | Before | After |
| --- | --- | --- |
| Pitch, stand still in the first pose for 2 s | fell at 0.1-0.3 s | stands (kappa 1 or 4) |
| Pitch, full clip | falls at 0.16 s | falls at 0.4-0.7 s, 3-4 deg error while up |
| Serve, full clip | falls at 0.34 s | falls at 0.5-0.6 s |
| Pitch, tiny training run (8k steps), no helper | 6% (2M-step run) | 50%, 5.3 deg |

Kappa is not monotonic in the standing test (1 and 4 stand 2 s; 1.5, 2 and 3 fall at
1.3-1.9 s): nothing in the control law watches balance, which is the policy's job.

## Rejected

- **Grounding the reference feet** (moving sole points within 25 mm onto the floor in every
  frame): it did not help and edits the recording.
- **Correcting Bath foot pose with a stance assumption**: whether the heel is flat or lifted is
  the player's own technique (user, 2026-10-11). Bath has one marker per foot; its serve's
  grounded first pose has the centre of mass 11 cm outside the feet, so it cannot be held
  still. That is a data limit, recorded as such. M4 capture must track heel and toe points.
- **Keeping a large helper**: it supplies energy the athlete does not, so a technique change
  could look good because of it (user discussion, 2026-10-11).
