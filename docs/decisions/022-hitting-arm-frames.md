# 022: Hitting-arm frames and wrist hold in the Bath reference

Date: 2026-10-27. Status: proposed (a fix to the lab truth; affects every Bath-built body).

## Context

Scoring the one-phone chain test found that the "true" racket speed sampled at 240 fps read
+38% and +102% too fast on Bath 54 and 72. The lab head path itself was smooth at 180 Hz; the
joint angles were not. On the anatomical body (decision 019: two-hinge wrist, elbow flexion
plus forearm twist) 31 of 37 usable serves had a one-frame step above 30 degrees in the
hitting forearm twist or wrist, many above 100 degrees, around the racket drop (20-30 frames
before contact) and at contact. 125 degrees in 1/180 s is about 22,000 deg/s; the fastest
forearm and wrist motion in the serve is near 1,000-2,000 deg/s. Joint ranges, which come from
each clip's own motion, had grown to fit the flips (Bath 60 wrist: -215 to 39 degrees; serve
39, the body filmed players borrow: -118 to 27).

Two causes, found in turn:

1. The right hand's lateral axis was the wrist's own functional axis, the forearm's the
   elbow's. In a serve these differ, so the hand frame started 44-108 degrees twisted about
   the forearm relative to the forearm frame: a twist the two-hinge wrist cannot carry. The
   conversion to joint angles then jumped between Euler branches.
2. The hand markers sit a few centimetres from the wrist and the racket hangs on a ball
   grip, so inverse kinematics could trade wrist rotation for grip rotation at almost no
   marker cost; with the default prior (1 rad of joint change = 1 cm of marker error) the
   wrist wandered 200+ degrees. On Bath 60 the elbow also left for a worse minimum for two
   frames because the IK kept its previous-frame solution only when it halved the cost.

## Options

- Pick the Euler branch that drops the least rotation in the joint-angle conversion. Tried
  first: made it worse, because the twist was real in the frames, not a branch choice.
- Re-anchor the hand frame to the forearm's lateral axis (as forearm and upper arm already
  share the elbow axis), keep the functional axis as the wrist hinge direction.
- Hold the wrist with a stronger per-joint prior in IK; keep the previous-frame solution when
  it is 10% better.
- Solve forearm twist and wrist together (hand relative to upper arm, four hinges). The
  right model, larger change; not done.

## Choice

Re-anchor (`bath_body.py`), wrist prior 0.1 m/rad (`build.WRIST_PRIOR`, swept 0.01-0.3 on
Bath 2, 39, 60, 72), previous-solution rule 0.9 (`ik.py`).

## Result (all 37 usable serves, anatomical, 40 Hz)

- Largest one-frame hitting-arm step: 31 serves above 30 degrees before, 2 after (60, 94:
  42-43 degrees, 50-80 ms before contact, where the hand twists about the forearm in a way
  two wrist hinges cannot carry). 35 serves are at most 15 degrees, mostly elbow flexion.
- Ranges anatomical: forearm twist about -50 to 47, wrist -105 to 52 degrees.
- Marker RMS median lower on 35 of 37 serves (e.g. 60: 16.8 to 12.7 mm; 54: 14.1 to 12.0).
- Test: `test_hitting_arm_never_jumps_between_frames` (60 and 94 held to 45 by name).

## Consequences

Every Bath-built body and reference changes: the lab twins (scoreboard rows 8-9, plain body,
three-hinge wrist, smaller effect), the chain test fits, and the body and joint limits the
filmed player's 3D fit and twin borrow (Bath 39 anatomical). Those results stay valid for
their recorded commits and are re-run on this one. Open: solve the twist with the forearm
(60, 94).
