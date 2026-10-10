# 003: Simulated outcome for Driveline pitches

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Context

Row 3 compares simulated and measured throw speed. The design only models a racket impact;
there is no pitch release model.

## Options

1. Speed of the hand's centre at the release frame.
2. A ball held at a hand site and released at the release frame; ball speed is that site's
   velocity.
3. Simulate the ball leaving the fingers with contact.

## Choice

Option 2. The ball is a point at a fixed site in the hand, about 0.1 m distal to the wrist
centre (to be set from the hand markers in M1). Release time comes from the data (Driveline's
own release event if present, otherwise peak site speed). Compared with `pitch_speed_mph`
converted to m/s.

## Why

- It is the pitch counterpart of the serve model: the body supplies a velocity at a point and
  the ball takes it, with no contact simulation. That tests the same thing row 4 will, whether
  the simulated chain produces the right end-point speed.
- Option 1 understates ball speed because the ball sits beyond the hand centre and the wrist
  is still rotating. Option 3 adds contact error for no ranking benefit.
- Known limitation: finger flexion at release is not modelled, so a constant bias is
  expected. Report it, and look at correlation across pitchers as well as error.
