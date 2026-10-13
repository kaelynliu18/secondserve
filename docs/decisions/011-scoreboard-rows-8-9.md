# 011: Scoreboard rows 8 and 9 for M3

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Context

M3's acceptance asks for tracking error and outcome error on the scoreboard. The brief's
seven rows have no tracking-error row, and the serve outcome on public data cannot be ball
speed (Bath has no radar).

## Choice

Add two rows; rows 1 to 7 are unchanged.

- Row 8: tracking error of the simulated body against its kinematic reference, mean
  joint-angle error in degrees, one line per public clip (serve, pitch). Design target
  under 5 degrees (section 7.4).
- Row 9: simulated racket-head speed at contact against the kinematic reference, percent
  error. Design target within 5% (section 7.4).

The pitch outcome (throw speed against radar) is row 3, as planned.

## Why

Both are design section 7.4 fidelity targets, and both are prerequisites for the rows
that matter most (4 and 6): a twin that cannot track the motion or reproduce racket speed
cannot predict ball speed.
