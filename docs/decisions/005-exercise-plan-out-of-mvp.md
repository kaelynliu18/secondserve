# 005: Exercise plan is out of the MVP

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Context

The design's demo includes an exercise plan tied to the top fix (sections 2 and 9, a
`coach/` package). The brief's MVP list does not include it, and the brief wins.

## Choice

Out of the MVP. No `coach/` package before M6 passes. The M6 ranking output does record
which constraint binds for each candidate (torque, range of motion, or neither), because the
sweep computes it anyway. That keeps the later plan cheap without building it.

## Why

- The ranking is the product. An exercise plan on an unvalidated ranking adds a claim that
  cannot be tested in the capstone timeline.
- Exercise choice is coaching judgement that the user must make and the design says needs
  review. It is a better post-M6 stretch than a dependency.
- Proposed edit to `docs/design.md` section 2: move the exercise plan from "must show" to a
  stretch goal.
