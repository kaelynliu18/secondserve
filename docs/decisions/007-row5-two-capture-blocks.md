# 007: Two capture blocks per session for ranking stability (row 5)

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Context

Row 5 is ranking stability across same-day captures. The design's session script has one
block of ten serves, which gives one ranking per day.

## Choice

Each session records two blocks of ten flat first serves, A and B, about 20 to 30 minutes
apart. Between blocks the phones are taken down and set up again and the calibration is
redone. The full pipeline runs on each block independently, and row 5 reports top-1 agreement
and Kendall's tau between the two rankings.

## Why

- Two independent blocks are the minimum to measure stability on the same day.
- Re-setting the cameras puts calibration and placement noise into the test, which is what a
  real user would hit on a second visit. Without it, the row would overstate stability.
- Known confound: fatigue or warm-up between blocks. Log radar speeds for both blocks so a
  real technique shift can be told apart from pipeline noise.
- Proposed edit to `docs/design.md` section 5 (session script): step 5 becomes two blocks of
  ten serves with a re-setup between them.
