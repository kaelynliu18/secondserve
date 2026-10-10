# 008: Bath marker map inferred from the data

Date: 2026-10-10. Status: accepted.

## Context

The Bath files have 75 unnamed markers. The paper (MAKE 7(4):118) could not be read
(HTTP 403) and the data page does not list the marker set.

## Options

1. Email the authors and wait.
2. Infer segments from the data: cluster markers whose pairwise distances stay constant,
   then name clusters from where they sit and how fast they move.
3. Drop Bath and use only Driveline until M4.

## Choice

Option 2, with option 1 in parallel if the user wants. The map is in `bath.SEGMENTS`,
labelled as inferred everywhere it is used.

## Why

- The structure is unambiguous at segment level: 18 clusters, every body cluster rigid to
  within 15 mm in all 42 trials, the fastest cluster (the racket) peaking at 24 to 38 m/s
  above the head, and a hitting-arm chain from shoulder to racket.
- Segment-level data is enough for M2 (segment lengths, centroids) and M3 (tracking).
- Limits: no anatomical landmarks, so joint centres are approximate; one marker per foot.
  Joint angles from Bath are lower confidence than Driveline's.
