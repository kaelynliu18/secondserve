# 004: M2 body model from markers, without SMPL

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Context

The design's body hub is SMPL shape, which is registration-gated and research-only. M2 asks
for a MuJoCo humanoid scaled from marker data with an inverse-dynamics residual per trial.
Public datasets give markers, not meshes.

## Options

1. Register for SMPL now and fit SMPL to markers (MoSh-style) to build the body.
2. A fixed humanoid skeleton whose segment lengths come from markers and whose mass and
   inertia come from anthropometric tables scaled to body mass and height.

## Choice

Option 2 for M2 and M3. Joint layout follows design pass 1 (ball joints at the SMPL joint
locations), so a pretrained SMPL tracker can still be used in M3. It goes behind the
`BodyModel` interface; SMPL shape replaces it from M4, when the mesh and the phone fit need
it. Mass and height come from dataset metadata where it exists, otherwise population defaults
tagged as defaults in `athlete.json`.

## Why

- Markers give segment lengths directly. A mesh adds no accuracy to the residual check.
- It keeps M2 free of a licence gate. The user registers for SMPL in parallel, before M4.
- Matching the SMPL joint layout keeps the M3 tracker path open.
