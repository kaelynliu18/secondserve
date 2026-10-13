# 012: Own tracker on our body; SMPL later; private GitHub remote

Date: 2026-10-10. Status: accepted (judgement delegated by the user).

## Tracker

- Options: fine-tune ProtoMotions' pretrained SMPL tracker (design first choice), or
  train a tracker on our own biomechanical body (design fallback).
- Choice: our own body and tracker. Order: an analytic controller baseline
  (inverse-dynamics feedforward plus PD feedback, CPU, no training), then a learned
  single-clip PPO tracker, CPU tiny config first, GPU VM after asking.
- Why: fidelity. The pretrained tracker expects SMPL's body and ball joints; retargeting
  our personal body onto it would lose exactly the segment lengths, masses and joint
  structure the what-if engine relies on. A per-clip tracker on the exact body keeps them.
  A pretrained prior can still be added later for robustness on the athlete's own serves.
- SMPL is still needed from M4 (phone-video body fit, avatar). Registration is gated and
  research-only: the user registers; Claude does not work around the gate.

## Remote

- Private repository `kaelynliu18/secondserve`, created 2026-10-10 at the user's request.
  Private because `results/m2/` holds numbers derived from Driveline data (CC BY-NC-SA).
- Pushes still need a yes each time (KICKOFF.md section 5).
