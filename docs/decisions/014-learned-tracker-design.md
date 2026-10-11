# 014: Learned tracking policy design (M3)

Date: 2026-10-10. Status: accepted (judgement delegated by the user); training scale open.

## Choice

DeepMimic-style single-clip tracking (Peng et al. 2018) on the personal body, with
residual force control (Yuan and Kitani 2020) as a curriculum.

- Policy: Gaussian MLP, PPO (`sim/ppo.py`, own ~250-line implementation, CleanRL-style).
- Action: PD-target offsets on the next reference pose for every joint dof (90 Hz).
- Joint torque: PD with gains scaled by each dof's effective inertia (critically damped,
  40 rad/s). The stiffness and reference-velocity part is clipped at the dof's ceiling,
  so torque = activation x ceiling (design 6.4). Damping is integrated implicitly by
  MuJoCo (joint damping, implicitfast).
- Helper: automatic, not a policy action. Soft PD (10 rad/s) on the pelvis toward the
  reference plus gravity compensation, scaled by a factor annealed from 1 to 0 over the
  first half of training. Evaluation is always with the helper at zero.
- Reward: exp-kernels on joint pose, joint velocity, end points (racket head or ball,
  hands, feet, head) and centre of mass. Episodes start at a random reference frame and
  end when the pelvis or an end point is 0.5 m off.
- Simulation: 1/900 s timestep (as accurate as 1/1800 s on the serve: 0.064 vs 0.051 deg
  under full-help computed torque).
- Ceilings: M3 placeholders (1.5x the peak inverse-dynamics torque on the clip, with
  body-weight floors for legs and trunk). Not the what-if strength model.

## What changed during development, and why

1. Gains proportional to torque ceilings were unstable on the hand and racket (natural
   frequency near 460 rad/s at a 1/1800 s step): gains are now inertia-scaled.
2. PD damping toward zero velocity saturated motors on a fast clip: it now damps toward
   the reference velocity.
3. A helper the policy had to learn to use gave almost no support early on (episodes of
   19 control steps at helper scale 1). After 2M steps (10 min, laptop): episodes about
   40 steps, survival from the clip start with no helper 40%, 17 deg joint error.
   Replaced by the automatic helper.
4. Explicit PD damping went unstable once the helper unloaded the feet (the floating
   base makes distal joints far lighter than their mass-matrix diagonal): damping is now
   implicit. The implicit damping torque is not clipped at the ceiling; it only removes
   energy, so it cannot add power the body lacks.
5. MuJoCo silently resets the state after a numerical blow-up; such steps now end the
   episode.

## Laptop result with the final design (Bath serve 39, 2M steps, 6.7 min, 8 workers)

- Episodes during the helper curriculum reached 50 to 58 control steps (previous design
  about 40); about 5,000 control steps per second.
- Evaluation from the clip start with no helper, last 10 checks: survival 26% to 85% of
  the clip, mean joint error 17 to 24 deg. The final checkpoint: 26%, 22 deg.
- So: learning, but far from a twin that tracks the serve (target under 5 deg, no
  helper). The policy stays up longer partly by drifting off the reference.

## Open

The budget needed is not known; single-clip trackers of this kind typically need tens
of millions of samples. Next: a 100M-step run on a many-core cloud VM
(`docs/cloud_training.md`), with evaluation every 10 updates to show whether joint error
falls once survival is reached.

## First long run stopped at 25M steps (user approved), and the fixes

Run archived as `runs/bath_39_full_v1_stdrift` (not in git). Helper annealed on a fixed
clock (1 to 0.5 by 25M). Exploration std, a learned parameter, rose from 0.37 to 0.68;
training episodes peaked at about 75 control steps near 10M and fell to about 47-52 by
25M; the no-helper test got worse (joint error 22 to 35 deg). With actions clipped to
+-1 in the environment and 0.5 rad per unit, extra noise cost the policy nothing and
swamped the learning signal (most likely cause; the std growth itself is measured).

Fixes:
1. Exploration std is fixed and decays on a schedule (0.37 to 0.14), as in DeepMimic,
   instead of being learned.
2. The policy mean is tanh-bounded, so outputs stay inside the action clip.
3. Action scale 0.5 to 0.25 rad per unit.
4. The helper goes down only while fewer than half of training episodes fall, and never
   faster than the linear schedule (performance-gated curriculum).

## Second restructure (user approved): residual policy over computed torque

Medium check of the first fixes (3M steps): exploration std decayed as planned, but even
with the helper fully on about 90% of training episodes ended early (limbs drifting more
than 0.5 m), so the gated curriculum never lowered the helper. Computed torque with the
real torque ceilings and full help tracked the serve to 0.5 deg: the body and ceilings
were adequate; learning every torque through PD-target offsets was the problem.

Changes:
1. Control is a residual policy over computed torque: each physics step, rigid-body
   inverse dynamics at the current state gives the torque for the reference acceleration
   plus PD feedback (8 Hz); the policy adds up to 30% of each ceiling; the sum is clipped
   at the ceiling. The helper is the root part of the same computation.
2. The inverse dynamics leaves contact out. With soft contact in the inverse, desired
   motions that pressed a foot into the floor produced huge contact forces and blew up
   the serve (at 1.34 s) and a toy test. Without it: no blow-ups, and with full help and
   zero policy output the serve is tracked for its whole length (reward 0.986).
3. The helper is capped (3 BW force, 1 BW m torque): uncapped, it reached 200,000 N chasing
   a reference artefact.
4. Bath limb axes are functional (knees 0.8-2.8% of rotation off-axis, right elbow 2.5%):
   the knee axis taken from the pelvis was wrong for the turned-out back leg and produced
   an impossible 60 deg ankle twist. Ankle angles are low-passed at 12 Hz.

Withdrawn: a computed-torque helper of about 1 BW on the serve was first read as missing
ground support in the Bath reference. It is not evidence of that: the inverse model routes
weight through the root whenever its contact forces fall short, which says nothing about
whether a policy could carry the weight on its feet.

Remaining Bath limit: with one marker per foot, the back ankle still sweeps about 140 deg
in 0.1 s at push-off (38 rad/s), an artefact of inferring foot pitch from one marker. The
athlete's capture needs heel and toe points.

## Further fixes found by medium checks (same restructure)

- Random exploration blew up the simulation in 20 of 30 episodes: the policy's raw residual
  torque (fraction of each ceiling) drove light dofs such as the racket's twist to about
  18,000 rad/s^2. The policy now outputs target offsets inside the computed-torque law
  (0.15 rad per unit), which the model turns into torque in proportion to each dof's
  inertia.
- The hand is a light link between the forearm and the racket, so wrist and grip dofs
  were still numerically fragile. A small armature (0.001 kg m^2) and passive damping
  (0.05 N m s/rad) on those dofs, integrated implicitly, cut blow-ups to 3 of 30 random
  episodes and leave zero-action tracking unchanged (whole serve, reward 0.986).
- Exploration noise is scaled to the new action units (std 0.10 decaying to 0.04): at 0.37
  the racket head drifted off in about 10 control steps even with full help; at 0.10 random
  episodes last about 78.
- With a tanh-bounded mean, training started well (0.3M steps: reward 0.88, 22-33% of
  episodes ending early, helper 1.00 to 0.92) and then collapsed (97% ending early, reward
  0.41): the trained policy had every one of its 48 outputs at +-1, while zero action still
  tracked the whole serve at 92% helper. A saturated tanh has no gradient, so PPO could not
  pull outputs back. Now: linear mean with a soft bound penalty (DeepMimic's), KL early
  stopping (0.02), learning rate 1e-4, and the mean |action| logged every update.
