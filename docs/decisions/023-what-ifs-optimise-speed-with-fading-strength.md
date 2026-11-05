# 023: What-ifs optimise racket speed, with strength that fades with joint speed

Date: 2026-11-04. Status: accepted (user approved both on 2026-11-04). Fading strength built;
the what-if objective is not built yet.

## Context

Design section 8 edits one lever in the reference and has the twin follow the edited motion. Its
result then partly reflects what was drawn. The closest published work (Felton, King and Yeadon,
cricket, 2020 and 2023) matches the athlete, then optimises movement timing for ball speed
within measured strength. Design 6.4 also requires a speed term in the strength model before
any what-if, and it was not built: with constant ceilings, an optimiser asked for speed can
spin joints at full torque at rates no athlete reaches.

## Options

- What-if: follow an edited motion; or fix the lever change and maximise speed, staying near
  the player's serve. Chosen: the second.
- Strength: constant ceilings; a Hill curve per joint; or measured torque-angle-velocity
  surfaces (needs a dynamometer). Chosen: the Hill curve, the only one possible without a lab.

## Choice

`sim/strength.py`: tau_max = tau_0 g(x), x the joint speed in the torque's direction over its top
speed; Hill hyperbola shortening (gamma 4), levelling at 1.4 lengthening. tau_0 per dof is set
so the recording's torques stay reachable at the recording's speeds. Off by default
(`speed_strength`), so earlier runs reproduce.

Top speed: max(2 x the recording's peak, 40 rad/s). A population guess, chosen by looking at
strength at rest on Bath 39, Bath 2 and the player's serve 2, not by scoring a twin. Lower values
gave implausible knees (floor 20, margin 1.2: 5-15 N m/kg, before the 1.2 margin). What remains
high: with the margin, right knee 6.8 N m/kg on Bath 39 and left knee 6.0 on the player, above
what I expect of a real knee, partly noise in the recorded leg torques. Not measured.

## Consequences

- Rankings must be re-run with other top speeds and curvature: a lever order that changes with
  them cannot be trusted. Absolute gains are not claimed.
- Strength comes from the recording, so all-out serves in the capture set the level.
- Stance stiffness scales with the ceilings, so tracking changes too; re-run and compare.
