# SecondServe — Design Document

Oct 9, 2026 · @Kaelyn

<mark style="background-color:#d9f2d0">Light green marks what has been built and measured (status as of Oct 16, 2026, M0 to M3; serve twin at 5.1 deg joint error, racket-head speed still 12% low). Details and numbers are in `docs/decisions/` and `RESULTS.md`.</mark>

## 1. Summary

SecondServe is buildable as a capstone if the twin is three linked layers and the serve is reproduced by a learned tracking policy inside a physics simulator.

| Question | Decision | Reason |
| --- | --- | --- |
| How many camera angles | 3 phones at 240 fps; 2 is the floor | Shoulder rotation and racket pose need two clear views at every instant |
| Body model | SMPL shape space as the hub from M4, biomechanical (SKEL-style) joints on the hitting arm; <mark style="background-color:#d9f2d0">until then a body built from markers (decision 004)</mark> | One shape vector drives skin, skeleton and physics |
| Simulator | MuJoCo; <mark style="background-color:#d9f2d0">CPU worker processes for single-clip training</mark>, MuJoCo Warp only if GPU scale is needed | Mature contact, open tooling |
| Reproducing the serve | <mark style="background-color:#d9f2d0">Per-clip tracking policy trained on the athlete's own body, correcting a computed-torque controller</mark> (decisions 012, 014) | Closed-loop control survives noise that breaks open-loop torque replay; a pretrained SMPL tracker would discard the personal segment lengths and masses |
| Ball | <mark style="background-color:#d9f2d0">Analytic impact and flight model</mark> | String contact lasts about 5 ms; simulating it adds error, not accuracy |
| Technique fixes | Edit one feature, re-simulate under the athlete's torque limits, rank by gain per unit of change | Every suggestion stays physically reachable and explainable |
| Look | Gaussian-splat avatar on SMPL-X in three.js, with an x-ray skeleton mode | Photoreal identity, plus a view that shows the mechanics |

No published system runs this whole chain for tennis. The closest pieces are [Vid2Player3D](https://research.nvidia.com/labs/toronto-ai/vid2player3d/) (simulated tennis learned from broadcast video), [KinTwin](https://arxiv.org/abs/2505.13436) (torque-driven imitation from markerless capture) and [OpenCap](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13468529/) (phone-based biomechanics). Treat every what-if result as a hypothesis until the re-test in section 12 confirms it.

Assumptions: 12 weeks, one developer, one 24 GB GPU, first athlete is you, non-commercial use.

### Open questions

- [ ] How many phones that record 240 fps can you get for one session?
- [ ] Which GPU will you train on?
- [ ] Is commercial use planned? SMPL, SKEL and GVHMR weights are research-only; MHR is Apache-2.0.
- [ ] Which pro do you want to match, and do you have slow-motion footage of their serve?

## 2. Product definition

SecondServe turns a few phone videos of a serve into a simulated twin that answers one question: which single change should this player make first.

### User flow

1. **Onboard.** Height, mass, handedness, racket model, and a goal: more speed, more spin, or match a chosen player.
2. **Capture.** A guided recording of 8 to 10 serves from fixed angles, plus a short calibration clip.
3. **Reconstruct.** The system recovers body shape, a personal skeleton, and 3D motion for each serve.
4. **Twin.** A physics simulation reproduces the serve using the player's own body and racket.
5. **Explore.** The system simulates candidate technique changes and ranks them by gain toward the goal.
6. **Act.** The top fix plays side by side with the current serve, with two or three exercises that train it.

### What the capstone demo must show

- Your own serve reproduced in simulation, with measured tracking error and predicted versus measured ball speed.
- At least five candidate fixes simulated and ranked for one goal.
- A realistic 3D viewer with a before and after overlay and a scrubber.
- Stretch, after the ranking is validated: an exercise plan tied to the top-ranked fix (decision 005).

### Non-goals

- Real-time feedback on court. Processing is offline, minutes per session.
- Injury diagnosis or medical claims. Joint load is shown as a relative flag only.
- Muscle-level simulation in the first version. Torque-driven joints come first; muscles are a stretch goal.
- Ball flight after the first bounce, returner behaviour, or point play.

## 3. The twin is three linked layers

A realistic-looking avatar and a physically correct simulation are different models of the same person, so the design keeps three layers and ties them with two shared keys.

| Layer | What it holds | Built from | Used for |
| --- | --- | --- | --- |
| Appearance | Gaussian splats or a texture bound to the body surface | Turnaround clip and the serve views | The viewer |
| Skeleton and motion | Joint centres, segment lengths, joint angles over time, racket pose | Multi-view fit of every serve | Kinematic reference, technique features |
| Dynamics | Segment mass and inertia, torque limits, foot contact, racket inertia | Body shape, scale weight, field tests, system identification | Simulation and what-if |

The two shared keys are one body-shape vector and one pose stream. The shape vector sets the skin surface, the bone lengths and the segment inertias. The pose stream animates the avatar, drives the kinematic reference and is what the simulated body must reproduce.

This coupling is the core design rule. If the avatar's elbow and the simulated elbow sit in different places, the overlay looks wrong and the user stops trusting the numbers.

Everything personal lives in one file, `athlete.json`. Each value in it is tagged as measured, fitted from video, or population default.

## 4. State of the art

Every piece SecondServe needs now exists as open research code; the gap is the chain from a personal body to a reproduced serve to a tested counterfactual.

### 4.1 Body models

| Model | What it gives | Limit for a serve | Licence |
| --- | --- | --- | --- |
| [SMPL / SMPL-X](https://github.com/ZhengyiLuo/PHC) | [10 shape parameters, 6,890-vertex skin](https://arxiv.org/pdf/2403.04436), largest ecosystem of estimators, motion data, simulators and avatars | Ball joints everywhere; the skeleton is not anatomically accurate | Research, registration-gated |
| [SKEL and BSM](https://skel.is.tue.mpg.de/) | SMPL skin re-rigged on a biomechanical skeleton: sliding scapula, true forearm twist, fewer and realistic degrees of freedom; BSM ships in OpenSim format | Fewer ready-made estimators | Research |
| [MHR](https://github.com/facebookresearch/MHR) | Skeleton decoupled from surface shape; 45 identity and 204 pose-and-scale parameters; 7 levels of detail; official converter to SMPL and SMPL-X | No ready physics model | Apache-2.0 |
| [MyoFullBody](https://arxiv.org/abs/2603.25544) | 416 muscles and 123 joints in MuJoCo, trainable on one GPU | Heavy; muscle models have little validation on fast upper-body motion | Apache-2.0 |

Takeaway: no single model wins on all three layers. SMPL's shape space is the best hub because estimators, simulators and avatar methods all speak it. SKEL adds the joints the serve depends on.

### 4.2 Video to motion

| Method | Input | Evidence | Fit for a serve |
| --- | --- | --- | --- |
| [SAM 3D Body](https://ai.meta.com/research/publications/sam-3d-body-robust-full-body-human-mesh-recovery/) (Nov 2025) | Single image, promptable with masks or keypoints | State-of-the-art robustness on unusual poses; outputs MHR | Best per-frame initialiser; not temporally smooth on its own |
| [HSMR](https://isshikihugh.github.io/HSMR/) (CVPR 2025) | Single image | Regresses SKEL directly; large gains on extreme poses; respects joint limits | Good second opinion on the shoulder |
| [GVHMR](https://arxiv.org/abs/2409.06662), PromptHMR-Vid | Monocular video | Gravity-aligned world-frame motion | Lite single-camera mode; [weights are non-commercial](https://huggingface.co/ryanrudes/gvhmr) |
| [OpenCap](https://modelhealth.notion.site/Best-Practices-d6c7f13064d44dd48910d19ba03e2aad) | 2 or more phones | Widely validated; asks that two cameras see every segment at all times | The capture pattern to copy |
| [OpenCap Monocular](https://arxiv.org/abs/2603.24733) (Mar 2026) | 1 phone | 4.8° mean joint error, 3.4 cm pelvis error | Validated on walking, squats and sit-to-stand only |
| [SAM4Dcap](https://arxiv.org/abs/2602.13760) (Feb 2026) | 1 camera | SAM 3D Body to OpenSim with no training; single-case results, about 20° error at peak hip flexion in a drop jump | Shows the route and its current ceiling |

Takeaway: single-camera biomechanics now works for slow, mostly planar tasks. Nothing published validates it on a fast overhead motion. Markerless multi-camera capture of serves has matched marker-based mechanical work within [2 to 3%](https://commons.nmu.edu/isbs/vol41/iss1/27), with [high-frequency noise](https://researchportal.bath.ac.uk/en/publications/evaluation-of-a-markerless-motion-capture-system-for-measuring-me/) as the main weakness.

### 4.3 Physics reproduction

| Work | What it proves | What it leaves open |
| --- | --- | --- |
| [Vid2Player3D](https://research.nvidia.com/labs/toronto-ai/vid2player3d/) (SIGGRAPH 2023) | Simulated characters learn serves and groundstrokes from broadcast video; physics-based imitation cleans up noisy video motion | Generic body, animation goal, no personal fidelity; [trained models were not released](https://github.com/nv-tlabs/vid2player3d) |
| [PHC and SMPLSim](https://github.com/ZhengyiLuo/PHC) | One policy tracks 98.9% of AMASS and tolerates noisy video pose; builds a MuJoCo humanoid from SMPL shape | Ball joints, generous torque limits |
| [ProtoMotions3](https://github.com/NVlabs/ProtoMotions) | Apache-2.0 framework with a pretrained SMPL tracker; runs on Isaac, Newton and MuJoCo; full AMASS trains in 12 hours on 4 A100s | Not biomechanical out of the box |
| [KinTwin](https://arxiv.org/abs/2505.13436) (2025) | Imitation learning on torque- and muscle-driven biomechanical models in MuJoCo recovers joint torques and ground forces from markerless capture | Clinical movement, not sport |
| [MuJoCo Warp and Newton 1.0](https://developer.nvidia.com/blog/announcing-newton-an-open-source-physics-engine-for-robotics-simulation/) | GPU MuJoCo with a reported 70x humanoid speed-up | New; expect rough edges |
| [Youn 2025](https://arxiv.org/abs/2512.18320) | A 12-degree-of-freedom rigid-body serve model; joints that barely move, such as the wrist, still need large torques | Upper body only, no personal data |

Takeaway: tracking a video-derived motion with a physics policy is proven, including for tennis. [Refining video pose through a physics tracker](https://arxiv.org/abs/2407.00187) roughly doubled downstream skill quality in one ablation. Personal fidelity and counterfactuals are the new work.

### 4.4 Avatars and rendering

| Work | What it gives |
| --- | --- |
| [ExAvatar](https://arxiv.org/abs/2407.21686) | Whole-body Gaussian avatar on SMPL-X from a short monocular video |
| [LHM and PF-LHM](https://arxiv.org/abs/2503.10625) | Animatable Gaussian avatar from one or a few photos in seconds, no per-person training |
| [STG-Avatar](https://arxiv.org/html/2510.22140v1) | Monocular Gaussian avatar trained in 25 minutes, 60 fps on an RTX 4090 |
| [Spark](https://sparkjs.dev/docs/system-design/) | MIT-licensed Gaussian renderer for three.js with skeletal animation of splats, mixed with ordinary meshes |

### 4.5 What the serve literature says to model

- Shoulder internal rotation is the largest source of racket speed: [41.1% of horizontal racket-head velocity](https://www.sponet.de/sponet/Record/4013224?lng=en) at impact across 66 players, with wrist flexion at 31.7%. An earlier study put internal rotation near [54%](https://ojs.ub.uni-konstanz.de/cpa/article/view/2695/2533).
- The same study found internal rotation is what separates fast servers from slow ones.
- The [8-stage model](https://pmc.ncbi.nlm.nih.gov/articles/PMC3445225) (start, release, loading, cocking, acceleration, contact, deceleration, finish) is the standard vocabulary for where a serve goes wrong.
- Coaches using that model report that [most faults trace to release and loading](https://kovacsacademy.com/?p=6630), which then degrade every later stage.

## 5. Capture protocol

> **Superseded (decision 021, 2026-10-18):** capture is one phone from behind, the SwingVision
> spot, because many players already film there. On held-out lab serves the one-phone 3D fit
> is 25-32 mm with floor contact, a serve prior and a physics term; the player's own serves are
> rebuilt within 9.7-13.1 px on 12 of 13. The reasoning below is kept as the record of the
> original plan; two phones stay a validation tool.

Record with three tripod-mounted phones at 240 fps; two phones is the minimum that supports a physics twin, and one phone is a later lite mode.

### Why three

- **One is not enough yet.** Depth along the camera axis is guessed, not measured. Single-camera biomechanics is validated only on slow tasks (section 4.2).
- **Two is the research baseline.** The 66-player serve study above used [two high-speed cameras at 200 Hz](https://www.sponet.de/sponet/Record/4013224?lng=en). OpenCap's rule is that [two cameras must see every segment at all times](https://modelhealth.notion.site/Best-Practices-d6c7f13064d44dd48910d19ba03e2aad).
- **The serve breaks that rule with two.** The hitting arm passes behind the head and trunk during the racket drop. A third view keeps two clear lines of sight on the arm and racket through the whole swing.

### Camera placement (right-handed server; mirror for left)

| Camera | Position | What it resolves |
| --- | --- | --- |
| A | Behind the baseline on the hitting side, about 45° off the serve direction | Racket drop, shoulder external rotation, hip-shoulder separation |
| B | Side-on to the hitting side, level with the baseline | Knee flexion, trunk tilt, contact height and forward reach |
| C | Inside the court on the non-hitting side, about 45° in front | Toss, chest and racket face at contact, cover for occlusions |

Place each phone 4 to 6 m from the server on a tripod at chest height, in portrait. The frame must hold the feet and the racket tip at full reach with margin for the jump.

### Settings

- **240 fps at 1080p.** A racket head at an illustrative 40 m/s travels 17 cm between frames at 240 fps and 1.3 m at 30 fps.
- **Shutter 1/2000 s or faster.** Blur at 40 m/s is 2 cm at 1/2000 s and 17 cm at 1/240 s. This needs daylight.
- **Exposure and focus locked**, digital stabilisation off, phones untouched after calibration.

### Synchronisation and calibration

- **Sync on the impact sound.** Each phone's audio track marks ball contact far more finely than a video frame. Correct for sound travel, about 2.9 ms per metre of camera distance, then refine a sub-frame offset during the 3D fit.
- **Intrinsics** once per phone with a checkerboard.
- **Extrinsics** from the court lines, whose dimensions are standard, refined by bundle adjustment on body keypoints. Vid2Player3D's pipeline also detects court lines for this.

### Session script

1. Calibration frames with the empty court.
2. Stand in a relaxed A-pose, then turn slowly through 360° for 15 seconds. This feeds body shape and the avatar.
3. Range-of-motion clip: shoulder rotation at 90° abduction, trunk rotation, deep squat.
4. Field tests: three countermovement jumps and three overhead medicine-ball throws.
5. Block A: ten flat first serves to one target. Call out the radar reading and in or out after each.
6. Take the phones down, rest 20 to 30 minutes, set up and calibrate again, then block B: ten more serves the same way. Two independent blocks measure same-day ranking stability (decision 007).

### Cheap aids that pay off

- Contrasting tape at the racket tip, both sides of the head and the throat. Racket orientation is the best constraint on forearm and wrist rotation.
- Fitted clothing in a colour that separates from the court.
- A pocket radar for ground-truth ball speed. Without it, ball speed comes from triangulating the first frames of flight.

## 6. Building the individual body model

The personal model is `athlete.json` plus a generated MuJoCo file, and it is built in two passes: a standard SMPL humanoid first, then a biomechanical hitting arm.

### 6.1 How the body model was chosen

Five tests decide the model, in this order of weight for a serve.

1. **Joint fidelity where the serve lives.** Can it separate shoulder internal rotation, forearm pronation and wrist flexion?
2. **Estimator supply.** Does a strong off-the-shelf model output it from video?
3. **Path to physics.** Can a simulator body with correct lengths and inertias be generated from it?
4. **Path to pixels.** Do current avatar methods bind to it?
5. **Licence.**

| Candidate | Joints | Estimators | Physics | Pixels | Licence |
| --- | --- | --- | --- | --- | --- |
| SMPL / SMPL-X | Weak | Strong | Strong | Strong | Research |
| SKEL | Strong | Fair | Fair | Strong (SMPL skin) | Research |
| MHR | Fair | Strong | Weak | Fair | Open |
| Full muscle model | Strong | Weak | Strong | Weak | Open |

No row is strong everywhere, so the design uses a hub and spokes. SMPL shape is the hub. SAM 3D Body perceives in MHR and its official converter brings results to the hub. SKEL supplies the hitting-arm joints. SMPL-X carries the avatar.

If commercial use matters later, swap the hub to MHR and regenerate. The `BodyModel` interface in section 15 exists to make that swap cheap.

<mark style="background-color:#d9f2d0">**Built so far (decisions 004, 013).** Until SMPL arrives in M4, the body is built from motion-capture markers: segment lengths from functional joint centres (SCoRE, ankle sphere fit), mass and inertia from de Leva 1996 tables scaled to body mass, Harrington hip centres. 16 segments, with the trunk split into lumbar and thorax. It is behind the same `BodyModel` interface, so SMPL replaces it without touching the simulator.</mark>

### 6.2 Where each parameter comes from

| Parameter group | Source | Confidence |
| --- | --- | --- |
| Body shape | One shape vector fitted across the turnaround clip and every serve frame in all views, constrained to measured height | High |
| Joint centres and segment lengths | SKEL fitted inside the personal skin surface | Medium to high |
| Segment mass and inertia | Volume of each segment of the mesh times tissue density, rescaled to scale weight | Medium |
| Joint ranges | Range-of-motion clip plus a small margin; population values elsewhere | Medium |
| Torque limits | Population scaling, raised to cover peaks seen in the athlete's own serves, adjusted by the field tests | Low |
| Racket | Manufacturer mass, balance point and swingweight | High |
| Foot contact | Several spheres per foot, as in KinTwin | Medium |

Torque limits are the weakest input and the one the what-if engine leans on most. Section 8 handles that by reporting each result across a range of strength assumptions.

### 6.3 Joint model

- **Pass 1.** Three-axis ball joints at every SMPL joint. This is what pretrained trackers expect, so it reaches a working simulation fastest.
- **Pass 2.** Replace the hitting arm with a two-axis clavicle, three-axis shoulder, one-axis elbow, one-axis forearm twist and two-axis wrist.

Pass 2 matters because of an observability problem. Near full elbow extension at contact, shoulder rotation and forearm pronation produce nearly the same wrist position. Body keypoints alone cannot separate them. The tracked racket orientation, combined with anatomical joint axes, can.

<mark style="background-color:#d9f2d0">**As built (decisions 010, 013, 014).** Neither pass exactly. Most joints are three hinges with a per-joint Euler order; knees, elbows and the hitting wrist use functional axes fitted from the motion. Shoulders are ball joints, because three hinges hit gimbal lock at the serve's extreme external rotation. The racket hangs from the hand on a ball "grip" joint, because players let it pivot in the fingers by up to 80° before contact. A weld gave up to 6% head-speed error. Whole-body inverse kinematics fits all joint angles to all markers at once.</mark>

### 6.4 Actuators

Each joint is driven by a torque generator whose ceiling depends on joint angle and joint speed:

```latex
\tau_{\max}(\theta, \omega) = \tau_0 \, f(\theta) \, g(\omega), \qquad \tau = a \, \tau_{\max}, \quad a \in [-1, 1]
```

The speed term is not optional. Muscles lose force as they shorten faster, and a model without that loss will find extra racket speed by spinning joints at rates no athlete can reach.

**Status: not built yet. Required before the what-if engine (section 8).** The M3 tracker uses placeholder constant ceilings: 1.5 times the peak inverse-dynamics torque on the clip, with body-weight floors for legs and trunk. That is enough to show the serve can be tracked. It cannot rank technique changes, because nothing stops a lever edit from spinning a joint faster than the athlete can.

### 6.5 System identification

About a dozen uncertain parameters are tuned together: segment mass split, torque ceilings for six joint groups, racket inertia and the string-bed restitution. The objective is low tracking error and low residual force across eight serves, with two held out.

## 7. Reproducing the serve in simulation

The serve is reproduced when a control policy drives the personal body through the recorded motion with no outside help and the modelled ball leaves at the measured speed.

### 7.1 Five steps

1. **Kinematic reference.** Run 2D keypoints on every frame at 240 fps and SAM 3D Body on every fourth frame in each view. Fit the body model to all views at once with one shared shape, smooth joint angles with a spline, and solve racket pose from its mask and tape marks. <mark style="background-color:#d9f2d0">On public marker data: whole-body IK with a Levenberg-Marquardt solver, references low-passed at 40 Hz; 20 Hz cost 9% of peak racket speed (decision 013). For the athlete's data, choose the cutoff per marker by residual analysis.</mark>
2. **Inverse-dynamics check.** Feed the reference through MuJoCo's inverse dynamics. Large phantom forces on the pelvis mean the kinematics or the mass model are wrong. Fix those before training anything. <mark style="background-color:#d9f2d0">Done on 403 Driveline pitches with force plates. **Recorded as not met:** the best median residual is 0.16 body weights (BW) in the wind-up and 0.48 BW in the delivery, against the 0.10 BW target (decisions 009, 010). Moved on with your agreement; revisit if the body model causes problems downstream.</mark>
3. **Tracking policy.** Train a tracking policy on this athlete's own body and serves, with a reward on joint angles, joint speeds, racket-head path and centre of mass. Allow a small helper force on the pelvis early, then anneal it to zero. KinTwin uses a similar helper force. <mark style="background-color:#d9f2d0">As built (decisions 012, 014): PPO, one policy per clip, no pretrained tracker. A pretrained SMPL tracker would need our body retargeted onto SMPL's, losing the segment lengths and masses the what-if engine relies on. Each physics step, a computed-torque controller turns the reference motion into joint torques. The policy adds target-angle corrections, and every torque is clipped at that joint's ceiling. The pelvis helper is automatic and capped. It is lowered only while most training episodes succeed, and evaluation is always at zero helper. First 100M-step run on Bath serve 39: at 30M steps and 40% helper, the policy tracks the whole serve at 2.8° mean joint error; with no helper it does not yet stay up.</mark> <mark style="background-color:#d9f2d0">**Changed (decision 016, Oct 12):** the learned policy bought survival by leaving the recorded technique, so the serve is now tracked by direct optimisation: CMA-ES tunes smooth corrections to the controller's joint targets in overlapping windows, as in individual torque-driven cricket-bowling simulations. Same body, controller and torque ceilings; no helper. Bath serve 39: 98% of the clip, through ball contact. The learned-policy code is kept as a fallback.</mark>
4. **Ball model.** At the frame of contact, read racket velocity and face angle at the impact point and compute the outgoing ball analytically. Integrate flight with drag and spin lift to the bounce. <mark style="background-color:#d9f2d0">Built and tested: apparent restitution, tangential grip impulse with a friction cap, drag coefficient 0.507, lift coefficient 0.6 × spin ratio. Joined to the simulated racket (`sim.hit`): velocity and face normal at the impact point from physics-step states around contact. Sampling the motion at the 90 Hz control rate read racket speed 5-8% low, because the speed peaks between samples.</mark>
5. **Calibrate and hold out.** Tune the uncertain parameters from section 6.5 on eight serves. Report every metric below on the two that were held out.

### 7.2 Why a policy, not replayed torques

Replaying inverse-dynamics torques open-loop diverges within a fraction of a second. Small errors in mass or contact compound and the body falls. A closed-loop policy corrects as it goes. It is also what the what-if engine needs, because an edited technique changes balance and timing everywhere else.

### 7.3 Ball impact and flight

Rackets are characterised by an apparent coefficient of restitution, measured by firing a ball at a free racket. [Changing the frame of reference](https://sponet.de/sponet/Record/4005421) gives the swung case, and grip firmness barely matters because the ball leaves in about 5 ms. For speeds along the string-bed normal:

```latex
v_{\text{out}} = e_A(x)\, v_{\text{in}} + \bigl(1 + e_A(x)\bigr)\, V_{\text{racket}}(x)
```

Here x is the impact location on the strings. On a serve the incoming ball speed is near zero, so ball speed is roughly 1.4 times racket speed at the impact point for a restitution near 0.4. Treat 0.4 as a starting value and fit it per racket. Spin comes from the tangential part of the same velocity. Flight follows:

```latex
m\,\dot{\mathbf v} = m\,\mathbf g - \tfrac{1}{2}\rho C_D A\,|\mathbf v|\,\mathbf v + \tfrac{1}{2}\rho C_L A\,|\mathbf v|\,(\hat{\boldsymbol\omega} \times \mathbf v)
```

### 7.4 Fidelity targets

| Metric | Target | Checked against |
| --- | --- | --- |
| Joint-angle tracking error, whole body | Under 5° mean | Kinematic reference |
| Racket-head speed at contact | Within 5% | Kinematic reference |
| Contact timing | Within one frame, 4 ms | Impact sound |
| Helper force on the pelvis | Zero in the final policy | By construction |
| Ball speed, held-out serves | Within 8% | Radar |
| Landing point | Within 1 m | Video |

These are engineering targets set for this project, not published benchmarks. The 5° figure is in line with what OpenCap Monocular reports for much slower tasks, so expect the hitting arm to be the hardest part.

### 7.5 Compute

A single-athlete fine-tune is a small job next to the 12 hours on four A100s that ProtoMotions quotes for all of AMASS. Plan for hours on one GPU and measure it in week 6. <mark style="background-color:#d9f2d0">Measured: single-clip training runs about 5,700 steps per second on the Mac CPU with 8 workers, so 100M steps take about 5 hours. No GPU needed so far.</mark>

## 8. What-if engine

A technique fix is simulated by editing one named feature of the reference serve, letting the policy re-learn the edited serve under the athlete's own torque limits, and measuring the goal.

### 8.1 Technique levers

Each lever is a number extracted from the serve and an edit that changes it smoothly while keeping the feet planted where they were.

| Stage | Lever | Edit |
| --- | --- | --- |
| Release | Toss position at contact, relative to the front foot | Shift the ball's apex forward, sideways or up |
| Loading | Knee flexion depth | Deepen or shallow the bend at the lowest point |
| Loading | Hip-shoulder separation | Rotate the shoulders further from the hips |
| Loading | Trunk tilt, shoulder over shoulder | Add lateral tilt at the trophy position |
| Cocking | Peak shoulder external rotation | Increase racket drop depth |
| Acceleration | Leg-drive timing | Shift push-off earlier or later against arm motion |
| Acceleration | Sequence lags: pelvis, trunk, upper arm, forearm, wrist | Shift the time of each segment's peak speed |
| Contact | Contact height as a share of full reach | Raise or lower |
| Contact | Contact point ahead of the baseline | Move forward or back |
| Contact | Racket-face angle | Open or close |

### 8.2 Three modes

1. **Lever sweep.** Step each lever a small amount both ways, re-simulate, and estimate the goal's sensitivity to that lever. Then search along the best few.
2. **Free search.** Add the goal to the reward and let the policy change anything, with a penalty on distance from the current serve. Project the result onto the levers to see which ones physics wanted to move. This catches fixes the lever list missed.
3. **Match a player.** Process the chosen player's serve through the same pipeline and express it as joint angles on the athlete's own skeleton, aligned by stage. Each lever's gap to the player is a candidate fix. Simulating it shows whether the athlete's body can get there.

### 8.3 Goals

| Goal | Measure | Constraint |
| --- | --- | --- |
| More speed | Ball speed off the strings | Ball lands in the service box at least as often as baseline |
| More spin | Ball spin rate | Same landing constraint |
| Match a player | Stage-aligned joint-angle distance | Torque within the athlete's limits |

### 8.4 Ranking and what "first" means

Each candidate runs 64 rollouts with small noise in toss and timing, so results are distributions. The score is expected gain per unit of change:

```latex
\text{score}_k = \frac{\mathbb{E}[\Delta \text{goal}_k]}{\text{effort}_k}, \qquad \text{effort}_k = \frac{|\Delta \text{lever}_k|}{\sigma_k}
```

The denominator is the size of the change in units of the athlete's own serve-to-serve variation. A change smaller than that variation is one they already produce by accident.

A candidate is dropped if the in-rate falls, if peak joint load rises more than 10% above baseline at the shoulder, elbow or lower back, or if the gain disappears when torque limits are lowered by 15%.

The first fix is the top score. Before recommending it, simulate it together with the second and third. If it blocks them, promote the next candidate.

### 8.5 Limits to state in the product

- The simulator answers what the body can mechanically do. It does not know how hard a change is to learn.
- Torque limits are estimated, so every gain is shown as a range.
- Joint load is a relative flag against the athlete's own baseline, not a medical measure.

## 9. From fix to exercises

The simulation says why a fix is currently out of reach, and that reason, not the fix itself, selects the exercise.

### 9.1 Three limiter types

| Limiter | How the simulation detects it | What gets prescribed |
| --- | --- | --- |
| Coordination | The fix is reachable with today's torque limits and range of motion | Technique drills |
| Power | The fix needs torque or joint power above the athlete's ceiling at some joint | Strength and plyometric work for that joint group |
| Mobility | The fix needs a joint angle beyond the range-of-motion clip | Mobility work, with a note to see a professional if painful |

### 9.2 Starter mapping

| Lever | Limiter | Example prescription |
| --- | --- | --- |
| Toss position | Coordination | Toss-to-target reps without hitting; toss and catch at full reach |
| Knee flexion and leg drive | Power | Countermovement and squat jumps, split squats |
| Hip-shoulder separation | Coordination or mobility | Rotational medicine-ball throws; thoracic rotation work |
| Shoulder external rotation | Mobility | Supervised shoulder and thoracic mobility |
| Internal-rotation speed | Power | Overhead medicine-ball throws, band internal rotation at 90° abduction |
| Sequence lags | Coordination | Serve from the trophy position; kneeling serves to isolate trunk and arm timing |

This table is a seed. A coach or physiotherapist should review it before anyone else uses the product.

### 9.3 Evidence behind the families

- A 2025 meta-analysis of 16 trials found [resistance training raised serve speed with a small effect (0.53) and multimodal training with a moderate one (0.79)](https://www.frontiersin.org/articles/10.3389/fphys.2024.1469965/full). Core training alone showed no significant effect.
- Plyometric training showed a [0.75 effect on maximal serve velocity](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2022.1024418/pdf), and a later [network meta-analysis](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13563649/) ranked it first among training types.
- Serve speed correlates with [power tests aimed at leg drive, vertical shoulder drive and trunk flexion](https://www.1080motion.com/science/articles/upper-and-lower-body-power-tests-predict-serve-performance-in-national-and-international-level-male-tennis-players). That is why the session script includes jumps and throws.

### 9.4 How the text is written

Claude writes the explanation for the athlete, but only from three inputs: the ranked fix, the limiter type with its numbers, and rows of the reviewed exercise table. It does not invent exercises or make injury claims.

## 10. Visual layer

Realism comes from three things in this order: physically correct motion, the athlete's real appearance, and lighting. The simulator supplies the first for free, so the visual work is the other two.

### 10.1 Render tiers

| Tier | Look | Build cost | Main risk |
| --- | --- | --- | --- |
| A. Textured body mesh | Recognisable build, game-like skin | Days | Looks synthetic |
| B. Gaussian avatar on SMPL-X | The athlete's real face, clothes and proportions, real time in a browser | 1 to 2 weeks | Artefacts in poses the avatar never saw |
| C. Offline cinematic render | Film-quality hero shots | Per shot | Not interactive |

Build A in week 4 as the safety net, ship B as the default, and use C only for the demo video.

The capture protocol removes most of tier B's risk. Gaussian avatars fail on unseen poses, but here the training footage is the serve itself from three angles. Simulated fixes are small departures from poses the avatar has already seen.

Two routes to tier B exist. A per-person fit in the style of ExAvatar or STG-Avatar uses all the footage and should look best. A feed-forward model such as LHM gives an avatar from a few photos in seconds and makes a good first version. Spark then renders the splats inside three.js and deforms them with the same skeleton that drives the mesh.

### 10.2 Viewer features

- **Before and after.** Current serve as the solid avatar, the fix as a ghost in one accent colour, phase-locked on the same scrubber.
- **X-ray mode.** Skin fades to show the skeleton, with each joint tinted by torque or power at that instant. This is the view that sells the physics.
- **Racket trail.** A ribbon through the racket tip, coloured by speed.
- **Kinetic-chain strip.** A timeline of when pelvis, trunk, upper arm, forearm and racket each hit peak speed, for both serves.
- **Ball flight.** The arc to the bounce with speed and net clearance.
- **Source video.** The original clip alongside, synced to the same scrubber, so the user can check the twin against reality.

### 10.3 Art direction

- A real court scale and markings, simple materials, one low sun and a soft fill. Contact shadows under the feet matter more than texture detail.
- Default playback at one-eighth speed with motion blur on the racket and ball only.
- One accent colour, reserved for the fix. Everything else stays neutral.
- Camera presets that match the three capture angles, plus a free orbit.

### 10.4 What to avoid

- Cloth and hair simulation. Bake them into the avatar.
- Rendering large edits on the Gaussian avatar. If a fix moves a joint far outside captured poses, fall back to the mesh for that clip.

## 11. System architecture and stack

The system is an offline pipeline of six stages that pass files, with a browser viewer at the end; nothing runs in real time.

&#91;embedded content: pipeline · 6 stages, 3 twin layers\]

Read it top down. The middle row holds the three layers from section 3. Only skeleton and dynamics feed the simulation; appearance is skinned to the same pose stream at the end.

### 11.1 Stack

| Stage | First choice | Fallback |
| --- | --- | --- |
| Masks for body, racket, ball | SAM 3 video propagation from one prompt | Click the first frame by hand |
| 2D keypoints | A whole-body keypoint model on every frame | Lower frame rate plus interpolation |
| Per-frame body estimate | SAM 3D Body, converted from MHR to SMPL | HSMR or GVHMR |
| Multi-view fit | Own PyTorch optimiser: shared shape, per-frame pose, sub-frame sync offsets | Triangulate keypoints, then inverse kinematics |
| Skeleton | SKEL fit inside the personal surface | SMPL joints |
| Simulator | MuJoCo on CPU for development, MuJoCo Warp for training | Isaac Lab |
| Policy training | ProtoMotions3, fine-tuning its SMPL tracker | Single-clip tracker trained from scratch |
| Ball | Own Python module | None needed |
| What-if | Own orchestration over batched rollouts | Lever sweep only |
| Avatar | LHM first, per-person Gaussian fit later | Textured mesh |
| Viewer | three.js with Spark in a React shell | three.js mesh only |
| Services | Python job runner, object storage, a thin web API | Local scripts |

### 11.2 Data contracts

Each stage reads and writes plain files, so any stage can be rerun or swapped alone.

```
session/
  capture/        cam_A.mp4  cam_B.mp4  cam_C.mp4  calib.json  meta.json
  perception/     keypoints2d.npz  masks/  body_init.npz
  kinematics/     shape.npz  pose_240hz.npz  racket_pose.npz  events.json
  athlete.json    measured, fitted and default parameters with provenance
  model/          body.xml  racket.xml
  sim/            policy.onnx  baseline_rollouts.npz  metrics.json
  whatif/         levers.json  candidates/*.npz  ranking.json
  viewer/         avatar.spz  body.glb  clips/*.json  plan.md
```

`events.json` holds the eight stage boundaries and the contact time for each serve. Everything downstream aligns on it.

## 12. Validation plan

The twin is trusted in six levels, each of which must pass before the next means anything.

| Level | Test | Pass |
| --- | --- | --- |
| 1. Calibration | Reproject court-line corners into every camera | Under 3 px |
| 2. Kinematics | Fit on two cameras, reproject into the third; check that bone lengths stay constant over time | Under 3 cm at the wrist; bone-length spread under 1 cm |
| 3. Dynamics | Inverse-dynamics phantom force on the pelvis; simulated jump height against flight time in the video | Under 10% of body weight; jump height within 3 cm |
| 4. Outcome | Predicted ball speed on held-out serves | Within 8% of radar |
| 5. Known-direction counterfactuals | Record serves with a deliberate change, then edit the baseline the same way in simulation | Simulation gets the direction right and the size within a factor of two |
| 6. Prospective | Train the top-ranked fix for two to three weeks, then re-capture | Measured change has the predicted sign |

Level 5 is the cheap, decisive one. Hit ten serves with feet planted and no knee bend, and ten with a toss a hand's width further forward. The radar gives the true change in speed. If the twin, given only the baseline and the edit, predicts that change, the what-if engine has earned some trust before any training block.

Level 6 is the capstone's headline result, whichever way it comes out. A wrong prediction with an honest error analysis is still a finding.

## 13. Roadmap and gates

Twelve weeks in six phases, with one gate that matters most: by the end of week 8 the simulated serve must match the real one.

&#91;embedded content: roadmap · 6 phases, 5 gates, 1 parallel track\]

Read it left to right. A phase does not start until the gate before it passes. The avatar and viewer run alongside from week 4, so the demo has a face even if the physics slips.

If the week-8 gate fails, spend week 9 on it and cut free search and player matching from section 8. Do not start what-if work on a twin that misses ball speed.

### Stretch goals, in order

1. Level 6 re-capture after a training block, if the calendar allows.
2. Single-phone lite mode, with accuracy reported against the three-phone result.
3. Muscle-driven hitting arm using the MyoSuite arm model.
4. A Gaussian-splat scan of the athlete's own court as the viewer backdrop.

## 14. Risks and fallbacks

The two risks that can sink the project are noisy arm kinematics and a what-if engine nobody can validate; both have a fallback that still makes a complete demo.

| Risk | Chance | Impact | Mitigation | Fallback |
| --- | --- | --- | --- | --- |
| Hitting-arm rotation is too noisy at 240 fps | High | High | Third camera, racket tape, anatomical arm joints, physics tracker as a filter | Report arm results at lower confidence; focus fixes on legs, trunk and toss |
| Policy tracks the body but misses contact | Medium | High | Reward on racket-head path and contact time; calibrate restitution | Drive ball speed from kinematic racket speed, use simulation for feasibility only |
| Torque limits are wrong, so gains are fantasy | High | High | Field tests, velocity-dependent limits, report gains across a strength range | Rank fixes by direction and feasibility, drop absolute numbers |
| Counterfactuals fail level 5 | Medium | High | Start level 5 in week 9, not week 12 | Ship as a twin-plus-comparison tool: reproduce, compare to a player, show gaps |
| Gaussian avatar shows artefacts | Medium | Low | Train on serve footage; keep edits small | Textured mesh |
| GPU simulator tooling is immature | Medium | Medium | Develop on CPU MuJoCo first | Isaac Lab, or smaller batch on CPU |
| Research-only licences block later use | Low now | Medium later | Keep the body model behind one interface | Move the hub to MHR |
| Scope: three hard subsystems, one person | High | High | The gate at week 8 | Cut free search and player matching; keep lever sweep |

The minimum demo that still tells the story is: three-camera capture, personal body, serve reproduced in physics with ball speed checked against radar, lever sweep with three ranked fixes, mesh viewer with before and after.

## 15. Building it with Claude Code

Claude Code will write most of the glue and tooling well; the parts to supervise closely are coordinate conventions, units and anything that decides whether a metric passed.

### 15.1 Repository layout

```
secondserve/
  CLAUDE.md                 conventions, commands, definitions of done
  docs/design.md            this document, exported
  packages/
    capture/                sync, calibration, session validation
    perception/             masks, keypoints, body init (wraps third-party models)
    kinematics/             multi-view fit, racket pose, events, levers
    bodymodel/              BodyModel interface; smpl.py, skel_arm.py, mhr.py
    athlete/                athlete.json schema, MuJoCo XML generator
    sim/                    env, rewards, tracking fine-tune, rollouts
    ball/                   impact and flight
    whatif/                 lever edits, sweeps, ranking
    coach/                  exercise table, plan writer
    viewer/                 three.js app
  third_party/              pinned submodules, never edited
  data/sessions/            one folder per capture (not in git)
  tests/                    unit tests plus golden-session regression
```

### 15.2 What goes in CLAUDE.md

- **Conventions.** One world frame: z up, metres, seconds, radians, origin at the centre mark of the baseline. Every array documents its frame and units in the docstring.
- **Definitions of done.** The fidelity targets from section 7.4 and the validation levels from section 12, as runnable commands.
- **Boundaries.** Never edit `third_party/`. Never change a metric threshold to make a test pass. Never fabricate data; if a file is missing, stop and say so.
- **Commands.** How to run each stage on the golden session, and how to run the tests.

### 15.3 Working agreements

- **One stage per session.** Each package has an input file, an output file and a metric. Ask for one at a time.
- **Synthetic ground truth first.** Before any real video, render a known SMPL motion into three virtual cameras and require the kinematics package to recover it. Do the same for the ball module with a hand-computed case.
- **A golden session.** Freeze one real capture. Every change reruns it and compares metrics to the last accepted run.
- **Visual checks are part of the test.** Each stage writes a short overlay video. Look at it; numbers miss mirrored limbs and swapped axes.
- **Wrap, do not fork.** Third-party research code changes often. Keep each model behind a thin adapter with pinned versions.

### 15.4 First five tasks

1. Scaffold the repository, the `athlete.json` schema and the session folder validator.
2. Build the synthetic three-camera renderer and the calibration and sync modules, with tests that recover known cameras and a known time offset.
3. Build the multi-view fit on synthetic data until joint error is under one degree, then run it on the first real session.
4. Generate the personal MuJoCo body from shape and scale weight, and run the inverse-dynamics check.
5. Stand up ProtoMotions with its pretrained SMPL tracker on a stock motion, then on the first real serve.

A starting prompt for task 3:

```
Read docs/design.md sections 5 to 7 and CLAUDE.md.
Implement packages/kinematics/fit.py: given calib.json, keypoints2d.npz and
body_init.npz for three cameras, optimise one shared shape, per-frame pose and
a sub-frame time offset per camera. Loss: confidence-weighted reprojection,
pose-prior and acceleration smoothness.
First make tests/test_fit_synthetic.py pass (joint error under 1 degree on the
synthetic session). Do not touch real data until it does.
Write an overlay video per camera to the session folder and report the metrics.
```

## 16. Sources

All pages were read on 9 October 2026. Numbers in this document that carry no link are this project's own engineering targets or arithmetic.

### Body models and video to motion

- [SKEL: From Skin to Skeleton](https://skel.is.tue.mpg.de/)
- [MHR: Momentum Human Rig, repository](https://github.com/facebookresearch/MHR)
- [SAM 3D Body, Meta research page](https://ai.meta.com/research/publications/sam-3d-body-robust-full-body-human-mesh-recovery/)
- [HSMR: Reconstructing Humans with a Biomechanically Accurate Skeleton](https://isshikihugh.github.io/HSMR/)
- [GVHMR paper](https://arxiv.org/abs/2409.06662) and [weights licence note](https://huggingface.co/ryanrudes/gvhmr)
- [OpenCap Monocular](https://arxiv.org/abs/2603.24733)
- [OpenCap best practices](https://modelhealth.notion.site/Best-Practices-d6c7f13064d44dd48910d19ba03e2aad) and [OpenCap scoping review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13468529/)
- [SAM4Dcap](https://arxiv.org/abs/2602.13760)
- [MuscleMimic and MyoFullBody](https://arxiv.org/abs/2603.25544)

### Physics simulation and imitation

- [Vid2Player3D project page](https://research.nvidia.com/labs/toronto-ai/vid2player3d/) and [code](https://github.com/nv-tlabs/vid2player3d)
- [PHC and SMPLSim](https://github.com/ZhengyiLuo/PHC)
- [ProtoMotions3](https://github.com/NVlabs/ProtoMotions)
- [KinTwin](https://arxiv.org/abs/2505.13436)
- [SMPLOlympics](https://arxiv.org/abs/2407.00187)
- [Newton and MuJoCo Warp announcement](https://developer.nvidia.com/blog/announcing-newton-an-open-source-physics-engine-for-robotics-simulation/)
- [Youn 2025, rigid-body reconstruction of serve mechanics](https://arxiv.org/abs/2512.18320)

### Tennis biomechanics, equipment and training

- [Tanabe and Ito 2007, upper-limb contributions to racket-head velocity](https://www.sponet.de/sponet/Record/4013224?lng=en)
- [Elliott, internal rotation of the upper arm](https://ojs.ub.uni-konstanz.de/cpa/article/view/2695/2533)
- [Kovacs and Ellenbecker, 8-stage serve model](https://pmc.ncbi.nlm.nih.gov/articles/PMC3445225) and [Kovacs Academy on stages 2 and 3](https://kovacsacademy.com/?p=6630)
- [Cross, bounce of a ball off a racket](https://sponet.de/sponet/Record/4005421)
- [Emmerson et al., markerless capture of tennis serves](https://commons.nmu.edu/isbs/vol41/iss1/27) and [follow-up study](https://researchportal.bath.ac.uk/en/publications/evaluation-of-a-markerless-motion-capture-system-for-measuring-me/)
- [Deng et al. 2025, strength and conditioning and serve speed](https://www.frontiersin.org/articles/10.3389/fphys.2024.1469965/full)
- [Deng et al. 2022, plyometric training in tennis](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2022.1024418/pdf)
- [Network meta-analysis of training types and serve performance](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC13563649/)
- [Eriksrud et al. 2018, power tests and serve speed](https://www.1080motion.com/science/articles/upper-and-lower-body-power-tests-predict-serve-performance-in-national-and-international-level-male-tennis-players)

### Avatars and rendering

- [ExAvatar](https://arxiv.org/abs/2407.21686)
- [LHM](https://arxiv.org/abs/2503.10625)
- [STG-Avatar](https://arxiv.org/html/2510.22140v1)
- [Spark system design](https://sparkjs.dev/docs/system-design/) and [repository](https://github.com/sparkjsdev/spark)
