# mocap-physics

Status: implemented, unvalidated (no dynamics solver) · Owner: freya · Last revised: 2026-12-05

## Physical Body
The Physical Body **is the Canonical Rig** ([mocap-rig](../mocap-rig/SPEC.md)) plus physical properties (mass, inertia, collision shapes, actuators), so its bones and joints map one-to-one onto Canonical Motion and no mapping step sits between the IK-replicated target and the policy. The face is excluded. The rig's system bones are not simulated: `com` is read from the body state, and `root` follows the pelvis ground projection.
- Articulated tree of rigid links (pelvis root, spine, neck/head, arms, legs, and **five-digit hands**: palm plus three phalanges per finger and thumb; the face is not simulated).
- Per link: mass, inertia, collision shapes. Derived from body proportions using anthropometric tables (De Leva-style segment ratios) scaled by subject height/mass, so the body can be matched to the performer or character.
- Per joint: type (spherical/revolute), limits (soft/hard), actuator model: PD controller with target angle output by the policy (default), torque limits, optional damping. Muscle models are out of scope.
- Described in a data file (TOML/RON), not hardcoded, so alternate bodies can be loaded.
- Hands (roadmap 0.7): constrained articulated finger chains attached to the wrist; decision on RL vs per-frame optimisation deferred. Face: **kinematic** (decided): blendshape weights from the Perception Stream pass through a smooth, limit-aware solver (temporal filtering, per-shape ranges, mutually exclusive shapes), no rigid-body simulation.

## What landed
The crate now holds the body description, the built body, the state and action types, the backend seam, the actuator, the metrics and one working backend.

- `data/body.toml` + `desc`: the body as data, never hardcoded. De Leva (1996) mass fractions, centre-of-mass ratios and radii of gyration per segment, plus the per-group PD actuators. Every non-face, non-optional canonical bone is covered by exactly one segment; the fractions sum to 1. A segment may weld several bones into one link (the first bone is the link's joint), which is how an alternate body can fuse the fingers into the palm.
- `body`: `Body::build(rig, desc, subject)` rescales the rig to the subject's height, normalises link masses to the subject's mass, and derives each link's centre of mass, inertia (parallel axis over welded bones) and collision shape. `desc_hash` covers the description, the subject and the rig, so an RL checkpoint can record the body it was trained on. `Body::centre_of_mass` agrees with `mocap_rig::kinematics::centre_of_mass` to **2.4 cm** over the shared invariant sample set; the residue is real, since that marker uses bone midpoints and a coarser table, and it is what ties this crate's numbers to the rig's without duplicating them.
- `state`: `BodyState` is a pose plus velocities and a clock, converting to and from a pose by copying. An `Action` is one `(swing x, swing z, twist)` triple per actuated joint normalised to `[-1, 1]` of the joint's **hard** limit, which makes the action space a bounded box and a target outside the limits unrepresentable. One wrinkle: `mocap_rig::limits::compose` and `decompose` only invert each other while the swing rotation vector stays inside the π-ball, and some limit boxes (the shoulder) have corners beyond it, so `denormalise` pulls such a target back along the swing direction.
- `actuator`: `pd_torque` is `kp * error - kd * velocity` saturated at the torque limit, the error being the shortest-arc rotation vector of `target * current^-1`.
- `metrics`: foot skate, penetration depth, signed support-polygon margin, fall detection, plus centre of pressure, root tilt and limit excess. These are the terms the RL reward and the retargeter's quality gate will be written in, so they live here rather than in either consumer.

Decided (was an open question): the default actuator is a **PD target**, not direct torque, and the target is normalised to the joint's hard limit.

## Simulation backends
All simulation sits behind a `PhysicsBackend` trait: `reset`, `step(actions) → state`, `set_state`, `contacts`, batched where supported. The trait is object safe, so a backend can be chosen at run time.
1. **Rapier backend (M4)**: multibody joints, CPU, deterministic. Used for the reference implementation, tests, the Blender preview and early RL (small scale). **Blocked, not written.** `rapier3d` cannot be fetched in this environment (crates.io returns HTTP 403), and a feature that referenced a dependency the workspace does not have would break the build for the next person. The non-default `rapier` feature is declared and carries no code; when the dependency can be fetched, the backend goes behind it and must pass, under `#[cfg(feature = "rapier")]`: drop-settle height agreeing with `KinematicBackend` within 5 mm, energy conserved within 1 % with gravity off, joint limits never exceeded, and bit-identical repeat runs.
2. **Kinematic backend (landed, CI)**: no dependencies, deterministic, the backend CI and the metrics tests run against, and the oracle the Rapier backend is to be validated against. Ballistic root under gravity, a first-order PD law on the joints (the saturated actuator torque read as a commanded angular velocity against its own damping, so a joint relaxes onto its target with time constant `kd / kp`), hard-limit clamping, and inelastic ground contact by lifting the body out of the plane. It has **no articulated-body inertia and no constraint solver**: joints do not react on their parents, limb mass does not move the root, contact forces are not solved (the reported force is each contact's share of the body weight) and nothing is conserved. It is a behavioural stand-in, not physics, and no claim about dynamics may rest on it. What its tests do establish: free fall follows ½gt² to 1e-3 over 1 s at dt = 1/240, a settled body neither penetrates by more than 1 mm nor drifts by more than 1 mm over 2 s, a target equal to the current rotation moves no joint at all, two runs are bit-identical, and stepping never injects energy with gravity and damping off.
3. **GPU-parallel backend (M9)**: custom articulated-body simulator in wgpu compute, thousands of parallel environments, living in the same device as the policy (as in Isaac Gym / Brax). Target: vendor-agnostic. Validated against the Rapier backend on shared scenarios (energy, contact, drop tests). This is the biggest technical risk; it is gated on the Rapier-based pipeline already working end to end.


## Modes
Rapier single-environment on one CPU thread is the Live backend (budget: [modes](../../docs/modes.md)). Transfer may sub-step, re-simulate and run multiple passes. The GPU simulator (M9) is for training scale, not for Live use, since it would compete for the 20 % GPU budget.

## Open questions
- Can Rapier's multibody solver run fast and stable enough for useful RL at CPU scale, or should the GPU sim start earlier? Unanswerable until the dependency can be fetched.
- How are the hands simulated: RL, optimisation per frame, or kinematic with limits? The description already gives every phalanx its own link and actuator, so either choice fits without a schema change.
- The de Leva table is an adult male average. Does matching a performer need the female table as a second shipped body, or is scaling by height and mass enough?
- Should the collision shapes be fitted to the character mesh rather than to bone length, once the retargeter exists?
