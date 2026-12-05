# mocap-physics

Status: draft · Owner: freya · Last revised: 2026-11-06

## Physical Body
The Physical Body **is the Canonical Rig** ([mocap-rig](../mocap-rig/SPEC.md)) plus physical properties (mass, inertia, collision shapes, actuators), so its bones and joints map one-to-one onto Canonical Motion and no mapping step sits between the IK-replicated target and the policy. The face is excluded. The rig's system bones are not simulated: `com` is read from the body state, and `root` follows the pelvis ground projection.
- Articulated tree of rigid links (pelvis root, spine, neck/head, arms, legs, and **five-digit hands**: palm plus three phalanges per finger and thumb; the face is not simulated).
- Per link: mass, inertia, collision shapes. Derived from body proportions using anthropometric tables (De Leva-style segment ratios) scaled by subject height/mass, so the body can be matched to the performer or character.
- Per joint: type (spherical/revolute), limits (soft/hard), actuator model: PD controller with target angle output by the policy (default), torque limits, optional damping. Muscle models are out of scope.
- Described in a data file (TOML/RON), not hardcoded, so alternate bodies can be loaded.
- Hands (roadmap 0.7): constrained articulated finger chains attached to the wrist; decision on RL vs per-frame optimisation deferred. Face: **kinematic** (decided): blendshape weights from the Perception Stream pass through a smooth, limit-aware solver (temporal filtering, per-shape ranges, mutually exclusive shapes), no rigid-body simulation.

## Simulation backends
All simulation sits behind a `PhysicsBackend` trait: `reset`, `step(actions) → state`, `set_state`, `contacts`, batched where supported.
1. **Rapier backend (M4)**: multibody joints, CPU, deterministic. Used for the reference implementation, tests, the Blender preview and early RL (small scale).
2. **GPU-parallel backend (M9)**: custom articulated-body simulator in wgpu compute, thousands of parallel environments, living in the same device as the policy (as in Isaac Gym / Brax). Target: vendor-agnostic. Validated against the Rapier backend on shared scenarios (energy, contact, drop tests). This is the biggest technical risk; it is gated on the Rapier-based pipeline already working end to end.


## Modes
Rapier single-environment on one CPU thread is the Live backend (budget: [modes](../../docs/modes.md)). Transfer may sub-step, re-simulate and run multiple passes. The GPU simulator (M9) is for training scale, not for Live use, since it would compete for the 20 % GPU budget.

## Open questions
- Direct torque control vs PD targets for the default actuator?
- Can Rapier's multibody solver run fast and stable enough for useful RL at CPU scale, or should the GPU sim start earlier?
- How are the hands simulated: RL, optimisation per frame, or kinematic with limits?
