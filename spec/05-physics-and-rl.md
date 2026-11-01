# 05 Physics and RL

Status: draft · Owner: freya · Last revised: 2026-11-01

## Goal
A physically constrained, simulated rigid-body humanoid (the **Physical Body**) controlled by an RL-trained policy that follows a noisy, intent-bearing target (the **Motion Intent**) while obeying physics: balance, contact, joint limits, torque limits. Output is plausible, human-like motion even when the input is jittery or incomplete.

## Physical Body
- Articulated tree of rigid links (pelvis root, spine, neck/head, arms, legs; hands and face are sub-models, see below).
- Per link: mass, inertia, collision shapes. Derived from body proportions using anthropometric tables (De Leva-style segment ratios) scaled by subject height/mass, so the body can be matched to the performer or character.
- Per joint: type (spherical/revolute), limits (soft/hard), actuator model: PD controller with target angle output by the policy (default), torque limits, optional damping. Muscle models are out of scope.
- Described in a data file (TOML/RON), not hardcoded, so alternate bodies can be loaded.
- Face and hand rigs (roadmap 0.7): separate constrained rigid-body or kinematic-with-limits sub-models. Face is likely driven by blendshape/landmark targets with a smooth, limit-aware solver rather than full RL; decision deferred.

## Simulation backends
All simulation sits behind a `PhysicsBackend` trait: `reset`, `step(actions) → state`, `set_state`, `contacts`, batched where supported.
1. **Rapier backend (M4)**: multibody joints, CPU, deterministic. Used for the reference implementation, tests, the Blender preview and early RL (small scale).
2. **GPU-parallel backend (M9)**: custom articulated-body simulator in wgpu compute, thousands of parallel environments, living in the same device as the policy (as in Isaac Gym / Brax). Target: vendor-agnostic. Validated against the Rapier backend on shared scenarios (energy, contact, drop tests). This is the biggest technical risk; it is gated on the Rapier-based pipeline already working end to end.

## RL task
Motion tracking / imitation in the style of DeepMimic and adversarial motion priors:
- **Observation**: body state (joint angles/velocities, root height/orientation, contacts), a window of the Motion Intent (future target poses), per-channel confidences from the Perception Stream, style temperature `s` and style latent (06), optional phase.
- **Action**: PD target offsets per joint (and optionally gains).
- **Reward**: pose tracking (joint angles, positions, velocities, end-effectors, root), plus regularisation (energy, action rate, joint-limit proximity), plus optional adversarial/discriminator motion-prior term learned from clean mocap clips. Terms are weighted by confidence so low-confidence targets are tracked loosely. At `s = 0` the reward is purely tracking + physical regularisation.
- **Termination**: fall (root height / contacts), large tracking error; early termination with reference state initialisation.
- **Algorithm**: PPO (baseline). Policy and value networks as small MLPs/transformers over observation windows, in Burn. Vectorised environments.
- **Data**: clean mocap clips (BVH/AMASS-like, subject to licence) to learn skills; the extraction system's noise profile (03) is used to **corrupt the training targets** (jitter, bias, dropout, occlusion) so the policy learns to rely on dynamics and priors when input is bad.
- **Motion prior**: a VQVAE/VAE over motion windows (port of the prototype `VQVAE`) provides (a) a latent for conditioning, (b) a plausibility prior for completing missing joints, (c) a way to consume latent inputs arriving in the Perception Stream. Whether the prior is inside the policy input or a separate pre-processing module is open.

## Curriculum
Stand/balance → walk → run → turn/jump → ground contact (sit, crouch, crawl) → dynamic skills; plus progressively heavier input noise. Perturbation training (random pushes) for robustness.

## Metrics
Tracking error (mean joint/position error), root drift, foot skate, penetration, torque/energy, fall rate per clip, and the same under injected noise levels. These are also used to plot plausibility versus style temperature (06).

## Training infrastructure
Same Burn stack as 04. Checkpoints store policy, normalisers and the body description hash. Evaluation harness replays Takes through the mapper and renders state to a debug view or exports to Blender.

## Open questions
- Direct torque control vs PD targets for the default actuator?
- Single generalist policy vs a mixture/skill library with a gating network?
- Can Rapier's multibody solver run fast and stable enough for useful RL at CPU scale, or should the GPU sim start earlier?
- Which mocap corpora are licence-compatible for the intended use?
- How are face and hand sub-models simulated: RL, optimisation per frame, or kinematic?
