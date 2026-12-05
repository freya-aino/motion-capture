# mocap-rl

Status: implemented, unvalidated · Owner: freya · Last revised: 2026-12-05

## Goal
A physically constrained, simulated rigid-body humanoid (the **Physical Body**) controlled by an RL-trained policy that follows a noisy, intent-bearing target (the **Motion Intent**) while obeying physics: balance, contact, joint limits, torque limits. Output is plausible, human-like motion even when the input is jittery or incomplete.

## What this crate is today
Every piece below is written, documented and tested. **Nothing trained with it is a validated result**, and no number it can produce is a measurement of motion quality. There are no mocap corpora in this repository and no usable GPU, so the only reference motions a policy here can be trained on are the procedural clips of `clips` — analytic root and foot trajectories resolved onto the rig — and the only backend is `mocap_physics::KinematicBackend`, which is explicitly not a multibody solver. The deliverable is a correct, tested implementation whose output quality is unverified. Read any assertion in this crate's tests as a statement about the implementation, never about the motion.

## RL task
Motion tracking / imitation in the style of DeepMimic and adversarial motion priors:
- **Target**: Canonical Motion from the IK replication stage (joint rotations plus effector tracks and contact flags), so tracking and foot/hand rewards read effector data directly.
- **Observation**: body state (joint angles/velocities, root height/orientation, contacts), a window of the Motion Intent (future target poses), per-channel confidences from the Perception Stream, style temperature `s` and style latent ([mocap-style](../mocap-style/SPEC.md)), optional phase.
- **Action**: PD target offsets per joint (and optionally gains).
- **Reward**: pose tracking (joint angles, positions, velocities, end-effectors, root), plus regularisation (energy, action rate, joint-limit proximity), plus optional adversarial/discriminator motion-prior term learned from clean mocap clips. Terms are weighted by confidence so low-confidence targets are tracked loosely. At `s = 0` the reward is purely tracking + physical regularisation.
- **Termination**: fall (root height / contacts), large tracking error; early termination with reference state initialisation.
- **Algorithm**: PPO (baseline). Policy and value networks as small MLPs/transformers over observation windows, in Burn. Vectorised environments.
- **Data**: clean mocap clips (BVH/AMASS-like, subject to licence) to learn skills; the extraction system's noise profile ([mocap-vision](../mocap-vision/SPEC.md)) is used to **corrupt the training targets** (jitter, bias, dropout, occlusion) so the policy learns to rely on dynamics and priors when input is bad.
- **Motion prior**: a VQVAE/VAE over motion windows (port of the prototype `VQVAE`) provides (a) a latent for conditioning, (b) a plausibility prior for completing missing joints, (c) a way to consume latent inputs arriving in the Perception Stream. Whether the prior is inside the policy input or a separate pre-processing module is open.

## Layout
The observation and the action are frozen, self-describing and golden-tested, because a change to either invalidates every checkpoint.

`ObsLayout` is nine contiguous blocks, located by `ObsOffsets`: joint rotations (4 per actuated joint), joint velocities (3 each), root (height, world rotation, linear and angular velocity), contact flags (both feet and both toes), the Motion Intent window (a target quaternion per joint plus the target root offset, per frame), per-joint confidence, `s`, the style latent, and an optional phase. For the canonical body at a four-frame window that is **1285** values. `encode` writes every slot, which is tested by prefilling the buffer with `NaN` and asserting none survives.

`ActionLayout` is one triple per actuated joint — swing x, swing z, twist, each normalised to ±1 of the joint's **hard** limit — which is `mocap_physics::Action` flattened, so nothing is reinterpreted on the way into the simulator. `encode_target` is the oracle policy: the action that asks a joint to hold a reference pose's own rotation.

Rotations are carried in the observation as quaternion components rather than as the swing/twist triple, deliberately: `mocap_rig::limits::decompose` is not invertible outside the swing ball of radius π, and some hard-limit boxes have corners past it (the shoulder's, `x ∈ [-60°, 170°]` with `z ∈ ±90°`). Inside the ball the action round trip is exact to 1.2e-7 per quaternion component; at the shoulder's far corner it is wrong by more than 0.5 rad, because `denormalise` pulls the target back to `MAX_SWING`. The decoded target is legal either way, and both measurements are pinned by tests.

## Curriculum
Stand/balance → walk → run → turn/jump → ground contact (sit, crouch, crawl) → dynamic skills; plus progressively heavier input noise. Perturbation training (random pushes) for robustness.

The first four stages exist as procedural clips: `stand`, `sway`, `step_in_place`, `walk(rig, cycles, speed)`. Past about 0.42 m/s a walk's half-stride passes the leg's reach and the IK shortens it, so the clip stops being a faithful walk while staying legal; `clips::MAX_HALF_STRIDE` records that. Run, turn, jump and ground contact are not written. Perturbation training is not written.

## Metrics
Tracking error (mean joint/position error), root drift, foot skate, penetration, torque/energy, fall rate per clip, and the same under injected noise levels. These are also used to plot plausibility versus style temperature ([mocap-style](../mocap-style/SPEC.md)).

`metrics::Evaluation` carries all six, accumulated by one `Evaluator` so that a simulated rollout and a kinematic replay are measured by identical code, and every physical number is `mocap_physics::metrics`' own function rather than a second implementation of it. `plausibility_vs_s` sweeps the temperature and returns the curve.

## Training infrastructure
Same Burn stack as 04. Checkpoints store policy, normalisers and the body description hash. Evaluation harness replays Takes through the mapper and renders state to a debug view or exports to Blender.

A checkpoint is two sections: a JSON header with `Body::desc_hash`, the observation and action widths, the iteration count and the `RunningNorm`, then the learner's own bytes. `Trainer::load` refuses a hash mismatch, a layout change, a future version and a truncated buffer. Rendering to a debug view and exporting to Blender are not written here.

Advantage normalisation is this crate's responsibility, not `mocap-nn`'s: `PpoLearner::update` uses advantages exactly as given, because whitening a rollout with no spread would divide by zero and `NaN` the update. `rollout::normalise_advantages` centres and scales, and only centres when the standard deviation is below `MIN_STD`.

## Modes
- **Transfer**: the motion prior is a **bidirectional encoder** over the full clip and yields the Motion Intent; the policy gets a long future window and may be a larger network (MLP or transformer).
- **Live**: a compact policy with a short future window (bounded lookahead), one Rapier environment on one CPU thread at a fixed tick, no per-frame optimisation. Distilled from, or trained alongside, the Transfer policy with the same observation layout where possible. Budget in [modes](../../docs/modes.md).
- The Physical Body and reward terms are identical, so `s = 0` means the same in both.

Neither mode is configured here yet: the observation layout takes a `window` and the two modes would differ in it and in the hidden stack, but no distillation and no fixed-tick Live loop exist.

## What is blocked, and on what
- **A trained policy.** No corpus, no GPU. The loop demonstrably learns — 30 iterations of 256 steps on `stand` take the mean tracking error from 0.319 rad to 0.225 rad — and that is a statement about the wiring, not about motion.
- **Dynamics.** `KinematicBackend` has no articulated-body inertia and no constraint solver, and its contact forces are not solved. The Rapier backend cannot be fetched (`rapier3d`, HTTP 403), so no claim in this crate is a dynamics result.
- **Falling.** A consequence of the above, found while testing and worth stating separately: `KinematicBackend` resolves ground contact by lifting the **whole body** out of the plane, so the root cannot sink however the legs fold, and nothing in it rotates the free base, so the root cannot tilt. Both of `FallOptions`' criteria are therefore out of reach, and no policy can fall on this backend — a saturated policy fails on tracking error instead, every time. `Termination`'s fall path and `Evaluation::fall_rate` are tested directly, against a state written by hand and against the accumulator; a fall under load is something only a real solver can show.
- **The adversarial / motion-prior reward term.** It needs a discriminator or a VQVAE trained on clean mocap. The reward has no such term, which is why nothing here measures plausibility in the learned sense.
- **The VQVAE motion prior itself.** It belongs in `mocap-nn`, whose SPEC claims it. The observation's `latent` slot is already reserved and carries `StyleParams::latent` or zeros, so adding the prior later is **not** a layout change.
- **A rotation-unit noise profile.** The `mocap-vision` noise format measures position error — its `units` field says `metres`, its `bias` is a translation, its `jitter_std` a position standard deviation. `noise` reads the same file shape with `toml` directly (it must not depend on an extraction crate) and interprets those numbers as **radians**, because a Motion Intent is made of rotations. The layout is shared; the unit is not. A profile built from measured position error is therefore not directly meaningful here. The honest fix is a rotation-unit variant of the format in `mocap-vision`, which is not this crate's to make.

## Open questions
- Single generalist policy vs a mixture/skill library with a gating network?
- Which mocap corpora are licence-compatible for the intended use?
- `stand` is a weak benchmark for the training loop: its target is the rest pose, so the optimal action is all zeros and an actor head initialised near zero already produces it. A moving clip is a sterner test of the same loop, and `walk` is the obvious candidate once the root can be tracked at all.
