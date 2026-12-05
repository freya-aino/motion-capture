# mocap-rl

Status: draft · Owner: freya · Last revised: 2026-11-06

## Goal
A physically constrained, simulated rigid-body humanoid (the **Physical Body**) controlled by an RL-trained policy that follows a noisy, intent-bearing target (the **Motion Intent**) while obeying physics: balance, contact, joint limits, torque limits. Output is plausible, human-like motion even when the input is jittery or incomplete.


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

## Curriculum
Stand/balance → walk → run → turn/jump → ground contact (sit, crouch, crawl) → dynamic skills; plus progressively heavier input noise. Perturbation training (random pushes) for robustness.

## Metrics
Tracking error (mean joint/position error), root drift, foot skate, penetration, torque/energy, fall rate per clip, and the same under injected noise levels. These are also used to plot plausibility versus style temperature ([mocap-style](../mocap-style/SPEC.md)).

## Training infrastructure
Same Burn stack as 04. Checkpoints store policy, normalisers and the body description hash. Evaluation harness replays Takes through the mapper and renders state to a debug view or exports to Blender.


## Modes
- **Transfer**: the motion prior is a **bidirectional encoder** over the full clip and yields the Motion Intent; the policy gets a long future window and may be a larger network (MLP or transformer).
- **Live**: a compact policy with a short future window (bounded lookahead), one Rapier environment on one CPU thread at a fixed tick, no per-frame optimisation. Distilled from, or trained alongside, the Transfer policy with the same observation layout where possible. Budget in [modes](../../docs/modes.md).
- The Physical Body and reward terms are identical, so `s = 0` means the same in both.

## Open questions
- Single generalist policy vs a mixture/skill library with a gating network?
- Which mocap corpora are licence-compatible for the intended use?
