# 06 Retargeting and Style

Status: draft · Owner: freya · Last revised: 2026-11-01

## Pipeline
```
Perception Stream ─▶ cleanup/Motion Intent ─▶ STYLE(s, text, camera) ─▶ RL policy + Physical Body
                                                                         │ Body State
                                                      Retarget Rig ◀─────┘
                                                      + deformation channel (squash/stretch)
```
The style layer sits on the **input side** of the physics policy. The policy is a deep model; its inputs can be altered before they reach it, which is what makes the temperature controllable without modifying the physics.

## Retargeting
Goal: transfer Physical Body motion to a digital character with different proportions and bone naming.
- **Rig description**: armature hierarchy, rest pose, bone-to-body-joint mapping (auto-suggested from names, user-editable), per-bone rotation offsets, scale/proportion data.
- **Solve**: joint-rotation transfer with rest-pose alignment; root translation scaled by leg length ratio; foot and hand contact preservation via IK (foot-locking, optional hand targets); limits from the character if provided.
- **Face**: expression distribution/landmarks mapped to the character's blendshapes or face bones via a user-defined mapping.
- **Export**: sampled per-frame bone transforms and shape-key weights to the daemon client (Blender) and, later, to files (BVH/glTF animation).

## Style temperature
Scalar `s ∈ [0, 1]`.
- `s = 0`: physical realism. The style layer is the identity; the policy is conditioned with `s = 0`; reward is pure tracking + physics. This case MUST be exactly reproducible and is the regression baseline.
- `s = 1`: fully interpreted motion. The style layer applies its maximum transformation; the policy is allowed to deviate from the input in ways that serve the style.
- Intermediate values interpolate **continuously** (no mode switch). Mechanism: `s` scales the strength of the style operators and is also passed as conditioning to the policy so it learns a family of behaviours.

### What the style layer does (Motion Intent transforms)
- **Timing**: ease in/out, hold, anticipation and follow-through (overshoot), time warping around key poses.
- **Pose exaggeration**: amplify deviation from a neutral/average pose per joint group, bounded by limits.
- **Arcs and smoothing**: smooth trajectories along arcs, remove jitter beyond what physics does.
- **Camera-referenced staging**: given a target camera (position, lens), adjust the pose to read clearly from that view: silhouette clarity (separate limbs from torso), keep key features in frame, bias contact points to the view. Requires an optimisation or learned module taking camera parameters. The target camera comes from the client (Blender active/selected camera).
- **Text guidance**: a prompt (e.g. "bouncy, heavy, tired") embedded by a small text encoder into a style latent that conditions the style module and the policy.

### Implementation options (to evaluate in M7)
1. **Procedural operators** with hand-designed parameters scaled by `s` (cheap, predictable, limited).
2. **Learned style module**: a network that maps (Motion Intent window, camera, text embedding, `s`) → altered Motion Intent window, trained on stylised animation data and/or synthetic exaggerations with a loss that keeps `s = 0` as identity.
3. **Policy-conditioned styles**: train the RL policy with style rewards (e.g. adversarial style prior) conditioned on `s`.
Recommendation: start with 1 to define behaviour and test the plumbing, then add 2; use 3 only if physical feasibility problems appear.

### Squash and stretch
Rigid bodies cannot deform, so squash and stretch is a **non-physical deformation channel** applied on the Retarget Rig *after* simulation:
- Driven by physical signals: root/limb velocity and acceleration, impact events, contact compression.
- Output: per-bone scale/stretch and shape-key/lattice-style deformations on the character, volume-preserving by construction (stretch along an axis, squash across it).
- Amount scaled by `s`; at `s = 0` it is exactly zero.
- Exported as extra animation channels so Blender can bake them; characters without deformation support simply ignore the channel.

### Guarantees to be decided
What stays physically valid at `s = 1`? Options: (a) nothing, (b) foot contacts remain plausible and no interpenetration, (c) the underlying simulated body is always valid and only the deformation/pre-processing departs. Spec direction: **(c)**, as it keeps the physical body trustworthy and isolates stylisation to defined places.

## Evaluation
- Plausibility metrics (05) as a function of `s`: expected monotonic degradation, with `s = 0` best.
- Identity test: output at `s = 0` equals the non-styled pipeline output.
- Qualitative review reel and a small user study (rate realism vs appeal across `s` values and prompts).

## Open questions
- Where does the style module get its training data (hand-keyed stylised clips, existing animation libraries, synthetic)?
- Text encoder choice (small local model; licence and size).
- How is the camera provided in live mode, and does camera-referenced staging run causally or with lookahead?
- Must squash/stretch be exportable outside Blender (Unity/Unreal)?
