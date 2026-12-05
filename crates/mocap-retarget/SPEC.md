# mocap-retarget

Status: deterministic path implemented, unvalidated · Owner: freya · Last revised: 2026-12-05

The **retargeting engine**: maps motion between the Canonical Rig ([mocap-rig](../mocap-rig/SPEC.md)) and arbitrary skeletons that meet the same specification (humanoid, five-digit hands, Faceit-style face), in both directions, and runs the animation post-processing between physics and export.

## Where it sits
```
 Canonical Motion (IK replication, mocap-rig)
        │  style (mocap-style) ─▶ physics alignment (mocap-physics / mocap-rl)
        ▼
 aligned Canonical pose ─▶ POST-PROCESS ─▶ retarget-OUT ─▶ target skeleton ─▶ export
                                                          (Blender / game engine)
 external skeleton (BVH, mocap rig) ─▶ retarget-IN ─▶ Canonical Rig
```
Hub and spoke: nothing retargets directly between two external skeletons.

## Baseline
Characters are expected to be built on the Blender humanoid baseline plus a Faceit face rig ([mocap-rig](../mocap-rig/SPEC.md)). The auto-mapping recognises the baseline's bone names first, so a baseline character maps with no user input; other conforming skeletons fall back to topology and name heuristics.

## Rig mapping (both directions)
- **Rig description**: armature hierarchy, rest pose, bone-to-canonical mapping, per-bone rotation offsets, proportion data, limits, IK data if the character has its own.
- **Auto-mapping**: topology matching from the pelvis, left/right symmetry, then name heuristics (common conventions, Mixamo/Unreal/Unity/Blender naming); always user-editable and stored with the character.
- **Conformance report**: required bones present, optional bones missing, twist/helper bones present on the target (warned, never driven), rest pose deviation from the baseline (Rigify, Blender 5.2.3) pose, deformation channels the target supports, bone chain counts, finger count (must be five digits), face shape keys found. A target that fails required checks is refused with a clear message.
- **Rest-pose alignment**: per-bone rotation offsets from the target rest pose to the canonical rest pose (the Rigify default pose), computed once at setup.

## Solve
1. **Rotation transfer**: local rotations in the aligned rest frame, distributed across target chain segments when chain counts differ (neck, spine); no twist or helper bones are driven, since game engines do not accept them; optional limits from the character.
2. **Root and scale**: root height and translation scaled by leg-length (or hip-height) ratio; stride preserved by effector solve below, not by rotations.
3. **Effector re-solve** (IK): canonical effector tracks (feet, hands, head, root) are rescaled per limb to the target's proportions, then solved with the target's IK. Contacts and foot locks carry over, so feet stay planted despite different leg length. Hand-to-body and hand-to-hand proximity (clap, touch face) is preserved by scaling relative offsets rather than absolute positions.
4. **Hands**: five-digit chains transferred joint by joint with per-finger rest alignment; fingertip targets (pinch, grasp) re-solved by IK; pose-space limits against interpenetration.
5. **Face**: the stream already carries ARKit-52 weights. For a Faceit-rigged character (shape keys named per the Faceit/ARKit set) the mapping is identity plus per-shape gain and limits; for other characters, a user-defined mapping to blendshapes or face bones. Faceit extras (tongue, visemes, FACS) map when present. Eyes and jaw bones from gaze and jaw weights.
6. **Limits and cleanup**: clamp to target limits, resolve residual penetration, preserve contacts.

## Learned residual stage (optional)
Survey and rationale: [retargeting survey](../../docs/research/retargeting-survey.md). The IK retarget stays the deterministic baseline and fallback; a learned stage corrects it.
- **Order**: rotation transfer → effector IK re-solve → **learned residual** → limits and contact cleanup.
- **Model**: R2ET-style skeleton-aware and shape-aware residual modules with a balancing gate. Input: a window of Canonical Motion with effector tracks and contact flags, source and target proportion profiles and shape descriptors. Output: bounded residuals on joint rotations and effector offsets. Contact and penetration terms in the training loss are MeshRet-style (dense part-interaction features from the character meshes).
- **Why**: contact preservation and self-interpenetration for cases the geometric offset scaling handles poorly (clap, touch face, hands near body).
- **Topology**: fixed, so topology-agnostic methods (HuMoT, PALUM, Motion2Motion) are not used.
- **Training data**: paired samples generated here, not Mixamo (its rigs differ from the Rigify baseline). Canonical Rig motions are IK-retargeted onto Rigify characters with varied proportions and meshes, with contact labels from the meshes. No training on non-commercial-licence data.
- **Interface**: the stage sits behind the retarget-out trait, so IK-only, IK + residual and a future full network are interchangeable; identity and round-trip tests apply to all.
- **Modes**: Transfer uses a windowed (bidirectional) model. Live uses a small distilled student within the budget ([modes](../../docs/modes.md)); if it does not fit, Live runs IK-only.
- **Acceptance**: it ships only if it beats IK-only on penetration, contact error, skate and hand-proximity preservation, with no regression in bone-length or limit invariants. Hands and fingers are tested first, since the surveyed methods mostly evaluate body motion.

## Animation post-processing
Runs on the Canonical Rig *after* physics alignment and before retarget-out, so it is done once, not per character.
- Re-apply IK constraints (IK is solved on the Canonical Rig's system-bone effectors before any deformation is added) to the physically aligned pose: foot locks, remaining skate, hand contacts.
- Temporal cleanup: residual jitter, pops, joint-limit hits; ground and self-penetration checks.
- Style-dependent deformation layer channels (below), including overlap/follow-through computed as spring-damper offsets on existing bones.
- Keyframe reduction and layer separation (body, hands, face, deformation) for the Blender writer.

## Squash and stretch and the deformation layer
Rigid bodies cannot deform, so squash and stretch and the other animation methods are **non-physical deformation channels** defined by the Canonical Rig's deformation layer ([mocap-rig](../mocap-rig/SPEC.md)) and applied *after* simulation. Channels: axial stretch/squash, limb stretch, spine curve, squash pivot, deformation shapes, smear vector, overlap offsets. For squash and stretch specifically:
- Driven by physical signals (root/limb velocity and acceleration, impact events, contact compression) and by style operators.
- Applied on the Canonical Rig in post-processing with the chosen squash pivot (feet stay planted by compensating root/pelvis), then retargeted out; each target declares which channels it supports (bone scale, morph targets) and the rest are ignored.
- Output: per-bone scale/stretch and morph-target deformations on the character (Blender may additionally use lattice/curve deformers, which are not exported), volume-preserving by construction (stretch along an axis, squash across it).
- Amount scaled by `s`; at `s = 0` it is exactly zero.
- Exported as extra animation channels so Blender can bake them; characters without deformation support simply ignore the channel.

## Export
One sampled representation, two writers, selected by mode ([modes](../../docs/modes.md)):
- **Blender (Transfer)**: bone transforms and Faceit shape-key weights as animation priors; separate layers for body, hands, face and deformation; keyframe reduction; confidence channel.
- **Game engine (Live)**: fixed humanoid skeleton with fingers (engine-humanoid mappable), ARKit-52 weights, head pose and gaze; streamed over the daemon protocol or an engine plugin, and recorded as glTF animation clips (FBX later).

## Modes
- **Transfer**: foot locking and IK planned globally over the clip; deformation channels computed with lookahead (e.g. anticipation before impacts); iterative refinement of the effector re-solve.
- **Live**: mapping and rest offsets precomputed at setup; causal analytic IK and foot-lock detection from current contact state; squash/stretch from current velocity/acceleration only. Per-frame cost targeted well under 1 ms CPU ([modes](../../docs/modes.md)).

## Verification
- Identity: Canonical Rig → Canonical-spec target with the same proportions reproduces the input exactly.
- Round trip: Canonical → target → Canonical stays within tolerance.
- Foot skate, contact preservation, penetration and bone-length metrics per target; hand proximity preservation on clap/touch clips.
- Live vs Transfer output gap on the same Take.

## Open questions
- Is the learned residual worth it for Live, and does a distilled student fit the 20 % budget? (spike in M6)
- Licences of R2ET and MeshRet code and any pretrained weights; both release code, terms unchecked.
- Which engine first, and does squash/stretch ship to the engine as bone scale, morph targets or not at all in Live mode?
- Corrective shape keys: pose-driven correctives are the only way to recover what twist bones would do, but engines may not support drivers; are they exported, baked into weights, or omitted?

## Implementation status

Landed (`mocap-core`, `mocap-rig` and `mocap-physics`; 113 inline tests):

| Area | Module | Notes |
| --- | --- | --- |
| Conformance report | `conformance.rs` | Required/optional bones, helper bones warned and never driven, rest deviation, channels, five-digit check, face shapes. A failing target is refused with `Report::describe` as the message. |
| Target setup | `target.rs` | `TargetRig`: armature, mapping, rest offsets, proportions, channels, face map. Refuses a non-injective or non-conformant target. |
| Auto-mapping | `mapping.rs`, `data/naming.toml` | Five passes: baseline (`Joint::baseline`, all-or-nothing on coverage), canonical names, naming tables (Mixamo/Unreal/Unity/Biped/Rigify-deform), aliases as substrings, then pelvis-rooted topology with left/right resolved by the rest pose. Injective by construction. |
| Rest alignment | `align.rs` | Per-bone rest offsets `R_s^-1 * R_t`, computed once at setup. |
| 1. Rotation transfer | `rotation.rs` | World-rotation transfer in the aligned rest frame. Differing chain counts (neck, spine) redistribute for free, because a mapped bone's world rotation is pinned and its local rotation is solved against its actual parent. Undriven bones hold their rest rotation. Lossless: no limit clamping here. |
| 2. Root and scale | `root.rs` | Leg-length ratio (hip height as fallback) on the root translation and the contact track. |
| 3. Effector re-solve | `effectors.rs` | Per-limb reach rescaling blended with pair-midpoint proximity rescaling (clap, touch), solved by `mocap_rig::solver::WholeBody` with the transferred pose as warm start and prior; contacts as strict tasks. Both rescalings are the identity at equal proportions, so the solve is a no-op there and stage 1's exactness survives. |
| 4. Hands | `hands.rs` | Fingertip re-solve through `ik::finger`, tip targets rebased on the target's digit base and scaled by the finger ratio. A digit already on target is skipped, which keeps the stage idempotent. |
| 5. Face | `face.rs` | `FaceMap`: ARKit-52 identity plus per-shape weighted terms, gain, limits and mutually exclusive pairs. |
| 6. Limits and cleanup | `cleanup.rs`, `collision.rs` | Clamps every non-root joint to the target's hard and soft limits, then relaxes self-penetration by pushing overlapping collision spheres apart through the solver, with contacts as strict tasks. Propose-and-accept: a pass is kept only if it is no deeper in self- *and* ground penetration, so neither can get worse. Relieves only the depth the retarget added over the source's own, which makes the stage an exact no-op at equal proportions. `collision.rs` derives a `mocap_physics::Body` for an arbitrary target rig, so `metrics::penetration_depth` and `metrics::foot_skate` apply to a character unchanged. |
| Post-processing | `post.rs` | On the Canonical Rig, once per take: IK re-application with contact locks (a contact that was down is pinned where it was, which is what removes residual skate), temporal cleanup (jitter smoothing, a pop slew-rate limit, limit clamping, ground and self-penetration checks), and the style-dependent deformation channels - axial stretch and squash from root acceleration, the smear vector, and overlap as `deformation::OverlapState` spring-damper offsets. Exactly off at each setting's zero. |
| Keyframes and layers | `clip.rs` | `Clip::curves` enumerates the root, bone, face and channel curves; `Clip::layers` partitions them into body / hands / face / deformation for the Blender writer. `reduce` keys each curve greedily against the player's own interpolation (lerp, slerp) and settles the result, so the reduction is a fixed point and `Reduced::again` returns it unchanged. |
| Seams | `lib.rs` | `RetargetOut`, `Residual`, `NoResidual`, `IkRetarget` wiring stages 1-6, and `Pipeline` running post-processing plus stages 1-6 end to end for both modes. `IkRetarget::retarget_with` puts the residual seam where the spec puts it: after the IK re-solve, before the cleanup. |

Deferred, with the reason:

- **Learned residual stage** (R2ET/MeshRet): licences still unchecked, and it needs paired training data and Rigify meshes that do not exist yet. The `Residual` trait and `NoResidual` are in place so it can be slotted in behind `RetargetOut` without touching the stages above.
- **The export writers themselves** (Blender, glTF): `mocap-io` owns the glTF writer and it is now validated against real Blender. `clip.rs` produces the reduced, layered curves a writer consumes; emitting them is not this crate's job.
- **A self-penetration metric in `mocap-physics`**: there is none - `metrics::penetration_depth` is the ground plane only - so `collision::self_penetration` is defined here, over the same `Shape::contact_spheres` stand-ins. It would sit better next to the body it measures, alongside the other metrics; moving it is a change to another crate and has not been made.
- **Retarget-in**: only retarget-out is implemented; the hub-and-spoke direction from a *foreign* skeleton to the Canonical Rig is not. The round-trip test goes canonical -> character -> canonical, which is two retarget-*outs*, because a proportioned clone meets the Canonical spec.

### Measurement notes

- The identity verification holds to one `f32` ulp per joint, which is as exact as the representation allows. `Quat::angle_to` cannot *see* that: it is `2 * acos` of an `f32` dot product, so two rotations one ulp apart read as ~7e-4 rad and an `f32`-normalised quaternion's unit error alone reads as ~2e-4 rad. The identity tests therefore assert `angle_to < 1e-3` (the house tolerance) *and* a `f64`-accumulated angle below 1e-6.
- The spec's 5 % hand-proximity bound is met only with stage 3's own solve weights (`effectors::transfer_options`, `soft_limit_weight = 0.0`, because clamping to the target's limits is stage 6's job); with `SolveOptions::transfer()` as shipped, a 10 cm clap onto 0.8x arms lands 9.5 % wide.
- **A legal pose is not penetration-free, so stage 6 measures only what the retarget added.** Over in-limit random poses the canonical body reads up to 0.136 m of self-penetration, all of it the two sides' thigh and shin capsules crossing, and it stands 0.053 m *inside* the floor at rest, because the foot capsule's radius exceeds the ankle's height. Neither is the retarget's doing. Stage 6 therefore takes the source's own depth as its budget, measured with the same stand-ins on `collision::source_body`, and ground penetration is only ever asserted as non-increasing, never as zero. At equal proportions the two measurements are identical, which is what keeps the identity exact through stage 6.
- **Stage 6 pins the root.** Without it, the arms-through-torso fixture buys 15 mm of self-penetration relief with 7 mm of extra ground penetration, and the accept test throws the whole pass away. `cleanup::transfer_options` therefore raises `root_prior_weight`: stage 6 untangles limbs, it does not move the body.
- **The round trip is 1e-3 m / 1e-3 rad with stage 6's penetration relaxation off, and 0.065 rad with it on.** The relaxation is not invertible by design: a 1.2x-leg character carries proportionally fatter capsules, so its legs genuinely overlap more than the source's, and relieving that is the stage working. Both numbers are asserted, so neither can drift unnoticed.
- **Keyframe reduction cannot be measured through `Quat::angle_to`** for the same reason as the identity test, and here it matters more: a 1e-3 rad key tolerance is at the f32 floor, so a reduction measured through `angle_to` would read "exact" for frames a millirad out and drop them. `clip::angle` accumulates in `f64` instead, which makes `ReduceOptions::lossless()` genuinely lossless.
- **The reduction is a fixed point, not a projection of the reconstruction.** A forward greedy fit is not minimal on its own - the deviation of a chord is not monotonic in its end, and on the test take the greedy pass keeps a bone key at frame 43 whose neighbours at 30 and 54 fit it perfectly - so `reduce` settles its output. Re-reducing the *reconstruction* legitimately lands on different keys, because the reconstruction is smoother than the take; both facts are tested.
