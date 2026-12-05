# mocap-retarget

Status: draft · Owner: freya · Last revised: 2026-11-06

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
