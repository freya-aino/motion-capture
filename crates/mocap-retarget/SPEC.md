# mocap-retarget

Status: deterministic path implemented, unvalidated · Owner: freya · Last revised: 2026-12-07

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
- **Conformance report**: required bones present, optional bones missing, twist/helper bones present on the target (warned, never driven), rest pose deviation from the baseline (Rigify, Blender 5.2.2 LTS — the version the shipped `rest_pose.toml` was extracted from) pose, the deformation channels the target declares and `mocap_rig::deformation::channel_support`'s verdict on them, bone chain counts, finger count (must be five digits), face shape keys found. A target that fails required checks is refused with a clear message.
- **Rest-pose alignment**: per-bone rotation offsets from the target rest pose to the canonical rest pose (the Rigify default pose), computed once at setup.

### The description-to-rig builder lives here (`CORE-10`)

`target::build` turns a **description** — `mocap_core::protocol::TargetCharacter`, a diff against
the Canonical Rig: dropped bones, inserted ones, proportions, names, mapping — into a
[`TargetRig`]. It **moved here from `mocap-cli`**, where `mocap bake --target` had it, because
`CORE-10` made the description a protocol type so that a client creating a session and the CLI
reading a TOML file send one shape: `mocap-core` may depend on no workspace crate and so cannot
name `Rig`, and this is the crate that owns what a target rig is. `mocap-cli` keeps only the
file-reading half (`target::load`), re-exporting the rest, and the daemon resolves a session's
character through the same function (`DMN-12`). Nothing about the derivation changed in the move;
its refusals — a schema this build does not read, a bone the canonical rig does not have, two
bones with one name, a ratio that is not a size, and a group that is not a bone group — are
`RetargetError::Invalid`, and a character that does not conform is `NotConformant`, whose message
*is* the conformance report.

**`build` takes a description, not an armature.** That was once because nothing could import
one; `IO-6` has changed it — `mocap_rig::Rig::from_armature` builds a rig from a BVH hierarchy and
`mocap bake --target` drives it, arriving here as a `TargetRig` built from that `Rig` rather than
through this function. What is still true of *this* path is that a character whose differences the
description format cannot express cannot be driven through it, and that `SessionOptions::target`
carries only the description, so a session cannot be handed an armature at all. That bound is the
protocol's, not the builder's.

**`IO-5` is fixed in `mocap-rig`, and the workarounds here are gone** (`RET-10`). The defect was
that `Rig::by_name` is private and `Rig::from_toml` the only thing that filled it, so a rig whose
bones this builder renamed or dropped carried a lookup table still naming the *canonical* bones at
their canonical indices. This crate routed around it with a scanning `joint_index`, a crate-doc
prohibition on calling `Rig::index`/`idx` on a target, and a test pinning the stale table. `RIG-9`
landed `Rig::reindex`, so **every derivation here repairs its own index** instead:
`target::build` after the renames, `without` and `inserted` on the rigs they return, and
`TargetRig::new`/`automapped` on the rig they are handed — the last two because a caller outside
this crate can edit its own clone and nothing makes *it* call `reindex`. Name lookups on a target
are then ordinary `Rig::index` calls, and what that deleted is: the `joint_index` helper and its
63 call sites, the prohibition in the crate docs, the fixture module's note that its clones are
stale on purpose, and
`a_derived_rig_carries_a_stale_name_index_which_is_why_nothing_reads_it`, which **fails** once the
index is live and so went with the workaround it pinned. In its place,
`a_derived_rig_answers_its_name_index_for_its_own_bones` asserts the opposite — every joint of the
foreign character reachable at its own index, `upper_chest` reachable nowhere — and
`a_target_handed_in_with_a_stale_name_index_is_still_resolved_by_name` is what makes the repair in
the two entry points load-bearing, since the fixtures all reindex themselves and cannot assert it.

One thing the reindex does **not** reach, and `mocap-io` keeps its workaround for: `bind_joint`'s
head-group fallback is about a character that *renamed* `head`, which no rebuilt index finds.

The one place `build` still needs the repair for itself is the duplicate-spelling refusal: it asks
the rig whether a name it just wrote is already somewhere else, which a stale table cannot answer.
That refusal's test used to assert only that the message mentioned `'Trunk'`, which the later
conformance failure also does, so it passed with the lookup blind; it now asserts the exact
`RetargetError::Invalid("names: two bones would be called 'Trunk'")` and fails when the `reindex`
is removed.

## Solve
1. **Rotation transfer**: local rotations in the aligned rest frame, distributed across target chain segments when chain counts differ (neck, spine); no twist or helper bones are driven, since game engines do not accept them (stage 1 holds them at rest; the whole-body solves below it actuate every joint of the rig, so one can still move by a few milliradians — measured at 4.7 mrad); optional limits from the character.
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

**The style temperature is per call** (`DMN-11`): `Post::process(frame, s)` takes it as an
argument, and `PostOptions` carries none. A bake sets one temperature for a take — `Pipeline`
holds it, defaults to 1.0 and exposes `set_style`, so no baked figure moves — but a daemon
session changes `s` per frame on the protocol's `Style` message, and a pass whose temperature was
fixed at construction could only write deformation channels at the `s` it happened to be built
with. That is what kept the pass out of the daemon's Live path until now. Nothing else about the
pass is a function of `s`: the IK re-application and the temporal cleanup are the same at every
temperature, which is why `s = 0` is the *unstyled post-processed* pose rather than a no-op.

**Two steps are optional, for callers that cannot afford them.** The two penetration measures are
**reports, not corrections**, and `PostOptions::checks` (on by default) switches them off —
asserted to leave the output bitwise identical, and the self-penetration measure walks every
collidable sphere pair of the body per frame. And `PostOptions::reapply_ik` (on by default)
switches **step 1** off: it is one `mocap_rig::solver::WholeBody` solve per frame on every frame
carrying a contact, measured at **415 ms per frame** in a debug build against 1.2 ms for a whole
daemon mapper, which is why `mocap-daemon`'s sessions run without it (`DMN-11`) while a bake keeps
it. Off, the contacts pass through as they arrived, no rotation is written by step 1, and the
skate is still *measured* — so a caller can report the residual it is not correcting, which is
what the daemon does.

**Who runs it, and on what.** `mocap-cli`'s bake runs it through `Pipeline`, after an alignment
pass of its own (`mocap-physics`' grounding and `KinematicBackend` replay — which is where that
bake's "physics alignment" step is, and is kinematic rather than a dynamics solve). The daemon runs it in every session's mapper
(`mocap-daemon`'s `DMN-11`, `stages::PostMapper`) **without** any physics alignment in front of
it, because that pipeline has none — no trained policy, no dynamics solver — so there the pass is
applied to the canonical solve's output and the ordering above is only half built. The daemon switches both `checks` and `reapply_ik` off — for cost,
with the figures above, and the second of those means **the daemon's sessions do not de-skate**:
they keep the temporal cleanup and the channels only. Nothing is excluded there for causality,
since every step reads only its own past.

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
- Identity, both directions: a Canonical-spec target with the same proportions reproduces the input exactly, out *and* in.
- **Post-processing's per-call style** (`DMN-11`): one `Post` whose `s` moves between frames writes channels on the hot frames and *exactly* zero on the cold ones; the contact lock takes the same residual out at `s = 0` as at `s = 1`; at `s = 0` the whole pass still changes the pose, because the cleanup is not style; and a `Pipeline`'s temperature defaults to 1.0, so no baked figure moved. The two optional steps are pinned by what they do *not* change: `checks: false` is bitwise the checking pass, and `reapply_ik: false` leaves the contacts as they arrived, runs no solve and still measures the skate.
- Round trip, through the hub as it is actually used: **foreign → Canonical → foreign** — a hand-built foreign rig (Mixamo naming, an extra undriven neck segment, no `upper_chest` and no toes, 0.85× arms and 1.15× legs) mapped in by `incoming`, then back out by `IkRetarget`. Measured below, with the older Canonical → proportioned clone → Canonical figures (two retarget-*outs*) kept alongside it as the no-information-loss baseline.
- Chain folding: a source with an extra undriven segment maps in unchanged, and a source missing `upper_chest` and both toes folds the gap into its neighbours — the same two cases `mocap-io`'s BVH importer is tested on.
- Foot skate, contact preservation, penetration and bone-length metrics per target; hand proximity preservation on clap/touch clips.
- Live vs Transfer output gap on the same Take.
- **The description-to-rig builder** (`CORE-10`, moved from `mocap-cli` with its tests): the
  foreign character — Mixamo naming, no `upper_chest`, no toes, an extra undriven neck segment,
  0.85× arms and 1.15× legs — is foreign in every way that matters (no bone keeps a canonical
  name, the chain count differs both ways, the dropped bones are unmapped, the inserted one is
  driven by nothing, the ratios are *measured* on the mapped bones), conforms, and is refused
  with the conformance report when a required bone is dropped. The identical description builds
  the identical character twice over, bone for bone and offset for offset, which is what lets a
  bake and a session claim to drive the same skeleton. Dropping a bone moves nothing that is
  left. A group the rig does not have is refused **by name** rather than scaling nothing, and the
  two group vocabularies are asserted to be each other's inverse (the daemon side holds that
  assertion, since it is the crate that depends on both).

## Open questions
- Is the learned residual worth it for Live, and does a distilled student fit the 20 % budget? (spike in M6)
- Licences of R2ET and MeshRet code and any pretrained weights; both release code, terms unchecked.
- Which engine first, and does squash/stretch ship to the engine as bone scale, morph targets or not at all in Live mode?
- Corrective shape keys: pose-driven correctives are the only way to recover what twist bones would do, but engines may not support drivers; are they exported, baked into weights, or omitted?

## Implementation status

Landed (`mocap-core`, `mocap-rig` and `mocap-physics`; 132 inline tests):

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
| 6. Limits and cleanup | `cleanup.rs`, `collision.rs` | Clamps every non-root joint to the target's hard and soft limits, then relaxes self-penetration by pushing overlapping collision spheres apart through the solver, with contacts as strict tasks. Propose-and-accept: a pass is kept only if it is no deeper in self- *and* ground penetration, so neither can get worse. On the ground that comes out **absolute**: a legal, grounded pose on a conformant target comes back standing on the floor to within a millimetre - measured **1.17346644e-7 m** over 48 such poses on four conformant fixtures and **exactly 0** on the arms-through-torso fixture with 16 relaxation passes accepted (`RET-2`; `cleanup.rs`, `stage_six_holds_a_grounded_conformant_target_within_a_millimetre_of_the_floor`). Self-penetration keeps the non-increasing rule and no absolute bound, at any figure, because that is the strongest thing the stand-in measure supports (`RIG-8`). Relieves only the depth the retarget added over the source's own, which makes the stage an exact no-op at equal proportions. `collision.rs` derives a `mocap_physics::Body` for an arbitrary target rig, so `metrics::penetration_depth`, `metrics::self_penetration` and `metrics::foot_skate` apply to a character unchanged. Both penetration measures are `mocap_physics::metrics`' (`RET-6`); what is defined here is the derived body and stage 6's overlap machinery. |
| Post-processing | `post.rs` | On the Canonical Rig, once per take: IK re-application with contact locks (a contact that was down is pinned where it was, which is what removes residual skate), temporal cleanup (jitter smoothing, a pop slew-rate limit, limit clamping, ground and self-penetration checks), and the style-dependent deformation channels - axial stretch and squash from root acceleration, the smear vector, and overlap as `deformation::OverlapState` spring-damper offsets. Exactly off at each setting's zero. The style temperature is an argument of `process` rather than a field of `PostOptions` (`DMN-11`, above), re-asserted at the per-call boundary: the channels are exactly zero at `s = 0` on a pass that is styling on the frames either side of it, the contact lock takes the same residual out at `s = 0` as at `s = 1`, and the pass at `s = 0` still changes the pose, because the cleanup is not style. `PostOptions::checks` makes the two penetration *measures* optional and is asserted to cost the output nothing. The IK re-application is **bounded**: a solve whose `strict_max` exceeds `post::MAX_SOLVE_STRICT_ERROR` — which is `pose::CONTACT_ENTER_HEIGHT`, 0.03 m, because step 1's strict tasks are contact tasks and an effector left further from its task than the contact band has not been placed — is refused, the pose restored bitwise to what the step was handed, and `PostReport::solve_refused` records it (`DMN-17`; asserted here with the feet claimed 6 m apart, and on the fixture that found it in [mocap-daemon](../mocap-daemon/SPEC.md), where a stuck contact gate diverged to `strict_max` 5.93 m). |
| Keyframes and layers | `clip.rs` | `Clip::curves` enumerates the root, bone, face and channel curves; `Clip::layers` partitions them into body / hands / face / deformation for the Blender writer. `reduce` keys each curve greedily against the player's own interpolation (lerp, slerp) and settles the result, so the reduction is a fixed point and `Reduced::again` returns it unchanged. |
| Retarget-in | `incoming.rs` | `IkRetargetIn`: a *foreign* skeleton onto the Canonical Rig, the same stages pointed the other way. Reuses `TargetRig`/`automap`/`conformance` (a rig description is direction-agnostic), `rotation::transfer_from_world`, `effectors::effector_tasks`, `hands`, `root::scale_contacts` and `cleanup` unchanged. Two things differ: the rest offsets are applied inverted (`W_t * O_t^-1`), and the proportion ratios are inverted rather than measured (`Scaling::inverse`), because the receiving side is the canonical rig and measuring against it would read 1. `canonicalize` re-expresses the foreign world pose on the canonical rig's indices, and the *bridge* - the canonical rig as a `TargetRig` of itself, restricted to the bones the foreign rig drives - is what makes the folding and every stage below work without a second code path. |
| Seams | `lib.rs` | `RetargetOut`, `Residual`, `NoResidual`, `IkRetarget` wiring stages 1-6, and `Pipeline` running post-processing plus stages 1-6 end to end for both modes. `IkRetarget::retarget_with` puts the residual seam where the spec puts it: after the IK re-solve, before the cleanup. |

Deferred, with the reason:

- **Learned residual stage** (R2ET/MeshRet): licences still unchecked, and it needs paired training data and Rigify meshes that do not exist yet. The `Residual` trait and `NoResidual` are in place so it can be slotted in behind `RetargetOut` without touching the stages above.
- **The export writers themselves** (Blender, glTF): `mocap-io` owns the glTF writer and it is now validated against real Blender. `clip.rs` produces the reduced, layered curves a writer consumes; emitting them is not this crate's job.

### Measurement notes

- The identity verification holds to one `f32` ulp per joint, which is as exact as the representation allows. `Quat::angle_to` cannot *see* that: it is `2 * acos` of an `f32` dot product, which near the identity has a **quantum, not a floor** — its readings are the `f32`-representable dot products and nothing in between. **Measured in this crate** (`RET-9`; `clip.rs`, `the_reduction_still_measures_rotations_below_quat_angle_tos_noise_floor`, re-measured here rather than taken from `CORE-7`): a true separation of **1e-4 rad reads as exactly 0.0**, the first non-zero reading is **6.9053395e-4** — what two rotations one `f32` ulp apart read, and what this spec and `clip.rs` used to call the floor as "~7e-4" — and the next step up is **9.765625e-4**, which is what a true **1e-3 rad** reads. So the house 1e-3 rad tolerance lands inside the first two steps: `angle_to` can neither see a tenth of a millirad nor tell 5e-4 from 7e-4. An `f32`-normalised quaternion's unit error alone also reads as ~2e-4 rad. The identity tests therefore assert `angle_to < 1e-3` (the house tolerance) *and* a `f64`-accumulated angle below 1e-6.
- **Hand proximity: one bound, 5 % of the source's hand-gap-to-arm-span ratio, on the shipped path** (`RET-3`). Measured end to end through `IkRetarget::transfer` *and* `IkRetarget::live`, with the options the pipeline ships (`effectors::transfer_options` / `live_options`, `soft_limit_weight = 0.0`, because clamping to the target's limits is stage 6's job), on a clap clamped onto the canonical rig's **own** limits - the closest clap it can actually hold, a **0.281 m** hand gap, inside `effectors::NEAR` so the proximity rescaling has full weight. The ratio comes back **0.35 %** wide on 0.8x arms, **0.10 %** on 1.3x and exactly 0 on an equal-proportion target, the same in both modes. The condition the figure carries is that stage 6's penetration relaxation accepted no pass, which the test asserts rather than assumes: on 0.5x arms the rescaled clap lands inside the target's torso, three passes are accepted and the ratio goes **88 %** wide with them - the same non-invertible relaxation the clone round trip pays for, and the stage working rather than failing. **The 9.5 % second figure is withdrawn, and it does not reproduce.** It was taken on a 10 cm clap, which puts two joints outside the *source* rig's limits: stage 3 alone reads **38.6 %** there with the stock `SolveOptions::transfer()` weights, and stage 6 then clamps the pose on the target and opens the hands from 0.10 m to **0.27 m** on an equal-proportion target too, so the number measured the pose and not the options. On the legal clap stage 3 reads 0.26 % with the shipped weights and 0.98 % with the stock ones - both inside 5 %, so the bound is not what chooses between them; a four-fold smaller residual and leaving the limits to stage 6 are. `NEAR`/`FAR` stay absolute metres: nothing in this bound needs them proportional, so nothing below moved (the foreign round trip is still 8.4e-4 m / 0.0329 rad with the relaxation off and 0.0335 rad with it on, and the identity is still one `f32` ulp per joint).
- **`fixture::inserted` derives its child lists from its parents** (`RET-7`). It used to shift the old lists, which left the inserted bone's child in two of them - its former parent's and the new bone's - and a bone in two child lists is a hierarchy with two parents, which **Blender's glTF importer rejects outright** (`assert vnodes[child].parent is None`). `CLI-3` found it, because `mocap-cli`'s own `--target` loader re-derives them for that reason; nothing in the retarget noticed, because every stage here reads parents. `inserted` and `without` now share one `derive_children`, and a test asserts the invariant over every rig the module builds - `inserted`, `foreign`, `without`, `with_helper` and the canonical rig itself: each non-root bone appears in exactly one child list, the root in none, and each list is the parent links read the other way round, in index order. **The Blender half of that criterion is not run here and is not claimed.** Nothing in this crate writes glTF - `mocap-io` owns the writer and is the crate validated against real Blender - so an importer check belongs to whichever crate exports a rig built this way, and no Blender import has been run on these fixtures.
- **There is one self-penetration metric in the workspace, and it is `mocap-physics`'** (`RET-6`, on `PHY-3`). `metrics::self_penetration` and `metrics::collidable_pairs` are consumed here; `collision::self_penetration` is now one line onto the first, exactly as `collision::ground_penetration` has always been one line onto `metrics::penetration_depth`, and `collision::collidable_pairs` is a re-export of the second. `collision::TOLERANCE` is `metrics::SELF_PENETRATION_TOLERANCE` rather than a second 1e-4. **The agreement was measured before the local copy was deleted, and it is bit-identical**: over five bodies (`source_body`, an equal-proportion clone, the Mixamo fixture, 1.2x legs, 0.8x arms) and 41 poses each - the rest pose plus 40 in-limit random ones - the two definitions differed by exactly 0.0 m, not merely within a last bit, and produced identical pair sets. (`mocap-physics`' own 1.5e-8 residue against this crate was a difference in how the two *build* the body; measured on the same derived body there is none.) What stayed here is what the metric is not: the derived `Body` for an arbitrary target rig, and stage 6's machinery - `Overlap`, `overlaps`, `relieved`, `source_body` - which needs the separation axis and the two local sphere centres of *every* overlapping pair, not a maximum over depths. That machinery keeps its own pairwise arithmetic, so a test pins the maximum over `overlaps` to the shared metric exactly, on all five bodies. The pair set is a property of the body, not of the rig: the canonical, clone and Mixamo bodies all carry **1263** pairs (the `PHY-1` figure), 1.2x legs 1261 and 0.8x arms 1267, and the in-limit maximum on this crate's own fixture reads **0.13576 m**, which is the figure `mocap-physics` records against it. Cost: the shared metric does its own forward kinematics, so stage 6 pays one extra `fk` per candidate it measures. No figure in this crate moved.
- **The metric is weaker than its figures look, and every penetration claim here rests on it.** `Shape::contact_spheres` samples a capsule only at its two end spheres, so - as `PHY-2` measured - past about 15 degrees of mirrored hip adduction the thigh shafts still cross while the end spheres pass each other and the measure reads **zero** on a pose that visibly interpenetrates. **0.13422 m (and the 0.13576 m on this crate's fixture) is therefore a *floor* on the real overlap of the worst in-limit pose, not a measure of it.** This bears directly on what stage 6 can promise: its propose-and-accept rule compares candidates with this stand-in, so the stage guarantees that *the measured number* does not get worse in either penetration, not that the character does not interpenetrate. A true mesh- or shaft-level measure would be a change in `mocap-physics`, not here. `RET-2`'s absolute bound inherited the same caveat, and `RIG-8` closed its *self* half on that ground among others: a measure that reads zero on a pose that visibly interpenetrates cannot carry a *below-x* promise at all, only a *no-worse-than* one. The **ground** half carries no such caveat and is what landed: the ground measure is `lowest_point` against a plane over the same stand-ins, and a stand-in that under-reads overlap between two shapes does not under-read the height of the lowest of them.
- **D10's other half was aspirational.** The defect was written as a metric both the RL reward and the retargeter's gate would share. The reward half does not exist: `mocap-rl` has no self-penetration reward term, so this consolidation gives the reward nothing it did not have. Its value is that there is one definition and one set of figures, not that a second consumer appeared.
- **A legal pose is not penetration-free — permanently, not pending an item — so stage 6 measures only what the retarget added.** `RIG-8` settled that: 63 of the body's 1326 link pairs overlap in the rest pose (deepest 0.32892 m on this crate's fixture, and the two thighs by 7.82 mm standing still), the collision shapes are soft-tissue envelopes that do not fold, and a legal tuck reads 0.12996 m here. Over in-limit random poses this crate's own source body - the shipped description on the *unscaled* canonical rig, 1.9629 m tall - reads up to 0.136 m of self-penetration, all of it the two sides' thigh and shin capsules crossing - and a floor rather than a measure, for the contact-sphere reason above. (The figure was recorded against "the canonical body", which is a mislabel: the canonical body at the reference 1.741 m subject reads 0.134 m, and `mocap-physics` reproduces both.) That is not the retarget's doing, and `PHY-2` has since settled that it is not the collision shapes' either: the leg capsules are anthropometric, and what admits the crossing is the hips' +/-45 degree adduction limit in the rig description ([mocap-physics](../mocap-physics/SPEC.md), `PHY-7`, and the proposed `RIG-8`). Nothing here can move it. Stage 6 therefore takes the source's own depth as its budget, measured with the same stand-ins on `collision::source_body`, and *self*-penetration is only ever asserted as non-increasing, never as zero. Ground penetration is the one half that also carries an absolute bound, below (`RET-2`): never as zero either, but within a millimetre of the floor on a conformant target handed a grounded pose. At equal proportions the two measurements are identical, which is what keeps the identity exact through stage 6.
- **The 0.053 m of ground penetration at rest is fixed, and grounding is one function in `mocap-physics`** (`PHY-1`, D1). The source body used to stand 0.053 m *inside* the floor in the rest pose, because the foot box reached further below the ankle than the ankle stood above the floor. With the foot and toe boxes `mocap-physics` now ships it reads **exactly 0**, with 1.49e-5 m of clearance under the toe box — grounding the rest pose would *drop* it by that much, which is the residue of eight box corners against `y = 0` rather than a tolerance anyone chose. *Grounded* is one function in the workspace, `mocap_physics::grounding::ground_offset` / `ground`; this crate never carried its own definition and now calls that one, and a test asserts that `source_body`, an equal-proportion target body and the Mixamo fixture body all ground to exactly the offset it returns and that `collision::ground_penetration` is that offset clamped at zero. The absolute gate this makes possible **is** implemented here, and only in its **ground** half: `RET-2` landed as a conformance assertion rather than a runtime one, and the figure is **1.17346644e-7 m** - a tenth of a micrometre, the residue of grounding's forward kinematics against the measure's - over 48 legal, grounded poses on four conformant fixtures (the clone, Mixamo, 1.2x legs, 0.7x arms), and **exactly 0** on the arms-through-torso fixture, which is the case that actually runs the relaxation (16 passes accepted over the four). **A conformance assertion, because of how stage 6 is built**: the stage is a no-op on clean input and it *pins the root* - that is what stops a self-penetration win being paid for by sinking the feet - so it has neither the means nor the licence to lift a pose that arrives sunk. A runtime assert would therefore fire on input stage 6 is not allowed to fix. What such a pose gets instead is the non-increasing rule and `CleanupReport::ground_before`/`ground_after` for the caller to act on, which is asserted too: sunk by the 0.053 m the body stood inside the floor before `PHY-1`, the same poses come back at **0.053000093 m**, over the bound by two orders of magnitude and not rescued, with the non-increasing rule holding (`a_sunk_target_exceeds_the_ground_bound_and_stage_six_does_not_rescue_it`). That is also the evidence that the bound is not vacuous. The **source-budget machinery is untouched and is still the rule**: nothing about the ground bound makes it a fallback. Its self-penetration half is **closed as unreachable** by `RIG-8`, which measured both ways of bounding the hips and took neither: over the whole legal box the measure reads **0.17220 m** on the canonical body and **0.19142 m** on this crate's fixture, carried by a torso or head box against a thigh capsule, and one named legal pose with no adduction in it — spine +45°, chest +35°, hips −125°, knees +150°, a knees-to-chest tuck — reads **0.11526 m** / **0.12996 m**. A self gate that admitted that pose would have to sit above 0.19142 m, which excludes nothing it would be raised to catch. The **8.5 mm** adjacent-finger figure `PHY-2` offered as the bound is not a floor either: it was the residual of a 30 % slice of the box with the hips bounded, and the bound is not being taken.
- **Stage 6 pins the root.** Without it, the arms-through-torso fixture buys 14.6 mm of self-penetration relief (79.6 mm down to 65.0 mm) with 8.9 mm of extra ground penetration from zero, and the accept test throws the whole pass away — the stage then returns having accepted no pass at all. `cleanup::transfer_options` therefore raises `root_prior_weight`: stage 6 untangles limbs, it does not move the body. Re-measured for `PHY-1` with the root prior back at the solver's own 0.01; it read 15 mm for 7 mm before, on a body that already stood 4.7 cm inside the floor.
- **The Canonical → proportioned clone → Canonical round trip (two retarget-*outs*) is 1e-3 m / 1e-3 rad with stage 6's penetration relaxation off, and 0.065 rad with it on.** The relaxation is not invertible by design: a 1.2x-leg character carries proportionally fatter capsules, so its legs genuinely overlap more than the source's, and relieving that is the stage working. Both numbers are asserted, so neither can drift unnoticed.
- **The foreign round trip is 0.033 rad, against the proportioned clone's 1e-3 rad, and the difference is stage 3.** `foreign → Canonical → foreign` over 20 poses on the fixture above holds the root to **8.4e-4 m** and the worst joint to **0.0329 rad** (a clavicle) with stage 6's relaxation off; **0.0335 rad** (a thigh) with it on and 16 passes accepted, so the relaxation — which costs the clone round trip 1e-3 → 0.065 rad — costs this one almost nothing, because stage 3's own loss already dominates. Both figures are asserted. What a foreign skeleton loses that a proportioned clone does not:
  - **The effector re-solve is not invertible.** Stage 3 rescales a limb about its root with one ratio per group and blends that with a pair-midpoint proximity rescaling. On a proportioned clone every ratio is 1, every task is already satisfied and both solves are no-ops, which is why that round trip reads 1e-3 rad. On 0.85× arms the rescaled track is *not* the chain that produced the foreign pose, so the solve trades joint angles against reach, and the trip back trades them again. Mapping in alone already shows it: the mapped bones come in within **0.08 rad** of the source's own orientation (worst on the forearms of the short arms) and the root within **3.5 mm** of the leg-ratio scaling, both asserted. That is the stage doing its job, not drift.
  - **The proximity blend reads absolute metres.** `effectors::NEAR`/`FAR` are 0.3 m and 0.8 m of source hand gap, so a rig with different arms reads a different blend weight on the way in than on the way out. There is no scale at which both directions agree.
  - **An undriven bone's rotation is dropped.** Helper bones are never driven, in either direction, so the fixture's extra neck segment comes back at rest and the 0.3 rad it carried lands in the head's local rotation; the head's *world* orientation round-trips at exactly 0 rad, which is what the mapping promises and all that it promises. Measured and asserted. Note also that "never driven" is true of stage 1 only: the whole-body solve below it actuates every joint of the rig, and it nudges the helper by up to **4.7 mrad**.
  - **The face has no inverse.** `FaceMap` is a weighted sum onto a character's shapes; retarget-in carries ARKit-52 weights through unchanged and does not map a foreign shape-key set back at all.
- **Retarget-in's identity is as exact as retarget-out's, with one asterisk on the root.** On a canonical-spec source with equal proportions (the identity rig, the Mixamo clone and the scrambled clone) every rotation comes back inside one `f32` ulp, asserted the same way as the out direction's, and stage 6 is a no-op. The pelvis, though, lands **9.9e-8 m** off rather than bit-identically (re-measured under
`RET-10`; the **7e-9 m** this line used to quote is the first pose's figure, not the worst over
the ten the test runs): `canonicalize` renormalises every rotation it carries across, so stage 3's orientation goals differ in the last bits from the world rotations stage 1 produced and the solve makes a correspondingly tiny correction. The inverted ratios are not the cause - at equal proportions each one is exactly 1.0, bit for bit.
- **Chain folding agrees with `mocap-io`'s BVH importer on both of its cases, with two differences in what absence means.** An extra undriven segment leaves the incoming motion unchanged (1e-4 rad per joint, against the importer's 1e-4 m mean joint distance), and a source missing `upper_chest` and both toes folds the gap into its neighbours: the gap bone is left at rest and the bend it would have carried shows up in the bone below it, which is what the importer does too. The two differences are deliberate and are findings rather than bugs: (1) the importer *omits* an unmapped bone from its observation, and a `Pose` cannot omit a bone, so `incoming` emits it at rest with **confidence 0** — retarget-out's 1 for an undriven bone is the opposite case, a bone that needs no data; (2) when the toes are missing the importer orients the foot from the BVH `End Site`, and a rig description carries no end site, so the canonical toe simply stays at rest.
- **`RET-10` re-measured the figures the index change could have moved, and it moved none of
  them.** With `joint_index`'s scan replaced by `Rig::index` on reindexed rigs: the foreign round
  trip still holds the root to **8.4274815e-4 m** and the worst joint to **0.032871526 rad**
  (`clavicle_r`) with the relaxation off, and **0.03351086 rad** (`thigh_l`) with it on and 16
  passes accepted. Retarget-out's identity reads `angle_to` **exactly 0.0** on every mapped joint
  and a worst f64 angle of **2.6e-7 rad**; retarget-in's reads the one-ulp step
  **6.9053395e-4** on `angle_to` and **5.5e-7 rad** on the f64 angle, both inside the house
  tolerances. The canonical → 1.2×-leg clone → canonical baseline reads **2.1e-7 m /
  9.765625e-4 rad** off and **0.0641 rad** with the relaxation on (3 passes). The conformance
  refusals are unchanged: a stale table answered `None` where a live one answers an index, and
  every refusal in this crate is driven by a *name the target does not have*, which both answers
  the same way.
- **No real foreign skeleton has been through retarget-in.** Every source in these tests is `fixture::foreign` or another clone of `Rig::canonical()`, hand-built from `data/naming.toml` and the canonical rig: the naming is right, the chain counts and proportions are right, and nothing about a file written by another tool has been exercised. `mocap-io`'s BVH importer remains the only path in the workspace that has read a skeleton it did not generate, and the two implementations are still separate (see `mocap-io/SPEC.md`); whether this one subsumes it is unanswered.
- **Keyframe reduction cannot be measured through `Quat::angle_to`** for the same reason as the identity test, and here it matters more: a 1e-3 rad key tolerance sits inside that quantum's first two steps (0, 6.9053395e-4, 9.765625e-4), so a reduction measured through `angle_to` would read "exact" for frames a millirad out and drop them. `clip::angle` accumulates in `f64` instead, which is the whole reason it exists and what makes `ReduceOptions::lossless()` genuinely lossless. The measurement is asserted exactly, so a change in it is a named failure rather than a drifting adjective.
- **The conformance report carries the rig's channel verdict, and refuses on it** (`RET-8`). `Report::channels` is still the target's declared channel names, and `Report::channel_support` is now `mocap_rig::deformation::channel_support(canonical, target)` beside it: the canonical rig owns the stretch ranges and the shape-name list (`RIG-4`), so it owns the comparison and this crate reports its verdict rather than restating it. `Report::is_conformant` takes the three **faults** from it — a channel the canonical rig does not define, a range wider than the canonical channel's, and a `shape` channel outside the shape-name list — so `TargetRig::new` refuses such a target with `NotConformant`, and `Report::describe` carries `ChannelSupport::describe`'s lines plus a count of what is declared, supported and unsupported.
  - **An *unsupported* channel is not a fault and never refuses anything.** A canonical channel the target does not declare, and a target range narrower than the canonical one, are the two things a character is free to do, and the rig spec is explicit about it; conflating them with *out of range* would refuse every character that ships fewer than all 28 channels. Both halves are asserted: a target declaring 2 of the 28 is conformant and loads, and a target whose `stretch_torso` asks for `[-0.3, 0.9]` is refused with `channel stretch_torso: range [-0.3, 0.9] is wider than the canonical one` in the message.
  - **The out-of-range case is reachable only by a hand-built `Rig`**, because `Rig::from_toml` already refuses a description wider than the bone group it drives and target descriptions load through the same loader. The report is the second line of defence for a rig this crate's own `target::build` or a future caller assembles in memory, which is why the fixture (`fixture::with_channel_range`) builds one by hand.
  - **No character has ever consumed the channel ranges, and this changes nothing about that.** The addon cannot declare channel support at all (`ADD-2`), no engine has been tested with non-uniform bone scale, and every target in these tests is a clone of `Rig::canonical()` — no real foreign skeleton has been through this path, in either direction. What is new is that a verdict that existed and was never read now has a consumer.
  - The baseline version the rest-deviation check is measured against is the one the shipped data records: **5.2.2 LTS**, from `rest_pose.toml`. This spec said `5.2.3`, which was never an extraction version (`RIG-7` corrected the same drift in `mocap-rig`); the claim now runs through `Rig::canonical()` and this file in `the_rest_pose_the_report_deviates_from_is_the_version_the_spec_names`, compared exactly rather than by series.
- **The reduction is a fixed point, not a projection of the reconstruction.** A forward greedy fit is not minimal on its own - the deviation of a chord is not monotonic in its end, and on the test take the greedy pass keeps a bone key at frame 43 whose neighbours at 30 and 54 fit it perfectly - so `reduce` settles its output. Re-reducing the *reconstruction* legitimately lands on different keys, because the reconstruction is smoother than the take; both facts are tested.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `RET-4` | **The learned residual stage** (R2ET/MeshRet-style). The `Residual` seam and `NoResidual` are in place. | Licences checked; paired data generated from Rigify characters with meshes; it ships only if it beats IK-only on penetration, contact error, skate and hand proximity with no regression in the bone-length and limit invariants. | corpus, licences | P4 |
| `RET-5` | **Corrective shape keys**, the only way to recover what twist bones would do. | Decided: exported, baked into weights, or omitted — with the engine-support answer that drives it. [`DEC-30`](../../docs/adr/dec-30-target-engine.md) defers that answer, so this is the item it costs most: corrective shapes are the only way to recover what twist bones would do, which means the rig's central concession to engines has no recovery path until an engine is named. | [`DEC-30`](../../docs/adr/dec-30-target-engine.md) | P4 |
