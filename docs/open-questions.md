# 09 Open Questions

Status: draft · Owner: freya · Last revised: 2026-12-05

Consolidated list; each item links to the spec that owns it. Move answers into the owning spec and delete from here.

## Known defects

Found while implementing, **not yet fixed**. Each one has its measurement and its reasoning in
the owning crate's SPEC or in the test that pins it; this list is the index, not the detail.
Several are decisions rather than bugs: they need the owner to say what the behaviour should
be.

| # | Defect | Where it is measured | Decision needed |
| --- | --- | --- | --- |
| D1 | **The physical body penetrates the floor.** The foot capsule's radius exceeds the ankle's height in `crates/mocap-physics/data/body.toml`, so a rig-grounded pose describes a body standing inside the ground plane. Measured independently twice: `mocap-retarget` reads 0.053 m at rest, and `mocap-rl` reads 6.2 cm on a clip grounded on the rig — which was charging the oracle policy about 6 cm of tracking error every frame until `clips` grounded to the collision spheres instead. Highest-confidence defect found. | [mocap-retarget](../crates/mocap-retarget/SPEC.md) (measurement notes), [mocap-rl](../crates/mocap-rl/SPEC.md) (`clips::grounded_rest`) | Shrink the foot capsule, raise the ankle, or define "grounded" as sphere-grounded everywhere and fix the two consumers. The body description is data, so it is a one-file change — but it moves every number measured against it. |
| D2 | **A legal canonical pose is not penetration-free.** Over in-limit random poses the canonical body reads up to 0.136 m of self-penetration, all of it the two sides' thigh and shin capsules crossing when the legs cross. Nothing in the retarget causes it. | [mocap-retarget](../crates/mocap-retarget/SPEC.md) | Either the collision shapes are too fat for the limits, or the limits allow poses the shapes cannot hold. Until it is decided, stage 6 can only assert penetration is *non-increasing*, never zero, and no absolute penetration gate is meaningful. |
| D3 | **The foot-lock release gate is effectively inverted.** Once a lock is taken, `ContactState` measures release speed on the *solved* pivots — which `locked_ankle` places, not the measurement. A 5 mm vertical bob re-solves the pinned leg, swings the heel ~3.6 cm for one frame, reads as ~1.1 m/s and breaks all four locks; a 3 cm horizontal slide in one frame, which is exactly what the gate exists to catch, breaks none. | `mocap-rig`, `canonical.rs`, `a_held_lock_releases_on_the_speed_of_the_solved_pivots_not_the_measurement` | Release should be gated on the *measured* pivots, not the solved ones. Owner call on whether the measured track is always available in Live. |
| D4 | **`limits::compose`/`decompose` are not inverses outside the π-ball**, and some hard-limit boxes have corners past it (the shoulder's, `x ∈ [-60°, 170°]` with `z ∈ ±90°`). `Limits::clamp` composes through the same path, so for those joints it is **not a projection into the limit box**. The round trip there is wrong by radians, not milliradians. | `mocap-rig`, `limits.rs`; pinned from the consumer side in `mocap-rl` `action.rs`, `the_round_trip_at_the_full_limits_is_wrong_by_radians_on_the_shoulder`, and noted in [mocap-physics](../crates/mocap-physics/SPEC.md) | Either a swing parameterisation without the π singularity, or limit boxes that fit inside the ball. Both are breaking changes: `mocap-rl` carries rotations as quaternions in the observation specifically to route around this. |
| D5 | **Transfer and Live disagree on when a foot is planted.** Transfer's `plan_contacts` enters contact at `release_height` (6 cm); the Live detector uses `contact_height` (3 cm). The same clip is therefore planted for different intervals in the two modes, which widens the Live-gap metric that [modes](modes.md) gates on — for a reason that has nothing to do with the model tier. | `mocap-rig`, `canonical.rs` (`CanonicalOptions`) | One threshold, or a documented reason for two. Cheap to fix, and it should be fixed before any Live-gap number is quoted. |
| D6 | **The Take container has no checksum.** CBOR framing and the length prefixes catch most damage, but about 6 % of single-byte flips in the corruption sweep decode to a well-formed frame with different numbers in it. | [mocap-io](../crates/mocap-io/SPEC.md) | A per-chunk digest needs a field the format does not have, so it is a container-version bump. The corruption rate is pinned by a test so adding one shows up as a change. |
| D7 | **The exported `.glb` declares a skin no node references.** A glTF skin is reachable only from a node carrying both `mesh` and `skin`, and the face placeholder carries neither, so Blender has nothing to bind and invents a placeholder mesh object of its own. Bones and animation are unaffected. | [mocap-io](../crates/mocap-io/SPEC.md) | Bind the skin to a real placeholder mesh, or drop `skins[0]` as dead weight. An engine expecting a skinned mesh will not find one either way. |
| D8 | **Noise-profile units are inconsistent across the seam.** `mocap-vision` writes `units = "metres"`, with `bias` as a translation and `jitter_std` as a position standard deviation. `mocap-rl` parses the same file shape with `toml` directly — it may not depend on an extraction crate — and reads those numbers as **radians**, because a Motion Intent is made of rotations. The layout is shared; the unit is not, so a profile built from measured position error is not directly meaningful to the policy. | [mocap-vision](../crates/mocap-vision/SPEC.md) (format), [mocap-rl](../crates/mocap-rl/SPEC.md) (`noise`) | A rotation-unit variant of the format, owned by `mocap-vision`. Nothing is measured yet, so this is cheap to settle now and expensive once profiles exist. |
| D9 | **No policy can fall on `KinematicBackend`.** It resolves ground contact by lifting the whole body out of the plane, so the root cannot sink however the legs fold, and nothing rotates the free base, so the root cannot tilt. Both `FallOptions` criteria are out of reach and `Evaluation::fall_rate` is structurally unreachable; a saturated policy fails on tracking error instead, every time. | [mocap-rl](../crates/mocap-rl/SPEC.md), [mocap-physics](../crates/mocap-physics/SPEC.md) | Nothing to decide — it is a consequence of having no solver. Recorded so that a `fall_rate` of zero is never read as a result. |
| D10 | **`mocap-physics` has no self-penetration metric**; `metrics::penetration_depth` is ground-only. `mocap-retarget` defines `collision::self_penetration` locally, over the same `Shape::contact_spheres` stand-ins. | [mocap-retarget](../crates/mocap-retarget/SPEC.md) (deferred items) | Promote it into `mocap-physics::metrics`, next to the body it measures, so the retargeter and the RL reward share one definition. Proposed, not done; it is a change to another crate. |
| D11 | **Fused Live export is blocked.** `mocap export` can only round-trip a checkpoint through the training backend, so nothing is folded and nothing is quantised; the metadata says `fused = false`, `precision = f32`. `Export::validate` refuses an unfused Live artefact and the CLI exits 3 up front rather than shipping a mislabelled one. | [mocap-cli](../crates/mocap-cli/SPEC.md), [mocap-train](../crates/mocap-train/SPEC.md) | Needs `BurnTrainer::export_weights() -> FoldedWeights` in [mocap-burn](../crates/mocap-burn/SPEC.md), which owns re-parameterisation. |
| D12 | **No dataset reader is validated against real data.** All seven are tested only against hand-written fixtures reproducing the documented layout. **MPII** is the highest risk: the distribution is a MATLAB `.mat` struct that is not read at all, and the module parses the JSON conversion the prototype consumed, so a different conversion will not parse. **COCO-WholeBody**'s 133-point order (body 17, foot 6, face 68, left hand 21, right hand 21) is assumed, and nothing in the file states it, so a differently ordered file parses and is **silently wrong**. CelebA's column counts are validated, its column names are not. | [mocap-data](../crates/mocap-data/SPEC.md) | Nothing to decide; it is the first thing to check when a corpus arrives. The silent-wrongness case is the one to build a guard for. |

## Product
- Live mode: confirm reference machine, whether the 20 % cap covers GPU and CPU, latency target and allowed lookahead. (modes) — now blocking: without a reference machine `mocap bench --mode live` can only return *undecided*.
- Camera hardware: webcams, phones, depth cameras, RGB only? (mocap-vision)
- Which game engine first and which delivery path (plugin stream vs glTF/FBX clips)? (modes, mocap-retarget)

## Architecture
- One daemon process or separate extraction/mapper processes by default? (architecture)
- Async runtime vs threads + channels. (architecture)
- Interchange wire encoding (capnp/flatbuffers vs serde-based); latents inline or side channel; calibration in or out of the stream. (mocap-core)
- `ServerMessage::Refused` carries free text only, so a client can classify a refusal only by matching on its wording. A `RefusalKind` discriminant belongs beside `reason` in `mocap-core`'s protocol. (mocap-daemon, mocap-core)
- Remote daemon support and its security implications. (blender addon)

## ML / extraction
- Live backbone bake-off result (DINOv3 ViT-S/16 vs DINOv3 ConvNeXt vs DINOv2 vs controls); wgpu attention efficiency; licences of DINOv3, Sapiens, ViTPose and SMPL-X. (mocap-vision)
- Appearance embedding for cross-view association: train or reuse. (mocap-vision)
- Can Burn wgpu cover needed ops (deformable attention etc.) at acceptable speed? (mocap-burn/data/train, roadmap) — unanswerable here: no Vulkan ICD, so `wgpu` cannot be instantiated at all.
- Backbone weight conversion path (safetensors vs ONNX). (mocap-burn/data/train)
- Whether the legacy recipe localised only because of its pretrained backbone and lr 0.1. (mocap-burn)
- Where the keypoint-flip index maps belong: per dataset in `mocap-data`, or with the topologies in `mocap-vision`. (mocap-data)

## Rig / retargeting
- Baseline version-bump handling (pinned to Blender 5.2.3); toe-less profile; finger synergy model; non-uniform bone scale support in target engines and the Live deformation subset; channel limits and shape names. (mocap-rig)
- Learned retarget residual: worth it in Live, licences of R2ET/MeshRet. (mocap-retarget)
- Corrective shapes on targets, since twist/helper bones are excluded. (mocap-retarget)
- Retarget-**in** from a foreign skeleton is unimplemented; only retarget-out exists, and the round trip is canonical → proportioned clone → canonical, which is two retarget-*outs*. (mocap-retarget)
- Does the Blender writer key the Rigify-generated control rig or the underlying bones? (blender addon)
- Minimum supported Blender version: the addon manifest pins 5.2.3 and the Blender at hand is 5.2.2, which is why the headless session test skips. (blender addon)

## Physics / RL / style
- Single generalist policy vs skill library. (mocap-physics/rl)
- Rapier viability for RL at CPU scale vs starting GPU sim earlier. (mocap-physics/rl, roadmap) — unanswerable until the dependency can be fetched at all.
- Hand simulation approach (face is kinematic). (mocap-physics/rl)
- Where the motion prior sits (policy input vs pre-processor); the VQVAE itself is planned in `mocap-nn`, and the observation's `latent` slot is already reserved so adding it is not a layout change. (mocap-physics/rl, mocap-nn)
- Is the de Leva adult-male table enough, scaled by height and mass, or is a second shipped body needed? (mocap-physics)
- Should collision shapes be fitted to the character mesh rather than to bone length? (mocap-physics) — bears on D1 and D2.
- Style data sources, text encoder choice, camera provision in live mode, causal vs lookahead staging. (mocap-style/retarget)
- Which guarantees hold at `s = 1` (current direction: simulated body stays valid; stylisation confined to pre-processing and deformation). (mocap-style/retarget)

## Legal / licensing
- Repo is GPL-3.0. Check compatibility of ported code: ultralytics-derived layers (AGPL-3.0), SAM, Wise-IoU, ICP snippet, FACER and SPIGA references. (mocap-burn/data/train, roadmap)
- Dataset licences (WIDER Face, CelebA, COCO, HAKE, MPII, WFLW are subject to research/non-commercial terms in several cases) and mocap corpora (AMASS-like) for RL training. (mocap-burn/data/train, mocap-physics/rl)
- SMPL-X licence for training, fitting and shipping weights. The verified name-and-tree mapping table in `mocap_vision::smplx` reads no model, mesh or parameter file and does **not** settle it. (mocap-vision)

## Tooling / distribution
- Daemon binary distribution for the Blender addon. (blender addon)
- Whether to keep MLflow-compatible tracking. (mocap-burn/data/train) — `metrics.csv` is deliberately a shape an exporter could target without the question being answered.
- `S3Store`: endpoint, addressing style and credentials. The conformance transcript is ready for it. (mocap-data)
- When to retire `legacy/`. (roadmap)

## Resolved by the work just landed
Moved here rather than deleted, because other specs refer to them.

- **PD targets vs torques as the default action** — **decided: PD target**, normalised to the joint's hard limit, which makes the action space a bounded box and an out-of-limit target unrepresentable. Direct torque is not the default. ([mocap-physics](../crates/mocap-physics/SPEC.md))
- **Where the Burn seam lives** — **decided: a neutral `mocap-nn` crate.** The mapper side needs the same framework as extraction and may not depend on an extraction crate, so the device seam, conversions, generic blocks, SAM, MLP/ActorCritic, PPO, running normalisation and checkpoint framing moved out of `mocap-burn`. `tools/check_deps.py` enforces that only `mocap-nn` and `mocap-burn` may name `burn` directly. ([mocap-nn](../crates/mocap-nn/SPEC.md), [architecture](architecture.md))
- **The detector's output scale** — resolved by `BoxParam::CenterSize`, with an overfit test to prove localisation is reachable. What remains unproven is real-data localisation. ([mocap-burn](../crates/mocap-burn/SPEC.md), [roadmap](roadmap.md))
- **SMPL-X ↔ Canonical Rig topology** — verified as a bijection and a kinematic-tree isomorphism, with the two traps recorded (it is not the identity permutation, and the foot names collide misleadingly). ([mocap-vision](../crates/mocap-vision/SPEC.md))
