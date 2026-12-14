# 09 Open Questions

Status: draft · Owner: freya · Last revised: 2026-12-08

Consolidated list; each item links to the spec that owns it. Move answers into the owning spec and delete from here.

**Most of what follows is a decision, not a bug.** The [integration plan](integration-plan.md)
phase P0 turns the defects and the blocking questions below into eleven numbered decisions
(`DEC-1`…`DEC-11`), each with a recommendation and the consequence of taking it; `DEC-12`…`DEC-14`
were added later, by work that ran into them, and every
component's SPEC now carries a **Missing work** table whose items cite them. Nothing in phase P1
can start until these are settled, because P1 re-measures against them.

| Decision | Settles | Owning spec |
| --- | --- | --- |
| `DEC-1` | D1, the body standing inside the floor | [mocap-physics](../crates/mocap-physics/SPEC.md) (`PHY-1`) |
| `DEC-2` | D2 — **taken and closed**: neither shapes nor limits can fix it. `PHY-2` measured the recommendation unreachable; `RIG-8` then measured that the legs were never the worst case and that no absolute gate is meaningful at any bound. | [mocap-physics](../crates/mocap-physics/SPEC.md), [mocap-rig](../crates/mocap-rig/SPEC.md) — both landed |
| `DEC-3` | D3 — **taken, and it needed a third option**: the measured pivots do not exist in Live, so "measured else solved" would have pinned Live to the fallback. An *anchored* tier sits between them. | [mocap-rig](../crates/mocap-rig/SPEC.md) (`RIG-1`, landed) |
| `DEC-4` | D4 — **taken and complete**: the projection landed (`RIG-2`) and the parameterisation followed (`PHY-8`). The premise was wrong — `clamp` was already a projection — and the real fix exposed a checkpoint hash that did not cover the mapping. | [mocap-rig](../crates/mocap-rig/SPEC.md), [mocap-physics](../crates/mocap-physics/SPEC.md) — both landed |
| `DEC-5` | D5 — **taken**: one hysteresis band, and `RIG-3` found the real defect was a stateless Transfer pass plus a speed term D5 never mentioned | [mocap-core](../crates/mocap-core/README.md) (`CORE-3`), [mocap-rig](../crates/mocap-rig/SPEC.md) (`RIG-3`) — both landed |
| `DEC-6` | D8, noise-profile units | [mocap-vision](../crates/mocap-vision/SPEC.md) (`VIS-3`) |
| `DEC-7` | the wire encoding | [mocap-core](../crates/mocap-core/README.md) (`CORE-2`) |
| `DEC-8` | refusals carrying free text only | [mocap-core](../crates/mocap-core/README.md) (`CORE-1`) |
| `DEC-9` | the process model and the async-runtime choice | [architecture](architecture.md), [mocap-daemon](../crates/mocap-daemon/SPEC.md) (`DMN-3`) |
| `DEC-10` | the minimum supported Blender version — **taken**: 5.2.2, the version the baseline was measured on | [blender addon](../addons/blender/SPEC.md) (`ADD-1`, landed) |
| `DEC-11` | the reference machine for a Live verdict | [modes](modes.md), [mocap-cli](../crates/mocap-cli/SPEC.md) (`CLI-2`) |
| `DEC-12` | **the two misplaced contact slots** — `RL-12` measured that a capsule's contact spheres sit at its bone's head *and tail*, so a kneeling leg rests on the **thigh's** distal sphere (r = 0.09038955 m) while `shin_l/r` is the only knee slot, 0.03398815 m up; and a hand rests on `middle_3_l`, not the `hand_l` palm, 0.080141 m up. There is **no knee height at which both the slot and the capsule are legal**. Recommendation: **fix the slots**. It is correct, it is a slot change at unchanged width, and it bumps `OBS_SCHEMA` 2 → 3, which **invalidates every checkpoint** — free today, because there is no corpus and no trained policy, and expensive the moment there is one. Rejected alternatives, both measured: shrinking the thigh capsule is anatomically wrong, since a kneeling human's lowest point *is* the distal femur; widening the contact band changes `mocap-core`'s number for every foot in the workspace to buy 4 mm | [mocap-rl](../crates/mocap-rl/SPEC.md) (`RL-12`) |
| `DEC-13` | **which bones of a Rigify rig mocap should drive** — control bones, the underlying deform bones, or both. This was `ADD-6` from the start and `ADD-12` has made it bite: a session can now drive its **own** armature over the socket while the applier and the bake writer still index by the canonical name list, so `ADD-10` cannot be wired until this is answered. Recommendation unchanged from `ADD-6`'s own row: deform bones as the contract, with an optional pass onto the FK controls so animators can refine | [blender addon](../addons/blender/SPEC.md) (`ADD-6`, `ADD-10`) |
| `DEC-14` | **an inline armature versus a path in `SessionOptions::target`** — `CORE-13` is **implemented inline and the ruling was taken without an owner**, so this records it rather than asks it. The argument: a path assumes the daemon shares a filesystem with the client, which nothing else in this protocol assumes. Measured: 6,709 bytes of CBOR for a 55-bone armature, 6,800 for the whole `CreateSession`, which is 0.65 of one reference frame and sent once per session. `CORE-4`'s inline budget deliberately does **not** extend to it — that caps latents because a latent rides in every frame — so no cap is declared, and an armature in a per-frame message would reopen it. Overturn this and the wire format changes; it is cheap now and expensive once a client outside this repository speaks it | [mocap-core](../crates/mocap-core/README.md) (`CORE-13`) |

D6, D7, D10, D11 and D12 were not decisions — they are work with an owner and an acceptance
criterion: `IO-1`, `IO-2`, `PHY-3`, `BURN-1` and `DATA-2` respectively. D9 is a consequence of
having no solver and is recorded so a `fall_rate` of zero is never read as a result; `RL-8` makes
it report as unavailable rather than as zero.

## Known defects

Found while implementing, **not yet fixed**. Each one has its measurement and its reasoning in
the owning crate's SPEC or in the test that pins it; this list is the index, not the detail.
Several are decisions rather than bugs: they need the owner to say what the behaviour should
be.

| # | Defect | Where it is measured | Decision needed |
| --- | --- | --- | --- |
| D9 | **No policy can fall on `KinematicBackend`.** It resolves ground contact by lifting the whole body out of the plane, so the root cannot sink however the legs fold, and nothing rotates the free base, so the root cannot tilt. Both `FallOptions` criteria are out of reach and `Evaluation::fall_rate` is structurally unreachable; a saturated policy fails on tracking error instead, every time. | [mocap-rl](../crates/mocap-rl/SPEC.md), [mocap-physics](../crates/mocap-physics/SPEC.md) | Nothing to decide — it is a consequence of having no solver. Recorded so that a `fall_rate` of zero is never read as a result. |
| D12 | **No dataset reader is validated against real data.** All seven are tested only against hand-written fixtures. `DATA-2` has since built the arrival guards, and narrowed the defect: because 17, 6 and 68 are unique slice lengths, the pre-existing length check already refused every COCO-WholeBody part swap **except left/right hand**, so silent wrongness was confined to the hands and to intra-slice order — not the whole file. A declared layout plus box-containment now catches the hand swap; what remains undetectable is a permutation inside a slice, a part whose `*_valid` is clear, and a reordering that moves the boxes with the points. MPII is **decided**: the `.mat` is refused by byte signature rather than parsed, because v5 data elements are zlib-compressed and v7.3 is HDF5, and this crate has a dependency for neither — the refusal names the exact JSON conversion it expects. CelebA now validates column names and refuses the aligned landmark list by name. | [mocap-data](../crates/mocap-data/SPEC.md) | Nothing to decide. The readers are still unvalidated: the guards make a wrong file fail loudly and validate nothing. |

## Product
- Live mode: confirm reference machine, whether the 20 % cap covers GPU and CPU, latency target and allowed lookahead. (modes) — now blocking: without a reference machine `mocap bench --mode live` can only return *undecided*.
- Camera hardware: webcams, phones, depth cameras, RGB only? (mocap-vision)
- Which game engine first and which delivery path (plugin stream vs glTF/FBX clips)? (modes, mocap-retarget)

## Architecture
- One daemon process or separate extraction/mapper processes by default? (architecture)
- Async runtime vs threads + channels. (architecture)
- ~~Interchange wire encoding; latents inline or side channel; calibration in or out of the stream~~ — **all three decided** (`CORE-2`/`CORE-4`/`CORE-5`): CBOR, because a pure-Python client is a first-class consumer and a zero-copy schema would discard a working hand-written decoder for an unmeasured gain (reference frame **10 399 bytes**, 39 µs encode / 59 µs decode, ~0.6 % of one core at 60 fps); latents **inline** with a 256-value-per-subject budget enforced by refusing the frame, never truncating; calibration **referenced** — and the reference already existed as `camera_id`, so no new field was added. (mocap-core)
- ~~`ServerMessage::Refused` carries free text only, so a client can classify a refusal only by matching on its wording~~ — **landed** (`CORE-1`, `DMN-2`, `DMN-16`): `RefusalKind` sits beside `reason` in `mocap_core::protocol`, including `Undecodable` for a message the daemon cannot decode. (mocap-daemon, mocap-core)
- Remote daemon support and its security implications. (blender addon)

## ML / extraction
- Live backbone bake-off result (DINOv3 ViT-S/16 vs DINOv3 ConvNeXt vs DINOv2 vs controls); wgpu attention efficiency; licences of DINOv3, Sapiens, ViTPose and SMPL-X. (mocap-vision)
- Appearance embedding for cross-view association: train or reuse. (mocap-vision)
- Can Burn wgpu cover needed ops (deformable attention etc.) at acceptable speed? (mocap-burn/data/train, roadmap) — unanswerable here: the Vulkan **loader** is missing (`libvulkan.so.1` absent, and `libEGL.so.1` too, so the GL path fails identically) — the Intel ICD manifests and Mesa driver libs *are* present and a render node exists, so the earlier "no Vulkan ICD" wording was wrong; measured by `NN-2`'s smoke check, which reports 0 adapters over `Backends(VULKAN | GL)`, so `wgpu` cannot be instantiated at all.
- Backbone weight conversion path (safetensors vs ONNX). (mocap-burn/data/train)
- Whether the legacy recipe localised only because of its pretrained backbone and lr 0.1. (mocap-burn)
- Where the keypoint-flip index maps belong: per dataset in `mocap-data`, or with the topologies in `mocap-vision`. (mocap-data)

## Rig / retargeting
- ~~Baseline version-bump handling; toe-less profile; channel limits and shape names~~ — **all three landed** (`RIG-7`, `RIG-5`, `RIG-4`). The pin is **5.2.2**, not 5.2.3: the old test compared only the version *series*, which is exactly what let the third digit drift, and one claim now runs through all three shipped files exactly. Still open: the finger synergy model (`RIG-6`, data-gated) and whether target engines accept non-uniform bone scale — **no engine has been tested at all**. (mocap-rig)
- Learned retarget residual: worth it in Live, licences of R2ET/MeshRet. (mocap-retarget)
- Corrective shapes on targets, since twist/helper bones are excluded. (mocap-retarget)
- ~~Retarget-**in** from a foreign skeleton is unimplemented; only retarget-out exists~~ — **landed** (`RET-1`, `incoming.rs`). What is still true is narrower: no *real* foreign skeleton has been through it, every source in its tests being `fixture::foreign` or another clone of `Rig::canonical()`. (mocap-retarget)
- Does the Blender writer key the Rigify-generated control rig or the underlying bones? (blender addon)
- ~~Minimum supported Blender version~~ — **decided** (DEC-10, `ADD-1`): the manifest pins **5.2.2**, the version the shipped baseline was extracted from. A later item (`CLI-3`) caught an error in `ADD-1`'s reasoning: the Blender installed here is **5.2.3 LTS**, not 5.2.2, so the re-extraction ran on 5.2.3 and its byte-identical result is the **stronger** finding — the Rigify meta-rig is stable across 5.2.2 → 5.2.3, which is what `RIG-7` wanted to know. The pin stays at the extraction version so a user on 5.2.2 is not told to upgrade for a baseline their own Blender produced; the caveat is that 5.2.2 has never *hosted* the addon. A test now fails if the manifest's minimum excludes the version `rest_pose.toml` records, so raising the pin requires a re-extraction rather than a string edit. `crates/mocap-rig`'s SPEC, `canonical_rig.toml`, `mocap-retarget`'s SPEC and this repo's other 5.2.3 mentions are **`RIG-7`**'s to correct.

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
- ~~Whether to keep MLflow-compatible tracking~~ — **decided** (`TRAIN-4`): plain metric files only, no tracking dependency. There is nothing to query (every metric is stub output from unit tests), a tracking client is a run-time failure mode in a crate whose design is seams exercisable on a CPU with no services, and `fit` must not be able to fail because a server is down. The long shape already *is* the interchange format — one row is exactly one `log_metric(key, value, step)` — so a would-be MLflow user writes an exporter against the documented shape and cannot break a run by failing.
- `S3Store`: endpoint, addressing style and credentials. The conformance transcript is ready for it. (mocap-data)
- When to retire `legacy/`. (roadmap)

## Resolved by the work just landed
Moved here rather than deleted, because other specs refer to them.

- **D1 — the physical body penetrated the floor** — **fixed** (`PHY-1`). Two corrections to the
  defect as it was written: the foot is a **box with half extents, not a capsule with a radius**,
  and what overshot was the half extent along the ankle-to-toe bone, which the rest pose tilts
  ~32° downwards; and the **toe** box had the same defect (9.6 mm) and had to be fixed too. The
  rest pose now stands on the plane (1.3e-5 m clearance), the retargeter's 0.053 m reads 0, and
  *grounded* is one function — `mocap_physics::grounding` — that `metrics::penetration_depth`,
  the kinematic backend and `mocap-rl`'s clips all route through; `mocap-retarget` never had a
  local definition to delete. Rig-grounding (lowest joint) still sits 14.8 mm below
  sphere-grounding: that is the toe joint above the sole, pinned as a residual, not a defect.
  ([mocap-physics](../crates/mocap-physics/SPEC.md))
- **D11 — fused Live export was blocked** — **closed** (`BURN-1` → `TRAIN-3` → `CLI-1`).
  `mocap export --mode live` writes a `fused` artefact at f32, f16 and int8; `Export::validate`
  accepts it; `fused` is read off the fold rather than asserted from the requested mode, and the
  written bytes are re-read and their manifest dtype compared against the header, so a header
  claiming int8 means an int8 payload or no file. `mocap-train` needed **nothing** but one
  visibility change — the envelope already expressed all of it. Residual, which is not the
  defect: a Live artefact is now *produced and valid* but has still **never been executed**
  outside this workspace's CPU backend, and the int8 artefact the exporter writes is weight-only
  (the calibration pass `BURN-1` asked for exists; wiring it into `mocap export` is `BURN-8`). ([mocap-cli](../crates/mocap-cli/SPEC.md), [mocap-burn](../crates/mocap-burn/SPEC.md))
- **D7 — the exported `.glb` declared an unreferenced skin** — **fixed** (`IO-2`) by binding it,
  and the defect's framing was wrong in an important way: the skin was **not dead weight**. Deleting
  it was measured, by hand, in Blender 5.2.2 — without a skin there is no armature to build, so the
  clip arrives as 56 parented empties and **zero bones**. The skeleton stops arriving as a skeleton.
  A 1 mm three-vertex placeholder now carries `mesh` + `skin` + `JOINTS_0`/`WEIGHTS_0`, and Blender's
  *evaluated* vertices (armature modifier applied) land where the exported file says to 0.1 mm on
  every keyframe, so skinning is proven in a real consumer rather than declared. Second correction:
  the stray "Icosphere" was never a mesh Blender invented for want of a binding — it is the bone
  display shape the importer creates for every armature. ([mocap-io](../crates/mocap-io/SPEC.md))
- **D6 — the Take container had no checksum** — **fixed** (`IO-1`), as a per-**record** FNV-1a
  digest in the framing rather than the per-chunk field D6 proposed: a reader cannot know a
  record's type before decoding it, so a chunk-only field would not have been parseable. Silent
  corruption 39/600 → 0/600; v1 files still read. ([mocap-io](../crates/mocap-io/SPEC.md))
- **D2 — a legal canonical pose is not penetration-free** — **settled by `RIG-8`: neither the
  limits nor the shapes can fix it, and the legs were never the worst of it.** The measurements,
  all asserted on both bodies: (a) 0.13422 m was a figure about a **30 % sample**; over the *whole*
  hard box, with every joint projected onto its own box so legality is a fact, the measure reads
  **0.17220 m** (0.19142 m on the fixture) and is carried by `upper_chest × thigh_r` — a torso box
  against a thigh capsule at full hip flexion, not a leg crossing. (b) One named legal pose with
  **no adduction in it at all** — spine +45°, chest +35°, hips −125°, knees +150°, a knees-to-chest
  tuck, every component at a documented bound — reads **0.11526 m** with the legs at exactly 0.
  That is 86 % of the figure D2 is about and neither proposed fix touches it. (c) `PHY-2`'s ±3.5°
  narrowed in the **wrong direction**: the bound is symmetric, so it removes the *abduction* that
  holds the legs apart — bounding adduction alone to 5° reads 0 where symmetric ±5° leaves
  8.67 mm. (d) The inter-limb constraint was implemented and measured — a bound on the two hips'
  summed adduction — and has the same hole: 0 over the slice, **69.70 mm** over the box, and still
  59.85 mm with the closure bounded to zero. (e) **The rest pose is not penetration-free either**:
  63 of 1326 link pairs overlap at rest (deepest `chest × upper_chest` at 0.29174 m; the two thighs
  overlap 6.94 mm standing still), and excluding them is what makes a rest pose read zero.
  **Consequence, accepted:** the shapes are soft-tissue envelopes on a body of boxes and capsules,
  so a legal pose that folds flesh against flesh reads as penetration because the stand-ins do not
  fold. `self_penetration` is therefore a **comparative** measure only — "no worse than", never
  "below x" — and no absolute self-penetration gate is meaningful on this body at any bound (one
  admitting the legal tuck would have to sit above 0.19142 m, which excludes nothing). Stage 6
  keeps its non-increasing rule **because that is what the measure supports**, not pending an item.
  Any progress is a shape change — a shaft-level measure, or shapes fitted to the mesh (`PHY-6`) —
  never a limit. ([mocap-rig](../crates/mocap-rig/SPEC.md), [mocap-physics](../crates/mocap-physics/SPEC.md))
- **D4 — the action round trip was wrong by radians at the shoulders** — **closed** (`RIG-2` the
  projection, `PHY-8` the parameterisation), with D4's headline claim falsified along the way:
  `Limits::clamp` *was* already a projection for all 55 shipped joints, because every shipped range
  contains zero. The real defect was `mocap-physics`' action mapping normalising against the **raw**
  bound, so the shoulder's corner asked for a 192.4° swing radius and a second coarser `MAX_SWING`
  squeezed everything past 179.4° onto one arc. `PHY-8` normalises against the **attainable** set
  instead — a radial bijection, nothing clipped: worst round trip over a 21³ grid × 51 joints fell
  from **0.06720 to 1.73e-6** action units, and `[1,1,0]` vs `[0.95,0.95,0]`, formerly identical to
  the last bit, are now 7.8e-2 apart. One swing constant remains in the workspace.
  **The latent hazard it exposed is the more important half**: `Body::desc_hash` hashed only the
  rig's name and height, so this reparameterisation would have left the hash bit-identical while
  every action meant a different target — a stale checkpoint would have loaded **silently**, which
  is the exact failure the hash exists to prevent. `mocap-physics` now hashes an `ACTION_SCHEMA`
  and each actuated joint's hard bounds. No policy was ever trained against either mapping, so
  nothing was invalidated in practice.
  ([mocap-rig](../crates/mocap-rig/SPEC.md), [mocap-physics](../crates/mocap-physics/SPEC.md))
- **D5 — Transfer and Live disagreed on when a foot is planted** — **fixed** (`CORE-3` the band,
  `RIG-3` the consumer), and D5 was wrong about the defect in three ways. (1) **It is not the two
  fields.** Both modes already read the same `CanonicalOptions`; they read different *fields* of
  it, and deleting the fields would not have changed a single interval. The defect is that
  `plan_contacts` applied the threshold **statelessly**, so its enter *and* release edges were both
  the release height, while the Live detector kept per-pivot state — the fix is a forward state
  machine. (2) **The speed half was five times larger and disagreed in the opposite direction**:
  Transfer tested `speed < contact_speed` (0.3 m/s) on both edges while Live released at 0.6 m/s,
  so Transfer was *stricter*. On a 0.450 m/s slide Transfer planted 4 of 9 frames against Live's 9
  — a 5-frame disagreement, against the 1 frame the height half cost. D5 does not mention speed at
  all. (3) The height disagreement was **one-sided and bounded**, possible only on the descending
  edge while a pivot dwelt between 3 and 6 cm, where D5 reads as symmetric.
  Both modes now plant over the same interval, asserted. Residual: Live's release edge sits
  **2.0 mm** higher, because the height gate reads the solved pivots and a held lock holds the
  solved heel 2.0 mm below the measurement — lock feedback, exactly as `RIG-1` warned, not a
  threshold. `CanonicalOptions`' two height fields are **gone**, and a test reads the shipped half
  of every file in the crate to assert no second contact height survives.
  ([mocap-core](../crates/mocap-core/README.md), [mocap-rig](../crates/mocap-rig/SPEC.md))
- **D3 — the foot-lock release gate was effectively inverted** — **fixed** (`RIG-1`), and both of
  its measurements flipped: a 3 cm horizontal slide went from 1.8e-5 m/s (all four locks held) to
  **0.900 m/s** (all four break), and a 5 mm vertical bob from 1.075 m/s (all four break) to
  **< 1e-9 m/s** (all four hold). Four details of D3 were wrong or missing, two of which changed
  the fix: the same solved speed also fed lock **acquisition**, so the blind spot was never
  release-only; **Transfer was never affected** (its `plan_contacts` runs with no locks, so nothing
  fed back into the track it differentiates); the height gate was nowhere near releasing on the bob
  (the solved heel rose 2.96 mm — D3's "3.6 cm heel swing" is horizontal); and, decisively, **the
  measured pivots are not available in Live at all.** The Live topology is `canonical55`, which
  maps every joint to `Point::Head`, so neither the heel marker nor the toe tip is ever a measured
  target; only `coco_wholebody133` carries foot keypoints and it is declared for dataset
  evaluation. DEC-3 taken literally ("measured pivots, else solved") would therefore have left Live
  permanently on the fallback — the exact defect. Hence a third **anchored** tier: the measured
  anchor joint plus the solved anchor-to-pivot offset, so only a few centimetres are the solve's.
  `PivotSource`/`ContactReport` report which tier each pivot used and how often it fell back.
  ([mocap-rig](../crates/mocap-rig/SPEC.md))
- **D8 — noise-profile units inconsistent across the seam** — **closed** (`VIS-3` the format,
  `RL-1` the consumer). The profile now declares `kind = "position" | "rotation"` with the unit
  validated against it, `bias` for a rotation profile being a rotation vector in radians — the
  parameterisation `Corruption::corrupt` already composed with, so the two sides agree on more than
  layout. `mocap-rl` refuses a position profile **by name**, and refuses an **absent** `kind` too:
  the format defines absent as position, so reading an undeclared file as radians would be the
  defect wearing a default. The unit is pinned by arithmetic, not by the field name — a 0.1 rad
  bias reads back as 5.7296° to 1e-6. `format_version` stays 1 because a reader predating `kind`
  fails closed on `units = "radians"`. Still true: **no profile carries a measured number** for
  either kind, so domain randomisation is configured, not calibrated (`VIS-6`, corpus-gated).
  ([mocap-vision](../crates/mocap-vision/SPEC.md), [mocap-rl](../crates/mocap-rl/SPEC.md))
- **D10 — no self-penetration metric, and a duplicated one** — **closed** (`PHY-3` promoted it,
  `RET-6` deleted the duplicate). Agreement was measured *before* deletion, over five bodies x 41
  poses: **bit-identical**, difference 0e0, pair sets equal including order — so the 1.5e-8 residue
  recorded earlier came from the two crates *building* the body differently, not from the metric.
  Two halves of D10 were wrong: the exclusion rule is *pairs overlapping in the rest pose*, not
  adjacency; and `mocap-rl` has no self-penetration reward term, so "the retargeter and the RL
  reward share one definition" gave the reward nothing. **The metric remains a stand-in**:
  `Shape::contact_spheres` samples capsule ends only, so past ~15 degrees of mirrored hip adduction
  the shafts cross while the end spheres pass and it reads *zero*. 0.13422 m is a floor, not a
  measure, and stage 6 therefore guarantees that *the measured number* does not worsen, not that
  the character does not interpenetrate.
- **PD targets vs torques as the default action** — **decided: PD target**, normalised to the joint's hard limit, which makes the action space a bounded box and an out-of-limit target unrepresentable. Direct torque is not the default. ([mocap-physics](../crates/mocap-physics/SPEC.md))
- **Where the Burn seam lives** — **decided: a neutral `mocap-nn` crate.** The mapper side needs the same framework as extraction and may not depend on an extraction crate, so the device seam, conversions, generic blocks, SAM, MLP/ActorCritic, PPO, running normalisation and checkpoint framing moved out of `mocap-burn`. `tools/check_deps.py` enforces that only `mocap-nn` and `mocap-burn` may name `burn` directly. ([mocap-nn](../crates/mocap-nn/README.md), [architecture](architecture.md))
- **The detector's output scale** — resolved by `BoxParam::CenterSize`, with an overfit test to prove localisation is reachable. What remains unproven is real-data localisation. ([mocap-burn](../crates/mocap-burn/SPEC.md), [roadmap](roadmap.md))
- **SMPL-X ↔ Canonical Rig topology** — verified as a bijection and a kinematic-tree isomorphism, with the two traps recorded (it is not the identity permutation, and the foot names collide misleadingly). ([mocap-vision](../crates/mocap-vision/SPEC.md))
