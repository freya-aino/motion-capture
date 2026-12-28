# 08 Roadmap and Migration

Status: draft · Owner: freya · Last revised: 2026-12-28

## Milestones
Status marks: ✅ exit criteria met · 🟡 partly landed, exit criteria not met · ⬜ not started.
Per-component detail and test counts: [status](status.md). **What to build next, in what order, and
what each step has to prove: [integration plan](integration-plan.md)** — this document says what the
milestones are, that one says how the gap to them gets closed.

| M | Name | Scope | Exit criteria |
| --- | --- | --- | --- |
| M0 ✅ | Foundation | Cargo workspace; move Python to `legacy/`; crate skeletons; CI (fmt, clippy, tests, dependency-rule check); config system | `cargo test` green on CPU; dependency rule enforced in CI |
| M1 🟡 | Burn parity | Port conv blocks, `PyramidTransformerHead`, Wise-IoU, SAM, WIDER Face reader; port ConvNeXtV2-atto weights; train face-box detector on wgpu | Forward-pass parity vs PyTorch on golden tensors; model reaches comparable val IoU; **perf gate** vs PyTorch baseline met or stack revisited |
| M2 🟡 | Single-camera extraction | Mask-first cascade on a shared CNN backbone (instance masks, SMPL-X body head, whole-body keypoints, part classification), tracking, smoothing; robustness bake-off on wgpu for the Live backbone (DINO-pretrained, CNN and ViT candidates); Live and Transfer paths (see [modes](modes.md)) | Metrics on COCO/WFLW/MPII reported; latency per stage measured; Live tier meets the 20 % GPU/CPU/VRAM budget on the reference machine; Perception Stream emitted |
| M3 ✅ | Interchange + takes | Schema in `mocap-core`, **Canonical Rig, system bones, deformation layer definition + FK/IK (`mocap-rig`)**, wire protocol, Take files, BVH importer (retarget-in to the Canonical Rig), daemon skeleton, CLI record/replay | Round-trip tests; FK/IK round trip and bone-length/limit invariants; a Take replays identically; mapper can be fed from BVH |
| M4 🟡 | Physical Body + policy | Body model, `PhysicsBackend` + Rapier, PPO imitation on clean mocap | Policy tracks walk/run clips with low fall rate; deterministic eval |
| M5 ⬜ | Multi-camera fusion | Association, triangulation, skeleton solve (calibration and sync come from the external capture system) | Fused 3D beats best single view on a multi-view test set |
| M6 🟡 | Noise-aware mapping + Blender MVP | Noise profile export, noisy-input training, **retargeting engine** (with a spike on a learned residual stage, retarget-out, rig mapping, conformance report, post-processing), Blender addon (connect, replay takes, Transfer + bake as animation priors with Faceit shape keys, Live preview within budget), Live engine output (streamed feed + glTF clip writer) | End-to-end: camera video → Blender animation on a test character in both modes (Transfer result; Live within budget and latency target); `s = 0` path complete |
| M7 🟡 | Style | Style layer (procedural → learned), temperature, text conditioning, camera-referenced staging, squash/stretch channel | `s = 0` identity test; plausibility-vs-`s` curves; Blender slider working |
| M8 ⬜ | Hands + face | Five-digit hand keypoints, face blendshape (ARKit-52 / Faceit) regression, expression classes, hand rig, Faceit-rigged character mapping | Hand/face data flows through the stream and drives a character |
| M9 ⬜ | GPU sim | wgpu parallel articulated simulator validated against Rapier; large-scale RL | Equivalent policy quality, large speed-up |

Both modes are carried by every milestone: Transfer models are built first, Live students are distilled from them (M2 for extraction, M4/M6 for the policy), and the budget benchmark gates each.

Milestones M2 and M4 can proceed in parallel after M3 since the two systems are decoupled; synthetic and BVH-based Perception Streams let the mapper be developed before extraction is good. That is what happened, and further than planned: see *Why out of order* below.

## Milestone status

A large amount of work has landed, and almost none of it is *validated*. The sections below
say per milestone which exit criteria are met and which are not, and why. Per-component test
counts and blockers are in [status](status.md).

One blocker accounts for nearly every unmet criterion: there is no data. A third, **no dynamics solver**, was
cleared by `PHY-4`: the Rapier backend landed behind the non-default `rapier` feature, with
articulated-body inertia and a constraint solve. The metrics have since been re-measured against
it, and the first thing a solver found was that **the foot had no heel** (D13): no collision shape
where the rig's heel marker is, so a heel the retargeter had planted could not be realised.
`PHY-11` fixed it, and [DEC-41](adr/dec-41-physics-refines-motion.md) records what the finding
was *not* — this simulation refines a reference and never balances from nothing. `PHY-9` has since closed: a fall rate comes back `Measured` from the solver, and a policy has been
trained on it — one that does not yet beat the oracle it starts from (`RL-11`). What remains is
**no datasets** (pending in S3; `mocap-data`'s `S3Store` now has a transport and a request signer,
tested against a local server and never run against a service, `DATA-6`). The second was
"no usable GPU", quoted here as what it was: since 2026-12-28 the flake's dev shell (`nix develop`) supplies
the Vulkan loader that was missing, and the GPU track's first measurements have been made on the
AMD Radeon RX 9070 — cross-backend agreement, throughput, VRAM and the op spike (`BURN-6`). They
are figures about one loaded machine that is not a reference machine
([DEC-11](adr/dec-11-reference-machine.md)), and the M1 gate they feed has no verdict.

### M0 — done
Workspace, `legacy/`, crate skeletons, config system, and CI running fmt, clippy, tests,
`tools/check_deps.py`, `tools/check_docs.py` and the addon's suite (`addons/blender/tests/run_tests.py`). `cargo test` is green on CPU and the
dependency rule — including the Burn seam — is enforced. Both exit criteria met.

### M1 🟡 — the framework work is done, the gates are not
Done, on CPU against synthetic data: the framework-free data model and training loop, the
Burn port of the conv blocks, attention, `PyramidTransformerHead` and a from-scratch
YOLO-style backbone, the IoU family verified against the scalar oracle, `BurnTrainer`,
checkpoint/resume and `mocap train`. **The SAM optimiser landed** (`mocap_nn::sam`, two-pass
step asserted in `mocap-burn`'s `tests/sam.rs`), and so did **the ConvNeXtV2 port and its
weight loader** (`mocap_burn::convnext`, with `tools/export_timm.py` on the Python side and a
test pinning the tensor names the two sides share).

The **output-scale finding is resolved**: `mocap_burn::model::BoxParam::CenterSize` is now the
default, and with it a from-scratch backbone overfits four synthetic rectangles to IoU 0.95 in
400 steps (`detector_overfits_four_rectangles`). What is unproven is **real-data
localisation**, not localisation as such.

Exit criteria not met, and why:
- *Forward-pass parity vs PyTorch on golden tensors* — **met on 2026-12-28** (`BURN-3`), and so
  listed here only until this section is next rewritten: ConvNeXtV2-atto on its released weights
  agrees with timm to 3e-6 relative, and the Yolo backbone, the pyramid head and `Detection`
  agree with the legacy modules to 4e-7 on random-init weights. The pretrained pair is too large
  to commit, so that comparison skips in CI and is a measurement on one machine.
- *Comparable val IoU* — no dataset.
- *Perf gate vs the PyTorch baseline* — **measured, and without a verdict.** Training throughput
  on `wgpu` is about ten times `flex` on the one card it was run on (`BURN-6`), but no PyTorch
  baseline has been measured and no factor agreed, and a gate needs both. The throughput gate, the cross-backend numeric
  agreement test, the VRAM footprint report and the deformable-attention op spike have no
  CPU-only stand-in.

### M2 🟡 — the declarative layer only, no model
Landed in `mocap-vision`: stage and cascade configs with eager shape validation, the output
contracts derived from `mocap-core` topologies, the verified SMPL-X ↔ Canonical Rig name
mapping, the six-rung quality ladder (kept identical to the daemon's by a test) and the
noise-profile file format with read, write and validation.

**There is no model.** The crate is framework-free by mandate and nothing has been trained.
No exit criterion is met: no dataset metrics (no corpora), no per-stage latency (no model to time, and no
GPU run), no Live budget verdict (no GPU figure, and `mocap bench` reports GPU/VRAM as *not measured*, which makes
the verdict undecided rather than a pass), and no Perception Stream from a camera. Blocked on
datasets and a GPU.

### M3 ✅ — complete
Landed: the interchange schema and wire protocol (`mocap-core`), the Canonical Rig with its
system bones, FK, limits and IK setup (`mocap-rig`), Take files and the BVH importer
(`mocap-io`), the daemon with sessions, jobs, transports, back-pressure and the causality
harness (`mocap-daemon`), and `mocap record` / `mocap replay` (`mocap-cli`).

The exit criteria are met and tested: round trips (Take truncation and corruption sweeps, BVH
export/import against `canonical::observe`), FK/IK round trip with bone-length and limit
invariants, *a Take replays identically* — asserted at the socket level in `mocap-daemon` and
again at the CLI level by `mocap replay <take> --out <out>`, with the two agreeing — and the
mapper fed from BVH.

Known gaps that are not exit criteria but are recorded in
[open-questions](open-questions.md): the Take container has no checksum, and
`ServerMessage::Refused` carries free text only.

### M4 / M6 / M7 🟡 — the deterministic halves landed far ahead of schedule
What landed, none of it validated:
- **M4**: the Physical Body as data (`mocap-physics/data/body.toml`, De Leva segment ratios),
  `Body::build` with masses, inertias and collision shapes, the `PhysicsBackend` trait, a
  pure-Rust `KinematicBackend`, the physical metrics, and in `mocap-rl` the frozen observation
  and action layouts, the reward, episodes with reference-state initialisation, `TrackingEnv`
  and `VecEnv`, GAE and rollout collection, a PPO training loop with checkpoints, and an
  evaluation harness.
- **M6**: the noise-profile format and its reader on the mapper side, and the **complete
  deterministic retarget path** — conformance report, auto-mapping, rest alignment, stages 1–6
  including cleanup, post-processing on the Canonical Rig, keyframe reduction and layer
  separation — plus the glTF writer, validated against a headless Blender 5.2 import, and the
  pure-Python Blender addon's protocol half.
- **M7**: the full procedural style layer, eight operators, with the `s = 0` identity asserted
  bitwise over every subset of the stack and no `s == 0` bypass anywhere.

Exit criteria not met:
- *Policy tracks walk/run clips with low fall rate* — not met, though it is now measurable. A
  residual PPO policy trained on Rapier on the procedural `walk` reads a `Measured` fall rate of
  0 and tracks at 0.0200 rad, **worse than the 0.0175 rad of the oracle it starts from**
  (`RL-11`): one seed, one clip, no corpus. That is a statement about wiring, not about motion.
- *Deterministic eval* — met for the kinematic backend (bit-identical repeat runs), which is
  determinism of a stand-in; repeat runs on the solver have not been compared.
- *End-to-end camera video → Blender animation* — there is no extraction model, so the chain
  has never been run from a camera. The `s = 0` path is complete and tested through the
  daemon's style and retarget stages.
- *Live within budget and latency target* — undecided, not passing: no GPU figure exists.
- *Plausibility-vs-`s` curves* — the harness exists (`mocap_rl::metrics::plausibility_vs_s`);
  it needs a trained policy to mean anything.
- *Blender slider working* — the panel exists and nothing in `ui/` is verified beyond import
  and registration.

**Why out of order.** M4, M6 and M7 overtook M2 because their deterministic and procedural
halves are the part of this system reachable with no data, no GPU and no dynamics solver:
rig maths, IK, retargeting, procedural style, file formats, the daemon and the CLI are all
pure CPU logic that can be specified and tested against fixtures. What was deferred is
uniformly the part that needs a corpus, a device or a solver. The schedule risk this creates
is that a lot of untested-against-reality code now sits upstream of the first real data, so
the first real dataset is likely to invalidate assumptions in several crates at once.

### M5, M8, M9 ⬜ — not started
Multi-camera fusion exists only as declarations in `mocap-vision` (and depends on the external
capture system for calibration and sync). Hands and face are present as rig bones, topologies
and ARKit-52 channels but no hand or face model exists. The GPU simulator is gated on the
Rapier-based pipeline working end to end, which it cannot yet be.

## Mapping from the previous README roadmap
| Old | New |
| --- | --- |
| 0.1 Person detection, body part detection | M2 |
| 0.2 Human mesh recovery, instance segmentation | M2 stretch / post-M5 |
| 0.3 Joint extraction (double-quaternion, 6DoF), motion prior | M3 (format), M4–M6 (prior, mapping) |
| 0.4 Rigid-body humanoid + RL retargeting policy | M4, M6, M9 |
| 0.5 Face detection, keypoints, emotion, segmentation, eye tracking | M2 (detection/landmarks), M8 (rest) |
| 0.6 Hand detection, keypoints, segmentation | M8 |
| 0.7 Constrained face/hand rigid-body models | M8 |
| Unclear: multi-camera tracking/triangulation | M5 |
| Unclear: motion classification, motion from text | Post-M7 |
| Unclear: object detection, human-object interaction | Not scheduled |

## Legacy port table
| Legacy file | Content | Rust destination | Notes |
| --- | --- | --- | --- |
| `motion_capture/model.py` | `Backbone`, `YOLOv8Head`, `PyramidTransformerHead`, `VQVAE` | `mocap-burn` (heads, backbone), `mocap-nn` (VQVAE prior, planned) | `Backbone`/`YOLOv8Head` unused by training; port only if needed. `YOLOv8Head.compute_loss` references a missing attribute (legacy bug) |
| `components/convolution.py` | `ConvBlock`, `BottleneckBlock`, `C2f`, `SPPF`, `Detection` | `mocap_nn::blocks` (re-exported from `mocap-burn::layers`), `mocap-burn::head` | Derived from ultralytics (AGPL), check licence |
| `components/transformer.py` | `AttentionBlock`, `PyramidTransformer`, `LL_LM_Attention` | `mocap-burn::layers`, `mocap-burn::head` | RePFormer-based |
| `components/RePFormer.py`, `special.py` | Earlier head, RNN energy net, discriminator (mostly commented out) | Reference only | Stale imports in legacy; not ported unless needed |
| `data/datasets.py` | CelebA, WIDER Face, WFLW, MPII, COCO variants, HAKE, `CombinedDataset` | `mocap-data::wider_face` and sibling readers | Rework path handling |
| `data/preprocessing.py` | Augmentations | `mocap-data::augment` | |
| `data/thirdpartyannotations.py` | OpenPose / OpenSeeFace auto-annotation, ICP prep | `mocap-train::annotate` (optional tool) | Depends on external programs and undefined globals in legacy |
| `utils/WiseIoU.py` | IoU-family loss | `mocap-train::loss` (oracle), `mocap-burn::iou` | |
| `utils/sam.py` | SAM optimiser | `mocap_nn::sam` (re-exported from `mocap-burn`) | Landed; two-pass step pinned in `mocap-burn/tests/sam.rs` |
| `utils/ICP.py` | Procrustes / ICP | `mocap-rig` (Procrustes/alignment) or `mocap-core::math` | |
| `utils/torchhelpers.py` | Positional encodings, quaternion maths | `mocap-core::math`, `mocap-burn::layers`, `mocap-burn::head` | |
| `utils/benchmark.py` | Speed test | `mocap-cli bench` | |
| `utils/utils.py` | Checkpoint lookup, timm loader | `mocap-train::checkpoint`, tools script for weights export | |
| `trainings/face_recognition.py` | Face-box training (WIDER Face) | `mocap-cli train` + config | Name misleading in legacy; this is detection |
| `trainings/dataset_embedding.py` | Feature caching | `mocap-train::feature_cache` | Broken in legacy (undefined `conf`) |
| `notebooks/*.py` | marimo exploration | Optional Rust/Python visualisation tools | Not ported 1:1 |

## Risks
| Risk | Impact | Mitigation |
| --- | --- | --- |
| Burn wgpu perf/op coverage below PyTorch for training | Slow iteration, missing ops (e.g. deformable attention) | M1 perf gate and op spike; fall back to custom CubeCL kernels; keep PyTorch legacy as reference |
| Porting pretrained backbones | Effort, subtle numeric mismatch | Golden-tensor parity tests; limit to a few backbones |
| RL sample efficiency / stability on CPU Rapier | Slow policy training | Small body first, curriculum, early GPU sim if blocking |
| GPU articulated-body simulator effort | Schedule | Gated after a working pipeline; Rapier remains the reference |
| Style generalisation and data scarcity | Weak stylisation | Procedural baseline first; keep `s = 0` guarantee |
| Licences (AGPL snippets, research-only datasets/mocap) | Legal | Audit in M0/M1, record in 09 |
| **No policy trained on the solver beats its oracle** (`RL-11`) | Re-measuring the metrics against `RapierBackend` found D13 — the foot had no heel, fixed by `PHY-11` — and showed that every balance, falling and contact figure that rested on `KinematicBackend` rested on **D9**. A policy has now been trained there and holds the reference no better than the oracle action alone — one seed, one procedural clip | The pose-space and contact figures are pinned by `mocap-physics`' tests so the artefact cannot come back; what `RL-11` still files is several seeds and clips, and [DEC-41](adr/dec-41-physics-refines-motion.md) bounds what it is asked for: tracking a reference, not balancing without one |
| **No reference machine and no GPU figure** | A device opens since 2026-12-28 and a probe reads it (`CLI-2`), but the pipeline has no GPU stage to measure and no machine is named, so the 20 % budget has not been measured, so Live is permanently *undecided* rather than passing | `mocap bench` reports unmeasured figures as unmeasured, and the verdict is *undecided* rather than absent. Confirming a machine is **no longer the mitigation**: [DEC-11](adr/dec-11-reference-machine.md) ruled that none is named, so the risk is accepted and bounded by never quoting a Live figure as a verdict |
| **Implemented-but-unvalidated code accumulating upstream of real data** | The first real dataset or solver may invalidate assumptions in several crates at once | Keep every spec's claim scoped to what was actually measured; prefer fixtures that record a defect over tests that assume correctness |

## Open questions
- Order of M2 vs M4: settled by circumstance rather than by choice — M4's and M6/M7's
  deterministic halves went first because they need neither data nor a GPU. The *demo*
  question is still open: neither side can show anything end to end yet.
- Retire `legacy/` at M1 parity, or keep until M6? Still open; M1's parity gate is blocked on
  a PyTorch environment, so "M1 parity" is not a date yet.
