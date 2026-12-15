# Operating Modes: Transfer and Live

Status: draft · Owner: freya · Last revised: 2026-12-15

The system has two first-class modes. They share contracts (the Perception Stream, the Physical Body, the Retarget Rig, the daemon protocol) and differ in model variants, temporal context and resource policy. Mode is a session setting, not a build flag: both ship in the same binary.

| | **Transfer** | **Live** |
| --- | --- | --- |
| Purpose | Highest quality result from a recorded Take or video | Convincing motion in real time on modest resources |
| Priority | Quality, then throughput | Latency and resource budget, then quality |
| Temporal context | **Non-causal**: whole clip, bidirectional | **Causal**: past frames plus a small, bounded lookahead |
| Speed | May be slower than real time; progress and cancel | Fixed per-frame deadline; never falls behind |
| Resource budget | Uses what is available | Hard cap: see below |
| Back-pressure | Block (never drop frames) | Drop oldest, degrade quality tier |
| Determinism | Fully reproducible, `s = 0` exact | Best effort (timing-dependent); `s = 0` reproducible given the same frame schedule |
| **Target** | **Blender**, as animation priors | **Game engine** (intended; see below) |
| Typical use | Base animation that animators refine in Blender | Real-time performance driving a game character; recorded engine clips |

## Transfer mode
Used when a Take (or video) exists and the result matters more than the wait.
- **Extraction**: larger backbones and heads, higher-resolution refine/detail stages, test-time augmentation, **bidirectional temporal encoders** over the whole clip (smoothing, occlusion filling, monocular 3D lift), global multi-camera optimisation (bundle adjustment over time, learnable triangulation).
- **Mapper**: a **bidirectional encoder over the full clip** (motion-prior VAE/transformer) produces the Motion Intent, so every frame is informed by what comes before *and* after. The RL policy sees a long future window of the intent.
- **Style / retarget**: learned style module with full-clip context, camera-referenced staging with lookahead, globally planned foot locking and IK.
- **Multi-pass**: results may be refined iteratively (e.g. re-solve skeleton after the policy rollout, then re-simulate).
- **Output (Blender, animation priors)**: baked Actions on the character's armature and Faceit shape keys. Layers are kept separate (body, hands, face, deformation) and keys are reduced to editable density, so animators can refine rather than fight dense per-frame data. **The reduction is not yet met by the Blender path**: `ADD-3` bakes layered Actions on separate NLA tracks with a confidence channel, but one key per received frame, because `Command::Bake` carries no key set and the addon will not re-implement `mocap-retarget`'s `reduce` as a second answer. `CORE-7` has since added the fields (`Command::Bake { reduce }` and `Event::BakeKeys`), so what remains is the work either side of them: the daemon's bake job must compute the key set with `mocap-retarget`'s `reduce`, and the addon must consume it. Confidence is exported as a channel so low-confidence passages are visible in the timeline.

## Live mode
Used when output must follow the performer as it happens. Hard design goal: **do not get in the way of whatever else the machine is doing** (a game, Blender, a stream encoder).

### Resource budget (requirement)
On the reference machine, a Live session MUST stay within:

> **There is no reference machine, and that is a ruling rather than an omission**
> ([DEC-11](adr/dec-11-reference-machine.md)). None is confirmed, so a Live verdict is
> *undecided* — not a pass and not a failure — and nothing may quote a Live figure as a verdict
> until a machine exists to be a verdict about. Defining the budget in absolute terms instead was
> measured and rejected: it would decouple the verdict from hardware, but it changes what Live
> *means* here from "leaves the machine usable" to "hits a number".

- **≤ 20 % GPU utilisation**,
- **≤ 20 % of GPU memory (VRAM)**,
- **≤ 20 % CPU utilisation** (total across cores).

*Reference machine (proposal, to confirm): a current mid/high-range gaming PC, ~12 GB VRAM GPU (RTX 4070 / RX 7800 class), 8 cores, 32 GB RAM. This makes the VRAM cap ≈ 2.4 GB.* Utilisation is measured as the session average over a 60 s window with the capture running; peaks may exceed the cap briefly but the governor (below) must pull back.

### Latency (requirement)
- Per-frame deadline at the camera rate (30–60 Hz); the simulation ticks at 60 Hz on timestamps.
- End-to-end camera → armature latency: **no figure**. [DEC-34](adr/dec-34-latency-target.md) withdrew the earlier target, because it named a measurement nothing can perform — there is no reference machine ([DEC-11](adr/dec-11-reference-machine.md)), no GPU and no camera. What survives is causality, which is a property of the design rather than of a machine: the per-frame deadline above, and a lookahead declared at **one intent frame** and asserted tight. This leaves the mode bounded in lookahead and **unbounded in end-to-end latency**, which is a real gap in this specification.

### Design rules
1. **Distilled students**: Live models are small student networks (backbone chosen by the robustness bake-off, see the [vision survey](research/vision-survey.md)) distilled or fine-tuned from the Transfer models (same heads, same outputs, same topologies), so the Perception Stream contract is identical. Quantised (f16, int8 where accurate enough).
2. **Cascade gating**: expensive stages run only when needed. Tracker predicts boxes between detections (detect every N frames), refine runs on crops, face/hand detail runs only when enabled and confident, cheap path when the subject is static.
3. **Causal filters** replace bidirectional encoders: One-Euro/Kalman smoothing on confidence-weighted measurements; short causal temporal conv or GRU for the monocular lift.
4. **Fusion is light**: confidence-weighted DLT only, a limited number of cameras (2–3), no learned triangulation, no per-frame global optimisation.
5. **Small policy**: a compact MLP policy at fixed tick, single-environment Rapier on one CPU thread, short future window (lookahead frames only).
6. **Procedural style only**: the learned style module and camera staging with lookahead are Transfer-only. Live uses the procedural operators scaled by `s` (causal), with squash/stretch as it is a cheap post-process.
7. **Budget governor**: a runtime monitor measures GPU/CPU/VRAM use and frame time, and moves the session along a **quality ladder** (lower input resolution → larger detect interval → drop face/hand detail → fewer cameras → smaller model tier). Degradation is reported in frame `quality` and `sources`; it never silently exceeds the budget. VRAM is reserved up front at session start from the selected tier; a tier that does not fit is refused.
8. **No allocations on the hot path**: pre-allocated buffers, fixed shapes, one shared wgpu device and queue.

### Retargeting in both modes
Both modes go through the Canonical Rig and the same retargeting engine; Live uses precomputed mapping and causal analytic IK, Transfer uses whole-clip IK and global foot-lock planning. **Scope correction**: `DMN-8` made a session able to carry the retarget stage, but the character is configured **per daemon** (`DaemonConfig::retarget_onto`), not named by the session — so one daemon drives one character. `CORE-10` and `DMN-12` have since landed, so a session **does** name its own character (resolved session → daemon → identity, with a refusal carrying the conformance report). Two further gaps: no imported character has ever been driven **by a session** — `IO-6` has landed, so `mocap bake --target` drives a BVH armature, but `SessionOptions::target` carries a diff and nothing puts an armature on the socket — and the Live path has **no post-processing pass at all** (`DMN-11`), so contact locking, jitter and pop limiting, the limit clamp and the physical channels are absent from a Live session however it is configured ([mocap-rig](../crates/mocap-rig/SPEC.md), [mocap-retarget](../crates/mocap-retarget/SPEC.md)).

### Engine-ready output
- **Skeleton**: no twist or helper bones (engines do not accept them); a fixed humanoid skeleton with five-digit hands, mappable to engine humanoid rigs (Unity Humanoid / Unreal mannequin-style retargeting), root motion included. **Untested**: no engine has imported anything from this workspace, and [DEC-30](adr/dec-30-target-engine.md) names none — so "engine-ready" and "mappable" state an intention the design is shaped around, not a result. Blender is the only consumer anything has been proven against.
- **Face**: ARKit-52 blendshape weights (the Faceit baseline), plus head pose and gaze; engines consume these as morph target weights.
- **Deformation layer** channels (squash/stretch, limb stretch, spine curve) as bone scale and/or morph-target weights, ignored by characters without support. Only the deform skeleton plus `root` is exported; system bones (IK effectors, centre of mass) never leave the daemon. This was **violated in practice** until `DMN-4`: `PoseFrame::contacts[].effector` names `ik_foot_l`, and the engine feed copied contacts into every sample. Contacts are now stripped from the feed and the invariant is pinned by a test that first checks the poses stream *does* carry effector names, so the assertion cannot go vacuous. Whether engines accept bone scale is an open question; morph targets are the safe subset.
- **Delivery**: (a) a streamed pose/weights feed over the daemon protocol or a standard live-link style endpoint, with an engine-side plugin; (b) recorded clips exported as glTF animation (FBX later). Engine(s) to support first: open question.
- Output is sampled at a fixed rate with timestamps; no Blender-specific conventions leak into the stream (conversion at the edges).

### Live → Transfer workflow
Live sessions can record a Take (stream plus source video). That Take can be re-processed in Transfer mode later and sent to Blender as animation priors. The Perception Stream records which mode and model tier produced each frame.

## Shared invariants
- Same schema, same topologies, same Physical Body, same Retarget Rig, same `s` semantics (`s = 0` is physical realism in both).
- A Live model is never allowed to depend on future context beyond its declared lookahead; this is checked by a causality test (perturb frame *t+k*, output at *t* must not change for *k >* lookahead).
- **Live gap** is tracked as a metric: error of Live output vs Transfer output on the same Take, per model tier. A change that widens the gap or breaks the budget fails the benchmark gate.
  - Implemented in `mocap_train::gap` for detection boxes, the only head that exists; OKS-AP, tracking error and foot skate per tier arrive with those heads.
  - ~~Caveat before any gap number is quoted~~ — **resolved** (`CORE-3`, `RIG-3`): one hysteresis band, read by both modes, which now plant a foot over the same interval on the same clip. `RIG-3` also found the disagreement was mostly a **speed** term D5 never mentioned (Transfer stricter by 0.3 m/s, a 5-frame difference against the height half's 1 frame). A 2.0 mm residual remains on the release edge, from a held lock holding the solved heel below the measurement — lock feedback, not a threshold.

## Verification
- **Budget benchmark** (`mocap bench --mode live`): runs a reference Take at camera rate and reports GPU/CPU/VRAM use, p50/p99 frame time and end-to-end latency, on each supported backend. CI gate on the CPU-side parts; GPU parts run on a labelled runner.
  - The CPU-side parts are implemented ([mocap-cli](../crates/mocap-cli/SPEC.md)). GPU utilisation and VRAM are reported as *not measured*, never as zero, and a Live verdict needs every cap respected **and** every figure measured — so the verdict today is **undecided**, not a pass, and stays that way until there is a machine with a working driver and a confirmed reference machine.
- **Causality test** for every Live model and filter.
- **Distillation quality**: Live vs Transfer metrics (OKS-AP, tracking error, foot skate) per tier.

## Open questions
- Which game engine first (Unity, Unreal, Godot) and which delivery path (live-link style plugin vs glTF/FBX clips vs both)?
- Whether "20 % usage" applies to GPU and CPU both, or to GPU only. (The reference machine itself is no longer an open question: [DEC-11](adr/dec-11-reference-machine.md) ruled that none is confirmed and the verdict stays *undecided*.)
- Is 20 % of VRAM achievable with two or three cameras and a policy on a shared device, or does it force one camera?
- Where does the motion prior sit in Live mode (a causal variant, or dropped)?
