# mocap-train

Status: implemented against stub backends, unvalidated · Owner: freya · Last revised: 2026-12-05

## Training infrastructure
- Training loop in `mocap-train` using Burn's learner abstractions where suitable, otherwise a custom loop (needed for SAM's two-step closure).
- Checkpointing: best-by-validation-metric plus last; resumable runs (the prototype had this commented out).
- Experiment tracking: structured `tracing` logs plus metrics written to disk (and optionally MLflow-compatible output, since the prototype used MLflow).
- CLI: `mocap train <config.toml>`, `mocap eval`, `mocap export`.

### Landed
Framework-free throughout: this crate owns `TrainBackend` and must never depend on `burn` (enforced by `tools/check_deps.py`). Every loop below is tested against stub backends, so the whole crate runs without a GPU or a dataset.

- `backend`: the `TrainBackend` seam (`train_step`, `eval_step`, `predict`, `save_state`, `load_state`).
- `fit`: epochs, cosine LR, validation, best/last checkpoints, resume, per-epoch metric rows.
- `schedule`: `cosine_lr` (closed form, `eta_min` is a floor the schedule never crosses, steps past `t_max` hold it) and `warmup_cosine_lr` (linear warmup to the peak, then the anneal over what is left). The recipe's "lr 0.1, 50 epochs, cosine to 1e-5" is the default.
- `checkpoint`: the envelope (`"MCKP"`, version, epoch, monitored metric, opaque state). `epoch` is the *last completed* epoch, so a run that died part-way through the next one redoes it; `best_or` reads a NaN monitored metric as "no best yet", without which a resume from an epoch that had no valid samples could never write `best.ckpt` again.
- `loss`: the scalar oracle for the IoU family, the reference `mocap_burn::iou` is tested against. Its edges are now pinned, because they are the port's contract: identical boxes are zero for every kind, disjoint boxes saturate the IoU term at 1 and every other kind adds a penalty beyond it, a contained box scores its area ratio either way round, a zero-area prediction scores as no overlap, and **two zero-area boxes are NaN** — degenerate pairs must be filtered by the caller, which is what the Burn port's L1 pull does. One trap is pinned deliberately: for an **inverted** box (`x1 < x0`) GIoU's enclosing-area term goes negative and cancels the IoU term exactly, so an inverted box looks *perfect* to GIoU. Hence the port requires positive width and height rather than trusting `|area| > eps`.
- `eval`: detection metrics (precision, recall, F1, mean matched IoU) by greedy one-to-one IoU matching.
- `metrics`: the on-disk experiment record (see below).
- `gap`: the Live gap (see below).
- `distill`: the distillation loop (see below).
- `feature_cache`: cache validity and head-only fit (see below).
- `export`: the inference envelope (see below).

### Metrics on disk
`<run_prefix>/metrics.csv`, a header plus one row per *(run, epoch, metric)* triple: `run,epoch,metric,value`. The long shape is the decision:
- a run that gains a metric (a Live gap, a distillation agreement term) does not change the file's columns, so an append after a resume never rewrites earlier epochs;
- appends are **resumable**: rows already on disk are dropped, so an epoch redone after a resume is neither duplicated nor lost, and a final row cut short by a crash (no trailing newline) is dropped on read and may be written again;
- it is the shape MLflow's run history has (`run`, `key`, `step`, `value`), so an exporter stays possible **without this format committing to one**. Whether to keep MLflow-compatible tracking at all is still open ([open questions](../../docs/open-questions.md)); nothing here depends on the answer.
- Plain text with no quoting rules: a comma, quote or newline in a run or metric name is rejected on write rather than corrupting the file.

`fit` also still writes `history.csv`, a wide-form convenience view of the session that wrote it; `metrics.csv` is the record that survives a resume.

## Distillation
Live student models are trained against Transfer teachers (soft targets, feature matching) with the same loop and checkpoint format. The evaluation harness reports the **Live gap** (student vs teacher on the same data) next to the usual metrics.

### Landed: the loop and the seam
`distill::distill` is the loop; the losses are not here. Soft-target and feature-matching losses are tensor arithmetic over the student's own activations and live in `mocap-burn` (its SPEC: "Distillation losses … live in `mocap-burn`, the loop is in `mocap-train`"). The seam is two traits:
- `Teacher::teach(batch) -> TeacherOutput` — soft targets (`[N, M, 4]` boxes) plus, optionally, intermediate feature maps for feature matching. `BoxTeacher` adapts any `TrainBackend` into a soft-target-only teacher.
- `DistillBackend::distill_step(batch, teacher, lr, teacher_weight)` — one student step. Temperature, which maps to match and how hard and soft targets are mixed are the backend's business; the loop passes `teacher_weight` through.

The teacher is evaluated, never trained, and **a teacher failure is fatal**: a loop that carried on without its teacher would train on hard targets alone and report an unrelated gap. Student failures during validation are tolerated and counted, as in `gap`; during training they are fatal, since that is the model being fitted. `best.ckpt` is chosen by the smallest Live gap in F1 rather than the lowest absolute loss, so the kept student is the one that tracks its teacher most closely.

### Landed: the Live gap
`gap::live_gap` runs the same data through both backends and reports, per metric:
- the **gap**, teacher minus student against the ground truth — what the benchmark gate in [modes](../../docs/modes.md) watches;
- the **agreement**, the student's predictions matched against the teacher's own predictions instead of the ground truth. It is what distillation directly optimises, and it is defined where there is no ground truth at all (an unlabelled Take).

The property that matters most holds exactly: for the same backend on both sides the gap is `0.0` in every metric and agreement is `1.0`. A student that fails on some batches is tolerated — those batches are dropped **for both sides**, so the difference stays a comparison on identical data, and the count is reported as `student_failed_batches`; losing every batch is an error. `GapAccumulator` is the batch-by-batch form the distillation loop uses to report the gap per epoch without a second pass.

Not yet done: the gap is currently over detection boxes, the only head that exists. OKS-AP, tracking error and foot skate per tier (the full list in [modes](../../docs/modes.md)) arrive with those heads. The causality test for Live models is `mocap-burn`'s and `mocap-vision`'s side, not this crate's.

## Feature cache (head-only training)
Replaces the prototype's `trainings/dataset_embedding.py`. A frozen backbone produces the same features every epoch, so step (a) of the two-step recipe — freeze the backbone, train the head — can read features from disk.

**Landed here (the training-loop side)**: the rules that decide a cache may be used.
- `CacheKey` names every input to the features: dataset and revision, backbone and the identity of its weights, which feature maps were kept, input size, box slots and the preprocessing. `CacheKey::fingerprint` is an FNV-1a hash over exactly those, in the same spirit as the body-description hash an RL checkpoint records.
- `CacheManifest` is what a built cache records about itself; `status` compares it against the run's key and returns `Valid`, `Missing`, or `Stale { reason }` — a changed backbone, changed preprocessing, a different set of layers, a layout-version bump or an entry count that does not match the dataset (an incomplete cache). Augmentation is never cacheable: it changes the input per epoch, so a key declaring one is refused outright.
- `fit_head_only` refuses to start unless the cache is `Valid`. That refusal is the point: a head trained on features from another backbone, another preprocessing or a half-written cache trains happily and reports perfectly normal numbers, and is wrong.
- `FeatureStore` / `CachedFeatures` / `FeatureBatch` / `HeadOnlyBackend` are the seam; the tests drive it with an in-memory feature store.

**Blocked, pending `mocap-data`**: the cache *storage* — encoding feature tensors, laying them out under `ObjectStore`, writing the manifest while building, and the `FeatureStore` implementation over a real store — belongs to `mocap-data`, whose SPEC owns the feature cache as a dataset concern, and is being built there concurrently. When it lands, the remaining work on this side is one `ObjectStore`-backed `FeatureStore` wired into `fit_head_only`, plus a builder pass that runs the frozen backbone once and writes the manifest this module already validates. No change to the rules above is expected.

## Export
`mocap export` ships an inference artefact: `"MEXP"`, version, header length, a `key=value` text header, then the opaque payload. The header is text because an export outlives the build that wrote it and must be inspectable without this crate; the payload is opaque because its contents are a framework matter.

**Landed**: the envelope, `ExportMeta` (model, backbone, tier, precision, source epoch, fixed `[N, C, H, W]` inference shape, box slots, box parameterisation, `fused`, `lookahead`), the conventional file name (`face-detector.live-int8.mexp`) and the validity checks that need no framework — non-empty metadata with no header separators, a known box parameterisation, a non-empty payload, a 3-channel inference shape with no zero extent, at least one box slot, and two cross-checks against the mode the artefact claims to serve:
- a **Live** export must be `fused` — it goes to an engine, so the graph has to be fixed and the multi-branch blocks folded;
- a **Transfer** export may not declare a lookahead — it sees the whole clip, and declaring one usually means the tier is wrong.

**Not here, by design** (`mocap-burn`'s SPEC): folding multi-branch blocks into plain convolutions, and the optional f16/int8 quantisation. This side records what was done and refuses an artefact whose metadata contradicts it.

**Not wired**: `mocap-cli` still exits `NOT_YET` for `export`; that crate is owned elsewhere and the wiring diff is reported rather than applied.

## Blocked
- **Real training runs**: no datasets locally; they are pending in S3 and `mocap-data` has no `S3Store` yet. Every loop here is therefore exercised against deterministic stub backends only.
- **Anything needing a GPU**: the development machine has Intel integrated graphics with no Vulkan ICD, so the `wgpu` path is unrun (`mocap-burn`'s M1 performance gate with it).
- **The OpenPose / OpenSeeFace annotation port**: needs external programs.

## Open questions
- MLflow compatibility worth the effort, or plain metric files only? Unresolved; `metrics.csv` is deliberately a format an exporter *could* target without the question being answered.
- Should the Live gap be monitored on the agreement term or on the gap against ground truth when choosing `best.ckpt`? Currently the gap in F1.
