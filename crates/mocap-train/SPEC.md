# mocap-train

Status: implemented against stub backends, unvalidated · Owner: freya · Last revised: 2026-12-28

## Training infrastructure
- Training loop in `mocap-train` using Burn's learner abstractions where suitable, otherwise a custom loop (needed for SAM's two-step closure).
- Checkpointing: best-by-validation-metric plus last; resumable runs (the prototype had this commented out).
- Experiment tracking: structured `tracing` logs plus metrics written to disk. The prototype used MLflow; the "optionally MLflow-compatible output" this line used to allow is **decided against** (`TRAIN-4`, below) — the on-disk shape stays exporter-friendly and no tracking client is taken on.
- CLI: `mocap train <config.toml>`, `mocap eval`, `mocap export`.

### Landed
Framework-free throughout: this crate owns `TrainBackend` and must never depend on `burn` (enforced by `tools/check_deps.py`). Every loop below is tested against stub backends, so the whole crate runs without a GPU or a dataset.

- `backend`: the `TrainBackend` seam (`train_step`, `eval_step`, `predict`, `save_state`, `load_state`) and, separately, the `PoseBackend` seam (`predict_keypoints`) a keypoint head implements as well.
- `fit`: epochs, cosine LR, validation, best/last checkpoints, resume, per-epoch metric rows.
- `schedule`: `cosine_lr` (closed form, `eta_min` is a floor the schedule never crosses, steps past `t_max` hold it) and `warmup_cosine_lr` (linear warmup to the peak, then the anneal over what is left). The recipe's "lr 0.1, 50 epochs, cosine to 1e-5" is the default.
- `checkpoint`: the envelope (`"MCKP"`, version, epoch, monitored metric, opaque state). `epoch` is the *last completed* epoch, so a run that died part-way through the next one redoes it; `best_or` reads a NaN monitored metric as "no best yet", without which a resume from an epoch that had no valid samples could never write `best.ckpt` again.
- `loss`: the scalar oracle for the IoU family, the reference `mocap_burn::iou` is tested against. Its edges are now pinned, because they are the port's contract: identical boxes are zero for every kind, disjoint boxes saturate the IoU term at 1 and every other kind adds a penalty beyond it, a contained box scores its area ratio either way round, a zero-area prediction scores as no overlap, and **two zero-area boxes are NaN** — degenerate pairs must be filtered by the caller, which is what the Burn port's L1 pull does. One trap is pinned deliberately: for an **inverted** box (`x1 < x0`) GIoU's enclosing-area term goes negative and cancels the IoU term exactly, so an inverted box looks *perfect* to GIoU. Hence the port requires positive width and height rather than trusting `|area| > eps`.
- `eval`: detection metrics (precision, recall, F1, mean matched IoU) by greedy one-to-one IoU matching.
- `pose`: the keypoint metrics — OKS-AP, PCKh, NME — each with its normalisation (see below).
- `metrics`: the on-disk experiment record (see below).
- `gap`: the Live gap (see below).
- `distill`: the distillation loop (see below).
- `feature_cache`: cache validity, the store-backed cache and its builder, and head-only fit (see below).
- `export`: the inference envelope (see below).

### Metrics on disk
`<run_prefix>/metrics.csv`, a header plus one row per *(run, epoch, metric)* triple: `run,epoch,metric,value`. The long shape is the decision:
- a run that gains a metric (a Live gap, a distillation agreement term) does not change the file's columns, so an append after a resume never rewrites earlier epochs;
- appends are **resumable**: rows already on disk are dropped, so an epoch redone after a resume is neither duplicated nor lost, and a final row cut short by a crash (no trailing newline) is dropped on read and may be written again;
- it is the shape MLflow's run history has (`run`, `key`, `step`, `value`), which is deliberate and is **not** a tracking dependency — see the decision below.
- Plain text with no quoting rules: a comma, quote or newline in a run or metric name is rejected on write rather than corrupting the file.

### Decided: plain metric files, no tracking dependency (`TRAIN-4`)
The hedge is removed. **Experiment tracking here is `metrics.csv` plus structured `tracing` logs, and nothing else.** No MLflow, no tracking client, no server.

The reasoning, in the order it decides the question:
- the only thing a tracking server would add over the file is a UI and a query language, and there is nothing to query: no real training run has ever happened here (see **Blocked**), so the entire corpus of metrics is stub output from unit tests;
- a tracking client is a dependency that fails at run time — a URI to configure, an endpoint to be unreachable, a process to outlive the run — in a crate whose whole design is seams that can be exercised on a CPU with no services. `fit` must not be able to fail because a tracking server is down;
- the long shape already *is* the interchange format. One row of `metrics.csv` is exactly one `log_metric(key, value, step)` call: `metric` → `key`, `epoch` → `step`, `value` → `value`, `run` → the run the call belongs to. Nothing is lost by not calling it.

**What someone who wants MLflow does**: writes an exporter against the documented shape — read `<run_prefix>/metrics.csv`, one `log_metric` per row, grouped by `run`. It needs nothing from this crate but the file, it lives wherever that person's tooling lives, and it cannot break a training run by failing. That is the whole of the compatibility promise, and the format keeps it without naming MLflow in a manifest.

`fit` also still writes `history.csv`, a wide-form convenience view of the session that wrote it; `metrics.csv` is the record that survives a resume.

## Distillation
Live student models are trained against Transfer teachers (soft targets, feature matching) with the same loop and checkpoint format. The evaluation harness reports the **Live gap** (student vs teacher on the same data) next to the usual metrics.

### Landed: the loop and the seam
`distill::distill` is the loop; the losses are not here. Soft-target and feature-matching losses are tensor arithmetic over the student's own activations and live in `mocap-burn` (its SPEC: "Distillation losses … live in `mocap-burn`, the loop is in `mocap-train`"). The seam is two traits:
- `Teacher::teach(batch) -> TeacherOutput` — soft targets (`[N, M, 4]` boxes) plus, optionally, intermediate feature maps for feature matching. `BoxTeacher` adapts any `TrainBackend` into a soft-target-only teacher.
- `DistillBackend::distill_step(batch, teacher, lr, teacher_weight)` — one student step. Temperature, which maps to match and how hard and soft targets are mixed are the backend's business; the loop passes `teacher_weight` through.

The teacher is evaluated, never trained, and **a teacher failure is fatal**: a loop that carried on without its teacher would train on hard targets alone and report an unrelated gap. Student failures during validation are tolerated and counted, as in `gap`; during training they are fatal, since that is the model being fitted. `best.ckpt` is chosen by the smallest Live gap in F1 rather than the lowest absolute loss, so the kept student is the one that tracks its teacher most closely.

### Landed: the Live gap (detection boxes)
`gap::live_gap` runs the same data through both backends and reports, per metric:
- the **gap**, teacher minus student against the ground truth — what the benchmark gate in [modes](../../docs/modes.md) watches;
- the **agreement**, the student's predictions matched against the teacher's own predictions instead of the ground truth. It is what distillation directly optimises, and it is defined where there is no ground truth at all (an unlabelled Take).

The property that matters most holds exactly: for the same backend on both sides the gap is `0.0` in every metric and agreement is `1.0`. A student that fails on some batches is tolerated — those batches are dropped **for both sides**, so the difference stays a comparison on identical data, and the count is reported as `student_failed_batches`; losing every batch is an error. `GapAccumulator` is the batch-by-batch form the distillation loop uses to report the gap per epoch without a second pass.

The causality test for Live models is `mocap-burn`'s and `mocap-vision`'s side, not this crate's.

### Landed: the pose metrics, and what each one divides by
`pose` holds three keypoint metrics. All three are a distance over a scale, and **the scale is the metric**: computed with another benchmark's normaliser each one still lands in the right range and still moves the right way, and is a different number that cannot be compared to any published figure. So each normaliser is named here and in the module docs, and where this workspace cannot reproduce the published one that is said rather than approximated.

| Metric | Benchmark | Normaliser used | Deviation from the published protocol |
| --- | --- | --- | --- |
| **OKS-AP** | COCO keypoints | per-keypoint `k_i = 2 σ_i` from COCO's own 17 sigmas, object scale `s² = box area × 0.53` | COCO's `s²` is the **segmentation** area; no reader here produces masks, so the box-area substitution common keypoint toolkits use stands in. And the slots are **unranked**, so "AP" is the mean over COCO's ten OKS thresholds (`0.50:0.05:0.95`) of the precision at each — COCO's threshold averaging without COCO's score integration. `AR` is the same over recall |
| **PCKh** | MPII Human Pose | the **head segment**, `upper_neck`→`head_top` (indices 8 and 9 of `mpii16`), tolerance `0.5 ×` it | MPII normalises by `0.6 ×` the diagonal of the annotated **head rectangle**, which `mocap_data::mpii` does not read (its records are 16 joints, `joints_vis`, optionally `center`/`scale`). `head_size_from_head_rect` is there for a caller that has the rectangle; nothing here does |
| **NME** | WFLW (and 300W) | **inter-ocular**: the outer eye corners, `wflw98` points 60 and 72 | None, beyond the choice itself: WFLW's inter-pupil variant (points 96, 97) gives a different number for the same predictions, so which normaliser a figure used is part of the figure. A box normaliser (`sqrt(w·h)`) is available for a topology with no eye corners |

That the eye corners are 60 and 72 is not two numbers typed in and trusted: `mocap_core::flip`'s `wflw98` map sends 60 to 72, so a test pins them as one mirrored pair — the same landmark on the two sides of the face.

Each is asserted against a **hand-computed** case, not a self-consistent one:
- OKS twice. A two-point toy with `σ = 0.05` (`k = 0.1`), `s² = 1` and a `0.1` displacement puts the exponent at exactly `-0.5`, so OKS is `(1 + e^-0.5)/2 = 0.8032653`. Then COCO's *own* numbers: a 100 × 100 box gives `s² = 5300`, the nose's `σ₀ = 0.026` gives `k₀ = 0.052`, and the displacement `d = s·k₀ = 3.785657` puts a single labelled point at `e^-0.5 = 0.6065307` — which pins the sigma table, the `k = 2σ` convention and the `0.53` factor together.
- PCKh over a `0.25`-long head segment: tolerance `0.125`, point errors `0`, `0.0625`, `0.125` (exactly on the boundary, which counts) and `0.25`, so `3/4 = 0.75`. Every coordinate is an exact binary fraction so the boundary case is the boundary and not a rounding of it.
- NME over a `0.5` normaliser with errors `0`, `0`, `0.05` (a 3-4-5 displacement) and `0.1`: mean `0.0375`, NME `0.075`. And the box normaliser is `sqrt(w·h)`: a 2 × 8 box normalises by 4.
- Matching, likewise hand-computed: two predictions and two targets where one pair is exact and the other is the `0.8032653` case match at `0.50` (`tp = 2`, mean OKS `0.9016327`) and only the exact pair survives at `0.85` (`tp = 1`, `fp = 1`, `fn = 1`).

A protocol declares only what its benchmark publishes: `coco17` has sigmas and no head segment, `mpii16` has a head segment and no published sigmas, `wflw98` has eye corners and neither. A metric a protocol does not define is **not reported** — no value, no row in `metrics.csv` — rather than reported with a borrowed normaliser, and a test asserts each preset's `None`s. Refusals, not numbers: a length mismatch (the points are not the topology the sigmas are for), a missing point index, and a zero or NaN normaliser — the object scale, the head size, the inter-ocular distance, or a per-keypoint sigma — are all typed errors. The sigma case is the one worth naming: left to the arithmetic, `k = 0` divides by zero and reads back as a perfect score rather than a missing normaliser. An object whose *own* head segment or eye corners are unlabelled is skipped as the published evaluations skip it, and the skip is counted (`pckh_skipped`, `nme_skipped`), not absorbed.

Accumulation is stated too, because it is also a convention: OKS-AP/AR micro-average TP/FP/FN per threshold over every object, PCKh micro-averages correct points over labelled points, and NME macro-averages the per-object NME over objects — which is how WFLW and 300W report it. A per-point micro-average of NME is a different number whenever objects have different numbers of labelled points, because it weights each object by how much of it was annotated.

### Landed: the Live gap over the pose metrics
`gap::live_pose_gap` is the box gap's shape over `PoseMetricSet`, through a second seam, `backend::PoseBackend` (`[N, 3, H, W]` images in, `[N, M, K, 3]` poses out). The seam is separate from `TrainBackend` so a detector-only backend stays complete and a pose head does not have to invent boxes to be measured. It reads batches through `DataLoader`, as the box gap does: `mocap_data::Batch` collates landmarks too (`DATA-7`), into a `BatchKeypoints` carrying the topology, `[N, M, K, 3]` and the same per-point accessor this metric reads off an `Example`.

**The property the box gap holds is preserved exactly**: for the same backend on both sides the gap is `0.0` in every reported metric and the agreement is perfect. Over pose metrics "perfect" is four `1.0`s and a `0.0` — `PoseMetricSet::PERFECT_AGREEMENT` — because **NME is an error term, not a similarity**, and both halves are asserted by equality against the whole set, not by a tolerance. The same fact sets the gap's sign convention: the gap is `teacher − student` for the similarity metrics and `student − teacher` for NME, so positive always means the student is behind.

The gap is read through `predict_keypoints` on both sides and **nothing in the test trains**, which is `BURN-2`'s finding applied: reading a student/teacher disagreement through the *eval* path reads whatever the two models' BatchNorm running statistics have converged to, and that moved the number more than thirty distillation steps did. A gap read through the prediction path on models that are not being updated cannot drift that way.

**Reading through the loader is what `TRAIN-5` was**, and it has two consequences, both asserted:
- an example from a **landmark-free** dataset arrives inside a mixed batch as a block of `Absent` points, which `annotated_targets`' unlabelled-point filter drops to `None`: it contributes no object and no metric, where reading `Example`s refused the whole run over it. What that costs is measured rather than assumed: PCKh and NME are untouched (they need a slot with both a prediction and a target, and an `Absent` block has neither), but OKS is a *detection* metric, so a pose predicted on an unannotated example is an unmatched detection — a half-annotated corpus halves the OKS-AP of a side that was matching everything. The gap stays a fair comparison, because both sides collect the same unmatched detections; the absolute OKS is not comparable across corpus mixtures. A batch in which *nothing* is annotated carries no keypoints at all and is still refused, because there is nothing there to score against.
- the topology is the **batch's**, not the example's, so there are now three refusals of the same mistake and the earliest one wins. `DataLoader::checked` refuses a dataset that *declares* two topologies before a single example is read (asserted by a dataset that counts its reads); `Batch::collate` refuses a batch that straddles two of them, which is the backstop for a dataset that declares nothing — the default; and the gap itself refuses a batch whose single topology is not the one the protocol normalises for. Nothing that used to be *counted* became fatal: a per-example topology mismatch was already a refusal here, not a skip (the `TRAIN-5` row said otherwise and was wrong).

The rest is the box gap's behaviour and is asserted the same way: a student failure drops the batch **for both sides** and is counted, losing every batch is an error, a teacher failure is fatal, an empty dataset is refused. Two refusals are new. A batch whose keypoints are not the protocol's topology (or not its point count) is refused **by name**, because scoring it would be this protocol's normalisers applied to another topology's points, which is exactly the failure the whole module is written against. And a backend that answers with the wrong rank, the wrong batch size, or a point count the other side does not share is refused too: every metric indexes by point, so a mis-chunked row would score coordinates against each other in the wrong order and still produce a number.

The agreement term is defined with no ground truth at all, as the box agreement is: the teacher's predicted pose becomes the target, every point of it counts as labelled, and its scales come from the bounds of its own points. That means an agreement OKS and a gap OKS use different object scales and are **not the same measurement** — they answer different questions, which is why they are reported side by side rather than compared.

### Scoping: which of `modes.md`'s gap list lives here
[modes](../../docs/modes.md) gates distillation quality on "Live vs Transfer metrics (OKS-AP, tracking error, foot skate) per tier". Exactly one of those three can be hosted here:

- **OKS-AP — here**, and with it **PCKh** and **NME**, which that list does not name but which are the published metrics of the other two keypoint topologies this project reads (`mpii16`, `wflw98`); a gate over a landmark head needs one of them and not OKS. All three are per-frame 2D image-space metrics over predicted keypoints, computable from `mocap-core` topologies and `mocap-data` examples, which is all this crate is allowed to name (dependency rule: `core, data, io, vision`, enforced by `tools/check_deps.py`).
- **Tracking error — not here.** It is a temporal metric over an identity's trajectory across a Take, which belongs with the tracker/policy side (`mocap-rl`). This crate **may not depend on it**, and reimplementing it here would be a second definition of someone else's metric, which is worse than not having it.
- **Foot skate — not here.** It is defined over a solved skeleton's foot contacts in world space, over `mocap-physics`' ground and contact model (and the hysteresis band `CORE-3`/`RIG-3` settled). Same dependency rule, same reason.

So the full `modes.md` gate is assembled by whoever can depend on all of those crates — the benchmark harness in `mocap-cli`, which already is the only crate allowed to depend on both `mocap-burn` and this one — and `mocap-train` contributes the keypoint-accuracy part of it. That split is the deliverable, not a caveat: the two metrics missing here are missing **by the dependency rule**, not by omission, and a `mocap-train` that grew a foot-skate metric would be the rule being broken.

### What no pose metric here has ever been
**No metric here has been computed on a real prediction.** Every number above comes from a stub backend over hand-made examples: the stubs read the target out of a synthetic image and displace it by a known amount, so the metrics are being checked against arithmetic, which is all they can be checked against without a corpus and a trained head. There is no pose head in `mocap-burn` yet (`BURN-5`), so nothing has produced a keypoint this crate did not write itself.

And the risk the hand-computed cases reduce but do not remove: **a normaliser that is wrong looks perfectly healthy.** Every assertion here pins the arithmetic given a normaliser; nothing pins the normaliser against the benchmark's own published output, because that needs the benchmark's data and a reference implementation to compare to. The `0.53` area substitution, the head *segment* standing in for the head *rectangle*, and the unranked-slot reading of "AP" are each a stated deviation — a figure from here is this workspace's number, not a COCO, MPII or WFLW number, and must not be quoted as one.

## Feature cache (head-only training)
Replaces the prototype's `trainings/dataset_embedding.py`. A frozen backbone produces the same features every epoch, so step (a) of the two-step recipe — freeze the backbone, train the head — can read features from disk.

**Landed here (the training-loop side)**: the rules that decide a cache may be used.
- `CacheKey` names every input to the features: dataset and revision, backbone and the identity of its weights, which feature maps were kept, input size, box slots and the preprocessing. `CacheKey::fingerprint` is an FNV-1a hash over exactly those, in the same spirit as the body-description hash an RL checkpoint records.
- `CacheManifest` is what a built cache records about itself; `status` compares it against the run's key and returns `Valid`, `Missing`, or `Stale { reason }` — a changed backbone, changed preprocessing, a different set of layers, a layout-version bump or an entry count that does not match the dataset (an incomplete cache). Augmentation is never cacheable: it changes the input per epoch, so a key declaring one is refused outright.
- `fit_head_only` refuses to start unless the cache is `Valid`. That refusal is the point: a head trained on features from another backbone, another preprocessing or a half-written cache trains happily and reports perfectly normal numbers, and is wrong.
- `FeatureStore` / `CachedFeatures` / `FeatureBatch` / `HeadOnlyBackend` are the seam; the tests drive it with an in-memory feature store.

**Landed: the storage side, and nothing in the rules had to change for it.** `mocap-data` holds the layout (its SPEC owns the feature cache as a dataset concern: entries, `part` sub-namespaces, one manifest written last, an `entry_count` taken from the store). This crate derives the path from the key and reads and writes through it:

- `CacheKey::cache` is the derivation: the cache of a key lives at `<root>/<backbone>/<fingerprint>`, with a part per cached layer under `maps/<layer>` and one for the boxes at `targets`. The path is a function of everything that produced the features, so a run can only ever address the cache its *own* inputs would have written — a test asserts the derived manifest key is the one `status` already read.
- `StoredFeatures` is the `FeatureStore` over an `ObjectStore`: sample ids in the caller's order (the split's, not the store's listing order), so a train and a validation view of one cache are two `StoredFeatures` over two id lists. It takes the per-layer shapes from the manifest and refuses an entry that disagrees with them; an entry the manifest counted but the store does not hold is an error naming the layer and the sample, never a miss. Opening an **unsealed** cache is refused: there is no manifest, so nothing says what shape its entries have, and the build that wrote it did not finish.
- `build_cache` is the builder pass: it runs the frozen backbone once per sample, writes every entry, and only then seals the cache with the manifest — whose entry count it reads back out of the store rather than taking from the sample list it was handed. It refuses, before a single forward pass, a key declaring an augmentation; mid-build, an example that is not the input size or box-slot count the key declares (the key would be describing features it did not produce), a backbone returning the wrong number of maps, and a map whose shape drifts between samples. A refused build seals nothing.
- `FrozenBackbone` is the seam the builder runs on — one forward pass, maps out — for the same reason `HeadOnlyBackend` is one: this crate must never depend on `burn`. "Frozen" is the caller's promise and not checkable from here: nothing in the trait can train, but nothing stops an implementation returning different features for the same sample, and a cache built from one would be wrong in a way no rule here detects.

**An interrupted build never reads as `Valid`, and that is asserted by building the failure.** A build killed partway leaves entries with no manifest, which `status` reports as `Missing` — not even for the entries it did write, since there is nothing to validate against. A build driven over fewer samples than the dataset has finishes and therefore seals, honestly, with the count the store holds; `status` reports it `Stale` for the full run and `fit_head_only` refuses to start. The tests kill a build at sample 20 of 48 (asserting the 19 entries are there and the seal is not) and seal a 24-entry cache against a 48-sample run. `fit_head_only` itself did not change: it still refuses anything but `Valid`, now over a store-backed cache, and a head-only run over `StoredFeatures` reproduces the in-memory run's history exactly — the store is storage and nothing else.

Refusals asserted by name: a cache built with one set of backbone weights, or one backbone, is `Missing` to another and the refusal names the backbone and the prefix it looked under; the same manifest *copied* to where another preprocessing would look is `Stale` with both fingerprints in the reason, so the refusal does not depend on the path alone.

**What no cache here has ever been.** **No cache has ever been built from a real dataset or a real backbone.** `build_cache` has only ever run a stub backbone over hand-made examples, and the features in every cache written so far are whatever that stub produced; `StoredFeatures` has only ever read them back. Nothing here has measured a speed-up, because there is no corpus and no backbone to be slow — until there is, the cache's value is the refusal, not the saved epoch. The one thing the fixtures do pin is that the rules and the storage agree on where a cache lives and what makes it usable.

## Export
`mocap export` ships an inference artefact: `"MEXP"`, version, header length, a `key=value` text header, then the opaque payload. The header is text because an export outlives the build that wrote it and must be inspectable without this crate; the payload is opaque because its contents are a framework matter.

**Landed**: the envelope, `ExportMeta` (model, backbone, tier, precision, source epoch, fixed `[N, C, H, W]` inference shape, box slots, box parameterisation, `fused`, `lookahead`, `calibrated`), the conventional file name (`face-detector.live-int8.mexp`) and the validity checks that need no framework — non-empty metadata with no header separators, a known box parameterisation, a non-empty payload, a 3-channel inference shape with no zero extent, at least one box slot, and three cross-checks against the mode the artefact claims to serve:
- a **Live** export must be `fused` — it goes to an engine, so the graph has to be fixed and the multi-branch blocks folded;
- a **Transfer** export may not declare a lookahead — it sees the whole clip, and declaring one usually means the tier is wrong;
- an **int8 Live** export must name what calibrated its activations, and nothing else may (`BURN-8`, below).

**Not here, by design** (`mocap-burn`'s SPEC): folding multi-branch blocks into plain convolutions, and the optional f16/int8 quantisation. This side records what was done and refuses an artefact whose metadata contradicts it.

**Wired, and nothing here had to change for it.** `mocap export --mode live` now writes a `fused` artefact at `f32`, `f16` or `int8`. The envelope already expressed all of it — `Export::new` takes the payload as opaque bytes, `Precision` already had the three values, and the two cross-checks were already the right ones — so `mocap-cli` is what closed the gap: it is the only crate allowed to depend on both `mocap-burn` and this one, and it hands `BurnTrainer::export_weights()`'s bytes to `Export::new` with metadata read off the fold. The one change here was making `Precision::as_str` public, so a caller can name a precision it could not honour in its own refusal. The payload is produced there because **this crate must never depend on `burn`** (`tools/check_deps.py`), which is the whole reason the seam has this shape.

**An int8 Live artefact names its calibration, or it is refused (`BURN-8`).** int8 has two halves — the weights, whose range is in the weight, and the activations, whose range exists only in a forward pass over data — and until this the envelope could not tell them apart: `precision = int8` was accepted around any payload, so a weight-only artefact and a calibrated one had the same header. `ExportMeta::calibrated` is the record of the second half: `Calibrated { sites, split, size }`, the number of activation sites the payload carries an int8 scale for and the batch the one calibration pass saw, named the way a run spec names it. In the header it is `activation_sites`, `calibration_split` and `calibration_size`; an artefact with f32 activations writes `activation_sites=0` and neither of the other two, so it says so rather than saying nothing. The rules, each asserted by name:
- an int8 Live export with no calibration is refused as weight-only (`an_int8_live_export_without_a_calibration_is_refused_as_weight_only`);
- a calibration on anything but an int8 Live export is refused, as is one with no sites, no images, or a split that is empty or would break the header (`a_calibration_is_refused_where_it_cannot_be_true`);
- the record round-trips, and a header naming a batch without sites or sites without a batch is malformed (`the_calibration_record_round_trips_in_the_header`);
- the envelope is **version 2** and version 1 is refused (`a_version_1_envelope_is_refused_rather_than_read_as_uncalibrated`): a version 1 header cannot say which kind of int8 it is, and reading it as "f32 activations on purpose" would be a guess. No version 1 artefact of a trained model exists to migrate.

**What the record is not.** It is a claim the writer makes, like `fused`: this crate cannot read the payload, so that `sites` is the number of scales in the payload's manifest is checked by [mocap-cli](../mocap-cli/SPEC.md), which can, and nothing here would catch a hand-built envelope whose header and payload disagree. And it is provenance, not a recipe: `split` and `size` identify the images only together with the run's dataset and seed, which the header does not carry, and the statistic that turned the pass into scales is not recorded either.

**What a valid Live artefact still does not mean.** `fused = true` says the folding pass ran and re-parameterised something; it does not say the result was ever executed anywhere but here. **No folded model has ever run on a GPU or in an engine** (a `wgpu` device opens inside the flake's dev shell since 2026-12-28 — `NN-2`'s smoke check, one multiply-add on an AMD Radeon RX 9070 — and no model has been run on it; `mocap-burn` measures on `flex`), and `precision = int8` on a Live artefact now means weights **and** activations — the exporter calibrates the artefact it writes (`mocap-cli`'s `CLI-9`) and this envelope refuses one that names no calibration (`BURN-8`, above) — but **no runtime has ever applied those scales with an int8 kernel**: `mocap-burn` measures them as int8 storage with f32 arithmetic (`BURN-7`). The deviations `mocap-burn` records (f32 1.1920929e-7, f16 2.2989511e-4, int8 weights 8.848846e-3, int8 weights and activations 8.122176e-3, its measurements) are against this workspace's own f32 output, not against a reference implementation.

## Blocked
- **Real training runs**: no datasets locally. They are pending in S3, and while `mocap-data` now has an `S3Store`, it has never spoken to a bucket — its transport and its request signing are unimplemented seams (`DATA-6`). Every loop here is therefore exercised against deterministic stub backends only.
- **Anything needing a GPU**: unrun, and no longer unrunnable. Since 2026-12-28 the flake's dev shell (`nix develop`) supplies the Vulkan loader and `NN-2`'s smoke check opens the development machine's AMD Radeon RX 9070; nothing in this crate has been run on it (`mocap-burn`'s M1 performance gate with it).
- **The OpenPose / OpenSeeFace annotation port**: needs external programs.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| — | **Real training runs.** Every loop here runs against deterministic stubs. | Needs a corpus and a GPU. The stubs stay as the correctness tests either way. | corpus, GPU | P4 |
| — | **The OpenPose / OpenSeeFace annotation port.** | Needs external programs; out of reach and optional. | external | P4 |

## Open questions
- Should the Live gap be monitored on the agreement term or on the gap against ground truth when choosing `best.ckpt`? Currently the gap in F1.
