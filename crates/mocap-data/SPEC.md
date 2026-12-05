# mocap-data

Status: implemented against fixtures, unvalidated · Owner: freya · Last revised: 2026-12-05

## Object storage
Datasets and checkpoints are addressed by string keys through `ObjectStore` (`get`, `put`, `list`). Implemented: `LocalStore`, `MemoryStore`. The planned dataset source is an S3-compatible bucket from a service: an `S3Store` implementing `ObjectStore` is a pending task that needs the service's endpoint, addressing style (path vs virtual-host) and credential mechanism. Training then needs no code change beyond constructing that store.

The contract is no longer prose. `conformance::check_object_store` is a runnable suite — `get`/`put`/`list` semantics, overwrite, empty and binary values, missing-key errors, awkward characters in keys, rejected key syntax, `list` ordering and prefix filtering — and it records every outcome, so two backends that pass produce identical transcripts. `LocalStore` and `MemoryStore` are asserted to agree that way, and `S3Store` will be held to the same transcript. `store::validate_key` fixes one key syntax for every backend (the S3/POSIX intersection); three things are left deliberately unspecified and are documented in `conformance`: key case sensitivity, a key that is a path prefix of another, and whether re-putting an identical value is a no-op.

## Data layer
Rust readers for: WIDER Face, CelebA, WFLW, COCO 2017 (person keypoints, whole-body, panoptic), MPII, HAKE-Large; FreiHAND/COFW as hand/face extras. Requirements:
- Dataset roots come from config, not constants.
- Each dataset implements a common `Dataset` trait returning an image tensor and a typed annotation struct; a `Combined` adaptor concatenates datasets (as `CombinedDataset` in the prototype).
- Image decode and augmentation on CPU worker threads with prefetch; augmentations ported: colour jitter, Gaussian blur, elastic, posterize, sharpness, autocontrast, plus geometric ones with consistent annotation transforms.
- **Feature cache**: optional precomputed backbone features on disk (replaces `dataset_embedding.py`) for head-only training.
- Train/val split by fixed seed and stored split file to make experiments reproducible.

### Readers: implemented

| dataset | module | annotation format read |
|---|---|---|
| WIDER Face | `wider_face` | `*_bbx_gt.txt`: name, count, one 10-field line per face |
| COCO 2017 person keypoints | `coco` | `person_keypoints_*.json`: `images`/`annotations`/`categories`, xywh boxes, `(x, y, v)` triplets |
| COCO-WholeBody | `coco` (`Layout::WholeBody`) | the same file plus `foot_kpts`/`face_kpts`/`*hand_kpts` and `*_box`/`*_valid`, concatenated to the canonical 133 points |
| COCO panoptic | `coco::parse_panoptic` | `panoptic_*.json` `segments_info` boxes and category ids (the PNG segment maps are not read) |
| WFLW | `wflw` | 207-field lines: 98 landmarks, an **xyxy** rectangle, six 0/1 attributes, image name |
| CelebA | `celeba` | `list_bbox_celeba.txt` (required), `list_landmarks_celeba.txt`, `list_attr_celeba.txt`, joined on the file name |
| MPII | `mpii` | the `trainval.json` conversion the prototype used: `image`/`joints`/`joints_vis`/`center`/`scale` |

`Sample` now carries `keypoints` (one row per box) with a three-state `Visibility`, so landmark datasets fit the common trait. Every reader rejects malformed input with a line number or field path instead of panicking: truncated lines, wrong field counts, non-numeric values, flags outside their domain, inverted boxes, dangling ids and missing files are all covered by tests. JSON is parsed by `serde_json` (already used by `mocap-core`, `mocap-io` and `mocap-rig`); the crate owns no parser. `jsonfield.rs` adds only typed field access, turning a missing member or a type mismatch into a `DataError::Parse` that names the field path, with `serde_json`'s line and column for a malformed document. `serde_json` is built without `unbounded_depth`, so its recursion limit rejects deeply nested input instead of overflowing the stack — a property these readers depend on, and one a test pins down. No `serde_json` type appears in this crate's public API.

**No reader has been validated against real data.** None of these corpora is available in this repository (pending, S3) and they cannot be downloaded, so each reader is tested only against hand-written fixtures that reproduce the documented annotation layout. Three formats where that layout had to be inferred, and so are the likeliest to break first:

- **MPII.** The distribution is a MATLAB `.mat` struct, which is not read at all. The module reads the JSON conversion the prototype consumed; a different conversion with different field names will not parse. MPII ships no box, so one is derived from the visible joints.
- **CelebA.** The header of `list_bbox_celeba.txt` includes the `image_id` column while the landmark and attribute lists leave it out; both are accepted, but the column *count* after the file name is what is validated, not the names. Only the unaligned (`img_celeba`) coordinate convention is assumed.
- **COCO-WholeBody.** The 133-point order (body 17, foot 6, face 68, left hand 21, right hand 21) is taken as canonical; a file that orders the parts differently will parse and be silently wrong, since nothing in the file states the order.

### Readers: not implemented
- **HAKE-Large** — the annotation layout is not documented anywhere in this repository and no sample is available to infer it from. Needs one real annotation file, or the format spec, before a reader can be written.
- **FreiHAND** — same: needs the real `training_xyz.json` / `training_K.json` / MANO parameter layout to write against.
- **COFW** — distributed as a MATLAB v7.3 (HDF5) `.mat` file. Reading it needs an HDF5 reader, which is a third-party dependency this crate does not have. Blocked until the data is converted on the way into the bucket.

### Loading
- `DataLoader` splits the items of one batch across threads and joins.
- `prefetch::PrefetchLoader` is the real worker-thread path: `num_workers` long-lived threads build batches ahead of the consumer, bounded by a `prefetch` depth, and the iterator reassembles out-of-order completions. Its output is asserted byte-identical to `DataLoader`'s for the same `(seed, epoch)`, so `num_workers` is a performance knob and nothing else. A panicking worker surfaces an error rather than hanging; dropping an iterator mid-epoch cancels and joins every worker.
- Augmentations so far: horizontal flip, brightness, contrast. Blur, elastic, posterize, sharpness and autocontrast are still to come, and `Preprocess` does **not** yet carry keypoints into an `Example` — flipping landmarks needs a per-dataset left/right index map that does not exist yet.

### Splits
`split::Split` stores the split as an artefact (`mocap-split 1` text file with `dataset_len`, `seed`, `fractions` and one line per part) instead of relying on the seed alone. Loading validates that the parts are a true partition of `0..dataset_len`, and `Split::subset` refuses a dataset whose length is not the one the split was computed for. `Split::load_or_derive` is the call a run makes: the first run fixes the split, later runs reuse it.

### Feature cache
`feature_cache::FeatureCache` writes `TensorF32` blobs keyed by sample id through an `ObjectStore`, with a self-describing header (magic, version, dtype, shape). It depends on no model: the caller computes the features, which keeps the crate neutral. A miss is `Ok(None)`; a corrupt blob or a shape that disagrees with what the caller asked for is an error, never a silent recompute. A namespace in the key keeps features from different backbones or input sizes apart.

## Open questions
- Which dataset licences allow the intended use (see [open questions](../../docs/open-questions.md))?
- `S3Store` itself: endpoint, addressing style and credentials. The conformance suite is ready for it.
- Whether the keypoint-flip index maps belong here (per dataset) or in `mocap-vision` with the topologies.
