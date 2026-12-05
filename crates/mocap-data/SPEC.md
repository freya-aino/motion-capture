# mocap-data

Status: draft · Owner: freya · Last revised: 2026-11-06

## Object storage
Datasets and checkpoints are addressed by string keys through `ObjectStore` (`get`, `put`, `list`). Implemented: `LocalStore`, `MemoryStore`. The planned dataset source is an S3-compatible bucket from a service: an `S3Store` implementing `ObjectStore` is a pending task that needs the service's endpoint, addressing style (path vs virtual-host) and credential mechanism. Training then needs no code change beyond constructing that store.


## Data layer
Rust readers for: WIDER Face, CelebA, WFLW, COCO 2017 (person keypoints, whole-body, panoptic), MPII, HAKE-Large; FreiHAND/COFW as hand/face extras. Requirements:
- Dataset roots come from config, not constants.
- Each dataset implements a common `Dataset` trait returning an image tensor and a typed annotation struct; a `Combined` adaptor concatenates datasets (as `CombinedDataset` in the prototype).
- Image decode and augmentation on CPU worker threads with prefetch; augmentations ported: colour jitter, Gaussian blur, elastic, posterize, sharpness, autocontrast, plus geometric ones with consistent annotation transforms.
- **Feature cache**: optional precomputed backbone features on disk (replaces `dataset_embedding.py`) for head-only training.
- Train/val split by fixed seed and stored split file to make experiments reproducible.


## Open questions
- Which dataset licences allow the intended use (see [open questions](../../docs/open-questions.md))?
