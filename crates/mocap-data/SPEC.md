# mocap-data

Status: implemented against fixtures, unvalidated · Owner: freya · Last revised: 2026-12-28

## Object storage
Datasets and checkpoints are addressed by string keys through `ObjectStore` (`get`, `put`, `list`). Implemented: `LocalStore`, `MemoryStore`, `S3Store`.

`S3Store` (`s3.rs`) holds the S3 *semantics* and nothing else: the key-to-URL mapping under both addressing styles, S3's URI encoding of keys and of the canonical query string, `ListObjectsV2` with continuation tokens, and the mapping from HTTP status plus the XML error document onto `DataError` (404 is the same missing-key error `LocalStore` returns; any other non-2xx is a store error naming the status and the service's own `Code`). It is constructed from a typed `S3Config` — `endpoint`, `bucket`, `region`, `Addressing::{Path, VirtualHost}`, a `Credentials` source (`Static`, `Environment`, `Anonymous`) and the `list` page size — which a caller fills in; there are no constants for the bucket, and nothing is read from the environment unless the caller asks for it (`S3Config::from_env`, `Credentials::Environment`). `S3Config::validate` refuses an endpoint with a path or a non-HTTP scheme, an empty bucket or region, a bucket name that is not addressable under the chosen style, and a `max_keys` outside `1..=1000`.

The transport and the signing sit behind one-method seams, and since `DATA-6` both have an implementation. **Neither has been run against a real service.** The true statement is: implemented, and tested against a local server and AWS's published vectors; never run against a bucket.

- **`Signer` is implemented by `sigv4::SigV4`**, always built. It is AWS Signature V4 as documented: the canonical request, the string-to-sign, the four-HMAC signing key and the `Authorization` header. SHA-256 and HMAC-SHA256 come from the RustCrypto `sha2` and `hmac` crates ([`DEC-26`](../../docs/adr/dec-26-s3-dependencies.md): the primitives are not hand-rolled); what is written here is the canonicalisation and the UTC calendar arithmetic for the timestamp. It signs every header on the request except the ones the HTTP client owns (`content-length`, `user-agent`, `accept`, `accept-encoding`, `connection`, `expect`, `transfer-encoding`), adds `x-amz-date`, `x-amz-content-sha256` and, when the credentials carry one, `x-amz-security-token`, and leaves a request under `Credentials::Anonymous` unsigned. The body is signed by default (`x-amz-content-sha256` is its SHA-256); `PayloadSigning::Unsigned` sends `UNSIGNED-PAYLOAD` instead. The two addressing styles need nothing separate: the style changes the host and path, and those are already in the request being signed. It reproduces six published results exactly — the four worked examples of the S3 API reference's header-authentication page (GET object with a `Range`, PUT object, GET bucket lifecycle, list objects), `get-vanilla` from AWS's SigV4 test suite, and the documented signing-key derivation. <!-- pinned-by: the_documented_get_object_example_is_reproduced_exactly --> <!-- pinned-by: the_documented_put_object_example_is_reproduced_exactly --> **No published vector with a session token is reproduced**: that path is checked only by this repository's own verifier, below.
- **`Transport` is implemented by `s3_http::HttpTransport`, behind the non-default `s3-http` cargo feature.** It is `ureq` 3: blocking, one call per request on the calling thread, no async runtime ([`DEC-9`](../../docs/adr/dec-09-process-model-and-runtime.md)), with TLS from `rustls` and `ring` and the bundled webpki roots, so it needs no system OpenSSL. It sends the headers as signed, returns any status for `S3Store` to map, follows no redirect (a `301` comes back as `S3 301 … PermanentRedirect`), ignores an ambient `HTTP_PROXY`, and bounds a response body (`HttpOptions::max_response_bytes`, 4 GiB by default, because an object is returned in memory). Without the feature the crate ships `UnimplementedTransport`, which fails naming the URL and the feature. It is a feature and the signer is not for the reason `rapier` is one ([`DEC-24`](../../docs/adr/dec-24-rapier-backend.md)): the signer is two small pure-Rust crates validated with no network, while the transport is a TLS stack whose `ring` backend compiles C and assembly, has never spoken to a service, and is needed by nothing in the default build or CI.

`S3Store::from_config` builds the store a config alone describes: `SigV4` with the config's region and credentials, over `HttpTransport` when the feature is compiled in. Beside the `ObjectStore` methods, `S3Store` has `delete`, `head` (an object's size, by `HEAD`) and `get_range` (one `Range: bytes=a-b` request, which requires a `206` and treats a `200` as an error, since a service that ignored the header would otherwise hand back the whole object as the slice).

**Configuration and secrets.** `S3Config::from_env` reads `MOCAP_S3_ENDPOINT`, `MOCAP_S3_BUCKET`, `MOCAP_S3_REGION` and `MOCAP_S3_ADDRESSING` (`path` or `virtual-host`) — all four required, none defaulted, because a guessed region or style fails later as a signature mismatch that names neither — plus the optional `MOCAP_S3_CREDENTIALS` (`environment`, the default, or `anonymous`) and `MOCAP_S3_MAX_KEYS`. The access keys are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and the optional `AWS_SESSION_TOKEN`, read from the environment each time a request is signed and held in no config value. `SecretKeys`' `Debug` prints `<redacted>` for the secret and the token <!-- pinned-by: the_secret_and_the_session_token_never_appear_in_debug_output -->, no error this crate builds contains a header value, and the crate logs nothing. Over a plain `http://` endpoint the secret is still never sent — only the signature is — but a session token is a header and travels in the clear. **Not wired:** `mocap-core`'s `Config` has no S3 table and refuses unknown keys, so `config/local.toml` cannot describe the bucket today; `S3Config::from_lookup` takes the same six names from any source for the day it can. `Credentials::Static` remains for a caller holding a secret from somewhere else, and nothing in this workspace constructs one outside tests.

**What the local server proves.** With `s3-http`, the tests start a `std::net` listener on `127.0.0.1` that parses the bytes the transport actually wrote, verifies the SigV4 signature of every signed request, and then serves the mock bucket below. The verifier calls nothing in `sigv4` or `s3`: it has its own percent codec, canonicalisation, key derivation and the inverse of the signer's calendar arithmetic, and shares with the signer only the `sha2` and `hmac` crates — and an author, which is why it is itself held to two of the published S3 examples <!-- pinned-by: the_verifier_accepts_the_documented_examples_and_rejects_a_changed_request -->. Through that server the conformance suite produces the transcript `MemoryStore` produces, with every request's signature verified, under path addressing, under virtual-host addressing (the client is given a resolver that sends every name to the listener, so the `Host` header and signature are a virtual host's and no name is looked up) and with a session token <!-- pinned-by: the_conformance_suite_passes_over_http_with_every_signature_verified_path_style -->. `HEAD`, a ranged `GET`, `DELETE`, an empty `PUT` and a one-megabyte binary object round-trip. Each fault comes back through `S3Store`'s error mapping under the code AWS documents for it: a wrong secret is `403 SignatureDoesNotMatch`, an unknown key `403 InvalidAccessKeyId`, a wrong or missing token `403 InvalidToken`, a wrong region `400 AuthorizationHeaderMalformed`, an unsigned request `403 AccessDenied`, a signature dated an hour ago `403 RequestTimeTooSkewed`, a body altered after signing `400 XAmzContentSHA256Mismatch`, a missing key `404 NoSuchKey`, a range past the end `416 InvalidRange`. A refused connection is a store error naming the method and URL and no secret. No test opens a connection to anything but `127.0.0.1`.

**What the mock proves.** The test code has an in-process bucket: a `BTreeMap` behind an S3-shaped HTTP surface, which decodes the URI-encoded key out of the request path, answers `GET` (whole or one byte range)/`HEAD`/`PUT`/`DELETE`/`ListObjectsV2`, returns `404 NoSuchKey` for a key never written, pages a listing with continuation tokens, refuses a request carrying no `authorization` header with `403 AccessDenied`, and rejects a `Host` header or a `content-length` that disagrees with the request. Against it, with two keys per page so every `list` goes round the continuation loop, `S3Store` produces a conformance transcript *identical* to `LocalStore`'s and `MemoryStore`'s — 59 recorded outcomes, asserted line for line, under both addressing styles. Keys containing spaces, `#`, `?`, `&`, `+`, `%` and non-ASCII round-trip through the encoding, and an invalid key is rejected before any request is built. The mock itself only checks that an `authorization` header is *present*; it is the local server wrapped around it that verifies one.

**What none of this proves.** A mock is not a bucket, and neither is a listener on localhost. **No real S3 service has ever been contacted from this repository**; the only HTTP bytes it has ever sent went to `127.0.0.1`. The local server is this repository's reading of S3, written by the same hand as the client: the published vectors say the signature arithmetic is AWS's, and nothing says a given service (garage, MinIO, AWS) answers the same fault with the same code, lists in the same order, pages at the same limits, or wants path or virtual-host addressing. Never exercised at all: **TLS** (the listener is plain HTTP, so no `https://` request has been made and no certificate verified; only the bundled webpki roots are trusted, so a service behind a private CA is not reachable as written), a proxy, an object over a megabyte, clock skew against a real server, and the session-token path against anything but the local verifier. Not implemented: multipart upload (a `put` is one request, which AWS caps at 5 GiB), streaming (every object is held in memory), retries (a `503` or a dropped connection is an error the first time), `aws-chunked` payload signing and presigned URLs. The mock has no ACLs, no versioning and no `delimiter`/`CommonPrefixes` support. The XML reader is a tag scanner for the flat `ListObjectsV2`/`Error` shape, not an XML parser, which is why `S3Store` always asks for `encoding-type=url`.

The day a bucket exists, the six variables above are set, the crate is built with `--features s3-http`, and `S3Store::from_config(S3Config::from_env()?)` is the store; every consumer of `ObjectStore` is unchanged. `DATA-6`'s criterion — one `get` of a known object, and the conformance suite against a throwaway prefix with this same transcript — is that first contact, and it is still outstanding.

The contract is no longer prose. `conformance::check_object_store` is a runnable suite — `get`/`put`/`list` semantics, overwrite, empty and binary values, missing-key errors, awkward characters in keys, rejected key syntax, `list` ordering and prefix filtering — and it records every outcome, so two backends that pass produce identical transcripts. `LocalStore`, `MemoryStore`, `S3Store` over the mock transport and (with `s3-http`) `S3Store` over HTTP to the local server are all asserted to agree that way. `store::validate_key` fixes one key syntax for every backend (the S3/POSIX intersection); three things are left deliberately unspecified and are documented in `conformance`: key case sensitivity, a key that is a path prefix of another, and whether re-putting an identical value is a no-op.

## Data layer
Rust readers for: WIDER Face, CelebA, WFLW, COCO 2017 (person keypoints, whole-body, panoptic), MPII, HAKE-Large; FreiHAND/COFW as hand/face extras. Requirements:
- Dataset roots come from config, not constants.
- Each dataset implements a common `Dataset` trait returning an image tensor and a typed annotation struct; a `Combined` adaptor concatenates datasets (as `CombinedDataset` in the prototype).
- Image decode and augmentation on CPU worker threads with prefetch; augmentations ported: colour jitter, Gaussian blur, elastic, posterize, sharpness, autocontrast, plus geometric ones with consistent annotation transforms (all seven are implemented: see [Augmentation](#augmentation)).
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

**No reader has been validated against real data.** None of these corpora is available in this repository (pending, S3) and they cannot be downloaded, so each reader is tested only against hand-written fixtures that reproduce the documented annotation layout. Three formats had to have their layout inferred and are the likeliest to break first. `DATA-2` put a guard on each one, which changes only *how they fail*: a wrong file is now refused by name instead of read. **The guards validate no reader** — they make a mis-converted corpus loud on arrival, and each is tested against a hand-written wrong file as well as a right one. All three are always on; none can be disabled.

- **COCO-WholeBody.** The 133-point order is now **declared** by `coco::WHOLEBODY_LAYOUT` (body 17, foot 6, face 68, left hand 21, right hand 21, with each slice's offset) and **checked** by `Instance::check_wholebody_layout`, which every whole-body read goes through. Nothing in the file states the order, so the check is structural, against the boxes the format does carry. *Checked*: each declared field is present with its declared length — which alone pins four of the five slices, because 17, 6 and 68 are unique and **the only pair a converter can swap without changing an array's length is the two 21-point hands**; every labelled point of a slice that declares a sub-box lies inside that box grown by `BOX_SLACK` (half its longer side) plus 2 px, which is what catches that one swap and a `face_kpts` filled with something that is not a face; and the foot points, which have no box, lie within `ANKLE_SLACK` (a quarter of the instance box's diagonal) of the body ankle they belong to, which is the only check on the body slice's own order. *Not caught, and asserted as not caught by a test*: a permutation **inside** a slice (the 68 face points or either hand in another order stay in the same box); a part whose `*_valid` flag is clear or whose points are all unlabelled, since there is then no box to disagree with; and, generally, **any reordering that preserves every box relationship** — hands swapped together with their boxes is accepted and is undetectable without a real file or the converter's documentation. Cost, measured at 1M iterations in release on an i5-1334U: 0.7–1.2 µs per instance, so the whole of COCO-WholeBody's ~250k person instances costs well under a second once. There is no opt-out and no reason for one.
- **MPII.** The `.mat` is **refused, not read**: `refuse_unsupported_container` detects both flavours from the bytes (a v5 128-byte header with the `MI`/`IM` indicator, and v7.3's HDF5 signature) regardless of the file's extension, and fails naming the file, the container found and `EXPECTED_CONVERSION` — the field names and shapes of the `trainval.json` this module reads. Reading the `.mat` was considered and declined: MATLAB has compressed v5 data elements with zlib since release 7 and v7.3 is HDF5, so a reader needs inflate or HDF5, neither of which this crate has a dependency for, and the result would be a second never-validated reader in front of the first. A *different* JSON conversion is refused the same way: a top-level object is reported with the keys it has, and a record missing `image`, `joints` or `joints_vis` names every missing field and lists the keys the record does carry. Still **assumed**: that the conversion's `joints` are in `JOINT_NAMES` order, and that a person box may be derived from the visible joints — that box is this reader's invention, is the tight hull of the labelled joints only (so it excludes the head above `head_top`, the hands past the wrists and any occluded limb) and is not a box any MPII result was measured against; `center`/`scale` are carried through for callers that want MPII's own crop.
- **CelebA.** Column **names** are now checked, not only counted: `BBOX_COLUMNS`, `LANDMARK_COLUMNS` and the forty `ATTRIBUTE_NAMES` are declared, the optional leading `image_id` is accepted on any list, and a header with the right number of wrong names is refused naming the column position, the name found and the name expected. The declared names come from the published headers and have themselves never been compared against a real file — if a real file disagrees, the refusal says exactly where, which is the point. The coordinate frame is a declaration too: `COORDINATES` is `Coordinates::Unaligned`, the aligned list (`ALIGNED_LIST_FILES`) is refused by name rather than used when the unaligned one is absent (a directory holding both, as the real `Anno/` does, is fine), and every image's landmarks are checked to lie inside that image's box from the box list, grown by `LANDMARK_SLACK` (a quarter of the longer side) plus 1 px. *Not caught*: that containment test compares two lists, it does not read either one's frame, so an aligned landmark list **renamed** to the unaligned name is accepted when the face box is much larger than the 178x218 aligned crop (a test asserts this, measuring the 26 px overshoot against the 79 px slack on a real row); the file name and the image size are the only decisive signals there, and only the first is checked.

### Readers: not implemented
- **HAKE-Large** — the annotation layout is not documented anywhere in this repository and no sample is available to infer it from. Needs one real annotation file, or the format spec, before a reader can be written.
- **FreiHAND** — same: needs the real `training_xyz.json` / `training_K.json` / MANO parameter layout to write against.
- **COFW** — distributed as a MATLAB v7.3 (HDF5) `.mat` file. Reading it needs an HDF5 reader, which is a third-party dependency this crate does not have. Blocked until the data is converted on the way into the bucket.

### Loading
- `DataLoader` splits the items of one batch across threads and joins.
- `prefetch::PrefetchLoader` is the real worker-thread path: `num_workers` long-lived threads build batches ahead of the consumer, bounded by a `prefetch` depth, and the iterator reassembles out-of-order completions. Its output is asserted byte-identical to `DataLoader`'s for the same `(seed, epoch)`, so `num_workers` is a performance knob and nothing else. A panicking worker surfaces an error rather than hanging; dropping an iterator mid-epoch cancels and joins every worker.
- Augmentation is an ordered `Augmentations` pipeline of `Stage`s, each with its own probability, drawing from the one seeded `Rng` keyed by `(seed, epoch, index)`. See [Augmentation](#augmentation) and [Keypoints through preprocessing](#keypoints-through-preprocessing).
- `Batch` carries `ids`, `images` `[N, 3, H, W]`, `boxes` `[N, M, 4]` and `keypoints`: an optional `BatchKeypoints { topology, points: [N, M, K, 3] }` in the same normalised space the `Example`s were in, with the same `keypoint(example, slot, index)` accessor `ExampleKeypoints` offers, so a consumer that read landmarks off `Example`s can read them off a batch instead. The collation rule and the two refusals are in [Keypoints through the batch](#keypoints-through-the-batch).
- `Dataset::keypoint_topologies` is a *declaration*, made before any item is read, which is what lets a loader refuse an uncollatable dataset at construction (`DataLoader::checked`, `PrefetchLoader::checked`) rather than on a batch. `Combined` unions its members', `Subset` and `Preprocessed` forward, and the default is empty, which means "says nothing" and not "yields none".

### Augmentation
Seven augmentations, the prototype's whole list, as `augment::Stage` variants assembled into an
ordered `Augmentations` pipeline (`Augment` — flip plus brightness/contrast jitter — expands into
the first two and is kept because it is what callers configure today). **The classification is a
statement about the annotations, not about the pixels**, and it is declared in code by
`Stage::transforms_annotations` so a test can iterate it rather than restate it:

| Stage | Kind | What it does to boxes and keypoints |
| --- | --- | --- |
| `HFlip` | geometric | Boxes mirrored (`x -> 1 - x`, padding slots untouched); keypoints **permuted** through `mocap_core::flip` *and* mirrored |
| `Jitter` (brightness, contrast) | photometric | Nothing |
| `Blur` (Gaussian, separable, edges clamped) | photometric | Nothing |
| `Posterize` (`bits` of the 8-bit value) | photometric | Nothing |
| `Sharpness` (unsharp mask, `factor = 1` the identity) | photometric | Nothing |
| `AutoContrast` (per channel, a flat channel left alone) | photometric | Nothing |
| `Elastic` (non-affine, invertible field) | geometric | Boxes grown by the field's bound; keypoints moved by the field's **inverse sampled at the keypoint** |

"Nothing" is asserted, not assumed: one test runs every stage that declares itself photometric
over an example with boxes and keypoints and requires the annotation tensors to come out
*bit-identical* while the image does not — a test that only checked pixels would not catch a box
left behind. The geometric two are asserted per stage on boxes **and** on keypoints.

**Elastic is the awkward one.** It moves pixels non-affinely, so a keypoint's new position exists
only if the same displacement field is sampled at the keypoint; and because the image is
resampled the usual way round (destination pixel `q` reads the source at `q + d(q)`), a keypoint
needs the field's *inverse*. A Gaussian-smoothed random field has no bound that says it has one —
fold it and two source points land on one destination, which makes a keypoint's new position not
approximate but undefined. So the field is chosen to be invertible instead: random-phase
sinusoids whose Jacobian is bounded by `2*pi * amplitude * frequency / min(w, h)`, which is
therefore a Lipschitz constant for the displacement. `MAX_LIPSCHITZ` holds the configuration to
`0.5`, half of the 1 that invertibility needs, and a configuration above it is **refused naming
the numbers** rather than returning stale coordinates; below it, `q <- s - d(q)` converges
geometrically and keypoints move exactly, to `INVERSE_TOLERANCE` pixels. A test marks a
keypoint's own pixel, warps, and requires the keypoint to land on the pixel it moved — which a
stale coordinate fails by the amplitude. Elastic's **boxes are conservative, not tight**: a warped
box is not a box and the extremes of its image need not be at its corners, but no point moves
further than `amplitude`, so the box grown by `amplitude` on every side contains the deformed
content. That is what is applied, it is documented as loose, and a test pins both the growth and
that a moved keypoint stays inside it.

**Augmentation is never cacheable**, and that is `mocap-train`'s rule, not a note here: a
`CacheKey` declaring an augmentation is refused outright, because an augmented input changes every
epoch and its features are not a function of the sample. Nothing above weakens it — the stages add
configuration, not a cacheable path, and `Stage::name` is only there so a refusal can say which
one.

### Keypoints through preprocessing
`Preprocess` carries `Sample::keypoints` into `Example::keypoints` as an `ExampleKeypoints`: a
`[max_boxes, points, 3]` tensor of `(x, y, visibility)` plus **the topology id the point order is
declared to be**, which is what the flip permutes by.

**The coordinate space**, stated because a keypoint in the wrong space is the silent error here:
`x` and `y` are normalised to `[0, 1]` of the example's *own* frame — the same space and
convention as `Example::boxes`, so a mirror is `x -> 1 - x` for both, and the output size does not
appear in the numbers. A test pins that by preprocessing one sample at two output sizes and
requiring the same values. The whole image is resized, so the pixel-to-normalised map is a pure
scale by the source dimensions; there is **no crop or pad stage** in this crate, and if one lands
it has to appear in the keypoint path as well as the box path. Unlike boxes, keypoints are **not
clamped** to `[0, 1]`: COCO's `v = 1` means "annotated but outside the image", and a clamp would
move such a point to the border and claim it was seen there. The three-state `Visibility` travels
in the third channel as COCO's own `0/1/2`; a padded box slot and an unannotated point are both
all-zero, which reads back as `Absent` at the origin — the same "no annotation" a zero-area box
slot means, and the reason the flip and the elastic field both leave such a point alone instead of
mirroring `1 - 0` onto the right edge.

Readers now **declare** their order (`wflw::TOPOLOGY`, `mpii::TOPOLOGY`, `celeba::TOPOLOGY`,
`coco::Layout::topology`), and a test requires every declared id to have a map of exactly the
reader's own point count. Three things are refused rather than guessed at, each naming the sample:
landmarks with no declared topology, two non-empty rows of different lengths, and more landmark
rows than boxes. An *empty* row is not a refusal — COCO's detection-only instances sit beside its
annotated ones in one image, so an empty row becomes a row of unannotated points, which is what
it means.

**The flip is two operations and both are asserted.** `mocap_core::flip`'s map permutes the
indices; this crate mirrors the coordinates. Mirroring without permuting turns a left wrist into a
right wrist at the same place, which trains a model to be confidently wrong about handedness, so
the test asserts that a *named* left keypoint lands on the index the topology calls its right
counterpart — and that the left index no longer holds it, which is the assertion a
mirror-only implementation fails. An occluded point stays occluded and its index moves with the
permutation; the whole thing is an involution. One honest detail: the coordinate half is
`x -> 1 - x`, the convention the boxes already used, while the image half reverses pixel indices
(`x_px -> w - 1 - x_px`). `x -> 1 - x` is exact for a *pixel-centre* reading of a normalised
coordinate (`(x_px + 0.5) / w`) and one pixel out for the *corner* reading `x_px / w` that
`Preprocess` divides by. One pixel of the output frame is below anything asserted here, and it is
recorded rather than left for a reader to rediscover. A topology with no map is **refused by name**,
listing the ids that do have one, rather than flipped wrongly; so is a point count the map is not
over.

The reader cross-check `CORE-9` left in `mocap_vision::flip` now also lives here, where
`CORE-9` said its home was: `mocap-core`'s `MPII16_NAMES` and `CELEBA5_NAMES` against
`mpii::JOINT_NAMES` and `celeba::LANDMARK_NAMES`, and `WFLW_98_POINTS` against `wflw::LANDMARKS`,
in `reader_topology_tests`. It is **copied, not moved**: `DATA-3` may not edit `mocap-vision`, so
deleting the original is a one-line follow-up for whoever owns that crate. Nothing is weakened by
the duplication — the check is the same assertion over the same two sides.

**What is still untrue.** **No augmentation has ever run on a real image, and no flip map has ever
been checked against a real annotation file.** Every pixel these stages have touched came from a
fixture — a gradient, a flat fill, a single marked pixel — and every landmark from a hand-written
row. A flip map is correct for a dataset only if that dataset's keypoint order really *is* the
topology it claims, which is what `DATA-2`'s layout guards check on arrival, and **those guards
have never seen real data either**. The declared `TOPOLOGY` of each reader is therefore a claim
about a corpus nobody here has opened: if a real file disagrees, the guard is what should say so,
and that is an assertion about the guard, not evidence about the file.

### Keypoints through the batch
`Batch::collate` stacks landmarks as well as images and boxes, into `BatchKeypoints` — one
`topology` and one point count for the whole batch, which is what a keypoint tensor is. The rule,
which is the whole of the question `DATA-7` left open:

- **Nothing annotated** anywhere in the batch: `keypoints` is `None`.
- **Everything that has landmarks agrees** on topology and point count: they stack to `[N, M, K, 3]`.
- **An example with no landmarks beside ones that have them** contributes a block of `Absent`
  points. This is not a drop and not an invention: all-zero *is* "no annotation here" in this
  encoding — it is already what a padded box slot and an unannotated point read as — and a
  detection corpus combined with a landmark one (COCO `instances_*` plus WFLW, the arrangement
  the pipeline test builds) is the ordinary case rather than an error. The landmarked examples
  keep every point they came with, which is the assertion that matters.
- **Two topologies, or two point counts, in one batch**: refused, naming both examples and both
  topologies. No tensor holds both, and the alternative — dropping the minority's landmarks —
  would train a model on boxes while silently discarding annotation. That is the one outcome
  this crate will not produce.

**What this unblocks.** `mocap-train`'s `TRAIN-2` recorded that `live_pose_gap` reads `Example`s
directly rather than going through `DataLoader` *because* `Batch` collated images and boxes only.
That reason is gone: a batch now carries the topology, `[N, M, K, 3]`, the `ids` the metric reports
against, and the same `keypoint(example, slot, index)` accessor it reads off an `Example`. Two
differences it would have to accept, neither a loss: an example from a dataset with no landmarks
arrives as a block of `Absent` points, which its existing unlabelled-point filter already skips;
and a per-example topology mismatch, which `TRAIN-5` found was **already** a hard refusal rather than something counted and skipped, stays a refusal — at
collation, or at `DataLoader::checked` if the dataset declares the mixture. Making that change is
`mocap-train`'s, not this crate's.

**The earlier refusal is the real one.** A `Combined` over two landmark corpora can never be
collated however it is batched, so waiting for the batch means waiting for whichever batch first
straddles the two members — which depends on the batch size, the shuffle seed and the epoch, and
may not be the first batch or any batch of a short run. `Dataset::keypoint_topologies` makes the
mixture visible *before* anything is read, and `DataLoader::checked` / `PrefetchLoader::checked`
refuse it there, naming the topologies. `new` stays the unchecked constructor, because a
declaration is optional: the default is "says nothing", a silent dataset must still load, and
collation is the backstop that catches it one batch later. A test builds both failures
deliberately. One honest edge: a reader's declaration is a claim like its `TOPOLOGY`, so `Coco`
takes it from the records it actually holds (a detection-only file declares nothing) rather than
from the layout it carries, and a reader that declares wrongly is caught by collation, not by the
loader.

### Splits
`split::Split` stores the split as an artefact (`mocap-split 1` text file with `dataset_len`, `seed`, `fractions` and one line per part) instead of relying on the seed alone. Loading validates that the parts are a true partition of `0..dataset_len`, and `Split::subset` refuses a dataset whose length is not the one the split was computed for. `Split::load_or_derive` is the call a run makes: the first run fixes the split, later runs reuse it.

### Feature cache
`feature_cache::FeatureCache` writes `TensorF32` blobs keyed by sample id through an `ObjectStore`, with a self-describing header (magic, version, dtype, shape). It depends on no model: the caller computes the features, which keeps the crate neutral. A miss is `Ok(None)`; a corrupt blob or a shape that disagrees with what the caller asked for is an error, never a silent recompute. A namespace in the key keeps features from different backbones or input sizes apart.

**The layout.** One cache is one namespace, holding entries, `part` sub-namespaces, and exactly one object that is not an entry — the manifest:

```text
<prefix>/<namespace>/manifest.txt              the seal
<prefix>/<namespace>/<part>/<sample id>.mcfc   an entry of a part
<prefix>/<namespace>/<sample id>.mcfc          an entry of the namespace itself
```

Entries end in `.mcfc`, so no sample id can collide with the manifest, and `ids` skips it without a special case (a test pins both). A `part` is a cache in a sub-namespace, which is how a caller gives each cached feature map and the targets a namespace of their own: every part then holds exactly one entry per sample, so a part short of the others is a *countable* fact rather than one found by reading blobs. `entry_count` is that count, taken from `list` over the namespace and its parts. The manifest's *contents* are not this crate's business — what makes a cache valid for a run is a training-loop rule, and `mocap-train` owns it — so it travels through `put_manifest`/`manifest` as opaque text. An empty manifest is refused on write, since it could only read as a corrupt seal, and a non-UTF-8 one is an error rather than a miss.

**The interrupted-build guarantee.** A build writes every entry first and the manifest **last**, in one `put` of one object, and `manifest` is `Ok(None)` until that put happens. So a build that is cut short leaves entries and no seal: there is no state in which a cache is sealed but incomplete *because it was interrupted*. The other half is that a builder seals with `entry_count` — what the store holds — rather than with the number of samples it meant to write, so the count a reader checks against its dataset is one the store can be held to. `mocap-train`'s `status` reads an unsealed cache as `Missing` and a cache sealed over fewer samples as `Stale`; its tests build both failures deliberately.

What the layout does **not** cover: a blob whose own `put` was cut short. `ObjectStore::put` is not specified to be atomic (`LocalStore` writes in place), so a build killed mid-`put` can leave a truncated entry, which `entry_count` counts like any other and which such a cache can therefore seal over. The truncated entry is then rejected on read by the blob header above — loudly, and never as features.

**What no cache has ever been.** Every cache written here was written by a test, from a stub: **no cache has ever been built from a real dataset or a real backbone**, so the features in one are whatever the stub produced and the storage has never held a real feature map. Until a corpus exists, the cache's value is the refusal, not the speed-up.

## Missing work

Ordering, dependencies and gates: [integration plan](../../docs/integration-plan.md). An item is done when its acceptance
criterion is asserted by a test, not when the code exists.

| Id | What is missing | Acceptance criterion | Depends on | Phase |
| --- | --- | --- | --- | --- |
| `DATA-4` | **HAKE-Large, FreiHAND and COFW readers.** Each needs one real annotation file to write against; COFW additionally needs an HDF5 reader this crate does not have. | Written against a real file when one exists, or the corpus is dropped from the list with the reason. COFW's `.mat` is converted on the way into the bucket instead of adding a dependency. | corpus | P4 |
| `DATA-6` | **An S3 transport and SigV4 signing, run against the real bucket.** The remainder of `DATA-1`. Both seams are now written — `sigv4::SigV4`, and `s3_http::HttpTransport` behind the `s3-http` feature — and tested against a local server and AWS's published vectors (see [Object storage](#object-storage)). What is missing is the criterion itself: nothing in this repository has contacted an S3 service, and TLS has never been exercised. | A `Transport` and a `Signer` against the real bucket: one `get` of a known object returns its bytes, and the conformance suite passes against a throwaway prefix in that bucket with the same transcript the mock produces. Unblocked by a decision on an HTTP and crypto dependency (or a vendored SigV4), plus the service's endpoint and credentials. [`DEC-26`](../../docs/adr/dec-26-s3-dependencies.md) has spent the decision half — the primitives come from a crate and are **not** hand-rolled — so what remains is the bucket and the secrets, and nothing records where credentials come from or how they are kept out of logs. | the endpoint and credentials | P4 |
| `DATA-8` | **An augmentation run on a real image.** The other half of what `DATA-7` tracked: keypoints now collate through `Batch` (see [Keypoints through the batch](#keypoints-through-the-batch)), but **no augmentation has ever run on a photograph and no flip map has ever been checked against a real annotation file** (see [Augmentation](#augmentation)). | One real image through the pipeline with the output inspected, and one real annotation file through the layout guards. | corpus | P4 |
| — | **Dataset licences.** | Several corpora carry research or non-commercial terms against a GPL-3.0 repo; the audit is recorded in [open-questions](../../docs/open-questions.md) and gates use, not reading. | decision | P4 |

## Open questions
- Which dataset licences allow the intended use (see [open questions](../../docs/open-questions.md))?
- The bucket's endpoint, addressing style and credentials: all three are `S3Config` fields with no defaults, and nothing can be checked against the service until they exist.
- What the real service needs that the local server could not show (`DATA-6`): a private CA, multipart upload for objects over 5 GiB, retries, and whether the bucket's settings belong in `mocap-core`'s `Config` rather than in `MOCAP_S3_*` variables. The dependency half of this question is settled ([`DEC-26`](../../docs/adr/dec-26-s3-dependencies.md)): `sha2`, `hmac` and, behind `s3-http`, `ureq`.
