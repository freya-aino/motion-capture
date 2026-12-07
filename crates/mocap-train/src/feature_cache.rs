//! Head-only training on precomputed backbone features (the prototype's
//! `trainings/dataset_embedding.py`, see the port table in `docs/roadmap.md`).
//!
//! A frozen backbone produces the same features every epoch, so step (a) of the two-step
//! recipe — freeze the backbone, train the head — can read features from disk instead of
//! re-running the backbone. That is only sound while *nothing that produced those features
//! has changed*, which is what this module is about:
//!
//! * [`CacheKey`] names every input to the features: dataset and revision, backbone and the
//!   identity of its weights, which feature maps were kept, the input size and the
//!   preprocessing. Its [`CacheKey::fingerprint`] is an FNV-1a hash over exactly those, in the
//!   same spirit as the checkpoint envelope recording the body description hash elsewhere.
//! * [`CacheManifest`] is what the cache stores next to the features. [`status`] compares the
//!   two and reports [`CacheStatus::Stale`] with a reason rather than silently training a head
//!   on features from another backbone.
//! * Augmentation is not cacheable at all: it changes the input per epoch, so a key that
//!   declares one is refused outright.
//!
//! The *storage* of the features themselves (encoding tensors, laying them out under
//! `ObjectStore`) belongs to `mocap-data`, whose SPEC owns the feature cache as a dataset
//! concern. This module is the training-loop side: the validity rules above, the
//! [`FeatureStore`] seam a `mocap-data` cache implements, [`StoredFeatures`] (that seam over
//! an `ObjectStore`), [`build_cache`] and [`fit_head_only`].
//!
//! # The cache in a store
//!
//! [`CacheKey::cache`] derives the layout from the key, so the path a cache lives at is a
//! function of everything that produced it, and `mocap-data`'s part/manifest layout holds the
//! rest ([`mocap_data::feature_cache`]):
//!
//! ```text
//! <root>/<backbone>/<fingerprint>/manifest.txt               what status reads
//! <root>/<backbone>/<fingerprint>/maps/<layer>/<id>.mcfc     one entry per sample per layer
//! <root>/<backbone>/<fingerprint>/targets/<id>.mcfc          the boxes
//! ```
//!
//! [`build_cache`] runs the frozen backbone once per sample, writes those entries, and only
//! then seals the cache with the manifest — whose entry count it takes from the store rather
//! than from the sample list it was handed. So a build that is cut short leaves a cache with
//! entries and no manifest, which [`status`] reports as [`CacheStatus::Missing`], and a build
//! that ran over a short sample list seals with a count the dataset disagrees with, which is
//! [`CacheStatus::Stale`]. There is no path from an interrupted build to
//! [`CacheStatus::Valid`].

use crate::backend::StepMetrics;
use crate::checkpoint::{Checkpoint, CheckpointError};
use crate::fit::FitConfig;
use crate::metrics::{MetricsError, MetricsLog, epoch_rows};
use crate::schedule::cosine_lr;
use mocap_data::rng::Rng;
use mocap_data::{DataError, Example, FeatureCache, ObjectStore, TensorF32};
use std::sync::Arc;

/// Layout version of the cache; a change invalidates every cache written before it.
pub const FORMAT_VERSION: u32 = 1;

/// The part of a cache holding the box targets; the feature maps live under `maps/<layer>`.
pub const TARGETS_PART: &str = "targets";

fn map_part(layer: &str) -> String {
    format!("maps/{layer}")
}

/// FNV-1a over the bytes a cache key contributes to its fingerprint.
struct Fnv(u64);

impl Fnv {
    fn new() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, b: &[u8]) {
        for byte in b {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Length-delimited, so `("ab", "c")` and `("a", "bc")` do not collide.
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
        self.bytes(&[0]);
    }

    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

/// Everything whose change makes cached features wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheKey {
    pub dataset: String,
    /// Identity of the dataset contents (a split file hash, a bucket revision).
    pub dataset_revision: String,
    pub backbone: String,
    /// Identity of the backbone weights: the checkpoint or safetensors file they came from.
    pub weights_id: String,
    /// Which feature maps were cached, in order.
    pub layers: Vec<String>,
    /// `(height, width)` of the preprocessed input, in the order a `[3, H, W]`
    /// [`Example::image`] carries them.
    pub input_size: (u32, u32),
    pub max_boxes: usize,
    /// Preprocessing description (resize rule, normalisation); any change invalidates.
    pub preprocess: String,
    /// Augmentation in force, if any. Features of augmented inputs cannot be cached.
    pub augment: Option<String>,
}

impl CacheKey {
    /// Stable hash over the fields above. Independent of field *formatting*, so a cache
    /// written by one run is recognised by the next.
    pub fn fingerprint(&self) -> u64 {
        let mut h = Fnv::new();
        h.u64(FORMAT_VERSION as u64);
        h.str(&self.dataset);
        h.str(&self.dataset_revision);
        h.str(&self.backbone);
        h.str(&self.weights_id);
        h.u64(self.layers.len() as u64);
        for l in &self.layers {
            h.str(l);
        }
        h.u64(self.input_size.0 as u64);
        h.u64(self.input_size.1 as u64);
        h.u64(self.max_boxes as u64);
        h.str(&self.preprocess);
        h.finish()
    }

    /// Why these features may not be cached at all, if so.
    pub fn uncacheable_reason(&self) -> Option<String> {
        self.augment.as_ref().map(|a| {
            format!(
                "augmentation `{a}` changes the input each epoch, so its features cannot be cached"
            )
        })
    }

    /// Where the cache of this key lives under `root`.
    pub fn prefix(&self, root: &str) -> String {
        format!("{root}/{}/{:016x}", self.backbone, self.fingerprint())
    }

    pub fn manifest_key(&self, root: &str) -> String {
        format!("{}/manifest.txt", self.prefix(root))
    }

    /// The stored cache of this key under `root`: one `mocap-data` cache per
    /// [`prefix`](Self::prefix), whose parts are `maps/<layer>` and [`TARGETS_PART`]. Deriving
    /// it here is what keeps the path a function of the key, so a run can only ever address
    /// the cache its own inputs would have produced.
    pub fn cache(
        &self,
        store: Arc<dyn ObjectStore>,
        root: &str,
    ) -> Result<FeatureCache, DataError> {
        FeatureCache::new(
            store,
            root,
            &format!("{}/{:016x}", self.backbone, self.fingerprint()),
        )
    }
}

/// What a cache records about itself, so a later run can check it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheManifest {
    pub format_version: u32,
    pub fingerprint: u64,
    /// Number of cached entries; a cache cut short mid-write has fewer than the dataset.
    pub entries: usize,
    /// Shape of each cached feature map, one per layer of the key.
    pub shapes: Vec<Vec<usize>>,
}

impl CacheManifest {
    /// Plain `key=value` text, one shape per `shape=` line.
    pub fn encode(&self) -> String {
        let mut s = format!(
            "format_version={}\nfingerprint={:016x}\nentries={}\n",
            self.format_version, self.fingerprint, self.entries
        );
        for shape in &self.shapes {
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            s += &format!("shape={}\n", dims.join(","));
        }
        s
    }

    pub fn decode(text: &str) -> Result<CacheManifest, FeatureCacheError> {
        let bad = |what: &str| FeatureCacheError::Manifest(what.to_string());
        let mut m = CacheManifest {
            format_version: 0,
            fingerprint: 0,
            entries: 0,
            shapes: Vec::new(),
        };
        let (mut saw_version, mut saw_fp, mut saw_entries) = (false, false, false);
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let (key, value) = line.split_once('=').ok_or_else(|| bad(line))?;
            match key {
                "format_version" => {
                    m.format_version = value.parse().map_err(|_| bad(line))?;
                    saw_version = true;
                }
                "fingerprint" => {
                    m.fingerprint = u64::from_str_radix(value, 16).map_err(|_| bad(line))?;
                    saw_fp = true;
                }
                "entries" => {
                    m.entries = value.parse().map_err(|_| bad(line))?;
                    saw_entries = true;
                }
                "shape" => m.shapes.push(
                    value
                        .split(',')
                        .map(|d| d.parse::<usize>().map_err(|_| bad(line)))
                        .collect::<Result<_, _>>()?,
                ),
                _ => return Err(bad(line)),
            }
        }
        if !(saw_version && saw_fp && saw_entries) {
            return Err(bad("manifest is missing a required field"));
        }
        Ok(m)
    }
}

/// Whether a cache may be used for a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheStatus {
    Valid,
    /// Nothing cached for this key yet; build it, then train.
    Missing,
    /// Something cached, but not usable for this run.
    Stale {
        reason: String,
    },
}

impl CacheStatus {
    pub fn is_valid(&self) -> bool {
        *self == CacheStatus::Valid
    }
}

#[derive(Debug, thiserror::Error)]
pub enum FeatureCacheError {
    #[error("data error: {0}")]
    Data(#[from] DataError),
    #[error("malformed cache manifest: {0}")]
    Manifest(String),
    #[error("feature cache unusable: {0}")]
    Unusable(String),
    #[error("checkpoint error: {0}")]
    Checkpoint(#[from] CheckpointError),
    #[error("metrics error: {0}")]
    Metrics(#[from] MetricsError),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("{0} feature set is empty")]
    EmptySet(&'static str),
    #[error("cached features of entry {id} have {got} map(s), expected {want}")]
    MapCount { id: String, got: usize, want: usize },
    #[error("entry {id}: layer `{layer}` has shape {got:?}, the rest of the cache holds {want:?}")]
    MapShape {
        id: String,
        layer: String,
        got: Vec<usize>,
        want: Vec<usize>,
    },
}

/// Whether the cache under `root` can serve a run over `expected_entries` samples.
pub fn status(
    store: &dyn ObjectStore,
    root: &str,
    key: &CacheKey,
    expected_entries: usize,
) -> Result<CacheStatus, FeatureCacheError> {
    if let Some(reason) = key.uncacheable_reason() {
        return Ok(CacheStatus::Stale { reason });
    }
    let bytes = match store.get(&key.manifest_key(root)) {
        Ok(b) => b,
        Err(DataError::NotFound(_)) => return Ok(CacheStatus::Missing),
        Err(e) => return Err(e.into()),
    };
    let m = CacheManifest::decode(&String::from_utf8_lossy(&bytes))?;
    let stale = |reason: String| Ok(CacheStatus::Stale { reason });
    if m.format_version != FORMAT_VERSION {
        return stale(format!(
            "cache layout version {}, this build writes {FORMAT_VERSION}",
            m.format_version
        ));
    }
    let want = key.fingerprint();
    if m.fingerprint != want {
        // Reachable when a cache is addressed by a path the key did not derive.
        return stale(format!(
            "fingerprint {:016x} does not match the run's {want:016x}",
            m.fingerprint
        ));
    }
    if m.shapes.len() != key.layers.len() {
        return stale(format!(
            "cache holds {} feature map(s), the run asks for {}",
            m.shapes.len(),
            key.layers.len()
        ));
    }
    if m.entries != expected_entries {
        return stale(format!(
            "cache holds {} entries, the dataset has {expected_entries} (incomplete or a \
             different split)",
            m.entries
        ));
    }
    Ok(CacheStatus::Valid)
}

/// Cached features of one sample plus its targets.
#[derive(Clone, Debug, PartialEq)]
pub struct CachedFeatures {
    pub id: String,
    /// One tensor per cached layer, in the order of [`CacheKey::layers`].
    pub maps: Vec<TensorF32>,
    /// `[max_boxes, 4]`, as [`mocap_data::Example::boxes`].
    pub boxes: TensorF32,
}

/// Random access to a built cache. Implemented by the `mocap-data` side over `ObjectStore`.
pub trait FeatureStore: Send + Sync {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get(&self, index: usize) -> Result<CachedFeatures, DataError>;
}

/// A built cache read through an [`ObjectStore`]: the [`FeatureStore`] seam over
/// `mocap-data`'s storage.
///
/// One `mocap-data` cache part per cached layer plus one for the targets, addressed by sample
/// id, in the order the caller gives the ids — which is the split's order, not the store's
/// listing order, so a train and a validation view of one cache are two `StoredFeatures` over
/// different id lists.
///
/// Opening refuses a cache that was never sealed. That is deliberate: an unsealed cache has no
/// manifest, so nothing says what shape its entries have or how many there should be, and the
/// build that wrote it did not finish.
pub struct StoredFeatures {
    /// One per [`CacheKey::layers`], in that order.
    maps: Vec<FeatureCache>,
    targets: FeatureCache,
    ids: Vec<String>,
    /// Per-layer entry shape, as the manifest records it; an entry that disagrees is an error.
    shapes: Vec<Vec<usize>>,
    /// `[max_boxes, 4]`, from the key.
    box_shape: Vec<usize>,
    layers: Vec<String>,
}

impl StoredFeatures {
    pub fn open(
        store: Arc<dyn ObjectStore>,
        root: &str,
        key: &CacheKey,
        ids: Vec<String>,
    ) -> Result<StoredFeatures, FeatureCacheError> {
        if let Some(reason) = key.uncacheable_reason() {
            return Err(FeatureCacheError::Unusable(reason));
        }
        let cache = key.cache(store, root)?;
        let Some(text) = cache.manifest()? else {
            return Err(FeatureCacheError::Unusable(format!(
                "cache at {} has no manifest, so the build that wrote it never finished",
                key.prefix(root)
            )));
        };
        let manifest = CacheManifest::decode(&text)?;
        if manifest.shapes.len() != key.layers.len() {
            return Err(FeatureCacheError::Unusable(format!(
                "cache at {} records {} feature map shape(s), the run asks for {} layer(s)",
                key.prefix(root),
                manifest.shapes.len(),
                key.layers.len()
            )));
        }
        let mut maps = Vec::with_capacity(key.layers.len());
        for layer in &key.layers {
            maps.push(cache.part(&map_part(layer))?);
        }
        Ok(StoredFeatures {
            maps,
            targets: cache.part(TARGETS_PART)?,
            ids,
            shapes: manifest.shapes,
            box_shape: vec![key.max_boxes, 4],
            layers: key.layers.clone(),
        })
    }

    /// The manifest's record of what shape each cached layer has.
    pub fn shapes(&self) -> &[Vec<usize>] {
        &self.shapes
    }
}

/// A sealed cache that is missing an entry is a store error naming it, not a miss: the
/// manifest said it was there.
fn entry(
    part: &FeatureCache,
    what: &str,
    id: &str,
    shape: &[usize],
) -> Result<TensorF32, DataError> {
    part.get_shaped(id, shape)?.ok_or_else(|| {
        DataError::Store(format!(
            "sealed feature cache has no {what} for sample `{id}` (at `{}`)",
            part.key(id).unwrap_or_else(|_| id.to_string())
        ))
    })
}

impl FeatureStore for StoredFeatures {
    fn len(&self) -> usize {
        self.ids.len()
    }

    fn get(&self, index: usize) -> Result<CachedFeatures, DataError> {
        let id = self.ids.get(index).ok_or(DataError::OutOfRange {
            index,
            len: self.ids.len(),
        })?;
        let mut maps = Vec::with_capacity(self.maps.len());
        for ((part, shape), layer) in self.maps.iter().zip(&self.shapes).zip(&self.layers) {
            maps.push(entry(part, &format!("layer `{layer}`"), id, shape)?);
        }
        Ok(CachedFeatures {
            id: id.clone(),
            maps,
            boxes: entry(&self.targets, "boxes", id, &self.box_shape)?,
        })
    }
}

/// The frozen backbone, as the builder sees it: one forward pass per sample, producing the
/// feature maps [`CacheKey::layers`] names.
///
/// It is a seam for the same reason [`HeadOnlyBackend`] is — this crate must never depend on
/// `burn` (`tools/check_deps.py`), so the implementation lives in `mocap-burn` and the tests
/// here drive a stub. "Frozen" is the caller's promise, not something checkable from here:
/// nothing in this trait can train, but nothing stops an implementation from returning
/// different features for the same sample, and a cache built from one would be wrong in a way
/// no rule in this module detects.
pub trait FrozenBackbone {
    type Error: std::error::Error + Send + Sync + 'static;

    /// The cached feature maps of one preprocessed example, in [`CacheKey::layers`] order.
    fn features(&mut self, example: &Example) -> Result<Vec<TensorF32>, Self::Error>;
}

/// What a build wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildReport {
    /// Where the cache lives, as [`CacheKey::prefix`] derives it.
    pub prefix: String,
    /// Samples this build ran the backbone over.
    pub samples: usize,
    /// The manifest the build sealed the cache with. Its `entries` is what the *store* holds,
    /// which is not `samples` when a build wrote over a cache that already had entries.
    pub manifest: CacheManifest,
}

/// Runs the frozen backbone once over `examples`, writes the features, and seals the cache.
///
/// The order is the guarantee: every entry is written before the manifest is, and the
/// manifest's entry count is read back out of the store rather than taken from the sample
/// list. A build killed partway therefore leaves entries and no manifest ([`status`] says
/// [`CacheStatus::Missing`]), and a build driven over fewer samples than the dataset has seals
/// with a count the run's `expected_entries` disagrees with ([`CacheStatus::Stale`]). Nothing
/// a build can be interrupted into reads as [`CacheStatus::Valid`].
///
/// Re-running a build over the same key recomputes and overwrites every entry; it is not a
/// resume. Since the key names everything that produced the features, the overwritten entries
/// are the ones already there — unless the backbone is not in fact frozen.
pub fn build_cache<B, I>(
    backbone: &mut B,
    examples: I,
    store: Arc<dyn ObjectStore>,
    root: &str,
    key: &CacheKey,
) -> Result<BuildReport, FeatureCacheError>
where
    B: FrozenBackbone,
    I: IntoIterator<Item = Result<Example, DataError>>,
{
    if let Some(reason) = key.uncacheable_reason() {
        return Err(FeatureCacheError::Unusable(reason));
    }
    if key.layers.is_empty() {
        return Err(FeatureCacheError::EmptySet("cached layer"));
    }
    let cache = key.cache(store, root)?;
    let parts: Vec<FeatureCache> = key
        .layers
        .iter()
        .map(|l| cache.part(&map_part(l)))
        .collect::<Result<_, _>>()?;
    let targets = cache.part(TARGETS_PART)?;

    let image_shape = vec![3, key.input_size.0 as usize, key.input_size.1 as usize];
    let box_shape = vec![key.max_boxes, 4];
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    let mut samples = 0usize;

    for example in examples {
        let example = example?;
        // The key declares the preprocessing; an example of another size means it is lying,
        // and the features would be cached under a description that does not describe them.
        if example.image.shape() != image_shape {
            return Err(FeatureCacheError::Unusable(format!(
                "sample `{}` is {:?}, but the key declares an input of {image_shape:?}",
                example.id,
                example.image.shape()
            )));
        }
        if example.boxes.shape() != box_shape {
            return Err(FeatureCacheError::Unusable(format!(
                "sample `{}` has boxes {:?}, but the key declares {box_shape:?}",
                example.id,
                example.boxes.shape()
            )));
        }
        let maps = backbone
            .features(&example)
            .map_err(|e| FeatureCacheError::Backend(e.to_string()))?;
        if maps.len() != key.layers.len() {
            return Err(FeatureCacheError::MapCount {
                id: example.id,
                got: maps.len(),
                want: key.layers.len(),
            });
        }
        if shapes.is_empty() {
            shapes = maps.iter().map(|m| m.shape().to_vec()).collect();
        }
        for ((map, part), (layer, want)) in maps
            .iter()
            .zip(&parts)
            .zip(key.layers.iter().zip(shapes.iter()))
        {
            // One shape per layer for the whole cache: the manifest records one, and a head
            // takes a stacked batch, which a drifting shape could not be collated into.
            if map.shape() != want.as_slice() {
                return Err(FeatureCacheError::MapShape {
                    id: example.id.clone(),
                    layer: layer.clone(),
                    got: map.shape().to_vec(),
                    want: want.clone(),
                });
            }
            part.put(&example.id, map)?;
        }
        targets.put(&example.id, &example.boxes)?;
        samples += 1;
    }

    if samples == 0 {
        return Err(FeatureCacheError::EmptySet("build"));
    }

    // What the store actually holds, part by part. A part short of the others means entries
    // went missing between the puts above and here, so there is nothing honest to seal with.
    let mut entries = targets.entry_count()?;
    for (layer, part) in key.layers.iter().zip(&parts) {
        let got = part.entry_count()?;
        if got != entries {
            return Err(FeatureCacheError::Unusable(format!(
                "layer `{layer}` holds {got} entries and `{TARGETS_PART}` holds {entries};                  refusing to seal a cache whose parts disagree"
            )));
        }
        entries = got;
    }

    let manifest = CacheManifest {
        format_version: FORMAT_VERSION,
        fingerprint: key.fingerprint(),
        entries,
        shapes,
    };
    // Last, and only now: before this put there is no cache, after it there is a whole one.
    cache.put_manifest(&manifest.encode())?;
    tracing::info!(
        prefix = %key.prefix(root),
        samples,
        entries,
        backbone = %key.backbone,
        "feature cache sealed"
    );
    Ok(BuildReport {
        prefix: key.prefix(root),
        samples,
        manifest,
    })
}

/// What a head consumes: the cached maps stacked over the batch.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureBatch {
    pub ids: Vec<String>,
    /// One `[N, ...]` tensor per cached layer.
    pub maps: Vec<TensorF32>,
    /// `[N, max_boxes, 4]`
    pub boxes: TensorF32,
}

impl FeatureBatch {
    pub fn collate(items: &[CachedFeatures]) -> Result<FeatureBatch, FeatureCacheError> {
        let layers = items.first().map(|i| i.maps.len()).unwrap_or(0);
        for i in items {
            if i.maps.len() != layers {
                return Err(FeatureCacheError::MapCount {
                    id: i.id.clone(),
                    got: i.maps.len(),
                    want: layers,
                });
            }
        }
        let mut maps = Vec::with_capacity(layers);
        for l in 0..layers {
            let per: Vec<TensorF32> = items.iter().map(|i| i.maps[l].clone()).collect();
            maps.push(TensorF32::stack(&per)?);
        }
        let boxes: Vec<TensorF32> = items.iter().map(|i| i.boxes.clone()).collect();
        Ok(FeatureBatch {
            ids: items.iter().map(|i| i.id.clone()).collect(),
            maps,
            boxes: TensorF32::stack(&boxes)?,
        })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// A backend that trains only the head, taking features instead of images.
pub trait HeadOnlyBackend {
    type Error: std::error::Error + Send + Sync + 'static;

    fn head_train_step(
        &mut self,
        batch: &FeatureBatch,
        lr: f32,
    ) -> Result<Option<StepMetrics>, Self::Error>;

    fn head_eval_step(&mut self, batch: &FeatureBatch) -> Result<Option<StepMetrics>, Self::Error>;

    fn save_state(&self) -> Result<Vec<u8>, Self::Error>;
    fn load_state(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct HeadEpoch {
    pub epoch: u64,
    pub lr: f32,
    pub train_loss: f32,
    pub train_iou: f32,
    pub val_loss: f32,
    pub val_iou: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HeadReport {
    pub history: Vec<HeadEpoch>,
    pub best_epoch: Option<u64>,
    pub best_val_loss: f32,
}

#[derive(Default)]
struct Mean {
    loss: f64,
    iou: f64,
    n: usize,
}

impl Mean {
    fn add(&mut self, m: StepMetrics) {
        self.loss += m.loss as f64 * m.samples as f64;
        self.iou += m.iou as f64 * m.samples as f64;
        self.n += m.samples;
    }

    fn of(&self, total: f64) -> f32 {
        if self.n == 0 {
            f32::NAN
        } else {
            (total / self.n as f64) as f32
        }
    }
}

/// Batches of one epoch over a feature store; order depends only on `(seed, epoch)`.
fn batches(
    data: &dyn FeatureStore,
    batch_size: usize,
    seed: u64,
    epoch: u64,
    shuffle: bool,
) -> Result<Vec<FeatureBatch>, FeatureCacheError> {
    let mut order: Vec<usize> = (0..data.len()).collect();
    if shuffle {
        Rng::from_parts(&[seed, epoch]).shuffle(&mut order);
    }
    order
        .chunks(batch_size.max(1))
        .map(|chunk| {
            let items: Result<Vec<CachedFeatures>, DataError> =
                chunk.iter().map(|&i| data.get(i)).collect();
            FeatureBatch::collate(&items?)
        })
        .collect()
}

/// Trains a head on cached features, refusing to start on a cache that is not valid.
///
/// The validity check is the point: a head trained on features from a different backbone, a
/// different preprocessing or a half-written cache would train and report perfectly normal
/// numbers, and be wrong.
#[allow(clippy::too_many_arguments)]
pub fn fit_head_only<B: HeadOnlyBackend>(
    backend: &mut B,
    train: &dyn FeatureStore,
    val: &dyn FeatureStore,
    store: &dyn ObjectStore,
    cache_root: &str,
    key: &CacheKey,
    cfg: &FitConfig,
) -> Result<HeadReport, FeatureCacheError> {
    let entries = train.len() + val.len();
    match status(store, cache_root, key, entries)? {
        CacheStatus::Valid => {}
        CacheStatus::Missing => {
            return Err(FeatureCacheError::Unusable(format!(
                "no cache for {} at {}; build it first",
                key.backbone,
                key.prefix(cache_root)
            )));
        }
        CacheStatus::Stale { reason } => return Err(FeatureCacheError::Unusable(reason)),
    }
    if train.is_empty() {
        return Err(FeatureCacheError::EmptySet("train"));
    }
    if val.is_empty() {
        return Err(FeatureCacheError::EmptySet("validation"));
    }

    let last_key = format!("{}/last.ckpt", cfg.run_prefix);
    let best_key = format!("{}/best.ckpt", cfg.run_prefix);
    let log = MetricsLog::new(&cfg.run_prefix);
    let fail = |e: B::Error| FeatureCacheError::Backend(e.to_string());

    let (mut start_epoch, mut best_val) = (0, f32::INFINITY);
    let mut best_epoch = None;
    if cfg.resume {
        match store.get(&last_key) {
            Ok(bytes) => {
                let ck = Checkpoint::decode(&bytes)?;
                backend.load_state(&ck.state).map_err(fail)?;
                start_epoch = ck.resume_epoch();
                best_val = ck.best_or(f32::INFINITY);
            }
            Err(DataError::NotFound(_)) => {}
            Err(e) => return Err(e.into()),
        }
    }

    let mut history = Vec::new();
    for epoch in start_epoch..cfg.stop_at.unwrap_or(cfg.epochs).min(cfg.epochs) {
        let lr = cosine_lr(cfg.lr, cfg.lr_min, epoch as usize, cfg.epochs as usize);
        let mut tr = Mean::default();
        for batch in batches(train, cfg.batch_size, cfg.seed, epoch, true)? {
            if let Some(m) = backend.head_train_step(&batch, lr).map_err(fail)? {
                tr.add(m);
            }
        }
        let mut vl = Mean::default();
        for batch in batches(val, cfg.batch_size, cfg.seed, epoch, false)? {
            if let Some(m) = backend.head_eval_step(&batch).map_err(fail)? {
                vl.add(m);
            }
        }

        let record = HeadEpoch {
            epoch,
            lr,
            train_loss: tr.of(tr.loss),
            train_iou: tr.of(tr.iou),
            val_loss: vl.of(vl.loss),
            val_iou: vl.of(vl.iou),
        };
        tracing::info!(
            epoch,
            lr,
            train_loss = record.train_loss,
            val_loss = record.val_loss,
            backbone = %key.backbone,
            "head-only epoch"
        );
        log.append(
            store,
            &epoch_rows(
                &cfg.run_prefix,
                epoch,
                &[
                    ("lr", lr),
                    ("train_loss", record.train_loss),
                    ("train_iou", record.train_iou),
                    ("val_loss", record.val_loss),
                    ("val_iou", record.val_iou),
                ],
            ),
        )?;

        let improved = record.val_loss < best_val;
        if improved {
            best_val = record.val_loss;
            best_epoch = Some(epoch);
        }
        let bytes = Checkpoint {
            epoch,
            best_val_loss: best_val,
            state: backend.save_state().map_err(fail)?,
        }
        .encode();
        if improved {
            store.put(&best_key, &bytes)?;
        }
        store.put(&last_key, &bytes)?;
        history.push(record);
    }

    Ok(HeadReport {
        history,
        best_epoch,
        best_val_loss: best_val,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_data::MemoryStore;

    fn key() -> CacheKey {
        CacheKey {
            dataset: "wider_face".into(),
            dataset_revision: "r1".into(),
            backbone: "convnextv2_atto".into(),
            weights_id: "sha:abc".into(),
            layers: vec!["stage3".into()],
            input_size: (224, 224),
            max_boxes: 5,
            preprocess: "resize-letterbox/imagenet".into(),
            augment: None,
        }
    }

    const ROOT: &str = "caches";

    fn build(store: &dyn ObjectStore, k: &CacheKey, entries: usize) {
        let m = CacheManifest {
            format_version: FORMAT_VERSION,
            fingerprint: k.fingerprint(),
            entries,
            shapes: vec![vec![4]],
        };
        store
            .put(&k.manifest_key(ROOT), m.encode().as_bytes())
            .unwrap();
    }

    #[test]
    fn the_fingerprint_covers_every_input_to_the_features() {
        let base = key().fingerprint();
        let mut changed = Vec::new();
        for mutate in [
            (|k: &mut CacheKey| k.dataset = "coco".into()) as fn(&mut CacheKey),
            |k: &mut CacheKey| k.dataset_revision = "r2".into(),
            |k: &mut CacheKey| k.backbone = "convnextv2_femto".into(),
            |k: &mut CacheKey| k.weights_id = "sha:def".into(),
            |k: &mut CacheKey| k.layers = vec!["stage2".into()],
            |k: &mut CacheKey| k.layers.push("stage4".into()),
            |k: &mut CacheKey| k.input_size = (256, 224),
            |k: &mut CacheKey| k.input_size = (224, 256),
            |k: &mut CacheKey| k.max_boxes = 6,
            |k: &mut CacheKey| k.preprocess = "resize-stretch/imagenet".into(),
        ] {
            let mut k = key();
            mutate(&mut k);
            changed.push(k.fingerprint());
        }
        assert!(changed.iter().all(|f| *f != base), "{changed:?}");
        let mut sorted = changed.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), changed.len(), "two changes collided");
    }

    #[test]
    fn the_fingerprint_is_stable_across_equal_keys() {
        assert_eq!(key().fingerprint(), key().fingerprint());
        assert_eq!(key().prefix(ROOT), key().prefix(ROOT));
        assert!(key().prefix(ROOT).starts_with("caches/convnextv2_atto/"));
    }

    #[test]
    fn a_matching_cache_is_valid() {
        let store = MemoryStore::new();
        build(&store, &key(), 20);
        assert_eq!(
            status(&store, ROOT, &key(), 20).unwrap(),
            CacheStatus::Valid
        );
    }

    #[test]
    fn a_cache_that_was_never_built_is_missing() {
        let store = MemoryStore::new();
        assert_eq!(
            status(&store, ROOT, &key(), 20).unwrap(),
            CacheStatus::Missing
        );
    }

    #[test]
    fn a_changed_backbone_invalidates_the_cache() {
        let store = MemoryStore::new();
        build(&store, &key(), 20);
        let mut k = key();
        k.weights_id = "sha:def".into();
        // The new key addresses a different prefix, so the old cache is simply not there.
        assert_eq!(status(&store, ROOT, &k, 20).unwrap(), CacheStatus::Missing);
        // Addressed by the old path, the fingerprint mismatch is caught.
        let m = CacheManifest {
            format_version: FORMAT_VERSION,
            fingerprint: key().fingerprint(),
            entries: 20,
            shapes: vec![vec![4]],
        };
        store
            .put(&k.manifest_key(ROOT), m.encode().as_bytes())
            .unwrap();
        assert!(matches!(
            status(&store, ROOT, &k, 20).unwrap(),
            CacheStatus::Stale { .. }
        ));
    }

    #[test]
    fn an_incomplete_cache_is_stale() {
        let store = MemoryStore::new();
        build(&store, &key(), 12);
        assert!(matches!(
            status(&store, ROOT, &key(), 20).unwrap(),
            CacheStatus::Stale { .. }
        ));
    }

    #[test]
    fn an_older_layout_version_is_stale() {
        let store = MemoryStore::new();
        let k = key();
        let m = CacheManifest {
            format_version: FORMAT_VERSION + 1,
            fingerprint: k.fingerprint(),
            entries: 20,
            shapes: vec![vec![4]],
        };
        store
            .put(&k.manifest_key(ROOT), m.encode().as_bytes())
            .unwrap();
        assert!(matches!(
            status(&store, ROOT, &k, 20).unwrap(),
            CacheStatus::Stale { .. }
        ));
    }

    #[test]
    fn a_different_set_of_layers_is_stale() {
        let store = MemoryStore::new();
        build(&store, &key(), 20);
        let mut k = key();
        k.layers.push("stage4".into());
        let m = CacheManifest {
            format_version: FORMAT_VERSION,
            fingerprint: k.fingerprint(),
            entries: 20,
            shapes: vec![vec![4]],
        };
        store
            .put(&k.manifest_key(ROOT), m.encode().as_bytes())
            .unwrap();
        assert!(matches!(
            status(&store, ROOT, &k, 20).unwrap(),
            CacheStatus::Stale { .. }
        ));
    }

    #[test]
    fn augmented_inputs_are_never_cacheable() {
        let store = MemoryStore::new();
        let mut k = key();
        k.augment = Some("hflip0.5".into());
        build(&store, &k, 20);
        assert!(k.uncacheable_reason().is_some());
        assert!(matches!(
            status(&store, ROOT, &k, 20).unwrap(),
            CacheStatus::Stale { .. }
        ));
    }

    #[test]
    fn the_manifest_round_trips_and_rejects_junk() {
        let m = CacheManifest {
            format_version: FORMAT_VERSION,
            fingerprint: 0xdead_beef_0000_0001,
            entries: 7,
            shapes: vec![vec![1, 64, 56, 56], vec![1, 128, 28, 28]],
        };
        assert_eq!(CacheManifest::decode(&m.encode()).unwrap(), m);
        for junk in ["", "entries=7\n", "format_version=x\n", "nonsense\n"] {
            assert!(CacheManifest::decode(junk).is_err(), "{junk:?}");
        }
    }

    // ---- head-only fit ----

    #[derive(Debug, thiserror::Error)]
    #[error("stub head error: {0}")]
    struct StubError(String);

    /// A one-parameter "head": predicts `w` for every box coordinate of the cached feature,
    /// which is the feature's own first value. Loss is the mean absolute error.
    struct StubHead {
        w: f32,
        train_calls: usize,
    }

    impl HeadOnlyBackend for StubHead {
        type Error = StubError;

        fn head_train_step(
            &mut self,
            batch: &FeatureBatch,
            lr: f32,
        ) -> Result<Option<StepMetrics>, StubError> {
            self.train_calls += 1;
            let m = self.head_eval_step(batch)?;
            let mut grad = 0.0;
            for i in 0..batch.len() {
                grad += self.w - batch.maps[0].row(i)[0];
            }
            self.w -= lr * grad / batch.len() as f32;
            Ok(m)
        }

        fn head_eval_step(
            &mut self,
            batch: &FeatureBatch,
        ) -> Result<Option<StepMetrics>, StubError> {
            let mut loss = 0.0;
            for i in 0..batch.len() {
                loss += (self.w - batch.maps[0].row(i)[0]).abs();
            }
            Ok(Some(StepMetrics {
                loss: loss / batch.len() as f32,
                iou: 1.0 - loss / batch.len() as f32,
                samples: batch.len(),
            }))
        }

        fn save_state(&self) -> Result<Vec<u8>, StubError> {
            Ok(self.w.to_le_bytes().to_vec())
        }

        fn load_state(&mut self, bytes: &[u8]) -> Result<(), StubError> {
            let c: [u8; 4] = bytes
                .try_into()
                .map_err(|_| StubError("bad state".into()))?;
            self.w = f32::from_le_bytes(c);
            Ok(())
        }
    }

    /// Stand-in for the `mocap-data` cache: features held in memory.
    struct Features {
        offset: usize,
        count: usize,
    }

    impl FeatureStore for Features {
        fn len(&self) -> usize {
            self.count
        }

        fn get(&self, i: usize) -> Result<CachedFeatures, DataError> {
            if i >= self.count {
                return Err(DataError::OutOfRange {
                    index: i,
                    len: self.count,
                });
            }
            let v = 0.5 + 0.001 * (self.offset + i) as f32;
            Ok(CachedFeatures {
                id: (self.offset + i).to_string(),
                maps: vec![TensorF32::new(vec![4], vec![v; 4])?],
                boxes: TensorF32::new(vec![1, 4], vec![v, v, v + 0.3, v + 0.3])?,
            })
        }
    }

    fn head_cfg(run: &str) -> FitConfig {
        FitConfig {
            epochs: 10,
            batch_size: 8,
            lr: 0.5,
            lr_min: 0.1,
            run_prefix: run.into(),
            ..FitConfig::default()
        }
    }

    #[test]
    fn head_only_training_reduces_the_loss_on_a_valid_cache() {
        let store = MemoryStore::new();
        build(&store, &key(), 48);
        let (train, val) = (
            Features {
                offset: 0,
                count: 32,
            },
            Features {
                offset: 32,
                count: 16,
            },
        );
        let mut head = StubHead {
            w: 0.0,
            train_calls: 0,
        };
        let r = fit_head_only(
            &mut head,
            &train,
            &val,
            &store,
            ROOT,
            &key(),
            &head_cfg("head"),
        )
        .unwrap();
        assert_eq!(r.history.len(), 10);
        let (first, last) = (&r.history[0], r.history.last().unwrap());
        assert!(
            last.val_loss < first.val_loss,
            "{} -> {}",
            first.val_loss,
            last.val_loss
        );
        assert_eq!(head.train_calls, 10 * 4);
        assert!(store.get("head/best.ckpt").is_ok());
        assert_eq!(
            MetricsLog::new("head").last_epoch(&store, "head").unwrap(),
            Some(9)
        );
    }

    #[test]
    fn head_only_training_refuses_to_start_on_an_invalid_cache() {
        let store = MemoryStore::new();
        build(&store, &key(), 10); // the run has 48 entries
        let r = fit_head_only(
            &mut StubHead {
                w: 0.0,
                train_calls: 0,
            },
            &Features {
                offset: 0,
                count: 32,
            },
            &Features {
                offset: 32,
                count: 16,
            },
            &store,
            ROOT,
            &key(),
            &head_cfg("head"),
        );
        assert!(matches!(r, Err(FeatureCacheError::Unusable(_))), "{r:?}");
        assert!(store.get("head/last.ckpt").is_err());
    }

    #[test]
    fn head_only_training_is_deterministic_for_a_fixed_seed() {
        let run = || {
            let store = MemoryStore::new();
            build(&store, &key(), 48);
            let mut head = StubHead {
                w: 0.0,
                train_calls: 0,
            };
            let r = fit_head_only(
                &mut head,
                &Features {
                    offset: 0,
                    count: 32,
                },
                &Features {
                    offset: 32,
                    count: 16,
                },
                &store,
                ROOT,
                &key(),
                &head_cfg("head"),
            )
            .unwrap();
            (head.w, r)
        };
        assert_eq!(run(), run());
    }

    // ---- the cache in a store ----

    /// Like [`key`] but declaring a tiny input, so the fixtures below are small; nothing in
    /// the rules cares how big it is, only that the examples agree with what the key says.
    fn skey() -> CacheKey {
        CacheKey {
            input_size: (8, 8),
            ..key()
        }
    }

    fn store() -> Arc<dyn ObjectStore> {
        Arc::new(MemoryStore::new())
    }

    /// One example per id, whose first pixel is the value the stub backbone turns into the
    /// cached feature — the same values the in-memory `Features` above serve.
    fn examples(ids: std::ops::Range<usize>) -> Vec<Result<Example, DataError>> {
        ids.map(|i| {
            let v = 0.5 + 0.001 * i as f32;
            let mut image = TensorF32::zeros(vec![3, 8, 8]);
            image.data_mut()[0] = v;
            Ok(Example {
                id: i.to_string(),
                image,
                boxes: TensorF32::new(vec![5, 4], vec![v; 20])?,
                keypoints: None,
            })
        })
        .collect()
    }

    /// Stand-in for the frozen backbone of `mocap-burn`: one `[4]` map per sample, taken from
    /// the example's first pixel. `fail_at` is how a build gets interrupted in a test.
    struct StubBackbone {
        calls: usize,
        fail_at: Option<usize>,
    }

    impl StubBackbone {
        fn new() -> StubBackbone {
            StubBackbone {
                calls: 0,
                fail_at: None,
            }
        }

        fn dying_on_call(n: usize) -> StubBackbone {
            StubBackbone {
                calls: 0,
                fail_at: Some(n),
            }
        }
    }

    impl FrozenBackbone for StubBackbone {
        type Error = StubError;

        fn features(&mut self, example: &Example) -> Result<Vec<TensorF32>, StubError> {
            self.calls += 1;
            if self.fail_at == Some(self.calls) {
                return Err(StubError(format!("died on `{}`", example.id)));
            }
            let v = example.image.data()[0];
            Ok(vec![
                TensorF32::new(vec![4], vec![v; 4]).map_err(|e| StubError(e.to_string()))?,
            ])
        }
    }

    /// `StoredFeatures` holds stores and so is not `Debug`; this is `unwrap_err` for it.
    fn open_err(store: Arc<dyn ObjectStore>, k: &CacheKey) -> FeatureCacheError {
        match StoredFeatures::open(store, ROOT, k, vec!["0".into()]) {
            Err(e) => e,
            Ok(_) => panic!(
                "opening the cache at {} should have been refused",
                k.prefix(ROOT)
            ),
        }
    }

    fn built(store: Arc<dyn ObjectStore>, n: usize) -> BuildReport {
        build_cache(
            &mut StubBackbone::new(),
            examples(0..n),
            store,
            ROOT,
            &skey(),
        )
        .unwrap()
    }

    #[test]
    fn the_stored_layout_is_the_one_the_rules_read() {
        let k = skey();
        let cache = k.cache(store(), ROOT).unwrap();
        assert_eq!(cache.manifest_key(), k.manifest_key(ROOT));
        assert!(cache.manifest_key().starts_with(&k.prefix(ROOT)));
        let maps = cache.part(&map_part("stage3")).unwrap();
        assert_eq!(
            maps.key("a/b.jpg").unwrap(),
            format!("{}/maps/stage3/a/b.jpg.mcfc", k.prefix(ROOT))
        );
        assert_eq!(
            cache.part(TARGETS_PART).unwrap().key("a/b.jpg").unwrap(),
            format!("{}/targets/a/b.jpg.mcfc", k.prefix(ROOT))
        );
    }

    #[test]
    fn a_built_cache_validates_against_the_key_that_built_it() {
        let store = store();
        let report = built(store.clone(), 48);
        assert_eq!(report.samples, 48);
        assert_eq!(report.prefix, skey().prefix(ROOT));
        assert_eq!(report.manifest.entries, 48);
        assert_eq!(report.manifest.shapes, vec![vec![4]]);
        assert_eq!(report.manifest.fingerprint, skey().fingerprint());
        assert_eq!(
            status(&*store, ROOT, &skey(), 48).unwrap(),
            CacheStatus::Valid
        );
        // The entry count in the manifest is the store's, not the sample list's.
        let cache = skey().cache(store.clone(), ROOT).unwrap();
        assert_eq!(cache.part(TARGETS_PART).unwrap().entry_count().unwrap(), 48);
        assert_eq!(
            cache.entry_count().unwrap(),
            96,
            "one map and one target each"
        );
    }

    #[test]
    fn a_build_cut_short_leaves_no_manifest_and_never_reads_as_valid() {
        let store = store();
        let e = build_cache(
            &mut StubBackbone::dying_on_call(20),
            examples(0..48),
            store.clone(),
            ROOT,
            &skey(),
        )
        .unwrap_err();
        assert!(matches!(e, FeatureCacheError::Backend(_)), "{e:?}");

        // Nineteen samples made it in, so this is a genuinely half-written cache …
        let cache = skey().cache(store.clone(), ROOT).unwrap();
        assert_eq!(cache.part(TARGETS_PART).unwrap().entry_count().unwrap(), 19);
        // … and it is unsealed, which is the only state an interruption can leave.
        assert!(cache.manifest().unwrap().is_none());
        assert_eq!(
            status(&*store, ROOT, &skey(), 48).unwrap(),
            CacheStatus::Missing,
            "a half-written cache must never read as valid"
        );
        // Not even for the 19 entries it does hold: there is nothing to validate against.
        assert_eq!(
            status(&*store, ROOT, &skey(), 19).unwrap(),
            CacheStatus::Missing
        );
        let e = open_err(store, &skey());
        assert!(e.to_string().contains("never finished"), "{e}");
    }

    #[test]
    fn a_cache_sealed_over_too_few_samples_is_stale_for_the_whole_dataset() {
        let store = store();
        // A build driven over half the dataset: it finishes, so it seals — honestly, with
        // what the store holds.
        let report = built(store.clone(), 24);
        assert_eq!(report.manifest.entries, 24);
        assert_eq!(
            status(&*store, ROOT, &skey(), 24).unwrap(),
            CacheStatus::Valid,
            "it is a valid cache of those 24 samples"
        );
        let CacheStatus::Stale { reason } = status(&*store, ROOT, &skey(), 48).unwrap() else {
            panic!("a cache of 24 entries must be stale for a 48-sample run");
        };
        assert!(reason.contains("24"), "{reason}");
        assert!(reason.contains("48"), "{reason}");

        // And the fit refuses, rather than training a head on half the data.
        let ids: Vec<String> = (0..48).map(|i| i.to_string()).collect();
        let train = StoredFeatures::open(store.clone(), ROOT, &skey(), ids[..32].to_vec()).unwrap();
        let val = StoredFeatures::open(store.clone(), ROOT, &skey(), ids[32..].to_vec()).unwrap();
        let r = fit_head_only(
            &mut StubHead {
                w: 0.0,
                train_calls: 0,
            },
            &train,
            &val,
            &*store,
            ROOT,
            &skey(),
            &head_cfg("head"),
        );
        match r {
            Err(FeatureCacheError::Unusable(m)) => assert!(m.contains("24"), "{m}"),
            other => panic!("{other:?}"),
        }
        assert!(store.get("head/last.ckpt").is_err());
    }

    #[test]
    fn head_only_training_over_a_store_backed_cache_matches_the_in_memory_run() {
        let store = store();
        built(store.clone(), 48);
        let ids: Vec<String> = (0..48).map(|i| i.to_string()).collect();
        let train = StoredFeatures::open(store.clone(), ROOT, &skey(), ids[..32].to_vec()).unwrap();
        let val = StoredFeatures::open(store.clone(), ROOT, &skey(), ids[32..].to_vec()).unwrap();
        assert_eq!(train.len(), 32);
        assert_eq!(train.shapes(), &[vec![4]]);
        assert_eq!(train.get(0).unwrap().id, "0");
        assert_eq!(train.get(0).unwrap().boxes.shape(), &[5, 4]);
        assert!(train.get(32).is_err(), "past the end of the id list");

        let mut head = StubHead {
            w: 0.0,
            train_calls: 0,
        };
        let stored = fit_head_only(
            &mut head,
            &train,
            &val,
            &*store,
            ROOT,
            &skey(),
            &head_cfg("head"),
        )
        .unwrap();

        // The same features served from memory must train to the same numbers: the store is
        // storage and nothing else.
        let mem = MemoryStore::new();
        build(&mem, &skey(), 48);
        let in_memory = fit_head_only(
            &mut StubHead {
                w: 0.0,
                train_calls: 0,
            },
            &Features {
                offset: 0,
                count: 32,
            },
            &Features {
                offset: 32,
                count: 16,
            },
            &mem,
            ROOT,
            &skey(),
            &head_cfg("head"),
        )
        .unwrap();
        assert_eq!(stored, in_memory);
        assert!(stored.history.last().unwrap().val_loss < stored.history[0].val_loss);
        assert_eq!(head.train_calls, 10 * 4);
    }

    #[test]
    fn a_cache_built_with_one_backbone_is_refused_to_another() {
        let store = store();
        built(store.clone(), 48);

        // Same backbone, different weights: a different fingerprint, so a different prefix,
        // and the refusal names the backbone and the path it looked under.
        let mut other = skey();
        other.weights_id = "sha:def".into();
        assert_ne!(other.prefix(ROOT), skey().prefix(ROOT));
        assert_eq!(
            status(&*store, ROOT, &other, 48).unwrap(),
            CacheStatus::Missing
        );
        let e = open_err(store.clone(), &other);
        assert!(e.to_string().contains(&other.prefix(ROOT)), "{e}");

        // A different backbone altogether is named in the path, so in the refusal too.
        let mut renamed = skey();
        renamed.backbone = "convnextv2_femto".into();
        let e = open_err(store.clone(), &renamed);
        assert!(e.to_string().contains("convnextv2_femto"), "{e}");

        // The cache that was built is untouched by either refusal.
        assert_eq!(
            status(&*store, ROOT, &skey(), 48).unwrap(),
            CacheStatus::Valid
        );
    }

    #[test]
    fn a_cache_built_with_one_preprocessing_is_refused_to_another() {
        let store = store();
        built(store.clone(), 48);
        let mut other = skey();
        other.preprocess = "resize-stretch/imagenet".into();

        // Copy the built manifest to where the other preprocessing would look, so the
        // refusal cannot come from the path alone: the fingerprint has to catch it.
        let text = skey()
            .cache(store.clone(), ROOT)
            .unwrap()
            .manifest()
            .unwrap()
            .unwrap();
        other
            .cache(store.clone(), ROOT)
            .unwrap()
            .put_manifest(&text)
            .unwrap();

        let CacheStatus::Stale { reason } = status(&*store, ROOT, &other, 48).unwrap() else {
            panic!("features of another preprocessing must not read as valid");
        };
        assert!(
            reason.contains(&format!("{:016x}", skey().fingerprint())),
            "{reason}"
        );
        assert!(
            reason.contains(&format!("{:016x}", other.fingerprint())),
            "{reason}"
        );

        // It opens — the manifest is well-formed — and the fit still refuses it.
        let ids: Vec<String> = (0..48).map(|i| i.to_string()).collect();
        let train = StoredFeatures::open(store.clone(), ROOT, &other, ids[..32].to_vec()).unwrap();
        let val = StoredFeatures::open(store.clone(), ROOT, &other, ids[32..].to_vec()).unwrap();
        let r = fit_head_only(
            &mut StubHead {
                w: 0.0,
                train_calls: 0,
            },
            &train,
            &val,
            &*store,
            ROOT,
            &other,
            &head_cfg("head"),
        );
        assert!(matches!(r, Err(FeatureCacheError::Unusable(_))), "{r:?}");
    }

    #[test]
    fn the_builder_refuses_what_it_cannot_cache_honestly() {
        // Augmentation: refused before a single forward pass.
        let mut augmented = skey();
        augmented.augment = Some("hflip0.5".into());
        let mut backbone = StubBackbone::new();
        let store = store();
        let e = build_cache(
            &mut backbone,
            examples(0..4),
            store.clone(),
            ROOT,
            &augmented,
        )
        .unwrap_err();
        assert!(e.to_string().contains("hflip0.5"), "{e}");
        assert_eq!(backbone.calls, 0);
        assert!(
            augmented
                .cache(store.clone(), ROOT)
                .unwrap()
                .manifest()
                .unwrap()
                .is_none()
        );

        // An example that is not the size the key declares: the key would be describing
        // features it did not produce.
        let mut big = skey();
        big.input_size = (16, 16);
        let e = build_cache(
            &mut StubBackbone::new(),
            examples(0..4),
            store.clone(),
            ROOT,
            &big,
        )
        .unwrap_err();
        assert!(e.to_string().contains("[3, 16, 16]"), "{e}");

        // Boxes that are not `[max_boxes, 4]`.
        let mut slots = skey();
        slots.max_boxes = 7;
        let e = build_cache(
            &mut StubBackbone::new(),
            examples(0..4),
            store.clone(),
            ROOT,
            &slots,
        )
        .unwrap_err();
        assert!(e.to_string().contains("[7, 4]"), "{e}");

        // An empty build has nothing to seal.
        let e = build_cache(
            &mut StubBackbone::new(),
            vec![],
            store.clone(),
            ROOT,
            &skey(),
        )
        .unwrap_err();
        assert!(matches!(e, FeatureCacheError::EmptySet("build")), "{e:?}");
        assert!(
            skey()
                .cache(store, ROOT)
                .unwrap()
                .manifest()
                .unwrap()
                .is_none(),
            "no refused build may leave a seal behind"
        );
    }

    #[test]
    fn a_backbone_whose_maps_change_shape_is_refused_mid_build() {
        struct Drifting(usize);
        impl FrozenBackbone for Drifting {
            type Error = StubError;
            fn features(&mut self, _: &Example) -> Result<Vec<TensorF32>, StubError> {
                self.0 += 1;
                Ok(vec![TensorF32::zeros(vec![if self.0 > 2 { 6 } else { 4 }])])
            }
        }
        let store = store();
        let e = build_cache(
            &mut Drifting(0),
            examples(0..4),
            store.clone(),
            ROOT,
            &skey(),
        )
        .unwrap_err();
        assert!(matches!(e, FeatureCacheError::MapShape { .. }), "{e:?}");
        assert!(
            skey()
                .cache(store, ROOT)
                .unwrap()
                .manifest()
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn an_entry_missing_from_a_sealed_cache_is_an_error_rather_than_a_miss() {
        // A seal with no entries under it: the only way this arises is a cache damaged after
        // it was built, and it must not read as a tensor of anything.
        let store = store();
        let m = CacheManifest {
            format_version: FORMAT_VERSION,
            fingerprint: skey().fingerprint(),
            entries: 1,
            shapes: vec![vec![4]],
        };
        skey()
            .cache(store.clone(), ROOT)
            .unwrap()
            .put_manifest(&m.encode())
            .unwrap();
        let features = StoredFeatures::open(store, ROOT, &skey(), vec!["0".into()]).unwrap();
        let e = features.get(0).unwrap_err();
        assert!(e.to_string().contains("stage3"), "{e}");
        assert!(e.to_string().contains("sample `0`"), "{e}");
    }

    #[test]
    fn a_batch_with_mismatched_map_counts_is_rejected() {
        let items = vec![
            CachedFeatures {
                id: "a".into(),
                maps: vec![TensorF32::zeros(vec![4])],
                boxes: TensorF32::zeros(vec![1, 4]),
            },
            CachedFeatures {
                id: "b".into(),
                maps: vec![],
                boxes: TensorF32::zeros(vec![1, 4]),
            },
        ];
        assert!(matches!(
            FeatureBatch::collate(&items),
            Err(FeatureCacheError::MapCount { .. })
        ));
    }
}
