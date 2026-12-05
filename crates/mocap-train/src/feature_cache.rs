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
//! [`FeatureStore`] seam a `mocap-data` cache implements, and [`fit_head_only`].

use crate::backend::StepMetrics;
use crate::checkpoint::{Checkpoint, CheckpointError};
use crate::fit::FitConfig;
use crate::metrics::{MetricsError, MetricsLog, epoch_rows};
use crate::schedule::cosine_lr;
use mocap_data::rng::Rng;
use mocap_data::{DataError, ObjectStore, TensorF32};

/// Layout version of the cache; a change invalidates every cache written before it.
pub const FORMAT_VERSION: u32 = 1;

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
