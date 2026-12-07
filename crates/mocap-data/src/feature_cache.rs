//! On-disk cache of precomputed backbone features, for head-only training.
//!
//! Training a head on frozen features means running the backbone once per sample instead of
//! once per epoch (this replaces the prototype's `dataset_embedding.py`). This module is the
//! *storage* half of that: it writes and reads [`TensorF32`] blobs keyed by sample id through
//! an [`ObjectStore`], and knows nothing about any model — producing the features is the
//! caller's job, which keeps `mocap-data` free of both sides of the dependency rule.
//!
//! # Blob layout
//!
//! A self-describing little-endian header, then the payload:
//!
//! | offset | size | meaning |
//! |---|---|---|
//! | 0 | 4 | magic `MCFC` |
//! | 4 | 2 | format version (`1`) |
//! | 6 | 2 | dtype code (`1` = f32) |
//! | 8 | 2 | rank |
//! | 10 | 2 | padding, must be zero |
//! | 12 | `8 × rank` | dimensions, `u64` each |
//! | … | `4 × numel` | `f32` payload |
//!
//! The header exists so that a blob written by another build, with another dtype, or truncated
//! in transit, is rejected with a [`DataError`] instead of being reinterpreted as features. The
//! shape travels with the data, so [`FeatureCache::get_shaped`] can refuse an entry whose shape
//! is not the one the caller is about to feed its head.
//!
//! # Misses
//!
//! A cache *miss* is `Ok(None)`, not an error: the normal path is "look up, and compute it if it
//! is not there" ([`FeatureCache::get_or_insert_with`]). Any other failure — a corrupt blob, a
//! shape disagreement, an unreadable store — is an `Err`, because silently recomputing over a
//! broken cache would hide the breakage.
//!
//! # Store layout
//!
//! One cache is one namespace. Inside it are entries, optional [`part`](FeatureCache::part)
//! sub-namespaces, and exactly one non-entry object, the manifest:
//!
//! ```text
//! <prefix>/<namespace>/manifest.txt              the seal; written last, by put_manifest
//! <prefix>/<namespace>/<part>/<sample id>.mcfc   an entry of a part
//! <prefix>/<namespace>/<sample id>.mcfc          an entry of the namespace itself
//! ```
//!
//! The manifest's *contents* are not this crate's business — what makes a cache valid for a
//! run is a training-loop rule, and `mocap-train`'s `feature_cache` owns it — so it travels
//! through here as opaque text. The layout is, and it carries one guarantee:
//!
//! **A build that is interrupted leaves no manifest.** Entries are written first and the
//! manifest last, in one `put` of one object, so there is no state in which a cache is sealed
//! but incomplete *as a result of being cut short*. A reader that finds no manifest knows the
//! build never finished; a reader that finds one knows every entry the manifest counts was
//! written before it. [`entry_count`](FeatureCache::entry_count) is the other half: the number
//! of entries actually in the store, so a builder seals with what it can see rather than with
//! what it intended, and a cache of the wrong size is detectable without reading every blob.
//!
//! What this does *not* cover: a blob whose own `put` was cut short. [`ObjectStore::put`] is
//! not specified to be atomic ([`crate::LocalStore`] writes in place), so a build killed
//! mid-`put` can leave a truncated entry behind. It is counted by `entry_count` like any
//! other, so such a cache can seal — but the truncated entry is then rejected on read by the
//! header check above, loudly, rather than read as features.

use crate::store::validate_key;
use crate::{DataError, ObjectStore, TensorF32};
use std::sync::Arc;

const MAGIC: [u8; 4] = *b"MCFC";
/// Name of the manifest object: the one object in a cache's namespace that is not an entry.
/// Entries end in `.mcfc`, so no sample id can collide with it.
pub const MANIFEST_NAME: &str = "manifest.txt";
/// Blob format version.
pub const FORMAT_VERSION: u16 = 1;
/// The only dtype written so far.
const DTYPE_F32: u16 = 1;
const HEADER_LEN: usize = 12;
/// A rank no real feature map reaches; a larger one means the blob is not what we think.
const MAX_RANK: usize = 8;

fn corrupt(key: &str, msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: format!("feature cache entry `{key}`"),
        msg: msg.into(),
    }
}

/// Encode a tensor as a cache blob.
pub fn encode(tensor: &TensorF32) -> Result<Vec<u8>, DataError> {
    let shape = tensor.shape();
    if shape.len() > MAX_RANK {
        return Err(DataError::Shape(format!(
            "rank {} exceeds the cache limit of {MAX_RANK}",
            shape.len()
        )));
    }
    let mut out = Vec::with_capacity(HEADER_LEN + 8 * shape.len() + 4 * tensor.numel());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&DTYPE_F32.to_le_bytes());
    out.extend_from_slice(&(shape.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // padding
    for d in shape {
        out.extend_from_slice(&(*d as u64).to_le_bytes());
    }
    for v in tensor.data() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// Decode a cache blob, checking the header against the payload length.
pub fn decode(key: &str, bytes: &[u8]) -> Result<TensorF32, DataError> {
    let head = bytes
        .get(..HEADER_LEN)
        .ok_or_else(|| corrupt(key, format!("shorter than a {HEADER_LEN}-byte header")))?;
    if head[..4] != MAGIC {
        return Err(corrupt(key, "not a feature cache blob (bad magic)"));
    }
    let version = u16::from_le_bytes([head[4], head[5]]);
    if version != FORMAT_VERSION {
        return Err(corrupt(
            key,
            format!("format version {version}, this build reads {FORMAT_VERSION}"),
        ));
    }
    let dtype = u16::from_le_bytes([head[6], head[7]]);
    if dtype != DTYPE_F32 {
        return Err(corrupt(key, format!("dtype code {dtype} is not f32")));
    }
    let rank = u16::from_le_bytes([head[8], head[9]]) as usize;
    if rank > MAX_RANK {
        return Err(corrupt(key, format!("rank {rank} exceeds {MAX_RANK}")));
    }
    if u16::from_le_bytes([head[10], head[11]]) != 0 {
        return Err(corrupt(key, "reserved header bytes are not zero"));
    }

    let dims_end = HEADER_LEN + 8 * rank;
    let dim_bytes = bytes
        .get(HEADER_LEN..dims_end)
        .ok_or_else(|| corrupt(key, "header claims more dimensions than the blob holds"))?;
    let mut shape = Vec::with_capacity(rank);
    let mut numel: usize = 1;
    for d in dim_bytes.as_chunks::<8>().0 {
        let d = u64::from_le_bytes(*d) as usize;
        numel = numel
            .checked_mul(d)
            .ok_or_else(|| corrupt(key, "dimensions overflow"))?;
        shape.push(d);
    }

    let payload = &bytes[dims_end..];
    if payload.len() != numel * 4 {
        return Err(corrupt(
            key,
            format!(
                "shape {shape:?} needs {} payload bytes, got {}",
                numel * 4,
                payload.len()
            ),
        ));
    }
    let data = payload
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    TensorF32::new(shape, data)
}

/// A keyed store of precomputed features under one prefix of an [`ObjectStore`].
pub struct FeatureCache {
    store: Arc<dyn ObjectStore>,
    prefix: String,
    /// Written into the key, so features from different backbones or input sizes cannot be
    /// mixed up: `<prefix>/<namespace>/<sample id>.mcfc`.
    namespace: String,
}

impl FeatureCache {
    /// `namespace` should identify what produced the features (backbone name, weights revision
    /// and input size, say), since nothing else distinguishes one cache from another.
    pub fn new(
        store: Arc<dyn ObjectStore>,
        prefix: &str,
        namespace: &str,
    ) -> Result<FeatureCache, DataError> {
        let cache = FeatureCache {
            store,
            prefix: prefix.trim_matches('/').to_string(),
            namespace: namespace.trim_matches('/').to_string(),
        };
        if cache.namespace.is_empty() {
            return Err(DataError::Store("feature cache namespace is empty".into()));
        }
        // Fail now rather than on the first put with a confusing key error.
        cache.key("probe")?;
        Ok(cache)
    }

    /// Everything this cache owns lives under this key prefix, manifest included.
    pub fn dir(&self) -> String {
        if self.prefix.is_empty() {
            format!("{}/", self.namespace)
        } else {
            format!("{}/{}/", self.prefix, self.namespace)
        }
    }

    /// What distinguishes this cache from another under the same prefix.
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// The object key for a sample id. Sample ids are object keys themselves (they contain
    /// `/`), so the result is validated with the store's own key rules.
    pub fn key(&self, sample_id: &str) -> Result<String, DataError> {
        let id = sample_id.trim_matches('/');
        if id.is_empty() {
            return Err(DataError::Store("empty sample id".into()));
        }
        let key = format!("{}{id}.mcfc", self.dir());
        validate_key(&key)?;
        Ok(key)
    }

    /// A cache in a sub-namespace of this one: one part per cached feature map, say, plus one
    /// for the targets, so that every part holds exactly one entry per sample and a part that
    /// is short of the others is visible as such.
    pub fn part(&self, name: &str) -> Result<FeatureCache, DataError> {
        let name = name.trim_matches('/');
        if name.is_empty() {
            return Err(DataError::Store("empty cache part name".into()));
        }
        if name == MANIFEST_NAME {
            return Err(DataError::Store(format!(
                "cache part `{name}` collides with the manifest object"
            )));
        }
        FeatureCache::new(
            self.store.clone(),
            &self.prefix,
            &format!("{}/{name}", self.namespace),
        )
    }

    /// Where this cache's manifest lives.
    pub fn manifest_key(&self) -> String {
        format!("{}{MANIFEST_NAME}", self.dir())
    }

    /// Seal the cache: write the manifest, which a builder does **last**, once every entry is
    /// in the store. The text is opaque here — what it has to say is the caller's rule.
    pub fn put_manifest(&self, text: &str) -> Result<(), DataError> {
        if text.is_empty() {
            // An empty seal would have to be read as a corrupt one; refuse to write it.
            return Err(DataError::Store(format!(
                "refusing to seal `{}` with an empty manifest",
                self.manifest_key()
            )));
        }
        self.store.put(&self.manifest_key(), text.as_bytes())
    }

    /// The manifest text, or `Ok(None)` when the cache was never sealed — which is what an
    /// interrupted build leaves behind.
    pub fn manifest(&self) -> Result<Option<String>, DataError> {
        let key = self.manifest_key();
        match self.store.get(&key) {
            Ok(bytes) => String::from_utf8(bytes)
                .map(Some)
                .map_err(|_| corrupt(&key, "manifest is not UTF-8")),
            Err(DataError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// How many entries are actually in the store, counting those of every
    /// [`part`](Self::part). A builder seals with this rather than with the number of samples
    /// it meant to write, so the count in a manifest is one the store can be held to.
    pub fn entry_count(&self) -> Result<usize, DataError> {
        Ok(self.ids()?.len())
    }

    pub fn put(&self, sample_id: &str, features: &TensorF32) -> Result<(), DataError> {
        self.store.put(&self.key(sample_id)?, &encode(features)?)
    }

    /// The cached features, or `Ok(None)` on a miss.
    pub fn get(&self, sample_id: &str) -> Result<Option<TensorF32>, DataError> {
        let key = self.key(sample_id)?;
        match self.store.get(&key) {
            Ok(bytes) => decode(&key, &bytes).map(Some),
            Err(DataError::NotFound(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Like [`get`](Self::get), but an entry whose shape is not `shape` is an error rather than
    /// a value the caller would feed to a head that cannot take it.
    pub fn get_shaped(
        &self,
        sample_id: &str,
        shape: &[usize],
    ) -> Result<Option<TensorF32>, DataError> {
        let Some(tensor) = self.get(sample_id)? else {
            return Ok(None);
        };
        if tensor.shape() != shape {
            return Err(DataError::Shape(format!(
                "cached features for `{sample_id}` have shape {:?}, expected {shape:?}",
                tensor.shape()
            )));
        }
        Ok(Some(tensor))
    }

    pub fn contains(&self, sample_id: &str) -> Result<bool, DataError> {
        Ok(self.get(sample_id)?.is_some())
    }

    /// The hit-or-compute path: return the cached features, or compute, store and return them.
    /// A cached entry of the wrong shape is an error, not something to overwrite silently.
    pub fn get_or_insert_with<F>(
        &self,
        sample_id: &str,
        shape: &[usize],
        compute: F,
    ) -> Result<TensorF32, DataError>
    where
        F: FnOnce() -> Result<TensorF32, DataError>,
    {
        if let Some(hit) = self.get_shaped(sample_id, shape)? {
            return Ok(hit);
        }
        let computed = compute()?;
        if computed.shape() != shape {
            return Err(DataError::Shape(format!(
                "computed features for `{sample_id}` have shape {:?}, expected {shape:?}",
                computed.shape()
            )));
        }
        self.put(sample_id, &computed)?;
        Ok(computed)
    }

    /// Sample ids present in the cache, in key order. The manifest is not one of them (it
    /// does not end in `.mcfc`); the entries of a [`part`](Self::part) are, prefixed by the
    /// part's name.
    pub fn ids(&self) -> Result<Vec<String>, DataError> {
        let prefix = self.dir();
        Ok(self
            .store
            .list(&prefix)?
            .into_iter()
            .filter_map(|k| {
                k.strip_prefix(&prefix)
                    .and_then(|r| r.strip_suffix(".mcfc"))
                    .map(str::to_string)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    fn cache() -> FeatureCache {
        FeatureCache::new(Arc::new(MemoryStore::new()), "cache", "convnext_tiny@224").unwrap()
    }

    fn features(shape: Vec<usize>) -> TensorF32 {
        let n: usize = shape.iter().product();
        TensorF32::new(shape, (0..n).map(|i| i as f32 * 0.5 - 1.0).collect()).unwrap()
    }

    #[test]
    fn features_round_trip_through_the_store() {
        let c = cache();
        let t = features(vec![2, 3, 4]);
        c.put("datasets/WIDER-Face/train/images/0--Parade/a.jpg", &t)
            .unwrap();
        let back = c
            .get("datasets/WIDER-Face/train/images/0--Parade/a.jpg")
            .unwrap()
            .unwrap();
        assert_eq!(back, t);
        assert_eq!(back.shape(), &[2, 3, 4]);
    }

    #[test]
    fn a_miss_is_none_rather_than_an_error() {
        let c = cache();
        assert!(c.get("never/cached.jpg").unwrap().is_none());
        assert!(!c.contains("never/cached.jpg").unwrap());
        assert!(
            c.get_shaped("never/cached.jpg", &[1, 1]).unwrap().is_none(),
            "a miss stays a miss even when a shape is demanded"
        );
    }

    #[test]
    fn an_entry_whose_shape_disagrees_with_the_request_is_rejected() {
        let c = cache();
        c.put("a.jpg", &features(vec![4, 4])).unwrap();
        assert!(c.get_shaped("a.jpg", &[4, 4]).unwrap().is_some());
        let e = match c.get_shaped("a.jpg", &[16]) {
            Err(e) => e,
            Ok(_) => panic!("a [4, 4] entry must not satisfy a [16] request"),
        };
        assert!(matches!(e, DataError::Shape(_)), "{e}");
        assert!(e.to_string().contains("[4, 4]"), "{e}");
        // Same element count, different rank, is still a disagreement.
        assert!(c.get_shaped("a.jpg", &[2, 8]).is_err());
    }

    #[test]
    fn get_or_insert_with_computes_once_and_then_hits() {
        let c = cache();
        let calls = std::cell::Cell::new(0);
        let compute = || {
            calls.set(calls.get() + 1);
            Ok(features(vec![3, 2]))
        };
        let first = c.get_or_insert_with("x.jpg", &[3, 2], compute).unwrap();
        let second = c
            .get_or_insert_with("x.jpg", &[3, 2], || panic!("must not recompute"))
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(calls.get(), 1);
        // A computation that returns the wrong shape is caught before it is stored.
        assert!(matches!(
            c.get_or_insert_with("y.jpg", &[3, 2], || Ok(features(vec![6]))),
            Err(DataError::Shape(_))
        ));
        assert!(!c.contains("y.jpg").unwrap());
    }

    #[test]
    fn overwriting_an_entry_replaces_it() {
        let c = cache();
        c.put("a.jpg", &features(vec![2])).unwrap();
        c.put("a.jpg", &features(vec![5])).unwrap();
        assert_eq!(c.get("a.jpg").unwrap().unwrap().shape(), &[5]);
        assert_eq!(c.ids().unwrap(), vec!["a.jpg"]);
    }

    #[test]
    fn a_scalar_and_an_empty_tensor_round_trip() {
        let c = cache();
        let scalar = TensorF32::new(vec![], vec![4.25]).unwrap();
        c.put("scalar", &scalar).unwrap();
        assert_eq!(c.get("scalar").unwrap().unwrap(), scalar);
        let empty = TensorF32::new(vec![0, 3], vec![]).unwrap();
        c.put("empty", &empty).unwrap();
        assert_eq!(c.get("empty").unwrap().unwrap(), empty);
    }

    #[test]
    fn corrupt_blobs_are_errors_rather_than_misses_or_garbage() {
        let store = Arc::new(MemoryStore::new());
        let c = FeatureCache::new(store.clone(), "cache", "ns").unwrap();
        let good = encode(&features(vec![2, 2])).unwrap();
        let key = c.key("a.jpg").unwrap();

        // too short to hold a header
        store.put(&key, &good[..6]).unwrap();
        assert!(c.get("a.jpg").is_err());
        // wrong magic
        let mut bad = good.clone();
        bad[0] = b'X';
        store.put(&key, &bad).unwrap();
        assert!(c.get("a.jpg").unwrap_err().to_string().contains("magic"));
        // unknown version
        let mut bad = good.clone();
        bad[4] = 9;
        store.put(&key, &bad).unwrap();
        assert!(c.get("a.jpg").unwrap_err().to_string().contains("version"));
        // unknown dtype
        let mut bad = good.clone();
        bad[6] = 7;
        store.put(&key, &bad).unwrap();
        assert!(c.get("a.jpg").unwrap_err().to_string().contains("dtype"));
        // reserved bytes used
        let mut bad = good.clone();
        bad[10] = 1;
        store.put(&key, &bad).unwrap();
        assert!(c.get("a.jpg").is_err());
        // absurd rank
        let mut bad = good.clone();
        bad[8] = 200;
        store.put(&key, &bad).unwrap();
        assert!(c.get("a.jpg").unwrap_err().to_string().contains("rank"));
        // truncated payload: the header's shape no longer matches
        store.put(&key, &good[..good.len() - 4]).unwrap();
        let e = c.get("a.jpg").unwrap_err();
        assert!(e.to_string().contains("payload bytes"), "{e}");
        // dimensions cut off mid-header
        store.put(&key, &good[..HEADER_LEN + 4]).unwrap();
        assert!(c.get("a.jpg").is_err());
        // empty value
        store.put(&key, b"").unwrap();
        assert!(c.get("a.jpg").is_err());
        // and the good blob still reads
        store.put(&key, &good).unwrap();
        assert!(c.get("a.jpg").unwrap().is_some());
    }

    #[test]
    fn namespaces_keep_separate_caches_apart() {
        let store: Arc<dyn ObjectStore> = Arc::new(MemoryStore::new());
        let a = FeatureCache::new(store.clone(), "cache", "convnext@224").unwrap();
        let b = FeatureCache::new(store.clone(), "cache", "convnext@384").unwrap();
        a.put("x.jpg", &features(vec![2])).unwrap();
        assert!(a.contains("x.jpg").unwrap());
        assert!(
            !b.contains("x.jpg").unwrap(),
            "another namespace must not see these features"
        );
        assert_eq!(a.ids().unwrap(), vec!["x.jpg"]);
        assert!(b.ids().unwrap().is_empty());
        assert!(a.key("x.jpg").unwrap().starts_with("cache/convnext@224/"));
    }

    #[test]
    fn unusable_ids_and_namespaces_are_rejected() {
        let store: Arc<dyn ObjectStore> = Arc::new(MemoryStore::new());
        let c = FeatureCache::new(store.clone(), "cache", "ns").unwrap();
        assert!(c.key("").is_err());
        assert!(c.key("/").is_err());
        assert!(c.key("a//b").is_err());
        assert!(c.key("a/../b").is_err());
        assert!(c.put("", &features(vec![1])).is_err());
        assert!(FeatureCache::new(store.clone(), "cache", "").is_err());
        assert!(FeatureCache::new(store, "cache", "..").is_err());
    }

    #[test]
    fn an_empty_prefix_gives_keys_without_a_leading_slash() {
        let c = FeatureCache::new(Arc::new(MemoryStore::new()), "", "ns").unwrap();
        assert_eq!(c.key("a.jpg").unwrap(), "ns/a.jpg.mcfc");
        c.put("a.jpg", &features(vec![1])).unwrap();
        assert_eq!(c.ids().unwrap(), vec!["a.jpg"]);
    }

    #[test]
    fn a_cache_is_sealed_by_a_manifest_written_after_the_entries() {
        let c = cache();
        // Mid-build: entries are in the store and nothing is sealed yet.
        c.put("a.jpg", &features(vec![2])).unwrap();
        c.put("b.jpg", &features(vec![2])).unwrap();
        assert_eq!(c.entry_count().unwrap(), 2);
        assert!(
            c.manifest().unwrap().is_none(),
            "an unfinished build must not read as sealed"
        );
        // The seal goes in last, carrying the count the store can be held to.
        c.put_manifest(&format!("entries={}\n", c.entry_count().unwrap()))
            .unwrap();
        assert_eq!(c.manifest().unwrap().unwrap(), "entries=2\n");
        assert_eq!(
            c.manifest_key(),
            "cache/convnext_tiny@224/manifest.txt",
            "the manifest sits beside the entries, not inside them"
        );
    }

    #[test]
    fn the_manifest_is_not_an_entry() {
        let c = cache();
        c.put("a.jpg", &features(vec![2])).unwrap();
        c.put_manifest("entries=1\n").unwrap();
        assert_eq!(c.ids().unwrap(), vec!["a.jpg"]);
        assert_eq!(c.entry_count().unwrap(), 1);
        // And a sample id of that name is still a distinct object.
        c.put("manifest.txt", &features(vec![2])).unwrap();
        assert_eq!(c.manifest().unwrap().unwrap(), "entries=1\n");
        assert_eq!(c.ids().unwrap(), vec!["a.jpg", "manifest.txt"]);
    }

    #[test]
    fn an_empty_manifest_is_refused_rather_than_written() {
        let c = cache();
        assert!(matches!(c.put_manifest(""), Err(DataError::Store(_))));
        assert!(c.manifest().unwrap().is_none());
    }

    #[test]
    fn a_non_utf8_manifest_is_an_error_rather_than_a_miss() {
        let store = Arc::new(MemoryStore::new());
        let c = FeatureCache::new(store.clone(), "cache", "ns").unwrap();
        store.put(&c.manifest_key(), &[0xff, 0xfe]).unwrap();
        assert!(c.manifest().is_err());
    }

    #[test]
    fn parts_hold_one_entry_each_and_count_up_into_the_cache() {
        let c = cache();
        let stage3 = c.part("maps/stage3").unwrap();
        let targets = c.part("targets").unwrap();
        stage3.put("a.jpg", &features(vec![2])).unwrap();
        targets.put("a.jpg", &features(vec![1, 4])).unwrap();
        targets.put("b.jpg", &features(vec![1, 4])).unwrap();

        assert_eq!(stage3.ids().unwrap(), vec!["a.jpg"]);
        assert_eq!(targets.ids().unwrap(), vec!["a.jpg", "b.jpg"]);
        // A part short of the others is visible as such without reading a blob.
        assert_eq!(stage3.entry_count().unwrap(), 1);
        assert_eq!(targets.entry_count().unwrap(), 2);
        // Parts live under the cache, so the cache sees all of it.
        assert_eq!(c.entry_count().unwrap(), 3);
        assert!(
            stage3
                .key("a.jpg")
                .unwrap()
                .starts_with("cache/convnext_tiny@224/maps/stage3/")
        );
        // Each part has a manifest key of its own, under the cache's.
        assert_ne!(stage3.manifest_key(), c.manifest_key());
        assert!(stage3.manifest_key().starts_with(&c.dir()));
    }

    #[test]
    fn unusable_part_names_are_rejected() {
        let c = cache();
        assert!(c.part("").is_err());
        assert!(c.part("/").is_err());
        assert!(c.part("manifest.txt").is_err());
        assert!(c.part("..").is_err());
        assert!(c.part("a//b").is_err());
    }

    #[test]
    fn rank_beyond_the_cache_limit_is_refused_on_write() {
        let c = cache();
        let huge = TensorF32::new(vec![1; MAX_RANK + 1], vec![0.0]).unwrap();
        assert!(matches!(c.put("a", &huge), Err(DataError::Shape(_))));
        let ok = TensorF32::new(vec![1; MAX_RANK], vec![0.0]).unwrap();
        assert!(c.put("a", &ok).is_ok());
    }
}
