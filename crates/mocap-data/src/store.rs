//! Object storage abstraction. Datasets and checkpoints are addressed by string keys
//! (`datasets/WIDER-Face/train/images/…`) so the same code runs against a local directory,
//! memory (tests) or an S3-compatible bucket.
//!
//! An S3 implementation is intentionally not included yet: it needs the service's endpoint,
//! addressing style and credential scheme. It plugs in by implementing [`ObjectStore`].

use crate::DataError;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::RwLock;

pub trait ObjectStore: Send + Sync {
    fn get(&self, key: &str) -> Result<Vec<u8>, DataError>;
    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), DataError>;
    /// Keys starting with `prefix`, sorted.
    fn list(&self, prefix: &str) -> Result<Vec<String>, DataError>;
}

/// In-memory store for tests.
#[derive(Default)]
pub struct MemoryStore {
    objects: RwLock<BTreeMap<String, Vec<u8>>>,
}

impl MemoryStore {
    pub fn new() -> MemoryStore {
        MemoryStore::default()
    }
}

impl ObjectStore for MemoryStore {
    fn get(&self, key: &str) -> Result<Vec<u8>, DataError> {
        self.objects
            .read()
            .unwrap()
            .get(key)
            .cloned()
            .ok_or_else(|| DataError::NotFound(key.into()))
    }

    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), DataError> {
        self.objects
            .write()
            .unwrap()
            .insert(key.into(), bytes.to_vec());
        Ok(())
    }

    fn list(&self, prefix: &str) -> Result<Vec<String>, DataError> {
        Ok(self
            .objects
            .read()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with(prefix))
            .cloned()
            .collect())
    }
}

/// Keys map to paths under a root directory.
pub struct LocalStore {
    root: PathBuf,
}

impl LocalStore {
    pub fn new(root: impl Into<PathBuf>) -> LocalStore {
        LocalStore { root: root.into() }
    }

    fn path(&self, key: &str) -> Result<PathBuf, DataError> {
        let p = Path::new(key);
        if p.components().any(|c| !matches!(c, Component::Normal(_))) {
            return Err(DataError::Store(format!("invalid key: {key}")));
        }
        Ok(self.root.join(p))
    }
}

impl ObjectStore for LocalStore {
    fn get(&self, key: &str) -> Result<Vec<u8>, DataError> {
        std::fs::read(self.path(key)?).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => DataError::NotFound(key.into()),
            _ => DataError::Io {
                key: key.into(),
                source: e,
            },
        })
    }

    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), DataError> {
        let path = self.path(key)?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| DataError::Io {
                key: key.into(),
                source: e,
            })?;
        }
        std::fs::write(path, bytes).map_err(|e| DataError::Io {
            key: key.into(),
            source: e,
        })
    }

    fn list(&self, prefix: &str) -> Result<Vec<String>, DataError> {
        fn walk(dir: &Path, base: &Path, out: &mut Vec<String>) -> std::io::Result<()> {
            for entry in std::fs::read_dir(dir)? {
                let path = entry?.path();
                if path.is_dir() {
                    walk(&path, base, out)?;
                } else if let Ok(rel) = path.strip_prefix(base) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
            Ok(())
        }
        let mut out = Vec::new();
        if self.root.exists() {
            walk(&self.root, &self.root, &mut out).map_err(|e| DataError::Io {
                key: prefix.into(),
                source: e,
            })?;
        }
        out.retain(|k| k.starts_with(prefix));
        out.sort();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exercise(store: &dyn ObjectStore) {
        store.put("a/x.txt", b"hello").unwrap();
        store.put("a/y.txt", b"world").unwrap();
        store.put("b/z.txt", b"!").unwrap();
        assert_eq!(store.get("a/x.txt").unwrap(), b"hello");
        assert_eq!(store.list("a/").unwrap(), vec!["a/x.txt", "a/y.txt"]);
        assert!(matches!(store.get("missing"), Err(DataError::NotFound(_))));
    }

    #[test]
    fn memory_store_roundtrip() {
        exercise(&MemoryStore::new());
    }

    #[test]
    fn local_store_roundtrip_and_key_safety() {
        let dir = std::env::temp_dir().join(format!("mocap-store-test-{}", std::process::id()));
        let store = LocalStore::new(&dir);
        exercise(&store);
        assert!(matches!(store.get("../escape"), Err(DataError::Store(_))));
        assert!(matches!(store.get("/etc/passwd"), Err(DataError::Store(_))));
        std::fs::remove_dir_all(dir).ok();
    }
}
