//! Object storage abstraction. Datasets and checkpoints are addressed by string keys
//! (`datasets/WIDER-Face/train/images/…`) so the same code runs against a local directory,
//! memory (tests) or an S3-compatible bucket.
//!
//! [`crate::s3::S3Store`] is the S3-compatible backend. Its endpoint, addressing style and
//! credential source are configuration; its HTTP transport and its request signing are seams
//! with no implementation in this crate, so it is held to the conformance transcript against an
//! in-process mock and has never spoken to a server.

use crate::DataError;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::RwLock;

/// Largest key an implementation must accept; the S3 object-key limit.
pub const MAX_KEY_LEN: usize = 1024;

/// The key syntax every [`ObjectStore`] accepts, chosen as the intersection of what S3 and a
/// POSIX directory tree can both represent, so the same keys work against every backend:
///
/// * non-empty and at most [`MAX_KEY_LEN`] bytes;
/// * `/`-separated segments, none of them empty (no leading or trailing `/`, no `//`);
/// * no `.` or `..` segment, no NUL, and no `\` (a path separator on Windows).
///
/// Anything else is rejected with [`DataError::Store`] *before* the backend is touched, so an
/// invalid key fails the same way everywhere instead of backend-specifically.
pub fn validate_key(key: &str) -> Result<(), DataError> {
    let bad = |why: &str| Err(DataError::Store(format!("invalid key `{key}`: {why}")));
    if key.is_empty() {
        return bad("empty");
    }
    if key.len() > MAX_KEY_LEN {
        return bad("longer than 1024 bytes");
    }
    if key.contains('\0') {
        return bad("contains NUL");
    }
    if key.contains('\\') {
        return bad("contains a backslash");
    }
    for seg in key.split('/') {
        match seg {
            "" => return bad("empty path segment"),
            "." | ".." => return bad("`.` or `..` path segment"),
            _ => {}
        }
    }
    Ok(())
}

/// Like [`validate_key`] but for a `list` prefix, which need not be a whole key: it may be
/// empty (list everything) and may end in `/`.
pub fn validate_prefix(prefix: &str) -> Result<(), DataError> {
    if prefix.is_empty() {
        return Ok(());
    }
    validate_key(prefix.strip_suffix('/').unwrap_or(prefix))
}

/// Keyed blob storage. The exact contract is pinned down by
/// [`check_object_store`](crate::conformance::check_object_store), which every implementation
/// must satisfy — read that before writing a new backend.
pub trait ObjectStore: Send + Sync {
    /// The object's bytes, or [`DataError::NotFound`] if the key was never written.
    fn get(&self, key: &str) -> Result<Vec<u8>, DataError>;
    /// Write (or overwrite) the object. An empty value is a legal object.
    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), DataError>;
    /// Keys starting with `prefix`, in ascending byte order. The prefix is matched as a plain
    /// string, not as a path, so it need not end at a segment boundary.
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
        validate_key(key)?;
        self.objects
            .read()
            .unwrap()
            .get(key)
            .cloned()
            .ok_or_else(|| DataError::NotFound(key.into()))
    }

    fn put(&self, key: &str, bytes: &[u8]) -> Result<(), DataError> {
        validate_key(key)?;
        self.objects
            .write()
            .unwrap()
            .insert(key.into(), bytes.to_vec());
        Ok(())
    }

    fn list(&self, prefix: &str) -> Result<Vec<String>, DataError> {
        validate_prefix(prefix)?;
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
        validate_key(key)?;
        let p = Path::new(key);
        if p.components().any(|c| !matches!(c, Component::Normal(_))) {
            return Err(DataError::Store(format!("invalid key: {key}")));
        }
        Ok(self.root.join(p))
    }
}

impl ObjectStore for LocalStore {
    fn get(&self, key: &str) -> Result<Vec<u8>, DataError> {
        let path = self.path(key)?;
        // A key that happens to name a directory (because other keys live under it) is not an
        // object: the contract calls for `NotFound`, not a platform-specific i/o error.
        if path.is_dir() {
            return Err(DataError::NotFound(key.into()));
        }
        std::fs::read(path).map_err(|e| match e.kind() {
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
        validate_prefix(prefix)?;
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
    fn key_syntax_is_rejected_before_the_backend_is_touched() {
        for bad in [
            "",
            "/lead",
            "trail/",
            "a//b",
            "a/../b",
            "a/./b",
            "back\\slash",
            "nul\0byte",
            &"x".repeat(MAX_KEY_LEN + 1),
        ] {
            assert!(
                matches!(validate_key(bad), Err(DataError::Store(_))),
                "{bad:?} should be rejected"
            );
        }
        for good in [
            "a",
            "a/b/c",
            "a b.txt",
            "a..b",
            ".hidden",
            "ü/ß",
            &"x".repeat(MAX_KEY_LEN),
        ] {
            assert!(validate_key(good).is_ok(), "{good:?} should be accepted");
        }
    }

    #[test]
    fn list_prefix_may_be_empty_or_end_in_a_slash() {
        assert!(validate_prefix("").is_ok());
        assert!(validate_prefix("a/b/").is_ok());
        assert!(validate_prefix("a/b").is_ok());
        assert!(validate_prefix("/a").is_err());
        assert!(validate_prefix("a//").is_err());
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
