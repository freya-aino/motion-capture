//! The [`ObjectStore`] conformance suite: the contract, written as runnable assertions.
//!
//! The dataset source is going to be an S3-compatible bucket. The endpoint, addressing style
//! and credentials are still unknown, so they are configuration, and the suite is what every
//! backend has to satisfy before it is believed:
//!
//! ```ignore
//! # use mocap_data::conformance::assert_object_store;
//! let store = S3Store::new(config, transport, signer)?;
//! assert_object_store(&store, "scratch/conformance");
//! ```
//!
//! [`check_object_store`] does two things at once. It *asserts* the required behaviour, and it
//! *records* every observed outcome into a [`Report::transcript`]. Two stores that both pass
//! produce byte-identical transcripts, so the suite can also be used to assert that two
//! backends agree — which is how [`LocalStore`](crate::LocalStore),
//! [`MemoryStore`](crate::MemoryStore) and [`S3Store`](crate::S3Store) over its mock transport
//! are tied together in the tests below.
//!
//! Every key the suite touches lives under the caller-supplied `scratch` prefix, so it is safe
//! to point at a real bucket. The suite writes objects and never deletes them (the trait has
//! no delete); against a real backend, point it at a throwaway prefix.
//!
//! # Deliberately unspecified
//!
//! Three things differ legitimately between backends and are therefore neither asserted nor
//! recorded:
//!
//! * **Key case sensitivity.** S3 keys are case-sensitive; a local store inherits the
//!   filesystem's behaviour, which on macOS and Windows is case-insensitive.
//! * **A key that is a path prefix of another** (`a/b` and `a` both as keys). S3 allows both;
//!   a directory-backed store cannot have a file and a directory of the same name.
//! * **Whether `put` of an already-identical value is a no-op or a rewrite.**

use crate::DataError;
use crate::store::{MAX_KEY_LEN, ObjectStore};

/// One observed outcome. `step` names what was done; `outcome` is the normalised result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observation {
    pub step: String,
    pub outcome: String,
}

/// The result of running [`check_object_store`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub observations: Vec<Observation>,
    /// One entry per violated expectation, naming the step, the wanted and the got outcome.
    pub failures: Vec<String>,
}

impl Report {
    pub fn is_ok(&self) -> bool {
        self.failures.is_empty()
    }

    /// `"step => outcome"` lines. Two conforming backends produce the same transcript.
    pub fn transcript(&self) -> Vec<String> {
        self.observations
            .iter()
            .map(|o| format!("{} => {}", o.step, o.outcome))
            .collect()
    }
}

/// Run the suite and panic with every failure if the store does not conform.
pub fn assert_object_store(store: &dyn ObjectStore, scratch: &str) {
    let report = check_object_store(store, scratch);
    assert!(
        report.is_ok(),
        "ObjectStore conformance failures:\n{}",
        report.failures.join("\n")
    );
}

/// How an outcome is written down: a short, backend-independent tag.
fn err_tag(e: &DataError) -> String {
    match e {
        DataError::NotFound(_) => "not-found".into(),
        DataError::Store(_) => "rejected".into(),
        DataError::Io { .. } => "io-error".into(),
        other => format!("other-error({other})"),
    }
}

/// A value fingerprint (FNV-1a): short, and sensitive to both length and content.
fn digest(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    format!("len={} fnv={h:016x}", bytes.len())
}

struct Check<'a> {
    store: &'a dyn ObjectStore,
    scratch: String,
    report: Report,
}

impl Check<'_> {
    fn key(&self, rel: &str) -> String {
        format!("{}/{rel}", self.scratch)
    }

    /// Record an outcome and compare it with what the contract requires.
    fn expect(&mut self, step: impl Into<String>, outcome: String, want: &str) {
        let step = step.into();
        if outcome != want {
            self.report
                .failures
                .push(format!("{step}: want `{want}`, got `{outcome}`"));
        }
        self.report.observations.push(Observation { step, outcome });
    }

    fn put(&mut self, step: &str, key: &str, value: &[u8]) {
        let outcome = match self.store.put(key, value) {
            Ok(()) => "ok".into(),
            Err(e) => err_tag(&e),
        };
        self.expect(format!("put {step}"), outcome, "ok");
    }

    /// `get` must return exactly what was written.
    fn expect_value(&mut self, step: &str, key: &str, want: &[u8]) {
        let outcome = match self.store.get(key) {
            Ok(got) => digest(&got),
            Err(e) => err_tag(&e),
        };
        self.expect(format!("get {step}"), outcome, &digest(want));
    }

    fn expect_err(&mut self, step: String, result: Result<Vec<u8>, DataError>, want: &str) {
        let outcome = match result {
            Ok(v) => format!("ok({})", digest(&v)),
            Err(e) => err_tag(&e),
        };
        self.expect(step, outcome, want);
    }

    /// `list` must return exactly `want`, in that order.
    fn expect_list(&mut self, step: &str, prefix: &str, want: &[String]) {
        let outcome = match self.store.list(prefix) {
            Ok(keys) => keys.join(","),
            Err(e) => err_tag(&e),
        };
        self.expect(format!("list {step}"), outcome, &want.join(","));
    }
}

/// Keys with characters that are legal but awkward: spaces, punctuation that means something
/// to a URL or a shell, non-ASCII, a leading dot, and `..` *inside* a segment (legal) as
/// opposed to as a whole segment (rejected).
const AWKWARD: [&str; 9] = [
    "a b.txt",
    "dash-and_under.name.v2.txt",
    "ünïcødé-ß.txt",
    "plus+eq=amp&pct%20.txt",
    "hash#and?query.txt",
    ".hidden",
    "a..b.txt",
    "paren(1)[2]{3}.txt",
    "colon:semi;comma,.txt",
];

/// Keys no backend may accept; see [`validate_key`](crate::store::validate_key).
fn invalid_keys() -> Vec<(&'static str, String)> {
    vec![
        ("empty", String::new()),
        ("leading slash", "/lead".into()),
        ("trailing slash", "trail/".into()),
        ("double slash", "a//b".into()),
        ("dotdot segment", "a/../b".into()),
        ("dot segment", "a/./b".into()),
        ("backslash", "back\\slash".into()),
        ("nul", "nul\0byte".into()),
        ("too long", "x".repeat(MAX_KEY_LEN + 1)),
    ]
}

/// Run the full suite against `store`, using keys under `scratch`.
///
/// Covers: `get`/`put` round trip, overwrite, empty and binary values, missing-key errors,
/// awkward characters in keys, rejected key syntax, and `list` prefix filtering and ordering.
pub fn check_object_store(store: &dyn ObjectStore, scratch: &str) -> Report {
    let mut c = Check {
        store,
        scratch: scratch.trim_matches('/').to_string(),
        report: Report::default(),
    };

    // --- round trip, overwrite, empty and binary values ---------------------------------
    let plain = c.key("basic/hello.txt");
    c.put("plain value", &plain, b"hello");
    c.expect_value("plain value", &plain, b"hello");

    c.put("overwrite", &plain, b"hello again, longer");
    c.expect_value("after overwrite", &plain, b"hello again, longer");

    let empty = c.key("basic/empty.bin");
    c.put("empty value", &empty, b"");
    c.expect_value("empty value", &empty, b"");

    let binary: Vec<u8> = (0..=255u8).chain(0..=255u8).collect();
    let bin_key = c.key("basic/all-bytes.bin");
    c.put("binary value", &bin_key, &binary);
    c.expect_value("binary value", &bin_key, &binary);

    // --- missing keys ------------------------------------------------------------------
    let absent = c.key("basic/never-written");
    let r = store.get(&absent);
    c.expect_err("get missing key".into(), r, "not-found");
    // A key that merely *looks* like a prefix of existing keys is still missing.
    let absent_dir = c.key("basic");
    let r = store.get(&absent_dir);
    c.expect_err("get a bare prefix".into(), r, "not-found");

    // --- awkward but legal keys --------------------------------------------------------
    for (i, name) in AWKWARD.iter().enumerate() {
        let key = c.key(&format!("awkward/{name}"));
        let value = format!("awkward #{i}").into_bytes();
        c.put(&format!("awkward key {name:?}"), &key, &value);
        c.expect_value(&format!("awkward key {name:?}"), &key, &value);
    }

    // --- rejected key syntax ----------------------------------------------------------
    for (why, key) in invalid_keys() {
        let outcome = match store.put(&key, b"nope") {
            Ok(()) => "ok".into(),
            Err(e) => err_tag(&e),
        };
        c.expect(format!("put invalid key ({why})"), outcome, "rejected");
        let r = store.get(&key);
        c.expect_err(format!("get invalid key ({why})"), r, "rejected");
    }
    // A prefix may be empty or end in `/`, but is otherwise a key.
    let outcome = match store.list("") {
        Ok(_) => "ok".into(),
        Err(e) => err_tag(&e),
    };
    c.expect("list empty prefix is allowed", outcome, "ok");
    let dir_prefix = format!("{}/", c.key("basic"));
    let outcome = match store.list(&dir_prefix) {
        Ok(_) => "ok".into(),
        Err(e) => err_tag(&e),
    };
    c.expect("list prefix ending in `/` is allowed", outcome, "ok");
    let outcome = match store.list("/lead") {
        Ok(_) => "ok".into(),
        Err(e) => err_tag(&e),
    };
    c.expect("list invalid prefix", outcome, "rejected");

    // --- list: prefix filtering and ordering ------------------------------------------
    // Names chosen so that byte order differs from numeric order, and so that one key is a
    // string prefix of another ("a" < "aa"). `a` and `a/b` together are *not* exercised: see
    // "deliberately unspecified" above.
    const ORDER: [&str; 5] = ["order/a", "order/aa", "order/1", "order/10", "order/2"];
    for name in ORDER {
        let key = c.key(name);
        c.put(&format!("ordering key {name}"), &key, name.as_bytes());
    }
    let want: Vec<String> = ["order/1", "order/10", "order/2", "order/a", "order/aa"]
        .iter()
        .map(|n| c.key(n))
        .collect();
    let order_prefix = format!("{}/", c.key("order"));
    c.expect_list("is sorted by byte order", &order_prefix, &want);

    // A prefix need not end at a segment boundary.
    let want: Vec<String> = ["order/a", "order/aa"].iter().map(|n| c.key(n)).collect();
    c.expect_list("matches mid-segment", &c.key("order/a"), &want);

    // An overwritten key is listed once, and an empty value is still an object.
    let want = vec![
        c.key("basic/all-bytes.bin"),
        c.key("basic/empty.bin"),
        c.key("basic/hello.txt"),
    ];
    let basic_prefix = format!("{}/", c.key("basic"));
    c.expect_list(
        "lists each key once, empty values included",
        &basic_prefix,
        &want,
    );

    // No match is an empty list, not an error.
    c.expect_list("no match is empty", &c.key("nothing-here"), &[]);

    // Nothing a rejected `put` touched became visible.
    let listed = store
        .list(&c.scratch)
        .map(|k| k.len())
        .unwrap_or(usize::MAX);
    let want_count = 3 + AWKWARD.len() + ORDER.len();
    c.expect(
        "rejected puts wrote nothing",
        listed.to_string(),
        &want_count.to_string(),
    );

    c.report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::s3::{Addressing, mock};
    use crate::{LocalStore, MemoryStore};

    /// A throwaway directory that cleans itself up.
    struct TempDir(std::path::PathBuf);

    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let dir = std::env::temp_dir().join(format!(
                "mocap-conformance-{tag}-{}-{:?}",
                std::process::id(),
                std::thread::current().id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            TempDir(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).ok();
        }
    }

    #[test]
    fn memory_store_conforms() {
        assert_object_store(&MemoryStore::new(), "scratch/conformance");
    }

    #[test]
    fn local_store_conforms() {
        let dir = TempDir::new("local");
        assert_object_store(&LocalStore::new(&dir.0), "scratch/conformance");
    }

    /// The point of the suite: the two implementations are indistinguishable through the
    /// trait. A future `S3Store` has to produce this same transcript.
    #[test]
    fn local_and_memory_stores_produce_identical_transcripts() {
        let dir = TempDir::new("agree");
        let local = check_object_store(&LocalStore::new(&dir.0), "scratch/conformance");
        let memory = check_object_store(&MemoryStore::new(), "scratch/conformance");
        assert!(local.is_ok() && memory.is_ok());
        for (a, b) in local.transcript().iter().zip(memory.transcript().iter()) {
            assert_eq!(a, b, "LocalStore and MemoryStore disagree");
        }
        assert_eq!(local.transcript().len(), memory.transcript().len());
    }

    #[test]
    fn s3_store_over_the_mock_conforms() {
        // A small page size, so every `list` in the suite goes round the continuation loop.
        let (_bucket, s3) = mock::store(Addressing::Path, 2);
        assert_object_store(&s3, "scratch/conformance");
    }

    /// The same statement as the test above, extended to the backend that will carry the real
    /// corpus: `S3Store` is indistinguishable from the other two through the trait.
    ///
    /// What this proves is about *semantics*: key mapping, URI encoding, error mapping and
    /// `list` pagination. It is not about a server — the transport here is an in-process mock
    /// and no S3 service has ever been contacted from this repository.
    #[test]
    fn s3_store_produces_the_same_transcript_as_local_and_memory() {
        let dir = TempDir::new("s3-agree");
        let (_path_bucket, path_store) = mock::store(Addressing::Path, 2);
        let (_vhost_bucket, vhost_store) = mock::store(Addressing::VirtualHost, 1000);
        let reports = [
            (
                "LocalStore",
                check_object_store(&LocalStore::new(&dir.0), "scratch/conformance"),
            ),
            (
                "MemoryStore",
                check_object_store(&MemoryStore::new(), "scratch/conformance"),
            ),
            (
                "S3Store (path style, 2 keys per page)",
                check_object_store(&path_store, "scratch/conformance"),
            ),
            (
                "S3Store (virtual-host style)",
                check_object_store(&vhost_store, "scratch/conformance"),
            ),
        ];
        for (name, report) in &reports {
            assert!(report.is_ok(), "{name}: {:?}", report.failures);
        }
        let (first_name, first) = &reports[0];
        for (name, report) in &reports[1..] {
            for (a, b) in first.transcript().iter().zip(report.transcript().iter()) {
                assert_eq!(a, b, "{first_name} and {name} disagree");
            }
            assert_eq!(
                first.transcript().len(),
                report.transcript().len(),
                "{name}"
            );
        }
    }

    /// The suite must be able to fail: a store that quietly drops empty values is caught.
    #[test]
    fn suite_reports_failures_for_a_nonconforming_store() {
        struct DropsEmptyValues(MemoryStore);
        impl ObjectStore for DropsEmptyValues {
            fn get(&self, key: &str) -> Result<Vec<u8>, DataError> {
                self.0.get(key)
            }
            fn put(&self, key: &str, bytes: &[u8]) -> Result<(), DataError> {
                if bytes.is_empty() {
                    return Ok(());
                }
                self.0.put(key, bytes)
            }
            fn list(&self, prefix: &str) -> Result<Vec<String>, DataError> {
                self.0.list(prefix)
            }
        }
        let report = check_object_store(&DropsEmptyValues(MemoryStore::new()), "s");
        assert!(!report.is_ok());
        assert!(
            report.failures.iter().any(|f| f.contains("empty value")),
            "{:?}",
            report.failures
        );
    }
}
