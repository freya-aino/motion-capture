//! Stored train/val splits.
//!
//! [`split_indices`](crate::dataset::split_indices) derives a split from a seed, which is
//! reproducible only as long as the dataset, the shuffle and the rounding all stay the same. An
//! experiment that is to be comparable months later needs the split itself recorded, so this
//! module writes it to an [`ObjectStore`] as a small text artefact:
//!
//! ```text
//! mocap-split 1
//! dataset_len 8
//! seed 42
//! fractions 0.8 0.2
//! part train 5 1 7 0 3 6
//! part val 4 2
//! ```
//!
//! The header is the file's own description: `dataset_len` is what the split was computed
//! against, so [`Split::subset`] can refuse a dataset that has since grown or shrunk instead of
//! silently training on the wrong rows. Loading validates that the parts are a true partition
//! of `0..dataset_len` — every index present exactly once — so a hand-edited file cannot
//! quietly drop or duplicate samples.

use crate::dataset::{Dataset, Subset, split_indices};
use crate::{DataError, ObjectStore};

/// File format version, written as the first token.
pub const FORMAT_VERSION: u32 = 1;

/// The default part names for a two-way split.
pub const TRAIN_VAL: [&str; 2] = ["train", "val"];

#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    /// The dataset length the split was computed against.
    pub dataset_len: usize,
    /// The seed it was derived from, recorded so the derivation can be repeated.
    pub seed: u64,
    /// The requested fractions, as recorded (the realised part sizes may differ by rounding).
    pub fractions: Vec<f32>,
    /// `(name, indices)` in file order; together a partition of `0..dataset_len`.
    pub parts: Vec<(String, Vec<usize>)>,
}

fn parse_err(msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: "split file".into(),
        msg: msg.into(),
    }
}

impl Split {
    /// Derive a split with [`split_indices`] and label the parts. One name per fraction.
    pub fn derive(
        dataset_len: usize,
        fractions: &[f32],
        seed: u64,
        names: &[&str],
    ) -> Result<Split, DataError> {
        if names.len() != fractions.len() {
            return Err(parse_err(format!(
                "{} names for {} fractions",
                names.len(),
                fractions.len()
            )));
        }
        let parts = split_indices(dataset_len, fractions, seed)
            .into_iter()
            .zip(names)
            .map(|(indices, name)| ((*name).to_string(), indices))
            .collect();
        let split = Split {
            dataset_len,
            seed,
            fractions: fractions.to_vec(),
            parts,
        };
        split.validate()?;
        Ok(split)
    }

    /// The parts must name each index of `0..dataset_len` exactly once, and names must be
    /// unique.
    pub fn validate(&self) -> Result<(), DataError> {
        let mut seen = vec![false; self.dataset_len];
        let mut count = 0;
        for (name, indices) in &self.parts {
            if self.parts.iter().filter(|(n, _)| n == name).count() != 1 {
                return Err(parse_err(format!("duplicate part name `{name}`")));
            }
            for i in indices {
                let slot = seen.get_mut(*i).ok_or_else(|| {
                    parse_err(format!(
                        "part `{name}` names index {i}, but dataset_len is {}",
                        self.dataset_len
                    ))
                })?;
                if *slot {
                    return Err(parse_err(format!(
                        "index {i} appears in more than one part"
                    )));
                }
                *slot = true;
                count += 1;
            }
        }
        if count != self.dataset_len {
            return Err(parse_err(format!(
                "parts cover {count} of {} indices",
                self.dataset_len
            )));
        }
        Ok(())
    }

    pub fn part(&self, name: &str) -> Result<&[usize], DataError> {
        self.parts
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, i)| i.as_slice())
            .ok_or_else(|| DataError::NotFound(format!("split part `{name}`")))
    }

    /// A [`Subset`] of `dataset` for one part. The dataset's length must be the one the split
    /// was computed against; otherwise the stored indices mean something else.
    pub fn subset<'a, D: Dataset + ?Sized>(
        &self,
        name: &str,
        dataset: &'a D,
    ) -> Result<Subset<'a, D>, DataError> {
        if dataset.len() != self.dataset_len {
            return Err(DataError::Shape(format!(
                "split was computed for a dataset of {} samples, but this one has {}",
                self.dataset_len,
                dataset.len()
            )));
        }
        Ok(Subset::new(dataset, self.part(name)?.to_vec()))
    }

    pub fn to_text(&self) -> String {
        let mut out = format!("mocap-split {FORMAT_VERSION}\n");
        out.push_str(&format!("dataset_len {}\n", self.dataset_len));
        out.push_str(&format!("seed {}\n", self.seed));
        let fractions: Vec<String> = self.fractions.iter().map(|f| f.to_string()).collect();
        out.push_str(&format!("fractions {}\n", fractions.join(" ")));
        for (name, indices) in &self.parts {
            let indices: Vec<String> = indices.iter().map(usize::to_string).collect();
            out.push_str(&format!("part {name} {}\n", indices.join(" ")));
        }
        out
    }

    pub fn parse(text: &str) -> Result<Split, DataError> {
        let mut dataset_len = None;
        let mut seed = None;
        let mut fractions = Vec::new();
        let mut parts: Vec<(String, Vec<usize>)> = Vec::new();
        let mut version = None;

        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let at = |msg: String| parse_err(format!("line {}: {msg}", n + 1));
            let mut tokens = line.split_whitespace();
            let keyword = tokens.next().unwrap_or("");
            match keyword {
                "mocap-split" => {
                    let v: u32 = tokens
                        .next()
                        .unwrap_or("")
                        .parse()
                        .map_err(|_| at("version is not a number".into()))?;
                    if v != FORMAT_VERSION {
                        return Err(at(format!(
                            "format version {v}, this build writes {FORMAT_VERSION}"
                        )));
                    }
                    version = Some(v);
                }
                "dataset_len" => {
                    dataset_len = Some(
                        tokens
                            .next()
                            .unwrap_or("")
                            .parse::<usize>()
                            .map_err(|_| at("dataset_len is not a number".into()))?,
                    );
                }
                "seed" => {
                    seed = Some(
                        tokens
                            .next()
                            .unwrap_or("")
                            .parse::<u64>()
                            .map_err(|_| at("seed is not a number".into()))?,
                    );
                }
                "fractions" => {
                    fractions = tokens
                        .map(|t| {
                            t.parse::<f32>()
                                .map_err(|_| at(format!("`{t}` is not a fraction")))
                        })
                        .collect::<Result<_, _>>()?;
                }
                "part" => {
                    let name = tokens
                        .next()
                        .ok_or_else(|| at("part has no name".into()))?
                        .to_string();
                    let indices = tokens
                        .map(|t| {
                            t.parse::<usize>()
                                .map_err(|_| at(format!("`{t}` is not an index")))
                        })
                        .collect::<Result<_, _>>()?;
                    parts.push((name, indices));
                }
                other => return Err(at(format!("unknown keyword `{other}`"))),
            }
        }

        if version.is_none() {
            return Err(parse_err("missing the `mocap-split <version>` header"));
        }
        let split = Split {
            dataset_len: dataset_len.ok_or_else(|| parse_err("missing `dataset_len`"))?,
            seed: seed.ok_or_else(|| parse_err("missing `seed`"))?,
            fractions,
            parts,
        };
        if split.parts.is_empty() {
            return Err(parse_err("no `part` lines"));
        }
        split.validate()?;
        Ok(split)
    }

    pub fn save(&self, store: &dyn ObjectStore, key: &str) -> Result<(), DataError> {
        store.put(key, self.to_text().as_bytes())
    }

    pub fn load(store: &dyn ObjectStore, key: &str) -> Result<Split, DataError> {
        let bytes = store.get(key)?;
        let text = String::from_utf8(bytes).map_err(|e| DataError::Parse {
            what: key.into(),
            msg: e.to_string(),
        })?;
        Split::parse(&text)
    }

    /// Load the split at `key`, or derive and store it if it is not there yet. This is the
    /// call a training run wants: the first run fixes the split, later runs reuse it.
    pub fn load_or_derive(
        store: &dyn ObjectStore,
        key: &str,
        dataset_len: usize,
        fractions: &[f32],
        seed: u64,
        names: &[&str],
    ) -> Result<Split, DataError> {
        match Split::load(store, key) {
            Ok(split) => Ok(split),
            Err(DataError::NotFound(_)) => {
                let split = Split::derive(dataset_len, fractions, seed, names)?;
                split.save(store, key)?;
                Ok(split)
            }
            Err(e) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    struct Counting(usize);
    impl Dataset for Counting {
        type Item = usize;
        fn len(&self) -> usize {
            self.0
        }
        fn get(&self, i: usize) -> Result<usize, DataError> {
            Ok(i)
        }
    }

    #[test]
    fn a_reloaded_split_reproduces_exactly_the_same_partition() {
        let store = MemoryStore::new();
        let split = Split::derive(100, &[0.8, 0.2], 42, &TRAIN_VAL).unwrap();
        split.save(&store, "splits/exp1.txt").unwrap();
        let back = Split::load(&store, "splits/exp1.txt").unwrap();
        assert_eq!(back, split);
        assert_eq!(back.part("train").unwrap(), split.part("train").unwrap());
        assert_eq!(back.part("val").unwrap().len(), 20);
        assert_eq!(back.seed, 42);
        assert_eq!(back.fractions, vec![0.8, 0.2]);
        // And it is the same partition the seed derives, so a stored split and a recomputed
        // one agree as long as nothing changed.
        assert_eq!(
            back.part("train").unwrap(),
            crate::dataset::split_indices(100, &[0.8, 0.2], 42)[0]
        );
    }

    #[test]
    fn a_split_file_disagreeing_with_the_dataset_size_is_rejected() {
        let split = Split::derive(10, &[0.5, 0.5], 1, &TRAIN_VAL).unwrap();
        assert!(split.subset("train", &Counting(10)).is_ok());
        let Err(e) = split.subset("train", &Counting(11)) else {
            panic!("a longer dataset must be refused");
        };
        assert!(e.to_string().contains("10"), "{e}");
        assert!(matches!(
            split.subset("train", &Counting(9)),
            Err(DataError::Shape(_))
        ));
        // A file whose indices exceed its own dataset_len never loads at all.
        let bad = "mocap-split 1\ndataset_len 3\nseed 0\nfractions 1\npart all 0 1 2 3\n";
        assert!(Split::parse(bad).is_err());
    }

    #[test]
    fn subset_of_a_reloaded_split_selects_the_same_samples() {
        let store = MemoryStore::new();
        let split = Split::derive(20, &[0.7, 0.3], 7, &TRAIN_VAL).unwrap();
        split.save(&store, "s.txt").unwrap();
        let back = Split::load(&store, "s.txt").unwrap();
        let data = Counting(20);
        let a = split.subset("val", &data).unwrap();
        let b = back.subset("val", &data).unwrap();
        assert_eq!(a.indices(), b.indices());
        let items: Vec<_> = (0..b.len()).map(|i| b.get(i).unwrap()).collect();
        assert_eq!(items, a.indices().to_vec());
    }

    #[test]
    fn parts_must_be_a_partition_of_the_dataset() {
        let header = "mocap-split 1\ndataset_len 4\nseed 0\nfractions 0.5 0.5\n";
        // an index in two parts
        assert!(Split::parse(&format!("{header}part a 0 1\npart b 1 2 3\n")).is_err());
        // a missing index
        assert!(Split::parse(&format!("{header}part a 0 1\npart b 2\n")).is_err());
        // duplicate part names
        assert!(Split::parse(&format!("{header}part a 0 1\npart a 2 3\n")).is_err());
        // exactly right
        let ok = Split::parse(&format!("{header}part a 3 1\npart b 0 2\n")).unwrap();
        assert_eq!(ok.part("a").unwrap(), [3, 1]);
        assert!(matches!(ok.part("c"), Err(DataError::NotFound(_))));
    }

    #[test]
    fn malformed_split_files_error_rather_than_panic() {
        for bad in [
            "",
            "dataset_len 2\nseed 0\npart a 0 1\n", // no header
            "mocap-split 2\ndataset_len 1\nseed 0\npart a 0\n", // future version
            "mocap-split x\n",                     // non-numeric version
            "mocap-split 1\nseed 0\npart a 0\n",   // no dataset_len
            "mocap-split 1\ndataset_len 1\npart a 0\n", // no seed
            "mocap-split 1\ndataset_len 1\nseed 0\n", // no parts
            "mocap-split 1\ndataset_len x\nseed 0\npart a 0\n",
            "mocap-split 1\ndataset_len 1\nseed -1\npart a 0\n",
            "mocap-split 1\ndataset_len 1\nseed 0\nfractions half\npart a 0\n",
            "mocap-split 1\ndataset_len 1\nseed 0\npart a zero\n",
            "mocap-split 1\ndataset_len 1\nseed 0\npart\n",
            "mocap-split 1\ndataset_len 1\nseed 0\nnonsense 1\npart a 0\n",
        ] {
            assert!(Split::parse(bad).is_err(), "{bad:?} should not parse");
        }
        // Comments and blank lines are fine.
        let ok =
            "# experiment 1\n\nmocap-split 1\ndataset_len 2\nseed 3\nfractions 1\npart all 1 0\n";
        assert_eq!(Split::parse(ok).unwrap().part("all").unwrap(), [1, 0]);
    }

    #[test]
    fn derive_requires_one_name_per_fraction() {
        assert!(Split::derive(10, &[0.5, 0.5], 0, &["train"]).is_err());
        assert!(Split::derive(10, &[0.6, 0.2, 0.2], 0, &["a", "b", "c"]).is_ok());
    }

    #[test]
    fn load_or_derive_fixes_the_split_on_the_first_call() {
        let store = MemoryStore::new();
        let first =
            Split::load_or_derive(&store, "s.txt", 50, &[0.9, 0.1], 11, &TRAIN_VAL).unwrap();
        // A later run asking for a different seed and fractions gets the stored split back.
        let second =
            Split::load_or_derive(&store, "s.txt", 50, &[0.5, 0.5], 99, &TRAIN_VAL).unwrap();
        assert_eq!(first, second);
        assert_eq!(second.seed, 11);
    }

    #[test]
    fn a_split_of_an_empty_dataset_round_trips() {
        let split = Split::derive(0, &[0.8, 0.2], 1, &TRAIN_VAL).unwrap();
        assert_eq!(Split::parse(&split.to_text()).unwrap(), split);
        assert!(split.part("train").unwrap().is_empty());
    }
}
