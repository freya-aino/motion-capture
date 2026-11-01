use crate::DataError;
use crate::rng::Rng;

/// Random-access dataset. `Item` is deliberately generic so raw datasets (yielding `Sample`)
/// and preprocessed views (yielding `Example`) share one abstraction.
pub trait Dataset: Send + Sync {
    type Item: Send;
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> Result<Self::Item, DataError>;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Called by the loader at the start of each epoch so epoch-dependent behaviour (seeded
    /// augmentation) stays reproducible. Default: no-op.
    fn set_epoch(&self, _epoch: u64) {}
}

/// A view of a dataset restricted to `indices`.
pub struct Subset<'a, D: ?Sized> {
    dataset: &'a D,
    indices: Vec<usize>,
}

impl<'a, D: Dataset + ?Sized> Subset<'a, D> {
    pub fn new(dataset: &'a D, indices: Vec<usize>) -> Subset<'a, D> {
        Subset { dataset, indices }
    }

    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
}

impl<D: Dataset + ?Sized> Dataset for Subset<'_, D> {
    type Item = D::Item;

    fn len(&self) -> usize {
        self.indices.len()
    }

    fn get(&self, index: usize) -> Result<D::Item, DataError> {
        let i = *self.indices.get(index).ok_or(DataError::OutOfRange {
            index,
            len: self.indices.len(),
        })?;
        self.dataset.get(i)
    }

    fn set_epoch(&self, epoch: u64) {
        self.dataset.set_epoch(epoch);
    }
}

/// Deterministic random split of `0..len` into parts with the given fractions
/// (normalised; the last part absorbs rounding). Same seed, same split.
pub fn split_indices(len: usize, fractions: &[f32], seed: u64) -> Vec<Vec<usize>> {
    let mut idx: Vec<usize> = (0..len).collect();
    Rng::new(seed).shuffle(&mut idx);
    let total: f32 = fractions.iter().sum();
    let mut parts = Vec::with_capacity(fractions.len());
    let mut start = 0;
    for (i, f) in fractions.iter().enumerate() {
        let end = if i + 1 == fractions.len() {
            len
        } else {
            (start + (f / total * len as f32).round() as usize).min(len)
        };
        parts.push(idx[start..end].to_vec());
        start = end;
    }
    parts
}

/// Concatenation of datasets with the same item type.
pub struct Combined<T> {
    parts: Vec<Box<dyn Dataset<Item = T>>>,
}

impl<T: Send> Combined<T> {
    pub fn new(parts: Vec<Box<dyn Dataset<Item = T>>>) -> Combined<T> {
        Combined { parts }
    }
}

impl<T: Send> Dataset for Combined<T> {
    type Item = T;

    fn len(&self) -> usize {
        self.parts.iter().map(|p| p.len()).sum()
    }

    fn get(&self, mut index: usize) -> Result<T, DataError> {
        let total = self.len();
        for p in &self.parts {
            if index < p.len() {
                return p.get(index);
            }
            index -= p.len();
        }
        Err(DataError::OutOfRange { index, len: total })
    }

    fn set_epoch(&self, epoch: u64) {
        self.parts.iter().for_each(|p| p.set_epoch(epoch));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub struct Counting(pub usize);
    impl Dataset for Counting {
        type Item = usize;
        fn len(&self) -> usize {
            self.0
        }
        fn get(&self, i: usize) -> Result<usize, DataError> {
            if i < self.0 {
                Ok(i)
            } else {
                Err(DataError::OutOfRange {
                    index: i,
                    len: self.0,
                })
            }
        }
    }

    #[test]
    fn split_is_deterministic_disjoint_and_complete() {
        let a = split_indices(100, &[0.8, 0.2], 42);
        assert_eq!(a, split_indices(100, &[0.8, 0.2], 42));
        assert_eq!((a[0].len(), a[1].len()), (80, 20));
        let mut all: Vec<_> = a.concat();
        all.sort();
        assert_eq!(all, (0..100).collect::<Vec<_>>());
        assert_ne!(a, split_indices(100, &[0.8, 0.2], 43));
    }

    #[test]
    fn subset_maps_indices() {
        let d = Counting(10);
        let s = Subset::new(&d, vec![7, 3]);
        assert_eq!((s.len(), s.get(0).unwrap(), s.get(1).unwrap()), (2, 7, 3));
        assert!(s.get(2).is_err());
    }

    #[test]
    fn combined_concatenates() {
        let c = Combined::new(vec![Box::new(Counting(2)), Box::new(Counting(3))]);
        let got: Vec<_> = (0..5).map(|i| c.get(i).unwrap()).collect();
        assert_eq!(got, vec![0, 1, 0, 1, 2]);
        assert!(c.get(5).is_err());
    }
}
