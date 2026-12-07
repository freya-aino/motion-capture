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

    /// The keypoint topologies this dataset can yield, in any order, duplicates allowed.
    ///
    /// A *declaration*, available before a single item is read, so that a loader can refuse a
    /// dataset whose examples could never be collated into one keypoint tensor at the point it
    /// is built rather than on the first batch (see [`one_keypoint_topology`]).
    ///
    /// The default is empty, which means **"says nothing"** and not "yields none": a dataset
    /// that stays silent is not refused, and [`Batch::collate`](crate::Batch::collate) remains
    /// the backstop that catches the mixture one batch later. A reader declares the topology it
    /// really can emit — a detection-only COCO file declares nothing, because the layout it
    /// carries describes keypoints no annotation in it has.
    fn keypoint_topologies(&self) -> Vec<&'static str> {
        Vec::new()
    }
}

/// The single keypoint topology a dataset declares, or an error naming the ones it mixes.
///
/// `Ok(None)` is "nothing declared", which is both "no landmarks anywhere" and "did not say";
/// the two are indistinguishable here on purpose, because neither is a reason to refuse.
///
/// This is the *earliest* reachable refusal of a `Combined` over two landmark topologies: one
/// batch is one keypoint tensor, so one topology and one point count, and a dataset that
/// declares two can never satisfy that however it is batched or shuffled.
pub fn one_keypoint_topology<D: Dataset + ?Sized>(
    dataset: &D,
) -> Result<Option<&'static str>, DataError> {
    let mut ids = dataset.keypoint_topologies();
    ids.sort_unstable();
    ids.dedup();
    match ids.len() {
        0 => Ok(None),
        1 => Ok(Some(ids[0])),
        _ => Err(DataError::Shape(format!(
            "one batch is one keypoint tensor, so one topology: this dataset declares {}",
            ids.join(", ")
        ))),
    }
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

    fn keypoint_topologies(&self) -> Vec<&'static str> {
        // A subset of a dataset's indices can only narrow what it yields, never add to it, so
        // the declaration is forwarded unchanged rather than recomputed over `indices`.
        self.dataset.keypoint_topologies()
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

/// Concatenation of datasets with the same item type: indices `0..len()` walk the members in
/// order, so index `i` lands in the first member whose cumulative length exceeds `i`.
///
/// Members may disagree about the *shape* of what they yield — a 224×224 dataset combined with
/// a 256×256 one. That is deliberately not checked here, because a [`Combined`] is usually
/// wrapped in a [`Preprocessed`](crate::transform::Preprocessed) view that resizes everything
/// to one size. It is caught at the point where it actually matters: collating a batch of
/// differently shaped examples fails with [`DataError::Shape`] (see the tests), rather than
/// producing a silently malformed tensor.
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

    fn keypoint_topologies(&self) -> Vec<&'static str> {
        // The union: this is the declaration that makes a two-topology `Combined` refusable
        // when a loader is built over it, instead of on whichever batch first straddles the
        // two members.
        self.parts
            .iter()
            .flat_map(|p| p.keypoint_topologies())
            .collect()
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

    /// A member that reports which dataset it is, so index mapping can be checked.
    struct Tagged {
        tag: usize,
        len: usize,
    }

    impl Dataset for Tagged {
        type Item = (usize, usize);
        fn len(&self) -> usize {
            self.len
        }
        fn get(&self, i: usize) -> Result<(usize, usize), DataError> {
            if i < self.len {
                Ok((self.tag, i))
            } else {
                Err(DataError::OutOfRange {
                    index: i,
                    len: self.len,
                })
            }
        }
    }

    fn tagged_combined() -> Combined<(usize, usize)> {
        Combined::new(vec![
            Box::new(Tagged { tag: 0, len: 3 }),
            Box::new(Tagged { tag: 1, len: 1 }),
            Box::new(Tagged { tag: 2, len: 2 }),
        ])
    }

    #[test]
    fn combined_length_is_the_sum_of_its_members() {
        assert_eq!(tagged_combined().len(), 6);
        assert_eq!(Combined::<usize>::new(vec![]).len(), 0);
        assert!(Combined::<usize>::new(vec![]).is_empty());
        // An empty member contributes nothing and is skipped over.
        let c = Combined::new(vec![
            Box::new(Tagged { tag: 0, len: 0 }) as Box<dyn Dataset<Item = (usize, usize)>>,
            Box::new(Tagged { tag: 1, len: 2 }),
        ]);
        assert_eq!(c.len(), 2);
        assert_eq!(c.get(0).unwrap(), (1, 0));
    }

    #[test]
    fn combined_indices_map_to_the_right_member_and_offset() {
        let c = tagged_combined();
        let got: Vec<_> = (0..6).map(|i| c.get(i).unwrap()).collect();
        assert_eq!(
            got,
            vec![(0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (2, 1)],
            "index must map to (member, offset within member)"
        );
        assert!(matches!(
            c.get(6),
            Err(DataError::OutOfRange { len: 6, .. })
        ));
    }

    #[test]
    fn sampling_a_combined_dataset_covers_every_member() {
        let c = tagged_combined();
        let mut order: Vec<usize> = (0..c.len()).collect();
        Rng::new(99).shuffle(&mut order);
        let mut seen: Vec<usize> = order.iter().map(|i| c.get(*i).unwrap().0).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen, vec![0, 1, 2], "every member must be reachable");
    }

    #[test]
    fn combined_set_epoch_reaches_every_member() {
        struct Recording(std::sync::atomic::AtomicU64);
        impl Dataset for Recording {
            type Item = usize;
            fn len(&self) -> usize {
                1
            }
            fn get(&self, _: usize) -> Result<usize, DataError> {
                Ok(self.0.load(std::sync::atomic::Ordering::Relaxed) as usize)
            }
            fn set_epoch(&self, epoch: u64) {
                self.0.store(epoch, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let c = Combined::new(vec![
            Box::new(Recording(Default::default())) as Box<dyn Dataset<Item = usize>>,
            Box::new(Recording(Default::default())),
        ]);
        c.set_epoch(7);
        assert_eq!((c.get(0).unwrap(), c.get(1).unwrap()), (7, 7));
    }

    /// A dataset of landmarked examples that *declares* its topology, which is what the two
    /// refusals below are about.
    struct Landmarked {
        topology: Option<&'static str>,
        points: usize,
        len: usize,
    }

    impl Dataset for Landmarked {
        type Item = crate::Example;
        fn len(&self) -> usize {
            self.len
        }
        fn get(&self, i: usize) -> Result<crate::Example, DataError> {
            use crate::{Example, ExampleKeypoints, TensorF32};
            Ok(Example {
                id: format!("{}-{i}", self.topology.unwrap_or("none")),
                image: TensorF32::zeros(vec![3, 2, 2]),
                boxes: TensorF32::zeros(vec![1, 4]),
                keypoints: self.topology.map(|topology| ExampleKeypoints {
                    topology,
                    points: TensorF32::zeros(vec![1, self.points, 3]),
                }),
            })
        }
        fn keypoint_topologies(&self) -> Vec<&'static str> {
            self.topology.into_iter().collect()
        }
    }

    fn two_topologies() -> Combined<crate::Example> {
        Combined::new(vec![
            Box::new(Landmarked {
                topology: Some(mocap_core::flip::WFLW_98),
                points: 98,
                len: 2,
            }) as Box<dyn Dataset<Item = crate::Example>>,
            Box::new(Landmarked {
                topology: Some(mocap_core::flip::MPII_16),
                points: 16,
                len: 2,
            }),
        ])
    }

    #[test]
    fn a_combined_over_two_topologies_is_refused_when_the_loader_is_built() {
        // The earliest reachable refusal: no item has been read, and the batch size, seed and
        // epoch that decide *which* batch would straddle the two members do not matter.
        let both = two_topologies();
        let err = match crate::DataLoader::checked(&both, 2) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("two topologies cannot be one keypoint tensor"),
        };
        assert!(
            err.contains(mocap_core::flip::MPII_16) && err.contains(mocap_core::flip::WFLW_98),
            "{err}"
        );
        // Through a `Subset` of it as well, which is what a stored split hands a loader.
        let sub = Subset::new(&both, vec![0, 2]);
        assert!(crate::one_keypoint_topology(&sub).is_err());
    }

    #[test]
    fn one_declared_topology_passes_and_a_silent_dataset_is_not_refused() {
        let one = Combined::new(vec![
            Box::new(Landmarked {
                topology: Some(mocap_core::flip::WFLW_98),
                points: 98,
                len: 1,
            }) as Box<dyn Dataset<Item = crate::Example>>,
            // A detection corpus: no landmarks, nothing declared.
            Box::new(Landmarked {
                topology: None,
                points: 0,
                len: 1,
            }),
        ]);
        assert_eq!(
            crate::one_keypoint_topology(&one).unwrap(),
            Some(mocap_core::flip::WFLW_98)
        );
        let loader = match crate::DataLoader::checked(&one, 2) {
            Ok(l) => l,
            Err(e) => panic!("one topology: {e}"),
        };
        let batches: Vec<_> = loader.epoch(0).map(Result::unwrap).collect();
        let kps = batches[0]
            .keypoints
            .as_ref()
            .expect("the landmarks survive");
        assert_eq!(kps.points.shape(), &[2, 1, 98, 3]);
    }

    #[test]
    fn a_dataset_that_declares_nothing_is_still_caught_by_collation() {
        // `keypoint_topologies` defaults to "says nothing", so the loader cannot refuse this
        // one; the backstop is the batch. Both refusals exist because the earlier one is only
        // as good as the declaration.
        struct Silent;
        impl Dataset for Silent {
            type Item = crate::Example;
            fn len(&self) -> usize {
                2
            }
            fn get(&self, i: usize) -> Result<crate::Example, DataError> {
                Landmarked {
                    topology: Some(if i == 0 {
                        mocap_core::flip::WFLW_98
                    } else {
                        mocap_core::flip::MPII_16
                    }),
                    points: if i == 0 { 98 } else { 16 },
                    len: 2,
                }
                .get(0)
            }
        }
        let d = Silent;
        assert_eq!(crate::one_keypoint_topology(&d).unwrap(), None);
        let loader = match crate::DataLoader::checked(&d, 2) {
            Ok(l) => l,
            Err(e) => panic!("nothing declared, nothing refused: {e}"),
        };
        let err = loader.epoch(0).next().unwrap().unwrap_err().to_string();
        assert!(
            err.contains(mocap_core::flip::MPII_16) && err.contains(mocap_core::flip::WFLW_98),
            "{err}"
        );
    }

    #[test]
    fn mismatched_example_shapes_are_rejected_when_a_batch_is_collated() {
        use crate::{Batch, Example, TensorF32};

        struct Fixed(usize, usize);
        impl Dataset for Fixed {
            type Item = Example;
            fn len(&self) -> usize {
                self.1
            }
            fn get(&self, i: usize) -> Result<Example, DataError> {
                let side = self.0;
                Ok(Example {
                    id: format!("{side}-{i}"),
                    image: TensorF32::new(vec![3, side, side], vec![0.0; 3 * side * side])?,
                    boxes: TensorF32::zeros(vec![1, 4]),
                    keypoints: None,
                })
            }
        }
        let c = Combined::new(vec![
            Box::new(Fixed(2, 1)) as Box<dyn Dataset<Item = Example>>,
            Box::new(Fixed(4, 1)),
        ]);
        // Each member on its own is fine …
        assert!(Batch::collate(&[c.get(0).unwrap()]).is_ok());
        // … but one batch cannot hold both shapes.
        let both = [c.get(0).unwrap(), c.get(1).unwrap()];
        assert!(matches!(Batch::collate(&both), Err(DataError::Shape(_))));
    }
}
