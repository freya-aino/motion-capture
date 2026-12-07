use crate::dataset;
use crate::rng::Rng;
use crate::{DataError, Dataset, Example, TensorF32};

/// The landmarks of a [`Batch`], stacked: one topology and one point count for the whole
/// batch, which is what a keypoint tensor is.
///
/// The coordinate space is [`ExampleKeypoints`](crate::ExampleKeypoints)' unchanged — `[0, 1]`
/// of each example's own frame, visibility in the third channel as COCO's `0/1/2`.
#[derive(Clone, Debug, PartialEq)]
pub struct BatchKeypoints {
    /// The topology every row is in, as a `mocap_core::flip` id. Every example in the batch
    /// either carried this topology or carried none.
    pub topology: &'static str,
    /// `[N, M, K, 3]`: per example, per box slot, per point, `(x, y, visibility)`.
    pub points: TensorF32,
}

impl BatchKeypoints {
    /// Examples (the leading axis), i.e. [`Batch::len`].
    pub fn examples(&self) -> usize {
        self.points.shape()[0]
    }

    /// Box slots per example (`Preprocess`'s `max_boxes`).
    pub fn slots(&self) -> usize {
        self.points.shape()[1]
    }

    /// Points per box slot.
    pub fn points_per_slot(&self) -> usize {
        self.points.shape()[2]
    }

    /// One point of one slot of one example, decoded back into a [`Keypoint`] — the same
    /// accessor [`ExampleKeypoints::keypoint`](crate::ExampleKeypoints::keypoint) offers, so a
    /// consumer that reads landmarks off `Example`s can read them off a batch instead.
    pub fn keypoint(
        &self,
        example: usize,
        slot: usize,
        index: usize,
    ) -> Result<crate::Keypoint, DataError> {
        if example >= self.examples() || slot >= self.slots() || index >= self.points_per_slot() {
            return Err(DataError::Shape(format!(
                "{}: no point {index} of slot {slot} of example {example} in {:?}",
                self.topology,
                self.points.shape()
            )));
        }
        let at = ((example * self.slots() + slot) * self.points_per_slot() + index) * 3;
        let row = &self.points.data()[at..at + 3];
        Ok(crate::Keypoint::new(
            row[0],
            row[1],
            crate::Visibility::from_coco(row[2])?,
        ))
    }
}

/// What a training backend consumes.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub ids: Vec<String>,
    /// `[N, 3, H, W]`
    pub images: TensorF32,
    /// `[N, M, 4]`, normalised xyxy, zero-area slots are padding.
    pub boxes: TensorF32,
    /// `[N, M, K, 3]` plus the topology, or `None` when no example in the batch had any
    /// landmarks at all. See [`Batch::collate`] for what a mixed batch does.
    pub keypoints: Option<BatchKeypoints>,
}

impl Batch {
    /// Stack `examples` into one batch.
    ///
    /// **The keypoint rule**, which is the whole of the collation question:
    ///
    /// * No example has landmarks -> [`Batch::keypoints`] is `None`.
    /// * Every example that *has* landmarks agrees on topology and point count -> they stack.
    /// * An example with **no** landmarks beside ones that have them contributes a block of
    ///   [`Absent`](crate::Visibility::Absent) points, exactly as
    ///   [`Preprocess`](crate::transform::Preprocess) already writes an unannotated row and a
    ///   padded box slot. Nothing is dropped and nothing is invented: all-zero *is* "no
    ///   annotation here" in this encoding, and a detection corpus combined with a landmark
    ///   one (COCO plus WFLW, the arrangement the pipeline test builds) is the ordinary case,
    ///   not an error.
    /// * Two **different** topologies, or two different point counts, in one batch -> refused,
    ///   naming both examples and both topologies. There is no tensor that holds both, and the
    ///   alternative — dropping the minority's landmarks — would train a model on boxes while
    ///   silently discarding annotation, which is the one outcome this crate will not produce.
    ///
    /// A dataset that *declares* two topologies is refusable earlier still, when the loader is
    /// built: see [`DataLoader::checked`] and
    /// [`one_keypoint_topology`](crate::dataset::one_keypoint_topology).
    pub fn collate(examples: &[Example]) -> Result<Batch, DataError> {
        let images: Vec<_> = examples.iter().map(|e| e.image.clone()).collect();
        let boxes: Vec<_> = examples.iter().map(|e| e.boxes.clone()).collect();
        Ok(Batch {
            ids: examples.iter().map(|e| e.id.clone()).collect(),
            images: TensorF32::stack(&images)?,
            boxes: TensorF32::stack(&boxes)?,
            keypoints: Batch::collate_keypoints(examples)?,
        })
    }

    fn collate_keypoints(examples: &[Example]) -> Result<Option<BatchKeypoints>, DataError> {
        // The first example that has landmarks fixes the batch's topology and point count;
        // every later one is checked against it by name.
        let mut declared: Option<(&'static str, usize, &str)> = None;
        for e in examples {
            let Some(k) = &e.keypoints else { continue };
            let points = k.points_per_slot();
            match declared {
                None => declared = Some((k.topology, points, &e.id)),
                Some((topology, want, first)) if topology != k.topology || want != points => {
                    return Err(DataError::Shape(format!(
                        "one batch is one keypoint tensor: {first} has {want} points in                          `{topology}` and {} has {points} in `{}`",
                        e.id, k.topology
                    )));
                }
                Some(_) => {}
            }
        }
        let Some((topology, points, _)) = declared else {
            return Ok(None);
        };
        let rows: Vec<TensorF32> = examples
            .iter()
            .map(|e| match &e.keypoints {
                Some(k) => k.points.clone(),
                // Unannotated, in the same encoding `Preprocess` uses for a padded slot. The
                // slot count is this example's own, so a genuine disagreement about `max_boxes`
                // is still caught by `stack` rather than papered over here.
                None => TensorF32::zeros(vec![e.boxes.shape()[0], points, 3]),
            })
            .collect();
        Ok(Some(BatchKeypoints {
            topology,
            points: TensorF32::stack(&rows)?,
        }))
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

pub struct DataLoader<'a, D> {
    dataset: &'a D,
    pub batch_size: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub drop_last: bool,
    /// Threads used to load the items of one batch in parallel (`0`/`1` = current thread).
    pub num_workers: usize,
}

impl<'a, D: Dataset<Item = Example>> DataLoader<'a, D> {
    /// A loader over a dataset that declares at most one keypoint topology, or an error naming
    /// the ones it mixes.
    ///
    /// The earlier of the two refusals, and the better one: a dataset declares its topologies
    /// ([`Dataset::keypoint_topologies`]) before anything is read, so a `Combined` over two
    /// landmark corpora fails here, where the loader is configured, instead of on whichever
    /// batch first straddles the two members — which depends on the batch size, the shuffle
    /// seed and the epoch, and so may not be the first batch, or any batch of a short run.
    ///
    /// [`new`](DataLoader::new) stays the unchecked constructor, because a declaration is
    /// optional and a dataset that says nothing must still load; [`Batch::collate`] refuses the
    /// same mixture one batch later either way.
    pub fn checked(dataset: &'a D, batch_size: usize) -> Result<DataLoader<'a, D>, DataError> {
        dataset::one_keypoint_topology(dataset)?;
        Ok(DataLoader::new(dataset, batch_size))
    }

    pub fn new(dataset: &'a D, batch_size: usize) -> DataLoader<'a, D> {
        DataLoader {
            dataset,
            batch_size,
            shuffle: false,
            seed: 0,
            drop_last: false,
            num_workers: 1,
        }
    }

    pub fn num_batches(&self) -> usize {
        let n = self.dataset.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    /// Batches for one epoch. Shuffle order depends only on `(seed, epoch)`.
    pub fn epoch(&self, epoch: u64) -> BatchIter<'_, D> {
        self.dataset.set_epoch(epoch);
        let mut order: Vec<usize> = (0..self.dataset.len()).collect();
        if self.shuffle {
            Rng::from_parts(&[self.seed, epoch]).shuffle(&mut order);
        }
        BatchIter {
            loader: self,
            order,
            pos: 0,
        }
    }
}

pub struct BatchIter<'a, D> {
    loader: &'a DataLoader<'a, D>,
    order: Vec<usize>,
    pos: usize,
}

impl<D: Dataset<Item = Example>> Iterator for BatchIter<'_, D> {
    type Item = Result<Batch, DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        let l = self.loader;
        if self.pos >= self.order.len() {
            return None;
        }
        let end = (self.pos + l.batch_size).min(self.order.len());
        if l.drop_last && end - self.pos < l.batch_size {
            return None;
        }
        let chunk = &self.order[self.pos..end];
        self.pos = end;

        let workers = l.num_workers.clamp(1, chunk.len());
        let loaded: Vec<Result<Example, DataError>> = if workers == 1 {
            chunk.iter().map(|&i| l.dataset.get(i)).collect()
        } else {
            let per = chunk.len().div_ceil(workers);
            std::thread::scope(|s| {
                let handles: Vec<_> = chunk
                    .chunks(per)
                    .map(|part| {
                        s.spawn(|| part.iter().map(|&i| l.dataset.get(i)).collect::<Vec<_>>())
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().expect("loader worker panicked"))
                    .collect()
            })
        };
        Some(
            loaded
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
                .and_then(|ex| Batch::collate(&ex)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExampleKeypoints, Visibility};

    /// `max_boxes` is 2 throughout, so a batch's keypoint tensor is `[N, 2, K, 3]`.
    const SLOTS: usize = 2;

    /// One example, with `points` landmarks in `topology` on its first box slot (a visible
    /// point at a position worth recognising), or none at all.
    fn example(id: &str, topology: Option<(&'static str, usize)>) -> Example {
        let keypoints = topology.map(|(topology, points)| {
            let mut t = TensorF32::zeros(vec![SLOTS, points, 3]);
            t.data_mut()[0..3].copy_from_slice(&[0.25, 0.5, Visibility::Visible.code()]);
            ExampleKeypoints {
                topology,
                points: t,
            }
        });
        Example {
            id: id.to_string(),
            image: TensorF32::zeros(vec![3, 2, 2]),
            boxes: TensorF32::zeros(vec![SLOTS, 4]),
            keypoints,
        }
    }

    #[test]
    fn keypoints_stack_with_the_topology_they_are_over() {
        let b = Batch::collate(&[
            example("a", Some((mocap_core::flip::CELEBA_5, 5))),
            example("b", Some((mocap_core::flip::CELEBA_5, 5))),
        ])
        .unwrap();
        let kps = b
            .keypoints
            .expect("a batch of landmarked examples carries them");
        assert_eq!(kps.topology, mocap_core::flip::CELEBA_5);
        assert_eq!(kps.points.shape(), &[2, SLOTS, 5, 3]);
        // The leading axis is the example, and the point survived the stack unchanged.
        for i in 0..2 {
            assert_eq!(&kps.points.row(i)[0..3], &[0.25, 0.5, 2.0], "example {i}");
            assert_eq!(
                kps.keypoint(i, 0, 0).unwrap(),
                crate::Keypoint::new(0.25, 0.5, Visibility::Visible),
                "example {i}"
            );
            // The padded slot is unannotated, as its zero-area box is.
            assert_eq!(
                kps.keypoint(i, 1, 0).unwrap().visibility,
                Visibility::Absent
            );
        }
        assert_eq!(
            (kps.examples(), kps.slots(), kps.points_per_slot()),
            (2, SLOTS, 5)
        );
        assert!(kps.keypoint(2, 0, 0).is_err());
    }

    #[test]
    fn a_batch_with_no_landmarks_anywhere_carries_none() {
        let b = Batch::collate(&[example("a", None), example("b", None)]).unwrap();
        assert!(b.keypoints.is_none());
    }

    #[test]
    fn an_example_with_no_landmarks_beside_ones_that_have_them_is_padded_not_dropped() {
        // COCO detection plus WFLW in one `Combined` is the ordinary case, and all-zero is
        // already this encoding's "no annotation" (a padded box slot, an unannotated point).
        // What must not happen is the landmarked example losing its landmarks.
        let b = Batch::collate(&[
            example("plain", None),
            example("landmarked", Some((mocap_core::flip::WFLW_98, 98))),
        ])
        .unwrap();
        let kps = b
            .keypoints
            .expect("one example had landmarks, so the batch does");
        assert_eq!(kps.points.shape(), &[2, SLOTS, 98, 3]);
        assert!(
            kps.points.row(0).iter().all(|v| *v == 0.0),
            "the example with no annotation must read as unannotated"
        );
        assert_eq!(&kps.points.row(1)[0..3], &[0.25, 0.5, 2.0]);
    }

    #[test]
    fn two_topologies_in_one_batch_are_refused_naming_both() {
        let err = Batch::collate(&[
            example("face", Some((mocap_core::flip::CELEBA_5, 5))),
            example("body", Some((mocap_core::flip::MPII_16, 16))),
        ])
        .unwrap_err()
        .to_string();
        for part in [
            "face",
            "body",
            mocap_core::flip::CELEBA_5,
            mocap_core::flip::MPII_16,
        ] {
            assert!(err.contains(part), "{part} missing from: {err}");
        }
    }

    #[test]
    fn two_point_counts_in_one_topology_are_refused_too() {
        // The same id over two widths is a reader that lost its layout; the batch is still one
        // tensor, so it is the same refusal.
        let err = Batch::collate(&[
            example("a", Some((mocap_core::flip::WFLW_98, 98))),
            example("b", Some((mocap_core::flip::WFLW_98, 68))),
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("98 points") && err.contains("68"), "{err}");
    }

    struct Fake(usize);
    impl Dataset for Fake {
        type Item = Example;
        fn len(&self) -> usize {
            self.0
        }
        fn get(&self, i: usize) -> Result<Example, DataError> {
            Ok(Example {
                id: i.to_string(),
                image: TensorF32::new(vec![3, 2, 2], vec![i as f32; 12])?,
                boxes: TensorF32::new(vec![1, 4], vec![0.0; 4])?,
                keypoints: None,
            })
        }
    }

    fn ids(l: &DataLoader<Fake>, epoch: u64) -> Vec<String> {
        l.epoch(epoch).flat_map(|b| b.unwrap().ids).collect()
    }

    #[test]
    fn batches_cover_dataset_with_ragged_tail() {
        let d = Fake(10);
        let l = DataLoader::new(&d, 4);
        let sizes: Vec<_> = l.epoch(0).map(|b| b.unwrap().len()).collect();
        assert_eq!(sizes, vec![4, 4, 2]);
        assert_eq!(l.num_batches(), 3);
    }

    #[test]
    fn drop_last_drops_tail() {
        let d = Fake(10);
        let mut l = DataLoader::new(&d, 4);
        l.drop_last = true;
        assert_eq!(l.epoch(0).count(), 2);
    }

    #[test]
    fn shuffle_is_epoch_dependent_but_reproducible() {
        let d = Fake(20);
        let mut l = DataLoader::new(&d, 5);
        l.shuffle = true;
        l.seed = 5;
        assert_eq!(ids(&l, 0), ids(&l, 0));
        assert_ne!(ids(&l, 0), ids(&l, 1));
    }

    #[test]
    fn workers_do_not_change_order_or_content() {
        let d = Fake(17);
        let mut a = DataLoader::new(&d, 6);
        let mut b = DataLoader::new(&d, 6);
        a.shuffle = true;
        b.shuffle = true;
        b.num_workers = 4;
        let ba: Vec<_> = a.epoch(2).map(Result::unwrap).collect();
        let bb: Vec<_> = b.epoch(2).map(Result::unwrap).collect();
        assert_eq!(ba, bb);
        assert_eq!(ba[0].images.shape(), &[6, 3, 2, 2]);
    }
}
