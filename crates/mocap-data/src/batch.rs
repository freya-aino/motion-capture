use crate::rng::Rng;
use crate::{DataError, Dataset, Example, TensorF32};

/// What a training backend consumes.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    pub ids: Vec<String>,
    /// `[N, 3, H, W]`
    pub images: TensorF32,
    /// `[N, M, 4]`, normalised xyxy, zero-area slots are padding.
    pub boxes: TensorF32,
}

impl Batch {
    pub fn collate(examples: &[Example]) -> Result<Batch, DataError> {
        let images: Vec<_> = examples.iter().map(|e| e.image.clone()).collect();
        let boxes: Vec<_> = examples.iter().map(|e| e.boxes.clone()).collect();
        Ok(Batch {
            ids: examples.iter().map(|e| e.id.clone()).collect(),
            images: TensorF32::stack(&images)?,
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
