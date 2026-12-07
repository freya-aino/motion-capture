//! Batch loading on worker threads, with bounded prefetch.
//!
//! [`DataLoader`](crate::DataLoader) splits the items *of one batch* across threads and then
//! joins, so the training step always waits for the next batch. [`PrefetchLoader`] instead runs
//! `num_workers` long-lived threads that keep building batches *ahead* of the consumer, up to
//! `prefetch` batches deep, so CPU decode and augmentation overlap with the training step.
//!
//! The ordering guarantee is the point: batches come out in the same order, with the same
//! contents, as `DataLoader` would produce for the same `(seed, epoch)` — workers claim
//! batches out of order, and the iterator reassembles them. A test asserts that equality
//! directly, so `num_workers` is a performance knob and nothing else.
//!
//! Failure behaviour:
//!
//! * An item that fails to load surfaces as `Err` on the batch it belongs to, in order.
//! * A worker that *panics* is reported as a [`DataError::Store`] on the next `next()` rather
//!   than hanging the consumer: when every worker is gone and batches are still outstanding,
//!   the channel closes and the iterator turns that into an error.
//! * Dropping the iterator mid-epoch cancels the workers and joins them, so no thread outlives
//!   the loader and nothing blocks on a channel nobody will read.

use crate::rng::Rng;
use crate::{Batch, DataError, Dataset, Example};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

/// A loader that owns its dataset through an [`Arc`] so worker threads can share it.
pub struct PrefetchLoader<D> {
    dataset: Arc<D>,
    pub batch_size: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub drop_last: bool,
    /// Worker threads building batches ahead of the consumer. `0` loads on the calling thread.
    pub num_workers: usize,
    /// How many finished batches may sit in the queue. `0` is treated as `1`.
    pub prefetch: usize,
}

impl<D: Dataset<Item = Example> + 'static> PrefetchLoader<D> {
    /// As [`DataLoader::checked`](crate::DataLoader::checked): refuses a dataset that declares
    /// more than one keypoint topology, at the point the loader is built.
    pub fn checked(dataset: Arc<D>, batch_size: usize) -> Result<PrefetchLoader<D>, DataError> {
        crate::dataset::one_keypoint_topology(dataset.as_ref())?;
        Ok(PrefetchLoader::new(dataset, batch_size))
    }

    pub fn new(dataset: Arc<D>, batch_size: usize) -> PrefetchLoader<D> {
        PrefetchLoader {
            dataset,
            batch_size,
            shuffle: false,
            seed: 0,
            drop_last: false,
            num_workers: 0,
            prefetch: 2,
        }
    }

    pub fn dataset(&self) -> &Arc<D> {
        &self.dataset
    }

    pub fn num_batches(&self) -> usize {
        let n = self.dataset.len();
        if self.batch_size == 0 {
            return 0;
        }
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    /// The batches of one epoch, as index lists. Identical to what
    /// [`DataLoader`](crate::DataLoader) iterates for the same `(seed, epoch)`.
    fn plan(&self, epoch: u64) -> Vec<Vec<usize>> {
        let mut order: Vec<usize> = (0..self.dataset.len()).collect();
        if self.shuffle {
            Rng::from_parts(&[self.seed, epoch]).shuffle(&mut order);
        }
        if self.batch_size == 0 {
            return Vec::new();
        }
        order
            .chunks(self.batch_size)
            .filter(|c| !(self.drop_last && c.len() < self.batch_size))
            .map(<[usize]>::to_vec)
            .collect()
    }

    /// Batches for one epoch, in order.
    pub fn epoch(&self, epoch: u64) -> PrefetchIter<D> {
        self.dataset.set_epoch(epoch);
        let plan = Arc::new(self.plan(epoch));
        let total = plan.len();
        let workers = self.num_workers.min(total);
        if workers == 0 {
            // No workers (or no batches): load on the consumer's thread.
            return PrefetchIter {
                plan,
                dataset: self.dataset.clone(),
                next_index: 0,
                total,
                inline: true,
                pending: BTreeMap::new(),
                rx: None,
                cancel: Arc::new(AtomicBool::new(false)),
                handles: Vec::new(),
                failed: false,
            };
        }

        let (tx, rx) = sync_channel::<(usize, Result<Batch, DataError>)>(self.prefetch.max(1));
        let claim = Arc::new(AtomicUsize::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let plan = plan.clone();
            let dataset = self.dataset.clone();
            let claim = claim.clone();
            let cancel = cancel.clone();
            let tx: SyncSender<(usize, Result<Batch, DataError>)> = tx.clone();
            handles.push(std::thread::spawn(move || {
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        return;
                    }
                    let i = claim.fetch_add(1, Ordering::Relaxed);
                    let Some(indices) = plan.get(i) else { return };
                    let batch = build_batch(dataset.as_ref(), indices);
                    // A send error means the consumer is gone; stop quietly.
                    if tx.send((i, batch)).is_err() {
                        return;
                    }
                }
            }));
        }
        drop(tx); // only the workers hold senders now, so the channel closes when they end

        PrefetchIter {
            plan,
            dataset: self.dataset.clone(),
            next_index: 0,
            total,
            inline: false,
            pending: BTreeMap::new(),
            rx: Some(rx),
            cancel,
            handles,
            failed: false,
        }
    }
}

fn build_batch<D: Dataset<Item = Example> + ?Sized>(
    dataset: &D,
    indices: &[usize],
) -> Result<Batch, DataError> {
    let examples: Result<Vec<Example>, DataError> =
        indices.iter().map(|&i| dataset.get(i)).collect();
    Batch::collate(&examples?)
}

/// Iterator over one epoch's batches, in order. Dropping it stops the workers.
pub struct PrefetchIter<D> {
    plan: Arc<Vec<Vec<usize>>>,
    dataset: Arc<D>,
    next_index: usize,
    total: usize,
    /// No workers: build each batch on the consumer's thread.
    inline: bool,
    /// Batches that arrived before the one the consumer is waiting for.
    pending: BTreeMap<usize, Result<Batch, DataError>>,
    rx: Option<Receiver<(usize, Result<Batch, DataError>)>>,
    cancel: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
    /// Set once a worker loss has been reported, so the error is yielded once.
    failed: bool,
}

impl<D: Dataset<Item = Example>> Iterator for PrefetchIter<D> {
    type Item = Result<Batch, DataError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.next_index >= self.total || self.failed {
            return None;
        }
        let want = self.next_index;
        self.next_index += 1;

        if self.inline {
            return Some(build_batch(self.dataset.as_ref(), &self.plan[want]));
        }
        if let Some(batch) = self.pending.remove(&want) {
            return Some(batch);
        }
        let rx = self.rx.as_ref()?;
        loop {
            match rx.recv() {
                Ok((i, batch)) if i == want => return Some(batch),
                Ok((i, batch)) => {
                    self.pending.insert(i, batch);
                }
                // Every worker is gone but a batch is still outstanding: a worker panicked.
                Err(_) => {
                    self.failed = true;
                    return Some(Err(DataError::Store(format!(
                        "a loader worker died before producing batch {want} of {}",
                        self.total
                    ))));
                }
            }
        }
    }
}

impl<D> Drop for PrefetchIter<D> {
    fn drop(&mut self) {
        // Tell the workers to stop, then drop the receiver so one blocked in `send` wakes with
        // an error, then join: no worker outlives the iterator.
        self.cancel.store(true, Ordering::Relaxed);
        self.rx.take();
        for h in std::mem::take(&mut self.handles) {
            // A worker that panicked has already been reported through the channel.
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataLoader, TensorF32};

    /// Items are identifiable by content, so a reordering shows up as a content mismatch.
    struct Fake {
        len: usize,
        /// Indices whose `get` panics.
        panic_at: Vec<usize>,
        /// Indices whose `get` returns an error.
        fail_at: Vec<usize>,
    }

    impl Fake {
        fn new(len: usize) -> Fake {
            Fake {
                len,
                panic_at: Vec::new(),
                fail_at: Vec::new(),
            }
        }
    }

    impl Dataset for Fake {
        type Item = Example;
        fn len(&self) -> usize {
            self.len
        }
        fn get(&self, i: usize) -> Result<Example, DataError> {
            assert!(!self.panic_at.contains(&i), "worker panic on item {i}");
            if self.fail_at.contains(&i) {
                return Err(DataError::NotFound(format!("item {i}")));
            }
            Ok(Example {
                id: i.to_string(),
                image: TensorF32::new(vec![3, 2, 2], vec![i as f32; 12])?,
                boxes: TensorF32::new(vec![1, 4], vec![i as f32; 4])?,
                keypoints: None,
            })
        }
    }

    fn collect(loader: &PrefetchLoader<Fake>, epoch: u64) -> Vec<Batch> {
        loader.epoch(epoch).map(|b| b.unwrap()).collect()
    }

    #[test]
    fn output_with_workers_is_identical_to_output_without() {
        let data = Arc::new(Fake::new(53));
        let reference = {
            let mut l = DataLoader::new(data.as_ref(), 7);
            l.shuffle = true;
            l.seed = 1234;
            l.num_workers = 1;
            l.epoch(3).map(|b| b.unwrap()).collect::<Vec<_>>()
        };
        assert_eq!(reference.len(), 8);
        for workers in [0, 1, 2, 3, 8, 64] {
            let mut p = PrefetchLoader::new(data.clone(), 7);
            p.shuffle = true;
            p.seed = 1234;
            p.num_workers = workers;
            p.prefetch = 1 + workers % 3;
            let got = collect(&p, 3);
            assert_eq!(
                got, reference,
                "{workers} workers changed the order or the contents"
            );
        }
    }

    #[test]
    fn worker_count_does_not_change_batch_sizes_or_drop_last() {
        let data = Arc::new(Fake::new(10));
        for drop_last in [false, true] {
            let mut a = PrefetchLoader::new(data.clone(), 4);
            a.drop_last = drop_last;
            let mut b = PrefetchLoader::new(data.clone(), 4);
            b.drop_last = drop_last;
            b.num_workers = 4;
            let sizes_a: Vec<_> = collect(&a, 0).iter().map(Batch::len).collect();
            let sizes_b: Vec<_> = collect(&b, 0).iter().map(Batch::len).collect();
            assert_eq!(sizes_a, sizes_b);
            assert_eq!(sizes_a, if drop_last { vec![4, 4] } else { vec![4, 4, 2] });
            assert_eq!(a.num_batches(), sizes_a.len());
        }
    }

    #[test]
    fn an_item_error_surfaces_on_its_own_batch_and_keeps_the_order() {
        let data = Arc::new(Fake {
            len: 9,
            panic_at: Vec::new(),
            fail_at: vec![4],
        });
        let mut p = PrefetchLoader::new(data, 3);
        p.num_workers = 3;
        let results: Vec<_> = p.epoch(0).collect();
        assert_eq!(results.len(), 3);
        assert!(results[0].is_ok());
        assert!(
            matches!(results[1], Err(DataError::NotFound(_))),
            "item 4 is in the second batch"
        );
        assert!(results[2].is_ok());
    }

    #[test]
    fn a_panicking_worker_surfaces_an_error_instead_of_hanging() {
        let data = Arc::new(Fake {
            len: 8,
            panic_at: vec![0],
            fail_at: Vec::new(),
        });
        let mut p = PrefetchLoader::new(data, 2);
        p.num_workers = 1; // one worker, so its death closes the channel
        p.prefetch = 1;
        // Silence the panic backtrace the dying worker would print.
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let results: Vec<_> = p.epoch(0).collect();
        std::panic::set_hook(hook);
        assert!(
            matches!(results.first(), Some(Err(DataError::Store(_)))),
            "expected a worker-death error, got {results:?}"
        );
        // The iterator ends rather than spinning on the dead worker.
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn dropping_a_loader_mid_epoch_neither_leaks_nor_deadlocks() {
        let data = Arc::new(Fake::new(500));
        for _ in 0..8 {
            let mut p = PrefetchLoader::new(data.clone(), 2);
            p.num_workers = 4;
            p.prefetch = 1; // a tiny queue, so workers are blocked in `send` when we drop
            let mut it = p.epoch(0);
            assert!(it.next().unwrap().is_ok());
            drop(it); // joins every worker; a deadlock here hangs the test
        }
        // Every worker has been joined, so the only owner left is this test.
        assert_eq!(Arc::strong_count(&data), 1);
    }

    #[test]
    fn a_dropped_iterator_stops_its_workers_promptly() {
        let data = Arc::new(Fake::new(2000));
        let mut p = PrefetchLoader::new(data, 4);
        p.num_workers = 4;
        p.prefetch = 1;
        let before = std::time::Instant::now();
        {
            let mut it = p.epoch(0);
            it.next();
        }
        // Cancelling must not mean "finish the other 999 batches first".
        assert!(
            before.elapsed() < std::time::Duration::from_secs(5),
            "drop took {:?}",
            before.elapsed()
        );
    }

    #[test]
    fn an_empty_or_shorter_than_one_batch_epoch_is_handled() {
        let empty = Arc::new(Fake::new(0));
        let mut p = PrefetchLoader::new(empty, 4);
        p.num_workers = 4;
        assert_eq!(p.epoch(0).count(), 0);
        assert_eq!(p.num_batches(), 0);

        let short = Arc::new(Fake::new(2));
        let mut p = PrefetchLoader::new(short, 8);
        p.num_workers = 4;
        let batches = collect(&p, 0);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), 2);
    }

    #[test]
    fn shuffling_depends_on_seed_and_epoch_exactly_as_the_plain_loader_does() {
        let data = Arc::new(Fake::new(16));
        let ids = |p: &PrefetchLoader<Fake>, e: u64| -> Vec<String> {
            collect(p, e).into_iter().flat_map(|b| b.ids).collect()
        };
        let mut p = PrefetchLoader::new(data, 4);
        p.shuffle = true;
        p.seed = 5;
        p.num_workers = 3;
        assert_eq!(ids(&p, 0), ids(&p, 0));
        assert_ne!(ids(&p, 0), ids(&p, 1));
        let mut sorted = ids(&p, 0);
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 16, "an epoch must cover every sample once");
    }
}
