//! The training loop: epochs, cosine LR, validation, best/last checkpoints, resume.

use crate::backend::{StepMetrics, TrainBackend};
use crate::checkpoint::{Checkpoint, CheckpointError};
use crate::eval::{DetectionMetrics, evaluate_batch};
use crate::metrics::{MetricsError, MetricsLog, epoch_rows};
use crate::schedule::cosine_lr;
use mocap_data::{DataError, DataLoader, Dataset, Example, ObjectStore};

#[derive(Debug, thiserror::Error)]
pub enum FitError<E: std::error::Error + 'static> {
    #[error("data error: {0}")]
    Data(#[from] DataError),
    #[error("backend error: {0}")]
    Backend(#[source] E),
    #[error("checkpoint error: {0}")]
    Checkpoint(#[from] CheckpointError),
    #[error("metrics error: {0}")]
    Metrics(#[from] MetricsError),
    #[error("{0} dataset is empty")]
    EmptyDataset(&'static str),
}

#[derive(Clone, Debug)]
pub struct FitConfig {
    pub epochs: u64,
    pub batch_size: usize,
    pub num_workers: usize,
    pub seed: u64,
    pub lr: f32,
    pub lr_min: f32,
    /// IoU threshold for validation precision/recall.
    pub match_threshold: f32,
    /// Checkpoint key prefix, e.g. `checkpoints/face-detector/run1`.
    pub run_prefix: String,
    /// Continue from `<run_prefix>/last.ckpt` if it exists.
    pub resume: bool,
    /// Stop before this epoch while keeping the LR schedule of the full `epochs`-long run
    /// (to split a run across sessions and resume later).
    pub stop_at: Option<u64>,
}

impl Default for FitConfig {
    /// Values of the legacy recipe (`legacy/trainings/face_recognition.py`).
    fn default() -> Self {
        FitConfig {
            epochs: 50,
            batch_size: 64,
            num_workers: 2,
            seed: 0,
            lr: 0.1,
            lr_min: 1e-5,
            match_threshold: 0.5,
            run_prefix: "checkpoints/run".into(),
            resume: false,
            stop_at: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EpochRecord {
    pub epoch: u64,
    pub lr: f32,
    pub train_loss: f32,
    pub train_iou: f32,
    pub val_loss: f32,
    pub val_iou: f32,
    pub val_precision: f32,
    pub val_recall: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FitReport {
    pub history: Vec<EpochRecord>,
    pub best_epoch: Option<u64>,
    pub best_val_loss: f32,
}

#[derive(Default)]
struct Mean {
    loss: f64,
    iou: f64,
    n: usize,
}

impl Mean {
    fn add(&mut self, m: StepMetrics) {
        self.loss += m.loss as f64 * m.samples as f64;
        self.iou += m.iou as f64 * m.samples as f64;
        self.n += m.samples;
    }

    fn loss(&self) -> f32 {
        if self.n == 0 {
            f32::NAN
        } else {
            (self.loss / self.n as f64) as f32
        }
    }

    fn iou(&self) -> f32 {
        if self.n == 0 {
            f32::NAN
        } else {
            (self.iou / self.n as f64) as f32
        }
    }
}

pub fn fit<B, T, V>(
    backend: &mut B,
    train: &T,
    val: &V,
    store: &dyn ObjectStore,
    cfg: &FitConfig,
) -> Result<FitReport, FitError<B::Error>>
where
    B: TrainBackend,
    T: Dataset<Item = Example>,
    V: Dataset<Item = Example>,
{
    if train.is_empty() {
        return Err(FitError::EmptyDataset("train"));
    }
    if val.is_empty() {
        return Err(FitError::EmptyDataset("validation"));
    }

    let last_key = format!("{}/last.ckpt", cfg.run_prefix);
    let best_key = format!("{}/best.ckpt", cfg.run_prefix);
    let log = MetricsLog::new(&cfg.run_prefix);

    let (mut start_epoch, mut best_val) = (0, f32::INFINITY);
    let mut best_epoch = None;
    if cfg.resume {
        match store.get(&last_key) {
            Ok(bytes) => {
                let ck = Checkpoint::decode(&bytes)?;
                backend.load_state(&ck.state).map_err(FitError::Backend)?;
                start_epoch = ck.resume_epoch();
                best_val = ck.best_or(f32::INFINITY);
            }
            Err(DataError::NotFound(_)) => {}
            Err(e) => return Err(e.into()),
        }
    }

    let mut train_loader = DataLoader::new(train, cfg.batch_size);
    train_loader.shuffle = true;
    train_loader.seed = cfg.seed;
    train_loader.num_workers = cfg.num_workers;
    let mut val_loader = DataLoader::new(val, cfg.batch_size);
    val_loader.num_workers = cfg.num_workers;

    let mut history = Vec::new();
    for epoch in start_epoch..cfg.stop_at.unwrap_or(cfg.epochs).min(cfg.epochs) {
        let lr = cosine_lr(cfg.lr, cfg.lr_min, epoch as usize, cfg.epochs as usize);

        let mut tr = Mean::default();
        for batch in train_loader.epoch(epoch) {
            if let Some(m) = backend.train_step(&batch?, lr).map_err(FitError::Backend)? {
                tr.add(m);
            }
        }

        let (mut vl, mut det) = (Mean::default(), DetectionMetrics::default());
        for batch in val_loader.epoch(epoch) {
            let batch = batch?;
            if let Some(m) = backend.eval_step(&batch).map_err(FitError::Backend)? {
                vl.add(m);
            }
            let pred = backend.predict(&batch.images).map_err(FitError::Backend)?;
            det.merge(evaluate_batch(&pred, &batch.boxes, cfg.match_threshold));
        }

        let val_loss = vl.loss();
        let record = EpochRecord {
            epoch,
            lr,
            train_loss: tr.loss(),
            train_iou: tr.iou(),
            val_loss,
            val_iou: vl.iou(),
            val_precision: det.precision(),
            val_recall: det.recall(),
        };
        tracing::info!(
            epoch,
            lr,
            train_loss = record.train_loss,
            val_loss,
            val_iou = record.val_iou,
            "epoch"
        );
        log.append(
            store,
            &epoch_rows(
                &cfg.run_prefix,
                epoch,
                &[
                    ("lr", lr),
                    ("train_loss", record.train_loss),
                    ("train_iou", record.train_iou),
                    ("val_loss", val_loss),
                    ("val_iou", record.val_iou),
                    ("val_precision", record.val_precision),
                    ("val_recall", record.val_recall),
                ],
            ),
        )?;
        history.push(record);

        let improved = val_loss < best_val;
        if improved {
            best_val = val_loss;
            best_epoch = Some(epoch);
        }
        let ck = Checkpoint {
            epoch,
            best_val_loss: best_val,
            state: backend.save_state().map_err(FitError::Backend)?,
        };
        let bytes = ck.encode();
        if improved {
            store.put(&best_key, &bytes)?;
        }
        store.put(&last_key, &bytes)?;
    }

    store.put(
        &format!("{}/history.csv", cfg.run_prefix),
        history_csv(&history).as_bytes(),
    )?;
    Ok(FitReport {
        history,
        best_epoch,
        best_val_loss: best_val,
    })
}

fn history_csv(h: &[EpochRecord]) -> String {
    let mut s =
        String::from("epoch,lr,train_loss,train_iou,val_loss,val_iou,val_precision,val_recall\n");
    for r in h {
        s += &format!(
            "{},{},{},{},{},{},{},{}\n",
            r.epoch,
            r.lr,
            r.train_loss,
            r.train_iou,
            r.val_loss,
            r.val_iou,
            r.val_precision,
            r.val_recall
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_data::rng::Rng;
    use mocap_data::{Batch, MemoryStore, TensorF32};

    /// "Model" with four parameters: one constant box predicted in slot 0.
    /// Loss: mean L1 to the target's first slot. Enough to exercise the loop end to end.
    struct ConstantBox {
        w: [f32; 4],
        train_calls: usize,
    }

    #[derive(Debug, thiserror::Error)]
    #[error("toy backend error: {0}")]
    struct ToyError(String);

    impl ConstantBox {
        fn metrics(&self, b: &Batch) -> Option<StepMetrics> {
            let mut loss = 0.0;
            let mut iou = 0.0;
            let mut n = 0;
            for i in 0..b.len() {
                let t = b.boxes.row(i);
                if (t[2] - t[0]) * (t[3] - t[1]) <= 0.0 {
                    continue;
                }
                loss += (0..4).map(|k| (self.w[k] - t[k]).abs()).sum::<f32>() / 4.0;
                iou += mocap_data::BBox::from_array(self.w)
                    .iou(mocap_data::BBox::from_array([t[0], t[1], t[2], t[3]]));
                n += 1;
            }
            (n > 0).then(|| StepMetrics {
                loss: loss / n as f32,
                iou: iou / n as f32,
                samples: n,
            })
        }
    }

    impl TrainBackend for ConstantBox {
        type Error = ToyError;

        fn train_step(&mut self, b: &Batch, lr: f32) -> Result<Option<StepMetrics>, ToyError> {
            self.train_calls += 1;
            let m = self.metrics(b);
            for i in 0..b.len() {
                let t = b.boxes.row(i);
                for (w, t) in self.w.iter_mut().zip(t) {
                    *w += lr * (t - *w).signum() * 0.008;
                }
            }
            Ok(m)
        }

        fn eval_step(&mut self, b: &Batch) -> Result<Option<StepMetrics>, ToyError> {
            Ok(self.metrics(b))
        }

        fn predict(&mut self, images: &TensorF32) -> Result<TensorF32, ToyError> {
            let n = images.shape()[0];
            let mut d = vec![0.0; n * 8];
            for i in 0..n {
                d[i * 8..i * 8 + 4].copy_from_slice(&self.w);
            }
            TensorF32::new(vec![n, 2, 4], d).map_err(|e| ToyError(e.to_string()))
        }

        fn save_state(&self) -> Result<Vec<u8>, ToyError> {
            Ok(self.w.iter().flat_map(|v| v.to_le_bytes()).collect())
        }

        fn load_state(&mut self, bytes: &[u8]) -> Result<(), ToyError> {
            if bytes.len() != 16 {
                return Err(ToyError("bad state".into()));
            }
            for (w, c) in self.w.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *w = f32::from_le_bytes(*c);
            }
            Ok(())
        }
    }

    struct Synthetic(usize);
    impl Dataset for Synthetic {
        type Item = Example;
        fn len(&self) -> usize {
            self.0
        }
        fn get(&self, i: usize) -> Result<Example, DataError> {
            let mut r = Rng::from_parts(&[11, i as u64]);
            let j = |r: &mut Rng| r.range_f32(-0.02, 0.02);
            let b = [
                0.2 + j(&mut r),
                0.2 + j(&mut r),
                0.6 + j(&mut r),
                0.7 + j(&mut r),
            ];
            Ok(Example {
                id: i.to_string(),
                image: TensorF32::zeros(vec![3, 2, 2]),
                boxes: TensorF32::new(vec![2, 4], [b.to_vec(), vec![0.0; 4]].concat())?,
                keypoints: None,
            })
        }
    }

    fn cfg(run: &str) -> FitConfig {
        FitConfig {
            epochs: 12,
            batch_size: 8,
            num_workers: 2,
            lr: 0.5,
            lr_min: 0.01,
            run_prefix: run.into(),
            ..FitConfig::default()
        }
    }

    fn model() -> ConstantBox {
        ConstantBox {
            w: [0.9, 0.9, 1.0, 1.0],
            train_calls: 0,
        }
    }

    #[test]
    fn training_reduces_loss_and_writes_checkpoints() {
        let store = MemoryStore::new();
        let mut m = model();
        let r = fit(&mut m, &Synthetic(64), &Synthetic(16), &store, &cfg("run")).unwrap();
        assert_eq!(r.history.len(), 12);
        let (first, last) = (&r.history[0], r.history.last().unwrap());
        assert!(
            last.val_loss < first.val_loss * 0.5,
            "{} -> {}",
            first.val_loss,
            last.val_loss
        );
        assert!(last.val_iou > 0.8 && last.val_recall > 0.9, "{last:?}");
        assert!(r.best_epoch.is_some());
        assert!(last.lr < first.lr);
        for f in [
            "run/best.ckpt",
            "run/last.ckpt",
            "run/history.csv",
            "run/metrics.csv",
        ] {
            assert!(store.get(f).is_ok(), "{f}");
        }
        assert_eq!(m.train_calls, 12 * 8);
    }

    #[test]
    fn training_is_deterministic() {
        let (mut a, mut b) = (model(), model());
        let ra = fit(
            &mut a,
            &Synthetic(64),
            &Synthetic(16),
            &MemoryStore::new(),
            &cfg("r"),
        )
        .unwrap();
        let rb = fit(
            &mut b,
            &Synthetic(64),
            &Synthetic(16),
            &MemoryStore::new(),
            &cfg("r"),
        )
        .unwrap();
        assert_eq!(ra, rb);
        assert_eq!(a.w, b.w);
    }

    #[test]
    fn resume_continues_where_it_stopped() {
        let store = MemoryStore::new();
        let mut first = model();
        let mut c = cfg("run");
        c.stop_at = Some(5);
        fit(&mut first, &Synthetic(64), &Synthetic(16), &store, &c).unwrap();

        let mut resumed = model();
        c.stop_at = None;
        c.resume = true;
        let r = fit(&mut resumed, &Synthetic(64), &Synthetic(16), &store, &c).unwrap();
        assert_eq!(r.history.first().unwrap().epoch, 5);
        assert_eq!(r.history.len(), 7);

        let mut straight = model();
        let mut c2 = cfg("other");
        c2.epochs = 12;
        fit(
            &mut straight,
            &Synthetic(64),
            &Synthetic(16),
            &MemoryStore::new(),
            &c2,
        )
        .unwrap();
        assert_eq!(resumed.w, straight.w);
    }

    #[test]
    fn the_metrics_log_keeps_the_epochs_of_a_resumed_run() {
        let store = MemoryStore::new();
        let mut c = cfg("run");
        c.stop_at = Some(5);
        fit(&mut model(), &Synthetic(64), &Synthetic(16), &store, &c).unwrap();
        c.stop_at = None;
        c.resume = true;
        fit(&mut model(), &Synthetic(64), &Synthetic(16), &store, &c).unwrap();

        let log = crate::metrics::MetricsLog::new("run");
        let rows = log.read(&store).unwrap();
        let epochs: Vec<u64> = rows
            .iter()
            .filter(|r| r.metric == "val_loss")
            .map(|r| r.epoch)
            .collect();
        assert_eq!(epochs, (0..12).collect::<Vec<_>>());
        // The wide-form `history.csv` only covers the session that wrote it.
        let csv = String::from_utf8(store.get("run/history.csv").unwrap()).unwrap();
        assert_eq!(csv.lines().count(), 1 + 7);
    }

    #[test]
    fn a_run_that_died_mid_epoch_redoes_that_epoch_exactly_once() {
        let store = MemoryStore::new();
        let mut c = cfg("run");
        c.stop_at = Some(5);
        fit(&mut model(), &Synthetic(64), &Synthetic(16), &store, &c).unwrap();

        // Epoch 5 wrote its metrics row and then the process died before the last checkpoint:
        // that checkpoint still says 4, so the resume redoes 5.
        let log = crate::metrics::MetricsLog::new("run");
        log.append(
            &store,
            &crate::metrics::epoch_rows("run", 5, &[("val_loss", 9.0)]),
        )
        .unwrap();
        let last = Checkpoint::decode(&store.get("run/last.ckpt").unwrap()).unwrap();
        assert_eq!(last.epoch, 4);

        c.stop_at = None;
        c.resume = true;
        let r = fit(&mut model(), &Synthetic(64), &Synthetic(16), &store, &c).unwrap();
        assert_eq!(r.history.first().unwrap().epoch, 5);

        let rows = log.read(&store).unwrap();
        let epochs: Vec<u64> = rows
            .iter()
            .filter(|r| r.metric == "val_loss")
            .map(|r| r.epoch)
            .collect();
        assert_eq!(epochs, (0..12).collect::<Vec<_>>());
        // The half-written epoch keeps the value already on disk instead of gaining a second.
        let five: Vec<f32> = rows
            .iter()
            .filter(|r| r.metric == "val_loss" && r.epoch == 5)
            .map(|r| r.value)
            .collect();
        assert_eq!(five, vec![9.0]);
    }

    #[test]
    fn a_resumed_run_whose_best_metric_was_nan_can_pick_a_best_again() {
        let store = MemoryStore::new();
        let mut c = cfg("run");
        c.stop_at = Some(2);
        fit(&mut model(), &Synthetic(64), &Synthetic(16), &store, &c).unwrap();

        // A checkpoint from an epoch with no valid samples carries a NaN best.
        let mut ck = Checkpoint::decode(&store.get("run/last.ckpt").unwrap()).unwrap();
        ck.best_val_loss = f32::NAN;
        store.put("run/last.ckpt", &ck.encode()).unwrap();

        c.stop_at = None;
        c.resume = true;
        let r = fit(&mut model(), &Synthetic(64), &Synthetic(16), &store, &c).unwrap();
        assert!(r.best_epoch.is_some_and(|e| e >= 3), "{:?}", r.best_epoch);
        assert!(r.best_val_loss.is_finite(), "{}", r.best_val_loss);
        assert!(Checkpoint::decode(&store.get("run/best.ckpt").unwrap()).is_ok());
    }

    #[test]
    fn rejects_empty_datasets() {
        let r = fit(
            &mut model(),
            &Synthetic(0),
            &Synthetic(4),
            &MemoryStore::new(),
            &cfg("r"),
        );
        assert!(matches!(r, Err(FitError::EmptyDataset("train"))));
    }
}
