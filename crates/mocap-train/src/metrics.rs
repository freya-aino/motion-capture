//! Experiment tracking to disk: per-epoch metric rows in an [`ObjectStore`].
//!
//! Format: a header line plus one CSV row per *(run, epoch, metric)* triple,
//! `run,epoch,metric,value`. The long shape is deliberate:
//!
//! * a run that gains a metric (the Live gap of [`crate::gap`], a distillation agreement term)
//!   does not change the file's columns, so appending after a resume never has to rewrite
//!   earlier epochs;
//! * it is the shape MLflow's own run history has (`run`, `key`, `step`, `value`). That is
//!   deliberate, and it is **not** a tracking dependency: `TRAIN-4` decided plain metric files
//!   only, and anyone who wants MLflow writes an exporter against the shape documented here —
//!   one row of this file is one `log_metric(key, value, step)` call. Nothing in this crate
//!   speaks to a tracking server, and nothing here will;
//! * it is plain text with no quoting rules: run and metric names may not contain a comma,
//!   a quote or a newline, which is checked on write.
//!
//! Appends are resumable: [`MetricsLog::append`] drops rows already on disk, so re-running an
//! epoch after a resume neither duplicates it nor loses the epochs before it. A final row cut
//! short by a crash (no trailing newline, or too few fields) is dropped on read and may be
//! written again.

use mocap_data::{DataError, ObjectStore};

/// First line of a metrics file.
pub const HEADER: &str = "run,epoch,metric,value";

#[derive(Debug, thiserror::Error)]
pub enum MetricsError {
    #[error("data error: {0}")]
    Data(#[from] DataError),
    #[error("field `{0}` may not contain a comma, a quote or a newline")]
    BadField(String),
}

/// One metric of one epoch of one run.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricRow {
    pub run: String,
    pub epoch: u64,
    pub metric: String,
    pub value: f32,
}

impl MetricRow {
    pub fn new(
        run: impl Into<String>,
        epoch: u64,
        metric: impl Into<String>,
        value: f32,
    ) -> MetricRow {
        MetricRow {
            run: run.into(),
            epoch,
            metric: metric.into(),
            value,
        }
    }

    fn encode(&self) -> Result<String, MetricsError> {
        for f in [&self.run, &self.metric] {
            if f.contains([',', '"', '\n', '\r']) {
                return Err(MetricsError::BadField(f.clone()));
            }
        }
        Ok(format!(
            "{},{},{},{}\n",
            self.run, self.epoch, self.metric, self.value
        ))
    }

    /// `None` for a line that is not a complete, parsable row.
    fn decode(line: &str) -> Option<MetricRow> {
        let mut f = line.split(',');
        let (run, epoch, metric, value) = (f.next()?, f.next()?, f.next()?, f.next()?);
        if f.next().is_some() || run.is_empty() || metric.is_empty() {
            return None;
        }
        Some(MetricRow {
            run: run.into(),
            epoch: epoch.parse().ok()?,
            metric: metric.into(),
            value: value.parse().ok()?,
        })
    }

    /// Identity for resume: writing the same metric of the same epoch twice is a no-op.
    fn id(&self) -> (&str, u64, &str) {
        (&self.run, self.epoch, &self.metric)
    }
}

/// All metrics of one epoch of one run, in the order given.
pub fn epoch_rows(run: &str, epoch: u64, metrics: &[(&str, f32)]) -> Vec<MetricRow> {
    metrics
        .iter()
        .map(|(k, v)| MetricRow::new(run, epoch, *k, *v))
        .collect()
}

/// The metrics file of a run directory (`<run_prefix>/metrics.csv`).
#[derive(Clone, Debug)]
pub struct MetricsLog {
    pub key: String,
}

impl MetricsLog {
    pub fn new(run_prefix: &str) -> MetricsLog {
        MetricsLog {
            key: format!("{run_prefix}/metrics.csv"),
        }
    }

    /// Rows on disk, oldest first. A missing file reads as no rows; a truncated final row and
    /// any unparsable line are dropped.
    pub fn read(&self, store: &dyn ObjectStore) -> Result<Vec<MetricRow>, MetricsError> {
        let bytes = match store.get(&self.key) {
            Ok(b) => b,
            Err(DataError::NotFound(_)) => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let text = String::from_utf8_lossy(&bytes);
        // A row the writer did not finish has no terminating newline; it is not a row yet.
        let complete = match text.rfind('\n') {
            Some(i) => &text[..=i],
            None => return Ok(Vec::new()),
        };
        Ok(complete
            .lines()
            .filter(|l| *l != HEADER)
            .filter_map(MetricRow::decode)
            .collect())
    }

    /// Appends the rows that are not on disk yet and returns how many were written.
    pub fn append(
        &self,
        store: &dyn ObjectStore,
        rows: &[MetricRow],
    ) -> Result<usize, MetricsError> {
        let existing = self.read(store)?;
        let mut text = String::from(HEADER) + "\n";
        for r in &existing {
            text += &r.encode()?;
        }
        let mut written = 0;
        for r in rows {
            if existing.iter().any(|e| e.id() == r.id()) {
                continue;
            }
            text += &r.encode()?;
            written += 1;
        }
        store.put(&self.key, text.as_bytes())?;
        Ok(written)
    }

    /// Highest epoch recorded for `run`, to decide where a resumed run continues.
    pub fn last_epoch(
        &self,
        store: &dyn ObjectStore,
        run: &str,
    ) -> Result<Option<u64>, MetricsError> {
        Ok(self
            .read(store)?
            .iter()
            .filter(|r| r.run == run)
            .map(|r| r.epoch)
            .max())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_data::MemoryStore;

    fn rows(run: &str, epochs: std::ops::Range<u64>) -> Vec<MetricRow> {
        epochs
            .flat_map(|e| epoch_rows(run, e, &[("val_loss", e as f32), ("val_iou", 0.5)]))
            .collect()
    }

    #[test]
    fn rows_round_trip_through_the_store() {
        let store = MemoryStore::new();
        let log = MetricsLog::new("runs/a");
        let r = rows("a", 0..3);
        assert_eq!(log.append(&store, &r).unwrap(), 6);
        assert_eq!(log.read(&store).unwrap(), r);
        assert_eq!(log.last_epoch(&store, "a").unwrap(), Some(2));
        assert_eq!(log.last_epoch(&store, "other").unwrap(), None);
    }

    #[test]
    fn a_missing_file_reads_as_no_rows() {
        assert!(
            MetricsLog::new("runs/none")
                .read(&MemoryStore::new())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn appending_after_a_resume_neither_duplicates_nor_loses_epochs() {
        let store = MemoryStore::new();
        let log = MetricsLog::new("runs/a");
        log.append(&store, &rows("a", 0..3)).unwrap();
        // The resumed run re-reports epoch 2 (the epoch its checkpoint holds) and goes to 4.
        assert_eq!(log.append(&store, &rows("a", 2..5)).unwrap(), 4);
        let all = log.read(&store).unwrap();
        assert_eq!(all, rows("a", 0..5));
        assert_eq!(all.iter().filter(|r| r.epoch == 2).count(), 2);
    }

    #[test]
    fn runs_in_one_file_do_not_shadow_each_other() {
        let store = MemoryStore::new();
        let log = MetricsLog::new("runs/shared");
        log.append(&store, &rows("a", 0..2)).unwrap();
        assert_eq!(log.append(&store, &rows("b", 0..2)).unwrap(), 4);
        assert_eq!(log.read(&store).unwrap().len(), 8);
        assert_eq!(log.last_epoch(&store, "b").unwrap(), Some(1));
    }

    #[test]
    fn a_partially_written_final_row_is_dropped_and_can_be_rewritten() {
        let store = MemoryStore::new();
        let log = MetricsLog::new("runs/a");
        log.append(&store, &rows("a", 0..2)).unwrap();
        let mut bytes = store.get(&log.key).unwrap();
        bytes.extend_from_slice(b"a,2,val_los");
        store.put(&log.key, &bytes).unwrap();

        assert_eq!(log.read(&store).unwrap(), rows("a", 0..2));
        assert_eq!(log.append(&store, &rows("a", 2..3)).unwrap(), 2);
        assert_eq!(log.read(&store).unwrap(), rows("a", 0..3));
    }

    #[test]
    fn non_finite_values_survive_the_round_trip() {
        let store = MemoryStore::new();
        let log = MetricsLog::new("runs/a");
        let r = epoch_rows("a", 0, &[("val_loss", f32::NAN), ("lr", f32::INFINITY)]);
        log.append(&store, &r).unwrap();
        let back = log.read(&store).unwrap();
        assert!(back[0].value.is_nan());
        assert_eq!(back[1].value, f32::INFINITY);
    }

    #[test]
    fn commas_in_names_are_rejected_rather_than_corrupting_the_file() {
        let log = MetricsLog::new("runs/a");
        let bad = vec![MetricRow::new("a,b", 0, "val_loss", 1.0)];
        assert!(matches!(
            log.append(&MemoryStore::new(), &bad),
            Err(MetricsError::BadField(_))
        ));
    }
}
