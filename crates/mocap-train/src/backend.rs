use mocap_data::{Batch, TensorF32};

/// Metrics of one step, averaged over the samples that contributed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepMetrics {
    pub loss: f32,
    /// Mean IoU of valid predicted/target box pairs.
    pub iou: f32,
    /// Number of samples that contributed (weights epoch averages).
    pub samples: usize,
}

/// The seam between this project and a DL framework. A new framework (Burn, candle, …) is
/// supported by implementing this trait once; datasets, loops and checkpoints are untouched.
pub trait TrainBackend {
    type Error: std::error::Error + Send + Sync + 'static;

    /// One optimisation step at learning rate `lr`. `None` means the batch had nothing to
    /// learn from (e.g. no valid boxes) and was skipped.
    fn train_step(&mut self, batch: &Batch, lr: f32) -> Result<Option<StepMetrics>, Self::Error>;

    /// Loss/metrics without updating parameters.
    fn eval_step(&mut self, batch: &Batch) -> Result<Option<StepMetrics>, Self::Error>;

    /// Final-stage box predictions for `images` `[N, 3, H, W]` as `[N, M, 4]` normalised xyxy.
    fn predict(&mut self, images: &TensorF32) -> Result<TensorF32, Self::Error>;

    /// Serialise all state needed to resume (weights, optimiser and loss buffers).
    fn save_state(&self) -> Result<Vec<u8>, Self::Error>;
    fn load_state(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
}
