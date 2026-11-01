//! `mocap train <run.toml>`: face-box detector training on WIDER Face (milestone M1).
//!
//! Wires config -> object store -> dataset -> split -> preprocessing -> Burn backend -> `fit`.
//! Swapping the DL framework only changes the `BurnTrainer` construction below.

use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_core::config::Config;
use mocap_data::augment::Augment;
use mocap_data::dataset::split_indices;
use mocap_data::transform::{Preprocess, Preprocessed};
use mocap_data::wider_face::WiderFace;
use mocap_data::{Dataset, LocalStore, ObjectStore, Subset};
use mocap_train::fit::{FitConfig, fit};
use mocap_train::loss::IouKind;
use mocap_vision::config::ModelConfig;
use serde::Deserialize;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunSpec {
    /// Base config providing dataset roots and the checkpoint directory.
    pub data_config: PathBuf,
    #[serde(default = "default_dataset")]
    pub dataset: String,
    pub run_name: String,
    /// `flex` (CPU) or `wgpu` (GPU; requires building with `--features wgpu`).
    #[serde(default = "default_device")]
    pub device: String,
    #[serde(default)]
    pub seed: u64,
    #[serde(default = "default_max_faces")]
    pub max_faces: usize,
    #[serde(default = "default_train_fraction")]
    pub train_fraction: f32,
    #[serde(default = "default_true")]
    pub augment: bool,
    #[serde(default = "default_depth")]
    pub backbone_depth: usize,
    #[serde(default = "default_loss")]
    pub loss: String,
    #[serde(default = "default_epochs")]
    pub epochs: u64,
    #[serde(default = "default_batch")]
    pub batch_size: usize,
    #[serde(default = "default_workers")]
    pub num_workers: usize,
    #[serde(default = "default_lr")]
    pub lr: f32,
    #[serde(default = "default_lr_min")]
    pub lr_min: f32,
    #[serde(default)]
    pub resume: bool,
    /// Model layout; defaults to the legacy prototype (224x224 input).
    #[serde(default = "ModelConfig::prototype")]
    pub model: ModelConfig,
}

fn default_dataset() -> String {
    "wider_face".into()
}
fn default_device() -> String {
    "flex".into()
}
fn default_max_faces() -> usize {
    5
}
fn default_train_fraction() -> f32 {
    0.8
}
fn default_true() -> bool {
    true
}
fn default_depth() -> usize {
    1
}
fn default_loss() -> String {
    "EIoU".into()
}
fn default_epochs() -> u64 {
    50
}
fn default_batch() -> usize {
    64
}
fn default_workers() -> usize {
    2
}
fn default_lr() -> f32 {
    0.1
}
fn default_lr_min() -> f32 {
    1e-5
}

fn parse_loss(s: &str) -> Result<IouKind, String> {
    Ok(match s {
        "IoU" => IouKind::IoU,
        "WIoU" => IouKind::WIoU,
        "EIoU" => IouKind::EIoU,
        "GIoU" => IouKind::GIoU,
        "DIoU" => IouKind::DIoU,
        "CIoU" => IouKind::CIoU,
        other => {
            return Err(format!(
                "unsupported loss '{other}' (IoU, WIoU, EIoU, GIoU, DIoU, CIoU)"
            ));
        }
    })
}

fn device(name: &str) -> Result<burn::tensor::Device, String> {
    match name {
        "flex" => Ok(burn::tensor::Device::flex()),
        #[cfg(feature = "wgpu")]
        "wgpu" => Ok(burn::tensor::Device::wgpu(
            burn::tensor::DeviceKind::DiscreteGpu(0),
        )),
        #[cfg(not(feature = "wgpu"))]
        "wgpu" => Err("this binary was built without the `wgpu` feature".into()),
        other => Err(format!("unknown device '{other}' (flex, wgpu)")),
    }
}

pub fn run(spec_path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let spec: RunSpec = toml::from_str(&std::fs::read_to_string(spec_path)?)?;
    spec.model.validate()?;
    let base = Config::load(&spec.data_config)?;
    let kind = parse_loss(&spec.loss)?;
    let size = spec.model.input_size as u32;

    // Dataset storage. Local directory today; an S3-compatible store plugs in here
    // by implementing `ObjectStore`.
    let data_store: Arc<dyn ObjectStore> =
        Arc::new(LocalStore::new(base.dataset_root(&spec.dataset)?));
    let wider = WiderFace::open(data_store, "", spec.max_faces)?;
    tracing::info!(samples = wider.len(), "dataset indexed");

    let pre = Preprocess {
        image_size: (size, size),
        max_boxes: spec.max_faces,
    };
    let mut full = Preprocessed::new(wider, pre);
    if spec.augment {
        full = full.with_augment(
            Augment {
                hflip_prob: 0.5,
                brightness: 0.1,
                contrast: 0.1,
            },
            spec.seed,
        );
    }
    let parts = split_indices(
        full.len(),
        &[spec.train_fraction, 1.0 - spec.train_fraction],
        spec.seed,
    );
    let (train, val) = (
        Subset::new(&full, parts[0].clone()),
        Subset::new(&full, parts[1].clone()),
    );
    tracing::info!(train = train.len(), val = val.len(), "split");

    let mut tcfg = TrainerConfig::new(spec.model.head.clone());
    tcfg.backbone_depth = spec.backbone_depth;
    tcfg.loss = kind;
    tcfg.seed = spec.seed;
    let mut backend = BurnTrainer::new(tcfg, device(&spec.device)?);

    let ckpt_store = LocalStore::new(&base.checkpoints_dir);
    let cfg = FitConfig {
        epochs: spec.epochs,
        batch_size: spec.batch_size,
        num_workers: spec.num_workers,
        seed: spec.seed,
        lr: spec.lr,
        lr_min: spec.lr_min,
        run_prefix: spec.run_name.clone(),
        resume: spec.resume,
        ..FitConfig::default()
    };
    let report = fit(&mut backend, &train, &val, &ckpt_store, &cfg)?;
    for e in &report.history {
        println!(
            "epoch {:>3}  lr {:.5}  train {:.4}  val {:.4}  val_iou {:.3}  P {:.3}  R {:.3}",
            e.epoch, e.lr, e.train_loss, e.val_loss, e.val_iou, e.val_precision, e.val_recall
        );
    }
    println!(
        "best epoch {:?}, val loss {:.4}",
        report.best_epoch, report.best_val_loss
    );
    Ok(())
}
