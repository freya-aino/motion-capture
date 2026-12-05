//! `mocap train <run.toml>` and `mocap eval <run.toml>`: face-box detector training and
//! evaluation on WIDER Face (milestone M1).
//!
//! Wires config -> object store -> dataset -> split -> preprocessing -> Burn backend -> `fit`.
//! Swapping the DL framework only changes the `BurnTrainer` construction below.

use mocap_burn::convnext::ConvNextConfig;
use mocap_burn::model::{BackboneSpec, BoxParam};
use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_core::config::Config;
use mocap_data::WeightMap;
use mocap_data::augment::Augment;
use mocap_data::batch::DataLoader;
use mocap_data::dataset::split_indices;
use mocap_data::transform::{Preprocess, Preprocessed};
use mocap_data::wider_face::WiderFace;
use mocap_data::{Dataset, LocalStore, ObjectStore, Subset};
use mocap_train::backend::TrainBackend;
use mocap_train::checkpoint::Checkpoint;
use mocap_train::eval::{DetectionMetrics, evaluate_batch};
use mocap_train::export::{Export, ExportMeta, Precision, Tier};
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
    /// C2f depth of the `yolo` backbone.
    #[serde(default = "default_depth")]
    pub backbone_depth: usize,
    /// Load `<models_dir>/<backbone>.safetensors` (from `tools/export_timm.py`) for a
    /// `convnextv2_*` backbone; false trains it from random initialisation.
    #[serde(default = "default_true")]
    pub pretrained: bool,
    #[serde(default = "default_loss")]
    pub loss: String,
    /// SAM radius (legacy 0.4); absent or 0 trains with plain SGD.
    #[serde(default)]
    pub sam_rho: f32,
    #[serde(default = "default_true")]
    pub sam_adaptive: bool,
    /// `center_size` (sigmoid, default) or `raw` (legacy head output).
    #[serde(default = "default_box_param")]
    pub box_param: String,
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
fn default_box_param() -> String {
    "center_size".into()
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

/// Backbone choice from `model.backbone` (`yolo` or a timm `convnextv2_*` name) and whether it
/// starts frozen (pretrained and not `model.finetune`).
fn backbone_spec(spec: &RunSpec, base: &Config) -> Result<(BackboneSpec, bool), String> {
    let name = spec.model.backbone.split('.').next().unwrap_or_default();
    let cfg = match name {
        "yolo" => {
            let depth = spec.backbone_depth;
            return Ok((BackboneSpec::Yolo { depth }, false));
        }
        "convnextv2_atto" => ConvNextConfig::atto(),
        "convnextv2_femto" => ConvNextConfig::femto(),
        other => {
            return Err(format!(
                "unknown backbone `{other}` (yolo, convnextv2_atto, convnextv2_femto)"
            ));
        }
    };
    if !spec.pretrained {
        return Ok((
            BackboneSpec::ConvNext {
                cfg,
                pretrained: None,
            },
            false,
        ));
    }
    let path = base.models_dir.join(format!("{name}.safetensors"));
    let bytes = std::fs::read(&path).map_err(|e| {
        format!(
            "pretrained weights {} not readable ({e}); export them with tools/export_timm.py or set `pretrained = false`",
            path.display()
        )
    })?;
    let weights = WeightMap::from_safetensors(&bytes).map_err(|e| e.to_string())?;
    Ok((
        BackboneSpec::ConvNext {
            cfg,
            pretrained: Some(weights),
        },
        !spec.model.finetune,
    ))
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

fn device(name: &str) -> Result<mocap_nn::burn::tensor::Device, String> {
    match name {
        "flex" => Ok(mocap_nn::burn::tensor::Device::flex()),
        #[cfg(feature = "wgpu")]
        "wgpu" => Ok(mocap_nn::burn::tensor::Device::wgpu(
            mocap_nn::burn::tensor::DeviceKind::DiscreteGpu(0),
        )),
        #[cfg(not(feature = "wgpu"))]
        "wgpu" => Err("this binary was built without the `wgpu` feature".into()),
        other => Err(format!("unknown device '{other}' (flex, wgpu)")),
    }
}

/// Everything a run needs: the preprocessed dataset, its train/validation split and the backend.
struct Prepared {
    spec: RunSpec,
    base: Config,
    full: Preprocessed<WiderFace>,
    parts: Vec<Vec<usize>>,
    backend: BurnTrainer,
}

fn prepare(spec_path: &std::path::Path) -> Result<Prepared, Box<dyn std::error::Error>> {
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

    let mut tcfg = TrainerConfig::new(spec.model.head.clone());
    let (backbone, frozen) = backbone_spec(&spec, &base)?;
    tcfg.backbone = backbone;
    tcfg.freeze_backbone = frozen;
    tcfg.loss = kind;
    tcfg.sam_rho = (spec.sam_rho > 0.0).then_some(spec.sam_rho);
    tcfg.sam_adaptive = spec.sam_adaptive;
    tcfg.box_param = match spec.box_param.as_str() {
        "center_size" => BoxParam::CenterSize,
        "raw" => BoxParam::Raw,
        other => return Err(format!("unknown box_param `{other}` (center_size | raw)").into()),
    };
    tcfg.seed = spec.seed;
    let backend = BurnTrainer::new(tcfg, device(&spec.device)?)?;
    Ok(Prepared {
        spec,
        base,
        full,
        parts,
        backend,
    })
}

pub fn run(spec_path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    let Prepared {
        spec,
        base,
        full,
        parts,
        mut backend,
    } = prepare(spec_path)?;
    let (train, val) = (
        Subset::new(&full, parts[0].clone()),
        Subset::new(&full, parts[1].clone()),
    );
    tracing::info!(train = train.len(), val = val.len(), "split");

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

/// `mocap eval <run.toml> [--checkpoint best|last]`: validation metrics of a trained run.
pub fn eval(spec_path: &std::path::Path, which: &str) -> Result<(), Box<dyn std::error::Error>> {
    let Prepared {
        spec,
        base,
        full,
        parts,
        mut backend,
    } = prepare(spec_path)?;
    let key = format!("{}/{which}.ckpt", spec.run_name);
    let store = LocalStore::new(&base.checkpoints_dir);
    let ck = Checkpoint::decode(
        &store
            .get(&key)
            .map_err(|e| format!("checkpoint {key}: {e}"))?,
    )?;
    backend.load_state(&ck.state)?;
    let val = Subset::new(&full, parts[1].clone());
    let mut loader = DataLoader::new(&val, spec.batch_size);
    loader.num_workers = spec.num_workers;
    let (mut loss, mut iou, mut n) = (0.0f64, 0.0f64, 0usize);
    let mut det = DetectionMetrics::default();
    for batch in loader.epoch(0) {
        let batch = batch?;
        if let Some(m) = backend.eval_step(&batch)? {
            loss += m.loss as f64 * m.samples as f64;
            iou += m.iou as f64 * m.samples as f64;
            n += m.samples;
        }
        let pred = backend.predict(&batch.images)?;
        det.merge(evaluate_batch(&pred, &batch.boxes, 0.5));
    }
    let n = n.max(1) as f64;
    println!(
        "{key} (epoch {}): val loss {:.4}  iou {:.3}  precision {:.3}  recall {:.3}  f1 {:.3}  matched iou {:.3}  ({} samples)",
        ck.epoch,
        loss / n,
        iou / n,
        det.precision(),
        det.recall(),
        det.f1(),
        det.mean_matched_iou(),
        val.len()
    );
    Ok(())
}

/// `mocap export <run.toml> --out <path>`: writes the inference artefact for a trained run.
///
/// The artefact format, its metadata and the validity checks live in [`mocap_train::export`];
/// this is the wiring from a run spec to a file on disk.
///
/// **What this export is not.** The payload is the checkpoint's state as the training backend
/// reads it back, because that is the whole of what [`TrainBackend`] offers today. Nothing has
/// folded the multi-branch training blocks into plain convolutions and nothing has quantised
/// anything, so the metadata says so: `fused = false`, `precision = f32`. A Live artefact must be
/// folded (`mocap-burn`'s SPEC owns the folding, and `Export::validate` refuses an unfolded Live
/// export), so `--mode live` is refused here rather than mislabelled: it needs
/// `BurnTrainer::export_weights() -> FoldedWeights` in `mocap-burn` first.
pub fn export(
    spec_path: &std::path::Path,
    which: &str,
    tier: Tier,
    lookahead: usize,
    out: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    // Refused before the dataset is opened: an unfoldable tier is a property of the request.
    export_is_possible(tier, lookahead)?;
    let Prepared {
        spec,
        base,
        mut backend,
        ..
    } = prepare(spec_path)?;
    let key = format!("{}/{which}.ckpt", spec.run_name);
    let store = LocalStore::new(&base.checkpoints_dir);
    let ck = Checkpoint::decode(
        &store
            .get(&key)
            .map_err(|e| format!("checkpoint {key}: {e}"))?,
    )?;
    // Round-tripping the state through the backend is the one check available here that the
    // checkpoint actually fits the model this run spec describes.
    backend.load_state(&ck.state)?;
    let weights = backend.save_state()?;
    let size = spec.model.input_size;
    let meta = ExportMeta {
        model: spec.run_name.clone(),
        backbone: spec.model.backbone.clone(),
        tier,
        precision: Precision::F32,
        epoch: 0,
        input: [1, 3, size, size],
        max_boxes: spec.max_faces,
        box_param: spec.box_param.clone(),
        fused: false,
        lookahead,
    }
    .at_checkpoint(&ck);
    let path = destination(out, &meta);
    let bytes = Export::new(meta, weights)?.encode()?;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&path, &bytes)?;
    println!(
        "exported {key} (epoch {}) to {} ({} bytes, unfused f32)",
        ck.epoch,
        path.display(),
        bytes.len()
    );
    Ok(())
}

/// Whether this crate can produce the requested artefact at all.
///
/// Separated out so the refusal is testable without a dataset, a config or a checkpoint.
fn export_is_possible(tier: Tier, lookahead: usize) -> Result<(), String> {
    match tier {
        Tier::Live => Err(
            "a Live export must have its multi-branch blocks folded into plain convolutions, \
             and nothing here can fold them: that needs `BurnTrainer::export_weights()` in \
             mocap-burn (its SPEC owns re-parameterisation). Export `--mode transfer` instead."
                .into(),
        ),
        // `ExportMeta::lookahead` describes a causal, frame-wise Live model. Transfer sees the
        // whole clip, so a lookahead there is a sign the mode is wrong, not a tunable.
        Tier::Transfer if lookahead != 0 => Err(format!(
            "--lookahead {lookahead} is meaningless for a Transfer export, which sees the whole \
             clip; lookahead belongs to `--mode live`"
        )),
        Tier::Transfer => Ok(()),
    }
}

/// `--out` may name a file or a directory; a directory gets the conventional file name.
fn destination(out: &std::path::Path, meta: &ExportMeta) -> PathBuf {
    if out.is_dir() {
        out.join(meta.file_name())
    } else {
        out.to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_live_export_is_refused_until_mocap_burn_can_fold() {
        let e = export_is_possible(Tier::Live, 0).expect_err("live needs folding");
        assert!(e.contains("export_weights"), "{e}");
        assert!(e.contains("fold"), "{e}");
    }

    #[test]
    fn a_transfer_export_rejects_a_lookahead() {
        export_is_possible(Tier::Transfer, 0).expect("no lookahead is the transfer case");
        let e = export_is_possible(Tier::Transfer, 2).expect_err("transfer has no lookahead");
        assert!(e.contains("whole clip"), "{e}");
    }

    #[test]
    fn a_directory_destination_takes_the_conventional_file_name() {
        let meta = ExportMeta {
            model: "face-detector".into(),
            backbone: "yolo".into(),
            tier: Tier::Transfer,
            precision: Precision::F32,
            epoch: 7,
            input: [1, 3, 224, 224],
            max_boxes: 5,
            box_param: "center_size".into(),
            fused: false,
            lookahead: 0,
        };
        assert_eq!(meta.file_name(), "face-detector.transfer-f32.mexp");
        let dir = std::env::temp_dir();
        assert_eq!(destination(&dir, &meta), dir.join(meta.file_name()));
        let file = dir.join("explicit.mexp");
        assert_eq!(destination(&file, &meta), file);
    }
}
