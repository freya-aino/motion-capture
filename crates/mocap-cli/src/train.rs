//! `mocap train <run.toml>` and `mocap eval <run.toml>`: face-box detector training and
//! evaluation on WIDER Face (milestone M1).
//!
//! Wires config -> object store -> dataset -> split -> preprocessing -> Burn backend -> `fit`.
//! Swapping the DL framework only changes the `BurnTrainer` construction below.

use mocap_burn::convnext::ConvNextConfig;
use mocap_burn::fold::{FoldedWeights, Role, WeightDtype};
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
/// this is the wiring from a run spec to a file on disk. The folding and the quantisation live
/// in [`mocap_burn::fold`]. This crate is the only one that may depend on both, which is why the
/// seam is here: `mocap-train` must never name `burn`, so the payload cannot be produced there.
///
/// **What the payload is, per mode.** A Live artefact goes to an engine, so its payload is
/// [`BurnTrainer::export_weights`] — the re-parameterised, inference-only parameter set — at the
/// precision `--precision` asked for. A Transfer artefact is the checkpoint's state round-tripped
/// through the training backend, because [`TrainBackend`] offers nothing else and a Transfer
/// artefact is not required to be fused; it is therefore `fused = false, precision = f32` and any
/// other precision is refused rather than written as a label the payload does not carry.
///
/// **The metadata does not flatter the payload.** `fused` is set from what folding actually
/// re-parameterised, and `precision` is read back off the payload's own manifest before the
/// envelope is built, so a disagreement refuses the export instead of writing the file.
pub fn export(
    spec_path: &std::path::Path,
    which: &str,
    tier: Tier,
    lookahead: usize,
    precision: Precision,
    out: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    // Refused before the dataset is opened: these are properties of the request alone.
    export_request_is_possible(tier, lookahead, precision)?;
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
    // Loading the state is also the one check available here that the checkpoint actually fits
    // the model this run spec describes.
    backend.load_state(&ck.state)?;
    let (weights, fused) = payload(&backend, tier, precision)?;
    let size = spec.model.input_size;
    let meta = ExportMeta {
        model: spec.run_name.clone(),
        backbone: spec.model.backbone.clone(),
        tier,
        precision,
        epoch: 0,
        input: [1, 3, size, size],
        max_boxes: spec.max_faces,
        box_param: spec.box_param.clone(),
        fused,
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
        "exported {key} (epoch {}) to {} ({} bytes, {} {})",
        ck.epoch,
        path.display(),
        bytes.len(),
        if fused { "fused" } else { "unfused" },
        precision.as_str()
    );
    Ok(())
}

/// The payload for a tier, and whether it may be declared `fused`.
///
/// Live folds; Transfer round-trips the training state. The precision is honoured by
/// construction and then verified against the bytes that were actually written, because the
/// whole point of this seam is that `precision = int8` in a header means the payload is int8.
fn payload(
    backend: &BurnTrainer,
    tier: Tier,
    precision: Precision,
) -> Result<(Vec<u8>, bool), Box<dyn std::error::Error>> {
    if tier == Tier::Transfer {
        return Ok((backend.save_state()?, false));
    }
    let folded = backend.export_weights();
    // A `fused` claim has to be true of this model, not of folding in general: a model with no
    // foldable structure yields the training parameters verbatim.
    if !fusion_claim_holds(&folded) {
        return Err(Box::new(Unavailable(
            "nothing in this model could be re-parameterised: it has no convolution/BatchNorm \
             pair and no multi-branch block that folds (mocap-burn's `fold`), so a Live \
             artefact from it would be the training parameters verbatim and \
             `fused = true` would claim work nothing did. A re-parameterisable Live student is \
             what brings it; export `--mode transfer`, or train with the `yolo` backbone."
                .into(),
        )));
    }
    let wanted = weight_dtype(precision);
    let quantised = folded.quantise(wanted);
    let bytes = quantised.into_bytes();
    // Read back rather than trust: the header is about to assert this dtype.
    let written = FoldedWeights::from_bytes(&bytes)?;
    if written.dtype() != wanted {
        return Err(format!(
            "the folded payload reads back as {} but `--precision {}` was asked for; refusing \
             to write a mislabelled artefact",
            written.dtype().as_str(),
            precision.as_str()
        )
        .into());
    }
    Ok((bytes, true))
}

/// Whether folding re-parameterised anything at all. `Role::AsTrained` tensors are carried
/// verbatim, so an artefact of nothing but those has been folded in name only.
fn fusion_claim_holds(folded: &FoldedWeights) -> bool {
    folded.count(Role::FoldedConv) + folded.count(Role::FoldedAffine) > 0
}

fn weight_dtype(precision: Precision) -> WeightDtype {
    match precision {
        Precision::F32 => WeightDtype::F32,
        Precision::F16 => WeightDtype::F16,
        Precision::Int8 => WeightDtype::Int8,
    }
}

/// An export the workspace cannot produce yet, as opposed to a bad request. The CLI maps it to
/// the exit code it reserves for declared-but-unavailable work, so that the one artefact that
/// genuinely cannot be folded is still refused with an exit code a script can tell apart —
/// which is what `--mode live` as a whole did before folding landed.
#[derive(Debug)]
pub struct Unavailable(pub String);

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unavailable {}

/// Whether the requested artefact is coherent at all, decidable from the request alone.
///
/// Separated out so the refusals are testable without a dataset, a config or a checkpoint.
fn export_request_is_possible(
    tier: Tier,
    lookahead: usize,
    precision: Precision,
) -> Result<(), String> {
    match tier {
        // `ExportMeta::lookahead` describes a causal, frame-wise Live model. Transfer sees the
        // whole clip, so a lookahead there is a sign the mode is wrong, not a tunable.
        Tier::Transfer if lookahead != 0 => Err(format!(
            "--lookahead {lookahead} is meaningless for a Transfer export, which sees the whole \
             clip; lookahead belongs to `--mode live`"
        )),
        // Quantisation is part of producing inference weights, and only the Live path produces
        // them: the Transfer payload is the training state as the backend writes it.
        Tier::Transfer if precision != Precision::F32 => Err(format!(
            "--precision {} is only available for `--mode live`: a Transfer export carries the \
             checkpoint's training state, which nothing folds or quantises, so it can only be \
             labelled f32",
            precision.as_str()
        )),
        Tier::Transfer | Tier::Live => Ok(()),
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
    use mocap_burn::convnext::ConvNextV2;
    use mocap_nn::burn::tensor::Device;
    use mocap_vision::config::HeadConfig;

    /// 160 is the smallest input this head takes: the deepest map is 5x5 and `input_length` is
    /// 25 (mocap-burn's `tests/fold.rs` uses the same figure for the same reason).
    const SIZE: usize = 160;

    fn head() -> HeadConfig {
        HeadConfig {
            input_dims: 32,
            input_length: 25,
            output_dims: 4,
            output_length: 3,
            num_heads: 2,
        }
    }

    /// The default backbone is `yolo`, whose `ConvBlock`s are what folding re-parameterises.
    fn trainer() -> BurnTrainer {
        BurnTrainer::new(TrainerConfig::new(head()), Device::flex()).expect("a valid trainer")
    }

    fn live_meta(precision: Precision) -> ExportMeta {
        ExportMeta {
            model: "face-detector".into(),
            backbone: "yolo".into(),
            tier: Tier::Live,
            precision,
            epoch: 7,
            input: [1, 3, SIZE, SIZE],
            max_boxes: head().output_length,
            box_param: "center_size".into(),
            fused: true,
            lookahead: 2,
        }
    }

    /// `CLI-1`'s acceptance criterion: a Live artefact the envelope accepts, at every precision
    /// the command offers, written to disk and read back as what was written.
    #[test]
    fn a_live_artefact_round_trips_through_a_file_at_every_precision() {
        let t = trainer();
        let dir = std::env::temp_dir().join(format!("mocap-export-{}", std::process::id()));
        // `destination` reads the destination's kind off the filesystem, so the directory has
        // to exist before it is asked.
        std::fs::create_dir_all(&dir).expect("a writable temp directory");
        let mut sizes = Vec::new();
        for precision in [Precision::F32, Precision::F16, Precision::Int8] {
            let (weights, fused) =
                payload(&t, Tier::Live, precision).expect("the yolo backbone folds");
            assert!(fused, "{}", precision.as_str());
            let meta = live_meta(precision);
            let e = Export::new(meta.clone(), weights).expect("a valid Live artefact");
            let path = destination(&dir, &e.meta);
            std::fs::write(&path, e.encode().expect("an encodable artefact")).expect("a write");

            let read = Export::decode(&std::fs::read(&path).expect("a read")).expect("a decode");
            assert_eq!(read.meta, meta, "{}", precision.as_str());
            assert_eq!(read.weights, e.weights, "{}", precision.as_str());
            read.validate()
                .expect("the artefact that was written is valid");
            assert_eq!(
                path.file_name().and_then(|n| n.to_str()),
                Some(meta.file_name().as_str())
            );
            sizes.push(e.weights.len());
            std::fs::remove_file(&path).expect("a cleanup");
        }
        std::fs::remove_dir(&dir).expect("a cleanup");
        // The precision label is not decoration: a narrower dtype writes a smaller payload.
        assert!(sizes[0] > sizes[1] && sizes[1] > sizes[2], "{sizes:?}");
    }

    /// Transfer is unchanged: the training state as the backend writes it, unfused and f32.
    #[test]
    fn a_transfer_payload_is_the_unfused_training_state() {
        let t = trainer();
        let (weights, fused) =
            payload(&t, Tier::Transfer, Precision::F32).expect("the transfer payload");
        assert!(!fused);
        assert_eq!(weights, t.save_state().expect("the training state"));
    }

    #[test]
    fn a_transfer_export_rejects_a_lookahead() {
        export_request_is_possible(Tier::Transfer, 0, Precision::F32)
            .expect("no lookahead is the transfer case");
        let e = export_request_is_possible(Tier::Transfer, 2, Precision::F32)
            .expect_err("transfer has no lookahead");
        assert!(e.contains("whole clip"), "{e}");
    }

    /// Quantisation is part of producing inference weights, which only the Live path does, so
    /// the combination is named rather than written as a label the payload does not carry.
    #[test]
    fn a_transfer_export_rejects_a_quantised_precision() {
        for precision in [Precision::F16, Precision::Int8] {
            let e = export_request_is_possible(Tier::Transfer, 0, precision)
                .expect_err("transfer cannot quantise");
            assert!(e.contains(precision.as_str()), "{e}");
            assert!(e.contains("--mode live"), "{e}");
        }
        for precision in [Precision::F32, Precision::F16, Precision::Int8] {
            export_request_is_possible(Tier::Live, 2, precision).expect("live takes every one");
        }
    }

    /// The `fused` claim is a measurement. A module with no convolution/BatchNorm pair folds to
    /// nothing, and the Live path refuses it rather than labelling a verbatim copy as fused.
    #[test]
    fn a_fused_claim_is_only_made_where_folding_did_something() {
        let device = Device::flex();
        assert!(fusion_claim_holds(&FoldedWeights::fold(
            trainer().detector()
        )));
        assert!(!fusion_claim_holds(&FoldedWeights::fold(&ConvNextV2::new(
            &ConvNextConfig::atto(),
            &device
        ))));
    }

    /// Why the refusal above cannot fire for any model this crate can export today: a
    /// ConvNeXt backbone folds nothing itself (mocap-burn's `nothing_in_convnext_folds`), but
    /// the detector's head carries `ConvBlock`s of its own, which do fold. The refusal stays
    /// because the claim is read off the fold, not off the backbone's name.
    #[test]
    fn every_backbone_this_crate_exports_has_something_to_fold() {
        let mut cfg = TrainerConfig::new(HeadConfig {
            input_dims: 320,
            input_length: 49,
            ..head()
        });
        cfg.backbone = BackboneSpec::ConvNext {
            cfg: ConvNextConfig::atto(),
            pretrained: None,
        };
        let t = BurnTrainer::new(cfg, Device::flex()).expect("a valid trainer");
        assert!(fusion_claim_holds(&FoldedWeights::fold(t.detector())));
    }

    #[test]
    fn a_directory_destination_takes_the_conventional_file_name() {
        let meta = ExportMeta {
            tier: Tier::Transfer,
            precision: Precision::F32,
            fused: false,
            lookahead: 0,
            ..live_meta(Precision::F32)
        };
        assert_eq!(meta.file_name(), "face-detector.transfer-f32.mexp");
        let dir = std::env::temp_dir();
        assert_eq!(destination(&dir, &meta), dir.join(meta.file_name()));
        let file = dir.join("explicit.mexp");
        assert_eq!(destination(&file, &meta), file);
    }
}
