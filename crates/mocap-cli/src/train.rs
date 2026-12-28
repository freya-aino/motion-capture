//! `mocap train <run.toml>` and `mocap eval <run.toml>`: face-box detector training and
//! evaluation on WIDER Face (milestone M1).
//!
//! Wires config -> object store -> dataset -> split -> preprocessing -> Burn backend -> `fit`.
//! Swapping the DL framework only changes the `BurnTrainer` construction below.

use mocap_burn::convnext::ConvNextConfig;
use mocap_burn::fold::{ActStat, ActivationRanges, FoldedWeights, Role, WeightDtype};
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
use mocap_train::export::{Calibrated, Export, ExportMeta, Precision, Tier};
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
    /// The fixed batch `mocap export --precision int8` calibrates its activation ranges on.
    /// Absent, and an int8 Live export is refused rather than written uncalibrated
    /// (see [`CalibrationSpec`] and [`calibration_requirement`]).
    #[serde(default)]
    pub calibration: Option<CalibrationSpec>,
}

/// Which images the one calibration pass of an int8 export sees.
///
/// **Why the run spec names it, rather than this command picking a batch.** An int8 artefact's
/// 59 activation scales *are* a measurement of one forward pass, and which images that pass saw
/// is not recoverable from the artefact: the manifest carries the scales, not their provenance.
/// A default batch would make two exports of the same checkpoint differ while both read
/// `precision = int8`, and nothing in the file would say which was which. So the batch is part
/// of the run's own description, beside the dataset and the seed that produced the split it is
/// drawn from, and `--precision int8` without it is a refused request rather than a silently
/// uncalibrated artefact (`CLI-9`).
///
/// The batch is the **first `size` examples of the named split, in split order**, which makes it
/// a function of the spec alone: `split_indices` is seeded by `seed`, and the loader does not
/// shuffle. Which statistic of the pass becomes a scale is not exposed — it is
/// [`ActStat::Peak`], [mocap-burn](../../mocap-burn/SPEC.md)'s own default, which it chose
/// because a percentile bought nothing measurable on this model and costs a parameter that
/// cannot be tuned without data.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CalibrationSpec {
    /// `train` or `val`: which half of the run's own split the batch comes from.
    #[serde(default = "default_calibration_split")]
    pub split: String,
    /// Images in the batch. One pass, so calibrating over more images means a larger batch.
    pub size: usize,
}

fn default_calibration_split() -> String {
    "val".into()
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
/// envelope is built, so a disagreement refuses the export instead of writing the file. The
/// header's calibration record ([`Calibrated`], `BURN-8`) is built from the pass that ran — the
/// number of scales it produced, which [`payload`] has compared against the bytes, and the batch
/// the spec named — so the envelope says what calibrated the artefact without the framework
/// that reads the scales.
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
        full,
        parts,
        mut backend,
    } = prepare(spec_path)?;
    // Refused before the checkpoint is loaded: a request for an artefact this spec cannot
    // describe. The message names what to add to the spec.
    calibration_requirement(tier, precision, spec.calibration.as_ref())?;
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
    // The calibration pass runs on the loaded checkpoint's own folded model, because the ranges
    // describe the activations of the artefact being written and of nothing else.
    let calibrated = match spec.calibration.as_ref() {
        Some(cal) if calibration_is_needed(tier, precision) => {
            Some(calibrate(&backend, &spec, &full, &parts, cal)?)
        }
        _ => None,
    };
    let (weights, fused) = payload(&backend, tier, precision, calibrated.as_ref())?;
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
        calibrated: calibration_record(calibrated.as_ref(), spec.calibration.as_ref()),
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
    match (&calibrated, &spec.calibration) {
        (Some(ranges), Some(cal)) => println!(
            "activations {} scale(s), calibrated on the first {} example(s) of the {} split \
             (peak magnitude)",
            ranges.scales().len(),
            cal.size,
            cal.split
        ),
        (None, _) => println!(
            "activations f32: only `--mode live --precision int8` carries activation scales"
        ),
        (Some(_), None) => unreachable!("ranges exist only where the spec named a batch"),
    }
    Ok(())
}

/// Whether this request's artefact carries activation scales at all.
///
/// Only an int8 Live artefact does: an activation scale is the int8 convention `value = q *
/// scale`, so carrying one beside f32 or f16 weights would describe arithmetic the artefact does
/// not run in ([mocap-burn](../../mocap-burn/SPEC.md)'s `with_activations` refuses it).
fn calibration_is_needed(tier: Tier, precision: Precision) -> bool {
    tier == Tier::Live && precision == Precision::Int8
}

/// Refuses an int8 Live export whose run spec names no calibration batch.
///
/// This is `CLI-9`'s rule, and the refusal is the point of it: the alternative is an artefact
/// labelled `precision = int8` whose activations are f32, which is what this command wrote
/// before. There is no fallback batch — see [`CalibrationSpec`] for why — so the message names
/// what to add instead.
fn calibration_requirement(
    tier: Tier,
    precision: Precision,
    cal: Option<&CalibrationSpec>,
) -> Result<(), String> {
    if !calibration_is_needed(tier, precision) || cal.is_some() {
        return Ok(());
    }
    Err(
        "`--mode live --precision int8` needs a calibration batch, and this run spec names \
         none. An int8 artefact's activation scales are a measurement of one forward pass, and \
         which images that pass saw cannot be recovered from the artefact, so there is no \
         default: an uncalibrated int8 artefact would be int8 in its weights only, with f32 \
         activations under an int8 label. Add to the run spec:\n\n\
         \x20   [calibration]\n\
         \x20   split = \"val\"   # or \"train\"\n\
         \x20   size = 8        # images in the one calibration pass\n\n\
         or export at `--precision f16` or `--precision f32`, which carry no activation scales."
            .into(),
    )
}

/// What the envelope's header says calibrated the payload: the scales the pass produced and the
/// batch the spec named for it. `None` unless a pass ran, so the header cannot name a batch that
/// calibrated nothing — and [`Export::validate`] refuses an int8 Live artefact without one.
fn calibration_record(
    ranges: Option<&ActivationRanges>,
    cal: Option<&CalibrationSpec>,
) -> Option<Calibrated> {
    let (ranges, cal) = (ranges?, cal?);
    Some(Calibrated {
        sites: ranges.scales().len(),
        split: cal.split.clone(),
        size: cal.size,
    })
}

/// Runs the one calibration pass the spec names and returns its activation ranges.
///
/// The batch is the first `size` examples of the named split in split order, which is a function
/// of the run spec alone. A `size` the split cannot fill is refused rather than quietly
/// calibrated on fewer images than the spec asked for: the batch is the measurement.
fn calibrate(
    backend: &BurnTrainer,
    spec: &RunSpec,
    full: &Preprocessed<WiderFace>,
    parts: &[Vec<usize>],
    cal: &CalibrationSpec,
) -> Result<ActivationRanges, Box<dyn std::error::Error>> {
    let indices = match cal.split.as_str() {
        "train" => &parts[0],
        "val" => &parts[1],
        other => {
            return Err(format!("unknown calibration split `{other}` (train, val)").into());
        }
    };
    if cal.size == 0 {
        return Err("a calibration batch of no images observes no activations; \
                    `calibration.size` must be at least 1"
            .into());
    }
    if cal.size > indices.len() {
        return Err(format!(
            "the calibration batch asks for {} example(s) and the {} split of `{}` has {}",
            cal.size,
            cal.split,
            spec.dataset,
            indices.len()
        )
        .into());
    }
    let subset = Subset::new(full, indices[..cal.size].to_vec());
    let loader = DataLoader::new(&subset, cal.size);
    let batch = loader
        .epoch(0)
        .next()
        .ok_or("the calibration split yielded no batch")??;
    // One pass, because a site is named by call order within the pass: two passes would name
    // the second's sites as further sites of the first.
    Ok(backend.calibrate(&batch.images)?.ranges(ActStat::Peak))
}

/// The payload for a tier, and whether it may be declared `fused`.
///
/// Live folds; Transfer round-trips the training state. The precision is honoured by
/// construction and then verified against the bytes that were actually written, because the
/// whole point of this seam is that `precision = int8` in a header means the payload is int8.
///
/// `ranges` is the calibration pass's result, and an int8 Live payload is refused without it:
/// the artefact would be int8 in its weights only. Every other combination has none, and
/// passing one would be refused by `with_activations`.
fn payload(
    backend: &BurnTrainer,
    tier: Tier,
    precision: Precision,
    ranges: Option<&ActivationRanges>,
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
    // The activations, which are the other half of int8 and the half that needs data.
    let quantised = match (calibration_is_needed(tier, precision), ranges) {
        (true, Some(ranges)) => quantised.with_activations(ranges)?,
        (true, None) => {
            return Err(
                "an int8 Live payload needs calibrated activation ranges; without them it \
                 would be int8 in its weights only, with f32 activations under an int8 label"
                    .into(),
            );
        }
        (false, _) => quantised,
    };
    let bytes = quantised.into_bytes();
    // Read back rather than trust: the header is about to assert this dtype. `dtype()` answers
    // for every tensor since `BURN-9`, so a payload that mixes dtypes is caught here rather
    // than labelled by its first manifest line.
    let written = FoldedWeights::from_bytes(&bytes)?;
    let read_back = written.dtype()?;
    if read_back != wanted {
        return Err(format!(
            "the folded payload reads back as {} but `--precision {}` was asked for; refusing \
             to write a mislabelled artefact",
            read_back.as_str(),
            precision.as_str()
        )
        .into());
    }
    // And the scales reached the manifest, which is what the artefact carries them in.
    if let Some(ranges) = ranges.filter(|_| calibration_is_needed(tier, precision))
        && written.activations().len() != ranges.scales().len()
    {
        return Err(format!(
            "the payload reads back with {} activation scale(s) and the calibration pass \
             produced {}; refusing to write an artefact whose activations are not the ones \
             measured",
            written.activations().len(),
            ranges.scales().len()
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
            // What `calibration_ranges` below stands in for: 59 sites over a two-image batch.
            calibrated: calibration_is_needed(Tier::Live, precision).then(|| Calibrated {
                sites: 59,
                split: "val".into(),
                size: 2,
            }),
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
        let ranges = calibration_ranges(&t);
        let mut sizes = Vec::new();
        for precision in [Precision::F32, Precision::F16, Precision::Int8] {
            // int8 carries activation scales and nothing else does, which is `CLI-9`'s rule.
            let ranges = calibration_is_needed(Tier::Live, precision).then_some(&ranges);
            let (weights, fused) =
                payload(&t, Tier::Live, precision, ranges).expect("the yolo backbone folds");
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

    /// A stand-in for the batch a run spec names: two images of off-centre brightness, the same
    /// fixed batch `mocap-burn`'s `fold.rs` calibrates on. The real path reads them from the
    /// dataset's own split, so the tests that use this assert everything about calibration but
    /// where the images came from; that half is
    /// `an_int8_live_export_calibrates_on_the_batch_its_run_spec_names`, on a synthetic corpus.
    fn calibration_ranges(t: &BurnTrainer) -> ActivationRanges {
        let mut r = mocap_data::rng::Rng::new(5);
        let images = mocap_data::TensorF32::new(
            vec![2, 3, SIZE, SIZE],
            (0..2 * 3 * SIZE * SIZE)
                .map(|_| 2.0 + 0.5 * r.next_f32())
                .collect(),
        )
        .expect("a well formed tensor");
        t.calibrate(&images)
            .expect("a folded model")
            .ranges(ActStat::Peak)
    }

    /// `CLI-9`'s acceptance criterion, the half that is about the artefact: an int8 Live payload
    /// carries the detector's 59 activation scales, in the manifest, read back off the bytes.
    #[test]
    fn an_int8_live_payload_carries_its_calibrated_activation_scales() {
        let t = trainer();
        let ranges = calibration_ranges(&t);
        assert_eq!(ranges.scales().len(), 59, "the detector's activation sites");
        let (weights, fused) = payload(&t, Tier::Live, Precision::Int8, Some(&ranges))
            .expect("a calibrated int8 payload");
        assert!(fused);
        let read = FoldedWeights::from_bytes(&weights).expect("the payload reads back");
        assert_eq!(read.dtype().expect("one dtype"), WeightDtype::Int8);
        assert_eq!(read.activations().len(), 59);
        assert_eq!(read.activations(), ranges.scales(), "scale for scale");
        assert!(
            read.activations().iter().all(|a| a.scale > 0.0),
            "a calibrated site has a positive scale"
        );
        // And the envelope carries it: the longer manifest is as opaque to `Export` as the rest.
        let e = Export::new(live_meta(Precision::Int8), weights).expect("a valid Live artefact");
        e.validate().expect("a valid artefact");
        // The header's record is built from the pass and the spec, and from nothing else.
        let named = CalibrationSpec {
            split: "train".into(),
            size: 2,
        };
        assert_eq!(
            calibration_record(Some(&ranges), Some(&named)),
            Some(Calibrated {
                sites: 59,
                split: "train".into(),
                size: 2
            })
        );
        assert_eq!(calibration_record(None, Some(&named)), None, "no pass ran");
        // Uncalibrated, the same payload is smaller by the 59 manifest lines it does not carry.
        let (plain, _) = payload(&t, Tier::Live, Precision::F32, None).expect("an f32 payload");
        eprintln!(
            "CLI-9: calibrated int8 payload {} bytes with {} activation scales, against {} \
             bytes of folded f32",
            e.weights.len(),
            read.activations().len(),
            plain.len()
        );
    }

    /// The other half, and the one the criterion puts in bold: an int8 export **refuses** rather
    /// than writing an uncalibrated artefact, whether the batch is missing from the run spec or
    /// the pass never ran.
    #[test]
    fn an_int8_live_export_refuses_rather_than_write_f32_activations() {
        // At the request level, where the spec is known and the message can say what to add.
        let e = calibration_requirement(Tier::Live, Precision::Int8, None)
            .expect_err("int8 needs a batch");
        assert!(e.contains("[calibration]"), "{e}");
        assert!(e.contains("size ="), "{e}");
        assert!(e.contains("f32 activations under an int8 label"), "{e}");
        // Every other request is unaffected: only int8 Live carries activation scales.
        let named = CalibrationSpec {
            split: "val".into(),
            size: 8,
        };
        calibration_requirement(Tier::Live, Precision::Int8, Some(&named)).expect("a named batch");
        for (tier, precision) in [
            (Tier::Live, Precision::F32),
            (Tier::Live, Precision::F16),
            (Tier::Transfer, Precision::F32),
        ] {
            assert!(!calibration_is_needed(tier, precision));
            calibration_requirement(tier, precision, None).expect("no batch is needed");
        }
        // And at the payload level, which is the one that would write the file.
        let t = trainer();
        let e = payload(&t, Tier::Live, Precision::Int8, None)
            .expect_err("an uncalibrated int8 payload")
            .to_string();
        assert!(e.contains("int8 in its weights only"), "{e}");
        // And at the envelope, which refuses the label even around a calibrated payload: a
        // header that names no calibration is the weight-only artefact as far as a reader of
        // the file can tell.
        let ranges = calibration_ranges(&t);
        let (weights, _) = payload(&t, Tier::Live, Precision::Int8, Some(&ranges))
            .expect("a calibrated int8 payload");
        let e = Export::new(
            ExportMeta {
                calibrated: None,
                ..live_meta(Precision::Int8)
            },
            weights,
        )
        .expect_err("an int8 Live envelope that names no calibration")
        .to_string();
        assert!(e.contains("weight-only"), "{e}");
    }

    /// A WIDER-Face-shaped dataset small enough to train on in a test: `n` images of seeded
    /// noise, each a different image, one face apiece. Returns the path of a run spec over it
    /// with `tail` appended, all specs under one `dir` sharing a run name and so a checkpoint.
    fn tiny_run(dir: &std::path::Path, name: &str, tail: &str) -> PathBuf {
        let wider = dir.join("wider");
        if !wider.exists() {
            let mut r = mocap_data::rng::Rng::new(17);
            for (split, n) in [("train", 9usize), ("val", 3)] {
                let images = wider.join(split).join("images");
                std::fs::create_dir_all(&images).expect("a writable temp directory");
                let mut ann = String::new();
                for i in 0..n {
                    let img = image::RgbImage::from_fn(64, 48, |_, _| {
                        image::Rgb([0u8; 3].map(|_| (255.0 * r.next_f32()) as u8))
                    });
                    // PNG bytes under a `.jpg` name, as the dataset's own tests write them: the
                    // decoder reads the content, not the extension.
                    img.save_with_format(images.join(format!("{i}.jpg")), image::ImageFormat::Png)
                        .expect("an image write");
                    ann += &format!("{i}.jpg\n1\n10 8 30 24 0 0 0 0 0 0\n");
                }
                std::fs::write(wider.join(split).join(format!("{split}_bbx_gt.txt")), ann)
                    .expect("an annotation write");
            }
            std::fs::write(
                dir.join("data.toml"),
                format!(
                    "checkpoints_dir = {:?}\n[datasets]\nwider_face = {:?}\n",
                    dir.join("checkpoints"),
                    wider
                ),
            )
            .expect("a config write");
        }
        let h = head();
        let spec = dir.join(format!("{name}.toml"));
        std::fs::write(
            &spec,
            format!(
                "data_config = {:?}\nrun_name = \"tiny\"\nseed = 3\nepochs = 1\n\
                 batch_size = 4\nnum_workers = 0\nmax_faces = {}\nlr = 0.01\n\
                 [model]\nbackbone = \"yolo\"\ninput_size = {SIZE}\nfinetune = false\n\
                 [model.head]\ninput_dims = {}\ninput_length = {}\noutput_dims = {}\n\
                 output_length = {}\nnum_heads = {}\n{tail}",
                dir.join("data.toml"),
                h.output_length,
                h.input_dims,
                h.input_length,
                h.output_dims,
                h.output_length,
                h.num_heads
            ),
        )
        .expect("a spec write");
        spec
    }

    /// `BURN-8`'s acceptance criterion, through the command itself rather than from the payload
    /// up: a run is trained, and `export` at `--mode live --precision int8` opens the dataset,
    /// draws the batch the spec names, runs the pass on the checkpoint's folded model and writes
    /// a file whose payload carries those scales and whose header says what calibrated them.
    /// The corpus is twelve images of noise, so this asserts the wiring and nothing about what a
    /// real batch's ranges are.
    #[test]
    fn an_int8_live_export_calibrates_on_the_batch_its_run_spec_names() {
        let dir = std::env::temp_dir().join(format!("mocap-export-e2e-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a writable temp directory");
        let on_val = tiny_run(&dir, "val", "[calibration]\nsize = 2\n");
        let on_train = tiny_run(
            &dir,
            "train",
            "[calibration]\nsplit = \"train\"\nsize = 2\n",
        );
        let too_many = tiny_run(&dir, "many", "[calibration]\nsize = 64\n");
        let unnamed = tiny_run(&dir, "unnamed", "");
        run(&on_val).expect("one epoch on the tiny corpus");

        let int8 = |spec: &std::path::Path, out: &str| {
            let out = dir.join(out);
            export(spec, "last", Tier::Live, 0, Precision::Int8, &out).map(|()| {
                Export::decode(&std::fs::read(&out).expect("the artefact was written"))
                    .expect("a decodable artefact")
            })
        };
        let scales = |e: &Export| {
            let w = FoldedWeights::from_bytes(&e.weights).expect("the payload reads back");
            assert_eq!(w.dtype().expect("one dtype"), WeightDtype::Int8);
            w.activations().to_vec()
        };

        // The artefact: int8 weights, 59 activation scales, and a header that names the batch.
        let val = int8(&on_val, "val.mexp").expect("a calibrated int8 export");
        assert_eq!(val.meta.precision, Precision::Int8);
        assert!(val.meta.fused);
        assert_eq!(
            val.meta.calibrated,
            Some(Calibrated {
                sites: 59,
                split: "val".into(),
                size: 2
            })
        );
        assert_eq!(scales(&val).len(), 59);

        // The scales are the ones a pass over that batch produces: the first two examples of
        // the validation split, fetched here one by one rather than through the export path.
        let Prepared {
            base,
            full,
            parts,
            mut backend,
            ..
        } = prepare(&on_val).expect("the same run");
        let ck = Checkpoint::decode(
            &LocalStore::new(&base.checkpoints_dir)
                .get("tiny/last.ckpt")
                .expect("the checkpoint the run wrote"),
        )
        .expect("a checkpoint");
        backend.load_state(&ck.state).expect("a fitting state");
        let batch_of = |indices: &[usize]| {
            let mut data = Vec::new();
            for &i in indices {
                data.extend_from_slice(full.get(i).expect("an example").image.data());
            }
            mocap_data::TensorF32::new(vec![indices.len(), 3, SIZE, SIZE], data)
                .expect("a well formed batch")
        };
        let expect = |indices: &[usize]| {
            backend
                .calibrate(&batch_of(indices))
                .expect("a folded model")
                .ranges(ActStat::Peak)
        };
        assert_eq!(
            scales(&val),
            expect(&parts[1][..2]).scales(),
            "scale for scale"
        );

        // Which batch is named decides the scales, and the header follows the spec.
        let train = int8(&on_train, "train.mexp").expect("a calibrated int8 export");
        assert_eq!(
            train.meta.calibrated.as_ref().map(|c| c.split.as_str()),
            Some("train")
        );
        assert_eq!(scales(&train), expect(&parts[0][..2]).scales());
        assert_ne!(scales(&train), scales(&val), "another batch, other ranges");

        // The batch is a function of the spec alone: the same export twice is the same file.
        let again = int8(&on_val, "again.mexp").expect("a calibrated int8 export");
        assert_eq!(again, val);

        // Refused, and no file: a batch the split cannot fill, and a spec that names none.
        let e = int8(&too_many, "many.mexp")
            .expect_err("64 images from a 3-image split")
            .to_string();
        assert!(e.contains("asks for 64") && e.contains("val split"), "{e}");
        let e = int8(&unnamed, "unnamed.mexp")
            .expect_err("int8 with no batch named")
            .to_string();
        assert!(e.contains("[calibration]"), "{e}");
        assert!(!dir.join("many.mexp").exists() && !dir.join("unnamed.mexp").exists());

        // And f32 from the spec that names no batch is unaffected, and says so in its header.
        let out = dir.join("f32.mexp");
        export(&unnamed, "last", Tier::Live, 0, Precision::F32, &out).expect("an f32 export");
        let f32 = Export::decode(&std::fs::read(&out).expect("a read")).expect("a decode");
        assert_eq!(f32.meta.calibrated, None);
        assert!(
            FoldedWeights::from_bytes(&f32.weights)
                .expect("the payload reads back")
                .activations()
                .is_empty()
        );
        eprintln!(
            "BURN-8: int8 Live artefact {} bytes ({} activation scales, batch of 2), f32 Live \
             artefact {} bytes",
            val.encode().expect("an encodable artefact").len(),
            scales(&val).len(),
            f32.encode().expect("an encodable artefact").len()
        );
        std::fs::remove_dir_all(&dir).expect("a cleanup");
    }

    /// A run spec names its calibration batch, with `val` as the default half of the split; a
    /// spec that names nothing parses, so the refusal above is the only thing that stops it.
    #[test]
    fn a_run_spec_names_its_calibration_batch() {
        let base = "data_config = \"data.toml\"\nrun_name = \"r\"\n";
        let spec: RunSpec = toml::from_str(base).expect("a spec without a calibration batch");
        assert_eq!(spec.calibration, None);
        let spec: RunSpec = toml::from_str(&format!("{base}[calibration]\nsize = 8\n"))
            .expect("a spec naming a batch");
        assert_eq!(
            spec.calibration,
            Some(CalibrationSpec {
                split: "val".into(),
                size: 8
            }),
            "the split defaults to the validation half"
        );
        let spec: RunSpec = toml::from_str(&format!(
            "{base}[calibration]\nsplit = \"train\"\nsize = 2\n"
        ))
        .expect("a spec naming the training half");
        assert_eq!(spec.calibration.expect("a batch").split, "train");
        // `deny_unknown_fields` applies here too: a misspelled key is not a silent default.
        assert!(
            toml::from_str::<RunSpec>(&format!("{base}[calibration]\nsize = 8\nstat = \"peak\"\n"))
                .is_err(),
            "an unknown calibration key must be refused"
        );
        // A batch with no images cannot be a calibration pass.
        assert!(
            toml::from_str::<RunSpec>(&format!("{base}[calibration]\nsplit = \"val\"\n")).is_err(),
            "`size` has no default: the batch is the measurement"
        );
    }

    /// Transfer is unchanged: the training state as the backend writes it, unfused and f32.
    #[test]
    fn a_transfer_payload_is_the_unfused_training_state() {
        let t = trainer();
        let (weights, fused) =
            payload(&t, Tier::Transfer, Precision::F32, None).expect("the transfer payload");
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
