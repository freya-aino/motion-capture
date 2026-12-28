//! The ConvNeXt-V2 weight loader and its numerical parity against timm (`BURN-3`).
//!
//! Golden files come from `tools/export_timm.py`, which needs PyTorch (`nix develop .#torch`).
//! Two pairs are compared, and they are different claims:
//!
//! - **Random init, always run.** A small ConvNeXt-V2 (`convnextv2_tiny`: widths 4/8/16/32,
//!   depths 1/1/2/1, randomly initialised with every constant tensor perturbed) is committed
//!   under `tests/assets`, so [`matches_timm_on_the_committed_random_init_goldens`] runs
//!   everywhere. It says the port computes the function timm computes.
//! - **Pretrained atto, when present.** The released `convnextv2_atto.fcmae_ft_in1k` weights
//!   are 15 MB and are not committed; [`matches_timm_golden_activations`] compares against them
//!   when they are in `MOCAP_GOLDEN_DIR` (default `target/golden`) and otherwise says how to
//!   produce them and skips.
//!
//! The harness is factored into [`load_golden_pair`] and [`check_parity`], and is itself tested
//! against synthetic golden files written here — self-consistent rather than authoritative —
//! to prove that a missing tensor, a wrong golden and a misshapen golden are each reported by
//! name rather than passing.

use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::convnext::{ConvNextConfig, ConvNextV2};
use mocap_data::rng::Rng;
use mocap_data::{TensorF32, WeightMap};
use std::path::{Path, PathBuf};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn tiny() -> ConvNextConfig {
    ConvNextConfig {
        dims: [8, 16, 32, 64],
        depths: [1, 1, 2, 1],
    }
}

/// Tensors in a real checkpoint that the port does not use.
const UNUSED: &[&str] = &["head.fc.weight"];

/// Weights with timm's tensor names and PyTorch layouts.
fn fake_timm_weights(cfg: &ConvNextConfig, seed: u64) -> WeightMap {
    let mut r = Rng::new(seed);
    let mut w = WeightMap::new();
    let mut put = |name: String, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let data = (0..n).map(|_| r.range_f32(-0.2, 0.2)).collect();
        w.insert(name, TensorF32::new(shape.to_vec(), data).unwrap());
    };
    put("stem.0.weight".into(), &[cfg.dims[0], 3, 4, 4]);
    put("stem.0.bias".into(), &[cfg.dims[0]]);
    put("stem.1.weight".into(), &[cfg.dims[0]]);
    put("stem.1.bias".into(), &[cfg.dims[0]]);
    for i in 0..4 {
        let d = cfg.dims[i];
        if i > 0 {
            let p = cfg.dims[i - 1];
            put(format!("stages.{i}.downsample.0.weight"), &[p]);
            put(format!("stages.{i}.downsample.0.bias"), &[p]);
            put(format!("stages.{i}.downsample.1.weight"), &[d, p, 2, 2]);
            put(format!("stages.{i}.downsample.1.bias"), &[d]);
        }
        for j in 0..cfg.depths[i] {
            let p = format!("stages.{i}.blocks.{j}");
            put(format!("{p}.conv_dw.weight"), &[d, 1, 7, 7]);
            put(format!("{p}.conv_dw.bias"), &[d]);
            put(format!("{p}.norm.weight"), &[d]);
            put(format!("{p}.norm.bias"), &[d]);
            put(format!("{p}.mlp.fc1.weight"), &[4 * d, d]);
            put(format!("{p}.mlp.fc1.bias"), &[4 * d]);
            put(format!("{p}.mlp.grn.weight"), &[4 * d]);
            put(format!("{p}.mlp.grn.bias"), &[4 * d]);
            put(format!("{p}.mlp.fc2.weight"), &[d, 4 * d]);
            put(format!("{p}.mlp.fc2.bias"), &[d]);
        }
    }
    // Present in real checkpoints, unused here.
    for name in UNUSED {
        put((*name).into(), &[10, cfg.dims[3]]);
    }
    w
}

/// Everything but `names`.
fn without<'a>(full: &WeightMap, names: impl IntoIterator<Item = &'a str>) -> WeightMap {
    let drop: Vec<&str> = names.into_iter().collect();
    let mut out = WeightMap::new();
    for n in full.names().filter(|n| !drop.contains(n)) {
        out.insert(n, full.get(n).unwrap().clone());
    }
    out
}

#[test]
fn loads_timm_named_weights_and_produces_the_expected_maps() {
    let _g = serial();
    let cfg = tiny();
    let model =
        ConvNextV2::from_weights(&cfg, &fake_timm_weights(&cfg, 1), &Device::flex()).unwrap();
    let x = TensorF32::zeros(vec![2, 3, 64, 64]);
    let out = model.forward(to_burn::<4>(&x, &Device::flex()));
    assert_eq!(out[0].dims(), [2, 16, 8, 8]);
    assert_eq!(out[1].dims(), [2, 32, 4, 4]);
    assert_eq!(out[2].dims(), [2, 64, 2, 2]);
    for o in out {
        assert!(from_burn(o).data().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn reports_missing_and_misshapen_weights_by_name() {
    let _g = serial();
    let cfg = tiny();
    let device = Device::flex();

    let mut w = fake_timm_weights(&cfg, 1);
    w.insert(
        "stages.2.blocks.1.mlp.fc1.weight",
        TensorF32::zeros(vec![32, 128]),
    );
    let err = ConvNextV2::from_weights(&cfg, &w, &device).err().unwrap();
    assert!(err.contains("stages.2.blocks.1.mlp.fc1.weight"), "{err}");

    let full = fake_timm_weights(&cfg, 1);
    let err = ConvNextV2::from_weights(
        &cfg,
        &without(&full, ["stages.1.downsample.1.bias"]),
        &device,
    )
    .err()
    .unwrap();
    assert!(err.contains("stages.1.downsample.1.bias"), "{err}");
}

#[test]
fn every_tensor_the_exporter_writes_is_either_required_by_name_or_known_to_be_unused() {
    let _g = serial();
    // Completeness, without the golden files: drop one tensor at a time and require the loader
    // to notice and to name it. A renamed or newly ignored weight therefore cannot slip through
    // as a silently randomly-initialised layer.
    let cfg = tiny();
    let device = Device::flex();
    let full = fake_timm_weights(&cfg, 1);
    let names: Vec<String> = full.names().map(str::to_string).collect();
    assert!(names.len() > 40, "only {} names to check", names.len());

    for name in &names {
        let partial = without(&full, [name.as_str()]);
        let outcome = ConvNextV2::from_weights(&cfg, &partial, &device);
        if UNUSED.contains(&name.as_str()) {
            assert!(
                outcome.is_ok(),
                "`{name}` is listed as unused but loading failed without it"
            );
            continue;
        }
        let err = outcome
            .err()
            .unwrap_or_else(|| panic!("`{name}` is missing but the model loaded anyway"));
        assert!(
            err.contains(name),
            "dropping `{name}` gave an error that does not name it: {err}"
        );
    }
}

#[test]
fn the_loader_names_the_first_missing_tensor_in_load_order() {
    let _g = serial();
    // Several problems at once: the message must be about the earliest one, so that fixing an
    // export is a walk forwards rather than a guess.
    let cfg = tiny();
    let device = Device::flex();
    let full = fake_timm_weights(&cfg, 1);
    let late = "stages.3.blocks.0.mlp.fc2.bias";
    for early in [
        "stem.0.weight",
        "stem.1.bias",
        "stages.1.downsample.0.weight",
        "stages.2.blocks.0.conv_dw.weight",
    ] {
        let err = ConvNextV2::from_weights(&cfg, &without(&full, [early, late]), &device)
            .err()
            .unwrap();
        assert!(
            err.contains(early) && !err.contains(late),
            "expected `{early}` to be reported before `{late}`: {err}"
        );
    }
}

// --- the parity harness ----------------------------------------------------------------------

fn golden_dir() -> PathBuf {
    std::env::var("MOCAP_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden"))
}

fn golden_model() -> String {
    std::env::var("MOCAP_GOLDEN_MODEL").unwrap_or_else(|_| "convnextv2_atto".into())
}

fn config_for(name: &str) -> ConvNextConfig {
    match name {
        "convnextv2_femto" => ConvNextConfig::femto(),
        "convnextv2_tiny" => committed(),
        _ => ConvNextConfig::atto(),
    }
}

/// The directory of the small golden pairs that are committed.
fn assets() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/assets")
}

/// The shape of the committed pair (`--dims 4,8,16,32 --depths 1,1,2,1`): every kind of layer
/// the port has, in a file small enough to commit.
fn committed() -> ConvNextConfig {
    ConvNextConfig {
        dims: [4, 8, 16, 32],
        depths: [1, 1, 2, 1],
    }
}

/// Largest deviation allowed on the committed random-init pair, as a fraction of the golden
/// tensor's largest magnitude. Measured: 2.2e-7 at worst, which is one unit in the last place
/// of the activations. The bound is set by what it has to catch rather than by a round number:
/// a GRN epsilon of 1e-5 instead of 1e-6 moves this pair by 3.9e-6 and a LayerNorm epsilon of
/// 1e-5 by 2.9e-4 (both measured by making the change), so both fail here.
const COMMITTED_TOLERANCE: f32 = 3e-6;

/// The same bound for the pretrained pair. Measured: 3.0e-6 at worst, on a deeper model with
/// larger activations (up to 89 in magnitude against 0.65). The wrong GRN epsilon moves it by
/// 2.0e-5 and the wrong LayerNorm epsilon by 1.9e-2.
const PRETRAINED_TOLERANCE: f32 = 1e-5;

/// How to produce the pretrained pair, for the skip message.
const EXPORT_PRETRAINED: &str = "nix develop .#torch -c python3 tools/export_timm.py \
     convnextv2_atto.fcmae_ft_in1k target/golden";

/// How far one stage output is from its golden.
#[derive(Clone, Debug, PartialEq)]
struct Deviation {
    name: String,
    shape: Vec<usize>,
    /// Largest absolute difference.
    max_abs: f32,
    /// Mean absolute difference.
    mean_abs: f32,
    /// Largest magnitude in the golden tensor.
    scale: f32,
}

impl Deviation {
    fn relative(&self) -> f32 {
        self.max_abs / self.scale
    }
}

impl std::fmt::Display for Deviation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {:?}: max abs {:e}, mean abs {:e}, scale {:e}, relative {:e}",
            self.name,
            self.shape,
            self.max_abs,
            self.mean_abs,
            self.scale,
            self.relative()
        )
    }
}

/// The exporter's provenance record (torch and timm versions, pretrained or random init), read
/// from the safetensors header as text: `WeightMap` keeps tensors only.
fn provenance(dir: &Path, name: &str) -> String {
    let bytes = std::fs::read(dir.join(format!("{name}.golden.safetensors"))).unwrap_or_default();
    let header = bytes
        .get(..8)
        .and_then(|n| usize::try_from(u64::from_le_bytes(n.try_into().ok()?)).ok())
        .and_then(|n| bytes.get(8..8 + n))
        .map(|h| String::from_utf8_lossy(h).into_owned())
        .unwrap_or_default();
    let key = "\"__metadata__\":";
    let record = header.find(key).and_then(|at| {
        let rest = &header[at + key.len()..];
        rest.find('}').map(|end| rest[..=end].to_string())
    });
    record.unwrap_or_else(|| "no provenance record".into())
}

/// The `(weights, golden)` pair `tools/export_timm.py` writes for `name`, or a message saying
/// which file is not there. Absence is the normal case here: there is no PyTorch environment.
fn load_golden_pair(dir: &Path, name: &str) -> Result<(WeightMap, WeightMap), String> {
    let read = |suffix: &str| {
        let path = dir.join(format!("{name}{suffix}"));
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        WeightMap::from_safetensors(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    };
    Ok((read(".safetensors")?, read(".golden.safetensors")?))
}

/// Compares the port's stage outputs with the exported ones. The error names the first tensor
/// that is missing, misshapen or out of tolerance.
fn check_parity(
    cfg: &ConvNextConfig,
    weights: &WeightMap,
    golden: &WeightMap,
    tol: f32,
) -> Result<Vec<Deviation>, String> {
    let device = Device::flex();
    let input = golden
        .get("input")
        .map_err(|e| format!("golden tensor `input`: {e}"))?;
    let model = ConvNextV2::from_weights(cfg, weights, &device)?;
    let out = model.forward(to_burn::<4>(input, &device));

    let mut errors = Vec::new();
    for (i, o) in out.into_iter().enumerate() {
        let name = format!("feature.{}", i + 1);
        let got = from_burn(o);
        let want = golden
            .get(&name)
            .map_err(|e| format!("golden tensor `{name}`: {e}"))?;
        if got.shape() != want.shape() {
            return Err(format!(
                "`{name}` has shape {:?}, the port produced {:?}",
                want.shape(),
                got.shape()
            ));
        }
        let scale = want
            .data()
            .iter()
            .fold(0f32, |m, v| m.max(v.abs()))
            .max(1e-6);
        let (mut worst, mut sum) = (0f32, 0f64);
        for (a, b) in got.data().iter().zip(want.data()) {
            let d = (a - b).abs();
            // `max` drops a NaN, so a non-finite difference has to be kept by hand.
            worst = if d.is_nan() { d } else { worst.max(d) };
            sum += d as f64;
        }
        let relative = worst / scale;
        if relative.is_nan() || relative >= tol {
            return Err(format!(
                "`{name}` relative error {relative} exceeds {tol} (max abs {worst:e}, \
                 scale {scale:e})"
            ));
        }
        errors.push(Deviation {
            name,
            shape: want.shape().to_vec(),
            max_abs: worst,
            mean_abs: (sum / want.data().len().max(1) as f64) as f32,
            scale,
        });
    }
    Ok(errors)
}

/// Numerical parity against timm on the pair in `MOCAP_GOLDEN_DIR` (default `target/golden`):
/// the released pretrained weights, unless the exporter was told otherwise — the provenance
/// line printed says which. Those files are too large to commit, so this skips when they are
/// absent and says how to produce them; the committed random-init pair below always runs.
#[test]
fn matches_timm_golden_activations() {
    let _g = serial();
    let (dir, name) = (golden_dir(), golden_model());
    let (weights, golden) = match load_golden_pair(&dir, &name) {
        Ok(pair) => pair,
        Err(why) => {
            eprintln!(
                "skipping: no golden files in {} ({why}). Produce them with:\n    \
                 {EXPORT_PRETRAINED}",
                dir.display()
            );
            return;
        }
    };
    eprintln!("{name}: {}", provenance(&dir, &name));
    let deviations =
        check_parity(&config_for(&name), &weights, &golden, PRETRAINED_TOLERANCE).expect("parity");
    for d in &deviations {
        eprintln!("{name}: {d}");
    }
}

/// Numerical parity against timm on the committed pair: a small randomly initialised
/// ConvNeXt-V2, exported by PyTorch. Not skippable — the files are in the repository — and not
/// a statement about the pretrained weights, which the test above makes.
#[test]
fn matches_timm_on_the_committed_random_init_goldens() {
    let _g = serial();
    let (dir, name) = (assets(), "convnextv2_tiny");
    let (weights, golden) = load_golden_pair(&dir, name).expect("the committed golden pair");
    let record = provenance(&dir, name);
    assert!(
        record.contains("\"weights\":\"random-init\"") && record.contains("\"torch\":"),
        "the committed pair must say PyTorch wrote it from random weights: {record}"
    );
    eprintln!("{name}: {record}");
    let deviations =
        check_parity(&config_for(name), &weights, &golden, COMMITTED_TOLERANCE).expect("parity");
    assert_eq!(deviations.len(), 3, "three stage outputs are compared");
    for d in &deviations {
        eprintln!("{name}: {d}");
    }
}

/// Writes a self-consistent golden pair: the fake timm weights, and the activations this port
/// produces from them. The numbers are not authoritative — only torch can supply those — but
/// the files are laid out exactly as `tools/export_timm.py` writes them.
fn write_synthetic_goldens(dir: &Path, name: &str, cfg: &ConvNextConfig, seed: u64) -> WeightMap {
    let device = Device::flex();
    let weights = fake_timm_weights(cfg, seed);
    let model = ConvNextV2::from_weights(cfg, &weights, &device).expect("the fake weights load");
    let mut r = Rng::new(seed + 1);
    let shape = vec![2usize, 3, 64, 64];
    let n: usize = shape.iter().product();
    let input = TensorF32::new(shape, (0..n).map(|_| r.next_f32()).collect()).expect("an input");

    let mut golden = WeightMap::new();
    golden.insert("input", input.clone());
    for (i, o) in model
        .forward(to_burn::<4>(&input, &device))
        .into_iter()
        .enumerate()
    {
        golden.insert(format!("feature.{}", i + 1), from_burn(o));
    }
    std::fs::create_dir_all(dir).expect("a writable directory");
    std::fs::write(
        dir.join(format!("{name}.safetensors")),
        weights.to_safetensors().expect("serialisable weights"),
    )
    .expect("a written weight file");
    std::fs::write(
        dir.join(format!("{name}.golden.safetensors")),
        golden.to_safetensors().expect("serialisable goldens"),
    )
    .expect("a written golden file");
    golden
}

fn scratch(sub: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(sub);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn the_parity_harness_runs_end_to_end_on_synthetic_golden_files() {
    let _g = serial();
    let (dir, name) = (scratch("parity-roundtrip"), "convnextv2_synthetic");
    let cfg = tiny();
    write_synthetic_goldens(&dir, name, &cfg, 7);

    let (weights, golden) = load_golden_pair(&dir, name).expect("the files just written");
    assert_eq!(weights.len(), fake_timm_weights(&cfg, 7).len());
    // The same code path the real parity test takes, and at a tolerance no rounding can reach:
    // the loader, the file and tensor names, the shape checks and the comparison all work.
    let errors = check_parity(&cfg, &weights, &golden, 1e-9).expect("self parity");
    assert_eq!(errors.len(), 3, "three stage outputs are compared");
    assert!(
        errors.iter().all(|e| e.max_abs == 0.0 && e.mean_abs == 0.0),
        "{errors:?}"
    );
}

#[test]
fn the_parity_harness_names_the_first_missing_golden_tensor() {
    let _g = serial();
    let (dir, name) = (scratch("parity-missing"), "convnextv2_synthetic");
    let cfg = tiny();
    let golden = write_synthetic_goldens(&dir, name, &cfg, 8);
    let (weights, _) = load_golden_pair(&dir, name).expect("the files just written");

    // `input` is read first, so its absence is what the message is about.
    let err = check_parity(&cfg, &weights, &without(&golden, ["input"]), 1e-3)
        .expect_err("a missing input is an error");
    assert!(err.contains("input"), "{err}");

    // Then the stage outputs, in order: a gap at feature.2 must not be reported as feature.3.
    let err = check_parity(
        &cfg,
        &weights,
        &without(&golden, ["feature.2", "feature.3"]),
        1e-3,
    )
    .expect_err("a missing feature is an error");
    assert!(
        err.contains("feature.2") && !err.contains("feature.3"),
        "{err}"
    );
}

#[test]
fn the_parity_harness_fails_on_a_wrong_golden_rather_than_passing() {
    let _g = serial();
    let (dir, name) = (scratch("parity-mismatch"), "convnextv2_synthetic");
    let cfg = tiny();
    let golden = write_synthetic_goldens(&dir, name, &cfg, 9);
    let (weights, _) = load_golden_pair(&dir, name).expect("the files just written");

    // A tolerance check that cannot fail is worse than no check, so perturb one activation and
    // require the harness to say which one and by how much.
    let mut wrong = without(&golden, ["feature.2"]);
    let good = golden.get("feature.2").unwrap();
    let scale = good.data().iter().fold(0f32, |m, v| m.max(v.abs()));
    let mut data = good.data().to_vec();
    data[0] += 0.5 * scale.max(1e-3);
    wrong.insert(
        "feature.2",
        TensorF32::new(good.shape().to_vec(), data).unwrap(),
    );
    let err =
        check_parity(&cfg, &weights, &wrong, 1e-3).expect_err("a perturbed golden must not pass");
    assert!(
        err.contains("feature.2") && err.contains("relative error"),
        "{err}"
    );

    // A shape mismatch is reported as such, not as a numerical difference.
    let mut reshaped = without(&golden, ["feature.1"]);
    reshaped.insert("feature.1", TensorF32::zeros(vec![2, 16, 9, 9]));
    let err = check_parity(&cfg, &weights, &reshaped, 1e-3)
        .expect_err("a misshapen golden must not pass");
    assert!(err.contains("feature.1") && err.contains("shape"), "{err}");
}

#[test]
fn the_harness_reads_the_file_and_tensor_names_the_exporter_writes() {
    let _g = serial();
    // The two sides of the seam are a Python script and these tests, with no shared code, so
    // the names are pinned here: a rename in `tools/export_timm.py` has to break this test
    // rather than only show up as a skip in an environment nobody has yet.
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/export_timm.py");
    let text =
        std::fs::read_to_string(&script).unwrap_or_else(|e| panic!("{}: {e}", script.display()));
    for needle in [
        "{name}.safetensors",
        "{name}.golden.safetensors",
        "\"input\"",
        "f\"feature.{i}\"",
        "--random-init",
        "--dims",
        "--depths",
        "\"weights\": \"random-init\" if args.random_init else \"pretrained\"",
        "\"torch\": torch.__version__",
        "\"timm\": timm.__version__",
    ] {
        assert!(
            text.contains(needle),
            "{} no longer contains {needle}",
            script.display()
        );
    }
    // And the model names this harness knows how to configure: the two are distinct, and
    // anything else falls back to atto rather than silently using the wrong widths.
    assert_eq!(config_for("convnextv2_atto"), ConvNextConfig::atto());
    assert_eq!(config_for("convnextv2_femto"), ConvNextConfig::femto());
    assert_eq!(config_for("convnextv2_tiny"), committed());
    assert_ne!(ConvNextConfig::atto(), ConvNextConfig::femto());
    assert_eq!(config_for("anything unknown"), ConvNextConfig::atto());
}

/// Head-only training on a frozen pretrained backbone (step one of the two-step recipe) learns
/// to localise rectangles. Needs the golden weights; skipped otherwise.
#[test]
fn frozen_pretrained_backbone_trains_the_head() {
    use mocap_burn::model::{BackboneSpec, BoxParam};
    use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
    use mocap_data::Batch;
    use mocap_train::backend::TrainBackend;
    use mocap_vision::config::HeadConfig;

    let _g = serial();
    let dir = golden_dir();
    let Ok(w) = std::fs::read(dir.join("convnextv2_atto.safetensors")) else {
        eprintln!(
            "skipping: no golden files in {}. Produce them with:\n    {EXPORT_PRETRAINED}",
            dir.display()
        );
        return;
    };
    let size = 224;
    let boxes = [
        [0.10f32, 0.15, 0.50, 0.60],
        [0.40, 0.30, 0.85, 0.80],
        [0.20, 0.50, 0.60, 0.90],
        [0.55, 0.10, 0.90, 0.45],
    ];
    let mut r = Rng::new(11);
    let (mut img, mut tgt) = (Vec::new(), Vec::new());
    for b in &boxes {
        for c in 0..3 {
            for y in 0..size {
                for x in 0..size {
                    let (fx, fy) = (x as f32 / size as f32, y as f32 / size as f32);
                    let inside = fx >= b[0] && fx < b[2] && fy >= b[1] && fy < b[3];
                    let base = if inside { 0.9 - 0.2 * c as f32 } else { 0.1 };
                    img.push(base + 0.05 * r.next_f32());
                }
            }
        }
        tgt.extend_from_slice(b);
        tgt.extend_from_slice(&[0.0; 4]);
    }
    let batch = Batch {
        ids: (0..4).map(|i| i.to_string()).collect(),
        images: TensorF32::new(vec![4, 3, size, size], img).unwrap(),
        boxes: TensorF32::new(vec![4, 2, 4], tgt).unwrap(),
        keypoints: None,
    };
    let head = HeadConfig {
        input_dims: 320,
        input_length: 49,
        output_dims: 4,
        output_length: 2,
        num_heads: 4,
    };
    let mut cfg = TrainerConfig::new(head);
    cfg.backbone = BackboneSpec::ConvNext {
        cfg: ConvNextConfig::atto(),
        pretrained: Some(WeightMap::from_safetensors(&w).unwrap()),
    };
    cfg.freeze_backbone = true;
    cfg.box_param = BoxParam::CenterSize;
    let mut t = BurnTrainer::new(cfg, Device::flex()).unwrap();
    let first = t.train_step(&batch, 0.02).unwrap().unwrap();
    let mut last = first;
    // The step count is measured, not guessed. This test could not run until the pretrained
    // weights could be exported, and its first run failed the bar it was written with: 150
    // steps and IoU 0.4, against 0.397 measured. The head was learning, on a plateau: IoU is
    // 0.26 after 50 steps, 0.37 after 100, 0.40 after 150, 0.46 after 200, 0.79 after 250 and
    // 0.94 after 300 (seed 0, `flex`).
    for _ in 0..250 {
        last = t.train_step(&batch, 0.02).unwrap().unwrap();
    }
    eprintln!(
        "frozen head-only: iou {} -> {}, loss {} -> {}",
        first.iou, last.iou, first.loss, last.loss
    );
    assert!(last.iou > 0.5, "iou {} -> {}", first.iou, last.iou);
}
