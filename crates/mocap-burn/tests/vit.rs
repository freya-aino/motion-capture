//! The ViT backbone (`BURN-4`): shapes at the bake-off's candidate configurations, the timm
//! weight loader, numerical parity against timm, the pyramid the heads consume, and learning.
//!
//! Parity here does **not** skip. `tests/assets/vit/` holds golden pairs written by
//! `tools/export_timm.py --random-init --tiny`: timm's own DINOv2 and DINOv3 model classes at
//! a width of 16 and a depth of 2, with every tensor name and every code path of the full-size
//! models, and small enough to commit. What they prove is that this port computes what timm
//! computes from the same weights. What they do not prove is anything about the *released*
//! checkpoints: those are not here, and [`matches_timm_golden_tokens_at_full_size`] reads
//! full-size pairs from `MOCAP_GOLDEN_DIR` and skips, saying so, when they are absent.

mod vit_common;

use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::model::{BackboneSpec, BoxParam, Detector};
use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_burn::vit::{
    PosEmbed, TimmLayout, Vit, VitBackbone, VitConfig, VitPyramid, resample_pos_embed, rope_table,
};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32, WeightMap};
use mocap_nn::backend::{DeviceKind, train_device};
use mocap_nn::optim::{OptimSpec, step};
use mocap_train::backend::TrainBackend;
use mocap_vision::config::HeadConfig;
use std::path::{Path, PathBuf};
use vit_common::{fake_timm_weights, noise};

/// Burn's RNG seed is global to the device, so tests that seed and initialise models must not
/// interleave (the convention of every other test file in this crate).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn cpu() -> Device {
    Device::flex()
}

/// The exporter's `--tiny` widths over a candidate's own structure.
fn tiny(full: VitConfig) -> VitConfig {
    VitConfig {
        dim: 16,
        depth: 2,
        heads: 2,
        ..full
    }
}

/// The four timm models this port loads, by the name the exporter writes them under.
fn config_for(name: &str, grid: [usize; 2]) -> Option<VitConfig> {
    let (base, is_tiny) = match name.strip_suffix("_tiny") {
        Some(base) => (base, true),
        None => (name, false),
    };
    let full = match base {
        "vit_small_patch16_dinov3" => VitConfig::dinov3_vits16(),
        "vit_small_patch16_dinov3_qkvb" => VitConfig::dinov3_vits16_qkvb(),
        "vit_small_patch14_dinov2" => VitConfig::dinov2_vits14(grid),
        "vit_small_patch14_reg4_dinov2" => VitConfig::dinov2_vits14_reg4(grid),
        _ => return None,
    };
    Some(if is_tiny { tiny(full) } else { full })
}

const MODELS: [&str; 4] = [
    "vit_small_patch16_dinov3",
    "vit_small_patch16_dinov3_qkvb",
    "vit_small_patch14_dinov2",
    "vit_small_patch14_reg4_dinov2",
];

/// Everything but `names`.
fn without<'a>(full: &WeightMap, names: impl IntoIterator<Item = &'a str>) -> WeightMap {
    let drop: Vec<&str> = names.into_iter().collect();
    let mut out = WeightMap::new();
    for n in full.names().filter(|n| !drop.contains(n)) {
        out.insert(n, full.get(n).unwrap().clone());
    }
    out
}

fn finite(t: &TensorF32) -> bool {
    t.data().iter().all(|v| v.is_finite())
}

// ============================ 1. configurations and shapes ============================

#[test]
fn the_candidate_configs_are_the_timm_models_they_name() {
    let v3 = VitConfig::dinov3_vits16();
    assert_eq!((v3.patch, v3.dim, v3.depth, v3.heads), (16, 384, 12, 6));
    assert_eq!(
        (v3.registers, v3.prefix_tokens(), v3.head_dim()),
        (4, 5, 64)
    );
    assert_eq!(v3.pos, PosEmbed::Rope { temperature: 100.0 });
    assert!(!v3.qkv_bias && VitConfig::dinov3_vits16_qkvb().qkv_bias);
    assert_eq!(v3.layout, TimmLayout::Eva);

    let v2 = VitConfig::dinov2_vits14([16, 16]);
    assert_eq!((v2.patch, v2.dim, v2.depth, v2.heads), (14, 384, 12, 6));
    assert_eq!((v2.registers, v2.prefix_tokens()), (0, 1));
    assert_eq!(v2.layout, TimmLayout::VisionTransformer);
    let reg = VitConfig::dinov2_vits14_reg4([16, 16]);
    assert_eq!(reg.registers, 4);
    assert_eq!(
        reg.pos,
        PosEmbed::Learned {
            grid: [16, 16],
            class_embedded: false
        }
    );
    for cfg in [v3, v2, reg] {
        cfg.validate()
            .expect("a candidate is a valid configuration");
    }
}

#[test]
fn the_full_size_candidates_run_on_flex_with_the_token_shapes_their_configs_declare() {
    let _g = serial();
    // The item's acceptance criterion, at the candidates' real widths and depths rather than a
    // stand-in: ViT-S/16 with rotary position, and ViT-S/14 with a learned table.
    let device = cpu();
    for (cfg, size, grid) in [
        (VitConfig::dinov3_vits16(), 224, [14, 14]),
        (VitConfig::dinov2_vits14_reg4([16, 16]), 224, [16, 16]),
    ] {
        let model = Vit::new(&cfg, &device);
        let out = model.forward(to_burn::<4>(&noise([1, 3, size, size], 3), &device));
        assert_eq!(out.grid, grid);
        assert_eq!(out.prefix.dims(), [1, 5, 384]);
        assert_eq!(out.patches.dims(), [1, grid[0] * grid[1], 384]);
        assert_eq!(out.map().dims(), [1, 384, grid[0], grid[1]]);
        assert_eq!(out.sequence().dims(), [1, 5 + grid[0] * grid[1], 384]);
        assert!(finite(&from_burn(out.sequence())));
    }
}

#[test]
fn rotary_position_runs_at_any_grid_and_a_learned_table_only_at_its_own() {
    let _g = serial();
    let device = cpu();
    let rope = tiny(VitConfig::dinov3_vits16());
    let model = Vit::new(&rope, &device);
    for (h, w, grid) in [(32, 48, [2, 3]), (64, 32, [4, 2]), (16, 16, [1, 1])] {
        let out = model.forward(to_burn::<4>(&noise([2, 3, h, w], 5), &device));
        assert_eq!(out.grid, grid);
        assert_eq!(out.patches.dims(), [2, grid[0] * grid[1], 16]);
    }
    assert!(rope.grid_for([40, 48]).unwrap_err().contains("16x16"));

    let learned = tiny(VitConfig::dinov2_vits14([2, 3]));
    assert_eq!(learned.grid_for([28, 42]), Ok([2, 3]));
    let err = learned.grid_for([42, 28]).unwrap_err();
    assert!(err.contains("3x2") && err.contains("2x3"), "{err}");
}

#[test]
fn a_config_no_model_can_be_built_from_is_refused_by_name() {
    let base = tiny(VitConfig::dinov3_vits16());
    let err = |cfg: VitConfig| cfg.validate().unwrap_err();
    assert!(
        err(VitConfig {
            heads: 3,
            ..base.clone()
        })
        .contains("heads")
    );
    // Head width 2: no room for two axes of sine and cosine.
    assert!(
        err(VitConfig {
            heads: 8,
            ..base.clone()
        })
        .contains("multiple of 4")
    );
    assert!(
        err(VitConfig {
            depth: 0,
            ..base.clone()
        })
        .contains("depth")
    );
    let class_embedded_with_registers = VitConfig {
        registers: 4,
        ..tiny(VitConfig::dinov2_vits14([2, 2]))
    };
    assert!(err(class_embedded_with_registers).contains("register"));
}

// ============================ 2. positional tables ============================

#[test]
fn the_rotary_table_is_a_rotation_per_patch_centre() {
    let (sin, cos) = rope_table([3, 5], 8, 100.0);
    assert_eq!((sin.len(), cos.len()), (3 * 5 * 8, 3 * 5 * 8));
    for (s, c) in sin.iter().zip(&cos) {
        assert!((s * s + c * c - 1.0).abs() < 1e-6);
    }
    // The centre of an odd grid is coordinate zero on both axes: no rotation at all.
    let centre = (5 + 2) * 8;
    assert!(sin[centre..centre + 8].iter().all(|v| *v == 0.0));
    assert!(cos[centre..centre + 8].iter().all(|v| *v == 1.0));
    // Layout per position: [row angles, column angles], then the same again. Along a row only
    // the column half changes; down a column only the row half.
    let at = |r: usize, c: usize| &sin[(r * 5 + c) * 8..(r * 5 + c + 1) * 8];
    assert_eq!(at(0, 1)[0..2], at(0, 3)[0..2]);
    assert_ne!(at(0, 1)[2..4], at(0, 3)[2..4]);
    assert_eq!(at(0, 1)[2..4], at(2, 1)[2..4]);
    assert_ne!(at(0, 1)[0..2], at(2, 1)[0..2]);
    assert_eq!(at(1, 4)[0..4], at(1, 4)[4..8]);
}

#[test]
fn resampling_a_positional_table_keeps_the_same_grid_and_a_constant_field() {
    let mut r = Rng::new(4);
    let table: Vec<f32> = (0..7 * 7 * 3).map(|_| r.range_f32(-1.0, 1.0)).collect();
    assert_eq!(resample_pos_embed(&table, 3, [7, 7], [7, 7]), table);

    // Normalised weights: a constant field stays that constant at any size, either direction.
    let flat = vec![0.75f32; 5 * 5 * 2];
    for to in [[2, 3], [9, 4], [5, 11]] {
        let out = resample_pos_embed(&flat, 2, [5, 5], to);
        assert_eq!(out.len(), to[0] * to[1] * 2);
        assert!(out.iter().all(|v| (v - 0.75).abs() < 1e-6), "{to:?}");
    }
    // Channels do not mix: a table that is zero in one channel stays zero there.
    let mut one = vec![0f32; 6 * 6 * 2];
    one.iter_mut().step_by(2).for_each(|v| *v = r.next_f32());
    let out = resample_pos_embed(&one, 2, [6, 6], [3, 4]);
    assert!(out.iter().skip(1).step_by(2).all(|v| *v == 0.0));
    assert!(out.iter().step_by(2).any(|v| *v != 0.0));
}

// ============================ 3. the weight loader ============================

#[test]
fn loads_timm_named_weights_for_every_candidate_layout() {
    let _g = serial();
    let device = cpu();
    for name in MODELS {
        let cfg = tiny(config_for(name, [2, 4]).unwrap());
        let weights = fake_timm_weights(&cfg, 5, 1);
        let model =
            Vit::from_weights(&cfg, &weights, &device).unwrap_or_else(|e| panic!("{name}: {e}"));
        let (h, w) = (2 * cfg.patch, 4 * cfg.patch);
        let out = model.forward(to_burn::<4>(&noise([2, 3, h, w], 2), &device));
        assert_eq!(out.prefix.dims(), [2, cfg.prefix_tokens(), 16], "{name}");
        assert_eq!(out.patches.dims(), [2, 8, 16], "{name}");
        assert!(finite(&from_burn(out.sequence())), "{name}");
    }
}

#[test]
fn every_tensor_a_timm_vit_holds_is_required_by_name() {
    let _g = serial();
    // Drop one tensor at a time and require the loader to notice and to name it, for all four
    // layouts: a renamed weight cannot leave a layer silently randomly initialised.
    let device = cpu();
    for name in MODELS {
        let cfg = tiny(config_for(name, [2, 2]).unwrap());
        let full = fake_timm_weights(&cfg, 3, 1);
        let names: Vec<String> = full.names().map(str::to_string).collect();
        assert!(names.len() >= 32, "{name}: only {} names", names.len());
        for tensor in &names {
            let err = Vit::from_weights(&cfg, &without(&full, [tensor.as_str()]), &device)
                .err()
                .unwrap_or_else(|| panic!("{name}: `{tensor}` is missing but the model loaded"));
            assert!(
                err.contains(tensor.as_str()),
                "{name}: dropping `{tensor}` gave an error that does not name it: {err}"
            );
        }
    }
}

#[test]
fn the_loader_reports_a_misshapen_tensor_and_the_first_missing_one_in_load_order() {
    let _g = serial();
    let device = cpu();
    let cfg = tiny(VitConfig::dinov2_vits14([2, 2]));
    let full = fake_timm_weights(&cfg, 3, 1);

    let mut w = without(&full, ["blocks.1.mlp.fc1.weight"]);
    w.insert("blocks.1.mlp.fc1.weight", TensorF32::zeros(vec![16, 64]));
    let err = Vit::from_weights(&cfg, &w, &device).err().unwrap();
    assert!(err.contains("blocks.1.mlp.fc1.weight"), "{err}");

    // A table that is not a class entry plus a square is refused rather than misread.
    let mut w = without(&full, ["pos_embed"]);
    w.insert("pos_embed", TensorF32::zeros(vec![1, 1 + 6, 16]));
    let err = Vit::from_weights(&cfg, &w, &device).err().unwrap();
    assert!(err.contains("pos_embed") && err.contains("square"), "{err}");

    let late = "norm.bias";
    for early in [
        "cls_token",
        "pos_embed",
        "patch_embed.proj.weight",
        "blocks.0.attn.qkv.bias",
        "blocks.1.ls2.gamma",
    ] {
        let err = Vit::from_weights(&cfg, &without(&full, [early, late]), &device)
            .err()
            .unwrap();
        assert!(
            err.contains(early) && !err.contains(late),
            "expected `{early}` to be reported before `{late}`: {err}"
        );
    }
}

#[test]
fn a_checkpoint_table_on_another_grid_is_resampled_and_its_class_entry_folded_in() {
    let _g = serial();
    let device = cpu();
    // Same weights, loaded at the checkpoint's own 3x3 grid and at 2x4.
    let at = |grid| tiny(VitConfig::dinov2_vits14(grid));
    let weights = fake_timm_weights(&at([3, 3]), 3, 6);
    let native = Vit::from_weights(&at([3, 3]), &weights, &device).unwrap();
    let other = Vit::from_weights(&at([2, 4]), &weights, &device).unwrap();
    assert_eq!(
        native
            .forward(to_burn::<4>(&noise([1, 3, 42, 42], 1), &device))
            .patches
            .dims(),
        [1, 9, 16]
    );
    assert_eq!(
        other
            .forward(to_burn::<4>(&noise([1, 3, 28, 56], 1), &device))
            .patches
            .dims(),
        [1, 8, 16]
    );

    // The class entry matters: zeroing it changes the class token that comes out.
    let mut zeroed = without(&weights, ["pos_embed"]);
    let table = weights.get("pos_embed").unwrap();
    let mut data = table.data().to_vec();
    data[..16].iter_mut().for_each(|v| *v = 0.0);
    zeroed.insert(
        "pos_embed",
        TensorF32::new(table.shape().to_vec(), data).unwrap(),
    );
    let x = noise([1, 3, 42, 42], 2);
    let a = from_burn(native.forward(to_burn::<4>(&x, &device)).prefix);
    let b = from_burn(
        Vit::from_weights(&at([3, 3]), &zeroed, &device)
            .unwrap()
            .forward(to_burn::<4>(&x, &device))
            .prefix,
    );
    let moved = a
        .data()
        .iter()
        .zip(b.data())
        .fold(0f32, |m, (p, q)| m.max((p - q).abs()));
    assert!(moved > 1e-3, "the class token moved by only {moved}");
}

// ============================ 4. parity against timm ============================

fn assets() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/assets/vit")
}

fn golden_dir() -> PathBuf {
    std::env::var("MOCAP_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden"))
}

/// The `(weights, golden)` pair `tools/export_timm.py` writes for `name`, or a message saying
/// which file is not there.
fn load_golden_pair(dir: &Path, name: &str) -> Result<(WeightMap, WeightMap), String> {
    let read = |suffix: &str| {
        let path = dir.join(format!("{name}{suffix}"));
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        WeightMap::from_safetensors(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    };
    Ok((read(".safetensors")?, read(".golden.safetensors")?))
}

/// The patch grid of a golden pair's `input` for a patch of `patch` pixels.
fn golden_grid(golden: &WeightMap, patch: usize) -> Result<[usize; 2], String> {
    let input = golden
        .get("input")
        .map_err(|e| format!("golden tensor `input`: {e}"))?;
    match input.shape() {
        [_, 3, h, w] => Ok([h / patch, w / patch]),
        other => Err(format!("golden tensor `input` has shape {other:?}")),
    }
}

/// Compares the port's tokens with the exported ones: the largest absolute difference over the
/// largest golden magnitude. The error says whether a tensor is missing, misshapen or out of
/// tolerance.
fn check_parity(
    cfg: &VitConfig,
    weights: &WeightMap,
    golden: &WeightMap,
    tol: f32,
) -> Result<f32, String> {
    let device = cpu();
    let input = golden
        .get("input")
        .map_err(|e| format!("golden tensor `input`: {e}"))?;
    let want = golden
        .get("tokens")
        .map_err(|e| format!("golden tensor `tokens`: {e}"))?;
    let model = Vit::from_weights(cfg, weights, &device)?;
    let got = from_burn(model.forward(to_burn::<4>(input, &device)).sequence());
    if got.shape() != want.shape() {
        return Err(format!(
            "`tokens` has shape {:?}, the port produced {:?}",
            want.shape(),
            got.shape()
        ));
    }
    let scale = want
        .data()
        .iter()
        .fold(0f32, |m, v| m.max(v.abs()))
        .max(1e-6);
    let worst = got
        .data()
        .iter()
        .zip(want.data())
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let relative = worst / scale;
    if relative.is_nan() || relative >= tol {
        return Err(format!(
            "`tokens` relative error {relative} exceeds {tol} (max abs {worst:e}, scale {scale:e})"
        ));
    }
    Ok(relative)
}

fn parity_for(dir: &Path, name: &str, tol: f32) -> Result<f32, String> {
    let (weights, golden) = load_golden_pair(dir, name)?;
    let patch = config_for(name, [1, 1]).ok_or("unknown model")?.patch;
    let cfg = config_for(name, golden_grid(&golden, patch)?).expect("known above");
    check_parity(&cfg, &weights, &golden, tol)
}

#[test]
fn matches_timm_golden_tokens_for_every_committed_tiny_variant() {
    let _g = serial();
    // Committed files, so this never skips. Between them the four cover rotary position on a
    // non-square grid, the separate query/value bias, a class-embedded table shrunk 7x7 -> 2x3
    // (antialiased) and a patch-only table enlarged 2x2 -> 3x4, with register tokens.
    for name in MODELS {
        let name = format!("{name}_tiny");
        let relative = parity_for(&assets(), &name, 1e-4).unwrap_or_else(|e| panic!("{name}: {e}"));
        eprintln!("{name}: relative error {relative:e} against timm");
    }
}

#[test]
fn the_committed_goldens_tell_a_wrong_port_apart() {
    let _g = serial();
    // A parity check that cannot fail proves nothing, so break the port one decision at a time
    // and require each golden to notice.
    let dir = assets();
    let load = |name: &str| load_golden_pair(&dir, name).unwrap();
    let fails = |cfg: &VitConfig, pair: &(WeightMap, WeightMap)| {
        let err = check_parity(cfg, &pair.0, &pair.1, 1e-4).expect_err("must not pass");
        assert!(err.contains("relative error"), "{err}");
    };

    // Rotary position: another temperature, and no query/value bias where there is one.
    let v3 = load("vit_small_patch16_dinov3_tiny");
    let good = tiny(VitConfig::dinov3_vits16());
    check_parity(&good, &v3.0, &v3.1, 1e-4).expect("the right configuration passes");
    fails(
        &VitConfig {
            pos: PosEmbed::Rope { temperature: 50.0 },
            ..good.clone()
        },
        &v3,
    );
    fails(&good, &load("vit_small_patch16_dinov3_qkvb_tiny"));

    // The learned table: its class entry perturbed, and then one patch entry. Half the channels
    // only — the same shift on every channel of a token is removed by each LayerNorm it meets
    // and never shows, which the first draft of this test found out by passing.
    let v2 = load("vit_small_patch14_dinov2_tiny");
    let good = tiny(VitConfig::dinov2_vits14([2, 3]));
    for wrong in [0usize, 16 * 25] {
        let table = v2.0.get("pos_embed").unwrap();
        let mut data = table.data().to_vec();
        data[wrong..wrong + 8].iter_mut().for_each(|v| *v += 1.0);
        let mut weights = without(&v2.0, ["pos_embed"]);
        weights.insert(
            "pos_embed",
            TensorF32::new(table.shape().to_vec(), data).unwrap(),
        );
        fails(&good, &(weights, without(&v2.1, [])));
    }

    // And the harness itself: a missing golden and a misshapen one are named as such.
    let err = check_parity(&good, &v2.0, &without(&v2.1, ["tokens"]), 1e-4).unwrap_err();
    assert!(err.contains("tokens") && !err.contains("relative"), "{err}");
    let mut reshaped = without(&v2.1, ["tokens"]);
    reshaped.insert("tokens", TensorF32::zeros(vec![2, 9, 16]));
    let err = check_parity(&good, &v2.0, &reshaped, 1e-4).unwrap_err();
    assert!(err.contains("shape"), "{err}");
}

/// Parity at ViT-S width and depth. Needs pairs written by `tools/export_timm.py <model>
/// target/golden --random-init` (or without the flag, for the released weights); skipped per
/// model when they are absent.
#[test]
fn matches_timm_golden_tokens_at_full_size() {
    let _g = serial();
    let dir = golden_dir();
    for name in MODELS {
        match load_golden_pair(&dir, name) {
            Err(why) => eprintln!(
                "skipping {name}: no golden files in {} ({why})",
                dir.display()
            ),
            Ok(_) => {
                let relative =
                    parity_for(&dir, name, 1e-3).unwrap_or_else(|e| panic!("{name}: {e}"));
                eprintln!("{name}: relative error {relative:e} against timm at full size");
            }
        }
    }
}

#[test]
fn the_harness_reads_the_file_and_tensor_names_the_exporter_writes() {
    // The two sides of the seam are a Python script and these tests, with no shared code, so
    // the names are pinned here: a rename in `tools/export_timm.py` has to break this test.
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/export_timm.py");
    let text =
        std::fs::read_to_string(&script).unwrap_or_else(|e| panic!("{}: {e}", script.display()));
    for needle in [
        "{name}.safetensors",
        "{name}.golden.safetensors",
        "\"input\"",
        "\"tokens\"",
        "forward_features",
        "--random-init",
        "--tiny",
        "name += \"_tiny\"",
        "{\"embed_dim\": 16, \"depth\": 2, \"num_heads\": 2}",
    ] {
        assert!(
            text.contains(needle),
            "{} no longer contains {needle}",
            script.display()
        );
    }
    for name in MODELS {
        assert!(config_for(name, [2, 2]).is_some(), "{name}");
        let t = config_for(&format!("{name}_tiny"), [2, 2]).unwrap();
        assert_eq!((t.dim, t.depth, t.heads), (16, 2, 2));
    }
    assert!(config_for("convnextv2_atto", [2, 2]).is_none());
}

// ============================ 5. the pyramid and the detector ============================

#[test]
fn the_pyramid_is_three_maps_at_half_one_and_two_patch_strides() {
    let _g = serial();
    let device = cpu();
    for (cfg, h, w) in [
        (tiny(VitConfig::dinov3_vits16()), 64, 96),
        (tiny(VitConfig::dinov2_vits14_reg4([4, 6])), 56, 84),
    ] {
        let backbone = VitBackbone::new(Vit::new(&cfg, &device), [8, 12, 24], &device);
        let maps = backbone.forward(to_burn::<4>(&noise([2, 3, h, w], 9), &device), false);
        assert_eq!(maps[0].dims(), [2, 8, 8, 12]);
        assert_eq!(maps[1].dims(), [2, 12, 4, 6]);
        assert_eq!(maps[2].dims(), [2, 24, 2, 3]);
    }
}

#[test]
#[should_panic(expected = "both sides must be even")]
fn an_odd_token_grid_has_no_pyramid() {
    let device = cpu();
    let pyramid = VitPyramid::new(4, [1, 2, 4], &device);
    pyramid.forward(Tensor::zeros([1, 4, 3, 4], &device));
}

/// 5x5 deepest map from a 160x160 input at patch 16, as in `tests/backend.rs`.
fn head() -> HeadConfig {
    HeadConfig {
        input_dims: 32,
        input_length: 25,
        output_dims: 4,
        output_length: 3,
        num_heads: 2,
    }
}

const SIZE: usize = 160;

fn vit_for_detector() -> VitConfig {
    VitConfig {
        dim: 32,
        depth: 2,
        heads: 2,
        registers: 1,
        ..VitConfig::dinov3_vits16()
    }
}

#[test]
fn a_detector_on_a_vit_backbone_has_the_shapes_every_other_backbone_gives_the_head() {
    let _g = serial();
    let device = cpu();
    let spec = BackboneSpec::Vit {
        cfg: vit_for_detector(),
        pretrained: None,
    };
    let model = Detector::new(&head(), &spec, BoxParam::CenterSize, false, &device).unwrap();
    let (preds, maps) =
        model.forward_with_features(to_burn::<4>(&noise([2, 3, SIZE, SIZE], 1), &device));
    for p in preds {
        assert_eq!(p.dims(), [2, 3, 4]);
    }
    assert_eq!(maps[0].dims(), [2, 8, 20, 20]);
    assert_eq!(maps[1].dims(), [2, 16, 10, 10]);
    assert_eq!(maps[2].dims(), [2, 32, 5, 5]);

    // Pretrained weights go through the same loader, and its error reaches the caller.
    let cfg = vit_for_detector();
    let weights = fake_timm_weights(&cfg, 0, 2);
    let loaded = BackboneSpec::Vit {
        cfg: cfg.clone(),
        pretrained: Some(weights.clone()),
    };
    assert!(Detector::new(&head(), &loaded, BoxParam::CenterSize, true, &device).is_ok());
    let broken = BackboneSpec::Vit {
        cfg,
        pretrained: Some(without(&weights, ["blocks.1.gamma_2"])),
    };
    let err = Detector::new(&head(), &broken, BoxParam::CenterSize, true, &device)
        .err()
        .unwrap();
    assert!(err.contains("blocks.1.gamma_2"), "{err}");
}

// ============================ 6. learning ============================

fn rect_batch() -> Batch {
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
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let (fx, fy) = (x as f32 / SIZE as f32, y as f32 / SIZE as f32);
                    let inside = fx >= b[0] && fx < b[2] && fy >= b[1] && fy < b[3];
                    let base = if inside { 0.9 - 0.2 * c as f32 } else { 0.1 };
                    img.push(base + 0.05 * r.next_f32());
                }
            }
        }
        tgt.extend_from_slice(b);
        tgt.extend_from_slice(&[0.0; 8]);
    }
    Batch {
        ids: (0..4).map(|i| i.to_string()).collect(),
        images: TensorF32::new(vec![4, 3, SIZE, SIZE], img).unwrap(),
        boxes: TensorF32::new(vec![4, 3, 4], tgt).unwrap(),
        keypoints: None,
    }
}

fn vit_trainer() -> BurnTrainer {
    let mut cfg = TrainerConfig::new(head());
    cfg.backbone = BackboneSpec::Vit {
        cfg: vit_for_detector(),
        pretrained: None,
    };
    BurnTrainer::new(cfg, cpu()).unwrap()
}

#[test]
fn a_detector_on_a_vit_backbone_overfits_four_rectangles() {
    let _guard = serial();
    let b = rect_batch();

    // The control first: the same loop at a learning rate of zero learns nothing at all, so
    // whatever the trained run gains below is the optimiser's doing and not the loop's.
    let mut still = vit_trainer();
    let start = still.train_step(&b, 0.0).unwrap().unwrap();
    let mut held = start;
    for _ in 0..5 {
        held = still.train_step(&b, 0.0).unwrap().unwrap();
    }
    assert_eq!((held.loss, held.iou), (start.loss, start.iou));

    let mut t = vit_trainer();
    let first = t.train_step(&b, 0.02).unwrap().unwrap();
    assert_eq!(
        (first.loss, first.iou),
        (start.loss, start.iou),
        "the same seed starts both runs at the same model"
    );
    let mut last = first;
    for _ in 0..400 {
        last = t.train_step(&b, 0.02).unwrap().unwrap();
    }
    eprintln!(
        "vit detector: loss {} -> {}, iou {} -> {} (at learning rate 0: iou {} -> {})",
        first.loss, last.loss, first.iou, last.iou, start.iou, held.iou
    );
    assert!(
        first.iou < 0.3,
        "an untrained detector already scores {}",
        first.iou
    );
    assert!(
        last.loss < first.loss,
        "loss {} -> {}",
        first.loss,
        last.loss
    );
    assert!(last.iou > 0.5, "iou {} -> {}", first.iou, last.iou);
}

#[test]
fn freezing_the_encoder_still_trains_the_pyramid_adapter() {
    let _guard = serial();
    let device = train_device(DeviceKind::Cpu, 21);
    let cfg = tiny(VitConfig::dinov2_vits14_reg4([4, 4]));
    let x = to_burn::<4>(&noise([2, 3, 56, 56], 8), &device);
    let target = to_burn::<4>(&noise([2, 24, 2, 2], 9), &device);
    let tokens = |b: &VitBackbone| from_burn(b.vit.forward(x.clone()).sequence());
    let deepest = |b: &VitBackbone, frozen| b.forward(x.clone(), frozen)[2].clone();

    for frozen in [true, false] {
        let backbone = VitBackbone::new(Vit::new(&cfg, &device), [6, 12, 24], &device);
        let (before_tokens, before_map) =
            (tokens(&backbone), from_burn(deepest(&backbone, frozen)));
        let mut optim = OptimSpec::default().init(None);
        let mut model = Some(backbone);
        for _ in 0..3 {
            let (m, _) = step(model.take().unwrap(), &mut optim, 1e-2, None, |b| {
                (deepest(b, frozen) - target.clone()).powi_scalar(2).mean()
            });
            model = Some(m);
        }
        let backbone = model.unwrap();
        let moved = |a: &TensorF32, b: &TensorF32| {
            a.data()
                .iter()
                .zip(b.data())
                .fold(0f32, |m, (p, q)| m.max((p - q).abs()))
        };
        let token_move = moved(&before_tokens, &tokens(&backbone));
        let map_move = moved(&before_map, &from_burn(deepest(&backbone, frozen)));
        eprintln!("frozen {frozen}: tokens moved {token_move:e}, deepest map moved {map_move:e}");
        assert!(
            map_move > 1e-3,
            "the adapter did not train (frozen {frozen})"
        );
        if frozen {
            assert_eq!(token_move, 0.0, "a frozen encoder moved");
        } else {
            assert!(token_move > 1e-4, "an unfrozen encoder did not move");
        }
    }
}
