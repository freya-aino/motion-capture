use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::convnext::{ConvNextConfig, ConvNextV2};
use mocap_data::rng::Rng;
use mocap_data::{TensorF32, WeightMap};
use std::path::PathBuf;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn tiny() -> ConvNextConfig {
    ConvNextConfig {
        dims: [8, 16, 32, 64],
        depths: [1, 1, 2, 1],
    }
}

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
    put("head.fc.weight".into(), &[10, cfg.dims[3]]);
    w
}

#[test]
fn loads_timm_named_weights_and_produces_the_expected_maps() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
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
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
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
    let mut partial = WeightMap::new();
    for n in full.names().filter(|n| *n != "stages.1.downsample.1.bias") {
        partial.insert(n, full.get(n).unwrap().clone());
    }
    let err = ConvNextV2::from_weights(&cfg, &partial, &device)
        .err()
        .unwrap();
    assert!(err.contains("stages.1.downsample.1.bias"), "{err}");
}

/// Numerical parity against timm. Needs the files written by `tools/export_timm.py`
/// (`MOCAP_GOLDEN_DIR`, default `target/golden`); skipped when they are absent.
#[test]
fn matches_timm_golden_activations() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let dir = std::env::var("MOCAP_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden"));
    let name = std::env::var("MOCAP_GOLDEN_MODEL").unwrap_or_else(|_| "convnextv2_atto".into());
    let (Ok(w), Ok(g)) = (
        std::fs::read(dir.join(format!("{name}.safetensors"))),
        std::fs::read(dir.join(format!("{name}.golden.safetensors"))),
    ) else {
        eprintln!("skipping: no golden files in {}", dir.display());
        return;
    };
    let weights = WeightMap::from_safetensors(&w).unwrap();
    let golden = WeightMap::from_safetensors(&g).unwrap();
    let cfg = match name.as_str() {
        "convnextv2_femto" => ConvNextConfig::femto(),
        _ => ConvNextConfig::atto(),
    };
    let device = Device::flex();
    let model = ConvNextV2::from_weights(&cfg, &weights, &device).unwrap();
    let out = model.forward(to_burn::<4>(golden.get("input").unwrap(), &device));
    for (i, o) in out.into_iter().enumerate() {
        let got = from_burn(o);
        let want = golden.get(&format!("feature.{}", i + 1)).unwrap();
        assert_eq!(got.shape(), want.shape());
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
        eprintln!("feature.{}: max abs err {worst:e} (scale {scale:e})", i + 1);
        assert!(
            worst / scale < 1e-3,
            "feature.{} relative error {}",
            i + 1,
            worst / scale
        );
    }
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

    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let dir = std::env::var("MOCAP_GOLDEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden"));
    let Ok(w) = std::fs::read(dir.join("convnextv2_atto.safetensors")) else {
        eprintln!("skipping: no golden files in {}", dir.display());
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
    for _ in 0..150 {
        last = t.train_step(&batch, 0.02).unwrap().unwrap();
    }
    eprintln!(
        "frozen head-only: iou {} -> {}, loss {} -> {}",
        first.iou, last.iou, first.loss, last.loss
    );
    assert!(last.iou > 0.4, "iou {} -> {}", first.iou, last.iou);
}
