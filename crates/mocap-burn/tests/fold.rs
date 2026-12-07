//! Re-parameterisation at export: what folds, that it changes nothing, and what quantisation
//! costs.
//!
//! The measured numbers these tests print are the deliverable, and the SPEC records them beside
//! what produced them. Every bound asserted below was found by tightening it until it failed,
//! so none of them is a round number nobody measured.
//!
//! The BatchNorm-sync quirk from `tests/checkpoint.rs` reappears here for the same reason:
//! folding reads the running statistics, so folding a module whose statistics are still pending
//! bakes the wrong numbers with nothing to catch it. The last test but two pins that.

use burn::module::Module;
use burn::nn::BatchNormConfig;
use burn::prelude::*;
use mocap_burn::convnext::{ConvNextConfig, ConvNextV2};
use mocap_burn::fold::{BN_EPS, FoldError, FoldedWeights, Role, WeightDtype};
use mocap_burn::model::{BackboneSpec, BoxParam, Detector};
use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32};
use mocap_train::backend::TrainBackend;
use mocap_train::export::{Export, ExportMeta, Precision, Tier};
use mocap_vision::config::HeadConfig;

/// Burn's RNG seed is global to the device, so seeded tests must not interleave.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 160 is the smallest input this head takes: the deepest map is 5x5 and `input_length` is 25.
const SIZE: usize = 160;

fn cpu() -> Device {
    Device::flex()
}

fn head() -> HeadConfig {
    HeadConfig {
        input_dims: 32,
        input_length: 25,
        output_dims: 4,
        output_length: 3,
        num_heads: 2,
    }
}

/// Off-centre brightness, so the running statistics have somewhere to move from their defaults
/// of mean 0 and variance 1 — otherwise folding a BatchNorm is the identity and proves nothing.
fn images(n: usize, seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    TensorF32::new(
        vec![n, 3, SIZE, SIZE],
        (0..n * 3 * SIZE * SIZE)
            .map(|_| 2.0 + 0.5 * r.next_f32())
            .collect(),
    )
    .expect("a well formed tensor")
}

fn batch(n: usize, seed: u64) -> Batch {
    let mut boxes = vec![0.0f32; n * 3 * 4];
    for i in 0..n {
        boxes[i * 12..i * 12 + 4].copy_from_slice(&[0.2, 0.25, 0.6, 0.7]);
    }
    Batch {
        ids: (0..n).map(|i| i.to_string()).collect(),
        images: images(n, seed),
        boxes: TensorF32::new(vec![n, 3, 4], boxes).expect("a well formed tensor"),
        keypoints: None,
    }
}

fn detector(device: &Device) -> Detector {
    Detector::new(
        &head(),
        &BackboneSpec::Yolo { depth: 1 },
        BoxParam::CenterSize,
        false,
        device,
    )
    .expect("a valid detector configuration")
}

/// A trainer a few steps in, so the weights have moved and the BatchNorm statistics are no
/// longer at their defaults.
fn trained() -> BurnTrainer {
    let mut t = BurnTrainer::new(TrainerConfig::new(head()), cpu()).expect("a valid trainer");
    let b = batch(2, 5);
    for _ in 0..3 {
        t.train_step(&b, 0.01).expect("a step").expect("metrics");
    }
    t
}

/// The fixed input every deviation below is measured on.
fn fixed_input(device: &Device) -> Tensor<4> {
    let t = images(1, 11);
    Tensor::from_data(
        TensorData::new(t.data().to_vec(), t.shape().to_vec()),
        device,
    )
}

/// All four refinement stages, flattened: a deviation hiding in a coarse stage still counts.
fn outputs(m: &Detector, x: Tensor<4>) -> Vec<f32> {
    m.forward(x)
        .into_iter()
        .flat_map(|o| {
            o.into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("f32 tensor data")
        })
        .collect()
}

/// Loads `w` onto a fresh detector and runs it. The fresh detector's own initialisation cannot
/// leak in: [`FoldedWeights::apply`] errors unless the artefact covers every parameter.
fn run_folded(w: &FoldedWeights, device: &Device) -> Vec<f32> {
    let m = w
        .apply(detector(device))
        .expect("folded weights matching the detector");
    outputs(&m.valid(), fixed_input(device))
}

fn worst(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// The largest absolute value the comparison is against, so a deviation can be read as relative
/// as well as absolute.
fn peak(a: &[f32]) -> f32 {
    a.iter().fold(0f32, |m, v| m.max(v.abs()))
}

#[test]
fn the_batchnorm_epsilon_is_still_the_default() {
    // Folding needs the epsilon, which is a plain field rather than a parameter, so a visitor
    // cannot read it and `fold` has to know it. If Burn ever changes the default, this fails
    // instead of folding with the wrong constant.
    assert_eq!(BatchNormConfig::new(4).epsilon as f32, BN_EPS);
}

#[test]
fn folding_names_the_blocks_it_folded_and_the_ones_it_only_copied() {
    let _g = serial();
    let w = FoldedWeights::fold(&detector(&cpu()));
    // 47 conv/BatchNorm pairs: every `ConvBlock` in the backbone's stages and in the head's
    // memory encoders and predictor, each one convolution with a bias after folding.
    assert_eq!(w.count(Role::FoldedConv), 47);
    assert_eq!(w.count(Role::FoldedBias), w.count(Role::FoldedConv));
    // The three trailing BatchNorms of `YoloBackbone` sit after a SiLU, so they cannot be
    // absorbed into a convolution; they collapse to a per-channel affine, two tensors each.
    assert_eq!(w.count(Role::FoldedAffine), 6);
    // Everything else — attention, LayerNorm, the biased 1x1 convolutions, the constant
    // positional tables — has nothing foldable about it and is carried verbatim.
    assert_eq!(w.count(Role::AsTrained), 124);
    assert_eq!(w.tensors().len(), 371);
    assert_eq!(w.dtype(), WeightDtype::F32);
}

#[test]
fn nothing_in_convnext_folds() {
    let _g = serial();
    // No BatchNorm anywhere: LayerNorm and GRN normalise per sample from the activations, so
    // nothing about them is constant at export. The whole backbone is carried verbatim.
    let w = FoldedWeights::fold(&ConvNextV2::new(&ConvNextConfig::atto(), &cpu()));
    assert_eq!(w.count(Role::FoldedConv), 0);
    assert_eq!(w.count(Role::FoldedAffine), 0);
    assert_eq!(w.count(Role::Neutral), 0);
    assert_eq!(w.count(Role::AsTrained), w.tensors().len());
    assert!(w.tensors().len() > 100, "the backbone has parameters");
}

#[test]
fn a_folded_detector_reproduces_the_unfolded_one() {
    let _g = serial();
    let t = trained();
    let device = cpu();
    let reference = outputs(&t.detector().valid(), fixed_input(&device));
    let folded = run_folded(&t.export_weights(), &device);

    let d = worst(&reference, &folded);
    eprintln!(
        "worst fold deviation: {d:e} on outputs peaking at {:e}",
        peak(&reference)
    );
    // Measured 1.1920929e-7, which is one ULP of an output of order one: the residue is the
    // rounding of `w * gamma / sqrt(var + eps)` done once at export instead of per forward
    // pass, plus the `var = 1 - eps` neutralisation, which is exact only to f32. Tightening
    // the bound to 1e-7 fails, so 2e-7 is the smallest round figure above what was measured.
    assert!(d < 2e-7, "folding moved the detector's output by {d:e}");
    // And the comparison is not vacuous: the outputs are not all the same number.
    assert!(peak(&reference) > 1e-2);
}

#[test]
fn export_weights_round_trips_through_bytes() {
    let _g = serial();
    let t = trained();
    let device = cpu();
    let w = t.export_weights();
    let bytes = w.into_bytes();
    let read = FoldedWeights::from_bytes(&bytes).expect("readable folded weights");
    assert_eq!(
        read, w,
        "the manifest and payload must carry the tensors exactly"
    );
    assert_eq!(
        worst(&run_folded(&w, &device), &run_folded(&read, &device)),
        0.0,
        "an f32 payload is written as raw little-endian bits, so the round trip is exact"
    );
    eprintln!(
        "payload: {} bytes for {} values in {} tensors",
        bytes.len(),
        w.numel(),
        w.tensors().len()
    );
}

#[test]
fn folding_the_training_module_bakes_different_numbers() {
    let _g = serial();
    // The failure mode `export_weights` exists to avoid, kept as a test so the handling cannot
    // silently regress. Order matters: the stale fold must happen before any `valid()` call,
    // which is what settles the pending statistics.
    let t = trained();
    let device = cpu();
    let stale = FoldedWeights::fold(t.detector());
    let synced = t.export_weights();

    let reference = outputs(&t.detector().valid(), fixed_input(&device));
    let from_synced = worst(&run_folded(&synced, &device), &reference);
    let from_stale = worst(&run_folded(&stale, &device), &reference);
    eprintln!(
        "folded from valid(): {from_synced:e}; folded from the training module: {from_stale:e}"
    );
    assert!(
        from_stale > from_synced,
        "folding the training module was expected to bake the statistics from before the last \
         forward pass, but it agreed with valid() as well as valid() did ({from_stale:e} vs \
         {from_synced:e}): has Burn started syncing on read? If so, `export_weights` no longer \
         needs `valid()` and this crate's SPEC quirk is stale."
    );
    // Measured: the stale fold is out by 5.0934613e-2, five orders of magnitude worse than
    // folding from `valid()`.
    assert!(
        from_stale > 1e-2,
        "the stale fold is out by only {from_stale:e}"
    );
}

#[test]
fn f16_and_int8_report_their_deviation_from_the_folded_model() {
    let _g = serial();
    let t = trained();
    let device = cpu();
    let w = t.export_weights();
    let reference = run_folded(&w, &device);

    // Bounds just above the measured deviations: f16 2.2989511e-4 and int8 8.848846e-3, both
    // on outputs peaking at 0.978. They are weight-only: activations stay f32.
    for (dtype, bound) in [(WeightDtype::F16, 5e-4f32), (WeightDtype::Int8, 1e-2)] {
        let q = w.quantise(dtype);
        assert_eq!(q.dtype(), dtype);
        // Quantising is not a no-op: the values really moved.
        let bytes = q.into_bytes();
        let read = FoldedWeights::from_bytes(&bytes).expect("readable folded weights");
        assert_eq!(
            read,
            q,
            "{} is held dequantised, so the bytes it writes read back identical",
            dtype.as_str()
        );
        let d = worst(&run_folded(&q, &device), &reference);
        eprintln!(
            "{} deviation from the f32 folded model: {d:e} on outputs peaking at {:e} ({} bytes)",
            dtype.as_str(),
            peak(&reference),
            bytes.len()
        );
        assert!(
            d < bound,
            "{} moved the detector's output by {d:e}",
            dtype.as_str()
        );
        assert!(d > 0.0, "{} changed nothing", dtype.as_str());
    }
}

#[test]
fn a_truncated_or_foreign_payload_is_an_error_and_not_a_panic() {
    let _g = serial();
    let bytes = FoldedWeights::fold(&detector(&cpu())).into_bytes();
    for len in [0usize, 4, 8, 64, bytes.len() / 2, bytes.len() - 1] {
        assert!(
            FoldedWeights::from_bytes(&bytes[..len]).is_err(),
            "{len} bytes of a folded artefact must not read"
        );
    }
    assert!(FoldedWeights::from_bytes(b"not an artefact at all").is_err());
}

#[test]
fn applying_weights_from_another_architecture_is_an_error() {
    let _g = serial();
    let device = cpu();
    let w = FoldedWeights::fold(&ConvNextV2::new(&ConvNextConfig::atto(), &device));
    let e = w
        .apply(detector(&device))
        .expect_err("a ConvNeXt artefact cannot load into a YOLO-backboned detector");
    assert!(matches!(e, FoldError::Mismatch(_)), "{e}");
}

#[test]
fn the_live_export_envelope_accepts_the_folded_payload() {
    let _g = serial();
    // `Export::validate` refuses an unfused Live artefact, which is defect D11. This is the
    // half of it that lives here: a payload folding produced, with metadata that says so.
    // Carrying it is `mocap-train`'s `TRAIN-3` and emitting it is `mocap-cli`'s `CLI-1`.
    let w = FoldedWeights::fold(&detector(&cpu()));
    let meta = |precision| ExportMeta {
        model: "face-detector".into(),
        backbone: "yolo".into(),
        tier: Tier::Live,
        precision,
        epoch: 0,
        input: [1, 3, SIZE, SIZE],
        max_boxes: head().output_length,
        box_param: "center_size".into(),
        fused: true,
        lookahead: 0,
    };
    for (precision, dtype) in [
        (Precision::F32, WeightDtype::F32),
        (Precision::F16, WeightDtype::F16),
        (Precision::Int8, WeightDtype::Int8),
    ] {
        let bytes = w.quantise(dtype).into_bytes();
        Export::new(meta(precision), bytes).expect("a valid Live artefact");
    }
}
