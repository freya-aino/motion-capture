//! Re-parameterisation at export: what folds, that it changes nothing, and what quantisation
//! costs.
//!
//! The measured numbers these tests print are the deliverable, and the SPEC records them beside
//! what produced them. Every bound asserted below is the smallest round figure above a number
//! that was measured — none of them is a round number nobody measured — and the older ones were
//! found by tightening until they failed.
//!
//! Quantisation comes in two halves and both are here: the **weights**, which need no data, and
//! the **activations**, which need a calibration pass over a fixed batch. The activation tests
//! assert that the pass visits every site exactly once, that it is deterministic, what each
//! candidate statistic costs, that a calibrated artefact survives the byte round trip exactly,
//! and that an artefact whose sites do not match the model is refused rather than run half in
//! f32.
//!
//! The BatchNorm-sync quirk from `tests/checkpoint.rs` reappears here for the same reason:
//! folding reads the running statistics, so folding a module whose statistics are still pending
//! bakes the wrong numbers with nothing to catch it.
//! `folding_the_training_module_bakes_different_numbers` pins that.

use burn::module::Module;
use burn::nn::BatchNormConfig;
use burn::prelude::*;
use mocap_burn::convnext::{ConvNextConfig, ConvNextV2};
use mocap_burn::fold::{
    ActStat, ActivationRanges, BN_EPS, Calibration, FoldError, FoldedWeights, Role, WeightDtype,
};
use mocap_burn::head::Detection;
use mocap_burn::model::{BackboneSpec, BoxParam, Detector};
use mocap_burn::trainer::{BurnTrainer, TrainerConfig};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32};
use mocap_nn::checkpoint::pack;
use mocap_train::backend::TrainBackend;
use mocap_train::export::{Calibrated, Export, ExportMeta, Precision, Tier};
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

/// The fixed, seeded batch every activation range below is calibrated on: the batch
/// [`trained`] trained on, which is what a calibration pass at export would have to hand.
fn calibration_images() -> TensorF32 {
    images(2, 5)
}

/// Loads `w` onto a fresh detector and runs it with `w`'s activation ranges installed, so every
/// tensor between the blocks is int8.
fn run_int8(w: &FoldedWeights, device: &Device) -> Vec<f32> {
    let m = w
        .apply(detector(device))
        .expect("folded weights matching the detector")
        .valid();
    w.run_quantised(|| outputs(&m, fixed_input(device)))
        .expect("the artefact's ranges to cover the model's sites")
}

/// The int8 artefact of `t`, with activation ranges calibrated under `stat`.
fn calibrated(t: &BurnTrainer, ranges: &ActivationRanges) -> FoldedWeights {
    t.export_weights()
        .quantise(WeightDtype::Int8)
        .with_activations(ranges)
        .expect("an int8 artefact takes activation ranges")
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
    assert_eq!(w.dtype().expect("one dtype"), WeightDtype::F32);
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
        assert_eq!(q.dtype().expect("one dtype"), dtype);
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
fn the_calibration_pass_visits_every_activation_site_once() {
    let _g = serial();
    let t = trained();
    let cal = t.calibrate(&calibration_images()).expect("a folded model");
    let names = cal.names();
    // One site per tensor that crosses from one block to another: the input image, the output of
    // every `ConvBlock` (the 47 folded convolutions), the output of every `AttentionBlock` (two
    // in the pyramid transformers, two in each of the three `LlLmAttention`s) and the
    // backbone's three feature maps.
    assert_eq!(names.iter().filter(|n| n.starts_with("input#")).count(), 1);
    assert_eq!(names.iter().filter(|n| n.starts_with("conv#")).count(), 47);
    assert_eq!(names.iter().filter(|n| n.starts_with("attn#")).count(), 8);
    assert_eq!(names.iter().filter(|n| n.starts_with("map#")).count(), 3);
    assert_eq!(cal.sites(), 59);
    // Named by call order, and each name is visited exactly once.
    assert_eq!(names[0], "input#0");
    let unique: std::collections::BTreeSet<&str> = names.iter().copied().collect();
    assert_eq!(unique.len(), names.len());
    // One scale per site, whichever statistic is asked for.
    assert_eq!(cal.ranges(ActStat::Peak).scales().len(), 59);
    eprintln!(
        "calibration: {} sites, {} activation values",
        cal.sites(),
        cal.values()
    );
    // What a quantile does to the scales, which is the only thing the statistic chooses.
    let mut lowered_at = Vec::new();
    for p in [0.99f32, 0.9, 0.5] {
        let (peaks, qs) = (cal.ranges(ActStat::Peak), cal.ranges(ActStat::Quantile(p)));
        let ratios: Vec<f32> = peaks
            .scales()
            .iter()
            .zip(qs.scales())
            .map(|(a, b)| b.scale / a.scale)
            .collect();
        let lowest = ratios.iter().fold(1f32, |m, r| m.min(*r));
        let lowered = ratios.iter().filter(|r| **r < 1.0).count();
        eprintln!(
            "the {p} quantile lowers {lowered} of {} scales, the most by a factor of {lowest}",
            ratios.len()
        );
        lowered_at.push((lowered, lowest));
    }
    // The SPEC quotes these in explaining why the 99th percentile deviates no more than the
    // peak although it is far from a no-op: measured 49 of 59 scales lowered, the most to
    // 0.6511591 of its peak value.
    assert_eq!(lowered_at[0].0, 49);
    assert!(
        (0.65..0.66).contains(&lowered_at[0].1),
        "the 99th percentile's lowest scale ratio is {}",
        lowered_at[0].1
    );
    // And a coarser quantile lowers every scale, by more.
    assert_eq!(lowered_at[1].0, 59);
    assert_eq!(lowered_at[2].0, 59);
    assert!(lowered_at[2].1 < lowered_at[1].1 && lowered_at[1].1 < lowered_at[0].1);
}

#[test]
fn the_calibration_pass_is_deterministic_on_a_fixed_batch() {
    let _g = serial();
    let t = trained();
    let batch = calibration_images();
    let first = t.calibrate(&batch).expect("a folded model");
    let second = t.calibrate(&batch).expect("a folded model");
    for stat in [ActStat::Peak, ActStat::Quantile(0.99)] {
        assert_eq!(
            first.ranges(stat),
            second.ranges(stat),
            "the same seeded batch through the same folded model must give the same ranges"
        );
    }
    // And the comparison is not vacuous: a different statistic of the same pass is a
    // different set of scales.
    assert_ne!(
        first.ranges(ActStat::Peak),
        first.ranges(ActStat::Quantile(0.9))
    );
}

#[test]
fn int8_activations_report_their_deviation_from_the_folded_model() {
    let _g = serial();
    let t = trained();
    let device = cpu();
    let w = t.export_weights();
    let reference = run_folded(&w, &device);
    // The same weights in both runs below, so the difference between them is the activations'
    // own contribution rather than a difference of two totals.
    let weights_only_out = run_folded(&w.quantise(WeightDtype::Int8), &device);
    let weights_only = worst(&weights_only_out, &reference);
    let cal = t.calibrate(&calibration_images()).expect("a folded model");

    // The SPEC calls the peak the default; this is where that is true.
    assert_eq!(ActStat::default(), ActStat::Peak);
    let mut measured = Vec::new();
    let mut outs: Vec<Vec<f32>> = Vec::new();
    for stat in [
        ActStat::Peak,
        ActStat::Quantile(0.99),
        ActStat::Quantile(0.9),
        ActStat::Quantile(0.5),
    ] {
        let q = calibrated(&t, &cal.ranges(stat));
        let out = run_int8(&q, &device);
        let d = worst(&out, &reference);
        let moved = worst(&out, &weights_only_out);
        eprintln!(
            "int8 weights and activations ({stat:?}): {d:e} from the f32 folded model on \
             outputs peaking at {:e}; the activations alone moved the int8 model by {moved:e}; \
             weights only: {weights_only:e}",
            peak(&reference)
        );
        // `run_quantised` refuses a site it has no range for and a range no site asked for, so
        // all 59 sites ran in int8; this says the rounding actually changed the answer.
        assert!(moved > 0.0, "{stat:?} activations changed nothing");
        outs.push(out);
        measured.push(d);
    }
    // Measured, and recorded in the SPEC. Clipping the top 1% of every activation is free at
    // this precision — the peak and the 99th percentile agree to every digit printed — and
    // clipping more costs what the bounds say: the measured figures are 8.122176e-3 for both,
    // 2.588734e-2 at the 90th percentile and 1.4437097e-1 at the median, against 8.848846e-3
    // for the weights alone. Each bound is the smallest round figure above what was measured.
    let [at_peak, at_99, at_90, at_50] = measured[..] else {
        unreachable!("four statistics were measured")
    };
    assert!(at_peak < 8.2e-3, "peak-calibrated: {at_peak:e}");
    assert!(at_99 < 8.2e-3, "99th-percentile-calibrated: {at_99:e}");
    assert!(at_90 < 2.6e-2, "90th-percentile-calibrated: {at_90:e}");
    assert!(at_50 < 1.5e-1, "median-calibrated: {at_50:e}");
    // The trade the statistic makes: clipping more of the range costs more than it buys back in
    // resolution, monotonically, which is why the default keeps the whole range.
    assert!(
        at_peak <= at_99 && at_99 < at_90 && at_90 < at_50,
        "clipping more was expected to deviate more: {at_peak:e}, {at_99:e}, {at_90:e}, {at_50:e}"
    );
    assert!(weights_only < 1e-2, "weights only: {weights_only:e}");
    // The first two figures being equal is not the two runs being equal: the 99th percentile
    // lowers 49 of the 59 scales, the most by a factor of 0.65, and the outputs differ by
    // 1.5324354e-4 — just not at the element that deviates worst, which is set by the weights.
    let between = worst(&outs[0], &outs[1]);
    eprintln!("peak-calibrated vs 99th-percentile-calibrated: {between:e}");
    assert!(
        between > 0.0 && between < 2e-4,
        "the two statistics gave outputs {between:e} apart"
    );
}

#[test]
fn a_calibrated_int8_artefact_round_trips_through_bytes() {
    let _g = serial();
    let t = trained();
    let device = cpu();
    let cal = t.calibrate(&calibration_images()).expect("a folded model");
    let q = calibrated(&t, &cal.ranges(ActStat::Peak));
    assert_eq!(q.activations().len(), 59);

    let bytes = q.into_bytes();
    let read = FoldedWeights::from_bytes(&bytes).expect("readable folded weights");
    assert_eq!(
        read.activations(),
        q.activations(),
        "the manifest must carry every activation scale"
    );
    assert_eq!(read, q, "and the tensors with them");
    assert_eq!(
        worst(&run_int8(&read, &device), &run_int8(&q, &device)),
        0.0,
        "an activation scale is written as its own decimal, so the round trip is exact"
    );
    eprintln!(
        "calibrated int8 payload: {} bytes, {} tensors, {} activation sites",
        bytes.len(),
        q.tensors().len(),
        q.activations().len()
    );
}

#[test]
fn an_artefact_and_a_model_that_disagree_on_the_sites_are_refused() {
    let _g = serial();
    let t = trained();
    let device = cpu();
    let cal = t.calibrate(&calibration_images()).expect("a folded model");
    let ranges = cal.ranges(ActStat::Peak);

    // No ranges at all: an int8 artefact that was never calibrated runs its activations in f32,
    // and asking it to run them in int8 is an error rather than a silent f32 pass.
    let plain = t.export_weights().quantise(WeightDtype::Int8);
    assert!(plain.activations().is_empty());
    assert!(matches!(
        plain.run_quantised(|| ()).expect_err("no ranges"),
        FoldError::Activations(_)
    ));

    // Ranges beside f32 or f16 weights would describe arithmetic the artefact does not run in.
    for dtype in [WeightDtype::F32, WeightDtype::F16] {
        assert!(matches!(
            t.export_weights()
                .quantise(dtype)
                .with_activations(&ranges)
                .expect_err("only an int8 artefact takes activation ranges"),
            FoldError::Activations(_)
        ));
    }

    // Ranges calibrated on another model name some of this model's sites and not others, so
    // most of the pass would run in f32. It is refused instead, by site name.
    let other = Calibration::observe(|| {
        let feature = Tensor::zeros([1, 32, 5, 5], &device);
        Detection::new(32, 3, 1, &device).forward(feature);
    });
    let q = calibrated(&t, &other.ranges(ActStat::Peak));
    let e = run_int8_err(&q, &device);
    assert!(matches!(e, FoldError::Activations(_)), "{e}");
}

/// The error [`run_int8`] would have panicked on, for the cases that must fail.
fn run_int8_err(w: &FoldedWeights, device: &Device) -> FoldError {
    let m = w
        .apply(detector(device))
        .expect("folded weights matching the detector")
        .valid();
    w.run_quantised(|| outputs(&m, fixed_input(device)))
        .expect_err("ranges that do not fit this model")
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
    let meta = |precision, calibrated| ExportMeta {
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
        calibrated,
    };
    for (precision, dtype) in [
        (Precision::F32, WeightDtype::F32),
        (Precision::F16, WeightDtype::F16),
    ] {
        let bytes = w.quantise(dtype).into_bytes();
        Export::new(meta(precision, None), bytes).expect("a valid Live artefact");
    }
    // A weight-only int8 payload is no longer a Live artefact (`BURN-8`): the envelope refuses
    // an int8 Live export that names no calibration, whatever the payload is.
    Export::new(
        meta(Precision::Int8, None),
        w.quantise(WeightDtype::Int8).into_bytes(),
    )
    .expect_err("an int8 Live artefact with f32 activations");
    // What it accepts is an int8 payload carrying calibrated activation ranges, with a header
    // that says how many and from what batch. The payload stays opaque to `Export`: that the
    // count in the header is the count in the manifest is asserted here, by the side that can
    // read both.
    let device = cpu();
    let m = w
        .apply(detector(&device))
        .expect("folded weights matching the detector");
    let cal = Calibration::observe(|| {
        m.forward(fixed_input(&device));
    });
    let bytes = w
        .quantise(WeightDtype::Int8)
        .with_activations(&cal.ranges(ActStat::Peak))
        .expect("an int8 artefact takes activation ranges")
        .into_bytes();
    let sites = FoldedWeights::from_bytes(&bytes)
        .expect("the payload reads back")
        .activations()
        .len();
    assert_eq!(sites, cal.sites());
    let calibrated = Calibrated {
        sites,
        split: "train".into(),
        size: 2,
    };
    Export::new(meta(Precision::Int8, Some(calibrated)), bytes).expect("a valid Live artefact");
}

/// `BURN-9`: `dtype()` answers for the whole artefact, not for its first tensor.
///
/// The manifest is hand-written, because nothing in this crate writes one: [`FoldedWeights::quantise`]
/// sets one dtype for every tensor, so a mixed artefact can only arrive as a foreign or edited
/// file — which is exactly the case a consumer reading the bytes back as a *verification* has to
/// catch. `mocap-cli`'s export path compares this answer against the precision it is about to
/// write into the header, and before this an artefact whose first line said `int8` and whose
/// remaining lines said `f32` passed that check and was labelled int8.
#[test]
fn a_mixed_dtype_manifest_is_refused() {
    let manifest = "folded-weights 2 2 0\n\
                    as-trained int8 0.5 2 first.weight\n\
                    as-trained f32 1 2 second.weight\n";
    // Two int8 values at scale 0.5, then two f32 values: the payload a well formed manifest of
    // these two lines declares, so nothing but the dtypes is wrong with this artefact.
    let mut payload = vec![2u8, 4];
    payload.extend_from_slice(&1.0f32.to_le_bytes());
    payload.extend_from_slice(&2.0f32.to_le_bytes());
    let bytes = pack(&[manifest.as_bytes(), &payload]);

    let w = FoldedWeights::from_bytes(&bytes).expect("a well formed manifest");
    assert_eq!(w.tensors().len(), 2);
    assert_eq!(w.tensors()[0].dtype, WeightDtype::Int8);
    assert_eq!(w.tensors()[1].dtype, WeightDtype::F32);

    let e = w.dtype().expect_err("the artefact mixes dtypes");
    assert!(matches!(e, FoldError::Mismatch(_)), "{e}");
    let text = e.to_string();
    assert!(
        text.contains("second.weight") && text.contains("first.weight"),
        "the error must name the tensor that disagrees: {text}"
    );
    assert!(text.contains("int8") && text.contains("f32"), "{text}");

    // The one consumer inside this crate refuses it for the same reason, rather than attaching
    // activation scales to an artefact whose arithmetic is not one convention.
    let empty = Calibration::observe(|| {}).ranges(ActStat::Peak);
    assert!(matches!(
        w.with_activations(&empty)
            .expect_err("a mixed artefact is not an int8 artefact"),
        FoldError::Mismatch(_)
    ));

    // The same two lines at one dtype answer, which is what the uniform case must still do.
    let uniform = "folded-weights 2 2 0\n\
                   as-trained int8 0.5 2 first.weight\n\
                   as-trained int8 1 2 second.weight\n";
    let good = pack(&[uniform.as_bytes(), &[2u8, 4, 1, 2]]);
    assert_eq!(
        FoldedWeights::from_bytes(&good)
            .expect("a well formed manifest")
            .dtype()
            .expect("one dtype"),
        WeightDtype::Int8
    );
}
