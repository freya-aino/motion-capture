//! Cross-backend numeric agreement: every ported block and model computes the same output on
//! `wgpu` as on `flex`, within a stated tolerance.
//!
//! This is the test the SPEC's `Vendor-agnostic validation` section promises and that had no
//! CPU-only stand-in. Each case builds a module **once, on `flex`**, moves a copy of it to the
//! GPU with `Module::to_device` — so both sides hold the same weights bit for bit and the
//! comparison is about the kernels, not about two backends' random generators — and runs one
//! seeded input through both.
//!
//! **Convention** (`mocap_nn::smoke`): the file compiles with and without the `wgpu` feature.
//! Each test asks the smoke check what this machine offers; without the feature or without an
//! adapter it prints `SKIP:` with the reason and returns, and a device that constructs but
//! computes the wrong answer fails. So `cargo test -p mocap-burn` needs no GPU, and
//! `cargo test -p mocap-burn --features wgpu` runs the comparison wherever a driver exists.
//!
//! **What a case prints.** One `AGREE` line: how many values were compared, the largest
//! magnitude among them, the worst absolute deviation, and that deviation as a fraction of the
//! peak — which is what is asserted. Relative to the tensor's peak rather than value by value,
//! because a per-value bound on the entries near zero would be asserting on rounding noise;
//! relative at all, because a freshly initialised backbone's deepest map peaks at 1e-8 and an
//! absolute bound would pass it whatever the GPU computed. Run with `--nocapture` to read the
//! figures; the ones the SPEC quotes were read off exactly this output.

use burn::module::Module;
use burn::prelude::*;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::convnext::{ConvNextConfig, ConvNextV2};
use mocap_burn::head::{
    Detection, PyramidTransformerHead, SegmentationHead, SimccConfig, SimccHead, SmplxHead,
};
use mocap_burn::iou::iou_loss;
use mocap_burn::layers::{
    BottleneckBlock, C2f, ConvBlock, LlLmAttention, PyramidTransformer, Sppf,
};
use mocap_burn::model::{BackboneSpec, BoxParam, Detector};
use mocap_burn::sampling::{deformable_sample, roi_align};
use mocap_burn::trainer::{BurnTrainer, TrainerConfig, detection_loss};
use mocap_data::rng::Rng;
use mocap_data::{Batch, TensorF32, WeightMap};
use mocap_nn::backend::{self, DeviceKind};
use mocap_nn::blocks::AttentionBlock;
use mocap_train::backend::TrainBackend;
use mocap_train::loss::IouKind;
use mocap_vision::cascade::{CascadeConfig, RoiConfig, SegmentationConfig, SmplxHeadConfig};
use mocap_vision::config::HeadConfig;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// The forward-pass tolerance: the worst absolute deviation as a fraction of the peak `|x|`.
///
/// Both backends are `f32` and differ in summation order (a GPU convolution and matmul
/// accumulate in a different order from the CPU's) and in the transcendental functions the
/// shader compiler supplies. The worst forward deviation measured on the one machine this has
/// run on is 1.9e-6 of the peak (`roi_align`; 1.2e-6 for a model, ConvNeXt-V2 atto's deepest
/// map), so this bound is an order above it and far below anything a wrong kernel produces.
const FORWARD_TOL: f32 = 2e-5;

/// The tolerance for anything that has been through a backward pass: a gradient, or the
/// predictions after an optimiser step. The rounding of the forward pass, the backward pass
/// and the update compound, and a gradient is a sum of terms that largely cancel. Measured:
/// 2.7e-6 of the peak or less everywhere except `SmplxHead`'s input gradient at 2.6e-4, so
/// this bound is four times the worst case and not the order of magnitude the forward one is.
const TRAINED_TOL: f32 = 1e-3;

/// One GPU at a time, and one seed at a time: Burn's seed is global to the device, and the
/// card is shared with whatever else is running.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn cpu() -> Device {
    Device::flex()
}

/// The GPU device, or `None` after printing why there is none.
///
/// The smoke check runs once per process; outcome (4), a device whose arithmetic is wrong,
/// panics rather than skips, because nothing below would mean anything on it.
fn gpu() -> Option<Device> {
    static REASON: OnceLock<Option<String>> = OnceLock::new();
    let reason = REASON.get_or_init(|| {
        let outcome = mocap_nn::smoke::check();
        assert!(
            !outcome.is_failing(),
            "a wgpu device constructed but failed the smoke operation:\n{}",
            outcome.report()
        );
        eprintln!("{}", outcome.report());
        outcome.skip_reason()
    });
    match reason {
        Some(reason) => {
            eprintln!("SKIP: {reason}");
            None
        }
        None => Some(backend::device(DeviceKind::Gpu)),
    }
}

fn noise<const D: usize>(shape: [usize; D], seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    let n: usize = shape.iter().product();
    TensorF32::new(
        shape.to_vec(),
        (0..n).map(|_| r.range_f32(-1.0, 1.0)).collect(),
    )
    .expect("consistent shape")
}

/// What one comparison measured.
struct Deviation {
    values: usize,
    peak: f32,
    worst: f32,
}

fn deviation(flex: &TensorF32, wgpu: &TensorF32) -> Deviation {
    assert_eq!(
        flex.shape(),
        wgpu.shape(),
        "the two backends disagree on a shape"
    );
    let mut d = Deviation {
        values: flex.data().len(),
        peak: 0.0,
        worst: 0.0,
    };
    for (a, b) in flex.data().iter().zip(wgpu.data()) {
        assert!(
            a.is_finite() && b.is_finite(),
            "a non-finite value: flex {a}, wgpu {b}"
        );
        d.peak = d.peak.max(a.abs());
        d.worst = d.worst.max((a - b).abs());
    }
    d
}

/// Prints the `AGREE` line for `what` and asserts the deviation is within `tol`.
fn agree(what: &str, flex: &TensorF32, wgpu: &TensorF32, tol: f32) -> f32 {
    let d = deviation(flex, wgpu);
    assert!(
        d.peak > 0.0,
        "{what}: every value is zero, so agreement would prove nothing"
    );
    let relative = d.worst / d.peak;
    eprintln!(
        "AGREE {what}: {} values, peak |x| {:e}, worst |flex - wgpu| {:e} = {relative:e} of the \
         peak",
        d.values, d.peak, d.worst
    );
    assert!(
        relative <= tol,
        "{what}: flex and wgpu differ by {:e}, which is {relative:e} of the peak {:e} and over \
         the tolerance {tol:e}",
        d.worst,
        d.peak
    );
    relative
}

/// Runs `forward` on `flex` and on the GPU with the same module and input, and compares.
fn same_on_both<M: Module, const I: usize, const O: usize>(
    what: &str,
    gpu: &Device,
    module: &M,
    input: &TensorF32,
    forward: impl Fn(&M, Tensor<I>) -> Tensor<O>,
) -> f32 {
    let on_cpu = from_burn(forward(module, to_burn::<I>(input, &cpu())));
    let moved = module.clone().to_device(gpu);
    let on_gpu = from_burn(forward(&moved, to_burn::<I>(input, gpu)));
    agree(what, &on_cpu, &on_gpu, FORWARD_TOL)
}

/// The small head every CPU test in this crate uses: a 5x5 deepest map, so 160x160 inputs.
fn small_head() -> HeadConfig {
    HeadConfig {
        input_dims: 32,
        input_length: 25,
        output_dims: 4,
        output_length: 3,
        num_heads: 2,
    }
}

/// Weights with timm's tensor names, as `tests/convnext.rs` builds them. A randomly
/// initialised `ConvNextV2` has GRN weights of zero, which would leave GRN out of the
/// comparison; these do not.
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
    w
}

// ============================ blocks ============================

#[test]
fn the_convolution_blocks_agree_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(1);
    let x = noise([2, 8, 20, 20], 1);

    let conv = ConvBlock::new(8, 16, 3, 2, 1, &cpu()).valid();
    same_on_both(
        "ConvBlock 3x3 stride 2",
        &gpu,
        &conv,
        &x,
        |m, x: Tensor<4>| m.forward(x),
    );
    let bottleneck = BottleneckBlock::new(8, 8, 3, true, &cpu()).valid();
    same_on_both(
        "BottleneckBlock",
        &gpu,
        &bottleneck,
        &x,
        |m, x: Tensor<4>| m.forward(x),
    );
    let c2f = C2f::new(8, 16, 1, 2, true, &cpu()).valid();
    same_on_both("C2f kernel 1", &gpu, &c2f, &x, |m, x: Tensor<4>| {
        m.forward(x)
    });
    let shrinking = C2f::new(8, 16, 2, 1, true, &cpu()).valid();
    same_on_both("C2f kernel 2", &gpu, &shrinking, &x, |m, x: Tensor<4>| {
        m.forward(x)
    });
    let sppf = Sppf::new(8, 16, &cpu()).valid();
    same_on_both("Sppf", &gpu, &sppf, &x, |m, x: Tensor<4>| m.forward(x));
}

/// A BatchNorm in training mode normalises by the batch's own statistics, which is a
/// different code path from the running-statistics one `valid()` takes above.
#[test]
fn a_convolution_block_in_training_mode_agrees_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(2);
    let conv = ConvBlock::new(8, 16, 3, 1, 1, &cpu());
    same_on_both(
        "ConvBlock, batch statistics",
        &gpu,
        &conv,
        &noise([4, 8, 12, 12], 2),
        |m, x: Tensor<4>| m.forward(x),
    );
}

#[test]
fn the_attention_blocks_agree_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(3);

    let attention = AttentionBlock::new(16, 4, &cpu()).valid();
    same_on_both(
        "AttentionBlock",
        &gpu,
        &attention,
        &noise([2, 12, 16], 3),
        |m, x: Tensor<3>| m.forward(x.clone(), x.clone(), x),
    );

    // The two inputs of the pyramid block travel as one tensor so the helper stays one-input:
    // the feature map, and the memory it is refined by.
    let pyramid = PyramidTransformer::new(16, 100, 4, &cpu()).valid();
    same_on_both(
        "PyramidTransformer",
        &gpu,
        &pyramid,
        &noise([2, 2, 16, 10, 10], 4),
        |m, x: Tensor<5>| {
            let [b, _, c, h, w] = x.dims();
            let half = |i| x.clone().narrow(1, i, 1).reshape([b, c, h, w]);
            m.forward(half(0), half(1))
        },
    );

    let cross = LlLmAttention::new(4, 3, 25, &cpu()).valid();
    let queries = noise([2, 3, 4], 5);
    let memory = noise([2, 25, 4], 6);
    let on_cpu = from_burn(cross.forward(to_burn(&queries, &cpu()), to_burn(&memory, &cpu())));
    let moved = cross.clone().to_device(&gpu);
    let on_gpu = from_burn(moved.forward(to_burn(&queries, &gpu), to_burn(&memory, &gpu)));
    agree("LlLmAttention", &on_cpu, &on_gpu, FORWARD_TOL);
}

// ============================ backbones ============================

#[test]
fn the_yolo_backbone_agrees_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(4);
    let backbone = mocap_burn::backbone::YoloBackbone::new(32, 1, 3, &cpu()).valid();
    let x = noise([2, 3, 160, 160], 7);
    for (i, stride) in [8, 16, 32].into_iter().enumerate() {
        same_on_both(
            &format!("YoloBackbone, stride-{stride} map"),
            &gpu,
            &backbone,
            &x,
            move |m, x: Tensor<4>| m.forward(x)[i].clone(),
        );
    }
}

/// ConvNeXt-V2 is where `BURN-6`'s four CNN ops live together: the depthwise 7x7 convolution,
/// LayerNorm, GELU and GRN. The weights are timm-named noise rather than `ConvNextV2::new`,
/// whose GRN weights start at zero and would drop GRN out of the comparison.
#[test]
fn convnext_v2_agrees_across_backends_at_the_tiny_and_the_atto_widths() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let tiny = ConvNextConfig {
        dims: [8, 16, 32, 64],
        depths: [1, 1, 2, 1],
    };
    for (name, cfg, side) in [("tiny", tiny, 64), ("atto", ConvNextConfig::atto(), 224)] {
        let model = ConvNextV2::from_weights(&cfg, &fake_timm_weights(&cfg, 8), &cpu())
            .expect("every tensor is present")
            .valid();
        let mut r = Rng::new(9);
        let x = TensorF32::new(
            vec![1, 3, side, side],
            (0..3 * side * side).map(|_| r.next_f32()).collect(),
        )
        .unwrap();
        for (i, stride) in [8, 16, 32].into_iter().enumerate() {
            same_on_both(
                &format!("ConvNextV2 {name} at {side} px, stride-{stride} map"),
                &gpu,
                &model,
                &x,
                move |m, x: Tensor<4>| m.forward(x)[i].clone(),
            );
        }
    }
}

// ============================ heads ============================

fn pyramid(batch: usize, dims: usize, side: usize, seed: u64) -> [TensorF32; 3] {
    [
        noise([batch, dims / 4, side * 4, side * 4], seed),
        noise([batch, dims / 2, side * 2, side * 2], seed + 1),
        noise([batch, dims, side, side], seed + 2),
    ]
}

fn on(maps: &[TensorF32; 3], device: &Device) -> [Tensor<4>; 3] {
    [
        to_burn(&maps[0], device),
        to_burn(&maps[1], device),
        to_burn(&maps[2], device),
    ]
}

#[test]
fn the_pyramid_transformer_head_agrees_across_backends_at_every_refinement() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(5);
    let head = PyramidTransformerHead::new(&small_head(), &cpu()).valid();
    let maps = pyramid(2, 32, 5, 10);
    let on_cpu = head.forward(on(&maps, &cpu()));
    let on_gpu = head.clone().to_device(&gpu).forward(on(&maps, &gpu));
    for (stage, (a, b)) in on_cpu.into_iter().zip(on_gpu).enumerate() {
        agree(
            &format!("PyramidTransformerHead, prediction {stage} of 4"),
            &from_burn(a),
            &from_burn(b),
            FORWARD_TOL,
        );
    }
}

#[test]
fn the_detection_head_agrees_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(6);
    let head = Detection::new(16, 2, 3, &cpu()).valid();
    let x = noise([2, 16, 10, 10], 13);
    let (boxes, logits) = head.forward(to_burn(&x, &cpu()));
    let (gpu_boxes, gpu_logits) = head.clone().to_device(&gpu).forward(to_burn(&x, &gpu));
    agree(
        "Detection, boxes",
        &from_burn(boxes),
        &from_burn(gpu_boxes),
        FORWARD_TOL,
    );
    agree(
        "Detection, class logits",
        &from_burn(logits),
        &from_burn(gpu_logits),
        FORWARD_TOL,
    );
}

#[test]
fn the_three_m2_heads_agree_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(7);

    // Instance masks at the cascade's default: eight slots, a 28 px mask, a 640 px frame.
    let seg = SegmentationHead::new(&SegmentationConfig::default(), 16, 32, &cpu())
        .expect("the default config is valid")
        .valid();
    let maps = [
        noise([1, 16, 80, 80], 14),
        noise([1, 24, 40, 40], 15),
        noise([1, 32, 20, 20], 16),
    ];
    let a = seg.forward(on(&maps, &cpu()));
    let b = seg.clone().to_device(&gpu).forward(on(&maps, &gpu));
    agree(
        "SegmentationHead, boxes",
        &from_burn(a.boxes),
        &from_burn(b.boxes),
        FORWARD_TOL,
    );
    agree(
        "SegmentationHead, scores",
        &from_burn(a.scores),
        &from_burn(b.scores),
        FORWARD_TOL,
    );
    agree(
        "SegmentationHead, mask logits",
        &from_burn(a.masks),
        &from_burn(b.masks),
        FORWARD_TOL,
    );

    // Coordinate classification at the cascade's default: 144 keypoints, 448 bins.
    let cfg = SimccConfig::from_cascade(&CascadeConfig::default(), 16, 64, 4).expect("valid");
    let simcc = SimccHead::new(&cfg, &cpu()).expect("valid").valid();
    same_on_both(
        "SimccHead, bin logits",
        &gpu,
        &simcc,
        &noise([1, 16, 14, 14], 17),
        |m, x: Tensor<4>| m.forward(x),
    );

    // SMPL-X parameters at the default: 188 values from a 14x14 RoI patch.
    let smplx = SmplxHead::new(
        &SmplxHeadConfig::default(),
        &RoiConfig::default(),
        16,
        32,
        48,
        &cpu(),
    )
    .expect("valid")
    .valid();
    same_on_both(
        "SmplxHead, flat parameters",
        &gpu,
        &smplx,
        &noise([2, 16, 14, 14], 18),
        |m, x: Tensor<4>| m.forward_flat(x),
    );
}

// ============================ losses ============================

/// Seeded valid boxes: positive width and height, inside the unit square.
fn boxes(n: usize, seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    let mut data = Vec::with_capacity(n * 4);
    for _ in 0..n {
        let (x0, y0) = (r.range_f32(0.0, 0.6), r.range_f32(0.0, 0.6));
        let (w, h) = (r.range_f32(0.05, 0.4), r.range_f32(0.05, 0.4));
        data.extend_from_slice(&[x0, y0, x0 + w, y0 + h]);
    }
    TensorF32::new(vec![n, 4], data).unwrap()
}

#[test]
fn the_iou_family_agrees_across_backends_for_every_kind() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let (pred, target) = (boxes(256, 19), boxes(256, 20));
    for kind in [
        IouKind::IoU,
        IouKind::WIoU,
        IouKind::DIoU,
        IouKind::EIoU,
        IouKind::GIoU,
        IouKind::CIoU,
    ] {
        let run = |device: &Device| {
            let (loss, iou) = iou_loss(kind, to_burn(&pred, device), to_burn(&target, device));
            (from_burn(loss), from_burn(iou))
        };
        let (cpu_loss, cpu_iou) = run(&cpu());
        let (gpu_loss, gpu_iou) = run(&gpu);
        agree(
            &format!("{kind:?} loss over 256 boxes"),
            &cpu_loss,
            &gpu_loss,
            FORWARD_TOL,
        );
        agree(
            &format!("{kind:?}, 1 - IoU over 256 boxes"),
            &cpu_iou,
            &gpu_iou,
            FORWARD_TOL,
        );
    }
}

/// The detector's loss, with its padding and degenerate-prediction masks: half the target
/// slots are padding and one prediction is collapsed, so both masked paths are taken.
#[test]
fn the_detection_loss_agrees_across_backends_with_padding_and_a_degenerate_box() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let mut target = boxes(8, 21).data().to_vec();
    for slot in [1, 3, 5, 7] {
        target[slot * 4..slot * 4 + 4].fill(0.0);
    }
    let target = TensorF32::new(vec![2, 4, 4], target).unwrap();
    let mut pred = boxes(8, 22).data().to_vec();
    pred[0..4].fill(0.5); // a collapsed prediction on a real target
    let pred = TensorF32::new(vec![2, 4, 4], pred).unwrap();

    let run = |device: &Device| {
        let preds = [(); 4].map(|_| to_burn::<3>(&pred, device));
        let (loss, iou, n) = detection_loss(&preds, to_burn(&target, device), IouKind::EIoU)
            .expect("four real targets");
        (loss.into_scalar::<f32>(), iou, n)
    };
    let (cpu_loss, cpu_iou, cpu_n) = run(&cpu());
    let (gpu_loss, gpu_iou, gpu_n) = run(&gpu);
    eprintln!(
        "AGREE detection_loss: loss flex {cpu_loss:e} wgpu {gpu_loss:e}, IoU flex {cpu_iou:e} \
         wgpu {gpu_iou:e}, {cpu_n} targets"
    );
    assert_eq!(cpu_n, gpu_n);
    assert_eq!(cpu_n, 4);
    assert!((cpu_loss - gpu_loss).abs() <= FORWARD_TOL * cpu_loss.abs());
    assert!((cpu_iou - gpu_iou).abs() <= FORWARD_TOL);
}

// ============================ the detector, and a training step ============================

const SIZE: usize = 160;

fn batch(n: usize, seed: u64) -> Batch {
    let mut r = Rng::new(seed);
    let mut boxes = vec![0.0f32; n * 3 * 4];
    for i in 0..n {
        boxes[i * 12..i * 12 + 4].copy_from_slice(&[0.2, 0.25, 0.6, 0.7]);
    }
    Batch {
        ids: (0..n).map(|i| i.to_string()).collect(),
        images: TensorF32::new(
            vec![n, 3, SIZE, SIZE],
            (0..n * 3 * SIZE * SIZE).map(|_| r.next_f32()).collect(),
        )
        .unwrap(),
        boxes: TensorF32::new(vec![n, 3, 4], boxes).unwrap(),
        keypoints: None,
    }
}

#[test]
fn the_detector_agrees_across_backends_at_all_four_stages() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(8);
    let model = Detector::new(
        &small_head(),
        &BackboneSpec::Yolo { depth: 1 },
        BoxParam::CenterSize,
        false,
        &cpu(),
    )
    .unwrap()
    .valid();
    let x = batch(2, 23).images;
    let on_cpu = model.forward(to_burn(&x, &cpu()));
    let on_gpu = model.clone().to_device(&gpu).forward(to_burn(&x, &gpu));
    for (stage, (a, b)) in on_cpu.into_iter().zip(on_gpu).enumerate() {
        agree(
            &format!("Detector (Yolo), stage {stage} boxes"),
            &from_burn(a),
            &from_burn(b),
            FORWARD_TOL,
        );
    }
}

/// The folded f32 detector — the model a Live artefact carries — on the GPU against the same
/// folded model on the CPU. Three steps of training first, so the BatchNorm statistics that
/// folding bakes into the convolutions are not the identity.
#[test]
fn the_folded_detector_agrees_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let mut trainer = BurnTrainer::new(TrainerConfig::new(small_head()), cpu()).unwrap();
    let b = batch(2, 36);
    for _ in 0..3 {
        trainer
            .train_step(&b, 0.01)
            .unwrap()
            .expect("a valid target");
    }
    let folded = trainer
        .export_weights()
        .apply(trainer.detector().valid())
        .expect("the artefact loads onto the module it was folded from");
    let on_cpu = folded.forward(to_burn(&b.images, &cpu()));
    let on_gpu = folded
        .clone()
        .to_device(&gpu)
        .forward(to_burn(&b.images, &gpu));
    for (stage, (a, b)) in on_cpu.into_iter().zip(on_gpu).enumerate() {
        agree(
            &format!("folded Detector, stage {stage} boxes"),
            &from_burn(a),
            &from_burn(b),
            FORWARD_TOL,
        );
    }
}

/// A whole optimiser step on each backend from the same state: forward, backward, and the
/// update — and with `sam_rho` set, SAM's two passes around `mocap_nn::sam`'s perturb and
/// restore. The state crosses as the checkpoint bytes `save_state` writes, which is the seam's
/// own way of moving a model, so this also says a `flex` checkpoint loads on `wgpu`.
fn a_training_step_agrees(what: &str, gpu: Device, mut cfg: TrainerConfig) {
    let mut on_cpu = BurnTrainer::new(cfg.clone(), cpu()).unwrap();
    let b = batch(4, 24);
    // Three steps on the CPU first, so the BatchNorm statistics and the momentum buffers the
    // checkpoint carries are not the ones every fresh model has.
    for _ in 0..3 {
        on_cpu
            .train_step(&b, 0.01)
            .unwrap()
            .expect("a valid target");
    }
    let state = on_cpu.save_state().unwrap();

    cfg.seed = 99; // a different initialisation, which the state must overwrite
    let mut on_gpu = BurnTrainer::new(cfg, gpu).unwrap();
    on_gpu.load_state(&state).unwrap();
    agree(
        &format!("{what}: predictions from one checkpoint"),
        &on_cpu.predict(&b.images).unwrap(),
        &on_gpu.predict(&b.images).unwrap(),
        FORWARD_TOL,
    );

    let cpu_step = on_cpu
        .train_step(&b, 0.01)
        .unwrap()
        .expect("a valid target");
    let gpu_step = on_gpu
        .train_step(&b, 0.01)
        .unwrap()
        .expect("a valid target");
    eprintln!(
        "AGREE {what}: step loss flex {:e} wgpu {:e}, IoU flex {:e} wgpu {:e}",
        cpu_step.loss, gpu_step.loss, cpu_step.iou, gpu_step.iou
    );
    assert_eq!(cpu_step.samples, gpu_step.samples);
    assert!(
        (cpu_step.loss - gpu_step.loss).abs() <= TRAINED_TOL * cpu_step.loss.abs(),
        "{what}: the step losses differ: flex {} wgpu {}",
        cpu_step.loss,
        gpu_step.loss
    );
    // What the step did to the weights, read through the predictions they now make.
    agree(
        &format!("{what}: predictions after the step"),
        &on_cpu.predict(&b.images).unwrap(),
        &on_gpu.predict(&b.images).unwrap(),
        TRAINED_TOL,
    );
}

#[test]
fn a_plain_sgd_training_step_agrees_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    a_training_step_agrees("SGD step", gpu, TrainerConfig::new(small_head()));
}

#[test]
fn a_sam_training_step_agrees_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let mut cfg = TrainerConfig::new(small_head());
    cfg.sam_rho = Some(0.05);
    a_training_step_agrees("SAM step (rho 0.05, adaptive)", gpu, cfg);
}

/// The same step through the other backbone, which is where the backward passes of the
/// depthwise convolution, LayerNorm, GELU and GRN are: the forward comparison above cannot
/// say a backward kernel exists, and the first training step attempted on this backend found
/// one that did not (`mocap_burn::sampling::needs_matmul_resize`).
#[test]
fn a_training_step_through_convnext_agrees_across_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let mut cfg = TrainerConfig::new(small_head());
    cfg.backbone = BackboneSpec::ConvNext {
        cfg: ConvNextConfig {
            dims: [4, 8, 16, 32],
            depths: [1, 1, 2, 1],
        },
        pretrained: None,
    };
    a_training_step_agrees("SGD step, ConvNeXt backbone", gpu, cfg);
}

/// Runs `loss` on one backend and returns the gradient that reaches the input.
fn input_gradient<M: Module>(
    device: &Device,
    module: &M,
    input: &TensorF32,
    loss: &impl Fn(&M, Tensor<4>) -> Tensor<1>,
) -> TensorF32 {
    let device = device.clone().autodiff();
    let module = module.clone().fork(&device);
    let x = to_burn::<4>(input, &device).require_grad();
    let grads = loss(&module, x.clone()).backward();
    from_burn(x.grad(&grads).expect("the input has a gradient"))
}

fn the_input_gradient_agrees<M: Module>(
    what: &str,
    gpu: &Device,
    module: &M,
    input: &TensorF32,
    loss: impl Fn(&M, Tensor<4>) -> Tensor<1>,
) {
    agree(
        what,
        &input_gradient(&cpu(), module, input, &loss),
        &input_gradient(gpu, module, input, &loss),
        TRAINED_TOL,
    );
}

/// The three M2 heads are wired into no trainer, so nothing above runs their backward pass.
/// Each is given a scalar loss here — the sum of its squared outputs, or for `SmplxHead` a
/// fixed random projection of them — and the gradient that
/// reaches its **input** is compared, which exercises every kernel between the two.
#[test]
fn the_three_m2_heads_backpropagate_the_same_gradient_on_both_backends() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    cpu().seed(9);

    // The segmentation head resizes twice (`resize_to`, `upsample2`), so this is also the
    // matmul resize's backward on the GPU against the native one on the CPU. The finest map
    // carries the gradient; the other two are constants of the closure.
    let seg = SegmentationHead::new(&SegmentationConfig::default(), 16, 32, &cpu())
        .expect("the default config is valid");
    let (middle, deep) = (noise([1, 24, 40, 40], 31), noise([1, 32, 20, 20], 32));
    the_input_gradient_agrees(
        "SegmentationHead, gradient at the stride-8 map",
        &gpu,
        &seg,
        &noise([1, 16, 80, 80], 30),
        |m, x| {
            let device = x.device();
            let out = m.forward([x, to_burn(&middle, &device), to_burn(&deep, &device)]);
            out.masks.powi_scalar(2).sum() + out.boxes.powi_scalar(2).sum()
        },
    );

    let cfg = SimccConfig::from_cascade(&CascadeConfig::default(), 16, 64, 4).expect("valid");
    let simcc = SimccHead::new(&cfg, &cpu()).expect("valid");
    the_input_gradient_agrees(
        "SimccHead, gradient at the RoI features",
        &gpu,
        &simcc,
        &noise([1, 16, 14, 14], 33),
        |m, x| m.forward(x).powi_scalar(2).sum(),
    );

    let smplx = SmplxHead::new(
        &SmplxHeadConfig::default(),
        &RoiConfig::default(),
        16,
        32,
        48,
        &cpu(),
    )
    .expect("valid");
    let projection = noise([2, smplx.values()], 35);
    the_input_gradient_agrees(
        "SmplxHead, gradient at the RoI patch",
        &gpu,
        &smplx,
        &noise([2, 16, 14, 14], 34),
        |m, x| {
            // A fixed random projection rather than the sum of squares, which for a head
            // starting at an output gain of 0.01 is a loss of order 1e-4. This is the worst
            // agreement in the file either way: 5.6e-4 of the peak under the sum of squares,
            // 2.6e-4 under the projection, on a gradient peaking at 8e-5 (an absolute
            // deviation of 2e-8). Why this head and not the other two is not established;
            // it is what `TRAINED_TOL` is sized by.
            let weights = to_burn::<2>(&projection, &x.device());
            (m.forward_flat(x) * weights).sum()
        },
    );
}

// ============================ BURN-6: the sampling ops ============================

/// Seeded RoIs inside a `side`-pixel frame, `[K, 5]` rows of `(batch index, x0, y0, x1, y1)`.
fn rois(k: usize, batch: usize, side: f32, seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    let mut data = Vec::with_capacity(k * 5);
    for i in 0..k {
        let (x0, y0) = (r.range_f32(0.0, side * 0.5), r.range_f32(0.0, side * 0.5));
        let (w, h) = (
            r.range_f32(side * 0.1, side * 0.5),
            r.range_f32(side * 0.1, side * 0.5),
        );
        data.extend_from_slice(&[(i % batch) as f32, x0, y0, x0 + w, y0 + h]);
    }
    TensorF32::new(vec![k, 5], data).unwrap()
}

#[test]
fn roi_align_agrees_across_backends_at_the_cascade_default() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let roi = RoiConfig::default();
    let features = noise([2, 16, 40, 40], 25);
    let boxes = rois(8, 2, 640.0, 26);
    let run = |device: &Device| from_burn(roi_align(to_burn(&features, device), &boxes, &roi));
    agree(
        "roi_align, 8 RoIs to 14x14 at stride 16",
        &run(&cpu()),
        &run(&gpu),
        FORWARD_TOL,
    );
}

#[test]
fn deformable_sampling_agrees_across_backends_forward_and_in_its_offset_gradient() {
    let _guard = serial();
    let Some(gpu) = gpu() else { return };
    let (batch, channels, queries, points) = (2, 16, 12, 4);
    let features = noise([batch, channels, 20, 20], 27);
    // Reference points well inside the map, offsets small enough to stay there and large
    // enough to cross cell boundaries.
    let mut r = Rng::new(28);
    let locations = TensorF32::new(
        vec![batch, queries, points, 2],
        (0..batch * queries * points * 2)
            .map(|_| r.range_f32(-0.8, 0.8))
            .collect(),
    )
    .unwrap();
    let weights = noise([batch, queries, points], 29);

    let run = |device: &Device| {
        let device = device.clone().autodiff();
        let loc = to_burn::<4>(&locations, &device).require_grad();
        let out = deformable_sample(
            to_burn(&features, &device),
            loc.clone(),
            burn::tensor::activation::softmax(to_burn::<3>(&weights, &device), 2),
        );
        let grads = out.clone().powi_scalar(2).sum().backward();
        let grad = loc
            .grad(&grads)
            .expect("the sampling locations have a gradient");
        (from_burn(out.inner()), from_burn(grad))
    };
    let (cpu_out, cpu_grad) = run(&cpu());
    let (gpu_out, gpu_grad) = run(&gpu);
    agree(
        "deformable_sample, forward",
        &cpu_out,
        &gpu_out,
        FORWARD_TOL,
    );
    agree(
        "deformable_sample, gradient with respect to the sampling locations",
        &cpu_grad,
        &gpu_grad,
        TRAINED_TOL,
    );
}
