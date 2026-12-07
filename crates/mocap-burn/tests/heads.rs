//! The three M2 heads (`BURN-5`): that their shapes are the ones the `mocap-vision` config
//! declares, that their slots are the `mocap-core` topology they claim to emit, and that each
//! overfits a synthetic batch.
//!
//! Every head is fed a **synthetic feature map** rather than an image. The head is what is
//! under assertion here; backbone-through-head learning is already asserted by
//! `backend.rs::detector_overfits_four_rectangles`, and a backbone in the loop would multiply
//! the cost of a CPU training loop for nothing these tests claim.
//!
//! Each overfit test reports the quantity it is about **before and after** training, and
//! asserts on the ratio. That is deliberate: `mocap-nn`'s `RL-10` work found a convergence
//! assertion that proved nothing because a small initialisation gain left the untrained model
//! already at the target. So each test prints the untrained figure, asserts that it is large,
//! and asserts that the fitted one is a small fraction of it.

use burn::prelude::*;
use mocap_burn::head::{
    InstanceMasks, SegmentationHead, SimccConfig, SimccHead, SmplxHead, decode_simcc,
    instance_slot_values, mask_bce, mask_kernel_values, simcc_gaussian_targets, simcc_loss,
};
use mocap_core::topology;
use mocap_data::rng::Rng;
use mocap_nn::backend::{DeviceKind, train_device};
use mocap_nn::optim::{OptimSpec, step};
use mocap_vision::cascade::{CascadeConfig, RoiConfig, SegmentationConfig, SmplxHeadConfig};
use mocap_vision::outputs::{DIMS_2D, OutputContract, OutputSet, simcc_bins};
use mocap_vision::smplx::{SMPLX_JOINTS, canonical_bone};
use mocap_vision::stages::RefineConfig;

/// Burn's RNG seed is global to the device, so tests that seed and initialise models must not
/// interleave (the convention of every other test file in this crate).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn cpu() -> Device {
    Device::flex()
}

fn tensor4(shape: [usize; 4], data: Vec<f32>, device: &Device) -> Tensor<4> {
    assert_eq!(data.len(), shape.iter().product::<usize>());
    Tensor::from_data(TensorData::new(data, shape.to_vec()), device)
}

fn to_vec<const D: usize>(t: Tensor<D>) -> Vec<f32> {
    t.into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .expect("f32 data")
}

fn noise(shape: [usize; 4], seed: u64, device: &Device) -> Tensor<4> {
    let mut r = Rng::new(seed);
    let n = shape.iter().product::<usize>();
    tensor4(shape, (0..n).map(|_| r.next_f32()).collect(), device)
}

fn adam() -> burn::optim::ModuleOptimizer {
    OptimSpec::default().init(None)
}

// ============================ 1. the segmentation head ============================

#[test]
fn segmentation_shapes_are_the_ones_the_cascade_declares() {
    let _guard = serial();
    let cfg = SegmentationConfig::default();
    let head = SegmentationHead::new(&cfg, 16, 32, &cpu()).expect("the default config is valid");
    assert_eq!(head.max_instances(), cfg.max_instances);
    assert_eq!(head.mask_size(), cfg.mask_size);
    // A 640 px input at strides 8/16/32.
    let out = head.forward([
        noise([1, 16, 80, 80], 1, &cpu()),
        noise([1, 24, 40, 40], 2, &cpu()),
        noise([1, 32, 20, 20], 3, &cpu()),
    ]);
    assert_eq!(out.boxes.dims(), [1, cfg.max_instances, 4]);
    assert_eq!(out.scores.dims(), [1, cfg.max_instances]);
    assert_eq!(
        out.masks.dims(),
        [1, cfg.max_instances, cfg.mask_size, cfg.mask_size]
    );
    // Boxes come out of `BoxParam::CenterSize`, so they are in [0, 1] and ordered.
    let b = to_vec(out.boxes);
    for s in b.chunks(4) {
        assert!(
            (0.0..=1.0).contains(&s[0]) && s[0] <= s[2] && s[1] <= s[3],
            "box {s:?}"
        );
    }
}

#[test]
fn the_dynamic_kernel_is_exactly_the_two_convolutions_it_is_applied_as() {
    // 8 mask features + 2 relative coordinates -> 8 hidden -> 1, with a bias each.
    assert_eq!(mask_kernel_values(), 8 * 10 + 8 + 8 + 1);
    assert_eq!(mask_kernel_values(), 97);
    // A slot is that kernel plus a box and a score.
    assert_eq!(instance_slot_values(), 97 + 4 + 1);
}

#[test]
fn segmentation_refuses_a_config_its_mask_head_cannot_satisfy() {
    let odd = SegmentationConfig {
        mask_size: 15,
        ..SegmentationConfig::default()
    };
    assert!(SegmentationHead::new(&odd, 8, 8, &cpu()).is_err());
    let empty = SegmentationConfig {
        max_instances: 0,
        ..SegmentationConfig::default()
    };
    assert!(SegmentationHead::new(&empty, 8, 8, &cpu()).is_err());
}

/// Two instances per sample, each a rectangle. The shallow feature map carries both
/// rectangles, one per alternating channel, which is a mask feature a dynamic kernel can
/// select; the deep map carries the same at stride 4 of it.
fn rect_instances(device: &Device) -> (Tensor<4>, Tensor<4>, Tensor<4>, Tensor<3>) {
    const SAMPLES: usize = 2;
    const CH: usize = 8;
    const SHALLOW: usize = 20;
    const DEEP: usize = 5;
    const MASK: usize = 14;
    // [sample][instance] = (x0, y0, x1, y1)
    let rects = [
        [[0.05f32, 0.10, 0.45, 0.60], [0.55, 0.40, 0.95, 0.90]],
        [[0.30, 0.05, 0.70, 0.45], [0.10, 0.55, 0.60, 0.95]],
    ];
    let inside =
        |r: &[f32; 4], fx: f32, fy: f32| fx >= r[0] && fx < r[2] && fy >= r[1] && fy < r[3];
    let mut r = Rng::new(7);
    let mut map = |side: usize| {
        let mut v = Vec::with_capacity(SAMPLES * CH * side * side);
        for sample in &rects {
            for c in 0..CH {
                let rect = &sample[c % 2];
                for y in 0..side {
                    for x in 0..side {
                        let (fx, fy) = (
                            (x as f32 + 0.5) / side as f32,
                            (y as f32 + 0.5) / side as f32,
                        );
                        let base = if inside(rect, fx, fy) { 0.9 } else { 0.1 };
                        v.push(base + 0.05 * r.next_f32());
                    }
                }
            }
        }
        v
    };
    let shallow = tensor4([SAMPLES, CH, SHALLOW, SHALLOW], map(SHALLOW), device);
    let deep = tensor4([SAMPLES, CH, DEEP, DEEP], map(DEEP), device);
    let mut masks = Vec::new();
    let mut boxes = Vec::new();
    for sample in &rects {
        for rect in sample {
            for y in 0..MASK {
                for x in 0..MASK {
                    let (fx, fy) = (
                        (x as f32 + 0.5) / MASK as f32,
                        (y as f32 + 0.5) / MASK as f32,
                    );
                    masks.push(if inside(rect, fx, fy) { 1.0 } else { 0.0 });
                }
            }
            boxes.extend_from_slice(rect);
        }
    }
    (
        shallow.clone(),
        deep.clone(),
        tensor4([SAMPLES, 2, MASK, MASK], masks, device),
        Tensor::from_data(TensorData::new(boxes, vec![SAMPLES, 2, 4]), device),
    )
}

/// Intersection over union of the thresholded masks with their targets, and the mean absolute
/// box error. IoU rather than pixel accuracy: the targets are roughly a fifth positive, so an
/// all-negative mask would score 0.8 on accuracy and say nothing.
fn mask_quality(
    out: &InstanceMasks,
    target_masks: &Tensor<4>,
    target_boxes: &Tensor<3>,
) -> (f32, f32) {
    let p = to_vec(out.masks.clone());
    let t = to_vec(target_masks.clone());
    let (mut inter, mut union) = (0.0f32, 0.0f32);
    for (p, t) in p.iter().zip(&t) {
        let hit = *p > 0.0;
        let want = *t > 0.5;
        if hit && want {
            inter += 1.0;
        }
        if hit || want {
            union += 1.0;
        }
    }
    let boxes = to_vec((out.boxes.clone() - target_boxes.clone()).abs().mean());
    (inter / union.max(1.0), boxes[0])
}

#[test]
fn segmentation_head_overfits_two_instance_masks() {
    let _guard = serial();
    let device = train_device(DeviceKind::Cpu, 5);
    let cfg = SegmentationConfig {
        max_instances: 2,
        mask_size: 14,
        interval_frames: 1,
    };
    let mut head = Some(SegmentationHead::new(&cfg, 8, 8, &device).expect("a valid config"));
    let (shallow, deep, masks, boxes) = rect_instances(&device);
    let mid = noise([2, 8, 10, 10], 9, &device);
    let loss = |h: &SegmentationHead| {
        let out = h.forward([shallow.clone(), mid.clone(), deep.clone()]);
        mask_bce(out.masks, masks.clone()) + (out.boxes - boxes.clone()).abs().mean()
    };
    let untrained = mask_quality(
        &head
            .as_ref()
            .expect("built")
            .forward([shallow.clone(), mid.clone(), deep.clone()]),
        &masks,
        &boxes,
    );
    let mut optim = adam();
    let mut first = None;
    let mut last = 0.0;
    for _ in 0..300 {
        let (m, l) = step(head.take().expect("held"), &mut optim, 3e-3, None, loss);
        head = Some(m);
        first = first.or(Some(l));
        last = l;
    }
    let fitted = mask_quality(
        &head.as_ref().expect("built").forward([shallow, mid, deep]),
        &masks,
        &boxes,
    );
    eprintln!(
        "segmentation: loss {} -> {last}, mask IoU {} -> {}, box error {} -> {}",
        first.expect("three hundred steps"),
        untrained.0,
        fitted.0,
        untrained.1,
        fitted.1
    );
    assert!(last < first.expect("steps"), "the loss did not descend");
    // Non-vacuity: an untrained head's masks must not already fit, and its boxes must be far.
    assert!(untrained.0 < 0.5, "untrained mask IoU {}", untrained.0);
    assert!(untrained.1 > 0.1, "untrained box error {}", untrained.1);
    assert!(fitted.0 > 0.8, "mask IoU {} -> {}", untrained.0, fitted.0);
    assert!(
        fitted.1 < 0.25 * untrained.1,
        "box error {} -> {}",
        untrained.1,
        fitted.1
    );
}

// ============================ 2. the keypoint head ============================

#[test]
fn simcc_slots_are_the_declared_topologies_in_order() {
    let cascade = CascadeConfig::default();
    let cfg = SimccConfig::from_cascade(&cascade, 64, 128, 4).expect("the default is valid");
    // 55 canonical body + 21 hand + 68 face landmarks.
    assert_eq!(cfg.keypoints(), 55 + 21 + 68);
    assert_eq!(cfg.axes(), DIMS_2D);
    assert_eq!(
        cfg.tokens,
        cascade.roi.output_size * cascade.roi.output_size
    );
    // The bin count is *read* from the config, not computed here (`VIS-10`): the RoI covers
    // `roi_extent` pixels of the input and `mocap-vision` declares the bins over that frame.
    assert_eq!(cfg.bins, cascade.keypoint_bins);
    assert_eq!(cfg.bins, 448);
    assert_eq!(cascade.roi_extent(), 224);
    assert_eq!(cascade.keypoint_bins, simcc_bins(cascade.roi_extent()));
    // And a config that declares a different bin count is followed rather than overruled.
    let coarse = CascadeConfig {
        keypoint_bins: 256,
        ..CascadeConfig::default()
    };
    let cfg_coarse = SimccConfig::from_cascade(&coarse, 64, 128, 4).expect("256 >= 224 px");
    assert_eq!(cfg_coarse.bins, 256);

    let ranges = cfg.slot_ranges();
    assert_eq!(ranges.len(), cascade.keypoints.len());
    let mut at = 0;
    for ((set, range), declared) in ranges.iter().zip(&cascade.keypoints) {
        assert_eq!(set, declared, "the head keeps the config's order");
        assert_eq!(range.start, at, "slots are contiguous");
        let id = set.topology_id().expect("a keypoint set is a topology");
        let t = topology::topology(id).expect("mocap-core knows it");
        // The range *is* this topology's name list: one slot per name, in the list's order.
        assert_eq!(range.len(), t.len(), "{id}");
        // Which only means something if a name identifies one slot, so: no duplicates.
        for (i, name) in t.names.iter().enumerate() {
            assert_eq!(
                t.index_of(name),
                Some(i),
                "{id} slot {i} is a duplicate name"
            );
        }
        at = range.end;
    }
    assert_eq!(at, cfg.keypoints(), "every slot belongs to a declared set");
}

#[test]
fn simcc_follows_the_refine_stage_when_that_is_what_declares_it() {
    let refine = RefineConfig::default();
    let cfg = SimccConfig::from_refine(&refine, 32, 64, 4).expect("the default is valid");
    // Same 144 keypoints as the cascade, in *this* config's order: body, face, hand.
    assert_eq!(cfg.keypoints(), 55 + 68 + 21);
    assert_eq!(
        cfg.slot_ranges()
            .into_iter()
            .map(|(set, _)| set)
            .collect::<Vec<_>>(),
        refine.outputs
    );
    // The refine stage's frame is the whole crop, and its feature map the deepest one of it.
    let side = refine.crop_size / mocap_vision::stages::DEEPEST_STRIDE;
    assert_eq!(cfg.tokens, side * side);
    assert_eq!(cfg.tokens, 64);
    assert_eq!(cfg.bins, refine.keypoint_bins);
    assert_eq!(cfg.bins, 512);
    assert_eq!(refine.keypoint_bins, simcc_bins(refine.crop_size));
}

#[test]
fn simcc_output_shape_is_keypoints_by_axes_by_bins() {
    let _guard = serial();
    let cfg = SimccConfig::from_cascade(&CascadeConfig::default(), 16, 64, 4).expect("valid");
    let head = SimccHead::new(&cfg, &cpu()).expect("valid");
    let out = head.forward(noise([1, 16, 14, 14], 4, &cpu()));
    assert_eq!(out.dims(), [1, cfg.keypoints(), cfg.axes(), cfg.bins]);
    assert_eq!(decode_simcc(out).dims(), [1, cfg.keypoints(), cfg.axes()]);
}

#[test]
fn simcc_refuses_a_set_it_cannot_classify_and_a_mixed_dimensionality() {
    let base = SimccConfig::from_cascade(&CascadeConfig::default(), 16, 64, 4).expect("valid");
    let blendshapes = SimccConfig {
        contracts: vec![OutputContract::new(OutputSet::FaceBlendshapes, 1)],
        ..base.clone()
    };
    assert!(SimccHead::new(&blendshapes, &cpu()).is_err());
    let mixed = SimccConfig {
        contracts: vec![
            OutputContract::new(OutputSet::Hand, 2),
            OutputContract::new(OutputSet::BodyCoco17, 3),
        ],
        ..base.clone()
    };
    assert!(SimccHead::new(&mixed, &cpu()).is_err());
    let one_bin = SimccConfig { bins: 1, ..base };
    assert!(SimccHead::new(&one_bin, &cpu()).is_err());

    // The declared count is validated by the config that declares it, before this crate sees
    // it: fewer bins than the pixels the head classifies is refused by field name (`VIS-10`).
    let coarser_than_its_pixels = CascadeConfig {
        keypoint_bins: 223,
        ..CascadeConfig::default()
    };
    assert_eq!(coarser_than_its_pixels.roi_extent(), 224);
    let e = coarser_than_its_pixels
        .validate()
        .expect_err("223 bins over 224 px");
    assert_eq!(e.field(), Some("keypoint_bins"));
    assert!(
        SimccConfig::from_cascade(&coarser_than_its_pixels, 16, 64, 4).is_err(),
        "the head refuses what the config refuses"
    );
}

#[test]
fn a_gaussian_target_is_a_distribution_peaked_on_its_coordinate() {
    let bins = 32;
    let coords = [0.0f32, 0.5, 1.0];
    let t = simcc_gaussian_targets(&coords, 3, bins, 1.5, [3, 1, 1, bins], &cpu());
    let v = to_vec(t);
    for (row, c) in v.chunks(bins).zip(coords) {
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "row sums to {sum}");
        let peak = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("non-empty")
            .0;
        assert_eq!(peak, (c * (bins - 1) as f32).round() as usize);
    }
    // Decoding the target distribution itself returns the coordinate, to within a bin.
    let logits = simcc_gaussian_targets(&coords, 3, bins, 1.5, [3, 1, 1, bins], &cpu());
    let back = to_vec(decode_simcc(logits));
    for (got, want) in back.iter().zip(coords) {
        assert!(
            (got - want).abs() <= 1.0 / (bins - 1) as f32,
            "{got} vs {want}"
        );
    }
}

/// A hand that translates: each sample's feature map is a Gaussian bump at one location, and
/// the 21 keypoint targets are that location plus a fixed per-keypoint offset. Learnable (read
/// the bump, add the offset) rather than memorisable, and far from where an untrained head
/// starts, which is the middle of every axis.
fn translating_hand(device: &Device) -> (Tensor<4>, Vec<f32>, SimccConfig) {
    const SAMPLES: usize = 4;
    const CH: usize = 8;
    const SIDE: usize = 7;
    const K: usize = 21;
    let centres = [(0.25f32, 0.3f32), (0.7, 0.25), (0.3, 0.75), (0.75, 0.7)];
    let mut r = Rng::new(21);
    let mut feats = Vec::new();
    for (cx, cy) in centres {
        for c in 0..CH {
            for y in 0..SIDE {
                for x in 0..SIDE {
                    let (fx, fy) = (
                        (x as f32 + 0.5) / SIDE as f32,
                        (y as f32 + 0.5) / SIDE as f32,
                    );
                    let d2 = (fx - cx).powi(2) + (fy - cy).powi(2);
                    let bump = (-d2 / 0.02).exp() * (0.5 + 0.1 * c as f32);
                    feats.push(bump + 0.05 * r.next_f32());
                }
            }
        }
    }
    // Fixed per-keypoint offsets, the same hand in every sample.
    let mut off = Rng::new(99);
    let offsets: Vec<(f32, f32)> = (0..K)
        .map(|_| (0.3 * (off.next_f32() - 0.5), 0.3 * (off.next_f32() - 0.5)))
        .collect();
    let mut coords = Vec::with_capacity(SAMPLES * K * 2);
    for (cx, cy) in centres {
        for (dx, dy) in &offsets {
            coords.push((cx + dx).clamp(0.05, 0.95));
            coords.push((cy + dy).clamp(0.05, 0.95));
        }
    }
    let cfg = SimccConfig {
        contracts: vec![OutputContract::new(OutputSet::Hand, DIMS_2D)],
        in_channels: CH,
        tokens: SIDE * SIDE,
        embed_dims: 32,
        num_heads: 2,
        bins: 32,
    };
    (
        tensor4([SAMPLES, CH, SIDE, SIDE], feats, device),
        coords,
        cfg,
    )
}

#[test]
fn keypoint_head_overfits_a_synthetic_hand() {
    let _guard = serial();
    let device = train_device(DeviceKind::Cpu, 11);
    let (feats, coords, cfg) = translating_hand(&device);
    let samples = feats.dims()[0];
    let shape = [samples, cfg.keypoints(), cfg.axes(), cfg.bins];
    let targets = simcc_gaussian_targets(&coords, coords.len(), cfg.bins, 1.5, shape, &device);
    let mut head = Some(SimccHead::new(&cfg, &device).expect("a valid config"));
    let loss = |h: &SimccHead| simcc_loss(h.forward(feats.clone()), targets.clone());
    let error = |h: &SimccHead| {
        let got = to_vec(decode_simcc(h.forward(feats.clone())));
        got.iter()
            .zip(&coords)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / coords.len() as f32
    };
    let untrained = error(head.as_ref().expect("built"));
    let mut optim = adam();
    let mut first = None;
    let mut last = 0.0;
    for _ in 0..400 {
        let (m, l) = step(head.take().expect("held"), &mut optim, 5e-3, None, loss);
        head = Some(m);
        first = first.or(Some(l));
        last = l;
    }
    let fitted = error(head.as_ref().expect("built"));
    // The bin grid is 1/(bins - 1) wide, so argmax decoding cannot do better than half of it.
    let floor = 0.5 / (cfg.bins - 1) as f32;
    eprintln!(
        "keypoints: loss {} -> {last}, decoded error {untrained} -> {fitted} (bin floor {floor})",
        first.expect("four hundred steps")
    );
    assert!(last < first.expect("steps"), "the loss did not descend");
    // The cross-entropy of a distribution against itself is that distribution's own entropy,
    // which for a Gaussian label of `sigma` bins is `0.5 * ln(2 * pi * e * sigma^2)` — 1.8245
    // at sigma = 1.5. A cross-entropy that reaches it means the predicted distribution *is*
    // the target rather than merely nearer it, which is a sharper claim than a decrease and
    // is why this loss plateaus well above zero.
    let entropy = 0.5 * (2.0 * std::f32::consts::PI * std::f32::consts::E * 1.5f32.powi(2)).ln();
    assert!(
        last < 1.01 * entropy,
        "cross-entropy {last} against a target entropy of {entropy}"
    );
    assert!(untrained > 0.15, "untrained decoded error {untrained}");
    assert!(
        fitted < 0.25 * untrained,
        "decoded error {untrained} -> {fitted}"
    );
    assert!(
        fitted < 4.0 * floor,
        "decoded error {fitted}, floor {floor}"
    );
}

// ============================ 3. the SMPL-X head ============================

fn roi() -> RoiConfig {
    RoiConfig {
        output_size: 4,
        sampling_ratio: 2,
        stride: 16,
    }
}

#[test]
fn smplx_widths_are_the_config_and_the_canonical_topology() {
    let _guard = serial();
    let cfg = SmplxHeadConfig::default();
    let head = SmplxHead::new(&cfg, &RoiConfig::default(), 16, 32, 48, &cpu()).expect("valid");
    // 3 * 55 pose + 10 shape + 10 expression + 3 camera.
    assert_eq!(head.values(), cfg.values());
    assert_eq!(head.values(), 3 * SMPLX_JOINTS + 10 + 10 + 3);
    // The pose is one axis-angle triple per SMPL-X joint, and that is the Canonical Rig's
    // deform-bone count: every row the head emits names one.
    assert_eq!(
        SMPLX_JOINTS,
        topology::topology(topology::CANONICAL_BODY)
            .expect("mocap-core knows it")
            .len()
    );
    let out = head.forward(noise([2, 16, 14, 14], 6, &cpu()));
    assert_eq!(out.pose.dims(), [2, SMPLX_JOINTS, 3]);
    assert_eq!(out.shape.dims(), [2, cfg.shape_coeffs]);
    assert_eq!(
        out.expression
            .expect("the default asks for expression")
            .dims(),
        [2, cfg.expression_coeffs]
    );
    assert_eq!(
        out.camera.expect("the default asks for a camera").dims(),
        [2, 3]
    );
    for j in 0..SMPLX_JOINTS {
        assert!(canonical_bone(j).is_some(), "pose row {j} names no bone");
    }
}

#[test]
fn smplx_omits_the_blocks_its_config_switches_off() {
    let _guard = serial();
    let cfg = SmplxHeadConfig {
        shape_coeffs: 16,
        expression_coeffs: 0,
        camera: false,
    };
    let head = SmplxHead::new(&cfg, &roi(), 8, 16, 16, &cpu()).expect("valid");
    assert_eq!(head.values(), 3 * SMPLX_JOINTS + 16);
    let out = head.forward(noise([1, 8, 4, 4], 8, &cpu()));
    assert_eq!(out.shape.dims(), [1, 16]);
    assert!(out.expression.is_none() && out.camera.is_none());
    // A config `mocap-vision` refuses is refused here too, rather than built at a wrong width.
    let too_many = SmplxHeadConfig {
        shape_coeffs: 301,
        ..SmplxHeadConfig::default()
    };
    assert!(SmplxHead::new(&too_many, &roi(), 8, 16, 16, &cpu()).is_err());
}

#[test]
fn smplx_head_overfits_synthetic_parameters() {
    let _guard = serial();
    let device = train_device(DeviceKind::Cpu, 13);
    let cfg = SmplxHeadConfig {
        shape_coeffs: 4,
        expression_coeffs: 2,
        camera: true,
    };
    let head = SmplxHead::new(&cfg, &roi(), 8, 32, 64, &device).expect("valid");
    let values = head.values();
    let mut head = Some(head);
    let instances = 4;
    let patches = noise([instances, 8, 4, 4], 17, &device);
    let mut r = Rng::new(31);
    let target: Vec<f32> = (0..instances * values)
        .map(|_| 2.0 * r.next_f32() - 1.0)
        .collect();
    let mean_abs = target.iter().map(|v| v.abs()).sum::<f32>() / target.len() as f32;
    let targets: Tensor<2> =
        Tensor::from_data(TensorData::new(target, vec![instances, values]), &device);
    let loss = |h: &SmplxHead| {
        (h.forward_flat(patches.clone()) - targets.clone())
            .abs()
            .mean()
    };
    let error = |h: &SmplxHead| to_vec(loss(h))[0];
    let untrained = error(head.as_ref().expect("built"));
    let mut optim = adam();
    let mut first = None;
    let mut last = 0.0;
    for _ in 0..400 {
        let (m, l) = step(head.take().expect("held"), &mut optim, 5e-3, None, loss);
        head = Some(m);
        first = first.or(Some(l));
        last = l;
    }
    let fitted = error(head.as_ref().expect("built"));
    eprintln!(
        "smplx: loss {} -> {last}, mean absolute parameter error {untrained} -> {fitted} \
         (targets average {mean_abs} in magnitude)",
        first.expect("four hundred steps")
    );
    // Non-vacuity, which is the whole point of printing `mean_abs`: the MLP's output gain is
    // 0.01, so an untrained head emits almost exactly zero and its error *is* the targets'
    // mean magnitude. A target set near zero would have made the fit below meaningless.
    assert!(mean_abs > 0.3, "targets average {mean_abs}");
    assert!(
        (untrained - mean_abs).abs() < 0.05,
        "untrained error {untrained} should be the targets' magnitude {mean_abs}"
    );
    assert!(last < first.expect("steps"), "the loss did not descend");
    assert!(fitted < 0.1 * untrained, "error {untrained} -> {fitted}");
}
