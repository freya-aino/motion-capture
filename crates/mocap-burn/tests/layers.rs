//! Shape contracts of the ported layers and heads, and that a step moves their parameters.
//!
//! The ported blocks carry two legacy shape quirks on purpose (a `C2f` whose kernel size shrinks
//! the map, and a `Detection` branch whose padded 1x1 convolution grows it). The tests below pin
//! both, so a "tidy-up" that changes them fails here rather than silently in training.

use burn::module::{Module, ModuleVisitor, Param, ParamId};
use burn::optim::GradientsParams;
use burn::prelude::*;
use mocap_burn::head::{Detection, PyramidTransformerHead};
use mocap_burn::layers::{C2f, ConvBlock, LlLmAttention, PyramidTransformer, Sppf};
use mocap_data::rng::Rng;
use mocap_nn::optim::OptimSpec;
use mocap_vision::config::HeadConfig;

/// Burn's RNG seed is global to the device, so tests that seed and initialise must not interleave
/// (see `tests/backend.rs`).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn cpu() -> Device {
    Device::flex()
}

fn head_config() -> HeadConfig {
    HeadConfig {
        input_dims: 32,
        input_length: 25,
        output_dims: 4,
        output_length: 3,
        num_heads: 2,
    }
}

/// Deterministic input of the given shape.
fn input<const D: usize>(shape: [usize; D], seed: u64, device: &Device) -> Tensor<D> {
    let mut r = Rng::new(seed);
    let n: usize = shape.iter().product();
    Tensor::from_data(
        TensorData::new(
            (0..n).map(|_| r.range_f32(-1.0, 1.0)).collect::<Vec<f32>>(),
            shape.to_vec(),
        ),
        device,
    )
}

// --- shape contracts -------------------------------------------------------------------------

#[test]
fn conv_block_applies_its_stride_and_changes_the_channel_count() {
    let _g = serial();
    let m = ConvBlock::new(3, 8, 3, 2, 1, &cpu()).valid();
    assert_eq!(
        m.forward(input([2, 3, 16, 16], 1, &cpu())).dims(),
        [2, 8, 8, 8]
    );
    let keep = ConvBlock::new(3, 5, 3, 1, 1, &cpu()).valid();
    assert_eq!(
        keep.forward(input([2, 3, 16, 16], 1, &cpu())).dims(),
        [2, 5, 16, 16]
    );
}

#[test]
fn c2f_keeps_the_map_for_kernel_one_and_shrinks_it_by_two_for_kernel_two() {
    let _g = serial();
    let x = || input([2, 8, 10, 10], 2, &cpu());
    let same = C2f::new(8, 16, 1, 2, true, &cpu()).valid();
    assert_eq!(same.forward(x()).dims(), [2, 16, 10, 10]);
    // Both inner convolutions are unpadded, so kernel 2 costs one pixel each: this is the
    // legacy quirk the head depends on (two such blocks shrink the deepest map by four).
    let shrink = C2f::new(8, 16, 2, 1, true, &cpu()).valid();
    assert_eq!(shrink.forward(x()).dims(), [2, 16, 8, 8]);
}

#[test]
fn sppf_keeps_the_map_and_sets_the_output_channels() {
    let _g = serial();
    let m = Sppf::new(8, 12, &cpu()).valid();
    assert_eq!(
        m.forward(input([2, 8, 7, 7], 3, &cpu())).dims(),
        [2, 12, 7, 7]
    );
}

#[test]
fn pyramid_transformer_returns_its_feature_map_shape() {
    let _g = serial();
    let (c, h, w) = (8usize, 5usize, 5usize);
    let m = PyramidTransformer::new(c, h * w, 2, &cpu()).valid();
    let out = m.forward(
        input([2, c, h, w], 4, &cpu()),
        input([2, c, h, w], 5, &cpu()),
    );
    assert_eq!(out.dims(), [2, c, h, w]);
}

#[test]
fn ll_lm_attention_returns_the_query_shape_whatever_the_memory_length() {
    let _g = serial();
    let (d, q, m) = (8usize, 3usize, 25usize);
    let layer = LlLmAttention::new(d, q, m, &cpu()).valid();
    let out = layer.forward(input([2, q, d], 6, &cpu()), input([2, m, d], 7, &cpu()));
    assert_eq!(out.dims(), [2, q, d]);
}

#[test]
fn pyramid_transformer_head_returns_four_predictions_coarse_to_fine() {
    let _g = serial();
    let cfg = head_config();
    let m = PyramidTransformerHead::new(&cfg, &cpu()).valid();
    // Deepest map 5x5 (input_length 25); the head upsamples twice.
    let features = [
        input([2, cfg.input_dims / 4, 20, 20], 8, &cpu()),
        input([2, cfg.input_dims / 2, 10, 10], 9, &cpu()),
        input([2, cfg.input_dims, 5, 5], 10, &cpu()),
    ];
    for out in m.forward(features) {
        assert_eq!(out.dims(), [2, cfg.output_length, cfg.output_dims]);
    }
}

#[test]
fn detection_outputs_a_map_two_pixels_larger_than_its_input() {
    let _g = serial();
    // The legacy second ConvBlock of each branch is kernel 1 with padding 1, which grows the
    // map. Ported faithfully, so the output size is (H + 2, W + 2).
    let m = Detection::new(16, 3, 5, &cpu()).valid();
    let (bbox, class) = m.forward(input([2, 16, 7, 9], 11, &cpu()));
    assert_eq!(Detection::output_hw(7, 9), (9, 11));
    assert_eq!(bbox.dims(), [2, 9, 11, 4 * 3]);
    assert_eq!(class.dims(), [2, 9, 11, 5 * 3]);
    assert_eq!((m.out_length(), m.num_classes()), (3, 5));
}

#[test]
fn detection_channel_counts_scale_with_out_length_and_classes() {
    let _g = serial();
    for (length, classes) in [(1usize, 1usize), (2, 7), (4, 2)] {
        let m = Detection::new(8, length, classes, &cpu()).valid();
        let (bbox, class) = m.forward(input([1, 8, 5, 5], 12, &cpu()));
        assert_eq!(bbox.dims(), [1, 7, 7, 4 * length]);
        assert_eq!(class.dims(), [1, 7, 7, classes * length]);
    }
}

#[test]
fn detection_outputs_are_finite_for_a_single_pixel_map() {
    let _g = serial();
    let m = Detection::new(8, 2, 3, &cpu()).valid();
    let (bbox, class) = m.forward(input([1, 8, 1, 1], 13, &cpu()));
    assert_eq!(bbox.dims(), [1, 3, 3, 8]);
    for t in [bbox, class] {
        let data = t.into_data().try_into_vec::<f32>().expect("f32 data");
        assert!(data.iter().all(|v| v.is_finite()));
    }
}

// --- gradients flow --------------------------------------------------------------------------

#[derive(Default)]
struct Snapshot(Vec<(ParamId, Vec<f32>)>);

impl ModuleVisitor for Snapshot {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        self.0.push((
            p.id,
            p.val()
                .into_data()
                .convert::<f32>()
                .try_into_vec::<f32>()
                .expect("f32 parameter data"),
        ));
    }
}

fn snapshot<M: Module>(m: &M) -> Vec<(ParamId, Vec<f32>)> {
    let mut s = Snapshot::default();
    m.visit(&mut s);
    s.0
}

/// Parameter ids that received a gradient. Non-trainable tables (the positional encodings) and
/// buffers do not, so only these are expected to move.
struct WithGrad<'a> {
    grads: &'a GradientsParams,
    ids: Vec<(ParamId, f32)>,
}

impl ModuleVisitor for WithGrad<'_> {
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        if let Some(g) = self.grads.get::<D>(p.id) {
            let biggest = g.abs().max().into_scalar::<f32>();
            self.ids.push((p.id, biggest));
        }
    }
}

/// Learning rate used by the gradient-flow assertions.
const LR: f64 = 0.1;

/// `(id, largest absolute gradient)` for every parameter that received a gradient.
fn ids_with_gradients<M: Module>(model: &M, grads: &GradientsParams) -> Vec<(ParamId, f32)> {
    let mut v = WithGrad {
        grads,
        ids: Vec::new(),
    };
    model.visit(&mut v);
    v.ids
}

/// Runs one SGD step on `loss` and asserts that every parameter which received a gradient moved.
fn assert_a_step_moves_the_parameters<M: Module>(model: M, loss: impl Fn(&M) -> Tensor<1>) {
    let mut optim = OptimSpec::Sgd {
        momentum: 0.0,
        weight_decay: 0.0,
    }
    .init(None);

    let before = snapshot(&model);
    let value = loss(&model);
    assert!(
        value.clone().into_scalar::<f32>().is_finite(),
        "the loss must be finite before a step"
    );
    let grads = GradientsParams::from_grads(value.backward(), &model);
    let with_grad = ids_with_gradients(&model, &grads);
    // Every parameter with a non-zero gradient must move. A gradient of exactly zero is a
    // genuine outcome (a LayerNorm shift under a loss that is symmetric in it, for instance),
    // so those are counted and reported instead of asserted on.
    let live: Vec<ParamId> = with_grad
        .iter()
        .filter(|(_, g)| *g > 0.0)
        .map(|(id, _)| *id)
        .collect();
    let dead = with_grad.len() - live.len();
    eprintln!(
        "{} parameters with a gradient, {dead} of them exactly zero",
        with_grad.len()
    );
    assert!(
        live.len() > 4,
        "only {} parameters received a non-zero gradient",
        live.len()
    );

    let model = optim.step(LR, model, grads);
    let after = snapshot(&model);
    assert_eq!(before.len(), after.len(), "the parameter set changed");

    let mut unrepresentable = 0usize;
    for (id, grad) in with_grad.iter().filter(|(_, g)| *g > 0.0) {
        let find = |v: &[(ParamId, Vec<f32>)]| {
            v.iter()
                .find(|(i, _)| i == id)
                .map(|(_, d)| d.clone())
                .expect("the parameter is still there after the step")
        };
        let (a, b) = (find(&before), find(&after));
        let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
        // `w - lr * g` is a no-op in f32 when the step is below the parameter's last bit; such
        // a parameter is deep in the head and its gradient is around 1e-11, so it is counted,
        // not asserted on.
        if LR as f32 * grad < f32::EPSILON * scale {
            unrepresentable += 1;
            continue;
        }
        let moved = a
            .iter()
            .zip(&b)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(
            moved > 0.0,
            "parameter {id:?} (largest gradient {grad:e}, largest value {scale:e}) did not move"
        );
    }
    eprintln!("{unrepresentable} parameters had a step too small to represent");
    assert!(
        unrepresentable * 4 < with_grad.len(),
        "{unrepresentable} of {} gradients were too small to change anything",
        with_grad.len()
    );
}

#[test]
fn a_step_moves_every_detection_parameter_that_has_a_gradient() {
    let _g = serial();
    let device = cpu().autodiff();
    let model = Detection::new(8, 2, 3, &device);
    let x = input([2, 8, 5, 5], 14, &device);
    assert_a_step_moves_the_parameters(model, |m: &Detection| {
        let (bbox, class) = m.forward(x.clone());
        bbox.powi_scalar(2).mean().reshape([1]) + class.powi_scalar(2).mean().reshape([1])
    });
}

#[test]
fn a_step_moves_every_pyramid_head_parameter_that_has_a_gradient() {
    let _g = serial();
    let device = cpu().autodiff();
    let cfg = head_config();
    let model = PyramidTransformerHead::new(&cfg, &device);
    let features = [
        input([2, cfg.input_dims / 4, 20, 20], 15, &device),
        input([2, cfg.input_dims / 2, 10, 10], 16, &device),
        input([2, cfg.input_dims, 5, 5], 17, &device),
    ];
    assert_a_step_moves_the_parameters(model, move |m: &PyramidTransformerHead| {
        let outs = m.forward(features.clone());
        outs.iter()
            .fold(None::<Tensor<1>>, |acc, o| {
                let term = o.clone().powi_scalar(2).mean().reshape([1]);
                Some(match acc {
                    Some(a) => a + term,
                    None => term,
                })
            })
            .expect("four refinement outputs")
    });
}

#[test]
fn the_pyramid_positional_tables_are_constant_across_a_step() {
    let _g = serial();
    let device = cpu().autodiff();
    // The positional tables are parameters so that they travel with a checkpoint, but they are
    // `set_require_grad(false)`: a step must leave them alone.
    let model = LlLmAttention::new(8, 3, 25, &device);
    let before = snapshot(&model);
    let loss = model
        .forward(
            input([2, 3, 8], 18, &device),
            input([2, 25, 8], 19, &device),
        )
        .powi_scalar(2)
        .mean()
        .reshape([1]);
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    let with_grad = ids_with_gradients(&model, &grads);
    let mut optim = OptimSpec::Sgd {
        momentum: 0.0,
        weight_decay: 0.0,
    }
    .init(None);
    let after = snapshot(&optim_step(&mut optim, model, grads));

    let mut constants = 0usize;
    for (id, a) in &before {
        if with_grad.iter().any(|(i, _)| i == id) {
            continue;
        }
        let b = after
            .iter()
            .find(|(i, _)| i == id)
            .map(|(_, d)| d)
            .expect("the parameter survives the step");
        assert_eq!(a, b, "gradient-free parameter {id:?} moved");
        constants += 1;
    }
    assert_eq!(constants, 2, "both positional tables must be gradient-free");
}

fn optim_step<M: Module>(
    optim: &mut burn::optim::ModuleOptimizer,
    model: M,
    grads: GradientsParams,
) -> M {
    optim.step(LR, model, grads)
}
