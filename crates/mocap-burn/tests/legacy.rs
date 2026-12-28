//! Forward-pass parity of the ported legacy blocks against the PyTorch code they were ported
//! from (`BURN-3`).
//!
//! `tools/export_legacy.py` instantiates `legacy/motion_capture`'s `Backbone`,
//! `PyramidTransformerHead` and `Detection` in PyTorch, and writes each one's state dict beside
//! its inputs and outputs. The pairs are small and committed under `tests/assets`, so these
//! tests run everywhere, with no PyTorch environment. Between them the three modules contain
//! every ported block: `ConvBlock`, `BottleneckBlock`, `C2f`, `Sppf`, `AttentionBlock`,
//! `PyramidTransformer` and `LlLmAttention`.
//!
//! What this is and is not: the weights are **randomly initialised** (there is no trained
//! legacy checkpoint), with every constant-initialised tensor perturbed, so agreement says the
//! port computes the same function as the PyTorch code — layouts, padding, epsilons, the order
//! of concatenations, the attention arithmetic — and nothing about a trained model.
//!
//! The ported modules keep their fields private and have no state-dict loader, and need none
//! outside this test, so the weights go in through a [`ModuleMapper`] that follows Burn's module
//! path and translates it to the PyTorch name. Every tensor of the state dict must be consumed
//! and every Burn parameter must be found, by name.

use burn::module::{Module, ModuleMapper, Param};
use burn::prelude::*;
use mocap_burn::backbone::YoloBackbone;
use mocap_burn::convert::{from_burn, to_burn};
use mocap_burn::head::{Detection, PyramidTransformerHead};
use mocap_data::{TensorF32, WeightMap};
use mocap_vision::config::HeadConfig;
use std::collections::BTreeSet;
use std::path::PathBuf;

/// Largest deviation allowed, as a fraction of the golden tensor's largest magnitude.
/// Measured: 4.3e-7 at worst across the nine outputs. For scale, upsampling the head's memory
/// with `align_corners = false` instead of `true` moves the head's outputs by 3.2e-2 (measured
/// by making the change).
const TOLERANCE: f32 = 1e-5;

/// The positional tables are computed on both sides rather than loaded, from `sin`/`cos` of the
/// same arguments, so they agree to rounding of those functions.
const TABLE_TOLERANCE: f32 = 1e-5;

#[derive(Clone, Copy, PartialEq)]
enum Legacy {
    Backbone,
    Head,
    Detection,
}

impl Legacy {
    fn stem(self) -> &'static str {
        match self {
            Legacy::Backbone => "legacy_backbone",
            Legacy::Head => "legacy_head",
            Legacy::Detection => "legacy_detection",
        }
    }

    /// One segment of a Burn module path as the PyTorch code names it. An empty result drops
    /// the segment (enum variants have no counterpart in a state dict).
    fn segment(self, depth: usize, s: &str) -> String {
        let top = depth == 0;
        let named = match (self, top, s) {
            (Legacy::Backbone, true, "stage1") => "conv1",
            (Legacy::Backbone, true, "stage2") => "conv2",
            (Legacy::Backbone, true, "stage3") => "conv3",
            (Legacy::Backbone, true, "bn1") => "batch_norm_x1",
            (Legacy::Backbone, true, "bn2") => "batch_norm_x2",
            (Legacy::Backbone, true, "bn3") => "batch_norm_x3",
            (Legacy::Backbone, _, "Conv" | "C2f" | "Sppf") => "",
            (Legacy::Head, true, "reduce2") => "upsample_2.1",
            (Legacy::Head, true, "reduce1") => "upsample_1.1",
            (Legacy::Head, true, "pyramid2") => "pyramid_transformer_2",
            (Legacy::Head, true, "pyramid1") => "pyramid_transformer_1",
            (Legacy::Head, true, "memory_encoder3") => "memory_encoder_3.0",
            (Legacy::Head, true, "memory_encoder2") => "memory_encoder_2.0",
            (Legacy::Head, true, "memory_encoder1") => "memory_encoder_1.0",
            (Legacy::Head, true, "attention3") => "ll_lm_attention_3",
            (Legacy::Head, true, "attention2") => "ll_lm_attention_2",
            (Legacy::Head, true, "attention1") => "ll_lm_attention_1",
            (Legacy::Head, true, "predictor_sppf") => "initial_predictor.0",
            (Legacy::Head, true, "predictor_c2f_a") => "initial_predictor.1",
            (Legacy::Head, true, "predictor_c2f_b") => "initial_predictor.2",
            (Legacy::Head, false, "attention") => "attention_block",
            (Legacy::Head, false, "ll") => "ll_attention_block",
            (Legacy::Head, false, "lm") => "lm_attention_block",
            (Legacy::Head, false, "mha") => "multi_head_attention",
            (Legacy::Head, false, "norm1") => "attention_norm_1",
            (Legacy::Head, false, "ff") => "attention_ff.0",
            (Legacy::Head, false, "norm2") => "attention_norm_2",
            (Legacy::Head, false, "positional") => "positional_encoding",
            (Legacy::Head, false, "query_pos") => "query_positional_encoding",
            (Legacy::Head, false, "memory_pos") => "memory_positional_encoding",
            (Legacy::Detection, true, "class") => "class_",
            (Legacy::Detection, false, "conv1") if depth == 1 => "0",
            (Legacy::Detection, false, "conv2") if depth == 1 => "1",
            (Legacy::Detection, false, "out") if depth == 1 => "2",
            (_, false, "blocks") => "module_list",
            (_, false, "gamma") => "weight",
            (_, false, "beta") => "bias",
            (_, _, other) => other,
        };
        named.to_string()
    }
}

/// Loads a PyTorch state dict into a Burn module by walking the module tree.
struct StateDictLoader<'a> {
    model: Legacy,
    weights: &'a WeightMap,
    device: Device,
    path: Vec<String>,
    used: BTreeSet<String>,
    errors: Vec<String>,
    /// `(name, largest difference)` of every constant table compared instead of loaded.
    tables: Vec<(String, f32)>,
}

impl StateDictLoader<'_> {
    fn legacy_prefix(&self, segments: &[String]) -> String {
        segments
            .iter()
            .enumerate()
            .map(|(depth, s)| self.model.segment(depth, s))
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(".")
    }

    /// The values for the parameter at the current path, in Burn's layout for `dims`.
    fn values(&mut self, dims: &[usize]) -> Result<Vec<f32>, String> {
        let n = self.path.len();
        let leaf = self.path[n - 1].as_str();
        let in_mha = n >= 3 && self.path[n - 3] == "mha";
        let projection = self.path[n - 2].as_str();

        // PyTorch packs the query, key and value projections of `nn.MultiheadAttention` into
        // one `in_proj_{weight,bias}`, in that order.
        let (name, rows) = if in_mha && projection != "output" {
            let index = match projection {
                "query" => 0,
                "key" => 1,
                "value" => 2,
                other => return Err(format!("unknown attention projection `{other}`")),
            };
            let name = format!("{}.in_proj_{leaf}", self.legacy_prefix(&self.path[..n - 2]));
            (name, Some(index))
        } else if in_mha {
            let prefix = self.legacy_prefix(&self.path[..n - 2]);
            (format!("{prefix}.out_proj.{leaf}"), None)
        } else {
            (self.legacy_prefix(&self.path), None)
        };

        let t = self.weights.get(&name).map_err(|e| e.to_string())?;
        self.used.insert(name.clone());
        let (shape, data): (Vec<usize>, &[f32]) = match rows {
            Some(index) => {
                let d = t.shape()[0] / 3;
                let per_row: usize = t.shape()[1..].iter().product();
                let mut shape = t.shape().to_vec();
                shape[0] = d;
                (
                    shape,
                    &t.data()[index * d * per_row..(index + 1) * d * per_row],
                )
            }
            None => (t.shape().to_vec(), t.data()),
        };

        // A Linear weight is `[out, in]` in PyTorch and `[in, out]` in Burn; everything else
        // (convolutions, vectors) has the same layout on both sides.
        let linear = dims.len() == 2 && leaf == "weight";
        let expected: Vec<usize> = if linear {
            vec![dims[1], dims[0]]
        } else {
            dims.to_vec()
        };
        if shape != expected {
            return Err(format!(
                "`{name}` has shape {shape:?}, the port expects {expected:?}"
            ));
        }
        if !linear {
            return Ok(data.to_vec());
        }
        let (d_out, d_in) = (shape[0], shape[1]);
        let mut out = vec![0f32; data.len()];
        for o in 0..d_out {
            for i in 0..d_in {
                out[i * d_out + o] = data[o * d_in + i];
            }
        }
        Ok(out)
    }
}

impl ModuleMapper for StateDictLoader<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let dims = param.dims().to_vec();
        let leaf = self.path.last().cloned().unwrap_or_default();

        // The sinusoidal tables are constants both sides compute. Loading them would hide a
        // wrong table in the port, so they are compared and the port's own is kept.
        if matches!(leaf.as_str(), "positional" | "query_pos" | "memory_pos") {
            let name = self.legacy_prefix(&self.path);
            match self.weights.get_shaped(&name, &dims) {
                Ok(want) => {
                    self.used.insert(name.clone());
                    let got = from_burn(param.val());
                    let worst = got
                        .data()
                        .iter()
                        .zip(want.data())
                        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    self.tables.push((name, worst));
                }
                Err(e) => self.errors.push(e.to_string()),
            }
            return param;
        }

        match self.values(&dims) {
            Ok(data) => {
                let t = TensorF32::new(dims, data).expect("a consistent tensor");
                let device = self.device.clone();
                param.map(|_| to_burn::<D>(&t, &device))
            }
            Err(e) => {
                self.errors.push(format!("{}: {e}", self.path.join(".")));
                param
            }
        }
    }
}

struct Golden {
    golden: WeightMap,
    tables: Vec<(String, f32)>,
}

fn assets() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/assets")
}

fn read(name: &str) -> WeightMap {
    let path = assets().join(name);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (regenerate with `nix develop .#torch -c python3 tools/export_legacy.py \
             crates/mocap-burn/tests/assets`)",
            path.display()
        )
    });
    WeightMap::from_safetensors(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Loads the exported state dict into `module` and returns it with the golden tensors. Fails
/// on any Burn parameter without a PyTorch tensor and any PyTorch tensor nothing consumed.
fn load<M: Module>(model: Legacy, module: M) -> (M, Golden) {
    let weights = read(&format!("{}.safetensors", model.stem()));
    let mut loader = StateDictLoader {
        model,
        weights: &weights,
        device: Device::flex(),
        path: Vec::new(),
        used: BTreeSet::new(),
        errors: Vec::new(),
        tables: Vec::new(),
    };
    let module = module.map(&mut loader);
    assert!(
        loader.errors.is_empty(),
        "{}: {:#?}",
        model.stem(),
        loader.errors
    );
    let unused: Vec<&str> = weights
        .names()
        .filter(|n| !loader.used.contains(*n))
        .collect();
    assert!(
        unused.is_empty(),
        "{}: tensors in the state dict the port never read: {unused:?}",
        model.stem()
    );
    let golden = Golden {
        golden: read(&format!("{}.golden.safetensors", model.stem())),
        tables: loader.tables,
    };
    (module, golden)
}

/// `(largest, mean)` absolute difference and the golden's largest magnitude.
fn deviation(got: &TensorF32, want: &TensorF32) -> (f32, f32, f32) {
    assert_eq!(got.shape(), want.shape());
    let (mut worst, mut sum, mut scale) = (0f32, 0f64, 0f32);
    for (a, b) in got.data().iter().zip(want.data()) {
        let d = (a - b).abs();
        assert!(d.is_finite(), "a non-finite difference between {a} and {b}");
        worst = worst.max(d);
        sum += d as f64;
        scale = scale.max(b.abs());
    }
    (worst, (sum / got.data().len() as f64) as f32, scale)
}

fn assert_outputs_match(model: Legacy, golden: &Golden, outputs: Vec<TensorF32>) {
    let expected = golden
        .golden
        .names()
        .filter(|n| n.starts_with("output."))
        .count();
    assert_eq!(outputs.len(), expected, "{}: output count", model.stem());
    for (i, got) in outputs.iter().enumerate() {
        let name = format!("output.{i}");
        let want = golden.golden.get(&name).unwrap();
        assert_eq!(got.shape(), want.shape(), "{} `{name}`", model.stem());
        let (worst, mean, scale) = deviation(got, want);
        eprintln!(
            "{} {name} {:?}: max abs {worst:e}, mean abs {mean:e}, scale {scale:e}, \
             relative {:e}",
            model.stem(),
            want.shape(),
            worst / scale
        );
        assert!(
            worst / scale < TOLERANCE,
            "{} `{name}`: relative error {} exceeds {TOLERANCE} (max abs {worst:e}, scale \
             {scale:e})",
            model.stem(),
            worst / scale
        );
    }
}

fn input<const D: usize>(golden: &Golden, i: usize) -> Tensor<D> {
    to_burn::<D>(
        golden.golden.get(&format!("input.{i}")).unwrap(),
        &Device::flex(),
    )
}

#[test]
fn the_yolo_backbone_matches_the_legacy_pytorch_backbone_on_exported_random_weights() {
    let device = Device::flex();
    let (model, golden) = load(Legacy::Backbone, YoloBackbone::new(32, 1, 3, &device));
    let out = model.forward(input::<4>(&golden, 0));
    assert_outputs_match(
        Legacy::Backbone,
        &golden,
        out.into_iter().map(from_burn).collect(),
    );
}

#[test]
fn the_pyramid_transformer_head_matches_the_legacy_pytorch_head_on_exported_random_weights() {
    let device = Device::flex();
    let cfg = HeadConfig {
        input_dims: 16,
        input_length: 25,
        output_dims: 4,
        output_length: 2,
        num_heads: 2,
    };
    let (model, golden) = load(Legacy::Head, PyramidTransformerHead::new(&cfg, &device));

    // Eight tables: one for each of the two pyramid transformers and two for each of the three
    // LL/LM attentions. Each is the port's own, compared with the one PyTorch built.
    assert_eq!(golden.tables.len(), 8, "{:?}", golden.tables);
    for (name, worst) in &golden.tables {
        eprintln!("legacy_head table {name}: max abs {worst:e}");
        assert!(
            *worst < TABLE_TOLERANCE,
            "table `{name}` differs by {worst}"
        );
    }

    let out = model.forward([
        input::<4>(&golden, 0),
        input::<4>(&golden, 1),
        input::<4>(&golden, 2),
    ]);
    assert_outputs_match(
        Legacy::Head,
        &golden,
        out.into_iter().map(from_burn).collect(),
    );
}

#[test]
fn the_detection_head_matches_the_legacy_pytorch_detection_on_exported_random_weights() {
    let device = Device::flex();
    let (model, golden) = load(Legacy::Detection, Detection::new(8, 2, 3, &device));
    let (boxes, logits) = model.forward(input::<4>(&golden, 0));
    assert_outputs_match(
        Legacy::Detection,
        &golden,
        vec![from_burn(boxes), from_burn(logits)],
    );
}

#[test]
fn a_state_dict_with_a_tensor_missing_is_refused_by_name_rather_than_left_at_its_initial_value() {
    // The loader is test code, and a loader that silently skipped a tensor would make every
    // parity test above compare a partly random model — which could only ever fail, but for the
    // wrong stated reason. Drop one tensor and require the error to name it.
    let device = Device::flex();
    let full = read("legacy_detection.safetensors");
    let dropped = "class_.1.bn.running_var";
    let mut partial = WeightMap::new();
    for n in full.names().filter(|n| *n != dropped) {
        partial.insert(n, full.get(n).unwrap().clone());
    }
    let mut loader = StateDictLoader {
        model: Legacy::Detection,
        weights: &partial,
        device: device.clone(),
        path: Vec::new(),
        used: BTreeSet::new(),
        errors: Vec::new(),
        tables: Vec::new(),
    };
    let _ = Detection::new(8, 2, 3, &device).map(&mut loader);
    assert_eq!(loader.errors.len(), 1, "{:?}", loader.errors);
    assert!(loader.errors[0].contains(dropped), "{:?}", loader.errors);
}
