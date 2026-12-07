//! Re-parameterisation: folding at export, and the inference-weight artefact.
//!
//! [`FoldedWeights`] is the complete, inference-only parameter set of a model: every tensor an
//! inference module loads, named by its module path, with the BatchNorm arithmetic already
//! done. [`BurnTrainer::export_weights`](crate::trainer::BurnTrainer::export_weights) is the
//! entry point; `mocap-train`'s export envelope carries [`FoldedWeights::into_bytes`] as its
//! opaque payload.
//!
//! **What folds here.** Only one pattern in this crate can be folded, and it is the classic
//! one: the biasless convolution followed by BatchNorm inside
//! [`ConvBlock`](mocap_nn::blocks::ConvBlock), which every other convolutional block in the
//! crate is built from (`BottleneckBlock`, `C2f`, `Sppf`, `Detection`'s branches,
//! `YoloBackbone`'s stages, the head's memory encoders and predictor). With `s = gamma / sqrt(var + eps)` the pair
//! becomes one convolution `W' = W * s` with bias `b' = beta - mean * s`. The three trailing
//! BatchNorms of [`YoloBackbone`](crate::backbone::YoloBackbone) sit after a SiLU rather than
//! after a convolution, so they cannot be absorbed into one; they collapse to a per-channel
//! affine instead, which is all a BatchNorm is at inference.
//!
//! **What does not fold, and why.** No multi-branch block in this crate collapses into a
//! single plain convolution. `BottleneckBlock`, `C2f` and `Sppf` are multi-branch, but SiLU
//! sits on every branch and `C2f`/`Sppf` concatenate rather than sum, so there is no linear
//! algebra to do: a RepVGG-style parallel 3x3 + 1x1 + identity sum, which is what
//! re-parameterisation usually means, does not exist here yet (the Live student the SPEC's
//! backbone section plans is where it would appear). `ConvNextV2` has no BatchNorm at all —
//! LayerNorm and GRN normalise per sample, from the activations, so nothing about them is
//! constant at export — and the attention blocks end in LayerNorm for the same reason.
//! Everything that does not fold is carried verbatim, as [`Role::AsTrained`].
//!
//! **The BatchNorm-sync quirk is load-bearing here.** Folding reads the running statistics, and
//! on an autodiff device those are only materialised by `Module::valid()` (see the quirk list in
//! this crate's SPEC and `tests/checkpoint.rs`). Folding the training module instead bakes the
//! statistics as they were *before* the last forward pass, silently. `export_weights` therefore
//! folds `valid()`, and `tests/fold.rs` asserts that the two disagree so the handling cannot
//! regress unnoticed.
//!
//! **Applying folded weights back.** [`FoldedWeights::apply`] writes the tensors onto a module
//! by path, so the folded model runs through the same code as the trained one. The folded bias
//! travels in `bn.beta` and the BatchNorm it came from is neutralised to the identity
//! (`gamma = 1`, `mean = 0`, `var = 1 - eps`, so that `sqrt(var + eps) = 1`) rather than
//! removed, because `ConvBlock` builds its convolution with `bias = false` and lives in
//! `mocap-nn`: there is no bias parameter to write to. The *artefact* holds one weight and one
//! bias per folded layer, which is what an engine would emit as a single convolution; the extra
//! per-channel constants are what lets the same bytes load into the training module.

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param};
use burn::prelude::*;
use burn::tensor::f16;
use mocap_nn::checkpoint::{pack, unpack};
use std::collections::HashMap;

/// `BatchNormConfig`'s default epsilon, which every BatchNorm in this crate is built with.
///
/// It is not a parameter, so a visitor cannot read it and folding has to know it.
/// `the_batchnorm_epsilon_is_still_the_default` in `tests/fold.rs` pins it against
/// `BatchNormConfig`, so a Burn change cannot move it without failing a test.
pub const BN_EPS: f32 = 1e-5;

/// Container type the `Module` derive reports for the struct owning a field.
const CONV_BLOCK: &str = "Struct:ConvBlock";
const BATCH_NORM: &str = "Struct:BatchNorm";

#[derive(Debug, thiserror::Error)]
pub enum FoldError {
    #[error("malformed folded weights: {0}")]
    Format(String),
    #[error("folded weights do not match the module: {0}")]
    Mismatch(String),
}

/// Numeric format a tensor is stored in. `f32` is the reference; the two others are the
/// optional quantisation the SPEC's inference section evaluates per model, and each reports its
/// own measured deviation in `tests/fold.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightDtype {
    F32,
    /// IEEE half, one tensor's values rounded elementwise. No scale.
    F16,
    /// Per-tensor symmetric int8: `value = q * scale`, `scale = max|w| / 127`. Weights only;
    /// activations stay f32.
    Int8,
}

impl WeightDtype {
    pub fn as_str(self) -> &'static str {
        match self {
            WeightDtype::F32 => "f32",
            WeightDtype::F16 => "f16",
            WeightDtype::Int8 => "int8",
        }
    }

    fn parse(s: &str) -> Option<WeightDtype> {
        match s {
            "f32" => Some(WeightDtype::F32),
            "f16" => Some(WeightDtype::F16),
            "int8" => Some(WeightDtype::Int8),
            _ => None,
        }
    }

    fn bytes_per_value(self) -> usize {
        match self {
            WeightDtype::F32 => 4,
            WeightDtype::F16 => 2,
            WeightDtype::Int8 => 1,
        }
    }
}

/// What folding did to a tensor. Recorded per tensor so the artefact says which layers were
/// re-parameterised and which were only copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// A convolution weight with the BatchNorm scale folded in.
    FoldedConv,
    /// The bias the folded BatchNorm became, carried in `bn.beta`.
    FoldedBias,
    /// A standalone BatchNorm collapsed to a per-channel affine (its `gamma` or `beta`).
    FoldedAffine,
    /// A parameter folding reduced to a constant, so that the BatchNorm it belongs to is the
    /// identity (or the plain affine) at inference.
    Neutral,
    /// Carried verbatim: nothing about it was foldable.
    AsTrained,
}

impl Role {
    fn as_str(self) -> &'static str {
        match self {
            Role::FoldedConv => "folded-conv",
            Role::FoldedBias => "folded-bias",
            Role::FoldedAffine => "folded-affine",
            Role::Neutral => "neutral",
            Role::AsTrained => "as-trained",
        }
    }

    fn parse(s: &str) -> Option<Role> {
        match s {
            "folded-conv" => Some(Role::FoldedConv),
            "folded-bias" => Some(Role::FoldedBias),
            "folded-affine" => Some(Role::FoldedAffine),
            "neutral" => Some(Role::Neutral),
            "as-trained" => Some(Role::AsTrained),
            _ => None,
        }
    }
}

/// One inference tensor: where it loads, what folding made of it, and its values.
///
/// `data` is always the dequantised value, so a quantised [`FoldedWeights`] runs exactly as the
/// bytes it serialises to: [`FoldedWeights::quantise`] rounds the values in place and records
/// the dtype it rounded them to.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldedTensor {
    /// Module path it loads back onto, e.g. `backbone.Yolo.stage1.0.Conv.conv.weight`.
    pub path: String,
    pub role: Role,
    pub shape: Vec<usize>,
    pub dtype: WeightDtype,
    /// Dequantisation scale; `1.0` unless `dtype` is [`WeightDtype::Int8`].
    pub scale: f32,
    pub data: Vec<f32>,
}

/// The folded, inference-only parameters of a model, plus enough description to load them back
/// and run them: layer identity (the module path), shape, dtype and what folding did.
#[derive(Clone, Debug, PartialEq)]
pub struct FoldedWeights {
    tensors: Vec<FoldedTensor>,
}

/// Magic and version of the manifest's first line. Bumped if the layout changes.
const MANIFEST_TAG: &str = "folded-weights";
const MANIFEST_VERSION: u32 = 1;

impl FoldedWeights {
    /// Folds `module` into its inference parameters.
    ///
    /// Reads the running statistics as they stand, so the caller owes it a module whose
    /// statistics are settled — `Module::valid()`, which is what
    /// [`BurnTrainer::export_weights`](crate::trainer::BurnTrainer::export_weights) passes.
    ///
    /// # Panics
    ///
    /// Panics when a BatchNorm's parameters are missing or disagree on their channel count, or
    /// when a folded convolution's output channels do not match its BatchNorm's. The
    /// architectures are this crate's own, so either is a bug here rather than bad input.
    pub fn fold<M: Module>(module: &M) -> FoldedWeights {
        let mut collect = Collect::default();
        module.visit(&mut collect);
        fold_collected(collect.out)
    }

    pub fn tensors(&self) -> &[FoldedTensor] {
        &self.tensors
    }

    /// How many tensors carry each role, for a report or an assertion.
    pub fn count(&self, role: Role) -> usize {
        self.tensors.iter().filter(|t| t.role == role).count()
    }

    /// The single dtype every tensor is stored in.
    pub fn dtype(&self) -> WeightDtype {
        self.tensors
            .first()
            .map(|t| t.dtype)
            .unwrap_or(WeightDtype::F32)
    }

    /// Total number of parameter values, for a footprint report.
    pub fn numel(&self) -> usize {
        self.tensors.iter().map(|t| t.data.len()).sum()
    }

    /// Rounds every tensor to `dtype`, per tensor.
    ///
    /// `f16` rounds elementwise and keeps no scale. `int8` is per-tensor symmetric with a
    /// min/max calibration over the tensor's own values — `scale = max|w| / 127`, `q =
    /// round(w / scale)` clamped to `[-127, 127]` — which needs no data because it quantises
    /// **weights only**: activations stay f32, so there is no activation range to calibrate.
    /// Activation quantisation, which would need a calibration pass over a batch, is not here;
    /// the SPEC's `Missing work` names it.
    pub fn quantise(&self, dtype: WeightDtype) -> FoldedWeights {
        FoldedWeights {
            tensors: self
                .tensors
                .iter()
                .map(|t| {
                    let (scale, data) = quantise_values(&t.data, dtype);
                    FoldedTensor {
                        dtype,
                        scale,
                        data,
                        ..t.clone()
                    }
                })
                .collect(),
        }
    }

    /// Writes the tensors onto `module` by path, returning the inference model.
    ///
    /// Errors rather than silently half-loading: a path the module does not have, a parameter
    /// the artefact does not cover, or a shape disagreement is named.
    pub fn apply<M: Module>(&self, module: M) -> Result<M, FoldError> {
        let wanted: HashMap<&str, &FoldedTensor> =
            self.tensors.iter().map(|t| (t.path.as_str(), t)).collect();
        if wanted.len() != self.tensors.len() {
            return Err(FoldError::Mismatch(
                "two tensors claim the same module path".into(),
            ));
        }
        let mut apply = Apply {
            path: Vec::new(),
            wanted,
            missing: Vec::new(),
            wrong_shape: Vec::new(),
        };
        let module = module.map(&mut apply);
        // Name a few and count the rest: a mismatched architecture misses hundreds of paths,
        // and an error listing all of them says less than one listing four.
        let complain = |what: &str, mut names: Vec<String>| -> Result<(), FoldError> {
            if names.is_empty() {
                return Ok(());
            }
            names.sort();
            let total = names.len();
            names.truncate(4);
            Err(FoldError::Mismatch(format!(
                "{what} ({total}): {}",
                names.join(", ")
            )))
        };
        complain(
            "the module has no such parameter",
            apply.wanted.keys().map(|s| (*s).to_string()).collect(),
        )?;
        complain("the folded weights do not cover", apply.missing)?;
        complain("shape disagreement", apply.wrong_shape)?;
        Ok(module)
    }

    /// Serialises to the crate's checkpoint framing: two sections, the text manifest then the
    /// payload.
    ///
    /// The manifest is text for the same reason `mocap-train`'s export header is: an artefact
    /// outlives the build that wrote it and must be inspectable without this crate. Its first
    /// line is `folded-weights <version> <tensor count>`; every line after it is
    /// `<role> <dtype> <scale> <shape,comma,separated> <path>`, path last because it is the
    /// only field that could grow a separator. The payload is the tensors back to back in
    /// manifest order, little-endian in the stored dtype.
    pub fn into_bytes(&self) -> Vec<u8> {
        let mut manifest = format!("{MANIFEST_TAG} {MANIFEST_VERSION} {}\n", self.tensors.len());
        let mut payload = Vec::with_capacity(
            self.tensors
                .iter()
                .map(|t| t.data.len() * t.dtype.bytes_per_value())
                .sum(),
        );
        for t in &self.tensors {
            let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            manifest += &format!(
                "{} {} {} {} {}\n",
                t.role.as_str(),
                t.dtype.as_str(),
                t.scale,
                shape.join(","),
                t.path
            );
            write_values(&mut payload, t);
        }
        pack(&[manifest.as_bytes(), &payload])
    }

    /// Reads what [`FoldedWeights::into_bytes`] wrote. A truncated or foreign buffer is a normal
    /// failure, not a panic.
    pub fn from_bytes(bytes: &[u8]) -> Result<FoldedWeights, FoldError> {
        let bad = |s: String| FoldError::Format(s);
        let sections = unpack(bytes, 2).map_err(|e| bad(e.to_string()))?;
        let manifest = std::str::from_utf8(sections[0])
            .map_err(|_| bad("the manifest is not utf-8".into()))?;
        let payload = sections[1];
        let mut lines = manifest.lines();
        let head = lines.next().ok_or_else(|| bad("empty manifest".into()))?;
        let mut head = head.split(' ');
        if head.next() != Some(MANIFEST_TAG) {
            return Err(bad("not a folded-weights manifest".into()));
        }
        let version = head
            .next()
            .and_then(|v| v.parse::<u32>().ok())
            .ok_or_else(|| bad("unreadable manifest version".into()))?;
        if version != MANIFEST_VERSION {
            return Err(bad(format!("unsupported manifest version {version}")));
        }
        let count = head
            .next()
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| bad("unreadable tensor count".into()))?;

        let mut tensors = Vec::with_capacity(count);
        let mut at = 0usize;
        for line in lines {
            let mut f = line.splitn(5, ' ');
            let mut next = |what: &str| {
                f.next()
                    .ok_or_else(|| bad(format!("a manifest line is missing its {what}")))
            };
            let role = Role::parse(next("role")?)
                .ok_or_else(|| bad(format!("unknown role in `{line}`")))?;
            let dtype = WeightDtype::parse(next("dtype")?)
                .ok_or_else(|| bad(format!("unknown dtype in `{line}`")))?;
            let scale: f32 = next("scale")?
                .parse()
                .map_err(|_| bad(format!("unreadable scale in `{line}`")))?;
            let shape_text = next("shape")?;
            let shape: Vec<usize> = if shape_text.is_empty() {
                Vec::new()
            } else {
                shape_text
                    .split(',')
                    .map(|d| d.parse::<usize>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| bad(format!("unreadable shape in `{line}`")))?
            };
            let path = next("path")?.to_string();
            let numel: usize = shape.iter().product();
            let end = at
                .checked_add(numel * dtype.bytes_per_value())
                .ok_or_else(|| bad(format!("`{path}` declares more values than can be read")))?;
            if end > payload.len() {
                return Err(bad(format!(
                    "the payload is {} bytes, too short for `{path}`",
                    payload.len()
                )));
            }
            let data = read_values(&payload[at..end], dtype, scale);
            at = end;
            tensors.push(FoldedTensor {
                path,
                role,
                shape,
                dtype,
                scale,
                data,
            });
        }
        if tensors.len() != count {
            return Err(bad(format!(
                "the manifest declares {count} tensors and lists {}",
                tensors.len()
            )));
        }
        if at != payload.len() {
            return Err(bad(format!(
                "{} payload bytes are left over",
                payload.len() - at
            )));
        }
        Ok(FoldedWeights { tensors })
    }
}

fn quantise_values(data: &[f32], dtype: WeightDtype) -> (f32, Vec<f32>) {
    match dtype {
        WeightDtype::F32 => (1.0, data.to_vec()),
        WeightDtype::F16 => (
            1.0,
            data.iter().map(|v| f16::from_f32(*v).to_f32()).collect(),
        ),
        WeightDtype::Int8 => {
            let peak = data.iter().fold(0f32, |m, v| m.max(v.abs()));
            // An all-zero tensor (a freshly initialised GRN weight, a neutralised mean) has no
            // range to calibrate; any scale reproduces it exactly, so keep 1.0.
            let scale = if peak > 0.0 { peak / 127.0 } else { 1.0 };
            (
                scale,
                data.iter()
                    .map(|v| (v / scale).round().clamp(-127.0, 127.0) * scale)
                    .collect(),
            )
        }
    }
}

fn write_values(out: &mut Vec<u8>, t: &FoldedTensor) {
    match t.dtype {
        WeightDtype::F32 => {
            for v in &t.data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        WeightDtype::F16 => {
            for v in &t.data {
                out.extend_from_slice(&f16::from_f32(*v).to_bits().to_le_bytes());
            }
        }
        WeightDtype::Int8 => {
            for v in &t.data {
                let q = (v / t.scale).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
}

fn read_values(bytes: &[u8], dtype: WeightDtype, scale: f32) -> Vec<f32> {
    match dtype {
        WeightDtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        WeightDtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect(),
        WeightDtype::Int8 => bytes.iter().map(|b| *b as i8 as f32 * scale).collect(),
    }
}

/// One parameter as the visitor found it.
struct Named {
    path: String,
    /// Container type of the struct owning this field, e.g. `Struct:Conv2d`.
    holder: String,
    /// Container type of the struct owning *that* field, e.g. `Struct:ConvBlock`.
    owner: String,
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Named {
    /// `(everything above the holder, the holder's field name, this field's name)`.
    fn split(&self) -> (&str, &str, &str) {
        let (head, leaf) = self.path.rsplit_once('.').unwrap_or(("", &self.path));
        let (prefix, field) = head.rsplit_once('.').unwrap_or(("", head));
        (prefix, field, leaf)
    }
}

/// Collects every float parameter with its path and the container types above it.
///
/// `enter_module`'s `container_type` is the *owning struct* of the field, not the field's own
/// type (see Burn's `ModuleVisitor` docs), which is exactly what identifies a `ConvBlock`'s
/// convolution/BatchNorm pair structurally rather than by guessing at field names.
#[derive(Default)]
struct Collect {
    path: Vec<String>,
    owners: Vec<String>,
    out: Vec<Named>,
}

impl ModuleVisitor for Collect {
    fn enter_module(&mut self, name: &str, container_type: &str) {
        self.path.push(name.to_string());
        self.owners.push(container_type.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
        self.owners.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let data = param.val().into_data().convert::<f32>();
        let n = self.owners.len();
        self.out.push(Named {
            path: self.path.join("."),
            holder: self.owners.last().cloned().unwrap_or_default(),
            owner: if n >= 2 {
                self.owners[n - 2].clone()
            } else {
                String::new()
            },
            shape: data.shape().to_vec(),
            data: data.try_to_vec::<f32>().expect("f32 tensor data"),
        });
    }
}

/// The parameters of one BatchNorm, gathered by path prefix.
#[derive(Default)]
struct BatchNormParts {
    gamma: Option<Vec<f32>>,
    beta: Option<Vec<f32>>,
    mean: Option<Vec<f32>>,
    var: Option<Vec<f32>>,
}

impl BatchNormParts {
    /// Files one of the four parameters. A leaf this does not know is left for the fold loop,
    /// which panics on it by name rather than folding something it does not understand.
    fn take(&mut self, leaf: &str, data: &[f32]) {
        let slot = match leaf {
            "gamma" => &mut self.gamma,
            "beta" => &mut self.beta,
            "running_mean" => &mut self.mean,
            "running_var" => &mut self.var,
            _ => return,
        };
        *slot = Some(data.to_vec());
    }

    /// `(scale, shift)` per channel: the affine a BatchNorm is at inference.
    fn affine(&self, at: &str) -> (Vec<f32>, Vec<f32>) {
        fn part<'a>(at: &str, name: &str, v: &'a Option<Vec<f32>>) -> &'a Vec<f32> {
            v.as_ref()
                .unwrap_or_else(|| panic!("the BatchNorm at `{at}` has no {name}"))
        }
        let (gamma, beta) = (part(at, "gamma", &self.gamma), part(at, "beta", &self.beta));
        let (mean, var) = (
            part(at, "running_mean", &self.mean),
            part(at, "running_var", &self.var),
        );
        let c = gamma.len();
        assert!(
            [beta.len(), mean.len(), var.len()].iter().all(|l| *l == c),
            "the BatchNorm at `{at}` disagrees on its channel count"
        );
        let scale: Vec<f32> = (0..c)
            .map(|i| gamma[i] / (var[i] + BN_EPS).sqrt())
            .collect();
        let shift: Vec<f32> = (0..c).map(|i| beta[i] - mean[i] * scale[i]).collect();
        (scale, shift)
    }
}

/// Values that make a BatchNorm the identity: `gamma = 1`, `mean = 0`, `var = 1 - eps`, so
/// that `sqrt(var + eps)` is one.
fn neutral(c: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (vec![1.0; c], vec![0.0; c], vec![1.0 - BN_EPS; c])
}

fn fold_collected(collected: Vec<Named>) -> FoldedWeights {
    // Group the BatchNorms by the path of the struct that owns them, keeping whether that
    // struct is a `ConvBlock` (foldable into its convolution) or anything else (standalone).
    let mut norms: HashMap<String, (bool, BatchNormParts)> = HashMap::new();
    for n in &collected {
        if n.holder != BATCH_NORM {
            continue;
        }
        let (prefix, field, leaf) = n.split();
        let at = if prefix.is_empty() {
            field.to_string()
        } else {
            format!("{prefix}.{field}")
        };
        let entry = norms
            .entry(at)
            .or_insert_with(|| (n.owner == CONV_BLOCK, BatchNormParts::default()));
        entry.1.take(leaf, &n.data);
    }

    let mut out = Vec::with_capacity(collected.len());
    for n in &collected {
        let (prefix, field, leaf) = n.split();
        let holder_path = if prefix.is_empty() {
            field.to_string()
        } else {
            format!("{prefix}.{field}")
        };
        let mut push = |role: Role, data: Vec<f32>, shape: Vec<usize>| {
            out.push(FoldedTensor {
                path: n.path.clone(),
                role,
                shape,
                dtype: WeightDtype::F32,
                scale: 1.0,
                data,
            });
        };

        // A `ConvBlock`'s convolution: scale its weight by the BatchNorm that follows it. The
        // block is identified by its container type rather than by field names; its BatchNorm's
        // field name is the one thing assumed, and a rename panics here by path.
        if n.owner == CONV_BLOCK && n.holder == "Struct:Conv2d" && leaf == "weight" {
            let bn = format!("{prefix}.bn");
            let (scale, _) = norms
                .get(&bn)
                .unwrap_or_else(|| panic!("the ConvBlock at `{prefix}` has no BatchNorm"))
                .1
                .affine(&bn);
            assert_eq!(
                n.shape.first().copied().unwrap_or(0),
                scale.len(),
                "the convolution at `{}` and the BatchNorm at `{bn}` disagree on output channels",
                n.path
            );
            let per = n.data.len() / scale.len();
            let folded = n
                .data
                .iter()
                .enumerate()
                .map(|(i, v)| v * scale[i / per])
                .collect();
            push(Role::FoldedConv, folded, n.shape.clone());
            continue;
        }

        if n.holder == BATCH_NORM {
            let (in_conv_block, parts) = &norms[&holder_path];
            let (scale, shift) = parts.affine(&holder_path);
            let (ones, zeros, var) = neutral(scale.len());
            let (role, data) = match (*in_conv_block, leaf) {
                // Inside a ConvBlock the scale went into the convolution, so what is left is
                // the folded bias plus the constants that make this BatchNorm the identity.
                (true, "beta") => (Role::FoldedBias, shift),
                (true, "gamma") => (Role::Neutral, ones),
                // Standalone: the BatchNorm stays, collapsed to one per-channel affine.
                (false, "gamma") => (Role::FoldedAffine, scale),
                (false, "beta") => (Role::FoldedAffine, shift),
                (_, "running_mean") => (Role::Neutral, zeros),
                (_, "running_var") => (Role::Neutral, var),
                (_, other) => panic!("unexpected BatchNorm parameter `{other}` at `{holder_path}`"),
            };
            push(role, data, n.shape.clone());
            continue;
        }

        push(Role::AsTrained, n.data.clone(), n.shape.clone());
    }
    FoldedWeights { tensors: out }
}

/// Writes folded tensors onto a module by path.
struct Apply<'a> {
    path: Vec<String>,
    wanted: HashMap<&'a str, &'a FoldedTensor>,
    missing: Vec<String>,
    wrong_shape: Vec<String>,
}

impl ModuleMapper for Apply<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let path = self.path.join(".");
        let Some(t) = self.wanted.remove(path.as_str()) else {
            self.missing.push(path);
            return param;
        };
        let shape = param.lazy_shape().dims::<D>();
        if t.shape != shape {
            self.wrong_shape.push(format!(
                "`{path}` is {:?} and the folded tensor is {:?}",
                shape, t.shape
            ));
            return param;
        }
        let device = param.lazy_device();
        param.map(|_| Tensor::from_data(TensorData::new(t.data.clone(), t.shape.clone()), &device))
    }
}
