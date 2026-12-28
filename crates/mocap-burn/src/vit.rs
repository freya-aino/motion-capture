//! Plain Vision Transformer backbone (`BURN-4`), laid out so that timm's DINOv2 and DINOv3
//! ViT weights load by name from a [`WeightMap`] (exported to safetensors by
//! `tools/export_timm.py`).
//!
//! One encoder covers the bake-off's ViT candidates, which differ only in how position enters
//! and in how timm names a handful of tensors:
//!
//! - **DINOv3** (`vit_small_patch16_dinov3`, timm's `Eva` class): patch 16, four register
//!   tokens, **axial rotary** position ([`PosEmbed::Rope`]) applied to the queries and keys of
//!   the patch tokens in every block, no learned table, layer scale named `gamma_1`/`gamma_2`,
//!   and no query/key/value bias (the `_qkvb` variant keeps a query and a value bias).
//! - **DINOv2** (`vit_small_patch14_dinov2`, `vit_small_patch14_reg4_dinov2`, timm's
//!   `VisionTransformer` class): patch 14, a **learned absolute table** ([`PosEmbed::Learned`])
//!   added once after the patch embedding and resampled to the grid the model runs at, layer
//!   scale named `ls1.gamma`/`ls2.gamma`, a fused `qkv.bias`.
//!
//! The encoder emits tokens ([`Vit::forward`]); [`VitBackbone`] adds the three-map pyramid every
//! head in this crate consumes. Inputs are in `[0, 1]`; ImageNet mean/std normalisation happens
//! inside, as in [`crate::convnext`].
//!
//! Attention here is written out rather than taken from `burn::nn::attention`: timm stores one
//! fused `qkv` projection, and rotary position has to rotate the per-head queries and keys
//! between the projection and the dot product, which Burn's `MultiHeadAttention` does not expose.
//! The blocks stay in this crate, beside `ConvNextV2`'s, because their field layout is timm's
//! checkpoint layout rather than a framework-generic block.

use crate::convert::to_burn;
use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::{gelu, softmax};
use mocap_data::{DataError, TensorF32, WeightMap};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// How position enters the encoder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PosEmbed {
    /// A learned absolute table added to the patch tokens once (DINOv2).
    ///
    /// `grid` is the `[rows, columns]` of patches the model **runs at**. A checkpoint's table is
    /// resampled to it when the model is loaded ([`resample_pos_embed`]), so the inference graph
    /// carries a fixed table and no interpolation. `class_embedded` says the checkpoint's table
    /// has a leading entry for the class token (`vit_small_patch14_dinov2`); the register
    /// variant's table covers the patches only.
    Learned {
        grid: [usize; 2],
        class_embedded: bool,
    },
    /// Axial rotary position on the queries and keys of the patch tokens (DINOv3). Nothing is
    /// learned and nothing is stored: the table is a function of the grid, so any input whose
    /// sides are multiples of the patch runs.
    Rope { temperature: f32 },
}

/// Which timm class wrote the checkpoint, which decides a handful of tensor names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimmLayout {
    /// `timm.models.vision_transformer`: `blocks.N.ls1.gamma`, `blocks.N.attn.qkv.bias`.
    VisionTransformer,
    /// `timm.models.eva`: `blocks.N.gamma_1`, `blocks.N.attn.q_bias` and `.v_bias` (the key
    /// bias is a zero buffer that is not in the checkpoint).
    Eva,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VitConfig {
    /// Patch side in pixels: the stride of the token grid.
    pub patch: usize,
    /// Token width.
    pub dim: usize,
    pub depth: usize,
    pub heads: usize,
    /// Hidden width of each block's MLP as a multiple of `dim`.
    pub mlp_ratio: usize,
    /// Register tokens after the class token.
    pub registers: usize,
    pub pos: PosEmbed,
    /// Whether the fused query/key/value projection has a bias.
    pub qkv_bias: bool,
    pub norm_eps: f64,
    pub layout: TimmLayout,
}

impl VitConfig {
    /// timm `vit_small_patch16_dinov3`: DINOv3 ViT-S/16, the bake-off's lead candidate.
    pub fn dinov3_vits16() -> Self {
        Self {
            patch: 16,
            dim: 384,
            depth: 12,
            heads: 6,
            mlp_ratio: 4,
            registers: 4,
            pos: PosEmbed::Rope { temperature: 100.0 },
            qkv_bias: false,
            norm_eps: 1e-5,
            layout: TimmLayout::Eva,
        }
    }

    /// timm `vit_small_patch16_dinov3_qkvb`: the same model keeping the query and value biases.
    pub fn dinov3_vits16_qkvb() -> Self {
        Self {
            qkv_bias: true,
            ..Self::dinov3_vits16()
        }
    }

    /// timm `vit_small_patch14_dinov2`, run at `grid` patches (its checkpoint is 37x37).
    pub fn dinov2_vits14(grid: [usize; 2]) -> Self {
        Self {
            patch: 14,
            dim: 384,
            depth: 12,
            heads: 6,
            mlp_ratio: 4,
            registers: 0,
            pos: PosEmbed::Learned {
                grid,
                class_embedded: true,
            },
            qkv_bias: true,
            norm_eps: 1e-6,
            layout: TimmLayout::VisionTransformer,
        }
    }

    /// timm `vit_small_patch14_reg4_dinov2`: DINOv2 with four register tokens.
    pub fn dinov2_vits14_reg4(grid: [usize; 2]) -> Self {
        Self {
            registers: 4,
            pos: PosEmbed::Learned {
                grid,
                class_embedded: false,
            },
            ..Self::dinov2_vits14(grid)
        }
    }

    /// Class token plus registers: the tokens that carry no position on the grid.
    pub fn prefix_tokens(&self) -> usize {
        1 + self.registers
    }

    pub fn head_dim(&self) -> usize {
        self.dim / self.heads
    }

    /// The `[rows, columns]` of patches for an `[height, width]` image, or why it has none.
    pub fn grid_for(&self, image: [usize; 2]) -> Result<[usize; 2], String> {
        let [h, w] = image;
        if h == 0 || w == 0 || !h.is_multiple_of(self.patch) || !w.is_multiple_of(self.patch) {
            return Err(format!(
                "a {h}x{w} image is not a whole number of {p}x{p} patches",
                p = self.patch
            ));
        }
        let grid = [h / self.patch, w / self.patch];
        if let PosEmbed::Learned { grid: own, .. } = self.pos
            && own != grid
        {
            return Err(format!(
                "a {h}x{w} image is a {}x{} patch grid, but the positional table was built for \
                 {}x{}",
                grid[0], grid[1], own[0], own[1]
            ));
        }
        Ok(grid)
    }

    /// Refuses a configuration no model can be built from, naming the field.
    pub fn validate(&self) -> Result<(), String> {
        if self.patch == 0 || self.dim == 0 || self.depth == 0 || self.mlp_ratio == 0 {
            return Err("patch, dim, depth and mlp_ratio must all be at least 1".into());
        }
        if self.heads == 0 || !self.dim.is_multiple_of(self.heads) {
            return Err(format!(
                "dim {} is not a multiple of heads {}",
                self.dim, self.heads
            ));
        }
        match self.pos {
            PosEmbed::Rope { temperature } => {
                if !self.head_dim().is_multiple_of(4) {
                    return Err(format!(
                        "axial rotary position needs a head width that is a multiple of 4, got {}",
                        self.head_dim()
                    ));
                }
                if temperature.is_nan() || temperature <= 1.0 {
                    return Err(format!(
                        "rotary temperature must exceed 1, got {temperature}"
                    ));
                }
            }
            PosEmbed::Learned {
                grid,
                class_embedded,
            } => {
                if grid[0] == 0 || grid[1] == 0 {
                    return Err("the positional grid must be at least 1x1".into());
                }
                if class_embedded && self.registers != 0 {
                    return Err(
                        "a class-embedded positional table has no entries for register tokens"
                            .into(),
                    );
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Positional tables: plain functions of the grid, with no framework in them.
// ---------------------------------------------------------------------------------------------

/// DINOv3's axial rotary table for a `[rows, columns]` grid: `(sin, cos)`, each
/// `rows * columns * head_dim` values, row-major over positions.
///
/// Patch centres are normalised per axis to `[-1, 1]` (`(i + 0.5) / n * 2 - 1`), each
/// coordinate is divided by `head_dim / 4` periods `temperature^(2k / (head_dim / 2))`, and the
/// resulting `head_dim / 2` angles — all of the row's, then all of the column's — are repeated
/// once to fill the head. This is the inference-time table; the coordinate jitter DINOv3 trains
/// with is not ported.
pub fn rope_table(grid: [usize; 2], head_dim: usize, temperature: f32) -> (Vec<f32>, Vec<f32>) {
    assert!(
        head_dim.is_multiple_of(4),
        "head width must be a multiple of 4"
    );
    let [rows, cols] = grid;
    let quarter = head_dim / 4;
    let periods: Vec<f64> = (0..quarter)
        .map(|k| (temperature as f64).powf(2.0 * k as f64 / (head_dim / 2) as f64))
        .collect();
    let mut sin = Vec::with_capacity(rows * cols * head_dim);
    let mut cos = Vec::with_capacity(rows * cols * head_dim);
    for r in 0..rows {
        for c in 0..cols {
            let coords = [
                (r as f64 + 0.5) / rows as f64 * 2.0 - 1.0,
                (c as f64 + 0.5) / cols as f64 * 2.0 - 1.0,
            ];
            for _ in 0..2 {
                for coord in coords {
                    for p in &periods {
                        let angle = 2.0 * std::f64::consts::PI * coord / p;
                        sin.push(angle.sin() as f32);
                        cos.push(angle.cos() as f32);
                    }
                }
            }
        }
    }
    (sin, cos)
}

/// The cubic convolution kernel with `a = -0.5`, which is what PyTorch's antialiased bicubic
/// uses (its plain bicubic uses `-0.75`).
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// For each output index along one axis: the first input index and the normalised weights.
fn resample_weights(from: usize, to: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = from as f64 / to as f64;
    let (support, inv) = if scale >= 1.0 {
        (2.0 * scale, 1.0 / scale)
    } else {
        (2.0, 1.0)
    };
    (0..to)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let lo = ((center - support + 0.5) as i64).max(0);
            let hi = ((center + support + 0.5) as i64).min(from as i64);
            let mut w: Vec<f64> = (lo..hi)
                .map(|j| cubic((j as f64 - center + 0.5) * inv))
                .collect();
            let total: f64 = w.iter().sum();
            if total != 0.0 {
                w.iter_mut().for_each(|v| *v /= total);
            }
            (lo as usize, w)
        })
        .collect()
}

/// Resamples a learned positional table from one patch grid to another, as timm's
/// `resample_abs_pos_embed` does: separable bicubic with antialiasing, corners not aligned.
///
/// `table` is `from[0] * from[1] * dim` values, row-major over positions with the channel last.
/// Done once at load time in plain Rust, so the resampled table is the same on every backend.
pub fn resample_pos_embed(table: &[f32], dim: usize, from: [usize; 2], to: [usize; 2]) -> Vec<f32> {
    assert_eq!(
        table.len(),
        from[0] * from[1] * dim,
        "table length does not match its grid"
    );
    if from == to {
        return table.to_vec();
    }
    // Columns first, then rows: the order PyTorch's separable kernel applies them in.
    let wx = resample_weights(from[1], to[1]);
    let mut mid = vec![0f64; from[0] * to[1] * dim];
    for r in 0..from[0] {
        for (c, (lo, w)) in wx.iter().enumerate() {
            for (k, wk) in w.iter().enumerate() {
                let src = (r * from[1] + lo + k) * dim;
                let dst = (r * to[1] + c) * dim;
                for d in 0..dim {
                    mid[dst + d] += wk * table[src + d] as f64;
                }
            }
        }
    }
    let wy = resample_weights(from[0], to[0]);
    let mut out = vec![0f64; to[0] * to[1] * dim];
    for (r, (lo, w)) in wy.iter().enumerate() {
        for (k, wk) in w.iter().enumerate() {
            for c in 0..to[1] {
                let src = ((lo + k) * to[1] + c) * dim;
                let dst = (r * to[1] + c) * dim;
                for d in 0..dim {
                    out[dst + d] += wk * mid[src + d];
                }
            }
        }
    }
    out.into_iter().map(|v| v as f32).collect()
}

// ---------------------------------------------------------------------------------------------
// The encoder.
// ---------------------------------------------------------------------------------------------

/// The rotary table on a device, shaped to broadcast over `[B, heads, patches, head_dim]`.
struct Rope {
    sin: Tensor<4>,
    cos: Tensor<4>,
}

impl Rope {
    fn new(grid: [usize; 2], head_dim: usize, temperature: f32, device: &Device) -> Self {
        let (sin, cos) = rope_table(grid, head_dim, temperature);
        let shape = vec![1, 1, grid[0] * grid[1], head_dim];
        Self {
            sin: Tensor::from_data(TensorData::new(sin, shape.clone()), device),
            cos: Tensor::from_data(TensorData::new(cos, shape), device),
        }
    }

    /// Rotates the patch tokens of `[B, heads, prefix + patches, head_dim]`; the prefix tokens
    /// have no position and pass through.
    fn apply(&self, x: Tensor<4>, prefix: usize) -> Tensor<4> {
        let [_, _, n, d] = x.dims();
        let head = x.clone().narrow(2, 0, prefix);
        let p = x.narrow(2, prefix, n - prefix);
        let first = p.clone().narrow(3, 0, d / 2);
        let second = p.clone().narrow(3, d / 2, d / 2);
        let rotated = Tensor::cat(vec![second.neg(), first], 3);
        Tensor::cat(
            vec![head, p * self.cos.clone() + rotated * self.sin.clone()],
            2,
        )
    }
}

#[derive(Module, Debug)]
struct Attention {
    /// One projection to queries, keys and values, in that order along the output (timm `qkv`).
    qkv: Linear,
    proj: Linear,
    heads: usize,
}

impl Attention {
    fn new(cfg: &VitConfig, device: &Device) -> Self {
        Self {
            qkv: LinearConfig::new(cfg.dim, 3 * cfg.dim)
                .with_bias(cfg.qkv_bias)
                .init(device),
            proj: LinearConfig::new(cfg.dim, cfg.dim).init(device),
            heads: cfg.heads,
        }
    }

    fn forward(&self, x: Tensor<3>, rope: Option<&Rope>, prefix: usize) -> Tensor<3> {
        let [b, n, c] = x.dims();
        let (h, d) = (self.heads, c / self.heads);
        // [B, N, 3 * heads, head_dim] -> [B, 3 * heads, N, head_dim]: the first `heads` slices
        // are the queries, then the keys, then the values.
        let qkv = self
            .qkv
            .forward(x)
            .reshape([b, n, 3 * h, d])
            .swap_dims(1, 2);
        let mut q = qkv.clone().narrow(1, 0, h);
        let mut k = qkv.clone().narrow(1, h, h);
        let v = qkv.narrow(1, 2 * h, h);
        if let Some(rope) = rope {
            q = rope.apply(q, prefix);
            k = rope.apply(k, prefix);
        }
        let scale = (d as f32).sqrt().recip();
        let attn = softmax(q.matmul(k.swap_dims(2, 3)) * scale, 3);
        let y = attn.matmul(v).swap_dims(1, 2).reshape([b, n, c]);
        self.proj.forward(y)
    }
}

/// Pre-norm block with layer scale: `x + g1 * attn(norm1(x))`, then `x + g2 * mlp(norm2(x))`.
#[derive(Module, Debug)]
struct Block {
    norm1: LayerNorm,
    attn: Attention,
    gamma1: Param<Tensor<1>>,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    gamma2: Param<Tensor<1>>,
}

impl Block {
    fn new(cfg: &VitConfig, device: &Device) -> Self {
        let norm = || {
            LayerNormConfig::new(cfg.dim)
                .with_epsilon(cfg.norm_eps)
                .init(device)
        };
        // Layer scale starts at one here, not at the 1e-5 the DINO recipes use: that value is
        // for very deep pretraining and leaves a from-scratch block an identity for a long
        // time. A loaded checkpoint brings its own.
        let gamma = || Param::from_tensor(Tensor::ones([cfg.dim], device));
        Self {
            norm1: norm(),
            attn: Attention::new(cfg, device),
            gamma1: gamma(),
            norm2: norm(),
            fc1: LinearConfig::new(cfg.dim, cfg.mlp_ratio * cfg.dim).init(device),
            fc2: LinearConfig::new(cfg.mlp_ratio * cfg.dim, cfg.dim).init(device),
            gamma2: gamma(),
        }
    }

    fn forward(&self, x: Tensor<3>, rope: Option<&Rope>, prefix: usize) -> Tensor<3> {
        let c = x.dims()[2];
        let a = self
            .attn
            .forward(self.norm1.forward(x.clone()), rope, prefix);
        let x = x + a * self.gamma1.val().reshape([1, 1, c]);
        let m = self
            .fc2
            .forward(gelu(self.fc1.forward(self.norm2.forward(x.clone()))));
        x + m * self.gamma2.val().reshape([1, 1, c])
    }
}

/// What the encoder emits, after the final norm.
#[derive(Clone, Debug)]
pub struct VitTokens {
    /// `[B, 1 + registers, dim]`: the class token, then the registers.
    pub prefix: Tensor<3>,
    /// `[B, rows * columns, dim]`, row-major.
    pub patches: Tensor<3>,
    /// `[rows, columns]` of the patch grid.
    pub grid: [usize; 2],
}

impl VitTokens {
    /// The patch tokens as a `[B, dim, rows, columns]` map at the patch stride.
    pub fn map(&self) -> Tensor<4> {
        let [b, _, c] = self.patches.dims();
        self.patches
            .clone()
            .swap_dims(1, 2)
            .reshape([b, c, self.grid[0], self.grid[1]])
    }

    /// `[B, 1 + registers + patches, dim]`: timm's `forward_features` layout.
    pub fn sequence(&self) -> Tensor<3> {
        Tensor::cat(vec![self.prefix.clone(), self.patches.clone()], 1)
    }
}

#[derive(Module, Debug)]
pub struct Vit {
    patch_embed: Conv2d,
    /// `[dim]`. For a class-embedded positional table the class entry is folded in at load.
    cls_token: Param<Tensor<1>>,
    /// `[registers, dim]`.
    reg_token: Option<Param<Tensor<2>>>,
    /// `[rows * columns, dim]`, for [`PosEmbed::Learned`] only.
    pos_embed: Option<Param<Tensor<2>>>,
    blocks: Vec<Block>,
    norm: LayerNorm,
    #[module(skip)]
    cfg: VitConfig,
}

fn weight_err(e: DataError) -> String {
    e.to_string()
}

/// Reads PyTorch-layout tensors from the map by timm name.
struct Loader<'a> {
    w: &'a WeightMap,
    device: &'a Device,
}

impl Loader<'_> {
    /// A tensor with exactly `numel` values, whatever singleton axes timm wraps it in.
    fn flat(&self, name: &str, numel: usize) -> Result<Vec<f32>, String> {
        let t = self.w.get(name).map_err(weight_err)?;
        if t.numel() != numel {
            return Err(format!(
                "weight `{name}` has shape {:?} ({} values), expected {numel} values",
                t.shape(),
                t.numel()
            ));
        }
        Ok(t.data().to_vec())
    }

    fn tensor<const D: usize>(&self, data: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        let t = TensorF32::new(shape.to_vec(), data).expect("a length checked by the caller");
        to_burn::<D>(&t, self.device)
    }

    fn vec1(&self, name: &str, n: usize) -> Result<Param<Tensor<1>>, String> {
        let t = self.w.get_shaped(name, &[n]).map_err(weight_err)?;
        Ok(Param::from_tensor(to_burn::<1>(t, self.device)))
    }

    fn norm(&self, prefix: &str, norm: &mut LayerNorm, dim: usize) -> Result<(), String> {
        norm.gamma = self.vec1(&format!("{prefix}.weight"), dim)?;
        norm.beta = Some(self.vec1(&format!("{prefix}.bias"), dim)?);
        Ok(())
    }

    /// PyTorch stores `[out, in]`; Burn stores `[in, out]`.
    fn linear_weight(&self, name: &str, l: &mut Linear) -> Result<[usize; 2], String> {
        let [d_in, d_out] = l.weight.dims();
        let t = self
            .w
            .get_shaped(name, &[d_out, d_in])
            .map_err(weight_err)?;
        l.weight = Param::from_tensor(to_burn::<2>(t, self.device).transpose());
        Ok([d_in, d_out])
    }

    fn linear(&self, prefix: &str, l: &mut Linear) -> Result<(), String> {
        let [_, d_out] = self.linear_weight(&format!("{prefix}.weight"), l)?;
        l.bias = Some(self.vec1(&format!("{prefix}.bias"), d_out)?);
        Ok(())
    }
}

impl Vit {
    /// Randomly initialised (for from-scratch training or tests). Panics on a configuration
    /// [`VitConfig::validate`] refuses.
    pub fn new(cfg: &VitConfig, device: &Device) -> Self {
        if let Err(why) = cfg.validate() {
            panic!("invalid ViT configuration: {why}");
        }
        let token = |shape: [usize; 2]| {
            Tensor::<2>::random(shape, burn::tensor::Distribution::Normal(0.0, 0.02), device)
        };
        Self {
            patch_embed: Conv2dConfig::new([3, cfg.dim], [cfg.patch, cfg.patch])
                .with_stride([cfg.patch, cfg.patch])
                .init(device),
            cls_token: Param::from_tensor(token([1, cfg.dim]).reshape([cfg.dim])),
            reg_token: (cfg.registers > 0)
                .then(|| Param::from_tensor(token([cfg.registers, cfg.dim]))),
            pos_embed: match cfg.pos {
                PosEmbed::Learned { grid, .. } => {
                    Some(Param::from_tensor(token([grid[0] * grid[1], cfg.dim])))
                }
                PosEmbed::Rope { .. } => None,
            },
            blocks: (0..cfg.depth).map(|_| Block::new(cfg, device)).collect(),
            norm: LayerNormConfig::new(cfg.dim)
                .with_epsilon(cfg.norm_eps)
                .init(device),
            cfg: cfg.clone(),
        }
    }

    /// Load timm-named weights. Every tensor the model needs must be present with the expected
    /// shape; anything else in the map is ignored. Returns an error naming the first problem in
    /// load order.
    ///
    /// For [`PosEmbed::Learned`] the checkpoint's table may be on a different grid from the
    /// configured one: it is taken to be square, as timm takes it, and resampled.
    pub fn from_weights(
        cfg: &VitConfig,
        weights: &WeightMap,
        device: &Device,
    ) -> Result<Self, String> {
        cfg.validate()?;
        let mut m = Self::new(cfg, device);
        let l = Loader { w: weights, device };
        let dim = cfg.dim;

        let mut cls = l.flat("cls_token", dim)?;
        if let Some(reg) = &mut m.reg_token {
            let data = l.flat("reg_token", cfg.registers * dim)?;
            *reg = Param::from_tensor(l.tensor(data, [cfg.registers, dim]));
        }
        if let PosEmbed::Learned {
            grid,
            class_embedded,
        } = cfg.pos
        {
            let t = weights.get("pos_embed").map_err(weight_err)?;
            let lead = usize::from(class_embedded);
            let entries = (t.numel() / dim).saturating_sub(lead);
            let side = entries.isqrt();
            if !t.numel().is_multiple_of(dim) || side == 0 || side * side != entries {
                return Err(format!(
                    "weight `pos_embed` has shape {:?}, expected {lead} class entr{} plus a \
                     square grid of {dim}-wide entries",
                    t.shape(),
                    if lead == 1 { "y" } else { "ies" }
                ));
            }
            let (class, table) = t.data().split_at(lead * dim);
            // timm adds the table's class entry to the class token before the first block, and
            // nothing else reads either, so the sum is stored as the one parameter.
            cls.iter_mut().zip(class).for_each(|(c, p)| *c += p);
            let table = resample_pos_embed(table, dim, [side, side], grid);
            m.pos_embed = Some(Param::from_tensor(
                l.tensor(table, [grid[0] * grid[1], dim]),
            ));
        }
        m.cls_token = Param::from_tensor(l.tensor(cls, [dim]));

        let shape = m.patch_embed.weight.dims();
        let t = weights
            .get_shaped("patch_embed.proj.weight", &shape)
            .map_err(weight_err)?;
        m.patch_embed.weight = Param::from_tensor(to_burn::<4>(t, device));
        m.patch_embed.bias = Some(l.vec1("patch_embed.proj.bias", dim)?);

        let (ls1, ls2) = match cfg.layout {
            TimmLayout::VisionTransformer => ("ls1.gamma", "ls2.gamma"),
            TimmLayout::Eva => ("gamma_1", "gamma_2"),
        };
        for (i, b) in m.blocks.iter_mut().enumerate() {
            let p = format!("blocks.{i}");
            l.norm(&format!("{p}.norm1"), &mut b.norm1, dim)?;
            l.linear_weight(&format!("{p}.attn.qkv.weight"), &mut b.attn.qkv)?;
            if cfg.qkv_bias {
                let bias = match cfg.layout {
                    TimmLayout::VisionTransformer => {
                        l.flat(&format!("{p}.attn.qkv.bias"), 3 * dim)?
                    }
                    TimmLayout::Eva => {
                        // The key bias is a zero buffer in timm and absent from the checkpoint.
                        let mut bias = l.flat(&format!("{p}.attn.q_bias"), dim)?;
                        bias.resize(2 * dim, 0.0);
                        bias.extend(l.flat(&format!("{p}.attn.v_bias"), dim)?);
                        bias
                    }
                };
                b.attn.qkv.bias = Some(Param::from_tensor(l.tensor(bias, [3 * dim])));
            }
            l.linear(&format!("{p}.attn.proj"), &mut b.attn.proj)?;
            b.gamma1 = l.vec1(&format!("{p}.{ls1}"), dim)?;
            l.norm(&format!("{p}.norm2"), &mut b.norm2, dim)?;
            l.linear(&format!("{p}.mlp.fc1"), &mut b.fc1)?;
            l.linear(&format!("{p}.mlp.fc2"), &mut b.fc2)?;
            b.gamma2 = l.vec1(&format!("{p}.{ls2}"), dim)?;
        }
        l.norm("norm", &mut m.norm, dim)?;
        Ok(m)
    }

    pub fn config(&self) -> &VitConfig {
        &self.cfg
    }

    fn normalise(x: Tensor<4>) -> Tensor<4> {
        let device = x.device();
        let mean = Tensor::<1>::from_floats(MEAN, &device).reshape([1, 3, 1, 1]);
        let std = Tensor::<1>::from_floats(STD, &device).reshape([1, 3, 1, 1]);
        (x - mean) / std
    }

    /// `[B, 3, H, W]` in `[0, 1]` -> the normed tokens. Panics when the image is not a whole
    /// number of patches, or is not the grid a learned positional table was built for
    /// ([`VitConfig::grid_for`] is the check, for a caller that wants the error instead).
    pub fn forward(&self, x: Tensor<4>) -> VitTokens {
        let [b, _, h, w] = x.dims();
        let grid = match self.cfg.grid_for([h, w]) {
            Ok(grid) => grid,
            Err(why) => panic!("{why}"),
        };
        let (dim, prefix) = (self.cfg.dim, self.cfg.prefix_tokens());
        let device = x.device();

        // [B, dim, rows, cols] -> [B, rows * cols, dim]
        let mut patches = self
            .patch_embed
            .forward(Self::normalise(x))
            .flatten::<3>(2, 3)
            .swap_dims(1, 2);
        if let Some(pos) = &self.pos_embed {
            patches = patches + pos.val().unsqueeze_dim::<3>(0);
        }
        let mut parts = vec![self.cls_token.val().reshape([1, 1, dim]).repeat_dim(0, b)];
        if let Some(reg) = &self.reg_token {
            parts.push(reg.val().unsqueeze_dim::<3>(0).repeat_dim(0, b));
        }
        parts.push(patches);
        let mut x = Tensor::cat(parts, 1);

        let rope = match self.cfg.pos {
            PosEmbed::Rope { temperature } => {
                Some(Rope::new(grid, self.cfg.head_dim(), temperature, &device))
            }
            PosEmbed::Learned { .. } => None,
        };
        for block in &self.blocks {
            x = block.forward(x, rope.as_ref(), prefix);
        }
        let x = self.norm.forward(x);
        let n = grid[0] * grid[1];
        VitTokens {
            prefix: x.clone().narrow(1, 0, prefix),
            patches: x.narrow(1, prefix, n),
            grid,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The pyramid the heads consume.
// ---------------------------------------------------------------------------------------------

/// Turns the single-stride token map into the three maps every head here takes: half the patch
/// stride, the patch stride and twice it (8/16/32 for a patch of 16, 7/14/28 for 14).
///
/// A plain ViT has no hierarchy, so the pyramid is built from its last map (ViTDet's "simple
/// feature pyramid", reduced to one layer per level): a stride-2 transposed convolution, a 1x1
/// convolution and a stride-2 convolution. It is this crate's own adapter, randomly initialised
/// and never part of a pretrained checkpoint, and it is what trains when the encoder is frozen.
#[derive(Module, Debug)]
pub struct VitPyramid {
    up: ConvTranspose2d,
    same: Conv2d,
    down: Conv2d,
}

impl VitPyramid {
    /// `dims` are the output widths, shallow to deep.
    pub fn new(dim: usize, dims: [usize; 3], device: &Device) -> Self {
        Self {
            up: ConvTranspose2dConfig::new([dim, dims[0]], [2, 2])
                .with_stride([2, 2])
                .init(device),
            same: Conv2dConfig::new([dim, dims[1]], [1, 1]).init(device),
            down: Conv2dConfig::new([dim, dims[2]], [2, 2])
                .with_stride([2, 2])
                .init(device),
        }
    }

    /// `[B, dim, R, C]` -> `[B, d0, 2R, 2C]`, `[B, d1, R, C]`, `[B, d2, R/2, C/2]`. `R` and `C`
    /// must be even for the three to nest.
    pub fn forward(&self, map: Tensor<4>) -> [Tensor<4>; 3] {
        let [_, _, r, c] = map.dims();
        assert!(
            r.is_multiple_of(2) && c.is_multiple_of(2),
            "a {r}x{c} token grid has no half-resolution level: both sides must be even"
        );
        [
            self.up.forward(map.clone()),
            self.same.forward(map.clone()),
            self.down.forward(map),
        ]
    }
}

/// A ViT encoder plus its pyramid: the same three-map output as `YoloBackbone` and `ConvNextV2`.
#[derive(Module, Debug)]
pub struct VitBackbone {
    pub vit: Vit,
    pub pyramid: VitPyramid,
}

impl VitBackbone {
    /// `dims` are the pyramid's output widths, shallow to deep.
    pub fn new(vit: Vit, dims: [usize; 3], device: &Device) -> Self {
        let pyramid = VitPyramid::new(vit.config().dim, dims, device);
        Self { vit, pyramid }
    }

    /// `[B, 3, H, W]` in `[0, 1]` -> the three maps. With `freeze_encoder` the gradient stops
    /// at the encoder's output, so the pyramid adapter still trains (the DINOv3 usage pattern:
    /// frozen features, light adapter).
    pub fn forward(&self, x: Tensor<4>, freeze_encoder: bool) -> [Tensor<4>; 3] {
        let mut map = self.vit.forward(x).map();
        if freeze_encoder {
            map = map.detach();
        }
        self.pyramid.forward(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cubic_kernel_interpolates_and_has_two_pixels_of_support() {
        assert_eq!(cubic(0.0), 1.0);
        assert_eq!(cubic(1.0), 0.0);
        assert_eq!(cubic(-1.0), 0.0);
        assert_eq!(cubic(2.0), 0.0);
        assert_eq!(cubic(2.5), 0.0);
        assert!(cubic(0.5) > 0.0 && cubic(1.5) < 0.0);
    }

    #[test]
    fn resampling_weights_sum_to_one_and_widen_when_shrinking() {
        for (from, to) in [(7, 2), (7, 3), (4, 9), (37, 16), (5, 5)] {
            let w = resample_weights(from, to);
            assert_eq!(w.len(), to);
            for (lo, taps) in &w {
                assert!(
                    lo + taps.len() <= from,
                    "{from}->{to}: taps leave the input"
                );
                let total: f64 = taps.iter().sum();
                assert!((total - 1.0).abs() < 1e-12, "{from}->{to}: sum {total}");
            }
        }
        // Antialiasing: shrinking by 3.5 reads more than the four taps enlarging does.
        let widest = |from, to| {
            resample_weights(from, to)
                .iter()
                .map(|(_, w)| w.len())
                .max()
                .unwrap()
        };
        assert!(widest(14, 4) > 4);
        assert!(widest(4, 14) <= 4);
    }
}
