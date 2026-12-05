//! ConvNeXt-V2 backbone (Woo et al. 2023), laid out so that timm's `convnextv2_*` weights
//! load by name from a [`WeightMap`] (exported to safetensors by `tools/export_timm.py`).
//!
//! Outputs the stage 1-3 maps (strides 8, 16, 32), which is what the legacy
//! `timm.create_model(features_only=True, out_indices=(1, 2, 3))` fed to the head.
//! Inputs are in `[0, 1]`; ImageNet mean/std normalisation happens inside.

use crate::convert::to_burn;
use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::prelude::*;
use burn::tensor::activation::gelu;
use mocap_data::{DataError, TensorF32, WeightMap};

const LN_EPS: f64 = 1e-6;
const GRN_EPS: f32 = 1e-6;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Clone, Debug, PartialEq)]
pub struct ConvNextConfig {
    pub dims: [usize; 4],
    pub depths: [usize; 4],
}

impl ConvNextConfig {
    /// `convnextv2_atto` (3.7M parameters).
    pub fn atto() -> Self {
        Self {
            dims: [40, 80, 160, 320],
            depths: [2, 2, 6, 2],
        }
    }

    pub fn femto() -> Self {
        Self {
            dims: [48, 96, 192, 384],
            depths: [2, 2, 6, 2],
        }
    }
}

/// LayerNorm over the channel axis of an NCHW tensor (timm `LayerNorm2d`).
#[derive(Module, Debug)]
struct LayerNorm2d {
    norm: LayerNorm,
}

impl LayerNorm2d {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            norm: LayerNormConfig::new(dim).with_epsilon(LN_EPS).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.norm
            .forward(x.permute([0, 2, 3, 1]))
            .permute([0, 3, 1, 2])
    }
}

/// Global response normalisation over the spatial axes of an NHWC tensor.
#[derive(Module, Debug)]
struct Grn {
    weight: Param<Tensor<1>>,
    bias: Param<Tensor<1>>,
}

impl Grn {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            weight: Param::from_tensor(Tensor::zeros([dim], device)),
            bias: Param::from_tensor(Tensor::zeros([dim], device)),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [_, _, _, c] = x.dims();
        let gx = x.clone().powi_scalar(2).sum_dim(1).sum_dim(2).sqrt(); // [B,1,1,C]
        let nx = gx.clone() / (gx.mean_dim(3) + GRN_EPS);
        let w = self.weight.val().reshape([1, 1, 1, c]);
        let b = self.bias.val().reshape([1, 1, 1, c]);
        x.clone() + b + w * (x * nx)
    }
}

#[derive(Module, Debug)]
struct Block {
    conv_dw: Conv2d,
    norm: LayerNorm,
    fc1: Linear,
    grn: Grn,
    fc2: Linear,
}

impl Block {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            conv_dw: Conv2dConfig::new([dim, dim], [7, 7])
                .with_groups(dim)
                .with_padding(PaddingConfig2d::Explicit(3, 3, 3, 3))
                .init(device),
            norm: LayerNormConfig::new(dim).with_epsilon(LN_EPS).init(device),
            fc1: LinearConfig::new(dim, 4 * dim).init(device),
            grn: Grn::new(4 * dim, device),
            fc2: LinearConfig::new(4 * dim, dim).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = self.conv_dw.forward(x.clone()).permute([0, 2, 3, 1]);
        let y = self.norm.forward(y);
        let y = self
            .fc2
            .forward(self.grn.forward(gelu(self.fc1.forward(y))));
        x + y.permute([0, 3, 1, 2])
    }
}

#[derive(Module, Debug)]
struct Stage {
    /// Absent for stage 0 (its stem plays that role).
    down_norm: Option<LayerNorm2d>,
    down_conv: Option<Conv2d>,
    blocks: Vec<Block>,
}

impl Stage {
    fn new(index: usize, cfg: &ConvNextConfig, device: &Device) -> Self {
        let dim = cfg.dims[index];
        let (down_norm, down_conv) = if index == 0 {
            (None, None)
        } else {
            let prev = cfg.dims[index - 1];
            (
                Some(LayerNorm2d::new(prev, device)),
                Some(
                    Conv2dConfig::new([prev, dim], [2, 2])
                        .with_stride([2, 2])
                        .init(device),
                ),
            )
        };
        Self {
            down_norm,
            down_conv,
            blocks: (0..cfg.depths[index])
                .map(|_| Block::new(dim, device))
                .collect(),
        }
    }

    fn forward(&self, mut x: Tensor<4>) -> Tensor<4> {
        if let (Some(n), Some(c)) = (&self.down_norm, &self.down_conv) {
            x = c.forward(n.forward(x));
        }
        self.blocks.iter().fold(x, |x, b| b.forward(x))
    }
}

#[derive(Module, Debug)]
pub struct ConvNextV2 {
    stem_conv: Conv2d,
    stem_norm: LayerNorm2d,
    stages: Vec<Stage>,
}

fn weight_err(e: DataError) -> String {
    e.to_string()
}

/// Loading helper that reads PyTorch-layout tensors from the map and consumes them.
struct Loader<'a> {
    w: &'a WeightMap,
    device: &'a Device,
    used: usize,
}

impl Loader<'_> {
    fn raw(&mut self, name: &str, shape: &[usize]) -> Result<&TensorF32, String> {
        self.used += 1;
        self.w.get_shaped(name, shape).map_err(weight_err)
    }

    fn vec1(&mut self, name: &str, n: usize) -> Result<Param<Tensor<1>>, String> {
        let t = self.raw(name, &[n])?.clone();
        Ok(Param::from_tensor(to_burn::<1>(&t, self.device)))
    }

    fn conv(&mut self, prefix: &str, conv: &mut Conv2d) -> Result<(), String> {
        let shape = conv.weight.dims();
        let t = self.raw(&format!("{prefix}.weight"), &shape)?.clone();
        conv.weight = Param::from_tensor(to_burn::<4>(&t, self.device));
        conv.bias = Some(self.vec1(&format!("{prefix}.bias"), shape[0])?);
        Ok(())
    }

    fn norm(&mut self, prefix: &str, norm: &mut LayerNorm, dim: usize) -> Result<(), String> {
        norm.gamma = self.vec1(&format!("{prefix}.weight"), dim)?;
        norm.beta = Some(self.vec1(&format!("{prefix}.bias"), dim)?);
        Ok(())
    }

    fn linear(&mut self, prefix: &str, l: &mut Linear) -> Result<(), String> {
        let [d_in, d_out] = l.weight.dims();
        // PyTorch stores [out, in] (or [out, in, 1, 1] when the MLP is built from 1x1 convs, as in
        // the released ConvNeXt-V2 checkpoints); Burn stores [in, out].
        let name = format!("{prefix}.weight");
        self.used += 1;
        let t = self.w.get(&name).map_err(weight_err)?;
        let s = t.shape();
        let ok = s == [d_out, d_in] || s == [d_out, d_in, 1, 1];
        if !ok {
            return Err(format!(
                "weight `{name}` has shape {s:?}, expected [{d_out}, {d_in}] or [{d_out}, {d_in}, 1, 1]"
            ));
        }
        let flat = TensorF32::new(vec![d_out, d_in], t.data().to_vec()).map_err(weight_err)?;
        l.weight = Param::from_tensor(to_burn::<2>(&flat, self.device).transpose());
        l.bias = Some(self.vec1(&format!("{prefix}.bias"), d_out)?);
        Ok(())
    }

    /// timm stores GRN parameters as `[dim]` (older checkpoints as `[1, 1, 1, dim]`).
    fn grn_param(&mut self, name: &str, dim: usize) -> Result<Param<Tensor<1>>, String> {
        self.used += 1;
        let t = self.w.get(name).map_err(weight_err)?;
        if t.numel() != dim {
            return Err(format!(
                "weight `{name}` has {} elements, expected {dim}",
                t.numel()
            ));
        }
        let flat = TensorF32::new(vec![dim], t.data().to_vec()).map_err(weight_err)?;
        Ok(Param::from_tensor(to_burn::<1>(&flat, self.device)))
    }
}

impl ConvNextV2 {
    /// Randomly initialised (for from-scratch training or tests).
    pub fn new(cfg: &ConvNextConfig, device: &Device) -> Self {
        Self {
            stem_conv: Conv2dConfig::new([3, cfg.dims[0]], [4, 4])
                .with_stride([4, 4])
                .init(device),
            stem_norm: LayerNorm2d::new(cfg.dims[0], device),
            stages: (0..4).map(|i| Stage::new(i, cfg, device)).collect(),
        }
    }

    /// Load timm-named weights. Every tensor the model needs must be present with the exact
    /// shape; tensors in the map that the model does not use (the classifier head, `norm_pre`)
    /// are ignored. Returns an error naming the first problem.
    pub fn from_weights(
        cfg: &ConvNextConfig,
        weights: &WeightMap,
        device: &Device,
    ) -> Result<Self, String> {
        let mut m = Self::new(cfg, device);
        let mut l = Loader {
            w: weights,
            device,
            used: 0,
        };
        l.conv("stem.0", &mut m.stem_conv)?;
        l.norm("stem.1", &mut m.stem_norm.norm, cfg.dims[0])?;
        for (i, stage) in m.stages.iter_mut().enumerate() {
            if let (Some(n), Some(c)) = (&mut stage.down_norm, &mut stage.down_conv) {
                l.norm(
                    &format!("stages.{i}.downsample.0"),
                    &mut n.norm,
                    cfg.dims[i - 1],
                )?;
                l.conv(&format!("stages.{i}.downsample.1"), c)?;
            }
            let dim = cfg.dims[i];
            for (j, b) in stage.blocks.iter_mut().enumerate() {
                let p = format!("stages.{i}.blocks.{j}");
                l.conv(&format!("{p}.conv_dw"), &mut b.conv_dw)?;
                l.norm(&format!("{p}.norm"), &mut b.norm, dim)?;
                l.linear(&format!("{p}.mlp.fc1"), &mut b.fc1)?;
                b.grn.weight = l.grn_param(&format!("{p}.mlp.grn.weight"), 4 * dim)?;
                b.grn.bias = l.grn_param(&format!("{p}.mlp.grn.bias"), 4 * dim)?;
                l.linear(&format!("{p}.mlp.fc2"), &mut b.fc2)?;
            }
        }
        Ok(m)
    }

    fn normalise(x: Tensor<4>) -> Tensor<4> {
        let device = x.device();
        let mean = Tensor::<1>::from_floats(MEAN, &device).reshape([1, 3, 1, 1]);
        let std = Tensor::<1>::from_floats(STD, &device).reshape([1, 3, 1, 1]);
        (x - mean) / std
    }

    /// `[B, 3, H, W]` in `[0, 1]` -> maps at strides 8, 16, 32.
    pub fn forward(&self, x: Tensor<4>) -> [Tensor<4>; 3] {
        let x = self
            .stem_norm
            .forward(self.stem_conv.forward(Self::normalise(x)));
        let x0 = self.stages[0].forward(x);
        let x1 = self.stages[1].forward(x0);
        let x2 = self.stages[2].forward(x1.clone());
        let x3 = self.stages[3].forward(x2.clone());
        [x1, x2, x3]
    }
}
