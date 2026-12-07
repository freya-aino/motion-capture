//! Backbones producing the three feature maps the head consumes (strides 8, 16, 32).

use crate::layers::{C2f, ConvBlock, Sppf};
use burn::nn::{BatchNorm, BatchNormConfig};
use burn::prelude::*;

/// Trainable-from-scratch YOLOv8-style backbone (port of the legacy `Backbone`). Pretrained
/// backbones (ConvNeXtV2 via safetensors) are a separate implementation of the same outputs.
#[derive(Module, Debug)]
pub struct YoloBackbone {
    stage1: Vec<Stage>,
    stage2: Vec<Stage>,
    stage3: Vec<Stage>,
    bn1: BatchNorm,
    bn2: BatchNorm,
    bn3: BatchNorm,
}

#[derive(Module, Debug)]
enum Stage {
    Conv(ConvBlock),
    C2f(C2f),
    Sppf(Sppf),
}

impl Stage {
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        match self {
            Stage::Conv(m) => m.forward(x),
            Stage::C2f(m) => m.forward(x),
            Stage::Sppf(m) => m.forward(x),
        }
    }
}

fn run(stages: &[Stage], x: Tensor<4>) -> Tensor<4> {
    stages.iter().fold(x, |x, s| s.forward(x))
}

impl YoloBackbone {
    /// `output_channels` is the channel count of the deepest map (a multiple of 16).
    pub fn new(
        output_channels: usize,
        depth: usize,
        input_channels: usize,
        device: &Device,
    ) -> Self {
        assert!(
            output_channels >= 16 && output_channels.is_multiple_of(16),
            "output_channels must be a multiple of 16"
        );
        assert!(depth >= 1, "depth must be at least 1");
        let (s4, s3, s2, s1, s0) = (
            output_channels,
            output_channels / 2,
            output_channels / 4,
            output_channels / 8,
            output_channels / 16,
        );
        let stage1 = vec![
            Stage::Conv(ConvBlock::new(input_channels, s0, 3, 2, 1, device)),
            Stage::Conv(ConvBlock::new(s0, s1, 3, 2, 1, device)),
            Stage::C2f(C2f::new(s1, s1, 1, depth, true, device)),
            Stage::Conv(ConvBlock::new(s1, s2, 3, 2, 1, device)),
            Stage::C2f(C2f::new(s2, s2, 1, depth, true, device)),
        ];
        let stage2 = vec![
            Stage::Conv(ConvBlock::new(s2, s3, 3, 2, 1, device)),
            Stage::C2f(C2f::new(s3, s3, 1, 2 * depth, true, device)),
        ];
        let stage3 = vec![
            Stage::Conv(ConvBlock::new(s3, s4, 3, 2, 1, device)),
            Stage::C2f(C2f::new(s4, s4, 1, depth, true, device)),
            Stage::Sppf(Sppf::new(s4, s4, device)),
        ];
        YoloBackbone {
            stage1,
            stage2,
            stage3,
            bn1: BatchNormConfig::new(s2).init(device),
            bn2: BatchNormConfig::new(s3).init(device),
            bn3: BatchNormConfig::new(s4).init(device),
        }
    }

    /// Feature maps shallow to deep: `[B, C/4, H/8, W/8]`, `[B, C/2, H/16, W/16]`, `[B, C, H/32, W/32]`.
    pub fn forward(&self, x: Tensor<4>) -> [Tensor<4>; 3] {
        let x1 = run(&self.stage1, x);
        let x2 = run(&self.stage2, x1.clone());
        let x3 = run(&self.stage3, x2.clone());
        // Each map is an activation-quantisation site (`map`): it leaves the backbone for the
        // head, and the BatchNorm it comes out of is the per-channel affine folding leaves
        // behind. Outside a quantisation context `act` is the identity (`mocap_nn::quant`).
        [
            mocap_nn::quant::act("map", self.bn1.forward(x1)),
            mocap_nn::quant::act("map", self.bn2.forward(x2)),
            mocap_nn::quant::act("map", self.bn3.forward(x3)),
        ]
    }
}
