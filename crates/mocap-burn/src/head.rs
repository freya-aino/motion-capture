//! Port of `PyramidTransformerHead` (RePFormer-style multi-scale residual refinement).

use crate::layers::{C2f, LlLmAttention, PyramidTransformer, Sppf};
use burn::nn::PaddingConfig2d;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig};
use burn::prelude::*;
use mocap_vision::config::HeadConfig;

/// Bilinear x2 upsampling with `align_corners = true` (`nn.UpsamplingBilinear2d`).
fn upsample2(x: Tensor<4>) -> Tensor<4> {
    use burn::nn::interpolate::{Interpolate2dConfig, InterpolateMode};
    Interpolate2dConfig::new()
        .with_scale_factor(Some([2.0, 2.0]))
        .with_mode(InterpolateMode::Linear)
        .with_align_corners(true)
        .init()
        .forward(x)
}

#[derive(Module, Debug)]
pub struct PyramidTransformerHead {
    reduce2: Conv2d,
    pyramid2: PyramidTransformer,
    reduce1: Conv2d,
    pyramid1: PyramidTransformer,
    memory_encoder3: C2f,
    memory_encoder2: C2f,
    memory_encoder1: C2f,
    attention3: LlLmAttention,
    attention2: LlLmAttention,
    attention1: LlLmAttention,
    predictor_sppf: Sppf,
    predictor_c2f_a: C2f,
    predictor_c2f_b: C2f,
    pool: AdaptiveAvgPool2d,
    output_length: usize,
    output_dims: usize,
}

impl PyramidTransformerHead {
    pub fn new(cfg: &HeadConfig, device: &Device) -> Self {
        cfg.validate().expect("invalid head config");
        let (d, l, od, ol, h) = (
            cfg.input_dims,
            cfg.input_length,
            cfg.output_dims,
            cfg.output_length,
            cfg.num_heads,
        );
        let reduce = |i: usize, o: usize| {
            Conv2dConfig::new([i, o], [1, 1])
                .with_padding(PaddingConfig2d::Valid)
                .init(device)
        };
        PyramidTransformerHead {
            reduce2: reduce(d, d / 2),
            pyramid2: PyramidTransformer::new(d / 2, l * 4, h, device),
            reduce1: reduce(d / 2, d / 4),
            pyramid1: PyramidTransformer::new(d / 4, l * 16, h, device),
            memory_encoder3: C2f::new(d, od, 1, 1, true, device),
            memory_encoder2: C2f::new(d / 2, od, 1, 1, true, device),
            memory_encoder1: C2f::new(d / 4, od, 1, 1, true, device),
            attention3: LlLmAttention::new(od, ol, l, device),
            attention2: LlLmAttention::new(od, ol, l * 4, device),
            attention1: LlLmAttention::new(od, ol, l * 16, device),
            predictor_sppf: Sppf::new(d, d, device),
            // The legacy code passes 2 as the *kernel size* of these blocks (shrinking the map).
            predictor_c2f_a: C2f::new(d, d, 2, 1, true, device),
            predictor_c2f_b: C2f::new(d, od * ol, 2, 1, false, device),
            pool: AdaptiveAvgPool2dConfig::new([1, 1]).init(),
            output_length: ol,
            output_dims: od,
        }
    }

    /// `features` shallow to deep. Returns the initial prediction and three refinements,
    /// each `[B, output_length, output_dims]`, coarse to fine (`pred_3, pred_2, pred_1, pred_0`).
    pub fn forward(&self, features: [Tensor<4>; 3]) -> [Tensor<3>; 4] {
        let [z1, z2, z3] = features;
        let batch = z3.dims()[0];

        let memory3 = z3;
        let memory2 = self
            .pyramid2
            .forward(z2, self.reduce2.forward(upsample2(memory3.clone())));
        let memory1 = self
            .pyramid1
            .forward(z1, self.reduce1.forward(upsample2(memory2.clone())));

        let enc = |m: &C2f, x: Tensor<4>| m.forward(x).flatten::<3>(2, 3).swap_dims(1, 2);
        let enc3 = enc(&self.memory_encoder3, memory3.clone());
        let enc2 = enc(&self.memory_encoder2, memory2);
        let enc1 = enc(&self.memory_encoder1, memory1);

        let p = self.predictor_sppf.forward(memory3);
        let p = self.predictor_c2f_a.forward(p);
        let p = self.predictor_c2f_b.forward(p);
        let pred3 = self
            .pool
            .forward(p)
            .reshape([batch, self.output_length, self.output_dims]);

        let pred2 = self.attention3.forward(pred3.clone(), enc3) + pred3.clone();
        let pred1 = self.attention2.forward(pred2.clone(), enc2) + pred2.clone();
        let pred0 = self.attention1.forward(pred1.clone(), enc1) + pred1.clone();
        [pred3, pred2, pred1, pred0]
    }
}
