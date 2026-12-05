//! Ports of the prediction heads: `PyramidTransformerHead` (RePFormer-style multi-scale
//! residual refinement) and the YOLOv8-style `Detection` head.

use crate::layers::{C2f, ConvBlock, LlLmAttention, PyramidTransformer, Sppf};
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

/// Port of the legacy `Detection` head (YOLOv8-style, `components/convolution.py`).
///
/// Two parallel branches of identical shape predict boxes and class logits from one feature map.
///
/// **Legacy quirk, ported faithfully:** the second `ConvBlock` of each branch is built with
/// `kernel_size = 1` *and* `padding = 1`, so it grows the feature map by two pixels in each
/// spatial direction. Both outputs are therefore `(H + 2, W + 2)`, not `(H, W)`; see
/// [`Detection::output_hw`]. Whether to fix it is a modelling decision, like the swapped
/// positional-table arguments.
#[derive(Module, Debug)]
pub struct Detection {
    bbox: DetectionBranch,
    class: DetectionBranch,
    #[module(skip)]
    out_length: usize,
    #[module(skip)]
    num_classes: usize,
}

#[derive(Module, Debug)]
struct DetectionBranch {
    conv1: ConvBlock,
    conv2: ConvBlock,
    out: Conv2d,
}

impl DetectionBranch {
    fn new(in_ch: usize, out_ch: usize, device: &Device) -> Self {
        DetectionBranch {
            conv1: ConvBlock::new(in_ch, in_ch, 3, 1, 1, device),
            // Kernel 1 with padding 1: this is what grows the map by two pixels.
            conv2: ConvBlock::new(in_ch, in_ch, 1, 1, 1, device),
            out: Conv2dConfig::new([in_ch, out_ch], [1, 1])
                .with_padding(PaddingConfig2d::Valid)
                .init(device),
        }
    }

    /// `[B, C, H, W]` -> `[B, H + 2, W + 2, out_ch]` (channels last, as the legacy `permute`).
    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.conv2.forward(self.conv1.forward(x));
        self.out.forward(x).permute([0, 2, 3, 1])
    }
}

impl Detection {
    pub fn new(in_channels: usize, out_length: usize, num_classes: usize, device: &Device) -> Self {
        assert!(out_length >= 1, "out_length must be at least 1");
        assert!(num_classes >= 1, "num_classes must be at least 1");
        Detection {
            bbox: DetectionBranch::new(in_channels, 4 * out_length, device),
            class: DetectionBranch::new(in_channels, num_classes * out_length, device),
            out_length,
            num_classes,
        }
    }

    pub fn out_length(&self) -> usize {
        self.out_length
    }

    pub fn num_classes(&self) -> usize {
        self.num_classes
    }

    /// The spatial size of both outputs for an input of `(h, w)`: two larger, because of the
    /// padded 1x1 convolution the legacy code uses.
    pub fn output_hw(h: usize, w: usize) -> (usize, usize) {
        (h + 2, w + 2)
    }

    /// `[B, C, H, W]` -> `(boxes [B, H+2, W+2, 4 * out_length], logits [B, H+2, W+2,
    /// num_classes * out_length])`, both channels last as in the legacy `permute(0, 2, 3, 1)`.
    pub fn forward(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<4>) {
        (self.bbox.forward(x.clone()), self.class.forward(x))
    }
}
