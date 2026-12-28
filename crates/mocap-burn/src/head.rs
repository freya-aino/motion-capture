//! Ports of the prediction heads.
//!
//! The face-box pair came first: `PyramidTransformerHead` (RePFormer-style multi-scale residual
//! refinement) and the YOLOv8-style `Detection`. The three heads M2 needs follow them
//! (`BURN-5`): [`SegmentationHead`] (RTMDet-Ins-style instance masks), [`SimccHead`]
//! (RTMW-style coordinate classification) and [`SmplxHead`] (Multi-HMR-style SMPL-X). Each of
//! the three takes its shapes from the `mocap-vision` config that declares it and its slot
//! order from the `mocap-core` topology it claims to emit; none of them has seen data.

use crate::layers::{C2f, ConvBlock, LlLmAttention, PyramidTransformer, Sppf};
use burn::module::Param;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig};
use burn::nn::{Linear, LinearConfig, PaddingConfig2d};
use burn::prelude::*;
use mocap_nn::blocks::{AttentionBlock, constant_table};
use mocap_nn::mlp::{Activation, Mlp, MlpConfig};
use mocap_vision::cascade::{CascadeConfig, RoiConfig, SegmentationConfig, SmplxHeadConfig};
use mocap_vision::config::HeadConfig;
use mocap_vision::outputs::{OutputContract, OutputSet};
use mocap_vision::smplx::SMPLX_JOINTS;
use mocap_vision::stages::RefineConfig;

/// Bilinear x2 upsampling with `align_corners = true` (`nn.UpsamplingBilinear2d`).
///
/// On an autodiff device that is not `flex` this is the matmul form: Burn 0.22.1's CubeCL
/// backends have no bilinear interpolate backward (`crate::sampling::needs_matmul_resize`).
fn upsample2(x: Tensor<4>) -> Tensor<4> {
    use burn::nn::interpolate::{Interpolate2dConfig, InterpolateMode};
    if crate::sampling::needs_matmul_resize(&x) {
        let [_, _, h, w] = x.dims();
        return crate::sampling::resize_bilinear_by_matmul(x, 2 * h, 2 * w);
    }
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

// ===========================================================================================
// The three M2 heads (`BURN-5`). Each one's shapes come from the `mocap-vision` config that
// declares it, and each one's slot layout is the `mocap-core` topology it claims to emit.
// ===========================================================================================

/// Channels of the shared mask-feature map the per-instance kernels convolve. RTMDet-Ins uses
/// 8, which is the number of mask features its dynamic kernels are sized for.
pub const MASK_FEATURE_CHANNELS: usize = 8;
/// Hidden width of the per-instance dynamic convolution stack.
pub const MASK_KERNEL_HIDDEN: usize = 8;
/// Relative-coordinate channels appended to the mask features (x and y, relative to the
/// instance's own predicted centre), as in RTMDet-Ins.
pub const MASK_COORD_CHANNELS: usize = 2;

/// Values in one instance's dynamic kernel: two 1x1 convolutions, each with a bias.
///
/// `hidden * (features + coords) + hidden` for the first and `hidden + 1` for the second.
pub const fn mask_kernel_values() -> usize {
    let c = MASK_FEATURE_CHANNELS + MASK_COORD_CHANNELS;
    MASK_KERNEL_HIDDEN * c + MASK_KERNEL_HIDDEN + MASK_KERNEL_HIDDEN + 1
}

/// Values the instance branch predicts per slot: the dynamic kernel, a box and a score.
pub const fn instance_slot_values() -> usize {
    mask_kernel_values() + 4 + 1
}

/// What [`SegmentationHead`] emits for one batch.
#[derive(Clone, Debug)]
pub struct InstanceMasks {
    /// `[B, max_instances, 4]`, `[x0, y0, x1, y1]` in `[0, 1]` ([`BoxParam::CenterSize`]).
    pub boxes: Tensor<3>,
    /// `[B, max_instances]` objectness **logits** (no sigmoid: a loss wants the logit).
    pub scores: Tensor<2>,
    /// `[B, max_instances, mask_size, mask_size]` mask **logits**.
    pub masks: Tensor<4>,
}

/// Instance segmentation head, RTMDet-Ins-style (cascade step 2).
///
/// RTMDet-Ins decouples *what* a mask is made of from *which* instance it belongs to: one
/// shared mask-feature map per frame, and a per-instance **dynamic kernel** that is predicted
/// rather than trained. This port keeps that structure exactly, with the two 1x1 dynamic
/// convolutions evaluated as a batched matmul over the flattened map — a 1x1 convolution *is*
/// a contraction over channels, so no new op is needed (`BURN-6` owns the ops that genuinely
/// do not exist, and none of them is used here).
///
/// Shapes come from [`SegmentationConfig`]: `max_instances` slots and a `mask_size` square
/// mask. That config's validation says "the mask head upsamples by 2, so the mask side must be
/// even", so this head predicts at `mask_size / 2` and ends in one bilinear x2, which is the
/// upsample that rule is about.
///
/// **RoIAlign is not used.** `interval_frames` and the RoI are the cascade's business; this
/// head's masks are in the frame, which is what lets one shared mask-feature map serve every
/// instance. It takes the pyramid as the backbone returns it, but uses only the ends of it: the
/// finest map, because mask features want resolution, and the coarsest, because a dynamic
/// kernel wants context. The middle map is in the signature so that every head here takes the
/// same triple.
#[derive(Module, Debug)]
pub struct SegmentationHead {
    mask_conv1: ConvBlock,
    mask_conv2: ConvBlock,
    mask_out: Conv2d,
    instance_sppf: Sppf,
    instance_c2f: C2f,
    instance_out: Conv2d,
    pool: AdaptiveAvgPool2d,
    /// `[2, (mask_size/2)^2]` cell centres in `[0, 1]`, x then y. Constant.
    grid: Param<Tensor<2>>,
    #[module(skip)]
    max_instances: usize,
    #[module(skip)]
    mask_size: usize,
}

impl SegmentationHead {
    /// `shallow_channels` is the stride-8 map's width (the mask features come from it, because
    /// a mask wants resolution) and `deep_channels` the stride-32 map's (the instance branch
    /// comes from it, because a kernel wants context).
    pub fn new(
        cfg: &SegmentationConfig,
        shallow_channels: usize,
        deep_channels: usize,
        device: &Device,
    ) -> Result<Self, String> {
        cfg.validate().map_err(|e| e.to_string())?;
        let half = cfg.mask_size / 2;
        let grid: Vec<f32> = (0..2)
            .flat_map(|axis| {
                (0..half * half).map(move |p| {
                    let i = if axis == 0 { p % half } else { p / half };
                    (i as f32 + 0.5) / half as f32
                })
            })
            .collect();
        Ok(SegmentationHead {
            mask_conv1: ConvBlock::new(shallow_channels, shallow_channels, 3, 1, 1, device),
            mask_conv2: ConvBlock::new(shallow_channels, shallow_channels, 3, 1, 1, device),
            mask_out: Conv2dConfig::new([shallow_channels, MASK_FEATURE_CHANNELS], [1, 1])
                .with_padding(PaddingConfig2d::Valid)
                .init(device),
            instance_sppf: Sppf::new(deep_channels, deep_channels, device),
            instance_c2f: C2f::new(deep_channels, deep_channels, 1, 1, true, device),
            instance_out: Conv2dConfig::new(
                [deep_channels, cfg.max_instances * instance_slot_values()],
                [1, 1],
            )
            .with_padding(PaddingConfig2d::Valid)
            .init(device),
            pool: AdaptiveAvgPool2dConfig::new([1, 1]).init(),
            grid: constant_table(grid, [2, half * half], device),
            max_instances: cfg.max_instances,
            mask_size: cfg.mask_size,
        })
    }

    pub fn max_instances(&self) -> usize {
        self.max_instances
    }

    pub fn mask_size(&self) -> usize {
        self.mask_size
    }

    /// `features` shallow to deep, as the backbone returns them. The middle map is unused;
    /// see the type's documentation.
    pub fn forward(&self, features: [Tensor<4>; 3]) -> InstanceMasks {
        let [z1, _unused, z3] = features;
        let batch = z3.dims()[0];
        let n = self.max_instances;
        let half = self.mask_size / 2;
        let positions = half * half;
        let channels = MASK_FEATURE_CHANNELS + MASK_COORD_CHANNELS;

        // The shared mask features, at half the mask resolution.
        let m = self.mask_conv2.forward(self.mask_conv1.forward(z1));
        let m = resize_to(self.mask_out.forward(m), half, half);
        let m = m.flatten::<3>(2, 3); // [B, C, P]

        // One slot vector per instance: kernel, box, score.
        let p = self.instance_c2f.forward(self.instance_sppf.forward(z3));
        let slots = self.pool.forward(self.instance_out.forward(p)).reshape([
            batch,
            n,
            instance_slot_values(),
        ]);
        let k = mask_kernel_values();
        let kernels = slots.clone().narrow(2, 0, k);
        let boxes = crate::model::BoxParam::CenterSize.apply(slots.clone().narrow(2, k, 4));
        let scores = slots.narrow(2, k + 4, 1).squeeze_dim::<2>(2);

        // Coordinates relative to each instance's own predicted centre.
        let centre = (boxes.clone().narrow(2, 0, 2) + boxes.clone().narrow(2, 2, 2)) * 0.5;
        let rel = self
            .grid
            .val()
            .detach()
            .unsqueeze::<4>()
            .expand([batch, n, 2, positions])
            - centre
                .unsqueeze_dim::<4>(3)
                .expand([batch, n, 2, positions]);

        let feats = m
            .unsqueeze_dim::<4>(1)
            .expand([batch, n, MASK_FEATURE_CHANNELS, positions]);
        let x = Tensor::cat(vec![feats, rel], 2).reshape([batch * n, channels, positions]);

        // The dynamic 1x1 convolutions, as a batched contraction over channels.
        let kernels = kernels.reshape([batch * n, k]);
        let hidden = MASK_KERNEL_HIDDEN;
        let mut at = 0;
        let mut take = |len: usize| {
            let t = kernels.clone().narrow(1, at, len);
            at += len;
            t
        };
        let w1 = take(hidden * channels).reshape([batch * n, hidden, channels]);
        let b1 = take(hidden).reshape([batch * n, hidden, 1]);
        let w2 = take(hidden).reshape([batch * n, 1, hidden]);
        let b2 = take(1).reshape([batch * n, 1, 1]);
        let z = burn::tensor::activation::relu(w1.matmul(x) + b1);
        let masks = w2.matmul(z) + b2; // [B*N, 1, P]
        let masks = upsample2(masks.reshape([batch * n, 1, half, half])).reshape([
            batch,
            n,
            self.mask_size,
            self.mask_size,
        ]);

        InstanceMasks {
            boxes,
            scores,
            masks,
        }
    }
}

/// Bilinear resize to an explicit output size, `align_corners = true` like [`upsample2`].
fn resize_to(x: Tensor<4>, height: usize, width: usize) -> Tensor<4> {
    use burn::nn::interpolate::{Interpolate2dConfig, InterpolateMode};
    if crate::sampling::needs_matmul_resize(&x) {
        return crate::sampling::resize_bilinear_by_matmul(x, height, width);
    }
    Interpolate2dConfig::new()
        .with_output_size(Some([height, width]))
        .with_mode(InterpolateMode::Linear)
        .with_align_corners(true)
        .init()
        .forward(x)
}

/// Binary cross-entropy of mask logits against `{0, 1}` targets, averaged over every pixel of
/// every instance.
///
/// Computed as `softplus(x) - x * t`, which is the stable form: no sigmoid is taken, so a
/// confident logit cannot saturate to a logarithm of zero.
pub fn mask_bce(logits: Tensor<4>, targets: Tensor<4>) -> Tensor<1> {
    let soft = burn::tensor::activation::softplus(logits.clone(), 1.0);
    (soft - logits * targets).mean()
}

/// Shape of a [`SimccHead`], derived from the `mocap-vision` config that declares the keypoint
/// head.
///
/// Only the two transformer widths are this crate's choices. The keypoint *count* and *order*
/// come from the declared [`OutputContract`]s, which take theirs from
/// [`mocap_core::topology`]; the bin count comes from the config's own `keypoint_bins`
/// (`VIS-10`), which this crate reads and does not compute.
#[derive(Clone, Debug, PartialEq)]
pub struct SimccConfig {
    /// The keypoint sets, in the order the config declares them. The head's slots are their
    /// concatenation in this order.
    pub contracts: Vec<OutputContract>,
    /// Channels of the feature map the head reads.
    pub in_channels: usize,
    /// Positions of that feature map (`h * w`).
    pub tokens: usize,
    /// Width of the per-keypoint token the attention block works over.
    pub embed_dims: usize,
    pub num_heads: usize,
    /// Bins per axis, **as the `mocap-vision` config declares it** (`CascadeConfig::keypoint_bins`,
    /// `RefineConfig::keypoint_bins`). Before `VIS-10` the constructors below derived this from
    /// the pixel extent the head sees times a split ratio this crate held; a bin count is an
    /// output shape, so it is declared and eagerly validated beside the keypoint sets instead
    /// (`mocap_vision::outputs::simcc_bins_bounds`).
    pub bins: usize,
}

impl SimccConfig {
    /// From the cascade's step 4, which is this head.
    ///
    /// The keypoint head runs on the RoI-aligned features of step 3, so the frame its
    /// coordinates are classified in is the RoI: `CascadeConfig::roi_extent` pixels of the
    /// input, `roi.output_size^2` tokens. The bins over that frame are the config's
    /// `keypoint_bins`, validated against that extent by `cfg.validate()` above.
    pub fn from_cascade(
        cfg: &CascadeConfig,
        in_channels: usize,
        embed_dims: usize,
        num_heads: usize,
    ) -> Result<SimccConfig, String> {
        cfg.validate().map_err(|e| e.to_string())?;
        let side = cfg.roi.output_size;
        let out = SimccConfig {
            contracts: cfg
                .keypoints
                .iter()
                .map(|s| OutputContract::new(*s, cfg.keypoint_dims))
                .collect(),
            in_channels,
            tokens: side * side,
            embed_dims,
            num_heads,
            bins: cfg.keypoint_bins,
        };
        out.validate()?;
        Ok(out)
    }

    /// From the per-subject refine stage, whose frame is the whole crop and whose feature map
    /// is the deepest one of that crop, and whose bins over that crop are its own declared
    /// `keypoint_bins` (`VIS-10`).
    pub fn from_refine(
        cfg: &RefineConfig,
        in_channels: usize,
        embed_dims: usize,
        num_heads: usize,
    ) -> Result<SimccConfig, String> {
        cfg.validate().map_err(|e| e.to_string())?;
        let side = cfg.crop_size / mocap_vision::stages::DEEPEST_STRIDE;
        let out = SimccConfig {
            contracts: cfg.contracts(),
            in_channels,
            tokens: side * side,
            embed_dims,
            num_heads,
            bins: cfg.keypoint_bins,
        };
        out.validate()?;
        Ok(out)
    }

    /// Total keypoint slots: the declared sets' widths, summed.
    pub fn keypoints(&self) -> usize {
        self.contracts.iter().map(|c| c.output_length).sum()
    }

    /// Axes classified per keypoint (2 or 3), which every declared set must agree on.
    pub fn axes(&self) -> usize {
        self.contracts.first().map_or(0, |c| c.output_dims)
    }

    /// Where each declared set sits in the head's slots. A consumer maps slot to topology
    /// entry with this and [`OutputSet::topology_id`].
    pub fn slot_ranges(&self) -> Vec<(OutputSet, std::ops::Range<usize>)> {
        let mut at = 0;
        self.contracts
            .iter()
            .map(|c| {
                let r = at..at + c.output_length;
                at += c.output_length;
                (c.set, r)
            })
            .collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.contracts.is_empty() {
            return Err("a keypoint head with no declared set emits nothing".into());
        }
        for c in &self.contracts {
            c.validate().map_err(|e| e.to_string())?;
            if !c.set.is_keypoints() {
                return Err(format!(
                    "{:?} is not a keypoint set; coordinate classification needs one",
                    c.set
                ));
            }
            if c.output_dims != self.axes() {
                return Err(format!(
                    "{:?} declares {} values per keypoint, the first set declares {}",
                    c.set,
                    c.output_dims,
                    self.axes()
                ));
            }
        }
        if self.in_channels == 0 || self.tokens == 0 || self.embed_dims == 0 || self.bins < 2 {
            return Err(format!(
                "in_channels {}, tokens {}, embed_dims {} must be positive and bins {} at least 2",
                self.in_channels, self.tokens, self.embed_dims, self.bins
            ));
        }
        if !self.embed_dims.is_multiple_of(self.num_heads.max(1)) || self.num_heads == 0 {
            return Err(format!(
                "embed_dims {} must be divisible by num_heads {}",
                self.embed_dims, self.num_heads
            ));
        }
        Ok(())
    }
}

/// Keypoint head, RTMW-style **coordinate classification** (cascade step 4).
///
/// RTMPose and RTMW do not regress a coordinate and do not decode a heatmap: each keypoint gets
/// one classification over `bins` positions per axis, which is where the accuracy of a heatmap
/// meets the cost of a vector. The port keeps that: a 1x1 convolution to one channel per
/// keypoint, each keypoint's flattened map embedded to a token, one attention block over the
/// keypoint tokens (RTMPose's gated attention unit, for which this crate has
/// [`AttentionBlock`](mocap_nn::blocks::AttentionBlock) and not a GAU — a difference in the
/// token mixer, not in the head's contract), and one linear per axis to the bins.
///
/// The output is logits, `[B, keypoints, axes, bins]`. [`simcc_loss`] trains them and
/// [`decode_simcc`] turns them into coordinates.
#[derive(Module, Debug)]
pub struct SimccHead {
    reduce: ConvBlock,
    to_keypoints: Conv2d,
    embed: Linear,
    attention: AttentionBlock,
    axes: Vec<Linear>,
    #[module(skip)]
    cfg: SimccConfig,
}

impl SimccHead {
    pub fn new(cfg: &SimccConfig, device: &Device) -> Result<Self, String> {
        cfg.validate()?;
        let keypoints = cfg.keypoints();
        Ok(SimccHead {
            reduce: ConvBlock::new(cfg.in_channels, cfg.in_channels, 3, 1, 1, device),
            to_keypoints: Conv2dConfig::new([cfg.in_channels, keypoints], [1, 1])
                .with_padding(PaddingConfig2d::Valid)
                .init(device),
            embed: LinearConfig::new(cfg.tokens, cfg.embed_dims).init(device),
            attention: AttentionBlock::new(cfg.embed_dims, cfg.num_heads, device),
            axes: (0..cfg.axes())
                .map(|_| LinearConfig::new(cfg.embed_dims, cfg.bins).init(device))
                .collect(),
            cfg: cfg.clone(),
        })
    }

    pub fn config(&self) -> &SimccConfig {
        &self.cfg
    }

    /// `[B, in_channels, h, w]` with `h * w = tokens` -> `[B, keypoints, axes, bins]` logits.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let [batch, _, h, w] = x.dims();
        assert_eq!(
            h * w,
            self.cfg.tokens,
            "the head is built for {} positions",
            self.cfg.tokens
        );
        let k = self.cfg.keypoints();
        let t = self
            .to_keypoints
            .forward(self.reduce.forward(x))
            .flatten::<3>(2, 3); // [B, K, tokens]
        let z = self.embed.forward(t); // [B, K, dims]
        let z = self.attention.forward(z.clone(), z.clone(), z);
        let per_axis: Vec<Tensor<4>> = self
            .axes
            .iter()
            .map(|l| l.forward(z.clone()).unsqueeze_dim::<4>(2))
            .collect();
        Tensor::cat(per_axis, 2).reshape([batch, k, self.cfg.axes(), self.cfg.bins])
    }
}

/// Cross-entropy of coordinate-classification logits against a target distribution over the
/// bins, summed over bins and averaged over batch, keypoint and axis.
///
/// This is the SimCC loss: the targets are a distribution (see [`simcc_gaussian_targets`]), not
/// a one-hot index, so the loss is a cross-entropy against them rather than a negative
/// log-likelihood of one class.
pub fn simcc_loss(logits: Tensor<4>, targets: Tensor<4>) -> Tensor<1> {
    let logp = burn::tensor::activation::log_softmax(logits, 3);
    (targets * logp).sum_dim(3).mean().neg()
}

/// Gaussian-smoothed targets over the bins for coordinates in `[0, 1]`.
///
/// `coords` is `[B, keypoints, axes]` row-major and the result is `[B, keypoints, axes, bins]`,
/// each row normalised to sum to one. `sigma_bins` is the label width in bins (RTMPose's
/// `sigma`, in the same units as the bins).
pub fn simcc_gaussian_targets(
    coords: &[f32],
    rows: usize,
    bins: usize,
    sigma_bins: f32,
    shape: [usize; 4],
    device: &Device,
) -> Tensor<4> {
    assert_eq!(coords.len(), rows, "coords must hold one value per row");
    assert_eq!(shape[0] * shape[1] * shape[2], rows, "shape disagrees");
    assert_eq!(shape[3], bins, "shape disagrees on the bin count");
    let mut out = vec![0f32; rows * bins];
    for (r, c) in coords.iter().enumerate() {
        let centre = c * (bins - 1) as f32;
        let row = &mut out[r * bins..(r + 1) * bins];
        let mut total = 0.0;
        for (b, v) in row.iter_mut().enumerate() {
            let d = (b as f32 - centre) / sigma_bins;
            *v = (-0.5 * d * d).exp();
            total += *v;
        }
        for v in row.iter_mut() {
            *v /= total;
        }
    }
    Tensor::from_data(TensorData::new(out, shape.to_vec()), device)
}

/// Coordinates in `[0, 1]` from classification logits, by the bin of the largest logit.
///
/// Argmax is RTMPose's decode. It is not differentiable and is not meant to be: the loss
/// trains the distribution ([`simcc_loss`]), and this is what an inference pass reports.
pub fn decode_simcc(logits: Tensor<4>) -> Tensor<3> {
    let bins = logits.dims()[3];
    let idx = logits.argmax(3).squeeze_dim::<3>(3);
    idx.float().div_scalar((bins - 1) as f32)
}

/// What [`SmplxHead`] emits for one instance batch, split into the SMPL-X parameter blocks.
#[derive(Clone, Debug)]
pub struct SmplxParams {
    /// `[I, SMPLX_JOINTS, 3]` axis-angle, in SMPL-X joint order.
    pub pose: Tensor<3>,
    /// `[I, shape_coeffs]` body shape (betas).
    pub shape: Tensor<2>,
    /// `[I, expression_coeffs]`, or `None` when the config asks for none.
    pub expression: Option<Tensor<2>>,
    /// `[I, 3]` weak-perspective camera `(scale, tx, ty)`, or `None`.
    pub camera: Option<Tensor<2>>,
}

/// SMPL-X parameter head, Multi-HMR-style (cascade step 3).
///
/// Multi-HMR's human perception head is one **query token per person** cross-attending the
/// backbone's tokens, then an MLP to the body-model parameters — no per-joint heatmap and no
/// iterative regressor. The port keeps that shape, over the RoI-aligned patch of one instance:
/// the patch's cells are the memory tokens, their mean projects to the query, and
/// [`LlLmAttention`] is the cross-attention (it is already query-to-memory attention with
/// positional tables on both sides, which is what this head needs; writing a second one would
/// add a primitive for nothing).
///
/// **Two deviations, stated rather than hidden.** Multi-HMR's query comes from a detection
/// score map, which does not exist at this seam — the cascade's step 2 supplies the instance
/// and step 3 gets a patch — so the query is the patch's own pooled summary. And the patch
/// arrives already aligned: `RoIAlign` is not in this crate (it is `BURN-6`), so the head takes
/// the RoI patch as its input rather than cutting it.
///
/// Widths come from [`SmplxHeadConfig`]: `3 * SMPLX_JOINTS` pose values, `shape_coeffs`,
/// `expression_coeffs` and a 3-vector camera when asked, which is exactly
/// [`SmplxHeadConfig::values`].
#[derive(Module, Debug)]
pub struct SmplxHead {
    project: Linear,
    query: Linear,
    attention: LlLmAttention,
    mlp: Mlp,
    #[module(skip)]
    cfg: SmplxHeadConfig,
    #[module(skip)]
    roi: RoiConfig,
    #[module(skip)]
    dims: usize,
}

impl SmplxHead {
    /// `in_channels` is the width of the feature map the RoI patch is cut from; `dims` the
    /// width of the attention and of the MLP's input.
    pub fn new(
        cfg: &SmplxHeadConfig,
        roi: &RoiConfig,
        in_channels: usize,
        dims: usize,
        hidden: usize,
        device: &Device,
    ) -> Result<Self, String> {
        cfg.validate().map_err(|e| e.to_string())?;
        roi.validate().map_err(|e| e.to_string())?;
        if in_channels == 0 || dims == 0 || hidden == 0 {
            return Err("in_channels, dims and hidden must be positive".into());
        }
        let tokens = roi.output_size * roi.output_size;
        let mlp = MlpConfig {
            input: dims,
            hidden: vec![hidden],
            output: cfg.values(),
            activation: Activation::Gelu,
            layer_norm: true,
            // A freshly built head emits the mean pose rather than a saturated one.
            output_gain: 0.01,
        };
        mlp.validate().map_err(|e| e.to_string())?;
        Ok(SmplxHead {
            project: LinearConfig::new(in_channels, dims).init(device),
            query: LinearConfig::new(dims, dims).init(device),
            attention: LlLmAttention::new(dims, 1, tokens, device),
            mlp: Mlp::new(&mlp, device),
            cfg: cfg.clone(),
            roi: roi.clone(),
            dims,
        })
    }

    /// Values the head regresses per instance, which is [`SmplxHeadConfig::values`].
    pub fn values(&self) -> usize {
        self.cfg.values()
    }

    pub fn config(&self) -> &SmplxHeadConfig {
        &self.cfg
    }

    /// `[I, in_channels, R, R]` RoI-aligned patches -> `[I, values]`, the flat parameter vector.
    ///
    /// The flat form is what a loss and a checkpoint want; [`Self::split`] gives the blocks.
    pub fn forward_flat(&self, roi: Tensor<4>) -> Tensor<2> {
        let [instances, _, h, w] = roi.dims();
        let tokens = self.roi.output_size * self.roi.output_size;
        assert_eq!(
            h * w,
            tokens,
            "the head is built for a {0}x{0} RoI patch",
            self.roi.output_size
        );
        let memory = self.project.forward(roi.flatten::<3>(2, 3).swap_dims(1, 2));
        let q = self.query.forward(memory.clone().mean_dim(1)); // [I, 1, dims]
        let attended = self.attention.forward(q, memory);
        self.mlp.forward(attended.reshape([instances, self.dims]))
    }

    /// Splits a flat parameter vector into the SMPL-X blocks, in the order
    /// `pose, shape, expression, camera` — the order [`SmplxHeadConfig::values`] counts them in.
    pub fn split(&self, flat: Tensor<2>) -> SmplxParams {
        let instances = flat.dims()[0];
        let mut at = 0;
        let mut take = |len: usize| {
            let t = flat.clone().narrow(1, at, len);
            at += len;
            t
        };
        let pose = take(self.cfg.pose_values()).reshape([instances, SMPLX_JOINTS, 3]);
        let shape = take(self.cfg.shape_coeffs);
        let expression = (self.cfg.expression_coeffs > 0).then(|| take(self.cfg.expression_coeffs));
        let camera = self.cfg.camera.then(|| take(3));
        SmplxParams {
            pose,
            shape,
            expression,
            camera,
        }
    }

    /// [`Self::forward_flat`] then [`Self::split`].
    pub fn forward(&self, roi: Tensor<4>) -> SmplxParams {
        self.split(self.forward_flat(roi))
    }
}
