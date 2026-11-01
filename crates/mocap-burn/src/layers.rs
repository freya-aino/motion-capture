//! Ports of `legacy/motion_capture/components/{convolution,transformer}.py`.

use burn::module::Param;
use burn::nn::attention::{MhaInput, MultiHeadAttention, MultiHeadAttentionConfig};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{
    BatchNorm, BatchNormConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig, PaddingConfig2d,
};
use burn::prelude::*;
use burn::tensor::activation::silu;
use mocap_vision::posenc::pyramid_positional_table;

/// Conv (no bias) + BatchNorm + SiLU.
#[derive(Module, Debug)]
pub struct ConvBlock {
    conv: Conv2d,
    bn: BatchNorm,
}

impl ConvBlock {
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        stride: usize,
        padding: usize,
        device: &Device,
    ) -> Self {
        let conv = Conv2dConfig::new([in_ch, out_ch], [kernel, kernel])
            .with_stride([stride, stride])
            .with_padding(PaddingConfig2d::Explicit(
                padding, padding, padding, padding,
            ))
            .with_bias(false)
            .init(device);
        ConvBlock {
            conv,
            bn: BatchNormConfig::new(out_ch).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        silu(self.bn.forward(self.conv.forward(x)))
    }
}

#[derive(Module, Debug)]
pub struct BottleneckBlock {
    conv1: ConvBlock,
    conv2: ConvBlock,
    add: bool,
}

impl BottleneckBlock {
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        shortcut: bool,
        device: &Device,
    ) -> Self {
        let mid = (in_ch + out_ch) / 2;
        BottleneckBlock {
            conv1: ConvBlock::new(in_ch, mid, kernel, 1, 1, device),
            conv2: ConvBlock::new(mid, out_ch, kernel, 1, 1, device),
            add: shortcut && in_ch == out_ch,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = self.conv2.forward(self.conv1.forward(x.clone()));
        if self.add { x + y } else { y }
    }
}

/// CSP bottleneck with two convolutions (YOLOv8 `C2f`).
#[derive(Module, Debug)]
pub struct C2f {
    conv1: ConvBlock,
    blocks: Vec<BottleneckBlock>,
    conv2: ConvBlock,
    hidden: usize,
}

impl C2f {
    pub fn new(
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        n: usize,
        shortcut: bool,
        device: &Device,
    ) -> Self {
        let hidden = (in_ch + out_ch) / 2;
        C2f {
            conv1: ConvBlock::new(in_ch, hidden * 2, kernel, 1, 0, device),
            blocks: (0..n)
                .map(|_| BottleneckBlock::new(hidden, hidden, 3, shortcut, device))
                .collect(),
            conv2: ConvBlock::new((2 + n) * hidden, out_ch, kernel, 1, 0, device),
            hidden,
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let y = self.conv1.forward(x);
        let mut parts = vec![
            y.clone().narrow(1, 0, self.hidden),
            y.narrow(1, self.hidden, self.hidden),
        ];
        for b in &self.blocks {
            let next = b.forward(parts.last().expect("two initial parts").clone());
            parts.push(next);
        }
        self.conv2.forward(Tensor::cat(parts, 1))
    }
}

/// Spatial pyramid pooling, fast variant.
#[derive(Module, Debug)]
pub struct Sppf {
    conv1: ConvBlock,
    conv2: ConvBlock,
    pool: MaxPool2d,
}

impl Sppf {
    pub fn new(in_ch: usize, out_ch: usize, device: &Device) -> Self {
        Sppf {
            conv1: ConvBlock::new(in_ch, in_ch, 1, 1, 0, device),
            conv2: ConvBlock::new(in_ch * 4, out_ch, 1, 1, 0, device),
            pool: MaxPool2dConfig::new([5, 5])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
                .init(),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let x = self.conv1.forward(x);
        let x1 = self.pool.forward(x.clone());
        let x2 = self.pool.forward(x1.clone());
        let x3 = self.pool.forward(x2.clone());
        self.conv2.forward(Tensor::cat(vec![x, x1, x2, x3], 1))
    }
}

/// Post-norm attention block: `LN(MHA(q,k,v) + q)` then `LN(SiLU(Linear(z)) + z)`.
#[derive(Module, Debug)]
pub struct AttentionBlock {
    mha: MultiHeadAttention,
    norm1: LayerNorm,
    ff: Linear,
    norm2: LayerNorm,
}

impl AttentionBlock {
    pub fn new(dims: usize, heads: usize, device: &Device) -> Self {
        AttentionBlock {
            // PyTorch's MultiheadAttention defaults to no dropout; Burn's default is 0.1.
            mha: MultiHeadAttentionConfig::new(dims, heads)
                .with_dropout(0.0)
                .init(device),
            norm1: LayerNormConfig::new(dims).init(device),
            ff: LinearConfig::new(dims, dims).init(device),
            norm2: LayerNormConfig::new(dims).init(device),
        }
    }

    pub fn forward(&self, q: Tensor<3>, k: Tensor<3>, v: Tensor<3>) -> Tensor<3> {
        let z = self.mha.forward(MhaInput::new(q.clone(), k, v)).context;
        let z = self.norm1.forward(z + q);
        self.norm2.forward(silu(self.ff.forward(z.clone())) + z)
    }
}

/// Constant (non-trained) table, kept as a parameter so it travels with checkpoints like the
/// legacy `nn.Parameter(requires_grad=False)`.
fn constant_table(data: Vec<f32>, shape: [usize; 2], device: &Device) -> Param<Tensor<2>> {
    Param::from_tensor(Tensor::from_data(
        TensorData::new(data, shape.to_vec()),
        device,
    ))
    .set_require_grad(false)
}

/// Refines a feature map using the upsampled memory of the coarser level (RePFormer).
#[derive(Module, Debug)]
pub struct PyramidTransformer {
    attention: AttentionBlock,
    /// `[dims, length]`
    positional: Param<Tensor<2>>,
}

impl PyramidTransformer {
    pub fn new(dims: usize, length: usize, heads: usize, device: &Device) -> Self {
        PyramidTransformer {
            attention: AttentionBlock::new(dims, heads, device),
            positional: constant_table(
                pyramid_positional_table(dims, length),
                [dims, length],
                device,
            ),
        }
    }

    pub fn forward(&self, feature_map: Tensor<4>, memory: Tensor<4>) -> Tensor<4> {
        let shape = feature_map.dims();
        let v_hat = (feature_map.clone() * memory).flatten::<3>(2, 3); // [B, C, L]
        let pos = self.positional.val().detach().unsqueeze_dim::<3>(0); // [1, C, L]
        let fm = feature_map.flatten::<3>(2, 3);
        let y = self.attention.forward(
            (fm + pos.clone()).swap_dims(1, 2),
            (v_hat.clone() + pos).swap_dims(1, 2),
            v_hat.swap_dims(1, 2),
        );
        y.swap_dims(1, 2).reshape(shape)
    }
}

/// Landmark-to-landmark then landmark-to-memory attention (RePFormer).
#[derive(Module, Debug)]
pub struct LlLmAttention {
    ll: AttentionBlock,
    lm: AttentionBlock,
    /// `[query_length, dims]`
    query_pos: Param<Tensor<2>>,
    /// `[memory_length, dims]`
    memory_pos: Param<Tensor<2>>,
}

impl LlLmAttention {
    pub fn new(dims: usize, query_length: usize, memory_length: usize, device: &Device) -> Self {
        let transposed = |len: usize| {
            let t = pyramid_positional_table(dims, len); // [dims, len]
            let mut out = vec![0f32; dims * len];
            for c in 0..dims {
                for p in 0..len {
                    out[p * dims + c] = t[c * len + p];
                }
            }
            out
        };
        LlLmAttention {
            ll: AttentionBlock::new(dims, 1, device),
            lm: AttentionBlock::new(dims, 1, device),
            query_pos: constant_table(transposed(query_length), [query_length, dims], device),
            memory_pos: constant_table(transposed(memory_length), [memory_length, dims], device),
        }
    }

    pub fn forward(&self, queries: Tensor<3>, memory: Tensor<3>) -> Tensor<3> {
        let qp = self.query_pos.val().detach().unsqueeze_dim::<3>(0);
        let mp = self.memory_pos.val().detach().unsqueeze_dim::<3>(0);
        let qk = queries.clone() + qp.clone();
        let queries = self.ll.forward(qk.clone(), qk, queries);
        self.lm.forward(queries + qp, memory.clone() + mp, memory)
    }
}
