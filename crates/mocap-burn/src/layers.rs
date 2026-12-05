//! Extraction-specific Burn layers: the RePFormer-derived pyramid head pieces.
//!
//! Ported from `legacy/motion_capture/components/transformer.py`. These name
//! `mocap_vision` types, which is why they do not live in `mocap-nn`. The generic blocks
//! they are built from are re-exported below so existing paths keep working.

use burn::module::Param;
use burn::prelude::*;
use mocap_nn::blocks::{AttentionBlock, constant_table};
use mocap_vision::posenc::pyramid_positional_table;

pub use mocap_nn::blocks::{BottleneckBlock, C2f, ConvBlock, Sppf};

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
