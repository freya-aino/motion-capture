//! Shared by `tests/vit.rs` and `tests/vit_wgpu.rs`: synthetic timm-named ViT weights.

use mocap_burn::vit::{PosEmbed, TimmLayout, VitConfig};
use mocap_data::rng::Rng;
use mocap_data::{TensorF32, WeightMap};

pub fn noise(shape: [usize; 4], seed: u64) -> TensorF32 {
    let mut r = Rng::new(seed);
    let n = shape.iter().product::<usize>();
    TensorF32::new(shape.to_vec(), (0..n).map(|_| r.next_f32()).collect()).unwrap()
}

/// Weights with timm's tensor names and PyTorch layouts, written out here independently of the
/// loader so that the two have to agree. A learned positional table is on a `source` x `source`
/// grid, as a checkpoint's would be.
pub fn fake_timm_weights(cfg: &VitConfig, source: usize, seed: u64) -> WeightMap {
    let mut r = Rng::new(seed);
    let mut w = WeightMap::new();
    let mut put = |name: String, shape: &[usize]| {
        let n: usize = shape.iter().product();
        let data = (0..n).map(|_| r.range_f32(-0.2, 0.2)).collect();
        w.insert(name, TensorF32::new(shape.to_vec(), data).unwrap());
    };
    let d = cfg.dim;
    put("cls_token".into(), &[1, 1, d]);
    if cfg.registers > 0 {
        put("reg_token".into(), &[1, cfg.registers, d]);
    }
    if let PosEmbed::Learned { class_embedded, .. } = cfg.pos {
        put(
            "pos_embed".into(),
            &[1, usize::from(class_embedded) + source * source, d],
        );
    }
    put(
        "patch_embed.proj.weight".into(),
        &[d, 3, cfg.patch, cfg.patch],
    );
    put("patch_embed.proj.bias".into(), &[d]);
    let (ls1, ls2) = match cfg.layout {
        TimmLayout::VisionTransformer => ("ls1.gamma", "ls2.gamma"),
        TimmLayout::Eva => ("gamma_1", "gamma_2"),
    };
    for i in 0..cfg.depth {
        let p = format!("blocks.{i}");
        put(format!("{p}.norm1.weight"), &[d]);
        put(format!("{p}.norm1.bias"), &[d]);
        put(format!("{p}.attn.qkv.weight"), &[3 * d, d]);
        match (cfg.qkv_bias, cfg.layout) {
            (false, _) => {}
            (true, TimmLayout::VisionTransformer) => put(format!("{p}.attn.qkv.bias"), &[3 * d]),
            (true, TimmLayout::Eva) => {
                put(format!("{p}.attn.q_bias"), &[d]);
                put(format!("{p}.attn.v_bias"), &[d]);
            }
        }
        put(format!("{p}.attn.proj.weight"), &[d, d]);
        put(format!("{p}.attn.proj.bias"), &[d]);
        put(format!("{p}.{ls1}"), &[d]);
        put(format!("{p}.norm2.weight"), &[d]);
        put(format!("{p}.norm2.bias"), &[d]);
        put(format!("{p}.mlp.fc1.weight"), &[cfg.mlp_ratio * d, d]);
        put(format!("{p}.mlp.fc1.bias"), &[cfg.mlp_ratio * d]);
        put(format!("{p}.mlp.fc2.weight"), &[d, cfg.mlp_ratio * d]);
        put(format!("{p}.mlp.fc2.bias"), &[d]);
        put(format!("{p}.{ls2}"), &[d]);
    }
    put("norm.weight".into(), &[d]);
    put("norm.bias".into(), &[d]);
    w
}
