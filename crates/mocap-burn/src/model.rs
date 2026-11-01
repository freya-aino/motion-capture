use crate::backbone::YoloBackbone;
use crate::head::PyramidTransformerHead;
use burn::prelude::*;
use mocap_vision::config::HeadConfig;

/// Backbone + refinement head. Output slots are `[x0, y0, x1, y1]` boxes.
#[derive(Module, Debug)]
pub struct Detector {
    backbone: YoloBackbone,
    head: PyramidTransformerHead,
}

impl Detector {
    /// Trainable-from-scratch detector for the given head layout. `depth` scales the backbone.
    pub fn new(head: &HeadConfig, depth: usize, device: &Device) -> Self {
        Detector {
            backbone: YoloBackbone::new(head.input_dims, depth, 3, device),
            head: PyramidTransformerHead::new(head, device),
        }
    }

    /// `images`: `[B, 3, H, W]` -> four predictions `[B, M, 4]`, coarse to fine.
    pub fn forward(&self, images: Tensor<4>) -> [Tensor<3>; 4] {
        self.head.forward(self.backbone.forward(images))
    }
}
