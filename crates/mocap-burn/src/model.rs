use crate::backbone::YoloBackbone;
use crate::convnext::{ConvNextConfig, ConvNextV2};
use crate::head::PyramidTransformerHead;
use crate::vit::{Vit, VitBackbone, VitConfig};
use burn::prelude::*;
use mocap_data::WeightMap;
use mocap_vision::config::HeadConfig;

/// How raw head outputs become `[x0, y0, x1, y1]` boxes in `[0, 1]`.
///
/// The head ends in LayerNorm residuals, so raw outputs have unit scale and no relation to the
/// normalised targets. `Raw` keeps the legacy behaviour; `CenterSize` squashes the four channels
/// to `[0, 1]` and reads them as `(cx, cy, w, h)`, which always yields valid, ordered boxes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BoxParam {
    Raw,
    #[default]
    CenterSize,
}

impl BoxParam {
    /// Applies the parameterisation to a head's raw `[B, slots, 4]` output. Public because
    /// [`crate::head::SegmentationHead`] emits boxes too and reads them the same way.
    pub fn apply(self, x: Tensor<3>) -> Tensor<3> {
        match self {
            BoxParam::Raw => x,
            BoxParam::CenterSize => {
                let s = burn::tensor::activation::sigmoid(x);
                let c = s.clone().narrow(2, 0, 2);
                let half = s.narrow(2, 2, 2) * 0.5;
                Tensor::cat(vec![c.clone() - half.clone(), c + half], 2)
            }
        }
    }
}

/// Which backbone feeds the head.
#[derive(Clone, Debug)]
pub enum BackboneSpec {
    /// From-scratch YOLO-style backbone; `depth` scales its C2f blocks.
    Yolo { depth: usize },
    /// ConvNeXt-V2, randomly initialised or loaded from timm weights.
    ConvNext {
        cfg: ConvNextConfig,
        pretrained: Option<WeightMap>,
    },
    /// A plain ViT (DINOv2 / DINOv3) under this crate's pyramid adapter, randomly initialised
    /// or loaded from timm weights. The adapter is never pretrained.
    Vit {
        cfg: VitConfig,
        pretrained: Option<WeightMap>,
    },
}

#[derive(Module, Debug)]
#[allow(clippy::large_enum_variant)] // one per model, never in bulk
enum Backbone {
    Yolo(YoloBackbone),
    ConvNext(ConvNextV2),
    Vit(VitBackbone),
}

impl Backbone {
    /// `frozen` stops the gradient at the pretrained part's output. For the two convolutional
    /// backbones that is the three maps; for a ViT it is the encoder's tokens, so the pyramid
    /// adapter above them — which no checkpoint supplies — still trains.
    fn forward(&self, x: Tensor<4>, frozen: bool) -> [Tensor<4>; 3] {
        let detach = |f: [Tensor<4>; 3]| if frozen { f.map(|t| t.detach()) } else { f };
        match self {
            Backbone::Yolo(b) => detach(b.forward(x)),
            Backbone::ConvNext(b) => detach(b.forward(x)),
            Backbone::Vit(b) => b.forward(x, frozen),
        }
    }
}

/// Backbone + refinement head. Output slots are `[x0, y0, x1, y1]` boxes.
#[derive(Module, Debug)]
pub struct Detector {
    backbone: Backbone,
    head: PyramidTransformerHead,
    #[module(skip)]
    param: BoxParam,
    /// Stop gradients at the backbone output (step one of the two-step recipe).
    #[module(skip)]
    frozen: bool,
}

impl Detector {
    pub fn new(
        head: &HeadConfig,
        backbone: &BackboneSpec,
        param: BoxParam,
        frozen: bool,
        device: &Device,
    ) -> Result<Self, String> {
        let backbone = match backbone {
            BackboneSpec::Yolo { depth } => {
                Backbone::Yolo(YoloBackbone::new(head.input_dims, *depth, 3, device))
            }
            BackboneSpec::ConvNext { cfg, pretrained } => {
                if cfg.dims[3] != head.input_dims {
                    return Err(format!(
                        "head input_dims {} must equal the backbone's last stage width {}",
                        head.input_dims, cfg.dims[3]
                    ));
                }
                Backbone::ConvNext(match pretrained {
                    Some(w) => ConvNextV2::from_weights(cfg, w, device)?,
                    None => ConvNextV2::new(cfg, device),
                })
            }
            BackboneSpec::Vit { cfg, pretrained } => {
                cfg.validate()?;
                if !head.input_dims.is_multiple_of(4) {
                    return Err(format!(
                        "head input_dims {} must be a multiple of 4 to carry a pyramid",
                        head.input_dims
                    ));
                }
                let vit = match pretrained {
                    Some(w) => Vit::from_weights(cfg, w, device)?,
                    None => Vit::new(cfg, device),
                };
                // The widths the head expects, as the other two backbones produce them.
                let dims = [head.input_dims / 4, head.input_dims / 2, head.input_dims];
                Backbone::Vit(VitBackbone::new(vit, dims, device))
            }
        };
        Ok(Detector {
            backbone,
            head: PyramidTransformerHead::new(head, device),
            param,
            frozen,
        })
    }

    /// `images`: `[B, 3, H, W]` -> four predictions `[B, M, 4]`, coarse to fine.
    pub fn forward(&self, images: Tensor<4>) -> [Tensor<3>; 4] {
        self.forward_with_features(images).0
    }

    /// [`Self::forward`] plus the backbone's three feature maps, which are the intermediates
    /// distillation matches ([`crate::distill`]). The maps are returned *after* the frozen
    /// detach, so with a frozen backbone the feature-matching term has no gradient path into
    /// the backbone — which is what freezing it means.
    pub fn forward_with_features(&self, images: Tensor<4>) -> ([Tensor<3>; 4], [Tensor<4>; 3]) {
        let p = self.param;
        // The input image is an activation-quantisation site (`input`): an engine running this
        // model in int8 quantises what it is handed. Outside a quantisation context this is the
        // identity (`mocap_nn::quant`).
        let features = self
            .backbone
            .forward(mocap_nn::quant::act("input", images), self.frozen);
        let preds = self.head.forward(features.clone()).map(|o| p.apply(o));
        (preds, features)
    }
}
