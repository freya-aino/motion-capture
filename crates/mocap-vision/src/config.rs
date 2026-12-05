//! Model configuration with eager shape validation, so mistakes surface at config time and not
//! as a tensor-shape panic deep inside a framework.

use serde::{Deserialize, Serialize};

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ConfigError {
    #[error("{0}")]
    Invalid(String),
    /// A single field is out of range. Carries the field name and the offending value, so a
    /// caller (and a test) can see *which* knob is wrong without parsing prose.
    #[error("{field} = {value}: {reason}")]
    Field {
        field: &'static str,
        value: String,
        reason: String,
    },
}

impl ConfigError {
    /// The offending field name, for the structured variant.
    pub fn field(&self) -> Option<&'static str> {
        match self {
            ConfigError::Field { field, .. } => Some(field),
            ConfigError::Invalid(_) => None,
        }
    }

    /// The offending value as it was rendered, for the structured variant.
    pub fn value(&self) -> Option<&str> {
        match self {
            ConfigError::Field { value, .. } => Some(value),
            ConfigError::Invalid(_) => None,
        }
    }
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError::Invalid(msg.into()))
}

/// Reject one field, naming it and its value.
pub(crate) fn bad_field<T>(
    field: &'static str,
    value: impl std::fmt::Display,
    reason: impl Into<String>,
) -> Result<T, ConfigError> {
    Err(ConfigError::Field {
        field,
        value: value.to_string(),
        reason: reason.into(),
    })
}

/// Multi-scale residual-refinement head (RePFormer-style, `PyramidTransformerHead`).
///
/// The head consumes the three deepest backbone feature maps at strides 8/16/32 with channels
/// `dims/4`, `dims/2`, `dims` and spatial sizes `4s x 4s`, `2s x 2s`, `s x s` where
/// `s = sqrt(input_length)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeadConfig {
    /// Channels of the deepest feature map (320 for ConvNeXtV2-atto).
    pub input_dims: usize,
    /// Positions of the deepest feature map (`s * s`, 49 for a 7x7 map).
    pub input_length: usize,
    /// Values per output slot (4 for a box).
    pub output_dims: usize,
    /// Output slots (maximum number of boxes).
    pub output_length: usize,
    pub num_heads: usize,
}

/// One backbone feature map the head expects, shallow to deep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureShape {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
}

impl HeadConfig {
    /// The legacy training configuration.
    pub fn prototype() -> HeadConfig {
        HeadConfig {
            input_dims: 320,
            input_length: 49,
            output_dims: 4,
            output_length: 5,
            num_heads: 4,
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.input_dims == 0
            || self.input_length == 0
            || self.output_dims == 0
            || self.output_length == 0
            || self.num_heads == 0
        {
            return invalid("all head dimensions must be positive");
        }
        if !self.input_dims.is_multiple_of(4) {
            return invalid(format!(
                "input_dims {} must be divisible by 4 (channels halve twice)",
                self.input_dims
            ));
        }
        let side = self.side();
        if side * side != self.input_length {
            return invalid(format!(
                "input_length {} must be a perfect square (square feature map)",
                self.input_length
            ));
        }
        if side < 5 {
            // The initial predictor applies two kernel-size-2 C2f blocks, each shrinking the map by 1x2.
            return invalid(format!(
                "feature map side {side} is too small (need at least 5)"
            ));
        }
        for d in [self.input_dims / 2, self.input_dims / 4] {
            if !d.is_multiple_of(self.num_heads) {
                return invalid(format!(
                    "attention width {d} must be divisible by num_heads {}",
                    self.num_heads
                ));
            }
        }
        Ok(())
    }

    fn side(&self) -> usize {
        (self.input_length as f64).sqrt().round() as usize
    }

    /// Shapes of the three feature maps, shallow to deep (`z_1, z_2, z_3`).
    pub fn feature_shapes(&self) -> [FeatureShape; 3] {
        let s = self.side();
        [
            FeatureShape {
                channels: self.input_dims / 4,
                height: 4 * s,
                width: 4 * s,
            },
            FeatureShape {
                channels: self.input_dims / 2,
                height: 2 * s,
                width: 2 * s,
            },
            FeatureShape {
                channels: self.input_dims,
                height: s,
                width: s,
            },
        ]
    }

    /// Number of refinement outputs (initial prediction plus three refinements).
    pub const NUM_PREDICTIONS: usize = 4;
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// timm model name of the pretrained backbone.
    pub backbone: String,
    /// Square input resolution.
    pub input_size: usize,
    /// Train the backbone too (second stage of the two-step recipe).
    pub finetune: bool,
    pub head: HeadConfig,
}

impl ModelConfig {
    pub fn prototype() -> ModelConfig {
        ModelConfig {
            backbone: "convnextv2_atto.fcmae_ft_in1k".into(),
            input_size: 224,
            finetune: false,
            head: HeadConfig::prototype(),
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        self.head.validate()?;
        // The deepest map is at stride 32.
        let expect = self.head.feature_shapes()[2].height * 32;
        if self.input_size != expect {
            return invalid(format!(
                "input_size {} does not match the head's feature map ({} x32 = {expect})",
                self.input_size,
                expect / 32
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prototype_is_valid_and_matches_convnext_atto_stages() {
        let m = ModelConfig::prototype();
        assert_eq!(m.validate(), Ok(()));
        let s = m.head.feature_shapes();
        assert_eq!(
            s[0],
            FeatureShape {
                channels: 80,
                height: 28,
                width: 28
            }
        );
        assert_eq!(
            s[1],
            FeatureShape {
                channels: 160,
                height: 14,
                width: 14
            }
        );
        assert_eq!(
            s[2],
            FeatureShape {
                channels: 320,
                height: 7,
                width: 7
            }
        );
    }

    #[test]
    fn rejects_bad_shapes() {
        let mut h = HeadConfig::prototype();
        h.input_dims = 322;
        assert!(h.validate().is_err());
        let mut h = HeadConfig::prototype();
        h.input_length = 50;
        assert!(h.validate().is_err());
        let mut h = HeadConfig::prototype();
        h.num_heads = 3;
        assert!(h.validate().is_err());
        let mut h = HeadConfig::prototype();
        h.input_length = 16; // 4x4 map: too small for the initial predictor
        assert!(h.validate().is_err());
    }

    #[test]
    fn input_size_must_match_feature_map() {
        let mut m = ModelConfig::prototype();
        m.input_size = 256;
        assert!(m.validate().is_err());
    }
}
