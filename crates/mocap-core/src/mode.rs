//! Operating modes and the Live resource budget (docs/modes.md).

use serde::{Deserialize, Serialize};

/// Per-session operating mode. Both modes share the Perception Stream contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Offline, non-causal, bidirectional encoders; targets Blender as animation priors.
    #[default]
    Transfer,
    /// Real time, causal, budgeted; targets game-engine-ready export.
    Live,
}

impl Mode {
    /// Live sessions may only use past frames plus a bounded lookahead.
    pub fn is_causal(self) -> bool {
        matches!(self, Mode::Live)
    }
}

/// Hard cap for a Live session on the reference machine, as fractions in `(0, 1]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LiveBudget {
    #[serde(default = "default_cap")]
    pub gpu_util: f32,
    #[serde(default = "default_cap")]
    pub cpu_util: f32,
    #[serde(default = "default_cap")]
    pub vram_fraction: f32,
    /// Frames of lookahead the Live pipeline may use (counts against latency).
    #[serde(default = "default_lookahead")]
    pub max_lookahead_frames: u32,
}

fn default_cap() -> f32 {
    0.20
}
fn default_lookahead() -> u32 {
    2
}

impl Default for LiveBudget {
    fn default() -> Self {
        LiveBudget {
            gpu_util: default_cap(),
            cpu_util: default_cap(),
            vram_fraction: default_cap(),
            max_lookahead_frames: default_lookahead(),
        }
    }
}

impl LiveBudget {
    pub fn validate(&self) -> Result<(), String> {
        for (name, v) in [
            ("gpu_util", self.gpu_util),
            ("cpu_util", self.cpu_util),
            ("vram_fraction", self.vram_fraction),
        ] {
            if !(v > 0.0 && v <= 1.0) {
                return Err(format!("{name} must be in (0, 1], got {v}"));
            }
        }
        Ok(())
    }

    /// VRAM the session may reserve on a card with `total_bytes`.
    pub fn vram_bytes(&self, total_bytes: u64) -> u64 {
        (total_bytes as f64 * self.vram_fraction as f64) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_budget_is_twenty_percent() {
        let b = LiveBudget::default();
        assert_eq!((b.gpu_util, b.cpu_util, b.vram_fraction), (0.2, 0.2, 0.2));
        b.validate().unwrap();
        // 12 GB reference card -> about 2.4 GB.
        let twelve_gb = 12u64 * 1024 * 1024 * 1024;
        let got = b.vram_bytes(twelve_gb) as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((got - 2.4).abs() < 0.01);
    }

    #[test]
    fn invalid_budget_is_rejected() {
        let b = LiveBudget {
            gpu_util: 0.0,
            ..LiveBudget::default()
        };
        assert!(b.validate().is_err());
        let b = LiveBudget {
            vram_fraction: 1.5,
            ..LiveBudget::default()
        };
        assert!(b.validate().is_err());
    }

    #[test]
    fn only_live_is_causal() {
        assert!(Mode::Live.is_causal());
        assert!(!Mode::Transfer.is_causal());
        assert_eq!(Mode::default(), Mode::Transfer);
    }
}
