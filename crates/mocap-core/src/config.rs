//! Typed configuration loaded from TOML. Replaces the legacy hardcoded dataset paths (docs/architecture.md).

use crate::mode::{LiveBudget, Mode};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("cannot read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("invalid config: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("dataset '{0}' has no configured root")]
    UnknownDataset(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Dataset name (e.g. `wider_face`) to root directory.
    #[serde(default)]
    pub datasets: BTreeMap<String, PathBuf>,
    #[serde(default = "default_models_dir")]
    pub models_dir: PathBuf,
    #[serde(default = "default_checkpoints_dir")]
    pub checkpoints_dir: PathBuf,
    /// Simulation tick in Hz (docs/architecture.md, time model).
    #[serde(default = "default_sim_hz")]
    pub sim_hz: f32,
    /// Default operating mode for new sessions (docs/modes.md).
    #[serde(default)]
    pub mode: Mode,
    /// Resource cap enforced on Live sessions.
    #[serde(default)]
    pub live_budget: LiveBudget,
}

fn default_models_dir() -> PathBuf {
    "models".into()
}
fn default_checkpoints_dir() -> PathBuf {
    "checkpoints".into()
}
fn default_sim_hz() -> f32 {
    60.0
}

impl Default for Config {
    fn default() -> Self {
        Config {
            datasets: BTreeMap::new(),
            models_dir: default_models_dir(),
            checkpoints_dir: default_checkpoints_dir(),
            sim_hz: default_sim_hz(),
            mode: Mode::default(),
            live_budget: LiveBudget::default(),
        }
    }
}

impl Config {
    pub fn from_toml_str(s: &str) -> Result<Config, ConfigError> {
        Ok(toml::from_str(s)?)
    }

    pub fn load(path: &Path) -> Result<Config, ConfigError> {
        let s = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.into(),
            source,
        })?;
        Self::from_toml_str(&s)
    }

    pub fn dataset_root(&self, name: &str) -> Result<&Path, ConfigError> {
        self.datasets
            .get(name)
            .map(PathBuf::as_path)
            .ok_or_else(|| ConfigError::UnknownDataset(name.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_apply_to_empty_config() {
        let c = Config::from_toml_str("").unwrap();
        assert_eq!(c, Config::default());
        assert_eq!(c.sim_hz, 60.0);
    }

    #[test]
    fn parses_dataset_roots() {
        let c = Config::from_toml_str("[datasets]\nwider_face = \"/data/wider\"\n").unwrap();
        assert_eq!(
            c.dataset_root("wider_face").unwrap(),
            Path::new("/data/wider")
        );
        assert!(matches!(
            c.dataset_root("coco"),
            Err(ConfigError::UnknownDataset(_))
        ));
    }

    #[test]
    fn parses_mode_and_budget() {
        let c = Config::from_toml_str(
            "mode = \"live\"\n[live_budget]\ngpu_util = 0.15\nmax_lookahead_frames = 3\n",
        )
        .unwrap();
        assert_eq!(c.mode, Mode::Live);
        assert_eq!(c.live_budget.gpu_util, 0.15);
        assert_eq!(c.live_budget.cpu_util, 0.20);
        assert_eq!(c.live_budget.max_lookahead_frames, 3);
    }

    #[test]
    fn rejects_unknown_keys() {
        assert!(Config::from_toml_str("typo = 1").is_err());
    }

    #[test]
    fn example_config_parses() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../config/example.toml");
        Config::load(&path).unwrap();
    }
}
