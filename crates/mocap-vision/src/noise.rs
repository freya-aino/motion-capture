//! The noise profile file format (SPEC.md "Outputs for the mapper's training").
//!
//! The extraction system's measured error statistics -- per-joint bias, jitter, dropout and
//! occlusion patterns -- are exported so the RL side can domain-randomise its policy training.
//! That coupling goes **through data, not code**: `mocap-rl` is a mapper crate and
//! `tools/check_deps.py` forbids it from importing this one. The profile therefore has to be a
//! self-describing file that a consumer can parse without linking against `mocap-vision`.
//!
//! # Format
//!
//! TOML, matching the rest of the repo's data files (the rig description, style presets, the
//! retarget naming table). One flat header, one `[defaults]` table and one `[[joints]]` entry
//! per joint that deviates from the defaults:
//!
//! ```toml
//! format = "mocap-noise-profile"
//! format_version = 1
//! topology = "canonical55"       # a mocap-core topology id; names index into it
//! units = "metres"               # the only unit this version defines
//! source = "wflw+coco, live-s tier, 2026-12-01"   # free text provenance
//! samples = 120000               # optional: frames the statistics were measured over
//!
//! [defaults]
//! bias = [0.0, 0.0, 0.0]         # systematic offset, metres
//! jitter_std = 0.004             # zero-mean per-frame noise, metres
//! dropout_prob = 0.01            # chance the joint is missing in a frame
//! occlusion_prob = 0.002         # chance an occlusion *starts* in a frame
//! occlusion_mean_frames = 8.0    # mean occlusion run length
//!
//! [[joints]]
//! name = "hand_l"
//! jitter_std = 0.011             # fields omitted here fall back to [defaults]
//! dropout_prob = 0.06
//! ```
//!
//! Choices worth stating:
//! - **TOML, not CBOR**: the consumer is a different subsystem and possibly a different
//!   language; a profile is small, hand-inspectable and hand-editable (an experiment wants to
//!   double the jitter and re-run), and it belongs in version control next to a dataset recipe.
//!   The Take format stays binary because it is large and streamed; this is neither.
//! - **Named joints, not indices**: `topology` plus a name is checkable and survives a
//!   topology gaining joints, whereas a bare index silently means something else.
//! - **Defaults plus overrides**: a profile is readable, and a joint the measurement did not
//!   cover is explicitly the default rather than accidentally zero.
//! - **Forward compatibility**: a reader ignores fields it does not know, so a newer writer may
//!   add statistics (per-axis jitter, a temporal correlation, a confidence model) without
//!   breaking older readers. `format_version` is bumped only for a *breaking* change, and a
//!   reader refuses a version it does not know rather than silently misreading it.

use mocap_core::topology;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The `format` field every profile carries, so a stray TOML file is not mistaken for one.
pub const FORMAT: &str = "mocap-noise-profile";
/// The format version this crate writes and the newest it reads.
pub const FORMAT_VERSION: u32 = 1;
/// The only unit system version 1 defines.
pub const UNITS: &str = "metres";

#[derive(Debug, thiserror::Error)]
pub enum NoiseError {
    #[error("i/o on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("not valid TOML: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("could not serialise the profile: {0}")]
    Serialise(#[from] toml::ser::Error),
    #[error("not a noise profile: format is {0:?}, expected {FORMAT:?}")]
    NotAProfile(String),
    #[error(
        "noise profile format_version {0} is newer than this reader supports ({FORMAT_VERSION})"
    )]
    UnsupportedVersion(u32),
    #[error("unknown units {0:?}; version {FORMAT_VERSION} defines {UNITS:?}")]
    UnknownUnits(String),
    #[error("unknown topology {0:?}")]
    UnknownTopology(String),
    #[error("{joint:?} is not a joint of topology {topology:?}")]
    UnknownJoint { joint: String, topology: String },
    #[error("joint {0:?} appears more than once")]
    DuplicateJoint(String),
    #[error("{joint}.{field} = {value}: {reason}")]
    OutOfRange {
        joint: String,
        field: &'static str,
        value: String,
        reason: &'static str,
    },
}

/// The error statistics of one joint. Every field is optional in the file; an absent field
/// falls back to the profile's `[defaults]`, and an absent default is zero (no noise).
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct JointNoise {
    /// Systematic offset in metres, in the measurement frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias: Option<[f32; 3]>,
    /// Standard deviation of the zero-mean per-frame noise, metres.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jitter_std: Option<f32>,
    /// Probability the joint is missing in a given frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dropout_prob: Option<f32>,
    /// Probability an occlusion run *starts* in a given frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occlusion_prob: Option<f32>,
    /// Mean length of an occlusion run, frames.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occlusion_mean_frames: Option<f32>,
}

/// A fully resolved joint: defaults applied, every field present. This is what a consumer
/// samples from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedNoise {
    pub bias: [f32; 3],
    pub jitter_std: f32,
    pub dropout_prob: f32,
    pub occlusion_prob: f32,
    pub occlusion_mean_frames: f32,
}

impl ResolvedNoise {
    /// No noise at all.
    pub const IDENTITY: ResolvedNoise = ResolvedNoise {
        bias: [0.0; 3],
        jitter_std: 0.0,
        dropout_prob: 0.0,
        occlusion_prob: 0.0,
        occlusion_mean_frames: 0.0,
    };

    /// Whether this joint adds nothing (the identity / clean-input case).
    pub fn is_identity(&self) -> bool {
        *self == ResolvedNoise::IDENTITY
    }
}

/// One `[[joints]]` entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointEntry {
    pub name: String,
    #[serde(flatten)]
    pub noise: JointNoise,
}

/// A noise profile.
///
/// Deserialisation deliberately does **not** use `deny_unknown_fields`: an unknown field from a
/// newer writer is ignored, which is what makes the format forward compatible.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NoiseProfile {
    /// Always [`FORMAT`].
    pub format: String,
    pub format_version: u32,
    /// A `mocap-core` topology id; joint names index into it.
    pub topology: String,
    #[serde(default = "default_units")]
    pub units: String,
    /// Free-text provenance: datasets, model tier, date.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub source: String,
    /// Frames the statistics were measured over, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<u64>,
    #[serde(default)]
    pub defaults: JointNoise,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joints: Vec<JointEntry>,
}

fn default_units() -> String {
    UNITS.to_string()
}

impl NoiseProfile {
    /// A profile that adds no noise: the clean-input baseline, and what a consumer should get
    /// when domain randomisation is switched off.
    pub fn identity(topology_id: &str) -> Result<NoiseProfile, NoiseError> {
        let p = NoiseProfile {
            format: FORMAT.to_string(),
            format_version: FORMAT_VERSION,
            topology: topology_id.to_string(),
            units: default_units(),
            source: String::new(),
            samples: None,
            defaults: JointNoise::default(),
            joints: Vec::new(),
        };
        p.validate()?;
        Ok(p)
    }

    pub fn validate(&self) -> Result<(), NoiseError> {
        if self.format != FORMAT {
            return Err(NoiseError::NotAProfile(self.format.clone()));
        }
        if self.format_version == 0 || self.format_version > FORMAT_VERSION {
            return Err(NoiseError::UnsupportedVersion(self.format_version));
        }
        if self.units != UNITS {
            return Err(NoiseError::UnknownUnits(self.units.clone()));
        }
        let Some(t) = topology::topology(&self.topology) else {
            return Err(NoiseError::UnknownTopology(self.topology.clone()));
        };
        check_joint("defaults", &self.defaults)?;
        let mut seen = BTreeSet::new();
        for entry in &self.joints {
            if t.index_of(&entry.name).is_none() {
                return Err(NoiseError::UnknownJoint {
                    joint: entry.name.clone(),
                    topology: self.topology.clone(),
                });
            }
            if !seen.insert(entry.name.as_str()) {
                return Err(NoiseError::DuplicateJoint(entry.name.clone()));
            }
            check_joint(&entry.name, &entry.noise)?;
        }
        Ok(())
    }

    /// Parse and validate a profile.
    pub fn from_toml_str(text: &str) -> Result<NoiseProfile, NoiseError> {
        let p: NoiseProfile = toml::from_str(text)?;
        p.validate()?;
        Ok(p)
    }

    /// Serialise a validated profile.
    pub fn to_toml_string(&self) -> Result<String, NoiseError> {
        self.validate()?;
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn read(path: impl AsRef<Path>) -> Result<NoiseProfile, NoiseError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| NoiseError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        NoiseProfile::from_toml_str(&text)
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<(), NoiseError> {
        let path = path.as_ref();
        let text = self.to_toml_string()?;
        std::fs::write(path, text).map_err(|source| NoiseError::Io {
            path: path.to_path_buf(),
            source,
        })
    }

    /// The resolved statistics for one joint name: its entry, with `[defaults]` filling the
    /// gaps, and zero where neither says anything. Unknown names resolve to the defaults, so a
    /// consumer whose topology has grown still gets a usable answer.
    pub fn resolve(&self, joint: &str) -> ResolvedNoise {
        let entry = self
            .joints
            .iter()
            .find(|e| e.name == joint)
            .map(|e| &e.noise);
        let pick = |f: fn(&JointNoise) -> Option<f32>| {
            entry
                .and_then(f)
                .or_else(|| f(&self.defaults))
                .unwrap_or(0.0)
        };
        ResolvedNoise {
            bias: entry
                .and_then(|e| e.bias)
                .or(self.defaults.bias)
                .unwrap_or([0.0; 3]),
            jitter_std: pick(|n| n.jitter_std),
            dropout_prob: pick(|n| n.dropout_prob),
            occlusion_prob: pick(|n| n.occlusion_prob),
            occlusion_mean_frames: pick(|n| n.occlusion_mean_frames),
        }
    }

    /// Resolved statistics for every joint of the declared topology, in topology order.
    pub fn resolve_all(&self) -> Vec<ResolvedNoise> {
        topology::topology(&self.topology)
            .map(|t| t.names.iter().map(|n| self.resolve(n)).collect())
            .unwrap_or_default()
    }

    /// Whether the profile adds no noise anywhere.
    pub fn is_identity(&self) -> bool {
        self.resolve_all().iter().all(ResolvedNoise::is_identity)
    }
}

fn out_of_range<T>(
    joint: &str,
    field: &'static str,
    value: f32,
    reason: &'static str,
) -> Result<T, NoiseError> {
    Err(NoiseError::OutOfRange {
        joint: joint.to_string(),
        field,
        value: value.to_string(),
        reason,
    })
}

fn check_joint(joint: &str, n: &JointNoise) -> Result<(), NoiseError> {
    if let Some(bias) = n.bias {
        for (axis, v) in bias.iter().enumerate() {
            if !v.is_finite() {
                return out_of_range(
                    joint,
                    ["bias.x", "bias.y", "bias.z"][axis],
                    *v,
                    "a bias must be finite",
                );
            }
        }
    }
    for (field, v) in [
        ("jitter_std", n.jitter_std),
        ("occlusion_mean_frames", n.occlusion_mean_frames),
    ] {
        if let Some(v) = v
            && (!v.is_finite() || v < 0.0)
        {
            return out_of_range(joint, field, v, "must be finite and non-negative");
        }
    }
    for (field, v) in [
        ("dropout_prob", n.dropout_prob),
        ("occlusion_prob", n.occlusion_prob),
    ] {
        if let Some(v) = v
            && (!v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return out_of_range(joint, field, v, "a probability is a finite value in [0, 1]");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> NoiseProfile {
        NoiseProfile {
            format: FORMAT.to_string(),
            format_version: FORMAT_VERSION,
            topology: topology::CANONICAL_BODY.to_string(),
            units: UNITS.to_string(),
            source: "wflw+coco, live-s tier".to_string(),
            samples: Some(120_000),
            defaults: JointNoise {
                bias: Some([0.0, 0.001, 0.0]),
                jitter_std: Some(0.004),
                dropout_prob: Some(0.01),
                occlusion_prob: Some(0.002),
                occlusion_mean_frames: Some(8.0),
            },
            joints: vec![
                JointEntry {
                    name: "hand_l".to_string(),
                    noise: JointNoise {
                        jitter_std: Some(0.011),
                        dropout_prob: Some(0.06),
                        ..JointNoise::default()
                    },
                },
                JointEntry {
                    name: "toe_r".to_string(),
                    noise: JointNoise {
                        bias: Some([0.0, 0.0, -0.004]),
                        ..JointNoise::default()
                    },
                },
            ],
        }
    }

    #[test]
    fn a_profile_round_trips_through_toml() {
        let p = sample();
        let text = p.to_toml_string().expect("writes");
        assert_eq!(NoiseProfile::from_toml_str(&text).expect("reads"), p);
    }

    #[test]
    fn a_profile_round_trips_through_a_file() {
        let dir = std::env::temp_dir().join(format!("mocap-noise-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("profile.toml");
        let p = sample();
        p.write(&path).expect("writes");
        assert_eq!(NoiseProfile::read(&path).expect("reads"), p);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn missing_file_reports_the_path() {
        let e = NoiseProfile::read("/nonexistent/mocap/profile.toml").expect_err("no file");
        assert!(matches!(e, NoiseError::Io { .. }), "{e}");
        assert!(e.to_string().contains("profile.toml"), "{e}");
    }

    #[test]
    fn defaults_fill_the_gaps_in_a_joint_entry() {
        let p = sample();
        let hand = p.resolve("hand_l");
        assert_eq!(hand.jitter_std, 0.011, "the entry wins");
        assert_eq!(hand.bias, [0.0, 0.001, 0.0], "the default fills in");
        assert_eq!(hand.occlusion_mean_frames, 8.0);
        let pelvis = p.resolve("pelvis");
        assert_eq!(pelvis.jitter_std, 0.004, "no entry: the default applies");
        assert_eq!(p.resolve("toe_r").bias, [0.0, 0.0, -0.004]);
    }

    #[test]
    fn resolve_all_is_dense_in_topology_order() {
        let p = sample();
        let all = p.resolve_all();
        assert_eq!(all.len(), 55);
        let names = topology::canonical_body_names();
        let i = names.iter().position(|n| n == "hand_l").expect("present");
        assert_eq!(all[i], p.resolve("hand_l"));
    }

    #[test]
    fn the_identity_profile_adds_no_noise_and_round_trips() {
        let p = NoiseProfile::identity(topology::CANONICAL_BODY).expect("valid");
        assert!(p.is_identity());
        for r in p.resolve_all() {
            assert_eq!(r, ResolvedNoise::IDENTITY);
        }
        let text = p.to_toml_string().expect("writes");
        assert_eq!(NoiseProfile::from_toml_str(&text).expect("reads"), p);
        // A profile with explicit zeros is also the identity.
        let zeros = NoiseProfile {
            defaults: JointNoise {
                bias: Some([0.0; 3]),
                jitter_std: Some(0.0),
                dropout_prob: Some(0.0),
                occlusion_prob: Some(0.0),
                occlusion_mean_frames: Some(0.0),
            },
            ..p
        };
        assert!(zeros.is_identity());
        assert_eq!(zeros.validate().map_err(|e| e.to_string()), Ok(()));
    }

    #[test]
    fn a_file_without_the_format_marker_is_not_a_profile() {
        let e = NoiseProfile::from_toml_str(
            "format = \"something-else\"\nformat_version = 1\ntopology = \"canonical55\"\n",
        )
        .expect_err("wrong marker");
        assert!(matches!(e, NoiseError::NotAProfile(_)), "{e}");
    }

    #[test]
    fn a_newer_format_version_is_refused_rather_than_misread() {
        let text = format!(
            "format = \"{FORMAT}\"\nformat_version = {}\ntopology = \"canonical55\"\n",
            FORMAT_VERSION + 1
        );
        let e = NoiseProfile::from_toml_str(&text).expect_err("future version");
        assert!(matches!(e, NoiseError::UnsupportedVersion(2)), "{e}");
        // Version 0 is not a version.
        let text =
            format!("format = \"{FORMAT}\"\nformat_version = 0\ntopology = \"canonical55\"\n");
        assert!(matches!(
            NoiseProfile::from_toml_str(&text),
            Err(NoiseError::UnsupportedVersion(0))
        ));
    }

    #[test]
    fn an_unknown_field_from_a_newer_writer_is_ignored_not_fatal() {
        // Forward compatibility: additive fields do not bump format_version, so a reader of
        // this version must skip what it does not know -- at the top level, in [defaults] and
        // in a [[joints]] entry.
        let text = format!(
            "format = \"{FORMAT}\"\n\
             format_version = {FORMAT_VERSION}\n\
             topology = \"canonical55\"\n\
             measured_by = \"a newer exporter\"\n\
             [defaults]\n\
             jitter_std = 0.004\n\
             jitter_std_per_axis = [0.004, 0.005, 0.009]\n\
             [[joints]]\n\
             name = \"hand_l\"\n\
             dropout_prob = 0.06\n\
             temporal_correlation = 0.8\n"
        );
        let p = NoiseProfile::from_toml_str(&text).expect("unknown fields are skipped");
        assert_eq!(p.resolve("hand_l").dropout_prob, 0.06);
        assert_eq!(p.resolve("hand_l").jitter_std, 0.004);
        assert_eq!(p.resolve("pelvis").dropout_prob, 0.0);
    }

    #[test]
    fn an_unknown_topology_is_rejected() {
        let e = NoiseProfile::identity("not-a-topology").expect_err("unknown topology");
        assert!(matches!(e, NoiseError::UnknownTopology(_)), "{e}");
    }

    #[test]
    fn a_joint_outside_the_declared_topology_is_rejected() {
        let mut p = sample();
        p.joints[0].name = "left_elbow".to_string(); // a COCO name, not a canonical bone
        let e = p.validate().expect_err("not a canonical55 joint");
        assert!(
            matches!(&e, NoiseError::UnknownJoint { joint, .. } if joint == "left_elbow"),
            "{e}"
        );
    }

    #[test]
    fn a_duplicate_joint_entry_is_rejected() {
        let mut p = sample();
        p.joints[1].name = "hand_l".to_string();
        let e = p.validate().expect_err("duplicate");
        assert!(matches!(e, NoiseError::DuplicateJoint(_)), "{e}");
    }

    #[test]
    fn a_probability_outside_zero_to_one_is_rejected_naming_joint_and_field() {
        for (field, value) in [("dropout_prob", 1.0001f32), ("occlusion_prob", -0.001)] {
            let mut p = sample();
            match field {
                "dropout_prob" => p.joints[0].noise.dropout_prob = Some(value),
                _ => p.joints[0].noise.occlusion_prob = Some(value),
            }
            let e = p.validate().expect_err("out of range");
            match e {
                NoiseError::OutOfRange {
                    joint,
                    field: f,
                    ref value,
                    ..
                } => {
                    assert_eq!(joint, "hand_l");
                    assert_eq!(f, field);
                    assert!(!value.is_empty());
                }
                other => panic!("expected OutOfRange, got {other}"),
            }
        }
        // The boundaries are both accepted.
        let mut p = sample();
        p.joints[0].noise.dropout_prob = Some(0.0);
        p.joints[0].noise.occlusion_prob = Some(1.0);
        assert!(p.validate().is_ok());
    }

    #[test]
    fn a_negative_standard_deviation_is_rejected() {
        let mut p = sample();
        p.joints[0].noise.jitter_std = Some(-0.001);
        assert!(matches!(
            p.validate(),
            Err(NoiseError::OutOfRange {
                field: "jitter_std",
                ..
            })
        ));
        p.joints[0].noise.jitter_std = Some(0.0);
        assert!(p.validate().is_ok(), "zero jitter is legal");
    }

    #[test]
    fn a_negative_occlusion_length_is_rejected() {
        let mut p = sample();
        p.joints[0].noise.occlusion_mean_frames = Some(-1.0);
        assert!(matches!(
            p.validate(),
            Err(NoiseError::OutOfRange {
                field: "occlusion_mean_frames",
                ..
            })
        ));
    }

    #[test]
    fn non_finite_values_are_rejected_everywhere() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut p = sample();
            p.joints[0].noise.jitter_std = Some(bad);
            assert!(p.validate().is_err(), "jitter_std {bad}");

            let mut p = sample();
            p.joints[0].noise.dropout_prob = Some(bad);
            assert!(p.validate().is_err(), "dropout_prob {bad}");

            let mut p = sample();
            p.joints[0].noise.bias = Some([0.0, bad, 0.0]);
            let e = p.validate().expect_err("non-finite bias");
            assert!(
                matches!(
                    e,
                    NoiseError::OutOfRange {
                        field: "bias.y",
                        ..
                    }
                ),
                "{e}"
            );

            let mut p = sample();
            p.defaults.jitter_std = Some(bad);
            let e = p.validate().expect_err("non-finite default");
            assert!(
                matches!(&e, NoiseError::OutOfRange { joint, .. } if joint == "defaults"),
                "{e}"
            );
        }
    }

    #[test]
    fn units_are_declared_and_an_unknown_unit_is_rejected() {
        let mut p = sample();
        p.units = "pixels".to_string();
        assert!(matches!(p.validate(), Err(NoiseError::UnknownUnits(_))));
        // An older writer that omitted `units` is read as metres.
        let text = format!("format = \"{FORMAT}\"\nformat_version = 1\ntopology = \"hand21\"\n");
        assert_eq!(
            NoiseProfile::from_toml_str(&text).expect("reads").units,
            UNITS
        );
    }

    #[test]
    fn a_profile_is_independently_parseable_without_this_crate() {
        // The consumer (mocap-rl) cannot link against mocap-vision, so everything it needs must
        // be in the text: the format marker, the version, the topology and the statistics.
        let text = sample().to_toml_string().expect("writes");
        let raw: toml::Table = toml::from_str(&text).expect("plain TOML");
        assert_eq!(raw["format"].as_str(), Some(FORMAT));
        assert_eq!(raw["format_version"].as_integer(), Some(1));
        assert_eq!(raw["topology"].as_str(), Some("canonical55"));
        assert!(
            raw["defaults"]
                .as_table()
                .expect("table")
                .contains_key("jitter_std")
        );
        let joints = raw["joints"].as_array().expect("array of tables");
        assert_eq!(joints[0]["name"].as_str(), Some("hand_l"));
    }

    #[test]
    fn any_mocap_core_topology_can_carry_a_profile() {
        for id in topology::ids() {
            let p = NoiseProfile::identity(id).expect("valid");
            assert_eq!(p.resolve_all().len(), topology::topology(id).unwrap().len());
        }
    }
}
