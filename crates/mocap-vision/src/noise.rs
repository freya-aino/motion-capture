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
//! kind = "position"              # "position" (lengths) or "rotation" (angles)
//! units = "metres"               # the length unit a position profile is written in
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
//! # Kinds, and why there are two
//!
//! The extraction side measures *position* error, because that is what a keypoint has. The
//! consumer -- the RL policy's target corruption, `mocap-rl`'s own `noise` module -- perturbs a
//! Motion Intent, which is made of *rotations*. The layout of the two statistics is identical;
//! the unit is not, and a profile measured in metres is not meaningful to the policy. So the
//! kind is in the file, next to the unit it implies:
//!
//! | `kind` | `units` | `bias` | `jitter_std` |
//! | --- | --- | --- | --- |
//! | `"position"` | `"metres"` | a 3-vector translation, metres | a position standard deviation, metres |
//! | `"rotation"` | `"radians"` | a **rotation vector** (axis * angle), radians | an angular standard deviation, radians |
//!
//! A `kind`/`units` pair that disagrees is a validation error naming both fields and both
//! values ([`NoiseError::UnitMismatch`]); it is not silently coerced.
//!
//! A rotation profile looks the same, with two header fields changed:
//!
//! ```toml
//! kind = "rotation"
//! units = "radians"
//!
//! [defaults]
//! bias = [0.0, 0.004, 0.0]       # a rotation vector, radians
//! jitter_std = 0.012             # an angular standard deviation, radians
//! ```
//!
//! **The rotation parameterisation is a rotation vector in radians** -- the axis-times-angle
//! 3-vector of `mocap_core::math::Quat::{from_rotation_vector, to_rotation_vector}` -- so that
//! `bias` keeps the shape it has for a position profile and the same per-axis arithmetic (add,
//! scale, average) that the position case uses. It is the parameterisation the rest of the
//! workspace already perturbs in: the mapper's corruption composes
//! `Quat::from_rotation_vector(bias + jitter)` onto a joint rotation, and `mocap-rig`'s limits
//! are stated per axis. Euler angles would need an order declared and would not compose; a
//! quaternion would make `bias` four numbers and a unit-norm constraint for no gain at the
//! magnitudes a bias has.
//!
//! `kind` does **not** bump `format_version`, and the reason is that the pairing rule already
//! makes an old reader fail closed: a version-1 reader that predates `kind` ignores it (the
//! forward-compatibility rule) but still refuses `units = "radians"` as an unknown unit, so it
//! cannot misread a rotation profile as metres. In the other direction, **an absent `kind`
//! means `"position"`** -- which is what every file written before this existed is -- so a
//! reader never has to guess. The two rules together are why the addition is additive.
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
//!
//! What the format still does *not* carry is a measured number, for either kind: the statistics
//! need labelled corpora, which are pending. The kinds make the seam *checkable*; they do not
//! make it measured.

use mocap_core::topology;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The `format` field every profile carries, so a stray TOML file is not mistaken for one.
pub const FORMAT: &str = "mocap-noise-profile";
/// The format version this crate writes and the newest it reads.
pub const FORMAT_VERSION: u32 = 1;
/// The length unit a `kind = "position"` profile is written in.
pub const UNITS_METRES: &str = "metres";
/// The angular unit a `kind = "rotation"` profile is written in.
pub const UNITS_RADIANS: &str = "radians";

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
    #[error(
        "unknown units {0:?}; version {FORMAT_VERSION} defines {UNITS_METRES:?} for \
         kind = \"position\" and {UNITS_RADIANS:?} for kind = \"rotation\""
    )]
    UnknownUnits(String),
    #[error(
        "kind = {kind:?} and units = {units:?} disagree: a {kind} profile is measured in \
         {expected:?}"
    )]
    UnitMismatch {
        kind: &'static str,
        units: String,
        expected: &'static str,
    },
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

/// What the numbers in a profile measure: a position error or a rotation error.
///
/// The variant fixes the unit (`units` must agree) and the meaning of `bias` and `jitter_std`
/// -- see the module docs. `Position` is the default, because an absent `kind` is a file written
/// before the field existed and every such file is a position profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfileKind {
    /// Keypoint position error: `bias` is a translation in metres, `jitter_std` a position
    /// standard deviation in metres.
    #[default]
    Position,
    /// Joint rotation error: `bias` is a rotation vector (axis * angle) in radians,
    /// `jitter_std` an angular standard deviation in radians.
    Rotation,
}

impl ProfileKind {
    /// The `kind` value as it appears in the file.
    pub const fn as_str(self) -> &'static str {
        match self {
            ProfileKind::Position => "position",
            ProfileKind::Rotation => "rotation",
        }
    }

    /// The one unit a profile of this kind may declare.
    pub const fn units(self) -> &'static str {
        match self {
            ProfileKind::Position => UNITS_METRES,
            ProfileKind::Rotation => UNITS_RADIANS,
        }
    }
}

/// The error statistics of one joint. Every field is optional in the file; an absent field
/// falls back to the profile's `[defaults]`, and an absent default is zero (no noise).
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct JointNoise {
    /// Systematic offset in the measurement frame: a translation in metres for a
    /// [`ProfileKind::Position`] profile, a rotation vector in radians for a
    /// [`ProfileKind::Rotation`] one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bias: Option<[f32; 3]>,
    /// Standard deviation of the zero-mean per-frame noise, in the profile's unit (metres or
    /// radians).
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
    /// A translation in metres or a rotation vector in radians, by the profile's `kind`.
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
    /// What the numbers measure. Absent in the file means [`ProfileKind::Position`].
    #[serde(default)]
    pub kind: ProfileKind,
    /// The unit the numbers are in; it must be the one [`NoiseProfile::kind`] implies. Absent
    /// in the file means metres, so a rotation profile has to say `radians`.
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
    UNITS_METRES.to_string()
}

impl NoiseProfile {
    /// A position profile that adds no noise: the clean-input baseline, and what a consumer
    /// should get when domain randomisation is switched off.
    pub fn identity(topology_id: &str) -> Result<NoiseProfile, NoiseError> {
        NoiseProfile::identity_of_kind(ProfileKind::Position, topology_id)
    }

    /// The zero profile of a given kind. Zero is zero in both units, so this differs from
    /// [`NoiseProfile::identity`] only in the `kind` and `units` it declares.
    pub fn identity_of_kind(
        kind: ProfileKind,
        topology_id: &str,
    ) -> Result<NoiseProfile, NoiseError> {
        let p = NoiseProfile {
            format: FORMAT.to_string(),
            format_version: FORMAT_VERSION,
            topology: topology_id.to_string(),
            kind,
            units: kind.units().to_string(),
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
        if self.units != UNITS_METRES && self.units != UNITS_RADIANS {
            return Err(NoiseError::UnknownUnits(self.units.clone()));
        }
        // The layout is shared between the kinds, so the unit is the only thing that says what
        // the numbers mean. A pair that disagrees is refused rather than coerced either way.
        if self.units != self.kind.units() {
            return Err(NoiseError::UnitMismatch {
                kind: self.kind.as_str(),
                units: self.units.clone(),
                expected: self.kind.units(),
            });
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
            kind: ProfileKind::Position,
            units: UNITS_METRES.to_string(),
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

    /// The same statistics as [`sample`], read as rotations: the layout is identical and only
    /// the kind and the unit differ, which is the whole point of the two kinds.
    fn rotation_sample() -> NoiseProfile {
        NoiseProfile {
            kind: ProfileKind::Rotation,
            units: UNITS_RADIANS.to_string(),
            source: "procedural clips, oracle action".to_string(),
            defaults: JointNoise {
                bias: Some([0.0, 0.004, 0.0]),
                jitter_std: Some(0.012),
                ..sample().defaults
            },
            ..sample()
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
        for kind in [ProfileKind::Position, ProfileKind::Rotation] {
            let mut p = NoiseProfile::identity_of_kind(kind, topology::CANONICAL_BODY).unwrap();
            p.units = "pixels".to_string();
            let e = p.validate().expect_err("pixels is neither unit");
            assert!(matches!(e, NoiseError::UnknownUnits(_)), "{e}");
        }
        // An older writer that omitted `units` is read as metres.
        let text = format!("format = \"{FORMAT}\"\nformat_version = 1\ntopology = \"hand21\"\n");
        assert_eq!(
            NoiseProfile::from_toml_str(&text).expect("reads").units,
            UNITS_METRES
        );
    }

    #[test]
    fn each_kind_round_trips_with_the_unit_it_implies() {
        for p in [sample(), rotation_sample()] {
            let text = p.to_toml_string().expect("writes");
            assert!(
                text.contains(&format!("kind = \"{}\"", p.kind.as_str())),
                "the kind is in the text: {text}"
            );
            assert!(text.contains(&format!("units = \"{}\"", p.kind.units())));
            assert_eq!(NoiseProfile::from_toml_str(&text).expect("reads"), p);
        }
    }

    #[test]
    fn a_kind_and_unit_that_disagree_are_refused_naming_both() {
        for (kind, units, expected) in [
            (ProfileKind::Position, UNITS_RADIANS, UNITS_METRES),
            (ProfileKind::Rotation, UNITS_METRES, UNITS_RADIANS),
        ] {
            let p = NoiseProfile {
                kind,
                units: units.to_string(),
                ..sample()
            };
            let e = p.validate().expect_err("mismatched pair");
            assert!(
                matches!(
                    &e,
                    NoiseError::UnitMismatch { kind: k, units: u, expected: x }
                        if *k == kind.as_str() && u == units && *x == expected
                ),
                "{e}"
            );
            // The message names both fields and both values, because that is what tells a
            // reader which of the two is the mistake.
            let msg = e.to_string();
            for part in ["kind", kind.as_str(), "units", units] {
                assert!(msg.contains(part), "{msg} is missing {part:?}");
            }
        }
    }

    #[test]
    fn an_absent_kind_reads_as_position() {
        // Every file written before `kind` existed is a position profile, so the default is
        // that and not a guess. `kind` therefore does not bump format_version.
        let text = format!(
            "format = \"{FORMAT}\"\n\
             format_version = {FORMAT_VERSION}\n\
             topology = \"canonical55\"\n\
             units = \"metres\"\n"
        );
        let p = NoiseProfile::from_toml_str(&text).expect("reads");
        assert_eq!(p.kind, ProfileKind::Position);
        assert_eq!(p.units, UNITS_METRES);
        // With neither field, the same: position in metres.
        let text = format!(
            "format = \"{FORMAT}\"\nformat_version = {FORMAT_VERSION}\ntopology = \"canonical55\"\n"
        );
        let p = NoiseProfile::from_toml_str(&text).expect("reads");
        assert_eq!(p.kind, ProfileKind::Position);
        assert_eq!(p.units, UNITS_METRES);
        // A rotation profile that omits `units` is refused rather than read as metres: the
        // defaulted unit disagrees with the stated kind.
        let text = format!(
            "format = \"{FORMAT}\"\n\
             format_version = {FORMAT_VERSION}\n\
             topology = \"canonical55\"\n\
             kind = \"rotation\"\n"
        );
        assert!(matches!(
            NoiseProfile::from_toml_str(&text),
            Err(NoiseError::UnitMismatch { .. })
        ));
    }

    #[test]
    fn a_rotation_profiles_values_survive_a_round_trip() {
        let p = rotation_sample();
        let dir = std::env::temp_dir().join(format!("mocap-noise-rot-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let path = dir.join("rotation.toml");
        p.write(&path).expect("writes");
        let back = NoiseProfile::read(&path).expect("reads");
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(back, p);
        // The numbers themselves, not just the struct: radians per joint.
        let hand = back.resolve("hand_l");
        assert_eq!(hand.jitter_std, 0.011, "the entry wins, in radians");
        assert_eq!(hand.bias, [0.0, 0.004, 0.0], "the default rotation vector");
        assert_eq!(back.resolve("pelvis").jitter_std, 0.012);
        assert_eq!(back.resolve("toe_r").bias, [0.0, 0.0, -0.004]);
    }

    #[test]
    fn the_identity_is_the_zero_profile_of_either_kind() {
        for kind in [ProfileKind::Position, ProfileKind::Rotation] {
            let p = NoiseProfile::identity_of_kind(kind, topology::CANONICAL_BODY).expect("valid");
            assert_eq!(p.kind, kind);
            assert_eq!(p.units, kind.units());
            assert!(p.is_identity());
            for r in p.resolve_all() {
                assert_eq!(r, ResolvedNoise::IDENTITY);
            }
            let text = p.to_toml_string().expect("writes");
            assert_eq!(NoiseProfile::from_toml_str(&text).expect("reads"), p);
        }
        // `identity` is the position one, unchanged.
        assert_eq!(
            NoiseProfile::identity(topology::CANONICAL_BODY).expect("valid"),
            NoiseProfile::identity_of_kind(ProfileKind::Position, topology::CANONICAL_BODY)
                .expect("valid")
        );
    }

    #[test]
    fn an_unknown_kind_is_refused_rather_than_defaulted() {
        // An unknown *field* is ignored for forward compatibility; an unknown *value* of a
        // field the reader knows is not, or a typo would silently become a position profile.
        let text = format!(
            "format = \"{FORMAT}\"\n\
             format_version = {FORMAT_VERSION}\n\
             topology = \"canonical55\"\n\
             kind = \"rotations\"\n"
        );
        let e = NoiseProfile::from_toml_str(&text).expect_err("not a kind");
        assert!(matches!(e, NoiseError::Parse(_)), "{e}");
        assert!(e.to_string().contains("rotations"), "{e}");
    }

    #[test]
    fn every_validation_rule_holds_for_both_kinds() {
        // The kinds share the layout, so they share the rules; a rule that only fired for a
        // position profile would be a hole the moment a rotation profile carried numbers.
        for base in [sample(), rotation_sample()] {
            let kind = base.kind.as_str();

            let p = NoiseProfile {
                topology: "not-a-topology".to_string(),
                ..base.clone()
            };
            assert!(
                matches!(p.validate(), Err(NoiseError::UnknownTopology(_))),
                "{kind}: unknown topology"
            );

            let mut p = base.clone();
            p.joints[0].name = "left_elbow".to_string(); // a COCO name, not a canonical bone
            assert!(
                matches!(p.validate(), Err(NoiseError::UnknownJoint { .. })),
                "{kind}: unknown joint"
            );

            let mut p = base.clone();
            p.joints[1].name = p.joints[0].name.clone();
            assert!(
                matches!(p.validate(), Err(NoiseError::DuplicateJoint(_))),
                "{kind}: duplicate joint"
            );

            let mut p = base.clone();
            p.joints[0].noise.jitter_std = Some(-0.001);
            assert!(
                matches!(
                    p.validate(),
                    Err(NoiseError::OutOfRange {
                        field: "jitter_std",
                        ..
                    })
                ),
                "{kind}: negative std"
            );

            let mut p = base.clone();
            p.joints[0].noise.occlusion_mean_frames = Some(-1.0);
            assert!(
                matches!(
                    p.validate(),
                    Err(NoiseError::OutOfRange {
                        field: "occlusion_mean_frames",
                        ..
                    })
                ),
                "{kind}: negative occlusion length"
            );

            for value in [1.0001f32, -0.001] {
                let mut p = base.clone();
                p.joints[0].noise.dropout_prob = Some(value);
                assert!(p.validate().is_err(), "{kind}: dropout_prob {value}");
                let mut p = base.clone();
                p.joints[0].noise.occlusion_prob = Some(value);
                assert!(p.validate().is_err(), "{kind}: occlusion_prob {value}");
            }

            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut p = base.clone();
                p.joints[0].noise.jitter_std = Some(bad);
                assert!(p.validate().is_err(), "{kind}: jitter_std {bad}");
                let mut p = base.clone();
                p.joints[0].noise.bias = Some([0.0, bad, 0.0]);
                assert!(
                    matches!(
                        p.validate(),
                        Err(NoiseError::OutOfRange {
                            field: "bias.y",
                            ..
                        })
                    ),
                    "{kind}: bias {bad}"
                );
                let mut p = base.clone();
                p.defaults.jitter_std = Some(bad);
                assert!(p.validate().is_err(), "{kind}: defaults {bad}");
            }
        }
    }

    #[test]
    fn a_profile_is_independently_parseable_without_this_crate() {
        // The consumer (mocap-rl) cannot link against mocap-vision, so everything it needs must
        // be in the text: the format marker, the version, the topology, the kind and unit that
        // say what the numbers mean, and the statistics.
        let text = sample().to_toml_string().expect("writes");
        let raw: toml::Table = toml::from_str(&text).expect("plain TOML");
        assert_eq!(raw["format"].as_str(), Some(FORMAT));
        assert_eq!(raw["format_version"].as_integer(), Some(1));
        assert_eq!(raw["topology"].as_str(), Some("canonical55"));
        assert_eq!(raw["kind"].as_str(), Some("position"));
        assert_eq!(raw["units"].as_str(), Some(UNITS_METRES));
        let text = rotation_sample().to_toml_string().expect("writes");
        let raw: toml::Table = toml::from_str(&text).expect("plain TOML");
        assert_eq!(raw["kind"].as_str(), Some("rotation"));
        assert_eq!(raw["units"].as_str(), Some(UNITS_RADIANS));
        let text = sample().to_toml_string().expect("writes");
        let raw: toml::Table = toml::from_str(&text).expect("plain TOML");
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
            for kind in [ProfileKind::Position, ProfileKind::Rotation] {
                let p = NoiseProfile::identity_of_kind(kind, id).expect("valid");
                assert_eq!(p.resolve_all().len(), topology::topology(id).unwrap().len());
            }
        }
    }
}
