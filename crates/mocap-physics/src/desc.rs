//! The body description as data: a de Leva segment table plus the PD actuators, read from
//! TOML (`data/body.toml`) so alternate bodies can be loaded without recompiling.
//!
//! The description is rig-independent on purpose: it names bones, and [`crate::body::Body`]
//! resolves them against a concrete [`mocap_rig::Rig`]. Only the shipped table is de Leva;
//! the schema itself says nothing about where the numbers come from.

use crate::{BODY_SCHEMA, Fnv, PhysicsError};
use mocap_rig::Group;
use serde::Deserialize;

const DEFAULT_BODY: &str = include_str!("../data/body.toml");

/// The whole body: its simulated links and their actuators.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyDesc {
    pub segments: Vec<SegmentDesc>,
    pub actuators: Vec<ActuatorDesc>,
}

/// One simulated link.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SegmentDesc {
    /// Canonical Rig bones welded into this link; the first is the link's own joint.
    pub bones: Vec<String>,
    pub group: Group,
    /// Fraction of the subject's total mass.
    pub mass_fraction: f32,
    /// Centre of mass along the bone axis (local +Y), as a fraction of bone length.
    pub com_ratio: f32,
    /// Radii of gyration about the centre of mass in the bone frame `[x, y along the bone, z]`,
    /// as a fraction of bone length.
    pub gyration: [f32; 3],
    pub shape: ShapeDesc,
    /// Contact pads: extra contact spheres on this link, each placed so that its lowest point at
    /// rest is a named rig marker. The position is therefore the rig's; only the radius is this
    /// description's. Empty for every segment but the feet, which carry a heel (`PHY-11`).
    #[serde(default)]
    pub pads: Vec<PadDesc>,
}

/// A contact sphere whose lowest point at rest is a rig marker.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct PadDesc {
    /// Name of the rig marker the pad rests on. It must sit on one of the segment's bones.
    pub marker: String,
    /// Radius as a fraction of subject height.
    pub radius: f32,
}

/// Collision shape in subject-relative units.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ShapeDesc {
    /// Spans the bone from head to tail; the radius is a fraction of bone length.
    Capsule { radius_ratio: f32 },
    /// Half extents in the bone frame, as fractions of subject height.
    Box { half: [f32; 3] },
    /// Radius as a fraction of subject height.
    Sphere { radius: f32 },
}

/// Who the body is built for. Mass fractions scale by `mass_kg`, height-relative shape
/// dimensions and the rig's bone lengths by `height_m`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subject {
    pub height_m: f32,
    pub mass_kg: f32,
}

impl Default for Subject {
    /// The de Leva reference adult the shipped table is written for.
    fn default() -> Subject {
        Subject {
            height_m: 1.741,
            mass_kg: 73.0,
        }
    }
}

/// PD actuator for every simulated joint of a rig group. Absolute units: `kp` in N m / rad,
/// `kd` in N m s / rad, `torque_limit` in N m. Not scaled by the subject.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActuatorDesc {
    pub group: Group,
    pub kp: f32,
    pub kd: f32,
    pub torque_limit: f32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyFile {
    schema: u32,
    #[serde(default)]
    segment: Vec<SegmentDesc>,
    #[serde(default)]
    actuator: Vec<ActuatorDesc>,
}

impl BodyDesc {
    /// The default Physical Body shipped with the crate.
    pub fn canonical() -> BodyDesc {
        BodyDesc::from_toml(DEFAULT_BODY).expect("bundled body description is valid")
    }

    pub fn from_toml(s: &str) -> Result<BodyDesc, PhysicsError> {
        let f: BodyFile = toml::from_str(s)?;
        if f.schema != BODY_SCHEMA {
            return Err(PhysicsError::Schema { got: f.schema });
        }
        let desc = BodyDesc {
            segments: f.segment,
            actuators: f.actuator,
        };
        desc.validate()?;
        Ok(desc)
    }

    /// Checks the description against itself: no empty or duplicated segments, finite and
    /// non-negative properties, one actuator per group used. Consistency with a rig is
    /// [`crate::body::Body::build`]'s job.
    fn validate(&self) -> Result<(), PhysicsError> {
        let mut seen: Vec<&str> = Vec::new();
        for (index, s) in self.segments.iter().enumerate() {
            let bad = |why: &str| PhysicsError::Segment {
                index,
                bones: s.bones.clone(),
                why: why.into(),
            };
            if s.bones.is_empty() {
                return Err(bad("no bones"));
            }
            if !(s.mass_fraction.is_finite() && s.mass_fraction >= 0.0) {
                return Err(bad("mass_fraction must be finite and not negative"));
            }
            if !(s.com_ratio.is_finite() && (-1.0..=2.0).contains(&s.com_ratio)) {
                return Err(bad("com_ratio must be finite and within [-1, 2]"));
            }
            if s.gyration.iter().any(|g| !g.is_finite() || *g < 0.0) {
                return Err(bad("gyration must be finite and not negative"));
            }
            if !s.shape.is_valid() {
                return Err(bad("shape dimensions must be finite and positive"));
            }
            for b in &s.bones {
                if seen.contains(&b.as_str()) {
                    return Err(PhysicsError::DuplicateBone(b.clone()));
                }
                seen.push(b);
            }
        }
        for a in &self.actuators {
            if self.actuators.iter().filter(|o| o.group == a.group).count() > 1 {
                return Err(PhysicsError::Invalid {
                    what: format!("actuator for {:?}", a.group),
                    why: "declared more than once".into(),
                });
            }
            if !(a.kp.is_finite() && a.kp >= 0.0)
                || !(a.kd.is_finite() && a.kd >= 0.0)
                || !(a.torque_limit.is_finite() && a.torque_limit > 0.0)
            {
                return Err(PhysicsError::Invalid {
                    what: format!("actuator for {:?}", a.group),
                    why: "kp and kd must be finite and not negative, torque_limit positive".into(),
                });
            }
        }
        for s in &self.segments {
            if self.actuator(s.group).is_none() {
                return Err(PhysicsError::MissingActuator(s.group));
            }
        }
        Ok(())
    }

    pub fn actuator(&self, group: Group) -> Option<&ActuatorDesc> {
        self.actuators.iter().find(|a| a.group == group)
    }

    /// The segment covering `bone`, if any.
    pub fn segment_of(&self, bone: &str) -> Option<&SegmentDesc> {
        self.segments
            .iter()
            .find(|s| s.bones.iter().any(|b| b == bone))
    }

    pub fn total_mass_fraction(&self) -> f32 {
        self.segments.iter().map(|s| s.mass_fraction).sum()
    }

    /// Stable hash of the description, independent of formatting and comments. RL checkpoints
    /// record it so a policy is never replayed on a body it was not trained on.
    pub fn hash_with(&self, subject: &Subject) -> u64 {
        let mut h = Fnv::new();
        h.str("mocap-physics body");
        h.bytes(&BODY_SCHEMA.to_le_bytes());
        h.f32(subject.height_m);
        h.f32(subject.mass_kg);
        for s in &self.segments {
            for b in &s.bones {
                h.str(b);
            }
            h.str(&format!("{:?}", s.group));
            h.f32(s.mass_fraction);
            h.f32(s.com_ratio);
            for g in s.gyration {
                h.f32(g);
            }
            match s.shape {
                ShapeDesc::Capsule { radius_ratio } => {
                    h.str("capsule");
                    h.f32(radius_ratio);
                }
                ShapeDesc::Box { half } => {
                    h.str("box");
                    for v in half {
                        h.f32(v);
                    }
                }
                ShapeDesc::Sphere { radius } => {
                    h.str("sphere");
                    h.f32(radius);
                }
            }
            for pad in &s.pads {
                h.str("pad");
                h.str(&pad.marker);
                h.f32(pad.radius);
            }
        }
        for a in &self.actuators {
            h.str(&format!("{:?}", a.group));
            h.f32(a.kp);
            h.f32(a.kd);
            h.f32(a.torque_limit);
        }
        h.finish()
    }
}

impl ShapeDesc {
    fn is_valid(&self) -> bool {
        match self {
            ShapeDesc::Capsule { radius_ratio } => radius_ratio.is_finite() && *radius_ratio > 0.0,
            ShapeDesc::Box { half } => half.iter().all(|h| h.is_finite() && *h > 0.0),
            ShapeDesc::Sphere { radius } => radius.is_finite() && *radius > 0.0,
        }
    }
}

/// Is this bone simulated at all? The face is kinematic (SPEC.md) and so is never a link.
pub fn is_simulated(group: Group) -> bool {
    group != Group::Face
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_rig::Rig;

    #[test]
    fn shipped_description_parses() {
        let d = BodyDesc::canonical();
        assert!(!d.segments.is_empty());
        assert_eq!(d.actuators.len(), 7);
    }

    #[test]
    fn mass_fractions_sum_to_one() {
        let d = BodyDesc::canonical();
        assert!(
            (d.total_mass_fraction() - 1.0).abs() < 1e-3,
            "{}",
            d.total_mass_fraction()
        );
    }

    #[test]
    fn every_simulated_joint_is_covered_by_exactly_one_segment() {
        let rig = Rig::canonical();
        let d = BodyDesc::canonical();
        for j in &rig.joints {
            if !is_simulated(j.group) || j.optional {
                continue;
            }
            let n = d
                .segments
                .iter()
                .filter(|s| s.bones.contains(&j.name))
                .count();
            assert_eq!(n, 1, "{}", j.name);
        }
    }

    #[test]
    fn no_segment_covers_a_face_bone() {
        let rig = Rig::canonical();
        let d = BodyDesc::canonical();
        for j in rig.joints.iter().filter(|j| j.group == Group::Face) {
            assert!(d.segment_of(&j.name).is_none(), "{}", j.name);
        }
    }

    #[test]
    fn every_segment_names_bones_of_the_canonical_rig() {
        let rig = Rig::canonical();
        for s in &BodyDesc::canonical().segments {
            for b in &s.bones {
                assert!(rig.index(b).is_some(), "{b}");
            }
        }
    }

    #[test]
    fn segment_group_matches_the_rig_group_of_its_first_bone() {
        let rig = Rig::canonical();
        for s in &BodyDesc::canonical().segments {
            let j = rig.joint(&s.bones[0]).expect("bone exists");
            assert_eq!(s.group, j.group, "{}", j.name);
        }
    }

    #[test]
    fn a_duplicated_bone_is_rejected() {
        let src = "schema = 2\n\
             [[segment]]\nbones = [\"pelvis\"]\ngroup = \"torso\"\nmass_fraction = 0.5\n\
             com_ratio = 0.5\ngyration = [0.3, 0.3, 0.3]\nshape = { kind = \"sphere\", radius = 0.1 }\n\
             [[segment]]\nbones = [\"pelvis\"]\ngroup = \"torso\"\nmass_fraction = 0.5\n\
             com_ratio = 0.5\ngyration = [0.3, 0.3, 0.3]\nshape = { kind = \"sphere\", radius = 0.1 }\n\
             [[actuator]]\ngroup = \"torso\"\nkp = 1.0\nkd = 0.1\ntorque_limit = 1.0\n";
        assert!(matches!(
            BodyDesc::from_toml(src),
            Err(PhysicsError::DuplicateBone(b)) if b == "pelvis"
        ));
    }

    #[test]
    fn a_segment_without_an_actuator_is_rejected() {
        let src = "schema = 2\n\
             [[segment]]\nbones = [\"pelvis\"]\ngroup = \"torso\"\nmass_fraction = 1.0\n\
             com_ratio = 0.5\ngyration = [0.3, 0.3, 0.3]\nshape = { kind = \"sphere\", radius = 0.1 }\n";
        assert!(matches!(
            BodyDesc::from_toml(src),
            Err(PhysicsError::MissingActuator(Group::Torso))
        ));
    }

    #[test]
    fn a_future_schema_is_rejected() {
        assert!(matches!(
            BodyDesc::from_toml("schema = 99\nsegment = []\nactuator = []\n"),
            Err(PhysicsError::Schema { got: 99 })
        ));
    }

    #[test]
    fn the_hash_follows_the_description_and_the_subject() {
        let d = BodyDesc::canonical();
        let s = Subject::default();
        assert_eq!(d.hash_with(&s), BodyDesc::canonical().hash_with(&s));
        let heavier = Subject {
            mass_kg: s.mass_kg + 1.0,
            ..s
        };
        assert_ne!(d.hash_with(&s), d.hash_with(&heavier));
        let mut other = d.clone();
        other.segments[0].mass_fraction += 1e-4;
        assert_ne!(d.hash_with(&s), other.hash_with(&s));
    }

    /// `PHY-11`: the shipped feet carry one heel pad each and nothing else carries any, and a
    /// pad is part of what a checkpoint records -- the hash moves with its marker and its radius,
    /// so a policy trained on the heel-less body (schema 1) is refused rather than loaded onto
    /// a body with different contacts.
    #[test]
    fn the_heel_pads_parse_and_are_hashed() {
        let d = BodyDesc::canonical();
        let s = Subject::default();
        let padded: Vec<(&str, &str, f32)> = d
            .segments
            .iter()
            .flat_map(|seg| {
                seg.pads
                    .iter()
                    .map(move |p| (seg.bones[0].as_str(), p.marker.as_str(), p.radius))
            })
            .collect();
        assert_eq!(
            padded,
            [("foot_l", "heel_l", 0.0115), ("foot_r", "heel_r", 0.0115)]
        );
        let mut no_heel = d.clone();
        no_heel.segments.iter_mut().for_each(|seg| seg.pads.clear());
        assert_ne!(d.hash_with(&s), no_heel.hash_with(&s));
        let mut fatter = d.clone();
        let foot = fatter
            .segments
            .iter_mut()
            .find(|seg| !seg.pads.is_empty())
            .unwrap();
        foot.pads[0].radius += 1e-3;
        assert_ne!(d.hash_with(&s), fatter.hash_with(&s));
        let mut elsewhere = d.clone();
        let foot = elsewhere
            .segments
            .iter_mut()
            .find(|seg| !seg.pads.is_empty())
            .unwrap();
        foot.pads[0].marker = "heel_r".into();
        assert_ne!(d.hash_with(&s), elsewhere.hash_with(&s));
    }
}
