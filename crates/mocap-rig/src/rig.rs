//! The Canonical Rig as data: joints, rest transforms, limits, system bones and deformation
//! channels, loaded from the rig description (`data/canonical_rig.toml`) and the extracted rest
//! pose (`data/rest_pose.toml`).

use crate::limits::Limits;
use mocap_core::math::{EulerOrder, Quat, Rigid, Vec3, distance, sub};
use mocap_core::topology;
use serde::Deserialize;
use std::collections::BTreeMap;

/// Rig description schema version this crate reads.
pub const RIG_SCHEMA: u32 = 1;

const DEFAULT_DESC: &str = include_str!("../data/canonical_rig.toml");
const DEFAULT_REST: &str = include_str!("../data/rest_pose.toml");

#[derive(Debug, thiserror::Error)]
pub enum RigError {
    #[error("rig description: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("rig schema {got} is not supported (expected {RIG_SCHEMA})")]
    Schema { got: u32 },
    #[error("bone '{0}' has no rest transform")]
    MissingRest(String),
    #[error("unknown bone '{0}'")]
    UnknownBone(String),
    #[error("bones do not match the canonical topology: {0}")]
    Topology(String),
    #[error("invalid {what}: {why}")]
    Invalid { what: String, why: String },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Group {
    Torso,
    Head,
    Face,
    Arm,
    Hand,
    Finger,
    Leg,
    Foot,
}

#[derive(Debug, Deserialize)]
struct LimitsDesc {
    x: [f32; 2],
    z: [f32; 2],
    twist: [f32; 2],
}

#[derive(Debug, Deserialize)]
struct BoneDesc {
    name: String,
    baseline: Vec<String>,
    group: Group,
    optional: bool,
    rotation_order: EulerOrder,
    limits: LimitsDesc,
}

#[derive(Debug, Deserialize)]
struct SystemDesc {
    name: String,
    control: String,
    at: String,
    exported: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    /// Bone-axis scale `1 + value`, perpendicular `1 / sqrt(1 + value)` (volume preserving).
    Axial,
    /// Chain length factor `1 + value`, distributed over the chain's segments.
    Limb,
    /// Total bend (radians) distributed over the chain by rotations.
    SpineCurve,
    /// Morph-target weight on the character.
    Shape,
    /// One component of the world-space smear vector.
    Smear,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Channel {
    pub name: String,
    pub kind: ChannelKind,
    #[serde(default)]
    pub bones: Vec<String>,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Overlap {
    pub chain: Vec<String>,
    pub stiffness: f32,
    pub damping: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Baseline {
    pub blender: String,
    pub rig: String,
    pub fixture: String,
}

#[derive(Debug, Deserialize)]
struct RigDesc {
    schema: u32,
    name: String,
    face_set: String,
    soft_ratio: f32,
    pivots: Vec<String>,
    overlap: Vec<Overlap>,
    baseline: Baseline,
    bone: Vec<BoneDesc>,
    system: Vec<SystemDesc>,
    channel: Vec<Channel>,
}

#[derive(Debug, Deserialize)]
struct RestBone {
    name: String,
    head: Vec3,
    tail: Vec3,
    rotation: [f32; 4],
}

#[derive(Debug, Deserialize)]
struct RestMarker {
    name: String,
    parent: String,
    position: Vec3,
}

#[derive(Debug, Deserialize)]
struct RestDesc {
    blender: String,
    bone: Vec<RestBone>,
    marker: Vec<RestMarker>,
}

/// One deform bone.
#[derive(Clone, Debug)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    /// Bone frame in world at rest (local Y along the bone).
    pub rest_rotation: Quat,
    /// Head position in world at rest.
    pub rest_head: Vec3,
    pub length: f32,
    /// Rest rotation relative to the parent's rest frame.
    pub rest_local: Quat,
    /// Head offset from the parent's head, in the parent's rest frame (world for the root).
    pub rest_offset: Vec3,
    pub group: Group,
    pub optional: bool,
    pub rotation_order: EulerOrder,
    pub hard: Limits,
    pub soft: Limits,
    pub mirror: usize,
    /// Baseline (Rigify meta-rig) bones this bone maps to.
    pub baseline: Vec<String>,
}

/// Where a system bone sits, derived from the posed rig.
#[derive(Clone, Debug, PartialEq)]
pub enum Placement {
    GroundUnderPelvis,
    CentreOfMass,
    GazeTarget,
    Head(usize),
    Tail(usize),
    Marker(usize),
    /// Pole target in front of / behind the joint at the given bone's head.
    Pole(usize),
}

#[derive(Clone, Debug)]
pub struct SystemBone {
    pub name: String,
    /// Matching control of a Rigify-generated rig, if any.
    pub control: Option<String>,
    pub placement: Placement,
    /// Only `root` leaves the daemon.
    pub exported: bool,
}

/// A point rigidly attached to a bone (e.g. the heel pivot).
#[derive(Clone, Debug)]
pub struct Marker {
    pub name: String,
    pub joint: usize,
    /// Position in the joint's bone frame, relative to its head.
    pub local: Vec3,
}

/// Body proportions: a uniform scale plus per-group segment ratios (1 = the baseline).
#[derive(Clone, Debug, PartialEq)]
pub struct Proportions {
    pub scale: f32,
    pub groups: BTreeMap<Group, f32>,
}

impl Default for Proportions {
    fn default() -> Self {
        Proportions {
            scale: 1.0,
            groups: BTreeMap::new(),
        }
    }
}

impl Proportions {
    pub fn factor(&self, g: Group) -> f32 {
        self.scale * self.groups.get(&g).copied().unwrap_or(1.0)
    }
}

#[derive(Clone, Debug)]
pub struct Rig {
    pub name: String,
    pub face_set: String,
    pub joints: Vec<Joint>,
    pub system: Vec<SystemBone>,
    pub markers: Vec<Marker>,
    pub channels: Vec<Channel>,
    pub pivots: Vec<String>,
    pub overlap: Vec<Overlap>,
    pub baseline: Baseline,
    /// Blender version the rest pose was extracted from.
    pub rest_source: String,
    pub proportions: Proportions,
    by_name: BTreeMap<String, usize>,
}

fn deg(r: [f32; 2]) -> [f32; 2] {
    r.map(f32::to_radians)
}

fn mirror_name(name: &str) -> String {
    if let Some(b) = name.strip_suffix("_l") {
        format!("{b}_r")
    } else if let Some(b) = name.strip_suffix("_r") {
        format!("{b}_l")
    } else {
        name.to_string()
    }
}

impl Rig {
    /// The default Canonical Rig shipped with the crate.
    pub fn canonical() -> Rig {
        Rig::from_toml(DEFAULT_DESC, DEFAULT_REST).expect("bundled rig description is valid")
    }

    pub fn from_toml(desc: &str, rest: &str) -> Result<Rig, RigError> {
        let d: RigDesc = toml::from_str(desc)?;
        let r: RestDesc = toml::from_str(rest)?;
        if d.schema != RIG_SCHEMA {
            return Err(RigError::Schema { got: d.schema });
        }
        let names: Vec<_> = d.bone.iter().map(|b| b.name.clone()).collect();
        if names != topology::canonical_body_names() {
            return Err(RigError::Topology(
                "bone list must equal mocap_core::topology::canonical_body_names() in order".into(),
            ));
        }
        let by_name: BTreeMap<String, usize> = names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();
        let rest_of = |n: &str| {
            r.bone
                .iter()
                .find(|b| b.name == n)
                .ok_or_else(|| RigError::MissingRest(n.into()))
        };
        let parents = canonical_parents();
        let mut joints: Vec<Joint> = Vec::with_capacity(d.bone.len());
        for (i, b) in d.bone.iter().enumerate() {
            let rb = rest_of(&b.name)?;
            let parent = parents[i].as_deref().map(|p| by_name[p]);
            let rest_rotation = Quat(rb.rotation).normalized();
            let hard = Limits::new(deg(b.limits.x), deg(b.limits.z), deg(b.limits.twist));
            let mirror = by_name
                .get(&mirror_name(&b.name))
                .copied()
                .ok_or_else(|| RigError::UnknownBone(mirror_name(&b.name)))?;
            joints.push(Joint {
                name: b.name.clone(),
                parent,
                children: vec![],
                rest_rotation,
                rest_head: rb.head,
                length: distance(rb.head, rb.tail),
                rest_local: Quat::IDENTITY,
                rest_offset: [0.0; 3],
                group: b.group,
                optional: b.optional,
                rotation_order: b.rotation_order,
                soft: hard.scaled(d.soft_ratio),
                hard,
                mirror,
                baseline: b.baseline.clone(),
            });
        }
        for i in 0..joints.len() {
            if let Some(p) = joints[i].parent {
                joints[p].children.push(i);
            }
        }
        let mut system = Vec::new();
        for s in &d.system {
            let placement = parse_placement(&s.at, &by_name, &r.marker)?;
            system.push(SystemBone {
                name: s.name.clone(),
                control: (!s.control.is_empty()).then(|| s.control.clone()),
                placement,
                exported: s.exported,
            });
        }
        let mut rig = Rig {
            name: d.name,
            face_set: d.face_set,
            joints,
            system,
            markers: vec![],
            channels: d.channel,
            pivots: d.pivots,
            overlap: d.overlap,
            baseline: d.baseline,
            rest_source: r.blender,
            proportions: Proportions::default(),
            by_name,
        };
        for m in &r.marker {
            let joint = rig
                .index(&m.parent)
                .ok_or_else(|| RigError::UnknownBone(m.parent.clone()))?;
            let j = &rig.joints[joint];
            rig.markers.push(Marker {
                name: m.name.clone(),
                joint,
                local: j
                    .rest_rotation
                    .inverse()
                    .rotate(sub(m.position, j.rest_head)),
            });
        }
        for c in &rig.channels {
            for b in &c.bones {
                rig.index(b)
                    .ok_or_else(|| RigError::UnknownBone(b.clone()))?;
            }
            if c.min > 0.0 || c.max < 0.0 {
                return Err(RigError::Invalid {
                    what: format!("channel {}", c.name),
                    why: "range must contain 0 (the rest value)".into(),
                });
            }
        }
        for o in &rig.overlap {
            for b in &o.chain {
                rig.index(b)
                    .ok_or_else(|| RigError::UnknownBone(b.clone()))?;
            }
        }
        rig.derive_locals();
        Ok(rig)
    }

    fn derive_locals(&mut self) {
        for i in 0..self.joints.len() {
            let (rot, head) = (self.joints[i].rest_rotation, self.joints[i].rest_head);
            let (rest_local, rest_offset) = match self.joints[i].parent {
                Some(p) => {
                    let pr = self.joints[p].rest_rotation.inverse();
                    (pr * rot, pr.rotate(sub(head, self.joints[p].rest_head)))
                }
                None => (rot, head),
            };
            self.joints[i].rest_local = rest_local;
            self.joints[i].rest_offset = rest_offset;
        }
    }

    /// The same rig with different proportions (lengths and offsets scaled per group).
    pub fn with_proportions(&self, p: &Proportions) -> Rig {
        let mut rig = self.clone();
        let base = &self.proportions;
        for (i, j) in rig.joints.iter_mut().enumerate() {
            let own = p.factor(j.group) / base.factor(j.group);
            j.length = self.joints[i].length * own;
            let along = match j.parent {
                Some(par) => {
                    let g = self.joints[par].group;
                    p.factor(g) / base.factor(g)
                }
                None => p.scale / base.scale,
            };
            j.rest_offset = mocap_core::math::scale(self.joints[i].rest_offset, along);
        }
        for m in &mut rig.markers {
            let g = rig.joints[m.joint].group;
            m.local = mocap_core::math::scale(m.local, p.factor(g) / base.factor(g));
        }
        // Recompute world rest heads from the scaled offsets (rest rotations are unchanged).
        for i in 0..rig.joints.len() {
            let head = match rig.joints[i].parent {
                Some(par) => mocap_core::math::add(
                    rig.joints[par].rest_head,
                    rig.joints[par]
                        .rest_rotation
                        .rotate(rig.joints[i].rest_offset),
                ),
                None => rig.joints[i].rest_offset,
            };
            rig.joints[i].rest_head = head;
        }
        rig.proportions = p.clone();
        rig
    }

    pub fn len(&self) -> usize {
        self.joints.len()
    }

    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    pub fn index(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    /// Like [`Rig::index`], for names known to exist in the canonical rig.
    pub fn idx(&self, name: &str) -> usize {
        self.index(name)
            .unwrap_or_else(|| panic!("canonical rig has no bone '{name}'"))
    }

    pub fn joint(&self, name: &str) -> Option<&Joint> {
        self.index(name).map(|i| &self.joints[i])
    }

    pub fn system_bone(&self, name: &str) -> Option<&SystemBone> {
        self.system.iter().find(|s| s.name == name)
    }

    pub fn marker(&self, name: &str) -> Option<&Marker> {
        self.markers.iter().find(|m| m.name == name)
    }

    pub fn channel(&self, name: &str) -> Option<&Channel> {
        self.channels.iter().find(|c| c.name == name)
    }

    /// Bone world frame at rest, as a rigid transform at the head.
    pub fn rest_world(&self, i: usize) -> Rigid {
        Rigid::new(self.joints[i].rest_rotation, self.joints[i].rest_head)
    }

    /// Is `ancestor` on the path from `joint` to the root (inclusive of `joint`)?
    pub fn is_ancestor(&self, ancestor: usize, joint: usize) -> bool {
        let mut j = Some(joint);
        while let Some(k) = j {
            if k == ancestor {
                return true;
            }
            j = self.joints[k].parent;
        }
        false
    }

    /// Exported skeleton: the 55 deform bones plus `root`.
    pub fn exported_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self
            .system
            .iter()
            .filter(|s| s.exported)
            .map(|s| s.name.clone())
            .collect();
        v.extend(self.joints.iter().map(|j| j.name.clone()));
        v
    }
}

/// Parent of each canonical bone (by name), in canonical topology order.
fn canonical_parents() -> Vec<Option<String>> {
    topology::canonical_body_names()
        .iter()
        .map(|n| {
            let side = n.rsplit('_').next().unwrap_or("");
            let p = match n.as_str() {
                "pelvis" => return None,
                "spine" => "pelvis".to_string(),
                "chest" => "spine".to_string(),
                "upper_chest" => "chest".to_string(),
                "neck" => "upper_chest".to_string(),
                "head" => "neck".to_string(),
                "jaw" | "eye_l" | "eye_r" => "head".to_string(),
                _ if n.starts_with("clavicle_") => "upper_chest".to_string(),
                _ if n.starts_with("upper_arm_") => format!("clavicle_{side}"),
                _ if n.starts_with("forearm_") => format!("upper_arm_{side}"),
                _ if n.starts_with("hand_") => format!("forearm_{side}"),
                _ if n.starts_with("thigh_") => "pelvis".to_string(),
                _ if n.starts_with("shin_") => format!("thigh_{side}"),
                _ if n.starts_with("foot_") => format!("shin_{side}"),
                _ if n.starts_with("toe_") => format!("foot_{side}"),
                _ => {
                    // Digit phalanx `<digit>_<i>_<side>`.
                    let mut parts = n.split('_');
                    let digit = parts.next().unwrap_or("");
                    let i: u32 = parts.next().and_then(|p| p.parse().ok()).unwrap_or(1);
                    if i == 1 {
                        format!("hand_{side}")
                    } else {
                        format!("{digit}_{}_{side}", i - 1)
                    }
                }
            };
            Some(p)
        })
        .collect()
}

fn parse_placement(
    at: &str,
    by_name: &BTreeMap<String, usize>,
    markers: &[RestMarker],
) -> Result<Placement, RigError> {
    let bone = |n: &str| {
        by_name
            .get(n)
            .copied()
            .ok_or_else(|| RigError::UnknownBone(n.into()))
    };
    Ok(match at.split_once(':') {
        None => match at {
            "ground_under_pelvis" => Placement::GroundUnderPelvis,
            "centre_of_mass" => Placement::CentreOfMass,
            "gaze_target" => Placement::GazeTarget,
            _ => {
                return Err(RigError::Invalid {
                    what: "placement".into(),
                    why: at.into(),
                });
            }
        },
        Some(("head", b)) => Placement::Head(bone(b)?),
        Some(("tail", b)) => Placement::Tail(bone(b)?),
        Some(("pole", b)) => Placement::Pole(bone(b)?),
        Some(("marker", m)) => Placement::Marker(
            markers
                .iter()
                .position(|x| x.name == m)
                .ok_or_else(|| RigError::UnknownBone(m.into()))?,
        ),
        Some(_) => {
            return Err(RigError::Invalid {
                what: "placement".into(),
                why: at.into(),
            });
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn counts_match_the_spec() {
        let rig = Rig::canonical();
        assert_eq!(rig.len(), 55);
        assert_eq!(rig.system.len(), 27);
        assert_eq!(rig.exported_names().len(), 56);
        assert_eq!(rig.exported_names()[0], "root");
    }

    #[test]
    fn names_are_unique_across_both_sets() {
        let rig = Rig::canonical();
        let mut seen = HashSet::new();
        for n in rig
            .joints
            .iter()
            .map(|j| &j.name)
            .chain(rig.system.iter().map(|s| &s.name))
        {
            assert!(seen.insert(n.clone()), "duplicate {n}");
        }
    }

    #[test]
    fn parents_precede_children() {
        let rig = Rig::canonical();
        for (i, j) in rig.joints.iter().enumerate() {
            match j.parent {
                Some(p) => assert!(p < i, "{} before its parent", j.name),
                None => assert_eq!(j.name, "pelvis"),
            }
        }
    }

    #[test]
    fn optional_bones_are_the_documented_six() {
        let rig = Rig::canonical();
        let opt: HashSet<_> = rig
            .joints
            .iter()
            .filter(|b| b.optional)
            .map(|b| b.name.as_str())
            .collect();
        let want: HashSet<_> = ["upper_chest", "jaw", "eye_l", "eye_r", "toe_l", "toe_r"].into();
        assert_eq!(opt, want);
    }

    #[test]
    fn only_root_is_exported() {
        let rig = Rig::canonical();
        let exported: Vec<_> = rig
            .system
            .iter()
            .filter(|b| b.exported)
            .map(|b| &b.name)
            .collect();
        assert_eq!(exported, ["root"]);
    }

    #[test]
    fn mirror_partners_are_involutions_and_swap_sides() {
        let rig = Rig::canonical();
        for (i, j) in rig.joints.iter().enumerate() {
            assert_eq!(rig.joints[j.mirror].mirror, i);
            if j.name.ends_with("_l") {
                assert!(rig.joints[j.mirror].name.ends_with("_r"));
            }
        }
    }

    #[test]
    fn rest_pose_is_left_right_symmetric() {
        let rig = Rig::canonical();
        for j in &rig.joints {
            let m = &rig.joints[j.mirror];
            let mirrored = [-m.rest_head[0], m.rest_head[1], m.rest_head[2]];
            assert!(distance(j.rest_head, mirrored) < 1e-3, "{}", j.name);
            assert!((j.length - m.length).abs() < 1e-3, "{}", j.name);
        }
    }

    #[test]
    fn rest_is_a_standing_y_up_figure_facing_z() {
        let rig = Rig::canonical();
        let head = rig.joint("head").unwrap().rest_head;
        let foot = rig.joint("foot_l").unwrap().rest_head;
        let toe = rig.joint("toe_l").unwrap().rest_head;
        assert!(head[1] > 1.5 && foot[1] < 0.2);
        // Toes are in front of the ankle (+Z), and the left side is +X.
        assert!(toe[2] > foot[2]);
        assert!(rig.joint("hand_l").unwrap().rest_head[0] > 0.3);
    }

    #[test]
    fn limits_contain_rest_and_soft_inside_hard() {
        let rig = Rig::canonical();
        for j in &rig.joints {
            assert!(j.hard.contains(Quat::IDENTITY), "{}", j.name);
            assert!(j.soft.x[0] >= j.hard.x[0] && j.soft.x[1] <= j.hard.x[1]);
        }
    }

    #[test]
    fn proportions_scale_lengths_and_heights() {
        let rig = Rig::canonical();
        let mut p = Proportions {
            scale: 0.9,
            ..Default::default()
        };
        p.groups.insert(Group::Arm, 1.1);
        let small = rig.with_proportions(&p);
        let ua = rig.idx("upper_arm_l");
        assert!((small.joints[ua].length - rig.joints[ua].length * 0.99).abs() < 1e-5);
        let h = rig.idx("head");
        assert!((small.joints[h].rest_head[1] - rig.joints[h].rest_head[1] * 0.9).abs() < 1e-3);
        // Back to the baseline restores the rig.
        let back = small.with_proportions(&Proportions::default());
        assert!(distance(back.joints[h].rest_head, rig.joints[h].rest_head) < 1e-5);
    }

    #[test]
    fn rejects_wrong_schema() {
        let bad = DEFAULT_DESC.replace("schema = 1", "schema = 9");
        assert!(matches!(
            Rig::from_toml(&bad, DEFAULT_REST),
            Err(RigError::Schema { got: 9 })
        ));
    }
}
