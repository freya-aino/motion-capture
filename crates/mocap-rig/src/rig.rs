//! The Canonical Rig as data: joints, rest transforms, limits, system bones and deformation
//! channels, loaded from the rig description (`data/canonical_rig.toml`) and the extracted rest
//! pose (`data/rest_pose.toml`).

use crate::limits::Limits;
use mocap_core::math::{EulerOrder, Quat, Rigid, Vec3, add, distance, sub};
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

impl Group {
    /// Every bone group, in declaration order. The rig description must give each one a
    /// deformation range, so "the group has no entry" is never a reason not to check a channel.
    pub const ALL: [Group; 8] = [
        Group::Torso,
        Group::Head,
        Group::Face,
        Group::Arm,
        Group::Hand,
        Group::Finger,
        Group::Leg,
        Group::Foot,
    ];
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

/// What the deformation layer may ask of one bone group (SPEC.md, "Deformation layer").
///
/// Both ranges are offsets from rest, so `0` is "no deformation" and must be inside them: an
/// axial range of `[-0.3, 0.4]` is a bone scaled between 0.7 and 1.4 along its own axis, a limb
/// range of `[0.0, 0.3]` a chain stretched up to 30 % past its rest length and never compressed.
/// A closed `[0.0, 0.0]` range means the group does not deform at all.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct StretchRange {
    /// Axial (per-bone) scale channel range, as the scale factor minus one.
    pub axial: [f32; 2],
    /// Chain-length (limb) channel range, as the length factor minus one.
    pub limb: [f32; 2],
}

impl StretchRange {
    /// The range for `kind`, or `None` for a channel kind that is not a stretch.
    pub fn for_kind(&self, kind: ChannelKind) -> Option<[f32; 2]> {
        match kind {
            ChannelKind::Axial => Some(self.axial),
            ChannelKind::Limb => Some(self.limb),
            _ => None,
        }
    }
}

/// The deformation layer's declared limits: per-group stretch ranges and the shape-name list.
///
/// This is what a consumer reads instead of a constant of its own; nothing in the workspace has
/// ever had a character behind it (SPEC.md, "Deformation layer").
#[derive(Clone, Debug)]
pub struct Deformation {
    /// One entry per [`Group::ALL`]; [`Deformation::stretch`] reads it.
    stretch: BTreeMap<Group, StretchRange>,
    /// The deformation shape names, in rig-file order: the morph targets a character carries
    /// beyond the face set. Equal to the names of the `shape` channels.
    pub shapes: Vec<String>,
}

impl Deformation {
    pub fn stretch(&self, group: Group) -> StretchRange {
        self.stretch
            .get(&group)
            .copied()
            .expect("every group has a stretch range")
    }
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
struct GroupStretch {
    group: Group,
    #[serde(flatten)]
    range: StretchRange,
}

#[derive(Debug, Deserialize)]
struct DeformDesc {
    shapes: Vec<String>,
    group: Vec<GroupStretch>,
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
    deformation: DeformDesc,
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

/// Which of the canonical bone set a rig carries (SPEC.md, "Rig profiles").
///
/// A profile is not a second rig: it is the canonical rig with some of its *optional* bones
/// absent, so every rest transform, limit and channel range is still the canonical one. The
/// optional-bone rule applies — an absent bone's rotation folds into its parent — and so does
/// its point-level consequence: a system bone placed on an absent bone is re-placed at the
/// nearest present ancestor's **tail**, which is where the absent chain began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// All 55 deform bones.
    #[default]
    Canonical,
    /// No `toe_l`/`toe_r`: engine characters whose foot ends at the ball.
    Toeless,
}

impl Profile {
    /// The optional bones this profile does not carry, in canonical order.
    pub fn absent(self) -> &'static [&'static str] {
        match self {
            Profile::Canonical => &[],
            Profile::Toeless => &["toe_l", "toe_r"],
        }
    }
}

/// One bone of an armature imported from outside this crate ([`Rig::from_armature`]).
///
/// The structure and the rest pose only: this is what a glTF skin or a BVH hierarchy actually
/// carries. Limits, rotation order, bone group and optionality are not in any armature file, so
/// they come from `like` instead of being invented here.
#[derive(Clone, Debug, PartialEq)]
pub struct ArmatureBone {
    pub name: String,
    /// Parent bone, which must come **before** this one. `None` for the single root.
    pub parent: Option<usize>,
    /// Head position in world at rest, in this project's conventions (Y-up, metres).
    pub rest_head: Vec3,
    /// Bone frame in world at rest, local Y along the bone — the same convention
    /// [`Joint::rest_rotation`] carries, so an importer states the frame rather than a
    /// direction and this type never has to guess a roll.
    pub rest_rotation: Quat,
    /// Rest length, head to tail. Must be positive: a zero-length bone has no direction, and
    /// every length in the retarget's proportion measurements would then be a lie.
    pub length: f32,
    /// The canonical bone whose **per-bone parameters** this bone takes — group, joint limits,
    /// rotation order and optionality — or `None` to inherit them from the nearest templated
    /// ancestor (a helper or twist bone, which nothing drives).
    ///
    /// A *hint from the importer*, not an identity claim and not a mapping: the mapping is
    /// `mocap_retarget::automap`'s and the verdict on it is the conformance report's. It is
    /// here because an armature file carries no limits at all, and a target whose limits are
    /// either wide open or closed shut is one the cleanup stage cannot clamp meaningfully.
    pub like: Option<String>,
}

/// An armature imported from outside this crate: the input of [`Rig::from_armature`].
#[derive(Clone, Debug, PartialEq)]
pub struct Armature {
    /// The character's name, which becomes [`Rig::name`] and the skeleton id of its poses.
    pub name: String,
    /// Where the rest pose came from, for [`Rig::rest_source`] — a file name and format, not a
    /// Blender version: an imported rest pose is the character's, not the baseline's.
    pub source: String,
    /// Root first, every parent before its children.
    pub bones: Vec<ArmatureBone>,
}

#[derive(Clone, Debug)]
pub struct Rig {
    pub name: String,
    pub face_set: String,
    pub joints: Vec<Joint>,
    pub system: Vec<SystemBone>,
    pub markers: Vec<Marker>,
    pub channels: Vec<Channel>,
    /// The deformation layer's limits: per-group stretch ranges and the shape names.
    pub deformation: Deformation,
    pub pivots: Vec<String>,
    pub overlap: Vec<Overlap>,
    pub baseline: Baseline,
    /// Blender version the rest pose was extracted from.
    pub rest_source: String,
    pub proportions: Proportions,
    /// Which optional bones this rig carries.
    pub profile: Profile,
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
        let mut stretch = BTreeMap::new();
        for g in &d.deformation.group {
            if stretch.insert(g.group, g.range).is_some() {
                return Err(RigError::Invalid {
                    what: "deformation".into(),
                    why: format!("group {:?} is listed twice", g.group),
                });
            }
            for (what, r) in [("axial", g.range.axial), ("limb", g.range.limb)] {
                if r[0] > 0.0 || r[1] < 0.0 {
                    return Err(RigError::Invalid {
                        what: format!("deformation {:?} {what}", g.group),
                        why: "range must contain 0 (the undeformed value)".into(),
                    });
                }
            }
        }
        for g in Group::ALL {
            if !stretch.contains_key(&g) {
                return Err(RigError::Invalid {
                    what: "deformation".into(),
                    why: format!("group {g:?} has no stretch range"),
                });
            }
        }
        let mut rig = Rig {
            name: d.name,
            face_set: d.face_set,
            joints,
            system,
            markers: vec![],
            channels: d.channel,
            deformation: Deformation {
                stretch,
                shapes: d.deformation.shapes,
            },
            pivots: d.pivots,
            overlap: d.overlap,
            baseline: d.baseline,
            rest_source: r.blender,
            proportions: Proportions::default(),
            profile: Profile::Canonical,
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
            // A stretch channel may not ask for more than the group of every bone it drives
            // allows. This is the check that makes the group ranges a limit and not a comment:
            // no rig description, canonical or target, loads with a channel outside them.
            for b in &c.bones {
                let group = rig.joints[rig.index(b).expect("checked above")].group;
                let Some(r) = rig.deformation.stretch(group).for_kind(c.kind) else {
                    continue;
                };
                if c.min < r[0] || c.max > r[1] {
                    return Err(RigError::Invalid {
                        what: format!("channel {}", c.name),
                        why: format!(
                            "range [{}, {}] is outside the {group:?} group's {:?} range [{}, {}] (bone {b})",
                            c.min, c.max, c.kind, r[0], r[1]
                        ),
                    });
                }
            }
        }
        // The shape-name list is the shape channels, in order: a shape channel with no name in
        // the list, or a name with no channel, is a refusal rather than a silent mismatch.
        let shape_channels: Vec<&str> = rig
            .channels
            .iter()
            .filter(|c| c.kind == ChannelKind::Shape)
            .map(|c| c.name.as_str())
            .collect();
        if shape_channels
            .iter()
            .copied()
            .ne(rig.deformation.shapes.iter().map(String::as_str))
        {
            return Err(RigError::Invalid {
                what: "deformation shapes".into(),
                why: format!(
                    "the shape-name list {:?} is not the shape channels {shape_channels:?}",
                    rig.deformation.shapes
                ),
            });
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

    /// The rig an imported [`Armature`] describes (`IO-6`).
    ///
    /// This is the one way to build a `Rig` from outside this crate, and it exists because
    /// [`Rig::from_toml`] accepts only the canonical bone list in order, so until now the only
    /// character the workspace could name was one described as a *diff* against the Canonical
    /// Rig (`mocap_core::protocol::TargetCharacter`) — which cannot express a character the
    /// diff does not cover. An armature file can.
    ///
    /// **What the caller owes and what this owes.** The caller brings the skeleton: the names,
    /// the hierarchy and the world rest frames, in this project's conventions (Y-up, metres,
    /// `[x,y,z,w]`), already converted. This derives everything that is a *function* of that —
    /// the child lists, the local rest transforms, the mirror pairs and the name index — so an
    /// imported rig cannot arrive with the class of bug `Rig::reindex` exists for: the index is
    /// built here, from these joints, and a duplicate spelling is refused rather than resolved
    /// to its lowest index (see "The name index" in SPEC.md).
    ///
    /// **What it does not judge.** Whether the armature is *usable* as a retarget target —
    /// which canonical bone each bone is, whether the required ones are all there, whether the
    /// hands have five digits — is `mocap-retarget`'s (`automap` and the conformance report),
    /// and is deliberately not duplicated here. An imported rig carries **no baseline names**
    /// (`Joint::baseline` is empty), so it makes no identity claim that `automap`'s baseline
    /// pass or `deformation::channel_joints` could mistake for one, and **no deformation
    /// channels**: an armature file declares none, and a channel resolved onto a foreign
    /// skeleton by spelling alone is exactly the wrong-bone write `RET-10` found.
    ///
    /// Refused, because the rest of the rig assumes otherwise: an empty armature, more than one
    /// root, a bone that precedes its parent (every sweep here and in `kinematics` relies on
    /// parents coming first), two bones with one name, a non-finite rest transform, a bone with
    /// no length, and an `ArmatureBone::like` naming a bone the Canonical Rig does not have.
    pub fn from_armature(a: &Armature) -> Result<Rig, RigError> {
        let invalid = |why: String| RigError::Invalid {
            what: format!("armature '{}'", a.name),
            why,
        };
        if a.bones.is_empty() {
            return Err(invalid("it has no bones".into()));
        }
        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for (i, b) in a.bones.iter().enumerate() {
            match b.parent {
                None if i > 0 => {
                    return Err(invalid(format!(
                        "bone '{}' is a second root; an armature has exactly one",
                        b.name
                    )));
                }
                Some(_) if i == 0 => {
                    return Err(invalid("the first bone must be the root".into()));
                }
                Some(p) if p >= i => {
                    return Err(invalid(format!(
                        "bone '{}' precedes its parent; parents must come first",
                        b.name
                    )));
                }
                _ => {}
            }
            if seen.insert(&b.name, i).is_some() {
                return Err(invalid(format!("two bones are called '{}'", b.name)));
            }
            let finite = b.rest_head.iter().all(|v| v.is_finite())
                && b.rest_rotation.0.iter().all(|v| v.is_finite())
                && b.rest_rotation.norm() > 1e-6;
            if !finite {
                return Err(invalid(format!("bone '{}' has no rest frame", b.name)));
            }
            if !(b.length.is_finite() && b.length > 0.0) {
                return Err(invalid(format!(
                    "bone '{}' has length {}, which is not a bone",
                    b.name, b.length
                )));
            }
        }
        let canonical = Rig::canonical();
        // The canonical bone each bone takes its per-bone parameters from: its own `like`, or
        // the nearest templated ancestor's, or — for a root nothing identified — the canonical
        // root, which is the only bone a rig is certain to have.
        let mut template: Vec<usize> = Vec::with_capacity(a.bones.len());
        for b in &a.bones {
            let t = match &b.like {
                Some(n) => canonical
                    .index(n)
                    .ok_or_else(|| RigError::UnknownBone(n.clone()))?,
                None => b.parent.map_or(0, |p| template[p]),
            };
            template.push(t);
        }
        let mut joints: Vec<Joint> = Vec::with_capacity(a.bones.len());
        for (i, b) in a.bones.iter().enumerate() {
            let t = &canonical.joints[template[i]];
            joints.push(Joint {
                name: b.name.clone(),
                parent: b.parent,
                children: vec![],
                rest_rotation: b.rest_rotation.normalized(),
                rest_head: b.rest_head,
                length: b.length,
                rest_local: Quat::IDENTITY,
                rest_offset: [0.0; 3],
                group: t.group,
                // A bone no canonical bone was named for is a helper as far as this rig is
                // concerned: nothing requires it, and nothing will drive it.
                optional: match &b.like {
                    Some(_) => t.optional,
                    None => true,
                },
                rotation_order: t.rotation_order,
                hard: t.hard,
                soft: t.soft,
                // Identity stays with the retarget: see the note above.
                baseline: vec![],
                // Repaired below, once every bone's template is known.
                mirror: i,
            });
        }
        for i in 0..joints.len() {
            if let Some(p) = joints[i].parent {
                joints[p].children.push(i);
            }
            // Mirror partners are paired through the *canonical* bones the two bones were
            // named for, not by spelling: a foreign armature's side suffix is its own business.
            let m = canonical.joints[template[i]].mirror;
            if a.bones[i].like.is_some()
                && m != template[i]
                && let Some(j) =
                    (0..a.bones.len()).find(|&j| a.bones[j].like.is_some() && template[j] == m)
            {
                joints[i].mirror = j;
            }
        }
        let mut rig = Rig {
            name: a.name.clone(),
            // An armature file declares no face set, and claiming ARKit-52 for one would put 52
            // shapes in its conformance report that no character has.
            face_set: String::new(),
            joints,
            // Index-keyed and canonical: a target has its own control rig, and nothing
            // downstream of here reads a target's system bones or markers.
            system: vec![],
            markers: vec![],
            channels: vec![],
            deformation: Deformation {
                // The group ranges are the canonical layer's — the canonical rig owns them, and
                // `Deformation::stretch` must answer for every group — but the shape list is the
                // shape channels, and there are none.
                shapes: vec![],
                ..canonical.deformation.clone()
            },
            pivots: vec![],
            overlap: vec![],
            baseline: canonical.baseline.clone(),
            rest_source: a.source.clone(),
            // Not read off the file: an imported character's proportions are *measured* from
            // its bone lengths (`mocap_retarget::TargetRig::group_ratio`), which is why that
            // function measures instead of reading this.
            proportions: Proportions::default(),
            // A profile names a subset of the *canonical* bone set, which an imported armature
            // is not; nothing branches on it outside this type.
            profile: Profile::Canonical,
            by_name: BTreeMap::new(),
        };
        rig.reindex();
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

    /// The default Canonical Rig without toes (SPEC.md, "Rig profiles").
    pub fn toeless() -> Rig {
        Rig::canonical().with_profile(Profile::Toeless)
    }

    /// The same rig restricted to `profile`'s bone set.
    ///
    /// Only *optional* bones may be absent, so this panics on a profile that would drop a
    /// required one. Everything the dropped bones were referenced by follows the optional-bone
    /// rule: children reparent to the nearest present ancestor and keep their world rest
    /// transform (so the absent bone's rotation folds into the parent), a marker keeps its world
    /// rest position on that ancestor, a system bone placed on an absent bone moves to the
    /// ancestor's **tail** — the point where the absent chain began — and a deformation channel
    /// or overlap chain simply stops naming it. Idempotent, and `Profile::Canonical` is a clone.
    pub fn with_profile(&self, profile: Profile) -> Rig {
        let drop: Vec<usize> = profile
            .absent()
            .iter()
            .filter_map(|n| {
                let i = self.index(n)?;
                assert!(
                    self.joints[i].optional,
                    "profile {profile:?} would drop the required bone {n}"
                );
                Some(i)
            })
            .collect();
        let mut rig = self.clone();
        rig.profile = profile;
        if drop.is_empty() {
            return rig;
        }
        let keep: Vec<usize> = (0..self.len()).filter(|i| !drop.contains(i)).collect();
        let new = |i: usize| keep.iter().position(|&k| k == i);
        // The nearest kept ancestor of a joint, which is where everything on a dropped bone goes.
        let kept_ancestor = |mut i: usize| {
            while drop.contains(&i) {
                i = self.joints[i].parent.expect("the root is never optional");
            }
            new(i).expect("kept")
        };
        rig.joints = keep
            .iter()
            .map(|&i| {
                let mut j = self.joints[i].clone();
                j.parent = self.joints[i].parent.map(kept_ancestor);
                j.children = vec![];
                j.mirror = kept_ancestor(self.joints[i].mirror);
                j
            })
            .collect();
        for i in 0..rig.joints.len() {
            if let Some(p) = rig.joints[i].parent {
                rig.joints[p].children.push(i);
            }
        }
        rig.reindex();
        // World rest transforms are untouched, so re-deriving the locals is what folds the
        // absent bone's rest rotation into its child's.
        rig.derive_locals();
        for (m, old) in rig.markers.iter_mut().zip(&self.markers) {
            if !drop.contains(&old.joint) {
                m.joint = new(old.joint).expect("kept");
                continue;
            }
            // A marker on a dropped bone keeps its world rest position on the ancestor.
            let world = add(
                self.joints[old.joint].rest_head,
                self.joints[old.joint].rest_rotation.rotate(old.local),
            );
            m.joint = kept_ancestor(old.joint);
            let j = &rig.joints[m.joint];
            m.local = j.rest_rotation.inverse().rotate(sub(world, j.rest_head));
        }
        for (s, old) in rig.system.iter_mut().zip(&self.system) {
            s.placement = match old.placement {
                // Both the head and the tail of a dropped bone collapse onto the tail of the
                // nearest kept ancestor: the head *is* that tail, and the tail is the furthest
                // point the shortened chain still has.
                Placement::Head(i) | Placement::Tail(i) if drop.contains(&i) => {
                    Placement::Tail(kept_ancestor(i))
                }
                Placement::Head(i) => Placement::Head(new(i).expect("kept")),
                Placement::Tail(i) => Placement::Tail(new(i).expect("kept")),
                Placement::Pole(i) => Placement::Pole(kept_ancestor(i)),
                ref p => p.clone(),
            };
        }
        for c in &mut rig.channels {
            c.bones.retain(|b| rig.by_name.contains_key(b));
        }
        for o in &mut rig.overlap {
            o.chain.retain(|b| rig.by_name.contains_key(b));
        }
        rig
    }

    /// Rebuild the name index after a structural edit to `joints` (`RIG-9`).
    ///
    /// [`Rig::index`] and [`Rig::idx`] answer from a table built when the rig was, so a consumer
    /// that drops, inserts or renames bones — `mocap_retarget::target::build` does all three —
    /// otherwise leaves that table naming the *old* bones at the *old* indices, and a lookup
    /// then resolves a bone this rig does not have. That is a defect in this type rather than a
    /// convention for its consumers to route around, and this is how they repair it;
    /// [`Rig::with_profile`] repairs its own edit the same way instead of rebuilding the table
    /// by hand.
    ///
    /// **Why a method and not a constructor taking a joint list.** The edits are made in place
    /// on a cloned rig (`rig.joints[j].name = …`), and everything else a rig carries — markers,
    /// system placements, channels, limits, proportions — is keyed by *index* and survives a
    /// rename untouched, so a constructor would have to be handed all of it again to rebuild one
    /// `BTreeMap`. It repairs the index and claims nothing else: a caller that removed or
    /// reparented joints still owes `parent`, `children` and `mirror` their own repair, which is
    /// what [`Rig::with_profile`] does around this call.
    ///
    /// Two joints with one name cannot both be reached by it, and the **lowest** index wins —
    /// the one topology order reaches first. A duplicate spelling is a caller's error (the
    /// target builder refuses one by name); this makes it deterministic rather than silently
    /// order-dependent.
    pub fn reindex(&mut self) {
        self.by_name.clear();
        for (i, j) in self.joints.iter().enumerate() {
            self.by_name.entry(j.name.clone()).or_insert(i);
        }
    }

    /// Where `name`'s rotation ends up on this rig: its own index, or — when it is an optional
    /// bone this profile does not carry — the index of its nearest present canonical ancestor.
    ///
    /// This is the optional-bone rule as a lookup (SPEC.md, "Skeleton"), and it is what the
    /// solve resolves the foot's forward pivot through, so a toe-less rig rolls over its ball
    /// instead of panicking on a bone it does not have.
    pub fn folded(&self, name: &str) -> Option<usize> {
        if let Some(i) = self.index(name) {
            return Some(i);
        }
        let names = topology::canonical_body_names();
        let parents = canonical_parents();
        let mut n = names.iter().position(|x| x == name)?;
        loop {
            let p = parents[n].as_deref()?;
            if let Some(i) = self.index(p) {
                return Some(i);
            }
            n = names.iter().position(|x| x == p)?;
        }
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

    /// The two hips keep the full free-leg `z` range, and the hip's flexion is at the *negative*
    /// end of its `x` range. Both are decisions rather than data: `RIG-8` measured every way of
    /// narrowing the hips' adduction and took none of them (SPEC.md, "What `RIG-8` decided, and
    /// what it costs"), so a later narrowing is a named failure here and not a quiet edit, and
    /// the flexion sign is what makes a knees-to-chest tuck the pose `mocap-physics` measures.
    #[test]
    fn the_hips_keep_the_free_leg_adduction_range_rig_8_declined_to_narrow() {
        let rig = Rig::canonical();
        for n in ["thigh_l", "thigh_r"] {
            let j = rig.joint(n).unwrap();
            assert_eq!(j.hard.z.map(f32::to_degrees).map(f32::round), [-45.0, 45.0]);
            assert_eq!(
                j.hard.x.map(f32::to_degrees).map(f32::round),
                [-125.0, 30.0]
            );
        }
        // Flexion is `x = -125`: it lifts the knee above the hip and in front of it (+Z).
        let hip = rig.joint("thigh_l").unwrap().rest_head;
        let mut pose = crate::kinematics::rest_pose(&rig);
        pose.rotations[rig.idx("thigh_l")] =
            crate::limits::compose([-125f32.to_radians(), 0.0, 0.0]);
        let knee = crate::kinematics::fk(&rig, &pose).point(rig.idx("shin_l"), [0.0; 3]);
        assert!(
            knee[1] > hip[1] && knee[2] > hip[2],
            "{knee:?} against {hip:?}"
        );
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

    /// `RIG-4`: the per-group stretch ranges are a limit, not a comment. A channel that asks
    /// for more than the group of a bone it drives allows does not load at all — and the
    /// loader is the same one a *target* rig description goes through, so no character can
    /// declare a wider range either.
    #[test]
    fn an_out_of_range_deformation_channel_is_refused() {
        let rig = Rig::canonical();
        assert_eq!(rig.deformation.stretch(Group::Foot).axial, [-0.3, 0.3]);
        // The foot's axial range stops at 0.3; the torso's at 0.4, which is why this is the
        // channel that moves rather than the limit.
        let wide = DEFAULT_DESC.replace(
            "name = \"stretch_foot_l\"\nkind = \"axial\"\nbones = [\"foot_l\"]\nmin = -0.3\nmax = 0.3",
            "name = \"stretch_foot_l\"\nkind = \"axial\"\nbones = [\"foot_l\"]\nmin = -0.3\nmax = 0.4",
        );
        assert_ne!(wide, DEFAULT_DESC, "the channel to widen was not found");
        let err = Rig::from_toml(&wide, DEFAULT_REST).expect_err("must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("stretch_foot_l") && msg.contains("Foot") && msg.contains("Axial"),
            "{msg}"
        );
        // A limb channel on a group whose chains do not stretch is refused the same way.
        let limb = DEFAULT_DESC.replace(
            "name = \"limb_arm_l\"\nkind = \"limb\"\nbones = [\"upper_arm_l\", \"forearm_l\"]",
            "name = \"limb_arm_l\"\nkind = \"limb\"\nbones = [\"upper_arm_l\", \"hand_l\"]",
        );
        assert_ne!(limb, DEFAULT_DESC);
        let msg = Rig::from_toml(&limb, DEFAULT_REST)
            .expect_err("must be refused")
            .to_string();
        assert!(msg.contains("limb_arm_l") && msg.contains("Hand"), "{msg}");
        // And a group with no range at all is refused rather than left unchecked.
        let gone = DEFAULT_DESC.replace(
            "[[deformation.group]]\ngroup = \"foot\"\naxial = [-0.3, 0.3]\nlimb = [0.0, 0.0]\n",
            "",
        );
        assert_ne!(gone, DEFAULT_DESC);
        let msg = Rig::from_toml(&gone, DEFAULT_REST)
            .expect_err("must be refused")
            .to_string();
        assert!(
            msg.contains("Foot") && msg.contains("no stretch range"),
            "{msg}"
        );
    }

    /// Every group has a range, every stretch channel fits the groups it drives, and the
    /// groups that do not deform say so with a closed range rather than by having no channel.
    #[test]
    fn every_group_declares_a_stretch_range_and_the_shipped_channels_fit_it() {
        let rig = Rig::canonical();
        for g in Group::ALL {
            let r = rig.deformation.stretch(g);
            for v in [r.axial, r.limb] {
                assert!(v[0] <= 0.0 && v[1] >= 0.0, "{g:?} {v:?}");
            }
        }
        for c in &rig.channels {
            for b in &c.bones {
                let g = rig.joints[rig.idx(b)].group;
                if let Some(r) = rig.deformation.stretch(g).for_kind(c.kind) {
                    assert!(c.min >= r[0] && c.max <= r[1], "{} on {b}", c.name);
                }
            }
        }
        // The face and the fingers are closed at zero, and no channel drives them.
        for g in [Group::Face, Group::Finger] {
            assert_eq!(rig.deformation.stretch(g).axial, [0.0, 0.0], "{g:?}");
            assert_eq!(rig.deformation.stretch(g).limb, [0.0, 0.0], "{g:?}");
        }
        // The reason the foot's top end is 0.3 and not 0.4, as a number: the foot is 0.1292 m
        // long, so even 1.3 moves the ball pivot 3.88 cm along the foot axis away from where a
        // contact was taken, and 1.4 would be 5.17 cm.
        let foot = rig.joint("foot_l").expect("foot_l").length;
        assert!((foot - 0.1292).abs() < 5e-4, "{foot}");
        let shift = |s: f32| s * foot;
        assert!((shift(rig.deformation.stretch(Group::Foot).axial[1]) - 0.0388).abs() < 5e-4);
        assert!((shift(0.4) - 0.0517).abs() < 5e-4);
    }

    /// The deformation shape-name list is fixed, and it *is* the shape channels: a shape
    /// channel the list does not name, or a name with no channel, does not load.
    #[test]
    fn the_deformation_shape_names_are_the_shape_channels() {
        let rig = Rig::canonical();
        assert_eq!(
            rig.deformation.shapes,
            [
                "body_squash",
                "body_stretch",
                "head_squash",
                "head_stretch",
                "jaw_stretch",
                "eye_squash_l",
                "eye_squash_r",
                "cheek_exaggerate",
                "brow_exaggerate",
            ]
        );
        for n in &rig.deformation.shapes {
            assert_eq!(
                rig.channel(n).map(|c| c.kind),
                Some(ChannelKind::Shape),
                "{n}"
            );
        }
        let dropped = DEFAULT_DESC.replace("  \"brow_exaggerate\",\n", "");
        assert_ne!(dropped, DEFAULT_DESC);
        let msg = Rig::from_toml(&dropped, DEFAULT_REST)
            .expect_err("must be refused")
            .to_string();
        assert!(msg.contains("brow_exaggerate"), "{msg}");
    }

    /// `RIG-5`: the toe-less profile is the canonical rig minus two optional leaves, and the
    /// two questions the optional-bone rule leaves open are answered here.
    ///
    /// **The toe pivot survives, shortened.** `ik_toe` is re-placed at the foot's tail — the
    /// ball, which is exactly where the toe's head was — so the foot still rolls heel-ball
    /// rather than losing a pivot. **The contact slots stay two per foot**, so the contact
    /// band, the lock planner and `ContactReport`'s three tiers are unchanged in shape.
    #[test]
    fn the_toeless_profile_folds_the_toe_into_the_foot_and_keeps_its_pivot() {
        let full = Rig::canonical();
        let rig = Rig::toeless();
        assert_eq!(rig.profile, Profile::Toeless);
        assert_eq!(rig.len(), 53);
        for n in ["toe_l", "toe_r"] {
            assert!(rig.index(n).is_none(), "{n} is still a bone");
            // The rule as a lookup: the toe's rotation folds into the foot.
            assert_eq!(rig.folded(n), rig.index(&n.replace("toe", "foot")));
        }
        // Dropping a leaf changes nobody's parent, and the bones that remain keep their
        // canonical order, their rest transforms and their limits.
        for j in &rig.joints {
            let f = full.joint(&j.name).expect("a canonical bone");
            assert_eq!(j.rest_rotation, f.rest_rotation, "{}", j.name);
            assert_eq!(j.rest_head, f.rest_head, "{}", j.name);
            assert_eq!(j.rest_local, f.rest_local, "{}", j.name);
            assert_eq!(j.rest_offset, f.rest_offset, "{}", j.name);
            assert_eq!(j.hard.x, f.hard.x, "{}", j.name);
            assert_eq!(rig.joints[j.mirror].name, full.joints[f.mirror].name);
        }
        assert!(rig.joints[rig.idx("foot_l")].children.is_empty());
        // `MAX_CROUCH_DROP` is an *ankle* bound (mocap-rl's SPEC), and the ankle is untouched.
        assert_eq!(
            rig.joint("foot_l")
                .unwrap()
                .hard
                .x
                .map(f32::to_degrees)
                .map(f32::round),
            [-30.0, 50.0]
        );
        // The forward pivot: still `ik_toe_l`, now at the foot's tail, which is the full rig's
        // toe *head* to the bit. It sits one toe length (7.0 cm) behind the toe tip.
        assert_eq!(
            rig.system_bone("ik_toe_l").map(|s| s.placement.clone()),
            Some(Placement::Tail(rig.idx("foot_l")))
        );
        let w = crate::kinematics::fk(&rig, &crate::kinematics::rest_pose(&rig));
        let wf = crate::kinematics::fk(&full, &crate::kinematics::rest_pose(&full));
        let ball = w.tail(&rig, rig.idx("foot_l"));
        assert!(
            distance(ball, wf.heads[full.idx("toe_l")]) < 1e-6,
            "{ball:?}"
        );
        let tip = wf.tail(&full, full.idx("toe_l"));
        let back = distance(ball, tip);
        assert!(
            (back - full.joint("toe_l").unwrap().length).abs() < 1e-6,
            "the pivot moved back {back} m"
        );
        assert!((back - 0.070).abs() < 5e-3, "toe length {back}");
        // Two pivots per foot either way, and the heel marker is where it always was.
        assert_eq!(rig.markers.len(), full.markers.len());
        let m = rig.marker("heel_l").unwrap();
        assert_eq!(m.joint, rig.idx("foot_l"));
        assert_eq!(m.local, full.marker("heel_l").unwrap().local);
        assert_eq!(rig.system.len(), full.system.len());
        // Exports: the deform bones it has, plus root.
        assert_eq!(rig.exported_names().len(), 54);
        assert_eq!(rig.exported_names()[0], "root");
        assert!(!rig.exported_names().iter().any(|n| n.starts_with("toe_")));
        // The deformation layer is the canonical one: no channel named a toe.
        assert_eq!(rig.deformation.shapes, full.deformation.shapes);
        assert_eq!(rig.channels.len(), full.channels.len());
        for (c, f) in rig.channels.iter().zip(&full.channels) {
            assert_eq!(c.bones, f.bones, "{}", c.name);
        }
        // Idempotent, and the canonical profile is a clone.
        assert_eq!(rig.with_profile(Profile::Toeless).len(), rig.len());
        assert_eq!(full.with_profile(Profile::Canonical).len(), full.len());
    }

    /// `RIG-9`: the name index is rebuildable, so a rig whose bones were renamed or dropped
    /// answers `index` about the bones it actually has.
    ///
    /// The edit is the one `mocap_retarget::target::build` makes — a rename and a drop — done
    /// here with nothing but public API, which is the point: before `reindex` there was no way
    /// to repair the table from outside this crate, so `index("upper_chest")` kept answering
    /// `Some(3)` on a rig with no `upper_chest`.
    #[test]
    fn a_renamed_or_dropped_bone_resolves_through_index_after_a_reindex() {
        let mut rig = Rig::canonical();
        let chest = rig.idx("upper_chest");
        let pelvis = rig.idx("pelvis");
        rig.joints[pelvis].name = "mixamorig:Hips".into();
        rig.joints.remove(chest);
        // Unrepaired, the table still names both bones at their canonical indices: the staleness
        // this item exists for, asserted before the fix so the fix has something to answer.
        assert_eq!(
            rig.index("pelvis"),
            Some(0),
            "the table predates the rename"
        );
        assert_eq!(
            rig.index("upper_chest"),
            Some(chest),
            "and still names a bone this rig does not have"
        );

        rig.reindex();

        assert_eq!(rig.index("mixamorig:Hips"), Some(0), "the renamed bone");
        assert_eq!(rig.index("pelvis"), None, "under its old name it is gone");
        assert_eq!(rig.index("upper_chest"), None, "the dropped bone");
        // Everything else resolves to where it now sits, which the drop shifted down by one.
        for (i, j) in rig.joints.iter().enumerate() {
            assert_eq!(rig.index(&j.name), Some(i), "{}", j.name);
            assert_eq!(rig.idx(&j.name), i, "{}", j.name);
        }
        assert_eq!(rig.by_name.len(), rig.len(), "one entry per joint, no more");
    }

    /// Two bones with one name is a caller's error, and the lookup is deterministic about it
    /// rather than order-dependent: the lowest index wins.
    #[test]
    fn a_duplicate_bone_name_reindexes_to_its_lowest_index() {
        let mut rig = Rig::canonical();
        let spine = rig.idx("spine");
        let chest = rig.idx("chest");
        rig.joints[chest].name = "spine".into();
        rig.reindex();
        assert_eq!(rig.index("spine"), Some(spine));
        assert_eq!(rig.by_name.len(), rig.len() - 1);
    }

    /// The profile edit repairs its own index through the same call, which is what keeps one
    /// rebuild in the crate rather than two.
    #[test]
    fn the_toeless_profiles_index_names_exactly_the_bones_it_carries() {
        let rig = Rig::toeless();
        assert_eq!(rig.index("toe_l"), None);
        assert_eq!(rig.index("toe_r"), None);
        for (i, j) in rig.joints.iter().enumerate() {
            assert_eq!(rig.index(&j.name), Some(i), "{}", j.name);
        }
        assert_eq!(rig.by_name.len(), rig.len());
    }

    #[test]
    fn rejects_wrong_schema() {
        let bad = DEFAULT_DESC.replace("schema = 1", "schema = 9");
        assert!(matches!(
            Rig::from_toml(&bad, DEFAULT_REST),
            Err(RigError::Schema { got: 9 })
        ));
    }
    /// The canonical rig as an armature with **foreign names**: what an importer hands over.
    fn canonical_armature(rig: &Rig, prefix: &str) -> Armature {
        Armature {
            name: "imported".into(),
            source: "test armature".into(),
            bones: rig
                .joints
                .iter()
                .map(|j| ArmatureBone {
                    name: format!("{prefix}{}", j.name),
                    parent: j.parent,
                    rest_head: j.rest_head,
                    rest_rotation: j.rest_rotation,
                    length: j.length,
                    like: Some(j.name.clone()),
                })
                .collect(),
        }
    }

    /// An armature carrying the canonical skeleton under foreign names builds a rig with the
    /// canonical geometry, the canonical per-bone parameters, and a name index that answers for
    /// the bones it has rather than the ones the canonical rig has.
    ///
    /// This is the property `IO-6` needed: before it, the only `Rig` obtainable from outside
    /// this crate was the canonical one, edited in place by a consumer -- and a consumer editing
    /// it is what left a *stale* name index behind (`RIG-9`). An imported rig cannot: the index
    /// is built here, from these joints.
    #[test]
    fn an_imported_armature_keeps_its_geometry_and_answers_for_its_own_names() {
        let canonical = Rig::canonical();
        let a = canonical_armature(&canonical, "fx:");
        let rig = Rig::from_armature(&a).expect("a well-formed armature");

        assert_eq!(rig.len(), canonical.len());
        assert_eq!(rig.name, "imported");
        assert_eq!(rig.rest_source, "test armature");
        assert_eq!(rig.index("fx:pelvis"), Some(0));
        assert_eq!(rig.index("pelvis"), None, "it is not the canonical rig");
        for (i, j) in rig.joints.iter().enumerate() {
            let c = &canonical.joints[i];
            assert_eq!(rig.index(&j.name), Some(i), "{}", j.name);
            // Geometry: carried, not re-derived.
            assert_eq!(j.rest_head, c.rest_head, "{}", j.name);
            assert_eq!(j.length, c.length, "{}", j.name);
            // The locals are derived from the world frames, by the same code `from_toml` uses.
            // Compared through the dot product rather than `Quat::angle_to`, whose `acos` of an
            // f32 dot has a ~9e-4 rad noise floor that would hide the difference being checked.
            assert!(
                (j.rest_local.dot(c.rest_local).abs() - 1.0).abs() < 1e-6,
                "{}",
                j.name
            );
            assert!(distance(j.rest_offset, c.rest_offset) < 1e-6, "{}", j.name);
            assert_eq!(j.parent, c.parent, "{}", j.name);
            assert_eq!(j.children, c.children, "{}", j.name);
            // Parameters: the template's, which is what `like` is for.
            assert_eq!(j.group, c.group, "{}", j.name);
            assert_eq!(j.hard, c.hard, "{}", j.name);
            assert_eq!(j.soft, c.soft, "{}", j.name);
            assert_eq!(j.rotation_order, c.rotation_order, "{}", j.name);
            assert_eq!(j.optional, c.optional, "{}", j.name);
            // Mirrors are paired through the canonical bones, not the spelling: the names here
            // have no side suffix `mirror_name` could read.
            assert_eq!(j.mirror, c.mirror, "{}", j.name);
            // No identity claim and no deformation: see `Rig::from_armature`.
            assert!(j.baseline.is_empty(), "{}", j.name);
        }
        assert!(rig.channels.is_empty());
        assert!(rig.system.is_empty() && rig.markers.is_empty());
        assert_eq!(rig.face_set, "");
        // `Deformation::stretch` still answers for every group, so a consumer asking what the
        // layer allows gets the canonical ranges instead of a panic.
        for g in Group::ALL {
            assert_eq!(rig.deformation.stretch(g), canonical.deformation.stretch(g));
        }
        assert!(rig.deformation.shapes.is_empty(), "no shape channels");
        // The rest pose it builds is the rest pose it was given.
        let (w, cw) = (
            crate::fk(&rig, &crate::rest_pose(&rig)),
            crate::fk(&canonical, &crate::rest_pose(&canonical)),
        );
        for i in 0..rig.len() {
            assert!(distance(w.heads[i], cw.heads[i]) < 1e-6);
        }
    }

    /// A bone no canonical bone was named for takes its parameters from the nearest ancestor
    /// that was, is optional, and claims no identity -- the twist/helper-bone case.
    #[test]
    fn an_unidentified_bone_inherits_its_parameters_and_requires_nothing() {
        let canonical = Rig::canonical();
        let mut a = canonical_armature(&canonical, "");
        let forearm = canonical.idx("forearm_l");
        a.bones.push(ArmatureBone {
            name: "twist".into(),
            parent: Some(forearm),
            rest_head: canonical.joints[forearm].rest_head,
            rest_rotation: canonical.joints[forearm].rest_rotation,
            length: canonical.joints[forearm].length * 0.5,
            like: None,
        });
        let rig = Rig::from_armature(&a).expect("a well-formed armature");
        let t = rig.index("twist").expect("the extra bone");
        assert_eq!(rig.joints[t].group, canonical.joints[forearm].group);
        assert_eq!(rig.joints[t].hard, canonical.joints[forearm].hard);
        assert!(rig.joints[t].optional, "nothing requires a helper bone");
        assert_eq!(rig.joints[t].mirror, t, "it has no partner to pair with");
        assert!(rig.joints[t].baseline.is_empty());
        // A root nothing identified falls back to the canonical root's parameters, which is the
        // only bone every rig is certain to have.
        let mut rootless = canonical_armature(&canonical, "");
        rootless.bones[0].like = None;
        let rig = Rig::from_armature(&rootless).expect("a well-formed armature");
        assert_eq!(rig.joints[0].group, canonical.joints[0].group);
        assert_eq!(rig.joints[0].hard, canonical.joints[0].hard);
    }

    /// Every way an armature can be malformed is refused by name, because the rest of this type
    /// -- and `kinematics` -- assumes otherwise: one root, parents first, one bone per name, a
    /// finite rest frame, a positive length, and a `like` the canonical rig has.
    #[test]
    fn a_malformed_armature_is_refused_rather_than_repaired() {
        let canonical = Rig::canonical();
        let empty = Armature {
            name: "x".into(),
            source: String::new(),
            bones: vec![],
        };
        let why = |a: &Armature| match Rig::from_armature(a) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("accepted a malformed armature"),
        };
        assert!(why(&empty).contains("no bones"), "{}", why(&empty));

        let mut second_root = canonical_armature(&canonical, "");
        second_root.bones[1].parent = None;
        assert!(why(&second_root).contains("second root"));

        let mut unparented = canonical_armature(&canonical, "");
        unparented.bones[0].parent = Some(0);
        assert!(why(&unparented).contains("first bone must be the root"));

        let mut out_of_order = canonical_armature(&canonical, "");
        out_of_order.bones[1].parent = Some(3);
        assert!(why(&out_of_order).contains("precedes its parent"));

        let mut duplicate = canonical_armature(&canonical, "");
        duplicate.bones[2].name = duplicate.bones[1].name.clone();
        assert!(why(&duplicate).contains("two bones are called"));

        for bad in [f32::NAN, f32::INFINITY] {
            let mut head = canonical_armature(&canonical, "");
            head.bones[4].rest_head[1] = bad;
            assert!(why(&head).contains("no rest frame"), "{bad}");
            let mut rot = canonical_armature(&canonical, "");
            rot.bones[4].rest_rotation = Quat([bad, 0.0, 0.0, 1.0]);
            assert!(why(&rot).contains("no rest frame"), "{bad}");
            let mut len = canonical_armature(&canonical, "");
            len.bones[4].length = bad;
            assert!(why(&len).contains("not a bone"), "{bad}");
        }
        let mut zero = canonical_armature(&canonical, "");
        zero.bones[4].length = 0.0;
        assert!(why(&zero).contains("not a bone"));

        let mut unnormalized = canonical_armature(&canonical, "");
        unnormalized.bones[4].rest_rotation = Quat([0.0; 4]);
        assert!(why(&unnormalized).contains("no rest frame"));

        let mut unknown = canonical_armature(&canonical, "");
        unknown.bones[4].like = Some("knee_l".into());
        assert!(
            matches!(
                Rig::from_armature(&unknown),
                Err(RigError::UnknownBone(ref n)) if n == "knee_l"
            ),
            "the canonical rig has no knee: the knee is the head of the shin"
        );
    }
}
