//! The target skeleton as the retarget sees it (SPEC.md, "Rig mapping").
//!
//! [`TargetRig`] is the once-at-setup product: the target armature, the bone mapping, the rest
//! offsets, the proportion data, the deformation channels the character supports and its face
//! mapping. Everything the per-frame solve needs is precomputed here, so Live mode does no
//! name lookups.

use crate::RetargetError;
use crate::align::{rest_alignment, source_of, target_of};
use crate::conformance::{Report, conformance};
use crate::face::FaceMap;
use mocap_core::math::{Quat, sub};
use mocap_core::protocol::{JointGroup, TargetCharacter, TargetProportions};
use mocap_rig::rig::{Group, Joint, Proportions, Rig};
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct TargetRig {
    pub rig: Rig,
    /// Canonical bone name -> target bone name. Injective; user-editable and stored with the
    /// character.
    pub mapping: BTreeMap<String, String>,
    /// Rest offsets per target joint ([`rest_alignment`]).
    pub rest_offsets: Vec<Quat>,
    pub proportions: Proportions,
    /// Deformation-layer channels the target supports; the rest are ignored.
    pub channels: Vec<String>,
    pub face: FaceMap,
    /// Canonical joint per target joint, `None` for the bones nothing drives.
    source: Vec<Option<usize>>,
    /// Target joint per canonical joint.
    target: Vec<Option<usize>>,
}

impl TargetRig {
    /// Set up a target, refusing one that fails the required conformance checks.
    pub fn new(
        canonical: &Rig,
        mut rig: Rig,
        mapping: BTreeMap<String, String>,
        face: FaceMap,
    ) -> Result<TargetRig, RetargetError> {
        // A target is a structurally edited clone, and a caller outside this crate may hand one
        // over without having repaired its name index; this is the seam every target passes.
        rig.reindex();
        for (c, t) in &mapping {
            if canonical.joint(c).is_none() {
                return Err(RetargetError::UnknownCanonicalBone(c.clone()));
            }
            if rig.index(t).is_none() {
                return Err(RetargetError::UnknownTargetBone(t.clone()));
            }
        }
        let mut seen: BTreeMap<&String, &String> = BTreeMap::new();
        for (c, t) in &mapping {
            if seen.insert(t, c).is_some() {
                return Err(RetargetError::NotInjective(t.clone()));
            }
        }
        face.validate()?;
        let report = conformance(canonical, &rig, &mapping);
        if !report.is_conformant() {
            return Err(RetargetError::NotConformant {
                target: rig.name.clone(),
                report: report.describe(),
            });
        }
        Ok(TargetRig {
            rest_offsets: rest_alignment(canonical, &rig, &mapping),
            source: source_of(canonical, &rig, &mapping),
            target: target_of(canonical, &rig, &mapping),
            proportions: rig.proportions.clone(),
            channels: rig.channels.iter().map(|c| c.name.clone()).collect(),
            rig,
            mapping,
            face,
        })
    }

    /// Set up a target from [`crate::automap`] and the ARKit-52 identity face mapping.
    pub fn automapped(canonical: &Rig, mut rig: Rig) -> Result<TargetRig, RetargetError> {
        rig.reindex();
        let mapping = crate::automap(canonical, &rig);
        TargetRig::new(canonical, rig, mapping, FaceMap::arkit_identity())
    }

    pub fn report(&self, canonical: &Rig) -> Report {
        conformance(canonical, &self.rig, &self.mapping)
    }

    pub fn len(&self) -> usize {
        self.rig.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rig.is_empty()
    }

    /// Canonical joint driving target joint `t`, if any.
    pub fn source(&self, t: usize) -> Option<usize> {
        self.source[t]
    }

    /// Target joint driven by canonical joint `s`, if any.
    pub fn target(&self, s: usize) -> Option<usize> {
        self.target[s]
    }

    /// Target joint for a canonical bone name.
    pub fn bone(&self, canonical: &str) -> Option<usize> {
        self.mapping.get(canonical).and_then(|t| self.rig.index(t))
    }

    /// `(canonical joint, target joint)` for every driven bone, in target order.
    pub fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.source
            .iter()
            .enumerate()
            .filter_map(|(t, s)| s.map(|s| (s, t)))
    }

    /// Total rest length of the canonical bones `names` on the target, 0 if none are mapped.
    pub fn chain_length(&self, names: &[&str]) -> f32 {
        names
            .iter()
            .filter_map(|n| self.bone(n))
            .map(|i| self.rig.joints[i].length)
            .sum()
    }

    /// Size ratio of a group against the source rig, from the mapped bone lengths.
    ///
    /// Measured rather than read off [`Proportions`], because a target is an arbitrary armature
    /// whose proportion data may be absent.
    pub fn group_ratio(&self, canonical: &Rig, group: Group) -> f32 {
        let (mut src, mut dst) = (0.0f32, 0.0f32);
        for (s, t) in self.pairs() {
            if canonical.joints[s].group == group {
                src += canonical.joints[s].length;
                dst += self.rig.joints[t].length;
            }
        }
        if src > 1e-6 { dst / src } else { 1.0 }
    }
}

/// Rest length of a bone by name on any armature, 0 if it is absent.
pub fn span(rig: &Rig, name: &str) -> f32 {
    rig.index(name).map_or(0.0, |i| rig.joints[i].length)
}

/// The group a protocol [`JointGroup`] names, or `None` for one this rig vocabulary has no
/// group for.
///
/// `mocap-core` publishes the group names for a rig description and depends on no workspace
/// crate, so the conversion lives on this side (SPEC.md, "Rig mapping"). The spellings are the
/// same by construction — both are the snake-case names the rig description files use — and
/// [`JointGroup::Other`] is the catch-all an unknown group decodes to, which is not a group of
/// this rig and so is `None` rather than a silently ignored ratio.
pub fn rig_group(g: JointGroup) -> Option<Group> {
    Some(match g {
        JointGroup::Torso => Group::Torso,
        JointGroup::Head => Group::Head,
        JointGroup::Face => Group::Face,
        JointGroup::Arm => Group::Arm,
        JointGroup::Hand => Group::Hand,
        JointGroup::Finger => Group::Finger,
        JointGroup::Leg => Group::Leg,
        JointGroup::Foot => Group::Foot,
        JointGroup::Other => return None,
    })
}

/// Schema version of a [`TargetCharacter`] description this build reads.
///
/// The number itself is the protocol's ([`mocap_core::protocol::TARGET_SCHEMA`]); it is
/// re-exported here because this is where a description is refused for carrying another one.
pub const SCHEMA: u32 = mocap_core::protocol::TARGET_SCHEMA;

/// Builds the character a [`TargetCharacter`] describes: the Canonical Rig with the described
/// differences applied, in the order they compose — proportions, then the bones that are
/// missing, then the extra ones, then the names.
///
/// This is the builder `CORE-10` moved out of `mocap-cli`, because the description is a protocol
/// type now (one shape for a client over the socket and for `mocap bake --target`) and
/// `mocap-core` may name no workspace crate, so it cannot name [`Rig`]. Nothing about the
/// derivation changed in the move.
///
/// What it is *not* is a shortcut past the retarget: the derived rig is a foreign skeleton as
/// far as this crate is concerned — different bone names, a different chain count and different
/// segment lengths — so the solve goes through the hub rather than the identity case, and a
/// description that does not conform is refused with [`RetargetError::NotConformant`], whose
/// message *is* the conformance report ([`crate::conformance`]).
///
/// It takes a description and not an armature. `IO-6` imports one — `Rig::from_armature` — and
/// such a rig reaches a `TargetRig` without passing through here; what this function bounds is
/// the *described* route, where a character whose differences the format cannot express cannot be
/// driven. A session is no longer confined to it: `CORE-13` made `SessionOptions::target` a
/// `TargetSpec`, which carries an inline armature as well as a description, so a session can be
/// handed a character this function could not build.
pub fn build(desc: &TargetCharacter) -> Result<TargetRig, RetargetError> {
    if desc.schema != SCHEMA {
        return Err(RetargetError::Invalid(format!(
            "target schema {} is not supported (this build reads {SCHEMA})",
            desc.schema
        )));
    }
    let canonical = Rig::canonical();
    let mut rig = canonical.with_proportions(&proportions(&desc.proportions)?);
    if !desc.drop.is_empty() {
        let names: Vec<&str> = desc.drop.iter().map(String::as_str).collect();
        rig = without(&rig, &names)?;
    }
    for i in &desc.insert {
        rig = inserted(&rig, &i.name, &i.above)?;
    }
    for (from, to) in &desc.names {
        let j = rig.index(from).ok_or_else(|| {
            RetargetError::Invalid(format!("names: the target has no bone '{from}'"))
        })?;
        rig.joints[j].name = to.clone();
    }
    // The renames (and the drops and inserts above) moved the bones the name index was built
    // for, so the rig repairs it (`Rig::reindex`, `RIG-9`) and every lookup below is an
    // ordinary `Rig::index`. `reindex` keeps the lowest index of a duplicated spelling, which
    // is what the check below relies on.
    rig.reindex();
    // Two bones with one name map to nothing: `automap` poisons an ambiguous spelling rather
    // than guessing, and the result would be a conformance failure that says nothing about the
    // typo that caused it.
    for (i, j) in rig.joints.iter().enumerate() {
        if let Some(k) = rig.index(&j.name)
            && k != i
        {
            return Err(RetargetError::Invalid(format!(
                "names: two bones would be called '{}'",
                j.name
            )));
        }
    }
    rig.name = desc.name.clone();
    if desc.mapping.is_empty() {
        TargetRig::automapped(&canonical, rig)
    } else {
        TargetRig::new(
            &canonical,
            rig,
            desc.mapping.clone(),
            FaceMap::arkit_identity(),
        )
    }
}

/// The described ratios as the rig's own [`Proportions`], refusing a ratio that is not a size.
fn proportions(desc: &TargetProportions) -> Result<Proportions, RetargetError> {
    let mut p = Proportions {
        scale: positive("proportions.scale", desc.scale)?,
        ..Proportions::default()
    };
    for (g, v) in &desc.group {
        let group = rig_group(*g).ok_or_else(|| {
            RetargetError::Invalid(format!(
                "proportions.group: '{}' is not a bone group of this rig",
                serde_group(*g)
            ))
        })?;
        p.groups.insert(group, positive("a proportion ratio", *v)?);
    }
    Ok(p)
}

/// The wire spelling of a group, for a message that has to name the one it could not use.
fn serde_group(g: JointGroup) -> &'static str {
    match g {
        JointGroup::Torso => "torso",
        JointGroup::Head => "head",
        JointGroup::Face => "face",
        JointGroup::Arm => "arm",
        JointGroup::Hand => "hand",
        JointGroup::Finger => "finger",
        JointGroup::Leg => "leg",
        JointGroup::Foot => "foot",
        JointGroup::Other => "other",
    }
}

fn positive(what: &str, v: f32) -> Result<f32, RetargetError> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(RetargetError::Invalid(format!(
            "{what} must be finite and positive, got {v}"
        )))
    }
}

/// Drop `names` from the rig, reparenting their children onto their nearest kept ancestor and
/// re-deriving the local rest transforms against the new parents (the world rest is unchanged).
///
/// System bones and markers carry joint indices, which dropping invalidates, so they are
/// cleared: a target character has its own control rig, and nothing downstream of here reads a
/// target's system bones.
fn without(rig: &Rig, names: &[&str]) -> Result<Rig, RetargetError> {
    let mut drop = Vec::with_capacity(names.len());
    for n in names {
        let i = rig.index(n).ok_or_else(|| {
            RetargetError::Invalid(format!("drop: the canonical rig has no bone '{n}'"))
        })?;
        if i == 0 {
            return Err(RetargetError::Invalid(
                "drop: the root bone cannot be dropped".into(),
            ));
        }
        drop.push(i);
    }
    let keep: Vec<usize> = (0..rig.len()).filter(|i| !drop.contains(i)).collect();
    let new_index = |i: usize| keep.iter().position(|&k| k == i);
    let mut joints: Vec<Joint> = Vec::with_capacity(keep.len());
    for &i in &keep {
        let mut j = rig.joints[i].clone();
        let mut p = rig.joints[i].parent;
        while let Some(q) = p {
            if !drop.contains(&q) {
                break;
            }
            p = rig.joints[q].parent;
        }
        j.parent = p.and_then(new_index);
        j.children = vec![];
        j.mirror = new_index(rig.joints[i].mirror).unwrap_or(joints.len());
        joints.push(j);
    }
    for i in 0..joints.len() {
        if let Some(p) = joints[i].parent {
            joints[p].children.push(i);
        }
    }
    for i in 0..joints.len() {
        let (rot, head) = (joints[i].rest_rotation, joints[i].rest_head);
        let (local, offset) = match joints[i].parent {
            Some(p) => {
                let pr = joints[p].rest_rotation.inverse();
                (pr * rot, pr.rotate(sub(head, joints[p].rest_head)))
            }
            None => (rot, head),
        };
        joints[i].rest_local = local;
        joints[i].rest_offset = offset;
    }
    let mut out = rig.clone();
    out.joints = joints;
    out.system.clear();
    out.markers.clear();
    out.reindex();
    Ok(out)
}

/// Split the segment above `child` in two with an undriven bone at `child`'s head.
fn inserted(rig: &Rig, name: &str, child: &str) -> Result<Rig, RetargetError> {
    if rig.index(name).is_some() {
        return Err(RetargetError::Invalid(format!(
            "insert: the target already has a bone '{name}'"
        )));
    }
    let c = rig.index(child).ok_or_else(|| {
        RetargetError::Invalid(format!("insert: the target has no bone '{child}'"))
    })?;
    let p = rig.joints[c].parent.ok_or_else(|| {
        RetargetError::Invalid("insert: the root has no segment above it".to_string())
    })?;
    // The extra bone takes `child`'s slot, so parents still precede children.
    let shift = |i: usize| if i < c { i } else { i + 1 };
    let extra = Joint {
        name: name.into(),
        parent: Some(p),
        children: vec![c + 1],
        rest_local: rig.joints[c].rest_local,
        rest_offset: rig.joints[c].rest_offset,
        length: rig.joints[c].length * 0.5,
        optional: true,
        mirror: c,
        baseline: vec![],
        ..rig.joints[c].clone()
    };
    let mut joints: Vec<Joint> = Vec::with_capacity(rig.len() + 1);
    for (i, j) in rig.joints.iter().enumerate() {
        if i == c {
            joints.push(extra.clone());
        }
        let mut j = j.clone();
        j.parent = if i == c { Some(c) } else { j.parent.map(shift) };
        j.children = j.children.iter().map(|&k| shift(k)).collect();
        j.mirror = shift(j.mirror);
        if i == c {
            // The extra bone carries the offset, so `child` sits on top of it.
            j.rest_local = Quat::IDENTITY;
            j.rest_offset = [0.0; 3];
        }
        joints.push(j);
    }
    // Re-derive the child lists from the parents rather than shifting the old ones: `child`'s
    // former parent must now name the inserted bone instead of `child`, and a bone that stayed
    // in two child lists is a hierarchy with two parents, which a glTF consumer refuses.
    for j in joints.iter_mut() {
        j.children.clear();
    }
    for i in 0..joints.len() {
        if let Some(p) = joints[i].parent {
            joints[p].children.push(i);
        }
    }
    let mut out = rig.clone();
    out.joints = joints;
    out.system.clear();
    out.markers.clear();
    out.reindex();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;

    #[test]
    fn a_clone_target_is_accepted_and_maps_every_bone() {
        let rig = Rig::canonical();
        let t = TargetRig::automapped(&rig, fixture::mixamo(&rig)).expect("mixamo clone conforms");
        assert_eq!(t.len(), rig.len());
        assert_eq!(t.pairs().count(), rig.len());
        assert_eq!(t.bone("hand_l"), Some(rig.idx("hand_l")));
        assert_eq!(t.channels.len(), rig.channels.len());
        assert_eq!(t.face.shapes.len(), 52);
    }

    #[test]
    fn a_target_missing_a_required_bone_is_refused_with_a_clear_message() {
        let rig = Rig::canonical();
        let mut armature = fixture::without(&rig, &["thigh_l"]);
        armature.name = "halfleg".into();
        let mut mapping = crate::automap(&rig, &armature);
        mapping.retain(|c, t| c == t);
        let err = TargetRig::new(&rig, armature, mapping, FaceMap::arkit_identity())
            .expect_err("a missing thigh must be refused");
        let text = err.to_string();
        assert!(text.contains("halfleg"), "{text}");
        assert!(text.contains("thigh_l"), "{text}");
        assert!(
            matches!(err, RetargetError::NotConformant { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn a_non_injective_mapping_is_refused() {
        let rig = Rig::canonical();
        let mut mapping = crate::automap(&rig, &rig);
        mapping.insert("spine".into(), "chest".into());
        let err = TargetRig::new(&rig, rig.clone(), mapping, FaceMap::arkit_identity())
            .expect_err("two canonical bones on one target bone");
        assert_eq!(err, RetargetError::NotInjective("chest".into()));
    }

    #[test]
    fn unknown_bone_names_in_a_mapping_are_refused() {
        let rig = Rig::canonical();
        let mut mapping = crate::automap(&rig, &rig);
        mapping.insert("no_such_bone".into(), "chest".into());
        assert_eq!(
            TargetRig::new(&rig, rig.clone(), mapping, FaceMap::arkit_identity()).unwrap_err(),
            RetargetError::UnknownCanonicalBone("no_such_bone".into())
        );
        let mut mapping = crate::automap(&rig, &rig);
        mapping.insert("spine".into(), "no_such_bone".into());
        assert_eq!(
            TargetRig::new(&rig, rig.clone(), mapping, FaceMap::arkit_identity()).unwrap_err(),
            RetargetError::UnknownTargetBone("no_such_bone".into())
        );
    }

    #[test]
    fn group_ratio_measures_the_mapped_bone_lengths() {
        let rig = Rig::canonical();
        let armature = fixture::proportioned(&rig, Group::Leg, 1.2);
        let t = TargetRig::automapped(&rig, armature).expect("a longer-legged clone conforms");
        assert!((t.group_ratio(&rig, Group::Leg) - 1.2).abs() < 1e-5, "leg");
        assert!((t.group_ratio(&rig, Group::Arm) - 1.0).abs() < 1e-5, "arm");
    }

    #[test]
    fn span_reads_a_bone_length_off_a_renamed_armature() {
        let rig = Rig::canonical();
        assert_eq!(
            span(&rig, "forearm_l"),
            rig.joint("forearm_l").expect("bone").length
        );
        assert_eq!(span(&rig, "no_such_bone"), 0.0);
        let longer = fixture::proportioned(&rig, Group::Arm, 1.5);
        assert!(
            (span(&longer, "forearm_l") - 1.5 * span(&rig, "forearm_l")).abs() < 1e-6,
            "forearm_l"
        );
    }

    #[test]
    fn chain_length_sums_only_the_mapped_bones() {
        let rig = Rig::canonical();
        let t = TargetRig::automapped(&rig, rig.clone()).expect("the identity target conforms");
        let want =
            rig.joint("thigh_l").expect("thigh").length + rig.joint("shin_l").expect("shin").length;
        assert!(
            (t.chain_length(&["thigh_l", "shin_l"]) - want).abs() < 1e-6,
            "leg"
        );
        assert_eq!(t.chain_length(&["no_such_bone"]), 0.0);
    }

    // ----------------------------------------------------------------------------------------
    // `CORE-10`: the description -> rig builder, moved here from `mocap-cli`
    // ----------------------------------------------------------------------------------------

    /// A deliberately **foreign** character, with everything that makes a retarget worth
    /// running: Mixamo naming so nothing matches by canonical name, a different chain count both
    /// ways (no `upper_chest`, an extra undriven neck segment), missing optional bones
    /// (`upper_chest` and both toes) and different proportions (0.85x arms, 1.15x legs).
    ///
    /// The same character `mocap-cli`'s `--target` fixture describes in TOML, built here as the
    /// protocol value it decodes to. Still no armature a real tool wrote: `IO-6` imports a BVH
    /// hierarchy, and `mocap-cli`'s own `a_take_bakes_onto_an_imported_armature` drives one, but
    /// that route does not pass through this function.
    fn foreign_character() -> TargetCharacter {
        TargetCharacter {
            drop: vec!["upper_chest".into(), "toe_l".into(), "toe_r".into()],
            insert: vec![mocap_core::protocol::TargetInsert {
                name: "neck_twist".into(),
                above: "head".into(),
            }],
            proportions: TargetProportions {
                scale: 1.0,
                group: [(JointGroup::Arm, 0.85), (JointGroup::Leg, 1.15)]
                    .into_iter()
                    .collect(),
            },
            names: mixamo_names(),
            ..TargetCharacter::new("foreign")
        }
    }

    /// The Mixamo name of every bone the foreign character has. Spelled out rather than derived,
    /// so a change to the canonical bone list shows up as a test failure here instead of
    /// silently renaming nothing.
    fn mixamo_names() -> BTreeMap<String, String> {
        let mut out: Vec<(String, String)> = [
            ("pelvis", "Hips"),
            ("spine", "Spine"),
            ("chest", "Spine1"),
            ("neck", "Neck"),
            ("neck_twist", "NeckTwist"),
            ("head", "Head"),
            ("jaw", "JawRoot"),
        ]
        .iter()
        .map(|(c, t)| (c.to_string(), t.to_string()))
        .collect();
        for (suffix, side) in [("_l", "Left"), ("_r", "Right")] {
            for (base, mixamo) in [
                ("eye", "Eye"),
                ("clavicle", "Shoulder"),
                ("upper_arm", "Arm"),
                ("forearm", "ForeArm"),
                ("hand", "Hand"),
                ("thigh", "UpLeg"),
                ("shin", "Leg"),
                ("foot", "Foot"),
            ] {
                out.push((format!("{base}{suffix}"), format!("{side}{mixamo}")));
            }
            for digit in ["thumb", "index", "middle", "ring", "pinky"] {
                for i in 1..=3 {
                    let mut c = digit.chars();
                    let cap = c
                        .next()
                        .map(|f| f.to_uppercase().to_string())
                        .unwrap_or_default()
                        + c.as_str();
                    out.push((
                        format!("{digit}_{i}{suffix}"),
                        format!("{side}Hand{cap}{i}"),
                    ));
                }
            }
        }
        out.into_iter()
            .map(|(c, t)| (c, format!("mixamorig:{t}")))
            .collect()
    }

    /// The foreign description with `bone` dropped as well: both the `drop` list and the name
    /// entry, since a name for a bone the character does not have is a mistake of its own.
    fn foreign_without(bone: &str) -> TargetCharacter {
        let mut c = foreign_character();
        c.drop.push(bone.into());
        c.names.remove(bone);
        c
    }

    #[test]
    fn the_foreign_character_is_foreign_in_every_way_that_matters() {
        let canonical = Rig::canonical();
        let t = build(&foreign_character()).expect("the foreign character conforms");
        assert_eq!(t.rig.name, "foreign");
        // Different chain count: three bones gone, one added.
        assert_eq!(t.rig.len(), canonical.len() - 3 + 1);
        assert!(t.rig.index("mixamorig:NeckTwist").is_some());
        // Different naming: not one bone keeps a canonical name.
        for j in &t.rig.joints {
            assert!(
                canonical.index(&j.name).is_none(),
                "{} is canonical",
                j.name
            );
        }
        // Missing optional bones: nothing drives the dropped ones.
        for gone in ["upper_chest", "toe_l", "toe_r"] {
            assert_eq!(t.bone(gone), None, "{gone} must be unmapped");
        }
        // The inserted bone is driven by nothing, which is what undriven means.
        let twist = t.rig.index("mixamorig:NeckTwist").expect("inserted");
        assert_eq!(t.source(twist), None);
        // Different proportions, measured on the mapped bones rather than read off the value.
        let arm = t.group_ratio(&canonical, Group::Arm);
        let leg = t.group_ratio(&canonical, Group::Leg);
        assert!((arm - 0.85).abs() < 1e-5, "arm ratio {arm}");
        assert!((leg - 1.15).abs() < 1e-5, "leg ratio {leg}");
        // And the bones the retarget requires are mapped, so it conforms.
        for needed in [
            "pelvis",
            "spine",
            "head",
            "upper_arm_l",
            "forearm_r",
            "foot_l",
        ] {
            assert!(t.bone(needed).is_some(), "{needed} must be mapped");
        }
        assert!(t.report(&canonical).is_conformant());
    }

    /// The acceptance criterion a session and a bake share: the *same* description builds the
    /// *same* character, so a client over the socket and `mocap bake --target` drive one
    /// skeleton and not two that merely have the same name.
    #[test]
    fn the_identical_description_builds_the_identical_character() {
        let (a, b) = (
            build(&foreign_character()).expect("conforms"),
            build(&foreign_character()).expect("conforms"),
        );
        assert_eq!(a.rig.name, b.rig.name);
        assert_eq!(a.mapping, b.mapping);
        assert_eq!(a.channels, b.channels);
        assert_eq!(a.rest_offsets, b.rest_offsets);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.rig.joints.iter().zip(&b.rig.joints) {
            // Bitwise on the geometry: a derivation that depended on map iteration order would
            // differ here rather than merely being close.
            assert_eq!(x.name, y.name);
            assert_eq!(x.parent, y.parent);
            assert_eq!(x.length, y.length);
            assert_eq!(x.rest_offset, y.rest_offset);
            assert_eq!(x.rest_local, y.rest_local);
        }
        assert_eq!(a.pairs().collect::<Vec<_>>(), b.pairs().collect::<Vec<_>>());
    }

    /// A character missing a bone the retarget requires is refused, and the message *is* the
    /// conformance report — the pattern `CLI-3` established, and what the daemon hands back
    /// when a session names such a character (`DMN-12`).
    #[test]
    fn dropping_a_required_bone_is_refused_with_the_conformance_report() {
        let err =
            build(&foreign_without("forearm_l")).expect_err("a missing forearm cannot conform");
        let message = err.to_string();
        assert!(message.contains("not conformant"), "{message}");
        assert!(message.contains("forearm_l"), "{message}");
        assert!(
            matches!(err, RetargetError::NotConformant { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn a_description_this_build_does_not_understand_is_refused() {
        let later = TargetCharacter {
            schema: SCHEMA + 1,
            ..foreign_character()
        };
        let err = build(&later).expect_err("a future schema is refused");
        assert!(err.to_string().contains("schema 2"), "{err}");
        assert_eq!(SCHEMA, mocap_core::protocol::TARGET_SCHEMA);
    }

    #[test]
    fn a_bone_that_is_not_there_is_named_in_the_error() {
        let cases = [
            (
                "drop",
                TargetCharacter {
                    drop: vec!["elbow_l".into()],
                    ..TargetCharacter::new("x")
                },
            ),
            (
                "insert",
                TargetCharacter {
                    insert: vec![mocap_core::protocol::TargetInsert {
                        name: "t".into(),
                        above: "elbow_l".into(),
                    }],
                    ..TargetCharacter::new("x")
                },
            ),
            (
                "names",
                TargetCharacter {
                    names: [("elbow_l".to_string(), "Elbow".to_string())]
                        .into_iter()
                        .collect(),
                    ..TargetCharacter::new("x")
                },
            ),
        ];
        for (field, desc) in cases {
            let err = build(&desc).expect_err(field);
            assert!(err.to_string().contains("elbow_l"), "{field}: {err}");
        }
        // The root has nothing above it to split, and nothing below to reparent onto.
        for desc in [
            TargetCharacter {
                drop: vec!["pelvis".into()],
                ..TargetCharacter::new("x")
            },
            TargetCharacter {
                insert: vec![mocap_core::protocol::TargetInsert {
                    name: "t".into(),
                    above: "pelvis".into(),
                }],
                ..TargetCharacter::new("x")
            },
        ] {
            assert!(build(&desc).is_err(), "the root is not a segment");
        }
    }

    #[test]
    fn two_bones_with_one_name_is_refused_before_the_mapping_is_tried() {
        let desc = TargetCharacter {
            names: [
                ("spine".to_string(), "Trunk".to_string()),
                ("chest".to_string(), "Trunk".to_string()),
            ]
            .into_iter()
            .collect(),
            ..TargetCharacter::new("x")
        };
        let err = build(&desc).expect_err("one name, two bones");
        // The duplicate, by name, and from *this* check: a conformance report about the bones
        // the mapping then failed to find also mentions `Trunk`, which is how this test used to
        // pass with the name index left stale and the check looking up a name it could not see.
        assert_eq!(
            err,
            RetargetError::Invalid("names: two bones would be called 'Trunk'".into()),
            "{err}"
        );
    }

    #[test]
    fn a_non_positive_proportion_is_refused() {
        for bad in [
            TargetProportions {
                scale: 0.0,
                group: BTreeMap::new(),
            },
            TargetProportions {
                scale: 1.0,
                group: [(JointGroup::Arm, -1.0)].into_iter().collect(),
            },
            TargetProportions {
                scale: f32::NAN,
                group: BTreeMap::new(),
            },
        ] {
            let desc = TargetCharacter {
                proportions: bad,
                ..TargetCharacter::new("x")
            };
            assert!(build(&desc).is_err(), "{:?}", desc.proportions);
        }
    }

    /// `JointGroup::Other` is the catch-all an unknown group name decodes to, and it is not a
    /// bone group of this rig — so a ratio keyed on it is refused by name rather than applied to
    /// nothing. That is what keeps a group the client misspelled from being a silent no-op.
    #[test]
    fn a_proportion_group_this_rig_has_no_group_for_is_refused_by_name() {
        let desc = TargetCharacter {
            proportions: TargetProportions {
                scale: 1.0,
                group: [(JointGroup::Other, 1.2)].into_iter().collect(),
            },
            ..TargetCharacter::new("x")
        };
        let err = build(&desc).expect_err("'other' is not a bone group");
        assert!(err.to_string().contains("'other'"), "{err}");
        // Every group that *is* one converts onto the rig group of the same name, so the
        // refusal is exactly the catch-all and the two vocabularies cannot drift apart.
        let pairs = [
            (JointGroup::Torso, Group::Torso),
            (JointGroup::Head, Group::Head),
            (JointGroup::Face, Group::Face),
            (JointGroup::Arm, Group::Arm),
            (JointGroup::Hand, Group::Hand),
            (JointGroup::Finger, Group::Finger),
            (JointGroup::Leg, Group::Leg),
            (JointGroup::Foot, Group::Foot),
        ];
        assert_eq!(
            pairs.len(),
            Group::ALL.len(),
            "a group was added to the rig"
        );
        for (from, to) in pairs {
            assert_eq!(rig_group(from), Some(to));
            assert_eq!(
                serde_group(from),
                JointGroup::NAMES[Group::ALL
                    .iter()
                    .position(|g| *g == to)
                    .expect("a rig group")]
            );
        }
        assert_eq!(rig_group(JointGroup::Other), None);
    }

    /// The derived rig keeps its geometry: every bone that survives a drop sits where it sat,
    /// which is what makes the chain-count difference structural rather than a deformation.
    #[test]
    fn dropping_a_bone_moves_nothing_that_is_left() {
        let rig = Rig::canonical();
        let out = without(&rig, &["upper_chest"]).expect("optional bone");
        assert_eq!(out.len(), rig.len() - 1);
        for j in &out.joints {
            let before = rig.joint(&j.name).expect("kept bones keep their names");
            for k in 0..3 {
                assert!(
                    (j.rest_head[k] - before.rest_head[k]).abs() < 1e-6,
                    "{} moved",
                    j.name
                );
            }
        }
        // `neck`'s parent was `upper_chest`; it is now whatever was above it.
        let neck = out.index("neck").expect("neck");
        let parent = out.joints[neck].parent.expect("neck has a parent");
        assert_eq!(out.joints[parent].name, "chest");
    }

    /// The lookups in this module are `Rig::index` calls now, so the one thing a caller can
    /// hand in that would break them is a rig renamed *without* `Rig::reindex` — which is what
    /// a caller outside this crate editing its own clone does, since nothing makes it call it.
    /// Both entry points repair the rig they are given, and this is where that is asserted; the
    /// fixtures cannot assert it, because they all reindex themselves.
    #[test]
    fn a_target_handed_in_with_a_stale_name_index_is_still_resolved_by_name() {
        let canonical = Rig::canonical();
        // Renamed in place and deliberately *not* reindexed: the table still says `pelvis`.
        let mut stale = canonical.clone();
        for j in stale.joints.iter_mut() {
            j.name = format!("rn:{}", j.name);
        }
        assert_eq!(stale.index("rn:pelvis"), None, "the fixture is not stale");

        let mapping: BTreeMap<String, String> = canonical
            .joints
            .iter()
            .map(|j| (j.name.clone(), format!("rn:{}", j.name)))
            .collect();
        let t = TargetRig::new(
            &canonical,
            stale.clone(),
            mapping,
            FaceMap::arkit_identity(),
        )
        .expect("a renamed clone conforms");
        assert_eq!(t.bone("hand_l"), Some(canonical.idx("hand_l")));

        // `automapped` resolves names *before* `new` does, so it repairs the rig itself.
        let auto = TargetRig::automapped(&canonical, stale).expect("a renamed clone automaps");
        assert_eq!(auto.pairs().count(), canonical.len());
    }

    /// `RIG-9`, as it bears on this builder: [`build`] renames, drops and inserts bones, and
    /// repairs the rig's own name index afterwards, so a target answers `Rig::index` for the
    /// bones it actually has. Before that call the table still named the canonical bones at
    /// their canonical indices and this crate scanned `Rig::joints` to route around it.
    #[test]
    fn a_derived_rig_answers_its_name_index_for_its_own_bones() {
        let t = build(&foreign_character()).expect("conforms");
        assert_eq!(
            t.rig.index("mixamorig:Hips"),
            Some(0),
            "the renamed pelvis is reachable by its new name"
        );
        assert_eq!(
            t.rig.index("upper_chest"),
            None,
            "and a dropped bone's canonical name is not"
        );
        // Every joint, by its own name, at its own index: no entry survives from the clone.
        for (i, j) in t.rig.joints.iter().enumerate() {
            assert_eq!(t.rig.index(&j.name), Some(i), "{} is misindexed", j.name);
        }
    }
}
