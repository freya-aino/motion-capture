//! The target skeleton as the retarget sees it (SPEC.md, "Rig mapping").
//!
//! [`TargetRig`] is the once-at-setup product: the target armature, the bone mapping, the rest
//! offsets, the proportion data, the deformation channels the character supports and its face
//! mapping. Everything the per-frame solve needs is precomputed here, so Live mode does no
//! name lookups.

use crate::align::{rest_alignment, source_of, target_of};
use crate::conformance::{Report, conformance};
use crate::face::FaceMap;
use crate::{RetargetError, joint_index};
use mocap_core::math::Quat;
use mocap_rig::rig::{Group, Proportions, Rig};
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
        rig: Rig,
        mapping: BTreeMap<String, String>,
        face: FaceMap,
    ) -> Result<TargetRig, RetargetError> {
        for (c, t) in &mapping {
            if canonical.joint(c).is_none() {
                return Err(RetargetError::UnknownCanonicalBone(c.clone()));
            }
            if joint_index(&rig, t).is_none() {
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
    pub fn automapped(canonical: &Rig, rig: Rig) -> Result<TargetRig, RetargetError> {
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
        self.mapping
            .get(canonical)
            .and_then(|t| joint_index(&self.rig, t))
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
    joint_index(rig, name).map_or(0.0, |i| rig.joints[i].length)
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
}
