//! The conformance report (SPEC.md, "Conformance report").
//!
//! A target is checked once, at setup: required bones present, optional bones missing,
//! twist/helper bones that exist but are never driven, rest-pose deviation from the baseline
//! (Rigify) pose, the deformation channels the target supports, the five finger chains and the
//! face shapes found. A target that fails the required checks is refused by
//! [`crate::TargetRig::new`] with [`Report::describe`] as the message.

use crate::joint_index;
use mocap_core::topology::DIGITS;
use mocap_rig::rig::Rig;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Rest offsets below this angle (radians) are not worth reporting.
const DEVIATION_FLOOR: f32 = 1e-3;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// Canonical bones that are required and unmapped. Non-empty means refusal.
    pub missing_required: Vec<String>,
    /// Canonical bones that are optional and unmapped (upper chest, toes, eyes, jaw).
    pub missing_optional: Vec<String>,
    /// Target bones no canonical bone drives: twist, roll and tweak helpers. Warned about and
    /// never driven, since game engines do not accept them.
    pub helper_bones: Vec<String>,
    /// `(canonical bone, angle in radians)` between the canonical and target rest frames.
    pub rest_deviation: Vec<(String, f32)>,
    /// Phalanges found per digit, in `mocap_core::topology::DIGITS` order; all five must be
    /// non-zero for a five-digit hand.
    pub finger_chains: [usize; 5],
    /// Face shapes found on the target.
    pub face_shapes: Vec<String>,
    /// Deformation-layer channels the target supports.
    pub channels: Vec<String>,
}

impl Report {
    /// Does the target meet the required checks: every required bone mapped and five digits?
    pub fn is_conformant(&self) -> bool {
        self.missing_required.is_empty() && self.finger_chains.iter().all(|&c| c > 0)
    }

    /// Every failure and warning, one per line, naming the bones involved.
    pub fn describe(&self) -> String {
        let mut s = String::new();
        if !self.missing_required.is_empty() {
            let _ = writeln!(
                s,
                "missing required bones: {}",
                self.missing_required.join(", ")
            );
        }
        for (d, &c) in DIGITS.iter().zip(&self.finger_chains) {
            if c == 0 {
                let _ = writeln!(s, "missing digit: {d} (a hand must have five digits)");
            }
        }
        if !self.missing_optional.is_empty() {
            let _ = writeln!(
                s,
                "missing optional bones: {}",
                self.missing_optional.join(", ")
            );
        }
        if !self.helper_bones.is_empty() {
            let _ = writeln!(
                s,
                "helper bones present, never driven: {}",
                self.helper_bones.join(", ")
            );
        }
        for (bone, angle) in &self.rest_deviation {
            let _ = writeln!(
                s,
                "rest deviation: {bone} is {:.1} deg from the baseline rest pose",
                angle.to_degrees()
            );
        }
        if s.is_empty() {
            let _ = writeln!(s, "conformant: no missing bones, no helper bones");
        }
        let _ = write!(
            s,
            "fingers: {:?}; channels: {}; face shapes: {}",
            self.finger_chains,
            self.channels.len(),
            self.face_shapes.len()
        );
        s
    }
}

/// Check `target` against the Canonical Rig under `mapping` (canonical name -> target name).
pub fn conformance(canonical: &Rig, target: &Rig, mapping: &BTreeMap<String, String>) -> Report {
    let mut r = Report::default();
    // A mapping entry only counts if both ends exist.
    let resolved: BTreeMap<&str, usize> = mapping
        .iter()
        .filter(|(c, _)| canonical.joint(c).is_some())
        .filter_map(|(c, t)| joint_index(target, t).map(|i| (c.as_str(), i)))
        .collect();
    for j in &canonical.joints {
        if resolved.contains_key(j.name.as_str()) {
            continue;
        }
        if j.optional {
            r.missing_optional.push(j.name.clone());
        } else {
            r.missing_required.push(j.name.clone());
        }
    }
    let driven: Vec<usize> = resolved.values().copied().collect();
    r.helper_bones = target
        .joints
        .iter()
        .enumerate()
        .filter(|(i, _)| !driven.contains(i))
        .map(|(_, j)| j.name.clone())
        .collect();
    for (c, &t) in &resolved {
        let s = canonical.idx(c);
        let angle = canonical.joints[s]
            .rest_rotation
            .angle_to(target.joints[t].rest_rotation);
        if angle > DEVIATION_FLOOR {
            r.rest_deviation.push((c.to_string(), angle));
        }
    }
    r.rest_deviation
        .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (d, out) in DIGITS.iter().zip(r.finger_chains.iter_mut()) {
        // Both hands must carry the digit, so count the weaker side.
        *out = ["l", "r"]
            .iter()
            .map(|s| {
                (1..=3)
                    .filter(|i| resolved.contains_key(format!("{d}_{i}_{s}").as_str()))
                    .count()
            })
            .min()
            .unwrap_or(0);
    }
    r.channels = target.channels.iter().map(|c| c.name.clone()).collect();
    r.face_shapes = if target.face_set == mocap_core::topology::ARKIT_52 {
        mocap_core::topology::ARKIT52_NAMES
            .iter()
            .map(|s| s.to_string())
            .collect()
    } else {
        vec![]
    };
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use crate::mapping::automap;

    #[test]
    fn the_canonical_rig_against_itself_reports_nothing_and_is_conformant() {
        let rig = Rig::canonical();
        let r = conformance(&rig, &rig, &automap(&rig, &rig));
        assert!(r.missing_required.is_empty(), "{:?}", r.missing_required);
        assert!(r.missing_optional.is_empty(), "{:?}", r.missing_optional);
        assert!(r.helper_bones.is_empty(), "{:?}", r.helper_bones);
        assert!(r.rest_deviation.is_empty(), "{:?}", r.rest_deviation);
        assert_eq!(r.finger_chains, [3; 5]);
        assert_eq!(r.face_shapes.len(), 52);
        assert_eq!(
            r.channels,
            rig.channels
                .iter()
                .map(|c| c.name.clone())
                .collect::<Vec<_>>()
        );
        assert!(r.is_conformant());
        assert!(r.describe().starts_with("conformant:"), "{}", r.describe());
    }

    #[test]
    fn a_target_without_thigh_l_is_missing_a_required_bone_and_not_conformant() {
        let rig = Rig::canonical();
        let target = fixture::without(&rig, &["thigh_l"]);
        let mut m = automap(&rig, &target);
        // The topology pass would otherwise press `shin_l` into service as the thigh.
        m.retain(|c, t| c == t);
        let r = conformance(&rig, &target, &m);
        assert_eq!(r.missing_required, ["thigh_l"]);
        assert!(!r.is_conformant());
        assert!(r.describe().contains("thigh_l"), "{}", r.describe());
    }

    #[test]
    fn an_added_twist_bone_is_a_helper_and_never_appears_in_the_mapping() {
        let rig = Rig::canonical();
        let target = fixture::with_helper(&rig, "twist_forearm_l", "forearm_l");
        let m = automap(&rig, &target);
        assert!(!m.values().any(|v| v == "twist_forearm_l"));
        let r = conformance(&rig, &target, &m);
        assert_eq!(r.helper_bones, ["twist_forearm_l"]);
        assert!(r.missing_required.is_empty());
        assert!(
            r.is_conformant(),
            "a helper bone does not break conformance"
        );
        assert!(r.describe().contains("twist_forearm_l"), "{}", r.describe());
    }

    #[test]
    fn missing_optional_bones_are_listed_but_stay_conformant() {
        let rig = Rig::canonical();
        let target = fixture::without(
            &rig,
            &["upper_chest", "jaw", "eye_l", "eye_r", "toe_l", "toe_r"],
        );
        let mut m = automap(&rig, &target);
        m.retain(|c, t| c == t);
        let r = conformance(&rig, &target, &m);
        assert_eq!(
            r.missing_optional,
            ["upper_chest", "jaw", "eye_l", "eye_r", "toe_l", "toe_r"]
        );
        assert!(r.missing_required.is_empty(), "{:?}", r.missing_required);
        assert!(r.is_conformant());
    }

    #[test]
    fn a_four_digit_hand_is_not_conformant() {
        let rig = Rig::canonical();
        let target = fixture::without(&rig, &["pinky_1_l", "pinky_2_l", "pinky_3_l"]);
        let mut m = automap(&rig, &target);
        m.retain(|c, t| c == t);
        let r = conformance(&rig, &target, &m);
        assert_eq!(r.finger_chains, [3, 3, 3, 3, 0]);
        assert!(!r.is_conformant());
        assert!(r.describe().contains("pinky"), "{}", r.describe());
    }

    #[test]
    fn describe_names_every_failure_and_warning() {
        let r = Report {
            missing_required: vec!["thigh_l".into(), "hand_r".into()],
            missing_optional: vec!["jaw".into()],
            helper_bones: vec!["twist_forearm_l".into()],
            rest_deviation: vec![("upper_arm_l".into(), 0.5)],
            finger_chains: [3, 3, 3, 0, 3],
            face_shapes: vec!["jawOpen".into()],
            channels: vec!["stretch_torso".into()],
        };
        let d = r.describe();
        for name in [
            "thigh_l",
            "hand_r",
            "jaw",
            "twist_forearm_l",
            "upper_arm_l",
            "ring",
        ] {
            assert!(d.contains(name), "{name} is not named in:\n{d}");
        }
        assert!(!r.is_conformant());
    }

    #[test]
    fn rest_deviation_reports_the_angle_between_the_rest_frames() {
        let rig = Rig::canonical();
        let mut target = rig.clone();
        let i = crate::joint_index(&target, "upper_arm_l").expect("bone");
        let turn = mocap_core::math::Quat::from_axis_angle([0.0, 1.0, 0.0], 0.4);
        target.joints[i].rest_rotation = turn * target.joints[i].rest_rotation;
        let r = conformance(&rig, &target, &automap(&rig, &target));
        assert_eq!(r.rest_deviation.len(), 1);
        assert_eq!(r.rest_deviation[0].0, "upper_arm_l");
        assert!((r.rest_deviation[0].1 - 0.4).abs() < 1e-3, "upper_arm_l");
    }
}
