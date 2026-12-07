//! The conformance report (SPEC.md, "Conformance report").
//!
//! A target is checked once, at setup: required bones present, optional bones missing,
//! twist/helper bones that exist but are never driven, rest-pose deviation from the baseline
//! (Rigify) pose, the deformation channels the target declares and what
//! [`mocap_rig::deformation::channel_support`] makes of them, the five finger chains and the
//! face shapes found. A target that fails the required checks is refused by
//! [`crate::TargetRig::new`] with [`Report::describe`] as the message.
//!
//! The canonical rig owns the deformation ranges and the shape-name list, so it owns that
//! comparison; this module reports its verdict and refuses the three faults in it. A canonical
//! channel the target does not declare is **not** one of them.

use mocap_core::topology::DIGITS;
use mocap_rig::deformation::{ChannelSupport, channel_support};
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
    /// Deformation-layer channel names the target declares, in its own order.
    pub channels: Vec<String>,
    /// What those names amount to against the canonical rig's ranges and shape names
    /// ([`channel_support`]): the canonical rig owns the ranges, so it owns the comparison.
    ///
    /// The verdict is part of conformance, but only its *faults* are: a channel the canonical
    /// rig does not define, a range wider than the canonical channel's, and a `shape` channel
    /// outside the shape-name list. An **unsupported** channel — a canonical channel the target
    /// simply does not declare — is not a fault and never refuses anything, because the rig
    /// spec is explicit that a character need not implement every channel (mocap-rig/SPEC.md,
    /// "What `RIG-4` fixed"); conflating the two would refuse every character that ships fewer
    /// than all 28.
    pub channel_support: ChannelSupport,
}

impl Report {
    /// Does the target meet the required checks: every required bone mapped, five digits, and a
    /// usable deformation declaration?
    ///
    /// The channel half is [`ChannelSupport::is_conformant`], which counts only the faults — an
    /// unsupported channel is not one.
    pub fn is_conformant(&self) -> bool {
        self.missing_required.is_empty()
            && self.finger_chains.iter().all(|&c| c > 0)
            && self.channel_support.is_conformant()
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
        // The channel faults, in `channel_support`'s own words: empty when there is nothing to
        // say, so a target that declares two channels out of 28 adds no line here.
        s.push_str(&self.channel_support.describe());
        if s.is_empty() {
            let _ = writeln!(s, "conformant: no missing bones, no helper bones");
        }
        let _ = write!(
            s,
            "fingers: {:?}; channels: {} declared, {} supported, {} canonical ones unsupported; \
             face shapes: {}",
            self.finger_chains,
            self.channels.len(),
            self.channel_support.supported.len(),
            self.channel_support.unsupported.len(),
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
        .filter_map(|(c, t)| target.index(t).map(|i| (c.as_str(), i)))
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
    r.channel_support = channel_support(canonical, target);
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
        assert_eq!(r.channel_support.supported, r.channels);
        assert!(r.channel_support.unsupported.is_empty());
        assert!(r.channel_support.is_conformant());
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
            channel_support: ChannelSupport {
                unknown: vec!["stretch_tail".into()],
                ..ChannelSupport::default()
            },
        };
        let d = r.describe();
        for name in [
            "thigh_l",
            "hand_r",
            "jaw",
            "twist_forearm_l",
            "upper_arm_l",
            "ring",
            "stretch_tail",
        ] {
            assert!(d.contains(name), "{name} is not named in:\n{d}");
        }
        assert!(!r.is_conformant());
    }

    /// `RET-8`: the verdict is reported *and* consumed, so it is not a comment.
    ///
    /// The loader cannot produce this rig — `Rig::from_toml` refuses a channel wider than its
    /// bone group, and target descriptions load through the same loader — so the fixture builds
    /// it by hand. That is the case the report is the last line of defence for.
    #[test]
    fn a_channel_wider_than_the_canonical_range_is_out_of_range_and_refuses_the_target() {
        let rig = Rig::canonical();
        let target = fixture::with_channel_range(&rig, "stretch_torso", -0.3, 0.9);
        let r = conformance(&rig, &target, &automap(&rig, &target));
        assert_eq!(
            r.channel_support.out_of_range,
            [("stretch_torso".to_string(), [-0.3, 0.9])]
        );
        assert!(r.channel_support.unknown.is_empty());
        // Everything else about the character is fine; the channel alone refuses it.
        assert!(r.missing_required.is_empty(), "{:?}", r.missing_required);
        assert_eq!(r.finger_chains, [3; 5]);
        assert!(!r.is_conformant(), "{}", r.describe());
        assert!(
            r.describe().contains("stretch_torso")
                && r.describe().contains("wider than the canonical one"),
            "{}",
            r.describe()
        );
        // And the refusal is the one `TargetRig::new` hands out, with that message.
        let err = crate::TargetRig::automapped(&rig, target).expect_err("refused");
        let crate::RetargetError::NotConformant { report, .. } = &err else {
            panic!("{err:?}");
        };
        assert!(report.contains("stretch_torso"), "{report}");
    }

    /// `RET-8`: *unsupported* and *out of range* are different answers.
    ///
    /// The rig spec is explicit that a character need not implement every channel, so a target
    /// that declares two of the 28 is conformant and says nothing about the other 26. Refusing
    /// it would refuse every real character.
    #[test]
    fn a_canonical_channel_the_target_does_not_declare_is_unsupported_and_not_a_fault() {
        let rig = Rig::canonical();
        let target = fixture::with_channels(&rig, &["stretch_torso", "stretch_head"]);
        let r = conformance(&rig, &target, &automap(&rig, &target));
        assert_eq!(r.channels, ["stretch_torso", "stretch_head"]);
        assert_eq!(
            r.channel_support.supported,
            ["stretch_torso", "stretch_head"]
        );
        assert_eq!(
            r.channel_support.unsupported.len(),
            rig.channels.len() - 2,
            "{:?}",
            r.channel_support.unsupported
        );
        assert!(r.channel_support.out_of_range.is_empty());
        assert!(r.channel_support.unknown.is_empty());
        assert!(
            r.channel_support.is_conformant() && r.is_conformant(),
            "an unsupported channel is not a fault: {}",
            r.describe()
        );
        // And nothing is warned about either: the summary counts them, the faults do not.
        let d = r.describe();
        assert!(d.starts_with("conformant:"), "{d}");
        assert!(d.contains("2 supported"), "{d}");
        assert!(
            d.contains(&format!(
                "{} canonical ones unsupported",
                rig.channels.len() - 2
            )),
            "{d}"
        );
        // A narrower range is the other thing a character is free to do.
        let narrow = fixture::with_channel_range(&target, "stretch_torso", -0.1, 0.1);
        let nr = conformance(&rig, &narrow, &automap(&rig, &narrow));
        assert!(nr.channel_support.out_of_range.is_empty());
        assert!(nr.is_conformant(), "{}", nr.describe());
        crate::TargetRig::automapped(&rig, narrow).expect("a narrower channel is conformant");
    }

    /// `RET-8`, second half: the baseline this crate measures rest deviation against is the one
    /// the shipped data was extracted from, and SPEC.md says the same version.
    ///
    /// `RIG-7` found the claim had drifted to 5.2.3 — never an extraction version — in three
    /// places in `mocap-rig`; this spec said it too, at "Conformance report". The claim is
    /// compared exactly rather than by series, because the series is what let the third digit
    /// drift in the first place.
    #[test]
    fn the_rest_pose_the_report_deviates_from_is_the_version_the_spec_names() {
        let rig = Rig::canonical();
        assert_eq!(rig.rest_source, "5.2.2 LTS");
        assert_eq!(rig.baseline.blender, rig.rest_source);
        let spec = include_str!("../SPEC.md");
        assert!(
            spec.contains(&format!(
                "rest pose deviation from the baseline (Rigify, Blender {}",
                rig.rest_source
            )),
            "SPEC.md's conformance-report line must name {}",
            rig.rest_source
        );
        assert!(
            !spec.contains("Blender 5.2.3"),
            "SPEC.md still claims a Blender no shipped file was extracted from"
        );
    }

    #[test]
    fn rest_deviation_reports_the_angle_between_the_rest_frames() {
        let rig = Rig::canonical();
        let mut target = rig.clone();
        let i = target.index("upper_arm_l").expect("bone");
        let turn = mocap_core::math::Quat::from_axis_angle([0.0, 1.0, 0.0], 0.4);
        target.joints[i].rest_rotation = turn * target.joints[i].rest_rotation;
        let r = conformance(&rig, &target, &automap(&rig, &target));
        assert_eq!(r.rest_deviation.len(), 1);
        assert_eq!(r.rest_deviation[0].0, "upper_arm_l");
        assert!((r.rest_deviation[0].1 - 0.4).abs() < 1e-3, "upper_arm_l");
    }
}
