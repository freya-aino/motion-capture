//! Rig mapping, IK and the squash/stretch deformation channel (see SPEC.md).
//!
//! The retarget runs as the ordered stages of the spec's "Solve" section. Stages 1-5 are
//! implemented here and are purely geometric:
//!
//! 1. [`rotation::transfer_rotations`] - rest-aligned rotation transfer ([`align::rest_alignment`]).
//! 2. [`root::scale_root`] - root height and translation by the leg-length ratio.
//! 3. [`effectors::resolve_effectors`] - effector re-solve with `mocap_rig::solver::WholeBody`.
//! 4. [`hands::transfer_hands`] - five-digit chains and fingertip IK.
//! 5. [`face::map_face`] - ARKit-52 weights to the target's shapes.
//!
//! Stage 6 (limit and penetration cleanup) and the learned residual stage are not implemented;
//! their seams are [`Residual`] / [`NoResidual`] and [`RetargetOut`].
//!
//! A target skeleton is described by [`TargetRig`], built from a canonical-to-target bone
//! [`mapping`] (auto-mapped by [`mapping::automap`]) and checked by [`conformance::conformance`].
//!
//! Index note: a target rig is normally a renamed skeleton, so this crate never calls
//! `Rig::index`/`Rig::idx` on a target (that lookup table belongs to the canonical names it was
//! loaded with). [`joint_index`] scans `Rig::joints` instead.

pub mod align;
pub mod conformance;
pub mod effectors;
pub mod face;
pub mod hands;
pub mod mapping;
pub mod root;
pub mod rotation;
pub mod target;

#[cfg(test)]
mod fixture;

pub use conformance::{Report, conformance};
pub use face::{FaceMap, map_face};
pub use mapping::automap;
pub use target::TargetRig;

use mocap_core::pose::{Pose, PoseFrame};
use mocap_rig::kinematics::{WorldPose, fk_into, rest_pose};
use mocap_rig::rig::Rig;
use mocap_rig::solver::{SolveOptions, SolveReport, WholeBody};

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum RetargetError {
    /// The target failed the required-bone checks of the conformance report.
    #[error("target '{target}' is not conformant:\n{report}")]
    NotConformant { target: String, report: String },
    #[error("bone '{0}' is not in the canonical rig")]
    UnknownCanonicalBone(String),
    #[error("bone '{0}' is not in the target rig")]
    UnknownTargetBone(String),
    #[error("mapping is not injective: target bone '{0}' is driven by two canonical bones")]
    NotInjective(String),
    #[error("face set '{got}' is not supported (expected '{want}')")]
    FaceSet { got: String, want: String },
    #[error("{0}")]
    Invalid(String),
}

/// Index of `name` in `rig.joints`, by scanning (see the index note in the module docs).
pub fn joint_index(rig: &Rig, name: &str) -> Option<usize> {
    rig.joints.iter().position(|j| j.name == name)
}

/// The retarget-out seam: Canonical Motion in, character pose out.
///
/// IK-only, IK + learned residual and a future full network are interchangeable behind it, so
/// the identity and round-trip tests apply to all of them.
pub trait RetargetOut {
    fn retarget(&mut self, p: &PoseFrame) -> PoseFrame;
}

/// The learned residual stage (spec, "Learned residual stage"): bounded corrections on an
/// already-retargeted frame, given the window it sits in.
pub trait Residual {
    fn correct(&mut self, w: &[PoseFrame], p: &mut PoseFrame);
}

/// The deterministic IK retarget: stages 1-5 of the spec's solve, in order.
///
/// Reusable and allocation-free per frame once warmed up, so it fits the Live budget as well as
/// Transfer; the two differ only in [`SolveOptions`] (see [`effectors::live_options`]).
pub struct IkRetarget {
    canonical: Rig,
    target: TargetRig,
    solver: WholeBody,
    options: SolveOptions,
    world: WorldPose,
    pose: Pose,
    report: SolveReport,
}

impl IkRetarget {
    pub fn new(canonical: Rig, target: TargetRig, options: SolveOptions) -> IkRetarget {
        let solver = WholeBody::new(&target.rig);
        IkRetarget {
            world: WorldPose::new(canonical.len()),
            pose: rest_pose(&target.rig),
            canonical,
            solver,
            options,
            target,
            report: SolveReport::default(),
        }
    }

    /// Transfer mode: the converging effector solve.
    pub fn transfer(canonical: Rig, target: TargetRig) -> IkRetarget {
        IkRetarget::new(canonical, target, effectors::transfer_options())
    }

    /// Live mode: the same stages at the causal iteration budget.
    pub fn live(canonical: Rig, target: TargetRig) -> IkRetarget {
        IkRetarget::new(canonical, target, effectors::live_options())
    }

    pub fn target(&self) -> &TargetRig {
        &self.target
    }

    /// Report of the last frame's effector solve.
    pub fn report(&self) -> &SolveReport {
        &self.report
    }
}

impl RetargetOut for IkRetarget {
    fn retarget(&mut self, p: &PoseFrame) -> PoseFrame {
        fk_into(&self.canonical, &p.pose, &mut self.world);
        // 1. Rotation transfer, 2. root and scale.
        rotation::transfer_from_world(
            &self.target,
            &self.world,
            p.pose.root_position,
            &mut self.pose,
        );
        root::scale_root(&self.canonical, &self.target, &p.pose, &mut self.pose);
        // 3. Effector re-solve, 4. hands.
        self.report = effectors::resolve_effectors(
            &self.canonical,
            &self.target,
            &mut self.solver,
            &self.world,
            &p.contacts,
            &mut self.pose,
            &self.options,
        );
        hands::transfer_hands(&self.canonical, &self.target, &self.world, &mut self.pose);
        // 5. Face.
        self.pose.face = map_face(&self.target.face, &p.pose.face);
        // Channels the target does not declare are simply ignored.
        self.pose.channels = p
            .pose
            .channels
            .iter()
            .filter(|(k, _)| self.target.channels.contains(*k))
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        let sc = root::root_scale(&self.canonical, &self.target);
        PoseFrame {
            track_id: p.track_id,
            frame_index: p.frame_index,
            timestamp: p.timestamp,
            skeleton_id: self.target.rig.name.clone(),
            face_set: (!self.pose.face.is_empty()).then(|| self.target.face.set.clone()),
            pose: self.pose.clone(),
            confidence: self.confidence(&p.confidence),
            contacts: root::scale_contacts(sc, &p.contacts),
        }
    }
}

impl IkRetarget {
    /// Source per-joint confidence carried onto the target's joints (1 for undriven bones).
    fn confidence(&self, src: &[f32]) -> Vec<f32> {
        if src.is_empty() {
            return vec![];
        }
        (0..self.target.len())
            .map(|t| {
                self.target
                    .source(t)
                    .and_then(|s| src.get(s).copied())
                    .unwrap_or(1.0)
            })
            .collect()
    }
}

/// The deterministic baseline: no correction at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NoResidual;

impl Residual for NoResidual {
    fn correct(&mut self, _w: &[PoseFrame], _p: &mut PoseFrame) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;

    fn frame() -> PoseFrame {
        let rig = Rig::canonical();
        let mut pose = Pose::rest(rig.len(), [0.1, 1.0, -0.2]);
        pose.rotations[3] = mocap_core::math::Quat::from_rotation_vector([0.1, 0.2, 0.3]);
        pose.face = vec![0.25; 52];
        PoseFrame {
            track_id: 7,
            frame_index: 3,
            timestamp: 0.125,
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            face_set: Some(mocap_core::topology::ARKIT_52.into()),
            pose,
            confidence: vec![],
            contacts: vec![],
        }
    }

    #[test]
    fn an_equal_proportion_target_retargets_a_frame_back_to_itself() {
        let rig = Rig::canonical();
        let target = TargetRig::automapped(&rig, fixture::mixamo(&rig)).expect("conforms");
        let mut r = IkRetarget::transfer(rig.clone(), target);
        let input = frame();
        let out = r.retarget(&input);
        assert_eq!(out.track_id, input.track_id);
        assert_eq!(out.frame_index, input.frame_index);
        assert_eq!(out.timestamp, input.timestamp);
        assert_eq!(out.skeleton_id, r.target().rig.name);
        assert_eq!(out.face_set.as_deref(), Some("arkit52"));
        assert_eq!(out.pose.face, input.pose.face, "the ARKit identity map");
        assert_eq!(out.pose.root_position, input.pose.root_position, "pelvis");
        for (s, t) in r.target().pairs() {
            let name = &rig.joints[s].name;
            assert!(
                fixture::angle_between(out.pose.rotations[t], input.pose.rotations[s]) < 1e-4,
                "{name}"
            );
        }
        assert!(r.report().position_rms < 1e-4, "residual");
    }

    #[test]
    fn unsupported_deformation_channels_are_dropped_and_confidence_is_carried_over() {
        let rig = Rig::canonical();
        let target = TargetRig::automapped(&rig, rig.clone()).expect("conforms");
        let mut r = IkRetarget::live(rig.clone(), target);
        let mut input = frame();
        input.pose.channels.insert("stretch_torso".into(), 0.4);
        input.pose.channels.insert("no_such_channel".into(), 0.9);
        input.confidence = (0..rig.len())
            .map(|i| i as f32 / rig.len() as f32)
            .collect();
        let out = r.retarget(&input);
        assert_eq!(out.pose.channels.get("stretch_torso"), Some(&0.4));
        assert_eq!(out.pose.channels.get("no_such_channel"), None);
        assert_eq!(out.confidence, input.confidence, "identity mapping");
    }

    #[test]
    fn no_residual_leaves_the_frame_bit_identical() {
        let before = frame();
        let mut after = before.clone();
        let window = [before.clone()];
        NoResidual.correct(&window, &mut after);
        assert_eq!(before, after);
        assert_eq!(
            before.pose.rotations[3].0, after.pose.rotations[3].0,
            "rotations must be bit-identical, not merely close"
        );
    }

    #[test]
    fn joint_index_finds_canonical_bones_and_rejects_unknown_ones() {
        let rig = Rig::canonical();
        assert_eq!(joint_index(&rig, "pelvis"), Some(0));
        assert_eq!(joint_index(&rig, "hand_l"), Some(rig.idx("hand_l")));
        assert_eq!(joint_index(&rig, "twist_forearm_l"), None);
    }
}
