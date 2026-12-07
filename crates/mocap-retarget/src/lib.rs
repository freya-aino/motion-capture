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
//! 6. [`cleanup::cleanup`] - the target's own limits, penetration relief, contacts preserved.
//!
//! Before any of that, [`post`] runs the animation post-processing on the Canonical Rig (IK
//! re-application, temporal cleanup, deformation channels), which is done once per take rather
//! than once per character. [`Pipeline`] is the whole retarget-out path: post-processing, then
//! stages 1-6, with the [`Residual`] seam between the IK re-solve and the cleanup. [`clip`]
//! then reduces the keyframes and splits the curves into the layers the Blender writer emits.
//!
//! The learned residual itself is not implemented; its seam is [`Residual`] / [`NoResidual`],
//! and [`Pipeline<NoResidual>`] is the deterministic baseline and fallback.
//!
//! [`incoming`] is the hub's other spoke, retarget-IN: a *foreign* skeleton onto the Canonical
//! Rig, through the same description, the same stages and the same solver, with the rest
//! offsets and the proportion ratios applied the other way round.
//!
//! A target skeleton is described by [`TargetRig`], built from a canonical-to-target bone
//! [`mapping`] (auto-mapped by [`mapping::automap`]) and checked by [`conformance::conformance`].
//!
//! Index note: a target rig is a renamed, dropped-and-inserted clone of the Canonical Rig, so
//! every derivation here repairs its own name index (`Rig::reindex`, `RIG-9`) and name lookups
//! on a target are ordinary `Rig::index` calls.

pub mod align;
pub mod cleanup;
pub mod clip;
pub mod collision;
pub mod conformance;
pub mod effectors;
pub mod face;
pub mod hands;
pub mod incoming;
pub mod mapping;
pub mod post;
pub mod root;
pub mod rotation;
pub mod target;

#[cfg(test)]
mod fixture;

pub use conformance::{Report, conformance};
pub use face::{FaceMap, map_face};
pub use incoming::{IkRetargetIn, RetargetIn};
pub use mapping::automap;
pub use target::TargetRig;

use cleanup::{CleanupOptions, CleanupReport};
use mocap_core::pose::{Pose, PoseFrame};
use mocap_physics::Body;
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
    cleanup: CleanupOptions,
    /// The target's collision stand-in and its collidable link pairs, built once at setup,
    /// with the source's own stand-in alongside it: stage 6 relieves only the penetration the
    /// retarget added, so it needs to measure both sides (see [`cleanup`]).
    body: Body,
    source_body: Body,
    pairs: Vec<(usize, usize)>,
    source_pairs: Vec<(usize, usize)>,
    world: WorldPose,
    pose: Pose,
    report: SolveReport,
    cleanup_report: CleanupReport,
}

impl IkRetarget {
    pub fn new(
        canonical: Rig,
        target: TargetRig,
        options: SolveOptions,
        cleanup: CleanupOptions,
    ) -> IkRetarget {
        let solver = WholeBody::new(&target.rig);
        let body = collision::target_body(&target);
        let pairs = collision::collidable_pairs(&body);
        let source_body = collision::source_body(&canonical);
        let source_pairs = collision::collidable_pairs(&source_body);
        IkRetarget {
            world: WorldPose::new(canonical.len()),
            pose: rest_pose(&target.rig),
            canonical,
            solver,
            options,
            cleanup,
            body,
            source_body,
            pairs,
            source_pairs,
            target,
            report: SolveReport::default(),
            cleanup_report: CleanupReport::default(),
        }
    }

    /// Transfer mode: the converging effector solve.
    pub fn transfer(canonical: Rig, target: TargetRig) -> IkRetarget {
        IkRetarget::new(
            canonical,
            target,
            effectors::transfer_options(),
            cleanup::transfer_options(),
        )
    }

    /// Live mode: the same stages at the causal iteration budget.
    pub fn live(canonical: Rig, target: TargetRig) -> IkRetarget {
        IkRetarget::new(
            canonical,
            target,
            effectors::live_options(),
            cleanup::live_options(),
        )
    }

    pub fn target(&self) -> &TargetRig {
        &self.target
    }

    /// Report of the last frame's effector solve.
    pub fn report(&self) -> &SolveReport {
        &self.report
    }

    /// Report of the last frame's stage 6 (limits and cleanup).
    pub fn cleanup_report(&self) -> &CleanupReport {
        &self.cleanup_report
    }

    /// The target's collision stand-in (see [`collision`]).
    pub fn body(&self) -> &Body {
        &self.body
    }

    pub fn pairs(&self) -> &[(usize, usize)] {
        &self.pairs
    }
}

impl IkRetarget {
    /// The solve profile this retargeter was built with (`effectors::live_options` or
    /// `transfer_options`). Exposed so a caller that selected a profile can confirm which one
    /// it got rather than tracking it alongside.
    pub fn options(&self) -> &SolveOptions {
        &self.options
    }
}

impl RetargetOut for IkRetarget {
    fn retarget(&mut self, p: &PoseFrame) -> PoseFrame {
        self.retarget_with(p, |_| {})
    }
}

impl IkRetarget {
    /// [`RetargetOut::retarget`] with `residual` run where the spec puts the learned stage:
    /// after the effector re-solve and the hands, *before* stage 6, so the limit and contact
    /// cleanup has the last word on whatever the residual did.
    pub fn retarget_with(
        &mut self,
        p: &PoseFrame,
        mut residual: impl FnMut(&mut PoseFrame),
    ) -> PoseFrame {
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
        let mut out = PoseFrame {
            track_id: p.track_id,
            frame_index: p.frame_index,
            timestamp: p.timestamp,
            skeleton_id: self.target.rig.name.clone(),
            face_set: (!self.pose.face.is_empty()).then(|| self.target.face.set.clone()),
            pose: std::mem::replace(&mut self.pose, Pose::rest(0, [0.0; 3])),
            confidence: self.confidence(&p.confidence),
            contacts: root::scale_contacts(sc, &p.contacts),
        };
        // The learned residual stage sits here, between the IK re-solve and the cleanup.
        residual(&mut out);
        // 6. Limits and cleanup, against the contact track already in the target's world.
        let budget = collision::self_penetration(&self.source_body, &p.pose, &self.source_pairs);
        self.cleanup_report = cleanup::cleanup(
            &self.canonical,
            &self.target,
            &self.body,
            &self.pairs,
            &mut self.solver,
            &out.contacts,
            budget,
            &mut out.pose,
            &self.cleanup,
        );
        // Keep the solved pose as the next frame's warm start and prior.
        self.pose.clone_from(&out.pose);
        out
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

/// How many processed frames the residual gets to look back over.
pub const WINDOW: usize = 16;

/// The whole retarget-out path: post-processing on the Canonical Rig, then stages 1-6 on the
/// character, with the [`Residual`] seam in the spec's place between the IK re-solve and the
/// cleanup.
///
/// `Pipeline<NoResidual>` is the deterministic baseline and the fallback; swapping in another
/// [`Residual`] changes nothing else, which is what lets the identity and round-trip tests
/// apply to every variant.
pub struct Pipeline<R: Residual = NoResidual> {
    post: post::Post,
    ik: IkRetarget,
    residual: R,
    /// The last [`WINDOW`] *post-processed* source frames, oldest first.
    window: Vec<PoseFrame>,
    /// Style temperature the post-processing pass is run at.
    ///
    /// `post::Post::process` takes `s` per call (`DMN-11`), and [`RetargetOut::retarget`] has
    /// nowhere to carry it, so a pipeline holds the temperature a take is baked at. 1.0 is the
    /// temperature `PostOptions::style` used to default to, so a bake's output is unchanged.
    /// A caller whose `s` moves per frame calls [`Pipeline::set_style`] between frames.
    style: f32,
}

impl<R: Residual> Pipeline<R> {
    pub fn new(post: post::Post, ik: IkRetarget, residual: R) -> Pipeline<R> {
        Pipeline {
            post,
            ik,
            residual,
            window: Vec::with_capacity(WINDOW),
            style: 1.0,
        }
    }

    /// Transfer mode: the converging solves and the full post-processing pass.
    pub fn transfer(canonical: Rig, target: TargetRig, residual: R) -> Pipeline<R> {
        let post = post::Post::transfer(canonical.clone());
        Pipeline::new(post, IkRetarget::transfer(canonical, target), residual)
    }

    /// Live mode: the same stages, causal, at the smaller budgets.
    pub fn live(canonical: Rig, target: TargetRig, residual: R) -> Pipeline<R> {
        let post = post::Post::live(canonical.clone());
        Pipeline::new(post, IkRetarget::live(canonical, target), residual)
    }

    pub fn post(&self) -> &post::Post {
        &self.post
    }

    /// The style temperature the post-processing pass runs at.
    pub fn style(&self) -> f32 {
        self.style
    }

    /// Sets it, for a caller whose `s` changes between frames.
    pub fn set_style(&mut self, style: f32) {
        self.style = style;
    }

    pub fn ik(&self) -> &IkRetarget {
        &self.ik
    }

    pub fn residual(&self) -> &R {
        &self.residual
    }

    /// Start a new take: no previous frame, no contact locks, no residual window.
    pub fn reset(&mut self) {
        self.post.reset();
        self.window.clear();
    }
}

impl<R: Residual> RetargetOut for Pipeline<R> {
    fn retarget(&mut self, p: &PoseFrame) -> PoseFrame {
        let pre = self.post.process(p, self.style);
        let Pipeline {
            ik,
            residual,
            window,
            ..
        } = self;
        let out = ik.retarget_with(&pre, |f| residual.correct(window, f));
        if window.len() == WINDOW {
            window.remove(0);
        }
        window.push(pre);
        out
    }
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
        assert!(
            r.cleanup_report().is_noop(),
            "stage 6 must not touch a clean frame: {:?}",
            r.cleanup_report()
        );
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

    /// Round trip (SPEC.md, "Verification"): canonical -> a 1.2x-leg character -> canonical.
    ///
    /// The way back is just another retarget-out whose source happens to be the character: a
    /// proportioned clone meets the Canonical spec, so the hub-and-spoke rule is not bent.
    /// This is the *baseline* round trip, the one with no information loss in it; the trip
    /// through a genuinely foreign skeleton is [`incoming`]'s, and it reads 0.033 rad rather
    /// than 1e-3.
    ///
    /// Measured with stage 6's penetration relaxation off, because that step is not invertible
    /// by design: longer legs carry proportionally fatter capsules, so they genuinely overlap
    /// more than the source did, and relieving that is stage 6 doing its job rather than
    /// losing information. The next test pins what it costs.
    #[test]
    fn the_round_trip_through_a_longer_legged_character_comes_back_within_tolerance() {
        let (worst_root, worst_angle, name, relaxed) = round_trip(0);
        assert_eq!(
            relaxed, 0,
            "the relaxation must be off for this measurement"
        );
        assert!(worst_root < 1e-3, "pelvis came back {worst_root} m off");
        assert!(worst_angle < 1e-3, "{name} came back {worst_angle} rad off");
    }

    /// What the penetration relaxation costs the round trip, measured rather than assumed.
    #[test]
    fn the_penetration_relaxation_is_what_keeps_the_round_trip_from_being_exact() {
        let (worst_root, worst_angle, name, relaxed) = round_trip(4);
        assert!(relaxed > 0, "the fixture must give it something to relieve");
        // The root is untouched either way: stage 6 pins it (see `cleanup::transfer_options`).
        assert!(worst_root < 1e-3, "pelvis came back {worst_root} m off");
        // Measured: 0.065 rad on a thigh, where the two sides' capsules were pushed apart.
        assert!(worst_angle > 1e-3, "nothing moved, so the fixture is wrong");
        assert!(worst_angle < 0.08, "{name} came back {worst_angle} rad off");
    }

    /// `canonical -> 1.2x legs -> canonical` over 20 poses, with `passes` relaxation passes.
    ///
    /// Returns `(worst root error, worst joint error, that joint, relaxation passes accepted)`.
    fn round_trip(passes: usize) -> (f32, f32, String, usize) {
        let rig = Rig::canonical();
        let legs = fixture::proportioned(&rig, mocap_rig::Group::Leg, 1.2);
        let opts = cleanup::CleanupOptions {
            passes,
            ..cleanup::transfer_options()
        };
        let build = |from: &Rig, to: Rig| {
            let target = TargetRig::automapped(from, to).expect("a canonical-spec clone");
            IkRetarget::new(
                from.clone(),
                target,
                effectors::transfer_options(),
                opts.clone(),
            )
        };
        let mut there = build(&rig, legs.clone());
        let mut again = build(&legs, rig.clone());
        let mut rng = mocap_rig::testutil::Lcg(1234);
        let (mut root, mut angle, mut name, mut relaxed) = (0.0f32, 0.0f32, String::new(), 0);
        for _ in 0..20 {
            let mut input = frame();
            input.pose = mocap_rig::testutil::random_pose(&rig, &mut rng, 0.3);
            let middle = there.retarget(&input);
            relaxed += there.cleanup_report().accepted;
            let result = again.retarget(&middle);
            relaxed += again.cleanup_report().accepted;
            root = root.max(mocap_core::math::distance(
                result.pose.root_position,
                input.pose.root_position,
            ));
            for i in 0..rig.len() {
                let a = result.pose.rotations[i].angle_to(input.pose.rotations[i]);
                if a > angle {
                    angle = a;
                    name = rig.joints[i].name.clone();
                }
            }
        }
        (root, angle, name, relaxed)
    }

    #[test]
    fn no_residual_leaves_the_pipelines_output_bit_identical() {
        let rig = Rig::canonical();
        let target = || TargetRig::automapped(&rig, fixture::mixamo(&rig)).expect("conforms");
        let mut with = Pipeline::transfer(rig.clone(), target(), NoResidual);
        // The same stages with no residual seam at all, for comparison.
        let mut post = post::Post::transfer(rig.clone());
        let mut ik = IkRetarget::transfer(rig.clone(), target());
        let mut rng = mocap_rig::testutil::Lcg(99);
        for i in 0..8 {
            let mut input = frame();
            input.frame_index = i;
            input.timestamp = i as f64 / 60.0;
            input.pose = mocap_rig::testutil::random_pose(&rig, &mut rng, 0.3);
            let a = with.retarget(&input);
            let b = ik.retarget(&post.process(&input, 1.0));
            assert_eq!(a, b, "frame {i} must be bit-identical, not merely close");
        }
    }

    /// `DMN-11`: the post-processing style is per call, so a pipeline carries the temperature
    /// it bakes at. The default is 1.0 — the value `PostOptions::style` used to be constructed
    /// with — so a bake is unchanged, and `set_style(0.0)` leaves the deformation channels
    /// exactly zero.
    #[test]
    fn a_pipelines_post_processing_style_defaults_to_one_and_can_be_set() {
        let rig = Rig::canonical();
        let target = || TargetRig::automapped(&rig, rig.clone()).expect("conforms");
        let mut hot = Pipeline::transfer(rig.clone(), target(), NoResidual);
        assert_eq!(hot.style(), 1.0, "a bake's temperature must not have moved");
        let mut cold = Pipeline::transfer(rig.clone(), target(), NoResidual);
        cold.set_style(0.0);
        assert_eq!(cold.style(), 0.0);
        let mut written = 0;
        for i in 0..6u64 {
            let mut input = frame();
            input.frame_index = i;
            input.timestamp = i as f64 / 60.0;
            input.pose = Pose::rest(rig.len(), [0.0003 * i as f32, 1.0 - 0.0004 * i as f32, 0.0]);
            let a = hot.retarget(&input);
            let b = cold.retarget(&input);
            written += a.pose.channels.values().filter(|v| **v != 0.0).count();
            for (k, v) in &b.pose.channels {
                assert_eq!(*v, 0.0, "{k} at frame {i}: exactly zero at s = 0");
            }
        }
        assert!(
            written > 0,
            "nothing was ever styled, so the test proves nothing"
        );
    }

    /// A residual test double: counts its calls and records the window it was handed.
    #[derive(Default)]
    struct Counting {
        calls: usize,
        windows: Vec<usize>,
    }

    impl Residual for Counting {
        fn correct(&mut self, w: &[PoseFrame], _p: &mut PoseFrame) {
            self.calls += 1;
            self.windows.push(w.len());
        }
    }

    #[test]
    fn the_residual_runs_exactly_once_per_frame_over_a_growing_bounded_window() {
        let rig = Rig::canonical();
        let target = TargetRig::automapped(&rig, rig.clone()).expect("conforms");
        let mut p = Pipeline::live(rig.clone(), target, Counting::default());
        let frames = WINDOW + 5;
        for i in 0..frames {
            let mut input = frame();
            input.frame_index = i as u64;
            input.timestamp = i as f64 / 60.0;
            p.retarget(&input);
            assert_eq!(p.residual().calls, i + 1, "one call per frame");
        }
        // The window grows with the take and is then held at WINDOW.
        assert_eq!(&p.residual().windows[..4], &[0, 1, 2, 3]);
        assert!(
            p.residual().windows[WINDOW..].iter().all(|n| *n == WINDOW),
            "{:?}",
            p.residual().windows
        );
        p.reset();
        let mut input = frame();
        input.frame_index = 99;
        p.retarget(&input);
        assert_eq!(
            *p.residual().windows.last().expect("a call"),
            0,
            "reset starts a new take"
        );
        assert_eq!(p.residual().calls, frames + 1);
    }
}
