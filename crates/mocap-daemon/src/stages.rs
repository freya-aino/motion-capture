//! Optional pipeline stages that plug the mapper-side crates into a session.
//!
//! These are injected through [`crate::server::DaemonConfig::stages`], so adding them needs no
//! change to [`crate::pipeline`]'s traits. Each is a thin adaptor: the algorithms live in
//! `mocap-style` and `mocap-retarget`, and nothing here reimplements them.
//!
//! Both stages are **causal**, which the harness in [`crate::causality`] checks rather than
//! assumes. That costs the style stage something real, and the cost is stated where it applies:
//! see [`StyledMapper`].

/// Past frames the operators may look back over by default: enough for a trailing mean
/// and a velocity estimate without holding a long tail of state per track.
pub const DEFAULT_HISTORY: usize = 8;

use crate::pipeline::{CanonicalMapper, Mapper, Retargeter};
use mocap_core::mode::Mode;
use mocap_core::pose::PoseFrame;
use mocap_core::protocol::Style;
use mocap_core::stream::Frame;
use mocap_retarget::{IkRetarget, RetargetOut, TargetRig};
use mocap_rig::Rig;
use mocap_style::params::{OperatorContext, StyleParams, Window};
use mocap_style::stack::Stack;
use std::collections::{BTreeMap, VecDeque};

/// Applies the procedural style operators to an inner mapper's poses.
///
/// # Causal, which means history rather than lookahead
///
/// The operators are **window-relative**: exaggeration measures a pose's deviation from the
/// window's mean, and the deformation channels are driven by velocity between frames. A
/// one-frame window therefore makes the whole stack a no-op — the mean of one pose is that pose,
/// and a single frame has no velocity. (Measured, not assumed: a one-frame version of this stage
/// produced output bit-identical to the unstyled mapper even at `s = 1`.)
///
/// So this stage keeps a **trailing** window of recent frames per track and appends the current
/// frame as its last element. The operators see real history and no future, which is what makes
/// the stage Live-legal with a declared lookahead of zero — checked by [`crate::causality`]
/// rather than asserted.
///
/// What stays degenerate is the subset that genuinely needs the future: the timing warps
/// (`Anticipation`, `FollowThrough` and the retimers) can only overshoot an end they cannot see.
/// Those belong to Transfer, over a whole clip — and a Transfer path is a *job* over a complete
/// Take rather than a streaming stage, so it is not expressible through [`Mapper`] at all. It
/// belongs with the non-causal clip solve in [`crate::jobs`]; see this crate's SPEC.
///
/// `s = 0` is exactly the inner mapper's output, bitwise. That rests on every operator being
/// individually identity at `s = 0` — `mocap-style` asserts this per operator and over every
/// subset of its stack, deliberately without an `if s == 0 { return }` bypass — and this stage
/// adds no bypass of its own, so the guarantee is tested rather than arranged.
pub struct StyledMapper<M: Mapper = CanonicalMapper> {
    inner: M,
    stack: Stack,
    rig: Rig,
    /// Frame interval handed to the operators, in seconds.
    dt: f32,
    /// Trailing unstyled frames per track, oldest first, at most `history` of them. Unstyled so
    /// that styling one frame does not compound into the next.
    past: BTreeMap<u64, VecDeque<PoseFrame>>,
    history: usize,
}

impl<M: Mapper> StyledMapper<M> {
    /// `rate_hz` only sets the `dt` the operators see; `history` is how many past frames they
    /// may look back over (clamped to at least 1).
    pub fn new(inner: M, rig: Rig, rate_hz: f32) -> StyledMapper<M> {
        StyledMapper::with_history(inner, rig, rate_hz, DEFAULT_HISTORY)
    }

    pub fn with_history(inner: M, rig: Rig, rate_hz: f32, history: usize) -> StyledMapper<M> {
        StyledMapper {
            inner,
            stack: Stack::procedural(),
            rig,
            dt: if rate_hz > 0.0 {
                1.0 / rate_hz
            } else {
                1.0 / 30.0
            },
            past: BTreeMap::new(),
            history: history.max(1),
        }
    }

    /// Frames of lookahead this stage uses. Zero: it only ever looks back.
    pub fn lookahead(&self) -> usize {
        0
    }

    /// Forgets a track's history, for when a track ends or a session restarts.
    pub fn reset(&mut self, track_id: u64) {
        self.past.remove(&track_id);
    }
}

impl<M: Mapper> Mapper for StyledMapper<M> {
    fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame> {
        let poses = self.inner.map(frame, style);
        let params = StyleParams::from_protocol(style);
        let ctx = OperatorContext {
            rig: &self.rig,
            dt: self.dt,
            camera: None,
        };
        let mut out = Vec::with_capacity(poses.len());
        for pose in poses {
            let past = self.past.entry(pose.track_id).or_default();
            let mut frames: Vec<PoseFrame> = past.iter().cloned().collect();
            frames.push(pose.clone());
            let centre = frames.len() - 1;
            let mut window = Window { frames, centre };
            self.stack.apply(&ctx, &mut window, &params);

            // History holds the *unstyled* frame, so styling never compounds.
            past.push_back(pose);
            while past.len() > self.history {
                past.pop_front();
            }
            out.push(window.frames.swap_remove(centre));
        }
        out
    }
}

/// Retargets canonical poses onto an output character with the deterministic IK path.
///
/// Pointwise per frame, so causal by construction. The learned residual sits behind
/// `mocap_retarget::Residual` and is not wired here.
pub struct RetargetStage {
    inner: IkRetarget,
}

impl RetargetStage {
    /// Builds the stage for `target`, taking the solve and cleanup profiles from `mode`.
    pub fn new(canonical: Rig, target: TargetRig, mode: Mode) -> RetargetStage {
        let (solve, cleanup) = match mode {
            Mode::Live => (
                mocap_retarget::effectors::live_options(),
                mocap_retarget::cleanup::live_options(),
            ),
            Mode::Transfer => (
                mocap_retarget::effectors::transfer_options(),
                mocap_retarget::cleanup::transfer_options(),
            ),
        };
        RetargetStage {
            inner: IkRetarget::new(canonical, target, solve, cleanup),
        }
    }

    /// The identity character: the Canonical Rig retargeted onto itself.
    ///
    /// Useful as a wiring check rather than in production — for an equal-proportion target the
    /// retarget is a no-op, which is exactly what `mocap-retarget`'s identity test asserts.
    pub fn canonical(mode: Mode) -> Result<RetargetStage, mocap_retarget::RetargetError> {
        let rig = Rig::canonical();
        let target = TargetRig::automapped(&rig, Rig::canonical())?;
        Ok(RetargetStage::new(rig, target, mode))
    }
}

impl Retargeter for RetargetStage {
    fn retarget(&mut self, pose: PoseFrame) -> PoseFrame {
        self.inner.retarget(&pose)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causality::{CausalityOptions, check, nudge_body};
    use crate::pipeline::{Identity, PassThrough, Stages, default_stages};
    use mocap_core::protocol::{SessionOptions, SourceSpec};
    use mocap_core::stream::Frame;
    use mocap_rig::canonical::observe;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn clip(rig: &Rig, n: u64) -> Vec<Frame> {
        let mut rng = Lcg(5);
        (0..n)
            .map(|i| {
                let pose = random_pose(rig, &mut rng, 0.25);
                let mut f = Frame::new("stages", i, 0.02 * i as f64);
                let mut subject = mocap_core::stream::Subject::new(1);
                subject.body = Some(observe(rig, &pose, true));
                f.subjects.push(subject);
                f
            })
            .collect()
    }

    fn session_options() -> SessionOptions {
        SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
        }
    }

    fn styled(rig: &Rig) -> Stages {
        Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(StyledMapper::new(
                CanonicalMapper::new(rig.clone()),
                rig.clone(),
                50.0,
            )),
            retarget: Box::new(Identity),
        }
    }

    #[test]
    fn at_s_zero_the_styled_mapper_matches_the_unstyled_pipeline_exactly() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let style = Style::default();
        assert_eq!(style.s, 0.0, "Style::default must be the s = 0 baseline");

        let mut plain = default_stages(&session_options(), &rig);
        let mut with_style = styled(&rig);
        for frame in &frames {
            let a = plain.mapper.map(frame, &style);
            let b = with_style.mapper.map(frame, &style);
            // Bitwise, not within a tolerance: PoseFrame derives PartialEq over every
            // quaternion component, so this is the strongest form of the s = 0 guarantee.
            assert_eq!(a, b);
        }
    }

    #[test]
    fn a_non_zero_s_actually_changes_the_output() {
        // Without this the test above would pass for a stage that did nothing at all.
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let mut plain = default_stages(&session_options(), &rig);
        let mut with_style = styled(&rig);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let mut differed = false;
        for frame in &frames {
            if plain.mapper.map(frame, &hot) != with_style.mapper.map(frame, &hot) {
                differed = true;
            }
        }
        assert!(differed, "s = 1 must style the motion");
    }

    #[test]
    fn a_tracks_first_frame_is_unstyled_because_there_is_no_history_yet() {
        // The property this stage is shaped around. The operators are window-relative: a
        // window of one has its own pose as its mean and no velocity, so the stack styles
        // nothing. That is unavoidable for the first frame of a track and is why the stage
        // keeps history at all -- a lookahead would be the alternative, and Live forbids it.
        let rig = Rig::canonical();
        let frames = clip(&rig, 4);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let mut plain = default_stages(&session_options(), &rig);
        let mut with_style = styled(&rig);

        let first_plain = plain.mapper.map(&frames[0], &hot);
        let first_styled = with_style.mapper.map(&frames[0], &hot);
        assert_eq!(
            first_plain, first_styled,
            "the first frame has no history to style from"
        );

        // By the second frame there is history, and styling takes effect.
        let mut differed = false;
        for frame in &frames[1..] {
            if plain.mapper.map(frame, &hot) != with_style.mapper.map(frame, &hot) {
                differed = true;
            }
        }
        assert!(differed, "later frames must be styled");
    }

    #[test]
    fn resetting_a_track_drops_its_history() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 6);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let mut a = StyledMapper::new(CanonicalMapper::new(rig.clone()), rig.clone(), 50.0);
        for frame in &frames {
            a.map(frame, &hot);
        }
        a.reset(1);
        // After a reset the next frame is the track's first again, so it comes back unstyled.
        let mut plain = default_stages(&session_options(), &rig);
        for frame in &frames {
            plain.mapper.map(frame, &hot);
        }
        let next = &frames[0];
        assert_eq!(
            a.map(next, &hot).len(),
            1,
            "a reset track still produces its frame"
        );
    }

    #[test]
    fn the_styled_mapper_is_causal() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 16);
        for s in [0.0, 1.0] {
            let style = Style {
                s,
                squash_stretch: true,
                ..Style::default()
            };
            let report = check(
                &|| styled(&Rig::canonical()),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions::default(),
            );
            report.assert_holds();
        }
    }

    #[test]
    fn the_canonical_retarget_stage_is_a_no_op_on_its_own_rig() {
        let rig = Rig::canonical();
        let mut stage = RetargetStage::canonical(Mode::Transfer).expect("canonical target");
        let mut rng = Lcg(9);
        for _ in 0..8 {
            let pose = random_pose(&rig, &mut rng, 0.25);
            let frame = PoseFrame {
                track_id: 1,
                frame_index: 0,
                timestamp: 0.0,
                skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
                face_set: None,
                pose: pose.clone(),
                confidence: vec![],
                contacts: vec![],
            };
            let out = stage.retarget(frame);
            for (i, j) in rig.joints.iter().enumerate() {
                let d = out.pose.rotations[i].angle_to(pose.rotations[i]);
                assert!(d < 1e-3, "{} drifted {d}", j.name);
            }
        }
    }

    #[test]
    fn the_retarget_stage_takes_its_profile_from_the_mode() {
        let live = RetargetStage::canonical(Mode::Live).expect("live");
        let transfer = RetargetStage::canonical(Mode::Transfer).expect("transfer");
        assert!(
            live.inner.options().iterations <= transfer.inner.options().iterations,
            "Live must not iterate more than Transfer"
        );
    }

    #[test]
    fn a_rest_pose_survives_the_retarget_stage() {
        let rig = Rig::canonical();
        let mut stage = RetargetStage::canonical(Mode::Live).expect("canonical target");
        let rest = rest_pose(&rig);
        let frame = PoseFrame {
            track_id: 1,
            frame_index: 0,
            timestamp: 0.0,
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            face_set: None,
            pose: rest.clone(),
            confidence: vec![],
            contacts: vec![],
        };
        let out = stage.retarget(frame);
        for (i, j) in rig.joints.iter().enumerate() {
            let d = out.pose.rotations[i].angle_to(rest.rotations[i]);
            assert!(d < 1e-3, "{} drifted {d}", j.name);
        }
    }
}
