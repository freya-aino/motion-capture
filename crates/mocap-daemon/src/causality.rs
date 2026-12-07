//! Causality harness for Live pipelines (docs/modes.md, "Shared invariants" and
//! "Verification"): *a Live model is never allowed to depend on future context beyond its
//! declared lookahead; this is checked by a causality test (perturb frame `t + k`, output at `t`
//! must not change for `k >` lookahead)*.
//!
//! The harness is written against [`Stages`], not against one model, so every future Live
//! extraction, mapper or retargeter runs against it unchanged: give [`check`] a factory that
//! builds the stages with fresh state, a clip, and the lookahead the pipeline declares (normally
//! [`mocap_core::mode::LiveBudget::max_lookahead_frames`]).
//!
//! Method: run the clip once to get the baseline outputs, then, for each chosen index `p`, run a
//! copy of the clip with frame `p` perturbed through *freshly built* stages and compare the
//! outputs of every frame `t` with `p - t >` lookahead. A causal pipeline cannot have seen frame
//! `p` yet, so those outputs must be identical — not merely close, which is why the default
//! tolerance is exactly zero. Rotations are compared component-wise rather than through
//! [`mocap_core::math::Quat::angle_to`], whose `2·acos` of an f32 dot has a noise floor around
//! 9e-4 rad and so cannot see a small real difference at all.
//!
//! Outputs are matched by the frame they *claim* to describe (`track_id` and `frame_index`), not
//! by the call that produced them. Latency is therefore not mistaken for lookahead: a stage may
//! emit frame `t`'s pose several frames late and still pass, while a stage that emits frame
//! `t`'s pose computed from frame `t + 1` fails at `k = 1`.
//!
//! The engine feed ([`crate::pipeline::EngineOutput`]) is checked the same way and in the same
//! run, because a fixed-rate resampler is exactly the kind of stage that could smuggle in
//! lookahead: it is matched on the input frame each sample was computed from, and both the
//! samples' poses and their grid timestamps have to be identical. A resampler that interpolated
//! towards a pose it had not seen yet would fail here rather than pass quietly.
//!
//! A violation is a hard failure, never something to tune away: it means the pipeline reads the
//! future, and the smallest reproducing case is reported as such.

use crate::pipeline::Stages;
use mocap_core::pose::PoseFrame;
use mocap_core::protocol::Style;
use mocap_core::stream::Frame;
use std::collections::BTreeMap;

/// Builds the stages under test with no carried-over state. Called once per run.
pub type StagesUnderTest<'a> = dyn Fn() -> Stages + 'a;

/// Perturbs frame `index` of a copy of the clip. The change must be observable by the pipeline
/// (otherwise the test proves nothing) but need not be physically plausible.
pub type Perturb<'a> = dyn Fn(usize, &mut Frame) + 'a;

#[derive(Clone, Debug, PartialEq)]
pub struct CausalityOptions {
    /// Declared lookahead in frames. The guarantee is checked for `k > lookahead` only.
    pub lookahead: u32,
    /// Largest pose difference still counted as "unchanged". Zero (the default) demands
    /// bit-identical output, which is what causality actually implies.
    pub tolerance: f32,
    /// Clip indices to perturb; empty means every frame.
    pub perturb_at: Vec<usize>,
}

impl Default for CausalityOptions {
    fn default() -> Self {
        CausalityOptions {
            lookahead: 0,
            tolerance: 0.0,
            perturb_at: vec![],
        }
    }
}

impl CausalityOptions {
    pub fn with_lookahead(lookahead: u32) -> CausalityOptions {
        CausalityOptions {
            lookahead,
            ..Default::default()
        }
    }
}

/// One output that moved although it could not legally have seen the perturbed frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Violation {
    /// Clip index of the perturbed frame.
    pub perturbed: usize,
    /// Clip index of the input whose output changed.
    pub observed: usize,
    /// `perturbed - observed`: how far into the future the pipeline reached.
    pub k: usize,
    /// Size of the change; infinite when the output disappeared or its shape changed.
    pub delta: f32,
    /// What differed, for the report.
    pub what: String,
}

#[derive(Clone, Debug)]
pub struct CausalityReport {
    pub lookahead: u32,
    pub tolerance: f32,
    /// Poses the baseline run produced (the engine samples are counted in `comparisons`).
    pub outputs: usize,
    /// Output comparisons the harness actually made, over the poses and the engine feed both.
    /// Zero means the test proved nothing.
    pub comparisons: usize,
    pub violations: Vec<Violation>,
}

impl CausalityReport {
    pub fn holds(&self) -> bool {
        self.violations.is_empty()
    }

    /// The smallest reproducing case: the shortest reach into the future, and among those the
    /// earliest perturbation.
    pub fn smallest(&self) -> Option<&Violation> {
        self.violations
            .iter()
            .min_by_key(|v| (v.k, v.perturbed, v.observed))
    }

    /// Panics with the smallest reproducing case, or if nothing was compared at all.
    #[track_caller]
    pub fn assert_holds(&self) {
        assert!(
            self.comparisons > 0,
            "causality harness compared nothing: clip too short for lookahead {} \
             (outputs: {})",
            self.lookahead,
            self.outputs
        );
        if let Some(v) = self.smallest() {
            panic!(
                "causality violated: perturbing frame {} changed the output of frame {} \
                 ({} frames earlier, declared lookahead {}): {} differs by {} (tolerance {}); \
                 {} violation(s) in {} comparisons",
                v.perturbed,
                v.observed,
                v.k,
                self.lookahead,
                v.what,
                v.delta,
                self.tolerance,
                self.violations.len(),
                self.comparisons
            );
        }
    }
}

/// Largest absolute difference between two poses, over the root, the rotation components, the
/// face weights and the deformation channels. `f32::INFINITY` when the shapes differ.
pub fn pose_delta(a: &PoseFrame, b: &PoseFrame) -> (f32, &'static str) {
    if a.pose.rotations.len() != b.pose.rotations.len() || a.pose.face.len() != b.pose.face.len() {
        return (f32::INFINITY, "pose shape");
    }
    let mut worst = (0.0f32, "nothing");
    let mut bump = |d: f32, what: &'static str| {
        if d > worst.0 {
            worst = (d, what);
        }
    };
    for (x, y) in a.pose.root_position.iter().zip(&b.pose.root_position) {
        bump((x - y).abs(), "root position");
    }
    for (x, y) in a.pose.rotations.iter().zip(&b.pose.rotations) {
        for (u, v) in x.0.iter().zip(&y.0) {
            bump((u - v).abs(), "rotation");
        }
    }
    for (x, y) in a.pose.face.iter().zip(&b.pose.face) {
        bump((x - y).abs(), "face weight");
    }
    for k in a.pose.channels.keys().chain(b.pose.channels.keys()) {
        let x = a.pose.channels.get(k).copied().unwrap_or(0.0);
        let y = b.pose.channels.get(k).copied().unwrap_or(0.0);
        bump((x - y).abs(), "deformation channel");
    }
    if a.contacts != b.contacts {
        bump(f32::INFINITY, "contacts");
    }
    worst
}

/// What one run of the clip produced, keyed by the frame each output claims to describe.
#[derive(Default)]
struct Outputs {
    /// One pose per `(track_id, frame_index)`.
    poses: BTreeMap<(u64, u64), PoseFrame>,
    /// Engine samples in order, under the input frame they were computed from. The feed is
    /// resampled, so one frame's span may carry several samples or none at all.
    engine: BTreeMap<(u64, u64), Vec<PoseFrame>>,
}

/// Feed `clip` through freshly built stages and collect everything it emits, keyed by the frame
/// each output claims to describe: `(track_id, frame_index)`. Keying by the *reported* frame
/// rather than by the call that produced it is what makes the check correct for stages that add
/// latency: a stage may emit frame `t`'s pose late, but the content must still be frame `t`'s.
fn run(make: &StagesUnderTest, clip: &[Frame], style: &Style) -> Outputs {
    let mut stages = make();
    let mut out = Outputs::default();
    let mut samples = vec![];
    for f in clip {
        let frame = stages.extraction.process(f.clone());
        for p in stages.mapper.map(&frame, style) {
            let p = stages.retarget.retarget(p);
            stages.engine.push(p.clone(), &mut samples);
            for s in samples.drain(..) {
                out.engine
                    .entry((s.track_id, s.frame_index))
                    .or_default()
                    .push(s);
            }
            out.poses.entry((p.track_id, p.frame_index)).or_insert(p);
        }
    }
    out
}

/// Run the causality check. See the module docs for the method.
pub fn check(
    make: &StagesUnderTest,
    clip: &[Frame],
    style: &Style,
    perturb: &Perturb,
    opts: &CausalityOptions,
) -> CausalityReport {
    // Where each input frame sits in the clip, so that an output's reported `frame_index` maps
    // back to a position and `k` counts frames rather than stream indices.
    let position: BTreeMap<u64, usize> = clip
        .iter()
        .enumerate()
        .map(|(i, f)| (f.frame_index, i))
        .collect();
    let baseline = run(make, clip, style);
    let lookahead = opts.lookahead as usize;
    let indices: Vec<usize> = if opts.perturb_at.is_empty() {
        (0..clip.len()).collect()
    } else {
        opts.perturb_at.clone()
    };
    let mut report = CausalityReport {
        lookahead: opts.lookahead,
        tolerance: opts.tolerance,
        outputs: baseline.poses.len(),
        comparisons: 0,
        violations: vec![],
    };
    for &p in &indices {
        if p >= clip.len() {
            continue;
        }
        let mut perturbed_clip = clip.to_vec();
        perturb(p, &mut perturbed_clip[p]);
        if perturbed_clip[p] == clip[p] {
            // A no-op perturbation would make every comparison pass for free.
            report.violations.push(Violation {
                perturbed: p,
                observed: p,
                k: 0,
                delta: f32::INFINITY,
                what: "perturbation left the frame unchanged".into(),
            });
            continue;
        }
        let got = run(make, &perturbed_clip, style);
        for (&(track, frame_index), want) in &baseline.poses {
            // An output not traceable to an input frame cannot be placed in time; skip it
            // rather than guess (`comparisons` then shows the check covered less than it looks).
            let Some(&t) = position.get(&frame_index) else {
                continue;
            };
            if p < t + lookahead + 1 {
                continue;
            }
            let k = p - t;
            report.comparisons += 1;
            match got.poses.get(&(track, frame_index)) {
                None => report.violations.push(Violation {
                    perturbed: p,
                    observed: t,
                    k,
                    delta: f32::INFINITY,
                    what: format!("track {track} frame {frame_index} was not emitted at all"),
                }),
                Some(have) => {
                    let (delta, what) = pose_delta(want, have);
                    if delta > opts.tolerance {
                        report.violations.push(Violation {
                            perturbed: p,
                            observed: t,
                            k,
                            delta,
                            what: format!("track {track} {what}"),
                        });
                    }
                }
            }
        }
        // The engine feed, under the same rule: a sample computed from frames up to `t` cannot
        // move when a later frame does. Its grid timestamps are compared too, since a sample
        // emitted at the wrong time is as wrong as one with the wrong pose.
        for (&(track, frame_index), want) in &baseline.engine {
            let Some(&t) = position.get(&frame_index) else {
                continue;
            };
            if p < t + lookahead + 1 {
                continue;
            }
            let k = p - t;
            report.comparisons += 1;
            let mut violation = |delta: f32, what: String| {
                report.violations.push(Violation {
                    perturbed: p,
                    observed: t,
                    k,
                    delta,
                    what,
                })
            };
            match got.engine.get(&(track, frame_index)) {
                None => violation(
                    f32::INFINITY,
                    format!(
                        "track {track} engine samples for frame {frame_index} were not emitted"
                    ),
                ),
                Some(have) if have.len() != want.len() => violation(
                    f32::INFINITY,
                    format!(
                        "track {track} emitted {} engine sample(s) for frame {frame_index}, not {}",
                        have.len(),
                        want.len()
                    ),
                ),
                Some(have) => {
                    for (w, h) in want.iter().zip(have) {
                        if w.timestamp != h.timestamp {
                            violation(
                                f32::INFINITY,
                                format!("track {track} engine sample timestamp"),
                            );
                        }
                        let (delta, what) = pose_delta(w, h);
                        if delta > opts.tolerance {
                            violation(delta, format!("track {track} engine {what}"));
                        }
                    }
                }
            }
        }
    }
    report
}

/// A perturbation that always shows up in the pipeline: shift every measured body joint of every
/// subject by `amount` and rotate it about X by `amount` radians.
pub fn nudge_body(amount: f32) -> impl Fn(usize, &mut Frame) {
    move |_, frame: &mut Frame| {
        for s in &mut frame.subjects {
            if let Some(b) = &mut s.body {
                for j in &mut b.joints {
                    if let Some(p) = &mut j.position {
                        for c in p.iter_mut() {
                            *c += amount;
                        }
                    }
                    if let Some(r) = &mut j.rotation {
                        let q = mocap_core::math::Quat(*r)
                            * mocap_core::math::Quat::from_axis_angle([1.0, 0.0, 0.0], amount);
                        *r = q.0;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{CanonicalMapper, EngineResampler, Identity, Mapper, PassThrough};
    use mocap_core::stream::Subject;
    use mocap_rig::Rig;
    use mocap_rig::testutil::{Lcg, random_pose};

    /// A clip the Live solver genuinely reacts to: random but deterministic poses.
    fn clip(rig: &Rig, n: u64) -> Vec<Frame> {
        let mut rng = Lcg(0x5eed);
        (0..n)
            .map(|i| {
                let p = random_pose(rig, &mut rng, 0.5);
                let mut f = Frame::new("causality", i, i as f64 / 30.0);
                let mut s = Subject::new(1);
                s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
                f.subjects.push(s);
                f
            })
            .collect()
    }

    fn live_stages(rig: &Rig) -> Stages {
        Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(CanonicalMapper::new(rig.clone())),
            retarget: Box::new(Identity),
            engine: Box::new(EngineResampler::new(60.0)),
        }
    }

    /// Today's Live path (`CanonicalMapper` over `LiveSolver`) at the declared lookahead, and at
    /// zero lookahead, which is what the solver actually claims ("no lookahead").
    #[test]
    fn live_path_is_causal() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 24);
        let style = Style {
            s: 0.7,
            squash_stretch: true,
            ..Style::default()
        };
        for lookahead in [
            0,
            mocap_core::mode::LiveBudget::default().max_lookahead_frames,
        ] {
            let report = check(
                &|| live_stages(&rig),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions {
                    perturb_at: vec![4, 9, 17, 23],
                    ..CausalityOptions::with_lookahead(lookahead)
                },
            );
            assert!(report.comparisons > 0);
            report.assert_holds();
        }
    }

    /// Exactly the same check with `s = 0` and no squash/stretch: the stateful overlap operator
    /// is off, so this isolates the solver itself.
    #[test]
    fn live_path_is_causal_at_s_zero() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 16);
        check(
            &|| live_stages(&rig),
            &frames,
            &Style::default(),
            &nudge_body(0.1),
            &CausalityOptions::default(),
        )
        .assert_holds();
    }

    /// A stage that lags by one frame: it emits the *previous* frame's poses. That is latency,
    /// not lookahead, so it must pass. Future Live models with a frame of buffering look like
    /// this and should copy it.
    struct Lagging {
        inner: CanonicalMapper,
        held: Vec<PoseFrame>,
    }

    impl Mapper for Lagging {
        fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame> {
            let now = self.inner.map(frame, style);
            std::mem::replace(&mut self.held, now)
        }
    }

    /// A stage that peeks one frame ahead: for frame `t` it emits frame `t + 1`'s pose. This is
    /// exactly the dependency docs/modes.md forbids, and the harness must catch it at `k = 1`.
    struct OneAhead {
        inner: CanonicalMapper,
        pending: Option<Vec<PoseFrame>>,
    }

    impl Mapper for OneAhead {
        fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame> {
            let now = self.inner.map(frame, style);
            // Re-label the newest poses with the previous frame's index and time, so the output
            // attributed to frame t is computed from frame t + 1.
            let Some(previous) = self.pending.replace(now.clone()) else {
                return vec![];
            };
            now.into_iter()
                .zip(previous)
                .map(|(mut new, old)| {
                    new.frame_index = old.frame_index;
                    new.timestamp = old.timestamp;
                    new
                })
                .collect()
        }
    }

    fn with_mapper(mapper: Box<dyn Mapper>) -> Stages {
        Stages {
            extraction: Box::new(PassThrough),
            mapper,
            retarget: Box::new(Identity),
            engine: Box::new(EngineResampler::new(60.0)),
        }
    }

    #[test]
    fn a_stage_that_lags_by_a_frame_is_still_causal() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 10);
        check(
            &|| {
                with_mapper(Box::new(Lagging {
                    inner: CanonicalMapper::new(rig.clone()),
                    held: vec![],
                }))
            },
            &frames,
            &Style::default(),
            &nudge_body(0.1),
            &CausalityOptions::default(),
        )
        .assert_holds();
    }

    #[test]
    fn harness_catches_a_one_frame_peek() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 10);
        let report = check(
            &|| {
                with_mapper(Box::new(OneAhead {
                    inner: CanonicalMapper::new(rig.clone()),
                    pending: None,
                }))
            },
            &frames,
            &Style::default(),
            &nudge_body(0.2),
            &CausalityOptions::default(),
        );
        assert!(!report.holds(), "a one-frame peek must be caught");
        assert_eq!(report.smallest().expect("a violation").k, 1);
        // ...and declaring one frame of lookahead makes exactly that peek legal again.
        let declared = check(
            &|| {
                with_mapper(Box::new(OneAhead {
                    inner: CanonicalMapper::new(rig.clone()),
                    pending: None,
                }))
            },
            &frames,
            &Style::default(),
            &nudge_body(0.2),
            &CausalityOptions::with_lookahead(1),
        );
        declared.assert_holds();
    }

    /// An engine output that looks one pose ahead: it emits the newest pose under the
    /// *previous* pose's frame index and timestamp. That is the resampling mistake the gate
    /// exists to catch — a feed interpolating towards a pose it has not seen yet looks like
    /// this — and it must be caught at `k = 1` even though the mapper above it is causal.
    struct PeekingEngine {
        pending: Option<PoseFrame>,
    }

    impl crate::pipeline::EngineOutput for PeekingEngine {
        fn push(&mut self, pose: PoseFrame, out: &mut Vec<PoseFrame>) {
            if let Some(previous) = self.pending.replace(pose.clone()) {
                let mut sample = pose;
                sample.frame_index = previous.frame_index;
                sample.timestamp = previous.timestamp;
                out.push(sample);
            }
        }
    }

    #[test]
    fn harness_catches_an_engine_feed_that_looks_ahead() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 10);
        let report = check(
            &|| Stages {
                extraction: Box::new(PassThrough),
                mapper: Box::new(CanonicalMapper::new(rig.clone())),
                retarget: Box::new(Identity),
                engine: Box::new(PeekingEngine { pending: None }),
            },
            &frames,
            &Style::default(),
            &nudge_body(0.2),
            &CausalityOptions::default(),
        );
        assert!(!report.holds(), "a feed that looks ahead must be caught");
        let v = report.smallest().expect("a violation");
        assert_eq!(v.k, 1);
        assert!(v.what.contains("engine"), "{}", v.what);
    }

    #[test]
    fn a_no_op_perturbation_fails_instead_of_passing() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 6);
        let report = check(
            &|| live_stages(&rig),
            &frames,
            &Style::default(),
            &|_, _| {},
            &CausalityOptions::default(),
        );
        assert!(!report.holds());
        assert!(
            report.violations[0]
                .what
                .contains("left the frame unchanged")
        );
    }

    #[test]
    fn too_short_a_clip_is_an_error_not_a_pass() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 2);
        let report = check(
            &|| live_stages(&rig),
            &frames,
            &Style::default(),
            &nudge_body(0.1),
            &CausalityOptions::with_lookahead(4),
        );
        assert_eq!(report.comparisons, 0);
        assert!(report.holds());
        let e = std::panic::catch_unwind(|| report.assert_holds());
        assert!(e.is_err(), "assert_holds must reject an empty check");
    }

    #[test]
    fn pose_delta_sees_what_angle_to_cannot() {
        let mut a = PoseFrame {
            track_id: 1,
            frame_index: 0,
            timestamp: 0.0,
            skeleton_id: "x".into(),
            face_set: None,
            pose: mocap_core::pose::Pose::rest(2, [0.0; 3]),
            confidence: vec![],
            contacts: vec![],
        };
        let b = a.clone();
        assert_eq!(pose_delta(&a, &b).0, 0.0);
        // A difference far below `angle_to`'s ~9e-4 rad noise floor is still a difference.
        a.pose.rotations[1] = mocap_core::math::Quat([1e-6, 0.0, 0.0, 1.0]);
        assert_eq!(
            a.pose.rotations[1].angle_to(b.pose.rotations[1]),
            0.0,
            "angle_to is blind here, which is why pose_delta is component-wise"
        );
        let (d, what) = pose_delta(&a, &b);
        assert_eq!((d, what), (1e-6, "rotation"));
        a.pose.channels.insert("stretch".into(), 0.25);
        assert_eq!(pose_delta(&a, &b), (0.25, "deformation channel"));
    }
}
