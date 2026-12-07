//! Rollout export and the per-frame debug view (`RL-7`).
//!
//! The evaluation harness measured a rollout and threw the rollout away: [`crate::metrics`]
//! returns six numbers over a whole run, and the per-frame state the body passed through —
//! the thing a person actually wants to *look at* — reached nobody. This module is the
//! other half of that: the poses a rollout produced, as [`mocap_core::stream::Frame`]s a Take
//! can carry, and the numbers each of those frames was judged by, as [`FrameDebug`].
//!
//! **No file is written here.** `mocap-rl` does not depend on `mocap-io` and must not: a file
//! format is not this crate's business, and the one consumer that writes Takes (`mocap-cli`)
//! already has both crates. So the harness hands frames out through a [`RolloutSink`] the
//! caller supplies and the caller decides what a frame becomes — a Take record, a debug
//! dump, or nothing.
//!
//! **A sink rather than a returned `Vec`.** An inspection rollout is as long as the run: a
//! vectorised evaluation of 8 environments over a 60-second clip at 60 Hz is 28 800 frames,
//! each a 55-quaternion pose plus a world-space joint observation — tens of megabytes held
//! for the whole episode for no reason, when the consumer streams every frame straight to
//! `TakeWriter::push` and keeps none of it. The sink also lets a caller that only wants the
//! numbers skip the frame entirely ([`RolloutSink::wants_frames`]), so `evaluate` with no
//! export configured costs exactly what it cost before.
//!
//! # The debug view
//!
//! Two forms of the same records, because they answer different questions:
//!
//! - **In the Take's frame metadata**, under `rl.<env>.<name>` ([`write_debug`]). This is the
//!   primary form: one artefact, so the numbers cannot drift out of step with the poses they
//!   describe, and a reader that has the baked file has the numbers too. `mocap bake` ignores
//!   metadata, so carrying it costs the bake nothing.
//! - **As JSON** ([`debug_json`]), for reading and for diffing two runs. Rendered with the
//!   `serde_json` this crate already uses for its checkpoint headers; it is a rendering of
//!   this crate's own type, not a container format.
//!
//! Each record carries the reward's own error terms ([`crate::reward::RewardTerms`]) rather
//! than a second measurement of the same thing, for the reason `metrics` gives: a debug view
//! that disagreed with the reward would be worse than none.

use crate::episode::TerminationReason;
use crate::reward::RewardTerms;
use mocap_core::mode::Mode;
use mocap_core::pose::Pose;
use mocap_core::stream::{Frame, Subject, Value};
use mocap_rig::Rig;
use serde::{Deserialize, Serialize};

/// Metadata key prefix every debug value is written under.
pub const DEBUG_PREFIX: &str = "rl";

/// Tier recorded in an exported frame's `mode`/`tier` metadata.
///
/// A rollout is a Transfer artefact — it is file-to-file, offline and drops nothing — and the
/// tier names what produced it, as `mocap_io::bvh` names `"bvh"`.
pub const TIER: &str = "rollout";

/// Control interval an export falls back to when the one it was given is not usable: the
/// 60 Hz simulation tick of `docs/modes.md`. A Take's timestamps must strictly increase, so
/// a non-positive interval cannot be exported as given.
pub const FALLBACK_DT: f64 = 1.0 / 60.0;

/// How a rollout is identified and timed in the frames it produces.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportConfig {
    /// Session id every frame carries.
    pub session_id: String,
    /// Seconds per control step. Timestamps are `step * dt`, which is what makes them
    /// strictly increasing; a non-positive or non-finite value is replaced by
    /// [`FALLBACK_DT`].
    pub dt: f64,
}

impl ExportConfig {
    pub fn new(session_id: impl Into<String>, dt: f64) -> ExportConfig {
        ExportConfig {
            session_id: session_id.into(),
            dt,
        }
    }

    /// The usable control interval: `dt`, or [`FALLBACK_DT`] when `dt` cannot time a stream.
    pub fn interval(&self) -> f64 {
        if self.dt.is_finite() && self.dt > 0.0 {
            self.dt
        } else {
            FALLBACK_DT
        }
    }
}

impl Default for ExportConfig {
    fn default() -> ExportConfig {
        ExportConfig::new("rollout", FALLBACK_DT)
    }
}

/// What the evaluator measured about one frame, as it measured it.
///
/// Returned by `crate::metrics::Evaluator::observe`, which already computes every one of
/// these and used to discard them all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameMetrics {
    /// Mean rotation error over the actuated joints on this frame, radians.
    pub tracking_error: f32,
    /// Distance from the body's root to the reference's, metres.
    pub root_drift: f32,
    /// The reward's terms for this frame, recomputed at `s = 0` with no confidence weighting
    /// — the evaluator's own reading, not the environment's.
    pub terms: RewardTerms,
}

/// One environment on one control step: what it was judged against, and how it did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameDebug {
    /// Which environment of the vectorised batch.
    pub env: usize,
    /// Which control step of the run.
    pub step: usize,
    /// The clip frame the reference came from.
    pub reference_frame: usize,
    /// The environment's own reward for the step — the number a policy is trained on.
    /// `None` on the replay path, which has no policy and no weighted total.
    pub reward: Option<f32>,
    /// The reward's errors. On the rollout path these are the environment's own
    /// confidence-weighted terms, including the learned plausibility term; on the replay path
    /// they are the evaluator's unweighted recomputation. [`FrameDebug::terms_are_weighted`]
    /// says which.
    pub terms: RewardTerms,
    /// True when `terms` came from the environment (confidence-weighted, style-aware, with
    /// the prior) rather than from the evaluator's own `s = 0` reading.
    pub terms_are_weighted: bool,
    /// Mean rotation error over the actuated joints, radians.
    pub tracking_error: f32,
    /// Root distance to the reference, metres.
    pub root_drift: f32,
    /// Why the episode ended on this step, if it did. A terminated step has no post-step
    /// state to export, so the frame carries no subject for it — only this record.
    pub terminated: Option<TerminationReason>,
}

impl FrameDebug {
    /// Whether this step still had a body to look at. A terminated step does not: the
    /// vectorised environment has already reset past it.
    pub fn has_pose(&self) -> bool {
        self.terminated.is_none()
    }
}

/// One control step of a rollout, as the sink sees it.
pub struct RolloutStep<'a> {
    /// Control step index, from zero.
    pub step: usize,
    /// The stream frame: one subject per environment that still had a state, numbered
    /// `env + 1`, with the debug numbers in its metadata. Empty of subjects on a step where
    /// every environment terminated.
    pub frame: Frame,
    /// One record per environment, in environment order, whether or not it has a pose.
    pub debug: &'a [FrameDebug],
}

/// Where a rollout's frames go.
///
/// Implemented for any `FnMut(RolloutStep<'_>)`, so a caller that wants to push straight
/// into a writer does not need a type.
pub trait RolloutSink {
    /// Takes the step by value, so a sink that writes it on (into a `TakeWriter`, say) moves
    /// the frame rather than copying a pose per step.
    fn step(&mut self, step: RolloutStep<'_>);

    /// Whether this sink wants the stream frame built at all. A sink that only reads the
    /// debug records returns `false` and the harness skips the forward kinematics and the
    /// observation it would otherwise build per step.
    fn wants_frames(&self) -> bool {
        true
    }
}

impl<F: FnMut(RolloutStep<'_>)> RolloutSink for F {
    fn step(&mut self, step: RolloutStep<'_>) {
        self(step)
    }
}

/// A sink that wants nothing: what `evaluate` and `replay` pass, so neither pays for an
/// export nobody asked for.
#[derive(Clone, Copy, Debug, Default)]
pub struct Discard;

impl RolloutSink for Discard {
    fn step(&mut self, _: RolloutStep<'_>) {}

    fn wants_frames(&self) -> bool {
        false
    }
}

/// Collects every record, for a caller that wants the numbers and not the poses.
///
/// This is the one place a `Vec` is the right answer: a debug record is 15 scalars, so a long
/// run costs kilobytes rather than the tens of megabytes the poses would.
#[derive(Clone, Debug, Default)]
pub struct DebugRecorder {
    records: Vec<FrameDebug>,
}

impl DebugRecorder {
    pub fn new() -> DebugRecorder {
        DebugRecorder::default()
    }

    pub fn records(&self) -> &[FrameDebug] {
        &self.records
    }

    pub fn into_records(self) -> Vec<FrameDebug> {
        self.records
    }
}

impl RolloutSink for DebugRecorder {
    fn step(&mut self, step: RolloutStep<'_>) {
        self.records.extend_from_slice(step.debug);
    }

    fn wants_frames(&self) -> bool {
        false
    }
}

/// The stream frame for one control step.
///
/// `poses` is the achieved pose of every environment that has one, paired with its index;
/// each becomes a subject with `track_id = env + 1` carrying a world-space canonical body
/// observation, which is the form the Take import and the bake both read. `debug` is written
/// into the frame's metadata by [`write_debug`].
pub fn step_frame(
    cfg: &ExportConfig,
    rig: &Rig,
    step: usize,
    poses: &[(usize, Pose)],
    debug: &[FrameDebug],
) -> Frame {
    let mut frame = Frame::new(
        cfg.session_id.clone(),
        step as u64,
        step as f64 * cfg.interval(),
    );
    frame.set_mode(Mode::Transfer, TIER);
    for (env, pose) in poses {
        let mut subject = Subject::new(*env as u64 + 1);
        subject.body = Some(mocap_rig::canonical::observe(rig, pose, true));
        frame.subjects.push(subject);
    }
    write_debug(&mut frame, step, debug);
    frame
}

/// Writes the debug records into a frame's metadata, under `rl.step` and `rl.<env>.<name>`.
///
/// Always keyed by environment, with no special case for a single one: a reader does not have
/// to know how wide the batch was to know what it is looking at.
pub fn write_debug(frame: &mut Frame, step: usize, debug: &[FrameDebug]) {
    let m = &mut frame.metadata;
    m.insert(format!("{DEBUG_PREFIX}.step"), Value::Int(step as i64));
    for d in debug {
        let key = |name: &str| format!("{DEBUG_PREFIX}.{}.{name}", d.env);
        let mut f = |name: &str, v: f32| {
            m.insert(key(name), Value::Float(v as f64));
        };
        f("rotation", d.terms.rotation);
        f("position", d.terms.position);
        f("velocity", d.terms.velocity);
        f("effector", d.terms.effector);
        f("root", d.terms.root);
        f("energy", d.terms.energy);
        f("action_rate", d.terms.action_rate);
        f("limit", d.terms.limit);
        f("prior", d.terms.prior);
        f("tracking_error", d.tracking_error);
        f("root_drift", d.root_drift);
        if let Some(r) = d.reward {
            f("reward", r);
        }
        m.insert(key("reference_frame"), Value::Int(d.reference_frame as i64));
        m.insert(key("terms_are_weighted"), Value::Bool(d.terms_are_weighted));
        if let Some(reason) = d.terminated {
            m.insert(key("terminated"), Value::Text(reason.name().into()));
        }
    }
}

/// The records as JSON, one array of objects.
///
/// For reading and for diffing two runs; the authoritative copy travels in the Take's frame
/// metadata, which cannot come apart from the poses it describes.
pub fn debug_json(records: &[FrameDebug]) -> String {
    // A slice of a type whose every field is a scalar: `serde_json` cannot fail on it, and a
    // caller should not have to handle an error that cannot happen.
    serde_json::to_string_pretty(records).unwrap_or_else(|_| "[]".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::stream::keys;

    fn record(env: usize, step: usize) -> FrameDebug {
        FrameDebug {
            env,
            step,
            reference_frame: step + 1,
            reward: Some(0.5),
            terms: RewardTerms {
                rotation: 0.25,
                ..RewardTerms::default()
            },
            terms_are_weighted: true,
            tracking_error: 0.25,
            root_drift: 0.0125,
            terminated: None,
        }
    }

    #[test]
    fn an_exported_frame_is_a_transfer_frame_with_one_subject_per_environment() {
        let rig = Rig::canonical();
        let pose = mocap_rig::rest_pose(&rig);
        let debug = [record(0, 3), record(1, 3)];
        let f = step_frame(
            &ExportConfig::new("run", 1.0 / 30.0),
            &rig,
            3,
            &[(0, pose.clone()), (1, pose)],
            &debug,
        );
        assert_eq!(f.session_id, "run");
        assert_eq!(f.frame_index, 3);
        assert!((f.timestamp - 0.1).abs() < 1e-12, "{}", f.timestamp);
        assert_eq!(f.mode(), Some(Mode::Transfer));
        assert_eq!(f.metadata[keys::TIER], Value::Text(TIER.into()));
        assert_eq!(
            f.subjects.iter().map(|s| s.track_id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(f.subjects.iter().all(|s| s.body.is_some()));
        // The frame a Take will accept, by `mocap-core`'s own rules.
        assert_eq!(mocap_core::validate::validate_frame(&f, None), Ok(()));
        assert_eq!(f.metadata["rl.step"], Value::Int(3));
        assert_eq!(f.metadata["rl.0.rotation"], Value::Float(0.25));
        assert_eq!(f.metadata["rl.1.reference_frame"], Value::Int(4));
        assert_eq!(f.metadata["rl.1.terms_are_weighted"], Value::Bool(true));
        assert!(!f.metadata.contains_key("rl.0.terminated"));
    }

    #[test]
    fn timestamps_strictly_increase_even_when_the_interval_is_unusable() {
        let rig = Rig::canonical();
        for dt in [0.0, -1.0, f64::NAN] {
            let cfg = ExportConfig::new("run", dt);
            assert_eq!(cfg.interval(), FALLBACK_DT);
            let a = step_frame(&cfg, &rig, 0, &[], &[]);
            let b = step_frame(&cfg, &rig, 1, &[], &[]);
            assert!(b.timestamp > a.timestamp, "dt = {dt}");
            assert_eq!(
                mocap_core::validate::validate_frame(&b, Some(a.timestamp)),
                Ok(())
            );
        }
    }

    #[test]
    fn a_terminated_step_records_its_reason_and_carries_no_subject() {
        let rig = Rig::canonical();
        let mut d = record(0, 7);
        d.terminated = Some(TerminationReason::TrackingError);
        assert!(!d.has_pose());
        let f = step_frame(&ExportConfig::default(), &rig, 7, &[], &[d]);
        assert!(f.subjects.is_empty());
        assert_eq!(
            f.metadata["rl.0.terminated"],
            Value::Text("tracking_error".into())
        );
    }

    #[test]
    fn the_records_render_as_json_and_read_back() {
        let records = vec![record(0, 0), record(0, 1)];
        let json = debug_json(&records);
        assert!(json.contains("\"tracking_error\""), "{json}");
        let back: Vec<FrameDebug> = serde_json::from_str(&json).expect("round trip");
        assert_eq!(back, records);
    }

    #[test]
    fn a_discarding_sink_wants_no_frames_and_a_recorder_keeps_every_record() {
        assert!(!Discard.wants_frames());
        let mut r = DebugRecorder::new();
        assert!(!r.wants_frames());
        let debug = [record(0, 0)];
        r.step(RolloutStep {
            step: 0,
            frame: Frame::new("x", 0, 0.0),
            debug: &debug,
        });
        assert_eq!(r.records(), &debug);
    }
}
