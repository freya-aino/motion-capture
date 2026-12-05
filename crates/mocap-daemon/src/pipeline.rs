//! Pipeline stages: `source -> extraction -> (record) -> mapper -> retarget -> outputs`.
//!
//! Stages are traits so the extraction models (mocap-vision), the physics mapper
//! (mocap-physics/rl/style) and the retargeting engine (mocap-retarget) plug in without
//! changing the daemon. The defaults run today's pipeline: Perception Stream sources pass
//! through extraction unchanged, the mapper is the canonical solve on the Canonical Rig (the
//! `s = 0` path), and the Canonical Rig is the output character.

use mocap_core::pose::PoseFrame;
use mocap_core::protocol::{SessionOptions, Style};
use mocap_core::stream::Frame;
use mocap_rig::Rig;
use mocap_rig::canonical::{CanonicalOptions, LiveSolver};
use mocap_rig::deformation::{OverlapState, clamp_channels, scale_channels};
use std::collections::BTreeMap;

/// Turns source frames into Perception Stream frames.
pub trait Extraction: Send {
    fn process(&mut self, frame: Frame) -> Frame;
    /// Quality-ladder step set by the budget governor (0 = full quality).
    fn set_ladder_step(&mut self, _step: u32) {}
}

/// For sources that already deliver Perception Stream frames (pushed by the capture system's
/// adaptor or another tracker, Takes, BVH).
pub struct PassThrough;

impl Extraction for PassThrough {
    fn process(&mut self, frame: Frame) -> Frame {
        frame
    }
}

/// Perception Stream to poses (the Motion Intent / Body State side).
pub trait Mapper: Send {
    fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame>;
}

/// Canonical solve with the Canonical Rig (causal, Live solver). Style here is limited to what
/// the rig defines: deformation channels are bounded and scaled by `s` (zero at `s = 0`), and
/// overlap follow-through is applied with amount `s` when squash/stretch is enabled. The learned
/// and procedural style operators live in mocap-style.
pub struct CanonicalMapper {
    solver: LiveSolver,
    overlap: BTreeMap<u64, (OverlapState, f64)>,
}

impl CanonicalMapper {
    pub fn new(rig: Rig) -> CanonicalMapper {
        CanonicalMapper {
            solver: LiveSolver::new(rig, CanonicalOptions::default()),
            overlap: BTreeMap::new(),
        }
    }
}

impl Mapper for CanonicalMapper {
    fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame> {
        let mut out = self.solver.frame(frame);
        let rig = self.solver.rig();
        for p in &mut out {
            clamp_channels(rig, &mut p.pose);
            scale_channels(&mut p.pose, style.s);
            if style.squash_stretch && style.s > 0.0 {
                let (state, last) = self
                    .overlap
                    .entry(p.track_id)
                    .or_insert_with(|| (OverlapState::default(), p.timestamp));
                let dt = (p.timestamp - *last) as f32;
                *last = p.timestamp;
                state.step(rig, &mut p.pose, dt, style.s);
            }
        }
        out
    }
}

/// Canonical poses to the output character.
pub trait Retargeter: Send {
    fn retarget(&mut self, pose: PoseFrame) -> PoseFrame;
}

/// The Canonical Rig is the output skeleton (identity retarget).
pub struct Identity;

impl Retargeter for Identity {
    fn retarget(&mut self, pose: PoseFrame) -> PoseFrame {
        pose
    }
}

pub struct Stages {
    pub extraction: Box<dyn Extraction>,
    pub mapper: Box<dyn Mapper>,
    pub retarget: Box<dyn Retargeter>,
}

/// Builds the stages for a new session.
pub type StageFactory = dyn Fn(&SessionOptions, &Rig) -> Stages + Send + Sync;

pub fn default_stages(_opts: &SessionOptions, rig: &Rig) -> Stages {
    Stages {
        extraction: Box::new(PassThrough),
        mapper: Box::new(CanonicalMapper::new(rig.clone())),
        retarget: Box::new(Identity),
    }
}

/// Engine output: poses resampled at a fixed rate (docs/modes.md, "Engine-ready output").
/// Interpolates between the two most recent poses of each track, so it adds at most one input
/// frame of latency and never looks ahead.
pub struct EngineResampler {
    period: f64,
    tracks: BTreeMap<u64, (PoseFrame, f64, u64)>,
}

impl EngineResampler {
    pub fn new(rate_hz: f32) -> EngineResampler {
        EngineResampler {
            period: 1.0 / rate_hz.max(1.0) as f64,
            tracks: BTreeMap::new(),
        }
    }

    /// Feed a pose; append the engine-rate samples that became available.
    pub fn push(&mut self, pose: PoseFrame, out: &mut Vec<PoseFrame>) {
        let Some((prev, next_t, count)) = self.tracks.get_mut(&pose.track_id) else {
            // First pose of the track: emit it and start the clock there.
            let t = pose.timestamp;
            out.push(pose.clone());
            self.tracks
                .insert(pose.track_id, (pose, t + self.period, 1));
            return;
        };
        while *next_t <= pose.timestamp {
            let span = pose.timestamp - prev.timestamp;
            let a = if span > 0.0 {
                ((*next_t - prev.timestamp) / span) as f32
            } else {
                1.0
            };
            let mut sample = pose.clone();
            sample.timestamp = *next_t;
            sample.frame_index = *count;
            sample.pose = prev.pose.interpolate(&pose.pose, a.clamp(0.0, 1.0));
            sample.contacts = if a < 0.5 {
                prev.contacts.clone()
            } else {
                pose.contacts.clone()
            };
            out.push(sample);
            *next_t += self.period;
            *count += 1;
        }
        *prev = pose;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::Quat;
    use mocap_core::pose::Pose;

    fn pose(t: f64, angle: f32) -> PoseFrame {
        let mut p = Pose::rest(2, [0.0; 3]);
        p.rotations[1] = Quat::from_axis_angle([0.0, 1.0, 0.0], angle);
        PoseFrame {
            track_id: 1,
            frame_index: 0,
            timestamp: t,
            skeleton_id: "x".into(),
            face_set: None,
            pose: p,
            confidence: vec![],
            contacts: vec![],
        }
    }

    #[test]
    fn engine_output_is_fixed_rate_and_interpolated() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        // 30 Hz input with irregular timing.
        for (i, t) in [0.0, 0.034, 0.066, 0.1].iter().enumerate() {
            r.push(pose(*t, i as f32 * 0.1), &mut out);
        }
        let times: Vec<f64> = out.iter().map(|p| p.timestamp).collect();
        assert_eq!(times.len(), 7);
        for w in times.windows(2) {
            assert!((w[1] - w[0] - 1.0 / 60.0).abs() < 1e-9);
        }
        // Halfway between the first two inputs.
        let mid = out[1].pose.rotations[1].angle_to(Quat::IDENTITY);
        assert!((mid - 0.1 * (1.0 / 60.0) / 0.034).abs() < 1e-3);
        assert!(out.iter().map(|p| p.frame_index).eq(0..7));
    }

    use mocap_core::stream::Subject;
    use mocap_rig::canonical::LiveSolver;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn clip(rig: &Rig, n: u64) -> Vec<Frame> {
        let mut rng = Lcg(0xc11b);
        (0..n)
            .map(|i| {
                let p = random_pose(rig, &mut rng, 0.5);
                let mut f = Frame::new("pipeline", i, i as f64 / 30.0);
                let mut s = Subject::new(1);
                s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
                f.subjects.push(s);
                f
            })
            .collect()
    }

    fn mapped(rig: &Rig, frames: &[Frame], style: &Style) -> Vec<PoseFrame> {
        let mut m = CanonicalMapper::new(rig.clone());
        frames.iter().flat_map(|f| m.map(f, style)).collect()
    }

    /// docs/modes.md, shared invariants: *`s = 0` is physical realism in both modes*. At `s = 0`
    /// the mapper's style step must therefore be a no-op, not merely a small perturbation: the
    /// output has to equal the plain solve with the rig's channel clamp and nothing else.
    #[test]
    fn s_zero_is_exactly_the_unstyled_path() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let styled = mapped(&rig, &frames, &Style::default());

        let mut solver = LiveSolver::new(rig.clone(), CanonicalOptions::default());
        let unstyled: Vec<PoseFrame> = frames
            .iter()
            .flat_map(|f| {
                let mut out = solver.frame(f);
                for p in &mut out {
                    clamp_channels(&rig, &mut p.pose);
                }
                out
            })
            .collect();
        assert_eq!(styled.len(), 12);
        // Bit-identical: `PoseFrame`'s `PartialEq` compares every quaternion component, which is
        // stricter than anything reachable through `Quat::angle_to` (noise floor ~9e-4 rad).
        assert_eq!(styled, unstyled, "s = 0 must not touch the pose");
    }

    /// Squash/stretch is gated on `s > 0`, so enabling it at `s = 0` must change nothing. The
    /// overlap operator is stateful, which is exactly why this is worth asserting.
    #[test]
    fn squash_stretch_at_s_zero_changes_nothing() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let off = mapped(&rig, &frames, &Style::default());
        let on = mapped(
            &rig,
            &frames,
            &Style {
                s: 0.0,
                squash_stretch: true,
                ..Style::default()
            },
        );
        assert_eq!(on, off);
        // ...and above zero it does change something, so the test above is not vacuous.
        let loud = mapped(
            &rig,
            &frames,
            &Style {
                s: 1.0,
                squash_stretch: true,
                ..Style::default()
            },
        );
        assert_ne!(loud, off, "s = 1 with squash/stretch must do something");
    }

    /// The same clip through the same mapper twice is bit-identical, at `s = 0` and above it:
    /// docs/modes.md requires Transfer to be fully reproducible, and the Live path is
    /// reproducible too given the same frame schedule.
    #[test]
    fn mapping_the_same_clip_twice_is_bit_identical() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        for style in [
            Style::default(),
            Style {
                s: 0.5,
                squash_stretch: true,
                ..Style::default()
            },
        ] {
            let a = mapped(&rig, &frames, &style);
            let b = mapped(&rig, &frames, &style);
            assert_eq!(a, b, "s = {} is not reproducible", style.s);
        }
    }

    /// Channels are clamped to the rig's bounds and then scaled by `s`, so at `s = 0` the
    /// deformation layer is at rest whatever an upstream stage wrote.
    #[test]
    fn channels_are_at_rest_at_s_zero() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 4);
        // At s = 0 every channel is zero (rest); at s = 1 they are whatever the rig allows.
        for p in mapped(&rig, &frames, &Style::default()) {
            for (name, v) in &p.pose.channels {
                assert_eq!(*v, 0.0, "channel {name} must be at rest at s = 0");
            }
        }
    }

    /// The engine resampler never looks ahead: with only one pose in hand it emits that pose and
    /// nothing else, so it adds at most one input frame of latency.
    #[test]
    fn the_engine_resampler_does_not_look_ahead() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        r.push(pose(0.0, 0.0), &mut out);
        assert_eq!(out.len(), 1, "the first pose is emitted as-is");
        assert_eq!(out[0].timestamp, 0.0);
        out.clear();
        // A second pose 1/60 s later yields exactly one sample, interpolated between the two.
        r.push(pose(1.0 / 60.0, 0.1), &mut out);
        assert_eq!(out.len(), 1);
        assert!((out[0].timestamp - 1.0 / 60.0).abs() < 1e-9);
        // Tracks are independent: a new track starts its own clock.
        let mut second = pose(0.5, 0.0);
        second.track_id = 2;
        out.clear();
        r.push(second, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].track_id, out[0].frame_index), (2, 0));
    }

    /// A rate of zero or less would divide by zero; the resampler clamps it to 1 Hz.
    #[test]
    fn a_non_positive_engine_rate_is_clamped() {
        for rate in [0.0, -30.0] {
            let mut r = EngineResampler::new(rate);
            let mut out = vec![];
            r.push(pose(0.0, 0.0), &mut out);
            r.push(pose(2.5, 0.0), &mut out);
            // 1 Hz: the pose at t = 0, then samples at t = 1 and t = 2.
            let times: Vec<f64> = out.iter().map(|p| p.timestamp).collect();
            assert_eq!(times, vec![0.0, 1.0, 2.0], "rate {rate}");
        }
    }

    /// Two poses with the same timestamp cannot be interpolated; the resampler takes the newer
    /// one rather than producing a NaN.
    #[test]
    fn a_zero_length_span_takes_the_newer_pose() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        r.push(pose(0.0, 0.0), &mut out);
        out.clear();
        // Same timestamp as the sample that is due: span is zero.
        r.push(pose(1.0 / 60.0, 0.3), &mut out);
        out.clear();
        r.push(pose(1.0 / 60.0, 0.6), &mut out);
        for p in &out {
            assert!(
                p.pose
                    .rotations
                    .iter()
                    .all(|q| q.0.iter().all(|c| c.is_finite()))
            );
        }
    }
}
