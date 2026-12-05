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
}
