//! The physics alignment stage: [`mocap_physics::align`] between the style stack and
//! post-processing, where [docs/modes.md](../../../docs/modes.md) puts it in both modes.
//!
//! This is the refinement layer [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md)
//! describes. The styled canonical solve is the reference; [`AlignedMapper`] plays it on the
//! Physical Body and hands post-processing what the body did. Each frame records how much
//! residual root wrench the body needed to follow, so a session can see how far its input is
//! from something a body could do unaided ([`AlignedMapper::report`]).
//!
//! # Off by default, and why
//!
//! [`crate::pipeline::default_stages`] does not align. A daemon opts in with
//! [`stages_aligning`], as it opts into the IK re-apply with
//! [`crate::stages::stages_reapplying_ik`] (`DMN-15`), and for two reasons rather than out of
//! caution:
//!
//! - **On a solver, Live is undecided rather than shown to fit.** `RapierBackend` aligns a
//!   second of motion in **0.79 s** of one core of a Ryzen 7 7700X since `PHY-13` posed the
//!   fingers (4.08 s before). That is real time on this machine, per performer, but
//!   [DEC-11](../../../docs/adr/dec-11-reference-machine.md) names no reference machine, so
//!   whether it fits Live's 20 % CPU budget is not a verdict anything may claim.
//! - **On `KinematicBackend` it is a stand-in.** The body cannot fall, its joints do not react
//!   on the root, and the assist figure it reports is the stand-in's (D9), not a measurement of
//!   the reference.
//!
//! A session gets alignment by being created on a daemon configured with it; there is no
//! protocol field yet, so a client cannot ask for it per session.

use crate::pipeline::Mapper;
use mocap_core::calibration::Calibration;
use mocap_core::pose::PoseFrame;
use mocap_core::protocol::Style;
use mocap_core::stream::Frame;
use mocap_physics::align::{AlignOptions, AlignReport, Aligner, body_for};
use mocap_physics::{Body, KinematicBackend, PhysicsBackend, PhysicsError};
use mocap_rig::Rig;
use std::collections::BTreeMap;

/// A physics backend chosen at run time.
pub type BoxedBackend = Box<dyn PhysicsBackend<Error = PhysicsError> + Send>;

/// Which simulator the alignment runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignBackend {
    /// `mocap_physics::KinematicBackend`: dependency-free and deterministic, and a stand-in.
    Kinematic,
    /// `mocap_physics::RapierBackend`: a real multibody solver. Needs the `rapier` feature.
    #[cfg(feature = "rapier")]
    Rapier,
}

impl AlignBackend {
    pub fn build(self, body: Body) -> BoxedBackend {
        match self {
            AlignBackend::Kinematic => Box::new(KinematicBackend::new(body, 1)),
            #[cfg(feature = "rapier")]
            AlignBackend::Rapier => Box::new(mocap_physics::RapierBackend::new(body, 1)),
        }
    }
}

/// Aligns every pose an inner mapper produces, one [`Aligner`] per track.
pub struct AlignedMapper<M: Mapper> {
    inner: M,
    body: Body,
    backend: AlignBackend,
    opts: AlignOptions,
    /// One body per performer: two tracks in one frame must not share a simulation. A track
    /// unseen for longer than [`AlignOptions::max_frame_gap`] is dropped (see `map`).
    tracks: BTreeMap<u64, Aligner<BoxedBackend>>,
    reports: BTreeMap<u64, AlignReport>,
}

impl<M: Mapper> AlignedMapper<M> {
    /// The body is built for `rig` at its own height ([`body_for`]); a rig the shipped body
    /// description does not cover, or options the aligner refuses, are refused here rather than
    /// on the first frame.
    pub fn new(
        inner: M,
        rig: &Rig,
        backend: AlignBackend,
        opts: AlignOptions,
    ) -> Result<AlignedMapper<M>, PhysicsError> {
        let body = body_for(rig)?;
        Aligner::new(backend.build(body.clone()), opts)?;
        Ok(AlignedMapper {
            inner,
            body,
            backend,
            opts,
            tracks: BTreeMap::new(),
            reports: BTreeMap::new(),
        })
    }

    /// What alignment measured on the last frame of `track_id`, or `None` if it has seen none.
    pub fn report(&self, track_id: u64) -> Option<&AlignReport> {
        self.reports.get(&track_id)
    }

    /// Frames of lookahead this stage uses. Zero: a frame reads itself and the one before it.
    pub fn lookahead(&self) -> usize {
        0
    }

    /// Forget a track: its next frame restarts the body on the reference.
    pub fn reset(&mut self, track_id: u64) {
        self.tracks.remove(&track_id);
        self.reports.remove(&track_id);
    }
}

impl<M: Mapper> Mapper for AlignedMapper<M> {
    fn set_calibration(&mut self, calibration: &Calibration) {
        self.inner.set_calibration(calibration);
    }

    fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame> {
        let poses = self.inner.map(frame, style);
        let mut out = Vec::with_capacity(poses.len());
        for reference in poses {
            let (body, backend, opts) = (&self.body, self.backend, self.opts);
            let aligner = self.tracks.entry(reference.track_id).or_insert_with(|| {
                Aligner::new(backend.build(body.clone()), opts)
                    .expect("the backend and options were accepted when the stage was built")
            });
            // A body that diverges restarts on the reference inside the aligner, so a frame is
            // never lost to it; the report says so and so does the log.
            let (pose, report) = aligner.align(&reference.pose, reference.timestamp);
            if report.diverged {
                tracing::warn!(
                    track = reference.track_id,
                    frame = reference.frame_index,
                    root_error = report.root_error,
                    "physics alignment diverged; the body restarted on the reference"
                );
            }
            self.reports.insert(reference.track_id, report);
            out.push(PoseFrame { pose, ..reference });
        }
        // Drop the tracks that have gone. A live tracker can mint a new id every time a
        // performer re-enters the frame, and every id kept a whole simulated body — on Rapier a
        // multibody world — for the rest of the session. A track unseen for longer than the
        // frame gap would restart its body on its next frame anyway, so dropping it loses only
        // its grounding offset: a performer who comes back is grounded again on arrival.
        if let Some(now) = out.iter().map(|p| p.timestamp).reduce(f64::max) {
            let horizon = now - f64::from(self.opts.max_frame_gap);
            let gone: Vec<u64> = self
                .tracks
                .iter()
                .filter(|(_, a)| a.last_timestamp().is_some_and(|t| t < horizon))
                .map(|(&id, _)| id)
                .collect();
            for id in gone {
                self.tracks.remove(&id);
                self.reports.remove(&id);
            }
        }
        out
    }
}

/// [`crate::pipeline::default_stages`] with physics alignment between the style stack and
/// post-processing.
///
/// Refused here, once, for the daemon's `rig`, rather than per session: a daemon configured
/// with a backend or options the aligner will not take fails to be configured.
pub fn stages_aligning(
    rig: &Rig,
    backend: AlignBackend,
    opts: AlignOptions,
) -> Result<std::sync::Arc<crate::pipeline::StageFactory>, PhysicsError> {
    Aligner::new(backend.build(body_for(rig)?), opts)?;
    Ok(std::sync::Arc::new(move |session, rig| {
        crate::pipeline::stages_with(
            session,
            rig,
            crate::stages::session_post_options(session.mode),
            Some((backend, opts)),
        )
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{CanonicalMapper, default_stages};
    use mocap_core::mode::Mode;
    use mocap_core::pose::Pose;
    use mocap_core::protocol::{SessionOptions, SourceSpec};
    use mocap_core::stream::Subject;

    const FPS: f64 = 30.0;

    /// One frame per entry, each subject observing its own pose.
    fn frames(rig: &Rig, n: u64, poses: impl Fn(u64) -> Vec<(u64, Pose)>) -> Vec<Frame> {
        (0..n)
            .map(|i| {
                let mut f = Frame::new("align", i, i as f64 / FPS);
                for (track, p) in poses(i) {
                    let mut s = Subject::new(track);
                    s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
                    f.subjects.push(s);
                }
                f
            })
            .collect()
    }

    fn rest(rig: &Rig) -> Pose {
        mocap_rig::kinematics::rest_pose(rig)
    }

    fn floating(rig: &Rig, i: u64) -> Pose {
        let mut p = rest(rig);
        if i > 0 {
            p.root_position[1] += 0.3;
        }
        p
    }

    fn session(mode: Mode) -> SessionOptions {
        SessionOptions {
            mode,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: Some(60.0),
            target: None,
        }
    }

    fn mapper(rig: &Rig) -> AlignedMapper<CanonicalMapper> {
        AlignedMapper::new(
            CanonicalMapper::new(rig.clone()),
            rig,
            AlignBackend::Kinematic,
            AlignOptions::default(),
        )
        .expect("the canonical rig has a body")
    }

    /// The report is per track and reaches the session: a take whose pelvis floats 0.3 m above
    /// where it began is held up by the residual wrench alone, and the stage says so — the
    /// whole body weight, frame after frame.
    #[test]
    fn a_floating_take_reports_that_it_needs_the_whole_body_weight() {
        let rig = Rig::canonical();
        let mut m = mapper(&rig);
        let style = Style::default();
        for f in frames(&rig, 60, |i| vec![(1, floating(&rig, i))]) {
            assert_eq!(m.map(&f, &style).len(), 1);
        }
        let r = m.report(1).expect("track 1 was aligned");
        assert!((r.assist_force - 1.0).abs() < 1e-3, "{r:?}");
        assert_eq!(r.contacts, 0);
        assert!(m.report(2).is_none());
    }

    /// Two performers in one frame get two bodies: one floating and one standing read their own
    /// assist, the whole weight and nothing, rather than sharing a simulation.
    #[test]
    fn two_tracks_are_aligned_on_two_bodies() {
        let rig = Rig::canonical();
        let mut m = mapper(&rig);
        let style = Style::default();
        for f in frames(&rig, 45, |i| vec![(1, floating(&rig, i)), (2, rest(&rig))]) {
            let out = m.map(&f, &style);
            assert_eq!(out.iter().map(|p| p.track_id).collect::<Vec<_>>(), [1, 2]);
        }
        let (floating, standing) = (m.report(1).unwrap(), m.report(2).unwrap());
        assert!((floating.assist_force - 1.0).abs() < 1e-3, "{floating:?}");
        assert!(standing.assist_force < 1e-3, "{standing:?}");
        m.reset(1);
        assert!(m.report(1).is_none());
    }

    /// A tracker that gives every re-entry a new id must not grow the mapper without bound:
    /// every id held a simulated body for the rest of the session. A track unseen for longer
    /// than the frame gap is dropped; one still present is kept.
    #[test]
    fn a_track_that_has_gone_is_dropped() {
        let rig = Rig::canonical();
        let mut m = mapper(&rig);
        let style = Style::default();
        // Track 1 stays throughout; every second brings a new performer id for 0.2 s.
        for f in frames(&rig, 300, |i| {
            let mut v = vec![(1, rest(&rig))];
            if i % 30 < 6 {
                v.push((100 + i / 30, rest(&rig)));
            }
            v
        }) {
            m.map(&f, &style);
            assert!(m.tracks.len() <= 2, "{} bodies held", m.tracks.len());
        }
        assert!(m.report(1).is_some(), "the track still present is kept");
        assert!(m.report(109).is_none(), "the last newcomer left 0.8 s ago");
    }

    /// The aligning factory is `default_stages` plus alignment and nothing else: the same frames
    /// come out with the same tracks and timestamps, and on a take the body cannot follow
    /// unaided they come out different — so the stage is really in the pipeline, and
    /// `default_stages` (which every other test of the shipped path drives) is not touched.
    #[test]
    fn the_aligning_factory_is_the_default_stages_plus_alignment() {
        let rig = Rig::canonical();
        let factory = stages_aligning(&rig, AlignBackend::Kinematic, AlignOptions::default())
            .expect("accepted");
        let clip = frames(&rig, 30, |i| vec![(1, floating(&rig, i))]);
        let style = Style::default();
        for mode in [Mode::Live, Mode::Transfer] {
            let opts = session(mode);
            let (mut aligned, mut plain) = (factory(&opts, &rig), default_stages(&opts, &rig));
            let mut differed = false;
            for f in &clip {
                let (a, b) = (aligned.mapper.map(f, &style), plain.mapper.map(f, &style));
                assert_eq!(a.len(), b.len());
                for (x, y) in a.iter().zip(&b) {
                    assert_eq!(
                        (x.track_id, x.frame_index, x.timestamp),
                        (y.track_id, y.frame_index, y.timestamp)
                    );
                }
                differed |= a != b;
            }
            assert!(differed, "{mode:?}: alignment never changed a frame");
        }
    }

    /// Options the aligner would refuse fail the daemon's configuration, not a session.
    #[test]
    fn options_the_aligner_refuses_fail_the_configuration() {
        let rig = Rig::canonical();
        let bad = AlignOptions {
            root_hz: 0.0,
            ..AlignOptions::default()
        };
        assert!(stages_aligning(&rig, AlignBackend::Kinematic, bad).is_err());
    }

    /// On the solver, where alignment means something: a standing take is held up with a few per
    /// cent of the body weight, which the oracle action alone could not do.
    #[cfg(feature = "rapier")]
    #[test]
    fn on_a_solver_a_standing_take_needs_little_help() {
        let rig = Rig::canonical();
        let mut m = AlignedMapper::new(
            CanonicalMapper::new(rig.clone()),
            &rig,
            AlignBackend::Rapier,
            AlignOptions::default(),
        )
        .unwrap();
        let style = Style::default();
        for f in frames(&rig, 45, |_| vec![(1, rest(&rig))]) {
            m.map(&f, &style);
        }
        let r = m.report(1).unwrap();
        assert!(r.assist_force < 0.05, "{r:?}");
        assert!(r.root_error < 5e-3, "{r:?}");
    }
}
