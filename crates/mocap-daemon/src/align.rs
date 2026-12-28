//! The physics alignment stage: [`mocap_physics::align`] between the style stack and
//! post-processing, where [docs/modes.md](../../../docs/modes.md) puts it in both modes.
//!
//! This is the refinement layer [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md)
//! describes. The styled canonical solve is the reference; [`AlignedMapper`] plays it on the
//! Physical Body and hands post-processing what the body did. Each frame records how much
//! residual root wrench the body needed to follow, so a session can see how far its input is
//! from something a body could do unaided: a client reads it as [`Event::Assist`] on
//! [`StreamKind::Assist`] (`DMN-21`), and in process it is [`AlignedMapper::report`].
//!
//! # Asking for it
//!
//! A session asks with `SessionOptions::align` (`DMN-21`), gated on
//! [`capability::SESSION_ALIGN`]; a daemon can be given a default for sessions that do not ask
//! (`DaemonConfig::align`, which is what `mocap serve --align` sets). Either way it is the
//! shipped stage factory that aligns, [`crate::pipeline::default_stages`] reading the session's
//! options, so there is one mapper and not an aligning copy of it. `SessionInfo::align` says
//! what a session actually aligns on, read off its mapper, and a session whose stages would not
//! do what it asked is refused rather than run unaligned.
//!
//! # The body, for a client that wants to see it
//!
//! While a session aligns, its Physical Body exists, and a subscriber of [`StreamKind::Body`]
//! is sent it (`ADD-2`): one [`Event::Body`] per track per frame, every link's collision shape
//! posed in world space by [`track_body`], with the contact pads and the ground contacts. It is
//! the body the simulation holds, read after the frame's last step — not the pose the session
//! publishes, which goes on through post-processing and retarget-out. Nothing is posed unless
//! someone is subscribed ([`Mapper::capture_bodies`]), and a session that does not align has no
//! body, so subscribing to the stream there is refused rather than answered with silence.
//!
//! [`Event::Body`]: mocap_core::protocol::Event::Body
//! [`StreamKind::Body`]: mocap_core::protocol::StreamKind::Body
//! [`Event::Assist`]: mocap_core::protocol::Event::Assist
//! [`StreamKind::Assist`]: mocap_core::protocol::StreamKind::Assist
//! [`capability::SESSION_ALIGN`]: mocap_core::protocol::capability::SESSION_ALIGN
//!
//! # Off by default, and why
//!
//! Without a request or a daemon default, nothing aligns, for two reasons rather than out of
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

use crate::pipeline::Mapper;
use mocap_core::calibration::Calibration;
use mocap_core::pose::PoseFrame;
use mocap_core::protocol::{
    AlignSimulator, BodyContact, BodyPad, BodyShape, Style, TrackAssist, TrackBody,
};
use mocap_core::stream::Frame;
use mocap_physics::align::{AlignOptions, AlignReport, Aligner, body_for};
use mocap_physics::{Body, KinematicBackend, PhysicsBackend, PhysicsError, Shape};
use mocap_rig::Rig;
use std::collections::BTreeMap;

/// The most per-frame figures an undrained [`AlignedMapper`] keeps. A session drains every
/// frame, so it never comes near this.
pub const MAX_PENDING: usize = 4096;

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
    /// The backend a protocol request names, or why this build cannot honour it.
    pub fn from_request(simulator: AlignSimulator) -> Result<AlignBackend, String> {
        match simulator {
            AlignSimulator::Kinematic => Ok(AlignBackend::Kinematic),
            #[cfg(feature = "rapier")]
            AlignSimulator::Rapier => Ok(AlignBackend::Rapier),
            #[cfg(not(feature = "rapier"))]
            AlignSimulator::Rapier => Err("physics alignment on Rapier was asked for, and this \
                 daemon was built without the `rapier` feature (it does not advertise \
                 `align_rapier`)"
                .into()),
        }
    }

    /// The protocol's name for this backend.
    pub fn simulator(self) -> AlignSimulator {
        match self {
            AlignBackend::Kinematic => AlignSimulator::Kinematic,
            #[cfg(feature = "rapier")]
            AlignBackend::Rapier => AlignSimulator::Rapier,
        }
    }

    pub fn build(self, body: Body) -> BoxedBackend {
        match self {
            AlignBackend::Kinematic => Box::new(KinematicBackend::new(body, 1)),
            #[cfg(feature = "rapier")]
            AlignBackend::Rapier => Box::new(mocap_physics::RapierBackend::new(body, 1)),
        }
    }
}

/// The body `backend` holds in environment 0, as the protocol carries it (`ADD-2`): every
/// link's collision shape posed in world space, the contact pads, and the contacts of the last
/// step.
///
/// This is the one place a link's frame conventions are resolved for a client — a capsule from
/// the bone's head along its local +Y, a box and a sphere on the link's centre of mass, as
/// [`mocap_physics::Shape`] defines them — so that no client mirrors them.
pub fn track_body<B: PhysicsBackend>(
    backend: &B,
    track_id: u64,
    frame_index: u64,
    timestamp: f64,
) -> TrackBody {
    let body = backend.body();
    let w = backend.state(0).world(body);
    let mut links = Vec::with_capacity(body.links.len());
    let mut pads = Vec::new();
    for (i, l) in body.links.iter().enumerate() {
        links.push(match l.shape {
            Shape::Capsule { radius, length } => BodyShape::Capsule {
                a: w.heads[l.joint],
                b: w.point(l.joint, [0.0, length, 0.0]),
                radius,
            },
            Shape::Box { half } => BodyShape::Box {
                centre: w.point(l.joint, l.com_local),
                rotation: w.rotations[l.joint],
                half,
            },
            Shape::Sphere { radius } => BodyShape::Sphere {
                centre: w.point(l.joint, l.com_local),
                radius,
            },
        });
        for &(centre, radius) in &l.pads {
            pads.push(BodyPad {
                link: i as u32,
                centre: w.point(l.joint, centre),
                radius,
            });
        }
    }
    let contacts = backend
        .contacts(0)
        .iter()
        .map(|c| BodyContact {
            link: c.link as u32,
            position: c.position,
            normal: c.normal,
            force: c.force,
            depth: c.depth,
        })
        .collect();
    TrackBody {
        track_id,
        frame_index,
        timestamp,
        links,
        pads,
        contacts,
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
    /// Every frame's figures since the session last drained them ([`Mapper::drain_assists`]),
    /// at most [`MAX_PENDING`]: a mapper used outside a session, which nobody drains, keeps the
    /// newest rather than growing for ever.
    pending: Vec<TrackAssist>,
    /// Whether to pose each track's body after its frame ([`Mapper::capture_bodies`]).
    capture: bool,
    /// The bodies posed since the session last drained them, bounded like `pending`.
    bodies: Vec<TrackBody>,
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
            pending: Vec::new(),
            capture: false,
            bodies: Vec::new(),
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

    fn aligns(&self) -> Option<AlignSimulator> {
        Some(self.backend.simulator())
    }

    fn drain_assists(&mut self, out: &mut Vec<TrackAssist>) {
        out.append(&mut self.pending);
    }

    fn capture_bodies(&mut self, on: bool) {
        self.capture = on;
        if !on {
            self.bodies.clear();
        }
    }

    fn drain_bodies(&mut self, out: &mut Vec<TrackBody>) {
        out.append(&mut self.bodies);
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
            if self.capture {
                self.bodies.push(track_body(
                    aligner.backend(),
                    reference.track_id,
                    reference.frame_index,
                    reference.timestamp,
                ));
            }
            self.reports.insert(reference.track_id, report);
            self.pending.push(TrackAssist {
                track_id: reference.track_id,
                frame_index: reference.frame_index,
                timestamp: reference.timestamp,
                assist_force: report.assist_force,
                assist_torque: report.assist_torque,
                root_error: report.root_error,
                joint_error: report.joint_error,
                contacts: report.contacts as u32,
                reset: report.reset,
                diverged: report.diverged,
            });
            out.push(PoseFrame { pose, ..reference });
        }
        if self.pending.len() > MAX_PENDING {
            let excess = self.pending.len() - MAX_PENDING;
            self.pending.drain(..excess);
        }
        if self.bodies.len() > MAX_PENDING {
            let excess = self.bodies.len() - MAX_PENDING;
            self.bodies.drain(..excess);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{CanonicalMapper, default_stages};
    use mocap_core::mode::Mode;
    use mocap_core::pose::Pose;
    use mocap_core::protocol::{AlignRequest, SessionOptions, SourceSpec};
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
            align: None,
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

    /// A session that asks for alignment runs the shipped factory plus alignment and nothing
    /// else: the same frames come out with the same tracks and timestamps, and on a take the
    /// body cannot follow unaided they come out different — so the stage is really in the
    /// pipeline, and the unaligned path every other test of the shipped stages drives is not
    /// touched. Its mapper says it aligns, which is what `SessionInfo::align` reports, and its
    /// figures drain once each, in frame order.
    #[test]
    fn a_session_that_asks_gets_the_shipped_stages_plus_alignment() {
        let rig = Rig::canonical();
        let clip = frames(&rig, 30, |i| vec![(1, floating(&rig, i))]);
        let style = Style::default();
        for mode in [Mode::Live, Mode::Transfer] {
            let plain_opts = session(mode);
            let asked = SessionOptions {
                align: Some(AlignRequest {
                    simulator: AlignSimulator::Kinematic,
                }),
                ..plain_opts.clone()
            };
            let (mut aligned, mut plain) = (
                default_stages(&asked, &rig),
                default_stages(&plain_opts, &rig),
            );
            assert_eq!(aligned.mapper.aligns(), Some(AlignSimulator::Kinematic));
            assert_eq!(plain.mapper.aligns(), None);
            let (mut differed, mut drained) = (false, vec![]);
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
                aligned.mapper.drain_assists(&mut drained);
                let mut none = vec![];
                plain.mapper.drain_assists(&mut none);
                assert!(none.is_empty(), "an unaligned mapper has no figures");
            }
            assert!(differed, "{mode:?}: alignment never changed a frame");
            let indices: Vec<u64> = drained.iter().map(|a| a.frame_index).collect();
            assert_eq!(
                indices,
                (0..30).collect::<Vec<_>>(),
                "{mode:?}: one per frame"
            );
            assert!(drained[0].reset, "the first frame starts the body");
            let last = drained.last().unwrap();
            assert!((last.assist_force - 1.0).abs() < 1e-3, "{mode:?}: {last:?}");
            let mut again = vec![];
            aligned.mapper.drain_assists(&mut again);
            assert!(again.is_empty(), "drained once");
        }
    }

    /// A build without the solver names why it cannot align on one, rather than aligning on
    /// something else.
    #[cfg(not(feature = "rapier"))]
    #[test]
    fn a_build_without_the_solver_refuses_rapier_by_name() {
        let e = AlignBackend::from_request(AlignSimulator::Rapier).unwrap_err();
        assert!(e.contains("rapier") && e.contains("align_rapier"), "{e}");
        assert_eq!(
            AlignBackend::from_request(AlignSimulator::Kinematic),
            Ok(AlignBackend::Kinematic)
        );
    }

    /// An undrained mapper keeps the newest figures and no more than [`MAX_PENDING`].
    #[test]
    fn an_undrained_mapper_keeps_a_bounded_backlog() {
        let rig = Rig::canonical();
        let mut m = mapper(&rig);
        let style = Style::default();
        let n = MAX_PENDING as u64 / 2 + 10;
        for f in frames(&rig, n, |_| vec![(1, rest(&rig)), (2, rest(&rig))]) {
            m.map(&f, &style);
        }
        let mut out = vec![];
        m.drain_assists(&mut out);
        assert_eq!(out.len(), MAX_PENDING);
        assert_eq!(
            out.last().unwrap().frame_index,
            n - 1,
            "the newest are kept"
        );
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
