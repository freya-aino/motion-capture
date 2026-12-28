//! Pipeline stages: `source -> extraction -> (record) -> mapper -> retarget -> outputs`.
//!
//! Stages are traits so the extraction models (mocap-vision), the physics mapper
//! (mocap-physics/rl/style) and the retargeting engine (mocap-retarget) plug in without
//! changing the daemon. The defaults run today's pipeline: Perception Stream sources pass
//! through extraction unchanged, the mapper is the canonical solve on the Canonical Rig behind
//! the procedural style stack ([`crate::stages::StyledMapper`], which is the `s = 0` path
//! exactly when `s = 0`) and the animation post-processing pass over that
//! ([`crate::stages::PostMapper`], `DMN-11`), and the Canonical Rig is the output character.

use mocap_core::calibration::Calibration;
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

    /// Hands the session's camera calibration to the mapper, for a stage that stages for a
    /// camera ([`crate::stages::StyledMapper`]). Called when a calibration arrives — pushed by
    /// the client or read from a Take header — in input order with the frames, so the cameras a
    /// frame is styled against are the ones that arrived before it. A mapper that reads no
    /// camera ignores it, which is why this has a default body.
    fn set_calibration(&mut self, _calibration: &Calibration) {}

    /// The simulator this mapper aligns its poses on, or `None` if it does not (`DMN-21`). What
    /// `SessionInfo::align` reports, so it is read off the stages a session runs rather than
    /// off what it asked for. A wrapping mapper forwards it.
    fn aligns(&self) -> Option<mocap_core::protocol::AlignSimulator> {
        None
    }

    /// Moves the per-frame alignment figures produced since the last call into `out`
    /// (`DMN-21`). The session calls it after every frame and sends each as an `Event::Assist`.
    /// A mapper that does not align has none; a wrapping mapper forwards it.
    fn drain_assists(&mut self, _out: &mut Vec<mocap_core::protocol::TrackAssist>) {}

    /// Whether to keep each aligned track's Physical Body for [`Mapper::drain_bodies`]
    /// (`ADD-2`). The session sets it before every frame from whether anyone is subscribed to
    /// `StreamKind::Body`, so a body nobody draws is never posed. A mapper that does not align
    /// has no body and ignores it; a wrapping mapper forwards it.
    fn capture_bodies(&mut self, _on: bool) {}

    /// Moves the bodies kept since the last call into `out`, one per aligned track per frame
    /// while [`Mapper::capture_bodies`] is on. The session sends each as an `Event::Body`.
    fn drain_bodies(&mut self, _out: &mut Vec<mocap_core::protocol::TrackBody>) {}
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

/// Rate the engine feed falls back to when the session names none: the simulation tick of
/// docs/modes.md ("the simulation ticks at 60 Hz on timestamps"). The server resolves
/// `SessionOptions::engine_rate_hz` against `DaemonConfig::sim_hz` before building the stages,
/// so this only applies to a factory called without going through a daemon.
pub const DEFAULT_ENGINE_RATE_HZ: f32 = 60.0;

/// The engine output (docs/modes.md, "Engine-ready output"): the retargeted poses resampled
/// onto a fixed grid of timestamps for an engine-side consumer.
///
/// A stage like any other, so it is injected through [`StageFactory`] and runs inside the
/// causality harness rather than beside it.
pub trait EngineOutput: Send {
    /// Feed one retargeted pose; append the engine-rate samples that became due.
    fn push(&mut self, pose: PoseFrame, out: &mut Vec<PoseFrame>);
}

pub struct Stages {
    pub extraction: Box<dyn Extraction>,
    pub mapper: Box<dyn Mapper>,
    pub retarget: Box<dyn Retargeter>,
    pub engine: Box<dyn EngineOutput>,
}

/// Builds the stages for a new session.
pub type StageFactory = dyn Fn(&SessionOptions, &Rig) -> Stages + Send + Sync;

/// The stages a session a client creates really runs.
///
/// The mapper is **styled** ([`crate::stages::StyledMapper`] over [`CanonicalMapper`]): a client
/// sets `s` over the protocol and has no way to supply a stage factory, so a plain
/// `CanonicalMapper` here would leave the procedural operators — and `STY-1`'s camera-referenced
/// staging — reachable only from a test (`DMN-7`). docs/modes.md asks both modes for the
/// procedural operators scaled by `s`, so this is the default rather than an opt-in.
///
/// Over the style stack sits the **animation post-processing pass**
/// ([`crate::stages::PostMapper`], `DMN-11`): `mocap_retarget::post` on the Canonical Rig, fed
/// the session's per-frame `s`. docs/modes.md puts post-processing between physics alignment and
/// export in both modes, and the Live path had none of it — no contact locking, no residual
/// skate removal, no jitter or pop limiting, no limit clamp, no deformation channels. It now has
/// the cleanup and the channels; the IK re-apply and the contact locks stay out, for a measured
/// cost, and by default there is **no physics alignment** in front of it — the stage exists
/// ([`crate::align`], `DMN-20`) and runs for a session that asks (`SessionOptions::align`,
/// `DMN-21`) or on a daemon given a default — so it runs on the canonical solve's output. `PostMapper` has both arguments and the figures.
///
/// `s = 0` is unaffected, bitwise: the style stack is identity at `s = 0` operator by operator
/// and the stage adds no bypass, and the post pass's deformation step is exactly off at `s = 0`
/// while its cleanup runs at every temperature. `crate::stages`' tests assert that
/// against a plain `CanonicalMapper` carrying the same post pass rather than against this
/// factory.
pub fn default_stages(opts: &SessionOptions, rig: &Rig) -> Stages {
    stages_with_post_options(opts, rig, crate::stages::session_post_options(opts.mode))
}

/// [`default_stages`] with the post-processing profile **named** instead of taken from the mode.
///
/// One function builds the shipped mapper, so a factory that switches a `post` step on
/// ([`crate::stages::stages_reapplying_ik`], `DMN-15`) cannot drift from `default_stages` in
/// anything but that step — which is the trap `tests/causality.rs` warns about, a matrix gating
/// one factory that is not the shipped path. `default_stages` is this function at
/// [`crate::stages::session_post_options`], and that equality is asserted bitwise rather than
/// left to inspection.
pub fn stages_with_post_options(
    opts: &SessionOptions,
    rig: &Rig,
    post: mocap_retarget::post::PostOptions,
) -> Stages {
    let align = opts.align.and_then(|request| {
        match crate::align::AlignBackend::from_request(request.simulator) {
            Ok(backend) => Some((backend, mocap_physics::align::AlignOptions::default())),
            Err(e) => {
                // The server refuses such a session before it is built
                // (`check_alignment`); a factory called some other way runs unaligned and says so.
                tracing::error!("{e}; running without physics alignment");
                None
            }
        }
    });
    stages_with(opts, rig, post, align)
}

/// The one builder of the shipped mapper: [`stages_with_post_options`] with, optionally, physics
/// alignment between the style stack and post-processing ([`crate::align`]), which is what
/// `SessionOptions::align` resolves to there (`DMN-21`).
///
/// With `align` at `None` this is exactly the unaligned mapper, so an aligned session differs
/// from an unaligned one in the alignment and nothing else. A rig the aligner refuses is logged
/// and gets the unaligned mapper; the server reads [`Mapper::aligns`] back and refuses a session
/// whose request that left unmet, so a client is never told it is aligned when it is not.
pub fn stages_with(
    opts: &SessionOptions,
    rig: &Rig,
    post: mocap_retarget::post::PostOptions,
    align: Option<(
        crate::align::AlignBackend,
        mocap_physics::align::AlignOptions,
    )>,
) -> Stages {
    let styled = || {
        crate::stages::StyledMapper::new(
            CanonicalMapper::new(rig.clone()),
            rig.clone(),
            crate::stages::DEFAULT_STYLE_RATE_HZ,
        )
    };
    let post_over = |m| crate::stages::PostMapper::with_options(m, rig.clone(), post.clone());
    let mapper: Box<dyn Mapper> = match align
        .map(|(backend, o)| crate::align::AlignedMapper::new(styled(), rig, backend, o))
    {
        Some(Ok(aligned)) => Box::new(crate::stages::PostMapper::with_options(
            aligned,
            rig.clone(),
            post,
        )),
        Some(Err(e)) => {
            tracing::error!("physics alignment refused for this rig, running without it: {e}");
            Box::new(post_over(styled()))
        }
        None => Box::new(post_over(styled())),
    };
    Stages {
        extraction: Box::new(PassThrough),
        mapper,
        retarget: Box::new(Identity),
        engine: Box::new(EngineResampler::new(
            opts.engine_rate_hz.unwrap_or(DEFAULT_ENGINE_RATE_HZ),
        )),
    }
}

/// One track's place on the sample grid.
struct Resampled {
    /// Newest pose seen: the right-hand end of every interpolation.
    last: PoseFrame,
    /// Timestamp of the track's first sample. Sample `n` sits at `origin + n * period`,
    /// rather than at a sum of periods accumulated one sample at a time.
    origin: f64,
    /// Samples emitted so far, which is the index of the next one.
    next: u64,
}

/// Engine output: poses resampled onto a fixed grid of timestamps.
///
/// # Rate, clock and what a sample carries
///
/// The grid is in the *session clock* (`PoseFrame::timestamp`), not wall time, so the same
/// poses resample bit-identically twice over however they were timed on the way in. Each track
/// gets its own grid, anchored on its first pose; sample `n` is at `origin + n / rate`.
///
/// A sample carries what docs/modes.md asks the engine output to carry and nothing more: the
/// deform bones' rotations and the root motion (`pose.root_position` — `root` itself is a system
/// bone, so it is a node the glTF writer derives, never a bone in the feed), the face weights
/// of `face_set` (ARKit-52 as the Faceit baseline), with head pose and gaze as the `head` and
/// `eye_*` bones the canonical solve drives, and the deformation channels. Contacts are
/// **dropped**: `Contact::effector` names a system bone (`ik_foot_l`), and system bones never
/// leave the daemon. In mocap-core's conventions throughout (Y-up, metres); the Blender addon's
/// Z-up conversion happens at its own edge, not here.
///
/// # Late and early, and why this cannot look ahead
///
/// A sample is emitted only once a pose with a timestamp at or past it has arrived, and is
/// interpolated between the two most recent poses *already seen*. So:
/// - **late** (the pipeline falls behind, or a frame is dropped — Live's policy is drop oldest):
///   nothing is emitted while there is nothing to interpolate towards, and when the next pose
///   arrives the whole backlog of due samples is emitted at once, each at its exact grid
///   timestamp. The grid never breaks and no sample is invented for a span the feed has not
///   seen both ends of, so the feed holds rather than extrapolates — a consumer that needs a
///   pose for *now* holds the newest sample it has.
/// - **early** (poses arrive faster than the rate): the surplus poses produce no samples; the
///   newest becomes the next interpolation's left-hand end. That is drop-oldest again, applied
///   to the sample grid.
/// - **out of order**: a pose older than the newest seen is dropped outright rather than
///   rewinding a grid that has already passed it.
///
/// This adds at most one input frame of latency and never lookahead, which is why the causality
/// gate still holds at tolerance zero with the feed in the pipeline ([`crate::causality`] runs
/// the harness over the samples too). Samples are labelled with the `frame_index` of the newest
/// input frame they were computed from, which is what lets the harness place them in time; the
/// sample's own position on the grid is its timestamp.
pub struct EngineResampler {
    period: f64,
    tracks: BTreeMap<u64, Resampled>,
}

impl EngineResampler {
    pub fn new(rate_hz: f32) -> EngineResampler {
        EngineResampler {
            period: 1.0 / rate_hz.max(1.0) as f64,
            tracks: BTreeMap::new(),
        }
    }

    /// Strips what must not reach an engine: contacts name system bones.
    fn sanitise(mut pose: PoseFrame) -> PoseFrame {
        pose.contacts.clear();
        pose
    }
}

impl EngineOutput for EngineResampler {
    fn push(&mut self, pose: PoseFrame, out: &mut Vec<PoseFrame>) {
        let Some(track) = self.tracks.get_mut(&pose.track_id) else {
            // First pose of the track: emit it as sample 0 and anchor the grid there.
            let origin = pose.timestamp;
            out.push(EngineResampler::sanitise(pose.clone()));
            self.tracks.insert(
                pose.track_id,
                Resampled {
                    last: pose,
                    origin,
                    next: 1,
                },
            );
            return;
        };
        if pose.timestamp < track.last.timestamp {
            // Out of order: the grid is already past it.
            return;
        }
        loop {
            let due = track.origin + track.next as f64 * self.period;
            if due > pose.timestamp {
                break;
            }
            let span = pose.timestamp - track.last.timestamp;
            let a = if span > 0.0 {
                ((due - track.last.timestamp) / span) as f32
            } else {
                1.0
            };
            let mut sample = EngineResampler::sanitise(pose.clone());
            sample.timestamp = due;
            sample.pose = track.last.pose.interpolate(&pose.pose, a.clamp(0.0, 1.0));
            out.push(sample);
            track.next += 1;
        }
        track.last = pose;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::Quat;
    use mocap_core::pose::Pose;

    fn pose_at(frame_index: u64, t: f64, angle: f32) -> PoseFrame {
        let mut p = Pose::rest(2, [0.0; 3]);
        p.rotations[1] = Quat::from_axis_angle([0.0, 1.0, 0.0], angle);
        PoseFrame {
            track_id: 1,
            frame_index,
            timestamp: t,
            skeleton_id: "x".into(),
            face_set: None,
            pose: p,
            confidence: vec![],
            contacts: vec![],
        }
    }

    fn pose(t: f64, angle: f32) -> PoseFrame {
        pose_at(0, t, angle)
    }

    /// The angle of the one moving joint, for reading a sample back.
    fn angle(p: &PoseFrame) -> f32 {
        p.pose.rotations[1].angle_to(Quat::IDENTITY)
    }

    #[test]
    fn engine_output_is_fixed_rate_and_interpolated() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        // 30 Hz input with irregular timing.
        for (i, t) in [0.0, 0.034, 0.066, 0.1].iter().enumerate() {
            r.push(pose_at(i as u64, *t, i as f32 * 0.1), &mut out);
        }
        let times: Vec<f64> = out.iter().map(|p| p.timestamp).collect();
        assert_eq!(times.len(), 7);
        for w in times.windows(2) {
            assert!((w[1] - w[0] - 1.0 / 60.0).abs() < 1e-9);
        }
        // Halfway between the first two inputs.
        assert!((angle(&out[1]) - 0.1 * (1.0 / 60.0) / 0.034).abs() < 1e-3);
        // Each sample is labelled with the newest input frame it was computed from, which is
        // what lets the causality harness place it in time. Several samples can fall inside one
        // input frame's span, and an input frame that spans no sample time labels none.
        let from: Vec<u64> = out.iter().map(|p| p.frame_index).collect();
        assert_eq!(from, vec![0, 1, 1, 2, 3, 3, 3]);
    }

    /// Late: the pipeline stalls for half a second (or Live dropped the frames in between).
    /// Nothing is emitted while there is only one end of the span, and the backlog then arrives
    /// at its exact grid timestamps rather than being skipped or invented earlier.
    #[test]
    fn a_late_pipeline_emits_the_backlog_at_its_exact_grid_times() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        r.push(pose_at(0, 0.0, 0.0), &mut out);
        assert_eq!(out.len(), 1, "only the pose in hand");
        out.clear();
        // Half a second later: 30 sample times are now bracketed, and all 30 are emitted.
        r.push(pose_at(1, 0.5, 0.5), &mut out);
        assert_eq!(out.len(), 30);
        for (i, p) in out.iter().enumerate() {
            let want = (i + 1) as f64 / 60.0;
            assert!(
                (p.timestamp - want).abs() < 1e-12,
                "sample {i}: {}",
                p.timestamp
            );
            assert_eq!(p.frame_index, 1, "the span's newest frame");
        }
        // Interpolated across the gap, so the grid has no hole in it.
        assert!(
            (angle(&out[14]) - 0.5 * 0.25 / 0.5).abs() < 2e-3,
            "{}",
            angle(&out[14])
        );
    }

    /// Early: poses faster than the rate are decimated, not queued up. One sample per grid
    /// time, no duplicated timestamps.
    #[test]
    fn an_early_pipeline_is_decimated_onto_the_grid() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        // 120 Hz input over a sixth of a second.
        for i in 0..20u64 {
            r.push(pose_at(i, i as f64 / 120.0, 0.0), &mut out);
        }
        let times: Vec<f64> = out.iter().map(|p| p.timestamp).collect();
        assert_eq!(times.len(), 10, "60 Hz out of 120 Hz in: {times:?}");
        for (i, t) in times.iter().enumerate() {
            assert!((t - i as f64 / 60.0).abs() < 1e-12);
        }
    }

    /// The grid is anchored on the track's first sample rather than accumulated, so sample `n`
    /// sits at `origin + n / rate`. Over ten seconds of 60 Hz output every timestamp is within
    /// a nanosecond of its nominal time — which is the claim the feed makes to an engine.
    #[test]
    fn the_sample_grid_stays_on_the_nominal_rate() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        for i in 0..=300u64 {
            r.push(pose_at(i, i as f64 / 30.0, 0.0), &mut out);
        }
        assert_eq!(out.len(), 601);
        for (i, p) in out.iter().enumerate() {
            let drift = (p.timestamp - i as f64 / 60.0).abs();
            assert!(drift < 1e-9, "sample {i} is {drift} off the grid");
        }
    }

    /// The same poses resample bit-identically twice over: the grid is a function of their
    /// timestamps, not of when they arrived.
    #[test]
    fn resampling_the_same_poses_twice_is_bit_identical() {
        let poses: Vec<PoseFrame> = (0..24u64)
            .map(|i| pose_at(i, i as f64 / 30.0, 0.02 * i as f32))
            .collect();
        let run = || {
            let mut r = EngineResampler::new(60.0);
            let mut out = vec![];
            for p in &poses {
                r.push(p.clone(), &mut out);
            }
            out
        };
        let (a, b) = (run(), run());
        assert_eq!(a.len(), 47);
        assert_eq!(a, b);
    }

    /// Out of order: a pose older than the newest seen would rewind a grid that has already
    /// passed it, so it is dropped — drop-oldest, again.
    #[test]
    fn a_pose_older_than_the_newest_seen_is_dropped() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        r.push(pose_at(0, 0.0, 0.0), &mut out);
        r.push(pose_at(1, 0.1, 0.5), &mut out);
        let after = out.len();
        out.clear();
        r.push(pose_at(2, 0.05, 1.0), &mut out);
        assert!(out.is_empty(), "a stale pose must not emit samples");
        // ...and it did not move the grid either: the next pose continues where it left off.
        r.push(pose_at(3, 0.2, 0.5), &mut out);
        assert!(!out.is_empty());
        assert!((out[0].timestamp - after as f64 / 60.0).abs() < 1e-12);
    }

    /// docs/modes.md: *system bones (IK effectors, centre of mass) never leave the daemon*.
    /// `Contact::effector` is the one field of a `PoseFrame` that names one, so the feed drops
    /// contacts. The poses stream still carries them; the engine feed does not.
    #[test]
    fn the_feed_drops_contacts_because_they_name_system_bones() {
        let mut r = EngineResampler::new(60.0);
        let mut out = vec![];
        let contact = mocap_core::pose::Contact {
            effector: "ik_foot_l".into(),
            position: [0.0; 3],
            confidence: 1.0,
        };
        for i in 0..4u64 {
            let mut p = pose_at(i, i as f64 / 30.0, 0.1 * i as f32);
            p.contacts = vec![contact.clone()];
            r.push(p, &mut out);
        }
        assert!(out.len() >= 4, "{}", out.len());
        for p in &out {
            assert!(p.contacts.is_empty(), "a system bone reached the feed");
        }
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
        // Same timestamp as the sample that is due: span is zero, so the sample is the pose.
        r.push(pose(1.0 / 60.0, 0.3), &mut out);
        assert_eq!(out.len(), 2);
        assert!((angle(&out[1]) - 0.3).abs() < 1e-3);
        out.clear();
        // A second pose at that same timestamp emits nothing and replaces the newer end...
        r.push(pose(1.0 / 60.0, 0.6), &mut out);
        assert!(out.is_empty());
        // ...so the next sample interpolates from it, not from the one it replaced, and no NaN
        // escaped the zero-length span. Two samples are due: t = 2/60 halfway between 0.6 and
        // 1.0, and t = 3/60 on the newest pose itself.
        r.push(pose(3.0 / 60.0, 1.0), &mut out);
        assert_eq!(out.len(), 2);
        assert!((angle(&out[0]) - 0.8).abs() < 2e-3, "{}", angle(&out[0]));
        assert!((angle(&out[1]) - 1.0).abs() < 2e-3, "{}", angle(&out[1]));
        assert!(
            out[0]
                .pose
                .rotations
                .iter()
                .all(|q| q.0.iter().all(|c| c.is_finite()))
        );
    }
}
