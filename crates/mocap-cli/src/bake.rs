//! `mocap bake`: the vertical slice as one command (`CLI-3`).
//!
//! One Take in, one `.glb` on a named target character out, running the whole chain the
//! [integration plan](../../../docs/integration-plan.md) draws:
//!
//! ```text
//! Take -> canonical solve -> style -> physics alignment -> post-processing -> retarget-out -> glTF
//! ```
//!
//! **Where each stage comes from.** The first three are the daemon's, not this module's: a Take
//! *is* a source, so `bake` starts a daemon in-process on a loopback port of the kernel's
//! choosing exactly as [`crate::session::replay`] and [`crate::bench`] do, creates a Transfer
//! session on the Take and reads the pose stream. Which stages that session runs is
//! [`mocap_daemon::DaemonConfig::stages`]' business and this module does not assume it: the
//! default factory builds pass-through extraction, the canonical solve behind the procedural
//! style stack, an identity retarget and the engine resampler, so import, solve and style are
//! all the daemon's and `--style` reaches them over the protocol (`SetStyle`). The remaining
//! three are this module's wiring over the mapper-side crates, in the plan's order: the
//! kinematic physics alignment ([`align`]), then [`mocap_retarget::Pipeline`], which *is*
//! post-processing followed by retarget-out, then [`mocap_io::gltf`].
//!
//! # What a bake proves, and what it does not
//!
//! It proves formats, conventions, seams and determinism: that the crates compose on one input,
//! that the run is bit-identical twice, that `s = 0` is bitwise the unstyled path end to end,
//! and that a foreign character is a supported target.
//!
//! It proves **nothing** about extraction: there is no model, and no camera has ever fed this
//! workspace. Nothing about dynamics: the physics stage is [`KinematicBackend`], a behavioural
//! stand-in with no articulated-body inertia and no constraint solver, driven by the *oracle*
//! action rather than a trained policy. Nothing about the Live budget: no GPU figure exists
//! here, so that verdict is undecided (see [`crate::bench`]). Nothing about motion quality. A
//! baked `.glb` is a demonstration that the pipeline is wired, and the command says so on every
//! run rather than leaving a reader to infer it.

use crate::session::{Attached, settle, wait_for};
use mocap_core::mode::Mode;
use mocap_core::pose::PoseFrame;
use mocap_core::protocol::{
    Command, Event, Reply, SessionOptions, SessionState, SourceSpec, StreamKind, Style,
};
use mocap_daemon::DaemonConfig;
use mocap_physics::KinematicBackend;
use mocap_retarget::clip::{Clip, Layer, ReduceOptions, reduce};
use mocap_retarget::{NoResidual, Pipeline, RetargetOut};
use mocap_rig::Rig;
use std::collections::BTreeMap;
use std::path::PathBuf;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// `mocap bake`: options as parsed from the command line.
pub struct BakeOptions {
    /// Take to bake.
    pub take: PathBuf,
    /// Target character description (see [`crate::target`]).
    pub target: PathBuf,
    /// Destination `.glb`.
    pub out: PathBuf,
    /// Style temperature. `0` is physical realism and is bitwise the unstyled path.
    pub style: f32,
    /// Importer options for an armature `--target` (`CLI-10`); see [`crate::target::ImportFlags`].
    pub target_opts: crate::target::ImportFlags,
}

impl BakeOptions {
    /// The things worth refusing before a daemon exists. The daemon enforces the same range on
    /// `SetStyle`; checking it here means a bad request costs nothing and reads better. The
    /// importer options are checked here for the same reason, and because both of their
    /// refusals are about the request's shape rather than about a file's contents (`CLI-10`).
    pub fn check(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.style) {
            return Err(format!(
                "--style must be in [0, 1], got {} (0 is physical realism)",
                self.style
            ));
        }
        self.target_opts.check(&self.target)?;
        Ok(())
    }
}

/// What one bake did, in the terms the command reports.
#[derive(Clone, Debug, PartialEq)]
pub struct Baked {
    /// Frames the session read from the Take.
    pub frames_in: u64,
    /// Poses the pipeline emitted, over every track.
    pub frames_out: u64,
    /// Frames the session dropped. A Transfer session must not drop any.
    pub dropped: u64,
    /// Tracks the pose stream carried, and the one that was baked.
    pub tracks: Vec<u64>,
    pub track: u64,
    /// Frames written to the `.glb`.
    pub baked: usize,
    /// The target character's name and how much of it the retarget drives.
    pub target: String,
    pub target_bones: usize,
    pub driven: usize,
    /// Keyframes the reduction would keep per layer, against the dense sample count. Measured
    /// and reported, not applied: the `.glb` carries every frame, and splitting the curves into
    /// layered Actions is the Blender addon's job.
    pub keys: BTreeMap<Layer, usize>,
    pub dense: usize,
    /// The style temperature the session ran at.
    pub style: f32,
    /// What an armature `--target` import stated, reported so that a number the run had to
    /// invent is visible on the run rather than silent: an explicit `--target-unit-scale`
    /// overriding a correct guess (`CLI-10`), or a leaf tail assumed from its parent because a
    /// glTF skin carries none (`CLI-11`). `None` for a `.toml` description, which imports no
    /// file.
    pub target_import: Option<crate::target::Imported>,
}

impl Baked {
    fn keys_total(&self) -> usize {
        self.keys.values().sum()
    }
}

/// Bakes a Take onto a target character and reports what it did.
pub fn bake(opts: &BakeOptions) -> Fallible<()> {
    let r = run_bake(opts)?;
    println!(
        "baked {} frame(s) of {} -> {} on '{}' ({} of {} bones driven)",
        r.baked,
        opts.take.display(),
        opts.out.display(),
        r.target,
        r.driven,
        r.target_bones
    );
    // Every bake says which conventions an armature came in under, including the guess an
    // explicit `--target-unit-scale` replaced: an override of a *correct* guess is a wrong
    // answer held confidently, and the only thing that stops that is saying it out loud.
    if let Some(i) = &r.target_import {
        println!("target  imported as {}", i.describe());
        if let Some(w) = i.warning() {
            println!("target  warning: {w}");
        }
    }
    println!(
        "stages  take import, canonical solve, style (s = {}), physics alignment, \
         post-processing, retarget-out, glTF",
        r.style
    );
    println!(
        "frames  {} in, {} out, {} dropped; {} track(s), baked track {}",
        r.frames_in,
        r.frames_out,
        r.dropped,
        r.tracks.len(),
        r.track
    );
    let layers: Vec<String> = Layer::ALL
        .iter()
        .map(|l| format!("{} {}", l.name(), r.keys.get(l).copied().unwrap_or(0)))
        .collect();
    println!(
        "keys    {} of {} dense samples would be kept ({}) -- measured, not applied",
        r.keys_total(),
        r.dense,
        layers.join(", ")
    );
    // Printed on every run, successful ones included: a user who bakes a clip must not come
    // away thinking they have motion capture.
    println!(
        "note    this proves formats, conventions, seams and determinism. It proves nothing \
         about extraction (there is no model; no camera has ever fed this), nothing about \
         dynamics (the physics stage is a kinematic stand-in and the action is the oracle, not \
         a trained policy), nothing about the Live budget (undecided: no GPU figure exists \
         here) and nothing about motion quality."
    );
    Ok(())
}

/// The bake itself, separated from printing so the tests can assert on the result.
pub fn run_bake(opts: &BakeOptions) -> Fallible<Baked> {
    run_bake_with(opts, |_| {})
}

/// As [`run_bake`], letting a caller adjust the daemon's configuration first.
///
/// This is how the `s = 0` identity is asserted at the command level: the comparison run is
/// configured with a plainly *unstyled* mapper, so the two bakes differ in the style stage and
/// in nothing else. Nothing in the shipped path uses it — `bake` takes the stages the daemon
/// builds for any client.
pub fn run_bake_with(
    opts: &BakeOptions,
    configure: impl FnOnce(&mut DaemonConfig),
) -> Fallible<Baked> {
    opts.check()?;
    let target = crate::target::load(&opts.target, &opts.target_opts)?;
    let mut a = Attached::in_process_with("mocap bake", configure)?;
    let solved = solve(&mut a.client, opts);
    a.close();
    let (session, poses) = solved?;
    finish(opts, target, session, poses)
}

/// What the daemon's session reported about itself, as the report needs it.
struct Session {
    frames_in: u64,
    frames_out: u64,
    dropped: u64,
}

/// Take import, canonical solve and style: the daemon's three stages, over the protocol.
fn solve(c: &mut mocap_daemon::Client, opts: &BakeOptions) -> Fallible<(Session, Vec<PoseFrame>)> {
    let path = opts.take.display().to_string();
    // Read the header first, so a Take the daemon cannot open fails before a session exists.
    let Reply::Take(_) = c.request(Command::LoadTake { path: path.clone() })? else {
        return Err("expected a take summary".into());
    };
    let Reply::SessionCreated { session } = c.request(Command::CreateSession(SessionOptions {
        // Transfer: a bake is a file-to-file job over a whole Take, and Transfer never drops.
        mode: Mode::Transfer,
        tier: None,
        source: SourceSpec::Take {
            path,
            realtime: false,
            looped: false,
        },
        engine_rate_hz: None,
        // The character is the daemon's, not this command's: `CORE-10`'s per-session
        // target is for a client that names one, and no subcommand here does.
        target: None,
        align: None,
    }))?
    else {
        return Err("expected a session".into());
    };
    c.request(Command::Subscribe {
        session,
        streams: vec![StreamKind::Poses],
    })?;
    // Before the first frame, so every frame is styled at the temperature that was asked for.
    c.request(Command::SetStyle {
        session,
        style: Style {
            s: opts.style,
            ..Style::default()
        },
    })?;
    let mut poses: Vec<PoseFrame> = vec![];
    c.request(Command::StartCapture { session })?;
    wait_for(c, |e| match e {
        Event::Pose { frame, .. } => {
            poses.push(frame);
            None
        }
        Event::SessionState {
            session: id,
            state: SessionState::Finished,
        } if id == session => Some(()),
        _ => None,
    })?;
    // `Finished` means the *source* is exhausted; frames already queued are still in flight.
    let info = settle(c, session)?;
    // Drain whatever the pipeline emitted while it was draining.
    while let Some(e) = c.next_event(std::time::Duration::from_millis(5))? {
        if let Event::Pose { frame, .. } = e {
            poses.push(frame);
        }
    }
    c.request(Command::CloseSession { session })?;
    Ok((
        Session {
            frames_in: info.frames_in,
            frames_out: info.frames_out,
            dropped: info.dropped,
        },
        poses,
    ))
}

/// Everything downstream of the daemon: alignment, post-processing, retarget-out, glTF.
fn finish(
    opts: &BakeOptions,
    target: crate::target::Loaded,
    session: Session,
    poses: Vec<PoseFrame>,
) -> Fallible<Baked> {
    let crate::target::Loaded {
        target,
        imported: target_import,
    } = target;
    if poses.is_empty() {
        return Err(format!(
            "{}: the pipeline produced no poses (does the take carry world-space body \
             observations?)",
            opts.take.display()
        )
        .into());
    }
    // The daemon counts the poses it emitted; this is what arrived here. They agree, and a
    // disagreement is said out loud rather than quietly shortening the clip, which is how
    // `replay` treats the same question about a Take's header.
    if poses.len() as u64 != session.frames_out {
        tracing::warn!(
            emitted = session.frames_out,
            received = poses.len(),
            "the session's pose count and the poses this client read disagree"
        );
    }
    let mut tracks: Vec<u64> = poses.iter().map(|p| p.track_id).collect();
    tracks.sort_unstable();
    tracks.dedup();
    // One character, one track. The lowest id rather than the first seen, so the choice does
    // not depend on the order two tracks' frames happened to interleave.
    let track = tracks[0];
    let mut chosen: Vec<PoseFrame> = poses.into_iter().filter(|p| p.track_id == track).collect();
    chosen.sort_by_key(|p| p.frame_index);

    let aligned = align(&chosen)?;
    let canonical = Rig::canonical();
    let target_bones = target.len();
    let driven = target.pairs().count();
    let target_name = target.rig.name.clone();
    let target_rig = target.rig.clone();
    let mut pipeline = Pipeline::transfer(canonical, target, NoResidual);
    let out: Vec<PoseFrame> = aligned.iter().map(|f| pipeline.retarget(f)).collect();

    let name = opts
        .take
        .file_stem()
        .map_or_else(|| "take".to_string(), |s| s.to_string_lossy().into_owned());
    mocap_io::gltf::write_clip(&opts.out, &target_rig, &out, &name)?;

    // The reduction, as a measurement of what a layered bake would key.
    let clip = Clip::new(out.clone());
    let reduced = reduce(&clip, &target_rig, &ReduceOptions::default());
    let mut keys = BTreeMap::new();
    for l in Layer::ALL {
        keys.insert(
            l,
            reduced
                .layer(&target_rig, l)
                .values()
                .map(|k| k.len())
                .sum(),
        );
    }
    Ok(Baked {
        frames_in: session.frames_in,
        frames_out: session.frames_out,
        dropped: session.dropped,
        tracks,
        track,
        baked: out.len(),
        target: target_name,
        target_bones,
        driven,
        keys,
        dense: reduced.curves().count() * out.len(),
        style: opts.style,
        target_import,
    })
}

/// Physics alignment: the solved motion played back on the physical body, through
/// [`mocap_physics::align::Aligner`] — the same core the daemon's alignment stage runs
/// (`mocap_daemon::align`), so a bake and a session align alike.
///
/// The body is built at the canonical rig's own height, so the solved poses map onto it one to
/// one; the body this used to step was `Body::canonical()`, rescaled to the 1.741 m subject, which
/// put the aligned pelvis 11 cm away from where the 1.963 m rig had it. The joints follow the
/// oracle action and the root is held on the solve by a residual wrench, so a take whose pelvis
/// travels now travels: the backend this used to step had a ballistic root and no wrench, and
/// nothing moved it sideways at all.
///
/// **This is still a stand-in.** It runs on [`KinematicBackend`], which cannot fall and has no
/// articulated-body inertia, and the action is the oracle rather than a trained policy. What it
/// adds that is real is the ground: a take sunk into the floor comes back on it.
fn align(frames: &[PoseFrame]) -> Fallible<Vec<PoseFrame>> {
    let body = mocap_physics::align::body_for(&Rig::canonical())?;
    let mut aligner = mocap_physics::align::Aligner::new(
        KinematicBackend::new(body, 1),
        mocap_physics::align::AlignOptions::default(),
    )?;
    let mut out = Vec::with_capacity(frames.len());
    for f in frames {
        // A frame the body diverged on comes back as the restart on the reference: it is not
        // lost, and it does not fail the bake.
        let (pose, _) = aligner.align(&f.pose, f.timestamp);
        out.push(PoseFrame { pose, ..f.clone() });
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::target::tests::foreign_toml;
    use mocap_core::math::Quat;
    use mocap_core::stream::{Frame, Subject};
    use mocap_daemon::pipeline::{
        CanonicalMapper, DEFAULT_ENGINE_RATE_HZ, EngineResampler, Identity, PassThrough, Stages,
    };
    use mocap_io::take::{TakeHeader, TakeWriter};
    use std::path::Path;
    use std::process::Command as Process;
    use std::sync::Arc;

    const FPS: f64 = 30.0;

    fn dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-cli-bake-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    fn tmp(name: &str) -> PathBuf {
        dir().join(name)
    }

    /// A take whose pelvis travels still travels after physics alignment. The alignment this
    /// replaced stepped a ballistic root with nothing to move it sideways, so a pelvis walking
    /// 1.5 m came back where it started; the shared aligner holds the root on the solve and the
    /// body follows to within the 4.5 cm a planted body's friction costs it.
    #[test]
    fn a_travelling_pelvis_survives_alignment() {
        let rig = Rig::canonical();
        let frames: Vec<PoseFrame> = (0..45u64)
            .map(|i| {
                let mut pose = mocap_rig::rest_pose(&rig);
                pose.root_position[2] += i as f32 / FPS as f32;
                PoseFrame {
                    track_id: 1,
                    frame_index: i,
                    timestamp: i as f64 / FPS,
                    skeleton_id: "canonical".into(),
                    face_set: None,
                    pose,
                    confidence: vec![],
                    contacts: vec![],
                }
            })
            .collect();
        let aligned = align(&frames).expect("aligns");
        let travelled =
            aligned.last().unwrap().pose.root_position[2] - aligned[0].pose.root_position[2];
        let asked = frames.last().unwrap().pose.root_position[2] - frames[0].pose.root_position[2];
        assert!((asked - 1.4667).abs() < 1e-3, "{asked}");
        assert!(
            (travelled - asked).abs() < 0.046,
            "travelled {travelled} of {asked}"
        );
    }

    /// A deterministic pose sweep, as `session`'s and `bench`'s fixtures write one: the same
    /// Take twice is the same bytes twice, so a difference between two bakes is the bake's.
    fn write_take(path: &Path, frames: u64) {
        let rig = Rig::canonical();
        let mut w =
            TakeWriter::create(path, TakeHeader::new("bake", Mode::Transfer)).expect("create");
        for i in 0..frames {
            let mut p = mocap_rig::rest_pose(&rig);
            let a = 0.02 * i as f32;
            p.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], a + 0.1);
            p.rotations[rig.idx("upper_arm_r")] = Quat::from_axis_angle([0.0, 0.0, 1.0], -a);
            p.rotations[rig.idx("thigh_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.2 - a);
            let mut f = Frame::new("bake", i, i as f64 / FPS);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(s);
            w.push(f).expect("push");
        }
        w.finish().expect("finish");
    }

    /// The foreign target description, written where a user would put it.
    ///
    /// A file of its own per call, not one shared `foreign.toml`: the tests run in parallel
    /// threads of one process, and a second call's `write` truncates the file while the first
    /// call's bake is still reading it -- which surfaces as a target description with no
    /// `schema` field, from a file that is momentarily empty. The directory keys on the process
    /// id and the file on a counter, as `mocap-io`'s Take fixtures do.
    fn foreign_target() -> PathBuf {
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = tmp(&format!("foreign-{n}.toml"));
        std::fs::write(&path, foreign_toml()).expect("write target");
        path
    }

    fn options(take: &Path, target: &Path, out: &Path, style: f32) -> BakeOptions {
        BakeOptions {
            take: take.to_path_buf(),
            target: target.to_path_buf(),
            out: out.to_path_buf(),
            style,
            target_opts: crate::target::ImportFlags::default(),
        }
    }

    /// The stages a session runs with the style stage taken out, and nothing else changed.
    /// This is the "unstyled path" the `s = 0` identity is asserted against.
    ///
    /// It carries the same post-processing pass the shipped factory does (`DMN-11`), because
    /// that pass is not style: only its deformation channels are scaled by `s` and its temporal
    /// cleanup runs at every temperature, so a post-free mapper here would assert that post does
    /// nothing. `mocap-daemon`'s `unstyled_live` is the same baseline one stage lower.
    fn unstyled(config: &mut DaemonConfig) {
        config.stages = Arc::new(|opts: &SessionOptions, rig: &Rig| Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(mocap_daemon::stages::PostMapper::new(
                CanonicalMapper::new(rig.clone()),
                rig.clone(),
                opts.mode,
            )),
            retarget: Box::new(Identity),
            engine: Box::new(EngineResampler::new(
                opts.engine_rate_hz.unwrap_or(DEFAULT_ENGINE_RATE_HZ),
            )),
        });
    }

    /// The whole slice on a foreign character: every stage runs, nothing is dropped, and the
    /// file is a `.glb` whose skeleton is the *target's*.
    #[test]
    fn a_take_bakes_onto_a_foreign_character() {
        let take = tmp("slice.take");
        let out = tmp("slice.glb");
        write_take(&take, 12);
        let r = run_bake(&options(&take, &foreign_target(), &out, 0.0)).expect("bake");
        assert_eq!(r.frames_in, 12);
        assert_eq!(r.dropped, 0, "Transfer must not drop");
        assert_eq!(r.baked, 12, "every frame of the track reaches the file");
        assert_eq!(r.tracks, vec![1]);
        // A description imports no file, so there are no conventions to report (`CLI-10`).
        assert_eq!(r.target_import, None);
        assert_eq!(r.target, "foreign");
        // The foreign character has bones nothing drives (the inserted twist) and the
        // canonical rig has bones it does not have, which is what "not the identity case"
        // means here.
        assert!(
            r.driven < r.target_bones,
            "{} of {}",
            r.driven,
            r.target_bones
        );
        assert_eq!(r.target_bones, Rig::canonical().len() - 3 + 1);
        assert!(
            r.keys.values().sum::<usize>() > 0,
            "something must be keyed"
        );

        // `mocap-io`'s own structural rules for a clip, as its `gltf` tests state them: the
        // binary chunk is four-byte aligned, every view fits inside it, the skin covers `root`
        // plus one node per bone, every animation channel targets a node that exists, and the
        // shared input accessor carries one time per frame.
        let bytes = std::fs::read(&out).expect("the glb exists");
        let (doc, bin) = mocap_io::gltf::read_glb(&bytes).expect("a glb mocap-io can read");
        let nodes = doc["nodes"].as_array().expect("nodes");
        // `root`, one node per bone, and the placeholder mesh the skin binds to.
        assert_eq!(nodes.len(), r.target_bones + 2);
        let skin = &doc["skins"][0];
        assert_eq!(
            skin["joints"].as_array().expect("joints").len(),
            r.target_bones + 1,
            "the skin covers root and every bone"
        );
        assert_eq!(skin["skeleton"], 0);
        assert!(bin.len().is_multiple_of(4), "the binary chunk is aligned");
        for v in doc["bufferViews"].as_array().expect("views") {
            let offset = v["byteOffset"].as_u64().unwrap_or(0) as usize;
            let length = v["byteLength"].as_u64().expect("byteLength") as usize;
            assert!(offset + length <= bin.len(), "a view runs past the buffer");
        }
        let animation = &doc["animations"][0];
        let samplers = animation["samplers"].as_array().expect("samplers");
        for ch in animation["channels"].as_array().expect("channels") {
            let node = ch["target"]["node"].as_u64().expect("node") as usize;
            assert!(node < nodes.len(), "a channel targets node {node}");
            assert!((ch["sampler"].as_u64().expect("sampler") as usize) < samplers.len());
        }
        let input = samplers[0]["input"].as_u64().expect("input") as usize;
        assert_eq!(doc["accessors"][input]["count"].as_u64(), Some(12));
        let bones: Vec<&str> = nodes.iter().filter_map(|n| n["name"].as_str()).collect();
        assert!(bones.contains(&"mixamorig:Hips"), "{bones:?}");
        assert!(bones.contains(&"mixamorig:NeckTwist"), "{bones:?}");
        assert!(!bones.contains(&"upper_chest"), "the dropped bone is gone");
    }

    /// `--target` reads an **armature** as well as a description (`IO-6`): the same bake, onto a
    /// character that is a BVH hierarchy rather than a diff against the Canonical Rig.
    ///
    /// This is the half of the acceptance criterion that is this crate's: the importer is
    /// `mocap-io`'s and the conformance verdict is `mocap-retarget`'s, and what is asserted
    /// here is that the command accepts the file, drives the character the file describes, and
    /// writes that character's bone names into the `.glb` -- the foreign skeleton, not the
    /// canonical one.
    #[test]
    fn a_take_bakes_onto_an_imported_armature() {
        let take = tmp("armature.take");
        let out = tmp("armature.glb");
        let target = tmp("imported.bvh");
        write_take(&take, 8);
        std::fs::write(&target, crate::target::tests::foreign_bvh()).expect("write target");
        let r = run_bake(&options(&take, &target, &out, 0.0)).expect("bake");
        assert_eq!(r.baked, 8);
        assert_eq!(r.target, "imported", "the file stem names the character");
        assert_eq!(r.target_bones, Rig::canonical().len());
        assert_eq!(r.driven, r.target_bones, "the armature carries all 55");
        // Every armature bake reports the conventions it was imported under (`CLI-10`): the
        // fixture is a Y-up metre export, so the guess is 1.0 and no flag overrode it.
        let Some(crate::target::Imported::Hierarchy(c)) = r.target_import else {
            panic!("an armature bake reports the conventions it was read under")
        };
        assert!(!c.z_up && !c.explicit && !c.overrode_the_guess());
        assert_eq!(c.unit_scale, 1.0);
        assert!((1.5..2.0).contains(&c.height), "{} m", c.height);

        let bytes = std::fs::read(&out).expect("the glb exists");
        let (doc, _) = mocap_io::gltf::read_glb(&bytes).expect("a glb mocap-io can read");
        let nodes = doc["nodes"].as_array().expect("nodes");
        // `root`, one node per bone, and the placeholder mesh.
        assert_eq!(nodes.len(), r.target_bones + 2);
        let names: Vec<&str> = nodes.iter().filter_map(|n| n["name"].as_str()).collect();
        assert!(names.contains(&"mixamorig:Hips"), "{names:?}");
        assert!(names.contains(&"vendor_upper_chest"), "{names:?}");
        assert!(
            !names.contains(&"pelvis"),
            "the canonical names are not here"
        );
    }

    /// `--target` reads a **glTF skin** as well (`CLI-11`): the same bake, onto a character
    /// that is a `.glb` skin rather than a BVH hierarchy or a diff against the Canonical Rig.
    ///
    /// This is the acceptance criterion at the command level. The character is the same
    /// canonical export the `.bvh` bake above uses, written to the other format, and the whole
    /// slice runs on it: **56** bones arrive, **55** are driven, every frame reaches the file,
    /// and the `.glb` carries the target's foreign bone names and not the canonical ones.
    ///
    /// The extra bone is `root`, the root motion bone this crate's glTF writer puts above the 55
    /// deform bones; a BVH `ROOT` is the pelvis, so the same skeleton imports one bone more
    /// through a skin. Nothing drives it and the conformance report says so
    /// (`target::tests::a_gltf_skin_loads_as_a_target_character`).
    ///
    /// And the run reports what the lengths came from: 55 stated, 1 derived, 0 assumed, which is
    /// the reporting clause of the criterion. A file not written here states none of them, and
    /// the counts are what make that visible rather than silent -- the same reason `CLI-10`
    /// reports the unit guess it replaced.
    #[test]
    fn a_take_bakes_onto_an_imported_skin() {
        let take = tmp("skin.take");
        let out = tmp("skin.glb");
        let target = tmp("imported_skin.glb");
        write_take(&take, 8);
        std::fs::write(&target, crate::target::tests::foreign_glb()).expect("write target");
        let r = run_bake(&options(&take, &target, &out, 0.0)).expect("bake");
        assert_eq!(r.baked, 8);
        assert_eq!(
            r.target, "imported_skin",
            "the file stem names the character"
        );
        assert_eq!(r.target_bones, Rig::canonical().len() + 1, "`root` as well");
        assert_eq!(r.driven, Rig::canonical().len(), "all 55, and only those");
        let Some(crate::target::Imported::Skin(l)) = r.target_import else {
            panic!("a skin bake reports what its lengths came from")
        };
        assert_eq!((l.stated, l.derived, l.assumed), (55, 1, 0));
        assert_eq!(l.leaf_factor, None);
        let d = l.describe();
        assert!(d.contains("55 length(s) stated"), "{d}");
        assert!(d.contains("1 derived from a child"), "{d}");
        assert!(d.contains("0 assumed"), "{d}");
        assert_eq!(l.warning(), None, "nothing disagrees on this file");

        let bytes = std::fs::read(&out).expect("the glb exists");
        let (doc, _) = mocap_io::gltf::read_glb(&bytes).expect("a glb mocap-io can read");
        let nodes = doc["nodes"].as_array().expect("nodes");
        // `root`, one node per bone, and the placeholder mesh. The imported `root` bone is a
        // bone of the target rig, so the writer's own `root` node sits above it.
        assert_eq!(nodes.len(), r.target_bones + 2);
        let names: Vec<&str> = nodes.iter().filter_map(|n| n["name"].as_str()).collect();
        assert!(names.contains(&"mixamorig:Hips"), "{names:?}");
        assert!(names.contains(&"vendor_upper_chest"), "{names:?}");
        assert!(
            !names.contains(&"pelvis"),
            "the canonical names are not here"
        );
    }

    /// The gate's first criterion: the same request twice is the same bytes twice.
    #[test]
    fn the_same_bake_twice_is_bit_identical() {
        let take = tmp("twice.take");
        let target = foreign_target();
        write_take(&take, 10);
        let (a, b) = (tmp("twice-a.glb"), tmp("twice-b.glb"));
        let first = run_bake(&options(&take, &target, &a, 0.4)).expect("first bake");
        let second = run_bake(&options(&take, &target, &b, 0.4)).expect("second bake");
        assert_eq!(first.baked, second.baked);
        assert_eq!(
            std::fs::read(&a).expect("a"),
            std::fs::read(&b).expect("b"),
            "two bakes of one take must be the same bytes"
        );
    }

    /// The workspace's hardest contract, at the command level: `--style 0` is bitwise the
    /// unstyled path through the *whole* chain, not per crate. The comparison run differs only
    /// in that its mapper is a plain `CanonicalMapper` with no style stack over it.
    #[test]
    fn style_zero_is_bitwise_the_unstyled_path_end_to_end() {
        let take = tmp("identity.take");
        let target = foreign_target();
        write_take(&take, 10);
        let (styled, plain) = (tmp("identity-styled.glb"), tmp("identity-plain.glb"));
        run_bake(&options(&take, &target, &styled, 0.0)).expect("styled at s = 0");
        run_bake_with(&options(&take, &target, &plain, 0.0), unstyled).expect("unstyled");
        assert_eq!(
            std::fs::read(&styled).expect("styled"),
            std::fs::read(&plain).expect("plain"),
            "s = 0 must be the unstyled path, bitwise, end to end"
        );
    }

    /// The other side of that contract, and the only way this crate can *observe* which mapper
    /// the daemon configured: with the shipped stages a bake at `s = 1` differs from the
    /// unstyled path, so the style stack really is in the session a client gets (`DMN-7`).
    #[test]
    fn the_shipped_stages_style_above_zero() {
        let take = tmp("styled.take");
        let target = foreign_target();
        write_take(&take, 10);
        let (hot, plain) = (tmp("styled-hot.glb"), tmp("styled-plain.glb"));
        run_bake(&options(&take, &target, &hot, 1.0)).expect("styled at s = 1");
        run_bake_with(&options(&take, &target, &plain, 1.0), unstyled).expect("unstyled");
        assert_ne!(
            std::fs::read(&hot).expect("hot"),
            std::fs::read(&plain).expect("plain"),
            "the default stages must style at s = 1, or `--style` means nothing"
        );
    }

    #[test]
    fn a_style_outside_the_range_is_refused_without_a_daemon() {
        let take = tmp("range.take");
        for s in [-0.1, 1.1, f32::NAN] {
            let opts = options(&take, Path::new("foreign.toml"), Path::new("o.glb"), s);
            let err = opts.check().expect_err("outside [0, 1]");
            assert!(err.contains("--style"), "{err}");
            assert!(run_bake(&opts).is_err(), "s = {s}");
        }
        options(&take, Path::new("t.toml"), Path::new("o.glb"), 0.0)
            .check()
            .expect("zero is the default and the baseline");
    }

    /// A non-conformant target is refused with `mocap-retarget`'s own conformance report, and
    /// before the daemon is started: nothing is baked and nothing is written.
    #[test]
    fn a_non_conformant_target_is_refused_with_the_conformance_report() {
        let take = tmp("refused.take");
        let out = tmp("refused.glb");
        let target = tmp("broken.toml");
        write_take(&take, 4);
        let _ = std::fs::remove_file(&out);
        std::fs::write(&target, crate::target::tests::foreign_without("thigh_r"))
            .expect("write target");
        let err = run_bake(&options(&take, &target, &out, 0.0)).expect_err("cannot conform");
        let message = err.to_string();
        assert!(message.contains("not conformant"), "{message}");
        assert!(message.contains("thigh_r"), "{message}");
        assert!(!out.exists(), "a refused bake writes nothing");
    }

    #[test]
    fn a_missing_take_or_target_fails_before_anything_is_written() {
        let take = tmp("present.take");
        let out = tmp("unwritten.glb");
        write_take(&take, 4);
        let _ = std::fs::remove_file(&out);
        assert!(
            run_bake(&options(&take, &tmp("no-such-target.toml"), &out, 0.0)).is_err(),
            "a target that is not there"
        );
        assert!(!out.exists());
        assert!(
            run_bake(&options(&tmp("no-such.take"), &foreign_target(), &out, 0.0)).is_err(),
            "a take that is not there"
        );
        assert!(!out.exists());
    }

    /// The alignment is the body's own playback of the solved motion, not a copy of it: it
    /// keeps the frame count, the timing and the face, and it moves the pose.
    #[test]
    fn the_physics_stage_plays_the_motion_back_on_the_body_and_keeps_what_it_cannot_simulate() {
        let rig = Rig::canonical();
        let frames: Vec<PoseFrame> = (0..8)
            .map(|i| {
                let mut p = mocap_rig::rest_pose(&rig);
                p.rotations[rig.idx("forearm_l")] =
                    Quat::from_axis_angle([1.0, 0.0, 0.0], 0.1 * i as f32);
                let mut pose = p;
                pose.face = vec![0.25; 52];
                PoseFrame {
                    track_id: 1,
                    frame_index: i,
                    timestamp: i as f64 / FPS,
                    skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
                    face_set: Some(mocap_core::topology::ARKIT_52.into()),
                    pose,
                    confidence: vec![],
                    contacts: vec![],
                }
            })
            .collect();
        let out = align(&frames).expect("align");
        assert_eq!(out.len(), frames.len());
        for (a, b) in frames.iter().zip(&out) {
            assert_eq!(a.frame_index, b.frame_index);
            assert_eq!(a.timestamp, b.timestamp);
            assert_eq!(a.pose.face, b.pose.face, "the face is not simulated");
            assert_eq!(b.pose.rotations.len(), a.pose.rotations.len());
        }
        // Twice over the same input is the same output: the backend carries no hidden state
        // between runs and the stand-in is deterministic.
        assert_eq!(out, align(&frames).expect("align again"));
        // And it is a simulation rather than a pass-through: the body lags its target.
        let moved = out
            .iter()
            .zip(&frames)
            .any(|(a, b)| a.pose.rotations != b.pose.rotations);
        assert!(moved, "the physics stage must do something");
    }

    /// Blender's own binary, or `None` when this test should skip, following the conventions of
    /// `mocap-io`'s `tests/blender_gltf.rs`.
    ///
    /// Shared with `crate::rollout`'s Blender check (`RL-7`), which bakes a rollout and asks
    /// the same consumer the same question about it.
    pub(crate) fn blender_binary() -> Option<String> {
        let configured = std::env::var("MOCAP_BLENDER").unwrap_or_default();
        if configured == "skip" {
            eprintln!("SKIP: MOCAP_BLENDER=skip");
            return None;
        }
        let candidate = if configured.is_empty() {
            "blender".to_string()
        } else {
            configured
        };
        let usable = Process::new(&candidate)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if usable {
            return Some(candidate);
        }
        eprintln!(
            "SKIP: `{candidate}` would not run, so a bake cannot be checked against a real \
             consumer. Install Blender, set MOCAP_BLENDER=<path>, or MOCAP_BLENDER=skip."
        );
        None
    }

    /// The deliverable against a real consumer: Blender imports the baked `.glb` and
    /// reconstructs the *target* character — its bone names, its hierarchy, its frame count.
    ///
    /// This says nothing about the motion. `mocap-io`'s `blender_gltf.rs` is where the
    /// exporter's geometry is validated against Blender bone by bone; what is new here is that
    /// the file this *command* writes, on a foreign rig, is one Blender accepts.
    #[test]
    fn blender_imports_the_bake_and_rebuilds_the_target_character() {
        let Some(bin) = blender_binary() else { return };
        let take = tmp("blender.take");
        let out = tmp("blender.glb");
        let report_path = tmp("blender-report.txt");
        write_take(&take, 6);
        let _ = std::fs::remove_file(&report_path);
        let r = run_bake(&options(&take, &foreign_target(), &out, 0.0)).expect("bake");
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("bake_blender.py");
        let output = Process::new(&bin)
            .args(["-b", "--factory-startup", "--python"])
            .arg(&script)
            .arg("--")
            .arg(&out)
            .arg(&report_path)
            .output()
            .expect("run blender");
        assert!(
            report_path.exists(),
            "blender wrote no report:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        // `<key>=<value>` per line rather than JSON: this crate has no JSON reader of its own
        // and a bake is not a reason to give it one.
        let report = std::fs::read_to_string(&report_path).expect("report");
        let field = |key: &str| -> Vec<&str> {
            report
                .lines()
                .filter_map(|l| l.split_once('='))
                .filter(|(k, _)| *k == key)
                .map(|(_, v)| v)
                .collect()
        };
        assert_eq!(field("armatures"), vec!["1"], "{report}");
        let bones = field("bone");
        // Blender names the root bone and every target bone; the placeholder mesh is not one.
        assert_eq!(bones.len(), r.target_bones + 1, "{bones:?}");
        for expected in ["mixamorig:Hips", "mixamorig:Head", "mixamorig:NeckTwist"] {
            assert!(
                bones.contains(&expected),
                "{expected} missing from {bones:?}"
            );
        }
        assert!(
            !field("action").is_empty(),
            "the import must carry animation"
        );
        assert_eq!(field("frames"), vec!["6"], "one key per baked frame");
    }
}
