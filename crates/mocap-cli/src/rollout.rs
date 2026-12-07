//! `mocap rollout`: an RL rollout written out as a Take, so it can be baked and looked at
//! (`RL-7`).
//!
//! ```text
//! procedural clip -> TrackingEnv (KinematicBackend) -> rollout export -> .take
//!                                                   \-> per-frame debug records -> .json
//! ```
//!
//! The Take this writes is an ordinary Transfer Take — world-space canonical body
//! observations, one subject per environment — so `mocap bake` takes it with no special case
//! and the physics stage's own output lands in a `.glb` a consumer reads.
//!
//! **Why a subcommand of its own rather than a flag on `mocap eval`.** `eval` reports
//! validation metrics for a `mocap-train` *run specification* (see [`crate::train`]): a
//! supervised run, a checkpoint, a dataset. An RL rollout shares nothing with it — no run
//! TOML, no checkpoint, no dataset — and hanging `--export` off it would have one subcommand
//! mean two unrelated things.
//!
//! # What a rollout is here, and what it is not
//!
//! There is no trained policy in this workspace and no solver, so:
//!
//! - the controller is the **zero action** (every joint held at rest) unless `--replay` is
//!   given, in which case there is no controller at all and the body *is* the clip;
//! - the backend is `KinematicBackend`, which has no articulated-body inertia and no
//!   constraint solver;
//! - the reference is a procedural clip, not motion capture.
//!
//! So an exported rollout shows what the implementation did, and nothing about motion
//! quality. The command says so on every run.

use mocap_core::mode::Mode;
use mocap_io::take::{TakeHeader, TakeWriter};
use mocap_physics::{Body, KinematicBackend};
use mocap_rl::env::{TrackingEnv, TrackingEnvConfig};
use mocap_rl::export::{ExportConfig, FrameDebug, RolloutStep};
use mocap_rl::metrics::{Evaluation, Zero, evaluate_exported, replay_exported};
use std::path::PathBuf;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// Which procedural clip the rollout tracks. The parameters are fixed: this is an inspection
/// command, and a clip with a dial on it would be a training configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ClipKind {
    /// Stand still.
    Stand,
    /// Two gait cycles at 0.4 m/s.
    Walk,
    /// Two gait cycles at 2.0 m/s.
    Run,
    /// Two cycles of a 0.15 m crouch.
    Crouch,
}

impl ClipKind {
    pub fn name(&self) -> &'static str {
        match self {
            ClipKind::Stand => "stand",
            ClipKind::Walk => "walk",
            ClipKind::Run => "run",
            ClipKind::Crouch => "crouch",
        }
    }

    fn build(&self, body: &Body) -> mocap_rl::clips::Clip {
        match self {
            ClipKind::Stand => mocap_rl::clips::stand(body, 60),
            ClipKind::Walk => mocap_rl::clips::walk(body, 2, 0.4),
            ClipKind::Run => mocap_rl::clips::run(body, 2, 2.0),
            ClipKind::Crouch => mocap_rl::clips::crouch(body, 2, 0.15),
        }
    }
}

/// `mocap rollout`: options as parsed from the command line.
pub struct RolloutOptions {
    /// Destination Take.
    pub out: PathBuf,
    /// Clip to track.
    pub clip: ClipKind,
    /// Control steps to run. `0` means the clip's own length.
    pub steps: usize,
    /// Write the per-frame debug records here as JSON as well as into the Take's metadata.
    pub debug: Option<PathBuf>,
    /// Export the controller-free kinematic replay instead of a simulated rollout.
    pub replay: bool,
}

/// What one rollout export did.
#[derive(Clone, Debug, PartialEq)]
pub struct Rolled {
    /// Frames written to the Take: one per control step.
    pub frames: u64,
    /// Subject records written, i.e. steps that still had a body to export. Lower than
    /// `frames` exactly when an episode ended mid-run.
    pub poses: u64,
    /// Debug records written: one per control step per environment.
    pub records: usize,
    /// Steps on which an episode ended.
    pub terminated: usize,
    /// The harness's own summary of the same run.
    pub evaluation: Evaluation,
    /// What drove the body.
    pub controller: &'static str,
}

/// Runs the rollout, writes the Take (and the debug JSON if asked), and reports.
pub fn rollout(opts: &RolloutOptions) -> Fallible<()> {
    let r = run_rollout(opts)?;
    println!(
        "exported {} frame(s) of '{}' under {} -> {}",
        r.frames,
        opts.clip.name(),
        r.controller,
        opts.out.display()
    );
    println!(
        "frames  {} step(s), {} with a pose, {} ended an episode; {} debug record(s)",
        r.frames, r.poses, r.terminated, r.records
    );
    let e = &r.evaluation;
    println!(
        "metrics tracking {:.4} rad, drift {:.4} m, skate {:.4} m, penetration {:.4} m, \
         energy {:.4} W, falls {}",
        e.tracking_error, e.root_drift, e.foot_skate, e.penetration, e.energy, e.fall_rate
    );
    if let Some(p) = &opts.debug {
        println!("debug   {}", p.display());
    }
    println!(
        "note    bake it with `mocap bake {} --target <rig.toml> --out <out.glb>`. This \
         proves the export, not the motion: there is no trained policy here (the controller \
         is the zero action unless --replay), no solver (KinematicBackend has no articulated \
         inertia and no constraints) and no corpus (the reference is a procedural clip).",
        opts.out.display()
    );
    Ok(())
}

/// The export itself, separated from printing so the tests can assert on the result.
pub fn run_rollout(opts: &RolloutOptions) -> Fallible<Rolled> {
    let body = Body::canonical();
    let mut clip = opts.clip.build(&body);
    let steps = if opts.steps == 0 {
        clip.len().saturating_sub(1)
    } else {
        opts.steps
    };
    if steps == 0 {
        return Err("a rollout needs at least one control step".into());
    }
    if opts.replay && steps + 1 < clip.len() {
        // The replay path has no step budget of its own -- the body *is* the clip, so the
        // clip's length is the run's -- so `--steps` is honoured by shortening the clip.
        // `frames[0]` is the state step 0 is measured against, hence `steps + 1`.
        clip.frames.truncate(steps + 1);
        clip.contacts.truncate(steps + 1);
        // A clip that no longer closes its cycle is no longer periodic, and saying so keeps
        // `Clip::pose` from wrapping an index past the end back to the start.
        clip.periodic = false;
    }
    let mut writer = TakeWriter::create(
        &opts.out,
        TakeHeader::new(format!("rollout-{}", opts.clip.name()), Mode::Transfer),
    )?;
    let mut records: Vec<FrameDebug> = Vec::new();
    let mut poses: u64 = 0;
    let mut failure: Option<mocap_io::take::TakeError> = None;
    let export = ExportConfig::new(
        format!("rollout-{}", opts.clip.name()),
        f64::from(clip.dt()),
    );

    let evaluation = {
        let mut sink = |step: RolloutStep<'_>| {
            records.extend_from_slice(step.debug);
            poses += step.frame.subjects.len() as u64;
            if failure.is_none()
                && let Err(e) = writer.push(step.frame)
            {
                failure = Some(e);
            }
        };
        if opts.replay {
            replay_exported(&body, &clip, &export, &mut sink)
        } else {
            let cfg = TrackingEnvConfig {
                dt: clip.dt(),
                // Frame zero, not a random one: an export is read in order, and a rollout
                // that started in the middle of the clip would look like a cut.
                reference_state_init: false,
                ..TrackingEnvConfig::default()
            };
            let mut env =
                TrackingEnv::new(KinematicBackend::new(body.clone(), 1), clip.clone(), cfg)?;
            evaluate_exported(&mut env, &mut Zero, steps, &export, &mut sink)
        }
    };
    if let Some(e) = failure {
        // A Take that was refused mid-stream has no index and no trailer, so what is on disk
        // is not a Take. Take it away rather than leave a reader to discover that.
        drop(writer);
        let _ = std::fs::remove_file(&opts.out);
        return Err(Box::new(e));
    }
    let index = writer.finish()?;
    if let Some(path) = &opts.debug {
        std::fs::write(path, mocap_rl::export::debug_json(&records))
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(Rolled {
        frames: index.frames,
        poses,
        records: records.len(),
        terminated: records.iter().filter(|d| !d.has_pose()).count(),
        evaluation,
        controller: if opts.replay {
            "the kinematic replay (no controller)"
        } else {
            "the zero action"
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bake::{BakeOptions, run_bake};
    use mocap_core::math::Quat;
    use mocap_io::take::TakeReader;

    /// A temporary directory that removes itself.
    ///
    /// The rest of this crate's tests key a directory on the process id and leave it behind;
    /// a rollout export plus a bake is tens of megabytes a run, so this one cleans up on
    /// drop, including when a test panics.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Scratch {
            static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir =
                std::env::temp_dir().join(format!("mocap-cli-{name}-{}-{n}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("temp dir");
            Scratch(dir)
        }

        fn join(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }

        /// The foreign target description the `CLI-3` bake tests use, written where a user
        /// would put it.
        fn foreign_target(&self) -> PathBuf {
            let path = self.join("foreign.toml");
            std::fs::write(&path, crate::target::tests::foreign_toml()).expect("write target");
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn options(dir: &Scratch, clip: ClipKind, replay: bool) -> RolloutOptions {
        RolloutOptions {
            out: dir.join(&format!("{}.take", clip.name())),
            clip,
            steps: 0,
            debug: Some(dir.join("debug.json")),
            replay,
        }
    }

    fn read_frames(path: &std::path::Path) -> Vec<mocap_core::stream::Frame> {
        let mut reader = TakeReader::open(path).expect("open the take");
        (0..reader.frames())
            .map(|i| reader.frame(i).expect("a frame"))
            .collect()
    }

    /// The acceptance criterion of `RL-7`, end to end: a rollout is exported as a Take, the
    /// real bake path takes it, and the glTF carries the animation.
    #[test]
    fn a_replayed_rollout_exports_as_a_take_the_bake_turns_into_a_gltf() {
        let dir = Scratch::new("rollout-bake");
        // A fixed, short run: the export is linear in the step count and the bake is not
        // cheap, so a longer one would cost the suite minutes to assert nothing more.
        let opts = RolloutOptions {
            steps: 24,
            ..options(&dir, ClipKind::Walk, true)
        };
        let r = run_rollout(&opts).expect("export");
        assert_eq!(r.frames, 24);
        assert_eq!(r.poses, r.frames, "a replay never terminates");
        assert_eq!(r.records, r.frames as usize);
        assert_eq!(r.terminated, 0);
        assert_eq!(r.evaluation.frames as u64, r.frames);

        // The Take reads back -- v2 per-record digests validated by `TakeReader::open` --
        // with the debug numbers in the metadata of the frame they describe.
        let frames = read_frames(&opts.out);
        assert_eq!(frames.len() as u64, r.frames);
        assert_eq!(frames[0].mode(), Some(Mode::Transfer));
        for (i, f) in frames.iter().enumerate() {
            assert_eq!(
                f.metadata["rl.step"],
                mocap_core::stream::Value::Int(i as i64)
            );
            assert!(f.metadata.contains_key("rl.0.rotation"), "frame {i}");
            assert_eq!(f.subjects.len(), 1);
        }

        // The bake: the real path, on the foreign target the `CLI-3` tests use.
        let out = dir.join("rollout.glb");
        let baked = run_bake(&BakeOptions {
            take: opts.out.clone(),
            target: dir.foreign_target(),
            out: out.clone(),
            style: 0.0,
        })
        .expect("bake the exported rollout");
        assert_eq!(baked.dropped, 0, "Transfer must not drop");
        assert_eq!(baked.frames_in, r.frames);
        assert_eq!(
            baked.baked as u64, r.frames,
            "every exported frame reaches the glb"
        );

        // And the glTF is well formed and animated: one time per baked frame, every channel
        // on a node that exists, and the skin over the target's bones.
        let bytes = std::fs::read(&out).expect("the glb exists");
        let (doc, bin) = mocap_io::gltf::read_glb(&bytes).expect("a glb mocap-io reads");
        let nodes = doc["nodes"].as_array().expect("nodes");
        assert_eq!(nodes.len(), baked.target_bones + 2);
        assert_eq!(
            doc["skins"][0]["joints"].as_array().expect("joints").len(),
            baked.target_bones + 1
        );
        assert!(bin.len().is_multiple_of(4));
        let animation = &doc["animations"][0];
        let samplers = animation["samplers"].as_array().expect("samplers");
        for ch in animation["channels"].as_array().expect("channels") {
            let node = ch["target"]["node"].as_u64().expect("node") as usize;
            assert!(node < nodes.len(), "a channel targets node {node}");
        }
        let input = samplers[0]["input"].as_u64().expect("input") as usize;
        assert_eq!(
            doc["accessors"][input]["count"].as_u64(),
            Some(r.frames),
            "one time per exported frame"
        );
        eprintln!(
            "RL-7: {} exported frames -> {} baked, {} target bones, {} skin joints, \
             {} nodes, {} animation channels, {} debug records",
            r.frames,
            baked.baked,
            baked.target_bones,
            baked.target_bones + 1,
            nodes.len(),
            animation["channels"].as_array().expect("channels").len(),
            r.records
        );
    }

    /// The pose survives export and read-back: what the harness rolled out and what the Take
    /// carries are the same motion.
    #[test]
    fn the_exported_pose_is_the_rollouts_own_pose() {
        let dir = Scratch::new("rollout-pose");
        let body = Body::canonical();
        let clip = ClipKind::Walk.build(&body);
        let opts = RolloutOptions {
            steps: 24,
            ..options(&dir, ClipKind::Walk, true)
        };
        run_rollout(&opts).expect("export");
        let frames = read_frames(&opts.out);
        // The *body's* rig, not `Rig::canonical()`: `Body::build` rescales the rig it is
        // given to the subject's height, so the bone lengths an exported observation's joint
        // positions were measured on are the body's. Against `Rig::canonical()` the same
        // positions are 0.1177 m out at the worst joint, which is the proportion difference
        // and not an export error.
        let rig = &body.rig;
        // A replay's step `i` is the clip's frame `i + 1` (`replay_exported`), and the
        // observation carries the pose's own rotations plus the world joint heads.
        let mut worst_rotation = 0.0f32;
        let mut worst_position = 0.0f32;
        for (i, f) in frames.iter().enumerate() {
            let want = clip.pose(i + 1);
            let world = mocap_rig::kinematics::fk(rig, want);
            let body_obs = f.subjects[0].body.as_ref().expect("a body observation");
            assert_eq!(body_obs.joints.len(), rig.len());
            for (j, m) in body_obs.joints.iter().enumerate() {
                let q = Quat(m.rotation.expect("a rotation"));
                worst_rotation =
                    worst_rotation.max(mocap_rl::reward::rotation_error(q, want.rotations[j]));
                let p = m.position.expect("a position");
                worst_position = worst_position.max(mocap_core::math::distance(p, world.heads[j]));
            }
        }
        eprintln!("worst rotation {worst_rotation} rad, worst position {worst_position} m");
        // `BodyState::to_pose(BodyState::from_pose(p))` is exact and the observation copies
        // the values, so the only error is `f32` in the root's local-to-world round trip.
        assert!(worst_rotation < 1e-5, "rotation {worst_rotation}");
        assert!(worst_position < 1e-5, "position {worst_position}");
    }

    /// The simulated path exports too, and it is the one with terminated steps in it:
    /// frames that carry a record and no pose.
    #[test]
    fn a_simulated_rollout_exports_and_records_its_terminations() {
        let dir = Scratch::new("rollout-sim");
        // Long enough that the body, which stands still under the zero action, falls more
        // than `Termination::max_root_error` behind a walk and the episode ends.
        let opts = RolloutOptions {
            steps: 120,
            ..options(&dir, ClipKind::Walk, false)
        };
        let r = run_rollout(&opts).expect("export");
        assert_eq!(r.frames, 120);
        assert_eq!(r.records, 120);
        assert_eq!(r.poses + r.terminated as u64, r.frames);
        assert!(r.terminated > 0, "the zero action must lose a walk: {r:?}");
        // The debug JSON is the same records, and the terminated ones say why.
        let json = std::fs::read_to_string(opts.debug.as_ref().expect("a debug path"))
            .expect("the debug file");
        assert!(json.contains("tracking_error"), "{json}");
        let frames = read_frames(&opts.out);
        let ended = frames
            .iter()
            .filter(|f| f.metadata.contains_key("rl.0.terminated"))
            .count();
        assert_eq!(ended, r.terminated, "a terminated step says so in the take");
        // Every step's reward reached the metadata, whether or not there was a pose.
        assert!(
            frames
                .iter()
                .all(|f| f.metadata.contains_key("rl.0.reward"))
        );
    }

    /// The criterion's intent, against a real consumer: Blender imports the `.glb` baked
    /// from an exported rollout and carries one keyframe per exported frame.
    ///
    /// The same script and the same report format as the `CLI-3` bake check
    /// (`tests/bake_blender.py`); what is new is that the file baked from a *rollout* is one
    /// Blender accepts. It says nothing about the motion.
    #[test]
    fn blender_imports_a_baked_rollout() {
        let Some(bin) = crate::bake::tests::blender_binary() else {
            return;
        };
        let dir = Scratch::new("rollout-blender");
        let opts = RolloutOptions {
            steps: 6,
            ..options(&dir, ClipKind::Walk, true)
        };
        let r = run_rollout(&opts).expect("export");
        let out = dir.join("rollout.glb");
        let report_path = dir.join("report.txt");
        let baked = run_bake(&BakeOptions {
            take: opts.out.clone(),
            target: dir.foreign_target(),
            out: out.clone(),
            style: 0.0,
        })
        .expect("bake");
        let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("bake_blender.py");
        let output = std::process::Command::new(&bin)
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
        assert_eq!(
            field("bone").len(),
            baked.target_bones + 1,
            "root plus every target bone: {report}"
        );
        assert!(
            !field("action").is_empty(),
            "the import must carry animation"
        );
        assert_eq!(
            field("frames"),
            vec![r.frames.to_string()],
            "one key per exported frame: {report}"
        );
    }

    /// `--steps 0` means the clip, and every clip the command offers can be exported.
    #[test]
    fn every_clip_exports_and_the_default_step_count_is_the_clip() {
        let dir = Scratch::new("rollout-clips");
        let body = Body::canonical();
        for clip in [
            ClipKind::Stand,
            ClipKind::Walk,
            ClipKind::Run,
            ClipKind::Crouch,
        ] {
            let mut opts = options(&dir, clip, true);
            opts.debug = None;
            let r = run_rollout(&opts)
                .unwrap_or_else(|e| panic!("{} did not export: {e}", clip.name()));
            assert_eq!(
                r.frames as usize,
                clip.build(&body).len() - 1,
                "{}",
                clip.name()
            );
        }
    }
}
