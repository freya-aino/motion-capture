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
//!
//! # Which clips it reaches
//!
//! All ten `mocap_rl::clips` generates (`CLI-8`; `crawl` since `RL-12`): `stand`, `sway`,
//! `step_in_place`, `walk`, `run`, `turn`, `crouch`, `jump`, `sit` and `crawl`. [`ClipKind::name`] is the generator's own name, so
//! the value `--clip` takes, the Take's name and the function that made it are one string, and
//! `every_clip_mocap_rl_generates_is_namable` asserts the three sets agree against the source of
//! `mocap_rl::clips` itself.

use mocap_core::mode::Mode;
use mocap_io::take::{TakeHeader, TakeWriter};
use mocap_physics::{Body, KinematicBackend};
use mocap_rl::env::{TrackingEnv, TrackingEnvConfig};
use mocap_rl::export::{ExportConfig, FrameDebug, RolloutStep};
use mocap_rl::metrics::{Evaluation, Zero, evaluate_exported, replay_exported};
use std::path::PathBuf;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// Which procedural clip the rollout tracks: every generator `mocap_rl::clips` has, because the
/// command that turns a rollout into something a human can look at has to reach the whole skill
/// set (`CLI-8`).
///
/// Most of each clip's shape is fixed here — the cycle count, the gait speeds, the yaw, the
/// take-off speed — because this is an inspection command and a clip with a dial on every
/// parameter would be a training configuration. The exceptions are the two parameters that
/// change *which pose* the clip is rather than how fast it is taken: `--depth` for [`Self::Crouch`]
/// and [`Self::Jump`], and `--flexion` for [`Self::Sit`]. See [`ClipParam`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum ClipKind {
    /// Stand still, 60 frames.
    Stand,
    /// Two cycles of weight shifting, both feet planted.
    Sway,
    /// Two cycles of stepping without going anywhere.
    #[value(name = "step_in_place", alias = "step-in-place")]
    StepInPlace,
    /// Two gait cycles at 0.4 m/s.
    Walk,
    /// Two gait cycles at 0.6 m/s, inside `MAX_RUN_SPEED` (0.625 m/s).
    Run,
    /// Two cycles turning in place by 0.9 rad each.
    Turn,
    /// Two cycles of a crouch `--depth` metres deep (default 0.12).
    Crouch,
    /// One jump: a `--depth`-metre wind-up (default 0.12) and a take-off at 1.5 m/s.
    Jump,
    /// Sitting on the floor, 60 frames, at a hip `--flexion` in radians (default 1.4985).
    Sit,
    /// Two cycles of a crawl on hands and knees at 0.3 m/s, inside `MAX_CRAWL_SPEED`
    /// (0.526 m/s).
    Crawl,
}

/// A clip-specific parameter this command exposes, and the clips that take one.
///
/// Both are bounds `mocap_rl::clips` **clamps** rather than merely records, which is why they
/// are refused here instead of being passed through: a `--depth` of 0.15 reaches `crouch` as
/// 0.1323 and the clip is not the one the flag asked for, with nothing on the way to say so.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipParam {
    /// Crouch or wind-up depth in metres, in `(0, MAX_CROUCH_DROP]`.
    Depth,
    /// Hip flexion of a sit in radians, at or above `MIN_SIT_FLEXION`.
    Flexion,
}

impl ClipParam {
    pub fn flag(self) -> &'static str {
        match self {
            ClipParam::Depth => "--depth",
            ClipParam::Flexion => "--flexion",
        }
    }
}

/// Default crouch and wind-up depth, inside `MAX_CROUCH_DROP` (0.1323 m) rather than at it, so
/// the default clip is one neither generator clamps. The 0.15 m this command used before
/// `CLI-8` was clamped on every run.
const DEFAULT_DEPTH: f32 = 0.12;
/// Default hip flexion: the shallow end of the sit family, which is the long-sit whose contact
/// set (pelvis and both shins) is the whole of what `RL-9` added.
const DEFAULT_FLEXION: f32 = mocap_rl::clips::MIN_SIT_FLEXION;
/// Frames of a static clip (`stand`, `sit`), which hold one pose and have no cycle.
const STATIC_FRAMES: usize = 60;
/// Cycles of every periodic clip.
const CYCLES: usize = 2;
/// Walk speed. A cycle's half-stride is `speed * CYCLE_FRAMES / FPS / 2`, so `MAX_HALF_STRIDE`
/// (0.25 m) is reached at 0.4167 m/s.
const WALK_SPEED: f32 = 0.4;
/// Run speed, inside `MAX_RUN_SPEED` = 0.625 m/s. Before `CLI-8` this was 2.0 m/s, which is
/// 3.2x the stride the leg can reach; the clip was produced and was not a run.
const RUN_SPEED: f32 = 0.6;
/// Yaw per cycle of `turn`: `CYCLES * TURN_YAW` = 1.8 rad, inside `MAX_TURN` (pi), and half of
/// it per step, inside `MAX_YAW_PER_STEP` (0.996).
const TURN_YAW: f32 = 0.9;
/// Take-off speed of `jump`, inside `max_takeoff_speed(DEFAULT_DEPTH)` = 2.17 m/s.
const JUMP_SPEED: f32 = 1.5;
/// Crawl speed, inside `MAX_CRAWL_SPEED` = 0.526 m/s, which `mocap_rl::clips::crawl` clamps
/// to: past it a planted hand turns on its wrist. Fixed here, like the walk's, so the default
/// clip is one the generator does not clamp.
const CRAWL_SPEED: f32 = 0.3;

impl ClipKind {
    /// Every clip, in the order `mocap_rl::clips` generates them.
    pub const ALL: [ClipKind; 10] = [
        ClipKind::Stand,
        ClipKind::Sway,
        ClipKind::StepInPlace,
        ClipKind::Walk,
        ClipKind::Run,
        ClipKind::Turn,
        ClipKind::Crouch,
        ClipKind::Jump,
        ClipKind::Sit,
        ClipKind::Crawl,
    ];

    /// The name of the `mocap_rl::clips` generator this clip is, which is also the value
    /// `--clip` takes and the name the Take carries.
    pub fn name(&self) -> &'static str {
        match self {
            ClipKind::Stand => "stand",
            ClipKind::Sway => "sway",
            ClipKind::StepInPlace => "step_in_place",
            ClipKind::Walk => "walk",
            ClipKind::Run => "run",
            ClipKind::Turn => "turn",
            ClipKind::Crouch => "crouch",
            ClipKind::Jump => "jump",
            ClipKind::Sit => "sit",
            ClipKind::Crawl => "crawl",
        }
    }

    /// The clip-specific parameters this clip takes. Every other parameter of it is fixed.
    pub fn params(&self) -> &'static [ClipParam] {
        match self {
            ClipKind::Crouch | ClipKind::Jump => &[ClipParam::Depth],
            ClipKind::Sit => &[ClipParam::Flexion],
            _ => &[],
        }
    }

    fn build(&self, body: &Body, p: &ClipArgs) -> mocap_rl::clips::Clip {
        use mocap_rl::clips as c;
        match self {
            ClipKind::Stand => c::stand(body, STATIC_FRAMES),
            ClipKind::Sway => c::sway(body, CYCLES),
            ClipKind::StepInPlace => c::step_in_place(body, CYCLES),
            ClipKind::Walk => c::walk(body, CYCLES, WALK_SPEED),
            ClipKind::Run => c::run(body, CYCLES, RUN_SPEED),
            ClipKind::Turn => c::turn(body, CYCLES, TURN_YAW),
            ClipKind::Crouch => c::crouch(body, CYCLES, p.depth),
            ClipKind::Jump => c::jump(body, JUMP_SPEED, p.depth),
            ClipKind::Sit => c::sit(body, STATIC_FRAMES, p.flexion),
            ClipKind::Crawl => c::crawl(body, CYCLES, CRAWL_SPEED),
        }
    }
}

/// The clip-specific parameters, resolved: what the flags asked for, or the default.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ClipArgs {
    depth: f32,
    flexion: f32,
}

/// Resolves `--depth` and `--flexion` against the clip, and refuses rather than hand a
/// generator a value it would clamp.
///
/// Two rules, and the second is the point of `CLI-8`:
///
/// 1. A parameter the clip does not take is a wrong request, not a silent no-op.
/// 2. A parameter outside its generator's **clamped** bound is refused, naming the bound: the
///    clip would still be produced and every frame of it would still be legal, but it would not
///    be the clip the flag named. The bounds that are only *recorded* in `mocap_rl::clips`
///    (`MAX_SIT_FLEXION`, `MAX_HALF_STRIDE`) are not refused here — they are reported on the
///    run instead, in [`Rolled::unfaithful`].
fn clip_args(clip: ClipKind, depth: Option<f32>, flexion: Option<f32>) -> Result<ClipArgs, String> {
    for (param, given) in [
        (ClipParam::Depth, depth.is_some()),
        (ClipParam::Flexion, flexion.is_some()),
    ] {
        if given && !clip.params().contains(&param) {
            let takes: Vec<&str> = ClipKind::ALL
                .iter()
                .filter(|c| c.params().contains(&param))
                .map(|c| c.name())
                .collect();
            return Err(format!(
                "{} is not a parameter of the '{}' clip; it belongs to {}",
                param.flag(),
                clip.name(),
                takes.join(" and ")
            ));
        }
    }
    let args = ClipArgs {
        depth: depth.unwrap_or(DEFAULT_DEPTH),
        flexion: flexion.unwrap_or(DEFAULT_FLEXION),
    };
    if clip.params().contains(&ClipParam::Depth)
        && !(args.depth.is_finite()
            && args.depth > 0.0
            && args.depth <= mocap_rl::clips::MAX_CROUCH_DROP)
    {
        return Err(format!(
            "--depth {} is outside (0, {}] m: `mocap_rl::clips` clamps a '{}' to \
             MAX_CROUCH_DROP = {} m, the ankle's limit, so the clip would not be the depth \
             asked for",
            args.depth,
            mocap_rl::clips::MAX_CROUCH_DROP,
            clip.name(),
            mocap_rl::clips::MAX_CROUCH_DROP
        ));
    }
    if clip.params().contains(&ClipParam::Flexion)
        && !(args.flexion.is_finite() && args.flexion >= mocap_rl::clips::MIN_SIT_FLEXION)
    {
        return Err(format!(
            "--flexion {} is below MIN_SIT_FLEXION = {} rad ({:.2} deg), which \
             `mocap_rl::clips::sit` clamps to: below it a shin goes through the floor, so the \
             clip would not be the flexion asked for",
            args.flexion,
            mocap_rl::clips::MIN_SIT_FLEXION,
            mocap_rl::clips::MIN_SIT_FLEXION.to_degrees()
        ));
    }
    Ok(args)
}

/// What a resolved parameter set says about itself on the run, and what it costs in
/// faithfulness where the bound is recorded rather than clamped.
fn clip_report(clip: ClipKind, args: &ClipArgs) -> (String, Option<String>) {
    let described = match clip.params() {
        [ClipParam::Depth] => format!("depth {} m", args.depth),
        [ClipParam::Flexion] => format!("flexion {} rad", args.flexion),
        _ => "no parameters of its own".to_string(),
    };
    let unfaithful = (clip == ClipKind::Sit && args.flexion > mocap_rl::clips::MAX_SIT_FLEXION)
        .then(|| {
            format!(
                "--flexion {} is above MAX_SIT_FLEXION = {} rad (125 deg): the hip saturates at \
                 its hard limit, so the legs are not where the flag asked. Every frame is still \
                 legal; `mocap_rl::clips` records this bound rather than clamping it.",
                args.flexion,
                mocap_rl::clips::MAX_SIT_FLEXION
            )
        });
    (described, unfaithful)
}

/// `mocap rollout`: options as parsed from the command line.
pub struct RolloutOptions {
    /// Destination Take.
    pub out: PathBuf,
    /// Clip to track.
    pub clip: ClipKind,
    /// Crouch or wind-up depth in metres; `None` is [`DEFAULT_DEPTH`]. Only the clips whose
    /// [`ClipKind::params`] name [`ClipParam::Depth`] take it.
    pub depth: Option<f32>,
    /// Hip flexion of a sit in radians; `None` is [`DEFAULT_FLEXION`].
    pub flexion: Option<f32>,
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
    /// The clip-specific parameters the run used, in words.
    pub parameters: String,
    /// What the run asked for that is past a bound `mocap_rl::clips` records rather than
    /// clamps, so the clip is legal but is not the one the flag named.
    pub unfaithful: Option<String>,
}

/// Runs the rollout, writes the Take (and the debug JSON if asked), and reports.
pub fn rollout(opts: &RolloutOptions) -> Fallible<()> {
    let r = run_rollout(opts)?;
    println!(
        "exported {} frame(s) of '{}' ({}) under {} -> {}",
        r.frames,
        opts.clip.name(),
        r.parameters,
        r.controller,
        opts.out.display()
    );
    if let Some(w) = &r.unfaithful {
        println!("clip    {w}");
    }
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
    let args = clip_args(opts.clip, opts.depth, opts.flexion)?;
    let (parameters, unfaithful) = clip_report(opts.clip, &args);
    let mut clip = opts.clip.build(&body, &args);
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
        parameters,
        unfaithful,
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
            depth: None,
            flexion: None,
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
            target_opts: Default::default(),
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
        let clip = ClipKind::Walk.build(&body, &defaults());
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
            target_opts: Default::default(),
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

    fn defaults() -> ClipArgs {
        ClipArgs {
            depth: DEFAULT_DEPTH,
            flexion: DEFAULT_FLEXION,
        }
    }

    /// `--steps 0` means the clip, and every clip the command offers can be exported.
    #[test]
    fn every_clip_exports_and_the_default_step_count_is_the_clip() {
        let dir = Scratch::new("rollout-clips");
        let body = Body::canonical();
        let mut lengths = Vec::new();
        for clip in ClipKind::ALL {
            let mut opts = options(&dir, clip, true);
            opts.debug = None;
            let r = run_rollout(&opts)
                .unwrap_or_else(|e| panic!("{} did not export: {e}", clip.name()));
            assert_eq!(
                r.frames as usize,
                clip.build(&body, &defaults()).len() - 1,
                "{}",
                clip.name()
            );
            assert!(
                r.unfaithful.is_none(),
                "{}: {:?}",
                clip.name(),
                r.unfaithful
            );
            lengths.push(format!("{} {}", clip.name(), r.frames));
        }
        eprintln!("CLI-8: {}", lengths.join(", "));
    }

    /// `CLI-8`'s point: a clip added to `mocap_rl::clips` cannot be silently unreachable here.
    ///
    /// `clips::all()` is that module's own statement of what the clip set is -- the list its
    /// faithfulness tests run over -- and this calls it. It was private to `mocap-rl`'s test
    /// module when `CLI-8` landed, so this assertion read the source text instead; it is public
    /// now, with a doc comment saying this is what it is public *for*, so the check no longer
    /// depends on how that file happens to be formatted. A generator added there and left out
    /// of [`ClipKind`] fails this test, and so does a [`ClipKind`] variant naming a clip
    /// `mocap_rl` does not produce.
    #[test]
    fn every_clip_mocap_rl_generates_is_namable() {
        use std::collections::BTreeSet;

        let body = mocap_physics::Body::canonical();
        let generated: BTreeSet<String> = mocap_rl::clips::all(&body)
            .into_iter()
            .map(|c| c.name)
            .collect();
        let namable: BTreeSet<String> = ClipKind::ALL.iter().map(|c| c.name().to_owned()).collect();

        assert_eq!(
            namable,
            generated,
            "`mocap rollout --clip` reaches {} of the {} clips `mocap_rl::clips` generates",
            namable.intersection(&generated).count(),
            generated.len()
        );
        eprintln!("CLI-8: {} clips namable: {:?}", namable.len(), namable);
    }

    /// The clip-specific parameters reach the generator, and a value the generator would
    /// *clamp* is refused instead of quietly producing another clip.
    #[test]
    fn a_clamped_clip_parameter_is_refused_rather_than_silently_moved() {
        use mocap_rl::clips::{MAX_CROUCH_DROP, MAX_SIT_FLEXION, MIN_SIT_FLEXION};
        // Reachable: a depth and a flexion inside their bounds change the clip.
        let body = Body::canonical();
        let shallow = ClipKind::Sit.build(
            &body,
            &clip_args(ClipKind::Sit, None, Some(MIN_SIT_FLEXION)).expect("the shallow end"),
        );
        let deep = ClipKind::Sit.build(
            &body,
            &clip_args(ClipKind::Sit, None, Some(2.0)).expect("a legal flexion"),
        );
        assert_ne!(
            shallow.pose(0).rotations,
            deep.pose(0).rotations,
            "--flexion must reach `sit`"
        );
        let thin = ClipKind::Crouch.build(
            &body,
            &clip_args(ClipKind::Crouch, Some(0.02), None).expect("a legal depth"),
        );
        let thick = ClipKind::Crouch.build(
            &body,
            &clip_args(ClipKind::Crouch, Some(MAX_CROUCH_DROP), None).expect("the bound itself"),
        );
        // The lowest the pelvis gets, not a fixed frame: the dip is a phase of the cycle and
        // the two clips are the same length, so the deepest frame is what the flag changes.
        let lowest = |c: &mocap_rl::clips::Clip| {
            (0..c.len()).fold(f32::MAX, |m, i| m.min(c.pose(i).root_position[1]))
        };
        assert!(
            lowest(&thick) < lowest(&thin) - 0.05,
            "--depth must reach `crouch`: {} m against {} m",
            lowest(&thick),
            lowest(&thin)
        );
        eprintln!(
            "CLI-8: --depth 0.02 dips the pelvis to {} m and --depth {MAX_CROUCH_DROP} to {} m",
            lowest(&thin),
            lowest(&thick)
        );

        // Refused: past a clamped bound, for both clips that take a depth.
        for clip in [ClipKind::Crouch, ClipKind::Jump] {
            for bad in [0.15, 0.0, -1.0, f32::NAN, f32::INFINITY] {
                assert!(
                    clip_args(clip, Some(bad), None).is_err(),
                    "{} must refuse --depth {bad}",
                    clip.name()
                );
            }
        }
        let e = clip_args(ClipKind::Crouch, Some(0.15), None).expect_err("0.15 m is clamped");
        assert!(e.contains("MAX_CROUCH_DROP") && e.contains("0.1323"), "{e}");
        let e = clip_args(ClipKind::Jump, Some(0.0), None).expect_err("a jump of no depth");
        assert!(e.contains("MAX_CROUCH_DROP"), "{e}");
        let e = clip_args(ClipKind::Sit, None, Some(1.0)).expect_err("below the shin's limit");
        assert!(e.contains("MIN_SIT_FLEXION") && e.contains("1.4985"), "{e}");

        // A parameter the clip does not take is a wrong request, not a no-op.
        let e = clip_args(ClipKind::Walk, Some(0.1), None).expect_err("a walk has no depth");
        assert!(e.contains("crouch and jump"), "{e}");
        let e = clip_args(ClipKind::Crouch, None, Some(2.0)).expect_err("a crouch has no flexion");
        assert!(e.contains("--flexion") && e.contains("sit"), "{e}");

        // The bound `mocap_rl::clips` only *records* is reported, not refused.
        let args = clip_args(ClipKind::Sit, None, Some(MAX_SIT_FLEXION + 0.1))
            .expect("the upper sit bound is recorded, not clamped");
        let (described, unfaithful) = clip_report(ClipKind::Sit, &args);
        assert!(described.contains("flexion"), "{described}");
        let note = unfaithful.expect("past MAX_SIT_FLEXION the run must say so");
        assert!(note.contains("MAX_SIT_FLEXION"), "{note}");
        // And the defaults are inside every clamped bound, so no default run is clamped.
        for clip in ClipKind::ALL {
            let args =
                clip_args(clip, None, None).unwrap_or_else(|e| panic!("{}: {e}", clip.name()));
            assert!(clip_report(clip, &args).1.is_none(), "{}", clip.name());
        }
    }
}
