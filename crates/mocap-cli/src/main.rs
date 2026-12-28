//! Developer CLI: train, eval, export, record, replay, bake, bench, check-config (see SPEC.md).
//!
//! Every subcommand the spec defines is declared here from the start, so that each one lands by
//! filling in its handler rather than by restructuring argument parsing. A request this
//! workspace cannot carry out yet — today only an export of a model nothing could fold — exits
//! with [`NOT_YET`] and names the case, rather than being met with a file that overstates what
//! was done.
//!
//! No logic beyond parsing and wiring lives here: training behaviour is specified in mocap-train
//! and mocap-burn, Take handling in mocap-io, and session handling in mocap-daemon.

mod bake;
mod bench;
mod gate;
mod rollout;
mod serve;
mod session;
mod target;
mod train;

use clap::{Parser, Subcommand, ValueEnum};
use mocap_core::config::Config;
use mocap_core::mode::Mode;
use mocap_train::export::{Precision, Tier};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

/// Exit code for a request that is declared but cannot be carried out yet.
const NOT_YET: u8 = 3;

#[derive(Parser)]
#[command(
    name = "mocap",
    about = "Motion capture developer CLI",
    version,
    disable_help_subcommand = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// The simulator `mocap serve --align` runs physics alignment on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum AlignArg {
    /// `KinematicBackend`: dependency-free and real time, and a stand-in (no falls, no
    /// articulated reaction), so its assist figures are not measurements.
    Kinematic,
    /// `RapierBackend`: a multibody solver, a second of motion in about 0.8 s of one core
    /// (measured on a Ryzen 7 7700X). Needs the `rapier` build feature.
    #[cfg(feature = "rapier")]
    Rapier,
}

impl AlignArg {
    fn simulator(self) -> mocap_core::protocol::AlignSimulator {
        match self {
            AlignArg::Kinematic => mocap_core::protocol::AlignSimulator::Kinematic,
            #[cfg(feature = "rapier")]
            AlignArg::Rapier => mocap_core::protocol::AlignSimulator::Rapier,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Which {
    Best,
    Last,
}

impl Which {
    fn as_str(self) -> &'static str {
        match self {
            Which::Best => "best",
            Which::Last => "last",
        }
    }
}

/// Mirrors [`mocap_core::mode::Mode`]; kept separate so the CLI owns its own value parsing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ModeArg {
    Transfer,
    Live,
}

impl ModeArg {
    fn mode(self) -> Mode {
        match self {
            ModeArg::Transfer => Mode::Transfer,
            ModeArg::Live => Mode::Live,
        }
    }

    /// The same choice as it reaches an export artefact's metadata.
    fn tier(self) -> Tier {
        match self {
            ModeArg::Transfer => Tier::Transfer,
            ModeArg::Live => Tier::Live,
        }
    }
}

/// The up axis of an armature `--target` file (`CLI-10`).
///
/// An enum and not a `--target-z-up` flag: the axis is a *fact about the file*, and naming it
/// reads as a statement where a bare switch reads as an opt-in. Both still default to Y, which
/// is what most BVH is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum UpAxisArg {
    Y,
    Z,
}

impl UpAxisArg {
    fn z_up(self) -> bool {
        self == UpAxisArg::Z
    }
}

/// Mirrors [`mocap_train::export::Precision`]; kept separate so the CLI owns its own value
/// parsing, as it does for the mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum PrecisionArg {
    F32,
    F16,
    Int8,
}

impl PrecisionArg {
    fn precision(self) -> Precision {
        match self {
            PrecisionArg::F32 => Precision::F32,
            PrecisionArg::F16 => Precision::F16,
            PrecisionArg::Int8 => Precision::Int8,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Validate a config file.
    CheckConfig {
        /// Path to the config TOML.
        config: PathBuf,
    },
    /// Train a model from a run specification.
    Train {
        /// Path to the run TOML.
        spec: PathBuf,
    },
    /// Report validation metrics for a trained run.
    Eval {
        /// Path to the run TOML.
        spec: PathBuf,
        /// Which checkpoint to load.
        #[arg(long, value_enum, default_value_t = Which::Best)]
        checkpoint: Which,
    },
    /// Export a trained model for inference.
    Export {
        /// Path to the run TOML.
        spec: PathBuf,
        /// Destination file, or a directory to take the conventional file name.
        #[arg(long)]
        out: PathBuf,
        /// Which checkpoint to export.
        #[arg(long, value_enum, default_value_t = Which::Best)]
        checkpoint: Which,
        /// Operating mode the artefact is for.
        #[arg(long, value_enum, default_value_t = ModeArg::Transfer)]
        mode: ModeArg,
        /// Frames of lookahead a Live model needs; a Transfer model has none.
        #[arg(long, default_value_t = 0)]
        lookahead: usize,
        /// Numeric format of a Live artefact. `f16` quantises the weights; `int8` quantises
        /// the weights and the activations, calibrating the activation scales on the batch
        /// the run spec's `[calibration]` table names, and is refused without one. Both move
        /// the output (mocap-burn's measurements); the default is the lossless fold.
        #[arg(long, value_enum, default_value_t = PrecisionArg::F32)]
        precision: PrecisionArg,
    },
    /// Run the daemon until it is shut down.
    Serve {
        /// Unix socket to listen on; defaults to the per-user socket, unless `--tcp` is given.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Loopback TCP address to listen on. Remote addresses are refused.
        #[arg(long)]
        tcp: Option<SocketAddr>,
        /// Run physics alignment between the style stack and post-processing (`DEC-41`'s
        /// refinement layer), on this simulator, in every session that does not ask for its own
        /// over the protocol (`DMN-21`). Off by default: without it only sessions that ask align.
        #[arg(long, value_enum)]
        align: Option<AlignArg>,
    },
    /// Stop a running daemon by sending the protocol's `Shutdown`.
    ///
    /// `CLI-7`/`DEC-25`: `serve` has always handled `Shutdown` -- closing the sessions and
    /// removing the socket -- and nothing sent it, so the addon's only stop path was SIGTERM,
    /// which is unhandled. This is the route that needs no dependency.
    Shutdown {
        /// Daemon socket to stop; defaults to the per-user socket.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Record a session to a Take file.
    Record {
        /// Destination Take file.
        out: PathBuf,
        /// Daemon socket to attach to; defaults to the per-user socket.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Operating mode of the recorded session.
        #[arg(long, value_enum, default_value_t = ModeArg::Live)]
        mode: ModeArg,
        /// Record a Take source instead of frames pushed by a capture client.
        #[arg(long)]
        from: Option<PathBuf>,
        /// Pace a `--from` source by its own timestamps.
        #[arg(long)]
        realtime: bool,
        /// Stop after this many frames have been recorded.
        #[arg(long)]
        frames: Option<u64>,
        /// Stop after this many seconds.
        #[arg(long)]
        seconds: Option<f64>,
    },
    /// Replay a Take file through the pipeline.
    Replay {
        /// Take file to replay.
        take: PathBuf,
        /// Record the replayed stream here instead of only reporting a summary.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Attach to this daemon instead of starting one in-process.
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Operating mode to replay in.
        #[arg(long, value_enum, default_value_t = ModeArg::Transfer)]
        mode: ModeArg,
        /// Pace the replay by the Take's timestamps.
        #[arg(long)]
        realtime: bool,
    },
    /// Bake a Take onto a target character as a glTF clip (the vertical slice).
    Bake {
        /// Take to bake.
        take: PathBuf,
        /// Target character: a `.toml` description, a `.bvh` armature or a `.glb` glTF skin.
        #[arg(long)]
        target: PathBuf,
        /// Destination `.glb`.
        #[arg(long)]
        out: PathBuf,
        /// Style temperature. `0`, the default, is physical realism and is bitwise the
        /// unstyled path.
        #[arg(long, default_value_t = 0.0)]
        style: f32,
        /// Up axis of a `.bvh` armature target. A BVH file declares none, so this is the only
        /// statement of it; most BVH is Y-up.
        #[arg(long, value_enum, default_value_t = UpAxisArg::Y)]
        target_up: UpAxisArg,
        /// Metres per unit of a `.bvh` armature target. Omitted, the units are guessed from the
        /// skeleton's height; given, the guess is overridden and the bake reports both.
        #[arg(long)]
        target_unit_scale: Option<f32>,
        /// Tail length of a leaf bone in a `.glb` skin target, as a multiple of its parent's
        /// length. A glTF node says where a joint is and never where a bone ends, so a bone
        /// with no child has no tail in the file; omitted, such a file is refused and the
        /// bones are named, and the bake reports how many lengths were stated, derived and
        /// assumed either way.
        #[arg(long)]
        target_leaf_length: Option<f32>,
    },
    /// Export an RL rollout as a Take, so it can be baked and looked at.
    Rollout {
        /// Destination Take.
        #[arg(long)]
        out: PathBuf,
        /// Procedural clip to track.
        #[arg(long, value_enum, default_value_t = rollout::ClipKind::Walk)]
        clip: rollout::ClipKind,
        /// Crouch or wind-up depth in metres, for `--clip crouch` and `--clip jump`; the
        /// default is 0.12. A value past the depth those clips clamp to is refused.
        #[arg(long)]
        depth: Option<f32>,
        /// Hip flexion in radians, for `--clip sit`; the default is 1.4985, the shallowest sit
        /// that keeps the shins out of the floor. A shallower one is refused.
        #[arg(long)]
        flexion: Option<f32>,
        /// Control steps to run; the default is the clip's own length.
        #[arg(long, default_value_t = 0)]
        steps: usize,
        /// Also write the per-frame debug records here as JSON. They are in the Take's frame
        /// metadata either way.
        #[arg(long)]
        debug: Option<PathBuf>,
        /// Export the controller-free kinematic replay instead of a simulated rollout.
        #[arg(long)]
        replay: bool,
    },
    /// Benchmark throughput and, with `--mode live`, the resource budget.
    Bench {
        /// Reference Take to run.
        take: PathBuf,
        /// Operating mode to benchmark.
        #[arg(long, value_enum, default_value_t = ModeArg::Transfer)]
        mode: ModeArg,
        /// Camera rate in Hz to measure against; defaults to the Take's own rate.
        #[arg(long)]
        rate: Option<f64>,
        /// Pace the source by the Take's timestamps instead of measuring capacity.
        #[arg(long)]
        realtime: bool,
        /// Outputs to discard before measuring.
        #[arg(long, default_value_t = 0)]
        warmup: usize,
    },
    /// Assemble the full Live gate: the pose, trajectory and contact metrics, and the budget.
    Gate {
        /// Reference Take the budget benchmark runs.
        take: PathBuf,
        /// Camera rate in Hz to measure against; defaults to the Take's own rate.
        #[arg(long)]
        rate: Option<f64>,
        /// Outputs to discard before measuring.
        #[arg(long, default_value_t = 0)]
        warmup: usize,
    },
}

type Fallible = Result<(), Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    tracing_subscriber::fmt().init();
    let cli = Cli::parse();
    match dispatch(cli.command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Failure::Error(e)) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
        Err(Failure::Unavailable(reason)) => {
            eprintln!("nothing written: {reason}");
            ExitCode::from(NOT_YET)
        }
    }
}

enum Failure {
    Error(Box<dyn std::error::Error>),
    /// A well formed request this workspace cannot carry out yet, as opposed to a bad one. It
    /// carries [`NOT_YET`]'s exit code, so a script can tell "not possible here" from a request
    /// that was wrong.
    Unavailable(String),
}

impl From<Box<dyn std::error::Error>> for Failure {
    fn from(e: Box<dyn std::error::Error>) -> Failure {
        match e.downcast::<train::Unavailable>() {
            Ok(u) => Failure::Unavailable(u.0),
            Err(e) => Failure::Error(e),
        }
    }
}

fn dispatch(command: Command) -> Result<(), Failure> {
    match command {
        Command::CheckConfig { config } => Ok(check_config(&config)?),
        Command::Train { spec } => Ok(train::run(&spec)?),
        Command::Eval { spec, checkpoint } => Ok(train::eval(&spec, checkpoint.as_str())?),
        Command::Export {
            spec,
            out,
            checkpoint,
            mode,
            lookahead,
            precision,
        } => Ok(train::export(
            &spec,
            checkpoint.as_str(),
            mode.tier(),
            lookahead,
            precision.precision(),
            &out,
        )?),
        Command::Serve { socket, tcp, align } => Ok(serve::serve(&serve::ServeOptions {
            socket,
            tcp,
            align: align.map(AlignArg::simulator),
        })?),
        Command::Shutdown { socket } => Ok(serve::shutdown(socket.as_deref())?),
        Command::Record {
            out,
            socket,
            mode,
            from,
            realtime,
            frames,
            seconds,
        } => Ok(session::record(&session::RecordOptions {
            out,
            socket,
            mode: mode.mode(),
            from,
            realtime,
            frames,
            seconds,
        })?),
        Command::Replay {
            take,
            out,
            socket,
            mode,
            realtime,
        } => Ok(session::replay(&session::ReplayOptions {
            take,
            out,
            socket,
            mode: mode.mode(),
            realtime,
        })?),
        Command::Bake {
            take,
            target,
            out,
            style,
            target_up,
            target_unit_scale,
            target_leaf_length,
        } => Ok(bake::bake(&bake::BakeOptions {
            take,
            target,
            out,
            style,
            target_opts: target::ImportFlags {
                z_up: target_up.z_up(),
                unit_scale: target_unit_scale,
                leaf_length: target_leaf_length,
            },
        })?),
        Command::Rollout {
            out,
            clip,
            depth,
            flexion,
            steps,
            debug,
            replay,
        } => Ok(rollout::rollout(&rollout::RolloutOptions {
            out,
            clip,
            depth,
            flexion,
            steps,
            debug,
            replay,
        })?),
        Command::Bench {
            take,
            mode,
            rate,
            realtime,
            warmup,
        } => Ok(bench::bench(&bench::BenchOptions {
            take,
            mode: mode.mode(),
            rate,
            realtime,
            warmup,
        })?),
        Command::Gate { take, rate, warmup } => {
            Ok(gate::gate(&gate::GateOptions { take, rate, warmup })?)
        }
    }
}

fn check_config(path: &std::path::Path) -> Fallible {
    let config = Config::load(path)?;
    println!(
        "ok: {} dataset root(s), sim_hz = {}",
        config.datasets.len(),
        config.sim_hz
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn the_command_tree_is_well_formed() {
        Cli::command().debug_assert();
    }

    #[test]
    fn every_spec_subcommand_is_declared() {
        let names: Vec<String> = Cli::command()
            .get_subcommands()
            .map(|c| c.get_name().to_string())
            .collect();
        for expected in [
            "check-config",
            "train",
            "eval",
            "export",
            "record",
            "replay",
            "bake",
            "bench",
            "serve",
            "gate",
        ] {
            assert!(names.contains(&expected.to_string()), "{expected}");
        }
    }

    #[test]
    fn eval_defaults_to_the_best_checkpoint() {
        let cli = Cli::try_parse_from(["mocap", "eval", "run.toml"]).unwrap();
        match cli.command {
            Command::Eval { checkpoint, .. } => assert_eq!(checkpoint, Which::Best),
            _ => panic!("expected eval"),
        }
    }

    #[test]
    fn eval_accepts_an_explicit_checkpoint() {
        let cli =
            Cli::try_parse_from(["mocap", "eval", "run.toml", "--checkpoint", "last"]).unwrap();
        match cli.command {
            Command::Eval { checkpoint, .. } => assert_eq!(checkpoint.as_str(), "last"),
            _ => panic!("expected eval"),
        }
    }

    #[test]
    fn rollout_defaults_to_a_walk_of_the_clips_own_length() {
        let cli = Cli::try_parse_from(["mocap", "rollout", "--out", "r.take"]).unwrap();
        match cli.command {
            Command::Rollout {
                clip,
                steps,
                debug,
                replay,
                ..
            } => {
                assert_eq!(clip, rollout::ClipKind::Walk);
                assert_eq!(steps, 0, "0 means the clip's own length");
                assert_eq!(debug, None);
                assert!(!replay);
            }
            _ => panic!("expected rollout"),
        }
        let cli = Cli::try_parse_from([
            "mocap", "rollout", "--out", "r.take", "--clip", "crouch", "--steps", "12", "--debug",
            "d.json", "--replay",
        ])
        .unwrap();
        match cli.command {
            Command::Rollout {
                clip,
                steps,
                debug,
                replay,
                ..
            } => {
                assert_eq!(clip, rollout::ClipKind::Crouch);
                assert_eq!(steps, 12);
                assert_eq!(debug, Some(PathBuf::from("d.json")));
                assert!(replay);
            }
            _ => panic!("expected rollout"),
        }
    }

    /// `CLI-8`: every clip is namable from the command line, the two clip-specific parameters
    /// parse, and the underscored clip name is accepted in both spellings.
    #[test]
    fn rollout_names_every_clip_and_its_clip_specific_parameters() {
        for clip in rollout::ClipKind::ALL {
            let cli =
                Cli::try_parse_from(["mocap", "rollout", "--out", "r.take", "--clip", clip.name()])
                    .unwrap_or_else(|e| panic!("--clip {} is not namable: {e}", clip.name()));
            match cli.command {
                Command::Rollout {
                    clip: parsed,
                    depth,
                    flexion,
                    ..
                } => {
                    assert_eq!(parsed, clip, "{}", clip.name());
                    assert_eq!((depth, flexion), (None, None));
                }
                _ => panic!("expected rollout"),
            }
        }
        // The one clip whose generator name has an underscore takes the kebab spelling too.
        assert!(
            Cli::try_parse_from([
                "mocap",
                "rollout",
                "--out",
                "r.take",
                "--clip",
                "step-in-place"
            ])
            .is_ok()
        );
        let cli = Cli::try_parse_from([
            "mocap",
            "rollout",
            "--out",
            "r.take",
            "--clip",
            "sit",
            "--flexion",
            "1.6",
        ])
        .unwrap();
        match cli.command {
            Command::Rollout { clip, flexion, .. } => {
                assert_eq!(clip, rollout::ClipKind::Sit);
                assert_eq!(flexion, Some(1.6));
            }
            _ => panic!("expected rollout"),
        }
        let cli = Cli::try_parse_from([
            "mocap", "rollout", "--out", "r.take", "--clip", "jump", "--depth", "0.1",
        ])
        .unwrap();
        match cli.command {
            Command::Rollout { clip, depth, .. } => {
                assert_eq!(clip, rollout::ClipKind::Jump);
                assert_eq!(depth, Some(0.1));
            }
            _ => panic!("expected rollout"),
        }
    }

    #[test]
    fn bench_defaults_to_transfer_and_accepts_live() {
        let cli = Cli::try_parse_from(["mocap", "bench", "t.take"]).unwrap();
        match cli.command {
            Command::Bench { mode, .. } => assert_eq!(mode, ModeArg::Transfer),
            _ => panic!("expected bench"),
        }
        let cli = Cli::try_parse_from(["mocap", "bench", "t.take", "--mode", "live"]).unwrap();
        match cli.command {
            Command::Bench { mode, .. } => assert_eq!(mode, ModeArg::Live),
            _ => panic!("expected bench"),
        }
    }

    #[test]
    fn bench_takes_a_camera_rate_a_pacing_flag_and_a_warmup() {
        let cli = Cli::try_parse_from(["mocap", "bench", "t.take"]).unwrap();
        match cli.command {
            Command::Bench {
                rate,
                realtime,
                warmup,
                ..
            } => assert_eq!((rate, realtime, warmup), (None, false, 0)),
            _ => panic!("expected bench"),
        }
        let cli = Cli::try_parse_from([
            "mocap",
            "bench",
            "t.take",
            "--mode",
            "live",
            "--rate",
            "59.94",
            "--realtime",
            "--warmup",
            "5",
        ])
        .unwrap();
        match cli.command {
            Command::Bench {
                take,
                mode,
                rate,
                realtime,
                warmup,
            } => {
                assert_eq!(take, PathBuf::from("t.take"));
                assert_eq!(mode, ModeArg::Live);
                assert_eq!(rate, Some(59.94));
                assert!(realtime);
                assert_eq!(warmup, 5);
            }
            _ => panic!("expected bench"),
        }
    }

    #[test]
    fn export_defaults_to_the_best_checkpoint_transfer_and_no_lookahead() {
        let cli = Cli::try_parse_from(["mocap", "export", "run.toml", "--out", "m.mexp"]).unwrap();
        match cli.command {
            Command::Export {
                spec,
                out,
                checkpoint,
                mode,
                lookahead,
                precision,
            } => {
                assert_eq!(spec, PathBuf::from("run.toml"));
                assert_eq!(out, PathBuf::from("m.mexp"));
                assert_eq!(checkpoint, Which::Best);
                assert_eq!(mode, ModeArg::Transfer);
                assert_eq!(lookahead, 0);
                // The default is the lossless fold; quantisation is always asked for.
                assert_eq!(precision, PrecisionArg::F32);
            }
            _ => panic!("expected export"),
        }
    }

    #[test]
    fn export_accepts_every_flag_it_declares() {
        let cli = Cli::try_parse_from([
            "mocap",
            "export",
            "run.toml",
            "--out",
            "out/",
            "--checkpoint",
            "last",
            "--mode",
            "live",
            "--lookahead",
            "2",
            "--precision",
            "int8",
        ])
        .unwrap();
        match cli.command {
            Command::Export {
                out,
                checkpoint,
                mode,
                lookahead,
                precision,
                ..
            } => {
                assert_eq!(out, PathBuf::from("out/"));
                assert_eq!(checkpoint.as_str(), "last");
                assert_eq!(mode, ModeArg::Live);
                assert_eq!(lookahead, 2);
                assert_eq!(precision, PrecisionArg::Int8);
            }
            _ => panic!("expected export"),
        }
    }

    /// `mocap export --mode live` no longer refuses up front: folding landed, so the request
    /// goes through to the run spec like any other. Here the spec does not exist, so the
    /// failure is an ordinary error rather than the exit-3 refusal it used to be.
    #[test]
    fn a_live_export_is_no_longer_refused_before_it_is_tried() {
        let cli = Cli::try_parse_from([
            "mocap",
            "export",
            "no-such-run.toml",
            "--out",
            "m.mexp",
            "--mode",
            "live",
        ])
        .unwrap();
        match dispatch(cli.command) {
            Err(Failure::Error(_)) => {}
            _ => panic!("a missing run spec is an ordinary error, not a refusal to try"),
        }
    }

    /// The exit-3 path survives for the one case that is still unavailable: an artefact nothing
    /// could fold. `train::Unavailable` is what the export raises for it.
    #[test]
    fn an_unavailable_export_keeps_the_not_yet_exit_code() {
        let e: Box<dyn std::error::Error> = Box::new(train::Unavailable("nothing folds".into()));
        match Failure::from(e) {
            Failure::Unavailable(reason) => assert_eq!(reason, "nothing folds"),
            _ => panic!("an unavailable export must not be an ordinary error"),
        }
    }

    #[test]
    fn record_defaults_to_a_live_push_session_on_the_default_socket() {
        let cli = Cli::try_parse_from(["mocap", "record", "o.take"]).unwrap();
        match cli.command {
            Command::Record {
                out,
                socket,
                mode,
                from,
                realtime,
                frames,
                seconds,
            } => {
                assert_eq!(out, PathBuf::from("o.take"));
                assert_eq!(socket, None);
                assert_eq!(mode, ModeArg::Live);
                assert_eq!(from, None);
                assert!(!realtime);
                assert_eq!((frames, seconds), (None, None));
            }
            _ => panic!("expected record"),
        }
    }

    #[test]
    fn record_accepts_every_flag_it_declares() {
        let cli = Cli::try_parse_from([
            "mocap",
            "record",
            "o.take",
            "--socket",
            "/run/mocap.sock",
            "--mode",
            "transfer",
            "--from",
            "i.take",
            "--realtime",
            "--frames",
            "120",
            "--seconds",
            "4.5",
        ])
        .unwrap();
        match cli.command {
            Command::Record {
                socket,
                mode,
                from,
                realtime,
                frames,
                seconds,
                ..
            } => {
                assert_eq!(socket, Some(PathBuf::from("/run/mocap.sock")));
                assert_eq!(mode, ModeArg::Transfer);
                assert_eq!(from, Some(PathBuf::from("i.take")));
                assert!(realtime);
                assert_eq!((frames, seconds), (Some(120), Some(4.5)));
            }
            _ => panic!("expected record"),
        }
    }

    /// A recording of pushed frames has no end of its own, so the CLI refuses rather than
    /// recording until it is killed.
    #[test]
    fn recording_pushed_frames_without_a_stop_condition_is_refused() {
        let cli = Cli::try_parse_from(["mocap", "record", "o.take"]).unwrap();
        match dispatch(cli.command) {
            Err(Failure::Error(e)) => assert!(e.to_string().contains("--frames"), "{e}"),
            other => panic!("expected a refusal, got {}", describe(&other)),
        }
    }

    #[test]
    fn replay_defaults_to_transfer_with_no_recording_and_its_own_daemon() {
        let cli = Cli::try_parse_from(["mocap", "replay", "i.take"]).unwrap();
        match cli.command {
            Command::Replay {
                take,
                out,
                socket,
                mode,
                realtime,
            } => {
                assert_eq!(take, PathBuf::from("i.take"));
                assert_eq!((out, socket), (None, None));
                assert_eq!(mode, ModeArg::Transfer);
                assert!(!realtime);
            }
            _ => panic!("expected replay"),
        }
    }

    #[test]
    fn replay_accepts_every_flag_it_declares() {
        let cli = Cli::try_parse_from([
            "mocap",
            "replay",
            "i.take",
            "--out",
            "o.take",
            "--socket",
            "/run/mocap.sock",
            "--mode",
            "live",
            "--realtime",
        ])
        .unwrap();
        match cli.command {
            Command::Replay {
                out,
                socket,
                mode,
                realtime,
                ..
            } => {
                assert_eq!(out, Some(PathBuf::from("o.take")));
                assert_eq!(socket, Some(PathBuf::from("/run/mocap.sock")));
                assert_eq!(mode, ModeArg::Live);
                assert!(realtime);
            }
            _ => panic!("expected replay"),
        }
    }

    #[test]
    fn bake_defaults_to_the_unstyled_path() {
        let cli = Cli::try_parse_from([
            "mocap", "bake", "i.take", "--target", "rig.toml", "--out", "o.glb",
        ])
        .unwrap();
        match cli.command {
            Command::Bake {
                take,
                target,
                out,
                style,
                target_up,
                target_unit_scale,
                target_leaf_length,
            } => {
                assert_eq!(take, PathBuf::from("i.take"));
                assert_eq!(target, PathBuf::from("rig.toml"));
                assert_eq!(out, PathBuf::from("o.glb"));
                // `s = 0` is physical realism and the regression baseline, so it is the
                // default: styling is always asked for.
                assert_eq!(style, 0.0);
                // The importer options default to what `mocap-io` defaults to: Y-up, and a
                // unit scale guessed from the skeleton's height (`CLI-10`).
                assert_eq!(target_up, UpAxisArg::Y);
                assert_eq!(target_unit_scale, None);
                // And a leaf bone with no stated length refuses the file rather than taking an
                // invented tail (`CLI-11`).
                assert_eq!(target_leaf_length, None);
            }
            _ => panic!("expected bake"),
        }
    }

    #[test]
    fn bake_accepts_a_style_temperature() {
        let cli = Cli::try_parse_from([
            "mocap", "bake", "i.take", "--target", "rig.toml", "--out", "o.glb", "--style", "0.5",
        ])
        .unwrap();
        match cli.command {
            Command::Bake { style, .. } => assert_eq!(style, 0.5),
            _ => panic!("expected bake"),
        }
    }

    /// The importer options behind `--target` (`CLI-10`): parsed, and reaching the options
    /// `mocap_io::bvh::ArmatureOptions` carries.
    #[test]
    fn bake_takes_the_armature_importer_options() {
        let cli = Cli::try_parse_from([
            "mocap",
            "bake",
            "i.take",
            "--target",
            "rig.bvh",
            "--out",
            "o.glb",
            "--target-up",
            "z",
            "--target-unit-scale",
            "0.01",
        ])
        .unwrap();
        match cli.command {
            Command::Bake {
                target_up,
                target_unit_scale,
                ..
            } => {
                assert_eq!(target_up, UpAxisArg::Z);
                assert!(target_up.z_up());
                assert_eq!(target_unit_scale, Some(0.01));
            }
            _ => panic!("expected bake"),
        }
    }

    /// The skin's own importer option (`CLI-11`): parsed, and reaching
    /// `mocap_io::gltf::SkinOptions::leaf_length`, which is the only way to import a foreign
    /// character at all -- a glTF node never says where a bone ends, so a leaf has no tail in
    /// the file.
    #[test]
    fn bake_takes_the_skin_leaf_length_option() {
        let cli = Cli::try_parse_from([
            "mocap",
            "bake",
            "i.take",
            "--target",
            "rig.glb",
            "--out",
            "o.glb",
            "--target-leaf-length",
            "0.5",
        ])
        .unwrap();
        match cli.command {
            Command::Bake {
                target_leaf_length, ..
            } => assert_eq!(target_leaf_length, Some(0.5)),
            _ => panic!("expected bake"),
        }
    }

    /// The other half of the same rule, in the other direction: the axis and unit options are a
    /// bad request on a `.glb`, which is metres and Y-up by specification (`CLI-11`), and the
    /// leaf option is one on a `.bvh`, whose `End Site` states a leaf's tail.
    #[test]
    fn a_bake_passing_the_wrong_formats_importer_options_is_refused() {
        for (target, option, value, named) in [
            ("rig.glb", "--target-up", "z", "--target-up"),
            (
                "rig.bvh",
                "--target-leaf-length",
                "1",
                "--target-leaf-length",
            ),
        ] {
            let cli = Cli::try_parse_from([
                "mocap", "bake", "i.take", "--target", target, "--out", "o.glb", option, value,
            ])
            .unwrap();
            match dispatch(cli.command) {
                Err(Failure::Error(e)) => {
                    assert!(e.to_string().contains(named), "{e}");
                    assert!(e.to_string().contains(target), "{e}");
                }
                other => panic!("expected a refusal, got {}", describe(&other)),
            }
        }
    }

    /// Importer options on a `.toml` description are a bad request and are refused by name:
    /// a described character imports no file, so dropping them silently is how a Z-up flag
    /// goes unnoticed (`CLI-10`). Refused before a daemon or a file exists, which is why this
    /// names a target that does not.
    #[test]
    fn a_bake_passing_importer_options_to_a_description_is_refused() {
        let cli = Cli::try_parse_from([
            "mocap",
            "bake",
            "i.take",
            "--target",
            "rig.toml",
            "--out",
            "o.glb",
            "--target-up",
            "z",
        ])
        .unwrap();
        match dispatch(cli.command) {
            Err(Failure::Error(e)) => {
                assert!(e.to_string().contains("--target-up"), "{e}");
                assert!(e.to_string().contains("rig.toml"), "{e}");
            }
            other => panic!("expected a refusal, got {}", describe(&other)),
        }
    }

    /// A style outside `[0, 1]` is a bad request, so it is an error rather than a refusal to
    /// try: exit 1, and no daemon is started.
    #[test]
    fn a_bake_outside_the_style_range_is_refused() {
        let cli = Cli::try_parse_from([
            "mocap", "bake", "i.take", "--target", "rig.toml", "--out", "o.glb", "--style", "2",
        ])
        .unwrap();
        match dispatch(cli.command) {
            Err(Failure::Error(e)) => assert!(e.to_string().contains("--style"), "{e}"),
            other => panic!("expected a refusal, got {}", describe(&other)),
        }
    }

    #[test]
    fn serve_defaults_to_the_per_user_socket_and_no_tcp_listener() {
        let cli = Cli::try_parse_from(["mocap", "serve"]).unwrap();
        match cli.command {
            Command::Serve { socket, tcp, align } => {
                assert_eq!((socket, tcp, align), (None, None, None));
            }
            _ => panic!("expected serve"),
        }
    }

    /// `CLI-7`/`DEC-25`: the one subcommand that can stop a daemon without a signal. It takes
    /// the same `--socket` selector every other attaching subcommand takes, so a non-default
    /// daemon is reachable.
    #[test]
    fn shutdown_defaults_to_the_per_user_socket_and_accepts_another() {
        let cli = Cli::try_parse_from(["mocap", "shutdown"]).expect("parse");
        match cli.command {
            Command::Shutdown { socket } => assert_eq!(socket, None),
            _ => panic!("expected shutdown"),
        }
        let cli = Cli::try_parse_from(["mocap", "shutdown", "--socket", "/run/mocap.sock"])
            .expect("parse");
        match cli.command {
            Command::Shutdown { socket } => {
                assert_eq!(socket, Some(PathBuf::from("/run/mocap.sock")));
            }
            _ => panic!("expected shutdown"),
        }
    }

    /// A daemon-wide alignment default, by name of the simulator; a session may still ask for
    /// its own (`DMN-21`).
    #[test]
    fn serve_takes_an_alignment_backend() {
        let cli = Cli::try_parse_from(["mocap", "serve", "--align", "kinematic"]).unwrap();
        match cli.command {
            Command::Serve { align, .. } => assert_eq!(align, Some(AlignArg::Kinematic)),
            _ => panic!("expected serve"),
        }
        assert!(Cli::try_parse_from(["mocap", "serve", "--align", "teleport"]).is_err());
    }

    #[test]
    fn serve_accepts_a_socket_and_a_loopback_address() {
        let cli = Cli::try_parse_from([
            "mocap",
            "serve",
            "--socket",
            "/run/mocap.sock",
            "--tcp",
            "127.0.0.1:9510",
        ])
        .unwrap();
        match cli.command {
            Command::Serve { socket, tcp, .. } => {
                assert_eq!(socket, Some(PathBuf::from("/run/mocap.sock")));
                assert_eq!(tcp, Some("127.0.0.1:9510".parse().unwrap()));
            }
            _ => panic!("expected serve"),
        }
    }

    /// Remote daemons are out of scope, so a non-loopback address is a bad request: exit 1,
    /// and nothing is bound on the way out (`serve`'s own tests).
    #[test]
    fn serving_a_non_loopback_address_is_refused() {
        let cli = Cli::try_parse_from(["mocap", "serve", "--tcp", "10.0.0.1:9510"]).unwrap();
        match dispatch(cli.command) {
            Err(Failure::Error(e)) => assert!(e.to_string().contains("loopback"), "{e}"),
            other => panic!("expected a refusal, got {}", describe(&other)),
        }
    }

    #[test]
    fn gate_takes_a_reference_take_a_rate_and_a_warmup() {
        let cli = Cli::try_parse_from(["mocap", "gate", "t.take"]).unwrap();
        match cli.command {
            Command::Gate { take, rate, warmup } => {
                assert_eq!(take, PathBuf::from("t.take"));
                assert_eq!((rate, warmup), (None, 0));
            }
            _ => panic!("expected gate"),
        }
        let cli = Cli::try_parse_from([
            "mocap", "gate", "t.take", "--rate", "59.94", "--warmup", "3",
        ])
        .unwrap();
        match cli.command {
            Command::Gate { rate, warmup, .. } => assert_eq!((rate, warmup), (Some(59.94), 3)),
            _ => panic!("expected gate"),
        }
    }

    #[test]
    fn an_unknown_subcommand_is_rejected() {
        assert!(Cli::try_parse_from(["mocap", "frobnicate"]).is_err());
    }

    #[test]
    fn an_unknown_mode_precision_or_checkpoint_is_rejected() {
        for args in [
            vec!["mocap", "bench", "t.take", "--mode", "sideways"],
            vec!["mocap", "record", "o.take", "--mode", "sideways"],
            vec!["mocap", "replay", "i.take", "--mode", "sideways"],
            vec![
                "mocap", "export", "r.toml", "--out", "m", "--mode", "sideways",
            ],
            vec![
                "mocap",
                "export",
                "r.toml",
                "--out",
                "m",
                "--precision",
                "bf16",
            ],
            vec!["mocap", "eval", "r.toml", "--checkpoint", "penultimate"],
            vec![
                "mocap",
                "export",
                "r.toml",
                "--out",
                "m",
                "--checkpoint",
                "penultimate",
            ],
        ] {
            let label = args.join(" ");
            assert!(Cli::try_parse_from(args).is_err(), "{label}");
        }
    }

    #[test]
    fn a_non_numeric_flag_value_is_rejected() {
        for args in [
            vec!["mocap", "bench", "t.take", "--rate", "fast"],
            vec!["mocap", "bench", "t.take", "--warmup", "-1"],
            vec!["mocap", "gate", "t.take", "--rate", "fast"],
            vec!["mocap", "serve", "--tcp", "not-an-address"],
            vec!["mocap", "record", "o.take", "--frames", "many"],
            vec![
                "mocap", "bake", "i.take", "--target", "r.toml", "--out", "o.glb", "--style",
                "warm",
            ],
            vec!["mocap", "record", "o.take", "--seconds", "soon"],
            vec![
                "mocap",
                "export",
                "r.toml",
                "--out",
                "m",
                "--lookahead",
                "later",
            ],
        ] {
            let label = args.join(" ");
            assert!(Cli::try_parse_from(args).is_err(), "{label}");
        }
    }

    #[test]
    fn a_missing_required_argument_is_rejected() {
        assert!(Cli::try_parse_from(["mocap", "train"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "eval"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "check-config"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "record"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "replay"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "bench"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "gate"]).is_err());
        // `bake` needs the take, the target and the destination.
        assert!(Cli::try_parse_from(["mocap", "bake"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "bake", "i.take"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "bake", "i.take", "--target", "rig.toml"]).is_err());
        // `export` needs both the run spec and a destination.
        assert!(Cli::try_parse_from(["mocap", "export"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "export", "run.toml"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "export", "--out", "m.mexp"]).is_err());
    }

    fn describe(r: &Result<(), Failure>) -> String {
        match r {
            Ok(()) => "success".into(),
            Err(Failure::Error(e)) => format!("error: {e}"),
            Err(Failure::Unavailable(reason)) => format!("nothing written: {reason}"),
        }
    }
}
