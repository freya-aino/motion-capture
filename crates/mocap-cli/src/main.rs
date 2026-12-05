//! Developer CLI: train, eval, export, record, replay, bench, check-config (see SPEC.md).
//!
//! Every subcommand the spec defines is declared here from the start, so that each one lands by
//! filling in its handler rather than by restructuring argument parsing. Subcommands whose
//! milestone has not arrived yet exit with [`NOT_YET`] and name the milestone that brings them.
//!
//! No logic beyond parsing and wiring lives here: training behaviour is specified in mocap-train
//! and mocap-burn, Take handling in mocap-io, and session handling in mocap-daemon.

mod bench;
mod session;
mod train;

use clap::{Parser, Subcommand, ValueEnum};
use mocap_core::config::Config;
use mocap_core::mode::Mode;
use mocap_train::export::Tier;
use std::path::PathBuf;
use std::process::ExitCode;

/// Exit code for a subcommand that is declared but not implemented yet.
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
        Err(Failure::NotYet(what, milestone)) => {
            eprintln!("`mocap {what}` is not implemented yet (lands with {milestone})");
            ExitCode::from(NOT_YET)
        }
    }
}

enum Failure {
    Error(Box<dyn std::error::Error>),
    NotYet(&'static str, &'static str),
}

impl From<Box<dyn std::error::Error>> for Failure {
    fn from(e: Box<dyn std::error::Error>) -> Failure {
        Failure::Error(e)
    }
}

fn dispatch(command: Command) -> Result<(), Failure> {
    match command {
        Command::CheckConfig { config } => Ok(check_config(&config)?),
        Command::Train { spec } => Ok(train::run(&spec)?),
        Command::Eval { spec, checkpoint } => Ok(train::eval(&spec, checkpoint.as_str())?),
        // A Live artefact must have its multi-branch blocks folded into plain convolutions before
        // it can be exported at all, and nothing in this workspace folds them yet: that is
        // `BurnTrainer::export_weights()` in mocap-burn, whose SPEC owns re-parameterisation.
        // Exiting with NOT_YET and naming it beats writing a file labelled as engine-ready.
        Command::Export {
            mode: ModeArg::Live,
            ..
        } => Err(Failure::NotYet(
            "export --mode live",
            "mocap-burn's BurnTrainer::export_weights (fused Live artefacts)",
        )),
        Command::Export {
            spec,
            out,
            checkpoint,
            mode,
            lookahead,
        } => Ok(train::export(
            &spec,
            checkpoint.as_str(),
            mode.tier(),
            lookahead,
            &out,
        )?),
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
            "bench",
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
            } => {
                assert_eq!(spec, PathBuf::from("run.toml"));
                assert_eq!(out, PathBuf::from("m.mexp"));
                assert_eq!(checkpoint, Which::Best);
                assert_eq!(mode, ModeArg::Transfer);
                assert_eq!(lookahead, 0);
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
        ])
        .unwrap();
        match cli.command {
            Command::Export {
                out,
                checkpoint,
                mode,
                lookahead,
                ..
            } => {
                assert_eq!(out, PathBuf::from("out/"));
                assert_eq!(checkpoint.as_str(), "last");
                assert_eq!(mode, ModeArg::Live);
                assert_eq!(lookahead, 2);
            }
            _ => panic!("expected export"),
        }
    }

    /// A Live artefact has to be folded first, and nothing here folds it. The CLI says so and
    /// names what would bring it, rather than writing a file that claims to be engine-ready.
    #[test]
    fn a_live_export_reports_the_fusion_it_still_needs() {
        let cli = Cli::try_parse_from([
            "mocap", "export", "run.toml", "--out", "m.mexp", "--mode", "live",
        ])
        .unwrap();
        match dispatch(cli.command) {
            Err(Failure::NotYet(what, milestone)) => {
                assert_eq!(what, "export --mode live");
                assert!(milestone.contains("export_weights"), "{milestone}");
            }
            _ => panic!("a live export must not silently succeed"),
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
    fn an_unknown_subcommand_is_rejected() {
        assert!(Cli::try_parse_from(["mocap", "frobnicate"]).is_err());
    }

    #[test]
    fn an_unknown_mode_or_checkpoint_is_rejected() {
        for args in [
            vec!["mocap", "bench", "t.take", "--mode", "sideways"],
            vec!["mocap", "record", "o.take", "--mode", "sideways"],
            vec!["mocap", "replay", "i.take", "--mode", "sideways"],
            vec![
                "mocap", "export", "r.toml", "--out", "m", "--mode", "sideways",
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
            vec!["mocap", "record", "o.take", "--frames", "many"],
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
        // `export` needs both the run spec and a destination.
        assert!(Cli::try_parse_from(["mocap", "export"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "export", "run.toml"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "export", "--out", "m.mexp"]).is_err());
    }

    fn describe(r: &Result<(), Failure>) -> String {
        match r {
            Ok(()) => "success".into(),
            Err(Failure::Error(e)) => format!("error: {e}"),
            Err(Failure::NotYet(what, m)) => format!("{what} not yet ({m})"),
        }
    }
}
