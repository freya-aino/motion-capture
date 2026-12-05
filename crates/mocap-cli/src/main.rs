//! Developer CLI: train, eval, export, record, replay, bench, check-config (see SPEC.md).
//!
//! Every subcommand the spec defines is declared here from the start, so that each one lands by
//! filling in its handler rather than by restructuring argument parsing. Subcommands whose
//! milestone has not arrived yet exit with [`NOT_YET`] and name the milestone that brings them.
//!
//! No logic beyond parsing and wiring lives here: training behaviour is specified in mocap-train
//! and mocap-burn, Take handling in mocap-io, and session handling in mocap-daemon.

mod train;

use clap::{Parser, Subcommand, ValueEnum};
use mocap_core::config::Config;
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
    /// Export a trained model for inference (M2).
    Export {
        /// Path to the run TOML.
        spec: PathBuf,
        /// Destination file.
        #[arg(long)]
        out: PathBuf,
    },
    /// Record a session to a Take file (M3).
    Record {
        /// Destination Take file.
        out: PathBuf,
        /// Daemon socket to attach to; defaults to the per-user socket.
        #[arg(long)]
        socket: Option<PathBuf>,
    },
    /// Replay a Take file through the pipeline (M3).
    Replay {
        /// Take file to replay.
        take: PathBuf,
        /// Write the resulting poses here instead of reporting a summary.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Benchmark throughput and, with `--mode live`, the resource budget (M2).
    Bench {
        /// Reference Take to run.
        take: PathBuf,
        /// Operating mode to benchmark.
        #[arg(long, value_enum, default_value_t = ModeArg::Transfer)]
        mode: ModeArg,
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
        Command::Export { .. } => Err(Failure::NotYet("export", "M2")),
        Command::Record { .. } => Err(Failure::NotYet("record", "M3")),
        Command::Replay { .. } => Err(Failure::NotYet("replay", "M3")),
        Command::Bench { .. } => Err(Failure::NotYet("bench", "M2")),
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
    fn an_unknown_subcommand_is_rejected() {
        assert!(Cli::try_parse_from(["mocap", "frobnicate"]).is_err());
    }

    #[test]
    fn a_missing_required_argument_is_rejected() {
        assert!(Cli::try_parse_from(["mocap", "train"]).is_err());
        assert!(Cli::try_parse_from(["mocap", "export", "run.toml"]).is_err());
    }

    #[test]
    fn unimplemented_subcommands_report_their_milestone() {
        for (args, what) in [
            (vec!["mocap", "record", "o.take"], "record"),
            (vec!["mocap", "replay", "i.take"], "replay"),
            (vec!["mocap", "bench", "i.take"], "bench"),
        ] {
            let cli = Cli::try_parse_from(args).unwrap();
            match dispatch(cli.command) {
                Err(Failure::NotYet(got, _)) => assert_eq!(got, what),
                _ => panic!("expected {what} to be unimplemented"),
            }
        }
    }
}
