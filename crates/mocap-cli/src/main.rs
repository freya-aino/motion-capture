//! Developer CLI: train, evaluate, record, replay, export (see SPEC.md). Subcommands land with their milestones.

mod train;

use mocap_core::config::Config;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    tracing_subscriber::fmt().init();
    let mut args = std::env::args().skip(1);
    let command = args.next();
    let Some(path) = args.next().map(PathBuf::from) else {
        eprintln!("usage: mocap <check-config|train> <file.toml>");
        return ExitCode::from(2);
    };
    let result: Result<(), Box<dyn std::error::Error>> = match command.as_deref() {
        Some("check-config") => Config::load(&path)
            .map(|c| {
                println!(
                    "ok: {} dataset root(s), sim_hz = {}",
                    c.datasets.len(),
                    c.sim_hz
                )
            })
            .map_err(Into::into),
        Some("train") => train::run(&path),
        _ => {
            eprintln!("usage: mocap <check-config|train> <file.toml>");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
