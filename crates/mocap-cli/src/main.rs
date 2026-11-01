//! Developer CLI: train, evaluate, record, replay, export (spec 04, 08). Subcommands land with their milestones.

use mocap_core::config::Config;
use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    tracing_subscriber::fmt().init();
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("check-config") => {
            let Some(path) = args.next().map(PathBuf::from) else {
                eprintln!("usage: mocap check-config <config.toml>");
                return ExitCode::from(2);
            };
            match Config::load(&path) {
                Ok(c) => {
                    println!(
                        "ok: {} dataset root(s), sim_hz = {}",
                        c.datasets.len(),
                        c.sim_hz
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => {
            eprintln!("usage: mocap <check-config> ...");
            ExitCode::from(2)
        }
    }
}
