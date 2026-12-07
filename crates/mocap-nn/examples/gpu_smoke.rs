//! The one command behind the GPU track (`NN-2`): does a `wgpu` device construct here?
//!
//! ```text
//! cargo run -p mocap-nn --example gpu_smoke --features wgpu
//! ```
//!
//! Without `--features wgpu` it reports that the feature is not compiled in, which is outcome
//! (1) and deliberately not confusable with a driver problem. The exit code is `1` only for
//! outcome (4) — a device that constructs and then computes the wrong answer — so this can gate
//! a GPU machine's setup. See `mocap_nn::smoke` and README.md.

fn main() -> std::process::ExitCode {
    let outcome = mocap_nn::smoke::check();
    print!("{}", outcome.report());
    if outcome.is_failing() {
        std::process::ExitCode::FAILURE
    } else {
        std::process::ExitCode::SUCCESS
    }
}
