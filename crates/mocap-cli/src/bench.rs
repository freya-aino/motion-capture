//! `mocap bench`: run a reference Take through the pipeline and report what it cost.
//!
//! [docs/modes.md](../../../docs/modes.md) defines this as the budget benchmark: "runs a
//! reference Take at camera rate and reports GPU/CPU/VRAM use, p50/p99 frame time and end-to-end
//! latency, on each supported backend. CI gate on the CPU-side parts; GPU parts run on a labelled
//! runner." This module implements the CPU-side parts and *refuses to invent the rest*.
//!
//! # What is measured here
//! * **Frame time** — the interval between consecutive pipeline outputs, observed by this client.
//!   Unpaced (the default) that interval is the pipeline's service time per frame, which is the
//!   quantity the frame budget is about. Source-paced (`--realtime`) it is the camera period
//!   instead, so the report labels it as such and the budget verdict ignores it.
//! * **End-to-end latency** — the daemon's own stamp on each frame, from its arrival at the
//!   session to the pose leaving the pipeline. The daemon only stamps it for Live sessions, so a
//!   Transfer run reports it as unmeasured rather than as zero.
//! * **Throughput** — frames out per wall-clock second, against the camera rate.
//! * **CPU** — this process's utilisation as a fraction of all cores, from
//!   [`mocap_daemon::governor::CpuProbe`]. The daemon runs *in this process* for a benchmark
//!   precisely so that this number means something.
//!
//! # What is not measured here, and why
//! GPU utilisation and VRAM come from a [`mocap_daemon::governor::GpuProbe`], which the default
//! CPU pipeline does not provide; and on a machine with no Vulkan ICD the wgpu backend cannot be
//! instantiated at all, so there is nothing to probe. Those figures are therefore reported as
//! **not measured**, never as zero, and a Live verdict that needs them says it could not be
//! decided here. That is what "GPU parts run on a labelled runner" means in practice: the numbers
//! have to come from a machine that is labelled as the reference one, and
//! [docs/modes.md](../../../docs/modes.md) lists confirming that machine as an open question.

use crate::session::{Attached, settle, wait_for};
use mocap_core::mode::{LiveBudget, Mode};
use mocap_core::protocol::{
    Command, Event, GovernorStatus, Reply, SessionOptions, SessionState, SourceSpec, StreamKind,
};
use mocap_daemon::governor::CpuProbe;
use std::path::PathBuf;
use std::time::Instant;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// `mocap bench`: options as parsed from the command line.
pub struct BenchOptions {
    /// Reference Take to run.
    pub take: PathBuf,
    pub mode: Mode,
    /// Camera rate the budget is measured against; defaults to the Take's own rate.
    pub rate: Option<f64>,
    /// Pace the source by the Take's timestamps instead of running it as fast as it solves.
    pub realtime: bool,
    /// Outputs to discard before measuring.
    pub warmup: usize,
}

/// A pair of percentiles, as the budget benchmark reports them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Percentiles {
    pub p50: f64,
    pub p99: f64,
    /// How many samples these came from; zero when another component reported the percentiles
    /// itself rather than handing over its samples.
    pub count: usize,
}

impl Percentiles {
    /// Percentiles another component already computed (the daemon's governor).
    fn reported(p50: f64, p99: f64) -> Percentiles {
        Percentiles { p50, p99, count: 0 }
    }
}

/// Nearest-rank percentiles; `None` when there is nothing to summarise.
///
/// Nearest-rank rather than interpolated: with a handful of samples an interpolated p99 is a
/// number no frame actually took.
pub fn percentiles(samples: &[f64]) -> Option<Percentiles> {
    if samples.is_empty() {
        return None;
    }
    let mut v = samples.to_vec();
    v.sort_by(f64::total_cmp);
    let at = |q: f64| {
        let rank = (q * v.len() as f64).ceil() as usize;
        v[rank.clamp(1, v.len()) - 1]
    };
    Some(Percentiles {
        p50: at(0.50),
        p99: at(0.99),
        count: v.len(),
    })
}

/// Everything one benchmark run observed. Separated from [`Report`] so that the report, the
/// verdict and the printing are pure functions of injected numbers: a test that asserted on a
/// duration this machine produced would be a test of the machine's load.
#[derive(Clone, Debug, Default)]
pub struct Samples {
    /// Interval between consecutive pipeline outputs, in milliseconds.
    pub frame_time_ms: Vec<f64>,
    /// End-to-end latency the daemon stamped on each frame, in milliseconds (Live only).
    pub latency_ms: Vec<f64>,
    pub wall_s: f64,
    pub frames_in: u64,
    pub frames_out: u64,
    pub dropped: u64,
    /// This process's CPU use as a fraction of all cores.
    pub cpu_util: Option<f32>,
    pub gpu_util: Option<f32>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
    /// Whether the source was paced by the Take's timestamps.
    pub paced: bool,
    /// The reference Take's own duration, which fixes the default camera rate.
    pub take_duration_s: f64,
    /// The last governor report, when the session had one.
    pub governor: Option<GovernorStatus>,
}

/// Why a Live run is, or cannot be shown to be, within budget.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    /// Caps that were exceeded.
    pub over: Vec<String>,
    /// Figures the run could not measure, so the verdict is not a pass.
    pub unmeasured: Vec<&'static str>,
}

impl Verdict {
    /// A pass needs every cap respected *and* every figure measured. An unmeasured GPU is not a
    /// pass; it is an undecided benchmark.
    pub fn passes(&self) -> bool {
        self.over.is_empty() && self.unmeasured.is_empty()
    }

    fn line(&self) -> String {
        if self.passes() {
            return "within budget".into();
        }
        let mut parts = vec![];
        if !self.over.is_empty() {
            parts.push(format!("over budget: {}", self.over.join("; ")));
        }
        if !self.unmeasured.is_empty() {
            let mut s = format!("undecided: {} not measured", self.unmeasured.join(", "));
            if self.unmeasured.iter().any(|u| ["gpu", "vram"].contains(u)) {
                s += " (the GPU figures need a labelled runner)";
            }
            parts.push(s);
        }
        parts.join(" / ")
    }
}

/// Where a report's frame-time figures came from, which decides whether they can be held against
/// the frame budget at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameTimeSource {
    /// Intervals between pipeline outputs under an unpaced source: the service time per frame.
    OutputInterval,
    /// The daemon's own per-frame stage timing, which a Live session's governor measures. The
    /// only usable source for a camera-paced run, where output intervals are the camera period.
    Governor,
    /// Intervals under a paced source: the camera period, which says nothing about capacity.
    PacedInterval,
}

impl FrameTimeSource {
    /// Whether these figures are the pipeline's service time, and so comparable to the budget.
    fn is_service_time(self) -> bool {
        !matches!(self, FrameTimeSource::PacedInterval)
    }

    fn label(self) -> &'static str {
        match self {
            FrameTimeSource::OutputInterval => "frame time (output intervals)",
            FrameTimeSource::Governor => "frame time (daemon governor)",
            FrameTimeSource::PacedInterval => "output interval (camera-paced, not service time)",
        }
    }
}

/// The benchmark's findings, ready to print.
#[derive(Clone, Debug)]
pub struct Report {
    /// Which compute backend produced these numbers.
    pub backend: String,
    pub mode: Mode,
    /// Camera rate the run was measured against, in Hz.
    pub rate_hz: f64,
    /// Milliseconds one frame may take at that rate.
    pub frame_budget_ms: f64,
    pub throughput_fps: f64,
    pub frame_time: Option<Percentiles>,
    pub frame_time_source: FrameTimeSource,
    pub latency: Option<Percentiles>,
    pub samples: Samples,
    /// Only Live has a budget to be within ([docs/modes.md](../../../docs/modes.md)).
    pub verdict: Option<Verdict>,
}

impl Report {
    /// Builds the report from measurements. Pure: the same samples always give the same report.
    pub fn new(samples: Samples, mode: Mode, rate_hz: f64, budget: LiveBudget) -> Report {
        // A camera-paced run's output intervals are the camera period, so its frame time has to
        // come from the daemon's own timing; an unpaced run's intervals *are* the service time.
        let (frame_time, frame_time_source) = match (samples.paced, &samples.governor) {
            (true, Some(g)) => (
                Some(Percentiles::reported(
                    g.frame_time_p50_ms as f64,
                    g.frame_time_p99_ms as f64,
                )),
                FrameTimeSource::Governor,
            ),
            (true, None) => (
                percentiles(&samples.frame_time_ms),
                FrameTimeSource::PacedInterval,
            ),
            (false, _) => (
                percentiles(&samples.frame_time_ms),
                FrameTimeSource::OutputInterval,
            ),
        };
        // The daemon stamps latency on Live frames; the governor's own figure is the fallback
        // when subscriber events were dropped under load.
        let latency = percentiles(&samples.latency_ms).or_else(|| {
            let p50 = samples.governor.as_ref().map(|g| g.latency_p50_ms)?;
            (p50 > 0.0).then(|| Percentiles::reported(p50 as f64, p50 as f64))
        });
        let frame_budget_ms = if rate_hz > 0.0 { 1e3 / rate_hz } else { 0.0 };
        let throughput_fps = if samples.wall_s > 0.0 {
            samples.frames_out as f64 / samples.wall_s
        } else {
            0.0
        };
        let verdict = (mode == Mode::Live).then(|| {
            verdict(
                &samples,
                &frame_time,
                frame_time_source,
                &latency,
                rate_hz,
                frame_budget_ms,
                throughput_fps,
                budget,
            )
        });
        Report {
            backend: backend_label(),
            mode,
            rate_hz,
            frame_budget_ms,
            throughput_fps,
            frame_time,
            frame_time_source,
            latency,
            samples,
            verdict,
        }
    }

    pub fn print(&self) {
        let s = &self.samples;
        println!(
            "backend {}  mode {}  rate {:.2} Hz (frame budget {:.2} ms)",
            self.backend,
            match self.mode {
                Mode::Live => "live",
                Mode::Transfer => "transfer",
            },
            self.rate_hz,
            self.frame_budget_ms
        );
        println!(
            "frames  {} in, {} out, {} dropped  in {:.3} s  ({:.1} fps, {:.0}% of camera rate)",
            s.frames_in,
            s.frames_out,
            s.dropped,
            s.wall_s,
            self.throughput_fps,
            if self.rate_hz > 0.0 {
                100.0 * self.throughput_fps / self.rate_hz
            } else {
                0.0
            }
        );
        print_percentiles(self.frame_time_source.label(), self.frame_time);
        print_percentiles("end-to-end latency", self.latency);
        match s.cpu_util {
            Some(c) => println!("cpu     {:.1}% of all cores", 100.0 * c),
            None => println!("cpu     not measured (no /proc on this platform)"),
        }
        match s.gpu_util {
            Some(g) => println!("gpu     {:.1}%", 100.0 * g),
            None => println!("gpu     not measured: no GPU probe attached to this pipeline"),
        }
        match (s.vram_used, s.vram_total) {
            (Some(used), Some(total)) => println!(
                "vram    {:.0} MiB of {:.0} MiB ({:.1}%)",
                used as f64 / 1048576.0,
                total as f64 / 1048576.0,
                100.0 * used as f64 / total.max(1) as f64
            ),
            (Some(used), None) => println!(
                "vram    {:.0} MiB, device total unknown",
                used as f64 / 1048576.0
            ),
            _ => println!("vram    not measured: no GPU probe attached to this pipeline"),
        }
        if let Some(g) = &s.governor {
            println!(
                "governor tier {} at ladder step {} ({}){}",
                g.tier,
                g.ladder_step,
                g.ladder_label,
                if g.over_budget { ", over budget" } else { "" }
            );
        }
        match &self.verdict {
            Some(v) => println!("verdict {}", v.line()),
            None => println!("verdict none: only Live has a resource budget"),
        }
    }
}

fn print_percentiles(what: &str, p: Option<Percentiles>) {
    match p {
        Some(p) => println!(
            "{what}: p50 {:.3} ms  p99 {:.3} ms{}",
            p.p50,
            p.p99,
            match p.count {
                0 => String::new(),
                n => format!("  ({n} samples)"),
            }
        ),
        None => println!("{what}: not measured, the run produced no samples"),
    }
}

/// Which compute backend the numbers came from.
///
/// The daemon's reference pipeline is CPU-side, so that is what a benchmark on this build
/// measures. A build with the `wgpu` feature still says so, because the feature being compiled in
/// is not the same as a device being instantiable: that is exactly what the labelled runner is
/// for.
fn backend_label() -> String {
    let mut s = String::from("cpu (daemon reference pipeline)");
    if cfg!(feature = "wgpu") {
        s += " [built with wgpu; GPU stages are not exercised by this benchmark]";
    }
    s
}

/// The Live budget decision. Every input is passed in, so the decision is testable without
/// running anything.
#[allow(clippy::too_many_arguments)] // Every input is explicit so the decision stays pure.
fn verdict(
    s: &Samples,
    frame_time: &Option<Percentiles>,
    frame_time_source: FrameTimeSource,
    latency: &Option<Percentiles>,
    rate_hz: f64,
    frame_budget_ms: f64,
    throughput_fps: f64,
    budget: LiveBudget,
) -> Verdict {
    let mut v = Verdict::default();
    match s.cpu_util {
        Some(c) if c > budget.cpu_util => v.over.push(format!(
            "cpu {:.1}% > {:.0}% cap",
            100.0 * c,
            100.0 * budget.cpu_util
        )),
        Some(_) => {}
        None => v.unmeasured.push("cpu"),
    }
    match s.gpu_util {
        Some(g) if g > budget.gpu_util => v.over.push(format!(
            "gpu {:.1}% > {:.0}% cap",
            100.0 * g,
            100.0 * budget.gpu_util
        )),
        Some(_) => {}
        None => v.unmeasured.push("gpu"),
    }
    match (s.vram_used, s.vram_total) {
        (Some(used), Some(total)) => {
            let allowed = budget.vram_bytes(total);
            if used > allowed {
                v.over.push(format!(
                    "vram {used} B > {allowed} B ({:.0}% of the device)",
                    100.0 * budget.vram_fraction
                ));
            }
        }
        _ => v.unmeasured.push("vram"),
    }
    if s.dropped > 0 {
        v.over
            .push(format!("{} frame(s) dropped at the camera rate", s.dropped));
    }
    // Only service time can be held against the frame budget; a camera-paced run's output
    // intervals are the camera period and say nothing about capacity.
    if frame_time_source.is_service_time() {
        match frame_time {
            Some(p) if frame_budget_ms > 0.0 && p.p99 > frame_budget_ms => v.over.push(format!(
                "frame time p99 {:.3} ms > {:.3} ms budget",
                p.p99, frame_budget_ms
            )),
            Some(_) => {}
            None => v.unmeasured.push("frame time"),
        }
    } else {
        v.unmeasured.push("frame time");
    }
    // Throughput is only a capacity measurement when the source was not holding it back.
    if !s.paced && rate_hz > 0.0 && throughput_fps < rate_hz {
        v.over.push(format!(
            "throughput {throughput_fps:.1} fps below the {rate_hz:.1} Hz camera rate"
        ));
    }
    if latency.is_none() {
        v.unmeasured.push("end-to-end latency");
    }
    v
}

/// Runs the benchmark and prints the report.
pub fn bench(opts: &BenchOptions) -> Fallible<()> {
    run(opts)?.print();
    Ok(())
}

/// The run itself, separated from printing so a test can assert on the report's structure.
pub fn run(opts: &BenchOptions) -> Fallible<Report> {
    let budget = LiveBudget::default();
    // The daemon runs in this process so that the CPU figure measures the pipeline rather than
    // some other process's share of the machine.
    let mut a = Attached::in_process_with("mocap bench", |c| c.budget = budget)?;
    let probe = a.owned_gpu_probe();
    let result = measure(&mut a, opts, paced(opts), probe);
    a.close();
    let samples = result?;
    let rate = match opts.rate {
        Some(r) if r > 0.0 => r,
        Some(r) => return Err(format!("--rate must be positive, got {r}").into()),
        None => take_rate(&samples),
    };
    Ok(Report::new(samples, opts.mode, rate, budget))
}

/// Whether the reference Take is paced by its own timestamps.
///
/// Live is *always* paced, whatever `--realtime` says: [docs/modes.md](../../../docs/modes.md)
/// defines the budget benchmark as running the reference Take "at camera rate", and a Live
/// session fed faster than it solves drops the oldest frames by design — an unpaced Live run
/// measures the drop policy rather than the pipeline. Transfer never drops, so it is unpaced by
/// default and `--realtime` paces it for comparison.
fn paced(opts: &BenchOptions) -> bool {
    opts.realtime || opts.mode == Mode::Live
}

/// The Take's own frame rate, as the fallback camera rate.
fn take_rate(s: &Samples) -> f64 {
    if s.take_duration_s > 0.0 && s.frames_in > 1 {
        (s.frames_in - 1) as f64 / s.take_duration_s
    } else {
        0.0
    }
}

fn measure(
    a: &mut Attached,
    opts: &BenchOptions,
    paced: bool,
    mut gpu: Box<dyn mocap_daemon::governor::GpuProbe>,
) -> Fallible<Samples> {
    let c = &mut a.client;
    let path = opts.take.display().to_string();
    let Reply::Take(summary) = c.request(Command::LoadTake { path: path.clone() })? else {
        return Err("expected a take summary".into());
    };
    let Reply::SessionCreated { session } = c.request(Command::CreateSession(SessionOptions {
        mode: opts.mode,
        tier: None,
        source: SourceSpec::Take {
            path,
            realtime: paced,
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
        streams: vec![StreamKind::Frames, StreamKind::Poses, StreamKind::Governor],
    })?;
    let mut samples = Samples {
        paced,
        take_duration_s: summary.duration_s,
        ..Samples::default()
    };
    let mut cpu = CpuProbe::default();
    // The first sample only establishes the baseline; the second covers the run.
    cpu.sample();
    let started = Instant::now();
    let mut previous: Option<Instant> = None;
    let mut seen = 0usize;
    c.request(Command::StartCapture { session })?;
    wait_for(c, |e| {
        match e {
            Event::Pose { .. } => {
                let now = Instant::now();
                seen += 1;
                if let Some(p) = previous
                    && seen > opts.warmup
                {
                    samples.frame_time_ms.push((now - p).as_secs_f64() * 1e3);
                }
                previous = Some(now);
            }
            Event::Frame { frame, .. } => {
                if let Some(ms) = frame.latency_ms()
                    && seen >= opts.warmup
                {
                    samples.latency_ms.push(ms);
                }
            }
            Event::Governor { status, .. } => samples.governor = Some(status),
            Event::SessionState {
                state: SessionState::Finished,
                ..
            } => return Some(()),
            _ => {}
        }
        None
    })?;
    let info = settle(c, session)?;
    samples.wall_s = started.elapsed().as_secs_f64();
    samples.cpu_util = cpu.sample();
    samples.gpu_util = gpu.utilisation();
    samples.vram_used = gpu.vram_used();
    samples.vram_total = gpu.vram_total();
    samples.frames_in = info.frames_in;
    samples.frames_out = info.frames_out;
    samples.dropped = info.dropped;
    // The governor measures CPU itself for a Live session; prefer its figure when it has one.
    if let Some(g) = &samples.governor
        && let Some(cpu) = g.cpu_util
    {
        samples.cpu_util = Some(cpu);
    }
    if let Some(g) = &samples.governor {
        samples.gpu_util = samples.gpu_util.or(g.gpu_util);
        samples.vram_used = samples.vram_used.or(g.vram_bytes);
    }
    c.request(Command::CloseSession { session })?;
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::Quat;
    use mocap_core::stream::{Frame, Subject};
    use mocap_io::take::{TakeHeader, TakeWriter};
    use mocap_rig::Rig;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-cli-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir.join(name)
    }

    fn write_take(path: &std::path::Path, frames: u64) {
        let rig = Rig::canonical();
        let mut w =
            TakeWriter::create(path, TakeHeader::new("bench", Mode::Transfer)).expect("create");
        for i in 0..frames {
            let mut p = mocap_rig::rest_pose(&rig);
            p.rotations[rig.idx("forearm_l")] =
                Quat::from_axis_angle([1.0, 0.0, 0.0], 0.01 * i as f32);
            let mut f = Frame::new("bench", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(s);
            w.push(f).expect("push");
        }
        w.finish().expect("finish");
    }

    /// A governor report with the given frame-time percentiles, everything else neutral.
    fn governor_status(p50: f32, p99: f32) -> GovernorStatus {
        GovernorStatus {
            tier: "canonical".into(),
            ladder_step: 0,
            ladder_label: "full".into(),
            cpu_util: None,
            gpu_util: None,
            vram_bytes: None,
            frame_time_p50_ms: p50,
            frame_time_p99_ms: p99,
            latency_p50_ms: 0.0,
            over_budget: false,
        }
    }

    /// Samples with every figure present and comfortably inside the caps.
    fn healthy() -> Samples {
        Samples {
            frame_time_ms: vec![1.0, 2.0, 3.0, 4.0],
            latency_ms: vec![5.0, 6.0],
            wall_s: 1.0,
            frames_in: 60,
            frames_out: 60,
            dropped: 0,
            cpu_util: Some(0.05),
            gpu_util: Some(0.05),
            vram_used: Some(1024),
            vram_total: Some(1024 * 1024),
            paced: false,
            governor: None,
            take_duration_s: 2.0,
        }
    }

    #[test]
    fn percentiles_are_ordered_and_are_samples_that_occurred() {
        let p = percentiles(&[9.0, 1.0, 5.0, 3.0, 7.0]).expect("five samples");
        assert!(p.p50 <= p.p99, "{p:?}");
        assert_eq!(p.count, 5);
        for v in [p.p50, p.p99] {
            assert!(
                [1.0, 3.0, 5.0, 7.0, 9.0].contains(&v),
                "{v} is interpolated"
            );
        }
        assert_eq!(p.p99, 9.0, "nearest-rank p99 is the worst of five");
        let one = percentiles(&[2.5]).expect("one sample");
        assert_eq!((one.p50, one.p99), (2.5, 2.5));
    }

    #[test]
    fn an_empty_run_reports_no_percentiles_rather_than_zero() {
        assert!(percentiles(&[]).is_none());
        let r = Report::new(
            Samples::default(),
            Mode::Transfer,
            30.0,
            LiveBudget::default(),
        );
        assert!(r.frame_time.is_none());
        assert!(r.latency.is_none());
        assert_eq!(r.throughput_fps, 0.0);
    }

    #[test]
    fn only_live_gets_a_budget_verdict() {
        let t = Report::new(healthy(), Mode::Transfer, 30.0, LiveBudget::default());
        assert!(t.verdict.is_none(), "transfer has no resource budget");
        let l = Report::new(healthy(), Mode::Live, 30.0, LiveBudget::default());
        assert!(l.verdict.is_some());
    }

    #[test]
    fn a_live_run_inside_every_cap_passes() {
        let v = Report::new(healthy(), Mode::Live, 30.0, LiveBudget::default())
            .verdict
            .expect("live verdict");
        assert_eq!(v, Verdict::default(), "nothing over, nothing unmeasured");
        assert!(v.passes());
        assert_eq!(v.line(), "within budget");
    }

    #[test]
    fn a_cap_exceeded_is_named_in_the_verdict() {
        let mut s = healthy();
        s.cpu_util = Some(0.45);
        s.gpu_util = Some(0.9);
        s.vram_used = Some(1024 * 1024);
        let v = Report::new(s, Mode::Live, 30.0, LiveBudget::default())
            .verdict
            .expect("live verdict");
        assert!(!v.passes());
        assert_eq!(v.over.len(), 3, "{:?}", v.over);
        assert!(v.over.iter().any(|s| s.starts_with("cpu")), "{:?}", v.over);
        assert!(v.over.iter().any(|s| s.starts_with("gpu")), "{:?}", v.over);
        assert!(v.over.iter().any(|s| s.starts_with("vram")), "{:?}", v.over);
        assert!(v.unmeasured.is_empty());
    }

    #[test]
    fn a_missing_gpu_figure_leaves_the_verdict_undecided_not_passing() {
        let mut s = healthy();
        s.gpu_util = None;
        s.vram_used = None;
        s.vram_total = None;
        let v = Report::new(s, Mode::Live, 30.0, LiveBudget::default())
            .verdict
            .expect("live verdict");
        assert!(v.over.is_empty(), "nothing exceeded a cap: {:?}", v.over);
        assert!(!v.passes(), "an unmeasured GPU is not a pass");
        assert_eq!(v.unmeasured, vec!["gpu", "vram"]);
        assert!(v.line().contains("labelled runner"), "{}", v.line());
    }

    #[test]
    fn a_run_that_cannot_keep_up_with_the_camera_rate_is_over_budget() {
        let mut s = healthy();
        // 50 ms per frame cannot serve a 30 Hz camera (33.3 ms budget).
        s.frame_time_ms = vec![50.0; 10];
        s.frames_out = 10;
        s.wall_s = 0.5;
        let v = Report::new(s, Mode::Live, 30.0, LiveBudget::default())
            .verdict
            .expect("live verdict");
        assert!(v.over.iter().any(|r| r.contains("frame time p99")), "{v:?}");
        assert!(v.over.iter().any(|r| r.contains("camera rate")), "{v:?}");
    }

    #[test]
    fn dropped_frames_are_over_budget_however_fast_the_rest_was() {
        let mut s = healthy();
        s.dropped = 3;
        let v = Report::new(s, Mode::Live, 30.0, LiveBudget::default())
            .verdict
            .expect("live verdict");
        assert!(v.over.iter().any(|r| r.contains("dropped")), "{v:?}");
    }

    /// A camera-paced run's output intervals are the camera period. Holding them against the
    /// frame budget would fail every well-behaved run, so they are not service time and the
    /// report says the frame time was not measured.
    #[test]
    fn a_camera_paced_run_without_a_governor_cannot_judge_the_frame_budget() {
        let mut s = healthy();
        s.paced = true;
        s.frame_time_ms = vec![500.0; 10];
        s.frames_out = 2;
        let r = Report::new(s, Mode::Live, 30.0, LiveBudget::default());
        assert_eq!(r.frame_time_source, FrameTimeSource::PacedInterval);
        let v = r.verdict.expect("live verdict");
        assert!(v.over.is_empty(), "the camera period is not a cost: {v:?}");
        assert_eq!(v.unmeasured, vec!["frame time"]);
        assert!(!v.passes());
    }

    /// With a governor report the daemon has measured the stage time itself, which *is* service
    /// time even under pacing, so the budget can be judged after all.
    #[test]
    fn a_camera_paced_run_judges_the_frame_budget_from_the_governor() {
        let mut s = healthy();
        s.paced = true;
        s.frame_time_ms = vec![500.0; 10];
        s.governor = Some(governor_status(4.0, 50.0));
        let r = Report::new(s, Mode::Live, 30.0, LiveBudget::default());
        assert_eq!(r.frame_time_source, FrameTimeSource::Governor);
        let p = r.frame_time.expect("the governor reported percentiles");
        assert_eq!((p.p50, p.p99, p.count), (4.0, 50.0, 0));
        let v = r.verdict.expect("live verdict");
        assert!(
            v.over.iter().any(|o| o.contains("frame time p99")),
            "50 ms does not fit a 33.3 ms budget: {v:?}"
        );
    }

    /// Dropping frames is over budget whether the source was paced or not: a Live session that
    /// drops at the camera rate is exactly the failure the benchmark gates on.
    #[test]
    fn a_camera_paced_run_still_judges_dropped_frames() {
        let mut s = healthy();
        s.paced = true;
        s.dropped = 2;
        let v = Report::new(s, Mode::Live, 30.0, LiveBudget::default())
            .verdict
            .expect("live verdict");
        assert!(v.over.iter().any(|o| o.contains("dropped")), "{v:?}");
    }

    /// A paced run's throughput is the camera's, not the pipeline's, so it is not a shortfall.
    #[test]
    fn a_camera_paced_run_is_not_faulted_for_the_cameras_throughput() {
        let mut s = healthy();
        s.paced = true;
        s.frames_out = 3;
        s.wall_s = 1.0;
        let v = Report::new(s, Mode::Live, 30.0, LiveBudget::default())
            .verdict
            .expect("live verdict");
        assert!(
            !v.over.iter().any(|o| o.contains("throughput")),
            "the source held it back: {v:?}"
        );
    }

    #[test]
    fn a_run_without_latency_stamps_reports_latency_as_unmeasured() {
        // The daemon only stamps latency on Live frames (mocap-daemon's session loop).
        let mut s = healthy();
        s.latency_ms.clear();
        let r = Report::new(s, Mode::Live, 30.0, LiveBudget::default());
        assert!(r.latency.is_none());
        let v = r.verdict.expect("live verdict");
        assert!(v.unmeasured.contains(&"end-to-end latency"), "{v:?}");
    }

    #[test]
    fn the_frame_budget_follows_the_camera_rate() {
        let r = Report::new(healthy(), Mode::Live, 60.0, LiveBudget::default());
        assert!((r.frame_budget_ms - 16.666).abs() < 0.01, "{r:?}");
        let r = Report::new(healthy(), Mode::Live, 0.0, LiveBudget::default());
        assert_eq!(r.frame_budget_ms, 0.0, "an unknown rate sets no budget");
    }

    #[test]
    fn the_backend_label_never_claims_a_gpu_measurement() {
        let label = backend_label();
        assert!(label.starts_with("cpu"), "{label}");
        if cfg!(feature = "wgpu") {
            assert!(label.contains("not exercised"), "{label}");
        }
    }

    /// Structure only: no assertion on any duration, because the machine's load is not the
    /// subject of this test.
    #[test]
    fn a_real_run_produces_a_structurally_complete_report() {
        let take = tmp("bench.take");
        write_take(&take, 30);
        let r = run(&BenchOptions {
            take,
            mode: Mode::Transfer,
            rate: Some(30.0),
            realtime: false,
            warmup: 2,
        })
        .expect("bench");
        assert_eq!(r.samples.frames_in, 30);
        assert_eq!(r.samples.frames_out, 30);
        assert_eq!(r.samples.dropped, 0, "Transfer must not drop");
        let p = r.frame_time.expect("30 frames produce intervals");
        assert!(p.p50 <= p.p99);
        assert!(p.count > 0 && p.count < 30, "warmup was skipped: {p:?}");
        assert!(r.samples.gpu_util.is_none(), "no GPU probe is attached");
        assert!(r.samples.vram_used.is_none(), "no GPU probe is attached");
        assert!(r.verdict.is_none(), "transfer has no budget");
        r.print();
    }

    /// Structure only, again: a Live run is judged against the budget, and every frame the
    /// session read is accounted for as either an output or a drop. How many of each depends on
    /// what else the machine is doing, so neither count is asserted.
    #[test]
    fn a_live_run_is_judged_against_the_budget_and_accounts_for_every_frame() {
        let take = tmp("bench-live.take");
        write_take(&take, 30);
        let r = run(&BenchOptions {
            take,
            mode: Mode::Live,
            rate: None,
            realtime: false,
            warmup: 0,
        })
        .expect("bench");
        assert!((r.rate_hz - 30.0).abs() < 1e-6, "the take's own rate");
        assert_eq!(r.samples.frames_in, 30);
        assert_eq!(
            r.samples.frames_out + r.samples.dropped,
            r.samples.frames_in,
            "Live drops rather than queues, but nothing vanishes"
        );
        let v = r.verdict.as_ref().expect("live is budgeted");
        assert!(
            v.unmeasured.contains(&"gpu") && v.unmeasured.contains(&"vram"),
            "the GPU figures need a labelled runner: {v:?}"
        );
        assert!(!v.passes(), "an undecided benchmark is not a pass");
        r.print();
    }

    #[test]
    fn the_takes_own_rate_is_the_default_camera_rate() {
        let s = Samples {
            frames_in: 31,
            take_duration_s: 1.0,
            ..Samples::default()
        };
        assert!((take_rate(&s) - 30.0).abs() < 1e-9);
        assert_eq!(
            take_rate(&Samples::default()),
            0.0,
            "an empty take has no rate"
        );
    }

    #[test]
    fn a_non_positive_rate_is_rejected() {
        let take = tmp("bench-rate.take");
        write_take(&take, 4);
        let e = run(&BenchOptions {
            take,
            mode: Mode::Transfer,
            rate: Some(0.0),
            realtime: false,
            warmup: 0,
        })
        .expect_err("a zero camera rate is not a rate");
        assert!(e.to_string().contains("--rate"), "{e}");
    }
}
