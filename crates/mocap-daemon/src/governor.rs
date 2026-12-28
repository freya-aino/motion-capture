//! Live budget governor (docs/modes.md, "Resource budget" and design rule 7).
//!
//! Samples CPU use (this process), GPU use and VRAM (through a [`GpuProbe`], when a backend
//! provides one), frame time and latency. When the cap or the frame deadline is at risk it steps
//! down the quality ladder; with sustained headroom it steps back up. VRAM is reserved up front
//! for the chosen model tier, and a tier that does not fit is refused.

use mocap_core::mode::LiveBudget;
use mocap_core::protocol::GovernorStatus;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The ordered degradations (docs/modes.md, design rule 7). Step 0 is full quality.
pub const LADDER: [&str; 6] = [
    "full",
    "lower_input_resolution",
    "longer_detect_interval",
    "no_face_hand_detail",
    "fewer_cameras",
    "smaller_model_tier",
];

// The hysteresis, as named constants (`DMN-10`).
//
// Before this item the ladder's hysteresis was three emergent behaviours, each measured by
// `DMN-5` and none of them chosen: a recovery hold that was the only damping anywhere, a
// headroom factor written as a local `let h = 0.6`, and a frame-time window whose depth set a
// recovery tail nobody had named. Each part is now a constant with a test, and the two that
// could plausibly be the other way round are **fields**, so a test can run the governor both
// ways rather than reading a comment.
//
// What was chosen, and why:
//
// - **Down is immediate, up is slow.** A budget is a cap and not a target, so pressure is acted
//   on by the first evaluation that sees it ([`DEFAULT_PRESSURE_BEFORE_STEP_DOWN`] is zero),
//   while climbing back asks for [`DEFAULT_RECOVER_AFTER`] of continuous headroom. The ladder's
//   only damping in the down direction is [`DEFAULT_INTERVAL`], which is the controller's sample
//   rate: one rung per interval, never one per frame.
// - **Pressure inside the hold restarts it**, so an oscillating load *ratchets* to the floor
//   rather than flapping across the cap ([`DEFAULT_RESET_RECOVERY_ON_PRESSURE`]). For a budget
//   that is the right way round — a session that keeps touching the cap should settle under it,
//   not oscillate through it — and it is a field, so the flapping alternative is reachable and
//   tested.
// - **Recovery asks for a margin, not merely compliance** ([`RECOVERY_FRACTION`]): every signal
//   must be under this fraction of its cap. That fraction *is* the comparison hysteresis, the
//   band between the cap (step down) and the margin (step up), and a load inside it holds its
//   rung.
//
/// How often utilisation is sampled and the ladder reconsidered, and the only thing damping the
/// down direction.
pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(1);

/// Continuous headroom needed before the ladder climbs one rung.
pub const DEFAULT_RECOVER_AFTER: Duration = Duration::from_secs(5);

/// Continuous pressure needed before the ladder steps **down** one rung: zero, deliberately.
///
/// A cap that is already exceeded is not a prediction, so there is nothing to confirm by
/// waiting; waiting would mean spending a budget the session does not have for however long the
/// hold lasted. The rate limit that keeps this from being once per frame is
/// [`Governor::interval`], which is asserted separately. The behaviour is a field
/// ([`Governor::pressure_before_step_down`]) rather than a constant so that the chosen zero is
/// pinned against a non-zero one rather than described.
pub const DEFAULT_PRESSURE_BEFORE_STEP_DOWN: Duration = Duration::ZERO;

/// Whether pressure inside the recovery hold restarts the hold (the **ratchet**), rather than
/// leaving the accumulated headroom to be resumed.
///
/// True: the hold means *continuous* headroom. An oscillating load therefore settles at the
/// floor and leaves it only after [`Governor::recover_after`] of real quiet, which is the
/// opposite failure to flapping and the one a budget should prefer — every rung it gives up is a
/// cost paid once, while flapping across the cap pays it on every interval *and* exceeds the cap
/// on half of them.
pub const DEFAULT_RESET_RECOVERY_ON_PRESSURE: bool = true;

/// Fraction of each cap a signal must be **under** before it counts as headroom.
///
/// The comparison hysteresis: the ladder steps down above a cap and up only below this fraction
/// of it, so the band in between is a dead zone in which a rung is held. Applied to every signal
/// the governor reads, CPU, GPU utilisation, VRAM against the Live VRAM cap (`DMN-9`) and the
/// frame-time p99 against the deadline, so that no signal is a cap in one direction and nothing
/// in the other.
pub const RECOVERY_FRACTION: f32 = 0.6;

/// Depth of the frame-time and latency windows, in samples.
///
/// The frame-time statistic is a p99 over this window, which gives the window a *duration* —
/// [`frame_time_window_duration`] — and therefore a hysteresis of its own: a slow patch holds the
/// p99 up until the window has nearly turned over. [`FRAME_TIME_RECOVERY_SAMPLES`] is how long
/// that takes, and the test on it is what keeps this a derived number rather than a surprise.
pub const FRAME_TIME_WINDOW: usize = 600;

/// Good frames needed to clear a frame-time window full of bad ones, derived from
/// [`FRAME_TIME_WINDOW`] and the 99th percentile: the p99 reads a sample at index
/// `round((len - 1) * 0.99)`, so at most `FRAME_TIME_WINDOW - 1 - 593 = 6` samples may be over
/// the deadline, which leaves `600 - 6 = 594` that must be under it.
///
/// This is the frame-time hysteresis stated as the number it is. It is paced by the **frame
/// rate** rather than by any of the governor's durations: at 30 Hz it is
/// `frame_time_window_duration(30.0)` ≈ 19.8 s, about four times [`DEFAULT_RECOVER_AFTER`]. Kept
/// rather than decayed, because the deadline statistic a Live session is judged on *is* the p99
/// over a window, and a decay would make the recovery threshold depend on when the slow patch
/// happened; what the item asked for, and what this provides, is the duration being stated.
pub const FRAME_TIME_RECOVERY_SAMPLES: usize = 594;

/// How long [`FRAME_TIME_RECOVERY_SAMPLES`] takes at a given frame rate: the frame-time
/// window's hysteresis as a duration, which is the form the rest of the governor's holds are in.
///
/// Exposed rather than left implicit (`DMN-10`): the governor's own durations do not describe it,
/// because it is paced by the frame rate and the governor is not told the frame rate.
pub fn frame_time_window_duration(rate_hz: f32) -> Duration {
    if rate_hz > 0.0 {
        Duration::from_secs_f64(FRAME_TIME_RECOVERY_SAMPLES as f64 / rate_hz as f64)
    } else {
        Duration::ZERO
    }
}

/// GPU utilisation and memory of this process, from the compute backend (`DMN-1`).
///
/// Three figures, because three is what the governor reads and no more: [`Governor::evaluate`]
/// compares `utilisation` against `LiveBudget::gpu_util`, and `vram_used` against
/// `LiveBudget::vram_bytes(vram_total)` — a fraction, so the cap exists only once the total is
/// known — while [`reserve_tier`] needs the total alone, before a session has used any VRAM, to
/// refuse a tier that does not fit. A probe reporting anything else would be reporting what
/// nothing decides on.
///
/// **Every figure is optional, and `None` means *unmeasured*, never *zero*.** The distinction is
/// load-bearing: `mocap bench` reports an unmeasured figure as *not measured* and makes the Live
/// verdict **undecided** rather than a pass ([mocap-cli](../../mocap-cli/SPEC.md)), and the governor
/// treats an unmeasured figure as no evidence either way — a probe answering `Some(0.0)` would
/// turn an unmeasured cap into a satisfied one. The `Option` is what makes that unrepresentable:
/// there is no reading a caller can mistake for a measured zero.
///
/// **A real probe is one implementation of this.** It replaces [`NoGpu`] at the one place the
/// daemon builds a probe (`DaemonConfig::gpu`) and nothing else changes.
/// [`LinuxGpu`](crate::gpu::LinuxGpu) is the one that exists: this process's share from its own
/// DRM clients in `/proc/self/fdinfo`, the device's total from sysfs. The utilisation and the
/// used VRAM are **this process's**, which is what the caps are on — a whole-device figure
/// (sysfs `gpu_busy_percent`, `mem_info_vram_used`) includes every other program on the card, and
/// a probe that has only that must answer `None` here rather than offer it. The *total* cannot
/// come from `mocap-nn`'s `smoke::DeviceFacts`, whose limits are the adapter's advertised maxima
/// — `max_buffer_size` is not a device's memory — and which says so itself. Where no API answers,
/// a probe must report `None` rather than the closest number to hand.
pub trait GpuProbe: Send {
    /// GPU utilisation by this process in `[0, 1]`, if measurable.
    fn utilisation(&mut self) -> Option<f32>;
    /// VRAM used by this process in bytes, if measurable.
    fn vram_used(&mut self) -> Option<u64>;
    /// Total VRAM of the device in bytes, if known.
    fn vram_total(&mut self) -> Option<u64>;
}

/// No GPU backend attached (the CPU-only pipeline), and the daemon's default.
///
/// Reports every figure as **unmeasured**. It is not a zero-load device: a device that read zero
/// would satisfy the GPU and VRAM caps for free.
pub struct NoGpu;

impl GpuProbe for NoGpu {
    fn utilisation(&mut self) -> Option<f32> {
        None
    }
    fn vram_used(&mut self) -> Option<u64> {
        None
    }
    fn vram_total(&mut self) -> Option<u64> {
        None
    }
}

/// One GPU reading: what a [`GpuProbe`] answers at one instant.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuSample {
    pub utilisation: Option<f32>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
}

/// A probe whose reading is set from outside, for driving the governor over a scripted load
/// profile (`DMN-5`) — and, like [`FixedCpu`], for a backend that reports utilisation another
/// way.
///
/// It is a handle as well as a probe: clone it, hand one clone to [`Governor::new`] and keep the
/// other to write the next sample with. A reading stays put until it is replaced, so a profile
/// describes the shape of a load rather than needing an entry per call, and both of the
/// governor's reads within one evaluation see the same sample — as they would of a device.
#[derive(Clone, Default)]
pub struct ScriptedGpu(Arc<Mutex<GpuSample>>);

impl ScriptedGpu {
    pub fn new(sample: GpuSample) -> ScriptedGpu {
        ScriptedGpu(Arc::new(Mutex::new(sample)))
    }

    /// The reading every later call answers with.
    pub fn set(&self, sample: GpuSample) {
        *self.0.lock().expect("lock") = sample;
    }

    fn get(&self) -> GpuSample {
        *self.0.lock().expect("lock")
    }
}

impl GpuProbe for ScriptedGpu {
    fn utilisation(&mut self) -> Option<f32> {
        self.get().utilisation
    }
    fn vram_used(&mut self) -> Option<u64> {
        self.get().vram_used
    }
    fn vram_total(&mut self) -> Option<u64> {
        self.get().vram_total
    }
}

/// Process CPU time in seconds (Linux `/proc/self/stat`); `None` elsewhere.
pub fn process_cpu_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // Fields after the parenthesised command name; utime and stime are fields 14 and 15.
    let after = stat.rsplit_once(')')?.1;
    let fields: Vec<&str> = after.split_whitespace().collect();
    let utime: f64 = fields.get(11)?.parse().ok()?;
    let stime: f64 = fields.get(12)?.parse().ok()?;
    // USER_HZ is 100 on every mainstream Linux configuration.
    Some((utime + stime) / 100.0)
}

/// Where the governor reads CPU utilisation from.
///
/// Separated from [`CpuProbe`] for the same reason [`GpuProbe`] is a trait: the governor's
/// decisions are then testable without depending on what else the machine happens to be doing.
/// A test that injects a utilisation and then lets [`Governor::evaluate`] re-measure the real
/// process is a test of the machine's load, not of the quality ladder.
pub trait CpuSource: Send {
    /// Utilisation since the previous call, as a fraction of all cores; `None` when unknown.
    fn sample(&mut self) -> Option<f32>;
}

impl CpuSource for CpuProbe {
    fn sample(&mut self) -> Option<f32> {
        CpuProbe::sample(self)
    }
}

/// A constant utilisation, for tests and for backends that report it another way.
pub struct FixedCpu(pub Option<f32>);

impl CpuSource for FixedCpu {
    fn sample(&mut self) -> Option<f32> {
        self.0
    }
}

/// CPU utilisation of this process over an interval, as a fraction of all cores.
pub struct CpuProbe {
    last: Option<(Instant, f64)>,
    cores: f64,
}

impl Default for CpuProbe {
    fn default() -> Self {
        CpuProbe {
            last: None,
            cores: std::thread::available_parallelism().map_or(1, |n| n.get()) as f64,
        }
    }
}

impl CpuProbe {
    pub fn sample(&mut self) -> Option<f32> {
        let now = Instant::now();
        let cpu = process_cpu_seconds()?;
        let out = self.last.map(|(t, c)| {
            let wall = now.duration_since(t).as_secs_f64().max(1e-6);
            ((cpu - c) / (wall * self.cores)) as f32
        });
        self.last = Some((now, cpu));
        out
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ReserveError {
    #[error("tier '{tier}' needs {need} bytes of VRAM but the Live cap allows {cap}")]
    DoesNotFit { tier: String, need: u64, cap: u64 },
    #[error("unknown tier '{0}'")]
    UnknownTier(String),
}

/// A model tier and the VRAM it reserves.
#[derive(Clone, Debug, PartialEq)]
pub struct Tier {
    pub name: String,
    pub vram_bytes: u64,
}

/// Pick a tier: the requested one, or the largest that fits the VRAM cap. Tiers are ordered
/// from largest to smallest.
pub fn reserve_tier(
    tiers: &[Tier],
    requested: Option<&str>,
    budget: &LiveBudget,
    vram_total: Option<u64>,
) -> Result<Tier, ReserveError> {
    let cap = vram_total.map(|t| budget.vram_bytes(t));
    let fits = |t: &Tier| cap.is_none_or(|c| t.vram_bytes <= c);
    match requested {
        Some(name) => {
            let t = tiers
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| ReserveError::UnknownTier(name.into()))?;
            if fits(t) {
                Ok(t.clone())
            } else {
                Err(ReserveError::DoesNotFit {
                    tier: t.name.clone(),
                    need: t.vram_bytes,
                    cap: cap.unwrap_or(0),
                })
            }
        }
        None => tiers.iter().find(|t| fits(t)).cloned().ok_or_else(|| {
            let smallest = tiers.last().expect("at least one tier");
            ReserveError::DoesNotFit {
                tier: smallest.name.clone(),
                need: smallest.vram_bytes,
                cap: cap.unwrap_or(0),
            }
        }),
    }
}

/// Rolling percentile over the last `cap` samples.
#[derive(Clone, Debug)]
pub struct Window {
    samples: VecDeque<f32>,
    cap: usize,
}

impl Window {
    pub fn new(cap: usize) -> Window {
        Window {
            samples: VecDeque::with_capacity(cap),
            cap,
        }
    }

    pub fn push(&mut self, v: f32) {
        if self.samples.len() == self.cap {
            self.samples.pop_front();
        }
        self.samples.push_back(v);
    }

    pub fn percentile(&self, p: f32) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let mut v: Vec<f32> = self.samples.iter().copied().collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let i = ((v.len() - 1) as f32 * p).round() as usize;
        v[i]
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

pub struct Governor {
    pub budget: LiveBudget,
    tier: String,
    deadline: Duration,
    frame_times: Window,
    latencies: Window,
    cpu: Box<dyn CpuSource>,
    gpu: Box<dyn GpuProbe>,
    cpu_util: Option<f32>,
    gpu_util: Option<f32>,
    vram: Option<u64>,
    vram_total: Option<u64>,
    step: u32,
    last_eval: Instant,
    headroom_since: Option<Instant>,
    pressure_since: Option<Instant>,
    /// How often utilisation is sampled and the ladder reconsidered
    /// ([`DEFAULT_INTERVAL`]).
    pub interval: Duration,
    /// Sustained headroom needed before stepping back up ([`DEFAULT_RECOVER_AFTER`]).
    pub recover_after: Duration,
    /// Sustained pressure needed before stepping down one rung
    /// ([`DEFAULT_PRESSURE_BEFORE_STEP_DOWN`], which is zero: a cap already exceeded needs no
    /// confirming).
    pub pressure_before_step_down: Duration,
    /// Whether pressure inside the recovery hold restarts it — the **ratchet**
    /// ([`DEFAULT_RESET_RECOVERY_ON_PRESSURE`]).
    pub reset_recovery_on_pressure: bool,
}

impl Governor {
    pub fn new(
        budget: LiveBudget,
        tier: impl Into<String>,
        deadline: Duration,
        gpu: Box<dyn GpuProbe>,
    ) -> Governor {
        let mut cpu: Box<dyn CpuSource> = Box::new(CpuProbe::default());
        cpu.sample();
        let mut gpu = gpu;
        let vram_total = gpu.vram_total();
        Governor {
            budget,
            tier: tier.into(),
            deadline,
            frame_times: Window::new(FRAME_TIME_WINDOW),
            latencies: Window::new(FRAME_TIME_WINDOW),
            cpu,
            gpu,
            cpu_util: None,
            gpu_util: None,
            vram: None,
            vram_total,
            step: 0,
            last_eval: Instant::now(),
            headroom_since: None,
            pressure_since: None,
            interval: DEFAULT_INTERVAL,
            recover_after: DEFAULT_RECOVER_AFTER,
            pressure_before_step_down: DEFAULT_PRESSURE_BEFORE_STEP_DOWN,
            reset_recovery_on_pressure: DEFAULT_RESET_RECOVERY_ON_PRESSURE,
        }
    }

    pub fn step(&self) -> u32 {
        self.step
    }

    pub fn record(&mut self, frame_time: Duration, latency: Option<Duration>) {
        self.frame_times.push(frame_time.as_secs_f32() * 1e3);
        if let Some(l) = latency {
            self.latencies.push(l.as_secs_f32() * 1e3);
        }
    }

    fn over_budget(&self) -> bool {
        let deadline_ms = self.deadline.as_secs_f32() * 1e3;
        let vram_over = match (self.vram, self.vram_total) {
            (Some(v), Some(t)) => v > self.budget.vram_bytes(t),
            _ => false,
        };
        self.cpu_util.is_some_and(|c| c > self.budget.cpu_util)
            || self.gpu_util.is_some_and(|g| g > self.budget.gpu_util)
            || vram_over
            || (!self.frame_times.is_empty() && self.frame_times.percentile(0.99) > deadline_ms)
    }

    /// Whether every signal is under [`RECOVERY_FRACTION`] of its cap — a *margin*, not mere
    /// compliance.
    ///
    /// VRAM is one of them (`DMN-9`). It used to be left out, which made a session sitting at
    /// exactly its VRAM cap climb back to the rung whose tier reservation had been sized against
    /// that cap, on the strength of the other signals alone. The choice recorded here is the
    /// symmetric one: VRAM is a cap in both directions like everything else the governor reads,
    /// so recovery asks for the same margin against it. An **unmeasured** figure is no evidence
    /// either way and does not block recovery, which is the rule the whole probe seam is built
    /// on; so is a used figure with no total, since the cap is a fraction of the total.
    fn has_headroom(&self) -> bool {
        let deadline_ms = self.deadline.as_secs_f32() * 1e3;
        let h = RECOVERY_FRACTION;
        let vram_ok = match (self.vram, self.vram_total) {
            (Some(v), Some(t)) => (v as f64) < self.budget.vram_bytes(t) as f64 * h as f64,
            _ => true,
        };
        self.cpu_util.is_none_or(|c| c < self.budget.cpu_util * h)
            && self.gpu_util.is_none_or(|g| g < self.budget.gpu_util * h)
            && vram_ok
            && self.frame_times.percentile(0.99) < deadline_ms * h
    }

    /// Sample utilisation and move along the ladder; returns the new step when it changed.
    pub fn evaluate(&mut self, now: Instant) -> Option<u32> {
        if now.duration_since(self.last_eval) < self.interval {
            return None;
        }
        self.last_eval = now;
        self.cpu_util = self.cpu.sample().or(self.cpu_util);
        self.gpu_util = self.gpu.utilisation();
        self.vram = self.gpu.vram_used();
        let max = (LADDER.len() - 1) as u32;
        if self.over_budget() {
            // The ratchet: continuous headroom means continuous, so pressure inside the hold
            // throws away what had accumulated. A field, so the other policy is testable.
            if self.reset_recovery_on_pressure {
                self.headroom_since = None;
            }
            let since = *self.pressure_since.get_or_insert(now);
            if now.duration_since(since) >= self.pressure_before_step_down && self.step < max {
                self.pressure_since = None;
                self.step += 1;
                return Some(self.step);
            }
        } else if self.has_headroom() && self.step > 0 {
            self.pressure_since = None;
            let since = *self.headroom_since.get_or_insert(now);
            if now.duration_since(since) >= self.recover_after {
                self.headroom_since = None;
                self.step -= 1;
                return Some(self.step);
            }
        } else {
            self.pressure_since = None;
            self.headroom_since = None;
        }
        None
    }

    pub fn status(&self) -> GovernorStatus {
        GovernorStatus {
            tier: self.tier.clone(),
            ladder_step: self.step,
            ladder_label: LADDER[self.step as usize].into(),
            cpu_util: self.cpu_util,
            gpu_util: self.gpu_util,
            vram_bytes: self.vram,
            frame_time_p50_ms: self.frame_times.percentile(0.5),
            frame_time_p99_ms: self.frame_times.percentile(0.99),
            latency_p50_ms: self.latencies.percentile(0.5),
            over_budget: self.over_budget(),
        }
    }

    /// Replace where CPU utilisation is read from. Also clears the last reading, so the next
    /// [`Governor::evaluate`] reflects the new source rather than the old measurement.
    pub fn set_cpu_source(&mut self, cpu: Box<dyn CpuSource>) {
        self.cpu = cpu;
        self.cpu_util = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeGpu(f32, u64, u64);
    impl GpuProbe for FakeGpu {
        fn utilisation(&mut self) -> Option<f32> {
            Some(self.0)
        }
        fn vram_used(&mut self) -> Option<u64> {
            Some(self.1)
        }
        fn vram_total(&mut self) -> Option<u64> {
            Some(self.2)
        }
    }

    const GB: u64 = 1 << 30;

    #[test]
    fn tier_reservation_refuses_what_does_not_fit() {
        let tiers = [
            Tier {
                name: "large".into(),
                vram_bytes: 4 * GB,
            },
            Tier {
                name: "small".into(),
                vram_bytes: GB,
            },
        ];
        let b = LiveBudget::default();
        // 12 GB card: cap 2.4 GB.
        assert_eq!(
            reserve_tier(&tiers, None, &b, Some(12 * GB)).unwrap().name,
            "small"
        );
        assert!(matches!(
            reserve_tier(&tiers, Some("large"), &b, Some(12 * GB)),
            Err(ReserveError::DoesNotFit { .. })
        ));
        assert!(matches!(
            reserve_tier(&tiers, None, &b, Some(2 * GB)),
            Err(ReserveError::DoesNotFit { .. })
        ));
        assert_eq!(reserve_tier(&tiers, None, &b, None).unwrap().name, "large");
        assert!(matches!(
            reserve_tier(&tiers, Some("x"), &b, None),
            Err(ReserveError::UnknownTier(_))
        ));
    }

    #[test]
    fn steps_down_when_over_budget_and_recovers_with_headroom() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "small",
            Duration::from_millis(33),
            Box::new(FakeGpu(0.5, GB, 12 * GB)),
        );
        g.interval = Duration::ZERO;
        g.recover_after = Duration::ZERO;
        // Pin CPU use: `evaluate` re-samples its source, so leaving the real probe in place
        // would make this a test of whatever else the machine is doing.
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        let t0 = Instant::now();
        // GPU at 50 % is over the 20 % cap: step down twice.
        assert_eq!(g.evaluate(t0), Some(1));
        assert_eq!(g.evaluate(t0 + Duration::from_millis(1)), Some(2));
        assert!(g.status().over_budget);
        assert_eq!(g.status().ladder_label, LADDER[2]);
        // Headroom: back up one step at a time.
        g.gpu = Box::new(FakeGpu(0.01, GB / 10, 12 * GB));
        g.set_cpu_source(Box::new(FixedCpu(Some(0.01))));
        assert_eq!(g.evaluate(t0 + Duration::from_millis(2)), Some(1));
    }

    #[test]
    fn missing_the_frame_deadline_counts_as_over_budget() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "t",
            Duration::from_millis(10),
            Box::new(NoGpu),
        );
        g.interval = Duration::ZERO;
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        for _ in 0..100 {
            g.record(Duration::from_millis(25), Some(Duration::from_millis(40)));
        }
        assert_eq!(g.evaluate(Instant::now()), Some(1));
        let s = g.status();
        assert!((s.frame_time_p99_ms - 25.0).abs() < 0.1);
        assert!((s.latency_p50_ms - 40.0).abs() < 0.1);
    }

    #[test]
    fn cpu_time_is_readable_on_linux() {
        if cfg!(target_os = "linux") {
            assert!(process_cpu_seconds().is_some());
        }
    }

    /// The quality ladder is a state machine with a floor and a ceiling: it walks down one rung
    /// per evaluation while pressure lasts, stops at the last rung instead of running off the
    /// end, and walks back up one rung at a time, never past full quality.
    #[test]
    fn the_ladder_has_a_floor_and_a_ceiling() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "small",
            Duration::from_millis(33),
            Box::new(FakeGpu(0.9, GB, 12 * GB)),
        );
        g.interval = Duration::ZERO;
        g.recover_after = Duration::ZERO;
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        let t = Instant::now();
        let last = (LADDER.len() - 1) as u32;
        for expected in 1..=last {
            assert_eq!(g.evaluate(t), Some(expected));
        }
        // At the bottom: still over budget, but there is nothing left to give up.
        assert_eq!(g.step(), last);
        assert_eq!(g.evaluate(t), None, "the ladder must not run off its end");
        assert_eq!(g.step(), last);

        g.gpu = Box::new(FakeGpu(0.0, 0, 12 * GB));
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        for expected in (0..last).rev() {
            assert_eq!(g.evaluate(t), Some(expected));
        }
        assert_eq!(g.step(), 0);
        assert_eq!(g.evaluate(t), None, "full quality is the ceiling");
    }

    /// Recovery needs *sustained* headroom: one quiet sample is not enough, and pressure in the
    /// middle restarts the clock. Otherwise the session would oscillate across the budget.
    #[test]
    fn stepping_back_up_needs_sustained_headroom() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "small",
            Duration::from_millis(33),
            Box::new(FakeGpu(0.9, GB, 12 * GB)),
        );
        g.interval = Duration::ZERO;
        g.recover_after = Duration::from_secs(5);
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        let t = Instant::now();
        assert_eq!(g.evaluate(t), Some(1));

        g.gpu = Box::new(FakeGpu(0.0, 0, 12 * GB));
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        assert_eq!(
            g.evaluate(t),
            None,
            "the first quiet sample only starts the clock"
        );
        assert_eq!(g.evaluate(t + Duration::from_secs(4)), None);
        // Pressure returns: the headroom clock restarts from scratch.
        g.gpu = Box::new(FakeGpu(0.9, GB, 12 * GB));
        assert_eq!(g.evaluate(t + Duration::from_secs(5)), Some(2));
        g.gpu = Box::new(FakeGpu(0.0, 0, 12 * GB));
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        assert_eq!(g.evaluate(t + Duration::from_secs(6)), None);
        assert_eq!(g.evaluate(t + Duration::from_secs(10)), None);
        assert_eq!(g.evaluate(t + Duration::from_secs(11)), Some(1));
    }

    /// `interval` is a real rate limit: evaluations inside it are ignored entirely, so the
    /// governor cannot thrash once per frame.
    #[test]
    fn evaluation_is_rate_limited_by_the_interval() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "t",
            Duration::from_millis(33),
            Box::new(FakeGpu(0.9, GB, 12 * GB)),
        );
        g.interval = Duration::from_secs(1);
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        let t = Instant::now();
        assert_eq!(g.evaluate(t), None, "too soon after construction");
        assert_eq!(g.evaluate(t + Duration::from_millis(999)), None);
        assert_eq!(g.evaluate(t + Duration::from_secs(1)), Some(1));
        assert_eq!(g.evaluate(t + Duration::from_millis(1500)), None);
        assert_eq!(g.evaluate(t + Duration::from_secs(2)), Some(2));
    }

    /// VRAM over the Live cap is pressure in its own right, with no CPU, GPU or deadline signal.
    #[test]
    fn vram_over_the_cap_is_over_budget() {
        // 12 GB card, 20 % cap = 2.4 GB; this process holds 3 GB.
        let mut g = Governor::new(
            LiveBudget::default(),
            "t",
            Duration::from_secs(1),
            Box::new(FakeGpu(0.0, 3 * GB, 12 * GB)),
        );
        g.interval = Duration::ZERO;
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        assert_eq!(g.evaluate(Instant::now()), Some(1));
        let s = g.status();
        assert!(s.over_budget);
        assert_eq!(s.vram_bytes, Some(3 * GB));
        // Unknown total VRAM cannot be judged, so it is not treated as pressure.
        let mut g = Governor::new(
            LiveBudget::default(),
            "t",
            Duration::from_secs(1),
            Box::new(NoGpu),
        );
        g.interval = Duration::ZERO;
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        assert_eq!(g.evaluate(Instant::now()), None);
        assert!(!g.status().over_budget);
    }

    /// `GovernorStatus` is what clients see (docs/modes.md: *it exposes current use and tier*),
    /// so every field must be the measurement, not a placeholder.
    #[test]
    fn status_reports_measurements_truthfully() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "student-s",
            Duration::from_millis(33),
            Box::new(FakeGpu(0.42, 2 * GB, 16 * GB)),
        );
        g.interval = Duration::ZERO;
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        // Before any sample: no invented numbers.
        let s = g.status();
        assert_eq!(s.tier, "student-s");
        assert_eq!((s.ladder_step, s.ladder_label.as_str()), (0, LADDER[0]));
        assert_eq!((s.gpu_util, s.vram_bytes), (None, None));
        assert_eq!((s.frame_time_p50_ms, s.latency_p50_ms), (0.0, 0.0));

        for ms in [10.0, 12.0, 14.0, 16.0, 18.0] {
            g.record(
                Duration::from_secs_f32(ms / 1e3),
                Some(Duration::from_secs_f32(ms * 2.0 / 1e3)),
            );
        }
        g.evaluate(Instant::now());
        let s = g.status();
        assert_eq!(s.gpu_util, Some(0.42));
        assert_eq!(s.vram_bytes, Some(2 * GB));
        assert!((s.frame_time_p50_ms - 14.0).abs() < 0.1, "{s:?}");
        assert!((s.frame_time_p99_ms - 18.0).abs() < 0.1, "{s:?}");
        assert!((s.latency_p50_ms - 28.0).abs() < 0.1, "{s:?}");
        // GPU at 42 % is over the 20 % cap, so the report must say so and the label must track
        // the step the governor actually took.
        assert!(s.over_budget);
        assert_eq!(s.ladder_step, 1);
        assert_eq!(s.ladder_label, LADDER[1]);
        assert_eq!(s.ladder_label, LADDER[s.ladder_step as usize]);
    }

    #[test]
    fn the_window_is_a_rolling_percentile() {
        let mut w = Window::new(4);
        assert!(w.is_empty());
        assert_eq!(w.percentile(0.5), 0.0, "an empty window has no opinion");
        for v in [1.0, 2.0, 3.0, 4.0, 5.0] {
            w.push(v);
        }
        // Capped at 4 samples: the first is gone.
        assert_eq!(w.len(), 4);
        assert_eq!(w.percentile(0.0), 2.0);
        assert_eq!(w.percentile(1.0), 5.0);
        // Out of order in, sorted out.
        let mut w = Window::new(3);
        for v in [9.0, 1.0, 5.0] {
            w.push(v);
        }
        assert_eq!(w.percentile(0.5), 5.0);
    }

    /// A tier that fits exactly is accepted: the cap is inclusive, so the reference machine's
    /// 2.4 GB budget is usable in full.
    #[test]
    fn a_tier_that_fits_exactly_is_accepted() {
        let budget = LiveBudget::default();
        let cap = budget.vram_bytes(12 * GB);
        let tiers = [
            Tier {
                name: "exact".into(),
                vram_bytes: cap,
            },
            Tier {
                name: "tiny".into(),
                vram_bytes: 0,
            },
        ];
        assert_eq!(
            reserve_tier(&tiers, None, &budget, Some(12 * GB))
                .expect("fits")
                .name,
            "exact"
        );
        assert_eq!(
            reserve_tier(&tiers, Some("exact"), &budget, Some(12 * GB))
                .expect("fits")
                .name,
            "exact"
        );
        // One byte more does not.
        let over = [Tier {
            name: "over".into(),
            vram_bytes: cap + 1,
        }];
        assert_eq!(
            reserve_tier(&over, None, &budget, Some(12 * GB)),
            Err(ReserveError::DoesNotFit {
                tier: "over".into(),
                need: cap + 1,
                cap
            })
        );
    }

    const CARD: u64 = 12 * GB;

    /// A governor on the daemon's own settings, reading a scripted probe: the one-second
    /// evaluation interval and the five-second recovery hold are what a Live session runs with,
    /// so the profile below is a session's worth of load and not a tuning of its own.
    fn scripted_governor(script: &ScriptedGpu) -> Governor {
        let mut g = Governor::new(
            LiveBudget::default(),
            "small",
            Duration::from_millis(33),
            Box::new(script.clone()),
        );
        g.interval = Duration::from_secs(1);
        g.recover_after = Duration::from_secs(5);
        // Pin CPU use: `evaluate` re-samples its source, so the real probe would make this a
        // test of whatever else the machine is doing.
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        g
    }

    fn load(utilisation: f32, vram_used: u64) -> GpuSample {
        GpuSample {
            utilisation: Some(utilisation),
            vram_used: Some(vram_used),
            vram_total: Some(CARD),
        }
    }

    /// Whether a sample is over a Live cap, computed from the budget rather than from the
    /// governor, so the governor's own report is checked against something independent.
    fn over_a_cap(sample: &GpuSample) -> bool {
        let b = LiveBudget::default();
        sample.utilisation.is_some_and(|u| u > b.gpu_util)
            || sample.vram_used.is_some_and(|v| v > b.vram_bytes(CARD))
    }

    /// The null probe reports **unmeasured**, and nothing can read it as a measured zero
    /// (`DMN-1`). A probe answering `0` would hand the session a device that satisfies the GPU
    /// and VRAM caps for free; the `Option` is what makes that unrepresentable.
    #[test]
    fn the_null_probe_reports_unmeasured_and_not_zero() {
        let mut p = NoGpu;
        assert_eq!(p.utilisation(), None);
        assert_eq!(p.vram_used(), None);
        assert_eq!(p.vram_total(), None);
        // Said the other way round, because this is the confusion the type prevents.
        assert_ne!(p.utilisation(), Some(0.0));
        assert_ne!(p.vram_used(), Some(0));
        assert_ne!(p.vram_total(), Some(0));
    }

    /// An unmeasured figure is never a satisfied cap. `mocap bench` makes a missing GPU figure
    /// an **undecided** Live verdict rather than a pass ([mocap-cli](../../mocap-cli/SPEC.md)), and
    /// this is the daemon-side half of that rule: with no probe, `GovernorStatus` carries no GPU
    /// numbers to decide on, and the governor neither claims the cap is met nor that it is
    /// broken. A probe that read zero would pass both halves silently.
    #[test]
    fn an_unmeasured_gpu_figure_is_never_a_satisfied_cap() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "small",
            Duration::from_millis(33),
            Box::new(NoGpu),
        );
        g.interval = Duration::ZERO;
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        assert_eq!(g.evaluate(Instant::now()), None);
        let s = g.status();
        // Absent, not zero: a client (and `mocap bench`) can tell the two apart.
        assert_eq!(
            s.gpu_util, None,
            "an unmeasured figure must not be reported"
        );
        assert_eq!(s.vram_bytes, None);
        assert_ne!(s.gpu_util, Some(0.0));
        assert_ne!(s.vram_bytes, Some(0));
        // Nothing was measured, so nothing is over budget *and* nothing is under it either: the
        // ladder has not moved and there is no GPU figure for a verdict to compare to a cap.
        assert!(!s.over_budget);
        assert_eq!(s.ladder_step, 0);
        // And the VRAM cap is a fraction of a total that is not known, so no tier can be
        // refused for not fitting — abstention rather than a cap of zero.
        let tiers = [Tier {
            name: "large".into(),
            vram_bytes: 8 * GB,
        }];
        assert_eq!(
            reserve_tier(&tiers, None, &LiveBudget::default(), None)
                .expect("an unknown total caps nothing")
                .name,
            "large"
        );
    }

    /// `DMN-5`: the governor driven over a **scripted load profile** — idle, a sustained climb
    /// into pressure, then sustained headroom — asserting the four behaviours docs/modes.md
    /// design rule 7 requires. The trace is compared whole, so a governor that reacted at the
    /// wrong time fails rather than merely ending in the right place.
    ///
    /// This is an open loop: the scripted load does not fall because the ladder stepped, since
    /// nothing in this crate couples a rung to a device's utilisation. What is asserted is the
    /// controller's action and its report, not that degrading actually relieved a real device.
    #[test]
    fn a_scripted_load_profile_steps_down_and_recovers_only_on_sustained_headroom() {
        let idle = load(0.05, GB / 2);
        let heavy = load(0.45, GB);
        let quiet = load(0.02, GB / 5);
        let mut profile = vec![idle; 3];
        profile.extend([heavy; 4]);
        profile.extend([quiet; 24]);

        let script = ScriptedGpu::new(profile[0]);
        let mut g = scripted_governor(&script);
        let t0 = Instant::now();
        let mut trace = Vec::new();
        for (tick, sample) in profile.iter().enumerate() {
            script.set(*sample);
            let now = t0 + g.interval * (tick as u32 + 1);
            if let Some(step) = g.evaluate(now) {
                trace.push((tick, step));
            }
            let s = g.status();
            // Never silently over a cap: the report says so on every single evaluation where a
            // measured figure is over, and never says so when none is.
            assert_eq!(
                s.over_budget,
                over_a_cap(sample),
                "tick {tick} reported over_budget {} for {sample:?}",
                s.over_budget
            );
            // And the report is the governor's actual position, not a stale label.
            assert_eq!(s.ladder_step, g.step());
            assert_eq!(s.ladder_label, LADDER[s.ladder_step as usize]);
        }

        // Ticks 3-6: pressure, one rung per evaluation interval. Ticks 7-11: headroom, and no
        // recovery inside the five-second hold. Tick 12 is the first rung back, five seconds
        // after the headroom began; each further rung costs another five seconds, because a
        // step up clears the clock rather than letting the rest of the climb come for free.
        assert_eq!(
            trace,
            vec![
                (3, 1),
                (4, 2),
                (5, 3),
                (6, 4),
                (12, 3),
                (18, 2),
                (24, 1),
                (30, 0)
            ],
            "the whole trace, so a reaction at the wrong tick fails"
        );
        assert_eq!(
            g.step(),
            0,
            "the profile ends in headroom, so at full quality"
        );
        assert!(!g.status().over_budget);
    }

    /// Pressure that arrives faster than the evaluation interval does not jump rungs: the
    /// interval is the controller's sample rate, so a hundred evaluations inside one second buy
    /// one rung and not a hundred. The ladder still reaches the floor under pressure that
    /// *lasts*, which is what distinguishes rate limiting from ignoring.
    #[test]
    fn pressure_rising_faster_than_the_interval_buys_one_rung_per_interval() {
        let script = ScriptedGpu::new(load(0.05, GB / 2));
        let mut g = scripted_governor(&script);
        let t0 = Instant::now();
        // A spike to 95 % inside the first interval, evaluated every 10 ms.
        script.set(load(0.95, 2 * GB));
        let mut steps = Vec::new();
        for i in 1..=300u32 {
            if let Some(step) = g.evaluate(t0 + Duration::from_millis(10) * i) {
                steps.push(step);
            }
        }
        // Three seconds of pressure, three rungs - not thirty, and not one per frame.
        assert_eq!(steps, vec![1, 2, 3]);
        let last = (LADDER.len() - 1) as u32;
        for i in 300..1000u32 {
            g.evaluate(t0 + Duration::from_millis(10) * i);
        }
        assert_eq!(g.step(), last, "sustained pressure still reaches the floor");
    }

    /// VRAM is a different knob: pressure with the GPU idle still steps the ladder, since the
    /// VRAM cap is its own cap.
    ///
    /// And it is a cap in **both** directions since `DMN-9`: sitting at exactly the cap is not a
    /// violation (the cap is inclusive, as tier reservation asserts) but it is not headroom
    /// either, so the session holds its rung instead of climbing back to the one whose tier
    /// reservation was sized against that same cap.
    #[test]
    fn vram_pressure_with_gpu_headroom_steps_the_ladder() {
        let cap = LiveBudget::default().vram_bytes(CARD);
        let script = ScriptedGpu::new(load(0.01, 3 * GB));
        let mut g = scripted_governor(&script);
        let t0 = Instant::now();
        // 3 GB on a 12 GB card is over the 2.4 GB cap, with the GPU at 1 %.
        assert_eq!(g.evaluate(t0 + Duration::from_secs(1)), Some(1));
        let s = g.status();
        assert!(s.over_budget);
        assert_eq!((s.gpu_util, s.vram_bytes), (Some(0.01), Some(3 * GB)));
        // Still over: the ladder keeps walking down on the VRAM signal alone.
        assert_eq!(g.evaluate(t0 + Duration::from_secs(2)), Some(2));
        // Exactly at the cap is not over it, so the ladder stops walking down...
        script.set(load(0.01, cap));
        assert_eq!(g.evaluate(t0 + Duration::from_secs(3)), None);
        assert!(!g.status().over_budget);
        // ...and it does not climb either, however long the other signals stay quiet: at the cap
        // there is no VRAM margin, and recovery asks every signal for one (`DMN-9`).
        for secs in [4, 8, 20, 60] {
            assert_eq!(
                g.evaluate(t0 + Duration::from_secs(secs)),
                None,
                "no VRAM margin at the cap, so no rung back"
            );
        }
        assert_eq!(g.step(), 2);
        // Under the margin, the ordinary hold applies and the rung comes back.
        script.set(load(
            0.01,
            (cap as f64 * RECOVERY_FRACTION as f64) as u64 - 1,
        ));
        assert_eq!(g.evaluate(t0 + Duration::from_secs(61)), None);
        assert_eq!(g.evaluate(t0 + Duration::from_secs(66)), Some(1));
    }

    /// A load that oscillates around the cap - the case a controller without hysteresis flaps
    /// on. Measured, not assumed: the governor does **not** flap, because any pressure inside
    /// `recover_after` restarts the clock, so every second quiet sample is wasted and the ladder
    /// ratchets to the floor and stays there. Zero direction changes, which is the opposite
    /// failure to flapping: an oscillating load ends at the lowest quality and only leaves it
    /// after five continuous seconds of quiet.
    #[test]
    fn an_oscillating_load_ratchets_down_rather_than_flapping() {
        let script = ScriptedGpu::new(load(0.05, GB / 2));
        let mut g = scripted_governor(&script);
        let t0 = Instant::now();
        let mut trace = Vec::new();
        for tick in 0..20u32 {
            // 25 % and 5 % about the 20 % cap, alternating on the evaluation interval.
            script.set(load(if tick % 2 == 0 { 0.25 } else { 0.05 }, GB / 2));
            if let Some(step) = g.evaluate(t0 + g.interval * (tick + 1)) {
                trace.push((tick, step));
            }
        }
        let last = (LADDER.len() - 1) as u32;
        let ups = trace.windows(2).filter(|w| w[1].1 < w[0].1).count();
        let downs = trace.windows(2).filter(|w| w[1].1 > w[0].1).count() + 1;
        assert_eq!(
            (ups, downs, g.step()),
            (0, last as usize, last),
            "measured: {trace:?}"
        );
        // Twenty seconds of oscillation, and the session is at the floor with no way back while
        // the oscillation lasts. Quiet for five continuous seconds and it climbs again.
        script.set(load(0.05, GB / 2));
        assert_eq!(g.evaluate(t0 + Duration::from_secs(21)), None);
        assert_eq!(g.evaluate(t0 + Duration::from_secs(26)), Some(last - 1));
    }

    /// With the recovery hold at zero the same oscillating load flaps on every evaluation - one
    /// rung down, one rung up, nineteen direction changes in twenty seconds. That is what
    /// [`DEFAULT_RECOVER_AFTER`] buys, said as a number: the hold is the hysteresis in the up
    /// direction, and `DMN-10`'s other two constants
    /// ([`DEFAULT_PRESSURE_BEFORE_STEP_DOWN`], [`DEFAULT_RESET_RECOVERY_ON_PRESSURE`]) are what
    /// decide the down direction and the ratchet.
    #[test]
    fn without_the_recovery_hold_the_same_load_flaps_every_interval() {
        let script = ScriptedGpu::new(load(0.05, GB / 2));
        let mut g = scripted_governor(&script);
        g.recover_after = Duration::ZERO;
        let t0 = Instant::now();
        let mut trace = Vec::new();
        for tick in 0..20u32 {
            script.set(load(if tick % 2 == 0 { 0.25 } else { 0.05 }, GB / 2));
            if let Some(step) = g.evaluate(t0 + g.interval * (tick + 1)) {
                trace.push(step);
            }
        }
        assert_eq!(trace.len(), 20, "a change on every single evaluation");
        let changes = trace.windows(2).filter(|w| w[0] != w[1]).count();
        assert_eq!((changes, trace[0], trace[1]), (19, 1, 0), "{trace:?}");
    }

    /// Frame-time pressure has a hysteresis nobody chose: the window is 600 samples deep and
    /// does not decay, so a slow patch keeps the p99 above the recovery threshold until the
    /// window has almost entirely turned over. Measured here: after 200 frames at 100 ms on a
    /// 33 ms deadline, **594** frames at 5 ms are needed before the governor sees headroom -
    /// about 20 s at 30 Hz, four times `recover_after`, and governed by the frame rate rather
    /// than by any duration the governor exposes.
    #[test]
    fn a_slow_patch_blocks_recovery_until_the_frame_time_window_turns_over() {
        let mut g = Governor::new(
            LiveBudget::default(),
            "small",
            Duration::from_millis(33),
            Box::new(NoGpu),
        );
        g.set_cpu_source(Box::new(FixedCpu(Some(0.0))));
        for _ in 0..200 {
            g.record(Duration::from_millis(100), None);
        }
        assert!(!g.has_headroom());
        let mut fast = 0;
        while !g.has_headroom() {
            g.record(Duration::from_millis(5), None);
            fast += 1;
            assert!(fast <= 2000, "the window never cleared");
        }
        assert_eq!(fast, FRAME_TIME_RECOVERY_SAMPLES);
    }

    /// `DMN-10`: the frame-time window's hysteresis is now a stated number, and the number is
    /// *derived* from the window depth and the percentile rather than observed. The p99 reads
    /// the sample at `round((len - 1) * 0.99)`, so a full window tolerates `len - 1 - that`
    /// samples over the deadline and no more; everything else must be under it.
    #[test]
    fn the_frame_time_windows_recovery_tail_is_derived_from_its_depth() {
        let index = ((FRAME_TIME_WINDOW - 1) as f32 * 0.99).round() as usize;
        let tolerated = FRAME_TIME_WINDOW - 1 - index;
        assert_eq!(tolerated, 6);
        assert_eq!(
            FRAME_TIME_RECOVERY_SAMPLES,
            FRAME_TIME_WINDOW - tolerated,
            "the constant must be the derivation, not a measured coincidence"
        );
        // And the duration that implies, which is the form the governor's other holds take. It
        // is paced by the frame rate, which is why it has to be a function and not a constant:
        // at 30 Hz it is about four times the recovery hold.
        let at_30 = frame_time_window_duration(30.0);
        assert!(
            (at_30.as_secs_f64() - 19.8).abs() < 1e-6,
            "{at_30:?} at 30 Hz"
        );
        assert!(at_30 > DEFAULT_RECOVER_AFTER * 3 && at_30 < DEFAULT_RECOVER_AFTER * 5);
        assert_eq!(frame_time_window_duration(60.0), at_30 / 2);
        // A frame rate nobody knows yet is not a duration to invent.
        assert_eq!(frame_time_window_duration(0.0), Duration::ZERO);
    }

    /// Every part of the hysteresis is a named constant, and a governor a Live session builds
    /// starts on exactly those (`DMN-10`). A controller constant with no test is a comment.
    #[test]
    fn a_new_governor_starts_on_the_named_hysteresis_constants() {
        let g = Governor::new(
            LiveBudget::default(),
            "small",
            Duration::from_millis(33),
            Box::new(NoGpu),
        );
        assert_eq!(g.interval, DEFAULT_INTERVAL);
        assert_eq!(g.recover_after, DEFAULT_RECOVER_AFTER);
        assert_eq!(
            g.pressure_before_step_down,
            DEFAULT_PRESSURE_BEFORE_STEP_DOWN
        );
        assert_eq!(
            g.reset_recovery_on_pressure,
            DEFAULT_RESET_RECOVERY_ON_PRESSURE
        );
        // The two the design picks a side on, said as the side they pick.
        assert_eq!(
            DEFAULT_PRESSURE_BEFORE_STEP_DOWN,
            Duration::ZERO,
            "down is immediate: a cap already exceeded needs no confirming"
        );
        assert!(
            g.reset_recovery_on_pressure,
            "the ratchet is the chosen policy"
        );
        assert_eq!(g.frame_times.cap, FRAME_TIME_WINDOW);
        assert_eq!(g.latencies.cap, FRAME_TIME_WINDOW);
    }

    /// `DMN-10`, the down direction: stepping down is deliberately immediate, and the choice is
    /// a knob rather than a property of the code. At the default of zero one over-cap sample is
    /// a rung; at a three-second hold the same pressure must *last* three seconds, and an
    /// oscillating load that is never over the cap for that long never steps at all.
    #[test]
    fn stepping_down_is_immediate_by_choice_and_the_choice_is_tunable() {
        let script = ScriptedGpu::new(load(0.05, GB / 2));
        let mut g = scripted_governor(&script);
        let t0 = Instant::now();
        script.set(load(0.45, GB / 2));
        assert_eq!(
            g.evaluate(t0 + Duration::from_secs(1)),
            Some(1),
            "the first evaluation that sees pressure acts on it"
        );

        // The same load against a three-second pressure hold.
        let script = ScriptedGpu::new(load(0.05, GB / 2));
        let mut g = scripted_governor(&script);
        g.pressure_before_step_down = Duration::from_secs(3);
        let t0 = Instant::now();
        script.set(load(0.45, GB / 2));
        assert_eq!(g.evaluate(t0 + Duration::from_secs(1)), None);
        assert_eq!(g.evaluate(t0 + Duration::from_secs(2)), None);
        assert_eq!(g.evaluate(t0 + Duration::from_secs(3)), None);
        assert_eq!(
            g.evaluate(t0 + Duration::from_secs(4)),
            Some(1),
            "three seconds of continuous pressure, then one rung"
        );
        // ...and the hold starts again, so the second rung costs another three seconds.
        assert_eq!(g.evaluate(t0 + Duration::from_secs(5)), None);
        assert_eq!(g.evaluate(t0 + Duration::from_secs(8)), Some(2));
        // Pressure that does not last never steps: the oscillating load of the tests below is
        // over the cap on alternate evaluations only.
        let script = ScriptedGpu::new(load(0.05, GB / 2));
        let mut g = scripted_governor(&script);
        g.pressure_before_step_down = Duration::from_secs(3);
        let t0 = Instant::now();
        let mut trace = Vec::new();
        for tick in 0..20u32 {
            script.set(load(if tick % 2 == 0 { 0.25 } else { 0.05 }, GB / 2));
            if let Some(step) = g.evaluate(t0 + g.interval * (tick + 1)) {
                trace.push((tick, step));
            }
        }
        assert_eq!(trace, vec![], "a hold the pressure never fills");
    }

    /// `DMN-10`, the ratchet: an oscillating load settles at the floor *because* pressure inside
    /// the recovery hold restarts it, and that is a field. With it off the accumulated headroom
    /// survives the pressure, so the same load climbs back through the oscillation — the
    /// behaviour the default deliberately does not have.
    #[test]
    fn the_ratchet_is_a_choice_and_the_other_policy_is_reachable() {
        let oscillate = |reset: bool| {
            let script = ScriptedGpu::new(load(0.05, GB / 2));
            let mut g = scripted_governor(&script);
            g.reset_recovery_on_pressure = reset;
            let t0 = Instant::now();
            let mut trace = Vec::new();
            for tick in 0..20u32 {
                script.set(load(if tick % 2 == 0 { 0.25 } else { 0.05 }, GB / 2));
                if let Some(step) = g.evaluate(t0 + g.interval * (tick + 1)) {
                    trace.push(step);
                }
            }
            (trace, g.step())
        };
        let last = (LADDER.len() - 1) as u32;
        // The default: down only, to the floor, and it stays there.
        let (ratcheted, step) = oscillate(true);
        assert_eq!(ratcheted, vec![1, 2, 3, 4, 5]);
        assert_eq!(step, last);
        // Without the reset, quiet samples accumulate across the pressure between them, so the
        // ladder gives rungs back while the load is still oscillating across the cap.
        let (leaky, _) = oscillate(false);
        let ups = leaky.windows(2).filter(|w| w[1] < w[0]).count();
        assert!(
            ups > 0,
            "without the ratchet the ladder climbs back through the oscillation: {leaky:?}"
        );
        assert_ne!(leaky, ratcheted, "the two policies must differ");
        assert_eq!(
            ratcheted.windows(2).filter(|w| w[1] < w[0]).count(),
            0,
            "and the default must give nothing back while the load keeps crossing the cap"
        );
    }

    /// `DMN-10`, the comparison itself: [`RECOVERY_FRACTION`] is a dead band. A load above the
    /// margin but under the cap is neither pressure nor headroom, so the session holds the rung
    /// it has instead of stepping on a signal it is complying with.
    #[test]
    fn a_load_inside_the_recovery_margin_holds_its_rung() {
        let cap = LiveBudget::default().gpu_util;
        let script = ScriptedGpu::new(load(0.45, GB / 2));
        let mut g = scripted_governor(&script);
        let t0 = Instant::now();
        assert_eq!(g.evaluate(t0 + Duration::from_secs(1)), Some(1));
        // Between 60 % of the cap and the cap: compliant, but with no margin.
        let inside = cap * (RECOVERY_FRACTION + 1.0) / 2.0;
        assert!(inside < cap && inside > cap * RECOVERY_FRACTION);
        script.set(load(inside, GB / 2));
        for secs in 2..30 {
            assert_eq!(
                g.evaluate(t0 + Duration::from_secs(secs)),
                None,
                "inside the band the rung is held, at {secs} s"
            );
            assert!(!g.status().over_budget);
        }
        assert_eq!(g.step(), 1);
        // Below the margin it is headroom again, and the ordinary hold applies.
        script.set(load(cap * RECOVERY_FRACTION - 0.01, GB / 2));
        assert_eq!(g.evaluate(t0 + Duration::from_secs(30)), None);
        assert_eq!(g.evaluate(t0 + Duration::from_secs(35)), Some(0));
    }

    /// `DMN-9`: recovery asks VRAM for the same margin as every other signal, and an
    /// **unmeasured** figure is still no evidence either way — the rule the probe seam exists
    /// for. A probe with a used figure but no total cannot be judged against a fractional cap,
    /// so it does not block recovery either.
    #[test]
    fn recovery_requires_a_vram_margin_and_abstains_when_vram_is_unmeasured() {
        let cap = LiveBudget::default().vram_bytes(CARD);
        // `vram_total` is read once, when the governor is built, so it is part of the probe the
        // session starts with rather than something a later sample can take away.
        let climb = |vram_used: Option<u64>, vram_total: Option<u64>| {
            let script = ScriptedGpu::new(GpuSample {
                utilisation: Some(0.45),
                vram_used: Some(GB / 2),
                vram_total,
            });
            let mut g = scripted_governor(&script);
            let t0 = Instant::now();
            assert_eq!(g.evaluate(t0 + Duration::from_secs(1)), Some(1));
            script.set(GpuSample {
                utilisation: Some(0.01),
                vram_used,
                vram_total,
            });
            assert_eq!(g.evaluate(t0 + Duration::from_secs(2)), None);
            g.evaluate(t0 + Duration::from_secs(7))
        };
        // At the cap, and just inside the margin: compliant, no margin, no rung back.
        assert_eq!(climb(Some(cap), Some(CARD)), None);
        assert_eq!(climb(Some(cap * 9 / 10), Some(CARD)), None);
        // Under the margin: the rung comes back.
        assert_eq!(climb(Some(cap / 4), Some(CARD)), Some(0));
        // Unmeasured, in both the ways a probe can be unmeasured.
        assert_eq!(climb(None, None), Some(0), "no VRAM figure is no evidence");
        assert_eq!(
            climb(Some(8 * GB), None),
            Some(0),
            "a used figure with no total has no cap to be judged against"
        );
    }
}
