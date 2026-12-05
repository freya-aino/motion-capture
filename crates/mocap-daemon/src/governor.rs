//! Live budget governor (docs/modes.md, "Resource budget" and design rule 7).
//!
//! Samples CPU use (this process), GPU use and VRAM (through a [`GpuProbe`], when a backend
//! provides one), frame time and latency. When the cap or the frame deadline is at risk it steps
//! down the quality ladder; with sustained headroom it steps back up. VRAM is reserved up front
//! for the chosen model tier, and a tier that does not fit is refused.

use mocap_core::mode::LiveBudget;
use mocap_core::protocol::GovernorStatus;
use std::collections::VecDeque;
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

/// GPU utilisation and memory of this process, from the compute backend.
pub trait GpuProbe: Send {
    /// GPU utilisation in `[0, 1]`, if measurable.
    fn utilisation(&mut self) -> Option<f32>;
    /// VRAM used by this process in bytes, if measurable.
    fn vram_used(&mut self) -> Option<u64>;
    /// Total VRAM of the device in bytes, if known.
    fn vram_total(&mut self) -> Option<u64>;
}

/// No GPU backend attached (the CPU-only pipeline).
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
    /// How often utilisation is sampled and the ladder reconsidered.
    pub interval: Duration,
    /// Sustained headroom needed before stepping back up.
    pub recover_after: Duration,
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
            frame_times: Window::new(600),
            latencies: Window::new(600),
            cpu,
            gpu,
            cpu_util: None,
            gpu_util: None,
            vram: None,
            vram_total,
            step: 0,
            last_eval: Instant::now(),
            headroom_since: None,
            interval: Duration::from_secs(1),
            recover_after: Duration::from_secs(5),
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

    fn has_headroom(&self) -> bool {
        let deadline_ms = self.deadline.as_secs_f32() * 1e3;
        let h = 0.6;
        self.cpu_util.is_none_or(|c| c < self.budget.cpu_util * h)
            && self.gpu_util.is_none_or(|g| g < self.budget.gpu_util * h)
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
            self.headroom_since = None;
            if self.step < max {
                self.step += 1;
                return Some(self.step);
            }
        } else if self.has_headroom() && self.step > 0 {
            let since = *self.headroom_since.get_or_insert(now);
            if now.duration_since(since) >= self.recover_after {
                self.headroom_since = None;
                self.step -= 1;
                return Some(self.step);
            }
        } else {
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
}
