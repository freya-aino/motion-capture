//! `mocap gate`: the full Live gate, assembled (`CLI-6`).
//!
//! [docs/modes.md](../../../docs/modes.md) gates distillation quality on "Live vs Transfer
//! metrics (OKS-AP, tracking error, foot skate) per tier", and the budget benchmark on the
//! resource caps. **No single metric crate can assemble that.** `TRAIN-2` established that only
//! OKS-AP of the three can live in `mocap-train`: tracking error is temporal over an identity's
//! trajectory and is `mocap-rl`'s, foot skate is a solved skeleton's contacts in `mocap-physics`'
//! ground model, and the dependency rule forbids `mocap-train` from naming either — a
//! reimplementation would be a second definition of another crate's metric. This crate is the
//! only one that may depend on all of them, so the assembly is here, and it is *only* an
//! assembly: every number is read from the crate that defines it.
//!
//! | Metric | Defined in | Read from |
//! | --- | --- | --- |
//! | OKS-AP | [`mocap_train::gap`] | [`LivePoseGap::gap`] |
//! | tracking error | [`mocap_rl::metrics`] | [`Evaluation::tracking_error`] |
//! | foot skate | [`mocap_physics::metrics`] | [`Evaluation::foot_skate`], which `mocap-rl`'s evaluator fills with [`mocap_physics::metrics::foot_skate`] |
//! | the resource caps | [`crate::bench`] | the budget benchmark's [`Verdict`] |
//!
//! # It cannot pass today, and does not pretend to
//!
//! Four of its inputs are absent and none of them is this crate's to supply: there are no model
//! tiers to compare (`BURN-5`, `VIS-7` — no Live student and no Transfer teacher exist), no
//! trained policy, so there is no Live trajectory to take a tracking error or a contact slide
//! over, no GPU figure (`DEC-11`, and no machine labelled as the reference one), and no recorded
//! baseline gap, without which "a change that widens the gap" has nothing to widen against.
//!
//! So the verdict is **undecided**, exactly as [`crate::bench`]'s is, and for the same reason: a
//! gate that reads *pass* because three of its inputs are missing is worse than no gate. Every
//! metric is reported with its availability, an absent input is named rather than defaulted to
//! zero, and [`Outcome::Pass`] is unreachable while anything is missing — asserted, both on
//! injected evidence that *is* complete (which passes, and fails when a gap widens) and on what
//! this workspace can actually produce (which does not).

use crate::bench::{self, BenchOptions, Verdict};
use mocap_core::mode::Mode;
use mocap_daemon::DaemonConfig;
use mocap_rig::Rig;
use mocap_rl::metrics::Evaluation;
use mocap_train::gap::LivePoseGap;
use std::collections::BTreeMap;
use std::path::PathBuf;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// `mocap gate`: options as parsed from the command line.
pub struct GateOptions {
    /// Reference Take the budget benchmark runs.
    pub take: PathBuf,
    /// Camera rate to measure the budget against; defaults to the Take's own rate.
    pub rate: Option<f64>,
    /// Outputs the benchmark discards before measuring.
    pub warmup: usize,
}

/// What one tier's Live student and Transfer teacher were measured to be.
///
/// Every field is an `Option` because every one of them is missing today, and the gate's whole
/// job is to say which. They are the metric crates' own types: this struct carries measurements,
/// it does not compute any.
#[derive(Clone, Debug, Default)]
pub struct TierEvidence {
    /// The model tier, as the daemon's quality ladder names it.
    pub tier: String,
    /// The pose heads' Live gap, from [`mocap_train::gap::live_pose_gap`].
    pub pose: Option<LivePoseGap>,
    /// The Transfer trajectory, from [`mocap_rl::metrics::evaluate`] or
    /// [`mocap_rl::metrics::replay`].
    pub teacher: Option<Evaluation>,
    /// The Live trajectory, measured the same way. Needs a trained policy.
    pub student: Option<Evaluation>,
}

/// One gate metric for one tier.
#[derive(Clone, Debug, PartialEq)]
pub struct Metric {
    /// The metric's name as [docs/modes.md](../../../docs/modes.md) lists it.
    pub name: &'static str,
    /// The module that *defines* it. The gate never redefines a metric, so this is also where
    /// the number came from.
    pub source: &'static str,
    /// The Live-vs-Transfer gap, signed so that **positive means Live is worse**, whichever
    /// direction the underlying metric runs in.
    pub gap: Option<f32>,
    /// What is absent, when there is no gap. Never a zero standing in for a measurement.
    pub missing: Option<&'static str>,
}

impl Metric {
    pub fn is_measured(&self) -> bool {
        self.gap.is_some()
    }

    fn measured(name: &'static str, source: &'static str, gap: f32) -> Metric {
        Metric {
            name,
            source,
            gap: Some(gap),
            missing: None,
        }
    }

    fn absent(name: &'static str, source: &'static str, missing: &'static str) -> Metric {
        Metric {
            name,
            source,
            gap: None,
            missing: Some(missing),
        }
    }

    fn line(&self) -> String {
        match (self.gap, self.missing) {
            (Some(g), _) => format!("gap {g:+.6}"),
            (None, Some(why)) => format!("not measured: {why}"),
            // Unreachable by construction, and still not reported as a number.
            (None, None) => "not measured".into(),
        }
    }
}

/// The three metrics of one tier, in docs/modes.md's order.
#[derive(Clone, Debug, PartialEq)]
pub struct TierGate {
    pub tier: String,
    pub metrics: Vec<Metric>,
}

/// The gap values a previous revision recorded, keyed `"<tier>/<metric>"`.
///
/// The gate's rule is "a change that **widens** the gap fails", so a gap on its own decides
/// nothing: it needs the number the last accepted revision had. Nothing in this workspace
/// records one yet, so the command always passes `None` and the gate says so.
#[derive(Clone, Debug, Default)]
pub struct Baseline {
    pub gaps: BTreeMap<String, f32>,
}

impl Baseline {
    fn get(&self, tier: &str, metric: &str) -> Option<f32> {
        self.gaps.get(&format!("{tier}/{metric}")).copied()
    }
}

/// How the gate came out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Every metric measured for every tier, no gap wider than its baseline, every cap
    /// respected and every budget figure measured.
    Pass,
    /// Something is definitely wrong: a gap widened, or a cap was exceeded. A breach is a
    /// decision, so it outranks the missing inputs, which are reported beside it.
    Fail,
    /// An input is missing. **Not a pass**, which is the whole point of `CLI-6`.
    Undecided,
}

impl Outcome {
    fn as_str(self) -> &'static str {
        match self {
            Outcome::Pass => "pass",
            Outcome::Fail => "fail",
            Outcome::Undecided => "undecided",
        }
    }
}

/// The assembled gate: every metric of every tier, the budget verdict, and what it adds up to.
#[derive(Clone, Debug)]
pub struct LiveGate {
    pub tiers: Vec<TierGate>,
    /// The budget benchmark's verdict ([`crate::bench`]), when one was run.
    pub budget: Option<Verdict>,
    /// Definite breaches: a widened gap or an exceeded cap.
    pub failures: Vec<String>,
    /// Inputs that are missing, each named.
    pub missing: Vec<String>,
}

impl LiveGate {
    pub fn outcome(&self) -> Outcome {
        if !self.failures.is_empty() {
            Outcome::Fail
        } else if !self.missing.is_empty() {
            Outcome::Undecided
        } else {
            Outcome::Pass
        }
    }

    /// A pass needs *everything*: every metric measured and nothing breached.
    pub fn passes(&self) -> bool {
        self.outcome() == Outcome::Pass
    }

    pub fn print(&self) {
        println!(
            "live gate  docs/modes.md: OKS-AP, tracking error and foot skate per tier, plus the \
             resource budget"
        );
        if self.tiers.is_empty() {
            println!("tiers   none");
        }
        for t in &self.tiers {
            println!("tier {}", t.tier);
            for m in &t.metrics {
                println!("  {:<15} {:<24} {}", m.name, m.source, m.line());
            }
        }
        match &self.budget {
            Some(v) => println!("budget  {}", verdict_line(v)),
            None => println!("budget  not measured: no budget benchmark was run"),
        }
        let all: Vec<&Metric> = self.tiers.iter().flat_map(|t| &t.metrics).collect();
        let measured = all.iter().filter(|m| m.is_measured()).count();
        println!(
            "gate    {} ({measured} of {} metric(s) measured over {} tier(s))",
            self.outcome().as_str(),
            all.len(),
            self.tiers.len()
        );
        for f in &self.failures {
            println!("  failed:  {f}");
        }
        for m in &self.missing {
            println!("  missing: {m}");
        }
        if !self.passes() {
            println!(
                "note    a gate is a pass only when every metric is measured and nothing was \
                 breached; undecided is not a pass."
            );
            if !self.missing.is_empty() {
                println!(
                    "note    none of the missing inputs is this crate's to supply: the model \
                     tiers are BURN-5 and VIS-7, the policy is mocap-rl's, the GPU figure needs \
                     a labelled runner (DEC-11), and nothing here records a baseline gap."
                );
            }
        }
    }
}

/// The budget verdict as one line. [`Verdict`]'s own wording, which this must not paraphrase.
fn verdict_line(v: &Verdict) -> String {
    let mut parts = vec![];
    if !v.over.is_empty() {
        parts.push(format!("over: {}", v.over.join("; ")));
    }
    if !v.unmeasured.is_empty() {
        parts.push(format!("not measured: {}", v.unmeasured.join(", ")));
    }
    if parts.is_empty() {
        return "within budget".into();
    }
    parts.join(" / ")
}

/// Reasons a metric is not measured. Each names what is absent, not that it failed.
const NO_POSE_HEADS: &str =
    "no Live student and Transfer teacher pose heads to compare (BURN-5, VIS-7)";
const NO_OKS: &str = "the pose protocol of this pair reports no OKS";
const NO_TRAJECTORIES: &str = "no Transfer or Live trajectory for this tier";
const NO_TEACHER: &str = "no Transfer trajectory for this tier";
const NO_POLICY: &str = "no trained policy, so there is no Live trajectory to measure";

/// Builds one tier's three metrics from whatever was measured for it.
fn tier_gate(e: &TierEvidence) -> TierGate {
    let oks = match &e.pose {
        None => Metric::absent("oks_ap", "mocap_train::gap", NO_POSE_HEADS),
        // `gap()` is signed by the metric's own direction already: positive is the student
        // behind, for a similarity metric as for an error one.
        Some(p) => match p.gap().oks_ap {
            Some(g) => Metric::measured("oks_ap", "mocap_train::gap", g),
            None => Metric::absent("oks_ap", "mocap_train::gap", NO_OKS),
        },
    };
    // Both temporal metrics come off the same pair of trajectories, so they are missing for the
    // same reasons and those reasons are told apart.
    let temporal = |name: &'static str, source: &'static str, of: fn(&Evaluation) -> f32| {
        match (&e.teacher, &e.student) {
            // Lower is better for both, so the Live side minus the Transfer side keeps
            // "positive means Live is worse".
            (Some(t), Some(s)) => Metric::measured(name, source, of(s) - of(t)),
            (None, None) => Metric::absent(name, source, NO_TRAJECTORIES),
            (None, Some(_)) => Metric::absent(name, source, NO_TEACHER),
            (Some(_), None) => Metric::absent(name, source, NO_POLICY),
        }
    };
    TierGate {
        tier: e.tier.clone(),
        metrics: vec![
            oks,
            temporal("tracking_error", "mocap_rl::metrics", |e| e.tracking_error),
            // `mocap-rl`'s evaluator fills this with `mocap_physics::metrics::foot_skate`; the
            // reference to the defining function is here so a reader can check that, and
            // `the_gates_foot_skate_is_the_physics_definition` asserts the two agree.
            temporal("foot_skate", "mocap_physics::metrics", |e| e.foot_skate),
        ],
    }
}

/// Assembles the gate from the measurements that exist.
///
/// Pure, as [`bench::Report::new`] is: the same evidence always gives the same gate, so the
/// decision can be tested without running anything.
pub fn assemble(
    tiers: &[TierEvidence],
    budget: Option<&Verdict>,
    baseline: Option<&Baseline>,
) -> LiveGate {
    let gates: Vec<TierGate> = tiers.iter().map(tier_gate).collect();
    let mut failures = vec![];
    let mut missing = vec![];
    if gates.is_empty() {
        missing.push(
            "no model tiers to compare: a Live student distilled from a Transfer teacher is \
             BURN-5 and VIS-7"
                .to_string(),
        );
    }
    for t in &gates {
        for m in &t.metrics {
            match (m.gap, baseline.and_then(|b| b.get(&t.tier, m.name))) {
                (Some(gap), Some(was)) if gap > was => failures.push(format!(
                    "{}: {} gap {gap:+.6} is wider than the baseline's {was:+.6}",
                    t.tier, m.name
                )),
                (Some(_), Some(_)) => {}
                (Some(_), None) => missing.push(format!(
                    "{}: {} has no recorded baseline gap to be compared against",
                    t.tier, m.name
                )),
                (None, _) => missing.push(format!(
                    "{}: {} not measured ({})",
                    t.tier,
                    m.name,
                    m.missing.unwrap_or("no reason recorded")
                )),
            }
        }
    }
    match budget {
        Some(v) => {
            failures.extend(v.over.iter().map(|o| format!("budget: {o}")));
            missing.extend(
                v.unmeasured
                    .iter()
                    .map(|u| format!("budget: {u} not measured")),
            );
        }
        None => missing.push("no budget benchmark was run".to_string()),
    }
    LiveGate {
        tiers: gates,
        budget: budget.cloned(),
        failures,
        missing,
    }
}

/// Runs the gate and prints it.
pub fn gate(opts: &GateOptions) -> Fallible<()> {
    let (report, gate) = run(opts)?;
    report.print();
    gate.print();
    Ok(())
}

/// The gate itself, separated from printing so a test can assert on its structure.
///
/// The budget half really runs: a Live session over the reference Take, measured by
/// [`crate::bench`], which is where the GPU figures become *not measured*. The metric half has
/// nothing to run — the tiers are the daemon's quality ladder, and no model of any tier exists
/// to compare against another — so each tier is reported with its three metrics absent and the
/// reason named.
pub fn run(opts: &GateOptions) -> Fallible<(bench::Report, LiveGate)> {
    // Live is always camera-paced whatever is asked for (`crate::bench`'s `paced`).
    let report = bench::run(&BenchOptions {
        take: opts.take.clone(),
        mode: Mode::Live,
        rate: opts.rate,
        realtime: false,
        warmup: opts.warmup,
    })?;
    let evidence: Vec<TierEvidence> = tiers()
        .into_iter()
        .map(|tier| TierEvidence {
            tier,
            ..TierEvidence::default()
        })
        .collect();
    // No baseline: nothing in this workspace records the gap a previous revision had.
    let gate = assemble(&evidence, report.verdict.as_ref(), None);
    Ok((report, gate))
}

/// The model tiers a session can be given, as the daemon's quality ladder declares them
/// ([`DaemonConfig::tiers`]). One, today: the CPU reference pipeline.
fn tiers() -> Vec<String> {
    DaemonConfig::new(Rig::canonical())
        .tiers
        .iter()
        .map(|t| t.name.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::Quat;
    use mocap_core::stream::{Frame, Subject};
    use mocap_io::take::{TakeHeader, TakeWriter};
    use mocap_physics::{Body, BodyState};
    use mocap_train::gap::PoseMetricSet;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-cli-gate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir.join(name)
    }

    fn write_take(path: &std::path::Path, frames: u64) {
        let rig = Rig::canonical();
        let mut w =
            TakeWriter::create(path, TakeHeader::new("gate", Mode::Transfer)).expect("create");
        for i in 0..frames {
            let mut p = mocap_rig::rest_pose(&rig);
            p.rotations[rig.idx("forearm_l")] =
                Quat::from_axis_angle([1.0, 0.0, 0.0], 0.01 * i as f32);
            let mut f = Frame::new("gate", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(s);
            w.push(f).expect("push");
        }
        w.finish().expect("finish");
    }

    /// A pose gap with the given OKS-AP on each side, the rest of the protocol unreported.
    fn pose_gap(teacher: f32, student: f32) -> LivePoseGap {
        let set = |v: f32| PoseMetricSet {
            oks_ap: Some(v),
            ..PoseMetricSet::default()
        };
        LivePoseGap {
            teacher: set(teacher),
            student: set(student),
            agreement: set(1.0),
            samples: 8,
            objects: 8,
            student_failures: 0,
        }
    }

    fn trajectory(tracking_error: f32, foot_skate: f32) -> Evaluation {
        Evaluation {
            tracking_error,
            foot_skate,
            ..Evaluation::default()
        }
    }

    /// Complete evidence for one tier: both trajectories and a pose gap.
    fn complete(tier: &str) -> TierEvidence {
        TierEvidence {
            tier: tier.into(),
            pose: Some(pose_gap(0.80, 0.78)),
            teacher: Some(trajectory(0.05, 0.001)),
            student: Some(trajectory(0.07, 0.002)),
        }
    }

    /// A baseline the complete evidence above sits inside.
    fn baseline(tier: &str) -> Baseline {
        let mut b = Baseline::default();
        for (metric, v) in [
            ("oks_ap", 0.05_f32),
            ("tracking_error", 0.05),
            ("foot_skate", 0.005),
        ] {
            b.gaps.insert(format!("{tier}/{metric}"), v);
        }
        b
    }

    /// A budget verdict with nothing over and nothing unmeasured.
    fn within_budget() -> Verdict {
        Verdict::default()
    }

    #[test]
    fn every_metric_docs_modes_names_is_assembled_from_the_crate_that_defines_it() {
        let g = assemble(
            &[complete("canonical")],
            Some(&within_budget()),
            Some(&baseline("canonical")),
        );
        let t = &g.tiers[0];
        let names: Vec<&str> = t.metrics.iter().map(|m| m.name).collect();
        assert_eq!(names, ["oks_ap", "tracking_error", "foot_skate"]);
        let sources: Vec<&str> = t.metrics.iter().map(|m| m.source).collect();
        assert_eq!(
            sources,
            [
                "mocap_train::gap",
                "mocap_rl::metrics",
                "mocap_physics::metrics"
            ],
            "each metric is read from the crate that defines it, never redefined here"
        );
        assert!(t.metrics.iter().all(Metric::is_measured));
    }

    /// The only way to a pass: every metric measured, every gap inside its baseline, every cap
    /// respected and every budget figure measured.
    #[test]
    fn complete_evidence_inside_its_baseline_passes() {
        let g = assemble(
            &[complete("canonical")],
            Some(&within_budget()),
            Some(&baseline("canonical")),
        );
        assert!(g.failures.is_empty(), "{:?}", g.failures);
        assert!(g.missing.is_empty(), "{:?}", g.missing);
        assert_eq!(g.outcome(), Outcome::Pass);
        assert!(g.passes());
        g.print();
    }

    /// Gaps are signed so that positive is Live being worse, whichever way the metric runs.
    #[test]
    fn a_gap_is_positive_when_the_live_side_is_worse() {
        let g = assemble(&[complete("canonical")], Some(&within_budget()), None);
        let by = |name: &str| {
            g.tiers[0]
                .metrics
                .iter()
                .find(|m| m.name == name)
                .and_then(|m| m.gap)
                .expect("measured")
        };
        // OKS-AP is a similarity: the student scores less, so the gap is positive.
        assert!((by("oks_ap") - 0.02).abs() < 1e-6, "{}", by("oks_ap"));
        // Tracking error and foot skate are errors: the student's is larger, so again positive.
        assert!((by("tracking_error") - 0.02).abs() < 1e-6);
        assert!((by("foot_skate") - 0.001).abs() < 1e-6);
    }

    #[test]
    fn a_gap_wider_than_the_baseline_fails() {
        let mut e = complete("canonical");
        e.student = Some(trajectory(0.4, 0.001));
        let g = assemble(&[e], Some(&within_budget()), Some(&baseline("canonical")));
        assert_eq!(g.outcome(), Outcome::Fail);
        assert!(!g.passes());
        assert!(
            g.failures.iter().any(|f| f.contains("tracking_error")),
            "{:?}",
            g.failures
        );
    }

    #[test]
    fn an_exceeded_cap_fails_the_gate_in_the_budgets_own_words() {
        let budget = Verdict {
            over: vec!["cpu 45.0% > 20% cap".into()],
            unmeasured: vec![],
        };
        let g = assemble(
            &[complete("canonical")],
            Some(&budget),
            Some(&baseline("canonical")),
        );
        assert_eq!(g.outcome(), Outcome::Fail);
        assert!(
            g.failures
                .contains(&"budget: cpu 45.0% > 20% cap".to_string()),
            "{:?}",
            g.failures
        );
    }

    /// The house rule, metric by metric: dropping any one input takes the gate from a pass to
    /// *undecided*, and never leaves it passing.
    #[test]
    fn dropping_any_single_input_makes_the_gate_undecided_rather_than_passing() {
        let pass = assemble(
            &[complete("canonical")],
            Some(&within_budget()),
            Some(&baseline("canonical")),
        );
        assert!(pass.passes(), "the baseline of this test is a pass");

        let no_pose = TierEvidence {
            pose: None,
            ..complete("canonical")
        };
        let no_student = TierEvidence {
            student: None,
            ..complete("canonical")
        };
        let no_teacher = TierEvidence {
            teacher: None,
            ..complete("canonical")
        };
        let cases: Vec<(&str, LiveGate)> = vec![
            (
                "no pose heads",
                assemble(
                    &[no_pose],
                    Some(&within_budget()),
                    Some(&baseline("canonical")),
                ),
            ),
            (
                "no policy",
                assemble(
                    &[no_student],
                    Some(&within_budget()),
                    Some(&baseline("canonical")),
                ),
            ),
            (
                "no teacher",
                assemble(
                    &[no_teacher],
                    Some(&within_budget()),
                    Some(&baseline("canonical")),
                ),
            ),
            (
                "no tiers",
                assemble(&[], Some(&within_budget()), Some(&baseline("canonical"))),
            ),
            (
                "no baseline",
                assemble(&[complete("canonical")], Some(&within_budget()), None),
            ),
            (
                "no budget benchmark",
                assemble(&[complete("canonical")], None, Some(&baseline("canonical"))),
            ),
            (
                "no gpu figure",
                assemble(
                    &[complete("canonical")],
                    Some(&Verdict {
                        over: vec![],
                        unmeasured: vec!["gpu", "vram"],
                    }),
                    Some(&baseline("canonical")),
                ),
            ),
        ];
        for (what, g) in cases {
            assert_eq!(g.outcome(), Outcome::Undecided, "{what}: {g:?}");
            assert!(!g.passes(), "{what} must not read as a pass");
            assert!(g.failures.is_empty(), "{what}: nothing failed: {g:?}");
            assert!(!g.missing.is_empty(), "{what}: {g:?}");
        }
    }

    /// A metric that is not measured is reported as not measured, with what is absent named.
    /// Never as a zero, which would read as "no gap at all".
    #[test]
    fn an_absent_metric_names_what_is_missing_instead_of_reporting_zero() {
        let g = assemble(
            &[TierEvidence {
                tier: "canonical".into(),
                ..TierEvidence::default()
            }],
            None,
            None,
        );
        for m in &g.tiers[0].metrics {
            assert_eq!(m.gap, None, "{}: a missing metric has no value", m.name);
            let why = m.missing.expect("a reason");
            assert!(!why.is_empty());
            assert!(m.line().starts_with("not measured"), "{}", m.line());
        }
        assert!(
            g.missing.iter().any(|m| m.contains("BURN-5")),
            "the pose heads are named: {:?}",
            g.missing
        );
        assert!(
            g.missing
                .iter()
                .any(|m| m.contains("policy") || m.contains("trajectory")),
            "{:?}",
            g.missing
        );
        assert_eq!(g.outcome(), Outcome::Undecided);
    }

    /// A breach outranks the missing inputs: it is a decision, and the missing ones are still
    /// reported next to it.
    #[test]
    fn a_breach_is_reported_as_a_failure_even_when_inputs_are_missing() {
        let g = assemble(
            &[complete("canonical")],
            Some(&Verdict {
                over: vec!["3 frame(s) dropped at the camera rate".into()],
                unmeasured: vec!["gpu"],
            }),
            Some(&baseline("canonical")),
        );
        assert_eq!(g.outcome(), Outcome::Fail);
        assert!(!g.missing.is_empty(), "the gpu figure is still missing");
        g.print();
    }

    /// The gate's foot skate is `mocap_physics::metrics::foot_skate` and not a second
    /// definition of it: `mocap-rl`'s evaluation, which the gate reads, reports what that
    /// function measures over the same two states.
    #[test]
    fn the_gates_foot_skate_is_the_physics_definition() {
        let body = Body::canonical();
        let clip = mocap_rl::clips::walk(&body, 2, 1.0);
        let evaluation = mocap_rl::metrics::replay(&body, &clip);
        // The same quantity, measured here by the defining function over the worst consecutive
        // pair of the same clip, with the contacts the same helper synthesises.
        let links = mocap_rl::obs::contact_links(&body);
        let mut worst = 0.0f32;
        for i in 1..clip.len() {
            let previous = BodyState::from_pose(&body, clip.pose(i - 1));
            let current = BodyState::from_pose(&body, clip.pose(i));
            let mut contacts = vec![];
            // `walk` states a contact set for every frame, which this unwrap asserts rather
            // than assumes: a clip that stated nothing would have its skate measured against
            // the floor instead (`RL-13`), and that is not the quantity being cross-checked
            // here.
            let (now, before) = (
                clip.contacts_at(i)
                    .stated()
                    .expect("`walk` states its contacts"),
                clip.contacts_at(i - 1)
                    .stated()
                    .expect("`walk` states its contacts"),
            );
            for (k, link) in links.iter().enumerate() {
                if let Some(l) = *link
                    && now[k]
                    && before[k]
                {
                    contacts.extend(mocap_physics::metrics::ground_contacts(
                        &body,
                        &current,
                        l,
                        body.total_mass * 9.81,
                    ));
                }
            }
            worst = worst.max(mocap_physics::metrics::foot_skate(
                &body, &previous, &current, &contacts,
            ));
        }
        assert_eq!(
            evaluation.foot_skate, worst,
            "one definition of foot skate, read twice"
        );
        // And it is a number the gate can carry: a trajectory on each side gives a gap.
        let e = TierEvidence {
            tier: "canonical".into(),
            pose: None,
            teacher: Some(evaluation),
            student: Some(evaluation),
        };
        let g = assemble(&[e], None, None);
        let skate = g.tiers[0]
            .metrics
            .iter()
            .find(|m| m.name == "foot_skate")
            .expect("foot skate");
        assert_eq!(skate.gap, Some(0.0), "the same trajectory on both sides");
        assert_eq!(skate.source, "mocap_physics::metrics");
    }

    /// Tracking error is `mocap-rl`'s, measured over a trajectory, and the gate reads it rather
    /// than deriving one.
    #[test]
    fn tracking_error_comes_from_an_rl_evaluation() {
        let body = Body::canonical();
        let clip = mocap_rl::clips::walk(&body, 1, 1.0);
        let teacher = mocap_rl::metrics::replay(&body, &clip);
        assert!(teacher.is_finite());
        let worse = Evaluation {
            tracking_error: teacher.tracking_error + 0.25,
            ..teacher
        };
        let g = assemble(
            &[TierEvidence {
                tier: "canonical".into(),
                pose: None,
                teacher: Some(teacher),
                student: Some(worse),
            }],
            None,
            None,
        );
        let m = g.tiers[0]
            .metrics
            .iter()
            .find(|m| m.name == "tracking_error")
            .expect("tracking error");
        assert_eq!(m.source, "mocap_rl::metrics");
        assert!((m.gap.expect("measured") - 0.25).abs() < 1e-6);
    }

    /// What the command actually produces on this workspace, end to end: the budget half really
    /// runs, the metric half has nothing to run, and the gate is undecided.
    #[test]
    fn the_gate_this_workspace_can_produce_is_undecided_and_not_a_pass() {
        let take = tmp("gate.take");
        write_take(&take, 30);
        let (report, g) = run(&GateOptions {
            take,
            rate: Some(30.0),
            warmup: 0,
        })
        .expect("gate");
        report.print();
        assert_eq!(
            g.tiers.len(),
            1,
            "the daemon's ladder declares one tier: {:?}",
            g.tiers
        );
        assert!(
            g.tiers[0].metrics.iter().all(|m| !m.is_measured()),
            "no model of any tier exists to compare: {:?}",
            g.tiers[0]
        );
        let budget = g.budget.as_ref().expect("a Live benchmark ran");
        assert!(
            budget.unmeasured.contains(&"gpu"),
            "the GPU figure needs a labelled runner: {budget:?}"
        );
        // Structure, not the machine: the three metrics and the GPU figure are missing whatever
        // the load, so this gate can never be a pass. Whether it reads *undecided* or *fail*
        // does depend on the load — a test machine running the rest of this suite can exceed
        // the 20 % CPU cap, which is a real breach of a real cap — so the assertion is that it
        // is not a pass and that the missing inputs are named, which is `CLI-6`'s claim.
        assert_ne!(
            g.outcome(),
            Outcome::Pass,
            "a gate with missing inputs is never a pass: {g:?}"
        );
        assert!(!g.passes());
        for expected in ["BURN-5", "trajectory", "budget: gpu not measured"] {
            assert!(
                g.missing.iter().any(|m| m.contains(expected)),
                "{expected} is not named: {:?}",
                g.missing
            );
        }
        g.print();
    }

    #[test]
    fn the_tiers_are_the_daemons_own_quality_ladder() {
        assert_eq!(tiers(), vec!["canonical".to_string()]);
    }
}
