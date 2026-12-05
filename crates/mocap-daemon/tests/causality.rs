//! The causality gate of docs/modes.md, applied to the stages a Live session really gets.
//!
//! `src/causality.rs` checks hand-built stages; this runs the same harness over
//! `pipeline::default_stages`, which is what `DaemonConfig::stages` defaults to, so the gate
//! follows the daemon's configuration rather than a copy of it. A new Live model is wired in by
//! pointing `stages` at its factory and adding it to `FACTORIES` below.

use mocap_core::mode::{LiveBudget, Mode};
use mocap_core::protocol::{SessionOptions, SourceSpec, Style};
use mocap_core::stream::{Frame, Subject};
use mocap_daemon::causality::{CausalityOptions, check, nudge_body};
use mocap_daemon::pipeline::{StageFactory, default_stages};
use mocap_rig::Rig;
use mocap_rig::testutil::{Lcg, random_pose};
use std::sync::Arc;

fn clip(rig: &Rig, n: u64) -> Vec<Frame> {
    let mut rng = Lcg(0xca05a1);
    (0..n)
        .map(|i| {
            let p = random_pose(rig, &mut rng, 0.6);
            let mut f = Frame::new("causality", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(rig, &p, true));
            f.subjects.push(s);
            f
        })
        .collect()
}

/// Every stage factory a Live session may be configured with. One entry today.
fn factories() -> Vec<(&'static str, Arc<StageFactory>)> {
    vec![(
        "default_stages",
        Arc::new(default_stages) as Arc<StageFactory>,
    )]
}

#[test]
fn every_live_stage_factory_respects_its_declared_lookahead() {
    let rig = Rig::canonical();
    let frames = clip(&rig, 30);
    let options = SessionOptions {
        mode: Mode::Live,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: Some(60.0),
    };
    // The lookahead the Live budget declares, and zero, which today's causal solver claims.
    let lookaheads = [0, LiveBudget::default().max_lookahead_frames];
    for (name, factory) in factories() {
        for style in [
            Style::default(),
            Style {
                s: 1.0,
                squash_stretch: true,
                ..Style::default()
            },
        ] {
            for lookahead in lookaheads {
                let report = check(
                    &|| factory(&options, &rig),
                    &frames,
                    &style,
                    &nudge_body(0.05),
                    &CausalityOptions {
                        // Spread over the clip: early, mid and late perturbations exercise
                        // different amounts of accumulated solver state.
                        perturb_at: vec![3, 11, 20, 29],
                        ..CausalityOptions::with_lookahead(lookahead)
                    },
                );
                assert!(
                    report.comparisons > 0,
                    "{name}: nothing was compared at lookahead {lookahead}"
                );
                // Any violation here is a model bug, not a tolerance to relax.
                report.assert_holds();
            }
        }
    }
}

/// A Take replayed into a Live session goes through the same stages, so the gate must also hold
/// for a clip with several tracks in one frame: per-track state must not couple them.
#[test]
fn causality_holds_with_several_tracks_in_one_frame() {
    let rig = Rig::canonical();
    let mut rng = Lcg(0x7acc);
    let frames: Vec<Frame> = (0..20)
        .map(|i| {
            let mut f = Frame::new("causality", i, i as f64 / 30.0);
            for track in 1..=3 {
                let p = random_pose(&rig, &mut rng, 0.6);
                let mut s = Subject::new(track);
                s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
                f.subjects.push(s);
            }
            f
        })
        .collect();
    let options = SessionOptions {
        mode: Mode::Live,
        tier: None,
        source: SourceSpec::Push,
        engine_rate_hz: None,
    };
    let report = check(
        &|| default_stages(&options, &rig),
        &frames,
        &Style {
            s: 0.5,
            squash_stretch: true,
            ..Style::default()
        },
        &nudge_body(0.05),
        &CausalityOptions {
            perturb_at: vec![5, 13, 19],
            ..CausalityOptions::default()
        },
    );
    assert!(report.outputs >= 3 * 20 - 3, "{} outputs", report.outputs);
    report.assert_holds();
}
