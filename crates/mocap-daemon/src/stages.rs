//! Optional pipeline stages that plug the mapper-side crates into a session.
//!
//! These are injected through [`crate::server::DaemonConfig::stages`], so adding them needs no
//! change to [`crate::pipeline`]'s traits. Each is a thin adaptor: the algorithms live in
//! `mocap-style` and `mocap-retarget`, and nothing here reimplements them.
//!
//! All three stages are **causal**, which the harness in [`crate::causality`] checks rather than
//! assumes. That costs the style stage something real, and the cost is stated where it applies:
//! see [`StyledMapper`]. [`PostMapper`] is the most temporal of them — smoothing, a slew-rate
//! limit and the overlap spring-dampers all carry state — and the gate is where that claim is
//! settled, including over a clip that plants contacts so the locks are not inert.

/// Past frames the operators may look back over by default: enough for a trailing mean
/// and a velocity estimate without holding a long tail of state per track.
pub const DEFAULT_HISTORY: usize = 8;

/// Frame interval the operators fall back to, as a rate: the 60 Hz simulation tick of
/// docs/modes.md.
///
/// A *fallback* rather than the frame rate. The operators that read a velocity measure it from
/// the two frames' own timestamps and consult `OperatorContext::dt` only when that interval is
/// not positive, which is the right way round: a session's camera rate is not known when its
/// stages are built, and the engine rate is the output grid rather than the input.
pub const DEFAULT_STYLE_RATE_HZ: f32 = 60.0;

use crate::camera::{CameraTable, stage_view};
use crate::pipeline::{CanonicalMapper, Mapper, Retargeter, StageFactory, Stages, default_stages};
use mocap_core::calibration::Calibration;
use mocap_core::mode::Mode;
use mocap_core::pose::PoseFrame;
use mocap_core::protocol::{ARMATURE_SCHEMA, SessionOptions, Style, TargetArmature, TargetSpec};
use mocap_core::stream::Frame;
use mocap_retarget::post::{self, Post, PostOptions};
use mocap_retarget::{IkRetarget, RetargetOut, TargetRig};
use mocap_rig::Rig;
use mocap_style::params::{OperatorContext, StyleParams, Window};
use mocap_style::stack::Stack;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// Applies the procedural style operators to an inner mapper's poses.
///
/// # Causal, which means history rather than lookahead
///
/// The operators are **window-relative**: exaggeration measures a pose's deviation from the
/// window's mean, and the deformation channels are driven by velocity between frames. A
/// one-frame window therefore makes the whole stack a no-op — the mean of one pose is that pose,
/// and a single frame has no velocity. (Measured, not assumed: a one-frame version of this stage
/// produced output bit-identical to the unstyled mapper even at `s = 1`.)
///
/// So this stage keeps a **trailing** window of recent frames per track and appends the current
/// frame as its last element. The operators see real history and no future, which is what makes
/// the stage Live-legal with a declared lookahead of zero — checked by [`crate::causality`]
/// rather than asserted.
///
/// What stays degenerate is the subset that genuinely needs the future: the timing warps
/// (`Anticipation`, `FollowThrough` and the retimers) can only overshoot an end they cannot see.
/// Those belong to Transfer, over a whole clip — and a Transfer path is a *job* over a complete
/// Take rather than a streaming stage, so it is not expressible through [`Mapper`] at all. It
/// belongs with the non-causal clip solve in [`crate::jobs`]; see this crate's SPEC.
///
/// # The camera
///
/// `mocap-style`'s `stage` operator is camera-referenced, and the protocol's [`Style`] carries a
/// camera two ways: a **name**, resolved through a [`CameraTable`] built from the session's
/// calibration (see [`crate::camera`]), and the **geometry** itself in `Style::view` (`CORE-6`).
/// This stage is the converting caller — `STY-6` established that the operators read
/// `OperatorContext::camera` and nothing else — and it prefers the geometry: it is the more
/// specific answer, and it is the only one a client's own scene camera has, since no capture
/// calibration holds one (`DMN-6`, `DMN-14`). The name then remains the name to show a user.
///
/// Neither present, a name that does not resolve, or geometry that is not a view, all leave
/// `camera: None` and the operator abstains; nothing substitutes a default view.
///
/// `s = 0` is exactly the inner mapper's output, bitwise. That rests on every operator being
/// individually identity at `s = 0` — `mocap-style` asserts this per operator and over every
/// subset of its stack, deliberately without an `if s == 0 { return }` bypass — and this stage
/// adds no bypass of its own, so the guarantee is tested rather than arranged.
pub struct StyledMapper<M: Mapper = CanonicalMapper> {
    inner: M,
    stack: Stack,
    rig: Rig,
    /// Frame interval handed to the operators, in seconds.
    dt: f32,
    /// Trailing unstyled frames per track, oldest first, at most `history` of them. Unstyled so
    /// that styling one frame does not compound into the next.
    past: BTreeMap<u64, VecDeque<PoseFrame>>,
    history: usize,
    /// The session's named cameras, as the staging operator needs them. Empty until a
    /// calibration arrives, and an empty table resolves nothing.
    cameras: CameraTable,
}

impl<M: Mapper> StyledMapper<M> {
    /// `rate_hz` only sets the `dt` the operators see; `history` is how many past frames they
    /// may look back over (clamped to at least 1).
    pub fn new(inner: M, rig: Rig, rate_hz: f32) -> StyledMapper<M> {
        StyledMapper::with_history(inner, rig, rate_hz, DEFAULT_HISTORY)
    }

    pub fn with_history(inner: M, rig: Rig, rate_hz: f32, history: usize) -> StyledMapper<M> {
        StyledMapper {
            inner,
            stack: Stack::procedural(),
            rig,
            dt: if rate_hz > 0.0 {
                1.0 / rate_hz
            } else {
                1.0 / 30.0
            },
            past: BTreeMap::new(),
            history: history.max(1),
            cameras: CameraTable::default(),
        }
    }

    /// Replaces the cameras the staging operator may be pointed at. The shipped path reaches
    /// this through [`Mapper::set_calibration`]; tests use it directly.
    pub fn set_cameras(&mut self, cameras: CameraTable) {
        self.cameras = cameras;
    }

    /// Frames of lookahead this stage uses. Zero: it only ever looks back.
    pub fn lookahead(&self) -> usize {
        0
    }

    /// Forgets a track's history, for when a track ends or a session restarts.
    pub fn reset(&mut self, track_id: u64) {
        self.past.remove(&track_id);
    }
}

impl<M: Mapper> Mapper for StyledMapper<M> {
    fn set_calibration(&mut self, calibration: &Calibration) {
        self.cameras = CameraTable::from_calibration(calibration);
    }

    fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame> {
        let poses = self.inner.map(frame, style);
        let params = StyleParams::from_protocol(style);
        // The message's own geometry, when it carries any that is a view at all. Held in a local
        // because the context borrows it, and `Style` is not ours to keep.
        let described = style.view.as_ref().and_then(stage_view);
        let ctx = OperatorContext {
            rig: &self.rig,
            dt: self.dt,
            // Geometry first, then the name against the session's calibration (`DMN-14`), and
            // abstention rather than a default: an unknown camera means no view, not a guessed
            // one. `crate::camera` has the rule.
            camera: described
                .as_ref()
                .or_else(|| self.cameras.resolve(style.camera.as_deref())),
        };
        let mut out = Vec::with_capacity(poses.len());
        for pose in poses {
            let past = self.past.entry(pose.track_id).or_default();
            let mut frames: Vec<PoseFrame> = past.iter().cloned().collect();
            frames.push(pose.clone());
            let centre = frames.len() - 1;
            let mut window = Window { frames, centre };
            self.stack.apply(&ctx, &mut window, &params);

            // History holds the *unstyled* frame, so styling never compounds.
            past.push_back(pose);
            while past.len() > self.history {
                past.pop_front();
            }
            out.push(window.frames.swap_remove(centre));
        }
        out
    }
}

/// Runs the animation post-processing pass over an inner mapper's canonical poses (`DMN-11`).
///
/// `mocap_retarget::post` is a **Canonical-Rig** pass — it belongs after the style stack and
/// before retarget-out, which is why it is a mapper here rather than part of
/// [`RetargetStage`] (see that type and this crate's SPEC). It carries what the Live path had
/// nothing of at all: the temporal cleanup (jitter smoothing, the pop slew-rate limit, the
/// limit clamp) and the style-dependent deformation channels. `post`'s step 1 — the IK
/// re-application with contact locks — is **off by default and available per session**
/// ([`session_post_options_with`], `DMN-15`), which is argued and measured below.
///
/// # The style is per frame
///
/// `Post::process` takes `s` per call, and this stage passes `Style::s` straight through, so a
/// client that moves `s` over the protocol moves this pass with it. That is the API change
/// `DMN-11` needed: the temperature used to be fixed when the pass was constructed, so wiring
/// it in would have written deformation channels at `s = 1` under a client asking for `s = 0`.
///
/// **`s = 0` is still the unstyled path, bitwise** — but the unstyled path is now the
/// *post-processed* one: step 3 is exactly off at `s = 0` (`mocap-retarget` asserts the
/// channels are exactly zero and the rotations bitwise untouched there) while step 2
/// runs at every temperature, because de-jittering is realism rather than style.
/// `crate::stages`' tests assert that against a plain [`CanonicalMapper`] carrying this same
/// pass at `s = 0`, never against a styled mapper, so neither side is the other.
///
/// # Causal, which the gate checks rather than assumes
///
/// Every step reads this frame and the state the pass carried out of its own *previous*
/// output — previous pose, previous root velocity, overlap springs — and nothing reads ahead,
/// so the declared lookahead is zero. [`crate::causality`] checks it at
/// tolerance zero over the whole factory matrix. Nothing in the pass is excluded on causality
/// grounds; what *is* left out is named below.
///
/// # What is left out, and why
///
/// Nothing is left out for causality — including the IK re-apply, which is causal with zero
/// lookahead whether it is on or off, and gated at tolerance zero both ways. One step is left
/// out for **cost**, and one is **off by default**:
///
/// 1. **The IK re-apply (step 1), with its contact locks** — off by default, available per
///    session for a source at or below [`MAX_REAPPLY_IK_SOURCE_HZ`]. It is one
///    `mocap_rig::solver::WholeBody` solve per frame on every frame that carries a contact.
///    `DMN-11` excluded it on two figures — **415 ms per frame** and an engine feed that came
///    back with **zero** samples — and `DMN-15` re-measured both in **release** and found both
///    to be debug artefacts: **4.52 ms p50** (about 90× less, `post_cost_of_the_ik_re_apply`)
///    and back-pressure *unchanged* at the source's own rate — 30 frames in, 30 out, 0 dropped,
///    the same 59 engine samples (`post_back_pressure_with_the_ik_re_apply` in
///    `tests/protocol.rs`). Nor does it buy almost nothing: the ~1e-5 m residual was a static
///    fixture, and on a subject whose root moves the step takes **35.7 mm of skate to 4.0 mm**.
///    What is left is a **rate** — 4.52 ms of a 33.333 ms budget at 30 Hz against an
///    [18.0 ms p95](REAPPLY_IK_P95_MS) that does not fit 60 Hz's 16.667 ms — and a **machine**,
///    which is `DEC-11`'s open question and not this crate's to answer. So the default is off
///    *pending `DEC-11`*, the skate is still *reported* where the step is off — honest about
///    what is not being corrected — and a bake keeps the step, since
///    [`PostOptions::reapply_ik`] defaults to on. Measured and asserted:
///    `the_live_profile_leaves_the_ik_re_apply_out`,
///    `the_ik_re_apply_does_remove_the_residual_when_it_is_switched_on`,
///    `the_ik_re_apply_is_off_by_default_and_available_at_thirty_hertz` and
///    `a_source_faster_than_the_rate_bound_is_refused_by_name`.
/// 2. **The two penetration checks**, which are measurement and not correction: `Post` records
///    ground and self-penetration in its report and changes nothing, and the self-penetration
///    measure walks every collidable sphere pair of the body on every frame (`PHY-1`'s 1263
///    pairs for the canonical rig) for a number no session reads. Switching them off cannot
///    change an output, which is asserted here and in `mocap-retarget`.
///
/// So a session runs, by default, the temporal cleanup and the deformation channels, with the
/// contacts passed through as the canonical solver produced them.
///
/// # What is missing underneath
///
/// By default the pass runs on the **canonical solve's output, not on a physically aligned
/// pose**. `post` is specified to follow physics alignment
/// ([mocap-retarget](../../mocap-retarget/SPEC.md), *Animation post-processing*; docs/modes.md
/// puts post-processing between alignment and export in both modes). The alignment stage exists
/// ([`crate::align::AlignedMapper`], `DMN-20`) but is opt-in per daemon, so only a daemon
/// configured with [`crate::align::stages_aligning`] puts this pass after it.
pub struct PostMapper<M: Mapper = StyledMapper> {
    inner: M,
    rig: Rig,
    opts: PostOptions,
    /// One pass per track: the previous frame, the previous velocity and the overlap springs
    /// are per performer, so two tracks in one frame must not share them.
    tracks: BTreeMap<u64, Post>,
}

impl<M: Mapper> PostMapper<M> {
    /// The profile comes from the session's `mode`, the same way [`RetargetStage`] takes its
    /// solve and cleanup profiles: Live is causal at the smaller iteration budget.
    pub fn new(inner: M, rig: Rig, mode: Mode) -> PostMapper<M> {
        PostMapper::with_options(inner, rig, session_post_options(mode))
    }

    pub fn with_options(inner: M, rig: Rig, opts: PostOptions) -> PostMapper<M> {
        PostMapper {
            inner,
            rig,
            opts,
            tracks: BTreeMap::new(),
        }
    }

    pub fn options(&self) -> &PostOptions {
        &self.opts
    }

    /// What the pass measured on the last frame of `track_id`, or `None` if it has seen none.
    ///
    /// The skate figures and the jitter, pop and limit counts a session's post-processing
    /// actually produced, which is how its tests measure the residual it removes rather than
    /// assuming one.
    pub fn report(&self, track_id: u64) -> Option<&post::PostReport> {
        self.tracks.get(&track_id).map(|p| p.report())
    }

    /// Frames of lookahead this stage uses. Zero: every step reads its own past.
    pub fn lookahead(&self) -> usize {
        0
    }

    /// Forgets a track's take: no previous frame, no locks, no overlap momentum.
    pub fn reset(&mut self, track_id: u64) {
        self.tracks.remove(&track_id);
    }
}

/// The post-processing profile a session in `mode` runs **by default**: `mocap-retarget`'s own
/// profile for the mode, with the IK re-apply and the two report-only penetration checks
/// switched off.
///
/// The checks are off for a cost that cannot change an output, which is argued in [`PostMapper`]
/// and asserted bitwise in both crates. The IK re-apply is off **pending `DEC-11`**, not because
/// the step is bad: `DMN-15` re-measured both figures the `DMN-11` exclusion rested on and both
/// were debug artefacts (4.52 ms/frame p50 in release, not 415 ms; 35.7 mm → 4.0 mm of foot
/// skate on a moving subject, not ~1e-5 m; 30 frames in, 30 out, 0 dropped at the source's own
/// rate, not zero engine samples), and `DMN-17` landed the divergence guard that was the
/// remaining objection. What is left is a per-frame budget on a *machine*, and the machine those
/// figures were taken on is this development box — `DEC-11` is the open question that names the
/// reference machine a Live verdict is owed. So the step is **available** rather than default:
/// [`session_post_options_with`] carries it for a source at or below
/// [`MAX_REAPPLY_IK_SOURCE_HZ`].
pub fn session_post_options(mode: Mode) -> PostOptions {
    // `Off` is refused on no rate, so this cannot fail; the default profile stays infallible so
    // that every existing caller keeps its signature and the default keeps being the default.
    session_post_options_with(mode, ReapplyIk::Off).expect("ReapplyIk::Off is never refused")
}

/// The highest source rate at which a session may run `post`'s step 1, the IK re-apply:
/// **30 Hz**.
///
/// **30 Hz is the rate the step was measured at, which is a different claim from the rate the
/// arithmetic allows**, and the bound is deliberately the former.
///
/// `DMN-15`'s release figures for the step, on the hopping fixture — the one that is a cost case
/// rather than a divergence case — are **4.52 ms p50** and
/// **[18.0 ms p95](REAPPLY_IK_P95_MS)** per frame. Against the per-frame budget that is 4.52 of
/// 33.333 ms at 30 Hz, and 18.0 against **16.667 ms** at 60 Hz: the step fits a 30 Hz budget at
/// p95 with 15 ms to spare and fits 60 Hz at p50 only. The p95 frames are the ones where a
/// contact re-plants after a hop and the solve is not already at its answer, so they are the
/// frames a moving subject produces, not a tail of noise.
///
/// Divide that p95 into a budget and you get 55.6 Hz, and **the bound is not there**, for two
/// reasons. The 18.0 ms is one percentile of one fixture on one machine, so a bound sitting
/// exactly on it would have no margin at all and would move with the machine — which is
/// `DEC-11`'s question, not an arithmetic one. And 30 Hz is the only rate at which the step has
/// been run end to end: `post_back_pressure_with_the_ik_re_apply` measured a source at its own
/// 30 Hz with 30 frames in, 30 out, 0 dropped and the same 59 engine samples as without it. No
/// session has ever been run at 45 Hz with this step on, so a bound above 30 Hz would be
/// extrapolation presented as a limit. 30 Hz is also what capture delivers and what every
/// fixture in this crate is timestamped at.
pub const MAX_REAPPLY_IK_SOURCE_HZ: f32 = 30.0;

/// The IK re-apply's measured p95 cost per frame, **18.0 ms**: the figure the 60 Hz limit is
/// stated from (it does not fit 16.667 ms) and the figure a refusal quotes.
///
/// `DMN-15`, `post_cost_of_the_ik_re_apply` in **release** on the hopping fixture, measured on
/// this development box. It is a constant here so that the bound and the refusal cannot quote
/// two different numbers, not because 18.0 ms is a property of the step on every machine —
/// `DEC-11` is the open question that names the machine this would have to be re-measured on.
pub const REAPPLY_IK_P95_MS: f32 = 18.0;

/// Whether a session runs `post`'s **step 1**, the IK re-apply with its contact locks.
///
/// Default [`Off`](ReapplyIk::Off), which is what [`session_post_options`] gives every session
/// today and why nothing shipped moves. [`On`](ReapplyIk::On) carries the source rate, because
/// whether the step fits is a question about a rate and nothing in the session's options answers
/// it: [`SourceSpec`](mocap_core::protocol::SourceSpec) carries no rate at all, and
/// `SessionOptions::engine_rate_hz` is the *output* grid
/// ([`crate::pipeline::EngineResampler`]), not the rate frames arrive at, so it cannot stand in.
/// Whoever builds the stages knows the capture rate and states it, which is `CLI-10`'s rule —
/// the figure that cannot be derived is named by the caller rather than invented.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ReapplyIk {
    /// Off: the shipped default, pending `DEC-11`. The skate is still *reported* and not
    /// corrected, which is what `DMN-11` chose over dropping it quietly.
    #[default]
    Off,
    /// On, for a source delivering `source_rate_hz` frames a second. Refused above
    /// [`MAX_REAPPLY_IK_SOURCE_HZ`].
    On { source_rate_hz: f32 },
}

/// A source too fast for the IK re-apply: [`ReapplyIk::On`] above [`MAX_REAPPLY_IK_SOURCE_HZ`],
/// refused **by name** rather than honoured or dropped.
///
/// # Why refuse, and what was rejected
///
/// Three answers were available for a 60 Hz source that asks for the step, and two of them are
/// failure modes this workspace has already named:
///
/// - **Honour it silently** ships the overrun. The step's p95 is [`REAPPLY_IK_P95_MS`] against
///   a 16.667 ms budget at 60 Hz, and in Live a frame that misses its budget is not a slower
///   frame, it is a dropped one — the queue's policy is drop oldest. A note in a report does not
///   give the frames back. Between the bound and 55.6 Hz it would instead ship an
///   extrapolation: the arithmetic allows those rates and no measurement covers them, which is
///   the kind of figure `DMN-15` exists to have stopped believing.
/// - **Drop the step silently** is `CLI-10`'s failure mode exactly: an option that reads as
///   applied and is not. `CLI-10` refuses importer options by name where they cannot apply, in
///   both directions, rather than ignoring them.
/// - **Refuse by name** is `CLI-8`'s rule for the bound that would otherwise be *clamped*: a
///   value that would still produce output, all of it legal, but not the output the flag asked
///   for and nothing on the way saying so. A 60 Hz Live session carrying an 18.0 ms p95 step is
///   that case — it would still stream, every pose would be legal, and it would not be the
///   60 Hz feed that was asked for.
///
/// `CLI-8`'s other half is what keeps this from being the wrong rule: a bound that is only
/// **recorded** gets reported instead, and that is the 60 Hz p95 itself when the step is *not*
/// asked for — this crate's SPEC states it as the limit, which is the report.
///
/// The refusal is reversible and the measurement is the only thing holding it: raise
/// [`MAX_REAPPLY_IK_SOURCE_HZ`] when `DEC-11` has a reference machine whose p95 fits. Shipping
/// the overrun is the direction that cannot be taken back by a measurement.
///
/// A rate that is not a positive, finite number of Hz is refused the same way, which is
/// `CLI-10`'s rule for a `--target-leaf-length` that is not a positive, finite multiple: it is
/// not a rate at or below the bound, it is not a rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceTooFastForReapplyIk {
    /// The rate the caller stated.
    pub source_rate_hz: f32,
    /// [`MAX_REAPPLY_IK_SOURCE_HZ`], so a reader of the error does not have to look it up.
    pub max_source_rate_hz: f32,
    /// [`REAPPLY_IK_P95_MS`]: what the step costs at p95.
    pub step_p95_ms: f32,
    /// The per-frame budget at `source_rate_hz`, milliseconds — `None` when the stated rate is
    /// not a positive, finite number and so bounds nothing.
    pub frame_budget_ms: Option<f32>,
}

impl std::fmt::Display for SourceTooFastForReapplyIk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the IK re-apply (post step 1) is refused for a {} Hz source: \
             MAX_REAPPLY_IK_SOURCE_HZ is {} Hz",
            self.source_rate_hz, self.max_source_rate_hz
        )?;
        match self.frame_budget_ms {
            // The overrun the SPEC states as the limit: 60 Hz and above.
            Some(budget) if self.step_p95_ms > budget => write!(
                f,
                ", and the step's measured {:.1} ms p95 does not fit the {:.3} ms per-frame \
                 budget at that rate (DMN-15, release)",
                self.step_p95_ms, budget
            ),
            // Between the bound and 55.6 Hz the arithmetic would allow it and no measurement
            // does, which the refusal says rather than implying an overrun it cannot show.
            Some(budget) => write!(
                f,
                "; the step's {:.1} ms p95 would fit this rate's {:.3} ms budget arithmetically, \
                 but it has only been measured end to end at the bound (DMN-15; DEC-11 names \
                 the machine a higher bound would have to be measured on)",
                self.step_p95_ms, budget
            ),
            None => write!(f, ", and that is not a positive, finite rate"),
        }
    }
}

impl std::error::Error for SourceTooFastForReapplyIk {}

/// The post-processing profile for a session in `mode` that asks for `reapply_ik`.
///
/// [`ReapplyIk::Off`] is [`session_post_options`] and never fails. [`ReapplyIk::On`] is honoured
/// for a source at or below [`MAX_REAPPLY_IK_SOURCE_HZ`] and refused above it
/// ([`SourceTooFastForReapplyIk`] has the argument for refusing rather than reporting).
///
/// The step comes on **with its contact locks**, because that is the step: `post`'s step 1 is the
/// IK re-apply *with* `lock_contacts`, it is what every figure in this crate's SPEC was measured
/// with, and `DMN-15` measured the unlocked column as identical on all three fixtures — so
/// splitting them here would offer a knob no measurement distinguishes. The two penetration
/// checks stay off: they are measurement, not correction, and no session reads the number.
pub fn session_post_options_with(
    mode: Mode,
    reapply_ik: ReapplyIk,
) -> Result<PostOptions, SourceTooFastForReapplyIk> {
    let base = match mode {
        Mode::Live => post::live_options(),
        Mode::Transfer => post::transfer_options(),
    };
    let step = match reapply_ik {
        ReapplyIk::Off => false,
        ReapplyIk::On { source_rate_hz } => {
            let positive = source_rate_hz > 0.0 && source_rate_hz.is_finite();
            if !positive || source_rate_hz > MAX_REAPPLY_IK_SOURCE_HZ {
                return Err(SourceTooFastForReapplyIk {
                    source_rate_hz,
                    max_source_rate_hz: MAX_REAPPLY_IK_SOURCE_HZ,
                    step_p95_ms: REAPPLY_IK_P95_MS,
                    frame_budget_ms: positive.then(|| 1000.0 / source_rate_hz),
                });
            }
            true
        }
    };
    Ok(PostOptions {
        reapply_ik: step,
        lock_contacts: step,
        checks: false,
        ..base
    })
}

/// [`default_stages`] with `post`'s step 1 switched on for a source delivering at
/// `source_rate_hz` (`DMN-15`).
///
/// Refused here, once, rather than per session: a daemon configured for a source faster than
/// [`MAX_REAPPLY_IK_SOURCE_HZ`] fails to be configured instead of failing a session at a time.
/// Everything else is [`crate::pipeline::stages_with_post_options`], so this factory is
/// `default_stages` with one step added and nothing else — asserted bitwise, not by inspection.
///
/// The mode comes from the session's own options, like [`stages_retargeting_onto`]'s: a Transfer
/// session on a step-on daemon gets Transfer's profile with the step, and the rate bound applies
/// to it too, because `stages_with_post_options` is a Live-shaped per-frame path either way.
///
/// **This is as per-session as the step gets today.** A client cannot ask for it over the
/// socket: that needs a field on `SessionOptions`, which lives in `mocap-core` and is a protocol
/// and capability question this item does not own. What a stage factory *can* do is decide per
/// session — it is handed the session's own [`SessionOptions`] — so an embedder that knows which
/// of its sources run at 30 Hz can call [`session_post_options_with`] per session directly.
pub fn stages_reapplying_ik(
    source_rate_hz: f32,
) -> Result<Arc<StageFactory>, SourceTooFastForReapplyIk> {
    let on = ReapplyIk::On { source_rate_hz };
    let live = session_post_options_with(Mode::Live, on)?;
    let transfer = session_post_options_with(Mode::Transfer, on)?;
    Ok(Arc::new(move |opts, rig| {
        let post = match opts.mode {
            Mode::Live => live.clone(),
            Mode::Transfer => transfer.clone(),
        };
        crate::pipeline::stages_with_post_options(opts, rig, post)
    }))
}

impl<M: Mapper> Mapper for PostMapper<M> {
    fn set_calibration(&mut self, calibration: &Calibration) {
        self.inner.set_calibration(calibration);
    }

    fn aligns(&self) -> Option<mocap_core::protocol::AlignSimulator> {
        self.inner.aligns()
    }

    fn drain_assists(&mut self, out: &mut Vec<mocap_core::protocol::TrackAssist>) {
        self.inner.drain_assists(out);
    }

    fn capture_bodies(&mut self, on: bool) {
        self.inner.capture_bodies(on);
    }

    fn drain_bodies(&mut self, out: &mut Vec<mocap_core::protocol::TrackBody>) {
        self.inner.drain_bodies(out);
    }

    fn map(&mut self, frame: &Frame, style: &Style) -> Vec<PoseFrame> {
        let poses = self.inner.map(frame, style);
        let (rig, opts, tracks) = (&self.rig, &self.opts, &mut self.tracks);
        let mut out = Vec::with_capacity(poses.len());
        for pose in poses {
            let post = tracks
                .entry(pose.track_id)
                .or_insert_with(|| Post::new(rig.clone(), opts.clone()));
            // The session's own `s`, per frame, which is what `DMN-11` was waiting for.
            out.push(post.process(&pose, style.s));
        }
        out
    }
}

/// Retargets canonical poses onto an output character with the deterministic IK path.
///
/// Pointwise per frame, so causal by construction. The learned residual sits behind
/// `mocap_retarget::Residual` and is not wired here.
pub struct RetargetStage {
    inner: IkRetarget,
}

impl RetargetStage {
    /// Builds the stage for `target`, taking the solve and cleanup profiles from `mode`.
    pub fn new(canonical: Rig, target: TargetRig, mode: Mode) -> RetargetStage {
        let (solve, cleanup) = match mode {
            Mode::Live => (
                mocap_retarget::effectors::live_options(),
                mocap_retarget::cleanup::live_options(),
            ),
            Mode::Transfer => (
                mocap_retarget::effectors::transfer_options(),
                mocap_retarget::cleanup::transfer_options(),
            ),
        };
        RetargetStage {
            inner: IkRetarget::new(canonical, target, solve, cleanup),
        }
    }

    /// The identity character: the Canonical Rig retargeted onto itself.
    ///
    /// Useful as a wiring check rather than in production — for an equal-proportion target the
    /// retarget is a no-op, which is exactly what `mocap-retarget`'s identity test asserts.
    pub fn canonical(mode: Mode) -> Result<RetargetStage, mocap_retarget::RetargetError> {
        let rig = Rig::canonical();
        let target = TargetRig::automapped(&rig, Rig::canonical())?;
        Ok(RetargetStage::new(rig, target, mode))
    }
}

impl Retargeter for RetargetStage {
    fn retarget(&mut self, pose: PoseFrame) -> PoseFrame {
        self.inner.retarget(&pose)
    }
}

/// The stages of a session that drives an **output character**: `default_stages` with
/// [`RetargetStage`] where the identity retarget was (`DMN-8`).
///
/// # The daemon's character, and the session's
///
/// docs/modes.md asks both modes to go through the same retargeting engine, with Live on
/// precomputed mapping and causal analytic IK — which is exactly [`RetargetStage`] at
/// [`Mode::Live`]. This is the **daemon-wide** character: `DaemonConfig::retarget_onto` installs
/// it and every session that names none of its own drives it. A session that names its own
/// (`SessionOptions::target`, `CORE-10`) goes through [`stages_for`], which builds this factory
/// for that character instead — so the seam is the same one either way and the only difference
/// is where the character came from.
///
/// The mode comes from the session's own options, so a Transfer session created on a
/// target-configured daemon gets the converging profile and a Live one the causal profile.
pub fn stages_retargeting_onto(target: TargetRig) -> Arc<StageFactory> {
    Arc::new(move |opts, rig| {
        let mut stages = default_stages(opts, rig);
        stages.retarget = Box::new(RetargetStage::new(rig.clone(), target.clone(), opts.mode));
        stages
    })
}

/// The character a `SessionOptions::target` names, whichever of its two forms it arrived in
/// (`CORE-13`).
///
/// A described character goes to [`mocap_retarget::target::build`] as it always did; an inline
/// armature goes through [`armature_target`] below. Both come back as a [`TargetRig`], and the
/// refusal is the same refusal — an imported armature gets no easier a ride than a description.
pub fn target_rig(spec: &TargetSpec) -> Result<TargetRig, mocap_retarget::RetargetError> {
    match spec {
        TargetSpec::Character(desc) => mocap_retarget::target::build(desc),
        TargetSpec::Armature(a) => armature_target(a),
    }
}

/// The character an inline [`TargetArmature`] is (`CORE-13`): **this crate's join**, because
/// `mocap-core` names no workspace crate and so cannot name a `Rig`.
///
/// That is the same split `CORE-8` made for `JointGroup` and `CORE-12` for `RestBone`, and here
/// it is the only work there is: `mocap-core` declares the armature's shape, `mocap-rig` owns
/// [`Rig::from_armature`] (`IO-6`), and the two are joined field for field. Nothing is derived
/// on the way through — the protocol type carries the head, the frame and the length precisely
/// so that this function does not have to guess a roll — and nothing is judged here either: the
/// structural refusals are `from_armature`'s (an empty armature, a second root, a bone before
/// its parent, two bones with one name, a non-finite frame, a bone with no length, a `like`
/// naming a bone the Canonical Rig does not have) and the verdict on whether the character can
/// be *driven* is the conformance report's, through [`TargetRig::automapped`].
///
/// The schema is checked first and refused whole, the way `mocap_retarget::target::build`
/// refuses a description's: an armature this build does not read is not half-imported.
///
/// **It takes the same route `mocap bake --target` takes.** The CLI parses a `.bvh` into
/// `mocap_io::bvh::armature`, then `Rig::from_armature`, then `TargetRig::automapped`; this
/// starts one step later, from an armature that arrived on the wire instead of off a disk the
/// daemon may not share. Everything after the parse is the same code, which is why a character
/// that bakes also streams.
pub fn armature_target(a: &TargetArmature) -> Result<TargetRig, mocap_retarget::RetargetError> {
    if a.schema != ARMATURE_SCHEMA {
        return Err(mocap_retarget::RetargetError::Invalid(format!(
            "armature schema {} is not supported (this build reads {ARMATURE_SCHEMA})",
            a.schema
        )));
    }
    let imported = mocap_rig::rig::Armature {
        name: a.name.clone(),
        source: a.source.clone(),
        bones: a
            .bones
            .iter()
            .map(|b| mocap_rig::rig::ArmatureBone {
                name: b.name.clone(),
                parent: b.parent,
                rest_head: b.rest_head,
                rest_rotation: b.rest_rotation,
                length: b.length,
                like: b.like.clone(),
            })
            .collect(),
    };
    let rig = Rig::from_armature(&imported)
        .map_err(|e| mocap_retarget::RetargetError::Invalid(e.to_string()))?;
    TargetRig::automapped(&Rig::canonical(), rig)
}

/// The stages a session gets, resolving the character it drives (`DMN-12`).
///
/// Three sources, in order, and the order is the point:
///
/// 1. **The session's own** `SessionOptions::target` (`CORE-10`, `CORE-13`), built here with
///    [`target_rig`] — from a description or from an inline armature. It is preferred because it
///    is the more specific answer: one daemon can then drive one character per session rather
///    than one character in total.
/// 2. **The daemon's** `fallback` factory, which is `DaemonConfig::stages` — the character
///    `DaemonConfig::retarget_onto` installed, if any.
/// 3. **Identity**, which is what `fallback` is by default: the Canonical Rig retargeted onto
///    itself is a no-op, and a daemon nobody gave a character to should not pay for an IK pass
///    that changes nothing.
///
/// A description that does not conform is **refused**, and the refusal is
/// [`mocap_retarget::RetargetError::NotConformant`], whose message *is* the conformance report
/// (the pattern `CLI-3` established: the daemon never paraphrases it). Nothing is built before
/// the character is: the caller gets an error instead of a session, so no half-configured
/// session is left behind.
pub fn stages_for(
    opts: &SessionOptions,
    rig: &Rig,
    fallback: &StageFactory,
) -> Result<Stages, mocap_retarget::RetargetError> {
    match &opts.target {
        Some(spec) => {
            let target = target_rig(spec)?;
            Ok(stages_retargeting_onto(target)(opts, rig))
        }
        None => Ok(fallback(opts, rig)),
    }
}

/// The skeleton a session's poses are in, which is the one `DescribeRig` has to describe
/// (`CORE-11`).
///
/// The session's own character if it named one — the rig [`target_rig`] derives from what the
/// client sent, with its own bone list, names and groups — otherwise the daemon's rig, which is
/// what the poses stay in when nothing retargets them. An inline armature (`CORE-13`) describes
/// the same way a description does: the joints are the armature's own, which is the whole point
/// of `CORE-11`'s session argument for a character the daemon has never seen.
///
/// **Rebuilt from the message rather than held per session.** [`target_rig`] is a deterministic
/// function of `SessionOptions::target`, and the session keeps that value
/// (`Session::options`), so this needs no new state and nothing to keep in sync with the stage
/// that drives the character — the alternative, a `Rig` stored beside the stages, is a second
/// copy of a derivable value and a describe is a rare command, not a per-frame one.
///
/// The error is the conformance report, as [`stages_for`]'s is, but a session that exists has
/// already been built from this description, so for a live session it cannot occur; it is
/// propagated rather than unwrapped because this function does not know that.
///
/// It does **not** cover the daemon-wide character (`DaemonConfig::retarget_onto`): that one is
/// installed as an in-process stage factory and the `TargetRig` behind it is not recoverable
/// from the config, so a daemon pointed at a character still describes its canonical rig. Naming
/// the session is what `CORE-11` asked for and is what a client can act on.
pub fn session_rig(opts: &SessionOptions, rig: &Rig) -> Result<Rig, mocap_retarget::RetargetError> {
    match &opts.target {
        Some(spec) => Ok(target_rig(spec)?.rig),
        None => Ok(rig.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causality::{CausalityOptions, check, nudge_body};
    use crate::pipeline::{Identity, PassThrough, Stages, default_stages};
    use mocap_core::protocol::{CameraView, SessionOptions, SourceSpec};
    use mocap_core::stream::Frame;
    use mocap_rig::canonical::observe;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn clip(rig: &Rig, n: u64) -> Vec<Frame> {
        let mut rng = Lcg(5);
        (0..n)
            .map(|i| {
                let pose = random_pose(rig, &mut rng, 0.25);
                let mut f = Frame::new("stages", i, 0.02 * i as f64);
                let mut subject = mocap_core::stream::Subject::new(1);
                subject.body = Some(observe(rig, &pose, true));
                f.subjects.push(subject);
                f
            })
            .collect()
    }

    fn session_options() -> SessionOptions {
        SessionOptions {
            mode: Mode::Live,
            tier: None,
            source: SourceSpec::Push,
            engine_rate_hz: None,
            target: None,
            align: None,
        }
    }

    use crate::camera::front_calibration;

    fn staged_style(camera: Option<&str>) -> Style {
        Style {
            s: 1.0,
            camera: camera.map(str::to_owned),
            ..Style::default()
        }
    }

    /// The styled mapper on its own, so the camera is the only variable between two runs.
    fn styled_mapper(rig: &Rig, calibration: Option<&Calibration>) -> StyledMapper {
        let mut m = StyledMapper::new(CanonicalMapper::new(rig.clone()), rig.clone(), 50.0);
        if let Some(c) = calibration {
            m.set_calibration(c);
        }
        m
    }

    fn mapped(m: &mut StyledMapper, frames: &[Frame], style: &Style) -> Vec<PoseFrame> {
        frames.iter().flat_map(|f| m.map(f, style)).collect()
    }

    /// The genuinely unstyled path: the canonical solve plus the rig's channel clamp, with no
    /// style stack over it.
    ///
    /// `default_stages` styles since `DMN-7`, so the `s = 0` identity has to be asserted against
    /// this -- comparing the default stages with the styled mapper would be comparing the styled
    /// mapper with itself, which is exactly the vacuous shape this crate's SPEC forbids.
    fn unstyled(rig: &Rig) -> CanonicalMapper {
        CanonicalMapper::new(rig.clone())
    }

    /// The genuinely unstyled path a *session* runs, which since `DMN-11` is the canonical
    /// solve **post-processed**: `unstyled` with the same `post` pass the shipped factories
    /// carry, and no style stack over it.
    ///
    /// This is the baseline the `s = 0` contract is asserted against. It has to carry the post
    /// pass, because the pass is not style: its temporal cleanup runs at every temperature and
    /// only the deformation channels are scaled by `s`. Comparing
    /// the shipped stages against a *post-free* mapper would assert that post does nothing,
    /// which is the opposite of what this item built.
    fn unstyled_live(rig: &Rig) -> PostMapper<CanonicalMapper> {
        PostMapper::new(CanonicalMapper::new(rig.clone()), rig.clone(), Mode::Live)
    }

    fn styled(rig: &Rig) -> Stages {
        Stages {
            extraction: Box::new(PassThrough),
            mapper: Box::new(StyledMapper::new(
                CanonicalMapper::new(rig.clone()),
                rig.clone(),
                50.0,
            )),
            retarget: Box::new(Identity),
            engine: Box::new(crate::pipeline::EngineResampler::new(60.0)),
        }
    }

    #[test]
    fn at_s_zero_the_styled_mapper_matches_the_unstyled_pipeline_exactly() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let style = Style::default();
        assert_eq!(style.s, 0.0, "Style::default must be the s = 0 baseline");

        let mut plain = unstyled(&rig);
        let mut with_style = styled(&rig);
        for frame in &frames {
            // Bitwise, not within a tolerance: PoseFrame derives PartialEq over every
            // quaternion component, so this is the strongest form of the s = 0 guarantee.
            assert_eq!(
                plain.map(frame, &style),
                with_style.mapper.map(frame, &style)
            );
        }
    }

    /// The same contract for the stages a session really gets, which since `DMN-11`
    /// **post-process** as well as style.
    ///
    /// What this asserts now: at `s = 0` the shipped Live path is bitwise the canonical solve
    /// with the post pass at `s = 0` and no style stack — so the style stack writes nothing and
    /// the post pass writes **no deformation channel**, while its temporal cleanup still runs,
    /// because that is realism rather than style. It is no longer
    /// the claim the old assertion made, which was that the shipped path is bitwise the *bare*
    /// canonical solve: that was true only because the Live path had no post pass at all, and
    /// `DMN-8` pinned it precisely to pin that absence.
    #[test]
    fn at_s_zero_the_live_path_is_bitwise_the_unstyled_post_processed_path() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let cold = Style::default();
        assert_eq!(cold.s, 0.0, "Style::default must be the s = 0 baseline");
        let mut plain = unstyled_live(&rig);
        let mut default = default_stages(&session_options(), &rig);
        for frame in &frames {
            let out = default.mapper.map(frame, &cold);
            assert_eq!(out, plain.map(frame, &cold));
            // And no channel is written at all, exactly rather than nearly.
            for p in &out {
                for (k, v) in &p.pose.channels {
                    assert_eq!(*v, 0.0, "{k} must be exactly zero at s = 0");
                }
            }
        }
    }

    /// The pass is really there: at `s = 0` the shipped path is **not** the bare canonical
    /// solve, because the temporal cleanup runs at every temperature. Without
    /// this the test above would pass for a `PostMapper` that did nothing.
    #[test]
    fn the_live_path_post_processes_even_at_s_zero() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let cold = Style::default();
        let mut bare = unstyled(&rig);
        let mut default = default_stages(&session_options(), &rig);
        let mut differed = false;
        for frame in &frames {
            if bare.map(frame, &cold) != default.mapper.map(frame, &cold) {
                differed = true;
            }
        }
        assert!(
            differed,
            "the post pass must change the output even at s = 0: cleanup is not style"
        );
    }

    /// And above zero it writes the deformation channels, which is the half of the pass that
    /// *is* style. Asserted against the same stages at `s = 0`, so the only variable is `s`.
    #[test]
    fn the_live_path_post_processing_writes_channels_at_s_above_zero() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let mut cold_path = unstyled_live(&rig);
        let mut hot_path = unstyled_live(&rig);
        let mut written = 0;
        let mut differed = false;
        for frame in &frames {
            let a = cold_path.map(frame, &Style::default());
            let b = hot_path.map(frame, &hot);
            written += b
                .iter()
                .flat_map(|p| p.pose.channels.values())
                .filter(|v| **v != 0.0)
                .count();
            if a != b {
                differed = true;
            }
        }
        assert!(differed, "s = 1 must not be the s = 0 output");
        assert!(written > 0, "no deformation channel was ever written");
    }

    /// One mapper, a style that moves between frames: the pass follows the session's `s` rather
    /// than the `s` it was built with. This is the API change `DMN-11` needed, at the daemon's
    /// level — before it, `PostOptions::style` was fixed at construction.
    #[test]
    fn the_post_pass_follows_a_style_that_changes_mid_session() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let mut m = unstyled_live(&rig);
        let mut written = 0;
        for (i, frame) in frames.iter().enumerate() {
            let style = if i % 2 == 0 {
                Style::default()
            } else {
                hot.clone()
            };
            for p in m.map(frame, &style) {
                if style.s == 0.0 {
                    for (k, v) in &p.pose.channels {
                        assert_eq!(*v, 0.0, "{k} on frame {i}: exactly zero at s = 0");
                    }
                } else {
                    written += p.pose.channels.values().filter(|v| **v != 0.0).count();
                }
            }
        }
        assert!(written > 0, "no frame was ever styled");
    }

    #[test]
    fn the_default_stages_style_at_s_above_zero() {
        // `DMN-7`: without this the test above would pass for a default that styles nothing --
        // which is what the daemon shipped, since `StyledMapper` was built only in tests and in
        // the causality gate's own factory. The baseline is a plain `CanonicalMapper`, so a
        // default that reverted to one would fail here rather than compare itself.
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        // The post-processed unstyled path (`DMN-11`), so what this isolates is the *style
        // stack* rather than the post pass the baseline now carries too.
        let mut plain = unstyled_live(&rig);
        let mut default = default_stages(&session_options(), &rig);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let mut differed = false;
        for frame in &frames {
            if plain.map(frame, &hot) != default.mapper.map(frame, &hot) {
                differed = true;
            }
        }
        assert!(differed, "the default stages must style at s = 1");
    }

    #[test]
    fn a_tracks_first_frame_is_unstyled_because_there_is_no_history_yet() {
        // The property this stage is shaped around. The operators are window-relative: a
        // window of one has its own pose as its mean and no velocity, so the stack styles
        // nothing. That is unavoidable for the first frame of a track and is why the stage
        // keeps history at all -- a lookahead would be the alternative, and Live forbids it.
        let rig = Rig::canonical();
        let frames = clip(&rig, 4);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let mut plain = unstyled(&rig);
        let mut with_style = styled(&rig);

        let first_plain = plain.map(&frames[0], &hot);
        let first_styled = with_style.mapper.map(&frames[0], &hot);
        assert_eq!(
            first_plain, first_styled,
            "the first frame has no history to style from"
        );

        // By the second frame there is history, and styling takes effect.
        let mut differed = false;
        for frame in &frames[1..] {
            if plain.map(frame, &hot) != with_style.mapper.map(frame, &hot) {
                differed = true;
            }
        }
        assert!(differed, "later frames must be styled");
    }

    #[test]
    fn resetting_a_track_drops_its_history() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 6);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let mut a = StyledMapper::new(CanonicalMapper::new(rig.clone()), rig.clone(), 50.0);
        for frame in &frames {
            a.map(frame, &hot);
        }
        a.reset(1);
        // After a reset the next frame is the track's first again, so it comes back unstyled.
        let next = &frames[0];
        assert_eq!(
            a.map(next, &hot).len(),
            1,
            "a reset track still produces its frame"
        );
    }

    #[test]
    fn the_styled_mapper_is_causal() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 16);
        for s in [0.0, 1.0] {
            let style = Style {
                s,
                squash_stretch: true,
                ..Style::default()
            };
            let report = check(
                &|| styled(&Rig::canonical()),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions::default(),
            );
            report.assert_holds();
        }
    }

    #[test]
    fn a_resolved_camera_makes_the_staging_operator_live() {
        // The point of DMN-6: with a camera the daemon's own output differs from the output it
        // produces with no camera at the same `s`. Both sides run the full styled stage, so the
        // only difference is the staging operator firing -- a test against the *unstyled*
        // pipeline would pass on exaggeration alone and prove nothing about staging.
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let calibration = front_calibration();
        let style = staged_style(Some("front"));

        let with_camera = mapped(
            &mut styled_mapper(&rig, Some(&calibration)),
            &frames,
            &style,
        );
        let without = mapped(&mut styled_mapper(&rig, None), &frames, &style);
        assert_eq!(with_camera.len(), without.len());
        assert_ne!(
            with_camera, without,
            "the stage operator must change the output once a camera resolves"
        );
    }

    #[test]
    fn an_unresolvable_camera_abstains_rather_than_guessing() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let calibration = front_calibration();
        let no_camera = mapped(&mut styled_mapper(&rig, None), &frames, &staged_style(None));

        // No name at all, with cameras available.
        let unnamed = mapped(
            &mut styled_mapper(&rig, Some(&calibration)),
            &frames,
            &staged_style(None),
        );
        assert_eq!(unnamed, no_camera, "no camera named means no staging");

        // A name the session's calibration does not hold -- the Blender scene camera case.
        let unknown = mapped(
            &mut styled_mapper(&rig, Some(&calibration)),
            &frames,
            &staged_style(Some("Camera")),
        );
        assert_eq!(unknown, no_camera, "an unknown camera must not be guessed");

        // A camera that is named by the calibration but carries no projection.
        let mut extrinsics_only = front_calibration();
        extrinsics_only.cameras[0].pinhole = None;
        let unlensed = mapped(
            &mut styled_mapper(&rig, Some(&extrinsics_only)),
            &frames,
            &staged_style(Some("front")),
        );
        assert_eq!(
            unlensed, no_camera,
            "extrinsics without a projection must not resolve"
        );
    }

    #[test]
    fn a_camera_does_not_disturb_the_s_zero_path() {
        // The workspace's hardest contract, now with the staging operator able to fire.
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let calibration = front_calibration();
        let cold = Style {
            camera: Some("front".into()),
            ..Style::default()
        };
        assert_eq!(cold.s, 0.0);
        let mut plain = unstyled(&rig);
        let mut staged = styled_mapper(&rig, Some(&calibration));
        for frame in &frames {
            // Bitwise: the staging search still runs, and at s = 0 it must write nothing.
            assert_eq!(plain.map(frame, &cold), staged.map(frame, &cold));
        }
    }

    #[test]
    fn the_staged_mapper_is_causal_with_a_camera() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 16);
        let calibration = front_calibration();
        let style = staged_style(Some("front"));
        let report = check(
            &|| Stages {
                extraction: Box::new(PassThrough),
                mapper: Box::new(styled_mapper(&Rig::canonical(), Some(&calibration))),
                retarget: Box::new(Identity),
                engine: Box::new(crate::pipeline::EngineResampler::new(60.0)),
            },
            &frames,
            &style,
            &nudge_body(0.05),
            &CausalityOptions::default(),
        );
        assert_eq!(
            CausalityOptions::default().tolerance,
            0.0,
            "the gate is only worth quoting at tolerance zero"
        );
        report.assert_holds();
    }

    #[test]
    fn the_same_frames_and_camera_style_identically_twice() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let calibration = front_calibration();
        let style = staged_style(Some("front"));
        let a = mapped(
            &mut styled_mapper(&rig, Some(&calibration)),
            &frames,
            &style,
        );
        let b = mapped(
            &mut styled_mapper(&rig, Some(&calibration)),
            &frames,
            &style,
        );
        assert_eq!(a, b, "the staging search must be deterministic");
    }

    #[test]
    fn a_later_calibration_replaces_the_cameras_rather_than_adding_to_them() {
        // Calibrations arrive as session input and are adopted whole, so a camera that the
        // newest calibration does not name stops resolving.
        let rig = Rig::canonical();
        let frames = clip(&rig, 8);
        let style = staged_style(Some("front"));
        let mut m = styled_mapper(&rig, Some(&front_calibration()));
        let live = mapped(&mut m, &frames, &style);
        let mut renamed = front_calibration();
        renamed.cameras[0].camera_id = "other".into();
        let mut m = styled_mapper(&rig, Some(&front_calibration()));
        m.set_calibration(&renamed);
        let abstained = mapped(&mut m, &frames, &style);
        let none = mapped(&mut styled_mapper(&rig, None), &frames, &style);
        assert_ne!(live, none, "the baseline must not be vacuous");
        assert_eq!(abstained, none);
    }

    #[test]
    fn the_canonical_retarget_stage_is_a_no_op_on_its_own_rig() {
        let rig = Rig::canonical();
        let mut stage = RetargetStage::canonical(Mode::Transfer).expect("canonical target");
        let mut rng = Lcg(9);
        for _ in 0..8 {
            let pose = random_pose(&rig, &mut rng, 0.25);
            let frame = PoseFrame {
                track_id: 1,
                frame_index: 0,
                timestamp: 0.0,
                skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
                face_set: None,
                pose: pose.clone(),
                confidence: vec![],
                contacts: vec![],
            };
            let out = stage.retarget(frame);
            for (i, j) in rig.joints.iter().enumerate() {
                let d = out.pose.rotations[i].angle_to(pose.rotations[i]);
                assert!(d < 1e-3, "{} drifted {d}", j.name);
            }
        }
    }

    #[test]
    fn the_retarget_stage_takes_its_profile_from_the_mode() {
        let live = RetargetStage::canonical(Mode::Live).expect("live");
        let transfer = RetargetStage::canonical(Mode::Transfer).expect("transfer");
        assert!(
            live.inner.options().iterations <= transfer.inner.options().iterations,
            "Live must not iterate more than Transfer"
        );
    }

    /// A character that is genuinely foreign to the Canonical Rig, built out of public API
    /// only: the canonical bone list at different proportions, under its own name.
    ///
    /// It is not an imported armature — `IO-6` imports one, but only the CLI's bake path reads
    /// it and nothing carries one over the socket — but it is
    /// not the identity case either: different segment lengths mean the effector re-solve has
    /// real work, which the first assertion below checks rather than assumes.
    fn scaled_target(name: &str, scale: f32) -> TargetRig {
        let canonical = Rig::canonical();
        let mut rig = canonical.with_proportions(&mocap_rig::rig::Proportions {
            scale,
            ..Default::default()
        });
        rig.name = name.into();
        TargetRig::automapped(&canonical, rig).expect("a scaled canonical conforms")
    }

    fn retargeted(stages: &mut Stages, frames: &[Frame], style: &Style) -> Vec<PoseFrame> {
        frames
            .iter()
            .flat_map(|f| stages.mapper.map(f, style))
            .map(|p| stages.retarget.retarget(p))
            .collect()
    }

    /// `DMN-8`: a session can be given a target character, and then its poses are that
    /// character's. Before this, `RetargetStage` was in no shipped factory at all, so
    /// docs/modes.md's "both modes go through the same retargeting engine" was reachable only
    /// from a test.
    #[test]
    fn a_session_given_a_target_produces_that_characters_poses() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let factory = stages_retargeting_onto(scaled_target("tall", 1.4));
        let mut onto = factory(&session_options(), &rig);
        let out = retargeted(&mut onto, &frames, &hot);
        assert_eq!(out.len(), 12);
        for p in &out {
            assert_eq!(p.skeleton_id, "tall", "the poses must name the character");
        }
        // And it is a real retarget, not the identity case: the same frames through the shipped
        // default stages stay canonical and differ pose by pose.
        let mut canonical = default_stages(&session_options(), &rig);
        let plain = retargeted(&mut canonical, &frames, &hot);
        assert!(
            plain.iter().all(|p| p.skeleton_id != "tall"),
            "the baseline must not already be the target"
        );
        assert_ne!(out, plain);
    }

    /// The target rides on the session's **mode**, so the same daemon gives a Live session the
    /// causal profile and a Transfer session the converging one.
    #[test]
    fn the_factory_takes_the_retarget_profile_from_the_sessions_mode() {
        let rig = Rig::canonical();
        let factory = stages_retargeting_onto(scaled_target("tall", 1.4));
        let live = factory(&session_options(), &rig);
        let transfer = factory(
            &SessionOptions {
                mode: Mode::Transfer,
                ..session_options()
            },
            &rig,
        );
        let frames = clip(&rig, 6);
        let mut live = live;
        let mut transfer = transfer;
        assert_ne!(
            retargeted(&mut live, &frames, &Style::default()),
            retargeted(&mut transfer, &frames, &Style::default()),
            "the two profiles must not be the same solve"
        );
    }

    /// The retarget stage adds no style of its own, which is what keeps `s = 0` the unstyled
    /// path end to end: at `s = 0` a retargeting session is bitwise the plain canonical solve
    /// retargeted, and not a second style pass on top.
    ///
    /// This is also the test that answers the `post` question. `RetargetStage` is
    /// `IkRetarget` **without** `mocap_retarget::post`, which is a choice rather than an
    /// oversight: `Post` is a Canonical-Rig pass that belongs *before* retarget-out, so it is
    /// mapper-side work and not part of retargeting onto a character. Since `DMN-11` it is
    /// wired in on that side — [`PostMapper`], fed the session's per-frame `s` — so the
    /// baseline below is the post-processed unstyled path, and what this still asserts is that
    /// the retarget stage adds no style of its own.
    #[test]
    fn the_retarget_stage_adds_no_style_so_s_zero_survives_it() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let cold = Style::default();
        assert_eq!(cold.s, 0.0);
        let target = scaled_target("tall", 1.4);

        let factory = stages_retargeting_onto(target.clone());
        let mut onto = factory(&session_options(), &rig);
        let styled_path = retargeted(&mut onto, &frames, &cold);

        let mut plain = unstyled_live(&rig);
        let mut ik = RetargetStage::new(rig.clone(), target, Mode::Live);
        let hand_built: Vec<PoseFrame> = frames
            .iter()
            .flat_map(|f| plain.map(f, &cold))
            .map(|p| ik.retarget(p))
            .collect();
        assert_eq!(styled_path, hand_built, "s = 0 must survive the retarget");
    }

    // ----------------------------------------------------------------------------------------
    // `DMN-11`: the post-processing pass
    // ----------------------------------------------------------------------------------------

    /// A clip the canonical solver plants: the rest pose on the ground, drifting sideways at
    /// 0.12 m/s, which is inside `CanonicalOptions::contact_speed` so all four foot pivots stay
    /// in contact. `clip`'s random poses are nowhere near the ground and produce no contacts at
    /// all, so the contact-lock half of the pass would otherwise never run in a daemon test.
    fn planted_clip(rig: &Rig, n: u64) -> Vec<Frame> {
        let rest = rest_pose(rig);
        (0..n)
            .map(|i| {
                let mut p = rest.clone();
                p.root_position[0] += 0.004 * i as f32;
                let mut f = Frame::new("planted", i, i as f64 / 30.0);
                let mut subject = mocap_core::stream::Subject::new(1);
                subject.body = Some(observe(rig, &p, true));
                f.subjects.push(subject);
                f
            })
            .collect()
    }

    /// `DMN-15`'s hopping fixture, the one the IK re-apply **converges** on: the same 4 mm a
    /// frame of root drift as [`planted_clip`], plus 12 cm of root height on a 20-frame cycle,
    /// which carries the feet above `mocap_core::pose::CONTACT_RELEASE_HEIGHT` so the contact
    /// locks release and re-plant instead of holding the feet behind a walking body.
    ///
    /// The same parameters `post_cost_of_the_ik_re_apply` measures, so the figures the guard is
    /// asserted against below are the figures this crate's SPEC quotes.
    fn hopping_clip(rig: &Rig, n: u64) -> Vec<Frame> {
        let rest = rest_pose(rig);
        (0..n)
            .map(|i| {
                let mut p = rest.clone();
                p.root_position[0] += 0.004 * i as f32;
                let phase = (i % 20) as f32 / 20.0;
                p.root_position[1] += 0.12 * (std::f32::consts::TAU * phase).sin().max(0.0);
                let mut f = Frame::new("hopping", i, i as f64 / 30.0);
                let mut subject = mocap_core::stream::Subject::new(1);
                subject.body = Some(observe(rig, &p, true));
                f.subjects.push(subject);
                f
            })
            .collect()
    }

    /// A clip whose observations twitch: three joints re-drawn per frame, which is the residual
    /// jitter the temporal cleanup exists for.
    fn jittery_clip(rig: &Rig, n: u64) -> Vec<Frame> {
        let rest = rest_pose(rig);
        let mut rng = Lcg(31);
        (0..n)
            .map(|i| {
                let mut p = rest.clone();
                for name in ["forearm_l", "upper_arm_l", "shin_l"] {
                    let a = 0.12 * (rng.next_f32() - 0.5);
                    p.rotations[rig.idx(name)] =
                        mocap_core::math::Quat::from_axis_angle([1.0, 0.0, 0.0], a);
                }
                let mut f = Frame::new("jittery", i, i as f64 / 30.0);
                let mut subject = mocap_core::stream::Subject::new(1);
                subject.body = Some(observe(rig, &p, true));
                f.subjects.push(subject);
                f
            })
            .collect()
    }

    /// Worst rotation step any joint takes between consecutive output frames.
    fn worst_step(out: &[PoseFrame]) -> f32 {
        let mut worst = 0.0f32;
        for w in out.windows(2) {
            for i in 0..w[0].pose.rotations.len() {
                worst = worst.max(w[0].pose.rotations[i].angle_to(w[1].pose.rotations[i]));
            }
        }
        worst
    }

    /// `DMN-11`'s own criterion: the pass removes a residual the Live path kept. **Measured**,
    /// on a twitching clip: the worst joint step between consecutive frames falls from
    /// **0.09476 rad to 0.08296 rad**, which is the smoothing gain `post::live_options` ships
    /// (0.1) doing exactly what it says and nothing more.
    ///
    /// Identical at `s = 0` and `s = 1`, which is the division this item rests on: the cleanup
    /// is realism and runs at every temperature, and only the deformation channels are style.
    #[test]
    fn the_post_pass_removes_a_residual_the_live_path_kept() {
        let rig = Rig::canonical();
        let frames = jittery_clip(&rig, 16);
        for s in [0.0, 1.0] {
            let style = Style {
                s,
                ..Style::default()
            };
            let mut bare = unstyled(&rig);
            let mut posted = unstyled_live(&rig);
            let kept: Vec<PoseFrame> = frames.iter().flat_map(|f| bare.map(f, &style)).collect();
            let mut cleaned: Vec<PoseFrame> = vec![];
            let (mut pops, mut limits) = (0, 0);
            for f in &frames {
                cleaned.extend(posted.map(f, &style));
                let report = posted.report(1).expect("processed");
                pops += report.pops;
                limits += report.limit_hits;
            }
            let (a, b) = (worst_step(&kept), worst_step(&cleaned));
            assert!(a > 0.09, "the fixture must jitter: {a} at s = {s}");
            assert!(
                b < a,
                "the pass must take some of it out: {b} vs {a} at s = {s}"
            );
            assert!((a - 0.09476).abs() < 1e-4, "{a} at s = {s}");
            assert!((b - 0.08296).abs() < 1e-4, "{b} at s = {s}");
            // And the other two cleanup passes have nothing to do on this fixture: a 0.09 rad
            // step is well inside the 0.35 rad pop bound, and the poses are in-limit. Pinned,
            // because the figures above would otherwise be credited to the wrong pass.
            assert_eq!((pops, limits), (0, 0), "at s = {s}");
        }
    }

    /// The Live path's exclusions, both of them, with the figures that justify them.
    ///
    /// **The IK re-apply is out.** On a clip the canonical solver plants, the worst contact
    /// slide the pass *reports* going in is **1.3e-5 m** — `mocap-rig`'s own causal contact
    /// lock has already pinned these feet in the solve (`canonical.rs`, `ContactState`), so the
    /// residual skate `post` exists to remove is essentially not there to remove — while the
    /// solve that would remove it costs a `WholeBody` pass per contact-carrying frame. The
    /// profile with it on is measured here against the shipped one so the exclusion is a
    /// measurement rather than an opinion: the shipped profile leaves the contacts exactly as
    /// they arrived and still reports the skate.
    ///
    /// The penetration checks are out too; that cannot change an output, which
    /// `the_live_profile_drops_the_report_only_penetration_checks` asserts bitwise below and
    /// `mocap-retarget` asserts on the pass itself.
    #[test]
    fn the_live_profile_leaves_the_ik_re_apply_out() {
        let rig = Rig::canonical();
        let frames = planted_clip(&rig, 12);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let shipped = session_post_options(Mode::Live);
        assert!(!shipped.reapply_ik, "excluded for cost, see PostMapper");
        assert!(!shipped.lock_contacts);
        assert!(!shipped.checks);
        assert!(!session_post_options(Mode::Transfer).reapply_ik);

        let mut posted = unstyled_live(&rig);
        let mut bare = unstyled(&rig);
        let mut skate = 0.0f32;
        for f in &frames {
            let out = posted.map(f, &hot);
            let report = posted.report(1).expect("the track has been processed");
            skate = skate.max(report.skate_before);
            assert_eq!(
                report.solve,
                mocap_rig::solver::SolveReport::default(),
                "no IK solve may have run"
            );
            // And `DMN-17`'s guard is inert here, because there is no solve for it to refuse:
            // the shipped path cannot reach it at all, which is why the bitwise and causality
            // assertions above and in `tests/causality.rs` are unchanged by it.
            assert!(
                !report.solve_refused,
                "nothing was solved, so nothing was refused"
            );
            assert_eq!(out[0].contacts.len(), 4, "the fixture must stay planted");
            // Passed through, not re-locked: the contacts are the solver's own, untouched.
            assert_eq!(out[0].contacts, bare.map(f, &hot)[0].contacts);
        }
        assert!(
            skate > 0.0,
            "nothing ever slid, so the test measures nothing"
        );
        assert!(
            skate < 1e-4,
            "and this is how small the residual already was: {skate}"
        );
    }

    /// `DMN-15`: the step is **off by default and available at or below
    /// [`MAX_REAPPLY_IK_SOURCE_HZ`]**, which is what the item built. The default being off is
    /// `DEC-11`'s to change, not this crate's — the measurements say the step works.
    #[test]
    fn the_ik_re_apply_is_off_by_default_and_available_at_thirty_hertz() {
        // Off by default, in both modes, which is the path every shipped factory takes and the
        // reason nothing bitwise or causal moves.
        for mode in [Mode::Live, Mode::Transfer] {
            let default = session_post_options(mode);
            assert!(!default.reapply_ik, "{mode:?}: off pending DEC-11");
            assert!(!default.lock_contacts);
            assert_eq!(
                default,
                session_post_options_with(mode, ReapplyIk::Off).expect("Off never refuses")
            );
            assert_eq!(
                session_post_options_with(mode, ReapplyIk::default()).expect("the default is Off"),
                default,
                "ReapplyIk::default must be Off"
            );
        }
        // Honoured at the bound and under it, with its contact locks, in both modes.
        assert_eq!(MAX_REAPPLY_IK_SOURCE_HZ, 30.0);
        for mode in [Mode::Live, Mode::Transfer] {
            for rate in [MAX_REAPPLY_IK_SOURCE_HZ, 25.0, 24.0, 1.0] {
                let opts = session_post_options_with(
                    mode,
                    ReapplyIk::On {
                        source_rate_hz: rate,
                    },
                )
                .unwrap_or_else(|e| panic!("{mode:?} at {rate} Hz must be honoured: {e}"));
                assert!(
                    opts.reapply_ik,
                    "{mode:?} at {rate} Hz: the step must be on"
                );
                assert!(opts.lock_contacts, "the step comes with its locks");
                // And only that step: the report-only checks stay off, so the profile is still
                // the default one plus step 1.
                assert!(!opts.checks);
                assert_eq!(
                    opts,
                    PostOptions {
                        reapply_ik: true,
                        lock_contacts: true,
                        ..session_post_options(mode)
                    }
                );
            }
        }
    }

    /// Above the bound the step is **refused by name**, which is `CLI-8`'s rule rather than
    /// `CLI-10`'s: at 60 Hz honouring it would ship an 18.0 ms p95 into a 16.667 ms budget, and
    /// dropping it would be an option that reads as applied and is not.
    /// [`SourceTooFastForReapplyIk`] carries the argument.
    ///
    /// Two cases, and the refusal distinguishes them rather than claiming one figure for both:
    /// 60 Hz is a measured overrun, 40 Hz is a rate the arithmetic would allow and no
    /// measurement has.
    #[test]
    fn a_source_faster_than_the_rate_bound_is_refused_by_name() {
        for rate in [60.0, 59.94, 30.5, 120.0, f32::INFINITY] {
            let refused = session_post_options_with(
                Mode::Live,
                ReapplyIk::On {
                    source_rate_hz: rate,
                },
            )
            .expect_err("a rate above the bound must be refused");
            assert_eq!(refused.max_source_rate_hz, MAX_REAPPLY_IK_SOURCE_HZ);
            assert_eq!(refused.step_p95_ms, REAPPLY_IK_P95_MS);
            // The constant is named in the message, so a caller is told which bound it hit and
            // not merely that it hit one.
            let said = refused.to_string();
            assert!(
                said.contains("MAX_REAPPLY_IK_SOURCE_HZ"),
                "the refusal must name the constant: {said}"
            );
            if rate.is_finite() {
                let budget = refused.frame_budget_ms.expect("a finite rate has a budget");
                assert!(
                    (budget - 1000.0 / rate).abs() < 1e-3,
                    "the budget it quotes must be the rate's: {budget}"
                );
            } else {
                assert!(refused.frame_budget_ms.is_none(), "infinity bounds nothing");
            }
        }

        // The 60 Hz case is the one the SPEC states as the limit, and the refusal claims an
        // overrun there because there is one: 18.0 ms of p95 against a 16.667 ms budget.
        let at_sixty = session_post_options_with(
            Mode::Live,
            ReapplyIk::On {
                source_rate_hz: 60.0,
            },
        )
        .expect_err("60 Hz is refused");
        let budget = at_sixty.frame_budget_ms.expect("60 Hz has a budget");
        assert!((budget - 16.667).abs() < 1e-2, "{budget} ms at 60 Hz");
        assert!(
            at_sixty.step_p95_ms > budget,
            "{} ms p95 must not fit {budget} ms",
            at_sixty.step_p95_ms
        );
        assert!(at_sixty.to_string().contains("does not fit"));

        // And between the bound and 55.6 Hz the refusal does **not** claim an overrun, because
        // the arithmetic allows it and no measurement does. Saying otherwise here would be a
        // figure the crate cannot show.
        let at_forty = session_post_options_with(
            Mode::Live,
            ReapplyIk::On {
                source_rate_hz: 40.0,
            },
        )
        .expect_err("40 Hz is above the bound");
        let budget = at_forty.frame_budget_ms.expect("40 Hz has a budget");
        assert!(
            at_forty.step_p95_ms < budget,
            "40 Hz is the arithmetically-allowed case: {} ms p95 vs {budget} ms",
            at_forty.step_p95_ms
        );
        let said = at_forty.to_string();
        assert!(
            said.contains("would fit this rate's") && said.contains("measured end to end"),
            "the refusal must say which case it is: {said}"
        );
        // A rate that is not a positive, finite number of Hz is refused the same way — it is
        // not a rate at or below the bound, it is not a rate (`CLI-10`'s rule for a
        // non-positive multiple).
        for rate in [0.0, -30.0, f32::NAN, f32::NEG_INFINITY] {
            let refused = session_post_options_with(
                Mode::Transfer,
                ReapplyIk::On {
                    source_rate_hz: rate,
                },
            )
            .expect_err("not a rate");
            assert!(refused.frame_budget_ms.is_none(), "{rate} bounds nothing");
            assert!(refused.to_string().contains("not a positive, finite rate"));
        }
        // And the refusal is the *only* way it fails: nothing half-applies. A refused request
        // leaves the caller with no profile at all rather than a step-off one that reads as
        // honoured.
        assert!(
            stages_reapplying_ik(60.0).is_err(),
            "the factory refuses at configuration time, not per session"
        );
    }

    /// The step-on factory is `default_stages` **plus that one step** — asserted bitwise in both
    /// directions, so it can neither drift from the shipped mapper nor pass for it.
    #[test]
    fn the_step_on_factory_is_the_shipped_mapper_with_only_the_step_added() {
        let rig = Rig::canonical();
        let frames = planted_clip(&rig, 10);
        let cold = Style::default();
        assert_eq!(cold.s, 0.0);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let step_on = stages_reapplying_ik(MAX_REAPPLY_IK_SOURCE_HZ).expect("30 Hz is honoured");

        for style in [&cold, &hot] {
            // The same factory at the default profile is bitwise `default_stages`: one function
            // builds the shipped mapper, so the only difference between them is the step.
            let mut named = crate::pipeline::stages_with_post_options(
                &session_options(),
                &rig,
                session_post_options(Mode::Live),
            );
            let mut default = default_stages(&session_options(), &rig);
            let mut on = step_on(&session_options(), &rig);
            let mut differed = false;
            for f in &frames {
                let d = default.mapper.map(f, style);
                assert_eq!(named.mapper.map(f, style), d, "naming the default profile");
                differed |= on.mapper.map(f, style) != d;
            }
            assert!(
                differed,
                "the step must change the output of a planted clip at s = {}",
                style.s
            );
        }

        // And `s = 0` still means *no style* rather than *no post*: with the step on, the
        // factory at `s = 0` is bitwise the same profile with no style stack over it, and no
        // deformation channel is written.
        let mut on = step_on(&session_options(), &rig);
        let mut unstyled_on = PostMapper::with_options(
            CanonicalMapper::new(rig.clone()),
            rig.clone(),
            session_post_options_with(
                Mode::Live,
                ReapplyIk::On {
                    source_rate_hz: MAX_REAPPLY_IK_SOURCE_HZ,
                },
            )
            .expect("30 Hz is honoured"),
        );
        let mut solves = 0usize;
        for f in &frames {
            let out = on.mapper.map(f, &cold);
            assert_eq!(out, unstyled_on.map(f, &cold), "s = 0 is the unstyled path");
            for p in &out {
                for (k, v) in &p.pose.channels {
                    assert_eq!(*v, 0.0, "{k} must be exactly zero at s = 0");
                }
            }
            let r = unstyled_on.report(1).expect("processed");
            solves += usize::from(r.solve.iterations > 0);
            assert!(
                !r.solve_refused,
                "the fixture must not diverge in 10 frames"
            );
        }
        assert!(
            solves > 0,
            "the step never ran, so the test measures nothing"
        );
    }

    /// The other half: the profile that *does* re-apply the IK takes that residual out, so the
    /// step is excluded for its cost and not because it does not work.
    #[test]
    fn the_ik_re_apply_does_remove_the_residual_when_it_is_switched_on() {
        let rig = Rig::canonical();
        let frames = planted_clip(&rig, 4);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let mut posted = PostMapper::with_options(
            CanonicalMapper::new(rig.clone()),
            rig.clone(),
            PostOptions {
                reapply_ik: true,
                lock_contacts: true,
                ..session_post_options(Mode::Live)
            },
        );
        let (mut before, mut after) = (0.0f32, 0.0f32);
        for f in &frames {
            posted.map(f, &hot);
            let report = posted.report(1).expect("processed");
            before = before.max(report.skate_before);
            after = after.max(report.skate);
        }
        assert!(before > 0.0, "nothing slid");
        assert!(after <= before, "worst skate {after} vs {before}");
    }

    /// The step-1 profile with everything else that writes a pose switched off, so what comes
    /// out of the pass is the IK re-apply's answer and nothing else: `s = 0` for the deformation
    /// channels, and the three cleanup steps by option. That is what lets the test below compare
    /// poses **bitwise** against a mapper that runs no post pass at all.
    fn step_one_only(rig: &Rig) -> PostMapper<CanonicalMapper> {
        PostMapper::with_options(
            CanonicalMapper::new(rig.clone()),
            rig.clone(),
            PostOptions {
                reapply_ik: true,
                lock_contacts: true,
                jitter: 0.0,
                pop: 0.0,
                clamp_limits: false,
                ..session_post_options(Mode::Live)
            },
        )
    }

    /// `DMN-17`: a solve that does not reach its tasks **leaves the pose as it found it** and
    /// says so in the report.
    ///
    /// The fixture is the one `DMN-15` found this on: contacts that never lift while the root
    /// translates 4 mm a frame — a stuck contact gate — so the locks hold both feet at frame 0
    /// while the body walks away from them. Measured over 44 frames, in this order:
    ///
    /// - Frames 0–36 **converge** and are applied: the error grows smoothly from 5.4e-8 m to
    ///   8.4e-3 m, all of it under `post::MAX_SOLVE_STRICT_ERROR`, and the pose that comes out
    ///   is not the input pose.
    /// - Frame 37 **diverges**: 1.04 m, a jump of 123× in one frame, and from there every frame
    ///   is refused, reaching **5.93 m** on frame 42 — the figure in this crate's SPEC and the
    ///   `DMN-17` row.
    /// - Every refused frame comes back **bitwise** the pose the step was handed, which here is
    ///   the plain canonical solve's, and its skate is no longer made *worse* — the behaviour the
    ///   row named, where the diverged solve took 5.41 m of reported skate to 6.87 m.
    ///
    /// The frame numbers are measurements, not assertions: what is asserted is that the clip has
    /// a long converging run **and** a refused tail, so neither half can pass vacuously.
    #[test]
    fn a_diverging_ik_re_apply_is_refused_and_leaves_the_pose_alone() {
        let rig = Rig::canonical();
        let frames = planted_clip(&rig, 44);
        let cold = Style::default();
        assert_eq!(cold.s, 0.0, "step 3 must be exactly off");
        let mut guarded = step_one_only(&rig);
        let mut bare = unstyled(&rig);
        let (mut refused, mut applied, mut worst) = (0, 0, 0.0f32);
        for f in &frames {
            let out = guarded.map(f, &cold);
            let untouched = bare.map(f, &cold);
            let r = guarded
                .report(1)
                .expect("the track has been processed")
                .clone();
            worst = worst.max(r.solve.strict_max);
            let i = f.frame_index;
            if r.solve_refused {
                refused += 1;
                assert!(
                    r.solve.strict_max > post::MAX_SOLVE_STRICT_ERROR,
                    "frame {i} was refused without exceeding the bound: {r:?}"
                );
                assert_eq!(
                    out[0].pose, untouched[0].pose,
                    "frame {i}: a refused solve must leave the pose bitwise as it found it"
                );
                assert!(
                    r.skate <= r.skate_before,
                    "frame {i}: the refusal must not make the skate worse: {r:?}"
                );
            } else {
                assert!(
                    r.solve.strict_max <= post::MAX_SOLVE_STRICT_ERROR,
                    "frame {i} exceeded the bound and was applied anyway: {r:?}"
                );
                if out[0].pose != untouched[0].pose {
                    applied += 1;
                }
            }
        }
        assert!(
            applied > 20,
            "the step must have done real work before it diverged: {applied} frames"
        );
        assert!(refused >= 3, "nothing diverged, so nothing was guarded");
        assert!(
            worst > 1.0,
            "the divergence must be the metres-scale one the row names: {worst}"
        );
    }

    /// And the bound does not fire on real work: the fixture whose locks release converges, so
    /// every frame of it is applied and the skate still comes down.
    ///
    /// Measured over 30 frames of [`hopping_clip`], which is `DMN-15`'s hopping fixture: worst
    /// `strict_max` **4.3e-7 m**, five orders of magnitude under the bound, no frame refused, and
    /// the worst reported skate falls **3.569e-2 → 4.000e-3 m** where the same clip through the
    /// shipped step-off profile only reaches 3.213e-2 m. Those are the SPEC's figures for this
    /// fixture, reproduced here with the guard in the path.
    #[test]
    fn the_divergence_bound_does_not_fire_on_a_converging_ik_re_apply() {
        let rig = Rig::canonical();
        let frames = hopping_clip(&rig, 30);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        // The profile a session really gets when it asks for the step at 30 Hz (`DMN-15`), not a
        // hand-built one: the guard is asserted on the option that ships it.
        let mut guarded = PostMapper::with_options(
            CanonicalMapper::new(rig.clone()),
            rig.clone(),
            session_post_options_with(
                Mode::Live,
                ReapplyIk::On {
                    source_rate_hz: MAX_REAPPLY_IK_SOURCE_HZ,
                },
            )
            .expect("30 Hz is at the bound"),
        );
        let mut shipped = unstyled_live(&rig);
        let (mut worst_strict, mut before, mut after) = (0.0f32, 0.0f32, 0.0f32);
        let mut left_in = 0.0f32;
        for f in &frames {
            guarded.map(f, &hot);
            shipped.map(f, &hot);
            let r = guarded.report(1).expect("processed");
            assert!(
                !r.solve_refused,
                "frame {}: a converging solve must not be refused: {r:?}",
                f.frame_index
            );
            worst_strict = worst_strict.max(r.solve.strict_max);
            before = before.max(r.skate_before);
            after = after.max(r.skate);
            left_in = left_in.max(shipped.report(1).expect("processed").skate);
        }
        assert!(
            worst_strict < 1e-5,
            "the solve converges on this fixture: {worst_strict}"
        );
        assert!(
            worst_strict < post::MAX_SOLVE_STRICT_ERROR,
            "and nowhere near the bound"
        );
        assert!(
            (before - 3.569e-2).abs() < 1e-4,
            "the fixture must skate: {before}"
        );
        assert!(after < 5e-3, "and the step must take it out: {after}");
        assert!(
            left_in > 3e-2,
            "the baseline must not be vacuous: the shipped profile leaves {left_in} in"
        );
    }

    /// The Live profile's exclusion: the two penetration *checks* are off, which cannot change
    /// an output — asserted here on the daemon's own stage, and in `mocap-retarget` on the pass
    /// itself.
    #[test]
    fn the_live_profile_drops_the_report_only_penetration_checks() {
        let rig = Rig::canonical();
        assert!(!session_post_options(Mode::Live).checks);
        assert!(!session_post_options(Mode::Transfer).checks);
        let frames = planted_clip(&rig, 6);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let mut without = unstyled_live(&rig);
        let mut with = PostMapper::with_options(
            CanonicalMapper::new(rig.clone()),
            rig.clone(),
            PostOptions {
                checks: true,
                ..session_post_options(Mode::Live)
            },
        );
        for f in &frames {
            assert_eq!(
                without.map(f, &hot),
                with.map(f, &hot),
                "frame {}: the checks must not touch the pose",
                f.frame_index
            );
        }
    }

    /// Per-track state: two tracks in one frame must not share a previous frame, a previous
    /// velocity or an overlap spring. The same two tracks run alone produce the same poses.
    #[test]
    fn the_post_pass_keeps_one_take_per_track() {
        let rig = Rig::canonical();
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let rest = rest_pose(&rig);
        let together: Vec<Frame> = (0..8u64)
            .map(|i| {
                let mut f = Frame::new("tracks", i, i as f64 / 30.0);
                for track in 1..=2u64 {
                    let mut p = rest.clone();
                    p.root_position[0] += 0.004 * i as f32 * track as f32;
                    let mut s = mocap_core::stream::Subject::new(track);
                    s.body = Some(observe(&rig, &p, true));
                    f.subjects.push(s);
                }
                f
            })
            .collect();
        let mut both = unstyled_live(&rig);
        let mixed: Vec<PoseFrame> = together.iter().flat_map(|f| both.map(f, &hot)).collect();
        for track in 1..=2u64 {
            let alone: Vec<Frame> = together
                .iter()
                .map(|f| {
                    let mut g = f.clone();
                    g.subjects.retain(|s| s.track_id == track);
                    g
                })
                .collect();
            let mut one = unstyled_live(&rig);
            let solo: Vec<PoseFrame> = alone.iter().flat_map(|f| one.map(f, &hot)).collect();
            let want: Vec<PoseFrame> = mixed
                .iter()
                .filter(|p| p.track_id == track)
                .cloned()
                .collect();
            assert_eq!(solo, want, "track {track} must not have been coupled");
        }
        // And a reset forgets that track and nothing else.
        both.reset(1);
        assert!(both.report(1).is_none());
        assert!(both.report(2).is_some());
    }

    /// The pass is causal at tolerance zero on a clip that **plants contacts**, so the contact
    /// locks and the IK re-solve are inside the gate rather than inert: `clip`'s random poses
    /// never touch the ground. `tests/causality.rs` runs the whole factory matrix on that clip;
    /// this is the one that exercises the stateful half of the pass.
    #[test]
    fn the_post_pass_is_causal_with_contacts_in_the_clip() {
        let rig = Rig::canonical();
        let frames = planted_clip(&rig, 12);
        for s in [0.0, 1.0] {
            let style = Style {
                s,
                squash_stretch: true,
                ..Style::default()
            };
            let report = check(
                &|| default_stages(&session_options(), &Rig::canonical()),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions {
                    // Early, mid and late, rather than every frame: a planted clip pays for an
                    // IK re-solve per frame, and the gate reruns the whole clip per
                    // perturbation.
                    perturb_at: vec![2, 6, 11],
                    ..CausalityOptions::default()
                },
            );
            assert_eq!(CausalityOptions::default().tolerance, 0.0);
            assert!(report.comparisons > 0, "nothing was compared");
            report.assert_holds();
        }
    }

    /// Transfer jobs' determinism is asserted elsewhere; this is the stage's own: the same
    /// frames onto the same character twice are bit-identical, warm start and all.
    #[test]
    fn retargeting_the_same_frames_onto_a_character_twice_is_bit_identical() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let hot = Style {
            s: 1.0,
            squash_stretch: true,
            ..Style::default()
        };
        let factory = stages_retargeting_onto(scaled_target("tall", 1.4));
        let a = retargeted(&mut factory(&session_options(), &rig), &frames, &hot);
        let b = retargeted(&mut factory(&session_options(), &rig), &frames, &hot);
        assert_eq!(a, b);
    }

    /// The causality gate over the retargeting factory, at tolerance zero. `tests/causality.rs`
    /// runs the same factory through the full configuration matrix; this is the stage-level
    /// check, and it is the claim that matters for Live: the analytic IK looks at this frame and
    /// its own previous output, never ahead.
    #[test]
    fn the_retargeting_factory_is_causal() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 16);
        let factory = stages_retargeting_onto(scaled_target("tall", 1.4));
        for s in [0.0, 1.0] {
            let style = Style {
                s,
                squash_stretch: true,
                ..Style::default()
            };
            let report = check(
                &|| factory(&session_options(), &Rig::canonical()),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions::default(),
            );
            assert_eq!(CausalityOptions::default().tolerance, 0.0);
            assert!(report.comparisons > 0, "nothing was compared");
            report.assert_holds();
        }
    }

    #[test]
    fn a_rest_pose_survives_the_retarget_stage() {
        let rig = Rig::canonical();
        let mut stage = RetargetStage::canonical(Mode::Live).expect("canonical target");
        let rest = rest_pose(&rig);
        let frame = PoseFrame {
            track_id: 1,
            frame_index: 0,
            timestamp: 0.0,
            skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
            face_set: None,
            pose: rest.clone(),
            confidence: vec![],
            contacts: vec![],
        };
        let out = stage.retarget(frame);
        for (i, j) in rig.joints.iter().enumerate() {
            let d = out.pose.rotations[i].angle_to(rest.rotations[i]);
            assert!(d < 1e-3, "{} drifted {d}", j.name);
        }
    }

    // ----------------------------------------------------------------------------------------
    // `DMN-14`: the camera geometry on the message
    // ----------------------------------------------------------------------------------------

    /// A client's own scene camera, as `CORE-6` carries it: in front of the subject at chest
    /// height, looking back at it, 50 mm on full frame. Nothing resolves it — it is geometry,
    /// not a name — which is the whole point: no capture calibration holds a scene camera.
    fn scene_view() -> CameraView {
        CameraView {
            position: [0.0, 1.3, 4.0],
            target: [0.0, 1.3, 0.0],
            focal_length_mm: 50.0,
            sensor_width_mm: 36.0,
        }
    }

    fn described_style(view: Option<CameraView>, camera: Option<&str>) -> Style {
        Style {
            s: 1.0,
            camera: camera.map(str::to_owned),
            view,
            ..Style::default()
        }
    }

    /// `DMN-14`'s own criterion: a session that pushed **no calibration at all** stages, because
    /// the geometry came with the style. This is the case `DMN-6` left inert — the Blender
    /// addon's scene camera — and the reason `CORE-6` exists.
    #[test]
    fn a_session_carrying_only_camera_geometry_stages() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let staged = mapped(
            &mut styled_mapper(&rig, None),
            &frames,
            &described_style(Some(scene_view()), None),
        );
        let abstained = mapped(
            &mut styled_mapper(&rig, None),
            &frames,
            &described_style(None, None),
        );
        assert_eq!(staged.len(), abstained.len());
        assert_ne!(
            staged, abstained,
            "the geometry must make the staging operator fire with no calibration anywhere"
        );
    }

    /// Both present: the geometry is the more specific answer and wins, and the name is then
    /// only the name to show a user. Asserted against a calibration that really does resolve
    /// that name to a *different* camera, so the preference is measured rather than asserted on
    /// a lookup that would have failed anyway.
    #[test]
    fn the_geometry_wins_over_a_name_pointing_at_a_different_camera() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let calibration = front_calibration();
        // A view that is nothing like `front_calibration`'s camera: off to the side, wider lens.
        let side = CameraView {
            position: [4.0, 1.3, 0.0],
            target: [0.0, 1.0, 0.0],
            focal_length_mm: 24.0,
            ..scene_view()
        };

        let both = mapped(
            &mut styled_mapper(&rig, Some(&calibration)),
            &frames,
            &described_style(Some(side), Some("front")),
        );
        let geometry_only = mapped(
            &mut styled_mapper(&rig, None),
            &frames,
            &described_style(Some(side), None),
        );
        let name_only = mapped(
            &mut styled_mapper(&rig, Some(&calibration)),
            &frames,
            &described_style(None, Some("front")),
        );
        assert_eq!(
            both, geometry_only,
            "the message's geometry must be what is staged for"
        );
        assert_ne!(
            name_only, geometry_only,
            "the baseline must not be vacuous: the two cameras must differ"
        );
    }

    /// Geometry that is not a view is an abstention, not a guess: `mocap-style`'s `Camera` would
    /// answer `+Z` for a camera whose position and target coincide, and a non-positive focal
    /// length is not a field of view (`CameraView::horizontal_fov` says so once, for everyone).
    #[test]
    fn geometry_that_is_not_a_view_abstains_rather_than_guessing() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 8);
        let none = mapped(
            &mut styled_mapper(&rig, None),
            &frames,
            &described_style(None, None),
        );
        for bad in [
            CameraView {
                focal_length_mm: 0.0,
                ..scene_view()
            },
            CameraView {
                sensor_width_mm: 0.0,
                ..scene_view()
            },
            CameraView {
                target: scene_view().position,
                ..scene_view()
            },
            CameraView {
                position: [f32::NAN, 0.0, 0.0],
                ..scene_view()
            },
        ] {
            let out = mapped(
                &mut styled_mapper(&rig, None),
                &frames,
                &described_style(Some(bad), None),
            );
            assert_eq!(out, none, "{bad:?} is not a view");
        }
    }

    #[test]
    fn camera_geometry_does_not_disturb_the_s_zero_path() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let cold = Style {
            view: Some(scene_view()),
            ..Style::default()
        };
        assert_eq!(cold.s, 0.0);
        let mut plain = unstyled(&rig);
        let mut staged = styled_mapper(&rig, None);
        for frame in &frames {
            // Bitwise: the staging search runs on the described camera and must write nothing.
            assert_eq!(plain.map(frame, &cold), staged.map(frame, &cold));
        }
    }

    #[test]
    fn the_styled_mapper_is_causal_with_described_geometry() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 16);
        let report = check(
            &|| styled(&Rig::canonical()),
            &frames,
            &described_style(Some(scene_view()), None),
            &nudge_body(0.05),
            &CausalityOptions::default(),
        );
        assert_eq!(CausalityOptions::default().tolerance, 0.0);
        assert!(report.comparisons > 0, "nothing was compared");
        report.assert_holds();
    }

    // ----------------------------------------------------------------------------------------
    // `DMN-12`: the character the *session* names
    // ----------------------------------------------------------------------------------------

    /// The same character `scaled_target` builds, as the description a client sends: the
    /// canonical bone list at `scale`, under its own name. A description and not an armature,
    /// which is `IO-6`'s bound and not this item's.
    fn described_character(name: &str, scale: f32) -> mocap_core::protocol::TargetCharacter {
        mocap_core::protocol::TargetCharacter {
            proportions: mocap_core::protocol::TargetProportions {
                scale,
                group: Default::default(),
            },
            ..mocap_core::protocol::TargetCharacter::new(name)
        }
    }

    fn with_target(desc: Option<mocap_core::protocol::TargetCharacter>) -> SessionOptions {
        SessionOptions {
            target: desc.map(Into::into),
            ..session_options()
        }
    }

    /// The resolution order, all three rungs in one test: the session's own character first, the
    /// daemon's factory next, `Identity` last.
    #[test]
    fn a_session_resolves_its_own_character_before_the_daemons() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 8);
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };
        let daemon = stages_retargeting_onto(scaled_target("daemons", 1.4));
        let run = |mut stages: Stages| {
            retargeted(&mut stages, &frames, &hot)
                .into_iter()
                .map(|p| p.skeleton_id)
                .collect::<Vec<_>>()
        };

        // 1. The session's own character, over a daemon that was given a different one.
        let own = stages_for(
            &with_target(Some(described_character("sessions", 1.2))),
            &rig,
            daemon.as_ref(),
        )
        .expect("a scaled canonical conforms");
        assert!(run(own).iter().all(|id| id == "sessions"));

        // 2. No character on the session: the daemon's.
        let fell_back = stages_for(&with_target(None), &rig, daemon.as_ref()).expect("no target");
        assert!(run(fell_back).iter().all(|id| id == "daemons"));

        // 3. Neither: the canonical rig, which is what the default factory is.
        let identity = stages_for(&with_target(None), &rig, &default_stages).expect("no target");
        assert!(
            run(identity)
                .iter()
                .all(|id| id == mocap_core::topology::CANONICAL_BODY)
        );
    }

    /// A character that cannot be driven is **refused**, and the refusal is the conformance
    /// report itself — the pattern `CLI-3` established. Nothing is built: the caller gets an
    /// error rather than a session whose stages are half configured.
    #[test]
    fn a_non_conformant_character_is_refused_with_the_conformance_report() {
        let rig = Rig::canonical();
        let mut desc = described_character("broken", 1.0);
        desc.drop.push("forearm_l".into());
        let Err(err) = stages_for(&with_target(Some(desc)), &rig, &default_stages) else {
            panic!("a missing forearm cannot conform")
        };
        let message = err.to_string();
        assert!(message.contains("not conformant"), "{message}");
        assert!(message.contains("forearm_l"), "{message}");
        assert!(
            matches!(err, mocap_retarget::RetargetError::NotConformant { .. }),
            "{err:?}"
        );

        // And a description this build does not understand is refused before any of that.
        let future = mocap_core::protocol::TargetCharacter {
            schema: mocap_core::protocol::TARGET_SCHEMA + 1,
            ..described_character("later", 1.0)
        };
        assert!(stages_for(&with_target(Some(future)), &rig, &default_stages).is_err());
    }

    /// The description a client sends and the one a bake reads build the same character, which
    /// is what makes `SessionOptions::target` worth having: at `s = 0` a session-supplied target
    /// is **bitwise** the same poses as the daemon-supplied one for the same character.
    #[test]
    fn a_session_supplied_character_is_bitwise_the_daemon_supplied_one() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 12);
        let cold = Style::default();
        assert_eq!(cold.s, 0.0);
        let mut from_session = stages_for(
            &with_target(Some(described_character("tall", 1.4))),
            &rig,
            &default_stages,
        )
        .expect("conforms");
        let mut from_daemon =
            stages_retargeting_onto(scaled_target("tall", 1.4))(&with_target(None), &rig);
        assert_eq!(
            retargeted(&mut from_session, &frames, &cold),
            retargeted(&mut from_daemon, &frames, &cold),
            "one description, one character"
        );
    }

    /// The gate over the factory a *session-supplied* character produces, at tolerance zero.
    /// `tests/causality.rs` runs it through the whole configuration matrix; this is the
    /// stage-level check, and the companion assertion above is what keeps it from passing for a
    /// factory that quietly stayed canonical.
    #[test]
    fn a_session_supplied_character_is_causal() {
        let rig = Rig::canonical();
        let frames = clip(&rig, 16);
        let opts = with_target(Some(described_character("tall", 1.4)));
        for s in [0.0, 1.0] {
            let style = Style {
                s,
                squash_stretch: true,
                ..Style::default()
            };
            let report = check(
                &|| stages_for(&opts, &Rig::canonical(), &default_stages).expect("conforms"),
                &frames,
                &style,
                &nudge_body(0.05),
                &CausalityOptions::default(),
            );
            assert_eq!(CausalityOptions::default().tolerance, 0.0);
            assert!(report.comparisons > 0, "nothing was compared");
            report.assert_holds();
        }
    }

    /// `CORE-11`: the skeleton a session's poses are in is the one `DescribeRig` describes — the
    /// session's character when it named one, the daemon's rig when it did not.
    ///
    /// The toe-less case `RIG-5` named is here as a bone count, because that is the number a
    /// client must not hard-code: 53, from the same rig that is otherwise 55.
    #[test]
    fn a_sessions_rig_is_its_own_character_when_it_named_one() {
        let rig = Rig::canonical();
        let mut desc = described_character("toeless_client", 1.0);
        desc.drop = vec!["toe_l".into(), "toe_r".into()];
        desc.names.insert("pelvis".to_string(), "Hips".to_string());

        let own =
            session_rig(&with_target(Some(desc)), &rig).expect("a toe-less canonical conforms");
        assert_eq!(own.name, "toeless_client");
        assert_eq!(own.len(), 53, "55 less both toes, and not a constant");
        assert_eq!(own.joints[0].name, "Hips", "the character's own spelling");
        assert_eq!(own.joints[0].group, mocap_rig::rig::Group::Torso);
        assert!(!own.joints.iter().any(|j| j.name.starts_with("toe_")));

        // No character named: the rig the poses stay in, which is the daemon's.
        let plain = session_rig(&with_target(None), &rig).expect("no target");
        assert_eq!(plain.name, rig.name);
        assert_eq!(plain.len(), rig.len());

        // The refusal is the conformance report, as the stages' is — the same build, so a
        // session that exists cannot be described into an error.
        let mut broken = described_character("broken", 1.0);
        broken.drop.push("forearm_l".into());
        assert!(session_rig(&with_target(Some(broken)), &rig).is_err());
    }

    /// `DMN-15`: the cost figure the IK re-apply is excluded on, re-measured.
    ///
    /// `DMN-11` measured one `solver::WholeBody` solve per contact-carrying frame at 415 ms in a
    /// **debug** build, and that figure is what excludes the step from Live. A debug figure cannot
    /// decide a per-frame budget, so this measures in one process and prints the build it ran in,
    /// so the number can never again be read without knowing which build produced it.
    ///
    /// Two fixtures, because the cost depends on whether the solve is *reachable*. Both plant all
    /// four contacts for the whole clip, which is what makes the step run on every frame:
    ///
    /// - **standing**: the root does not move, so the locks stay where the feet are and the tasks
    ///   are satisfied at the warm start. This is the honest per-frame cost of the step.
    /// - **walking-off-its-locks**: the root translates 4 mm a frame while no contact ever lifts,
    ///   so `relock` holds the feet at frame 0 and the task becomes unreachable. This is not a
    ///   cost case but a divergence case, and it is measured here so the two are not confused.
    ///
    /// Ignored because it is a measurement, not an assertion: run it as
    /// `cargo test --release -p mocap-daemon -- --ignored --nocapture post_cost`.
    #[test]
    #[ignore = "measurement; run with --release --ignored --nocapture"]
    fn post_cost_of_the_ik_re_apply() {
        use std::time::Instant;

        fn stats(mut v: Vec<f64>) -> (f64, f64, f64) {
            v.sort_by(|a, b| a.partial_cmp(b).expect("no NaN in a duration"));
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            (v[v.len() / 2], v[(v.len() * 95) / 100], mean)
        }

        const WARMUP: usize = 10;
        const FRAMES: u64 = 110;

        let rig = Rig::canonical();
        let hot = Style {
            s: 1.0,
            ..Style::default()
        };

        // The same clip as `planted_clip`, with the per-frame root translation as a parameter and
        // an optional hop: `lift` metres of root height on a 20-frame cycle, which carries the
        // feet above `mocap_core::pose::CONTACT_RELEASE_HEIGHT` so the locks actually release.
        let clip = |drift: f32, lift: f32| -> Vec<Frame> {
            let rest = rest_pose(&rig);
            (0..FRAMES)
                .map(|i| {
                    let mut p = rest.clone();
                    p.root_position[0] += drift * i as f32;
                    if lift > 0.0 {
                        let phase = (i % 20) as f32 / 20.0;
                        p.root_position[1] += lift * (std::f32::consts::TAU * phase).sin().max(0.0);
                    }
                    let mut f = Frame::new("cost", i, i as f64 / 30.0);
                    let mut subject = mocap_core::stream::Subject::new(1);
                    subject.body = Some(observe(&rig, &p, true));
                    f.subjects.push(subject);
                    f
                })
                .collect()
        };

        struct Run {
            p50: f64,
            p95: f64,
            mean: f64,
            iterations: f64,
            strict_max: f32,
            skate_before: f32,
            skate: f32,
            /// Frames whose solve `DMN-17`'s bound refused, leaving the pose as it was.
            refused: usize,
        }

        let measure = |frames: &[Frame], opts: PostOptions| -> Run {
            let mut m =
                PostMapper::with_options(CanonicalMapper::new(rig.clone()), rig.clone(), opts);
            let mut per_frame = Vec::with_capacity(frames.len());
            let (mut iters, mut strict, mut before, mut after) = (0usize, 0.0f32, 0.0f32, 0.0f32);
            let mut refused = 0usize;
            for (i, f) in frames.iter().enumerate() {
                let t = Instant::now();
                let out = m.map(f, &hot);
                let dt = t.elapsed().as_secs_f64() * 1e3;
                assert_eq!(out.len(), 1, "one subject per frame");
                if i >= WARMUP {
                    per_frame.push(dt);
                }
                let r = m.report(1).expect("the track has been processed");
                iters += r.solve.iterations;
                strict = strict.max(r.solve.strict_max);
                before = before.max(r.skate_before);
                after = after.max(r.skate);
                refused += usize::from(r.solve_refused);
            }
            let (p50, p95, mean) = stats(per_frame);
            Run {
                p50,
                p95,
                mean,
                iterations: iters as f64 / frames.len() as f64,
                strict_max: strict,
                skate_before: before,
                skate: after,
                refused,
            }
        };

        let shipped = session_post_options(Mode::Live);
        assert!(!shipped.reapply_ik, "the shipped Live profile excludes it");
        let with_step = PostOptions {
            reapply_ik: true,
            lock_contacts: true,
            ..shipped.clone()
        };
        // The step without the lock: the contacts stay the solver's own, so the task is always
        // reachable and the cost is the solve's alone.
        let unlocked = PostOptions {
            lock_contacts: false,
            ..with_step.clone()
        };

        let build = if cfg!(debug_assertions) {
            "debug (debug_assertions on)"
        } else {
            "release (debug_assertions off)"
        };
        println!("DMN-15 post-pass cost, {build}");
        println!(
            "  {} frames measured after {WARMUP} warm-up; budget 33.333 ms at 30 Hz, 16.667 ms at 60 Hz",
            FRAMES as usize - WARMUP
        );
        for (name, drift, lift) in [
            ("standing", 0.0, 0.0),
            ("walking-off-its-locks", 0.004, 0.0),
            ("hopping (locks release)", 0.004, 0.12),
        ] {
            let frames = clip(drift, lift);
            println!("  fixture {name} (root drift {drift} m/frame, hop {lift} m):");
            for (what, opts) in [
                ("shipped (step off)", shipped.clone()),
                ("step on, locked", with_step.clone()),
                ("step on, unlocked", unlocked.clone()),
            ] {
                let r = measure(&frames, opts);
                println!(
                    "    {what:<18} p50 {:8.3} ms  p95 {:8.3} ms  mean {:8.3} ms  iters/frame {:6.1}  strict_max {:9.3e} m  skate {:9.3e} -> {:9.3e} m  refused {:3}",
                    r.p50,
                    r.p95,
                    r.mean,
                    r.iterations,
                    r.strict_max,
                    r.skate_before,
                    r.skate,
                    r.refused
                );
            }
        }
    }
}
