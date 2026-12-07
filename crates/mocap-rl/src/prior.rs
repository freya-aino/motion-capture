//! The learned plausibility term: a VQVAE over windows of joint rotations, wired into the
//! reward behind a flag.
//!
//! **This is wiring, not a motion prior.** The only reference motions in this repository are
//! [`crate::clips`]' procedural trajectories — a few sines, a smoothstep and a parabola
//! resolved onto the rig — so a prior trained here learns *the generator*, not human motion.
//! A window drawn from a clip the prior was trained on scores well because the clip is
//! analytic and the prior has fitted the analysis. Nothing in this module measures
//! plausibility in the sense the SPEC's "adversarial motion prior" means, and no number it
//! produces is a statement about whether motion looks human. What it does establish is that
//! the seam works end to end: `NN-1`'s [`Vqvae`] trains on this crate's own windows, the
//! reward reads its reconstruction error as a ninth error term, and the term falls as the
//! prior learns.
//!
//! **Why the reconstruction error and not the codebook distance.** Both are available —
//! [`Vqvae::reconstruct_flat`] gives the window back and [`Vqvae::encode_flat`] gives the
//! chosen entry — and the reconstruction error is the one that means something about the
//! *window*. The codebook distance `|z_e - z_q|` measures how well the quantiser fits its own
//! encoder: it is large for every window when the codebook is young or has collapsed, and
//! small for every window once the entries have spread, whether or not the decoder can
//! reproduce anything. The reconstruction error is in the data's own unit, is zero exactly
//! when the prior can reproduce the window, and keeps ranking windows when the codebook is in
//! a bad state. It is also the term `VqvaeTrainer` reports, so the error the reward charges
//! for and the loss the prior was trained on are the same quantity rather than two
//! correlated ones.
//!
//! **The flag is two values, and both have to be set.** The environment holds
//! `Option<MotionPrior>` ([`crate::env::TrackingEnv::set_prior`]) and
//! [`crate::reward::RewardWeights::prior`] holds the weight, which is `0.0` by default. With
//! no prior the term is exactly `0.0` and with weight `0.0` it costs nothing in the total, so
//! a run that has not asked for the prior is bit-for-bit the run it was before this module
//! existed.

use crate::RlError;
use crate::clips::Clip;
use mocap_core::math::Quat;
use mocap_core::pose::Pose;
use mocap_data::rng::Rng;
use mocap_nn::backend::DeviceKind;
use mocap_nn::vqvae::{Vqvae, VqvaeConfig, VqvaeMetrics, VqvaeTrainConfig, VqvaeTrainer};
use mocap_physics::{Body, BodyState};

/// Frames in one prior window, and the default for [`PriorLayout::canonical`].
///
/// Four, which is [`crate::obs::ObsLayout`]'s canonical intent window: the prior judges as
/// much motion as the observation carries, so the two sides talk about the same horizon.
pub const PRIOR_FRAMES: usize = 4;

/// What one prior window is made of: `frames` frames of every actuated joint's rotation.
///
/// Rotations only, and in the observation's own parameterisation (four quaternion components,
/// never the swing/twist triple — see [`crate::obs`]). Positions are a function of the
/// rotations through the rig, so a prior given both would be given the same information
/// twice; the root is deliberately out, because [`mocap_physics::KinematicBackend`]
/// integrates it ballistically and no action touches it, so its trajectory is a property of
/// the backend rather than of the motion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PriorLayout {
    pub frames: usize,
    /// Actuated joints, as in [`Body::joints`].
    pub joints: usize,
}

impl PriorLayout {
    /// [`PRIOR_FRAMES`] frames of `body`'s actuated joints.
    pub fn canonical(body: &Body) -> PriorLayout {
        PriorLayout {
            frames: PRIOR_FRAMES,
            joints: body.joints.len(),
        }
    }

    /// Values in one frame: four per actuated joint.
    pub fn width(&self) -> usize {
        4 * self.joints
    }

    /// Values in one window.
    pub fn window(&self) -> usize {
        self.frames * self.width()
    }

    /// The [`Vqvae`] shape this layout asks for: `entries` codes over two `hidden`-wide
    /// layers, with `mocap_nn::vqvae::DEFAULT_LATENT` of latent.
    pub fn vqvae(&self, entries: usize, hidden: usize) -> VqvaeConfig {
        VqvaeConfig::new(self.frames, self.width(), entries, hidden)
    }

    /// Writes one frame of a [`Pose`] into `out`, which must be [`width`](Self::width) long.
    ///
    /// # Panics
    /// If `out` is not exactly one frame wide.
    pub fn encode_pose(&self, body: &Body, pose: &Pose, out: &mut [f32]) {
        assert_eq!(out.len(), self.width(), "one frame of a prior window");
        for (k, a) in body.joints.iter().enumerate() {
            let q = pose
                .rotations
                .get(a.joint)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            out[4 * k..4 * k + 4].copy_from_slice(&q.0);
        }
    }

    /// The same for a simulated state, so the window the reward charges for and the windows
    /// the prior was trained on are built by one function of one layout.
    ///
    /// # Panics
    /// If `out` is not exactly one frame wide.
    pub fn encode_state(&self, body: &Body, state: &BodyState, out: &mut [f32]) {
        assert_eq!(out.len(), self.width(), "one frame of a prior window");
        for (k, a) in body.joints.iter().enumerate() {
            let q = state
                .rotations
                .get(a.joint)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            out[4 * k..4 * k + 4].copy_from_slice(&q.0);
        }
    }
}

/// Every window of `clip`, flat and row-major: `clip.len() - frames + 1` of them, one per
/// start frame. A clip shorter than the window yields nothing.
pub fn clip_windows(body: &Body, clip: &Clip, layout: &PriorLayout) -> Vec<f32> {
    if clip.len() < layout.frames {
        return Vec::new();
    }
    let width = layout.width();
    let count = clip.len() - layout.frames + 1;
    let mut out = vec![0.0f32; count * layout.window()];
    for start in 0..count {
        for f in 0..layout.frames {
            let at = start * layout.window() + f * width;
            layout.encode_pose(body, clip.pose(start + f), &mut out[at..at + width]);
        }
    }
    out
}

/// How a prior is trained on this crate's clips.
#[derive(Clone, Copy, Debug)]
pub struct PriorTrainConfig {
    /// Optimiser steps.
    pub steps: usize,
    /// Windows per step, drawn with replacement from the pooled clip windows.
    pub batch: usize,
    /// Codebook entries.
    pub entries: usize,
    /// Width of both hidden layers of the encoder and the decoder.
    pub hidden: usize,
    pub lr: f64,
    /// Seeds the weights, the codebook restarts and the batch draw.
    pub seed: u64,
}

impl Default for PriorTrainConfig {
    /// Deliberately small: a few hundred steps on a CPU inside a test is all this repository
    /// can honestly run, which is the same bound `mocap-nn`'s own prior test lives under.
    fn default() -> PriorTrainConfig {
        PriorTrainConfig {
            steps: 200,
            batch: 16,
            entries: 32,
            hidden: 64,
            lr: 3e-3,
            seed: 0,
        }
    }
}

/// A trained (or untrained) prior, and the plausibility signal the reward reads off it.
pub struct MotionPrior {
    trainer: VqvaeTrainer,
    layout: PriorLayout,
}

impl MotionPrior {
    /// An untrained prior of `layout`'s shape: what the "before" of a decrease is measured
    /// against.
    pub fn untrained(layout: PriorLayout, cfg: &PriorTrainConfig) -> Result<MotionPrior, RlError> {
        let trainer = VqvaeTrainer::new(
            layout.vqvae(cfg.entries, cfg.hidden),
            VqvaeTrainConfig {
                lr: cfg.lr,
                seed: cfg.seed,
                ..VqvaeTrainConfig::default()
            },
            DeviceKind::Cpu,
        )?;
        Ok(MotionPrior { trainer, layout })
    }

    /// Trains a prior on the windows of `clips`.
    ///
    /// The windows of every clip are pooled and drawn from with replacement, so a short clip
    /// is not drowned by a long one in the first few steps and the draw is reproducible from
    /// `cfg.seed`. Returns the prior and one [`VqvaeMetrics`] per step, which is where the
    /// decrease is read off.
    pub fn train(
        body: &Body,
        clips: &[Clip],
        layout: PriorLayout,
        cfg: &PriorTrainConfig,
    ) -> Result<(MotionPrior, Vec<VqvaeMetrics>), RlError> {
        let mut pool = Vec::new();
        for clip in clips {
            pool.extend(clip_windows(body, clip, &layout));
        }
        let window = layout.window();
        if pool.is_empty() || !pool.len().is_multiple_of(window) {
            return Err(RlError::Invalid {
                what: "prior training set",
                why: format!(
                    "{} clips yielded {} values, which is not a whole number of {}-frame windows",
                    clips.len(),
                    pool.len(),
                    layout.frames
                ),
            });
        }
        let count = pool.len() / window;
        let mut prior = MotionPrior::untrained(layout, cfg)?;
        let mut rng = Rng::from_parts(&[cfg.seed, 0x9A17]);
        let mut batch = vec![0.0f32; cfg.batch.max(1) * window];
        let mut log = Vec::with_capacity(cfg.steps);
        for _ in 0..cfg.steps {
            for b in 0..cfg.batch.max(1) {
                let pick = rng.below(count);
                batch[b * window..(b + 1) * window]
                    .copy_from_slice(&pool[pick * window..(pick + 1) * window]);
            }
            log.push(prior.trainer.step(&batch)?);
        }
        Ok((prior, log))
    }

    pub fn layout(&self) -> PriorLayout {
        self.layout
    }

    /// The model, for inspection and for the latent slot.
    pub fn model(&self) -> &Vqvae {
        self.trainer.model()
    }

    /// Codebook entries this prior has ever used. One means the quantiser has collapsed.
    pub fn codes_used(&self) -> usize {
        self.trainer.codes_used()
    }

    /// The plausibility error of one window: the mean squared difference between the window
    /// and the prior's reconstruction of it, in the data's own (quaternion-component) unit.
    ///
    /// Zero exactly when the prior reproduces the window. This is the ninth error of
    /// [`crate::reward::RewardTerms`], and like every other one of them it is an error rather
    /// than a score, so the reward's one exponential per term applies unchanged.
    ///
    /// # Panics
    /// If `window` is not [`PriorLayout::window`] values long.
    pub fn plausibility(&self, window: &[f32]) -> f32 {
        let back = self.model().reconstruct_flat(window);
        let n = window.len().max(1) as f32;
        window
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / n
    }

    /// The quantised latent of one window, which is what would fill the observation's latent
    /// slot. [`mocap_nn::vqvae::DEFAULT_LATENT`] values, the width the slot already reserves,
    /// so using it is not a layout change.
    ///
    /// # Panics
    /// If `window` is not [`PriorLayout::window`] values long.
    pub fn latent(&self, window: &[f32]) -> Vec<f32> {
        self.model().encode_flat(window)
    }
}

impl std::fmt::Debug for MotionPrior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MotionPrior")
            .field("layout", &self.layout)
            .field("codes_used", &self.codes_used())
            .finish()
    }
}

/// A rolling window of the frames a body has just been in, per environment.
///
/// The prior judges a window and a control step produces a frame, so something has to
/// remember the last few. This is that: `frames` frames of [`PriorLayout::width`], the newest
/// last, filled with the reset state at the start of an episode so the first steps of an
/// episode are judged against a window that exists rather than against zeros.
#[derive(Clone, Debug)]
pub struct WindowBuffer {
    layout: PriorLayout,
    values: Vec<f32>,
}

impl WindowBuffer {
    pub fn new(layout: PriorLayout) -> WindowBuffer {
        WindowBuffer {
            values: vec![0.0; layout.window()],
            layout,
        }
    }

    /// Fills every frame with `state`: a fresh episode has no history, and the honest
    /// stand-in for one is a body that has been standing still.
    pub fn fill(&mut self, body: &Body, state: &BodyState) {
        let width = self.layout.width();
        self.layout
            .encode_state(body, state, &mut self.values[..width]);
        for f in 1..self.layout.frames {
            let (head, tail) = self.values.split_at_mut(f * width);
            tail[..width].copy_from_slice(&head[..width]);
        }
    }

    /// Drops the oldest frame and appends `state`.
    pub fn push(&mut self, body: &Body, state: &BodyState) {
        let width = self.layout.width();
        self.values.rotate_left(width);
        let at = self.values.len() - width;
        self.layout
            .encode_state(body, state, &mut self.values[at..]);
    }

    /// The window, oldest frame first.
    pub fn window(&self) -> &[f32] {
        &self.values
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::{crouch, stand, step_in_place, turn, walk};
    use mocap_rig::testutil::{Lcg, random_pose};

    /// The clips a prior here can be trained on: procedural, and that is the whole caveat.
    fn training_clips(body: &Body) -> Vec<Clip> {
        vec![
            walk(body, 2, 0.4),
            step_in_place(body, 2),
            crouch(body, 2, 0.1),
        ]
    }

    fn small() -> PriorTrainConfig {
        PriorTrainConfig {
            steps: 150,
            batch: 16,
            ..PriorTrainConfig::default()
        }
    }

    #[test]
    fn a_window_is_the_actuated_joints_rotations_frame_by_frame() {
        let body = Body::canonical();
        let layout = PriorLayout::canonical(&body);
        assert_eq!(layout.frames, 4);
        assert_eq!(layout.joints, 51);
        assert_eq!(layout.width(), 204);
        assert_eq!(layout.window(), 816);
        let clip = walk(&body, 1, 0.4);
        let windows = clip_windows(&body, &clip, &layout);
        assert_eq!(windows.len(), (clip.len() - 3) * layout.window());
        // The first window's first frame is the clip's first pose, component for component.
        let pose = clip.pose(0);
        for (k, a) in body.joints.iter().enumerate() {
            assert_eq!(
                &windows[4 * k..4 * k + 4],
                &pose.rotations[a.joint].0,
                "{}",
                body.rig.joints[a.joint].name
            );
        }
        // A clip shorter than the window yields nothing rather than a partial window.
        assert!(clip_windows(&body, &stand(&body, 2), &layout).is_empty());
    }

    #[test]
    fn a_window_buffer_starts_full_of_the_reset_state_and_then_rolls() {
        let body = Body::canonical();
        let layout = PriorLayout::canonical(&body);
        let mut buf = WindowBuffer::new(layout);
        let rest = BodyState::rest(&body);
        buf.fill(&body, &rest);
        let width = layout.width();
        for f in 1..layout.frames {
            assert_eq!(
                &buf.window()[..width],
                &buf.window()[f * width..(f + 1) * width],
                "frame {f} of a fresh window is not the reset state"
            );
        }
        let mut rng = Lcg(29);
        let moved = BodyState::from_pose(&body, &random_pose(&body.rig, &mut rng, 0.5));
        buf.push(&body, &moved);
        // The newest frame is the pushed state and the oldest is gone.
        let last = buf.window().len() - width;
        let mut want = vec![0.0f32; width];
        layout.encode_state(&body, &moved, &mut want);
        assert_eq!(&buf.window()[last..], &want[..]);
        assert_eq!(&buf.window()[..width], &buf.window()[width..2 * width]);
    }

    /// `RL-5`'s learned assertion: **a decrease**. 150 steps of Adam on batches of 16 windows
    /// drawn from three procedural clips, and the plausibility term the reward would charge
    /// falls against the same prior before training.
    ///
    /// Measured on the canonical body, seed 0: the training loss' reconstruction term falls
    /// from **0.6765 to 0.0003**, and on a window from the middle of a held-out clip (`turn`,
    /// which is in no training set here) the plausibility term falls from **0.7199 to
    /// 0.0001**. Those are numbers about this wiring and not about motion: every clip is an
    /// analytic trajectory built from the same handful of sines on the same rig, so a clip the
    /// prior never saw is a different stretch of the same generator — which is exactly why it
    /// reconstructs as well as the training set does, and exactly why none of this is a
    /// motion prior.
    #[test]
    fn training_the_prior_on_procedural_clips_lowers_the_plausibility_term() {
        let body = Body::canonical();
        let layout = PriorLayout::canonical(&body);
        let cfg = small();
        let clips = training_clips(&body);
        let before = MotionPrior::untrained(layout, &cfg).expect("an untrained prior");
        let (after, log) = MotionPrior::train(&body, &clips, layout, &cfg).expect("trains");
        assert_eq!(log.len(), cfg.steps);

        let first = log[0].reconstruction;
        let last = log[cfg.steps - 1].reconstruction;
        println!("prior reconstruction loss: {first:.4} -> {last:.4}");
        assert!(
            last < 0.5 * first,
            "the prior did not learn its own training set: {first} to {last}"
        );
        assert!(after.codes_used() > 1, "the codebook collapsed to one code");

        // The reward's own term, on a clip the prior never saw — and a moving one, so the
        // window is not the rest pose every clip here passes through.
        let held_out = turn(&body, 1, 0.4);
        let all = clip_windows(&body, &held_out, &layout);
        // A window from the middle of the clip, where the body is actually turning: the
        // first window of any clip here starts near the rest pose, which is easy.
        let at = (all.len() / layout.window() / 2) * layout.window();
        let window = &all[at..at + layout.window()];
        let (cold, warm) = (before.plausibility(window), after.plausibility(window));
        println!("plausibility term on a held-out clip: {cold:.4} -> {warm:.4}");
        assert!(
            warm < 0.5 * cold,
            "the term did not fall on a held-out clip: {cold} to {warm}"
        );
        assert!(warm >= 0.0 && warm.is_finite());
    }

    /// The latent is the width the observation's slot already reserves, which is the reason
    /// adding the prior is not a layout change.
    #[test]
    fn the_priors_latent_is_the_width_the_observation_slot_reserves() {
        let body = Body::canonical();
        let layout = PriorLayout::canonical(&body);
        let prior = MotionPrior::untrained(layout, &small()).expect("a prior");
        let clip = walk(&body, 1, 0.4);
        let window = &clip_windows(&body, &clip, &layout)[..layout.window()];
        let latent = prior.latent(window);
        assert_eq!(latent.len(), mocap_nn::vqvae::DEFAULT_LATENT);
        assert_eq!(latent.len(), mocap_style::LATENT_DIMS);
        assert!(latent.iter().all(|v| v.is_finite()));
        assert!(format!("{prior:?}").contains("MotionPrior"));
    }

    #[test]
    fn a_training_set_with_no_window_in_it_is_refused() {
        let body = Body::canonical();
        let layout = PriorLayout::canonical(&body);
        let cfg = small();
        assert!(MotionPrior::train(&body, &[], layout, &cfg).is_err());
        assert!(MotionPrior::train(&body, &[stand(&body, 2)], layout, &cfg).is_err());
    }
}
