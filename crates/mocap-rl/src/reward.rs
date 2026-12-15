//! The reward: five tracking terms, three regularisers, and one scalar that joins them.
//!
//! Every term in [`RewardTerms`] is an **error**, non-negative, in its own natural unit, and
//! exactly `0` when there is nothing to complain about. [`RewardTerms::total`] turns the
//! errors into a reward with one exponential per term, `weight * exp(-error / scale)`, so the
//! total is bounded above by the weight sum, reaches it only on a perfect step, and is
//! strictly decreasing in every error. Nothing is clipped, so no error is ever "good enough".
//!
//! Confidence enters twice, on purpose. Per joint, inside [`evaluate`]: a joint whose target
//! the Perception Stream is unsure of contributes proportionally less to the tracking errors,
//! and a joint at confidence `0` contributes exactly nothing. Once more as a scalar, in
//! [`RewardTerms::total`]: it scales the tracking weights as a block, so a frame whose target
//! is worthless is dominated by the physical regularisers rather than by a tracking error
//! measured against noise.
//!
//! Style enters as **tolerance**, not as a term of its own. At temperature `s` each tracking
//! error gets a deadband of `s * style_tolerance * scale` subtracted from it, so a styled pass
//! is free to depart from the target by that much before it is charged for it. At `s = 0` the
//! deadband is exactly zero and the terms are bit-for-bit what they would be with no style at
//! all — which is what `s = 0` means everywhere in this workspace (`mocap-style`'s SPEC).
//!
//! The learned plausibility term is the ninth error, and it is the one [`evaluate`] does not
//! compute: a plausibility error is a property of a *window* of frames and this function sees
//! one step, so [`crate::env::TrackingEnv`] fills [`RewardTerms::prior`] from
//! [`crate::prior::MotionPrior`] before taking the total. With no prior wired it is exactly
//! `0`, and [`RewardWeights::prior`]'s weight is `0.0` by default, so a run that has not asked
//! for the prior is bit-for-bit the run it was before the term existed.
//!
//! What that term is **not** is a measure of whether motion looks human. The only clips here
//! are procedural, so a prior trained on them has learned the generator
//! ([`crate::prior`]); the term is wiring, and the SPEC's adversarial prior over a mocap
//! corpus is still missing.

use crate::action::PER_JOINT;
use mocap_core::math::{Quat, Vec3, distance, length, sub};
use mocap_core::pose::Pose;
use mocap_physics::state::denormalise;
use mocap_physics::{Body, BodyState, pd_torque};
use mocap_rig::kinematics::fk;
use mocap_style::StyleParams;

/// Bones whose world tail the `effector` term tracks: the hands, the feet, the toes and the
/// head. These are the parts a viewer notices and the ones the contact rewards act on.
pub const EFFECTOR_BONES: [&str; 7] = [
    "hand_l", "hand_r", "foot_l", "foot_r", "toe_l", "toe_r", "head",
];

/// The nine errors one control step is judged on. Each is zero when perfect.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RewardTerms {
    /// Confidence-weighted mean rotation error over the actuated joints, radians.
    pub rotation: f32,
    /// Confidence-weighted mean world head position error over the actuated joints, metres.
    pub position: f32,
    /// Confidence-weighted mean joint angular velocity error, rad/s.
    pub velocity: f32,
    /// Mean world position error over [`EFFECTOR_BONES`], metres.
    pub effector: f32,
    /// Root position error (m) plus root orientation error (rad).
    pub root: f32,
    /// Mean mechanical power proxy over the actuated joints, `|torque| * |omega|`, W.
    pub energy: f32,
    /// Mean absolute change of an action component since the previous step.
    pub action_rate: f32,
    /// Mean amount by which a joint exceeds its *soft* limit, radians.
    pub limit: f32,
    /// Learned plausibility error of the window the body has just produced: the motion
    /// prior's mean squared reconstruction error ([`crate::prior::MotionPrior::plausibility`]).
    /// `0` unless a prior is wired into the environment, because [`evaluate`] cannot compute
    /// it — it judges one step and the prior judges a window.
    pub prior: f32,
}

/// One term's weight and the error at which it has decayed by `1/e`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    pub weight: f32,
    /// Error scale in the term's own unit; must be positive.
    pub scale: f32,
}

impl Term {
    pub fn new(weight: f32, scale: f32) -> Term {
        Term { weight, scale }
    }

    /// `weight * exp(-error / scale)`: the weight at zero error, decaying monotonically.
    pub fn reward(&self, error: f32) -> f32 {
        if self.scale <= 0.0 || !self.scale.is_finite() || !error.is_finite() {
            return 0.0;
        }
        self.weight * (-error.max(0.0) / self.scale).exp()
    }
}

/// How the nine errors are weighted and scaled, plus the style tolerance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RewardWeights {
    pub rotation: Term,
    pub position: Term,
    pub velocity: Term,
    pub effector: Term,
    pub root: Term,
    pub energy: Term,
    pub action_rate: Term,
    pub limit: Term,
    /// The learned plausibility term. Weight `0.0` by default: this is the flag's other half,
    /// so wiring a prior into the environment and leaving this at zero costs nothing, and the
    /// term only enters a reward a caller has explicitly asked for it to enter.
    pub prior: Term,
    /// How many `scale`s of tracking error one unit of style temperature forgives. Zero makes
    /// style irrelevant to the reward.
    pub style_tolerance: f32,
}

impl Default for RewardWeights {
    /// A DeepMimic-shaped weighting: rotation dominates, the regularisers are small. These are
    /// a starting point, not tuned values — no corpus here could have tuned them.
    fn default() -> RewardWeights {
        RewardWeights {
            rotation: Term::new(0.5, 0.5),
            position: Term::new(0.1, 0.1),
            velocity: Term::new(0.05, 2.0),
            effector: Term::new(0.2, 0.1),
            root: Term::new(0.1, 0.2),
            energy: Term::new(0.02, 50.0),
            action_rate: Term::new(0.02, 0.2),
            limit: Term::new(0.01, 0.05),
            prior: Term::new(0.0, 0.05),
            style_tolerance: 0.5,
        }
    }
}

impl RewardWeights {
    /// The sum of every weight: the total a perfect step at full confidence earns.
    pub fn max_total(&self) -> f32 {
        self.tracking_weight() + self.regulariser_weight()
    }

    /// The weight the five tracking terms carry between them.
    pub fn tracking_weight(&self) -> f32 {
        self.rotation.weight
            + self.position.weight
            + self.velocity.weight
            + self.effector.weight
            + self.root.weight
    }

    /// The weight the physical regularisers and the learned plausibility term carry between
    /// them. The prior is in here rather than among the tracking terms because it is not
    /// measured against the target: a window can be implausible while tracking perfectly, and
    /// scaling it by the target's confidence would forgive it for a reason that has nothing
    /// to do with it.
    pub fn regulariser_weight(&self) -> f32 {
        self.energy.weight + self.action_rate.weight + self.limit.weight + self.prior.weight
    }
}

impl RewardTerms {
    /// The scalar reward: the tracking terms scaled as a block by `conf`, plus the
    /// regularisers at full weight.
    ///
    /// `conf` is the frame's overall target confidence, clamped into `[0, 1]`. At `conf = 1`
    /// and every error zero this is exactly [`RewardWeights::max_total`], and it is strictly
    /// decreasing in each error.
    pub fn total(&self, w: &RewardWeights, conf: f32) -> f32 {
        let conf = if conf.is_finite() {
            conf.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let tracking = w.rotation.reward(self.rotation)
            + w.position.reward(self.position)
            + w.velocity.reward(self.velocity)
            + w.effector.reward(self.effector)
            + w.root.reward(self.root);
        let regularisers = w.energy.reward(self.energy)
            + w.action_rate.reward(self.action_rate)
            + w.limit.reward(self.limit)
            + w.prior.reward(self.prior);
        conf * tracking + regularisers
    }

    /// Whether every term is finite.
    pub fn is_finite(&self) -> bool {
        [
            self.rotation,
            self.position,
            self.velocity,
            self.effector,
            self.root,
            self.energy,
            self.action_rate,
            self.limit,
            self.prior,
        ]
        .iter()
        .all(|v| v.is_finite())
    }
}

/// Everything one step's reward is computed from.
pub struct RewardInput<'a> {
    pub body: &'a Body,
    /// The simulated state after the step.
    pub state: &'a BodyState,
    /// The reference pose the state is judged against.
    pub target: &'a Pose,
    /// Reference angular velocity per *rig* joint, rad/s; empty means zero (a still target).
    pub target_velocity: &'a [Vec3],
    /// Per actuated joint, in `[0, 1]`; empty means full confidence.
    pub confidence: &'a [f32],
    /// The action just applied, flat and in the `[-1, 1]` box.
    pub action: &'a [f32],
    /// The action applied one step earlier; empty means "same as `action`", i.e. no rate cost.
    pub previous_action: &'a [f32],
    pub style: &'a StyleParams,
}

/// Rotation error between two rotations, radians.
///
/// `2 * asin` of the error quaternion's vector length, not [`Quat::angle_to`]: the latter is
/// `2 * acos` of an f32 dot product, whose derivative is unbounded at zero, so it cannot see a
/// difference below about 9e-4 rad — exactly the range a tracking reward lives in.
///
/// The equal case is short-circuited, and not as an optimisation. `q.inverse() * q` is the
/// identity only when `q` has norm exactly 1, so without it two *identical* rotations score a
/// few nanoradians apart and "perfect tracking is exactly zero" would be false by rounding.
pub fn rotation_error(a: Quat, b: Quat) -> f32 {
    let (a, b) = (a.normalized().canonical(), b.normalized().canonical());
    if a.0 == b.0 {
        return 0.0;
    }
    let d = (a.inverse() * b).normalized().canonical();
    2.0 * length(d.vector()).min(1.0).asin()
}

/// Eight of the nine errors of one control step; [`RewardTerms::prior`] is left at `0` for
/// the environment to fill, since a plausibility error is a property of a window.
pub fn evaluate(input: &RewardInput, weights: &RewardWeights) -> RewardTerms {
    let body = input.body;
    let now = input.state.world(body);
    let want = fk(&body.rig, input.target);
    let joints = body.joints.len();

    let conf = |k: usize| {
        input
            .confidence
            .get(k)
            .copied()
            .unwrap_or(1.0)
            .clamp(0.0, 1.0)
    };
    // Confidence-weighted means, so a joint at confidence zero drops out of the average
    // entirely rather than being averaged in as a zero error.
    let mut weight_sum = 0.0f32;
    let (mut rotation, mut position, mut velocity) = (0.0f32, 0.0f32, 0.0f32);
    let mut energy = 0.0f32;
    let mut limit = 0.0f32;

    for (k, a) in body.joints.iter().enumerate() {
        let j = a.joint;
        let c = conf(k);
        weight_sum += c;
        let have = input
            .state
            .rotations
            .get(j)
            .copied()
            .unwrap_or(Quat::IDENTITY);
        let should = input
            .target
            .rotations
            .get(j)
            .copied()
            .unwrap_or(Quat::IDENTITY);
        rotation += c * rotation_error(have, should);
        position += c * distance(now.heads[j], want.heads[j]);
        let omega = input
            .state
            .joint_velocity
            .get(j)
            .copied()
            .unwrap_or([0.0; 3]);
        let want_omega = input.target_velocity.get(j).copied().unwrap_or([0.0; 3]);
        velocity += c * length(sub(omega, want_omega));

        // Mechanical power proxy: the torque the actuator is asking for against the speed the
        // joint is actually turning at. It is a proxy and not a measurement — the kinematic
        // backend has no dynamics, so no energy here is conserved.
        let triple: [f32; PER_JOINT] = std::array::from_fn(|c| {
            let v = input.action.get(k * PER_JOINT + c).copied().unwrap_or(0.0);
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        });
        let target = denormalise(&body.rig.joints[j].hard, triple);
        let torque = pd_torque(have, omega, target, a.kp, a.kd, a.torque_limit);
        energy += length(torque) * length(omega);
        limit += body.rig.joints[j].soft.excess(have);
    }

    let n = joints.max(1) as f32;
    let tracked = if weight_sum > 0.0 { weight_sum } else { 1.0 };
    let mut terms = RewardTerms {
        rotation: rotation / tracked,
        position: position / tracked,
        velocity: velocity / tracked,
        effector: 0.0,
        root: 0.0,
        energy: energy / n,
        action_rate: 0.0,
        limit: limit / n,
        prior: 0.0,
    };

    let mut effector = 0.0f32;
    let mut effectors = 0usize;
    for name in EFFECTOR_BONES {
        if let Some(j) = body.rig.index(name) {
            effector += distance(now.tail(&body.rig, j), want.tail(&body.rig, j));
            effectors += 1;
        }
    }
    terms.effector = effector / effectors.max(1) as f32;

    terms.root = distance(input.state.root.translation, input.target.root_position)
        + rotation_error(
            input.state.root.rotation,
            (body.rig.joints[0].rest_local
                * input
                    .target
                    .rotations
                    .first()
                    .copied()
                    .unwrap_or(Quat::IDENTITY))
            .normalized(),
        );

    if !input.previous_action.is_empty() {
        let width = PER_JOINT * joints;
        let mut rate = 0.0f32;
        for i in 0..width {
            let a = input.action.get(i).copied().unwrap_or(0.0);
            let b = input.previous_action.get(i).copied().unwrap_or(0.0);
            rate += if a.is_finite() && b.is_finite() {
                (a - b).abs()
            } else {
                0.0
            };
        }
        terms.action_rate = rate / width.max(1) as f32;
    }

    apply_style_tolerance(&mut terms, weights, input.style);
    terms
}

/// Subtracts the style deadband from each tracking error. At `s = 0` this is the identity,
/// exactly: the subtrahend is `0.0 * x`, which leaves every f32 bit untouched.
fn apply_style_tolerance(terms: &mut RewardTerms, w: &RewardWeights, style: &StyleParams) {
    let s = if style.s.is_finite() {
        style.s.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if s == 0.0 || w.style_tolerance <= 0.0 {
        return;
    }
    let forgive = |e: &mut f32, t: &Term| {
        *e = (*e - s * w.style_tolerance * t.scale).max(0.0);
    };
    forgive(&mut terms.rotation, &w.rotation);
    forgive(&mut terms.position, &w.position);
    forgive(&mut terms.velocity, &w.velocity);
    forgive(&mut terms.effector, &w.effector);
    forgive(&mut terms.root, &w.root);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::ActionLayout;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn input<'a>(
        body: &'a Body,
        state: &'a BodyState,
        target: &'a Pose,
        action: &'a [f32],
        confidence: &'a [f32],
        style: &'a StyleParams,
    ) -> RewardInput<'a> {
        RewardInput {
            body,
            state,
            target,
            target_velocity: &[],
            confidence,
            action,
            previous_action: &[],
            style,
        }
    }

    /// A state that tracks `target` exactly, with the oracle action that asks for it.
    fn perfect(body: &Body, target: &Pose) -> (BodyState, Vec<f32>) {
        let layout = ActionLayout::canonical(body);
        let mut action = vec![0.0f32; layout.len()];
        layout.encode_target(body, target, &mut action);
        (BodyState::from_pose(body, target), action)
    }

    #[test]
    fn perfect_tracking_gives_every_tracking_term_exactly_zero() {
        let body = Body::canonical();
        let mut rng = Lcg(97);
        let style = StyleParams::default();
        for _ in 0..5 {
            let target = random_pose(&body.rig, &mut rng, 0.7);
            let (state, action) = perfect(&body, &target);
            let t = evaluate(
                &input(&body, &state, &target, &action, &[], &style),
                &RewardWeights::default(),
            );
            assert_eq!(t.rotation, 0.0);
            assert_eq!(t.position, 0.0);
            assert_eq!(t.velocity, 0.0);
            assert_eq!(t.effector, 0.0);
            assert_eq!(t.root, 0.0);
            // No previous action was given, so there is no rate to charge for.
            assert_eq!(t.action_rate, 0.0);
            // A still body asks for no torque against no motion.
            assert_eq!(t.energy, 0.0);
        }
    }

    #[test]
    fn perfect_tracking_at_full_confidence_gives_the_maximum_total() {
        let body = Body::canonical();
        let w = RewardWeights::default();
        let mut rng = Lcg(101);
        let style = StyleParams::default();
        let target = random_pose(&body.rig, &mut rng, 0.6);
        let (state, action) = perfect(&body, &target);
        let t = evaluate(&input(&body, &state, &target, &action, &[], &style), &w);
        // `limit` is the only term a pose inside the *hard* limits can still charge for, since
        // `random_pose` at 0.7 of the range can leave the soft limits.
        assert_eq!(
            t.limit, 0.0,
            "a pose at 0.6 of the hard range is inside the soft ones"
        );
        assert!((t.total(&w, 1.0) - w.max_total()).abs() < 1e-6);
        // And nothing beats it.
        let mut worse = t;
        worse.rotation = 0.01;
        assert!(worse.total(&w, 1.0) < t.total(&w, 1.0));
    }

    #[test]
    fn zero_confidence_on_a_joint_removes_its_contribution_exactly() {
        let body = Body::canonical();
        let w = RewardWeights::default();
        let mut rng = Lcg(103);
        let style = StyleParams::default();
        let target = random_pose(&body.rig, &mut rng, 0.6);
        let (clean, action) = perfect(&body, &target);

        // Break exactly one joint's rotation, then silence that joint.
        let k = 7usize;
        let j = body.joints[k].joint;
        let mut broken = clean.clone();
        broken.rotations[j] =
            (Quat::from_rotation_vector([0.3, 0.0, 0.0]) * broken.rotations[j]).normalized();
        broken.joint_velocity[j] = [1.0, 0.0, 0.0];

        let full = vec![1.0f32; body.joints.len()];
        let noisy = evaluate(&input(&body, &broken, &target, &action, &full, &style), &w);
        assert!(noisy.rotation > 0.0 && noisy.velocity > 0.0);

        let mut silenced = full.clone();
        silenced[k] = 0.0;
        let quiet = evaluate(
            &input(&body, &broken, &target, &action, &silenced, &style),
            &w,
        );

        // The reference: the same broken joint, judged with that joint absent from the
        // weighted mean. Only the joint-wise terms are confidence-weighted, so `rotation`
        // and `velocity` must come back to what the untouched state scores.
        let reference = evaluate(
            &input(&body, &clean, &target, &action, &silenced, &style),
            &w,
        );
        assert_eq!(quiet.rotation, reference.rotation);
        assert_eq!(quiet.velocity, reference.velocity);
    }

    #[test]
    fn a_frame_at_zero_confidence_leaves_only_the_regularisers_in_the_total() {
        let body = Body::canonical();
        let w = RewardWeights::default();
        let t = RewardTerms {
            rotation: 1.0,
            position: 1.0,
            velocity: 1.0,
            effector: 1.0,
            root: 1.0,
            ..RewardTerms::default()
        };
        assert_eq!(t.total(&w, 0.0), w.regulariser_weight());
        assert!(!body.joints.is_empty());
    }

    #[test]
    fn the_total_is_strictly_decreasing_in_injected_tracking_error() {
        let body = Body::canonical();
        let w = RewardWeights::default();
        let mut rng = Lcg(107);
        let style = StyleParams::default();
        let target = random_pose(&body.rig, &mut rng, 0.5);
        let (clean, action) = perfect(&body, &target);
        let mut last = f32::INFINITY;
        for step in 0..8 {
            let amount = step as f32 * 0.05;
            let mut state = clean.clone();
            for a in &body.joints {
                state.rotations[a.joint] = (Quat::from_rotation_vector([amount, 0.0, 0.0])
                    * state.rotations[a.joint])
                    .normalized();
            }
            state.sync_root(&body);
            let t = evaluate(&input(&body, &state, &target, &action, &[], &style), &w);
            let total = t.total(&w, 1.0);
            assert!(total < last, "step {step}: {total} is not below {last}");
            last = total;
        }
    }

    #[test]
    fn at_s_zero_the_style_tolerance_changes_nothing_at_all() {
        let body = Body::canonical();
        let mut w = RewardWeights::default();
        assert!(w.style_tolerance > 0.0);
        let mut rng = Lcg(109);
        let target = random_pose(&body.rig, &mut rng, 0.5);
        let (clean, action) = perfect(&body, &target);
        let mut state = clean.clone();
        let j = body.joints[3].joint;
        state.rotations[j] =
            (Quat::from_rotation_vector([0.1, 0.0, 0.0]) * state.rotations[j]).normalized();

        let cold = StyleParams::default();
        assert!(cold.is_identity());
        let with_style = evaluate(&input(&body, &state, &target, &action, &[], &cold), &w);
        w.style_tolerance = 0.0;
        let without = evaluate(&input(&body, &state, &target, &action, &[], &cold), &w);
        assert_eq!(with_style, without, "s = 0 is the identity, bit for bit");
    }

    #[test]
    fn a_warm_style_forgives_tracking_error_but_never_the_regularisers() {
        let body = Body::canonical();
        let w = RewardWeights::default();
        let mut rng = Lcg(113);
        let target = random_pose(&body.rig, &mut rng, 0.5);
        let (clean, action) = perfect(&body, &target);
        let mut state = clean.clone();
        for a in &body.joints {
            state.rotations[a.joint] = (Quat::from_rotation_vector([0.05, 0.0, 0.0])
                * state.rotations[a.joint])
                .normalized();
            state.joint_velocity[a.joint] = [0.4, 0.0, 0.0];
        }
        state.sync_root(&body);
        let cold = StyleParams::default();
        let warm = StyleParams {
            s: 1.0,
            ..StyleParams::default()
        };
        let a = evaluate(&input(&body, &state, &target, &action, &[], &cold), &w);
        let b = evaluate(&input(&body, &state, &target, &action, &[], &warm), &w);
        assert!(b.rotation < a.rotation);
        assert!(b.total(&w, 1.0) > a.total(&w, 1.0));
        assert_eq!(b.energy, a.energy);
        assert_eq!(b.limit, a.limit);
    }

    #[test]
    fn the_action_rate_term_is_the_mean_absolute_change() {
        let body = Body::canonical();
        let w = RewardWeights::default();
        let layout = ActionLayout::canonical(&body);
        let mut rng = Lcg(127);
        let target = random_pose(&body.rig, &mut rng, 0.4);
        let (state, action) = perfect(&body, &target);
        let previous: Vec<f32> = action.iter().map(|v| v - 0.25).collect();
        let style = StyleParams::default();
        let mut i = input(&body, &state, &target, &action, &[], &style);
        i.previous_action = &previous;
        let t = evaluate(&i, &w);
        assert!((t.action_rate - 0.25).abs() < 1e-6, "{}", t.action_rate);
        assert_eq!(layout.len(), action.len());
    }

    /// `RL-9`: the reward's foot terms on a **sitting** and on a **crawling** pose, which is
    /// where the four-slot contact block would have gone wrong.
    ///
    /// Two halves. The first is that nothing in [`evaluate`] reads a contact flag at all — the
    /// five tracking terms are pose differences and the three regularisers are action and
    /// limit differences — so the term the SPEC called a foot term, [`RewardTerms::effector`],
    /// is the mean world error over [`EFFECTOR_BONES`], the hands, the feet, the toes and the
    /// head. A sit with its four foot flags clear is therefore charged **nothing** for being
    /// on the ground: a perfect track of it scores exactly zero on every tracking term, feet
    /// included, and so does a crawl. The reading that would have gone wrong is the
    /// *observation's* and the *termination's*, which is where `RL-9` put the fix
    /// ([`crate::obs::support`], [`crate::episode::terminated`]).
    ///
    /// The second half is that the term is live rather than vacuously zero: a standing body
    /// judged against the sitting target reads **0.8324 m** of effector error and **0.8278 m**
    /// of root error, so a policy that stood up out of a sit would be charged for it.
    #[test]
    fn the_reward_on_a_sitting_and_a_crawling_pose_does_not_read_them_as_flight() {
        let body = Body::canonical();
        let w = RewardWeights::default();
        let style = StyleParams::default();
        let sit = crate::clips::sit(&body, 1, crate::clips::MIN_SIT_FLEXION);
        let crawl = crate::clips::fixtures::crawling(&body);
        let sit_flags = sit
            .contacts_at(0)
            .stated()
            .expect("a generated clip states its contacts");
        let mut crawl_flags = [false; crate::obs::CONTACTS];
        for name in ["middle_3_l", "middle_3_r", "thigh_l", "thigh_r"] {
            let i = crate::obs::CONTACT_BONES
                .iter()
                .position(|b| *b == name)
                .expect("a contact slot");
            crawl_flags[i] = true;
        }

        for (name, target, flags) in [
            ("sit", sit.pose(0).clone(), sit_flags),
            ("crawl", crawl, crawl_flags),
        ] {
            // Neither plants a foot, and neither is a flight phase.
            assert_eq!(&flags[..crate::obs::FOOT_CONTACTS], &[false; 4], "{name}");
            assert_eq!(
                crate::obs::support(&flags),
                crate::obs::Support::Grounded,
                "{name}"
            );

            let (state, action) = perfect(&body, &target);
            let t = evaluate(&input(&body, &state, &target, &action, &[], &style), &w);
            assert_eq!(t.rotation, 0.0, "{name}");
            assert_eq!(t.position, 0.0, "{name}");
            assert_eq!(t.velocity, 0.0, "{name}");
            assert_eq!(
                t.effector, 0.0,
                "{name}: the foot terms charge for the ground"
            );
            assert_eq!(t.root, 0.0, "{name}");
            assert!((t.total(&w, 1.0) - w.max_total()).abs() < 1e-6, "{name}");
        }

        // And the effector term is live: a standing body against the sitting target.
        let standing = crate::clips::grounded_rest(&body);
        let (state, _) = perfect(&body, &standing);
        let (_, action) = perfect(&body, sit.pose(0));
        let t = evaluate(&input(&body, &state, sit.pose(0), &action, &[], &style), &w);
        assert!(
            (t.effector - 0.8324).abs() < 5e-4,
            "the effector error reads {}",
            t.effector
        );
        assert!(
            (t.root - 0.8278).abs() < 5e-4,
            "the root error reads {}",
            t.root
        );
    }

    #[test]
    fn a_non_finite_term_scores_zero_rather_than_poisoning_the_total() {
        let w = RewardWeights::default();
        let t = RewardTerms {
            rotation: f32::NAN,
            ..RewardTerms::default()
        };
        assert!(!t.is_finite());
        let total = t.total(&w, 1.0);
        assert!(total.is_finite());
        assert!((total - (w.max_total() - w.rotation.weight)).abs() < 1e-6);
    }

    #[test]
    fn rotation_error_sees_differences_angle_to_is_blind_to() {
        let a = Quat::IDENTITY;
        let b = Quat::from_rotation_vector([1e-5, 0.0, 0.0]);
        // The documented noise floor of `angle_to` is about 9e-4 rad, so it cannot resolve
        // this; `rotation_error` is linear here.
        assert!((rotation_error(a, b) - 1e-5).abs() < 1e-7);
        assert_eq!(rotation_error(a, a), 0.0);
    }
    /// The ninth term: free at the default weight, charged for when asked for, and never
    /// forgiven by a low-confidence target, because it is not measured against the target.
    #[test]
    fn the_prior_term_is_free_by_default_and_is_not_scaled_by_confidence() {
        let w = RewardWeights::default();
        assert_eq!(w.prior.weight, 0.0, "the flag is off by default");
        let quiet = RewardTerms::default();
        let loud = RewardTerms {
            prior: 1.0,
            ..RewardTerms::default()
        };
        assert_eq!(loud.total(&w, 1.0), quiet.total(&w, 1.0));
        assert_eq!(w.max_total(), RewardWeights::default().max_total());

        let weighted = RewardWeights {
            prior: Term::new(0.2, 0.05),
            ..RewardWeights::default()
        };
        assert!(loud.total(&weighted, 1.0) < quiet.total(&weighted, 1.0));
        // A worthless target silences the tracking terms and leaves the plausibility term
        // standing: a window can be implausible while tracking nothing in particular.
        let silenced = quiet.total(&weighted, 0.0) - loud.total(&weighted, 0.0);
        let trusted = quiet.total(&weighted, 1.0) - loud.total(&weighted, 1.0);
        assert!(
            (silenced - trusted).abs() < 1e-6,
            "{silenced} against {trusted}"
        );
        assert!(loud.is_finite());
        // And the regulariser block is where it is counted.
        assert!(
            (weighted.regulariser_weight() - w.regulariser_weight() - 0.2).abs() < 1e-7,
            "{}",
            weighted.regulariser_weight()
        );
    }
}
