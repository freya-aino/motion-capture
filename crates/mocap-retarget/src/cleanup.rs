//! Limits and cleanup (SPEC.md, "Solve" stage 6): the pass that makes the output conform to
//! the *target's* limits, resolves residual penetration and preserves contacts.
//!
//! Stage 3 runs with soft limits off on purpose (`effectors::transfer_options`), so this is
//! where the target's own limits are enforced. Two properties are load-bearing and are what
//! the structure of [`cleanup`] is built around:
//!
//! - **It is a no-op on clean input.** A pose already inside the limits, free of penetration
//!   and with its contacts met is returned bit-identical, so stage 1's exact reproduction for
//!   an equal-proportion target survives the stage (the R2 identity and R4 no-op invariants).
//! - **Penetration never increases.** The penetration relaxation is a propose-and-accept loop:
//!   a candidate is kept only if it is no deeper than what it replaces, in self-penetration
//!   ([`crate::collision::self_penetration`]) *and* in ground penetration
//!   ([`crate::collision::ground_penetration`]) - both of them `mocap_physics::metrics`,
//!   since `RET-6`, so the stage is judged by the workspace's own definitions. A pass that
//!   would trade one for the other is dropped, which is why a relaxation that cannot
//!   converge degrades to doing nothing.
//! - **On the ground, that comes out absolute.** Handed a legal, grounded pose on a
//!   conformant target, the stage returns one standing on the floor to within a millimetre -
//!   measured **1.17346644e-7 m** over 48 such poses on four conformant fixtures and
//!   **1.71e-4 m** on the arms-through-torso fixture with 13 relaxation passes accepted (exactly
//!   0 with 16 before `PHY-11`, when the foot had no heel to sink; [`push_ground_hold_tasks`])
//!   (`RET-2`;
//!   `stage_six_holds_a_grounded_conformant_target_within_a_millimetre_of_the_floor`). It is a
//!   *conformance* assertion and not a runtime one, because of the two properties above: the
//!   stage is a no-op on clean input, it pins the root and it holds what arrived planted
//!   ([`push_ground_hold_tasks`], `PHY-11`), so it has no means to lift a pose
//!   that arrives sunk and no licence to try. Such a pose gets the non-increasing rule and the
//!   report's `ground_before`/`ground_after` instead of a panic - sunk by the 0.053 m the body
//!   stood inside the floor before `PHY-1`, it comes back at 0.053000093 m
//!   (`a_sunk_target_exceeds_the_ground_bound_and_stage_six_does_not_rescue_it`).
//!
//! What counts as penetration to relieve is the depth *the retarget added*, not the depth the
//! pose has: `budget` is the source's own self-penetration, measured with the same stand-ins
//! on [`crate::collision::source_body`], and the relaxation runs only above it. The measured
//! fact that forces this (see `collision`'s module docs and SPEC.md): a legal canonical pose
//! with crossed legs already reads up to 0.136 m of self-penetration, which is `PHY-2`. Ground
//! penetration at rest was the second such fact at 0.053 m and is one no longer - `PHY-1` fixed
//! the body - and the absolute gate that bought is the ground bound above, `RET-2`'s ground
//! half and the whole of what is left of it: `RIG-8` closed its self half as unreachable,
//! because no limit box makes a legal pose penetration-free (0.17220 m over the whole legal
//! box, 0.11526 m for a named legal tuck), and a measure that reads zero on a deep crossing
//! cannot carry a *below-x* promise anyway. So in self-penetration the stage asserts
//! non-increasing depth because that is what the measure supports, not until an item lands, and
//! no self bound is set at any figure. Relieving the source's own depth would be
//! stage 6 second-guessing the input - and at equal
//! proportions the two measurements are identical, so the budget is exactly met and the stage
//! is a no-op, which is what keeps the identity exact.
//!
//! The root joint is never clamped. Its rotation is the body's orientation in the world rather
//! than a joint angle - `mocap_physics::Body::build` leaves it unactuated for the same reason -
//! and the rigs bound it like any other bone, so clamping it would yaw the character.

use crate::collision::{self, Overlap};
use crate::{TargetRig, effectors};
use mocap_core::pose::{Contact, Pose};
use mocap_physics::Body;
use mocap_rig::kinematics::fk;
use mocap_rig::rig::Rig;
use mocap_rig::solver::{Point, Prior, SolveOptions, SolveReport, Task, WholeBody};

/// Weight of a separation task in the penetration relaxation.
const SEPARATION_WEIGHT: f32 = 1.0;

/// Tasks holding every contact sphere that is on the floor in `w` at its current position.
///
/// `PHY-11` gave the foot a heel, and the first thing it found was this stage: relieving the
/// arms-through-torso fixture pitched the unconstrained feet nose-up, which a toe ahead of the
/// ankle survives (it rises) and a heel behind it does not (it sinks). The first candidate then
/// read 0.57 mm of ground penetration against a 0.1 mm tolerance, and the stage accepted
/// nothing. Pinning the root (`root_prior_weight`) never held the feet; this does, by the
/// workspace's own definition of what is planted -- every contact sphere within
/// [`collision::TOLERANCE`] of the floor on entry -- and only inside the relaxation, so clean
/// input is still returned bit-identical.
///
/// Strict, like the contacts stage 6 already preserves: a planted point is a constraint on the
/// solve, not a weighted wish traded against the separation tasks -- at weight 1 the hold moved
/// that first candidate from 0.57 mm of sinking to 0.50 mm and changed nothing. Strict, it
/// takes the arms-through-torso fixture from 0 passes accepted to 13 and 0.17 mm on the floor,
/// and it moves what the relaxation does to a leg: an overlap between the legs is now relieved
/// at the knee and hip with the feet where they were, not by sliding a foot, which is what
/// `incoming`'s foreign round trip measures (0.058 rad on a shin, from 0.034 on a thigh).
fn push_ground_hold_tasks(
    body: &Body,
    w: &mocap_rig::kinematics::WorldPose,
    ground_y: f32,
    tasks: &mut Vec<Task>,
) {
    for l in &body.links {
        for (c, r) in l.contact_spheres() {
            let p = w.point(l.joint, c);
            if p[1] - r <= ground_y + collision::TOLERANCE {
                tasks.push(Task::contact(l.joint, Point::Local(c), p));
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CleanupOptions {
    /// Clamp to the target's soft limits as well as its hard ones.
    pub soft: bool,
    /// Passes of the penetration relaxation; 0 turns it off.
    pub passes: usize,
    /// Fraction of an overlap a pass tries to undo, in `[0, 1]`.
    pub relief: f32,
    pub ground_y: f32,
    pub solve: SolveOptions,
}

/// Transfer mode: the converging relaxation.
pub fn transfer_options() -> CleanupOptions {
    CleanupOptions {
        soft: true,
        passes: 4,
        relief: 1.0,
        ground_y: 0.0,
        // The root is pinned hard here. Stage 6 untangles limbs; it must not translate the
        // body, or a self-penetration win is paid for by sinking the feet into the floor.
        // Re-measured for `PHY-1`, with the root prior back at the solver's own 0.01: the
        // arms-through-torso fixture's first candidate trades 14.6 mm of overlap (79.6 mm down
        // to 65.0 mm) for 8.9 mm of ground penetration from zero, the accept test throws it
        // away, and the stage returns having accepted no pass at all. It read 15 mm for 7 mm
        // before `PHY-1`, when the body stood 4.7 cm inside the floor to begin with.
        solve: SolveOptions {
            iterations: 8,
            prior_weight: 0.05,
            root_prior_weight: 1e3,
            ..effectors::transfer_options()
        },
    }
}

/// Live mode: one pass at the causal budget.
pub fn live_options() -> CleanupOptions {
    CleanupOptions {
        passes: 1,
        solve: SolveOptions {
            iterations: 3,
            ..transfer_options().solve
        },
        ..transfer_options()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CleanupReport {
    /// Largest hard-limit excess found before clamping, in radians.
    pub hard_excess: f32,
    /// Largest soft-limit excess found before clamping, in radians.
    pub soft_excess: f32,
    /// Joints whose rotation the clamp changed.
    pub clamped: usize,
    /// The source's own self-penetration: the depth stage 6 does not try to improve on.
    pub budget: f32,
    pub self_before: f32,
    pub self_after: f32,
    pub ground_before: f32,
    pub ground_after: f32,
    /// Relaxation passes whose candidate was accepted.
    pub accepted: usize,
    pub solve: SolveReport,
}

impl CleanupReport {
    /// Did the stage leave the pose alone? (The identity and no-op invariants rest on this.)
    pub fn is_noop(&self) -> bool {
        self.clamped == 0 && self.accepted == 0
    }
}

/// Clamp every non-root joint of `out` into the target's limits.
///
/// Returns `(largest hard excess, largest soft excess, joints changed)`, all measured *before*
/// clamping, so a caller can report how far out of range the input was.
pub fn clamp_to_limits(target: &TargetRig, soft: bool, out: &mut Pose) -> (f32, f32, usize) {
    let (mut hard, mut soft_excess, mut changed) = (0.0f32, 0.0f32, 0);
    for (i, j) in target.rig.joints.iter().enumerate() {
        if j.parent.is_none() || i >= out.rotations.len() {
            continue;
        }
        let q = out.rotations[i];
        hard = hard.max(j.hard.excess(q));
        soft_excess = soft_excess.max(j.soft.excess(q));
        let c = if soft {
            j.soft.clamp(j.hard.clamp(q))
        } else {
            j.hard.clamp(q)
        };
        if c != q {
            out.rotations[i] = c;
            changed += 1;
        }
    }
    (hard, soft_excess, changed)
}

/// The joint whose limits `name` belongs to, for an assert message.
pub fn limit_violation(target: &TargetRig, pose: &Pose) -> Option<(String, f32)> {
    target
        .rig
        .joints
        .iter()
        .enumerate()
        .filter(|(i, j)| j.parent.is_some() && *i < pose.rotations.len())
        .map(|(i, j)| (j.name.clone(), j.hard.excess(pose.rotations[i])))
        .filter(|(_, e)| *e > 1e-4)
        .max_by(|a, b| a.1.total_cmp(&b.1))
}

/// Stage 6 on one frame: clamp, then relax penetration without losing the contacts.
///
/// `contacts` are already in the target's world (the output of
/// [`crate::root::scale_contacts`]), `body` and `pairs` come from
/// [`crate::collision::target_body`] and [`crate::collision::collidable_pairs`], and `budget`
/// is the source's own self-penetration (see the module docs).
#[allow(clippy::too_many_arguments)]
pub fn cleanup(
    canonical: &Rig,
    target: &TargetRig,
    body: &Body,
    pairs: &[(usize, usize)],
    solver: &mut WholeBody,
    contacts: &[Contact],
    budget: f32,
    out: &mut Pose,
    opts: &CleanupOptions,
) -> CleanupReport {
    let mut report = CleanupReport {
        budget,
        ..CleanupReport::default()
    };
    let (hard, soft, clamped) = clamp_to_limits(target, opts.soft, out);
    report.hard_excess = hard;
    report.soft_excess = soft;
    report.clamped = clamped;

    let mut w = fk(&target.rig, out);
    report.self_before = collision::self_penetration(body, out, pairs);
    report.ground_before = collision::ground_penetration(body, out, opts.ground_y);
    report.self_after = report.self_before;
    report.ground_after = report.ground_before;

    let mut over: Vec<Overlap> = Vec::new();
    let mut tasks: Vec<Task> = Vec::with_capacity(16);
    // What the pose had planted on entry stays planted through every pass: measured once, from
    // the pose as handed over, so the hold does not drift with the passes.
    let mut ground_hold: Vec<Task> = Vec::new();
    push_ground_hold_tasks(body, &w, opts.ground_y, &mut ground_hold);
    let floor = budget.max(0.0) + collision::TOLERANCE;
    for _ in 0..opts.passes {
        if report.self_after <= floor {
            break;
        }
        collision::overlaps(body, &w, pairs, &mut over);
        // Only the overlaps the retarget is responsible for: a pair no deeper than the budget
        // is as the source had it, and pushing it apart would be second-guessing the input.
        over.retain(|o| o.depth > floor);
        if over.is_empty() {
            break;
        }
        tasks.clear();
        tasks.extend(ground_hold.iter().cloned());
        effectors::push_contact_tasks(
            canonical,
            target,
            contacts.iter().map(|c| (c.effector.as_str(), c.position)),
            &mut tasks,
        );
        for o in &over {
            for (joint, local, goal) in collision::relieved(o, &w, opts.relief) {
                tasks.push(Task::position(
                    joint,
                    Point::Local(local),
                    goal,
                    SEPARATION_WEIGHT,
                ));
            }
        }
        let prior = out.clone();
        let mut candidate = prior.clone();
        let solve = solver.solve(
            &target.rig,
            &mut candidate,
            &tasks,
            Some(&Prior {
                pose: &prior,
                confidence: &[],
            }),
            &opts.solve,
        );
        clamp_to_limits(target, opts.soft, &mut candidate);
        let cw = fk(&target.rig, &candidate);
        let (sp, gp) = (
            collision::self_penetration(body, &candidate, pairs),
            collision::ground_penetration(body, &candidate, opts.ground_y),
        );
        // Accept only a strict improvement that costs nothing on the ground, so the stage can
        // never make either number worse than the pose it was handed.
        if sp >= report.self_after || gp > report.ground_after + collision::TOLERANCE {
            break;
        }
        *out = candidate;
        w = cw;
        report.self_after = sp;
        report.ground_after = gp;
        report.solve = solve;
        report.accepted += 1;
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::{collidable_pairs, target_body};
    use crate::fixture;
    use crate::rotation::transfer_rotations;
    use mocap_core::math::{Quat, distance};
    use mocap_rig::Group;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    struct Setup {
        rig: Rig,
        target: TargetRig,
        body: Body,
        source: Body,
        pairs: Vec<(usize, usize)>,
        solver: WholeBody,
    }

    fn setup(armature: Rig) -> Setup {
        let rig = Rig::canonical();
        let target = TargetRig::automapped(&rig, armature).expect("a clone conforms");
        let body = target_body(&target);
        let source = crate::collision::source_body(&rig);
        let pairs = collidable_pairs(&body);
        let solver = WholeBody::new(&target.rig);
        Setup {
            rig,
            target,
            body,
            source,
            pairs,
            solver,
        }
    }

    impl Setup {
        /// Stage 6 with the budget measured off the source pose, as `IkRetarget` does it.
        fn run(&mut self, contacts: &[Contact], source: &Pose, out: &mut Pose) -> CleanupReport {
            let budget = collision::self_penetration(&self.source, source, &self.pairs);
            cleanup(
                &self.rig,
                &self.target,
                &self.body,
                &self.pairs,
                &mut self.solver,
                contacts,
                budget,
                out,
                &transfer_options(),
            )
        }

        /// Stage 6 with no budget at all: every overlap is the retarget's to relieve.
        fn run_strict(&mut self, contacts: &[Contact], out: &mut Pose) -> CleanupReport {
            cleanup(
                &self.rig,
                &self.target,
                &self.body,
                &self.pairs,
                &mut self.solver,
                contacts,
                0.0,
                out,
                &transfer_options(),
            )
        }
    }

    /// The headline invariant: whatever stage 6 does, the output is inside the target's hard
    /// limits, and the failing joint's name is the message.
    #[test]
    fn the_output_is_always_inside_the_targets_hard_limits() {
        let rig = Rig::canonical();
        for armature in [
            rig.clone(),
            fixture::mixamo(&rig),
            fixture::proportioned(&rig, Group::Leg, 1.2),
        ] {
            let mut s = setup(armature);
            let mut rng = Lcg(5501);
            for _ in 0..10 {
                // Amount 1.4 pushes every joint past its own hard limit.
                let pose = random_pose(&s.rig, &mut rng, 1.4);
                let mut out = rest_pose(&s.target.rig);
                transfer_rotations(&s.rig, &s.target, &pose, &mut out);
                let before = limit_violation(&s.target, &out);
                assert!(before.is_some(), "the fixture must violate something");
                s.run(&[], &pose, &mut out);
                if let Some((name, excess)) = limit_violation(&s.target, &out) {
                    panic!("{name} is {excess} rad outside its hard limits");
                }
            }
        }
    }

    #[test]
    fn soft_limits_are_enforced_only_when_asked_for() {
        let s = setup(Rig::canonical());
        let spine = s.target.bone("spine").expect("spine");
        let hard = s.target.rig.joints[spine].hard;
        // A rotation between the soft and the hard bound on the spine's X swing.
        let a = 0.5 * (hard.x[1] + hard.x[1] * 0.8);
        let mut out = rest_pose(&s.target.rig);
        out.rotations[spine] = mocap_rig::limits::compose([a, 0.0, 0.0]);
        let mut hard_only = out.clone();
        let (h, so, n) = clamp_to_limits(&s.target, false, &mut hard_only);
        assert_eq!(n, 0, "inside the hard limits");
        assert_eq!(h, 0.0);
        assert!(so > 0.0, "but outside the soft ones: {so}");
        let (_, _, n) = clamp_to_limits(&s.target, true, &mut out);
        assert_eq!(n, 1, "spine");
        assert!(
            s.target.rig.joints[spine]
                .soft
                .contains(out.rotations[spine])
        );
    }

    /// The R2 identity invariant, after stage 6: an equal-proportion target still reproduces
    /// its input exactly, at the tolerances the measurement notes describe.
    #[test]
    fn stage_six_is_a_no_op_for_an_equal_proportion_target_and_keeps_the_identity() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::mixamo(&rig)] {
            let mut s = setup(armature);
            let mut rng = Lcg(4242);
            for _ in 0..10 {
                let pose = random_pose(&s.rig, &mut rng, 0.3);
                let mut out = rest_pose(&s.target.rig);
                transfer_rotations(&s.rig, &s.target, &pose, &mut out);
                crate::root::scale_root(&s.rig, &s.target, &pose, &mut out);
                let before = out.clone();
                let report = s.run(&[], &pose, &mut out);
                assert!(report.is_noop(), "{report:?}");
                assert_eq!(out, before, "a clean pose must come back bit-identical");
                for (src, t) in s.target.pairs() {
                    let name = &s.rig.joints[src].name;
                    assert!(
                        out.rotations[t].angle_to(pose.rotations[src]) < 1e-3,
                        "{name}"
                    );
                    assert!(
                        fixture::angle_between(out.rotations[t], pose.rotations[src]) < 1e-6,
                        "{name}"
                    );
                }
            }
        }
    }

    #[test]
    fn penetration_is_never_deeper_than_the_input() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::proportioned(&rig, Group::Arm, 0.7)] {
            let mut s = setup(armature);
            let mut rng = Lcg(606);
            for _ in 0..12 {
                // Amount 1.6 folds limbs through each other, which is the case stage 6 is for.
                let pose = random_pose(&s.rig, &mut rng, 1.6);
                let mut out = rest_pose(&s.target.rig);
                transfer_rotations(&s.rig, &s.target, &pose, &mut out);
                crate::root::scale_root(&s.rig, &s.target, &pose, &mut out);
                let report = s.run(&[], &pose, &mut out);
                assert!(
                    report.self_after <= report.self_before + 1e-6,
                    "self-penetration {} -> {}",
                    report.self_before,
                    report.self_after
                );
                assert!(
                    report.ground_after <= report.ground_before + collision::TOLERANCE,
                    "ground penetration {} -> {}",
                    report.ground_before,
                    report.ground_after
                );
                assert!(
                    (collision::self_penetration(&s.body, &out, &s.pairs) - report.self_after)
                        .abs()
                        < 1e-6,
                    "the report must describe the pose it returned"
                );
            }
        }
    }

    #[test]
    fn deep_self_penetration_is_actually_relieved() {
        let mut s = setup(Rig::canonical());
        let mut out = arms_through_torso(&s);
        let report = s.run_strict(&[], &mut out);
        assert!(report.self_before > 0.01, "{report:?}");
        assert!(report.accepted > 0, "{report:?}");
        assert!(report.self_after < report.self_before, "{report:?}");
        assert!(limit_violation(&s.target, &out).is_none());
    }

    #[test]
    fn contacts_survive_the_penetration_relaxation() {
        let mut s = setup(Rig::canonical());
        let mut out = rest_pose(&s.target.rig);
        for side in ["l", "r"] {
            let u = s.target.bone(&format!("upper_arm_{side}")).expect("arm");
            let sign = if side == "l" { -1.0f32 } else { 1.0 };
            out.rotations[u] = Quat::from_rotation_vector([0.0, 0.0, sign * 1.5]);
        }
        let w = fk(&s.target.rig, &out);
        // The effector point, not the bone head: a foot effector is a heel marker, so a
        // strict contact pins the marker and the ankle is free to rotate around it.
        let at = |rig: &Rig, target: &TargetRig, w: &mocap_rig::kinematics::WorldPose, e: &str| {
            let (t, point) = effectors::contact_point(rig, target, e).expect("a foot");
            match point {
                Point::Head => w.heads[t],
                Point::Tail => w.tail(&target.rig, t),
                Point::Local(p) => w.point(t, p),
            }
        };
        let contacts: Vec<Contact> = ["ik_foot_l", "ik_foot_r"]
            .iter()
            .map(|e| Contact {
                effector: (*e).into(),
                position: at(&s.rig, &s.target, &w, e),
                confidence: 1.0,
            })
            .collect();
        let report = s.run_strict(&contacts, &mut out);
        assert!(report.accepted > 0, "nothing happened: {report:?}");
        let after = fk(&s.target.rig, &out);
        for c in &contacts {
            let moved = distance(at(&s.rig, &s.target, &after, &c.effector), c.position);
            assert!(moved < 1e-3, "{} moved {moved} m ({report:?})", c.effector);
        }
    }

    #[test]
    fn the_root_rotation_is_left_free() {
        let mut s = setup(Rig::canonical());
        let mut out = rest_pose(&s.target.rig);
        // A half turn about Y: a joint limit would clamp this, the body's heading must not be.
        out.rotations[0] = Quat::from_rotation_vector([0.0, 3.0, 0.0]);
        let (_, _, n) = clamp_to_limits(&s.target, true, &mut out);
        assert_eq!(n, 0, "the root is never clamped");
        let report = s.run_strict(&[], &mut out);
        assert!(report.is_noop(), "{report:?}");
        assert_eq!(
            out.rotations[0],
            Quat::from_rotation_vector([0.0, 3.0, 0.0])
        );
    }

    /// Both arms driven hard across the chest: the forearms end up inside the torso. The
    /// fixture the self-penetration relaxation is measured on.
    fn arms_through_torso(s: &Setup) -> Pose {
        let mut out = rest_pose(&s.target.rig);
        for side in ["l", "r"] {
            let u = s.target.bone(&format!("upper_arm_{side}")).expect("arm");
            let f = s.target.bone(&format!("forearm_{side}")).expect("forearm");
            let sign = if side == "l" { -1.0f32 } else { 1.0 };
            out.rotations[u] = Quat::from_rotation_vector([0.0, 0.0, sign * 1.5]);
            out.rotations[f] = Quat::from_rotation_vector([sign * 0.3, 0.0, sign * 1.2]);
        }
        out
    }

    /// `RET-2`'s ground half: handed a legal, grounded pose on a conformant target, stage 6
    /// returns one standing on the floor to within a millimetre - absolutely, not merely no
    /// deeper than it was handed. Measured, printed and asserted as a figure; the self half of
    /// that gate is closed as unreachable (`RIG-8`) and stays the non-increasing rule.
    #[test]
    fn stage_six_holds_a_grounded_conformant_target_within_a_millimetre_of_the_floor() {
        const BOUND: f32 = 1e-3;
        let rig = Rig::canonical();
        let (mut worst, mut worst_deep) = (0.0f32, 0.0f32);
        let (mut accepted, mut deep_accepted) = (0usize, 0usize);
        for armature in [
            rig.clone(),
            fixture::mixamo(&rig),
            fixture::proportioned(&rig, Group::Leg, 1.2),
            fixture::proportioned(&rig, Group::Arm, 0.7),
        ] {
            let mut s = setup(armature);
            let mut rng = Lcg(2021);
            for _ in 0..12 {
                // Amount 1.6 folds limbs through each other, which is the case stage 6 is for.
                let pose = random_pose(&s.rig, &mut rng, 1.6);
                let mut out = rest_pose(&s.target.rig);
                transfer_rotations(&s.rig, &s.target, &pose, &mut out);
                crate::root::scale_root(&s.rig, &s.target, &pose, &mut out);
                // Legal on the target and standing on the floor: the pose a conformant target
                // hands over. Stage 6's own clamp is then a no-op, so the bound measures the
                // relaxation rather than the clamp re-posing a body that was grounded before it.
                clamp_to_limits(&s.target, transfer_options().soft, &mut out);
                mocap_physics::grounding::ground(&s.body, &mut out, transfer_options().ground_y);
                let report = s.run(&[], &pose, &mut out);
                assert_eq!(report.clamped, 0, "already legal: {report:?}");
                accepted += report.accepted;
                worst = worst.max(report.ground_after);
                assert!(
                    (collision::ground_penetration(&s.body, &out, transfer_options().ground_y)
                        - report.ground_after)
                        .abs()
                        < 1e-9,
                    "the report must describe the pose it returned"
                );
            }
            // And the case that actually exercises the relaxation: deep self-penetration to
            // relieve, which is where the accept rule's ground term earns the bound.
            let mut out = arms_through_torso(&s);
            mocap_physics::grounding::ground(&s.body, &mut out, transfer_options().ground_y);
            let report = s.run_strict(&[], &mut out);
            assert!(report.self_after < report.self_before, "{report:?}");
            deep_accepted += report.accepted;
            worst_deep = worst_deep.max(report.ground_after);
        }
        println!(
            "worst ground penetration out of stage 6: {worst:e} m over 48 legal poses \
             ({accepted} passes accepted), {worst_deep:e} m on the arms-through-torso fixture \
             ({deep_accepted} passes accepted)"
        );
        assert!(worst <= BOUND, "ground penetration {worst} m is over 1 mm");
        assert!(
            worst_deep <= BOUND,
            "ground penetration {worst_deep} m is over 1 mm with the relaxation running"
        );
    }

    /// The bound is not vacuous, and it is a statement about a *conformant, grounded* target
    /// rather than about the stage: handed the same poses sunk by the 0.053 m the body stood
    /// inside the floor before `PHY-1`, stage 6 comes nowhere near 1 mm and does not try to -
    /// it pins the root, so all it owes such a pose is the non-increasing rule, which holds.
    #[test]
    fn a_sunk_target_exceeds_the_ground_bound_and_stage_six_does_not_rescue_it() {
        let mut s = setup(Rig::canonical());
        let mut rng = Lcg(2021);
        let mut worst = 0.0f32;
        for _ in 0..12 {
            let pose = random_pose(&s.rig, &mut rng, 1.6);
            let mut out = rest_pose(&s.target.rig);
            transfer_rotations(&s.rig, &s.target, &pose, &mut out);
            crate::root::scale_root(&s.rig, &s.target, &pose, &mut out);
            clamp_to_limits(&s.target, transfer_options().soft, &mut out);
            mocap_physics::grounding::ground(&s.body, &mut out, transfer_options().ground_y);
            out.root_position[1] -= 0.053;
            let report = s.run(&[], &pose, &mut out);
            worst = worst.max(report.ground_after);
            assert!(report.ground_before > 1e-3, "{report:?}");
            assert!(
                report.ground_after > 1e-3,
                "stage 6 must not translate the body: {report:?}"
            );
            assert!(
                report.ground_after <= report.ground_before + collision::TOLERANCE,
                "ground penetration {} -> {}",
                report.ground_before,
                report.ground_after
            );
        }
        println!("worst ground penetration on a target sunk by 53 mm: {worst} m");
        assert!(worst > 1e-3);
    }

    #[test]
    fn the_live_budget_is_smaller_than_the_transfer_one() {
        assert!(live_options().passes <= transfer_options().passes);
        assert!(live_options().solve.iterations < transfer_options().solve.iterations);
        assert_eq!(live_options().soft, transfer_options().soft);
    }
}
