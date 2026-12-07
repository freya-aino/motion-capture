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
//!
//! What counts as penetration to relieve is the depth *the retarget added*, not the depth the
//! pose has: `budget` is the source's own self-penetration, measured with the same stand-ins
//! on [`crate::collision::source_body`], and the relaxation runs only above it. The measured
//! fact that forces this (see `collision`'s module docs and SPEC.md): a legal canonical pose
//! with crossed legs already reads up to 0.136 m of self-penetration, which is `PHY-2`. Ground
//! penetration at rest was the second such fact at 0.053 m and is one no longer - `PHY-1` fixed
//! the body - but the absolute gate that buys is `RET-2`'s ground half only: `RIG-8` closed its
//! self half as unreachable, because no limit box makes a legal pose penetration-free (0.17220 m
//! over the whole legal box, 0.11526 m for a named legal tuck). So the stage asserts
//! non-increasing depth because that is what the measure supports, not until an item lands. Relieving the source's own depth would be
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
        // Both arms driven hard across the chest: the forearms end up inside the torso.
        let mut out = rest_pose(&s.target.rig);
        for side in ["l", "r"] {
            let u = s.target.bone(&format!("upper_arm_{side}")).expect("arm");
            let f = s.target.bone(&format!("forearm_{side}")).expect("forearm");
            let sign = if side == "l" { -1.0f32 } else { 1.0 };
            out.rotations[u] = Quat::from_rotation_vector([0.0, 0.0, sign * 1.5]);
            out.rotations[f] = Quat::from_rotation_vector([sign * 0.3, 0.0, sign * 1.2]);
        }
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

    #[test]
    fn the_live_budget_is_smaller_than_the_transfer_one() {
        assert!(live_options().passes <= transfer_options().passes);
        assert!(live_options().solve.iterations < transfer_options().solve.iterations);
        assert_eq!(live_options().soft, transfer_options().soft);
    }
}
