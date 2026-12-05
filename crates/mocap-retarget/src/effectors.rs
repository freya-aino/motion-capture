//! Effector re-solve (SPEC.md, "Solve" stage 3).
//!
//! The canonical effector tracks (feet, hands, head, root) are rescaled per limb to the
//! target's proportions and then solved with `mocap_rig::solver::WholeBody`, using the
//! transferred pose as both the warm start and the prior. Contacts carry over as strict tasks,
//! so feet stay planted despite a different leg length.
//!
//! Two rescalings are needed and they disagree, so they are blended:
//!
//! - **Reach**: anchor the effector at its limb's root (shoulder, hip) and scale the offset from
//!   there by the limb ratio. Correct for how far the limb can reach, wrong for how close two
//!   effectors end up.
//! - **Proximity**: scale the offset from the *midpoint of the pair* instead, which scales the
//!   distance between the two hands exactly by the limb ratio. Correct for a clap or a touch,
//!   wrong once the hands are far apart and reach is what matters.
//!
//! The blend weight comes from how close the source hands are ([`proximity_weight`]). Both
//! rescalings are the identity when the proportions match, so stage 1's exact reproduction
//! survives this stage untouched: every task is already satisfied and the solve is a no-op.

use crate::TargetRig;
use mocap_core::math::{Vec3, add, distance, lerp, scale, sub};
use mocap_core::pose::{Contact, Pose};
use mocap_rig::kinematics::WorldPose;
use mocap_rig::rig::{Group, Placement, Rig};
use mocap_rig::solver::{Point, Prior, SolveOptions, SolveReport, Task, WholeBody};

/// Hands closer than this (metres, source scale) are rescaled for proximity alone.
const NEAR: f32 = 0.3;
/// Hands further apart than this are rescaled for reach alone.
const FAR: f32 = 0.8;

const POSITION_WEIGHT: f32 = 1.0;
const ORIENTATION_WEIGHT: f32 = 0.25;

/// Per-limb size ratios of the target against the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scaling {
    /// Root translation and the contact track (leg length, see [`crate::root::root_scale`]).
    pub root: f32,
    pub arm: f32,
    pub leg: f32,
    pub torso: f32,
}

pub fn scaling(canonical: &Rig, target: &TargetRig) -> Scaling {
    Scaling {
        root: crate::root::root_scale(canonical, target),
        arm: target.group_ratio(canonical, Group::Arm),
        leg: target.group_ratio(canonical, Group::Leg),
        torso: target.group_ratio(canonical, Group::Torso),
    }
}

/// How much of the proximity rescaling to use, from the distance between the source hands:
/// 1 below [`NEAR`], 0 above [`FAR`], smooth in between.
pub fn proximity_weight(hand_distance: f32) -> f32 {
    let t = ((FAR - hand_distance) / (FAR - NEAR)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `anchor + (p - src_anchor) * ratio`: the reach rescaling about a limb root.
fn rescale(p: Vec3, src_anchor: Vec3, anchor: Vec3, ratio: f32) -> Vec3 {
    add(anchor, scale(sub(p, src_anchor), ratio))
}

/// Solve options for stage 3.
///
/// Effector tracking has to dominate here: the pose prior is stage 1's output, which is already
/// the right *shape*, so the solve's only job is to put the effectors where the rescaled tracks
/// want them. The stock `SolveOptions::transfer()` weights hold the pose back hard enough to
/// leave a couple of centimetres on the table, which is enough to lose a clap.
///
/// Soft limits are off here on purpose: clamping to the target's limits is stage 6's job (see
/// SPEC.md, "Limits and cleanup"), and trading 4 mm of hand position for soft-limit relief at
/// this stage costs more than it buys. Hard limits are still enforced, by the solver's own
/// projection after every step.
///
/// Measured: with the stock weights a 10 cm clap retargeted to 0.8x arms lands 9.5 % wide of
/// the source hand-gap ratio; with these it lands inside 5 %.
pub fn transfer_options() -> SolveOptions {
    SolveOptions {
        iterations: 24,
        prior_weight: 0.01,
        root_prior_weight: 0.0,
        soft_limit_weight: 0.0,
        ..SolveOptions::transfer()
    }
}

/// [`transfer_options`] at the Live iteration budget (warm-started, causal).
pub fn live_options() -> SolveOptions {
    SolveOptions {
        iterations: 4,
        ..transfer_options()
    }
}

/// Effector tasks for one frame: rescaled positions and orientations plus strict contacts.
///
/// `w` is the source world pose and `contacts` its contact track, both at source scale.
pub fn effector_tasks(
    canonical: &Rig,
    target: &TargetRig,
    w: &WorldPose,
    contacts: &[Contact],
    sc: &Scaling,
) -> Vec<Task> {
    let mut tasks = Vec::with_capacity(16);
    let src_root = w.heads[0];
    let root = scale(src_root, sc.root);
    let body = |p: Vec3, ratio: f32| rescale(p, src_root, root, ratio);

    // Root.
    if let Some(t) = target.bone(&canonical.joints[0].name) {
        tasks.push(Task::position(t, Point::Head, root, POSITION_WEIGHT));
        push_orientation(&mut tasks, target, w, 0, t);
    }
    // Head, through the torso.
    if let (Some(s), Some(t)) = (canonical.index("head"), target.bone("head")) {
        tasks.push(Task::position(
            t,
            Point::Head,
            body(w.heads[s], sc.torso),
            POSITION_WEIGHT,
        ));
        push_orientation(&mut tasks, target, w, s, t);
    }
    // Feet, anchored at the hip.
    for (hip, foot) in [("thigh_l", "foot_l"), ("thigh_r", "foot_r")] {
        let (Some(sh), Some(sf)) = (canonical.index(hip), canonical.index(foot)) else {
            continue;
        };
        let Some(t) = target.bone(foot) else { continue };
        let anchor = body(w.heads[sh], sc.torso);
        tasks.push(Task::position(
            t,
            Point::Head,
            rescale(w.heads[sf], w.heads[sh], anchor, sc.leg),
            POSITION_WEIGHT,
        ));
        push_orientation(&mut tasks, target, w, sf, t);
    }
    // Hands: reach blended with proximity.
    let hands = ["hand_l", "hand_r"];
    let shoulders = ["upper_arm_l", "upper_arm_r"];
    let src: Vec<Option<usize>> = hands.iter().map(|n| canonical.index(n)).collect();
    if let (Some(sl), Some(sr)) = (src[0], src[1]) {
        let base: Vec<Vec3> = (0..2)
            .map(|k| {
                let sh = canonical.index(shoulders[k]).unwrap_or(0);
                let anchor = body(w.heads[sh], sc.torso);
                rescale(w.heads[src[k].unwrap_or(0)], w.heads[sh], anchor, sc.arm)
            })
            .collect();
        let mid_base = lerp(base[0], base[1], 0.5);
        let src_mid = lerp(w.heads[sl], w.heads[sr], 0.5);
        let pw = proximity_weight(distance(w.heads[sl], w.heads[sr]));
        for k in 0..2 {
            let Some(t) = target.bone(hands[k]) else {
                continue;
            };
            let s = src[k].unwrap_or(0);
            let prox = rescale(w.heads[s], src_mid, mid_base, sc.arm);
            tasks.push(Task::position(
                t,
                Point::Head,
                lerp(base[k], prox, pw),
                POSITION_WEIGHT,
            ));
            push_orientation(&mut tasks, target, w, s, t);
        }
    }
    // Contacts: strict, at the scaled world point the source is locked to.
    push_contact_tasks(
        canonical,
        target,
        contacts
            .iter()
            .map(|c| (c.effector.as_str(), scale(c.position, sc.root))),
        &mut tasks,
    );
    tasks
}

/// Strict contact tasks for `(effector name, world point)` pairs, appended to `tasks`.
///
/// The points are already in the target's world (see [`crate::root::scale_contacts`]). An
/// effector the mapping does not reach is skipped rather than mis-solved. Stage 6 re-uses this
/// so its penetration relaxation keeps the feet exactly where stage 3 planted them.
pub fn push_contact_tasks<'a>(
    canonical: &Rig,
    target: &TargetRig,
    contacts: impl IntoIterator<Item = (&'a str, Vec3)>,
    tasks: &mut Vec<Task>,
) {
    for (effector, position) in contacts {
        if let Some((t, point)) = contact_point(canonical, target, effector) {
            tasks.push(Task::contact(t, point, position));
        }
    }
}

/// Orientation task at the rest-aligned source rotation (exactly what stage 1 produced).
fn push_orientation(tasks: &mut Vec<Task>, target: &TargetRig, w: &WorldPose, s: usize, t: usize) {
    let goal = (w.rotations[s] * target.rest_offsets[t]).normalized();
    tasks.push(Task::orientation(t, goal, ORIENTATION_WEIGHT));
}

/// Canonical joint and point an effector (system bone) name acts on, on the source rig.
///
/// `None` for the effectors that are not bone-attached: the ground, the centre of mass and the
/// gaze target.
pub fn source_point(canonical: &Rig, effector: &str) -> Option<(usize, Point)> {
    let bone = canonical.system_bone(effector)?;
    match bone.placement {
        Placement::Head(s) => Some((s, Point::Head)),
        Placement::Tail(s) => Some((s, Point::Tail)),
        Placement::Marker(m) => {
            let marker = canonical.markers.get(m)?;
            Some((marker.joint, Point::Local(marker.local)))
        }
        _ => None,
    }
}

/// Target joint and point a canonical effector (system bone) name acts on.
pub fn contact_point(
    canonical: &Rig,
    target: &TargetRig,
    effector: &str,
) -> Option<(usize, Point)> {
    let (s, point) = source_point(canonical, effector)?;
    let t = target.target(s)?;
    // A marker's local offset is in the source bone's frame: rescale it to the target bone.
    let point = match point {
        Point::Local(p) => {
            let (sl, tl) = (canonical.joints[s].length, target.rig.joints[t].length);
            Point::Local(scale(p, if sl > 1e-6 { tl / sl } else { 1.0 }))
        }
        other => other,
    };
    Some((t, point))
}

/// Solve the target's effectors, with the pose already in `out` as warm start and prior.
pub fn resolve_effectors(
    canonical: &Rig,
    target: &TargetRig,
    solver: &mut WholeBody,
    w: &WorldPose,
    contacts: &[Contact],
    out: &mut Pose,
    opts: &SolveOptions,
) -> SolveReport {
    let sc = scaling(canonical, target);
    let tasks = effector_tasks(canonical, target, w, contacts, &sc);
    let prior = out.clone();
    solver.solve(
        &target.rig,
        out,
        &tasks,
        Some(&Prior {
            pose: &prior,
            confidence: &[],
        }),
        opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use crate::rotation::transfer_rotations;
    use mocap_rig::ik;
    use mocap_rig::kinematics::{fk, rest_pose};
    use mocap_rig::testutil::{Lcg, random_pose};

    fn setup(armature: Rig) -> (Rig, TargetRig, WholeBody) {
        let rig = Rig::canonical();
        let dst = TargetRig::automapped(&rig, armature).expect("a clone conforms");
        let solver = WholeBody::new(&dst.rig);
        (rig, dst, solver)
    }

    /// The invariant most likely to break silently: for an equal-proportion target every task
    /// is already satisfied, so the solve must not move the pose stage 1 produced.
    #[test]
    fn an_equal_proportion_target_solves_to_a_no_op_and_keeps_stage_ones_identity() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::mixamo(&rig)] {
            let (rig, dst, mut solver) = setup(armature);
            let mut rng = Lcg(404);
            let mut out = rest_pose(&dst.rig);
            for _ in 0..5 {
                let pose = random_pose(&rig, &mut rng, 0.3);
                let w = fk(&rig, &pose);
                transfer_rotations(&rig, &dst, &pose, &mut out);
                crate::root::scale_root(&rig, &dst, &pose, &mut out);
                let before = out.clone();
                let rep = resolve_effectors(
                    &rig,
                    &dst,
                    &mut solver,
                    &w,
                    &[],
                    &mut out,
                    &transfer_options(),
                );
                assert!(rep.position_rms < 1e-4, "residual {}", rep.position_rms);
                assert!(
                    distance(out.root_position, before.root_position) < 1e-5,
                    "pelvis"
                );
                for (s, t) in dst.pairs() {
                    let name = &rig.joints[s].name;
                    assert!(
                        out.rotations[t].angle_to(pose.rotations[s]) < 1e-3,
                        "{name}"
                    );
                    assert!(
                        fixture::angle_between(out.rotations[t], pose.rotations[s]) < 1e-4,
                        "{name}"
                    );
                }
            }
        }
    }

    #[test]
    fn planted_contacts_stay_planted() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::proportioned(&rig, Group::Leg, 1.2)] {
            let (rig, dst, mut solver) = setup(armature);
            let sc = scaling(&rig, &dst);
            let mut rng = Lcg(808);
            let mut out = rest_pose(&dst.rig);
            for _ in 0..3 {
                let pose = random_pose(&rig, &mut rng, 0.25);
                let w = fk(&rig, &pose);
                let contacts: Vec<Contact> = ["ik_foot_l", "ik_foot_r"]
                    .iter()
                    .map(|e| Contact {
                        effector: (*e).into(),
                        position: w.heads[rig.idx(&e[3..])],
                        confidence: 1.0,
                    })
                    .collect();
                transfer_rotations(&rig, &dst, &pose, &mut out);
                crate::root::scale_root(&rig, &dst, &pose, &mut out);
                let rep = resolve_effectors(
                    &rig,
                    &dst,
                    &mut solver,
                    &w,
                    &contacts,
                    &mut out,
                    &transfer_options(),
                );
                assert!(rep.strict_max < 1e-3, "contact error {}", rep.strict_max);
                let wt = fk(&dst.rig, &out);
                for c in &contacts {
                    let (t, _) = contact_point(&rig, &dst, &c.effector).expect("foot effector");
                    assert!(
                        distance(wt.heads[t], scale(c.position, sc.root)) < 1e-3,
                        "{}",
                        c.effector
                    );
                }
            }
        }
    }

    /// Hand-to-hand proximity is preserved as a *ratio* of the arm span, not in metres.
    #[test]
    fn a_clap_keeps_the_hand_distance_as_a_fraction_of_the_arm_span() {
        let rig = Rig::canonical();
        let (rig, dst, mut solver) = setup(fixture::proportioned(&rig, Group::Arm, 0.8));
        let sc = scaling(&rig, &dst);
        assert!((sc.arm - 0.8).abs() < 1e-5, "arm ratio");
        // A synthetic clap: both hands brought to a point 10 cm apart in front of the chest.
        let mut pose = rest_pose(&rig);
        let mut w = fk(&rig, &pose);
        let chest = w.heads[rig.idx("chest")];
        for (side, sign) in [("l", 1.0f32), ("r", -1.0)] {
            let goal = [sign * 0.05, chest[1], chest[2] + 0.35];
            ik::two_bone(
                &rig,
                &mut pose,
                &mut w,
                rig.idx(&format!("upper_arm_{side}")),
                rig.idx(&format!("forearm_{side}")),
                goal,
                None,
                1.0,
            );
        }
        let w = fk(&rig, &pose);
        let (hl, hr) = (rig.idx("hand_l"), rig.idx("hand_r"));
        let src_gap = distance(w.heads[hl], w.heads[hr]);
        assert!(src_gap < NEAR, "the clap must be inside the proximity band");

        let mut out = rest_pose(&dst.rig);
        transfer_rotations(&rig, &dst, &pose, &mut out);
        crate::root::scale_root(&rig, &dst, &pose, &mut out);
        resolve_effectors(
            &rig,
            &dst,
            &mut solver,
            &w,
            &[],
            &mut out,
            &transfer_options(),
        );
        let wt = fk(&dst.rig, &out);
        let (tl, tr) = (
            dst.bone("hand_l").expect("l"),
            dst.bone("hand_r").expect("r"),
        );
        let dst_gap = distance(wt.heads[tl], wt.heads[tr]);
        let span = |rig: &Rig| {
            2.0 * (crate::target::span(rig, "upper_arm_l") + crate::target::span(rig, "forearm_l"))
        };
        let (src_ratio, dst_ratio) = (src_gap / span(&rig), dst_gap / span(&dst.rig));
        assert!(
            (dst_ratio - src_ratio).abs() <= 0.05 * src_ratio,
            "hand_l: {src_ratio} became {dst_ratio}"
        );
    }

    #[test]
    fn the_live_budget_is_smaller_than_the_transfer_one() {
        assert!(live_options().iterations < transfer_options().iterations);
        assert_eq!(live_options().smoothness, transfer_options().smoothness);
    }

    #[test]
    fn proximity_weight_is_one_when_touching_and_zero_when_far_apart() {
        assert_eq!(proximity_weight(0.0), 1.0);
        assert_eq!(proximity_weight(NEAR), 1.0);
        assert_eq!(proximity_weight(FAR), 0.0);
        assert_eq!(proximity_weight(2.0), 0.0);
        let mid = proximity_weight(0.5 * (NEAR + FAR));
        assert!((mid - 0.5).abs() < 1e-6, "halfway");
    }

    #[test]
    fn reach_rescaling_puts_a_shorter_arm_proportionally_short_of_the_source() {
        let rig = Rig::canonical();
        let (rig, dst, _) = setup(fixture::proportioned(&rig, Group::Arm, 0.5));
        let sc = scaling(&rig, &dst);
        // Arms out to the side, hands far apart, so reach rather than proximity governs.
        let pose = rest_pose(&rig);
        let w = fk(&rig, &pose);
        assert_eq!(
            proximity_weight(distance(
                w.heads[rig.idx("hand_l")],
                w.heads[rig.idx("hand_r")]
            )),
            0.0
        );
        let tasks = effector_tasks(&rig, &dst, &w, &[], &sc);
        let t = dst.bone("hand_l").expect("hand_l");
        let goal = tasks
            .iter()
            .find_map(|task| match (task.joint == t, task.goal) {
                (true, mocap_rig::solver::Goal::Position(p)) => Some(p),
                _ => None,
            })
            .expect("a hand position task");
        let shoulder = w.heads[rig.idx("upper_arm_l")];
        let want = add(
            shoulder,
            scale(sub(w.heads[rig.idx("hand_l")], shoulder), 0.5),
        );
        assert!(distance(goal, want) < 1e-5, "hand_l");
    }

    #[test]
    fn a_contact_on_an_unmapped_effector_is_ignored_rather_than_mis_solved() {
        let rig = Rig::canonical();
        let (rig, dst, _) = setup(rig.clone());
        let sc = scaling(&rig, &dst);
        let w = fk(&rig, &rest_pose(&rig));
        let contacts = vec![Contact {
            effector: "no_such_effector".into(),
            position: [0.0; 3],
            confidence: 1.0,
        }];
        assert!(contact_point(&rig, &dst, "no_such_effector").is_none());
        let with = effector_tasks(&rig, &dst, &w, &contacts, &sc);
        let without = effector_tasks(&rig, &dst, &w, &[], &sc);
        assert_eq!(with.len(), without.len());
    }
}
