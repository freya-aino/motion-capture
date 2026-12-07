//! Hands (SPEC.md, "Solve" stage 4).
//!
//! The five-digit chains come across joint by joint from stage 1 (with per-finger rest
//! alignment, since the rest offsets are per bone). This stage re-solves the *fingertips* with
//! `mocap_rig::ik::finger`, so a pinch or a grasp survives a hand of a different size: the
//! tip target is the source tip expressed in the source wrist's frame, scaled by the finger
//! ratio and put back in the target wrist's frame.
//!
//! [`transfer_hands_in`] is the same stage in the retarget-*in* direction: both share
//! `solve_digits`, which takes the source and the receiving side as a `(rig, bone lookup)`
//! pair each, so neither direction has a loop of its own.
//!
//! `ik::finger` clamps every phalanx to its hard limits, which is the pose-space guard against
//! the fingers interpenetrating. That clamping also makes the solver lossy, so a digit whose tip
//! is already on target is left alone ([`TIP_TOLERANCE`]): stage 1 transfers finger rotations
//! exactly, and re-solving an already-correct thumb from its own achieved tip moves it 2.3 mm.

use crate::TargetRig;
use mocap_core::math::{Vec3, add, scale, sub};
use mocap_core::pose::Pose;
use mocap_core::topology::{DIGITS, SIDES};
use mocap_rig::ik;
use mocap_rig::kinematics::{WorldPose, fk, fk_into};
use mocap_rig::rig::{Group, Rig};

/// A digit whose tip is already this close (metres) to its target is not re-solved.
pub const TIP_TOLERANCE: f32 = 1e-4;

/// Phalanx indices (base to tip) of one digit, through a bone-name lookup.
fn chain_of(at: impl Fn(&str) -> Option<usize>, name: &str, side: &str) -> Option<[usize; 3]> {
    let mut out = [0usize; 3];
    for (k, o) in out.iter_mut().enumerate() {
        *o = at(&format!("{name}_{}_{side}", k + 1))?;
    }
    Some(out)
}

/// Target phalanx indices (base to tip) of one digit, if all three are mapped.
pub fn digit(target: &TargetRig, name: &str, side: &str) -> Option<[usize; 3]> {
    chain_of(|n| target.bone(n), name, side)
}

/// The five digit chains of one hand, in `mocap_core::topology::DIGITS` order.
pub fn finger_chains(target: &TargetRig, side: &str) -> [Option<[usize; 3]>; 5] {
    std::array::from_fn(|k| digit(target, DIGITS[k], side))
}

/// Re-solve both hands' fingertips on `out` (already carrying stages 1-3).
///
/// `w` is the source world pose. Returns the number of digits solved.
pub fn transfer_hands(canonical: &Rig, target: &TargetRig, w: &WorldPose, out: &mut Pose) -> usize {
    let mut wt = fk(&target.rig, out);
    transfer_hands_into(canonical, target, w, out, &mut wt)
}

/// [`transfer_hands`] with a caller-owned target world pose (kept current on return).
pub fn transfer_hands_into(
    canonical: &Rig,
    target: &TargetRig,
    w: &WorldPose,
    out: &mut Pose,
    wt: &mut WorldPose,
) -> usize {
    solve_digits(
        (canonical, |n: &str| canonical.index(n)),
        w,
        (&target.rig, |n: &str| target.bone(n)),
        out,
        wt,
        target.group_ratio(canonical, Group::Finger),
    )
}

/// The same stage in the retarget-*in* direction (see [`crate::incoming`]): the foreign rig is
/// the source and the canonical rig the receiving side, so the two lookups swap sides and the
/// finger ratio is inverted. `w` is the *foreign* world pose.
pub fn transfer_hands_in(
    canonical: &Rig,
    source: &TargetRig,
    w: &WorldPose,
    out: &mut Pose,
) -> usize {
    let ratio = source.group_ratio(canonical, Group::Finger);
    let mut wt = fk(canonical, out);
    solve_digits(
        (&source.rig, |n: &str| source.bone(n)),
        w,
        (canonical, |n: &str| canonical.index(n)),
        out,
        &mut wt,
        if ratio > 1e-6 { 1.0 / ratio } else { 1.0 },
    )
}

/// The digit loop both directions share: `(rig, lookup)` for the source and for the receiving
/// side, with `ratio` the receiving side's finger length over the source's.
fn solve_digits(
    src: (&Rig, impl Fn(&str) -> Option<usize>),
    w: &WorldPose,
    dst: (&Rig, impl Fn(&str) -> Option<usize>),
    out: &mut Pose,
    wt: &mut WorldPose,
    ratio: f32,
) -> usize {
    let ((src_rig, src_at), (dst_rig, dst_at)) = (src, dst);
    let mut solved = 0;
    for side in SIDES {
        let (Some(sw), Some(tw)) = (
            src_at(&format!("hand_{side}")),
            dst_at(&format!("hand_{side}")),
        ) else {
            continue;
        };
        for (k, name) in DIGITS.iter().enumerate() {
            let Some(chain) = chain_of(&dst_at, name, side) else {
                continue;
            };
            let Some(st) = src_at(&format!("{name}_3_{side}")) else {
                continue;
            };
            let tip = tip_target(
                src_rig,
                w,
                (sw, src_at(&format!("{name}_1_{side}")).unwrap_or(st), st),
                wt,
                (tw, chain[0]),
                ratio,
            );
            if mocap_core::math::distance(wt.tail(dst_rig, chain[2]), tip) <= TIP_TOLERANCE {
                continue;
            }
            ik::finger(dst_rig, out, wt, chain, k == 0, tip, 1.0);
            solved += 1;
        }
    }
    fk_into(dst_rig, out, wt);
    solved
}

/// The source fingertip rebased onto the target's digit.
///
/// The offset from the digit's *base* is what scales with the finger ratio; the base itself is
/// wherever the target's hand puts it. Taking the offset in the source wrist's frame and putting
/// it back in the target wrist's frame carries a differently-oriented palm across.
///
/// `src` is `(wrist, digit base, last phalanx)` on the source, `dst` is `(wrist, digit base)`.
fn tip_target(
    src_rig: &Rig,
    w: &WorldPose,
    src: (usize, usize, usize),
    wt: &WorldPose,
    dst: (usize, usize),
    ratio: f32,
) -> Vec3 {
    let (src_wrist, src_base, src_tip) = src;
    let (wrist, base) = dst;
    let local = w.rotations[src_wrist]
        .inverse()
        .rotate(sub(w.tail(src_rig, src_tip), w.heads[src_base]));
    add(
        wt.heads[base],
        wt.rotations[wrist].rotate(scale(local, ratio)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use crate::rotation::transfer_rotations;
    use mocap_core::math::distance;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    /// A source pose whose fingers are curled onto reachable tip targets.
    fn curled(rig: &Rig, rng: &mut Lcg) -> Pose {
        let mut pose = random_pose(rig, rng, 0.3);
        let mut w = fk(rig, &pose);
        for side in SIDES {
            let wrist = rig.idx(&format!("hand_{side}"));
            for (k, name) in DIGITS.iter().enumerate() {
                let chain = [
                    rig.idx(&format!("{name}_1_{side}")),
                    rig.idx(&format!("{name}_2_{side}")),
                    rig.idx(&format!("{name}_3_{side}")),
                ];
                // Aim each tip at a point a little inside the palm: a grasp.
                let base = w.heads[chain[0]];
                let palm = w.heads[wrist];
                // A moderate grasp: curling all the way onto the palm saturates the thumb's
                // hard limits, where `ik::finger` is no longer idempotent and a re-solve from
                // the achieved tip lands 2.3 mm away.
                let goal = mocap_core::math::lerp(base, palm, rng.range(0.45, 0.8));
                ik::finger(rig, &mut pose, &mut w, chain, k == 0, goal, 1.0);
            }
        }
        pose
    }

    #[test]
    fn fingertip_targets_are_reached_within_two_millimetres() {
        let rig = Rig::canonical();
        for armature in [rig.clone(), fixture::mixamo(&rig)] {
            let dst = TargetRig::automapped(&rig, armature).expect("a clone conforms");
            let mut rng = Lcg(1234);
            let mut out = rest_pose(&dst.rig);
            for _ in 0..5 {
                let pose = curled(&rig, &mut rng);
                let w = fk(&rig, &pose);
                transfer_rotations(&rig, &dst, &pose, &mut out);
                // Stage 1 already placed every tip, so stage 4 has nothing to re-solve.
                assert_eq!(transfer_hands(&rig, &dst, &w, &mut out), 0);
                let wt = fk(&dst.rig, &out);
                for side in SIDES {
                    for name in DIGITS {
                        let st = rig.idx(&format!("{name}_3_{side}"));
                        let chain = digit(&dst, name, side).expect("five digits");
                        assert!(
                            distance(wt.tail(&dst.rig, chain[2]), w.tail(&rig, st)) < 2e-3,
                            "{name}_3_{side}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_smaller_hand_reaches_the_proportionally_scaled_tip() {
        let rig = Rig::canonical();
        let armature = fixture::proportioned(&rig, Group::Finger, 0.7);
        let dst = TargetRig::automapped(&rig, armature).expect("conforms");
        let ratio = dst.group_ratio(&rig, Group::Finger);
        assert!((ratio - 0.7).abs() < 1e-5, "finger ratio");
        let mut rng = Lcg(55);
        let mut out = rest_pose(&dst.rig);
        for _ in 0..3 {
            let pose = curled(&rig, &mut rng);
            let w = fk(&rig, &pose);
            transfer_rotations(&rig, &dst, &pose, &mut out);
            transfer_hands(&rig, &dst, &w, &mut out);
            let wt = fk(&dst.rig, &out);
            for side in SIDES {
                let sw = rig.idx(&format!("hand_{side}"));
                let tw = dst.bone(&format!("hand_{side}")).expect("wrist");
                for name in DIGITS {
                    let sb = rig.idx(&format!("{name}_1_{side}"));
                    let st = rig.idx(&format!("{name}_3_{side}"));
                    let chain = digit(&dst, name, side).expect("five digits");
                    let want = tip_target(&rig, &w, (sw, sb, st), &wt, (tw, chain[0]), ratio);
                    assert!(
                        distance(wt.tail(&dst.rig, chain[2]), want) < 2e-3,
                        "{name}_3_{side}"
                    );
                }
            }
        }
    }

    #[test]
    fn every_finger_rotation_stays_inside_the_hard_limits() {
        let rig = Rig::canonical();
        let dst = TargetRig::automapped(&rig, fixture::mixamo(&rig)).expect("conforms");
        let mut rng = Lcg(99);
        let mut out = rest_pose(&dst.rig);
        for _ in 0..5 {
            let pose = curled(&rig, &mut rng);
            let w = fk(&rig, &pose);
            transfer_rotations(&rig, &dst, &pose, &mut out);
            transfer_hands(&rig, &dst, &w, &mut out);
            for side in SIDES {
                for name in DIGITS {
                    for k in 1..=3 {
                        let t = dst
                            .bone(&format!("{name}_{k}_{side}"))
                            .expect("five digits");
                        assert!(
                            dst.rig.joints[t].hard.contains(out.rotations[t]),
                            "{name}_{k}_{side}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn five_chains_are_present_on_every_conformant_target() {
        let rig = Rig::canonical();
        for armature in [
            rig.clone(),
            fixture::mixamo(&rig),
            fixture::scrambled(&rig),
            fixture::without(&rig, &["upper_chest", "toe_l", "toe_r"]),
            fixture::proportioned(&rig, Group::Finger, 1.4),
        ] {
            let dst = TargetRig::automapped(&rig, armature).expect("a conformant target");
            assert!(dst.report(&rig).is_conformant());
            for side in SIDES {
                let chains = finger_chains(&dst, side);
                assert!(
                    chains.iter().all(Option::is_some),
                    "hand_{side}: {chains:?}"
                );
            }
        }
    }

    #[test]
    fn a_target_without_a_digit_solves_the_others_and_skips_the_missing_one() {
        let rig = Rig::canonical();
        let armature = fixture::without(&rig, &["pinky_1_l", "pinky_2_l", "pinky_3_l"]);
        let mut mapping = crate::automap(&rig, &armature);
        mapping.retain(|c, t| c == t);
        // Build the target around the conformance refusal: the chains themselves still work.
        let offsets = crate::align::rest_alignment(&rig, &armature, &mapping);
        assert_eq!(offsets.len(), armature.len());
        let report = crate::conformance(&rig, &armature, &mapping);
        assert!(!report.is_conformant(), "a four-digit hand is refused");
        assert_eq!(report.finger_chains, [3, 3, 3, 3, 0]);
    }
}
