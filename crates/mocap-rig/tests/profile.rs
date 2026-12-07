//! The toe-less rig profile end to end (SPEC.md, "Rig profiles"): it loads, it solves in both
//! modes, and it exports. `RIG-5`.
//!
//! What is asserted here is the part the profile could plausibly break — the solve, which
//! resolves the foot's forward pivot through a bone the rig does not have. The two decisions
//! the profile had to make are pinned next to the data, in
//! `rig::tests::the_toeless_profile_folds_the_toe_into_the_foot_and_keeps_its_pivot`:
//! `ik_toe` is re-placed at the foot's tail (the ball), and the contact slots stay two per foot.

use mocap_core::math::{Quat, Vec3, add, distance};
use mocap_core::pose::Pose;
use mocap_core::stream::{Frame, Space, Subject};
use mocap_core::topology;
use mocap_rig::canonical::{CanonicalOptions, LiveSolver, measure, observe, solve_clip_with};
use mocap_rig::{Rig, fk, rest_pose};

fn frame_of(rig: &Rig, i: u64, pose: &Pose) -> Frame {
    let mut f = Frame::new("t", i, i as f64 / 30.0);
    let mut s = Subject::new(1);
    s.body = Some(observe(rig, pose, false));
    f.subjects.push(s);
    f
}

/// A synthetic stride: alternating hip swing with the root moving forward.
fn walk(rig: &Rig, frames: usize) -> Vec<Frame> {
    (0..frames)
        .map(|i| {
            let mut p = rest_pose(rig);
            let ph = i as f32 * 0.25;
            for (k, s) in [("l", 1.0f32), ("r", -1.0f32)] {
                let th = rig.idx(&format!("thigh_{k}"));
                let sh = rig.idx(&format!("shin_{k}"));
                p.rotations[th] = Quat::from_axis_angle([1.0, 0.0, 0.0], -0.4 * s * ph.sin());
                p.rotations[sh] =
                    Quat::from_axis_angle([1.0, 0.0, 0.0], 0.3 * (1.0 + (ph + s).sin()));
            }
            p.root_position[2] += i as f32 * 0.02;
            frame_of(rig, i as u64, &p)
        })
        .collect()
}

/// Cheap Transfer options with smoothing off, as the contact tests in `canonical.rs` use:
/// bidirectional smoothing of the effector tracks is a Transfer-only difference by design and
/// with it on it is what a Transfer/Live comparison measures.
fn small_windows() -> CanonicalOptions {
    CanonicalOptions {
        window: 4,
        overlap: 1,
        smoothing_sigma: 0.0,
        ..Default::default()
    }
}

/// A clip that lowers the body onto the ground and lifts it clear again.
fn touchdown(rig: &Rig, planted: usize) -> Vec<Frame> {
    let lifts: Vec<f32> = [0.25, 0.12]
        .into_iter()
        .chain(std::iter::repeat_n(0.0, planted))
        .chain([0.12, 0.25])
        .collect();
    lifts
        .iter()
        .enumerate()
        .map(|(i, lift)| {
            let mut p = rest_pose(rig);
            p.root_position[1] += lift;
            frame_of(rig, i as u64, &p)
        })
        .collect()
}

/// Transfer: the clip solves, every frame carries the profile's bone count, and the planned
/// contacts are the same four pivot effectors over the same frames as on the full rig — the
/// forward one now being the ball. A lost contact slot would show up here as a missing
/// `ik_toe_*` or a shifted interval.
#[test]
fn a_toeless_rig_plans_the_same_contacts_in_transfer_as_the_full_rig() {
    let plan = |rig: &Rig| {
        let frames = touchdown(rig, 3);
        let out = solve_clip_with(rig, &small_windows(), &frames, 1, &mut |_, _| true)
            .expect("not cancelled");
        assert_eq!(out.len(), frames.len());
        for f in &out {
            assert_eq!(f.pose.rotations.len(), rig.len());
            assert_eq!(f.skeleton_id, topology::CANONICAL_BODY);
        }
        out.iter()
            .map(|f| {
                let mut e: Vec<&str> = f.contacts.iter().map(|c| c.effector.as_str()).collect();
                e.sort_unstable();
                e.join(",")
            })
            .collect::<Vec<_>>()
    };
    let full = plan(&Rig::canonical());
    assert!(
        full.iter().any(|e| e.contains("ik_toe_l")),
        "the clip plants no toe pivot on the full rig either: {full:?}"
    );
    assert_eq!(plan(&Rig::toeless()), full);
}

/// Transfer also solves a moving clip, where nothing is planted: the profile is not only
/// exercised on a standing pose.
#[test]
fn a_toeless_rig_solves_a_walk_in_transfer() {
    let rig = Rig::toeless();
    let frames = walk(&rig, 12);
    let out = solve_clip_with(&rig, &small_windows(), &frames, 1, &mut |_, _| true)
        .expect("not cancelled");
    assert_eq!(out.len(), frames.len());
    let w = fk(&rig, &out[6].pose);
    let (hip, ankle) = (rig.idx("thigh_l"), rig.idx("foot_l"));
    let leg = rig.joints[rig.idx("shin_l")].length + rig.joints[hip].length;
    assert!(
        distance(w.heads[hip], w.heads[ankle]) <= leg + 1e-3,
        "the leg stretched"
    );
}

/// Live: the same clip solves causally, and the contact gate still reads four pivots per frame
/// — two per foot — from the measured anchors, exactly as on the full rig.
#[test]
fn a_toeless_rig_solves_causally_and_the_gate_still_reads_four_pivots() {
    let rig = Rig::toeless();
    let mut live = LiveSolver::new(rig.clone(), CanonicalOptions::default());
    let mut solved = 0;
    for f in walk(&rig, 12) {
        solved += live.frame(&f).len();
    }
    assert_eq!(solved, 12);
    let r = live.contact_report(1).expect("a report for the track");
    assert_eq!(r.measured + r.anchored + r.fell_back, 4);
    // `canonical55` carries neither a heel marker nor a toe tip, so every pivot comes off its
    // measured anchor — the ankle for the heel, and for the ball the ankle as well, because
    // the toe-less profile folds the forward pivot's anchor into the foot.
    assert_eq!((r.measured, r.anchored, r.fell_back), (0, 4, 0));
    assert_eq!(r.fallback_frames, 0);
}

/// The measurement side of the fold: a `canonical55` observation is mapped by *name*, so the
/// stream's toe measurement is dropped rather than silently landing on the next bone along.
///
/// This is the one thing the profile does lose, stated: a source that measures the big toe has
/// nowhere to put it, because the ball is 6.7 cm behind the toe tip and writing one onto the
/// other would be a systematic error in the contact gate's first tier. The gate's second tier
/// — the measured ankle plus the solved ankle-to-ball offset — is what covers it instead.
#[test]
fn the_toe_measurement_is_dropped_rather_than_landing_on_another_bone() {
    let full = Rig::canonical();
    let rig = Rig::toeless();
    let names = topology::canonical_body_names();
    let toe_id = names.iter().position(|n| n == "toe_l").expect("toe_l") as u16;

    // Observed on the full rig (55 joints, canonical ids), measured on the toe-less one.
    let pose = rest_pose(&full);
    let f = {
        let mut f = Frame::new("t", 0, 0.0);
        let mut s = Subject::new(1);
        s.body = Some(observe(&full, &pose, true));
        f.subjects.push(s);
        f
    };
    let body = f.subjects[0].body.as_ref().expect("body");
    assert_eq!(body.space, Space::World);
    assert_eq!(body.joints.len(), 55);
    let m = measure(&rig, &f, &f.subjects[0]).expect("world-space");
    assert_eq!(m.rotations.len(), 53);

    // Every bone the toe-less rig has got its own measurement, not its neighbour's.
    let w = fk(&full, &pose);
    for (i, j) in rig.joints.iter().enumerate() {
        let want = w.heads[full.idx(&j.name)];
        let got = m
            .targets
            .iter()
            .find(|t| t.joint == i)
            .map(|t| t.position)
            .unwrap_or_else(|| panic!("{} has no measurement", j.name));
        assert!(distance(got, want) < 1e-6, "{} got {got:?}", j.name);
    }
    // And the toe's own measurement went nowhere: 55 in, 53 out.
    assert_eq!(m.targets.len(), 53);
    assert!(body.joints.iter().any(|j| j.joint_id == toe_id));

    // The full rig observes itself with the same ids, so nothing above is profile-specific.
    let ids: Vec<u16> = observe(&full, &pose, false)
        .joints
        .iter()
        .map(|j| j.joint_id)
        .collect();
    assert_eq!(ids, (0..55u16).collect::<Vec<_>>());
}

/// Export: the exported skeleton is the bones the profile has, plus `root`, in canonical order.
#[test]
fn a_toeless_rig_exports_its_own_bone_set_plus_root() {
    let rig = Rig::toeless();
    let want: Vec<String> = std::iter::once("root".to_string())
        .chain(
            topology::canonical_body_names()
                .into_iter()
                .filter(|n| !n.starts_with("toe_")),
        )
        .collect();
    assert_eq!(rig.exported_names(), want);
    assert_eq!(want.len(), 54);
}

/// A toe-less rig poses and FKs like the full one: the bones it shares land in the same place,
/// because the profile only drops leaves and keeps every rest transform.
#[test]
fn the_shared_bones_land_where_the_full_rig_puts_them() {
    let full = Rig::canonical();
    let rig = Rig::toeless();
    let mut a = rest_pose(&full);
    let mut b = rest_pose(&rig);
    for (name, angle) in [("thigh_l", -0.5f32), ("shin_l", 0.6), ("foot_l", 0.2)] {
        let q = Quat::from_axis_angle([1.0, 0.0, 0.0], angle);
        a.rotations[full.idx(name)] = q;
        b.rotations[rig.idx(name)] = q;
    }
    let shift: Vec3 = [0.1, -0.05, 0.2];
    a.root_position = add(a.root_position, shift);
    b.root_position = add(b.root_position, shift);
    let (wa, wb) = (fk(&full, &a), fk(&rig, &b));
    for (i, j) in rig.joints.iter().enumerate() {
        assert!(
            distance(wb.heads[i], wa.heads[full.idx(&j.name)]) < 1e-6,
            "{}",
            j.name
        );
    }
    // The ball of the foot is the toe-less rig's forward-most foot point, and it is where the
    // full rig's toe head is.
    assert!(
        distance(
            wb.tail(&rig, rig.idx("foot_l")),
            wa.heads[full.idx("toe_l")]
        ) < 1e-6
    );
}
