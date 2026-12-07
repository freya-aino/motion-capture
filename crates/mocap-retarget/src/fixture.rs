//! Test fixtures: proportioned, renamed and restructured clones of the Canonical Rig.
//!
//! The crate ships no external assets, so every target skeleton in the tests is derived from
//! `Rig::canonical()`. Only the public fields of `Rig` are editable, so a clone's name lookup
//! table still names the *canonical* bones after its joints are renamed; every fixture here
//! repairs it with `Rig::reindex` (`RIG-9`), the way [`crate::target::build`] does, so a
//! fixture answers `Rig::index` for the bones it actually has.

use crate::target::span;
use mocap_core::math::{Quat, sub};
use mocap_rig::rig::{Group, Joint, Proportions, Rig};

/// Rename every joint through `f`, repairing the name index afterwards (see module docs).
pub fn renamed(rig: &Rig, f: impl Fn(&str) -> String) -> Rig {
    let mut out = rig.clone();
    for j in out.joints.iter_mut() {
        j.name = f(&j.name);
    }
    out.reindex();
    out
}

/// A Mixamo-named clone (`mixamorig:LeftForeArm`, ...). Bones with no Mixamo equivalent
/// (`jaw`) keep a vendor-ish name of their own.
pub fn mixamo(rig: &Rig) -> Rig {
    renamed(rig, |n| format!("mixamorig:{}", mixamo_name(n)))
}

fn side(n: &str) -> (&str, &'static str) {
    if let Some(b) = n.strip_suffix("_l") {
        (b, "Left")
    } else if let Some(b) = n.strip_suffix("_r") {
        (b, "Right")
    } else {
        (n, "")
    }
}

fn mixamo_name(n: &str) -> String {
    let (base, s) = side(n);
    match base {
        "pelvis" => "Hips".into(),
        "spine" => "Spine".into(),
        "chest" => "Spine1".into(),
        "upper_chest" => "Spine2".into(),
        "neck" => "Neck".into(),
        "head" => "Head".into(),
        "jaw" => "JawRoot".into(),
        "eye" => format!("{s}Eye"),
        "clavicle" => format!("{s}Shoulder"),
        "upper_arm" => format!("{s}Arm"),
        "forearm" => format!("{s}ForeArm"),
        "hand" => format!("{s}Hand"),
        "thigh" => format!("{s}UpLeg"),
        "shin" => format!("{s}Leg"),
        "foot" => format!("{s}Foot"),
        "toe" => format!("{s}ToeBase"),
        d => {
            // `<digit>_<i>`.
            let (digit, i) = d.split_once('_').expect("digit phalanx");
            let mut c = digit.chars();
            let cap: String = c
                .next()
                .map(|f| f.to_uppercase().to_string())
                .unwrap_or_default()
                + c.as_str();
            format!("{s}Hand{cap}{i}")
        }
    }
}

/// A clone whose bone names carry no information at all (`b00`, `b31`, ...), shuffled so the
/// names do not even follow topology order. Only the structure is left to map on.
pub fn scrambled(rig: &Rig) -> Rig {
    let n = rig.len();
    let mut out = rig.clone();
    for (i, j) in out.joints.iter_mut().enumerate() {
        // A fixed co-prime shuffle: name `i` is unrelated to position `i`.
        j.name = format!("b{:02}", (i * 37 + 11) % n);
    }
    out.reindex();
    out
}

/// Append an undriven helper bone (twist, roll, tweak) parented to `parent`.
pub fn with_helper(rig: &Rig, name: &str, parent: &str) -> Rig {
    let mut out = rig.clone();
    let p = out.index(parent).expect("fixture parent exists");
    let i = out.joints.len();
    let template = out.joints[p].clone();
    out.joints.push(Joint {
        name: name.into(),
        parent: Some(p),
        children: vec![],
        rest_rotation: template.rest_rotation,
        rest_head: template.rest_head,
        length: template.length * 0.5,
        rest_local: Quat::IDENTITY,
        rest_offset: [0.0; 3],
        group: template.group,
        optional: true,
        rotation_order: template.rotation_order,
        hard: template.hard,
        soft: template.soft,
        mirror: i,
        baseline: vec![],
    });
    out.joints[p].children.push(i);
    out.reindex();
    out
}

/// Drop `names` (and nothing else) from the rig, reparenting their children to their parents.
///
/// Panics if a name is absent, so a typo in a fixture fails loudly.
pub fn without(rig: &Rig, names: &[&str]) -> Rig {
    let drop: Vec<usize> = names
        .iter()
        .map(|n| rig.index(n).unwrap_or_else(|| panic!("no bone '{n}'")))
        .collect();
    // New parent of each kept joint: the nearest kept ancestor.
    let keep: Vec<usize> = (0..rig.len()).filter(|i| !drop.contains(i)).collect();
    let new_index = |i: usize| keep.iter().position(|&k| k == i);
    let mut joints: Vec<Joint> = Vec::with_capacity(keep.len());
    for &i in &keep {
        let mut j = rig.joints[i].clone();
        let mut p = rig.joints[i].parent;
        while let Some(q) = p {
            if !drop.contains(&q) {
                break;
            }
            p = rig.joints[q].parent;
        }
        j.parent = p.and_then(new_index);
        j.mirror = new_index(rig.joints[i].mirror).unwrap_or(joints.len());
        joints.push(j);
    }
    derive_children(&mut joints);
    // Re-derive the local rest transforms against the new parents (world rest is unchanged).
    for i in 0..joints.len() {
        let (rot, head) = (joints[i].rest_rotation, joints[i].rest_head);
        let (local, offset) = match joints[i].parent {
            Some(p) => {
                let pr = joints[p].rest_rotation.inverse();
                (pr * rot, pr.rotate(sub(head, joints[p].rest_head)))
            }
            None => (rot, head),
        };
        joints[i].rest_local = local;
        joints[i].rest_offset = offset;
    }
    let mut out = rig.clone();
    out.joints = joints;
    out.system.clear();
    out.markers.clear();
    out.reindex();
    out
}

/// Split the segment above `child` in two by inserting an undriven bone at `child`'s head.
///
/// The new bone takes `child`'s rest frame and half its length, and `child` hangs off it with
/// no offset at all, so every *mapped* bone keeps the rest head it had: the chain is one
/// segment longer and the geometry is unchanged, which is the shape `mocap-io`'s BVH case uses
/// for "an extra unmapped segment".
///
/// Panics if `child` is absent or is the root.
pub fn inserted(rig: &Rig, name: &str, child: &str) -> Rig {
    let c = rig
        .index(child)
        .unwrap_or_else(|| panic!("no bone '{child}'"));
    let p = rig.joints[c]
        .parent
        .expect("the root has no segment above it");
    // The extra bone takes `child`'s slot, so parents still precede children.
    let shift = |i: usize| if i < c { i } else { i + 1 };
    let extra = Joint {
        name: name.into(),
        parent: Some(p),
        children: vec![],
        rest_local: rig.joints[c].rest_local,
        rest_offset: rig.joints[c].rest_offset,
        length: rig.joints[c].length * 0.5,
        optional: true,
        mirror: c,
        baseline: vec![],
        ..rig.joints[c].clone()
    };
    let mut joints: Vec<Joint> = Vec::with_capacity(rig.len() + 1);
    for (i, j) in rig.joints.iter().enumerate() {
        if i == c {
            joints.push(extra.clone());
        }
        let mut j = j.clone();
        j.parent = if i == c { Some(c) } else { j.parent.map(shift) };
        j.mirror = shift(j.mirror);
        if i == c {
            // The extra bone already carries the offset, so `child` sits on top of it.
            j.rest_local = Quat::IDENTITY;
            j.rest_offset = [0.0; 3];
        }
        joints.push(j);
    }
    // Re-derive the child lists from the parents rather than shifting the old ones: `child`'s
    // former parent must now name the inserted bone instead of `child`, and a bone left in two
    // child lists is a hierarchy with two parents, which Blender's glTF importer refuses
    // outright (`assert vnodes[child].parent is None`). `mocap-cli`'s own target loader
    // re-derives them for the same reason.
    derive_children(&mut joints);
    let mut out = rig.clone();
    out.joints = joints;
    // System bones and markers carry joint indices, which the shift invalidates.
    out.system.clear();
    out.markers.clear();
    out.reindex();
    out
}

/// Rebuild every `children` list from the `parent` links, in index order.
///
/// The one definition of what a child list means here: a bone is a child of exactly the joint
/// its `parent` names, so no bone can appear in two lists.
fn derive_children(joints: &mut [Joint]) {
    for j in joints.iter_mut() {
        j.children.clear();
    }
    for i in 0..joints.len() {
        if let Some(p) = joints[i].parent {
            joints[p].children.push(i);
        }
    }
}

/// A deliberately **foreign** rig, with all four of the things that make retarget-in worth
/// testing (SPEC.md, "Rig mapping (both directions)"):
///
/// - different naming: the Mixamo table (`data/naming.toml`), so nothing matches by canonical
///   name,
/// - a different chain count both ways: an extra, undriven neck segment above `head`, and no
///   `upper_chest`, which the canonical spine has,
/// - missing optional bones: `upper_chest` and both toes,
/// - different proportions: 0.85x arms and 1.15x legs, so the root and effector scaling has
///   something to do.
///
/// It is a *fixture*, hand-built from the naming table and the canonical rig: no file written
/// by a real tool has been through this path (`mocap-io`'s BVH importer is the only one that
/// has).
pub fn foreign(rig: &Rig) -> Rig {
    let mut p = Proportions::default();
    p.groups.insert(Group::Arm, 0.85);
    p.groups.insert(Group::Leg, 1.15);
    let scaled = rig.with_proportions(&p);
    let short = without(&scaled, &["upper_chest", "toe_l", "toe_r"]);
    let longer = inserted(&short, "neck_twist", "head");
    let mut out = renamed(&longer, |n| {
        if n == "neck_twist" {
            "mixamorig:NeckTwist".into()
        } else {
            format!("mixamorig:{}", mixamo_name(n))
        }
    });
    out.name = "foreign".into();
    out
}

/// A clone with one group's segments scaled (e.g. `Group::Leg` at 1.2).
pub fn proportioned(rig: &Rig, group: Group, factor: f32) -> Rig {
    let mut p = Proportions::default();
    p.groups.insert(group, factor);
    rig.with_proportions(&p)
}

/// A clone that declares only `names` of the canonical deformation channels, in that order.
///
/// Declaring fewer channels is one of the two things a character is free to do
/// (mocap-rig/SPEC.md, "What `RIG-4` fixed"), so this fixture is a *conformant* target.
///
/// Panics if a name is not a canonical channel, so a typo fails loudly.
pub fn with_channels(rig: &Rig, names: &[&str]) -> Rig {
    let mut out = rig.clone();
    out.channels = names
        .iter()
        .map(|n| {
            rig.channel(n)
                .unwrap_or_else(|| panic!("{n} is not a canonical channel"))
                .clone()
        })
        .collect();
    out
}

/// A clone whose `name` channel asks for `[min, max]`.
///
/// Reachable only as a hand-built [`Rig`]: `Rig::from_toml` refuses a description whose channel
/// is wider than the bone group it drives, and target descriptions load through the same loader
/// (mocap-rig/SPEC.md, "What `RIG-4` fixed"), so a *file* cannot produce this. It is what makes
/// the conformance report's channel check reachable at all.
///
/// Panics if `name` is not one of the rig's channels.
pub fn with_channel_range(rig: &Rig, name: &str, min: f32, max: f32) -> Rig {
    let mut out = rig.clone();
    let c = out
        .channels
        .iter_mut()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("{name} is not a channel of this rig"));
    c.min = min;
    c.max = max;
    out
}

/// Angle between two rotations in radians, computed (and renormalized) in `f64`.
///
/// `Quat::angle_to` works in `f32`, where `2 * acos` near identity amplifies the last bits of
/// the dot product: two rotations one ulp apart read as 6.9053395e-4 rad — its first non-zero
/// reading, not a floor; the next is 9.765625e-4 ([`crate::clip::angle`], `RET-9`) — and an
/// `f32`-normalized quaternion is only unit to ~6e-9, which alone reads as ~2e-4 rad. Both are
/// the quantum of the `f32` measurement, not error in the rotation. Identity assertions have to
/// see inside that quantum, so they measure here and keep an `angle_to` assertion at the house
/// 1e-3 rad tolerance alongside it.
pub fn angle_between(a: Quat, b: Quat) -> f64 {
    let norm = |q: &Quat| {
        (0..4)
            .map(|i| f64::from(q.0[i]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let d: f64 = (0..4).map(|i| f64::from(a.0[i]) * f64::from(b.0[i])).sum();
    let n = norm(&a) * norm(&b);
    if n < 1e-12 {
        return 0.0;
    }
    2.0 * (d / n).abs().clamp(0.0, 1.0).acos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angle_between_resolves_below_the_f32_floor_and_agrees_above_it() {
        let a = Quat::from_rotation_vector([0.3, -0.2, 0.1]);
        let mut b = a;
        b.0[0] = f32::from_bits(b.0[0].to_bits() + 1);
        let b = b.normalized();
        assert!(
            angle_between(a, b) < 1e-6,
            "one ulp apart reads as {}",
            angle_between(a, b)
        );
        // Above the floor it is the same quantity as `Quat::angle_to`.
        let far = Quat::from_rotation_vector([0.3, -0.2, 0.4]);
        assert!(
            (angle_between(a, far) - f64::from(a.angle_to(far))).abs() < 1e-4,
            "a real angle must agree with Quat::angle_to"
        );
        assert_eq!(angle_between(a, -a), 0.0, "sign is irrelevant");
    }

    #[test]
    fn renamed_clones_keep_the_structure_and_geometry() {
        let rig = Rig::canonical();
        for clone in [mixamo(&rig), scrambled(&rig)] {
            assert_eq!(clone.len(), rig.len());
            for (i, j) in clone.joints.iter().enumerate() {
                assert_eq!(j.parent, rig.joints[i].parent, "{}", rig.joints[i].name);
                assert_eq!(j.length, rig.joints[i].length, "{}", rig.joints[i].name);
            }
        }
    }

    #[test]
    fn scrambled_names_are_unique_and_uninformative() {
        let rig = scrambled(&Rig::canonical());
        let mut names: Vec<_> = rig.joints.iter().map(|j| j.name.clone()).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), rig.len());
        assert!(rig.joints.iter().all(|j| j.name.starts_with('b')));
    }

    #[test]
    fn mixamo_names_match_the_convention() {
        let rig = mixamo(&Rig::canonical());
        let names: Vec<&str> = rig.joints.iter().map(|j| j.name.as_str()).collect();
        assert!(names.contains(&"mixamorig:LeftForeArm"), "{names:?}");
        assert!(names.contains(&"mixamorig:RightHandPinky3"), "{names:?}");
        assert!(names.contains(&"mixamorig:Hips"));
    }

    #[test]
    fn without_drops_only_the_named_bone_and_reparents_its_children() {
        let rig = Rig::canonical();
        let cut = without(&rig, &["upper_chest"]);
        assert_eq!(cut.len(), rig.len() - 1);
        assert!(cut.index("upper_chest").is_none());
        let neck = cut.index("neck").expect("neck kept");
        let chest = cut.index("chest").expect("chest kept");
        assert_eq!(cut.joints[neck].parent, Some(chest), "neck");
        // Rest geometry is untouched: FK of the rest pose puts every kept bone where it was.
        let w = mocap_rig::kinematics::fk(&cut, &mocap_rig::kinematics::rest_pose(&cut));
        for (i, j) in cut.joints.iter().enumerate() {
            let src = rig.index(&j.name).expect("kept bone is canonical");
            assert!(
                mocap_core::math::distance(w.heads[i], rig.joints[src].rest_head) < 1e-5,
                "{}",
                j.name
            );
        }
    }

    #[test]
    fn inserted_adds_a_segment_without_moving_any_existing_bone() {
        let rig = Rig::canonical();
        let longer = inserted(&rig, "neck_twist", "head");
        assert_eq!(longer.len(), rig.len() + 1);
        let i = longer.index("neck_twist").expect("inserted");
        let head = longer.index("head").expect("head kept");
        assert_eq!(longer.joints[head].parent, Some(i), "head");
        assert_eq!(longer.joints[i].parent, Some(rig.idx("neck")), "neck_twist");
        assert!(
            longer
                .joints
                .iter()
                .enumerate()
                .all(|(k, j)| j.parent.is_none_or(|p| p < k))
        );
        // Rest geometry is untouched: every bone that was there is still where it was.
        let w = mocap_rig::kinematics::fk(&longer, &mocap_rig::kinematics::rest_pose(&longer));
        for (k, j) in longer.joints.iter().enumerate() {
            let Some(s) = rig.index(&j.name) else {
                continue;
            };
            assert!(
                mocap_core::math::distance(w.heads[k], rig.joints[s].rest_head) < 1e-5,
                "{}",
                j.name
            );
        }
    }

    #[test]
    fn the_foreign_fixture_is_renamed_restructured_and_reproportioned() {
        let rig = Rig::canonical();
        let f = foreign(&rig);
        // One bone dropped from the spine, two toes dropped, one neck segment added.
        assert_eq!(f.len(), rig.len() - 2);
        assert!(f.joints.iter().all(|j| rig.joint(&j.name).is_none()));
        assert!(f.index("mixamorig:NeckTwist").is_some());
        let arm = f.index("mixamorig:LeftForeArm").expect("forearm");
        let leg = f.index("mixamorig:LeftLeg").expect("shin");
        assert!((f.joints[arm].length - 0.85 * span(&rig, "forearm_l")).abs() < 1e-6);
        assert!((f.joints[leg].length - 1.15 * span(&rig, "shin_l")).abs() < 1e-6);
    }

    /// Every rig this module builds carries child lists derived from its parents: a bone names
    /// exactly one parent and appears in exactly one child list.
    ///
    /// `inserted` used to shift the old lists instead, which left `child` in both its former
    /// parent's list and the inserted bone's. Nothing in the retarget noticed, because every
    /// stage here reads parents - but a rig with a bone in two child lists is a hierarchy with
    /// two parents, and **Blender's glTF importer rejects it outright**
    /// (`assert vnodes[child].parent is None`), which is how `CLI-3` found it.
    ///
    /// What is asserted here is the structural invariant only. Nothing in this crate writes
    /// glTF - `mocap-io` owns the writer - so the Blender half of the check belongs to whichever
    /// crate exports a rig built this way, and **no Blender import has been run on these
    /// fixtures**.
    #[test]
    fn every_fixture_derives_its_child_lists_from_its_parents() {
        let rig = Rig::canonical();
        let fixtures = [
            ("canonical", rig.clone()),
            ("inserted", inserted(&rig, "neck_twist", "head")),
            ("foreign", foreign(&rig)),
            ("without", without(&rig, &["upper_chest", "toe_l", "toe_r"])),
            (
                "with_helper",
                with_helper(&rig, "twist_forearm_l", "forearm_l"),
            ),
        ];
        for (label, f) in fixtures {
            // Exactly one child list names each non-root bone, and none names the root.
            let mut listed = vec![0usize; f.len()];
            for j in &f.joints {
                for &c in &j.children {
                    listed[c] += 1;
                }
            }
            for (i, j) in f.joints.iter().enumerate() {
                let want = usize::from(j.parent.is_some());
                assert_eq!(
                    listed[i], want,
                    "{label}: {} in {} child lists",
                    j.name, listed[i]
                );
            }
            // And the lists are the parents read the other way round, in index order.
            for (i, j) in f.joints.iter().enumerate() {
                let want: Vec<usize> = (0..f.len())
                    .filter(|&k| f.joints[k].parent == Some(i))
                    .collect();
                assert_eq!(j.children, want, "{label}: {}", j.name);
            }
        }
    }

    /// The case that was wrong: the bone above the insertion must name the *inserted* bone.
    #[test]
    fn inserted_moves_its_child_out_of_the_old_parents_child_list() {
        let rig = Rig::canonical();
        let longer = inserted(&rig, "neck_twist", "head");
        let extra = longer.index("neck_twist").expect("inserted");
        let head = longer.index("head").expect("head kept");
        let neck = longer.index("neck").expect("neck kept");
        assert_eq!(longer.joints[neck].children, vec![extra], "neck");
        assert_eq!(longer.joints[extra].children, vec![head], "neck_twist");
        assert!(
            !longer.joints[neck].children.contains(&head),
            "head had two parents"
        );
    }

    #[test]
    fn helper_bones_are_appended_after_their_parent() {
        let rig = with_helper(&Rig::canonical(), "twist_forearm_l", "forearm_l");
        let i = rig.index("twist_forearm_l").expect("appended");
        assert_eq!(i, rig.len() - 1);
        assert!(rig.joints[i].parent.expect("parented") < i);
    }
}
