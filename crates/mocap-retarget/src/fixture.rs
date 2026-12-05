//! Test fixtures: proportioned, renamed and restructured clones of the Canonical Rig.
//!
//! The crate ships no external assets, so every target skeleton in the tests is derived from
//! `Rig::canonical()`. Only the public fields of `Rig` are editable, so a clone keeps the
//! canonical name lookup table (`Rig::index`) even after its joints are renamed; that is
//! exactly why this crate resolves names with [`crate::joint_index`] instead.

use mocap_core::math::{Quat, sub};
use mocap_rig::rig::{Group, Joint, Proportions, Rig};

/// Rename every joint through `f` (the lookup table is left stale on purpose, see module docs).
pub fn renamed(rig: &Rig, f: impl Fn(&str) -> String) -> Rig {
    let mut out = rig.clone();
    for j in out.joints.iter_mut() {
        j.name = f(&j.name);
    }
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
    out
}

/// Append an undriven helper bone (twist, roll, tweak) parented to `parent`.
pub fn with_helper(rig: &Rig, name: &str, parent: &str) -> Rig {
    let mut out = rig.clone();
    let p = crate::joint_index(&out, parent).expect("fixture parent exists");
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
    out
}

/// Drop `names` (and nothing else) from the rig, reparenting their children to their parents.
///
/// Panics if a name is absent, so a typo in a fixture fails loudly.
pub fn without(rig: &Rig, names: &[&str]) -> Rig {
    let drop: Vec<usize> = names
        .iter()
        .map(|n| crate::joint_index(rig, n).unwrap_or_else(|| panic!("no bone '{n}'")))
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
        j.children = vec![];
        j.mirror = new_index(rig.joints[i].mirror).unwrap_or(joints.len());
        joints.push(j);
    }
    for i in 0..joints.len() {
        if let Some(p) = joints[i].parent {
            joints[p].children.push(i);
        }
    }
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
    out
}

/// A clone with one group's segments scaled (e.g. `Group::Leg` at 1.2).
pub fn proportioned(rig: &Rig, group: Group, factor: f32) -> Rig {
    let mut p = Proportions::default();
    p.groups.insert(group, factor);
    rig.with_proportions(&p)
}

/// Angle between two rotations in radians, computed (and renormalized) in `f64`.
///
/// `Quat::angle_to` works in `f32`, where `2 * acos` near identity amplifies the last bits of
/// the dot product: two rotations one ulp apart read as ~7e-4 rad, and an `f32`-normalized
/// quaternion is only unit to ~6e-9, which alone reads as ~2e-4 rad. Both are the resolution
/// floor of the `f32` measurement, not error in the rotation. Identity assertions have to see
/// below that floor, so they measure here and keep an `angle_to` assertion at the house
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
        assert!(crate::joint_index(&cut, "upper_chest").is_none());
        let neck = crate::joint_index(&cut, "neck").expect("neck kept");
        let chest = crate::joint_index(&cut, "chest").expect("chest kept");
        assert_eq!(cut.joints[neck].parent, Some(chest), "neck");
        // Rest geometry is untouched: FK of the rest pose puts every kept bone where it was.
        let w = mocap_rig::kinematics::fk(&cut, &mocap_rig::kinematics::rest_pose(&cut));
        for (i, j) in cut.joints.iter().enumerate() {
            let src = crate::joint_index(&rig, &j.name).expect("kept bone is canonical");
            assert!(
                mocap_core::math::distance(w.heads[i], rig.joints[src].rest_head) < 1e-5,
                "{}",
                j.name
            );
        }
    }

    #[test]
    fn helper_bones_are_appended_after_their_parent() {
        let rig = with_helper(&Rig::canonical(), "twist_forearm_l", "forearm_l");
        let i = crate::joint_index(&rig, "twist_forearm_l").expect("appended");
        assert_eq!(i, rig.len() - 1);
        assert!(rig.joints[i].parent.expect("parented") < i);
    }
}
