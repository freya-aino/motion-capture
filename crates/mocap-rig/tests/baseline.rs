//! The bone-name map and the stored rest pose against the pinned Blender baseline
//! (SPEC.md, "Baseline" and "Rest pose"). The fixture is produced by
//! tools/extract_rigify_rest.py from the Rigify human meta-rig and a rig generated from it.

use mocap_core::math::{Quat, blender, distance};
use mocap_rig::Rig;
use serde_json::Value;

fn fixture() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/rigify_human_metarig.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn meta_bone<'a>(fx: &'a Value, name: &str) -> Option<&'a Value> {
    fx["meta"]
        .as_array()
        .unwrap()
        .iter()
        .find(|b| b["name"] == name)
}

fn v3(v: &Value) -> [f32; 3] {
    let a = v.as_array().unwrap();
    [0, 1, 2].map(|i| a[i].as_f64().unwrap() as f32)
}

/// `RIG-7`: one Blender version claim, and it is the one the data was extracted from.
///
/// The rig description's `[baseline] blender` used to read 5.2.3 while both extracted files
/// recorded `5.2.2 LTS`, so the pin and the data disagreed and nothing failed. They are now
/// compared exactly rather than by series, because the series comparison is what let the
/// third digit drift: `5.2.3` and `5.2.2 LTS` have the same series.
#[test]
fn a_single_blender_version_claim_runs_through_the_shipped_data() {
    let fx = fixture();
    let rig = Rig::canonical();
    // rest_pose.toml's `blender`, which the extraction tool writes.
    assert_eq!(rig.rest_source, "5.2.2 LTS");
    // rigify_human_metarig.json's `blender_version`, written by the same run.
    assert_eq!(
        fx["blender_version"].as_str(),
        Some(rig.rest_source.as_str())
    );
    // canonical_rig.toml's `[baseline] blender`, which is hand-authored and so is the one that
    // can drift away from the data.
    assert_eq!(rig.baseline.blender, rig.rest_source);
}

/// `RIG-7`'s drift check is **delegated, not duplicated**, and this is the pointer.
///
/// The check is "re-run `tools/extract_rigify_rest.py` and compare its output with the shipped
/// files". Running it needs a Blender with Rigify, which this crate's tests do not have and
/// cannot have: the tool is a `bpy` script. The addon's test suite does have one, and
/// `addons/blender/tests/test_rig_baseline.py` already performs exactly that comparison
/// number by number, skipping with a message where Blender is absent. A second copy here could
/// only shell out to the same Blender and compare the same files, so what is asserted instead
/// is that the delegate still exists and still names the two things it compares — a rename or
/// a deletion of the drift check is then a named failure in this crate rather than a silence.
#[test]
fn the_baseline_drift_check_lives_in_the_addon_suite() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../addons/blender/tests/test_rig_baseline.py");
    let src = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e}\n`RIG-7`'s baseline drift check lives here; if it moved, update this test \
             and crates/mocap-rig/SPEC.md's \"Baseline version bumps\" section.",
            path.display()
        )
    });
    for want in [
        "extract_rigify_rest.py",
        "rest_pose.toml",
        "rigify_human_metarig.json",
    ] {
        assert!(
            src.contains(want),
            "{} no longer names {want}",
            path.display()
        );
    }
}

#[test]
fn every_canonical_bone_resolves_in_the_baseline() {
    let fx = fixture();
    let rig = Rig::canonical();
    for j in &rig.joints {
        assert!(!j.baseline.is_empty(), "{} has no baseline bone", j.name);
        for b in &j.baseline {
            assert!(
                meta_bone(&fx, b).is_some(),
                "{} -> {b} missing from the meta-rig",
                j.name
            );
        }
    }
}

#[test]
fn every_system_control_resolves_in_the_generated_rig() {
    let fx = fixture();
    let rig = Rig::canonical();
    let generated: Vec<&str> = fx["generated"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    for s in &rig.system {
        if let Some(c) = &s.control {
            assert!(
                generated.contains(&c.as_str()),
                "{} -> {c} missing from the generated rig",
                s.name
            );
        }
    }
    // Only the centre of mass has no Blender counterpart.
    let unmapped: Vec<_> = rig
        .system
        .iter()
        .filter(|s| s.control.is_none())
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(unmapped, ["com"]);
}

#[test]
fn stored_rest_pose_matches_the_baseline() {
    let fx = fixture();
    let rig = Rig::canonical();
    for j in &rig.joints {
        let first = meta_bone(&fx, &j.baseline[0]).unwrap();
        let last = meta_bone(&fx, j.baseline.last().unwrap()).unwrap();
        let head = blender::position_from_blender(v3(&first["head"]));
        let tail = blender::position_from_blender(v3(&last["tail"]));
        assert!(distance(head, j.rest_head) < 1e-4, "{} head", j.name);
        assert!(
            (distance(head, tail) - j.length).abs() < 1e-4,
            "{} length",
            j.name
        );
        if j.baseline.len() == 1 {
            let r = first["rotation_wxyz"].as_array().unwrap();
            let r: Vec<f32> = r.iter().map(|x| x.as_f64().unwrap() as f32).collect();
            // Bone frames: ours = (Blender-to-ours axis change) * Blender frame.
            let q = blender::axis_rotation() * Quat([r[1], r[2], r[3], r[0]]);
            assert!(q.angle_to(j.rest_rotation) < 1e-3, "{} rotation", j.name);
        }
    }
}

#[test]
fn identity_retarget_rig_to_same_rig_is_exact() {
    // Rig -> same rig: replaying a pose through world space reproduces it exactly.
    let rig = Rig::canonical();
    let mut p = mocap_rig::rest_pose(&rig);
    p.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.7);
    let w = mocap_rig::fk(&rig, &p);
    let back = mocap_rig::kinematics::local_from_world(&rig, &w.rotations, p.root_position);
    for (a, b) in p.rotations.iter().zip(&back.rotations) {
        assert!(a.angle_to(*b) < 1e-3);
    }
}

/// SPEC.md, "Baseline": no twist or helper bones. The meta-rig carries plenty of both (palm,
/// heel, breast, pelvis side); none of them may be in the driven set.
#[test]
fn no_twist_or_helper_bone_is_driven() {
    let fx = fixture();
    let rig = Rig::canonical();
    let helper = |n: &str| {
        n.starts_with("palm.")
            || n.starts_with("heel.")
            || n.starts_with("breast.")
            || n.starts_with("pelvis.")
            || n.contains("twist")
    };
    // The check is only meaningful if the baseline really does have such bones.
    let names: Vec<&str> = fx["meta"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b["name"].as_str().unwrap())
        .collect();
    for want in ["palm.01.L", "heel.02.L", "breast.L", "pelvis.L"] {
        assert!(names.contains(&want), "{want} missing from the fixture");
    }
    for j in &rig.joints {
        for b in &j.baseline {
            assert!(!helper(b), "{} is driven by the helper bone {b}", j.name);
        }
    }
    // The heel is a marker on the foot, never a bone of its own.
    assert!(rig.marker("heel_l").is_some());
    assert_eq!(rig.marker("heel_l").unwrap().joint, rig.idx("foot_l"));
    assert!(rig.index("heel_l").is_none(), "the heel must not be a bone");

    // System effectors map onto Rigify *controls*, never onto its deform or mechanism bones.
    for sb in &rig.system {
        if let Some(c) = &sb.control {
            for prefix in ["DEF-", "MCH-", "ORG-", "VIS_"] {
                assert!(
                    !c.starts_with(prefix),
                    "{} maps to the internal bone {c}",
                    sb.name
                );
            }
        }
    }
}

/// SPEC.md, "System bones": the exported skeleton is the 55 deform bones plus `root`, in the
/// canonical topology order that mocap-core publishes.
#[test]
fn exported_names_are_the_canonical_bone_set_plus_root() {
    let rig = Rig::canonical();
    let mut want = vec!["root".to_string()];
    want.extend(mocap_core::topology::canonical_body_names());
    assert_eq!(rig.exported_names(), want);
    assert_eq!(want.len(), 56);
    // Every other system bone stays inside the daemon.
    let exported: Vec<&str> = rig
        .system
        .iter()
        .filter(|s| s.exported)
        .map(|s| s.name.as_str())
        .collect();
    assert_eq!(exported, ["root"]);
    assert_eq!(rig.system.len(), 27);
    // No deform bone is accidentally also a system bone.
    for j in &rig.joints {
        assert!(rig.system_bone(&j.name).is_none(), "{} is both", j.name);
    }
}

/// The canonical-to-baseline map may be one-to-many (the neck spans two meta-rig segments)
/// but never many-to-one: two canonical bones driving the same baseline bone would make the
/// retarget ambiguous.
#[test]
fn each_baseline_bone_is_claimed_by_exactly_one_canonical_bone() {
    let rig = Rig::canonical();
    let mut owner: std::collections::BTreeMap<&str, &str> = Default::default();
    for j in &rig.joints {
        for b in &j.baseline {
            if let Some(prev) = owner.insert(b, &j.name) {
                panic!("{b} is claimed by both {prev} and {}", j.name);
            }
        }
    }
    // Chain counts may differ, so some canonical bones cover several baseline segments.
    let multi = rig.joints.iter().filter(|j| j.baseline.len() > 1).count();
    assert!(multi > 0, "the spec's chain-folding case is not exercised");
    // Likewise the generated-rig controls are distinct per system bone.
    let mut controls: std::collections::BTreeSet<&str> = Default::default();
    for s in &rig.system {
        if let Some(c) = &s.control {
            assert!(controls.insert(c), "{c} is claimed twice");
        }
    }
}

/// The baseline bones a canonical bone folds together must be a contiguous parent-to-child
/// run in the meta-rig, otherwise "distribute the canonical rotation over the segments" is
/// not well defined.
#[test]
fn folded_baseline_chains_are_contiguous_in_the_meta_rig() {
    let fx = fixture();
    let rig = Rig::canonical();
    for j in rig.joints.iter().filter(|j| j.baseline.len() > 1) {
        for pair in j.baseline.windows(2) {
            let child = meta_bone(&fx, &pair[1]).unwrap();
            assert_eq!(
                child["parent"].as_str(),
                Some(pair[0].as_str()),
                "{}: {} is not the parent of {}",
                j.name,
                pair[0],
                pair[1]
            );
        }
    }
}

/// Optional bones (SPEC.md: upper chest, toes, eyes, jaw) still have to resolve in the
/// baseline; "optional" is about the *target* skeleton, not about the baseline map.
#[test]
fn optional_bones_still_resolve_in_the_baseline() {
    let fx = fixture();
    let rig = Rig::canonical();
    let optional: Vec<&str> = rig
        .joints
        .iter()
        .filter(|j| j.optional)
        .map(|j| j.name.as_str())
        .collect();
    assert!(!optional.is_empty());
    for name in optional {
        let j = rig.joint(name).unwrap();
        assert!(!j.baseline.is_empty(), "{name}");
        for b in &j.baseline {
            assert!(meta_bone(&fx, b).is_some(), "{name} -> {b}");
        }
    }
}
