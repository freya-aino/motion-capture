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

#[test]
fn fixture_is_from_the_pinned_blender_series() {
    let fx = fixture();
    let rig = Rig::canonical();
    let version = fx["blender_version"].as_str().unwrap();
    let series = |v: &str| v.split('.').take(2).collect::<Vec<_>>().join(".");
    assert_eq!(series(version), series(&rig.baseline.blender));
    assert!(rig.rest_source.starts_with(&series(&rig.baseline.blender)));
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
