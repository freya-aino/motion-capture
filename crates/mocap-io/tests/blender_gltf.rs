//! The glTF exporter validated against a real consumer: Blender imports the `.glb` and we
//! compare what it reconstructs with `mocap_rig::kinematics::fk` (see SPEC.md).
//!
//! The test skips with a message when Blender is not installed, so CI without it stays
//! green. `MOCAP_BLENDER` overrides the binary; `MOCAP_BLENDER=skip` disables the test.

use mocap_core::math::{Quat, Vec3, blender, distance};
use mocap_core::pose::{Pose, PoseFrame};
use mocap_rig::Rig;
use mocap_rig::kinematics::fk;
use serde_json::Value;
use std::path::PathBuf;
use std::process::Command;

/// The clip's rate; the Python side sets Blender's scene rate to it so that glTF times in
/// seconds land on integer Blender frames.
const FPS: u32 = 30;
const FRAMES: usize = 4;

/// Blender's binary, or `None` when the test should skip.
fn blender_binary() -> Option<String> {
    let configured = std::env::var("MOCAP_BLENDER").unwrap_or_default();
    if configured == "skip" {
        eprintln!("SKIP: MOCAP_BLENDER=skip");
        return None;
    }
    let candidate = if configured.is_empty() {
        "blender".to_string()
    } else {
        configured
    };
    let usable = Command::new(&candidate)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if usable {
        return Some(candidate);
    }
    eprintln!(
        "SKIP: `{candidate}` would not run, so the glTF export cannot be checked against a \
         real consumer. Install Blender, set MOCAP_BLENDER=<path>, or MOCAP_BLENDER=skip."
    );
    None
}

/// A clip that moves the root, the pelvis and one elbow, and drives a face weight, so every
/// kind of channel the exporter writes has something to carry.
fn clip(rig: &Rig) -> Vec<PoseFrame> {
    (0..FRAMES)
        .map(|i| {
            let a = i as f32 * 0.2;
            let mut p: Pose = mocap_rig::rest_pose(rig);
            p.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], a + 0.1);
            p.rotations[rig.idx("upper_arm_r")] = Quat::from_axis_angle([0.0, 0.0, 1.0], -a);
            p.rotations[rig.idx("thigh_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.3 - a);
            p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.4 * a);
            p.root_position = [0.1 * a, p.root_position[1] + 0.02 * a, 0.3 * a];
            p.face = vec![0.0; 52];
            p.face[17] = a;
            PoseFrame {
                track_id: 1,
                frame_index: i as u64,
                timestamp: i as f64 / FPS as f64,
                skeleton_id: "canonical55".into(),
                face_set: Some("arkit52".into()),
                pose: p,
                confidence: vec![],
                contacts: vec![],
            }
        })
        .collect()
}

fn vec3(v: &Value) -> Vec3 {
    let a = v.as_array().expect("array");
    [
        a[0].as_f64().unwrap() as f32,
        a[1].as_f64().unwrap() as f32,
        a[2].as_f64().unwrap() as f32,
    ]
}

fn quat(v: &Value) -> Quat {
    let a = v.as_array().expect("array");
    Quat([
        a[0].as_f64().unwrap() as f32,
        a[1].as_f64().unwrap() as f32,
        a[2].as_f64().unwrap() as f32,
        a[3].as_f64().unwrap() as f32,
    ])
}

/// Blender rebuilds the exported skeleton, its hierarchy, its animated channels and the
/// world transform of every bone.
///
/// Tolerances: positions to 1e-4 m (0.1 mm). The keyframes are `f32`, Blender recomposes
/// each bone's matrix down a chain up to six deep in single precision, and the bones sit up
/// to ~2 m from the origin, so a few `f32` epsilons of 2.0 (~2e-7 m each) accumulate --
/// 0.1 mm is two orders of magnitude above that and far below anything visible. Rotations
/// to 2e-3 rad, just above the ~9e-4 rad noise floor of `Quat::angle_to` (2*acos of an f32
/// dot product).
#[test]
fn blender_reproduces_the_exported_skeleton_and_animation() {
    let Some(bin) = blender_binary() else { return };
    let rig = Rig::canonical();
    let frames = clip(&rig);

    let dir = std::env::temp_dir().join(format!("mocap-io-blender-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let glb = dir.join("clip.glb");
    let report_path = dir.join("report.json");
    let _ = std::fs::remove_file(&report_path);
    mocap_io::gltf::write_clip(&glb, &rig, &frames, "take").unwrap();

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("blender_gltf.py");
    let out = Command::new(&bin)
        .args(["-b", "--factory-startup", "--python"])
        .arg(&script)
        .arg("--")
        .arg(&glb)
        .arg(&report_path)
        .arg(FPS.to_string())
        .arg(FRAMES.to_string())
        .output()
        .expect("running blender");
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "blender failed:\n{log}");
    let report: Value = serde_json::from_slice(
        &std::fs::read(&report_path).unwrap_or_else(|e| panic!("no report ({e}):\n{log}")),
    )
    .expect("report json");

    // One armature and nothing else unexpected: the exporter leaves no stray objects.
    assert_eq!(report["armature_count"], 1, "{log}");
    // The one glTF animation arrives under its own name (Blender may split it into one
    // action per animated object, each named after it).
    let actions = report["actions"].as_array().expect("actions");
    assert!(!actions.is_empty(), "no animation was imported:\n{log}");
    for name in actions {
        let name = name.as_str().unwrap();
        assert!(name.starts_with("take"), "unexpected action {name:?}");
    }

    // Exactly the 55 deform bones plus `root`, with the canonical hierarchy.
    let bones = report["bones"].as_array().expect("bones");
    assert_eq!(bones.len(), rig.len() + 1, "bone count");
    let parent_of: std::collections::BTreeMap<&str, Option<&str>> = bones
        .iter()
        .map(|b| {
            let parent = match &b["parent"] {
                Value::Null => None,
                Value::String(s) => Some(s.as_str()),
                other => panic!("parent is neither a name nor null: {other:?}"),
            };
            (b["name"].as_str().expect("bone name"), parent)
        })
        .collect();
    assert_eq!(
        parent_of["root"], None,
        "`root` is the armature's root bone"
    );
    for (j, joint) in rig.joints.iter().enumerate() {
        let want = joint.parent.map_or("root", |p| rig.joints[p].name.as_str());
        assert_eq!(
            parent_of
                .get(joint.name.as_str())
                .unwrap_or_else(|| panic!("{} is missing from the armature", joint.name)),
            &Some(want),
            "parent of {}",
            joint.name
        );
        let _ = j;
    }

    // The animated channels: translation and rotation of `root` and `pelvis`, rotation of
    // every bone, and nothing else.
    let channels = report["channels"].as_object().expect("channels");
    let components = |prefix: &str| -> usize {
        channels
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(_, v)| v.as_array().unwrap().len())
            .sum()
    };
    let located: Vec<&str> = channels
        .keys()
        .filter(|k| k.ends_with(".location"))
        .map(|k| k.as_str())
        .collect();
    assert_eq!(
        located,
        [
            "pose.bones[\"pelvis\"].location",
            "pose.bones[\"root\"].location"
        ],
        "only root and pelvis are translated"
    );
    for bone in parent_of.keys() {
        let path = format!("pose.bones[\"{bone}\"].rotation_quaternion");
        assert_eq!(
            channels
                .get(&path)
                .unwrap_or_else(|| panic!("{bone} has no rotation channel"))
                .as_array()
                .unwrap()
                .len(),
            4,
            "{bone} rotation components"
        );
        assert_eq!(report["keyframes"][&path], FRAMES, "{bone} keyframe count");
    }
    assert_eq!(
        components("pose.bones"),
        2 * 3 + (rig.len() + 1) * 4,
        "unexpected number of animated skeleton components"
    );
    // One weight channel per ARKit shape, keyed on every frame and named, not indexed.
    assert_eq!(
        components("key_blocks"),
        52,
        "unexpected number of animated face weights"
    );
    assert_eq!(report["keyframes"]["key_blocks[\"jawOpen\"].value"], FRAMES);
    assert_eq!(
        report["fcurve_count"].as_u64().unwrap() as usize,
        2 * 3 + (rig.len() + 1) * 4 + 52,
        "something else is animated too"
    );

    // The payload: every bone's world transform at every keyframe, against the project's
    // own forward kinematics. Blender is Z-up, so `mocap_core::math::blender` maps it.
    let samples = report["samples"].as_array().expect("samples");
    assert_eq!(samples.len(), FRAMES);
    for (f, sample) in samples.iter().enumerate() {
        let w = fk(&rig, &frames[f].pose);
        let got = &sample["bones"];
        for (j, joint) in rig.joints.iter().enumerate() {
            let b = &got[&joint.name];
            assert!(!b.is_null(), "{} is missing from frame {f}", joint.name);
            let want = blender::position_to_blender(w.heads[j]);
            assert!(
                distance(vec3(&b["head"]), want) < 1e-4,
                "frame {f} head of {}: {:?} vs {want:?}",
                joint.name,
                vec3(&b["head"])
            );
            // A bone frame carries no axis convention of its own -- Blender's bone Y runs
            // along the bone, like the canonical rig's -- so the bone's basis vectors only
            // change coordinates: `M_blender = C^-1 * M_ours`, with `C^-1` the ours-to-
            // Blender map. (That is *not* `rotation_to_blender`, which also relabels the
            // local axes and would leave a constant 90-degree roll behind.)
            let want = blender::axis_rotation().conjugate() * w.frame(j).rotation;
            let angle = quat(&b["quat"]).angle_to(want);
            assert!(
                angle < 2e-3,
                "frame {f} orientation of {}: off by {angle} rad",
                joint.name
            );
        }
        // `root` is the ground projection of the pelvis, so it carries the root motion.
        let root = vec3(&got["root"]["head"]);
        let pelvis = blender::position_to_blender(w.heads[0]);
        assert!(
            (root[0] - pelvis[0]).abs() < 1e-4 && (root[1] - pelvis[1]).abs() < 1e-4,
            "frame {f}: `root` must sit under the pelvis: {root:?} vs {pelvis:?}"
        );
        assert!(
            root[2].abs() < 1e-4,
            "frame {f}: `root` must be on the ground, not at z {}",
            root[2]
        );
    }

    // Face weights: the placeholder mesh's morph targets arrive as shape keys named from
    // `extras.targetNames`, which is how an engine maps them.
    let keys = report["shape_keys"].as_object().expect("shape_keys");
    let names = &keys["face"];
    assert!(
        names.is_array(),
        "the face mesh lost its shape keys: {names:?}"
    );
    let names: Vec<&str> = names
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    // Blender prepends the rest shape ("Basis") to the 52 ARKit targets, in order.
    assert_eq!(names[0], "Basis");
    assert_eq!(&names[1..], mocap_core::topology::ARKIT52_NAMES);

    // The armature and the face mesh arrive under the names the exporter gave them.
    let mut objects: Vec<(&str, &str)> = report["objects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| (o[0].as_str().unwrap(), o[1].as_str().unwrap()))
        .collect();
    objects.sort();
    assert!(
        objects.contains(&("canonical", "ARMATURE")) && objects.contains(&("face", "MESH")),
        "the skin and the face mesh must arrive under their exported names: {objects:?}"
    );
    // KNOWN GAP (SPEC.md, "Known gaps"): the document declares `skins[0]` but no node ever
    // references it -- a glTF skin is only reachable from a node carrying both `mesh` and
    // `skin`, and the face placeholder carries neither. Blender therefore has nothing to
    // bind the armature to and invents a dummy mesh object of its own ("Icosphere"). The
    // bones and the animation are unaffected, which is why this is pinned rather than
    // asserted away: when the exporter starts binding the skin, this count drops to two.
    assert_eq!(
        objects.len(),
        3,
        "expected the armature, the face mesh and Blender's unbound-skin placeholder: \
         {objects:?}"
    );
}
