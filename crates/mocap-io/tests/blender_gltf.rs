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
    for joint in &rig.joints {
        let want = joint.parent.map_or("root", |p| rig.joints[p].name.as_str());
        assert_eq!(
            parent_of
                .get(joint.name.as_str())
                .unwrap_or_else(|| panic!("{} is missing from the armature", joint.name)),
            &Some(want),
            "parent of {}",
            joint.name
        );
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
    let mut located: Vec<&str> = channels
        .keys()
        .filter(|k| k.ends_with(".location"))
        .map(|k| k.as_str())
        .collect();
    located.sort();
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

    // The placeholder's vertices as the exporter wrote them, so the skinning expectation below
    // comes out of the file rather than being restated here.
    let (doc, bin) = mocap_io::gltf::read_glb(&std::fs::read(&glb).unwrap()).expect("glb");
    let node = doc["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["name"] == "placeholder")
        .expect("the placeholder node");
    assert_eq!(
        node["skin"].as_u64().unwrap(),
        0,
        "the node references the skin"
    );
    let mesh = node["mesh"].as_u64().unwrap() as usize;
    let pos = doc["meshes"][mesh]["primitives"][0]["attributes"]["POSITION"]
        .as_u64()
        .unwrap() as usize;
    let view = &doc["bufferViews"][doc["accessors"][pos]["bufferView"].as_u64().unwrap() as usize];
    let off = view["byteOffset"].as_u64().unwrap() as usize;
    let len = view["byteLength"].as_u64().unwrap() as usize;
    let tri: Vec<Vec3> = bin[off..off + len]
        .chunks(12)
        .map(|v| {
            let c = |i: usize| f32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap());
            [c(0), c(1), c(2)]
        })
        .collect();
    let rest = fk(&rig, &mocap_rig::rest_pose(&rig));
    let head = rig.idx("head");
    let mut first_vertex: Option<Vec3> = None;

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

        // The skin deforms: every vertex is weighted entirely to `head`, so glTF skinning puts
        // it at `head_world * head_rest^-1 * v`, and that is where Blender's evaluated mesh
        // has it. This is the deformation the unreferenced skin could not produce at all.
        let bind = w.frame(head) * rest.frame(head).inverse();
        let got = sample["deformed"]["placeholder.001"]
            .as_array()
            .unwrap_or_else(|| panic!("frame {f}: no deformed placeholder:\n{log}"));
        assert_eq!(got.len(), tri.len(), "frame {f}");
        // Matched by position, because the importer need not keep the vertex order.
        for v in &tri {
            let want = blender::position_to_blender(bind.apply(*v));
            assert!(
                got.iter().any(|g| distance(vec3(g), want) < 1e-4),
                "frame {f}: no deformed vertex at {want:?}, only {:?}",
                got.iter().map(vec3).collect::<Vec<_>>()
            );
        }
        // ... and it really moves, so the comparison above has teeth: a mesh that arrived
        // undeformed would sit still at the bind pose and fail here rather than pass.
        match first_vertex {
            None => first_vertex = Some(vec3(&got[0])),
            Some(first) if f + 1 == FRAMES => {
                let moved = distance(vec3(&got[0]), first);
                assert!(
                    moved > 0.1,
                    "the skin deformed nothing: {moved} m over the clip"
                );
            }
            Some(_) => {}
        }
    }

    // Face weights: the placeholder mesh's morph targets arrive as shape keys named from
    // `extras.targetNames`, which is how an engine maps them.
    //
    // The object is `placeholder.001`, not `placeholder`: the node carries `mesh`, `skin` and
    // an animated `weights` channel, and Blender moves the mesh instance of an *animated*
    // skinned node to a new child of the armature, leaving the node itself behind as an empty
    // (`move_skinned_meshes` in its importer). That is what it does with any character export
    // whose skinned mesh has animated morph targets, so the split is the importer's normal
    // handling of a normal document, not a defect in ours.
    let keys = report["shape_keys"].as_object().expect("shape_keys");
    let names = &keys["placeholder.001"];
    assert!(
        names.is_array(),
        "the placeholder mesh lost its shape keys: {names:?}"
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

    // The armature arrives under the skin's name, and the placeholder mesh under its own
    // (with the `.001` the split above explains).
    let mut objects: Vec<(&str, &str)> = report["objects"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| (o[0].as_str().unwrap(), o[1].as_str().unwrap()))
        .collect();
    objects.sort();
    assert!(
        objects.contains(&("canonical", "ARMATURE"))
            && objects.contains(&("placeholder.001", "MESH"))
            && objects.contains(&("placeholder", "EMPTY")),
        "the skin and the placeholder mesh must arrive under their exported names: {objects:?}"
    );
    // Blender binds the armature to *our* mesh: it is the armature's child, deformed by an
    // armature modifier pointing back at it, with a vertex group per joint of the skin. While
    // the skin went unreferenced there was no modifier and no vertex group, and Blender had
    // nothing to deform (SPEC.md, "## glTF").
    let meshes = report["meshes"].as_object().expect("meshes");
    let placeholder = &meshes["placeholder.001"];
    assert_eq!(placeholder["parent"], "canonical", "{placeholder:?}");
    assert_eq!(
        placeholder["armature_modifiers"].as_array().unwrap(),
        &[Value::from("canonical")],
        "the placeholder must be deformed by the imported armature"
    );
    let groups: Vec<&str> = placeholder["vertex_groups"]
        .as_array()
        .unwrap()
        .iter()
        .map(|g| g.as_str().unwrap())
        .collect();
    assert_eq!(
        groups.len(),
        rig.len() + 1,
        "a vertex group per skin joint: {groups:?}"
    );
    for joint in &rig.joints {
        assert!(groups.contains(&joint.name.as_str()), "{}", joint.name);
    }
    assert_eq!(placeholder["vertices"], 3);
    // Nothing a human would see: the placeholder triangle is a millimetre across.
    for d in placeholder["dimensions"].as_array().unwrap() {
        assert!(
            d.as_f64().unwrap() < 2e-3,
            "{:?}",
            placeholder["dimensions"]
        );
    }
    // Exactly what the exporter asked for, plus what the importer adds by itself: the
    // armature, our placeholder mesh, the empty left behind by the split, and the bone display
    // shape the importer creates for every armature in a hidden collection (an icosphere --
    // which the SPEC used to read as an invented stand-in for the unbound skin; it is not, and
    // it is still here now that the skin is bound).
    let shapes = report["not_exported"].as_array().expect("not_exported");
    assert_eq!(shapes.len(), 1, "one bone display shape: {shapes:?}");
    assert_eq!(
        objects.len(),
        3 + shapes.len(),
        "expected the armature, the placeholder mesh, the empty the skinned-mesh split \
         leaves behind, and Blender's bone shape: {objects:?}"
    );
}

/// The other direction, and the `IO-7` reader's independent check: **Blender** authors an
/// armature with deliberate rolls, **Blender's** exporter writes the `.glb`, and
/// `mocap_io::gltf::skin_armature` reads it back. Nothing this crate writes is in the file, so
/// this cannot pass by a writer and a reader being wrong in the same way -- which a round trip
/// through our own exporter could.
///
/// The rolls (0.4, -0.7 and 1.1 rad) are the point: a minimal-twist frame, which is all a BVH
/// hierarchy can state, has none, so a reader that dropped the roll would fail here rather
/// than quietly agree with itself.
///
/// It also measures what a *foreign* skin does not carry. Blender's exporter writes no bone
/// length -- glTF has no such field, and `extras.boneLength` is this crate's own
/// (`gltf::BONE_LENGTH`) -- so the two bones with a child at their tail come back exact and
/// the leaf comes back only as [`LeafLength::FromParent`]'s stand-in, off by the factor pinned
/// below. That is the honest bound of the route on a file we did not write.
///
/// Tolerances as above: 0.1 mm and 2e-3 rad.
#[test]
fn a_blender_authored_skin_reads_back_with_its_rolls() {
    use mocap_io::gltf::{LeafLength, SkinOptions};

    let Some(bin) = blender_binary() else { return };
    let dir = std::env::temp_dir().join(format!("mocap-io-blender-skin-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let glb = dir.join("skin.glb");
    let report_path = dir.join("skin.json");
    let _ = std::fs::remove_file(&glb);
    let _ = std::fs::remove_file(&report_path);

    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("blender_skin.py");
    let out = Command::new(&bin)
        .args(["-b", "--factory-startup", "--python"])
        .arg(&script)
        .arg("--")
        .arg(&glb)
        .arg(&report_path)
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
    let want = report["bones"].as_array().expect("bones");

    // A leaf's length is nowhere in the file, so the stand-in is asked for explicitly and its
    // error measured against what Blender says the bone really is.
    let opts = SkinOptions {
        name: "blender".into(),
        leaf_length: LeafLength::FromParent(1.0),
        ..SkinOptions::default()
    };
    let rig = Rig::canonical();
    let bytes = std::fs::read(&glb).unwrap_or_else(|e| panic!("no glb ({e}):\n{log}"));
    let im = mocap_io::gltf::skin_armature(&rig, &bytes, &opts)
        .unwrap_or_else(|e| panic!("the skin did not read ({e}):\n{log}"));
    let bones = &im.armature.bones;
    assert_eq!(
        bones.len(),
        want.len(),
        "one bone per authored bone:\n{log}"
    );
    assert_eq!(im.stated_lengths, 0, "Blender states no bone length");
    assert_eq!(
        im.derived_lengths, 2,
        "the two bones with a child at the tail"
    );
    assert_eq!(im.assumed_lengths, 1, "the leaf");
    // Blender's exporter writes inverse bind matrices, and they agree with its node chain.
    let dev = im.bind_deviation.expect("Blender writes them");
    assert!(
        dev.rotation < 2e-3 && dev.head < 1e-4,
        "Blender's own bind matrices disagree with its own nodes: {dev:?}"
    );

    let mut leaf_factor = None;
    for (i, w) in want.iter().enumerate() {
        let b = &bones[i];
        let name = w["name"].as_str().unwrap();
        assert_eq!(b.name, name, "bone order:\n{log}");
        assert_eq!(
            b.parent.map(|p| bones[p].name.clone()),
            w["parent"].as_str().map(str::to_string),
            "{name}'s parent"
        );
        let head = blender::position_from_blender(vec3(&w["head"]));
        assert!(
            distance(b.rest_head, head) < 1e-4,
            "{name}: head {:?} rather than {head:?}\n{log}",
            b.rest_head
        );
        // The bone frame, roll included. A bone's Y runs along the bone in Blender as it does
        // here, so the coordinate change alone relates them (see SPEC.md).
        let frame = blender::axis_rotation() * quat(&w["quat"]);
        let off = b.rest_rotation.angle_to(frame);
        assert!(off < 2e-3, "{name}: the frame is off by {off} rad\n{log}");
        let length = w["length"].as_f64().unwrap() as f32;
        if i + 1 < want.len() {
            assert!(
                (b.length - length).abs() < 1e-4,
                "{name}: length {} rather than {length}\n{log}",
                b.length
            );
        } else {
            leaf_factor = Some(b.length / length);
        }
    }
    // The leaf: the parent bone's length stood in for a tail the file does not carry.
    let factor = leaf_factor.expect("the last bone is the leaf");
    assert!(
        (factor - 3.1148).abs() < 0.01,
        "the leaf stand-in is pinned at 3.1148x its real length; got {factor}x\n{log}"
    );
}
