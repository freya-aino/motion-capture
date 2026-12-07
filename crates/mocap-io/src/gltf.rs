//! glTF 2.0 animation clips (`.glb`) of the Canonical Rig, for game engines (docs/modes.md,
//! "Engine-ready output").
//!
//! The exported skeleton is the 55 deform bones under the `root` system bone (root motion);
//! no other system bones leave the daemon. glTF shares this project's conventions (Y-up,
//! metres, +Z forward, `[x, y, z, w]`), so no conversion happens. Contents:
//! - a node per bone with the rest transform, and a skin over them (inverse bind matrices);
//! - one animation: translation and rotation of `root` and `pelvis`, rotation of every bone,
//!   and bone scale when deformation channels are present;
//! - one placeholder mesh node carrying both `mesh` and `skin`, which is what makes the skin
//!   reachable at all (a glTF skin is only reachable from such a node), and which carries face
//!   weights (e.g. ARKit-52) as morph-target weights whose targets are named in
//!   `extras.targetNames`, the usual convention engines use to map them by name.

use mocap_core::math::{Quat, Rigid, Vec3};
use mocap_core::pose::PoseFrame;
use mocap_rig::Rig;
use mocap_rig::deformation::bone_scales;
use mocap_rig::kinematics::{fk, heading};
use mocap_rig::rig::{Group, Joint};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum GltfError {
    #[error("no frames to write")]
    Empty,
    #[error("frame {0} does not have {1} rotations")]
    Shape(usize, usize),
    #[error("i/o: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Default)]
struct Builder {
    bin: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Builder {
    fn push_floats(&mut self, data: &[f32], ty: &str, minmax: bool) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        for v in data {
            self.bin.extend_from_slice(&v.to_le_bytes());
        }
        let comps = match ty {
            "SCALAR" => 1,
            "VEC3" => 3,
            "VEC4" => 4,
            "MAT4" => 16,
            _ => unreachable!("accessor type"),
        };
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": data.len() * 4,
        }));
        let mut acc = json!({
            "bufferView": self.views.len() - 1,
            "componentType": 5126,
            "count": data.len() / comps,
            "type": ty,
        });
        if minmax {
            let mut lo = vec![f32::INFINITY; comps];
            let mut hi = vec![f32::NEG_INFINITY; comps];
            for (i, v) in data.iter().enumerate() {
                lo[i % comps] = lo[i % comps].min(*v);
                hi[i % comps] = hi[i % comps].max(*v);
            }
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        self.accessors.push(acc);
        self.accessors.len() - 1
    }

    /// A `VEC4` accessor of unsigned bytes, which is what `JOINTS_0` must be: glTF allows
    /// only unsigned byte or unsigned short there, and 56 joints fit in a byte.
    fn push_joint_indices(&mut self, data: &[u8]) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let offset = self.bin.len();
        self.bin.extend_from_slice(data);
        self.views.push(json!({
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": data.len(),
        }));
        self.accessors.push(json!({
            "bufferView": self.views.len() - 1,
            "componentType": 5121,
            "count": data.len() / 4,
            "type": "VEC4",
        }));
        self.accessors.len() - 1
    }
}

/// Column-major 4x4 matrix of a rigid transform.
fn mat4(t: &Rigid) -> [f32; 16] {
    let m = t.rotation.to_matrix();
    let p = t.translation;
    [
        m[0][0], m[1][0], m[2][0], 0.0, m[0][1], m[1][1], m[2][1], 0.0, m[0][2], m[1][2], m[2][2],
        0.0, p[0], p[1], p[2], 1.0,
    ]
}

/// `root` system bone: ground projection of the pelvis with the pelvis heading.
fn root_transform(rig: &Rig, w: &mocap_rig::WorldPose) -> Rigid {
    let h = heading(rig, w);
    let p = w.heads[0];
    Rigid::new(
        Quat::from_axis_angle([0.0, 1.0, 0.0], h[0].atan2(h[2])),
        [p[0], 0.0, p[2]],
    )
}

/// The skin joint the placeholder mesh binds to: `root` is 0 and bone `j` is `j + 1`, the
/// skin's joint order.
///
/// Resolved against the rig being *written*, never through [`Rig::idx`]: that name table is
/// built from the canonical bone list when the rig is loaded, and a target rig derived outside
/// `mocap-rig` (bones dropped, inserted or renamed) does not rebuild it, so `idx` would name
/// whatever bone happens to sit at the canonical head index.
///
/// The canonical spelling first. A character that renamed its bones is matched by bone *group*
/// instead -- the tail-most bone of the head group, which is the head itself, since the group
/// runs neck then head -- and one with no head group at all binds to `root`, which every skin
/// has. The placeholder is a 1 mm triangle, so the fallback costs a consumer nothing; what it
/// must not do is name a bone that is not there.
fn bind_joint(rig: &Rig) -> usize {
    if let Some(j) = rig.joints.iter().position(|j| j.name == "head") {
        return j + 1;
    }
    let in_head = |j: &Joint| j.group == Group::Head;
    rig.joints
        .iter()
        .enumerate()
        .find(|(_, j)| in_head(j) && !j.children.iter().any(|&c| in_head(&rig.joints[c])))
        .map_or(0, |(i, _)| i + 1)
}

/// Build the `.glb` bytes for a clip of canonical poses.
pub fn clip_glb(rig: &Rig, frames: &[PoseFrame], name: &str) -> Result<Vec<u8>, GltfError> {
    if frames.is_empty() {
        return Err(GltfError::Empty);
    }
    for (i, f) in frames.iter().enumerate() {
        if f.pose.rotations.len() != rig.len() {
            return Err(GltfError::Shape(i, rig.len()));
        }
    }
    let mut b = Builder::default();
    let n = rig.len();
    // Node 0 is `root`, node j + 1 is bone j.
    let rest = fk(rig, &mocap_rig::rest_pose(rig));
    let rest_root = root_transform(rig, &rest);
    let mut nodes: Vec<Value> = vec![json!({
        "name": "root",
        "translation": rest_root.translation,
        "rotation": rest_root.rotation.0,
        "children": [1],
    })];
    for (j, joint) in rig.joints.iter().enumerate() {
        let (t, r) = match joint.parent {
            Some(_) => (joint.rest_offset, joint.rest_local),
            None => {
                let local = rest_root.inverse() * Rigid::new(joint.rest_rotation, rest.heads[0]);
                (local.translation, local.rotation)
            }
        };
        let mut node = json!({ "name": joint.name, "translation": t, "rotation": r.0 });
        if !joint.children.is_empty() {
            node["children"] = json!(joint.children.iter().map(|c| c + 1).collect::<Vec<_>>());
        }
        nodes.push(node);
        let _ = j;
    }
    // Inverse bind matrices: inverse rest world transform of each joint node.
    let mut ibm = Vec::with_capacity(16 * (n + 1));
    ibm.extend(mat4(&rest_root.inverse()));
    for j in 0..n {
        ibm.extend(mat4(&rest.frame(j).inverse()));
    }
    let ibm_acc = b.push_floats(&ibm, "MAT4", false);

    // Animation samplers.
    let t0 = frames[0].timestamp;
    let times: Vec<f32> = frames.iter().map(|f| (f.timestamp - t0) as f32).collect();
    let input = b.push_floats(&times, "SCALAR", true);
    let mut samplers = vec![];
    let mut channels = vec![];
    let mut add_channel = |b: &mut Builder, node: usize, path: &str, data: Vec<f32>, ty: &str| {
        let output = b.push_floats(&data, ty, false);
        samplers.push(json!({ "input": input, "output": output, "interpolation": "LINEAR" }));
        channels.push(
            json!({ "sampler": samplers.len() - 1, "target": { "node": node, "path": path } }),
        );
    };
    let worlds: Vec<_> = frames.iter().map(|f| fk(rig, &f.pose)).collect();
    let roots: Vec<Rigid> = worlds.iter().map(|w| root_transform(rig, w)).collect();
    add_channel(
        &mut b,
        0,
        "translation",
        roots.iter().flat_map(|r| r.translation).collect(),
        "VEC3",
    );
    add_channel(
        &mut b,
        0,
        "rotation",
        roots
            .iter()
            .flat_map(|r| canonical_xyzw(r.rotation))
            .collect(),
        "VEC4",
    );
    let pelvis: Vec<Rigid> = worlds
        .iter()
        .zip(&roots)
        .map(|(w, r)| r.inverse() * w.frame(0))
        .collect();
    add_channel(
        &mut b,
        1,
        "translation",
        pelvis.iter().flat_map(|p| p.translation).collect(),
        "VEC3",
    );
    add_channel(
        &mut b,
        1,
        "rotation",
        pelvis
            .iter()
            .flat_map(|p| canonical_xyzw(p.rotation))
            .collect(),
        "VEC4",
    );
    for (j, joint) in rig.joints.iter().enumerate().skip(1) {
        let data: Vec<f32> = frames
            .iter()
            .flat_map(|f| canonical_xyzw(joint.rest_local * f.pose.rotations[j]))
            .collect();
        add_channel(&mut b, j + 1, "rotation", data, "VEC4");
    }
    if frames.iter().any(|f| !f.pose.channels.is_empty()) {
        let scales: Vec<Vec<Vec3>> = frames.iter().map(|f| bone_scales(rig, &f.pose)).collect();
        for j in 0..n {
            if scales.iter().any(|s| s[j] != [1.0; 3]) {
                add_channel(
                    &mut b,
                    j + 1,
                    "scale",
                    scales.iter().flat_map(|s| s[j]).collect(),
                    "VEC3",
                );
            }
        }
    }

    // The placeholder mesh. It carries `mesh` *and* `skin`, which is the only way a glTF skin
    // is reachable: a consumer expecting a skinned mesh finds this one, and Blender binds the
    // armature to it instead of leaving the skin unused. It is a 1 mm triangle, weighted
    // entirely to the written rig's own head ([`bind_joint`]) -- the bone the face belongs to
    // -- so it says nothing about the body that the bones do not already say. Face weights ride on it as morph targets when the clip
    // has any; without them the mesh exists only as the skin's bind target.
    let face_len = frames.iter().map(|f| f.pose.face.len()).max().unwrap_or(0);
    let tri = [0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 0.0, 0.001, 0.0];
    let pos = b.push_floats(&tri, "VEC3", true);
    // Joint indices are into the skin's joint list, which is node order: `root` then bone j,
    // and they are written as bytes -- which the 56 joints of the Canonical Rig fit in.
    debug_assert!(n < u8::MAX as usize, "joint indices must fit in a byte");
    let bind = bind_joint(rig) as u8;
    let joints = b.push_joint_indices(&[bind, 0, 0, 0].repeat(3));
    let bind_weights = b.push_floats(&[1.0, 0.0, 0.0, 0.0].repeat(3), "VEC4", false);
    let mut primitive = json!({
        "attributes": { "POSITION": pos, "JOINTS_0": joints, "WEIGHTS_0": bind_weights },
    });
    let mut mesh = json!({ "name": "placeholder" });
    if face_len > 0 {
        let names: Vec<String> = frames
            .iter()
            .find_map(|f| f.face_set.as_deref())
            .and_then(mocap_core::topology::topology)
            .filter(|t| t.len() == face_len)
            .map(|t| t.names.clone())
            .unwrap_or_else(|| (0..face_len).map(|i| format!("shape_{i}")).collect());
        let zero = b.push_floats(&[0.0; 9], "VEC3", true);
        primitive["targets"] = json!(vec![json!({ "POSITION": zero }); face_len]);
        mesh["weights"] = json!(vec![0.0; face_len]);
        mesh["extras"] = json!({ "targetNames": names });
    }
    mesh["primitives"] = json!([primitive]);
    nodes.push(json!({ "name": "placeholder", "mesh": 0, "skin": 0 }));
    let mesh_node = nodes.len() - 1;
    let scene_nodes = vec![0, mesh_node];
    if face_len > 0 {
        let weights: Vec<f32> = frames
            .iter()
            .flat_map(|f| (0..face_len).map(move |i| f.pose.face.get(i).copied().unwrap_or(0.0)))
            .collect();
        add_channel(&mut b, mesh_node, "weights", weights, "SCALAR");
    }

    let doc = json!({
        "asset": { "version": "2.0", "generator": "mocap-io" },
        "scene": 0,
        "scenes": [{ "nodes": scene_nodes }],
        "nodes": nodes,
        "skins": [{
            "name": "canonical",
            "skeleton": 0,
            "joints": (0..=n).collect::<Vec<_>>(),
            "inverseBindMatrices": ibm_acc,
        }],
        "animations": [{ "name": name, "samplers": samplers, "channels": channels }],
        "meshes": [mesh],
        "buffers": [{ "byteLength": b.bin.len() }],
        "bufferViews": b.views,
        "accessors": b.accessors,
    });
    Ok(glb(&doc, &b.bin))
}

/// Shortest-path-consistent quaternions keep LINEAR interpolation well behaved.
fn canonical_xyzw(q: Quat) -> [f32; 4] {
    q.normalized().canonical().0
}

fn glb(doc: &Value, bin: &[u8]) -> Vec<u8> {
    let mut json = serde_json::to_vec(doc).expect("serialisable");
    while !json.len().is_multiple_of(4) {
        json.push(b' ');
    }
    let mut bin = bin.to_vec();
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let total = 12 + 8 + json.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

pub fn write_clip(
    path: impl AsRef<Path>,
    rig: &Rig,
    frames: &[PoseFrame],
    name: &str,
) -> Result<(), GltfError> {
    std::fs::write(path, clip_glb(rig, frames, name)?)?;
    Ok(())
}

/// Parse a `.glb` into its JSON document and binary chunk (for tests and inspection).
pub fn read_glb(bytes: &[u8]) -> Option<(Value, Vec<u8>)> {
    if bytes.len() < 20 || &bytes[..4] != b"glTF" {
        return None;
    }
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let doc: Value = serde_json::from_slice(&bytes[20..20 + jlen]).ok()?;
    let rest = &bytes[20 + jlen..];
    let blen = u32::from_le_bytes(rest[..4].try_into().ok()?) as usize;
    Some((doc, rest[8..8 + blen].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::distance;
    use mocap_core::pose::Pose;

    fn frames(rig: &Rig, n: usize) -> Vec<PoseFrame> {
        (0..n)
            .map(|i| {
                let mut p: Pose = mocap_rig::rest_pose(rig);
                p.rotations[rig.idx("forearm_l")] =
                    Quat::from_axis_angle([1.0, 0.0, 0.0], i as f32 * 0.1);
                p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], i as f32 * 0.05);
                p.root_position[2] += i as f32 * 0.03;
                p.face = vec![0.0; 52];
                p.face[17] = i as f32 / n as f32; // jawOpen
                if i == 2 {
                    p.channels.insert("stretch_head".into(), 0.2);
                }
                PoseFrame {
                    track_id: 1,
                    frame_index: i as u64,
                    timestamp: 10.0 + i as f64 / 30.0,
                    skeleton_id: "canonical55".into(),
                    face_set: Some("arkit52".into()),
                    pose: p,
                    confidence: vec![],
                    contacts: vec![],
                }
            })
            .collect()
    }

    fn accessor_floats(doc: &Value, bin: &[u8], a: usize) -> Vec<f32> {
        let acc = &doc["accessors"][a];
        let view = &doc["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
        let off = view["byteOffset"].as_u64().unwrap() as usize;
        let len = view["byteLength"].as_u64().unwrap() as usize;
        bin[off..off + len]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn accessor_bytes(doc: &Value, bin: &[u8], a: usize) -> Vec<u8> {
        let acc = &doc["accessors"][a];
        let view = &doc["bufferViews"][acc["bufferView"].as_u64().unwrap() as usize];
        let off = view["byteOffset"].as_u64().unwrap() as usize;
        let len = view["byteLength"].as_u64().unwrap() as usize;
        bin[off..off + len].to_vec()
    }

    #[test]
    fn writes_a_valid_glb_with_skeleton_animation_and_face() {
        let rig = Rig::canonical();
        let fr = frames(&rig, 5);
        let bytes = clip_glb(&rig, &fr, "take").unwrap();
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len()
        );
        let (doc, bin) = read_glb(&bytes).unwrap();
        assert_eq!(doc["nodes"].as_array().unwrap().len(), 1 + 55 + 1);
        assert_eq!(doc["skins"][0]["joints"].as_array().unwrap().len(), 56);
        assert_eq!(doc["nodes"][0]["name"], "root");
        // Times start at zero.
        let anim = &doc["animations"][0];
        let input = anim["samplers"][0]["input"].as_u64().unwrap() as usize;
        let times = accessor_floats(&doc, &bin, input);
        assert_eq!(times.len(), 5);
        assert!(times[0].abs() < 1e-6 && (times[4] - 4.0 / 30.0).abs() < 1e-5);
        // Every channel's output count matches the keyframes.
        for c in anim["channels"].as_array().unwrap() {
            let s = &anim["samplers"][c["sampler"].as_u64().unwrap() as usize];
            let out = &doc["accessors"][s["output"].as_u64().unwrap() as usize];
            let per = if c["target"]["path"] == "weights" {
                52
            } else {
                1
            };
            assert_eq!(out["count"].as_u64().unwrap() as usize, 5 * per);
        }
        assert_eq!(doc["meshes"][0]["extras"]["targetNames"][17], "jawOpen");
        // A scale channel exists for the stretched head only.
        let scaled: Vec<_> = anim["channels"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["target"]["path"] == "scale")
            .map(|c| c["target"]["node"].as_u64().unwrap() as usize)
            .collect();
        assert_eq!(scaled, [rig.idx("head") + 1]);
    }

    /// Re-evaluating the node hierarchy from the written keyframes reproduces the posed rig.
    #[test]
    fn node_transforms_reproduce_world_positions() {
        let rig = Rig::canonical();
        let fr = frames(&rig, 3);
        let (doc, bin) = read_glb(&clip_glb(&rig, &fr, "t").unwrap()).unwrap();
        let anim = &doc["animations"][0];
        let mut local: Vec<(Quat, Vec3)> = (0..56)
            .map(|i| {
                let n = &doc["nodes"][i];
                let t: Vec<f32> = serde_json::from_value(n["translation"].clone()).unwrap();
                let r: Vec<f32> = serde_json::from_value(n["rotation"].clone()).unwrap();
                (Quat([r[0], r[1], r[2], r[3]]), [t[0], t[1], t[2]])
            })
            .collect();
        let frame = 2;
        for c in anim["channels"].as_array().unwrap() {
            let node = c["target"]["node"].as_u64().unwrap() as usize;
            let s = &anim["samplers"][c["sampler"].as_u64().unwrap() as usize];
            let data = accessor_floats(&doc, &bin, s["output"].as_u64().unwrap() as usize);
            match c["target"]["path"].as_str().unwrap() {
                "rotation" => {
                    local[node].0 = Quat(data[4 * frame..4 * frame + 4].try_into().unwrap())
                }
                "translation" => local[node].1 = data[3 * frame..3 * frame + 3].try_into().unwrap(),
                _ => {}
            }
        }
        let mut world: Vec<Rigid> = vec![Rigid::new(local[0].0, local[0].1)];
        for (j, joint) in rig.joints.iter().enumerate() {
            let parent = joint.parent.map_or(0, |p| p + 1);
            world.push(world[parent] * Rigid::new(local[j + 1].0, local[j + 1].1));
        }
        let w = fk(&rig, &fr[frame].pose);
        for j in 0..rig.len() {
            assert!(
                distance(world[j + 1].translation, w.heads[j]) < 1e-4,
                "{}",
                rig.joints[j].name
            );
        }
    }

    /// Clip with no face weights and no deformation channels.
    fn plain_frames(rig: &Rig, n: usize) -> Vec<PoseFrame> {
        frames(rig, n)
            .into_iter()
            .map(|mut f| {
                f.pose.face.clear();
                f.pose.channels.clear();
                f.face_set = None;
                f
            })
            .collect()
    }

    /// The three `.glb` chunks: the JSON bytes as written (padding included) and the BIN
    /// bytes, after checking the container's own framing.
    fn chunks(bytes: &[u8]) -> (Vec<u8>, Vec<u8>) {
        assert_eq!(&bytes[..4], b"glTF");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize,
            bytes.len(),
            "the header's total length must be the file's length"
        );
        let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(&bytes[16..20], b"JSON");
        let json = bytes[20..20 + jlen].to_vec();
        let rest = &bytes[20 + jlen..];
        let blen = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        assert_eq!(&rest[4..8], b"BIN\0");
        assert_eq!(rest.len(), 8 + blen, "nothing may follow the BIN chunk");
        (json, rest[8..].to_vec())
    }

    fn rigid_from_mat4(m: &[f32]) -> Rigid {
        let mut r = [[0.0f32; 3]; 3];
        for c in 0..3 {
            for row in 0..3 {
                r[row][c] = m[4 * c + row];
            }
        }
        Rigid::new(Quat::from_matrix(r), [m[12], m[13], m[14]])
    }

    fn channels_of<'a>(doc: &'a Value, path: &str) -> Vec<&'a Value> {
        doc["animations"][0]["channels"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["target"]["path"] == path)
            .collect()
    }

    /// Both chunks are padded to four bytes -- JSON with spaces, BIN with zeros -- and every
    /// buffer view stays four-byte aligned inside the buffer the header declares.
    #[test]
    fn glb_chunks_and_buffer_views_are_four_byte_aligned() {
        let rig = Rig::canonical();
        let mut padded = 0;
        // Several clip lengths, so the JSON length lands on every residue mod 4.
        for n in 1..=6 {
            let bytes = clip_glb(&rig, &frames(&rig, n), "take").unwrap();
            let (json, bin) = chunks(&bytes);
            assert!(
                json.len().is_multiple_of(4),
                "{n} frames: JSON chunk length"
            );
            assert!(bin.len().is_multiple_of(4), "{n} frames: BIN chunk length");
            let trailing = json.len() - (json.iter().rposition(|b| *b != b' ').unwrap() + 1);
            assert!(trailing < 4, "{n} frames: {trailing} bytes of JSON padding");
            if trailing > 0 {
                padded += 1;
                assert!(
                    json[json.len() - trailing..].iter().all(|b| *b == b' '),
                    "{n} frames: JSON must be padded with spaces"
                );
            }
            let doc: Value = serde_json::from_slice(&json).expect("the padding stays valid JSON");
            assert_eq!(
                doc["buffers"][0]["byteLength"].as_u64().unwrap() as usize,
                bin.len(),
                "{n} frames: the declared buffer length"
            );
            let mut end = 0;
            for (i, v) in doc["bufferViews"].as_array().unwrap().iter().enumerate() {
                let off = v["byteOffset"].as_u64().unwrap() as usize;
                let len = v["byteLength"].as_u64().unwrap() as usize;
                assert!(off.is_multiple_of(4), "{n} frames: view {i} offset {off}");
                assert!(len.is_multiple_of(4), "{n} frames: view {i} length {len}");
                assert!(off >= end, "{n} frames: view {i} overlaps the one before");
                assert!(
                    off + len <= bin.len(),
                    "{n} frames: view {i} runs past the buffer"
                );
                assert_eq!(v["buffer"], 0);
                end = off + len;
            }
            // Every accessor's element count agrees with the bytes behind it.
            for (i, a) in doc["accessors"].as_array().unwrap().iter().enumerate() {
                // f32 everywhere but `JOINTS_0`, which glTF requires to be an unsigned
                // integer type.
                let size = match a["componentType"].as_u64().unwrap() {
                    5126 => 4,
                    5121 => 1,
                    other => panic!("accessor {i} has component type {other}"),
                };
                let comps = match a["type"].as_str().unwrap() {
                    "SCALAR" => 1,
                    "VEC3" => 3,
                    "VEC4" => 4,
                    "MAT4" => 16,
                    other => panic!("accessor {i} has type {other}"),
                };
                let view = &doc["bufferViews"][a["bufferView"].as_u64().unwrap() as usize];
                assert_eq!(
                    a["count"].as_u64().unwrap() as usize * comps * size,
                    view["byteLength"].as_u64().unwrap() as usize,
                    "{n} frames: accessor {i} count does not match its view"
                );
            }
        }
        assert!(
            padded > 0,
            "no clip length needed JSON padding, so it was never exercised"
        );
    }

    /// The JSON document says what a consumer needs: one scene, one skin over the exported
    /// bones with inverse bind matrices that really invert the rest pose, and one named
    /// animation whose time accessor carries the `min`/`max` glTF requires.
    #[test]
    fn the_json_document_declares_the_scene_skin_and_animation() {
        let rig = Rig::canonical();
        let fr = frames(&rig, 4);
        let (doc, bin) = read_glb(&clip_glb(&rig, &fr, "walk").unwrap()).unwrap();
        assert_eq!(doc["asset"]["version"], "2.0");
        assert_eq!(doc["asset"]["generator"], "mocap-io");
        assert_eq!(doc["scene"], 0);
        assert_eq!(doc["scenes"].as_array().unwrap().len(), 1);
        assert_eq!(
            doc["scenes"][0]["nodes"][0], 0,
            "the scene starts at `root`"
        );

        let skin = &doc["skins"][0];
        assert_eq!(doc["skins"].as_array().unwrap().len(), 1);
        assert_eq!(skin["skeleton"], 0);
        assert_eq!(
            serde_json::from_value::<Vec<usize>>(skin["joints"].clone()).unwrap(),
            (0..=rig.len()).collect::<Vec<_>>()
        );
        let ibm_acc = skin["inverseBindMatrices"].as_u64().unwrap() as usize;
        assert_eq!(doc["accessors"][ibm_acc]["type"], "MAT4");
        assert_eq!(
            doc["accessors"][ibm_acc]["count"].as_u64().unwrap() as usize,
            rig.len() + 1
        );
        let ibm = accessor_floats(&doc, &bin, ibm_acc);
        let rest = fk(&rig, &mocap_rig::rest_pose(&rig));
        for j in 0..rig.len() {
            let got = rigid_from_mat4(&ibm[16 * (j + 1)..16 * (j + 2)]);
            let want = rest.frame(j).inverse();
            let name = &rig.joints[j].name;
            assert!(distance(got.translation, want.translation) < 1e-5, "{name}");
            assert!(got.rotation.angle_to(want.rotation) < 2e-3, "{name}");
        }

        let anim = &doc["animations"][0];
        assert_eq!(doc["animations"].as_array().unwrap().len(), 1);
        assert_eq!(anim["name"], "walk");
        // All samplers share one time accessor, which is the only one with min/max bounds.
        let inputs: std::collections::BTreeSet<u64> = anim["samplers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| s["input"].as_u64().unwrap())
            .collect();
        assert_eq!(inputs.len(), 1, "one shared time accessor");
        let input = *inputs.iter().next().unwrap() as usize;
        assert_eq!(doc["accessors"][input]["type"], "SCALAR");
        assert!(doc["accessors"][input]["min"].is_array());
        assert!(doc["accessors"][input]["max"].is_array());
        for s in anim["samplers"].as_array().unwrap() {
            assert_eq!(s["interpolation"], "LINEAR");
            let out = s["output"].as_u64().unwrap() as usize;
            assert!(
                doc["accessors"][out]["min"].is_null(),
                "animation outputs need no bounds"
            );
        }
    }

    /// The skin is reachable: exactly one node carries both `mesh` and `skin`, and that mesh's
    /// primitive carries `JOINTS_0` and `WEIGHTS_0` accessors that are valid per the glTF spec
    /// -- unsigned-byte joint indices into the skin's joint list, float weights summing to one
    /// per vertex, one of each per position. With no face weights the mesh loses its morph
    /// targets, not its binding.
    ///
    /// This is the structural half of the claim. That a consumer *uses* the binding is the
    /// Blender test's to prove (see SPEC.md).
    #[test]
    fn the_skin_is_bound_to_a_placeholder_mesh_with_valid_joints_and_weights() {
        let rig = Rig::canonical();
        for (what, fr) in [
            ("with face weights", frames(&rig, 3)),
            ("without", plain_frames(&rig, 3)),
        ] {
            let (doc, bin) = read_glb(&clip_glb(&rig, &fr, "t").unwrap()).unwrap();
            let nodes = doc["nodes"].as_array().unwrap();
            let bound: Vec<usize> = nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| !n["skin"].is_null())
                .map(|(i, _)| i)
                .collect();
            assert_eq!(bound.len(), 1, "{what}: one node references the skin");
            let node = &nodes[bound[0]];
            assert_eq!(node["skin"].as_u64().unwrap(), 0, "{what}");
            // A skin is only reachable from a node that carries a mesh as well.
            let mesh = node["mesh"].as_u64().unwrap() as usize;
            assert!(mesh < doc["meshes"].as_array().unwrap().len(), "{what}");
            let joint_count = doc["skins"][0]["joints"].as_array().unwrap().len();

            for prim in doc["meshes"][mesh]["primitives"].as_array().unwrap() {
                let attrs = &prim["attributes"];
                let verts = doc["accessors"][attrs["POSITION"].as_u64().unwrap() as usize]["count"]
                    .as_u64()
                    .unwrap() as usize;
                let j = attrs["JOINTS_0"].as_u64().unwrap() as usize;
                let w = attrs["WEIGHTS_0"].as_u64().unwrap() as usize;
                // glTF allows `JOINTS_0` as unsigned byte or short only, and `WEIGHTS_0` as
                // float or a normalised integer; neither may be normalised here.
                assert_eq!(doc["accessors"][j]["componentType"], 5121, "{what}");
                assert_eq!(doc["accessors"][j]["type"], "VEC4", "{what}");
                assert!(doc["accessors"][j]["normalized"].is_null(), "{what}");
                assert_eq!(doc["accessors"][w]["componentType"], 5126, "{what}");
                assert_eq!(doc["accessors"][w]["type"], "VEC4", "{what}");
                assert_eq!(
                    doc["accessors"][j]["count"].as_u64().unwrap() as usize,
                    verts,
                    "{what}: one joint tuple per vertex"
                );
                assert_eq!(
                    doc["accessors"][w]["count"].as_u64().unwrap() as usize,
                    verts,
                    "{what}: one weight tuple per vertex"
                );
                let indices = accessor_bytes(&doc, &bin, j);
                let weights = accessor_floats(&doc, &bin, w);
                let head = rig.idx("head") + 1;
                for v in 0..verts {
                    let sum: f32 = weights[4 * v..4 * v + 4].iter().sum();
                    assert!((sum - 1.0).abs() < 1e-6, "{what}: vertex {v} weighs {sum}");
                    for k in 0..4 {
                        assert!(weights[4 * v + k] >= 0.0, "{what}: negative weight");
                        assert!(
                            (indices[4 * v + k] as usize) < joint_count,
                            "{what}: joint index out of the skin's list"
                        );
                    }
                    // The placeholder rides `head`, the bone the face belongs to.
                    assert_eq!(indices[4 * v] as usize, head, "{what}");
                    assert_eq!(weights[4 * v], 1.0, "{what}");
                }
            }
        }
    }

    /// The bind bone is resolved against the rig being written, not through `Rig::idx`.
    ///
    /// A target rig is derived from the canonical one outside `mocap-rig` (bones dropped,
    /// inserted, renamed), and nothing outside that crate can rebuild the private name table
    /// `Rig::idx` reads, so the table keeps saying the canonical index. Both halves of the
    /// resolution are pinned here: a rig whose `head` moved, and one that renamed it away.
    #[test]
    fn the_placeholder_binds_to_the_written_rig_s_head_not_the_canonical_index() {
        // The joint the placeholder is weighted to, by name.
        let bound_bone = |rig: &Rig| -> String {
            let (doc, bin) = read_glb(&clip_glb(rig, &frames(rig, 2), "t").unwrap()).unwrap();
            let prim = &doc["meshes"][0]["primitives"][0];
            let a = prim["attributes"]["JOINTS_0"].as_u64().unwrap() as usize;
            let joint = accessor_bytes(&doc, &bin, a)[0] as usize;
            let node = doc["skins"][0]["joints"][joint].as_u64().unwrap() as usize;
            doc["nodes"][node]["name"].as_str().unwrap().to_string()
        };

        // A rig whose `head` sits somewhere else: the stale table still names the old index,
        // so resolving through it would bind the bone that took the head's place.
        let mut moved = Rig::canonical();
        let (canonical, other) = (moved.idx("head"), moved.idx("chest"));
        moved.joints[canonical].name = "chest".into();
        moved.joints[other].name = "head".into();
        assert_eq!(moved.idx("head"), canonical, "the name table is stale");
        assert_ne!(other, canonical);
        assert_eq!(bound_bone(&moved), "head");

        // A character that renamed its bones has no `head` to find: the head group's tail-most
        // bone is the head, whatever it is called.
        let mut renamed = Rig::canonical();
        renamed.joints[canonical].name = "mixamorig:Head".into();
        assert_eq!(bound_bone(&renamed), "mixamorig:Head");

        // And the canonical rig binds its own `head`, which is the common case.
        assert_eq!(bound_bone(&Rig::canonical()), "head");
    }

    /// Only the 55 deform bones and the `root` system bone leave the daemon: no IK target,
    /// pole or other system bone is in the file.
    #[test]
    fn only_the_deform_bones_and_root_are_exported() {
        let rig = Rig::canonical();
        let (doc, _) = read_glb(&clip_glb(&rig, &frames(&rig, 2), "t").unwrap()).unwrap();
        let nodes = doc["nodes"].as_array().unwrap();
        let names: Vec<&str> = nodes.iter().map(|n| n["name"].as_str().unwrap()).collect();
        assert_eq!(
            names[..=rig.len()],
            rig.exported_names(),
            "the skeleton must be exactly `root` plus the deform bones"
        );
        // The only other node is the skinned placeholder mesh.
        assert_eq!(names.len(), rig.len() + 2);
        assert_eq!(names[rig.len() + 1], "placeholder");
        for s in &rig.system {
            if !s.exported {
                assert!(
                    !names.contains(&s.name.as_str()),
                    "system bone {} must not be exported",
                    s.name
                );
            }
        }
        // Every bone node is a skin joint, and `root` is the only node without a parent.
        let mut children: Vec<usize> = vec![];
        for n in nodes {
            if let Some(cs) = n["children"].as_array() {
                children.extend(cs.iter().map(|c| c.as_u64().unwrap() as usize));
            }
        }
        for (j, name) in names.iter().enumerate().take(rig.len() + 1).skip(1) {
            assert_eq!(
                children.iter().filter(|&&c| c == j).count(),
                1,
                "{name} must have exactly one parent"
            );
        }
        assert!(!children.contains(&0), "`root` must have no parent");
    }

    /// Morph targets are named from the frame's face set, with an indexed fallback when the
    /// set is unknown or the wrong length, and a clip with no face weights leaves the
    /// placeholder mesh -- which the skin binds to either way -- without any.
    #[test]
    fn morph_target_names_come_from_the_face_set_with_an_indexed_fallback() {
        let rig = Rig::canonical();
        let fr = frames(&rig, 3);
        let (doc, _) = read_glb(&clip_glb(&rig, &fr, "t").unwrap()).unwrap();
        let mesh = &doc["meshes"][0];
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 1);
        assert_eq!(mesh["name"], "placeholder");
        assert_eq!(
            serde_json::from_value::<Vec<String>>(mesh["extras"]["targetNames"].clone()).unwrap(),
            mocap_core::topology::ARKIT52_NAMES
        );
        assert_eq!(
            mesh["primitives"][0]["targets"].as_array().unwrap().len(),
            52
        );
        assert_eq!(mesh["weights"].as_array().unwrap(), &vec![json!(0.0); 52]);
        assert_eq!(channels_of(&doc, "weights").len(), 1);

        // An unknown face set falls back to indices, and so does a length mismatch.
        for set in [Some("not_a_face_set"), None, Some("arkit52")] {
            let mut fr = frames(&rig, 2);
            for f in &mut fr {
                f.face_set = set.map(str::to_string);
                if set == Some("arkit52") {
                    f.pose.face.truncate(51); // the right set, the wrong length
                }
            }
            let (doc, _) = read_glb(&clip_glb(&rig, &fr, "t").unwrap()).unwrap();
            let names: Vec<String> =
                serde_json::from_value(doc["meshes"][0]["extras"]["targetNames"].clone()).unwrap();
            assert_eq!(names[0], "shape_0", "face set {set:?}");
            assert_eq!(names.len(), if set == Some("arkit52") { 51 } else { 52 });
        }

        // No face weights at all: the placeholder mesh stays, because it is what makes the
        // skin reachable, but it carries no targets, no weights and no `extras`.
        let (doc, _) = read_glb(&clip_glb(&rig, &plain_frames(&rig, 3), "t").unwrap()).unwrap();
        let mesh = &doc["meshes"][0];
        assert_eq!(doc["meshes"].as_array().unwrap().len(), 1);
        assert!(
            mesh["primitives"][0]["targets"].is_null(),
            "an empty face needs no morph targets"
        );
        assert!(mesh["weights"].is_null());
        assert!(mesh["extras"].is_null());
        assert_eq!(
            serde_json::from_value::<Vec<usize>>(doc["scenes"][0]["nodes"].clone()).unwrap(),
            vec![0, rig.len() + 1]
        );
        assert_eq!(doc["nodes"].as_array().unwrap().len(), rig.len() + 2);
        assert!(channels_of(&doc, "weights").is_empty());
    }

    /// Bone scale is written only when the pose carries deformation channels, and only for
    /// the bones those channels actually scale.
    #[test]
    fn bone_scale_appears_only_with_deformation_channels() {
        let rig = Rig::canonical();
        let (doc, _) = read_glb(&clip_glb(&rig, &plain_frames(&rig, 3), "t").unwrap()).unwrap();
        assert!(
            channels_of(&doc, "scale").is_empty(),
            "no channels means no scale"
        );

        // One stretch channel on the head: one scale channel, carrying `bone_scales`.
        let mut fr = plain_frames(&rig, 3);
        fr[2].pose.channels.insert("stretch_head".into(), 0.2);
        let (doc, bin) = read_glb(&clip_glb(&rig, &fr, "t").unwrap()).unwrap();
        let scales = channels_of(&doc, "scale");
        assert_eq!(scales.len(), 1);
        let head = rig.idx("head");
        assert_eq!(
            scales[0]["target"]["node"].as_u64().unwrap() as usize,
            head + 1
        );
        let sampler =
            &doc["animations"][0]["samplers"][scales[0]["sampler"].as_u64().unwrap() as usize];
        let data = accessor_floats(&doc, &bin, sampler["output"].as_u64().unwrap() as usize);
        assert_eq!(data.len(), 3 * fr.len(), "a key per frame");
        for (f, frame) in fr.iter().enumerate() {
            let want = bone_scales(&rig, &frame.pose)[head];
            assert!(
                distance(data[3 * f..3 * f + 3].try_into().unwrap(), want) < 1e-6,
                "frame {f} head scale"
            );
        }
        // The unstretched frames really are at unit scale, so the channel is not constant.
        assert_eq!(&data[..3], &[1.0, 1.0, 1.0]);
        // Frame 2 is the stretched one; the bone axis is local Y.
        assert!(
            data[3 * 2 + 1] > 1.1,
            "the stretched frame must scale along the bone"
        );
    }

    #[test]
    fn rejects_empty_and_misshapen_clips() {
        let rig = Rig::canonical();
        assert!(matches!(clip_glb(&rig, &[], "x"), Err(GltfError::Empty)));
        let mut f = frames(&rig, 1);
        f[0].pose.rotations.pop();
        assert!(matches!(
            clip_glb(&rig, &f, "x"),
            Err(GltfError::Shape(0, 55))
        ));
    }
}
