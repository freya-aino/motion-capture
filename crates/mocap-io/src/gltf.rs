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
//!
//! Reading goes the other way and reads only the *skeleton*: [`skin_armature`] imports a skin
//! as an `Armature` -- a character to retarget onto, with each bone's whole rest frame, roll
//! included, which is what a BVH hierarchy cannot state (`IO-7`). Clips are still write-only;
//! nothing here reads an animation back.

use mocap_core::math::{Quat, Rigid, Vec3, add, cross, distance, dot, length, scale, sub};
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
    /// Only the reader raises the five below.
    #[error("not a glTF binary container: no `glTF` magic, or the chunks do not frame")]
    NotGlb,
    #[error("malformed glTF: {0}")]
    Malformed(String),
    #[error("no skin to import: {0}")]
    NoSkin(String),
    #[error("unsupported glTF: {0}")]
    Unsupported(String),
    #[error(
        "{0} bone(s) state no length and none can be derived ({1}): a glTF node says where a \
         joint *is*, never where a bone ends, so a bone with no child has no tail in the file. \
         This crate's exporter states one per joint node in `extras.{BONE_LENGTH}`."
    )]
    NoLength(usize, String),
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
        // `extras.boneLength`: the one thing a glTF node cannot say (see [`skin_armature`]).
        let mut node = json!({
            "name": joint.name,
            "translation": t,
            "rotation": r.0,
            "extras": { BONE_LENGTH: joint.length },
        });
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

/// Parse a `.glb` into its JSON document and binary chunk.
///
/// Every slice is checked: this is the entry point of [`skin_armature`], so a truncated or
/// otherwise malformed file must come back as `None` rather than as a panic.
pub fn read_glb(bytes: &[u8]) -> Option<(Value, Vec<u8>)> {
    if bytes.len() < 20 || &bytes[..4] != b"glTF" {
        return None;
    }
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let doc: Value = serde_json::from_slice(bytes.get(20..20usize.checked_add(jlen)?)?).ok()?;
    let rest = bytes.get(20 + jlen..)?;
    let blen = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?) as usize;
    Some((doc, rest.get(8..8usize.checked_add(blen)?)?.to_vec()))
}

// ---------------------------------------------------------------------------
// The skin reader (`IO-7`)
// ---------------------------------------------------------------------------

/// Where this crate states a bone's length: `extras.boneLength` on the joint's node, in the
/// node's own local units (so a scaled chain scales it like everything else).
///
/// glTF has no bone length and no bone tail at all -- a joint is a node, which is a point with
/// a frame -- so a round trip through a skin needs the one number the format does not carry.
/// `extras` is the spec's own escape hatch for exactly this: a consumer that does not know the
/// key ignores it, and Blender -- the one real consumer in the suite -- reconstructs exactly
/// what it did before the key was there. The rejected alternative was the FBX convention of
/// appending a *tip node* per chain end,
/// which would have cost every consumer 20 extra joints (the 15 leaf bones plus the 5 whose
/// tail is not a child's head) to serve this crate's own importer.
pub const BONE_LENGTH: &str = "boneLength";

/// What to do with a **leaf** bone whose length the file does not state.
///
/// Every skeleton has leaves -- the Canonical Rig has 15, the fingertips, the toes, the jaw
/// and the eyes -- and a leaf node has no child to take a tail from, so in a skin that carries
/// no [`BONE_LENGTH`] (anything this crate did not write) their tails are simply not in the
/// file. A BVH hierarchy *does* state them, in its `End Site`, which is the one respect in
/// which a skin carries less than a hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LeafLength {
    /// Refuse the file, naming the bones ([`GltfError::NoLength`]). The default, and the same
    /// answer `bvh::armature` gives a bone with no child and no `End Site`: a proportion
    /// measured off an invented length is a lie, and `TargetRig::group_ratio` measures them.
    Refuse,
    /// Stand in the parent bone's length times this factor, and report how many bones took it
    /// ([`SkinImport::assumed_lengths`]) so a caller can refuse the character instead. A leaf
    /// with no parent -- a one-bone skin -- is still refused.
    FromParent(f32),
}

/// Options for [`skin_armature`].
#[derive(Clone, Debug, PartialEq)]
pub struct SkinOptions {
    /// The character's name, which becomes the rig's.
    pub name: String,
    /// Which skin to import; `None` finds it through the node that uses one, which is how a
    /// glTF consumer reaches a skin at all, and falls back to a sole skin.
    pub skin: Option<usize>,
    /// What an unstated leaf tail does.
    pub leaf_length: LeafLength,
}

impl Default for SkinOptions {
    fn default() -> Self {
        SkinOptions {
            name: "gltf".into(),
            skin: None,
            leaf_length: LeafLength::Refuse,
        }
    }
}

/// How far the skin's `inverseBindMatrices` disagree with its node hierarchy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BindDeviation {
    /// Largest rotation difference, rad.
    pub rotation: f32,
    /// Largest head difference, metres.
    pub head: f32,
}

/// What [`skin_armature`] read, and what it had to derive.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinImport {
    pub armature: mocap_rig::rig::Armature,
    /// The cross-check, or `None` when the skin declares no `inverseBindMatrices` (glTF makes
    /// them optional, defaulting to identity).
    pub bind_deviation: Option<BindDeviation>,
    /// Bones whose length the file **stated** (`extras.boneLength`).
    pub stated_lengths: usize,
    /// Bones whose length was derived from a child's head instead.
    pub derived_lengths: usize,
    /// Leaf bones that took [`LeafLength::FromParent`], which is a stand-in and not a
    /// measurement: nothing in the file says how long they are.
    pub assumed_lengths: usize,
}

/// A node's transform: rotation, translation and a **uniform** scale.
///
/// A real skeleton uses the node scale -- a centimetre model is a skeleton under a node scaled
/// by 0.01 -- so the chain is a similarity and not a [`Rigid`]. A non-uniform, zero or
/// mirrored scale is refused rather than flattened: under one, a bone frame is not a rotation
/// and every length measured off it is wrong by a different factor per axis.
#[derive(Clone, Copy, Debug)]
struct Similarity {
    rotation: Quat,
    translation: Vec3,
    scale: f32,
}

impl Similarity {
    const IDENTITY: Similarity = Similarity {
        rotation: Quat::IDENTITY,
        translation: [0.0; 3],
        scale: 1.0,
    };

    /// `self`, then `child` -- whose transform is expressed in `self`'s space.
    fn then(&self, child: &Similarity) -> Similarity {
        Similarity {
            rotation: self.rotation * child.rotation,
            translation: add(
                self.translation,
                self.rotation.rotate(scale(child.translation, self.scale)),
            ),
            scale: self.scale * child.scale,
        }
    }

    fn inverse(&self) -> Similarity {
        let r = self.rotation.inverse();
        Similarity {
            rotation: r,
            translation: scale(r.rotate(self.translation), -1.0 / self.scale),
            scale: 1.0 / self.scale,
        }
    }
}

fn floats(v: &Value) -> Option<Vec<f32>> {
    v.as_array()?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32))
        .collect()
}

/// One positive scale from a node's three, or a refusal naming which.
fn uniform_scale(s: [f32; 3], what: &str) -> Result<f32, GltfError> {
    let (lo, hi) = s
        .iter()
        .fold((f32::INFINITY, 0.0f32), |(l, h), &v| (l.min(v), h.max(v)));
    if !(lo.is_finite() && lo > 1e-9) {
        return Err(GltfError::Unsupported(format!(
            "{what} has scale {s:?}, which is zero, mirrored or not finite"
        )));
    }
    if hi - lo > 1e-4 * hi {
        return Err(GltfError::Unsupported(format!(
            "{what} has the non-uniform scale {s:?}; a bone frame under one is not a rotation"
        )));
    }
    Ok(0.5 * (lo + hi))
}

/// Column-major 4x4 to a similarity, refusing shear and reflection.
fn similarity_from_mat4(m: &[f32], what: &str) -> Result<Similarity, GltfError> {
    let col = |c: usize| [m[4 * c], m[4 * c + 1], m[4 * c + 2]];
    let (c0, c1, c2) = (col(0), col(1), col(2));
    if dot(cross(c0, c1), c2) <= 0.0 {
        return Err(GltfError::Unsupported(format!(
            "{what} is mirrored or degenerate"
        )));
    }
    let s = [length(c0), length(c1), length(c2)];
    let scale = uniform_scale(s, what)?;
    let mut r = [[0.0f32; 3]; 3];
    for (c, col) in [c0, c1, c2].iter().enumerate() {
        for row in 0..3 {
            r[row][c] = col[row] / s[c];
        }
    }
    Ok(Similarity {
        rotation: Quat::from_matrix(r).normalized(),
        translation: [m[12], m[13], m[14]],
        scale,
    })
}

/// A node's local transform, from `matrix` or from TRS -- glTF allows either.
fn node_transform(n: &Value, i: usize) -> Result<Similarity, GltfError> {
    let what = format!("node {i}");
    let bad = |why: &str| GltfError::Malformed(format!("node {i}: {why}"));
    if let Some(m) = n.get("matrix") {
        let m = floats(m).ok_or_else(|| bad("`matrix` is not numbers"))?;
        if m.len() != 16 || m.iter().any(|v| !v.is_finite()) {
            return Err(bad("`matrix` is not 16 finite numbers"));
        }
        return similarity_from_mat4(&m, &what);
    }
    let read = |key: &str, n_comps: usize| -> Result<Option<Vec<f32>>, GltfError> {
        match n.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => {
                let v = floats(v).filter(|v| v.len() == n_comps && v.iter().all(|x| x.is_finite()));
                v.map(Some)
                    .ok_or_else(|| bad(&format!("`{key}` is not {n_comps} finite numbers")))
            }
        }
    };
    let t = read("translation", 3)?.unwrap_or_else(|| vec![0.0; 3]);
    let r = read("rotation", 4)?.unwrap_or_else(|| vec![0.0, 0.0, 0.0, 1.0]);
    let s = read("scale", 3)?.unwrap_or_else(|| vec![1.0; 3]);
    let rotation = Quat([r[0], r[1], r[2], r[3]]);
    if rotation.norm() < 1e-6 {
        return Err(bad("`rotation` is not a quaternion"));
    }
    Ok(Similarity {
        rotation: rotation.normalized(),
        translation: [t[0], t[1], t[2]],
        scale: uniform_scale([s[0], s[1], s[2]], &what)?,
    })
}

/// A tightly-read `f32` accessor: `bufferView` and accessor offsets, `byteStride`, float
/// components only, and the glb's own `BIN` chunk as the only buffer.
fn accessor_floats_of(doc: &Value, bin: &[u8], a: usize, ty: &str) -> Result<Vec<f32>, GltfError> {
    let bad = |why: String| GltfError::Malformed(format!("accessor {a}: {why}"));
    let acc = doc
        .get("accessors")
        .and_then(|v| v.get(a))
        .ok_or_else(|| bad("does not exist".into()))?;
    if acc.get("sparse").is_some() {
        return Err(GltfError::Unsupported(format!("accessor {a} is sparse")));
    }
    if acc["type"].as_str() != Some(ty) {
        return Err(bad(format!("is not {ty}")));
    }
    if acc["componentType"].as_u64() != Some(5126) {
        return Err(bad("is not float".into()));
    }
    let comps = match ty {
        "SCALAR" => 1,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        _ => unreachable!("accessor type"),
    };
    let count = acc["count"]
        .as_u64()
        .ok_or_else(|| bad("has no count".into()))? as usize;
    let view_i = acc["bufferView"]
        .as_u64()
        .ok_or_else(|| bad("has no bufferView".into()))? as usize;
    let view = doc
        .get("bufferViews")
        .and_then(|v| v.get(view_i))
        .ok_or_else(|| bad(format!("names bufferView {view_i}, which does not exist")))?;
    if view["buffer"].as_u64().unwrap_or(0) != 0 {
        return Err(GltfError::Unsupported(format!(
            "accessor {a} reads a buffer other than the glb's own `BIN` chunk"
        )));
    }
    let base = view["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let stride = view["byteStride"].as_u64().unwrap_or(0) as usize;
    let stride = if stride == 0 { 4 * comps } else { stride };
    let mut out = Vec::with_capacity(count * comps);
    for i in 0..count {
        let at = base + i * stride;
        let chunk = bin
            .get(at..at + 4 * comps)
            .ok_or_else(|| bad("reads past the end of the binary chunk".into()))?;
        out.extend(
            chunk
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c)),
        );
    }
    Ok(out)
}

/// Import a glTF **skin** as an armature: the character, not the motion (`IO-7`).
///
/// Takes the bytes of a `.glb` and returns what [`mocap_rig::Rig::from_armature`] consumes --
/// the same seam [`crate::bvh::armature`] feeds, deliberately, so there is one armature type
/// and one `Rig` constructor and this route is a second *reader*, not a second model.
///
/// **What this carries that a BVH hierarchy cannot.** A glTF joint is a node with a rotation,
/// so it states the bone's whole rest *frame*, roll included. A BVH joint has an offset and no
/// frame at all, so `bvh::armature` has to derive the minimal-twist one from where the next
/// joint is -- which is right for 50 of the Canonical Rig's 55 bones and wrong for the five
/// whose tail is not a child's head (`head` by 2.063 rad, the clavicles by 0.108, the hands by
/// 0.126; see `bvh`'s `a_canonical_hierarchy_imports_back_as_the_canonical_skeleton`). Here all
/// 55 come back, which is the whole point of the route.
///
/// **The node hierarchy is the source and the inverse bind matrices are the cross-check**, not
/// the other way round. `inverseBindMatrices` are joint-space-from-mesh-space *at bind time*,
/// which is a statement about the pose a mesh was skinned in; the node TRS chain is the rest
/// pose the file is currently in, which is what an armature is. The two usually agree and are
/// *allowed* to differ -- a mesh may legitimately be bound in a pose that is not the rest pose
/// -- so a disagreement is reported ([`SkinImport::bind_deviation`]) and logged, never
/// resolved by preferring whichever is convenient. On this crate's own export they agree to
/// the float noise, which is what the acceptance test asserts.
///
/// **Units and axes have no guess, unlike the BVH route.** glTF is metres, Y-up and
/// right-handed by specification, which is this project's convention, so nothing is scaled or
/// swapped and there is no `unit_scale` or `z_up` option to get wrong. A node's own scale *is*
/// honoured, because that is where a centimetre model puts its factor.
///
/// **The length is the one thing the format does not carry** -- see [`BONE_LENGTH`]. Per bone,
/// in order: the stated length; else the furthest child joint's head projected onto the bone's
/// own +Y axis (which the frame gives exactly, so the error is a scalar along a known axis and
/// not a misorientation); else, for a leaf, whatever [`LeafLength`] says, which by default is
/// to refuse the bone rather than import it as a point -- exactly as `bvh::armature` refuses
/// one with no child and no `End Site`. [`SkinImport`] reports how many lengths were stated,
/// derived and assumed, because they are three different qualities of number.
///
/// **What it does not decide.** `like` is a hint for per-bone parameters, from the same alias
/// table the BVH route uses (`Mapping::by_names`) and not a mapping: this crate is NEUTRAL and
/// names no mapper crate. Nothing here resolves a name to an index for a channel, and the
/// armature is handed to `from_armature`, which builds the name index itself and refuses a
/// duplicate spelling (`RIG-9`, `RET-10`).
pub fn skin_armature(rig: &Rig, bytes: &[u8], opts: &SkinOptions) -> Result<SkinImport, GltfError> {
    use mocap_rig::rig::{Armature, ArmatureBone};

    let (doc, bin) = read_glb(bytes).ok_or(GltfError::NotGlb)?;
    let nodes = doc
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| GltfError::Malformed("the document has no `nodes`".into()))?;

    // The node tree: at most one parent each, and every index in range.
    let mut parent: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut children: Vec<Vec<usize>> = vec![vec![]; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        let Some(cs) = n.get("children") else {
            continue;
        };
        let cs = cs
            .as_array()
            .ok_or_else(|| GltfError::Malformed(format!("node {i}: `children` is not an array")))?;
        for c in cs {
            let c = c
                .as_u64()
                .ok_or_else(|| GltfError::Malformed(format!("node {i}: a child is not an index")))?
                as usize;
            if c >= nodes.len() {
                return Err(GltfError::Malformed(format!(
                    "node {i} has child {c}, which does not exist"
                )));
            }
            if c == i {
                return Err(GltfError::Malformed(format!("node {i} is its own child")));
            }
            if parent[c].is_some() {
                return Err(GltfError::Malformed(format!(
                    "node {c} has more than one parent"
                )));
            }
            parent[c] = Some(i);
            children[i].push(c);
        }
    }

    // World transforms, roots down. A node in a parent cycle is reachable from no root and so
    // never gets one, which is caught below for the joints that matter.
    let local: Vec<Similarity> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| node_transform(n, i))
        .collect::<Result<_, _>>()?;
    let mut world: Vec<Option<Similarity>> = vec![None; nodes.len()];
    let mut stack: Vec<usize> = (0..nodes.len()).filter(|&i| parent[i].is_none()).collect();
    while let Some(i) = stack.pop() {
        let w = match parent[i] {
            None => local[i],
            Some(p) => world[p].unwrap_or(Similarity::IDENTITY).then(&local[i]),
        };
        world[i] = Some(w);
        stack.extend(children[i].iter().copied());
    }

    // The skin: the caller's choice, else the node that uses one -- which is the only way a
    // glTF consumer reaches a skin -- else a sole skin.
    let skins = doc
        .get("skins")
        .and_then(Value::as_array)
        .map_or(&[][..], |s| s);
    if skins.is_empty() {
        return Err(GltfError::NoSkin("the document declares none".into()));
    }
    let chosen = match opts.skin {
        Some(s) => s,
        None => nodes
            .iter()
            .find_map(|n| n.get("skin").and_then(Value::as_u64))
            .map(|s| s as usize)
            .or(if skins.len() == 1 { Some(0) } else { None })
            .ok_or_else(|| {
                GltfError::NoSkin(format!(
                    "{} skins and no node uses one, so none is reachable; name one",
                    skins.len()
                ))
            })?,
    };
    let skin = skins.get(chosen).ok_or_else(|| {
        GltfError::Malformed(format!(
            "skin {chosen} does not exist; the document has {}",
            skins.len()
        ))
    })?;

    // The joints, as node indices: in range, each node once.
    let joint_nodes: Vec<usize> = skin
        .get("joints")
        .and_then(Value::as_array)
        .ok_or_else(|| GltfError::Malformed(format!("skin {chosen} has no `joints`")))?
        .iter()
        .map(|j| {
            j.as_u64().map(|j| j as usize).ok_or_else(|| {
                GltfError::Malformed(format!("skin {chosen}: a joint is not an index"))
            })
        })
        .collect::<Result<_, _>>()?;
    if joint_nodes.is_empty() {
        return Err(GltfError::Malformed(format!("skin {chosen} has no joints")));
    }
    let mut in_skin: Vec<Option<usize>> = vec![None; nodes.len()];
    for (j, &n) in joint_nodes.iter().enumerate() {
        if n >= nodes.len() {
            return Err(GltfError::Malformed(format!(
                "skin {chosen} names node {n}, which does not exist"
            )));
        }
        if in_skin[n].is_some() {
            return Err(GltfError::Malformed(format!(
                "skin {chosen} names node {n} twice"
            )));
        }
        if world[n].is_none() {
            return Err(GltfError::Malformed(format!(
                "joint node {n} is in a parent cycle, so it has no rest transform"
            )));
        }
        in_skin[n] = Some(j);
    }

    // Each joint's parent *bone* is its nearest ancestor that is also a joint, which is how a
    // skin states a skeleton: the joint list is flat and the hierarchy is the nodes'.
    let bone_parent: Vec<Option<usize>> = joint_nodes
        .iter()
        .map(|&n| {
            let mut at = parent[n];
            while let Some(p) = at {
                if let Some(j) = in_skin[p] {
                    return Some(j);
                }
                at = parent[p];
            }
            None
        })
        .collect();
    let roots: Vec<usize> = (0..joint_nodes.len())
        .filter(|&j| bone_parent[j].is_none())
        .collect();
    if roots.len() != 1 {
        return Err(GltfError::Malformed(format!(
            "skin {chosen} has {} root bones ({}); an armature has exactly one",
            roots.len(),
            roots
                .iter()
                .map(|&j| node_name(nodes, joint_nodes[j]))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }

    // Parents before children, which `Armature` requires. A skin whose joint list is already
    // in that order -- as this crate's export is -- keeps it exactly: each pass emits, in the
    // file's own order, every joint whose parent is already out, so the first pass emits all of
    // a well-ordered list and an imported rig's bone order is the file's.
    let mut order: Vec<usize> = Vec::with_capacity(joint_nodes.len());
    let mut placed = vec![false; joint_nodes.len()];
    while order.len() < joint_nodes.len() {
        let before = order.len();
        for j in 0..joint_nodes.len() {
            if !placed[j] && bone_parent[j].is_none_or(|p| placed[p]) {
                placed[j] = true;
                order.push(j);
            }
        }
        if order.len() == before {
            return Err(GltfError::Malformed(format!(
                "skin {chosen}'s joints are in a parent cycle"
            )));
        }
    }
    let mut slot = vec![0usize; joint_nodes.len()];
    for (i, &j) in order.iter().enumerate() {
        slot[j] = i;
    }

    // `like`: the same alias table the BVH route uses, over the bones' own names.
    let names: Vec<String> = order
        .iter()
        .map(|&j| node_name(nodes, joint_nodes[j]))
        .collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mapping = crate::bvh::Mapping::by_names(rig, &refs);
    let mut like: Vec<Option<String>> = vec![None; names.len()];
    for (c, m) in mapping.joints.iter().enumerate() {
        if let Some(i) = m {
            like[*i] = Some(rig.joints[c].name.clone());
        }
    }

    // Heads and frames straight off the node chain; lengths from the file or from a child.
    let frames: Vec<Similarity> = order
        .iter()
        .map(|&j| world[joint_nodes[j]].expect("checked above"))
        .collect();
    let mut stated_lengths = 0;
    let mut derived_lengths = 0;
    let mut assumed_lengths = 0;
    let mut missing: Vec<&str> = vec![];
    let mut bones: Vec<ArmatureBone> = Vec::with_capacity(names.len());
    for (i, &j) in order.iter().enumerate() {
        let w = frames[i];
        let axis = w.rotation.rotate([0.0, 1.0, 0.0]);
        let stated = nodes[joint_nodes[j]]
            .get("extras")
            .and_then(|e| e.get(BONE_LENGTH))
            .and_then(Value::as_f64)
            .map(|l| l as f32 * w.scale)
            .filter(|l| l.is_finite() && *l > 1e-9);
        let length = match stated {
            Some(l) => {
                stated_lengths += 1;
                l
            }
            None => {
                let derived = (0..joint_nodes.len())
                    .filter(|&k| bone_parent[k] == Some(j))
                    .map(|k| dot(sub(frames[slot[k]].translation, w.translation), axis))
                    .fold(0.0f32, f32::max);
                match (derived > 1e-9, opts.leaf_length, bone_parent[j]) {
                    (true, _, _) => {
                        derived_lengths += 1;
                        derived
                    }
                    // The parent is already out (`order` puts it there), so its length is
                    // known; `get` rather than an index because a bone refused earlier leaves
                    // `bones` shorter than `order` and a panic is never the answer here.
                    (false, LeafLength::FromParent(f), Some(p))
                        if f > 0.0 && bones.len() > slot[p] =>
                    {
                        assumed_lengths += 1;
                        bones[slot[p]].length * f
                    }
                    _ => {
                        missing.push(&names[i]);
                        continue;
                    }
                }
            }
        };
        bones.push(ArmatureBone {
            name: names[i].clone(),
            parent: bone_parent[j].map(|p| slot[p]),
            rest_head: w.translation,
            rest_rotation: w.rotation,
            length,
            like: like[i].clone(),
        });
    }
    if !missing.is_empty() {
        return Err(GltfError::NoLength(missing.len(), missing.join(", ")));
    }

    // The cross-check. A disagreement is the file telling us the mesh was bound in a pose that
    // is not this rest pose, which says nothing about the skeleton -- so it is reported, not
    // obeyed.
    let bind_deviation = match skin.get("inverseBindMatrices").and_then(Value::as_u64) {
        None => None,
        Some(a) => {
            let m = accessor_floats_of(&doc, &bin, a as usize, "MAT4")?;
            if m.len() != 16 * joint_nodes.len() {
                return Err(GltfError::Malformed(format!(
                    "skin {chosen} has {} joints but {} inverse bind matrices",
                    joint_nodes.len(),
                    m.len() / 16
                )));
            }
            let mut dev = BindDeviation {
                rotation: 0.0,
                head: 0.0,
            };
            for (i, &j) in order.iter().enumerate() {
                let what = format!("the inverse bind matrix of joint {j}");
                let bind = similarity_from_mat4(&m[16 * j..16 * j + 16], &what)?.inverse();
                dev.rotation = dev.rotation.max(bind.rotation.angle_to(frames[i].rotation));
                dev.head = dev
                    .head
                    .max(distance(bind.translation, frames[i].translation));
            }
            if dev.rotation > 2e-3 || dev.head > 1e-4 {
                tracing::warn!(
                    rotation = dev.rotation,
                    head = dev.head,
                    "the skin's inverse bind matrices disagree with its node hierarchy; the \
                     rest pose is taken from the nodes (the matrices are bind-time)"
                );
            }
            Some(dev)
        }
    };

    Ok(SkinImport {
        armature: Armature {
            name: opts.name.clone(),
            source: "glTF skin".into(),
            bones,
        },
        bind_deviation,
        stated_lengths,
        derived_lengths,
        assumed_lengths,
    })
}

/// A node's name, or a stand-in: glTF names are optional, and a nameless bone is still a bone.
/// Two bones with one name are `from_armature`'s to refuse, not this reader's to resolve.
fn node_name(nodes: &[Value], i: usize) -> String {
    nodes[i]
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map_or_else(|| format!("node_{i}"), str::to_string)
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
        // Every bone node states its length, which glTF has no field for and the skin reader
        // needs (`BONE_LENGTH`); `root` is a system bone and has none.
        assert!(nodes[0]["extras"].is_null(), "`root` has no bone length");
        for (j, joint) in rig.joints.iter().enumerate() {
            let stated = nodes[j + 1]["extras"][BONE_LENGTH]
                .as_f64()
                .unwrap_or_else(|| panic!("{} states no length", joint.name))
                as f32;
            assert!(
                (stated - joint.length).abs() < 1e-6,
                "{}: {stated} vs {}",
                joint.name,
                joint.length
            );
        }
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

    // ----- the skin reader (`IO-7`) -----

    /// The document with one JSON edit, repacked -- so a fixture is this crate's own export
    /// with exactly one thing wrong (or one thing missing), and not a hand-copied file.
    fn edited(bytes: &[u8], f: impl FnOnce(&mut Value)) -> Vec<u8> {
        let (mut doc, bin) = read_glb(bytes).expect("a glb");
        f(&mut doc);
        glb(&doc, &bin)
    }

    /// Node indices by name, which the edits below address nodes by.
    fn node_index(doc: &Value, name: &str) -> usize {
        doc["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .position(|n| n["name"] == name)
            .unwrap_or_else(|| panic!("no node called {name}"))
    }

    fn tail(b: &mocap_rig::rig::ArmatureBone) -> Vec3 {
        add(b.rest_head, b.rest_rotation.rotate([0.0, b.length, 0.0]))
    }

    /// The acceptance of `IO-7`: a glTF skin imports to an `Armature` whose bone frames and
    /// tails are the source's -- **all 55**, where the BVH route recovers 50.
    ///
    /// The comparison is against `Rig::canonical()`'s own rest pose, not against anything the
    /// writer put in the file, so this is not a tautology over the two halves: for it to pass
    /// while both halves are wrong, the error would have to be the exact inverse of itself
    /// through two different code paths (the writer composes local rest transforms; the reader
    /// composes node TRS). Two further guards are independent of this test: the skin's own
    /// `inverseBindMatrices`, written from `fk` rather than from the local transforms, are
    /// cross-checked here (`bind_deviation`), and `tests/blender_gltf.rs` has a real consumer
    /// read the same node hierarchy and land the bones in the same places.
    ///
    /// The clip handed in is *posed*, deliberately: a skin is the character and the animation
    /// is the motion, so the rest skeleton must come back from the nodes whatever the keys say.
    #[test]
    fn a_canonical_skin_imports_back_as_the_canonical_skeleton() {
        /// Tolerance on a bone frame, rad: the same bound the BVH route's test uses, above
        /// `Quat::angle_to`'s ~9e-4 noise floor.
        const FRAME_TOL: f32 = 2e-3;
        /// What the BVH route loses, with the deviation pinned in
        /// `bvh::tests::a_canonical_hierarchy_imports_back_as_the_canonical_skeleton`.
        const BVH_LOSES: [(&str, f32); 5] = [
            ("head", 2.063),
            ("clavicle_l", 0.108),
            ("clavicle_r", 0.108),
            ("hand_l", 0.126),
            ("hand_r", 0.126),
        ];

        let rig = Rig::canonical();
        let bytes = clip_glb(&rig, &frames(&rig, 3), "walk").unwrap();
        let im = skin_armature(&rig, &bytes, &SkinOptions::default()).expect("a readable skin");
        let a = &im.armature;
        assert_eq!(a.source, "glTF skin");
        assert_eq!(
            a.bones.len(),
            rig.len() + 1,
            "`root` and the 55 deform bones, which is what the exporter writes"
        );
        assert_eq!(a.bones[0].name, "root", "the skin's root bone comes first");
        assert_eq!(a.bones[0].parent, None);
        // Every deform bone states its length; `root` is a system bone and has none, so its
        // length is the one derived from a child (the pelvis above it).
        assert_eq!(im.stated_lengths, rig.len());
        assert_eq!(im.derived_lengths, 1);
        let dev = im.bind_deviation.expect("the skin declares them");
        assert!(
            dev.rotation < 1e-3 && dev.head < 1e-5,
            "the node chain and the inverse bind matrices must agree: {dev:?}"
        );

        let rest = fk(&rig, &mocap_rig::rest_pose(&rig));
        let mut checked = 0;
        for b in &a.bones {
            let Some(c) = rig.index(&b.name) else {
                assert_eq!(b.name, "root");
                continue;
            };
            assert_eq!(b.like.as_deref(), Some(b.name.as_str()), "{}", b.name);
            assert!(distance(b.rest_head, rest.heads[c]) < 1e-5, "{}", b.name);
            // The **frame**, roll included -- not just the direction the BVH route recovers.
            let off = b.rest_rotation.angle_to(rest.rotations[c]);
            assert!(off < FRAME_TOL, "{}: {off} rad", b.name);
            assert!(
                (b.length - rig.joints[c].length).abs() < 1e-5,
                "{}: {} vs {}",
                b.name,
                b.length,
                rig.joints[c].length
            );
            assert!(
                distance(tail(b), rest.tail(&rig, c)) < 1e-5,
                "{}: the tail",
                b.name
            );
            checked += 1;
        }
        assert_eq!(checked, rig.len(), "all 55 deform bones were compared");

        // The five the BVH route cannot state, called out by name: this is the difference the
        // whole route exists for, so it is asserted and not left implied by the sweep above.
        for (name, bvh) in BVH_LOSES {
            let b = a.bones.iter().find(|b| b.name == name).expect("the bone");
            let c = rig.index(name).unwrap();
            let off = b.rest_rotation.angle_to(rest.rotations[c]);
            assert!(
                off < FRAME_TOL,
                "{name}: {off} rad, where the BVH hierarchy is off by {bvh}"
            );
        }

        // And the rig it builds, through the one constructor (`IO-6`'s seam).
        let imported = mocap_rig::Rig::from_armature(a).expect("a valid armature");
        let iw = fk(&imported, &mocap_rig::rest_pose(&imported));
        for (i, b) in a.bones.iter().enumerate() {
            assert!(distance(iw.heads[i], b.rest_head) < 1e-5, "{}", b.name);
            assert!(
                distance(iw.tail(&imported, i), tail(b)) < 1e-5,
                "{}",
                b.name
            );
        }
    }

    /// What the node hierarchy states on its own, with `extras.boneLength` taken away:
    /// **every** frame, and a tail only where a child's head happens to be the tail.
    ///
    /// Measured, so the cost of the one thing this crate adds to the format is on the record
    /// and not asserted: of the Canonical Rig's 55 bones, 35 have a child at their tail, 5 have
    /// children that are not at their tail (the same five the BVH route misorients), and **15
    /// are leaves with no child at all**. A BVH hierarchy states those 15 through its `End
    /// Site`, so a skin is not strictly more than a hierarchy in every respect -- it is more
    /// about the frame and less about a leaf's tail, which is why the exporter states the
    /// length rather than relying on the shape of the skeleton.
    #[test]
    fn what_a_node_hierarchy_alone_states_about_a_tail_and_what_it_does_not() {
        /// The bones with children whose tail is not one of them, and the length the
        /// projection onto the bone's own axis gives instead of the true one, in metres.
        const DERIVED: [(&str, f32, f32); 5] = [
            ("head", 0.1983, 0.1128),
            ("clavicle_l", 0.17531, 0.20079),
            ("clavicle_r", 0.17531, 0.20079),
            ("hand_l", 0.08016, 0.11000),
            ("hand_r", 0.08016, 0.11000),
        ];

        let rig = Rig::canonical();
        let bytes = clip_glb(&rig, &frames(&rig, 2), "t").unwrap();
        let strip = |doc: &mut Value, which: &dyn Fn(&str) -> bool| {
            for n in doc["nodes"].as_array_mut().unwrap() {
                if which(n["name"].as_str().unwrap_or("")) {
                    n.as_object_mut().unwrap().remove("extras");
                }
            }
        };

        // Stripped from every bone: the leaves have no tail in the file at all, and are
        // refused rather than imported as points.
        let bare = edited(&bytes, |d| strip(d, &|_| true));
        let leaves: Vec<&str> = rig
            .joints
            .iter()
            .filter(|j| j.children.is_empty())
            .map(|j| j.name.as_str())
            .collect();
        assert_eq!(leaves.len(), 15);
        match skin_armature(&rig, &bare, &SkinOptions::default()) {
            Err(GltfError::NoLength(n, named)) => {
                assert_eq!(n, leaves.len(), "{named}");
                for l in &leaves {
                    assert!(named.contains(l), "{l} is missing from {named}");
                }
            }
            other => panic!("expected a refusal naming the 15 leaves, got {other:?}"),
        }

        // Or, if the caller asks for it, a stand-in: the bone the leaf continues, and a count
        // saying how many lengths are stand-ins. Measured against the Canonical Rig's own leaf
        // lengths, the worst of the 15 is pinned below -- which is why this is opt-in and
        // reported rather than the default.
        let assume = SkinOptions {
            leaf_length: LeafLength::FromParent(1.0),
            ..SkinOptions::default()
        };
        let im = skin_armature(&rig, &bare, &assume).expect("a readable skin");
        assert_eq!(im.stated_lengths, 0);
        assert_eq!(im.assumed_lengths, leaves.len());
        assert_eq!(im.derived_lengths, im.armature.bones.len() - leaves.len());
        let worst = im
            .armature
            .bones
            .iter()
            .filter(|b| leaves.contains(&b.name.as_str()))
            .map(|b| {
                (
                    b.length / rig.joints[rig.idx(&b.name)].length,
                    b.name.clone(),
                )
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("the leaves are there");
        assert!(
            (worst.0 - 4.6612).abs() < 0.01,
            "the worst stand-in is pinned at 4.6612x, on `eye_r`; got {}x on {}",
            worst.0,
            worst.1
        );

        // Stripped from the five whose tail is not a child's head: the frame still comes back
        // exactly, so what is left is a scalar along a known axis rather than the BVH route's
        // misorientation -- but it is wrong, and by how much is the measurement above.
        let five = edited(&bytes, |d| {
            strip(d, &|n| DERIVED.iter().any(|(name, _, _)| *name == n))
        });
        let im = skin_armature(&rig, &five, &SkinOptions::default()).expect("a readable skin");
        assert_eq!(im.stated_lengths, rig.len() - DERIVED.len());
        assert_eq!(im.derived_lengths, 1 + DERIVED.len());
        let rest = fk(&rig, &mocap_rig::rest_pose(&rig));
        for b in &im.armature.bones {
            let Some(c) = rig.index(&b.name) else {
                continue;
            };
            assert!(
                b.rest_rotation.angle_to(rest.rotations[c]) < 2e-3,
                "{}",
                b.name
            );
            match DERIVED.iter().find(|(n, _, _)| *n == b.name) {
                Some((_, true_length, derived)) => {
                    assert!(
                        (rig.joints[c].length - true_length).abs() < 1e-4,
                        "{}: the pinned true length is stale: {}",
                        b.name,
                        rig.joints[c].length
                    );
                    assert!(
                        (b.length - derived).abs() < 1e-4,
                        "{}: derived {} rather than the pinned {derived}",
                        b.name,
                        b.length
                    );
                }
                None => assert!((b.length - rig.joints[c].length).abs() < 1e-5, "{}", b.name),
            }
        }
    }

    /// A skin this crate did not write: four hand-written nodes, a centimetre model under a
    /// scaled container node, one joint given as a `matrix` rather than TRS, Mixamo spellings,
    /// a bone whose roll is not the minimal-twist one, and no `inverseBindMatrices` at all
    /// (glTF makes them optional). Every number here was worked out by hand, which is what
    /// makes it a check on the reader rather than on the exporter.
    #[test]
    fn a_hand_written_skin_reads_without_this_crates_exporter() {
        // 90 degrees about -Z: the bone axis (+Y) points along +X, and the roll is whatever
        // this rotation says it is -- a minimal-twist frame would have no roll to state.
        let q = Quat::from_axis_angle([0.0, 0.0, 1.0], -std::f32::consts::FRAC_PI_2);
        let doc = json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 3] }],
            "nodes": [
                // A container at centimetre scale, which is not a joint.
                { "name": "armature", "scale": [0.01, 0.01, 0.01], "children": [1] },
                { "name": "mixamorig:LeftArm", "translation": [0.0, 100.0, 0.0],
                  "rotation": q.0, "children": [2] },
                // The same thing as a matrix: no rotation of its own, 30 units along the
                // parent's bone axis.
                { "name": "mixamorig:LeftForeArm",
                  "matrix": [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                             0.0, 30.0, 0.0, 1.0],
                  "extras": { BONE_LENGTH: 20.0 } },
                { "name": "body", "mesh": 0, "skin": 0 },
            ],
            "skins": [{ "joints": [1, 2] }],
        });
        let rig = Rig::canonical();
        let im = skin_armature(&rig, &glb(&doc, &[]), &SkinOptions::default()).expect("readable");
        assert_eq!(im.bind_deviation, None, "the skin declares none");
        assert_eq!((im.stated_lengths, im.derived_lengths), (1, 1));
        let a = &im.armature;
        assert_eq!(a.bones.len(), 2);
        let (arm, fore) = (&a.bones[0], &a.bones[1]);
        assert_eq!(arm.name, "mixamorig:LeftArm");
        assert_eq!(fore.parent, Some(0));
        // The container's scale is honoured: 100 cm up, then 30 cm along the parent's axis.
        assert!(
            distance(arm.rest_head, [0.0, 1.0, 0.0]) < 1e-6,
            "{:?}",
            arm.rest_head
        );
        assert!(
            distance(fore.rest_head, [0.3, 1.0, 0.0]) < 1e-6,
            "{:?}",
            fore.rest_head
        );
        // The frame is the file's, roll and all, and both bones point along +X.
        assert!(arm.rest_rotation.angle_to(q) < 1e-6);
        assert!(distance(arm.rest_rotation.rotate([0.0, 1.0, 0.0]), [1.0, 0.0, 0.0]) < 1e-6);
        assert!(fore.rest_rotation.angle_to(q) < 1e-6);
        // The upper arm's length is derived from the forearm's head; the forearm's is stated,
        // in the node's own units, so the container's scale applies to it too.
        assert!((arm.length - 0.3).abs() < 1e-6, "{}", arm.length);
        assert!((fore.length - 0.2).abs() < 1e-6, "{}", fore.length);
        // Mixamo spellings land on the canonical bones they are aliases of, through the same
        // table the BVH route uses.
        assert_eq!(arm.like.as_deref(), Some("upper_arm_l"));
        assert_eq!(fore.like.as_deref(), Some("forearm_l"));
        // And it is an armature `mocap-rig` accepts.
        let imported = mocap_rig::Rig::from_armature(a).expect("a valid armature");
        assert_eq!(imported.len(), 2);
    }

    /// The inverse bind matrices are the cross-check and not the source: when they disagree
    /// with the node hierarchy the rest pose is still the nodes', and the disagreement is
    /// reported. A mesh may legitimately have been bound in a pose that is not the rest pose,
    /// so refusing the file would refuse a valid one.
    #[test]
    fn a_bind_matrix_that_disagrees_with_the_nodes_is_reported_not_obeyed() {
        let rig = Rig::canonical();
        let bytes = clip_glb(&rig, &frames(&rig, 2), "t").unwrap();
        // Turn one bone node, which the inverse bind matrices know nothing about.
        let turn = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.5);
        let edit = edited(&bytes, |d| {
            let i = node_index(d, "upper_arm_l");
            let was: Vec<f32> = serde_json::from_value(d["nodes"][i]["rotation"].clone()).unwrap();
            let q = turn * Quat([was[0], was[1], was[2], was[3]]);
            d["nodes"][i]["rotation"] = json!(q.0);
        });
        let im = skin_armature(&rig, &edit, &SkinOptions::default()).expect("still readable");
        let dev = im.bind_deviation.expect("declared");
        assert!(
            (dev.rotation - 0.5).abs() < 1e-3,
            "the disagreement is the turn: {dev:?}"
        );
        let rest = fk(&rig, &mocap_rig::rest_pose(&rig));
        let c = rig.idx("upper_arm_l");
        let b = &im.armature.bones[c + 1];
        assert_eq!(b.name, "upper_arm_l");
        // The bone arrives turned -- the node hierarchy's frame, not the one its inverse bind
        // matrix still describes.
        assert!(
            (b.rest_rotation.angle_to(rest.rotations[c]) - 0.5).abs() < 1e-3,
            "the node's frame wins: {} rad from the rest frame",
            b.rest_rotation.angle_to(rest.rotations[c])
        );
    }

    /// Malformed and unsupported documents, case by case: nothing panics and nothing is
    /// guessed at.
    #[test]
    fn malformed_and_unsupported_skins_are_refused_case_by_case() {
        let rig = Rig::canonical();
        let o = SkinOptions::default();
        let read = |bytes: &[u8]| skin_armature(&rig, bytes, &o);
        assert!(matches!(read(b"not a glb at all"), Err(GltfError::NotGlb)));
        assert!(matches!(read(&[]), Err(GltfError::NotGlb)));

        let bytes = clip_glb(&rig, &frames(&rig, 2), "t").unwrap();
        // Every truncation: an error, never a panic and never a half-read skeleton.
        for n in 0..bytes.len() {
            assert!(read(&bytes[..n]).is_err(), "truncated to {n} bytes");
        }
        assert!(read(&bytes).is_ok(), "the whole file still reads");

        /// One thing wrong with the document, and what to call it in a failure.
        type Case = (&'static str, Box<dyn Fn(&mut Value)>);
        let cases: Vec<Case> = vec![
            (
                "no nodes",
                Box::new(|d: &mut Value| {
                    d.as_object_mut().unwrap().remove("nodes");
                }),
            ),
            (
                "no skins",
                Box::new(|d: &mut Value| {
                    d.as_object_mut().unwrap().remove("skins");
                }),
            ),
            (
                "two skins, none reachable",
                Box::new(|d: &mut Value| {
                    let s = d["skins"][0].clone();
                    d["skins"] = json!([s.clone(), s]);
                    let last = d["nodes"].as_array().unwrap().len() - 1;
                    d["nodes"][last].as_object_mut().unwrap().remove("skin");
                }),
            ),
            (
                "a joint node that does not exist",
                Box::new(|d: &mut Value| {
                    d["skins"][0]["joints"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(9999));
                }),
            ),
            (
                "the same node twice",
                Box::new(|d: &mut Value| {
                    d["skins"][0]["joints"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(0));
                }),
            ),
            (
                "two root bones",
                Box::new(|d: &mut Value| {
                    let last = d["nodes"].as_array().unwrap().len() - 1;
                    d["skins"][0]["joints"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(last));
                }),
            ),
            (
                "a node with two parents",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "head");
                    d["nodes"][i]["children"] = json!([node_index(d, "pelvis")]);
                }),
            ),
            (
                "a node that is its own child",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "jaw");
                    d["nodes"][i]["children"] = json!([i]);
                }),
            ),
            (
                "a non-uniform node scale",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "spine");
                    d["nodes"][i]["scale"] = json!([1.0, 2.0, 1.0]);
                }),
            ),
            (
                "a zero node scale",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "spine");
                    d["nodes"][i]["scale"] = json!([0.0, 0.0, 0.0]);
                }),
            ),
            (
                "a rotation that is not a quaternion",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "spine");
                    d["nodes"][i]["rotation"] = json!([0.0, 0.0, 0.0, 0.0]);
                }),
            ),
            (
                "a translation that is not three numbers",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "spine");
                    d["nodes"][i]["translation"] = json!([0.0, 1.0]);
                }),
            ),
            (
                "a matrix that is not sixteen numbers",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "spine");
                    d["nodes"][i]["matrix"] = json!([1.0, 0.0]);
                }),
            ),
            (
                "bind matrices that are not MAT4",
                Box::new(|d: &mut Value| {
                    let input = d["animations"][0]["samplers"][0]["input"].clone();
                    d["skins"][0]["inverseBindMatrices"] = input;
                }),
            ),
            (
                "one bind matrix per joint and one joint fewer",
                Box::new(|d: &mut Value| {
                    let i = node_index(d, "toe_r");
                    let joints = d["skins"][0]["joints"].as_array_mut().unwrap();
                    joints.retain(|j| j.as_u64().unwrap() as usize != i);
                }),
            ),
            (
                "a bind matrix accessor that does not exist",
                Box::new(|d: &mut Value| {
                    d["skins"][0]["inverseBindMatrices"] = json!(9999);
                }),
            ),
        ];
        for (what, edit) in cases {
            let broken = edited(&bytes, edit);
            let got = read(&broken);
            assert!(got.is_err(), "{what} must be refused, got {got:?}");
        }

        // A parent cycle: no node is reachable from a root, so no joint has a rest transform.
        let cycle = json!({
            "asset": { "version": "2.0" },
            "nodes": [
                { "name": "a", "children": [1] },
                { "name": "b", "children": [0] },
            ],
            "skins": [{ "joints": [0, 1] }],
        });
        let got = read(&glb(&cycle, &[]));
        assert!(
            matches!(&got, Err(GltfError::Malformed(m)) if m.contains("cycle")),
            "{got:?}"
        );
        // A skin named by the caller that is not there.
        let named = SkinOptions {
            skin: Some(7),
            ..SkinOptions::default()
        };
        assert!(skin_armature(&rig, &bytes, &named).is_err());
    }
}
