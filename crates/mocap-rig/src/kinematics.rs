//! Forward kinematics, local/world conversion, mirroring and system-bone placement.
//!
//! A [`Pose`] holds local rotations relative to the rest pose; for joint `i` with parent `p`:
//! `W_i = W_p * rest_local_i * q_i` and `head_i = head_p + W_p * rest_offset_i`. The root's head
//! is `pose.root_position`. Pure functions; the `_into` variants do not allocate.

use crate::rig::{Placement, Rig};
use mocap_core::math::{Quat, Rigid, Vec3, add, cross, dot, length, normalize, scale, sub};
use mocap_core::pose::Pose;

/// World-space result of FK.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldPose {
    pub rotations: Vec<Quat>,
    pub heads: Vec<Vec3>,
}

impl WorldPose {
    pub fn new(joints: usize) -> WorldPose {
        WorldPose {
            rotations: vec![Quat::IDENTITY; joints],
            heads: vec![[0.0; 3]; joints],
        }
    }

    pub fn tail(&self, rig: &Rig, i: usize) -> Vec3 {
        add(
            self.heads[i],
            self.rotations[i].rotate([0.0, rig.joints[i].length, 0.0]),
        )
    }

    pub fn frame(&self, i: usize) -> Rigid {
        Rigid::new(self.rotations[i], self.heads[i])
    }

    /// World rotation of joint `i` relative to its rest frame (`W_i * R_i^-1`).
    pub fn delta(&self, rig: &Rig, i: usize) -> Quat {
        self.rotations[i] * rig.joints[i].rest_rotation.inverse()
    }

    /// Where the rest-pose direction `d` of joint `i` points now.
    pub fn rest_direction(&self, rig: &Rig, i: usize, d: Vec3) -> Vec3 {
        self.delta(rig, i).rotate(d)
    }

    /// A point given in joint `i`'s bone frame (relative to its head) in world space.
    pub fn point(&self, i: usize, local: Vec3) -> Vec3 {
        add(self.heads[i], self.rotations[i].rotate(local))
    }
}

/// The rest pose with the root at its rest position.
pub fn rest_pose(rig: &Rig) -> Pose {
    Pose::rest(rig.len(), rig.joints[0].rest_head)
}

pub fn fk_into(rig: &Rig, pose: &Pose, out: &mut WorldPose) {
    for (i, j) in rig.joints.iter().enumerate() {
        let q = pose.rotations.get(i).copied().unwrap_or(Quat::IDENTITY);
        match j.parent {
            Some(p) => {
                let wp = out.rotations[p];
                out.rotations[i] = (wp * j.rest_local * q).normalized();
                out.heads[i] = add(out.heads[p], wp.rotate(j.rest_offset));
            }
            None => {
                out.rotations[i] = (j.rest_local * q).normalized();
                out.heads[i] = pose.root_position;
            }
        }
    }
}

pub fn fk(rig: &Rig, pose: &Pose) -> WorldPose {
    let mut w = WorldPose::new(rig.len());
    fk_into(rig, pose, &mut w);
    w
}

/// Local rotation of joint `i` that produces world rotation `world` given the parent's world rotation.
pub fn local_rotation(rig: &Rig, i: usize, parent_world: Quat, world: Quat) -> Quat {
    ((parent_world * rig.joints[i].rest_local).inverse() * world)
        .normalized()
        .canonical()
}

/// Inverse of FK for rotations: local rotations from world rotations (heads are implied).
pub fn local_from_world_into(rig: &Rig, world: &[Quat], root_position: Vec3, out: &mut Pose) {
    out.root_position = root_position;
    out.rotations.resize(rig.len(), Quat::IDENTITY);
    for (i, j) in rig.joints.iter().enumerate() {
        let parent_world = j.parent.map_or(Quat::IDENTITY, |p| world[p]);
        out.rotations[i] = local_rotation(rig, i, parent_world, world[i]);
    }
}

pub fn local_from_world(rig: &Rig, world: &[Quat], root_position: Vec3) -> Pose {
    let mut p = rest_pose(rig);
    local_from_world_into(rig, world, root_position, &mut p);
    p
}

/// Reflect a world-space rotation across the YZ plane (left/right swap).
fn mirror_rotation(q: Quat) -> Quat {
    Quat([q.0[0], -q.0[1], -q.0[2], q.0[3]])
}

/// Left/right mirrored pose (reflection across the YZ plane). Relies on a symmetric rest pose.
pub fn mirror(rig: &Rig, pose: &Pose) -> Pose {
    let w = fk(rig, pose);
    let mut world = vec![Quat::IDENTITY; rig.len()];
    for (i, j) in rig.joints.iter().enumerate() {
        let d = mirror_rotation(w.delta(rig, i));
        world[j.mirror] = d * rig.joints[j.mirror].rest_rotation;
    }
    let r = pose.root_position;
    let mut out = local_from_world(rig, &world, [-r[0], r[1], r[2]]);
    out.face = mirror_face(&rig.face_set, &pose.face);
    out.channels = pose
        .channels
        .iter()
        .map(|(k, v)| {
            let swapped = if let Some(b) = k.strip_suffix("_l") {
                format!("{b}_r")
            } else if let Some(b) = k.strip_suffix("_r") {
                format!("{b}_l")
            } else {
                k.clone()
            };
            let v = if k == "spine_bend_lateral" || k == "smear_x" {
                -v
            } else {
                *v
            };
            (swapped, v)
        })
        .collect();
    out
}

/// Swap Left/Right-named face weights (ARKit naming).
fn mirror_face(set: &str, face: &[f32]) -> Vec<f32> {
    let Some(t) = mocap_core::topology::topology(set) else {
        return face.to_vec();
    };
    if face.len() != t.len() {
        return face.to_vec();
    }
    let mut out = face.to_vec();
    for (i, n) in t.names.iter().enumerate() {
        let partner = if let Some(b) = n.strip_suffix("Left") {
            format!("{b}Right")
        } else if let Some(b) = n.strip_suffix("Right") {
            format!("{b}Left")
        } else if n == "jawLeft" {
            "jawRight".into()
        } else if n == "jawRight" {
            "jawLeft".into()
        } else if n == "mouthLeft" {
            "mouthRight".into()
        } else if n == "mouthRight" {
            "mouthLeft".into()
        } else {
            continue;
        };
        if let Some(j) = t.index_of(&partner) {
            out[j] = face[i];
        }
    }
    out
}

/// Approximate segment mass fractions (de Leva 1996, adult average) used for the `com` marker.
/// Mass properties proper belong to the Physical Body (mocap-physics); this is only a marker.
fn mass_fraction(name: &str) -> f32 {
    match name {
        "pelvis" => 0.142,
        "spine" => 0.10,
        "chest" => 0.12,
        "upper_chest" => 0.135,
        "neck" => 0.012,
        "head" => 0.069,
        _ if name.starts_with("upper_arm_") => 0.0271,
        _ if name.starts_with("forearm_") => 0.0162,
        _ if name.starts_with("hand_") => 0.0061,
        _ if name.starts_with("thigh_") => 0.1416,
        _ if name.starts_with("shin_") => 0.0433,
        _ if name.starts_with("foot_") => 0.0137,
        _ => 0.0,
    }
}

pub fn centre_of_mass(rig: &Rig, w: &WorldPose) -> Vec3 {
    let mut sum = [0.0; 3];
    let mut total = 0.0;
    for (i, j) in rig.joints.iter().enumerate() {
        let m = mass_fraction(&j.name);
        if m > 0.0 {
            let mid = scale(add(w.heads[i], w.tail(rig, i)), 0.5);
            sum = add(sum, scale(mid, m));
            total += m;
        }
    }
    scale(sum, 1.0 / total)
}

pub fn marker_position(rig: &Rig, w: &WorldPose, marker: usize) -> Vec3 {
    let m = &rig.markers[marker];
    w.point(m.joint, m.local)
}

/// Facing direction of the pelvis projected on the ground (unit, Y = 0).
pub fn heading(rig: &Rig, w: &WorldPose) -> Vec3 {
    let f = w.rest_direction(rig, 0, [0.0, 0.0, 1.0]);
    let f = [f[0], 0.0, f[2]];
    if length(f) < 1e-6 {
        [0.0, 0.0, 1.0]
    } else {
        normalize(f)
    }
}

/// Distance of pole targets from their joint.
pub const POLE_DISTANCE: f32 = 0.5;
/// Distance of the gaze target in front of the eyes when no gaze is measured.
pub const GAZE_DISTANCE: f32 = 1.0;

/// Bend direction of a two-bone chain at its middle joint `mid` (unit, perpendicular to the
/// root-to-end line). Falls back to the bone's hinge (+X flexion) plane when straight.
pub fn bend_direction(rig: &Rig, w: &WorldPose, mid: usize) -> Vec3 {
    let upper = rig.joints[mid].parent.expect("two-bone chain has a parent");
    let a = w.heads[upper];
    let b = w.heads[mid];
    let c = w.tail(rig, mid);
    let line = normalize(sub(c, a));
    let off = sub(b, a);
    let perp = sub(off, scale(line, dot(off, line)));
    if length(perp) > 1e-3 {
        return normalize(perp);
    }
    // Straight: flexion about the middle bone's local X moves its tail along local +Z... so
    // the middle joint itself moves opposite, along -Z of the upper bone frame.
    let hinge = w.rotations[mid].rotate([1.0, 0.0, 0.0]);
    normalize(cross(line, hinge))
}

/// World transforms of all system bones, in `rig.system` order.
pub fn system_transforms_into(rig: &Rig, w: &WorldPose, gaze: Option<Vec3>, out: &mut Vec<Rigid>) {
    out.clear();
    for s in &rig.system {
        let t = match &s.placement {
            Placement::GroundUnderPelvis => {
                let p = w.heads[0];
                let h = heading(rig, w);
                let yaw = h[0].atan2(h[2]);
                Rigid::new(
                    Quat::from_axis_angle([0.0, 1.0, 0.0], yaw),
                    [p[0], 0.0, p[2]],
                )
            }
            Placement::CentreOfMass => Rigid::new(Quat::IDENTITY, centre_of_mass(rig, w)),
            Placement::GazeTarget => {
                let head = rig.idx("head");
                let eyes = scale(
                    add(w.heads[rig.idx("eye_l")], w.heads[rig.idx("eye_r")]),
                    0.5,
                );
                let target = gaze.unwrap_or_else(|| {
                    add(
                        eyes,
                        scale(w.rest_direction(rig, head, [0.0, 0.0, 1.0]), GAZE_DISTANCE),
                    )
                });
                Rigid::new(Quat::IDENTITY, target)
            }
            Placement::Head(i) => w.frame(*i),
            Placement::Tail(i) => Rigid::new(w.rotations[*i], w.tail(rig, *i)),
            Placement::Marker(m) => {
                let joint = rig.markers[*m].joint;
                Rigid::new(w.rotations[joint], marker_position(rig, w, *m))
            }
            Placement::Pole(mid) => {
                let d = bend_direction(rig, w, *mid);
                Rigid::new(Quat::IDENTITY, add(w.heads[*mid], scale(d, POLE_DISTANCE)))
            }
        };
        out.push(t);
    }
}

pub fn system_transforms(rig: &Rig, w: &WorldPose, gaze: Option<Vec3>) -> Vec<Rigid> {
    let mut v = Vec::with_capacity(rig.system.len());
    system_transforms_into(rig, w, gaze, &mut v);
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{Lcg, random_pose};
    use mocap_core::math::distance;

    #[test]
    fn rest_pose_reproduces_rest_transforms() {
        let rig = Rig::canonical();
        let w = fk(&rig, &rest_pose(&rig));
        for (i, j) in rig.joints.iter().enumerate() {
            assert!(distance(w.heads[i], j.rest_head) < 1e-5, "{}", j.name);
            assert!(
                w.rotations[i].angle_to(j.rest_rotation) < 1e-4,
                "{}",
                j.name
            );
        }
    }

    #[test]
    fn world_local_round_trip_on_random_poses() {
        let rig = Rig::canonical();
        let mut rng = Lcg(7);
        for _ in 0..20 {
            let p = random_pose(&rig, &mut rng, 0.8);
            let w = fk(&rig, &p);
            let back = local_from_world(&rig, &w.rotations, p.root_position);
            for (a, b) in p.rotations.iter().zip(&back.rotations) {
                assert!(a.angle_to(*b) < 1e-3);
            }
        }
    }

    #[test]
    fn fk_preserves_bone_lengths_and_offsets() {
        let rig = Rig::canonical();
        let mut rng = Lcg(3);
        let p = random_pose(&rig, &mut rng, 1.0);
        let w = fk(&rig, &p);
        for (i, j) in rig.joints.iter().enumerate() {
            if let Some(par) = j.parent {
                let d = distance(w.heads[i], w.heads[par]);
                assert!((d - length(j.rest_offset)).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn mirror_is_an_involution_and_reflects_positions() {
        let rig = Rig::canonical();
        let mut rng = Lcg(11);
        let p = random_pose(&rig, &mut rng, 0.6);
        let m = mirror(&rig, &p);
        let mm = mirror(&rig, &m);
        for (a, b) in p.rotations.iter().zip(&mm.rotations) {
            assert!(a.angle_to(*b) < 2e-3);
        }
        let w = fk(&rig, &p);
        let wm = fk(&rig, &m);
        for (i, j) in rig.joints.iter().enumerate() {
            let h = w.heads[i];
            assert!(
                distance(wm.heads[j.mirror], [-h[0], h[1], h[2]]) < 2e-3,
                "{}",
                j.name
            );
        }
    }

    #[test]
    fn system_bones_sit_where_specified() {
        let rig = Rig::canonical();
        let w = fk(&rig, &rest_pose(&rig));
        let s = system_transforms(&rig, &w, None);
        let get = |n: &str| s[rig.system.iter().position(|b| b.name == n).unwrap()].translation;
        assert_eq!(get("root")[1], 0.0);
        assert!(distance(get("ik_foot_l"), w.heads[rig.idx("foot_l")]) < 1e-6);
        assert!(distance(get("ik_tip_index_r"), w.tail(&rig, rig.idx("index_3_r"))) < 1e-6);
        // The heel is behind and below the ankle; the elbow pole is behind the elbow.
        let heel = get("ik_heel_l");
        let ankle = w.heads[rig.idx("foot_l")];
        assert!(heel[2] < ankle[2] && heel[1] < ankle[1]);
        let pole = get("ik_pole_elbow_l");
        assert!(pole[2] < w.heads[rig.idx("forearm_l")][2]);
        let knee = get("ik_pole_knee_l");
        assert!(knee[2] > w.heads[rig.idx("shin_l")][2]);
        // Centre of mass is around the pelvis, the gaze is in front of the head.
        let com = get("com");
        assert!((com[1] - w.heads[0][1]).abs() < 0.3);
        assert!(get("gaze")[2] > w.heads[rig.idx("head")][2] + 0.5);
    }

    #[test]
    fn mirrors_face_weights() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.face = vec![0.0; 52];
        p.face[0] = 1.0; // eyeBlinkLeft
        let m = mirror(&rig, &p);
        assert_eq!(m.face[7], 1.0); // eyeBlinkRight
        assert_eq!(m.face[0], 0.0);
    }
}
