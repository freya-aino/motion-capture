//! Pose types shared by the rig, the mapper, the daemon and its clients.
//!
//! A [`Pose`] is `root translation + local rotations + face weights` on a named skeleton
//! (normally the Canonical Rig, `canonical55`). Rotations are local and relative to the rest
//! pose, so the identity pose is the rest pose.

use crate::math::{Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pose {
    /// World position of the skeleton's root joint (the pelvis for the Canonical Rig).
    pub root_position: Vec3,
    /// One local rotation per joint of the skeleton, in topology order.
    pub rotations: Vec<Quat>,
    /// Face weights in `[0, 1]` in the order of the face set (e.g. `arkit52`); may be empty.
    #[serde(default)]
    pub face: Vec<f32>,
    /// Deformation-layer channels by name (mocap-rig); absent means zero / rest.
    #[serde(default)]
    pub channels: BTreeMap<String, f32>,
}

impl Pose {
    /// Rest pose with the root joint at `root_position`.
    pub fn rest(joints: usize, root_position: Vec3) -> Pose {
        Pose {
            root_position,
            rotations: vec![Quat::IDENTITY; joints],
            face: vec![],
            channels: BTreeMap::new(),
        }
    }

    /// Interpolate: lerp for the root and weights, slerp for rotations. Shapes must match.
    pub fn interpolate(&self, other: &Pose, t: f32) -> Pose {
        let rotations = self
            .rotations
            .iter()
            .zip(&other.rotations)
            .map(|(a, b)| a.slerp(*b, t))
            .collect();
        let face = self
            .face
            .iter()
            .zip(&other.face)
            .map(|(a, b)| a + (b - a) * t)
            .collect();
        // Over the union of both key sets, treating an absent channel as 0 (its rest value) on
        // either side. Taking only `other`'s keys would carry a channel present on the left but
        // dropped on the right through at full value, so `a.interpolate(&b, 1.0)` would not be
        // `b` and a channel the upstream stage stops writing would never fade back to rest.
        let mut channels = BTreeMap::new();
        for k in self.channels.keys().chain(other.channels.keys()) {
            if channels.contains_key(k) {
                continue;
            }
            let a = self.channels.get(k).copied().unwrap_or(0.0);
            let b = other.channels.get(k).copied().unwrap_or(0.0);
            channels.insert(k.clone(), a + (b - a) * t);
        }
        Pose {
            root_position: crate::math::lerp(self.root_position, other.root_position, t),
            rotations,
            face,
            channels,
        }
    }
}

/// Foot or hand contact with the world.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Contact {
    /// Effector (system bone) name, e.g. `ik_foot_l`.
    pub effector: String,
    /// World point the effector is locked to.
    pub position: Vec3,
    pub confidence: f32,
}

/// A timestamped pose on the output side (Canonical Motion, Body State, Character pose).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoseFrame {
    pub track_id: u64,
    pub frame_index: u64,
    /// Seconds, session clock.
    pub timestamp: f64,
    pub skeleton_id: String,
    #[serde(default)]
    pub face_set: Option<String>,
    pub pose: Pose,
    /// Per-joint confidence in `[0, 1]`, same order as `pose.rotations`; empty means all 1.
    #[serde(default)]
    pub confidence: Vec<f32>,
    #[serde(default)]
    pub contacts: Vec<Contact>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_endpoints() {
        let a = Pose::rest(2, [0.0, 1.0, 0.0]);
        let mut b = Pose::rest(2, [2.0, 1.0, 0.0]);
        b.rotations[1] = Quat::from_axis_angle([0.0, 1.0, 0.0], 1.0);
        b.channels.insert("stretch".into(), 1.0);
        let mid = a.interpolate(&b, 0.5);
        assert_eq!(mid.root_position, [1.0, 1.0, 0.0]);
        assert!(mid.rotations[1].angle_to(Quat::from_axis_angle([0.0, 1.0, 0.0], 0.5)) < 1e-4);
        assert_eq!(mid.channels["stretch"], 0.5);
        assert_eq!(a.interpolate(&b, 1.0).root_position, b.root_position);
    }
}
