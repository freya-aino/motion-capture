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

/// Height above the ground at or below which a foot that is *not* in contact enters it, in
/// metres.
///
/// The lower edge of the one contact hysteresis band (see [`contact_state_for`]). It is not a
/// threshold on its own: entering is low, releasing is high, and the two together are the
/// policy. Both operating modes — Transfer's contact planning and the Live detector — MUST read
/// this and [`CONTACT_RELEASE_HEIGHT`] rather than carry their own numbers, which is what made
/// the same clip planted for different intervals in the two modes (docs/open-questions.md, D5).
pub const CONTACT_ENTER_HEIGHT: f32 = 0.03;

/// Height above the ground a foot already in contact must exceed to release it, in metres.
///
/// The upper edge of the band whose lower edge is [`CONTACT_ENTER_HEIGHT`]. A foot resting
/// between the two edges — 4 cm, say — stays in whatever state it was already in; nothing in
/// the band changes state. Both modes MUST read this pair rather than their own.
pub const CONTACT_RELEASE_HEIGHT: f32 = 0.06;

/// The contact hysteresis band applied to one height, in metres above the ground.
///
/// `was_in_contact` is the previous frame's state for the same effector; the return is this
/// frame's. Out of contact, a foot enters at or below [`CONTACT_ENTER_HEIGHT`]; in contact, it
/// releases only strictly above [`CONTACT_RELEASE_HEIGHT`]. Inside the band the previous state
/// is returned unchanged, from either direction.
///
/// This is the height term only. A caller that also gates on speed (the canonical solve does)
/// applies that term itself; the band is the part both modes have to share.
pub fn contact_state_for(height: f32, was_in_contact: bool) -> bool {
    if was_in_contact {
        height <= CONTACT_RELEASE_HEIGHT
    } else {
        height <= CONTACT_ENTER_HEIGHT
    }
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

    #[test]
    fn contact_band_is_not_inverted() {
        // In a const block, so an inverted band fails to compile rather than to run.
        const { assert!(CONTACT_ENTER_HEIGHT < CONTACT_RELEASE_HEIGHT) };
    }

    #[test]
    fn contact_enters_at_the_lower_edge_and_not_above_it() {
        assert!(contact_state_for(CONTACT_ENTER_HEIGHT, false));
        assert!(contact_state_for(0.0, false));
        // The next representable f32 above 3 cm is already out: entering is `<=`, not `<`
        // plus slack.
        assert!(!contact_state_for(0.0300001, false));
        assert!(!contact_state_for(CONTACT_RELEASE_HEIGHT, false));
    }

    #[test]
    fn contact_releases_only_above_the_upper_edge() {
        assert!(contact_state_for(CONTACT_RELEASE_HEIGHT, true));
        assert!(!contact_state_for(0.0600001, true));
    }

    #[test]
    fn the_band_holds_state_from_both_directions() {
        // 4 cm is inside the band, so it decides nothing on its own: a foot that was planted
        // stays planted and one that was lifted stays lifted.
        assert!(contact_state_for(0.04, true));
        assert!(!contact_state_for(0.04, false));
        // And at both edges, where the two branches disagree.
        assert!(contact_state_for(CONTACT_ENTER_HEIGHT, true));
        assert!(contact_state_for(0.0300001, true));
        assert!(!contact_state_for(0.0600001, false));
    }
}
