//! **The** definition of *grounded*, for the whole workspace.
//!
//! A body stands on its collision shapes, not on its skeleton: a bone's head or tail is a
//! point inside the limb, and the lowest one of them is nowhere near the sole. *Grounded*
//! therefore means **sphere-grounded** — the lowest point of the lowest collision shape sits
//! exactly on the ground plane — and that is what [`ground_offset`] returns and [`ground`]
//! applies (DEC-1, `PHY-1` in SPEC.md).
//!
//! No consumer may carry its own definition. `mocap-rl`'s clip generator and `mocap-retarget`'s
//! post-processing both used to ground poses themselves, and the rig-grounded one of the two
//! disagreed with this one by 6.1 cm on the canonical body — the body it described stood that
//! far inside the floor. Both are gone; a consumer that needs a pose on the floor calls
//! [`ground`], and one that needs the number calls [`ground_offset`].
//!
//! [`crate::metrics::penetration_depth`] is this same measure clamped at zero: a pose
//! penetrates the ground by exactly as much as grounding it would have to lift it.

use crate::Body;
use crate::state::BodyState;
use mocap_core::pose::Pose;
use mocap_rig::kinematics::{WorldPose, fk};

/// Lowest point any collision shape of `body` reaches in the posed world `w`, in metres.
///
/// Over the same `Shape::contact_spheres` stand-ins every other measure here uses, so a
/// capsule is sampled at its two end spheres and a box at its eight corners.
pub fn lowest_point(body: &Body, w: &WorldPose) -> f32 {
    let mut lowest = f32::INFINITY;
    for l in &body.links {
        for (c, r) in l.shape.contact_spheres(l.com_local) {
            lowest = lowest.min(w.point(l.joint, c)[1] - r);
        }
    }
    lowest
}

/// Translation along +Y that puts the lowest point of `body`'s lowest collision shape exactly
/// on the plane at `ground_y`, in metres.
///
/// Positive lifts a body that is inside the plane, negative drops one that floats above it.
/// This is the primitive: the pose and state forms below only differ in how they get to a
/// [`WorldPose`].
pub fn ground_offset_world(body: &Body, w: &WorldPose, ground_y: f32) -> f32 {
    let lowest = lowest_point(body, w);
    if lowest.is_finite() {
        ground_y - lowest
    } else {
        0.0
    }
}

/// [`ground_offset_world`] for a pose, which it runs FK on.
pub fn ground_offset(body: &Body, pose: &Pose, ground_y: f32) -> f32 {
    ground_offset_world(body, &fk(&body.rig, pose), ground_y)
}

/// [`ground_offset_world`] for a simulation state.
pub fn ground_offset_state(body: &Body, state: &BodyState, ground_y: f32) -> f32 {
    ground_offset_world(body, &state.world(body), ground_y)
}

/// Grounds `pose`: raises or lowers its root so `body` stands on the plane at `ground_y`.
///
/// Returns the offset applied, so a caller that wants to know how far the pose was out does
/// not have to measure twice.
pub fn ground(body: &Body, pose: &mut Pose, ground_y: f32) -> f32 {
    let offset = ground_offset(body, pose, ground_y);
    pose.root_position[1] += offset;
    offset
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::penetration_depth;
    use mocap_rig::kinematics::rest_pose;

    /// The shipped body's rest pose already stands on the plane: that is what `PHY-1` changed
    /// the foot and toe boxes for, and the figure is the residue of the box corners against
    /// `y = 0` rather than a tolerance anyone chose.
    #[test]
    fn the_canonical_rest_pose_stands_on_the_ground_plane_to_a_fifth_of_a_millimetre() {
        let body = Body::canonical();
        let offset = ground_offset(&body, &rest_pose(&body.rig), 0.0);
        assert!(offset.abs() < 2e-4, "{offset}");
    }

    /// The acceptance criterion of `PHY-1`: a sphere-grounded rest pose does not sink.
    #[test]
    fn a_grounded_rest_pose_reads_no_ground_penetration() {
        let body = Body::canonical();
        let mut pose = rest_pose(&body.rig);
        ground(&body, &mut pose, 0.0);
        let state = BodyState::from_pose(&body, &pose);
        let depth = penetration_depth(&body, &state, 0.0);
        assert!(depth < 1e-3, "{depth}");
        // Grounding is idempotent: a grounded pose is already on the plane.
        let again = ground(&body, &mut pose, 0.0);
        assert!(again.abs() < 1e-6, "{again}");
    }

    /// Grounding is one translation, and it is the one the offset names.
    #[test]
    fn grounding_moves_the_root_by_exactly_the_offset() {
        let body = Body::canonical();
        let mut pose = rest_pose(&body.rig);
        pose.root_position[1] -= 0.37;
        let before = pose.root_position[1];
        let offset = ground_offset(&body, &pose, 0.0);
        assert!((offset - 0.37).abs() < 1e-3, "{offset}");
        let applied = ground(&body, &mut pose, 0.0);
        assert_eq!(applied, offset);
        assert_eq!(pose.root_position[1], before + offset);
    }

    /// The plane is a parameter, not a constant: grounding to `y = h` puts the body `h` higher.
    #[test]
    fn a_higher_plane_grounds_the_body_higher() {
        let body = Body::canonical();
        let mut low = rest_pose(&body.rig);
        let mut high = low.clone();
        ground(&body, &mut low, 0.0);
        ground(&body, &mut high, 0.25);
        assert!((high.root_position[1] - low.root_position[1] - 0.25).abs() < 1e-5);
    }

    /// Penetration is this measure clamped at zero, which is how the two stay one definition.
    #[test]
    fn penetration_is_the_offset_clamped_at_zero() {
        let body = Body::canonical();
        let mut pose = rest_pose(&body.rig);
        for dy in [-0.5f32, -0.02, 0.0, 0.02, 0.5] {
            let mut p = pose.clone();
            p.root_position[1] += dy;
            let state = BodyState::from_pose(&body, &p);
            let offset = ground_offset_state(&body, &state, 0.0);
            assert_eq!(
                penetration_depth(&body, &state, 0.0),
                offset.max(0.0),
                "{dy}"
            );
        }
        // And the state form agrees with the pose form.
        ground(&body, &mut pose, 0.0);
        let state = BodyState::from_pose(&body, &pose);
        assert_eq!(
            ground_offset_state(&body, &state, 0.0),
            ground_offset(&body, &pose, 0.0)
        );
    }

    /// The grounded body stands on its feet. A grounding that put it on a hip or a hand would
    /// satisfy every assertion above and be wrong.
    #[test]
    fn the_lowest_shape_of_a_standing_body_belongs_to_a_foot_or_a_toe() {
        let body = Body::canonical();
        let mut pose = rest_pose(&body.rig);
        ground(&body, &mut pose, 0.0);
        let w = fk(&body.rig, &pose);
        let mut lowest = (f32::INFINITY, "");
        for l in &body.links {
            for (c, r) in l.shape.contact_spheres(l.com_local) {
                let y = w.point(l.joint, c)[1] - r;
                if y < lowest.0 {
                    lowest = (y, &body.rig.joints[l.joint].name);
                }
            }
        }
        assert!(
            lowest.1.starts_with("foot_") || lowest.1.starts_with("toe_"),
            "{lowest:?}"
        );
    }
}
