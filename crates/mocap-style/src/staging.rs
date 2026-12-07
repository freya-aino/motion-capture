//! Camera-referenced staging: measure how clearly a pose reads from a given camera, and swing a
//! few joint groups until it reads better (SPEC.md, "Camera-referenced staging").
//!
//! Two halves. [`silhouette`] is the measurement: it projects the rig's segments into the
//! camera's image plane and sums three penalties — limb segments lying over the torso's
//! projected region, limb segments lying over each other, and key features leaving the frame.
//! Lower is clearer. [`Stage`] is the operator: a bounded coordinate descent over four shoulder
//! and hip offsets about the camera's view axis, which is the axis that moves a limb *across* the
//! image rather than along the view ray.
//!
//! The search runs at full strength and what goes into the pose is the chosen offset times `s`,
//! so the offset is bitwise zero at `s = 0` and the write is skipped. There is no `s == 0`
//! bypass here either (see [`crate::params`]).
//!
//! The metric is deliberately a *silhouette* measure and nothing more: what it is blind to is
//! written down in SPEC.md beside it and pinned by a test.

use mocap_core::math::{Quat, Vec3, length, scale, sub};
use mocap_core::pose::Pose;
use mocap_rig::kinematics::fk_into;
use mocap_rig::{Group, Rig, WorldPose};

use crate::params::{Camera, Operator, OperatorContext, Window, offset_rotation};

/// Points nearer than this along the view axis are treated as behind the camera: they have no
/// projection, so their segment leaves the overlap terms and their feature counts as out of frame.
const NEAR: f32 = 1.0e-3;

/// Torso radius floor, as a fraction of the projected trunk length. Half the projected shoulder
/// width is the natural radius, but it collapses to nothing when the subject is exactly edge-on
/// to the camera; the floor keeps the torso a region rather than a line.
const TORSO_FLOOR: f32 = 0.12;

/// How far apart two limb segments have to be, in torso radii, to count as reading separately.
const SEPARATION: f32 = 0.5;

/// Weights of the three penalties in [`Silhouette::cost`]. Limb-on-limb is worth half a
/// limb-on-torso overlap: two arms crossing still reads, an arm lost in the chest does not.
const TORSO_WEIGHT: f32 = 1.0;
const LIMB_WEIGHT: f32 = 0.5;
const FRAME_WEIGHT: f32 = 1.0;

/// Joints the operator is allowed to move, and the only ones: the four limb roots. Moving them
/// swings a whole limb, which is what changes a silhouette; moving anything further down the
/// chain rearranges a limb without separating it from the torso.
pub const STAGING_JOINTS: [&str; 4] = ["upper_arm_l", "upper_arm_r", "thigh_l", "thigh_r"];

/// Coordinate-descent passes, and the first pass's step in radians. Each pass halves the step,
/// so the search is a fixed `1 + PASSES * STAGING_JOINTS * 2` = 17 cost evaluations per frame.
///
/// Two passes rather than three: a third pass, at 0.0875 rad, changed nothing on the
/// hidden-limb test case (same cost to seven digits), so it is not spent.
pub const PASSES: usize = 2;
pub const STEP: f32 = 0.35;

/// A camera's image plane: an orthonormal view basis plus the lens' scale factor.
///
/// Projection is a pinhole: a world point `p` becomes `(x/z, y/z) / tan(fov_h / 2)` in the
/// camera's basis, so the frame is the square `[-1, 1]^2`. The frame is taken as square because
/// [`Camera`] reports a sensor width and no aspect ratio; a wider render only ever has *more*
/// room sideways than the metric assumes.
#[derive(Clone, Copy, Debug)]
pub struct View {
    origin: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    /// `1 / tan(fov_h / 2)`: dividing by the lens is what makes the metric lens-independent.
    scale: f32,
}

impl View {
    pub fn new(camera: &Camera) -> View {
        let forward = camera.forward();
        // World up, projected out of the view direction. A camera looking straight down has no
        // preferred roll, so any perpendicular will do.
        let mut right = mocap_core::math::cross([0.0, 1.0, 0.0], forward);
        if length(right) < 1.0e-6 {
            right = mocap_core::math::any_perpendicular(forward);
        }
        let right = mocap_core::math::normalize(right);
        let up = mocap_core::math::normalize(mocap_core::math::cross(forward, right));
        View {
            origin: camera.position,
            right,
            up,
            forward,
            scale: 1.0 / (camera.lens.horizontal_fov() * 0.5).tan().max(1.0e-6),
        }
    }

    /// The view axis, the axis the operator rotates about.
    pub fn axis(&self) -> Vec3 {
        self.forward
    }

    /// Normalised image coordinates of `p`, or `None` when it is behind the near plane.
    pub fn project(&self, p: Vec3) -> Option<[f32; 2]> {
        let v = sub(p, self.origin);
        let z = mocap_core::math::dot(v, self.forward);
        if z < NEAR {
            return None;
        }
        let k = self.scale / z;
        Some([
            mocap_core::math::dot(v, self.right) * k,
            mocap_core::math::dot(v, self.up) * k,
        ])
    }
}

/// The three penalties, each a mean over its own items and each item in `[0, 1]`.
///
/// Kept apart rather than summed on the spot so a test can say *which* penalty moved.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Silhouette {
    /// Mean depth, in torso radii, that limb segments lie inside the torso's projected region.
    pub torso_overlap: f32,
    /// Mean closeness of non-adjacent limb segment pairs, 1 when they cross.
    pub limb_overlap: f32,
    /// Mean of how far the key features (head, hands, feet) are outside the frame.
    pub out_of_frame: f32,
}

impl Silhouette {
    /// The scalar the operator minimises. Lower is clearer; zero means no limb overlaps the
    /// torso or another limb and every key feature is in frame.
    pub fn cost(&self) -> f32 {
        TORSO_WEIGHT * self.torso_overlap
            + LIMB_WEIGHT * self.limb_overlap
            + FRAME_WEIGHT * self.out_of_frame
    }
}

/// One projected bone segment, with the joint it came from so adjacency can be excluded.
#[derive(Clone, Copy, Debug)]
struct Projected {
    joint: usize,
    parent: Option<usize>,
    a: [f32; 2],
    b: [f32; 2],
    /// Axis-aligned bounds of `a`..`b`, for the separation prefilter below.
    lo: [f32; 2],
    hi: [f32; 2],
}

impl Projected {
    fn new(joint: usize, parent: Option<usize>, a: [f32; 2], b: [f32; 2]) -> Projected {
        Projected {
            joint,
            parent,
            a,
            b,
            lo: [a[0].min(b[0]), a[1].min(b[1])],
            hi: [a[0].max(b[0]), a[1].max(b[1])],
        }
    }
}

/// Whether two axis-aligned boxes are more than `gap` apart. Exact prefilter: separated boxes
/// mean a segment distance above `gap`, which the penalties clamp to zero anyway.
fn boxes_apart(lo_a: [f32; 2], hi_a: [f32; 2], lo_b: [f32; 2], hi_b: [f32; 2], gap: f32) -> bool {
    lo_a[0] - hi_b[0] > gap
        || lo_b[0] - hi_a[0] > gap
        || lo_a[1] - hi_b[1] > gap
        || lo_b[1] - hi_a[1] > gap
}

/// Reusable scratch for the metric: the FK result and the projected limb segments.
///
/// [`silhouette`] is the allocating convenience; the operator holds a workspace so that a search
/// of a few dozen evaluations per frame allocates nothing.
#[derive(Clone, Debug)]
pub struct Workspace {
    world: WorldPose,
    limbs: Vec<Projected>,
}

impl Workspace {
    pub fn new(rig: &Rig) -> Workspace {
        Workspace {
            world: WorldPose::new(rig.len()),
            limbs: Vec::with_capacity(rig.len()),
        }
    }

    /// Measure `pose` from `camera`, reusing the buffers.
    pub fn measure(&mut self, rig: &Rig, pose: &Pose, camera: &Camera) -> Silhouette {
        fk_into(rig, pose, &mut self.world);
        self.measure_world(rig, camera)
    }

    /// Measure the FK result already in the workspace.
    fn measure_world(&mut self, rig: &Rig, camera: &Camera) -> Silhouette {
        let view = View::new(camera);
        // Disjoint borrows: the FK result is read while the segment buffer is refilled.
        let (world, limbs) = (&self.world, &mut self.limbs);

        // The trunk: pelvis head to the top of the head, as a 2D capsule. Taking the head in
        // means an arm across the face is penalised like an arm across the chest.
        let (Some(pelvis), Some(head)) = (rig.index("pelvis"), rig.index("head")) else {
            return Silhouette::default();
        };
        let (Some(axis_a), Some(axis_b)) = (
            view.project(world.heads[pelvis]),
            view.project(world.tail(rig, head)),
        ) else {
            return Silhouette::default();
        };
        let trunk = distance(axis_a, axis_b);
        let shoulders = match (rig.index("upper_arm_l"), rig.index("upper_arm_r")) {
            (Some(l), Some(r)) => {
                match (view.project(world.heads[l]), view.project(world.heads[r])) {
                    (Some(a), Some(b)) => distance(a, b) * 0.5,
                    _ => 0.0,
                }
            }
            _ => 0.0,
        };
        let radius = shoulders.max(TORSO_FLOOR * trunk);
        if radius < 1.0e-9 {
            // A subject projected to a point has no silhouette to read.
            return Silhouette::default();
        }

        // Limb segments: the arms and legs, by group. The face carries no bone rotations and the
        // fingers are below the resolution of a silhouette, so neither is measured.
        limbs.clear();
        for (i, j) in rig.joints.iter().enumerate() {
            if !matches!(j.group, Group::Arm | Group::Hand | Group::Leg | Group::Foot) {
                continue;
            }
            if j.length <= 0.0 {
                continue;
            }
            if let (Some(a), Some(b)) = (
                view.project(world.heads[i]),
                view.project(world.tail(rig, i)),
            ) {
                limbs.push(Projected::new(i, j.parent, a, b));
            }
        }

        // Limb over torso: how deep into the torso region the segment's samples sit, in radii.
        let trunk_lo = [axis_a[0].min(axis_b[0]), axis_a[1].min(axis_b[1])];
        let trunk_hi = [axis_a[0].max(axis_b[0]), axis_a[1].max(axis_b[1])];
        let mut torso_overlap = 0.0;
        for seg in limbs.iter() {
            if boxes_apart(seg.lo, seg.hi, trunk_lo, trunk_hi, radius) {
                continue;
            }
            let mut depth = 0.0;
            for k in 0..=2 {
                let t = k as f32 * 0.5;
                let p = [
                    seg.a[0] + (seg.b[0] - seg.a[0]) * t,
                    seg.a[1] + (seg.b[1] - seg.a[1]) * t,
                ];
                let clearance = point_segment_distance(p, axis_a, axis_b) - radius;
                depth += (-clearance / radius).clamp(0.0, 1.0);
            }
            torso_overlap += depth / 3.0;
        }
        if !limbs.is_empty() {
            torso_overlap /= limbs.len() as f32;
        }

        // Limb over limb, over the pairs that are not parent and child: adjacent segments share
        // an endpoint, so their distance is always zero and says nothing about clarity.
        let mut limb_overlap = 0.0;
        let mut pairs = 0usize;
        for (n, x) in limbs.iter().enumerate() {
            for y in &limbs[n + 1..] {
                if x.parent == Some(y.joint) || y.parent == Some(x.joint) {
                    continue;
                }
                pairs += 1;
                if boxes_apart(x.lo, x.hi, y.lo, y.hi, SEPARATION * radius) {
                    continue;
                }
                let d = segment_distance(x.a, x.b, y.a, y.b);
                limb_overlap += (1.0 - d / (SEPARATION * radius)).clamp(0.0, 1.0);
            }
        }
        if pairs > 0 {
            limb_overlap /= pairs as f32;
        }

        // Key features in frame: the top of the head, the hands, the toes.
        let mut out_of_frame = 0.0;
        let mut features = 0usize;
        let mut feature = |p: Option<Vec3>| {
            let Some(p) = p else { return };
            features += 1;
            match view.project(p) {
                // Behind the camera is as far out of frame as it gets.
                None => out_of_frame += 1.0,
                Some([u, v]) => {
                    let excess = (u.abs() - 1.0).max(0.0) + (v.abs() - 1.0).max(0.0);
                    out_of_frame += excess.min(1.0);
                }
            }
        };
        feature(Some(world.tail(rig, head)));
        for name in ["hand_l", "hand_r"] {
            feature(rig.index(name).map(|i| world.heads[i]));
        }
        for name in ["toe_l", "toe_r"] {
            feature(rig.index(name).map(|i| world.tail(rig, i)));
        }
        if features > 0 {
            out_of_frame /= features as f32;
        }

        Silhouette {
            torso_overlap,
            limb_overlap,
            out_of_frame,
        }
    }
}

/// Silhouette clarity of `pose` seen from `camera`. A pure function of the two; it allocates its
/// own [`Workspace`], so a hot path should hold one and call [`Workspace::measure`].
pub fn silhouette(rig: &Rig, pose: &Pose, camera: &Camera) -> Silhouette {
    Workspace::new(rig).measure(rig, pose, camera)
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

fn point_segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let len2 = d[0] * d[0] + d[1] * d[1];
    if len2 < 1.0e-12 {
        return distance(p, a);
    }
    let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / len2).clamp(0.0, 1.0);
    distance(p, [a[0] + d[0] * t, a[1] + d[1] * t])
}

fn cross2(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// Distance between two 2D segments. Zero when they cross: the minimum of the four
/// point-to-segment distances is the answer only for segments that do not, and crossing limbs
/// are exactly the case the metric is for.
fn segment_distance(a0: [f32; 2], a1: [f32; 2], b0: [f32; 2], b1: [f32; 2]) -> f32 {
    let d1 = cross2(a0, a1, b0);
    let d2 = cross2(a0, a1, b1);
    let d3 = cross2(b0, b1, a0);
    let d4 = cross2(b0, b1, a1);
    if d1 * d2 < 0.0 && d3 * d4 < 0.0 {
        return 0.0;
    }
    point_segment_distance(b0, a0, a1)
        .min(point_segment_distance(b1, a0, a1))
        .min(point_segment_distance(a0, b0, b1))
        .min(point_segment_distance(a1, b0, b1))
}

/// The axis-angle offset, in joint `i`'s own rotation frame, that turns it by `angle` about the
/// world axis `axis`.
///
/// [`offset_rotation`] pre-multiplies the local rotation, so the offset acts in the frame
/// `W_parent * rest_local`; mapping the view axis through that frame's inverse is what makes the
/// swing happen in the image plane rather than in some arbitrary bone frame.
fn offset_about(rig: &Rig, world: &WorldPose, i: usize, axis: Vec3, angle: f32) -> Vec3 {
    let parent = rig.joints[i]
        .parent
        .map_or(Quat::IDENTITY, |p| world.rotations[p]);
    let frame = (parent * rig.joints[i].rest_local).normalized();
    scale(frame.inverse().rotate(axis), angle)
}

/// Camera-referenced staging as a stack operator.
///
/// Per frame, and per frame only: it reads the current frame's pose and the pass's camera, with
/// no lookahead and no state carried between frames, so it is causal and may run in Live. The
/// per-frame jitter that independence can introduce is what the `arcs` operator after it takes
/// back out.
#[derive(Clone, Debug, Default)]
pub struct Stage {
    workspace: Option<Workspace>,
}

impl Operator for Stage {
    fn name(&self) -> &str {
        "stage"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        // No camera means nothing to stage for: the pass was not given a view.
        let Some(camera) = ctx.camera else {
            return;
        };
        let rig = ctx.rig;
        let joints: [Option<usize>; STAGING_JOINTS.len()] = STAGING_JOINTS.map(|n| rig.index(n));
        if joints.iter().all(Option::is_none) {
            return;
        }
        let ws = self.workspace.get_or_insert_with(|| Workspace::new(rig));
        let axis = View::new(camera).axis();

        for f in &mut w.frames {
            let offsets = search(rig, ws, &f.pose, camera, &joints, axis);
            for (slot, j) in joints.iter().enumerate() {
                let Some(i) = *j else { continue };
                if i >= f.pose.rotations.len() {
                    continue;
                }
                let offset = scale(offsets[slot], s);
                // A zero offset is left alone: writing nothing is what keeps `s = 0` bitwise
                // identity, and an untouched joint is not re-clamped either.
                if offset == [0.0; 3] {
                    continue;
                }
                f.pose.rotations[i] = rig.joints[i]
                    .hard
                    .clamp(offset_rotation(f.pose.rotations[i], offset));
            }
        }
    }
}

/// Coordinate descent over the staging joints' offsets, at full strength.
///
/// Fixed cost: [`PASSES`] passes, each halving the step, each trying both signs on each joint and
/// keeping a candidate only if it lowers [`Silhouette::cost`]. Returns the accumulated
/// full-strength offset per joint, which the caller scales by `s`.
fn search(
    rig: &Rig,
    ws: &mut Workspace,
    pose: &Pose,
    camera: &Camera,
    joints: &[Option<usize>; STAGING_JOINTS.len()],
    axis: Vec3,
) -> [Vec3; STAGING_JOINTS.len()] {
    let mut offsets = [[0.0f32; 3]; STAGING_JOINTS.len()];
    let mut trial = pose.clone();
    let mut best = ws.measure(rig, pose, camera).cost();
    // The offset frames are taken from the input pose's FK, which `measure` has just filled.
    // They are not refreshed as the search moves the limbs: a shoulder offset does not move its
    // own parent, so the frame it acts in is unchanged by the search.
    let axes: [Vec3; STAGING_JOINTS.len()] = std::array::from_fn(|k| match joints[k] {
        Some(i) if i < pose.rotations.len() => offset_about(rig, &ws.world, i, axis, 1.0),
        _ => [0.0; 3],
    });

    for pass in 0..PASSES {
        let step = STEP / (1 << pass) as f32;
        for (slot, j) in joints.iter().enumerate() {
            let Some(i) = *j else { continue };
            if i >= pose.rotations.len() {
                continue;
            }
            for sign in [1.0f32, -1.0] {
                let candidate =
                    mocap_core::math::add(offsets[slot], scale(axes[slot], sign * step));
                if candidate == [0.0; 3] {
                    continue;
                }
                trial.rotations[i] = rig.joints[i]
                    .hard
                    .clamp(offset_rotation(pose.rotations[i], candidate));
                let cost = ws.measure(rig, &trial, camera).cost();
                if cost < best - 1.0e-6 {
                    best = cost;
                    offsets[slot] = candidate;
                }
            }
            // Leave the accepted offset in the trial pose, so the next joint is searched against
            // what this one decided; that is what makes it coordinate descent rather than four
            // independent searches.
            if offsets[slot] != [0.0; 3] {
                trial.rotations[i] = rig.joints[i]
                    .hard
                    .clamp(offset_rotation(pose.rotations[i], offsets[slot]));
            } else {
                trial.rotations[i] = pose.rotations[i];
            }
        }
    }
    offsets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Lens;
    use crate::testwin::random_window;
    use mocap_core::pose::PoseFrame;
    use mocap_rig::kinematics::{fk, rest_pose};
    use mocap_rig::testutil::Lcg;

    /// A camera in front of the subject, at chest height, Blender's default lens.
    fn front_camera() -> Camera {
        Camera::new([0.0, 1.3, 4.0], [0.0, 1.1, 0.0], Lens::default())
    }

    fn frame(rig: &Rig, pose: Pose, i: u64) -> PoseFrame {
        PoseFrame {
            track_id: 1,
            frame_index: i,
            timestamp: i as f64 / 60.0,
            skeleton_id: rig.name.clone(),
            face_set: Some(rig.face_set.clone()),
            pose,
            confidence: vec![],
            contacts: vec![],
        }
    }

    /// Turn joint `name` by `angle` about the world axis, the way the operator does.
    fn turn(rig: &Rig, pose: &mut Pose, name: &str, axis: Vec3, angle: f32) {
        let world = fk(rig, pose);
        let i = rig.idx(name);
        let offset = offset_about(rig, &world, i, axis, angle);
        pose.rotations[i] = rig.joints[i]
            .hard
            .clamp(offset_rotation(pose.rotations[i], offset));
    }

    /// A pose whose left arm is adducted until it hangs over the trunk, so from the front camera
    /// the arm is lost in the torso's silhouette.
    fn arm_behind_torso(rig: &Rig) -> Pose {
        let mut pose = rest_pose(rig);
        // The camera looks down -Z, so turning about -Z swings the left arm down and inward.
        turn(rig, &mut pose, "upper_arm_l", [0.0, 0.0, -1.0], 1.2);
        pose
    }

    #[test]
    fn a_limb_hidden_in_the_torso_costs_more_than_one_clear_of_it() {
        let rig = Rig::canonical();
        let camera = front_camera();
        let rest = silhouette(&rig, &rest_pose(&rig), &camera);
        let hidden = silhouette(&rig, &arm_behind_torso(&rig), &camera);
        assert!(
            hidden.torso_overlap > rest.torso_overlap,
            "hidden {hidden:?} vs rest {rest:?}"
        );
        assert!(
            hidden.cost() > rest.cost(),
            "{} vs {}",
            hidden.cost(),
            rest.cost()
        );
    }

    /// The point of the operator: it lowers the metric on a pose with a limb hidden behind the
    /// torso. The numbers are printed so the improvement is a measurement, not an assertion.
    #[test]
    fn staging_improves_the_metric_on_a_hidden_limb() {
        let rig = Rig::canonical();
        let camera = front_camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&camera));
        let pose = arm_behind_torso(&rig);
        let before = silhouette(&rig, &pose, &camera);

        let mut w = Window::new(vec![frame(&rig, pose.clone(), 0)]);
        Stage::default().apply(&ctx, &mut w, 1.0);
        let after = silhouette(&rig, &w.frames[0].pose, &camera);

        println!("before {before:?} cost {}", before.cost());
        println!("after  {after:?} cost {}", after.cost());
        assert!(
            after.cost() < before.cost() - 0.01,
            "staging must improve the metric: {} -> {}",
            before.cost(),
            after.cost()
        );
        assert!(
            after.torso_overlap < before.torso_overlap,
            "the hidden limb must come out of the torso: {} -> {}",
            before.torso_overlap,
            after.torso_overlap
        );
        // And it moved the limb, not the window's shape.
        assert_eq!(w.len(), 1);
    }

    #[test]
    fn the_operator_is_bitwise_identity_at_zero_temperature() {
        let rig = Rig::canonical();
        let camera = front_camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&camera));
        for seed in 0..10u64 {
            let input = random_window(&rig, &mut Lcg(seed * 13 + 5), 5);
            let mut w = input.clone();
            Stage::default().apply(&ctx, &mut w, 0.0);
            assert_eq!(w, input, "seed {seed}");
        }
        // And the hand-built hidden-limb pose, where the search does find an offset.
        let input = Window::new(vec![frame(&rig, arm_behind_torso(&rig), 0)]);
        let mut w = input.clone();
        Stage::default().apply(&ctx, &mut w, 0.0);
        assert_eq!(w, input);
    }

    #[test]
    fn a_pass_without_a_camera_is_the_identity_at_any_temperature() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = Window::new(vec![frame(&rig, arm_behind_torso(&rig), 0)]);
        let mut w = input.clone();
        Stage::default().apply(&ctx, &mut w, 1.0);
        assert_eq!(w, input);
    }

    #[test]
    fn every_staged_rotation_stays_inside_its_hard_limits() {
        let rig = Rig::canonical();
        let camera = front_camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&camera));
        for s in [0.25f32, 0.5, 1.0] {
            let mut w = random_window(&rig, &mut Lcg(91), 5);
            Stage::default().apply(&ctx, &mut w, s);
            for f in &w.frames {
                for name in STAGING_JOINTS {
                    let i = rig.idx(name);
                    assert!(
                        rig.joints[i].hard.contains(f.pose.rotations[i]),
                        "{name} at s = {s}"
                    );
                }
            }
        }
    }

    /// Monotone in intent: the applied rotation is `s` times one chosen offset, so the staged
    /// pose never swings back as `s` rises.
    #[test]
    fn the_staged_offset_never_shrinks_as_the_temperature_rises() {
        let rig = Rig::canonical();
        let camera = front_camera();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0).with_camera(Some(&camera));
        let pose = arm_behind_torso(&rig);
        let i = rig.idx("upper_arm_l");
        let mut previous = 0.0f32;
        for k in 0..=10 {
            let s = k as f32 / 10.0;
            let mut w = Window::new(vec![frame(&rig, pose.clone(), 0)]);
            Stage::default().apply(&ctx, &mut w, s);
            let turned = w.frames[0].pose.rotations[i].angle_to(pose.rotations[i]);
            assert!(turned >= previous - 1e-4, "s = {s}: {turned} < {previous}");
            previous = turned;
        }
        assert!(previous > 0.0, "the search must have found something to do");
    }

    /// What the metric is blind to, pinned so nobody reads it as a general quality measure.
    ///
    /// Both blindnesses are the price of the normalisation: every distance is measured in
    /// projected-torso radii, which is what makes the metric comparable across subject scale and
    /// lens, and is exactly why it cannot see how much of the frame the subject fills.
    #[test]
    fn the_metric_is_blind_to_subject_size_and_to_depth_order() {
        let rig = Rig::canonical();
        let pose = arm_behind_torso(&rig);

        // Blind to framing and size: the same pose seen from ten times as far away, a speck in
        // the frame, scores the same to three decimals.
        let near = silhouette(&rig, &pose, &front_camera());
        let far = silhouette(
            &rig,
            &pose,
            &Camera::new([0.0, 1.3, 40.0], [0.0, 1.1, 0.0], Lens::default()),
        );
        println!("near cost {} far cost {}", near.cost(), far.cost());
        assert!(
            (near.cost() - far.cost()).abs() < 2e-3,
            "near {} far {}",
            near.cost(),
            far.cost()
        );

        // Blind to depth order: swapping the camera for one behind the subject, which sees the
        // same limb on the same side of the same trunk but in front of it rather than behind,
        // reads as the same silhouette, to within the perspective difference.
        let behind = silhouette(
            &rig,
            &pose,
            &Camera::new([0.0, 1.3, -4.0], [0.0, 1.1, 0.0], Lens::default()),
        );
        println!("front {:?} behind {:?}", near, behind);
        assert!(
            (near.torso_overlap - behind.torso_overlap).abs() < 1e-2,
            "front {} behind {}",
            near.torso_overlap,
            behind.torso_overlap
        );
    }

    #[test]
    fn the_projection_is_lens_independent_in_torso_radii_and_rejects_points_behind_it() {
        let camera = front_camera();
        let view = View::new(&camera);
        // The target projects to the centre of the frame.
        let centre = view.project(camera.target).expect("in front");
        assert!(
            centre[0].abs() < 1e-5 && centre[1].abs() < 1e-5,
            "{centre:?}"
        );
        // A point behind the camera has no projection.
        assert_eq!(view.project([0.0, 1.3, 5.0]), None);
        // A wider lens puts the same point nearer the centre.
        let wide = Camera::new(
            camera.position,
            camera.target,
            Lens {
                focal_length_mm: 18.0,
                sensor_width_mm: 36.0,
            },
        );
        let p = [0.5, 1.3, 0.0];
        let a = view.project(p).expect("in front")[0];
        let b = View::new(&wide).project(p).expect("in front")[0];
        assert!(b.abs() < a.abs(), "{b} vs {a}");
    }

    #[test]
    fn a_key_feature_outside_the_frame_is_penalised() {
        let rig = Rig::canonical();
        // A long lens from close up cannot hold the whole figure.
        let tight = Camera::new(
            [0.0, 1.1, 1.2],
            [0.0, 1.1, 0.0],
            Lens {
                focal_length_mm: 135.0,
                sensor_width_mm: 36.0,
            },
        );
        let pose = rest_pose(&rig);
        let framed = silhouette(&rig, &pose, &front_camera());
        let cropped = silhouette(&rig, &pose, &tight);
        assert_eq!(framed.out_of_frame, 0.0, "{framed:?}");
        assert!(cropped.out_of_frame > 0.0, "{cropped:?}");
    }

    #[test]
    fn segment_distance_is_zero_for_crossing_segments() {
        assert_eq!(
            segment_distance([-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]),
            0.0
        );
        let d = segment_distance([-1.0, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, 1.0]);
        assert!((d - 0.5).abs() < 1e-6, "{d}");
    }
}
