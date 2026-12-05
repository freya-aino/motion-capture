//! Physical-plausibility measures over a simulated body.
//!
//! These are the numbers the RL reward and the retargeter's quality gate are written in
//! (`mocap-rl`, `mocap-retarget`), so they live here, next to the body they measure, and not
//! in either consumer. All of them are pure functions of a body and one or two states.

use crate::Body;
use crate::state::{BodyState, ContactPoint};
use mocap_core::math::{Quat, Vec3, add, dot, length, scale, sub};

/// When a body counts as having fallen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FallOptions {
    pub ground_y: f32,
    /// Root height below this fraction of its rest height counts as down.
    pub min_root_height: f32,
    /// Tilt of the root away from its rest orientation, in radians, that counts as down.
    pub max_tilt: f32,
}

impl Default for FallOptions {
    fn default() -> FallOptions {
        FallOptions {
            ground_y: 0.0,
            min_root_height: 0.5,
            max_tilt: 1.2,
        }
    }
}

/// Greatest horizontal movement of a contact point between two states, in metres.
///
/// A contact that is planted should not move: this is how much the worst one slid. The point
/// is identified in the bone frame of its link at `current` and followed back to `previous`,
/// so it measures the link's motion under the contact rather than the contact's own drift.
pub fn foot_skate(
    body: &Body,
    previous: &BodyState,
    current: &BodyState,
    contacts: &[ContactPoint],
) -> f32 {
    if contacts.is_empty() {
        return 0.0;
    }
    let before = previous.world(body);
    let after = current.world(body);
    let mut worst = 0.0f32;
    for c in contacts {
        let joint = body.links[c.link].joint;
        let local = after.rotations[joint]
            .inverse()
            .rotate(sub(c.position, after.heads[joint]));
        // Both ends go through the same local-to-world step, so a body that did not move
        // reads exactly zero rather than the round-trip error of one of them.
        let now = after.point(joint, local);
        let was = before.point(joint, local);
        let slide = [now[0] - was[0], 0.0, now[2] - was[2]];
        worst = worst.max(length(slide));
    }
    worst
}

/// Deepest overlap of any link with the ground plane, in metres; zero when nothing touches.
///
/// Uses the same sphere stand-ins as the contact query, so a box's faces are only sampled at
/// its corners.
pub fn penetration_depth(body: &Body, state: &BodyState, ground_y: f32) -> f32 {
    let w = state.world(body);
    let mut worst = 0.0f32;
    for l in &body.links {
        for (c, r) in l.shape.contact_spheres(l.com_local) {
            let p = w.point(l.joint, c);
            worst = worst.max(ground_y + r - p[1]);
        }
    }
    worst
}

/// Signed horizontal distance from `com` to the edge of the polygon its contacts span:
/// positive inside, negative outside, in metres.
///
/// With no contacts nothing supports the body and the margin is [`f32::NEG_INFINITY`]. One or
/// two contacts span no area, so the margin is minus the distance to that point or segment.
pub fn support_polygon_margin(com: Vec3, contacts: &[ContactPoint]) -> f32 {
    let pts: Vec<[f32; 2]> = contacts
        .iter()
        .map(|c| [c.position[0], c.position[2]])
        .collect();
    let p = [com[0], com[2]];
    let hull = convex_hull(&pts);
    match hull.len() {
        0 => f32::NEG_INFINITY,
        1 => -distance2(p, hull[0]),
        2 => -segment_distance(p, hull[0], hull[1]),
        _ => {
            let inside = hull.iter().enumerate().all(|(i, a)| {
                let b = hull[(i + 1) % hull.len()];
                cross2(sub2(b, *a), sub2(p, *a)) >= 0.0
            });
            let edge = hull
                .iter()
                .enumerate()
                .map(|(i, a)| segment_distance(p, *a, hull[(i + 1) % hull.len()]))
                .fold(f32::INFINITY, f32::min);
            if inside { edge } else { -edge }
        }
    }
}

/// Has the body gone down? Either its root sank below `min_root_height` of its rest height, or
/// it tilted further than `max_tilt` from its rest orientation.
pub fn fallen(body: &Body, state: &BodyState, opts: &FallOptions) -> bool {
    let height = state.root.translation[1] - opts.ground_y;
    if height < opts.min_root_height * rest_root_height(body) {
        return true;
    }
    root_tilt(body, state) > opts.max_tilt
}

/// Angle between the root link's bone axis now and at rest, in radians.
pub fn root_tilt(body: &Body, state: &BodyState) -> f32 {
    let up: Vec3 = [0.0, 1.0, 0.0];
    let rest = body.rig.joints[0].rest_rotation.rotate(up);
    let now = state.root.rotation.rotate(up);
    let c = dot(rest, now).clamp(-1.0, 1.0);
    c.acos()
}

/// Height of the root above the ground the rest pose stands on.
pub fn rest_root_height(body: &Body) -> f32 {
    let mut floor = f32::INFINITY;
    for j in &body.rig.joints {
        let tail = add(j.rest_head, j.rest_rotation.rotate([0.0, j.length, 0.0]));
        floor = floor.min(j.rest_head[1]).min(tail[1]);
    }
    body.rig.joints[0].rest_head[1] - floor
}

/// World centre of pressure: the contact positions weighted by their normal force.
pub fn centre_of_pressure(contacts: &[ContactPoint]) -> Option<Vec3> {
    let total: f32 = contacts.iter().map(|c| c.force).sum();
    if contacts.is_empty() || total <= 0.0 {
        return None;
    }
    let mut sum = [0.0f32; 3];
    for c in contacts {
        sum = add(sum, scale(c.position, c.force));
    }
    Some(scale(sum, 1.0 / total))
}

/// Largest angle by which any joint exceeds its hard limit, in radians.
pub fn limit_excess(body: &Body, state: &BodyState) -> f32 {
    body.rig
        .joints
        .iter()
        .enumerate()
        .map(|(i, j)| {
            j.hard
                .excess(state.rotations.get(i).copied().unwrap_or(Quat::IDENTITY))
        })
        .fold(0.0, f32::max)
}

fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn cross2(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[1] - a[1] * b[0]
}

fn distance2(a: [f32; 2], b: [f32; 2]) -> f32 {
    let d = sub2(a, b);
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}

fn segment_distance(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let ab = sub2(b, a);
    let len = ab[0] * ab[0] + ab[1] * ab[1];
    if len < 1e-12 {
        return distance2(p, a);
    }
    let ap = sub2(p, a);
    let t = ((ap[0] * ab[0] + ap[1] * ab[1]) / len).clamp(0.0, 1.0);
    distance2(p, [a[0] + ab[0] * t, a[1] + ab[1] * t])
}

/// Counter-clockwise convex hull by Andrew's monotone chain. Collinear points are dropped, so
/// a degenerate set comes back as one or two points.
fn convex_hull(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut p: Vec<[f32; 2]> = points.to_vec();
    p.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    p.dedup_by(|a, b| distance2(*a, *b) < 1e-6);
    if p.len() < 3 {
        return p;
    }
    let mut hull: Vec<[f32; 2]> = Vec::with_capacity(p.len() + 1);
    for pass in 0..2 {
        let lower = hull.len();
        let it: Box<dyn Iterator<Item = &[f32; 2]>> = if pass == 0 {
            Box::new(p.iter())
        } else {
            Box::new(p.iter().rev())
        };
        for q in it {
            while hull.len() > lower + 1
                && cross2(
                    sub2(hull[hull.len() - 1], hull[hull.len() - 2]),
                    sub2(*q, hull[hull.len() - 2]),
                ) <= 1e-9
            {
                hull.pop();
            }
            hull.push(*q);
        }
        hull.pop();
    }
    if hull.len() < 3 { p } else { hull }
}

/// Ground contacts under every collision sphere of `link`, sharing `force` between them, as
/// the backends would report them. Exposed so a retargeter — which has poses but no simulation
/// — can measure skate and support against contacts synthesised from a pose.
pub fn ground_contacts(
    body: &Body,
    state: &BodyState,
    link: usize,
    force: f32,
) -> Vec<ContactPoint> {
    let w = state.world(body);
    let l = &body.links[link];
    let spheres = l.shape.contact_spheres(l.com_local);
    let share = force / spheres.len().max(1) as f32;
    spheres
        .into_iter()
        .map(|(c, r)| {
            let p = w.point(l.joint, c);
            ContactPoint {
                link,
                position: [p[0], p[1] - r, p[2]],
                normal: [0.0, 1.0, 0.0],
                force: share,
                depth: 0.0,
            }
        })
        .collect()
}

/// Is `n` a unit vector, as every contact normal must be?
pub fn is_unit(n: Vec3) -> bool {
    (length(n) - 1.0).abs() < 1e-3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Subject;
    use mocap_core::math::distance;
    use mocap_rig::kinematics::rest_pose;

    fn standing() -> (Body, BodyState) {
        let body = Body::canonical();
        let s = BodyState::from_pose(&body, &rest_pose(&body.rig));
        (body, s)
    }

    fn foot_contacts(body: &Body, state: &BodyState) -> Vec<ContactPoint> {
        let weight = body.total_mass * 9.81 / 2.0;
        ["foot_l", "foot_r"]
            .iter()
            .flat_map(|n| {
                let joint = body.rig.idx(n);
                let link = body
                    .links
                    .iter()
                    .position(|l| l.joint == joint)
                    .expect("the feet are links");
                ground_contacts(body, state, link, weight)
            })
            .collect()
    }

    #[test]
    fn a_planted_foot_does_not_skate() {
        let (body, state) = standing();
        let c = foot_contacts(&body, &state);
        assert_eq!(foot_skate(&body, &state, &state, &c), 0.0);
        assert_eq!(foot_skate(&body, &state, &state, &[]), 0.0);
    }

    #[test]
    fn a_one_centimetre_slide_is_one_centimetre_of_skate() {
        let (body, state) = standing();
        let mut moved = state.clone();
        moved.root.translation[0] += 0.01;
        let c = foot_contacts(&body, &moved);
        let skate = foot_skate(&body, &state, &moved, &c);
        assert!((skate - 0.01).abs() < 1e-5, "{skate}");
    }

    #[test]
    fn vertical_movement_is_not_skate() {
        let (body, state) = standing();
        let mut moved = state.clone();
        moved.root.translation[1] += 0.05;
        let c = foot_contacts(&body, &moved);
        assert!(foot_skate(&body, &state, &moved, &c) < 1e-5);
    }

    #[test]
    fn a_body_above_the_ground_does_not_penetrate_it() {
        let (body, mut state) = standing();
        state.root.translation[1] += 1.0;
        assert_eq!(penetration_depth(&body, &state, 0.0), 0.0);
    }

    #[test]
    fn sinking_a_body_into_the_ground_shows_up_as_penetration() {
        let (body, mut state) = standing();
        let base = penetration_depth(&body, &state, 0.0);
        state.root.translation[1] -= 0.02;
        let deeper = penetration_depth(&body, &state, 0.0);
        assert!((deeper - base - 0.02).abs() < 1e-5, "{base} -> {deeper}");
    }

    #[test]
    fn a_centre_of_mass_over_the_feet_has_a_positive_margin() {
        let (body, state) = standing();
        let com = body.centre_of_mass(&state.world(&body));
        let c = foot_contacts(&body, &state);
        // Two feet are eight box corners: enough for a polygon with area.
        let m = support_polygon_margin(com, &c);
        assert!(m > 0.0, "{m}");
    }

    #[test]
    fn a_centre_of_mass_outside_the_support_polygon_has_a_negative_margin() {
        let (body, state) = standing();
        let com = body.centre_of_mass(&state.world(&body));
        let c = foot_contacts(&body, &state);
        let out = [com[0] + 1.0, com[1], com[2]];
        let m = support_polygon_margin(out, &c);
        assert!(m < 0.0, "{m}");
        // The margin is a distance: a metre out of a polygon tens of centimetres wide.
        assert!(m > -1.2 && m < -0.5, "{m}");
    }

    #[test]
    fn with_no_contacts_nothing_supports_the_body() {
        assert_eq!(support_polygon_margin([0.0; 3], &[]), f32::NEG_INFINITY);
    }

    #[test]
    fn a_single_contact_supports_only_the_point_under_it() {
        let c = [ContactPoint {
            link: 0,
            position: [1.0, 0.0, 2.0],
            normal: [0.0, 1.0, 0.0],
            force: 1.0,
            depth: 0.0,
        }];
        assert!((support_polygon_margin([1.0, 1.0, 2.0], &c) - 0.0).abs() < 1e-6);
        assert!((support_polygon_margin([1.3, 1.0, 2.0], &c) + 0.3).abs() < 1e-5);
    }

    #[test]
    fn the_rest_pose_has_not_fallen() {
        let (body, state) = standing();
        assert!(!fallen(&body, &state, &FallOptions::default()));
        for h in [1.5f32, 1.9] {
            let b = Body::build(
                &mocap_rig::Rig::canonical(),
                &crate::BodyDesc::canonical(),
                &Subject {
                    height_m: h,
                    ..Subject::default()
                },
            )
            .expect("builds");
            let s = BodyState::from_pose(&b, &rest_pose(&b.rig));
            assert!(!fallen(&b, &s, &FallOptions::default()), "{h}");
        }
    }

    #[test]
    fn a_root_on_the_floor_has_fallen() {
        let (body, mut state) = standing();
        state.root.translation[1] = 0.05;
        assert!(fallen(&body, &state, &FallOptions::default()));
    }

    #[test]
    fn a_body_tipped_past_the_tilt_limit_has_fallen() {
        let (body, mut state) = standing();
        let tipped = Quat::from_axis_angle([1.0, 0.0, 0.0], 1.4) * state.root.rotation;
        state.set_root_world(&body, tipped);
        assert!((root_tilt(&body, &state) - 1.4).abs() < 1e-3);
        assert!(fallen(&body, &state, &FallOptions::default()));
        // The same tilt is fine when the options allow it.
        let lenient = FallOptions {
            max_tilt: 2.0,
            ..FallOptions::default()
        };
        assert!(!fallen(&body, &state, &lenient));
    }

    #[test]
    fn the_centre_of_pressure_sits_between_evenly_loaded_feet() {
        let (body, state) = standing();
        let c = foot_contacts(&body, &state);
        let cop = centre_of_pressure(&c).expect("there are contacts");
        assert!(cop[0].abs() < 1e-3, "{cop:?}");
        assert_eq!(centre_of_pressure(&[]), None);
    }

    #[test]
    fn the_rest_pose_exceeds_no_limit() {
        let (body, state) = standing();
        assert!(limit_excess(&body, &state) < 1e-4);
    }

    #[test]
    fn a_contact_normal_is_a_unit_vector() {
        let (body, state) = standing();
        for c in foot_contacts(&body, &state) {
            assert!(is_unit(c.normal));
        }
        assert!(!is_unit([0.0, 2.0, 0.0]));
    }

    #[test]
    fn the_rest_root_height_is_about_half_the_subject() {
        let body = Body::canonical();
        let h = rest_root_height(&body);
        let subject = Subject::default().height_m;
        assert!(h > 0.4 * subject && h < 0.65 * subject, "{h}");
        let w = body.centre_of_mass(&BodyState::rest(&body).world(&body));
        assert!(distance(w, [0.0; 3]) > 0.0);
    }
}
