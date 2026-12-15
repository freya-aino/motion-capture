//! The built Physical Body: a [`BodyDesc`] resolved against a concrete rig and subject into
//! per-link mass, centre of mass, inertia and collision shape.
//!
//! Inertia tensors are symmetric 3x3 matrices stored as `[ixx, iyy, izz, ixy, ixz, iyz]`,
//! about the owner's centre of mass. Link tensors are in the link's bone frame; the one from
//! [`Body::mass_properties`] is in world axes about the body's centre of mass.

use crate::desc::{ActuatorDesc, BodyDesc, SegmentDesc, ShapeDesc, Subject, is_simulated};
use crate::{Fnv, PhysicsError};
use mocap_core::math::{Quat, Vec3, add, dot, scale, sub};
use mocap_rig::Rig;
use mocap_rig::kinematics::WorldPose;
use mocap_rig::rig::Proportions;

/// One joint the policy drives, with the gains of its rig group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActuatedJoint {
    /// Rig joint index; always the own joint of some [`Link`].
    pub joint: usize,
    /// Proportional gain, N m / rad.
    pub kp: f32,
    /// Derivative gain, N m s / rad.
    pub kd: f32,
    /// Magnitude the actuator's torque is saturated at, N m.
    pub torque_limit: f32,
}

/// Collision shape of a link, in metres, in the link's bone frame (local +Y along the bone,
/// origin at the joint's head).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// Spans the bone: a cylinder from `[0, 0, 0]` to `[0, length, 0]` capped with spheres.
    Capsule { radius: f32, length: f32 },
    /// Half extents along the bone-frame axes, centred on the link's centre of mass.
    Box { half: [f32; 3] },
    /// Centred on the link's centre of mass.
    Sphere { radius: f32 },
}

impl Shape {
    /// Spheres `(centre in the bone frame, radius)` that stand in for the shape in contact
    /// queries. Exact for capsules and spheres; a box is represented by its eight corners,
    /// which touch the ground correctly but round off nothing.
    pub fn contact_spheres(&self, com_local: Vec3) -> Vec<(Vec3, f32)> {
        match *self {
            Shape::Capsule { radius, length } => {
                vec![([0.0; 3], radius), ([0.0, length, 0.0], radius)]
            }
            Shape::Sphere { radius } => vec![(com_local, radius)],
            Shape::Box { half } => {
                let mut v = Vec::with_capacity(8);
                for sx in [-1.0, 1.0f32] {
                    for sy in [-1.0, 1.0f32] {
                        for sz in [-1.0, 1.0f32] {
                            v.push((
                                add(com_local, [sx * half[0], sy * half[1], sz * half[2]]),
                                0.0,
                            ));
                        }
                    }
                }
                v
            }
        }
    }
}

/// One rigid link: a bone (or a welded group of bones) with its physical properties.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    /// Rig joint this link is attached to: the first bone of its segment.
    pub joint: usize,
    pub mass: f32,
    /// Centre of mass in the link's bone frame, relative to the joint's head.
    pub com_local: Vec3,
    /// Inertia about `com_local`, in the bone frame, as `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub inertia: [f32; 6],
    pub shape: Shape,
    /// Contact pads `(centre in the bone frame, radius)`: extra contact spheres beside the shape,
    /// each resting on a rig marker at rest (`PHY-11`). The feet carry a heel; nothing else has any.
    pub pads: Vec<(Vec3, f32)>,
    /// Every rig joint welded into this link, `joint` first. The others have no freedom.
    pub bones: Vec<usize>,
}

impl Link {
    /// Every sphere `(centre in the bone frame, radius)` that stands in for this link in contact
    /// queries: the shape's own (`Shape::contact_spheres`) and then the pads. This is the one
    /// place a link's contact set is assembled, and every measure in the workspace reads it.
    pub fn contact_spheres(&self) -> Vec<(Vec3, f32)> {
        let mut v = self.shape.contact_spheres(self.com_local);
        v.extend(self.pads.iter().copied());
        v
    }
}

/// Mass, centre of mass and inertia of the whole body in a given pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProperties {
    pub mass: f32,
    /// World centre of mass.
    pub com: Vec3,
    /// Inertia about `com`, in world axes, as `[ixx, iyy, izz, ixy, ixz, iyz]`.
    pub inertia: [f32; 6],
}

/// The Physical Body: the rig it simulates plus its links and actuated joints.
#[derive(Clone, Debug)]
pub struct Body {
    /// The rig, already scaled to the subject's height. FK must use *this* rig.
    pub rig: Rig,
    pub links: Vec<Link>,
    pub joints: Vec<ActuatedJoint>,
    pub total_mass: f32,
    /// Hash of the description and subject this body was built from. RL checkpoints record it
    /// so a policy is never replayed on a body it was not trained on.
    pub desc_hash: u64,
}

/// Standing height of a rig: the vertical extent of its rest pose.
pub fn rig_height(rig: &Rig) -> f32 {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..rig.len() {
        let h = rig.joints[i].rest_head;
        let t = add(
            h,
            rig.joints[i]
                .rest_rotation
                .rotate([0.0, rig.joints[i].length, 0.0]),
        );
        lo = lo.min(h[1]).min(t[1]);
        hi = hi.max(h[1]).max(t[1]);
    }
    hi - lo
}

impl Body {
    /// Resolve `desc` against `rig` for `subject`.
    ///
    /// The rig is uniformly rescaled so that its standing height is `subject.height_m`, and
    /// link masses are normalised to `subject.mass_kg` (so a description whose fractions sum
    /// to only roughly 1 still yields the right total). Every simulated, non-optional bone
    /// must be covered by a segment.
    pub fn build(rig: &Rig, desc: &BodyDesc, s: &Subject) -> Result<Body, PhysicsError> {
        if !(s.height_m.is_finite() && s.height_m > 0.0)
            || !(s.mass_kg.is_finite() && s.mass_kg > 0.0)
        {
            return Err(PhysicsError::Invalid {
                what: "subject".into(),
                why: "height_m and mass_kg must be finite and positive".into(),
            });
        }
        let h0 = rig_height(rig);
        if !(h0.is_finite() && h0 > 1e-3) {
            return Err(PhysicsError::Invalid {
                what: "rig".into(),
                why: "rest pose has no vertical extent".into(),
            });
        }
        let rig = rig.with_proportions(&Proportions {
            scale: rig.proportions.scale * (s.height_m / h0),
            groups: rig.proportions.groups.clone(),
        });

        let fraction_total = desc.total_mass_fraction();
        if !(fraction_total.is_finite() && fraction_total > 1e-6) {
            return Err(PhysicsError::Invalid {
                what: "body description".into(),
                why: "mass fractions sum to zero".into(),
            });
        }
        let mass_scale = s.mass_kg / fraction_total;

        let mut covered = vec![false; rig.len()];
        let mut links = Vec::with_capacity(desc.segments.len());
        for (index, seg) in desc.segments.iter().enumerate() {
            let bad = |why: String| PhysicsError::Segment {
                index,
                bones: seg.bones.clone(),
                why,
            };
            let mut bones = Vec::with_capacity(seg.bones.len());
            for b in &seg.bones {
                let i = rig
                    .index(b)
                    .ok_or_else(|| PhysicsError::UnknownBone(b.clone()))?;
                if covered[i] {
                    return Err(PhysicsError::DuplicateBone(b.clone()));
                }
                covered[i] = true;
                bones.push(i);
            }
            let link = link_of(&rig, seg, &bones, mass_scale, s.height_m)
                .map_err(|why| bad(why.into()))?;
            links.push(link);
        }
        for (i, j) in rig.joints.iter().enumerate() {
            if is_simulated(j.group) && !j.optional && !covered[i] {
                return Err(PhysicsError::UncoveredBone(j.name.clone()));
            }
        }

        // One actuator per link, at the link's own joint. The root link is free: the body is
        // not bolted to the world, so its joint carries no PD target.
        let mut joints = Vec::with_capacity(links.len());
        for l in &links {
            let group = rig.joints[l.joint].group;
            if rig.joints[l.joint].parent.is_none() {
                continue;
            }
            let a: &ActuatorDesc = desc
                .actuator(group)
                .ok_or(PhysicsError::MissingActuator(group))?;
            joints.push(ActuatedJoint {
                joint: l.joint,
                kp: a.kp,
                kd: a.kd,
                torque_limit: a.torque_limit,
            });
        }

        let total_mass = links.iter().map(|l| l.mass).sum();
        let mut h = Fnv::new();
        h.bytes(&desc.hash_with(s).to_le_bytes());
        h.str(&rig.name);
        h.f32(rig_height(&rig));
        // The action parameterisation, which no part of the description above can speak for:
        // its version, and the limit boxes it normalises against. Those boxes are the rig's
        // data, and the rig name does not change when they do, so a policy trained against
        // one shoulder range would otherwise load silently against another (`PHY-8`).
        h.bytes(&crate::ACTION_SCHEMA.to_le_bytes());
        for a in &joints {
            let l = &rig.joints[a.joint].hard;
            for r in [l.x, l.z, l.twist] {
                h.f32(r[0]);
                h.f32(r[1]);
            }
        }
        Ok(Body {
            rig,
            links,
            joints,
            total_mass,
            desc_hash: h.finish(),
        })
    }

    /// The canonical body: the Canonical Rig, the shipped description, the reference subject.
    pub fn canonical() -> Body {
        Body::build(
            &Rig::canonical(),
            &BodyDesc::canonical(),
            &Subject::default(),
        )
        .expect("the bundled body description fits the canonical rig")
    }

    /// The link whose own joint is `joint`, if any.
    pub fn link_of_joint(&self, joint: usize) -> Option<&Link> {
        self.links.iter().find(|l| l.joint == joint)
    }

    /// World centre of mass of a posed body.
    pub fn centre_of_mass(&self, w: &WorldPose) -> Vec3 {
        let mut sum = [0.0; 3];
        for l in &self.links {
            sum = add(sum, scale(w.point(l.joint, l.com_local), l.mass));
        }
        scale(sum, 1.0 / self.total_mass)
    }

    /// Mass, centre of mass and world inertia of a posed body.
    pub fn mass_properties(&self, w: &WorldPose) -> MassProperties {
        let com = self.centre_of_mass(w);
        let mut inertia = [0.0f32; 6];
        for l in &self.links {
            let world = rotate_inertia(l.inertia, w.rotations[l.joint]);
            let d = sub(w.point(l.joint, l.com_local), com);
            let shifted = parallel_axis(world, l.mass, d);
            for k in 0..6 {
                inertia[k] += shifted[k];
            }
        }
        MassProperties {
            mass: self.total_mass,
            com,
            inertia,
        }
    }

    /// Spheres `(world centre, radius)` standing in for every link's collision shape.
    pub fn contact_spheres(&self, w: &WorldPose) -> Vec<(usize, Vec3, f32)> {
        let mut v = Vec::new();
        for (i, l) in self.links.iter().enumerate() {
            for (c, r) in l.contact_spheres() {
                v.push((i, w.point(l.joint, c), r));
            }
        }
        v
    }
}

fn link_of(
    rig: &Rig,
    seg: &SegmentDesc,
    bones: &[usize],
    mass_scale: f32,
    height_m: f32,
) -> Result<Link, &'static str> {
    let root = bones[0];
    let total_length: f32 = bones.iter().map(|b| rig.joints[*b].length).sum();
    if !(total_length.is_finite() && total_length > 1e-6) {
        return Err("the bones have no length");
    }
    let mass = seg.mass_fraction * mass_scale;
    let root_frame = rig.rest_world(root).inverse();

    // Each bone contributes its own mass (in proportion to its length), its own centre of
    // mass and its own inertia, all brought into the first bone's frame.
    let mut com = [0.0f32; 3];
    let mut parts = Vec::with_capacity(bones.len());
    for b in bones {
        let j = &rig.joints[*b];
        let m = mass * j.length / total_length;
        let frame = root_frame * rig.rest_world(*b);
        let c = frame.apply([0.0, seg.com_ratio * j.length, 0.0]);
        let diag = std::array::from_fn(|k| m * (seg.gyration[k] * j.length).powi(2));
        parts.push((m, c, rotate_inertia(diag_inertia(diag), frame.rotation)));
        com = add(com, scale(c, m));
    }
    com = scale(com, 1.0 / mass.max(f32::MIN_POSITIVE));

    let mut inertia = [0.0f32; 6];
    for (m, c, i) in parts {
        let shifted = parallel_axis(i, m, sub(c, com));
        for k in 0..6 {
            inertia[k] += shifted[k];
        }
    }

    let shape = match seg.shape {
        ShapeDesc::Capsule { radius_ratio } => Shape::Capsule {
            radius: radius_ratio * rig.joints[root].length,
            length: rig.joints[root].length,
        },
        ShapeDesc::Box { half } => Shape::Box {
            half: half.map(|h| h * height_m),
        },
        ShapeDesc::Sphere { radius } => Shape::Sphere {
            radius: radius * height_m,
        },
    };

    // Pads rest on rig markers. A marker's `local` is in its own bone's frame; it is brought into
    // the link's frame the same way the bones' centres of mass were, and the sphere's centre is
    // then lifted by its radius along world-up (as seen from the link's rest frame) so that its
    // lowest point at rest is the marker exactly. The rig decides where the heel is; this file
    // decides only how thick the pad is.
    let up_local = root_frame.rotation.rotate([0.0, 1.0, 0.0]);
    let mut pads = Vec::with_capacity(seg.pads.len());
    for pad in &seg.pads {
        let m = rig
            .marker(&pad.marker)
            .ok_or("a pad names a marker the rig does not have")?;
        if !bones.contains(&m.joint) {
            return Err("a pad names a marker that is not on one of the segment's bones");
        }
        if !(pad.radius.is_finite() && pad.radius > 0.0) {
            return Err("a pad's radius must be finite and positive");
        }
        let r = pad.radius * height_m;
        let at = (root_frame * rig.rest_world(m.joint)).apply(m.local);
        pads.push((add(at, scale(up_local, r)), r));
    }

    Ok(Link {
        joint: root,
        mass,
        com_local: com,
        inertia,
        pads,
        shape,
        bones: bones.to_vec(),
    })
}

fn diag_inertia(d: [f32; 3]) -> [f32; 6] {
    [d[0], d[1], d[2], 0.0, 0.0, 0.0]
}

/// `[ixx, iyy, izz, ixy, ixz, iyz]` as a full matrix.
pub fn inertia_matrix(i: [f32; 6]) -> [[f32; 3]; 3] {
    [[i[0], i[3], i[4]], [i[3], i[1], i[5]], [i[4], i[5], i[2]]]
}

fn from_matrix(m: [[f32; 3]; 3]) -> [f32; 6] {
    [m[0][0], m[1][1], m[2][2], m[0][1], m[0][2], m[1][2]]
}

/// `R I R^T` for the rotation `q`.
pub fn rotate_inertia(i: [f32; 6], q: Quat) -> [f32; 6] {
    let r = q.to_matrix();
    let a = inertia_matrix(i);
    // ra = R * I
    let ra: [[f32; 3]; 3] =
        std::array::from_fn(|x| std::array::from_fn(|y| (0..3).map(|k| r[x][k] * a[k][y]).sum()));
    // out = ra * R^T
    from_matrix(std::array::from_fn(|x| {
        std::array::from_fn(|y| (0..3).map(|k| ra[x][k] * r[y][k]).sum())
    }))
}

/// Inertia about a point displaced by `d` from the centre of mass: `I + m (|d|^2 E - d d^T)`.
pub fn parallel_axis(i: [f32; 6], m: f32, d: Vec3) -> [f32; 6] {
    let dd = dot(d, d);
    [
        i[0] + m * (dd - d[0] * d[0]),
        i[1] + m * (dd - d[1] * d[1]),
        i[2] + m * (dd - d[2] * d[2]),
        i[3] - m * d[0] * d[1],
        i[4] - m * d[0] * d[2],
        i[5] - m * d[1] * d[2],
    ]
}

/// Eigenvalues of a symmetric inertia tensor, ascending: the principal moments. Cyclic Jacobi
/// rotations; the matrix is 3x3, so a handful of sweeps converge to f32 precision.
pub fn principal_moments(i: [f32; 6]) -> [f32; 3] {
    let mut a = inertia_matrix(i);
    for _ in 0..16 {
        let mut off = 0.0f32;
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            off += a[p][q].abs();
        }
        if off < 1e-12 {
            break;
        }
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-20 {
                continue;
            }
            let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
            let (s, c) = theta.sin_cos();
            // a <- J^T a J with J the rotation in the (p, q) plane.
            let mut b = a;
            for k in 0..3 {
                b[p][k] = c * a[p][k] - s * a[q][k];
                b[q][k] = s * a[p][k] + c * a[q][k];
            }
            let mut d = b;
            for k in 0..3 {
                d[k][p] = c * b[k][p] - s * b[k][q];
                d[k][q] = s * b[k][p] + c * b[k][q];
            }
            a = d;
        }
    }
    let mut m = [a[0][0], a[1][1], a[2][2]];
    m.sort_by(|x, y| x.partial_cmp(y).expect("inertia is finite"));
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::{distance, length};
    use mocap_rig::Group;
    use mocap_rig::kinematics::{centre_of_mass, fk, mirror, rest_pose};
    use mocap_rig::testutil::{Lcg, random_pose};

    #[test]
    fn total_mass_is_the_subject_mass() {
        let s = Subject {
            height_m: 1.8,
            mass_kg: 81.5,
        };
        let b = Body::build(&Rig::canonical(), &BodyDesc::canonical(), &s).expect("builds");
        assert!((b.total_mass - s.mass_kg).abs() < 1e-3, "{}", b.total_mass);
    }

    #[test]
    fn the_rig_is_scaled_to_the_subject_height() {
        for height in [1.5f32, 1.75, 2.0] {
            let s = Subject {
                height_m: height,
                ..Subject::default()
            };
            let b = Body::build(&Rig::canonical(), &BodyDesc::canonical(), &s).expect("builds");
            assert!((rig_height(&b.rig) - height).abs() < 1e-3, "{height}");
        }
    }

    #[test]
    fn every_simulated_joint_has_a_link_and_every_non_root_link_an_actuator() {
        let b = Body::canonical();
        for (i, j) in b.rig.joints.iter().enumerate() {
            if crate::desc::is_simulated(j.group) && !j.optional {
                assert!(b.links.iter().any(|l| l.bones.contains(&i)), "{}", j.name);
            }
        }
        assert_eq!(b.joints.len(), b.links.len() - 1);
        for a in &b.joints {
            assert!(b.rig.joints[a.joint].parent.is_some());
            assert!(a.torque_limit > 0.0);
        }
    }

    #[test]
    fn centre_of_mass_agrees_with_the_rig_marker() {
        let b = Body::canonical();
        let mut rng = Lcg(7);
        for _ in 0..20 {
            let p = random_pose(&b.rig, &mut rng, 0.8);
            let w = fk(&b.rig, &p);
            let mine = b.centre_of_mass(&w);
            let marker = centre_of_mass(&b.rig, &w);
            assert!(distance(mine, marker) < 0.03, "{}", distance(mine, marker));
        }
    }

    #[test]
    fn principal_moments_are_positive_and_obey_the_triangle_inequality() {
        let b = Body::canonical();
        for l in &b.links {
            let name = &b.rig.joints[l.joint].name;
            let m = principal_moments(l.inertia);
            assert!(m[0] > 0.0, "{name}: {m:?}");
            assert!(m[0] + m[1] >= m[2] * (1.0 - 1e-4), "{name}: {m:?}");
        }
    }

    #[test]
    fn whole_body_inertia_is_positive_and_obeys_the_triangle_inequality() {
        let b = Body::canonical();
        let w = fk(&b.rig, &rest_pose(&b.rig));
        let p = b.mass_properties(&w);
        assert!((p.mass - b.total_mass).abs() < 1e-3);
        assert!(distance(p.com, b.centre_of_mass(&w)) < 1e-6);
        let m = principal_moments(p.inertia);
        assert!(m[0] > 0.0, "{m:?}");
        assert!(m[0] + m[1] >= m[2] * (1.0 - 1e-4), "{m:?}");
    }

    #[test]
    fn centre_of_mass_height_scales_with_the_subject_height() {
        let rig = Rig::canonical();
        let desc = BodyDesc::canonical();
        let mut height = Vec::new();
        for h in [1.6f32, 1.9] {
            let s = Subject {
                height_m: h,
                ..Subject::default()
            };
            let b = Body::build(&rig, &desc, &s).expect("builds");
            let w = fk(&b.rig, &rest_pose(&b.rig));
            // Measured from the ground the rest pose stands on, not from the rig origin.
            let floor = w.heads.iter().map(|h| h[1]).fold(f32::INFINITY, f32::min);
            height.push(b.centre_of_mass(&w)[1] - floor);
        }
        let want = 1.9 / 1.6;
        let got = height[1] / height[0];
        assert!((got - want).abs() < 0.02 * want, "{got} vs {want}");
    }

    #[test]
    fn mirroring_a_pose_negates_the_centre_of_mass_x() {
        let b = Body::canonical();
        let mut rng = Lcg(11);
        for _ in 0..20 {
            let p = random_pose(&b.rig, &mut rng, 0.6);
            let a = b.centre_of_mass(&fk(&b.rig, &p));
            let m = b.centre_of_mass(&fk(&b.rig, &mirror(&b.rig, &p)));
            assert!(distance(m, [-a[0], a[1], a[2]]) < 1e-5, "{a:?} vs {m:?}");
        }
    }

    #[test]
    fn rotating_an_inertia_tensor_preserves_its_principal_moments() {
        let i = [0.3f32, 0.1, 0.25, 0.0, 0.0, 0.0];
        let q = Quat::from_axis_angle([1.0, 2.0, -0.5], 0.7);
        let a = principal_moments(i);
        let r = principal_moments(rotate_inertia(i, q));
        for k in 0..3 {
            assert!((a[k] - r[k]).abs() < 1e-5, "{a:?} vs {r:?}");
        }
    }

    #[test]
    fn welding_two_bones_keeps_the_mass_and_shifts_the_centre_of_mass() {
        let rig = Rig::canonical();
        let mut desc = BodyDesc::canonical();
        // Weld the left toe into the left foot: one link instead of two, same total mass.
        let toe = desc
            .segments
            .iter()
            .position(|s| s.bones == ["toe_l"])
            .expect("the shipped table has a left toe");
        let fraction = desc.segments[toe].mass_fraction;
        desc.segments.remove(toe);
        let foot = desc
            .segments
            .iter_mut()
            .find(|s| s.bones == ["foot_l"])
            .expect("the shipped table has a left foot");
        foot.mass_fraction += fraction;
        foot.bones.push("toe_l".into());

        let s = Subject::default();
        let welded = Body::build(&rig, &desc, &s).expect("builds");
        let plain = Body::build(&rig, &BodyDesc::canonical(), &s).expect("builds");
        assert_eq!(welded.links.len(), plain.links.len() - 1);
        assert!((welded.total_mass - plain.total_mass).abs() < 1e-3);
        let w = fk(&welded.rig, &rest_pose(&welded.rig));
        assert!(distance(welded.centre_of_mass(&w), plain.centre_of_mass(&w)) < 1e-3);
        let l = welded
            .links
            .iter()
            .find(|l| welded.rig.joints[l.joint].name == "foot_l")
            .expect("the welded link");
        assert_eq!(l.bones.len(), 2);
        // The toe pulls the link's centre of mass away from the ankle.
        assert!(length(l.com_local) > 0.5 * welded.rig.joints[l.joint].length);
    }

    #[test]
    fn an_uncovered_simulated_bone_is_rejected() {
        let mut desc = BodyDesc::canonical();
        desc.segments.retain(|s| s.bones != ["shin_l"]);
        let err = Body::build(&Rig::canonical(), &desc, &Subject::default())
            .expect_err("shin_l is simulated");
        assert!(matches!(err, PhysicsError::UncoveredBone(b) if b == "shin_l"));
    }

    /// `PHY-11`: a pad is positioned by the rig, so it must name a marker the rig has and one
    /// that rides on the segment's own bones -- a heel pad on the head would be placed in the
    /// head link's frame at a point that follows the foot, which is not a contact shape.
    #[test]
    fn a_pad_on_an_unknown_or_foreign_marker_is_rejected() {
        let rig = Rig::canonical();
        let mut desc = BodyDesc::canonical();
        let foot = desc
            .segments
            .iter_mut()
            .position(|s| s.bones == ["foot_l"])
            .expect("the left foot");
        desc.segments[foot].pads[0].marker = "no_such_marker".into();
        let err = Body::build(&rig, &desc, &Subject::default()).expect_err("unknown marker");
        assert!(
            matches!(&err, PhysicsError::Segment { why, .. } if why.contains("marker the rig does not have")),
            "{err:?}"
        );
        let mut desc = BodyDesc::canonical();
        desc.segments[foot].pads[0].marker = "heel_r".into();
        let err = Body::build(&rig, &desc, &Subject::default()).expect_err("foreign marker");
        assert!(
            matches!(&err, PhysicsError::Segment { why, .. } if why.contains("not on one of the segment's bones")),
            "{err:?}"
        );
        let mut desc = BodyDesc::canonical();
        desc.segments[foot].pads[0].radius = 0.0;
        let err = Body::build(&rig, &desc, &Subject::default()).expect_err("zero radius");
        assert!(
            matches!(&err, PhysicsError::Segment { why, .. } if why.contains("radius")),
            "{err:?}"
        );
    }

    #[test]
    fn the_hash_follows_the_subject_and_the_rig() {
        let rig = Rig::canonical();
        let desc = BodyDesc::canonical();
        let a = Body::build(&rig, &desc, &Subject::default()).expect("builds");
        let b = Body::build(&rig, &desc, &Subject::default()).expect("builds");
        assert_eq!(a.desc_hash, b.desc_hash);
        let tall = Body::build(
            &rig,
            &desc,
            &Subject {
                height_m: 1.9,
                ..Subject::default()
            },
        )
        .expect("builds");
        assert_ne!(a.desc_hash, tall.desc_hash);
    }

    /// The hash covers the **action parameterisation** as well as the description: its
    /// version, and the limit boxes `state::normalise`/`denormalise` normalise against.
    ///
    /// Without that, `PHY-8`'s reparameterisation would have been invisible to a checkpoint
    /// — the same body, the same subject, the same rig name, the same hash, and a different
    /// target for the same action at the shoulders. Nothing was in fact invalidated, because
    /// no policy has ever been trained against either mapping; the hazard is for the next one.
    #[test]
    fn the_hash_follows_the_action_parameterisation() {
        let rig = Rig::canonical();
        let desc = BodyDesc::canonical();
        let a = Body::build(&rig, &desc, &Subject::default()).expect("builds");
        // A limit box is rig data, and the rig's name does not change when it does.
        let mut narrow = rig.clone();
        let shoulder = narrow.idx("upper_arm_l");
        narrow.joints[shoulder].hard.x[1] = 1.0;
        let b = Body::build(&narrow, &desc, &Subject::default()).expect("builds");
        assert_eq!(narrow.name, rig.name);
        assert_ne!(a.desc_hash, b.desc_hash);
        // And the mapping's own version is in there, so a future change to what an action
        // means refuses old checkpoints by bumping `ACTION_SCHEMA` alone.
        let mut h = Fnv::new();
        h.bytes(&desc.hash_with(&Subject::default()).to_le_bytes());
        h.str(&rig.name);
        h.f32(rig_height(&rig));
        h.bytes(&(crate::ACTION_SCHEMA + 1).to_le_bytes());
        for j in &a.joints {
            let l = &rig.joints[j.joint].hard;
            for r in [l.x, l.z, l.twist] {
                h.f32(r[0]);
                h.f32(r[1]);
            }
        }
        assert_ne!(a.desc_hash, h.finish());
    }

    #[test]
    fn contact_spheres_cover_every_link() {
        let b = Body::canonical();
        let w = fk(&b.rig, &rest_pose(&b.rig));
        let s = b.contact_spheres(&w);
        for i in 0..b.links.len() {
            assert!(s.iter().any(|(l, _, _)| *l == i));
        }
        assert!(
            s.iter()
                .all(|(_, p, r)| p.iter().all(|v| v.is_finite()) && *r >= 0.0)
        );
    }

    #[test]
    fn a_non_positive_subject_is_rejected() {
        let rig = Rig::canonical();
        let desc = BodyDesc::canonical();
        for s in [
            Subject {
                height_m: 0.0,
                mass_kg: 70.0,
            },
            Subject {
                height_m: 1.7,
                mass_kg: -1.0,
            },
        ] {
            assert!(matches!(
                Body::build(&rig, &desc, &s),
                Err(PhysicsError::Invalid { .. })
            ));
        }
    }

    #[test]
    fn the_group_of_a_link_sets_its_actuator_gains() {
        let b = Body::canonical();
        let desc = BodyDesc::canonical();
        for a in &b.joints {
            let g = b.rig.joints[a.joint].group;
            let want = desc.actuator(g).expect("the group has an actuator");
            assert_eq!(a.kp, want.kp, "{}", b.rig.joints[a.joint].name);
            assert_eq!(a.torque_limit, want.torque_limit);
        }
        let finger = b
            .joints
            .iter()
            .find(|a| b.rig.joints[a.joint].group == Group::Finger)
            .expect("fingers are actuated");
        let leg = b
            .joints
            .iter()
            .find(|a| b.rig.joints[a.joint].group == Group::Leg)
            .expect("legs are actuated");
        assert!(finger.torque_limit < leg.torque_limit);
    }

    /// de Leva's **female** segment table, as an override of the shipped male one.
    ///
    /// This is a measurement fixture, not a second shipped body: `PHY-5` asked whether
    /// matching a female performer needs this table or only height-and-mass scaling, and the
    /// answer recorded in SPEC.md is *scaling*, measured against this. It therefore lives in
    /// the tests rather than in `data/`, and the only thing it changes is the inertial
    /// parameters — mass fraction, centre-of-mass ratio, radii of gyration. The collision
    /// shapes are not de Leva's (the paper carries no girths, `PHY-2`) and are left alone, so
    /// that what is measured below is the table and nothing else.
    ///
    /// **Provenance, and the one thing to check.** The numbers are de Leva (1996),
    /// "Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters", Table 4, female
    /// column. They are quoted from recollection of that table and are **not verified against
    /// the paper**, which this environment cannot fetch. Three things check them from inside
    /// the repo: the male column of the same remembered table reproduces every de Leva row of
    /// `data/body.toml` exactly (mass fractions, centre-of-mass ratios and all three radii of
    /// gyration), [`Subject::default`]'s 1.741 m / 73.0 kg is the same table's male sample
    /// mean, and the female mass fractions sum to 1 to within 9e-5. The trunk rows are the
    /// least certain of them.
    ///
    /// The male table's remappings are followed exactly, since the rig is the same: the lower
    /// trunk's centre of mass is measured from the other end of the bone (1 − 0.4920), the
    /// upper trunk is split in half between `chest` and `upper_chest` less a clavicle each,
    /// and head/neck, hand/phalanges and foot/toe are split in the male table's own
    /// proportions. The clavicle, phalanx and toe radii of gyration are the male table's
    /// slender-capsule stand-ins, because de Leva has no rows for those segments.
    // 0.318 is the head and neck's longitudinal radius of gyration, not 1/pi.
    #[allow(clippy::approx_constant)]
    fn de_leva_female() -> BodyDesc {
        // Bone base name (sides stripped), mass fraction, centre-of-mass ratio, gyration.
        let table: &[(&str, f32, f32, [f32; 3])] = &[
            ("pelvis", 0.1247, 0.508, [0.433, 0.444, 0.402]),
            ("spine", 0.1465, 0.451, [0.433, 0.415, 0.354]),
            ("chest", 0.07241, 0.500, [0.746, 0.718, 0.502]),
            ("upper_chest", 0.07241, 0.500, [0.746, 0.718, 0.502]),
            ("neck", 0.00963, 0.500, [0.330, 0.318, 0.359]),
            ("head", 0.05717, 0.500, [0.330, 0.318, 0.359]),
            ("clavicle", 0.00484, 0.500, [0.316, 0.177, 0.316]),
            ("upper_arm", 0.0255, 0.575, [0.278, 0.148, 0.260]),
            ("forearm", 0.0138, 0.456, [0.261, 0.094, 0.257]),
            ("hand", 0.00312, 0.500, [0.531, 0.335, 0.454]),
            ("thigh", 0.1478, 0.361, [0.369, 0.162, 0.364]),
            ("shin", 0.0481, 0.435, [0.271, 0.093, 0.267]),
            ("foot", 0.01111, 0.401, [0.299, 0.139, 0.279]),
            ("toe", 0.00179, 0.500, [0.316, 0.177, 0.316]),
        ];
        let mut desc = BodyDesc::canonical();
        for s in &mut desc.segments {
            let name = s.bones[0].as_str();
            let base = name
                .strip_suffix("_l")
                .or_else(|| name.strip_suffix("_r"))
                .unwrap_or(name);
            // The phalanges are a share of de Leva's hand by position, as in the male table;
            // their centre of mass and slender-capsule gyration are already right.
            if s.group == Group::Finger {
                s.mass_fraction = match base.chars().last() {
                    Some('1') => 0.00024,
                    Some('2') => 0.000165,
                    _ => 0.000092,
                };
                continue;
            }
            let row = table
                .iter()
                .find(|(b, ..)| *b == base)
                .unwrap_or_else(|| panic!("no female row for {base}"));
            s.mass_fraction = row.1;
            s.com_ratio = row.2;
            s.gyration = row.3;
        }
        desc
    }

    /// de Leva's female reference adult: the sample mean of the paper's female group, as
    /// [`Subject::default`] is the mean of its male group.
    fn female_subject() -> Subject {
        Subject {
            height_m: 1.735,
            mass_kg: 61.9,
        }
    }

    /// Worst relative difference between two inertia tensors' principal moments. The crate
    /// compares inertia through [`principal_moments`] and nothing else, so that is the norm.
    fn principal_error(a: [f32; 6], b: [f32; 6]) -> f32 {
        let (pa, pb) = (principal_moments(a), principal_moments(b));
        (0..3)
            .map(|k| ((pa[k] - pb[k]) / pb[k]).abs())
            .fold(0.0f32, f32::max)
    }

    /// The female reference table is a body in its own right, so it gets the coverage the
    /// shipped one gets: the fractions sum to 1, every simulated non-optional bone is covered
    /// exactly once, no face bone is, every named bone is the canonical rig's, each segment's
    /// group is its first bone's, and it builds.
    #[test]
    fn the_female_reference_table_has_the_same_coverage_as_the_shipped_one() {
        let rig = Rig::canonical();
        let d = de_leva_female();
        assert!(
            (d.total_mass_fraction() - 1.0).abs() < 1e-3,
            "{}",
            d.total_mass_fraction()
        );
        assert_eq!(d.segments.len(), BodyDesc::canonical().segments.len());
        for j in &rig.joints {
            if !crate::desc::is_simulated(j.group) || j.optional {
                continue;
            }
            let n = d
                .segments
                .iter()
                .filter(|s| s.bones.contains(&j.name))
                .count();
            assert_eq!(n, 1, "{}", j.name);
        }
        for j in rig.joints.iter().filter(|j| j.group == Group::Face) {
            assert!(d.segment_of(&j.name).is_none(), "{}", j.name);
        }
        for s in &d.segments {
            for b in &s.bones {
                assert!(rig.index(b).is_some(), "{b}");
            }
            assert_eq!(s.group, rig.joint(&s.bones[0]).expect("bone exists").group);
        }
        let b = Body::build(&rig, &d, &female_subject()).expect("builds");
        assert!((b.total_mass - female_subject().mass_kg).abs() < 1e-3);
        for l in &b.links {
            let m = principal_moments(l.inertia);
            assert!(m[0] > 0.0, "{}: {m:?}", rig.joints[l.joint].name);
            assert!(
                m[0] + m[1] >= m[2] * (1.0 - 1e-4),
                "{}",
                rig.joints[l.joint].name
            );
        }
    }

    /// `PHY-5`, the whole-body half: what scaling the male table to a female performer costs
    /// instead of shipping the female table. The figures are SPEC.md's; the body that scales
    /// and the body built from the table carry the same subject, so this is the table's error
    /// alone.
    ///
    /// It also measures that the relative error does **not** depend on the performer: mass
    /// fractions and radii of gyration are fractions, so only the metre figures move, and they
    /// move linearly with height at a fixed 0.003743 of it.
    #[test]
    fn scaling_the_male_table_to_a_female_performer_costs_six_millimetres_of_centre_of_mass() {
        let rig = Rig::canonical();
        let s = female_subject();
        let scaled = Body::build(&rig, &BodyDesc::canonical(), &s).expect("builds");
        let table = Body::build(&rig, &de_leva_female(), &s).expect("builds");

        // Total mass is the subject's by construction on both, so it is not part of the cost.
        assert!((scaled.total_mass - table.total_mass).abs() < 1e-3);

        let w = fk(&scaled.rig, &rest_pose(&scaled.rig));
        let (pa, pb) = (scaled.mass_properties(&w), table.mass_properties(&w));
        let com = distance(pa.com, pb.com);
        assert!((com - 0.006494).abs() < 5e-5, "{com}");
        // Essentially all of it is height: the scaled body's centre of mass sits that much
        // higher, 0.68 % of its 0.94819 m rest height above the floor.
        let vertical = (pa.com[1] - pb.com[1]).abs();
        let horizontal = ((pa.com[0] - pb.com[0]).powi(2) + (pa.com[2] - pb.com[2]).powi(2)).sqrt();
        assert!((vertical - 0.006493).abs() < 5e-5, "{vertical}");
        assert!(horizontal < 2e-4, "{horizontal}");
        let floor = w.heads.iter().map(|h| h[1]).fold(f32::INFINITY, f32::min);
        let height = pb.com[1] - floor;
        assert!((height - 0.94819).abs() < 5e-4, "{height}");
        assert!(
            (vertical / height - 0.00685).abs() < 1e-4,
            "{}",
            vertical / height
        );

        let inertia = principal_error(pa.inertia, pb.inertia);
        assert!((inertia - 0.065269).abs() < 5e-4, "{inertia}");

        // Over a pose sweep rather than the rest pose alone.
        let mut rng = Lcg(23);
        let (mut max_com, mut max_inertia) = (0.0f32, 0.0f32);
        for _ in 0..200 {
            let p = random_pose(&scaled.rig, &mut rng, 0.8);
            let w = fk(&scaled.rig, &p);
            let (qa, qb) = (scaled.mass_properties(&w), table.mass_properties(&w));
            max_com = max_com.max(distance(qa.com, qb.com));
            max_inertia = max_inertia.max(principal_error(qa.inertia, qb.inertia));
        }
        assert!((max_com - 0.009280).abs() < 5e-5, "{max_com}");
        assert!((max_inertia - 0.053720).abs() < 5e-4, "{max_inertia}");

        // The relative error is the performer-independent part, and the metre error is a
        // fixed fraction of height. A taller or heavier woman is not a worse case.
        assert!(
            (com / s.height_m - 0.003743).abs() < 1e-5,
            "{}",
            com / s.height_m
        );
        for (h, m) in [(1.55f32, 48.0f32), (1.90, 85.0)] {
            let s2 = Subject {
                height_m: h,
                mass_kg: m,
            };
            let a = Body::build(&rig, &BodyDesc::canonical(), &s2).expect("builds");
            let b = Body::build(&rig, &de_leva_female(), &s2).expect("builds");
            let w = fk(&a.rig, &rest_pose(&a.rig));
            let (qa, qb) = (a.mass_properties(&w), b.mass_properties(&w));
            let d = distance(qa.com, qb.com);
            assert!((d / h - 0.003743).abs() < 1e-5, "{h}: {}", d / h);
            let i = principal_error(qa.inertia, qb.inertia);
            assert!((i - 0.065269).abs() < 5e-4, "{h}: {i}");
        }
    }

    /// `PHY-5`, the per-segment half: the part of the cost that is **not** small, and the
    /// reason the recorded answer is "scaling for now" rather than "scaling".
    #[test]
    fn the_per_segment_cost_of_scaling_only_is_the_half_that_is_not_small() {
        let rig = Rig::canonical();
        let s = female_subject();
        let scaled = Body::build(&rig, &BodyDesc::canonical(), &s).expect("builds");
        let table = Body::build(&rig, &de_leva_female(), &s).expect("builds");

        let mut worst_kg = (0.0f32, "");
        let mut worst_fraction = (0.0f32, "");
        let mut worst_com = (0.0f32, "");
        let mut worst_inertia = (0.0f32, "");
        for (a, b) in scaled.links.iter().zip(table.links.iter()) {
            assert_eq!(a.joint, b.joint);
            let name = rig.joints[a.joint].name.as_str();
            let kg = (a.mass - b.mass).abs();
            if kg > worst_kg.0 {
                worst_kg = (kg, name);
            }
            let fraction = kg / b.mass;
            if fraction > worst_fraction.0 {
                worst_fraction = (fraction, name);
            }
            let com = distance(a.com_local, b.com_local);
            if com > worst_com.0 {
                worst_com = (com, name);
            }
            let inertia = principal_error(a.inertia, b.inertia);
            if inertia > worst_inertia.0 {
                worst_inertia = (inertia, name);
            }
        }
        assert_eq!(worst_kg.1, "spine");
        assert!((worst_kg.0 - 1.03910).abs() < 5e-4, "{:?}", worst_kg);
        assert_eq!(worst_fraction.1, "forearm_l");
        assert!(
            (worst_fraction.0 - 0.173808).abs() < 5e-5,
            "{:?}",
            worst_fraction
        );
        assert_eq!(worst_com.1, "thigh_l");
        assert!((worst_com.0 - 0.02323).abs() < 5e-5, "{:?}", worst_com);
        assert_eq!(worst_inertia.1, "forearm_l");
        assert!(
            (worst_inertia.0 - 0.94497).abs() < 5e-4,
            "{:?}",
            worst_inertia
        );

        // The rows SPEC.md quotes, as a signed fraction of the female link's mass.
        for (bone, want) in [
            ("pelvis", -0.1043f32),
            ("spine", 0.1146),
            ("thigh_l", -0.0420),
            ("shin_l", -0.0999),
            ("forearm_l", 0.1738),
        ] {
            let i = rig.index(bone).expect("bone");
            let a = scaled.link_of_joint(i).expect("link");
            let b = table.link_of_joint(i).expect("link");
            let got = (a.mass - b.mass) / b.mass;
            assert!((got - want).abs() < 5e-4, "{bone}: {got} vs {want}");
        }
    }

    /// `PHY-11`: a pad rests on the rig's marker. The heel pad's lowest point at rest *is*
    /// `heel_l`/`heel_r` -- to 1e-8 m, the difference being the lift-by-radius arithmetic in f32
    /// -- and that marker is where the retargeter's foot solver plants the heel. So a planted heel
    /// in Canonical Motion is now a point this body can touch the floor with, which is what D13
    /// restated under [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md) says was missing.
    #[test]
    fn the_heel_pad_rests_on_the_rigs_heel_marker() {
        let body = Body::canonical();
        let w = fk(&body.rig, &rest_pose(&body.rig));
        for side in ["l", "r"] {
            let foot = body.rig.index(&format!("foot_{side}")).expect("foot");
            let link = body.link_of_joint(foot).expect("the foot is a link");
            assert_eq!(link.pads.len(), 1, "one heel per foot");
            let (centre, r) = link.pads[0];
            let m = body
                .rig
                .markers
                .iter()
                .position(|m| m.name == format!("heel_{side}"))
                .expect("the rig has heel markers");
            let marker = mocap_rig::kinematics::marker_position(&body.rig, &w, m);
            let c = w.point(link.joint, centre);
            let lowest = [c[0], c[1] - r, c[2]];
            let gap = mocap_core::math::length(sub(lowest, marker));
            assert!(
                gap < 1e-6,
                "heel_{side}: pad bottom {lowest:?} vs marker {marker:?}"
            );
            // Behind the ankle and on the floor, which is what a heel is for.
            assert!(marker[2] < w.heads[foot][2], "the heel is behind the ankle");
            assert!(
                marker[1].abs() < 1e-6,
                "the heel marker is on the floor: y = {}",
                marker[1]
            );
            assert!((r - 0.0115 * 1.741).abs() < 1e-3, "radius {r}");
        }
        // And nothing else grew a pad.
        let padded = body.links.iter().filter(|l| !l.pads.is_empty()).count();
        assert_eq!(padded, 2);
    }

    /// `PHY-11`: with a heel, the rest pose is statically stable. Measured through the kinematic
    /// backend's contact set -- the only thing a backend contributes here is which spheres touch
    /// -- the support polygon now reaches back to the heels at `z = -0.0407`, and the centre of
    /// mass at `z = -0.0072` sits **+0.0335 m inside** its rear edge where it sat 0.0708 m outside
    /// before (D13). 14 contacts rather than 12: the twelve forefoot corners and the two heels.
    #[test]
    fn the_rest_pose_is_statically_stable_once_it_has_a_heel() {
        let body = Body::canonical();
        let rest = crate::BodyState::rest(&body);
        let w = rest.world(&body);
        let com = body.centre_of_mass(&w);
        let mut k = crate::KinematicBackend::new(body.clone(), 1);
        crate::PhysicsBackend::reset(&mut k, 0, &rest);
        crate::PhysicsBackend::step(&mut k, &[crate::Action::rest(&body)], 1.0 / 240.0)
            .expect("one step");
        let cs = crate::PhysicsBackend::contacts(&k, 0);
        assert_eq!(cs.len(), 14, "{cs:?}");
        let heels = cs
            .iter()
            .filter(|c| {
                body.rig.joints[body.links[c.link].joint]
                    .name
                    .starts_with("foot_")
                    && c.position[2] < -0.03
            })
            .count();
        assert_eq!(heels, 2, "two heel contacts behind the ankles");
        let margin = crate::metrics::support_polygon_margin(com, cs);
        assert!((margin - 0.0335).abs() < 5e-4, "support margin {margin} m");
    }
}
