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
    /// Every rig joint welded into this link, `joint` first. The others have no freedom.
    pub bones: Vec<usize>,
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
            for (c, r) in l.shape.contact_spheres(l.com_local) {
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

    Ok(Link {
        joint: root,
        mass,
        com_local: com,
        inertia,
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
}
