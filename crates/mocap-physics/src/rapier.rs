//! The Rapier multibody backend (`PHY-4`, `PHY-9`).
//!
//! [DEC-17](../../../docs/adr/dec-17-physics-backend.md) chose Rapier first and a GPU simulator
//! later, both behind [`crate::PhysicsBackend`];
//! [DEC-24](../../../docs/adr/dec-24-rapier-backend.md) is the go-ahead to write it, and amends
//! one of `PHY-4`'s four criteria. It is reached only through the non-default `rapier` feature,
//! so the default build and CI are unchanged.
//!
//! # What this is validated against
//!
//! [`crate::KinematicBackend`] is the oracle, and the comparison is only meaningful where the
//! two are *supposed* to agree. They agree on geometry -- where a dropped body comes to rest is
//! a question about the lowest collision shape and the ground plane -- and they do not agree on
//! dynamics, because the kinematic backend has no articulated-body inertia and no constraint
//! solver. This is the backend that has them, which is the whole reason for the port.
//!
//! # Reduced coordinates, which is the point
//!
//! Links are connected by **multibody** (reduced-coordinate) spherical joints, not impulse
//! joints. `DEC-24` left the choice to the port, to be measured, with impulse joints as the
//! recorded fallback; multibody is what landed, because it is the one that gives articulated-body
//! inertia -- a limb's mass moving the root -- which is precisely what `KinematicBackend` lacks
//! and what defect **D9** is about. Joints in reduced coordinates cannot drift apart either,
//! because the constraint is the parameterisation rather than something the solver enforces.
//!
//! # The joint frames
//!
//! A link's rigid body is its **bone frame**: origin at the joint's head, local +Y along the
//! bone, orientation equal to the joint's world rotation. That makes the rig's own composition
//! law, `world[i] = world[parent] * rest_local[i] * local[i]`, the joint's relative rotation
//! exactly `local[i]` once the rest offset is baked into the joint frame:
//!
//! * `local_frame1` (on the parent) is `rest_offset[i]` with rotation `rest_local[i]`;
//! * `local_frame2` (on the child) is the identity.
//!
//! So a relative rotation of zero *is* the rest pose, and the joint's own axes are the swing and
//! twist axes the rig's limits are written in. Reading a state back is the rig's inverse,
//! [`mocap_rig::kinematics::local_rotation`], and not a second convention.
//!
//! # Where this approximates, and it is the deepest risk
//!
//! **The limits are a box and the rig's are a cone.** `mocap_rig::limits::project` is a
//! cone-plus-twist projection in quaternion space ([DEC-4](../../../docs/adr/dec-04-limits-projection.md)):
//! swing-x and swing-z interact through the swing ball, and the legal set is not a product of
//! three intervals. Rapier offers exactly a product of three intervals, one per angular axis. So
//! the limits installed here are the rig's `x`, `twist` and `z` ranges applied independently,
//! which is a **superset** of the legal set -- it admits corner rotations the rig's projection
//! would pull in. `joint_limits_are_never_exceeded` therefore measures the rig's own predicate
//! over the simulated states rather than trusting Rapier's constraint, and that is the honest
//! test: it fails if the solver leaves the legal set, whatever Rapier believed it was enforcing.
//!
//! **Inertia frames are dropped.** [`crate::body::principal_moments`] returns principal moments
//! without the frame that diagonalises them, so the mass properties here use those moments in the
//! bone frame. The segment inertias are built from per-axis gyration radii and are diagonal in
//! that frame before `parallel_axis` shifts them, so the error is the off-diagonal part a shift
//! introduces -- small for these segments, and not zero.
//!
//! # Determinism
//!
//! `DEC-24` relaxed `PHY-4`'s "bit-identical repeat runs" to agreement **within a stated
//! tolerance**, which is what permits Rapier's `parallel` feature at all. The tolerance, the
//! quantity and the step count are named by [`REPEAT_TOLERANCE_M`] and
//! `repeat_runs_agree_within_the_stated_tolerance`, because a tolerance that names none of the
//! three is not a test. `KinematicBackend` keeps the stricter bit-identity, deliberately: two
//! backends behind one trait now carry different determinism guarantees, and anything comparing
//! them has to know which it is holding.

use crate::PhysicsError;
use crate::backend::{FallReachability, PhysicsBackend, RootWrench};
use crate::body::{Body, principal_moments};
use crate::state::{Action, BodyState, ContactPoint};
use mocap_core::math::Vec3;
use mocap_rig::kinematics::local_rotation;
use rapier3d::prelude::*;

/// The repeat-run agreement `DEC-24` put in place of bit-identity: the largest absolute
/// difference, in metres, permitted between two runs' root positions.
///
/// Stated here rather than inline because the decision requires the number, the quantity and the
/// step count to be named: this is the **root translation**, compared componentwise after
/// [`REPEAT_STEPS`] steps of [`crate::kinematic::GRAVITY`] from the same initial state.
///
/// Measured: **0.0** -- the root is bit-identical over [`REPEAT_STEPS`]. The tolerance is kept
/// rather than asserted as equality because nothing in Rapier promises it.
pub const REPEAT_TOLERANCE_M: f32 = 1e-6;

/// Two runs of the same episode may differ by this much in any joint rotation, in radians.
///
/// Measured: **6.905e-4 rad** (0.040 degrees) over [`REPEAT_STEPS`], against a limit of 1e-3.
///
/// This is the figure [DEC-24](../../../docs/adr/dec-24-rapier-dependency.md) relaxed bit-identity
/// for, and the relaxation turned out to be **necessary rather than merely permissive**: the
/// decision anticipated needing it for Rapier's `parallel` feature, but that feature is *not*
/// enabled here and repeats still diverge. Floating-point reduction order inside the island solver
/// is enough on its own. Had the criterion stayed at bit-identity, this backend could not have met
/// it at any feature set.
///
/// The root does not move while the joints do, which is what a 52-link chain settling under
/// contact looks like: the divergence lives in the joint angles and has not yet reached the base.
/// Over a longer episode it would.
pub const REPEAT_TOLERANCE_RAD: f32 = 1e-3;

/// Steps the repeat-run comparison is made over. Part of the tolerance's statement.
pub const REPEAT_STEPS: usize = 240;

/// Tunables that are this backend's rather than the body's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RapierConfig {
    pub gravity: Vec3,
    /// Friction of the ground plane and of every link.
    pub friction: f32,
    /// Restitution of the ground plane. Zero: the kinematic backend's contact is inelastic, and
    /// a bouncing body could not be compared against it at all.
    pub restitution: f32,
    /// Per-degree-of-freedom reflected rotor inertia, kg m^2, added straight into the
    /// generalized mass matrix -- MuJoCo's `armature`, and the reason this backend integrates at
    /// all.
    ///
    /// **This body's inertia spans a factor of 1.3 million.** The smallest principal moment is a
    /// distal phalanx's `4.058e-8` (`pinky_3_l`, 7.3 g) and the largest a thigh's `5.194e-2`
    /// (10.34 kg). An articulated chain of 52 links with that spread makes the augmented mass
    /// matrix ill-conditioned, and Rapier inverts it: without armature the free-fall drop test
    /// reached a root height of **2.03e16 m within 25 steps**, with no contact involved. Nothing
    /// was wrong with the assembly or the joints -- the matrix was simply not invertible in f32.
    ///
    /// Armature is not a fudge: a real actuator has rotor inertia, and this is where it goes. It
    /// is a *model* choice all the same, and the default dominates the distal links (1e-4 against
    /// a moment of 4e-8) while barely touching the thighs. With articulated fingers their
    /// dynamics are therefore the armature's rather than the phalanx's; by default they are
    /// posed ([`RapierConfig::posed_fingers`]) and have no dynamics of their own at all.
    pub armature: f32,
    /// Per-degree-of-freedom joint damping, N m s / rad.
    pub joint_damping: f32,
    /// Whether the joint motors are installed at all.
    ///
    /// On, which is what a backend is for. Off makes the body a passive chain, which is the only
    /// way to ask whether the *solver* conserves energy without the actuators -- whose whole job
    /// is to add and remove it -- answering for themselves.
    pub actuated: bool,
    /// Internal projected-Gauss-Seidel passes per solver iteration (Rapier's
    /// `num_internal_pgs_iterations`; its default is 1).
    ///
    /// Four, because one does not converge on this body. The joint limits are velocity
    /// constraints solved iteratively, and when the body's 73 kg lands on a toe link with a
    /// 1e-4 armature the single pass leaves the toe's twist **0.024 rad past its box** at the
    /// worst step of a 600-step fall (0.0126 rad by the rig's cone-plus-twist predicate, against
    /// `PHY-4`'s 1e-2). Measured over that fall, in [`crate::metrics::limit_excess`]'s terms:
    ///
    /// | solver iterations | internal PGS passes | worst excess, any joint | wall time |
    /// | --- | --- | --- | --- |
    /// | 4 (default) | 1 (default) | 0.024 rad | 1.0x |
    /// | 8 | 1 | 3.4e-4 rad | 2.0x |
    /// | 16 | 1 | 0 | 4.0x |
    /// | 4 | 4 | **0** | **1.0x** |
    ///
    /// The internal passes are nearly free because the expensive part of a multibody step is
    /// assembling the articulated-body inertia, not iterating the constraints over it.
    pub internal_pgs_iterations: usize,
    /// Finger joints are **posed**, not articulated (`PHY-13`): each phalanx hangs from its
    /// parent on a fixed joint whose frame is set, every step, to the action's target for it.
    ///
    /// On, because the fingers were most of the cost and none of the dynamics anyone uses. Of
    /// the multibody's 159 degrees of freedom 90 are phalanges, and assembling the articulated
    /// inertia grows much faster than linearly in them: a step took **17.06 ms** articulated and
    /// **3.27 ms** posed (69 degrees of freedom), release, one core of a Ryzen 7 7700X, and one
    /// second of alignment went from 4.08 s to **0.79 s**. Every alignment figure in the crate's
    /// SPEC came out identical to four digits, and drop-settle moved from 2.13 mm to 2.28 mm.
    ///
    /// It is also what [DEC-38](../../../docs/adr/dec-38-hand-control.md) decided the fingers
    /// are: driven by the retargeted pose, not by a policy, and simulated so the hands collide
    /// and bear load. A posed phalanx keeps its link and its collider, so a knuckle still rests
    /// on the floor ([DEC-12](../../../docs/adr/dec-12-contact-slots.md)) and its load goes into
    /// the hand. What it gives up is the finger's own compliance under that load, which was the
    /// armature's anyway (see [`RapierConfig::armature`]), and it removes the fight `DEC-38`'s
    /// residual worried about: a fixed joint is solved exactly in reduced coordinates, so a
    /// retargeted target and a contact cannot pull a phalanx two ways.
    ///
    /// Only an actuated body poses its fingers; with `actuated` off they are fixed at the pose
    /// the env was built from, so the passive chain stays passive.
    pub posed_fingers: bool,
}

impl Default for RapierConfig {
    fn default() -> RapierConfig {
        RapierConfig {
            gravity: crate::kinematic::GRAVITY,
            friction: 0.8,
            restitution: 0.0,
            armature: 1e-4,
            joint_damping: 1e-3,
            actuated: true,
            internal_pgs_iterations: 4,
            posed_fingers: true,
        }
    }
}

/// One Rapier world, and the handles that tie it to this crate's indices.
struct Env {
    world: PhysicsWorld,
    /// Rigid body of each [`crate::Link`], by link index.
    links: Vec<RigidBodyHandle>,
    ground: ColliderHandle,
}

/// A body simulated by Rapier, one world per environment.
pub struct RapierBackend {
    body: Body,
    config: RapierConfig,
    envs: Vec<Env>,
    states: Vec<BodyState>,
    contacts: Vec<Vec<ContactPoint>>,
    /// Parent *link* of each link, or `None` for the free base.
    parent_link: Vec<Option<usize>>,
    /// For each actuated joint, the link it drives -- cached because `step` needs it for every
    /// joint of every env, and the obvious lookup is a scan over all 52 links.
    actuator_link: Vec<Option<usize>>,
    /// The root wrench each env carries through its next step.
    wrench: Vec<RootWrench>,
    /// Envs whose world panicked mid-step and may be left inconsistent: refused until `reset`
    /// or `set_state` rebuilds them (see `step`).
    poisoned: Vec<bool>,
}

fn v(p: Vec3) -> Vector {
    Vector::new(p[0], p[1], p[2])
}

fn q(r: mocap_core::math::Quat) -> Rotation {
    Rotation::from_xyzw(r.0[0], r.0[1], r.0[2], r.0[3])
}

fn unv(p: Vector) -> Vec3 {
    [p.x, p.y, p.z]
}

fn unq(r: Rotation) -> mocap_core::math::Quat {
    mocap_core::math::Quat([r.x, r.y, r.z, r.w]).normalized()
}

impl RapierBackend {
    pub fn new(body: Body, envs: usize) -> RapierBackend {
        RapierBackend::with_config(body, envs, RapierConfig::default())
    }

    pub fn with_config(body: Body, envs: usize, config: RapierConfig) -> RapierBackend {
        assert!(envs >= 1, "a backend simulates at least one environment");
        // Parent link of each link: walk the rig's joint parents until one is some link's own
        // joint. A welded joint (one with no freedom of its own) is not a link, so the walk
        // skips it rather than inventing a body for it.
        let parent_link: Vec<Option<usize>> = body
            .links
            .iter()
            .map(|l| {
                let mut p = body.rig.joints[l.joint].parent;
                while let Some(j) = p {
                    if let Some(k) = body.links.iter().position(|c| c.joint == j) {
                        return Some(k);
                    }
                    p = body.rig.joints[j].parent;
                }
                None
            })
            .collect();
        let actuator_link: Vec<Option<usize>> = body
            .joints
            .iter()
            .map(|a| body.links.iter().position(|c| c.joint == a.joint))
            .collect();
        let rest = BodyState::rest(&body);
        let mut backend = RapierBackend {
            envs: Vec::with_capacity(envs),
            states: vec![rest.clone(); envs],
            contacts: vec![Vec::new(); envs],
            parent_link,
            actuator_link,
            wrench: vec![RootWrench::default(); envs],
            poisoned: vec![false; envs],
            config,
            body,
        };
        for _ in 0..envs {
            let env = backend.build_env(&rest);
            backend.envs.push(env);
        }
        backend
    }

    /// Build one world in the configuration `state` describes: a ground half-space, a rigid
    /// body per link placed by the rig's own forward kinematics, and the multibody joints.
    ///
    /// **The bodies are positioned before the joints are inserted, and that is load-bearing.**
    /// A multibody is a reduced-coordinate structure: inserting a joint reads the two bodies'
    /// current relative pose as the configuration. Assembling at the origin and moving the
    /// bodies afterwards leaves the generalized coordinates describing one pose and the rigid
    /// bodies another, and the solver then integrates the difference -- measured here as a root
    /// position of 2e16 m on the first drop test, which is what sent this back for a second
    /// attempt.
    fn build_env(&self, state: &BodyState) -> Env {
        let mut world = PhysicsWorld {
            gravity: v(self.config.gravity),
            ..PhysicsWorld::default()
        };
        world.integration_parameters.num_internal_pgs_iterations =
            self.config.internal_pgs_iterations.max(1);

        let ground = world.colliders.insert(
            ColliderBuilder::new(SharedShape::halfspace(Vector::Y))
                .friction(self.config.friction)
                .restitution(self.config.restitution)
                .build(),
        );

        let world_pose = state.world(&self.body);
        let mut links = Vec::with_capacity(self.body.links.len());
        for link in &self.body.links {
            let moments = principal_moments(link.inertia);
            let mass = MassProperties::new(v(link.com_local), link.mass, v(moments));
            let handle = world.bodies.insert(
                RigidBodyBuilder::dynamic()
                    // Never sleep. A sleeping island stops integrating, which for a backend an
                    // RL loop steps means a body that silently stops falling: the first drop
                    // test froze at a root height of 11.50179 m, bit-identical for 1200 steps,
                    // because the island had gone to sleep mid-flight. A physics backend whose
                    // state depends on how long it has been uninteresting is not a backend.
                    .can_sleep(false)
                    .additional_mass_properties(mass)
                    .pose(Pose::from_parts(
                        v(world_pose.heads[link.joint]),
                        q(world_pose.rotations[link.joint]),
                    ))
                    .build(),
            );
            // The collider is in the bone frame, like everything else about a link.
            let collider = match link.shape {
                crate::Shape::Capsule { radius, length } => {
                    ColliderBuilder::capsule_y((length * 0.5).max(1e-6), radius)
                        .position(Pose::from_translation(Vector::new(0.0, length * 0.5, 0.0)))
                }
                crate::Shape::Box { half } => ColliderBuilder::cuboid(half[0], half[1], half[2])
                    .position(Pose::from_translation(v(link.com_local))),
                crate::Shape::Sphere { radius } => ColliderBuilder::ball(radius)
                    .position(Pose::from_translation(v(link.com_local))),
            };
            world.colliders.insert_with_parent(
                collider
                    .friction(self.config.friction)
                    .restitution(self.config.restitution)
                    // Density zero: the mass properties above are the body's, measured from the
                    // de Leva table, and a collider's own density would add to them.
                    .density(0.0)
                    .build(),
                handle,
                &mut world.bodies,
            );
            for &(centre, radius) in &link.pads {
                world.colliders.insert_with_parent(
                    ColliderBuilder::ball(radius)
                        .position(Pose::from_translation(v(centre)))
                        .friction(self.config.friction)
                        .restitution(self.config.restitution)
                        .density(0.0)
                        .build(),
                    handle,
                    &mut world.bodies,
                );
            }
            links.push(handle);
        }

        // Joints, after every body exists so a parent handle is always available.
        for (l, link) in self.body.links.iter().enumerate() {
            let Some(p) = self.parent_link[l] else {
                continue;
            };
            let j = &self.body.rig.joints[link.joint];
            if self.config.posed_fingers && j.group == mocap_rig::rig::Group::Finger {
                let joint = FixedJointBuilder::new()
                    .local_frame1(Pose::from_parts(
                        v(j.rest_offset),
                        q(j.rest_local * state.rotations[link.joint]),
                    ))
                    .local_frame2(Pose::IDENTITY)
                    .build();
                world
                    .multibody_joints
                    .insert(links[p], links[l], joint, true);
                continue;
            }
            let limits = j.hard;
            let mut builder = SphericalJointBuilder::new()
                .local_frame1(Pose::from_parts(v(j.rest_offset), q(j.rest_local)))
                .local_frame2(Pose::IDENTITY)
                // A superset of the rig's cone-plus-twist set; see the module docs.
                .limits(JointAxis::AngX, limits.x)
                .limits(JointAxis::AngY, limits.twist)
                .limits(JointAxis::AngZ, limits.z);
            // The actuator is a **joint motor**, not a torque this crate applies itself, and
            // that is the second thing the port had to change. `pd_torque`'s law is explicit:
            // applied as a torque it integrates `kd * omega` forward, and stability needs
            // `kd * dt / I < 2`. For a distal phalanx -- inertia 4e-8, armature 1e-4, `kd` 0.5,
            // `dt` 1/240 -- that ratio is about **21**, so the hand-applied version was
            // unconditionally unstable and tore the body apart within 60 steps. Rapier solves a
            // motor's spring-damper *implicitly* (`unit_joint_motor_constraint`, with `erp` and
            // `cfm` from `motor_params(dt)`), which is stable at any gain.
            //
            // `DEC-24` named thin motor support on multibody joints as the reason impulse joints
            // might be needed. Measured, it is not thin: `MultibodyJoint::velocity_constraints`
            // builds motor constraints from `motor_axes` exactly as impulse joints do. So the
            // fallback is not taken, and multibody -- with the articulated-body inertia that was
            // the point -- is what ships.
            if let Some(a) = self
                .body
                .joints
                .iter()
                .find(|a| a.joint == link.joint)
                .filter(|_| self.config.actuated)
            {
                for axis in [JointAxis::AngX, JointAxis::AngY, JointAxis::AngZ] {
                    builder = builder
                        .motor_model(axis, MotorModel::ForceBased)
                        .motor(axis, 0.0, 0.0, a.kp, a.kd)
                        .motor_max_force(axis, a.torque_limit);
                }
            }
            let joint = builder.build();
            world
                .multibody_joints
                .insert(links[p], links[l], joint, true);
        }

        // Everything below is one pass over the multibody the joints just assembled: three
        // separate settings, none of which can be expressed through the rigid bodies.
        if let Some(id) = world.multibody_joints.rigid_body_link(links[0]).copied()
            && let Some(mb) = world.multibody_joints.get_multibody_mut(id.multibody)
        {
            // **Self-contacts off**, which is a correctness requirement and not a performance
            // one. The rest pose is not penetration-free: `RIG-8` measured 63 of 1326 link pairs
            // overlapping at rest, the deepest `chest x upper_chest` at 0.29174 m. With
            // self-contacts enabled the solver sees 63 deep interpenetrations on frame one and
            // separates them, which threw the body 10 m upward within 20 steps. Nor would
            // resolving them be right:
            // [DEC-2](../../../docs/adr/dec-02-self-penetration-gate.md) records that these
            // shapes are soft-tissue envelopes on a body of boxes and capsules, so overlap is
            // what a legal pose *looks like* here -- `self_penetration` is a comparative measure,
            // never a constraint. `KinematicBackend` has no self-collision either, so the two
            // agree on this.
            mb.set_self_contacts_enabled(false);

            // Armature and damping, on the joint degrees of freedom only: the free base's own six
            // are left alone, because armature there would add inertia to the body as a whole
            // rather than to a joint's rotor. See `RapierConfig::armature` for why this is not
            // optional.
            let root_dofs = mb.root().joint.ndofs();
            for k in root_dofs..mb.armature().len() {
                mb.armature_mut()[k] = self.config.armature;
                mb.damping_mut()[k] = self.config.joint_damping;
            }

            // The free base carries the only velocities `BodyState` holds as such. A child's
            // would follow from `joint_velocity`, which reduced coordinates do not take directly;
            // they are left at zero, and `reset` is the documented place to begin an episode
            // rather than a way to resume one mid-flight.
            //
            // Written through the generalized velocity, **not** the rigid body's. A multibody
            // link's `set_linvel` is overwritten from the generalized coordinates on the next
            // step, the same way `set_position` is: written the obvious way, `root_velocity` was
            // silently discarded, and the energy test found it by starting with a kinetic energy
            // of exactly 0. For a free root the first three degrees of freedom are linear and the
            // next three angular (`MultibodyJoint::jacobian_mul_coordinates`).
            if root_dofs >= 6 {
                let mut vels = mb.generalized_velocity_mut();
                for k in 0..3 {
                    vels[k] = state.root_velocity[k];
                    vels[3 + k] = state.root_angular[k];
                }
            }
            mb.forward_kinematics(&world.bodies, true);
            mb.update_rigid_bodies(&mut world.bodies, true);
        }

        Env {
            world,
            links,
            ground,
        }
    }

    /// Put `env` into the configuration `state` describes, by **rebuilding** its world.
    ///
    /// A multibody's pose is its generalized coordinates, and `MultibodyLink::local_to_world` is
    /// private, so the pose cannot be written through the rigid bodies: `set_position` on a
    /// multibody link desynchronises the structure from the bodies (see [`Self::build_env`]).
    /// Writing it through `Multibody::apply_displacements` instead would mean mapping these link
    /// indices onto the multibody's internal assembly order and matching its per-joint degree-of-
    /// freedom layout -- correct, and not something to get subtly wrong where a rebuild is exact.
    ///
    /// The cost is real and is accepted: a rebuild allocates 53 rigid bodies, their colliders and
    /// 52 joints. It is paid only at `reset` and `set_state`, which are episode boundaries rather
    /// than per-step calls -- but it would be the first thing to optimise if RL reset rates ever
    /// make it matter.
    fn write_state(&mut self, env: usize, state: &BodyState) {
        self.envs[env] = self.build_env(state);
    }

    /// Read every rigid body back into `BodyState`, inverting the rig's composition law.
    fn read_state(&mut self, env: usize) {
        let mut rotations = vec![mocap_core::math::Quat::IDENTITY; self.body.rig.len()];
        let mut world_rot = vec![mocap_core::math::Quat::IDENTITY; self.body.rig.len()];
        let e = &self.envs[env];
        for (l, link) in self.body.links.iter().enumerate() {
            world_rot[link.joint] = unq(*e.world.bodies[e.links[l]].rotation());
        }
        for (l, link) in self.body.links.iter().enumerate() {
            let parent_world = match self.parent_link[l] {
                Some(p) => world_rot[self.body.links[p].joint],
                None => mocap_core::math::Quat::IDENTITY,
            };
            rotations[link.joint] = local_rotation(
                &self.body.rig,
                link.joint,
                parent_world,
                world_rot[link.joint],
            );
        }
        // Joint velocities: the child's angular velocity relative to its parent, carried into
        // the joint's own frame -- the frame `rotations[i]` is measured in, so the PD law's
        // derivative term and its error are in the same space.
        //
        // **This was missing, and it mattered more than anything else here.** Without it
        // `BodyState::joint_velocity` kept the zeros `BodyState::rest` left, so `pd_torque`'s
        // `kd * velocity` term was identically zero: the actuators were pure proportional gain
        // against real second-order dynamics, and the body oscillated itself apart on contact.
        let mut joint_velocity = vec![[0.0f32; 3]; self.body.rig.len()];
        for (l, link) in self.body.links.iter().enumerate() {
            let child = unv(e.world.bodies[e.links[l]].angvel());
            let parent = match self.parent_link[l] {
                Some(p) => unv(e.world.bodies[e.links[p]].angvel()),
                None => [0.0; 3],
            };
            let parent_world = match self.parent_link[l] {
                Some(p) => world_rot[self.body.links[p].joint],
                None => mocap_core::math::Quat::IDENTITY,
            };
            let frame = (parent_world * self.body.rig.joints[link.joint].rest_local).normalized();
            joint_velocity[link.joint] =
                frame.inverse().rotate(mocap_core::math::sub(child, parent));
        }

        let root_rb = &e.world.bodies[e.links[0]];
        let s = &mut self.states[env];
        for (i, r) in rotations.into_iter().enumerate() {
            s.rotations[i] = r;
        }
        for (i, w) in joint_velocity.into_iter().enumerate() {
            s.joint_velocity[i] = w;
        }
        s.root.rotation = unq(*root_rb.rotation());
        s.root.translation = unv(root_rb.translation());
        s.root_velocity = unv(root_rb.linvel());
        s.root_angular = unv(root_rb.angvel());
    }

    /// Contacts of `env` against the ground, read off the narrow phase.
    fn read_contacts(&mut self, env: usize) {
        let e = &self.envs[env];
        let mut out = Vec::new();
        for (l, _) in self.body.links.iter().enumerate() {
            let rb = &e.world.bodies[e.links[l]];
            for &c in rb.colliders() {
                let Some(pair) = e.world.narrow_phase.contact_pair(c, e.ground) else {
                    continue;
                };
                for manifold in pair.manifolds() {
                    for point in &manifold.points {
                        if point.dist > 0.0 {
                            continue;
                        }
                        // `local_p1` is in the first collider's frame; the manifold's `data`
                        // carries the solved impulse, which is the force this backend can report
                        // and the kinematic one cannot.
                        let world = e.world.colliders[c]
                            .position()
                            .transform_point(point.local_p1);
                        out.push(ContactPoint {
                            link: l,
                            position: unv(world),
                            normal: unv(manifold.data.normal),
                            force: point.data.impulse / e.world.integration_parameters.dt.max(1e-9),
                            depth: -point.dist,
                        });
                    }
                }
            }
        }
        self.contacts[env] = out;
    }

    pub fn config(&self) -> &RapierConfig {
        &self.config
    }
}

impl PhysicsBackend for RapierBackend {
    type Error = PhysicsError;

    /// The answer only this backend can give (`PHY-9`). A constraint solver with a free base can
    /// put the root below a fraction of its rest height and tilt it past an angle, which is what
    /// [`crate::fallen`] looks for -- so a fall rate measured here is a measurement.
    fn fall_reachability(&self) -> FallReachability {
        FallReachability::Reachable
    }

    fn body(&self) -> &Body {
        &self.body
    }

    fn envs(&self) -> usize {
        self.envs.len()
    }

    fn reset(&mut self, env: usize, state: &BodyState) {
        self.states[env] = state.clone();
        self.write_state(env, state);
        self.contacts[env].clear();
        self.poisoned[env] = false;
    }

    fn set_state(&mut self, env: usize, state: &BodyState) {
        self.states[env] = state.clone();
        self.write_state(env, state);
        self.poisoned[env] = false;
    }

    fn state(&self, env: usize) -> &BodyState {
        &self.states[env]
    }

    fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), PhysicsError> {
        if actions.len() != self.envs.len() {
            return Err(PhysicsError::ActionCount {
                expected: self.envs.len(),
                got: actions.len(),
            });
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(PhysicsError::Invalid {
                what: "dt".into(),
                why: "must be finite and positive".into(),
            });
        }
        for (env, action) in actions.iter().enumerate() {
            // Motor targets, in the joint's own frame: the rig's swing/twist decomposition is
            // exactly Rapier's three angular axes, which is why the joint frames were built to
            // make the relative rotation `rotations[i]`.
            let targets: Vec<(usize, mocap_core::math::Quat)> = self
                .actuator_link
                .iter()
                .enumerate()
                .filter_map(|(k, l)| Some(((*l)?, k)))
                .map(|(l, k)| (l, action.target(&self.body, k)))
                .collect();
            {
                let e = &mut self.envs[env];
                for (l, target) in targets {
                    let swing_twist = mocap_rig::limits::decompose(target);
                    let rig_joint = &self.body.rig.joints[self.body.links[l].joint];
                    let posed = self.config.posed_fingers
                        && self.config.actuated
                        && rig_joint.group == mocap_rig::rig::Group::Finger;
                    let Some(id) = e
                        .world
                        .multibody_joints
                        .rigid_body_link(e.links[l])
                        .copied()
                    else {
                        continue;
                    };
                    let Some(mb) = e.world.multibody_joints.get_multibody_mut(id.multibody) else {
                        continue;
                    };
                    let Some(mb_link) = mb.link_mut(id.id) else {
                        continue;
                    };
                    if posed {
                        mb_link.joint.data.set_local_frame1(Pose::from_parts(
                            v(rig_joint.rest_offset),
                            q(rig_joint.rest_local * target),
                        ));
                        continue;
                    }
                    // `decompose` returns [swing x, swing z, twist]; twist is about Y.
                    for (axis, target) in [
                        (JointAxis::AngX, swing_twist[0]),
                        (JointAxis::AngZ, swing_twist[1]),
                        (JointAxis::AngY, swing_twist[2]),
                    ] {
                        if let Some(m) = mb_link.joint.data.motor(axis) {
                            let (stiffness, damping) = (m.stiffness, m.damping);
                            mb_link
                                .joint
                                .data
                                .set_motor(axis, target, 0.0, stiffness, damping);
                        }
                    }
                }
                // The root wrench, for this step only. Rapier keeps a body's user force until it
                // is reset, so it is reset first whatever is applied: a wrench never outlives
                // the step it was set for. The free base is the one link without a parent.
                let wrench = std::mem::take(&mut self.wrench[env]);
                if let Some(root) = self.parent_link.iter().position(Option::is_none)
                    && let Some(rb) = e.world.bodies.get_mut(e.links[root])
                {
                    rb.reset_forces(false);
                    rb.add_force(v(wrench.force), true);
                    rb.add_torque(v(wrench.torque), true);
                }
                e.world.integration_parameters.dt = dt;
                if self.poisoned[env] {
                    return Err(PhysicsError::NotFinite {
                        env,
                        time: self.states[env].time,
                    });
                }
                // A body that blows up goes non-finite *inside* Rapier's step, and Rapier's
                // joint-motor solver then asserts on it (`f32::clamp` with a NaN bound, which
                // panics in release builds too) before the finiteness check below can say so.
                // Found by `align`'s stress run; in the daemon that panic would end the session's
                // processing thread. So the panic becomes the error the check would have
                // returned, and the env is refused until it is rebuilt, because a world that
                // panicked mid-step is not known to be consistent. Rapier's panic message still
                // reaches stderr through the panic hook.
                let world = &mut e.world;
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| world.step())).is_err()
                {
                    self.poisoned[env] = true;
                    return Err(PhysicsError::NotFinite {
                        env,
                        time: self.states[env].time + f64::from(dt),
                    });
                }
            }
            self.read_state(env);
            self.read_contacts(env);
            let s = &mut self.states[env];
            s.time += f64::from(dt);
            if !s.is_finite() {
                return Err(PhysicsError::NotFinite { env, time: s.time });
            }
        }
        Ok(())
    }

    /// Yes: the force and torque are a user force on the root link's rigid body, which the
    /// multibody's dynamics read with gravity (`Multibody::update_dynamics`).
    fn supports_root_wrench(&self) -> bool {
        true
    }

    fn set_root_wrench(&mut self, env: usize, wrench: RootWrench) {
        self.wrench[env] = wrench;
    }

    fn contacts(&self, env: usize) -> &[ContactPoint] {
        &self.contacts[env]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KinematicBackend;

    pub(super) const DT: f32 = 1.0 / 240.0;

    pub(super) fn dropped(body: &Body, height: f32) -> BodyState {
        let mut s = BodyState::rest(body);
        s.root.translation[1] += height;
        s.sync_root(body);
        s
    }

    pub(super) fn still(body: &Body) -> Action {
        Action::rest(body)
    }

    /// `PHY-4`, criterion 1. The two backends are compared where they are supposed to agree:
    /// where a dropped body comes to rest is a question about the lowest collision shape and the
    /// ground plane, not about dynamics.
    #[test]
    fn drop_settle_height_agrees_with_the_kinematic_backend_within_5mm() {
        let body = Body::canonical();
        let mut rapier = RapierBackend::new(body.clone(), 1);
        let mut kinematic = KinematicBackend::new(body.clone(), 1);
        let start = dropped(&body, 0.25);
        rapier.reset(0, &start);
        kinematic.reset(0, &start);
        for _ in 0..1200 {
            rapier.step(&[still(&body)], DT).expect("rapier");
            kinematic.step(&[still(&body)], DT).expect("kinematic");
        }
        let a = crate::grounding::lowest_point(&body, &rapier.state(0).world(&body));
        let b = crate::grounding::lowest_point(&body, &kinematic.state(0).world(&body));
        assert!(
            (a - b).abs() < 5e-3,
            "settled lowest point: rapier {a}, kinematic {b}"
        );
    }

    /// `PHY-4`, criterion 3 -- measured against the **rig's** predicate, not against Rapier's.
    /// Rapier's per-axis ranges are a superset of the cone-plus-twist set (module docs), so
    /// trusting the solver's own constraint would be testing the approximation rather than the
    /// thing the rig requires.
    #[test]
    fn joint_limits_are_never_exceeded_by_the_rigs_own_predicate() {
        let body = Body::canonical();
        let mut backend = RapierBackend::new(body.clone(), 1);
        backend.reset(0, &dropped(&body, 0.1));
        for _ in 0..600 {
            backend.step(&[still(&body)], DT).expect("step");
            for a in &body.joints {
                let r = backend.state(0).rotations[a.joint];
                let limits = body.rig.joints[a.joint].hard;
                let projected = limits.project(r);
                let gap = (projected * r.inverse())
                    .normalized()
                    .canonical()
                    .to_rotation_vector();
                let err = mocap_core::math::length(gap);
                assert!(
                    err < 1e-2,
                    "joint {} left its legal set by {err} rad",
                    body.rig.joints[a.joint].name
                );
            }
        }
    }

    /// `PHY-4`, criterion 4, as [DEC-24] relaxed it: agreement within a **stated** tolerance
    /// rather than bit-identity. The number, the quantity and the step count are
    /// [`REPEAT_TOLERANCE_M`], the root translation, and [`REPEAT_STEPS`] -- a tolerance that
    /// names none of the three is not a test, which is why they are constants.
    /// Energy is conserved to within 1 % with gravity off -- the plan's fourth criterion, and the
    /// one that checks the *solver* rather than the model.
    ///
    /// Everything that is allowed to remove energy is switched off: gravity, joint damping and the
    /// motors. What is left is a free-floating articulated chain under no external force, where
    /// conservation is exact in theory and limited only by the integrator and the constraint
    /// solver. The ground is left in place but the body is started 50 m above it, far enough that
    /// no contact occurs over the episode.
    ///
    /// Armature stays on. It is part of the generalized mass matrix, so it changes *how much*
    /// energy the chain has, not whether that energy is conserved -- and without it the system is
    /// not integrable at all (see [`RapierConfig::armature`]).
    /// A state written in comes back out, velocities included.
    ///
    /// This exists because two separate pieces of this backend wrote state the obvious way and
    /// were silently ignored -- `set_position` and then `set_linvel` on a multibody link, both
    /// overwritten from the generalized coordinates. The second survived a passing drop test,
    /// a passing limits test and a passing repeat test, because every one of them starts from
    /// rest, where a discarded velocity of zero is indistinguishable from a kept one.
    #[test]
    fn a_state_written_in_comes_back_out_velocities_and_all() {
        let body = Body::canonical();
        let mut b = RapierBackend::new(body.clone(), 1);
        let mut want = dropped(&body, 1.5);
        want.root_velocity = [0.3, -1.1, 0.6];
        want.root_angular = [0.2, 0.9, -0.4];
        b.set_state(0, &want);

        let got = b.state(0);
        for k in 0..3 {
            assert!(
                (got.root.translation[k] - want.root.translation[k]).abs() < 1e-5,
                "root translation [{k}]: wanted {:?}, got {:?}",
                want.root.translation,
                got.root.translation
            );
            assert!(
                (got.root_velocity[k] - want.root_velocity[k]).abs() < 1e-4,
                "root velocity: wanted {:?}, got {:?}",
                want.root_velocity,
                got.root_velocity
            );
            assert!(
                (got.root_angular[k] - want.root_angular[k]).abs() < 1e-4,
                "root angular: wanted {:?}, got {:?}",
                want.root_angular,
                got.root_angular
            );
        }
        for (i, (a, e)) in got.rotations.iter().zip(&want.rotations).enumerate() {
            assert!(
                a.angle_to(*e).abs() < 1e-4,
                "joint {} came back {:.5} rad away",
                body.rig.joints[i].name,
                a.angle_to(*e)
            );
        }
    }

    #[test]
    fn energy_is_conserved_within_one_percent_when_gravity_is_off() {
        let body = Body::canonical();
        let config = RapierConfig {
            gravity: [0.0; 3],
            joint_damping: 0.0,
            actuated: false,
            ..RapierConfig::default()
        };
        let mut b = RapierBackend::with_config(body.clone(), 1, config);
        let mut start = dropped(&body, 50.0);
        // A push and a spin, so both terms of the energy are non-trivial and the joints are
        // worked rather than merely carried.
        start.root_velocity = [0.7, 0.0, -0.4];
        start.root_angular = [0.0, 1.2, 0.0];
        b.reset(0, &start);

        let energy = |b: &RapierBackend| -> f32 {
            b.envs[0]
                .links
                .iter()
                .map(|h| b.envs[0].world.bodies[*h].kinetic_energy())
                .sum()
        };

        b.step(&[still(&body)], DT).expect("first step");
        let first = energy(&b);
        assert!(
            first > 1.0,
            "the test must start with energy to conserve: {first}"
        );
        for _ in 0..REPEAT_STEPS {
            b.step(&[still(&body)], DT).expect("step");
        }
        let last = energy(&b);
        let drift = (last - first).abs() / first;
        assert!(
            drift < 0.01,
            "kinetic energy went {first} -> {last} over {REPEAT_STEPS} steps, \
             a drift of {:.3} %",
            drift * 100.0
        );
    }

    #[test]
    fn repeat_runs_agree_within_the_stated_tolerance() {
        let body = Body::canonical();
        let run = || {
            let mut b = RapierBackend::new(body.clone(), 1);
            b.reset(0, &dropped(&body, 0.2));
            for _ in 0..REPEAT_STEPS {
                b.step(&[still(&body)], DT).expect("step");
            }
            b.state(0).clone()
        };
        let (x, y) = (run(), run());
        for k in 0..3 {
            let d = (x.root.translation[k] - y.root.translation[k]).abs();
            assert!(
                d <= REPEAT_TOLERANCE_M,
                "root[{k}] differed by {d} m over {REPEAT_STEPS} steps, \
                 tolerance {REPEAT_TOLERANCE_M}"
            );
        }
        // The joints are the quantity that actually moves, and asserting only the root would
        // pass on a backend that had diverged everywhere else.
        for (i, (a, b)) in x.rotations.iter().zip(&y.rotations).enumerate() {
            let d = a.angle_to(*b).abs();
            assert!(
                d <= REPEAT_TOLERANCE_RAD,
                "joint {} differed by {d} rad over {REPEAT_STEPS} steps, \
                 tolerance {REPEAT_TOLERANCE_RAD}",
                body.rig.joints[i].name
            );
        }
    }

    /// `PHY-9`: the one thing no other backend in this workspace can say. Until this existed,
    /// `Evaluation::fall_rate` was `NotMeasurable` everywhere and a zero could not be told from
    /// a good result (defect **D9**).
    #[test]
    fn this_backend_declares_that_a_fall_is_reachable_in_it() {
        let backend = RapierBackend::new(Body::canonical(), 1);
        assert_eq!(backend.fall_reachability(), FallReachability::Reachable);
        assert!(backend.fall_reachability().is_reachable());
    }

    #[test]
    fn a_misshaped_action_batch_is_rejected() {
        let body = Body::canonical();
        let mut backend = RapierBackend::new(body.clone(), 2);
        let err = backend
            .step(&[still(&body)], DT)
            .expect_err("one action, two envs");
        assert!(matches!(
            err,
            PhysicsError::ActionCount {
                expected: 2,
                got: 1
            }
        ));
    }

    /// `align`'s stress run found it: a body that blows up goes non-finite inside Rapier's
    /// step, and Rapier's joint-motor solver asserts on the NaN (in release builds too), so the
    /// finiteness check after the step never ran and the caller got a panic. A non-finite wrench
    /// does the same deterministically. It is now the error the check names, and the env is
    /// refused until it is rebuilt, because a world that panicked is not known to be consistent.
    #[test]
    fn a_step_that_goes_non_finite_is_an_error_and_not_a_panic() {
        let body = Body::canonical();
        let mut b = RapierBackend::new(body.clone(), 1);
        let action = Action::rest(&body);
        b.set_root_wrench(
            0,
            RootWrench {
                force: [f32::NAN; 3],
                torque: [f32::NAN; 3],
            },
        );
        let first = b.step(std::slice::from_ref(&action), 1.0 / 240.0);
        assert!(
            matches!(first, Err(PhysicsError::NotFinite { env: 0, .. })),
            "{first:?}"
        );
        // Refused until rebuilt, even with a finite wrench...
        let again = b.step(std::slice::from_ref(&action), 1.0 / 240.0);
        assert!(
            matches!(again, Err(PhysicsError::NotFinite { .. })),
            "{again:?}"
        );
        // ...and stepping normally once it is.
        b.reset(0, &BodyState::rest(&body));
        b.step(std::slice::from_ref(&action), 1.0 / 240.0)
            .expect("a rebuilt env steps");
        assert!(b.state(0).is_finite());
    }

    fn multibody_dofs(b: &RapierBackend) -> usize {
        let e = &b.envs[0];
        let id = e
            .world
            .multibody_joints
            .rigid_body_link(e.links[0])
            .copied();
        let id = id.expect("the root is a multibody link");
        e.world
            .multibody_joints
            .get_multibody(id.multibody)
            .expect("built")
            .ndofs()
    }

    /// `PHY-13`: posed fingers leave the multibody's degrees of freedom — 90 of its 159 — and
    /// keep every link and collider, so a hand still collides and bears load (`DEC-38`,
    /// `DEC-12`). The speed this buys is measured, in release, by `align`'s
    /// `one_second_of_alignment_takes_under_a_second_on_a_solver`.
    #[test]
    fn posed_fingers_leave_the_multibody_and_keep_their_colliders() {
        let body = Body::canonical();
        let posed = RapierBackend::new(body.clone(), 1);
        let articulated = RapierBackend::with_config(
            body.clone(),
            1,
            RapierConfig {
                posed_fingers: false,
                ..RapierConfig::default()
            },
        );
        assert_eq!(multibody_dofs(&articulated), 159);
        assert_eq!(multibody_dofs(&posed), 69);
        let e = &posed.envs[0];
        let fingers = body
            .links
            .iter()
            .enumerate()
            .filter(|(_, l)| body.rig.joints[l.joint].group == mocap_rig::rig::Group::Finger);
        let mut n = 0;
        for (l, link) in fingers {
            let rb = &e.world.bodies[e.links[l]];
            assert!(
                !rb.colliders().is_empty(),
                "{} lost its collider",
                body.rig.joints[link.joint].name
            );
            n += 1;
        }
        assert_eq!(n, 30, "fifteen phalanges a hand");
    }

    /// A posed finger takes the action's target on the step it is given, where a motor would
    /// still be on its way: the retargeted pose is what drives the fingers (`DEC-38`).
    #[test]
    fn a_posed_finger_takes_its_target_on_the_step() {
        let body = Body::canonical();
        let mut b = RapierBackend::new(body.clone(), 1);
        let mut pose = mocap_rig::kinematics::rest_pose(&body.rig);
        let curl = mocap_core::math::Quat::from_rotation_vector([0.6, 0.0, 0.0]);
        let fingers: Vec<usize> = (0..body.rig.len())
            .filter(|&j| body.rig.joints[j].group == mocap_rig::rig::Group::Finger)
            .collect();
        for &j in &fingers {
            pose.rotations[j] = body.rig.joints[j].hard.clamp(curl);
        }
        let action = Action::from_pose(&body, &pose);
        b.step(std::slice::from_ref(&action), DT).expect("step");
        for &j in &fingers {
            let off = b.state(0).rotations[j].angle_to(pose.rotations[j]);
            assert!(
                off < 1e-3,
                "{}: {off} rad from its target",
                body.rig.joints[j].name
            );
        }
    }
}

/// Re-measuring the physics metrics against a solver, which is what `PHY-4` was for.
///
/// Most published figures are functions of `(Body, BodyState)` -- penetration depth,
/// self-penetration, limit excess, the support-polygon margin -- so they read the same whatever
/// stepped the state. The claims that *are* a backend's are the contact ones, and those are
/// what these tests re-measure.
///
/// The first thing the solver found was **D13**: the foot had no collision shape where the
/// rig's heel marker is, so a heel the retargeter had planted could not be realised -- and,
/// as the symptom that was first mistaken for the defect, a body dropped from rest with no
/// reference toppled backwards onto its pelvis. `PHY-11` gave the foot a heel at the rig's own
/// marker. [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md) records that the drop is
/// not a scenario this system runs: the simulation refines a reference and never balances from
/// nothing, so the acceptance here is that the solver *resolves the planted heel as a contact*,
/// not that the body stands.
#[cfg(test)]
mod remeasure {
    use super::tests::{DT, dropped, still};
    use super::*;
    use crate::metrics::*;
    use crate::{KinematicBackend, grounding};

    /// `PHY-11`'s acceptance on the solver: handed the grounded rest pose -- a frame whose heels
    /// the rig's own foot solver has planted -- Rapier reports a contact on each foot link
    /// **behind the ankle**, i.e. the heel pad bearing load, where before the only foot contacts
    /// were forefoot corners 78 mm ahead of it. Two steps: the first lets the narrow phase see
    /// the pads, the second reports the solved impulse.
    #[test]
    fn the_solver_resolves_the_planted_heel_as_a_contact() {
        let body = Body::canonical();
        let mut pose = mocap_rig::kinematics::rest_pose(&body.rig);
        grounding::ground(&body, &mut pose, 0.0);
        let start = BodyState::from_pose(&body, &pose);
        let mut r = RapierBackend::new(body.clone(), 1);
        r.reset(0, &start);
        r.step(&[still(&body)], DT).expect("step");
        r.step(&[still(&body)], DT).expect("step");
        let w = r.state(0).world(&body);
        for side in ["l", "r"] {
            let foot = body.rig.index(&format!("foot_{side}")).unwrap();
            let ankle_z = w.heads[foot][2];
            let heel: Vec<&ContactPoint> = r
                .contacts(0)
                .iter()
                .filter(|c| body.links[c.link].joint == foot && c.position[2] < ankle_z)
                .collect();
            assert!(
                !heel.is_empty(),
                "foot_{side}: no contact behind the ankle (z < {ankle_z:.4}); contacts {:?}",
                r.contacts(0)
                    .iter()
                    .map(|c| (
                        body.rig.joints[body.links[c.link].joint].name.as_str(),
                        c.position[2]
                    ))
                    .collect::<Vec<_>>()
            );
            assert!(
                heel.iter().any(|c| c.force > 0.0),
                "the heel contact should bear load: {heel:?}"
            );
        }
    }

    /// The solved normal forces sum to the body's weight one second into a grounded rest pose:
    /// **within 1 %** of 716.13 N (measured 710.87 N, -0.73 %; the first 0.2 s read up to +2 %
    /// while the contacts are still being established and the body decelerated). `KinematicBackend` reports the same ratio by
    /// *construction* -- it divides the weight among its contacts -- so the number is only evidence
    /// on a backend that solves for it. Here it comes out of the constraint solve, as
    /// `point.data.impulse / dt`, and agreeing with the weight is an independent check that the
    /// solve is right.
    #[test]
    fn solved_contact_forces_sum_to_the_body_weight() {
        let body = Body::canonical();
        let mut pose = mocap_rig::kinematics::rest_pose(&body.rig);
        grounding::ground(&body, &mut pose, 0.0);
        let mut r = RapierBackend::new(body.clone(), 1);
        r.reset(0, &BodyState::from_pose(&body, &pose));
        let acts = vec![still(&body)];
        for _ in 0..240 {
            r.step(&acts, DT).expect("step");
        }
        let weight: f32 = body.links.iter().map(|l| l.mass).sum::<f32>() * 9.81;
        let solved: f32 = r.contacts(0).iter().map(|c| c.force).sum();
        assert!(
            (solved - weight).abs() / weight < 1e-2,
            "solved normal force {solved:.2} N against a weight of {weight:.2} N"
        );
    }

    /// The pose-space metrics read the same whichever backend holds the state. Pinned by writing
    /// one state into both backends and reading each metric back through each: a solver cannot
    /// move `penetration_depth`, `self_penetration` or `limit_excess` except by moving the state.
    #[test]
    fn the_pose_space_metrics_do_not_depend_on_the_backend() {
        let body = Body::canonical();
        let pairs = collidable_pairs(&body);
        let mut state = dropped(&body, 0.0);
        state.rotations[body.rig.index("upper_arm_l").unwrap()] =
            mocap_core::math::Quat::from_rotation_vector([0.0, 0.0, -1.1]);
        let mut r = RapierBackend::new(body.clone(), 1);
        let mut k = KinematicBackend::new(body.clone(), 1);
        r.set_state(0, &state);
        k.set_state(0, &state);
        let (a, b) = (r.state(0), k.state(0));
        type Metric<'a> = &'a dyn Fn(&BodyState) -> f32;
        let checks: [(&str, Metric); 3] = [
            ("penetration_depth", &|s| penetration_depth(&body, s, 0.0)),
            ("self_penetration", &|s| self_penetration(&body, s, &pairs)),
            ("limit_excess", &|s| limit_excess(&body, s)),
        ];
        for (name, f) in checks {
            assert!(
                (f(a) - f(b)).abs() < 1e-5,
                "{name}: rapier {} kinematic {}",
                f(a),
                f(b)
            );
        }
    }
}
