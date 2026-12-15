//! The dependency-free backend: ballistic root, first-order PD joints, a ground plane.

use crate::actuator::pd_torque;
use crate::backend::{FallReachability, PhysicsBackend, RootWrench};
use crate::state::{Action, BodyState, ContactPoint};
use crate::{Body, PhysicsError};
use mocap_core::math::{Quat, Vec3, add, length, scale};
use mocap_rig::kinematics::{WorldPose, fk_into};

/// Earth gravity along -Y, m/s^2.
pub const GRAVITY: Vec3 = [0.0, -9.81, 0.0];

/// Tunables of the [`KinematicBackend`]. The defaults are a body standing on the `y = 0`
/// plane under earth gravity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KinematicConfig {
    pub gravity: Vec3,
    /// Height of the ground plane.
    pub ground_y: f32,
    /// Fraction of a joint's commanded speed bled off per second.
    pub joint_damping: f32,
    /// Fraction of the root's linear velocity bled off per second.
    pub linear_damping: f32,
    /// Coulomb friction coefficient of the ground: a contact that stops the body's approach
    /// removes at most `friction` times that normal velocity from its tangential velocity.
    ///
    /// It used to be "the fraction of the tangential velocity a contact removes per step", 0.8,
    /// which at 240 Hz is a contact that never lets go: a body touching the ground could not be
    /// moved sideways by any force, so the alignment's root wrench (`crate::align`) wound up to
    /// **24 times the body weight** chasing a reference sliding at 1 m/s and fell 1.74 m behind
    /// it. Coulomb's law is what `RapierBackend`'s contacts obey, so the two backends now ask
    /// for the same kind of push to slide a planted body.
    pub friction: f32,
    /// Ceiling on a commanded joint speed, rad/s.
    pub max_joint_speed: f32,
    /// Floor under the derivative gain that divides the actuator torque, N m s / rad. Guards
    /// against a joint description with no damping at all.
    pub min_damping: f32,
}

impl Default for KinematicConfig {
    fn default() -> KinematicConfig {
        KinematicConfig {
            gravity: GRAVITY,
            ground_y: 0.0,
            joint_damping: 2.0,
            linear_damping: 0.0,
            friction: 0.8,
            max_joint_speed: 30.0,
            min_damping: 1e-3,
        }
    }
}

/// A behavioural stand-in for a physics engine, and **not a correct multibody solver**.
///
/// What it does: integrates the root ballistically under gravity, drives each joint with a
/// first-order PD law, clamps every joint into its hard limits, and resolves ground contact by
/// lifting the body out of the plane and killing the approach velocity.
///
/// The joint law is first order in the joint angle: the actuator's saturated torque is read as
/// a commanded angular velocity against its own damping, `omega = saturate(kp * error, limit) /
/// kd`, which is the steady state a second-order joint would relax to. A joint therefore
/// approaches its target exponentially with time constant `kd / kp` and never overshoots. No
/// moment of inertia enters, which is exactly the point: there are no dynamics here.
///
/// What it does not do: there is **no articulated-body inertia** and **no constraint solver**.
/// Joints do not react on their parents, a limb's mass does not move the root, contact forces
/// are not solved — the reported force is each contact's share of the body weight — and
/// nothing about momentum or energy is conserved. Its results are therefore not physics: they
/// are a repeatable, dependency-free approximation of how a body under PD control behaves,
/// good enough to exercise the [`PhysicsBackend`] seam, the action box, the contact plumbing
/// and the metrics in CI, and to serve as the oracle the Rapier backend is checked against
/// (SPEC.md, "Simulation backends"). Any claim about dynamics must come from Rapier, not here.
///
/// It is deterministic: the same states and actions give bit-identical results.
#[derive(Clone, Debug)]
pub struct KinematicBackend {
    body: Body,
    config: KinematicConfig,
    states: Vec<BodyState>,
    contacts: Vec<Vec<ContactPoint>>,
    /// Mean moment of inertia of the link each actuated joint drives, kg m^2.
    inertia: Vec<f32>,
    scratch: WorldPose,
    /// The root wrench each env carries through its next step ([`PhysicsBackend::set_root_wrench`]).
    wrench: Vec<RootWrench>,
    /// Mean principal moment of the whole body about its centre of mass at rest, kg m^2: what
    /// a root torque is divided by. Scalar, because this backend has no inertia tensor anywhere
    /// else and a root torque here is an approximation of one, not dynamics.
    body_inertia: f32,
}

impl KinematicBackend {
    pub fn new(body: Body, envs: usize) -> KinematicBackend {
        KinematicBackend::with_config(body, envs, KinematicConfig::default())
    }

    pub fn with_config(body: Body, envs: usize, config: KinematicConfig) -> KinematicBackend {
        let envs = envs.max(1);
        let rest = BodyState::rest(&body);
        let inertia = body
            .joints
            .iter()
            .map(|a| {
                let l = body
                    .link_of_joint(a.joint)
                    .expect("every actuated joint owns a link");
                (l.inertia[0] + l.inertia[1] + l.inertia[2]) / 3.0
            })
            .collect();
        let scratch = WorldPose::new(body.rig.len());
        let mp = body.mass_properties(&BodyState::rest(&body).world(&body));
        let body_inertia = ((mp.inertia[0] + mp.inertia[1] + mp.inertia[2]) / 3.0).max(1e-6);
        KinematicBackend {
            wrench: vec![RootWrench::default(); envs],
            body_inertia,
            body,
            config,
            states: vec![rest; envs],
            contacts: vec![Vec::new(); envs],
            inertia,
            scratch,
        }
    }

    /// Mean moment of inertia of the link each actuated joint drives, in the order of
    /// [`Body::joints`]. The joint law does not use it — it is here because an energy or
    /// momentum estimate over a state needs it and nothing else exposes it per joint.
    pub fn joint_inertia(&self) -> &[f32] {
        &self.inertia
    }

    pub fn config(&self) -> &KinematicConfig {
        &self.config
    }

    pub fn set_config(&mut self, config: KinematicConfig) {
        self.config = config;
    }

    fn step_env(&mut self, env: usize, action: &Action, dt: f32) -> Result<(), PhysicsError> {
        let cfg = self.config;
        let joint_keep = (1.0 - cfg.joint_damping * dt).clamp(0.0, 1.0);

        // Joints: a first-order PD law. A joint already on its target is left untouched, bit
        // for bit, rather than taken through a rotation of zero and a limit clamp.
        for (k, a) in self.body.joints.iter().enumerate() {
            let s = &mut self.states[env];
            let current = s.rotations[a.joint];
            let target = action.target(&self.body, k);
            // Proportional only: the damping term is what the torque is divided by below, so
            // feeding the commanded velocity back into it would make the joint oscillate.
            let torque = pd_torque(current, [0.0; 3], target, a.kp, 0.0, a.torque_limit);
            let mut omega = scale(torque, 1.0 / a.kd.max(cfg.min_damping));
            let speed = length(omega);
            if speed > cfg.max_joint_speed {
                omega = scale(omega, cfg.max_joint_speed / speed);
            }
            omega = scale(omega, joint_keep);
            s.joint_velocity[a.joint] = omega;
            if omega == [0.0; 3] {
                continue;
            }
            let next = (Quat::from_rotation_vector(scale(omega, dt)) * current).normalized();
            s.rotations[a.joint] = self.body.rig.joints[a.joint].hard.clamp(next);
        }

        // Root: ballistic, plus the root wrench when one is set. The position step is exact for
        // a constant acceleration, so free fall follows 1/2 g t^2 rather than drifting by
        // 1/2 g dt t.
        {
            let wrench = std::mem::take(&mut self.wrench[env]);
            let accel = add(cfg.gravity, scale(wrench.force, 1.0 / self.body.total_mass));
            let s = &mut self.states[env];
            let v = s.root_velocity;
            s.root.translation = add(
                add(s.root.translation, scale(v, dt)),
                scale(accel, 0.5 * dt * dt),
            );
            s.root_velocity = add(v, scale(accel, dt));
            if wrench.torque != [0.0; 3] {
                s.root_angular = add(s.root_angular, scale(wrench.torque, dt / self.body_inertia));
            }
            if cfg.linear_damping > 0.0 {
                let keep = (1.0 - cfg.linear_damping * dt).clamp(0.0, 1.0);
                s.root_velocity = scale(s.root_velocity, keep);
            }
            if s.root_angular != [0.0; 3] {
                let spin = Quat::from_rotation_vector(scale(s.root_angular, dt));
                let world = spin * s.root.rotation;
                s.set_root_world(&self.body, world);
            }
            s.time += f64::from(dt);
            if !s.is_finite() {
                return Err(PhysicsError::NotFinite { env, time: s.time });
            }
        }

        self.resolve_ground(env);
        Ok(())
    }

    /// Ground contact: ground the body through [`crate::grounding`] — lift it by exactly the
    /// offset that puts its lowest collision shape on the plane, when that offset is a lift at
    /// all — and stop it approaching. Inelastic, with no restitution and no solver.
    fn resolve_ground(&mut self, env: usize) {
        let cfg = self.config;
        let pose = self.states[env].to_pose(&self.body);
        fk_into(&self.body.rig, &pose, &mut self.scratch);

        // One definition of how deep the body is in the plane: `grounding`'s, clamped at zero,
        // which is the lift that grounds it (`grounding`, DEC-1).
        let deepest =
            crate::grounding::ground_offset_world(&self.body, &self.scratch, cfg.ground_y).max(0.0);

        let contacts = &mut self.contacts[env];
        contacts.clear();
        for (link, l) in self.body.links.iter().enumerate() {
            for (c, r) in l.contact_spheres() {
                let p = self.scratch.point(l.joint, c);
                let depth = cfg.ground_y + r - p[1];
                if depth > -1e-3 {
                    contacts.push(ContactPoint {
                        link,
                        position: [p[0], p[1] - r, p[2]],
                        normal: [0.0, 1.0, 0.0],
                        force: 0.0,
                        depth,
                    });
                }
            }
        }
        if contacts.is_empty() {
            return;
        }

        let s = &mut self.states[env];
        if deepest > 0.0 {
            s.root.translation[1] += deepest;
            let approach = (-s.root_velocity[1]).max(0.0);
            if s.root_velocity[1] < 0.0 {
                s.root_velocity[1] = 0.0;
            }
            // Coulomb: the tangential impulse is bounded by `friction` times the normal one.
            let speed = length([s.root_velocity[0], 0.0, s.root_velocity[2]]);
            if speed > 0.0 {
                let keep = (speed - cfg.friction.max(0.0) * approach).max(0.0) / speed;
                s.root_velocity[0] *= keep;
                s.root_velocity[2] *= keep;
            }
        }

        // The lift was a pure translation, so every contact moves with it. Drop the points the
        // lift took clear of the plane and share the body weight over the ones left touching.
        for c in contacts.iter_mut() {
            c.position[1] += deepest;
            c.depth -= deepest;
        }
        contacts.retain(|c| c.depth > -1e-3);
        let share = self.body.total_mass * length(cfg.gravity) / contacts.len().max(1) as f32;
        for c in contacts.iter_mut() {
            c.depth = c.depth.max(0.0);
            c.force = share;
        }
    }
}

/// Why [`KinematicBackend`] answers that a fall is unreachable in it (`PHY-9`, D9).
///
/// Carried verbatim into every report that would otherwise have printed a fall rate of zero.
/// It is a statement about this backend's contact resolution and its free base, not about any
/// policy: see [`KinematicBackend`]'s own documentation for both halves.
pub const KINEMATIC_CANNOT_FALL: &str = "KinematicBackend resolves ground contact by lifting \
     the whole body out of the plane and nothing in it rotates the free base, so neither of \
     FallOptions' criteria is reachable (D9, PHY-4)";

impl PhysicsBackend for KinematicBackend {
    type Error = PhysicsError;

    /// Never: this backend lifts the whole body out of the ground plane, so the root cannot
    /// sink however the legs fold, and nothing in it rotates the free base, so the root cannot
    /// tilt. Both of [`crate::FallOptions`]' criteria are therefore out of reach and a count
    /// of falls here would be a structural zero (D9). The Rapier backend will answer
    /// [`FallReachability::Reachable`] when it exists (`PHY-4`).
    fn fall_reachability(&self) -> FallReachability {
        FallReachability::Unreachable(KINEMATIC_CANNOT_FALL)
    }

    fn body(&self) -> &Body {
        &self.body
    }

    fn envs(&self) -> usize {
        self.states.len()
    }

    fn reset(&mut self, env: usize, state: &BodyState) {
        self.set_state(env, state);
        self.contacts[env].clear();
    }

    fn set_state(&mut self, env: usize, state: &BodyState) {
        self.states[env] = state.clone();
        let n = self.body.rig.len();
        self.states[env].rotations.resize(n, Quat::IDENTITY);
        self.states[env].joint_velocity.resize(n, [0.0; 3]);
    }

    fn state(&self, env: usize) -> &BodyState {
        &self.states[env]
    }

    fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), PhysicsError> {
        if actions.len() != self.states.len() {
            return Err(PhysicsError::ActionCount {
                expected: self.states.len(),
                got: actions.len(),
            });
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(PhysicsError::Invalid {
                what: "dt".into(),
                why: "must be finite and positive".into(),
            });
        }
        let want = self.body.joints.len();
        for (env, a) in actions.iter().enumerate() {
            if a.len() != want {
                return Err(PhysicsError::ActionWidth {
                    env,
                    expected: want,
                    got: a.len(),
                });
            }
        }
        for (env, action) in actions.iter().enumerate() {
            self.step_env(env, action, dt)?;
        }
        Ok(())
    }

    /// Yes, as a stand-in like everything else here: the force accelerates the root by `F / M`
    /// and the torque spins it by `τ / I` with `I` one scalar for the whole body.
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
    use crate::metrics::penetration_depth;
    use mocap_core::math::distance;
    use mocap_rig::kinematics::rest_pose;

    const DT: f32 = 1.0 / 240.0;

    /// The rest pose lifted so the whole body starts clear of the ground.
    fn dropped(body: &Body, height: f32) -> BodyState {
        let mut p = rest_pose(&body.rig);
        p.root_position[1] += height;
        BodyState::from_pose(body, &p)
    }

    fn still(backend: &KinematicBackend) -> Vec<Action> {
        (0..backend.envs())
            .map(|e| Action::from_state(backend.body(), backend.state(e)))
            .collect()
    }

    #[test]
    fn free_fall_follows_half_g_t_squared() {
        let body = Body::canonical();
        let mut b = KinematicBackend::new(body.clone(), 1);
        let start = dropped(&body, 100.0);
        b.reset(0, &start);
        let actions = vec![Action::rest(&body)];
        let steps = 240;
        for _ in 0..steps {
            b.step(&actions, DT).expect("steps");
        }
        let t = DT * steps as f32;
        let want = start.root.translation[1] + 0.5 * GRAVITY[1] * t * t;
        let got = b.state(0).root.translation[1];
        assert!((got - want).abs() < 1e-3, "{got} vs {want}");
        assert!((b.state(0).time - f64::from(DT) * f64::from(steps)).abs() < 1e-9);
        assert!((b.state(0).root_velocity[1] - GRAVITY[1] * t).abs() < 1e-3);
    }

    #[test]
    fn a_settled_body_neither_sinks_nor_drifts() {
        let body = Body::canonical();
        let mut b = KinematicBackend::new(body.clone(), 1);
        b.reset(0, &dropped(&body, 0.3));
        let actions = vec![Action::rest(&body)];
        // Fall and settle.
        for _ in 0..240 {
            b.step(&actions, DT).expect("steps");
        }
        assert!(
            !b.contacts(0).is_empty(),
            "the body never reached the ground"
        );
        // It must be standing on its feet, not resting on a hip: a settle test that landed on
        // the wrong link would say nothing about the one that matters.
        assert!(
            b.contacts(0).iter().all(|c| {
                let n = &body.rig.joints[body.links[c.link].joint].name;
                n.starts_with("foot_") || n.starts_with("toe_")
            }),
            "{:?}",
            b.contacts(0)
                .iter()
                .map(|c| &body.rig.joints[body.links[c.link].joint].name)
                .collect::<Vec<_>>()
        );
        let settled = b.state(0).root.translation;
        for _ in 0..480 {
            b.step(&actions, DT).expect("steps");
            let p = penetration_depth(&body, b.state(0), b.config().ground_y);
            assert!(p.abs() < 1e-3, "penetration {p}");
        }
        let drift = distance(settled, b.state(0).root.translation);
        assert!(drift < 1e-3, "drift {drift}");
    }

    #[test]
    fn a_target_equal_to_the_current_rotation_moves_no_joint_at_all() {
        let body = Body::canonical();
        let mut b = KinematicBackend::new(body.clone(), 1);
        let start = dropped(&body, 100.0);
        b.reset(0, &start);
        let actions = still(&b);
        for _ in 0..10 {
            b.step(&actions, DT).expect("steps");
        }
        let s = b.state(0);
        for (i, j) in body.rig.joints.iter().enumerate() {
            assert_eq!(s.rotations[i].0, start.rotations[i].0, "{}", j.name);
            assert_eq!(s.joint_velocity[i], [0.0; 3], "{}", j.name);
        }
    }

    #[test]
    fn two_runs_are_bit_identical() {
        let body = Body::canonical();
        let run = || {
            let mut b = KinematicBackend::new(body.clone(), 1);
            b.reset(0, &dropped(&body, 0.4));
            let mut a = Action::rest(&body);
            for (k, t) in a.0.iter_mut().enumerate() {
                let v = (k % 7) as f32 / 7.0 - 0.5;
                *t = [v, -v, 0.5 * v];
            }
            let actions = vec![a];
            for _ in 0..300 {
                b.step(&actions, DT).expect("steps");
            }
            (b.state(0).clone(), b.contacts(0).to_vec())
        };
        let (a, ca) = run();
        let (c, cc) = run();
        assert_eq!(a, c);
        assert_eq!(ca, cc);
    }

    #[test]
    fn total_energy_does_not_increase_without_gravity_or_damping() {
        let body = Body::canonical();
        let config = KinematicConfig {
            gravity: [0.0; 3],
            joint_damping: 0.0,
            linear_damping: 0.0,
            ..KinematicConfig::default()
        };
        let mut b = KinematicBackend::with_config(body.clone(), 1, config);
        let mut start = dropped(&body, 50.0);
        start.root_velocity = [0.3, 0.1, -0.2];
        b.reset(0, &start);
        let actions = still(&b);
        // A proxy, not the body's true energy: the backend has no articulated-body inertia,
        // so this only shows that stepping never *injects* energy.
        let energy = |b: &KinematicBackend| {
            let s = b.state(0);
            let v = s.root_velocity;
            let mut e = 0.5 * body.total_mass * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            for (k, a) in body.joints.iter().enumerate() {
                let w = s.joint_velocity[a.joint];
                e += 0.5 * b.joint_inertia()[k] * (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            }
            e
        };
        let mut previous = energy(&b);
        for _ in 0..240 {
            b.step(&actions, DT).expect("steps");
            let now = energy(&b);
            assert!(now <= previous + 1e-6, "{previous} -> {now}");
            previous = now;
        }
    }

    #[test]
    fn a_joint_driven_to_a_target_arrives_and_stays_inside_its_limits() {
        let body = Body::canonical();
        let mut b = KinematicBackend::new(body.clone(), 1);
        b.reset(0, &dropped(&body, 100.0));
        let elbow = body
            .joints
            .iter()
            .position(|a| body.rig.joints[a.joint].name == "forearm_l")
            .expect("the left forearm is actuated");
        let mut a = Action::rest(&body);
        a.0[elbow] = [1.0, 0.0, 0.0];
        let actions = vec![a.clone()];
        for _ in 0..480 {
            b.step(&actions, DT).expect("steps");
        }
        let joint = body.joints[elbow].joint;
        let got = b.state(0).rotations[joint];
        assert!(
            got.angle_to(a.target(&body, elbow)) < 1e-2,
            "{} off by {}",
            body.rig.joints[joint].name,
            got.angle_to(a.target(&body, elbow)),
        );
        for (i, j) in body.rig.joints.iter().enumerate() {
            assert!(j.hard.excess(b.state(0).rotations[i]) < 2e-3, "{}", j.name);
        }
    }

    #[test]
    fn every_environment_steps_on_its_own_action() {
        let body = Body::canonical();
        let mut b = KinematicBackend::new(body.clone(), 3);
        for e in 0..3 {
            b.reset(e, &dropped(&body, 1.0 + e as f32));
        }
        let actions = vec![Action::rest(&body); 3];
        b.step(&actions, DT).expect("steps");
        assert!(b.state(0).root.translation[1] < b.state(1).root.translation[1]);
        assert!(b.state(1).root.translation[1] < b.state(2).root.translation[1]);
    }

    #[test]
    fn a_misshaped_action_batch_is_rejected() {
        let body = Body::canonical();
        let mut b = KinematicBackend::new(body.clone(), 2);
        assert!(matches!(
            b.step(&[Action::rest(&body)], DT),
            Err(PhysicsError::ActionCount {
                expected: 2,
                got: 1
            })
        ));
        let short = vec![Action(vec![[0.0; 3]; 2]), Action::rest(&body)];
        assert!(matches!(
            b.step(&short, DT),
            Err(PhysicsError::ActionWidth { env: 0, .. })
        ));
        assert!(matches!(
            b.step(&vec![Action::rest(&body); 2], 0.0),
            Err(PhysicsError::Invalid { .. })
        ));
    }

    #[test]
    fn a_backend_is_reachable_through_a_trait_object() {
        let mut b = KinematicBackend::new(Body::canonical(), 2);
        let dynamic: &mut dyn PhysicsBackend<Error = PhysicsError> = &mut b;
        assert_eq!(dynamic.envs(), 2);
        let actions = vec![Action::rest(dynamic.body()), Action::rest(dynamic.body())];
        dynamic.step(&actions, DT).expect("steps");
        assert!(dynamic.state(1).time > 0.0);
    }

    #[test]
    fn contacts_report_the_ground_normal_and_share_the_body_weight() {
        let body = Body::canonical();
        let mut b = KinematicBackend::new(body.clone(), 1);
        b.reset(0, &dropped(&body, 0.2));
        let actions = vec![Action::rest(&body)];
        for _ in 0..240 {
            b.step(&actions, DT).expect("steps");
        }
        let c = b.contacts(0);
        assert!(!c.is_empty());
        let total: f32 = c.iter().map(|c| c.force).sum();
        assert!((total - body.total_mass * 9.81).abs() < 1.0, "{total}");
        for p in c {
            assert_eq!(p.normal, [0.0, 1.0, 0.0]);
            assert!(p.depth >= 0.0 && p.depth < 1e-3);
            assert!(p.link < body.links.len());
        }
    }

    /// `PHY-9`: the declaration is the backend's own, and it is a *no*. The two sentences it
    /// gives as the reason are the two properties the tests above establish — the body is
    /// lifted out of the plane rather than sinking into it, and the free base is never
    /// rotated — so this starts failing the day either stops being true.
    #[test]
    fn this_backend_declares_that_a_fall_is_unreachable_in_it() {
        let b = KinematicBackend::new(Body::canonical(), 1);
        assert_eq!(
            b.fall_reachability(),
            FallReachability::Unreachable(KINEMATIC_CANNOT_FALL)
        );
        assert!(!b.fall_reachability().is_reachable());
        // Not the trait's default: this backend answers for itself, with its own reason.
        assert_ne!(
            b.fall_reachability(),
            FallReachability::Unreachable(crate::backend::UNDECLARED_FALL_REACHABILITY)
        );
    }
}
