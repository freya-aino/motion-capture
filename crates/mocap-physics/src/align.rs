//! Physics alignment: the refinement layer [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md)
//! defines.
//!
//! Canonical Motion from the solve is the **reference**. The [`Aligner`] plays it on the
//! Physical Body under a [`PhysicsBackend`] and returns what the body did, which is the
//! reference made physically believable: it cannot sink into the floor, it lands when the
//! reference floats, and its accelerations are the ones the body's actuators and contacts can
//! produce. The simulation never originates motion and never runs without a reference.
//!
//! # What drives the body
//!
//! - **The joints** get the *oracle* action: every PD target is the reference frame's own local
//!   rotation ([`Action::from_pose`]). That is the stand-in for a trained policy (`RL-11`); a
//!   policy replaces it here and nothing else changes.
//! - **The root** gets a residual wrench ([`RootWrench`]), a critically damped PD pull on the
//!   pelvis toward the reference's root position and orientation, with the reference's own
//!   velocity fed forward. Without it a body under the oracle action falls within a second on a
//!   solver, because nothing in it balances — and [DEC-41](../../../docs/adr/dec-41-physics-refines-motion.md)
//!   rules out asking it to. With it, the body follows the reference while contacts, gravity and
//!   joint limits shape *how*.
//!
//! **The wrench is the honest part.** It is help the body did not give itself, so every frame
//! reports it ([`AlignReport::assist_force`], as a fraction of body weight). A reference the
//! body could perform unaided needs little; a floating reference needs its whole weight held up;
//! a pelvis sliding with no steps under it needs a horizontal push. The number is how far the
//! reference is from physically plausible, measured rather than asserted.
//!
//! # When the body diverges
//!
//! A reference can ask for what the body cannot follow: a tracker glitch, a teleport, joints
//! jumping faster than any motor. A body that ends a substep more than
//! [`AlignOptions::max_root_error`] from the reference, or that the backend refuses to step
//! further, has **diverged**. The frame stops stepping, the body restarts on the reference, and
//! the report says so ([`AlignReport::diverged`]). [`Aligner::align`] therefore cannot fail: the
//! refinement layer hands a frame it cannot refine through rather than losing it, or a take.
//!
//! # Units and frames
//!
//! The body is built **at the reference rig's own height** ([`body_for`]), so a pose maps onto
//! it one to one. `Body::canonical()` is not that body: it rescales the 1.963 m Rigify
//! meta-rig to the 1.741 m reference subject, and a canonical pose fed to it puts the pelvis
//! 11 cm out of place. The reference is grounded once, on its first frame, through
//! [`crate::grounding`] (DEC-1), and that one offset is kept for the rest of the track, so a
//! jump stays a jump rather than being grounded frame by frame. The aligned pose is in that
//! grounded frame.
//!
//! # Causality
//!
//! A frame's result reads that frame and the one before it, never a later one, so the stage is
//! causal and is legal in Live as well as Transfer ([modes](../../../docs/modes.md)).

use crate::backend::{PhysicsBackend, RootWrench};
use crate::body::rig_height;
use crate::desc::{BodyDesc, Subject};
use crate::state::{Action, BodyState};
use crate::{Body, PhysicsError};
use mocap_core::math::{Quat, Vec3, add, length, lerp, scale, sub};
use mocap_core::pose::Pose;
use mocap_rig::rig::Rig;

/// The Physical Body for poses on `rig`: the shipped description, built at the rig's own
/// standing height so that a pose on `rig` is a pose on the body without rescaling.
///
/// Mass stays the reference subject's 73 kg: the table is de Leva's and has no answer for how
/// mass scales with height, and the residual wrench is reported as a fraction of the weight
/// either way.
pub fn body_for(rig: &Rig) -> Result<Body, PhysicsError> {
    let subject = Subject {
        height_m: rig_height(rig),
        ..Subject::default()
    };
    Body::build(rig, &BodyDesc::canonical(), &subject)
}

/// Tunables of the alignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlignOptions {
    /// Simulation rate, Hz. Every reference frame is stepped in as many substeps as fit.
    pub sim_hz: f32,
    /// Natural frequency of the root wrench, Hz. Higher follows the reference more tightly
    /// and lets physics change it less.
    pub root_hz: f32,
    /// Damping ratio of the root wrench; 1 is critical.
    pub root_damping: f32,
    pub ground_y: f32,
    /// A gap between frames longer than this, seconds, restarts the body on the reference
    /// rather than integrating across it: the track was lost, or a new take began.
    pub max_frame_gap: f32,
    /// How far, in metres, the aligned pelvis may end a frame from the reference's before the
    /// body is judged to have diverged and is restarted on the reference. A body this far off is
    /// no longer a refinement of the motion, and the solver may not bring it back (`PHY-12`'s
    /// stress run found a Rapier body that, once blown up, stayed 2.7 m away for good).
    pub max_root_error: f32,
}

impl Default for AlignOptions {
    fn default() -> AlignOptions {
        AlignOptions {
            sim_hz: 240.0,
            root_hz: 2.0,
            root_damping: 1.0,
            ground_y: 0.0,
            max_frame_gap: 0.25,
            max_root_error: 0.5,
        }
    }
}

/// What one frame of alignment did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AlignReport {
    /// The body was (re)started on the reference this frame: the first frame of a track, a
    /// gap over [`AlignOptions::max_frame_gap`], a timestamp that did not advance, or a body
    /// that diverged (`diverged`).
    pub reset: bool,
    /// Simulation substeps this frame took.
    pub substeps: u32,
    /// Mean magnitude of the residual root force over the frame, as a fraction of body weight.
    pub assist_force: f32,
    /// Mean magnitude of the residual root torque over the frame, N m.
    pub assist_torque: f32,
    /// Distance from the aligned root to the (grounded) reference root, m.
    pub root_error: f32,
    /// Largest angle between an aligned joint and the reference's, over the actuated joints, rad.
    pub joint_error: f32,
    /// Contact points with the ground at the end of the frame.
    pub contacts: usize,
    /// The body diverged this frame — its pelvis ended more than `max_root_error` from the
    /// reference's — and was restarted on the reference, so `reset` is set too. The figures
    /// above are the ones that diverged, so the frame that went wrong stays visible.
    pub diverged: bool,
}

/// The residual root wrench's law: a PD pull of the free base toward a target position and
/// orientation, with the target's own velocity fed forward, scaled by the body's mass and its
/// mean moment so the same rate means the same thing on any body.
///
/// It is one law with two callers, which is why it is a type: [`Aligner`] drives it with the
/// oracle action on the joints, and `mocap-rl`'s tracking environment drives it with a policy
/// on the joints (`RL-11`). A second copy of these four lines in the other crate would be a
/// second definition of how much help the body is given, and the assist a refiner reports is
/// only comparable across the two if it is the same pull.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootPull {
    /// Body mass, kg: the force's gain is per unit of it.
    pub mass: f32,
    /// Mean principal moment of the body at rest about its centre of mass, kg m^2: the
    /// torque's gain is scaled by it the way the force's is scaled by the mass.
    pub inertia: f32,
    /// Stiffness, s^-2: the square of the pull's natural angular frequency.
    pub kp: f32,
    /// Damping, s^-1.
    pub kd: f32,
}

impl RootPull {
    /// The pull for `body` at a natural frequency of `root_hz` and a damping ratio of
    /// `damping` (1 is critical).
    pub fn new(body: &Body, root_hz: f32, damping: f32) -> RootPull {
        let mp = body.mass_properties(&BodyState::rest(body).world(body));
        let inertia = ((mp.inertia[0] + mp.inertia[1] + mp.inertia[2]) / 3.0).max(1e-6);
        let omega = std::f32::consts::TAU * root_hz;
        RootPull {
            mass: body.total_mass,
            inertia,
            kp: omega * omega,
            kd: 2.0 * damping * omega,
        }
    }

    /// The wrench that pulls `state`'s root toward `position` and `rotation` (world), given the
    /// target's own linear and angular velocity.
    pub fn wrench(
        &self,
        state: &BodyState,
        position: Vec3,
        rotation: Quat,
        velocity: Vec3,
        angular: Vec3,
    ) -> RootWrench {
        let force = add(
            scale(sub(position, state.root.translation), self.kp * self.mass),
            scale(sub(velocity, state.root_velocity), self.kd * self.mass),
        );
        let error = (rotation * state.root.rotation.inverse())
            .normalized()
            .canonical()
            .to_rotation_vector();
        let torque = scale(
            add(
                scale(error, self.kp),
                scale(sub(angular, state.root_angular), self.kd),
            ),
            self.inertia,
        );
        RootWrench { force, torque }
    }
}

/// The reference as of the previous frame.
#[derive(Clone, Copy, Debug)]
struct Previous {
    timestamp: f64,
    root: Vec3,
    rotation: Quat,
}

/// Plays a reference on the body, one frame at a time, in environment 0 of its backend.
pub struct Aligner<B: PhysicsBackend> {
    backend: B,
    opts: AlignOptions,
    pull: RootPull,
    root_rest: Quat,
    actuated: Vec<usize>,
    offset: f32,
    previous: Option<Previous>,
}

impl<B: PhysicsBackend> Aligner<B> {
    /// Refuses a backend that does not declare [`PhysicsBackend::supports_root_wrench`]: on it
    /// the body would fall while the report said it was held.
    pub fn new(backend: B, opts: AlignOptions) -> Result<Aligner<B>, PhysicsError> {
        if !backend.supports_root_wrench() {
            return Err(PhysicsError::Invalid {
                what: "backend".into(),
                why: "it does not apply a root wrench, so a body under the oracle action \
                      would fall rather than follow the reference"
                    .into(),
            });
        }
        let positive = |x: f32| x.is_finite() && x > 0.0;
        if !(positive(opts.sim_hz)
            && positive(opts.root_hz)
            && positive(opts.max_frame_gap)
            && positive(opts.max_root_error))
            || !(opts.root_damping.is_finite() && opts.root_damping >= 0.0)
        {
            return Err(PhysicsError::Invalid {
                what: "AlignOptions".into(),
                why: "rates, the frame gap and the divergence bound must be finite and \
                      positive, damping non-negative"
                    .into(),
            });
        }
        let body = backend.body();
        Ok(Aligner {
            pull: RootPull::new(body, opts.root_hz, opts.root_damping),
            root_rest: body.rig.joints[0].rest_local,
            actuated: body.joints.iter().map(|j| j.joint).collect(),
            backend,
            opts,
            offset: 0.0,
            previous: None,
        })
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn body(&self) -> &Body {
        self.backend.body()
    }

    /// Forget the track: the next frame starts the body on the reference again.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Timestamp of the last frame aligned, or `None` before the first and after
    /// [`Aligner::reset`].
    pub fn last_timestamp(&self) -> Option<f64> {
        self.previous.map(|p| p.timestamp)
    }

    /// Align one reference frame at `timestamp` (seconds, any clock that advances).
    ///
    /// Returns the body's pose after the frame, with the reference's face weights and
    /// deformation channels carried over unchanged — neither is simulated.
    ///
    /// It cannot fail. A body that leaves its reference — its pelvis more than
    /// [`AlignOptions::max_root_error`] from the reference's after any substep — or that the
    /// backend refuses to step further (a state gone non-finite) has **diverged**: the frame's
    /// stepping stops there, the body restarts on the reference, the returned pose is that
    /// restart, and the report says [`AlignReport::diverged`]. A refinement layer that cannot
    /// refine a frame hands the motion through rather than losing it or a whole take.
    pub fn align(&mut self, reference: &Pose, timestamp: f64) -> (Pose, AlignReport) {
        let n = self.backend.body().rig.len();
        let mut r = reference.clone();
        r.rotations.resize(n, Quat::IDENTITY);
        let rotation = (self.root_rest * r.rotations[0]).normalized();

        let gap = self.previous.as_ref().map(|p| timestamp - p.timestamp);
        let restart = match gap {
            None => true,
            Some(dt) => !(dt.is_finite() && dt > 0.0 && dt <= f64::from(self.opts.max_frame_gap)),
        };
        let mut report = AlignReport::default();

        if restart {
            if self.previous.is_none() {
                self.offset =
                    crate::grounding::ground_offset(self.backend.body(), &r, self.opts.ground_y);
            }
            r.root_position[1] += self.offset;
            let start = BodyState::from_pose(self.backend.body(), &r);
            self.backend.reset(0, &start);
            report.reset = true;
        } else {
            r.root_position[1] += self.offset;
            let prev = self
                .previous
                .expect("not a restart, so there is a previous frame");
            let dt = gap.expect("not a restart") as f32;
            let substeps = ((dt * self.opts.sim_hz).ceil() as u32).max(1);
            let h = dt / substeps as f32;
            let v_ref = scale(sub(r.root_position, prev.root), 1.0 / dt);
            let w_ref = scale(
                (rotation * prev.rotation.inverse())
                    .normalized()
                    .canonical()
                    .to_rotation_vector(),
                1.0 / dt,
            );
            let action = Action::from_pose(self.backend.body(), &r);
            let (mut force_sum, mut torque_sum, mut taken) = (0.0f32, 0.0f32, 0u32);
            for k in 1..=substeps {
                let t = k as f32 / substeps as f32;
                let p_target = lerp(prev.root, r.root_position, t);
                let q_target = prev.rotation.slerp(rotation, t);
                let wrench =
                    self.pull
                        .wrench(self.backend.state(0), p_target, q_target, v_ref, w_ref);
                force_sum += length(wrench.force);
                torque_sum += length(wrench.torque);
                self.backend.set_root_wrench(0, wrench);
                taken = k;
                // Checked every substep, not once a frame: a body that is blowing up does it
                // within a frame (the stress run's Rapier body went from 63 to 287 rad/s in two
                // substeps), and stopping early keeps the solver from being stepped on a state
                // it is about to lose.
                let stepped = self.backend.step(std::slice::from_ref(&action), h);
                // A NaN distance is a divergence too, hence the explicit finiteness test.
                let off = length(sub(self.backend.state(0).root.translation, p_target));
                if stepped.is_err() || !off.is_finite() || off > self.opts.max_root_error {
                    report.diverged = true;
                    break;
                }
            }
            report.substeps = taken;
            let weight = self.pull.mass * 9.81;
            report.assist_force = force_sum / taken as f32 / weight;
            report.assist_torque = torque_sum / taken as f32;
        }

        let body = self.backend.body();
        let mut pose = self.backend.state(0).to_pose(body);
        pose.face = reference.face.clone();
        pose.channels = reference.channels.clone();
        report.root_error = length(sub(pose.root_position, r.root_position));
        report.joint_error = self
            .actuated
            .iter()
            .map(|&j| pose.rotations[j].angle_to(r.rotations[j]))
            .fold(0.0, f32::max);
        report.contacts = self.backend.contacts(0).len();
        if report.diverged {
            // Put the body back on the reference and say so. The figures above stay the ones
            // that diverged, so the frame that went wrong is visible. The grounding offset is
            // the track's and is kept; `r` already carries it.
            let start = BodyState::from_pose(self.backend.body(), &r);
            self.backend.reset(0, &start);
            pose = self.backend.state(0).to_pose(self.backend.body());
            pose.face = reference.face.clone();
            pose.channels = reference.channels.clone();
            report.reset = true;
            report.diverged = true;
        }
        self.previous = Some(Previous {
            timestamp,
            root: r.root_position,
            rotation,
        });
        (pose, report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KinematicBackend;
    use crate::metrics::penetration_depth;
    use mocap_rig::kinematics::rest_pose;

    const FPS: f64 = 30.0;

    fn aligner() -> Aligner<KinematicBackend> {
        let body =
            body_for(&Rig::canonical()).expect("the canonical body builds at its own height");
        Aligner::new(KinematicBackend::new(body, 1), AlignOptions::default()).expect("declared")
    }

    /// Runs `frames` frames of the rest pose, edited per frame, and returns every output.
    fn run<B: PhysicsBackend>(
        a: &mut Aligner<B>,
        frames: usize,
        edit: impl Fn(usize, &mut Pose),
    ) -> Vec<(Pose, AlignReport)> {
        let rig = Rig::canonical();
        (0..frames)
            .map(|i| {
                let mut p = rest_pose(&rig);
                edit(i, &mut p);
                a.align(&p, i as f64 / FPS)
            })
            .collect()
    }

    fn mean_assist(out: &[(Pose, AlignReport)], from: usize) -> f32 {
        let tail = &out[from..];
        tail.iter().map(|(_, r)| r.assist_force).sum::<f32>() / tail.len() as f32
    }

    /// A backend that silently ignored the wrench would let the body fall while the report said
    /// it was held, so the aligner refuses any backend that has not declared it applies one.
    #[test]
    fn a_backend_that_does_not_apply_a_root_wrench_is_refused() {
        struct Silent(KinematicBackend);
        impl PhysicsBackend for Silent {
            type Error = PhysicsError;
            fn body(&self) -> &Body {
                self.0.body()
            }
            fn envs(&self) -> usize {
                self.0.envs()
            }
            fn reset(&mut self, env: usize, state: &BodyState) {
                self.0.reset(env, state)
            }
            fn set_state(&mut self, env: usize, state: &BodyState) {
                self.0.set_state(env, state)
            }
            fn state(&self, env: usize) -> &BodyState {
                self.0.state(env)
            }
            fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), PhysicsError> {
                self.0.step(actions, dt)
            }
            fn contacts(&self, env: usize) -> &[crate::ContactPoint] {
                self.0.contacts(env)
            }
        }
        let body = body_for(&Rig::canonical()).unwrap();
        let silent = Silent(KinematicBackend::new(body, 1));
        assert!(
            !silent.supports_root_wrench(),
            "the default is not to have declared it"
        );
        assert!(Aligner::new(silent, AlignOptions::default()).is_err());
    }

    /// The body is the reference rig's own, at its own 1.963 m: the first frame comes back as
    /// the grounded reference with the root exactly where the reference put it, which a body
    /// rescaled to the 1.741 m subject (`Body::canonical()`) could not do.
    #[test]
    fn the_body_is_the_reference_rigs_own_size() {
        let rig = Rig::canonical();
        let body = body_for(&rig).unwrap();
        assert!((rig_height(&body.rig) - rig_height(&rig)).abs() < 1e-5);
        assert!(
            (rig_height(&rig) - 1.9629).abs() < 1e-3,
            "{}",
            rig_height(&rig)
        );
        let mut a = aligner();
        let (out, rep) = a.align(&rest_pose(&rig), 0.0);
        assert!(rep.reset);
        assert!(rep.root_error < 1e-6, "{rep:?}");
        assert_eq!(rep.joint_error, 0.0);
        let rest = rest_pose(&rig);
        assert_eq!(out.root_position[0], rest.root_position[0]);
        assert_eq!(out.root_position[2], rest.root_position[2]);
    }

    /// A reference the body can hold — standing, grounded — needs no help at all on the
    /// kinematic backend: the assist reads exactly zero and the body never leaves it.
    #[test]
    fn a_reference_the_body_can_hold_needs_no_help() {
        let out = run(&mut aligner(), 60, |_, _| {});
        for (_, r) in &out[1..] {
            assert_eq!(r.assist_force, 0.0, "{r:?}");
            assert!(r.root_error < 1e-6, "{r:?}");
        }
    }

    /// A reference that floats 0.3 m above the floor is held up by the wrench and by nothing
    /// else: the assist reads the **whole body weight**, and the body hangs `g / ω²` = 6.2 cm
    /// under the reference, which is the sag of an undamped spring with no gravity
    /// compensation. The number is the point: a floating reference is the plainest physically
    /// impossible input, and the stage reports it as needing 100 % of the weight.
    #[test]
    fn a_floating_reference_needs_the_whole_body_weight() {
        let out = run(&mut aligner(), 90, |i, p| {
            if i > 0 {
                p.root_position[1] += 0.3;
            }
        });
        assert!(
            (mean_assist(&out, 45) - 1.0).abs() < 1e-3,
            "{}",
            mean_assist(&out, 45)
        );
        let last = out.last().unwrap().1;
        assert_eq!(last.contacts, 0, "off the ground");
        let sag = 9.81 / (std::f32::consts::TAU * 2.0).powi(2);
        assert!((last.root_error - sag).abs() < 1e-3, "{last:?}, sag {sag}");
    }

    /// A reference sunk 5 cm into the floor comes back **on** it: the aligned body's ground
    /// penetration is zero while the reference's is 5 cm, and the assist reads the 0.80 W the
    /// wrench spends pressing toward where the reference is. That is DEC-41's refinement in one
    /// line — penetration the reference had, the result does not.
    #[test]
    fn a_sunk_reference_is_held_out_of_the_floor() {
        let mut a = aligner();
        let out = run(&mut a, 60, |i, p| {
            if i > 0 {
                p.root_position[1] -= 0.05;
            }
        });
        let body = a.body();
        for (pose, _) in &out {
            let depth = penetration_depth(body, &BodyState::from_pose(body, pose), 0.0);
            assert!(depth < 1e-6, "aligned penetration {depth}");
        }
        let last = out.last().unwrap().1;
        assert!((last.root_error - 0.05).abs() < 1e-4, "{last:?}");
        assert!(
            (mean_assist(&out, 30) - 0.805).abs() < 5e-3,
            "{}",
            mean_assist(&out, 30)
        );
    }

    /// A pelvis sliding at 1 m/s over planted feet, with no step to carry it, is followed to
    /// within 4.5 cm while the body gets going and 4.3 cm once it has, and the assist reads the ground's Coulomb friction, **0.80 W**: exactly the
    /// push it takes to drag a planted body. Before the kinematic backend's friction became
    /// Coulomb's, the same reference wound the wrench up to 24 W and left the body 1.74 m behind.
    #[test]
    fn a_sliding_pelvis_costs_the_friction_it_overcomes() {
        let out = run(&mut aligner(), 90, |i, p| {
            p.root_position[2] += i as f32 / FPS as f32
        });
        assert!(
            (mean_assist(&out, 45) - 0.8).abs() < 1e-3,
            "{}",
            mean_assist(&out, 45)
        );
        for (_, r) in &out[1..] {
            assert!(r.root_error < 0.046, "{r:?}");
        }
    }

    /// A gap longer than [`AlignOptions::max_frame_gap`] restarts the body on the reference
    /// rather than integrating across it, and so does a timestamp that does not advance.
    #[test]
    fn a_gap_or_a_stalled_clock_restarts_the_body() {
        let rig = Rig::canonical();
        let mut a = aligner();
        let p = rest_pose(&rig);
        assert!(a.align(&p, 0.0).1.reset);
        assert!(!a.align(&p, 1.0 / FPS).1.reset);
        assert!(a.align(&p, 1.0 / FPS).1.reset, "the clock did not advance");
        assert!(!a.align(&p, 2.0 / FPS).1.reset);
        assert!(a.align(&p, 2.0).1.reset, "a gap of over a second");
    }

    /// Neither the face nor the deformation channels are simulated, so both come back exactly
    /// as the reference had them.
    #[test]
    fn the_face_and_the_channels_pass_through() {
        let rig = Rig::canonical();
        let mut a = aligner();
        let mut p = rest_pose(&rig);
        p.face = vec![0.25, 0.5];
        p.channels.insert("spine.squash".into(), 0.3);
        for i in 0..3 {
            let (out, _) = a.align(&p, i as f64 / FPS);
            assert_eq!(out.face, p.face);
            assert_eq!(out.channels, p.channels);
        }
    }

    /// The same reference twice is the same result twice, bit for bit, on this backend.
    #[test]
    fn alignment_is_deterministic() {
        let edit = |i: usize, p: &mut Pose| {
            p.root_position[2] += 0.02 * i as f32;
            p.root_position[1] += 0.1 * (i as f32 * 0.3).sin();
        };
        let a = run(&mut aligner(), 40, edit);
        let b = run(&mut aligner(), 40, edit);
        assert_eq!(a, b);
    }

    /// On a solver the wrench is what stands between the oracle and the floor. The canonical
    /// body under the oracle action alone, grounded in its rest pose, **falls** (step 638 of 800
    /// at 240 Hz) — nothing in it balances, and [DEC-41] says nothing should be asked to. The
    /// same reference through the aligner stays up over the same time, followed to under 5 mm
    /// with 3.4 % of the body weight in assist: a reference a body can nearly hold costs almost
    /// nothing.
    ///
    /// [DEC-41]: ../../../docs/adr/dec-41-physics-refines-motion.md
    #[cfg(feature = "rapier")]
    #[test]
    fn on_a_solver_the_oracle_alone_falls_and_the_aligned_body_does_not() {
        use crate::RapierBackend;
        use crate::metrics::{FallOptions, fallen};
        let rig = Rig::canonical();
        let body = body_for(&rig).unwrap();

        let mut alone = RapierBackend::new(body.clone(), 1);
        let mut p = rest_pose(&rig);
        crate::grounding::ground(&body, &mut p, 0.0);
        alone.reset(0, &BodyState::from_pose(&body, &p));
        let act = Action::from_pose(&body, &p);
        let fell = (0..800).any(|_| {
            alone.step(std::slice::from_ref(&act), 1.0 / 240.0).unwrap();
            fallen(&body, alone.state(0), &FallOptions::default())
        });
        assert!(fell, "the oracle alone was expected to fall");

        let mut a = Aligner::new(RapierBackend::new(body, 1), AlignOptions::default()).unwrap();
        let out = run(&mut a, 100, |_, _| {});
        assert!(!fallen(
            a.body(),
            a.backend().state(0),
            &FallOptions::default()
        ));
        let assist = mean_assist(&out, 30);
        assert!(assist < 0.05, "assist {assist} W");
        for (_, r) in &out[30..] {
            assert!(r.root_error < 5e-3, "{r:?}");
        }
    }

    /// The physically impossible references read the same on a solver as on the stand-in: a
    /// floating one costs its whole weight, and a sunk one comes back within 3 mm of the floor
    /// where the reference is 50 mm under it.
    #[cfg(feature = "rapier")]
    #[test]
    fn on_a_solver_a_floating_reference_costs_its_weight_and_a_sunk_one_surfaces() {
        use crate::RapierBackend;
        let rig = Rig::canonical();
        let body = body_for(&rig).unwrap();
        let mut a =
            Aligner::new(RapierBackend::new(body.clone(), 1), AlignOptions::default()).unwrap();
        let out = run(&mut a, 60, |i, p| {
            if i > 0 {
                p.root_position[1] += 0.3;
            }
        });
        assert!(
            (mean_assist(&out, 30) - 1.0).abs() < 1e-3,
            "{}",
            mean_assist(&out, 30)
        );

        let mut a = Aligner::new(RapierBackend::new(body, 1), AlignOptions::default()).unwrap();
        let out = run(&mut a, 60, |i, p| {
            if i > 0 {
                p.root_position[1] -= 0.05;
            }
        });
        let body = a.body();
        for (pose, _) in &out {
            let depth = penetration_depth(body, &BodyState::from_pose(body, pose), 0.0);
            assert!(depth < 3e-3, "aligned penetration {depth}");
        }
    }

    /// Fails on cue: refuses the `refuse_at`-th step, or throws the root `kick` metres sideways
    /// on the `kick_at`-th. Counts from 1; zero never fires.
    struct Faulty {
        inner: KinematicBackend,
        steps: u32,
        refuse_at: u32,
        kick_at: u32,
    }

    impl PhysicsBackend for Faulty {
        type Error = PhysicsError;
        fn body(&self) -> &Body {
            self.inner.body()
        }
        fn envs(&self) -> usize {
            self.inner.envs()
        }
        fn reset(&mut self, env: usize, state: &BodyState) {
            self.inner.reset(env, state)
        }
        fn set_state(&mut self, env: usize, state: &BodyState) {
            self.inner.set_state(env, state)
        }
        fn state(&self, env: usize) -> &BodyState {
            self.inner.state(env)
        }
        fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), PhysicsError> {
            self.steps += 1;
            if self.steps == self.refuse_at {
                return Err(PhysicsError::NotFinite { env: 0, time: 0.0 });
            }
            self.inner.step(actions, dt)?;
            if self.steps == self.kick_at {
                let mut s = self.inner.state(0).clone();
                s.root.translation[0] += 2.0;
                self.inner.set_state(0, &s);
            }
            Ok(())
        }
        fn contacts(&self, env: usize) -> &[crate::ContactPoint] {
            self.inner.contacts(env)
        }
        fn supports_root_wrench(&self) -> bool {
            true
        }
        fn set_root_wrench(&mut self, env: usize, wrench: RootWrench) {
            self.inner.set_root_wrench(env, wrench)
        }
    }

    /// A body that leaves its reference, or that the backend will not step further, has
    /// diverged: the frame stops stepping there, the body restarts on the reference, the pose
    /// returned is that restart, the report says so — and the next frame aligns as usual. The
    /// stress run that found it drove a Rapier body with every joint jumping 0.8 rad a frame;
    /// before this guard the body blew up and stayed 2.7 m from its reference, and the solver
    /// went on to panic.
    #[test]
    fn a_body_that_diverges_restarts_on_the_reference() {
        let rig = Rig::canonical();
        let body = body_for(&rig).unwrap();
        // 8 substeps a frame at 30 Hz: the 12th step is the 4th of the second stepped frame.
        for (refuse_at, kick_at) in [(12, 0), (0, 12)] {
            let faulty = Faulty {
                inner: KinematicBackend::new(body.clone(), 1),
                steps: 0,
                refuse_at,
                kick_at,
            };
            let mut a = Aligner::new(faulty, AlignOptions::default()).unwrap();
            let out = run(&mut a, 4, |_, _| {});
            let what = if refuse_at > 0 { "refused" } else { "kicked" };
            let (pose, r) = &out[2];
            assert!(r.diverged && r.reset, "{what}: {r:?}");
            assert_eq!(r.substeps, 4, "{what}: stepping stops where it diverged");
            if kick_at > 0 {
                assert!(
                    r.root_error > 1.5,
                    "{what}: the figures are the ones that diverged"
                );
            }
            // The restart is the reference, grounded as the track was.
            assert_eq!(pose.root_position, out[0].0.root_position, "{what}");
            for (_, r) in [&out[1], &out[3]] {
                assert!(!r.diverged && !r.reset && r.substeps == 8, "{what}: {r:?}");
            }
            assert!(out[3].1.root_error < 1e-3, "{what}: {:?}", out[3].1);
        }
    }

    /// A reference whose every joint takes a random pose for one frame in twenty — a tracker
    /// glitch — while the pelvis sways 0.3 m.
    fn popping(i: usize, p: &mut Pose) {
        let rig = Rig::canonical();
        if i % 20 == 19 {
            let mut seed = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for (j, q) in p.rotations.iter_mut().enumerate().skip(1) {
                let mut next = || {
                    seed = seed
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    ((seed >> 33) as f32 / (1u64 << 31) as f32) * 1.6 - 0.8
                };
                let v = [next(), next(), next()];
                *q = rig.joints[j].hard.clamp(Quat::from_rotation_vector(v));
            }
        }
        p.root_position[0] += 0.3 * (i as f32 * 0.1).sin();
    }

    /// A glitch is not a divergence: the body rides it out on the wrench and never restarts.
    #[test]
    fn a_tracker_pop_does_not_derail_the_body() {
        let out = run(&mut aligner(), 120, popping);
        for (i, (_, r)) in out.iter().enumerate().skip(1) {
            assert!(!r.diverged && !r.reset, "frame {i}: {r:?}");
            assert!(r.root_error < 0.07, "frame {i}: {r:?}");
        }
    }

    #[cfg(feature = "rapier")]
    #[test]
    fn on_a_solver_a_tracker_pop_does_not_derail_the_body() {
        let body = body_for(&Rig::canonical()).unwrap();
        let mut a =
            Aligner::new(crate::RapierBackend::new(body, 1), AlignOptions::default()).unwrap();
        let out = run(&mut a, 60, popping);
        for (i, (_, r)) in out.iter().enumerate().skip(1) {
            assert!(!r.diverged && !r.reset, "frame {i}: {r:?}");
            assert!(r.root_error < 0.05, "frame {i}: {r:?}");
        }
    }

    /// `PHY-13`'s criterion: one second of motion aligned on the solver in under a second. A
    /// wall-clock assertion, so it is ignored by default and means something only in a release
    /// build; run it with
    /// `cargo test --release -p mocap-physics --features rapier -- --ignored one_second`.
    /// Measured on one core of a Ryzen 7 7700X: **0.79 s** (4.08 s with articulated fingers).
    /// That is a measurement on this machine and not a Live verdict, which
    /// [DEC-11](../../../docs/adr/dec-11-reference-machine.md) keeps undecided.
    #[cfg(feature = "rapier")]
    #[test]
    #[ignore]
    fn one_second_of_alignment_takes_under_a_second_on_a_solver() {
        if cfg!(debug_assertions) {
            panic!("a timing criterion: run it with --release");
        }
        let rig = Rig::canonical();
        let body = body_for(&rig).unwrap();
        let mut a =
            Aligner::new(crate::RapierBackend::new(body, 1), AlignOptions::default()).unwrap();
        let forearm = rig.index("forearm_l").expect("a canonical bone");
        let start = std::time::Instant::now();
        // One second at 30 Hz: the first frame starts the body, the next 30 step it.
        let out = run(&mut a, 31, |i, p| {
            p.root_position[2] += i as f32 / FPS as f32;
            p.rotations[forearm] = Quat::from_rotation_vector([0.0, 0.0, 0.05 * i as f32]);
        });
        let took = start.elapsed().as_secs_f64();
        assert!(out.iter().all(|(_, r)| !r.diverged));
        assert!(took < 1.0, "one second of motion took {took:.3} s to align");
    }
}
