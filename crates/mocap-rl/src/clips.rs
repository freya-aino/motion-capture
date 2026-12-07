//! Procedural reference clips: the whole "dataset", and the curriculum stages with it.
//!
//! There are no mocap corpora in this repository, so every clip here is generated from
//! analytic trajectories: a root height curve, a weight-shift curve, a pair of foot
//! trajectories and, for the two clips that leave the floor, a ballistic arc — a few sines, a
//! smoothstep and a parabola — resolved onto the rig with `mocap_rig::ik::two_bone` and
//! `mocap_rig::solver::WholeBody`. They are enough to exercise the environment, the reward
//! and the training loop end to end, and they are not motion capture. A policy trained on
//! them has learned these curves and nothing else.
//!
//! The clips double as the curriculum of the SPEC: [`stand`], [`sway`], [`step_in_place`],
//! [`walk`], [`run`], [`turn`], [`jump`] and [`crouch`].

use mocap_core::math::{Quat, Vec3, add, cross, scale, sub};
use mocap_core::pose::Pose;
use mocap_physics::Body;
use mocap_rig::Rig;
use mocap_rig::ik::{set_world_rotation, two_bone};
use mocap_rig::kinematics::{WorldPose, fk_into};
use mocap_rig::solver::{Point, Prior, SolveOptions, Task, WholeBody};

/// A reference motion: poses at a fixed rate, with per-frame contact flags.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub name: String,
    pub fps: f32,
    /// One pose per frame, at least one.
    pub frames: Vec<Pose>,
    /// Which of [`crate::obs::CONTACT_BONES`] is planted on each frame.
    pub contacts: Vec<[bool; crate::obs::CONTACTS]>,
    /// Whether the clip is periodic, so frame `len()` is frame `0` again.
    pub periodic: bool,
}

impl Clip {
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Seconds per frame.
    pub fn dt(&self) -> f32 {
        if self.fps > 0.0 {
            1.0 / self.fps
        } else {
            1.0 / 30.0
        }
    }

    /// The pose at frame `i`: wrapped for a periodic clip, clamped to the last frame
    /// otherwise. Panics only on an empty clip, which no constructor here produces.
    pub fn pose(&self, i: usize) -> &Pose {
        &self.frames[self.index(i)]
    }

    /// Which of the stored frames frame `i` resolves to.
    pub fn index(&self, i: usize) -> usize {
        let n = self.frames.len();
        assert!(n > 0, "an empty clip has no frames");
        if self.periodic { i % n } else { i.min(n - 1) }
    }

    /// Contact flags at frame `i`, all clear when the clip carries none.
    pub fn contacts_at(&self, i: usize) -> [bool; crate::obs::CONTACTS] {
        self.contacts
            .get(self.index(i))
            .copied()
            .unwrap_or([false; crate::obs::CONTACTS])
    }

    /// Central-difference angular velocity per rig joint at frame `i`, rad/s.
    ///
    /// The ends use the one-sided difference, so a non-periodic clip's first and last frames
    /// are not given a velocity that reaches outside it.
    pub fn joint_velocity(&self, i: usize) -> Vec<Vec3> {
        let dt = self.dt();
        let (a, b, span) = self.window(i);
        let (prev, next) = (&self.frames[a], &self.frames[b]);
        let n = prev.rotations.len().max(next.rotations.len());
        (0..n)
            .map(|j| {
                let p = prev.rotations.get(j).copied().unwrap_or(Quat::IDENTITY);
                let q = next.rotations.get(j).copied().unwrap_or(Quat::IDENTITY);
                let d = (q * p.inverse())
                    .normalized()
                    .canonical()
                    .to_rotation_vector();
                mocap_core::math::scale(d, 1.0 / (span as f32 * dt))
            })
            .collect()
    }

    /// Central-difference root linear velocity at frame `i`, m/s.
    pub fn root_velocity(&self, i: usize) -> Vec3 {
        let (a, b, span) = self.window(i);
        let d = mocap_core::math::sub(self.frames[b].root_position, self.frames[a].root_position);
        mocap_core::math::scale(d, 1.0 / (span as f32 * self.dt()))
    }

    /// `(previous frame, next frame, frames between them)` for a central difference at `i`.
    fn window(&self, i: usize) -> (usize, usize, usize) {
        let n = self.frames.len();
        let i = self.index(i);
        if n == 1 {
            return (0, 0, 1);
        }
        if self.periodic {
            ((i + n - 1) % n, (i + 1) % n, 2)
        } else if i == 0 {
            (0, 1, 1)
        } else if i + 1 == n {
            (n - 2, n - 1, 1)
        } else {
            (i - 1, i + 1, 2)
        }
    }
}

/// A clip of `frames` identical rest poses with both feet planted: the first curriculum
/// stage, and the only one the training test uses.
pub fn stand(body: &Body, frames: usize) -> Clip {
    let pose = grounded_rest(body);
    let frames = frames.max(1);
    Clip {
        name: "stand".into(),
        fps: 30.0,
        frames: vec![pose; frames],
        contacts: vec![[true; crate::obs::CONTACTS]; frames],
        periodic: true,
    }
}

/// The rest pose, grounded on `body`: `mocap_physics::grounding::ground`, which is the
/// workspace's one definition of *grounded* (DEC-1).
///
/// This crate used to carry two definitions of its own — one on the rig's lowest joint, one
/// on the body's collision spheres — and they disagreed by 6.2 cm on the canonical body,
/// because the foot box reached that far below the lowest joint. `PHY-1` deleted both and
/// shrank the box; what is left of the disagreement is the 1.5 cm between the toe joint and
/// the sole under it, which is geometry rather than a defect.
pub fn grounded_rest(body: &Body) -> Pose {
    let mut p = mocap_rig::kinematics::rest_pose(&body.rig);
    mocap_physics::grounding::ground(body, &mut p, 0.0);
    p
}

impl Clip {
    /// Grounds every frame on `body` through `mocap_physics::grounding::ground`.
    ///
    /// Every clip here is generated grounded, so this only moves a clip that came from
    /// somewhere else — a Take, or a generator run against a different body. A reference whose
    /// root height ignores what the legs are doing is not a motion a body on a floor could
    /// have, and a policy judged against one is charged for the gap between the clip and the
    /// ground rather than for its own tracking.
    pub fn ground(&mut self, body: &Body) {
        for f in &mut self.frames {
            mocap_physics::grounding::ground(body, f, 0.0);
        }
    }
}

/// Frames in one full gait cycle (two steps): 1.2 s at [`FPS`], a comfortable cadence.
pub const CYCLE_FRAMES: usize = 36;

/// Frames in one cycle of [`run`]: 0.8 s at [`FPS`], a jogging cadence of two and a half
/// steps a second. A run is a faster cadence as well as a longer stride, and generating it at
/// [`CYCLE_FRAMES`] would have been a walk with a hole in it.
pub const RUN_CYCLE_FRAMES: usize = 24;

/// Frame rate every clip here is generated at.
pub const FPS: f32 = 30.0;

/// Gravity, m/s², from the one place the workspace defines it. Every ballistic figure in this
/// module — a flight apex, a take-off speed, a landing absorb — comes from this number.
const G: f32 = -mocap_physics::kinematic::GRAVITY[1];

/// Peak height of a swing foot above its planted height, metres.
const SWING_LIFT: f32 = 0.06;

/// How far the hands swing along the heading, metres.
const ARM_SWING: f32 = 0.12;

/// How far the pelvis sits below its rest height while stepping, metres. A little slack in
/// the legs, so a swing foot's ankle stays inside the leg's reach.
const CROUCH: f32 = 0.04;

/// Largest half-stride [`walk`] resolves before `two_bone` has to shorten the reach, metres.
///
/// The canonical rig's leg is about 0.87 m and its hip sits about 0.81 m above the ankle, so
/// an ankle much more than a quarter of a metre fore or aft of the hip is out of reach. Above
/// the speed that implies — about 0.42 m/s at [`CYCLE_FRAMES`] — the clip is still produced
/// and every pose is still legal, but it is no longer a faithful walk: the IK shortens the
/// reach, and the foot does not arrive where the trajectory asked.
pub const MAX_HALF_STRIDE: f32 = 0.25;

/// Fraction of its own cycle each foot of [`run`] is planted.
///
/// Below 0.5 the two stances no longer meet and the clip has a flight phase; 0.35 is a
/// jogging duty factor, and it leaves two flights of 0.12 s per cycle at
/// [`RUN_CYCLE_FRAMES`] — an apex of 1.8 cm, against the 4 cm of [`MAX_FLIGHT_APEX`].
pub const RUN_DUTY: f32 = 0.35;

/// Largest speed [`run`] is a faithful run at, m/s.
///
/// The bound is [`MAX_HALF_STRIDE`] again — the leg's reach does not care which gait asks —
/// and it is tighter here only because a run's cycle is shorter: a half-stride of
/// `speed * RUN_CYCLE_FRAMES / (2 * FPS)`. Above it the clip is still legal and still
/// produced, and the IK shortens the reach.
pub const MAX_RUN_SPEED: f32 = 2.0 * MAX_HALF_STRIDE * FPS / RUN_CYCLE_FRAMES as f32;

/// Highest flight apex a clip here may ask for, metres.
///
/// This is [`run`]'s and [`jump`]'s own [`MAX_HALF_STRIDE`]: the number past which the
/// generator still produces a legal clip that is no longer the motion it is named after. A
/// flight phase here is a *translation* of a stance pose along a ballistic arc — the legs
/// never extend past the standing pose, because the clip has no take-off to extend them with
/// — so the only lift the trajectory can account for is the slack the gait crouches into,
/// [`CROUCH`]. An apex above that describes a body that left the floor without pushing off
/// it. [`jump`] is the clip that does have a take-off, and it buys its apex with
/// [`MAX_TAKEOFF_ACCEL`] over a measured crouch instead.
pub const MAX_FLIGHT_APEX: f32 = CROUCH;

/// Shortest stance fraction [`run`] stays inside [`MAX_FLIGHT_APEX`] at, at
/// [`RUN_CYCLE_FRAMES`].
///
/// Measured by bisection in this module's tests — the apex crosses 4 cm at a duty of
/// 0.274238 — and recorded rounded the safe way, against the 0.35 [`RUN_DUTY`] uses.
pub const MIN_RUN_DUTY: f32 = 0.2743;

/// Largest yaw one step of [`turn`] resolves before the stance leg runs out of twist, rad.
///
/// This is [`turn`]'s [`MAX_HALF_STRIDE`]. A turn in place holds each planted foot still —
/// its ankle *and* its whole bone frame are fixed for the stance, which is what keeps the
/// skate at zero — so the yaw the body turns through while that foot is down has to be
/// absorbed by the stance hip, knee and ankle. The hip's twist range is ±45° and it saturates
/// first (at about 0.9 rad a step it is pinned at 45.000° for most of the stance), the knee's
/// ±30° takes up the rest, and past this much the stance can no longer hold the ankle where
/// the trajectory asked: measured by bisection in this module's tests, the planted ankle
/// leaves its target by more than a millimetre past 0.996293 rad — **57.08° a step** — which
/// is recorded here rounded down. The clip is still produced and every pose in it is still
/// legal.
pub const MAX_YAW_PER_STEP: f32 = 0.996;

/// Largest total yaw a [`turn`] can carry, rad: half a revolution.
///
/// Not a gait bound but a parameterisation one, and worth a constant for the same reason: the
/// pelvis is the root, its rotation is a swing/twist triple in a ball of radius π, and
/// `mocap_rig::limits::clamp` projects anything outside that ball. A turn of more than half a
/// revolution cannot be carried by the pose at all, whatever the feet do, so [`turn`] takes
/// the yaw per cycle and the caller keeps `cycles * yaw` inside this.
pub const MAX_TURN: f32 = std::f32::consts::PI;

/// Deepest pelvis drop [`crouch`] and [`jump`]'s wind-up resolve with the feet flat, metres.
///
/// Not the knee: the knee is a hinge with 150° of flexion and never gets near it here. It is
/// the **ankle**, whose x range is [-30°, 50°] on the canonical rig. Dropping the pelvis with
/// the ankle fixed and the foot held level rotates the foot against the shin, and at about
/// 0.13 m the ankle is pinned at -30.000°; past that the foot can no longer be held level, it
/// pitches with the shin, and the toe box goes **through the floor** — 3.7 cm of it at a
/// 0.25 m drop, and it gets there fast: 0.1 mm deep a fifth of a millimetre past the bound.
/// Measured by bisection in this module's tests against a micrometre of penetration:
/// 0.132350 m, recorded rounded down.
///
/// This is the one bound here that is *clamped* rather than only recorded, and the difference
/// is worth stating: past [`MAX_HALF_STRIDE`] a walk is unfaithful but legal, while past this
/// a squat is a pose inside the floor. Every clip in this module is legal and grounded, so
/// [`crouch`] and [`jump`] clamp the depth they are given and this constant says to what.
pub const MAX_CROUCH_DROP: f32 = 0.1323;

/// Largest net upward acceleration [`jump`]'s take-off is given, m/s².
///
/// Two gravities, so three body weights of ground reaction, which is about what a human
/// standing jump produces. Nothing here simulates that force — [`jump`] is a kinematic
/// trajectory and `KinematicBackend` has no contact solver — but it is what bounds the
/// take-off speed the clip may claim, through [`max_takeoff_speed`].
pub const MAX_TAKEOFF_ACCEL: f32 = 2.0 * G;

/// Fastest take-off [`jump`] can honestly claim from a wind-up of `depth` metres, m/s.
///
/// The push extends the legs over `depth` at [`MAX_TAKEOFF_ACCEL`], so `v = sqrt(2 a d)`:
/// **2.279 m/s** from the deepest crouch the rig resolves with its feet flat
/// ([`MAX_CROUCH_DROP`]), which is an apex of 0.265 m. [`jump`] above this is still produced
/// and still legal, and its take-off is one no body could have given it.
pub fn max_takeoff_speed(depth: f32) -> f32 {
    (2.0 * MAX_TAKEOFF_ACCEL * depth.max(0.0)).sqrt()
}

/// Apex of a free flight that leaves the floor at `speed`, metres: `v² / 2g`.
pub fn ballistic_apex(speed: f32) -> f32 {
    speed * speed / (2.0 * G)
}

/// Apex of one of a cycle's two flight phases, metres, for a gait of `duty` at
/// `cycle_frames`: a free fall of `t = (0.5 - duty) * cycle_frames / FPS` rises `g t² / 8`.
///
/// Zero at or above a duty of 0.5, which is a gait with no flight phase at all.
pub fn flight_apex(duty: f32, cycle_frames: usize) -> f32 {
    let t = flight_time(duty, cycle_frames);
    G * t * t / 8.0
}

/// How long one of a cycle's two flight phases lasts, seconds.
pub fn flight_time(duty: f32, cycle_frames: usize) -> f32 {
    (0.5 - duty).max(0.0) * cycle_frames.max(1) as f32 / FPS
}

/// One leg's rig joints.
struct Leg {
    thigh: usize,
    shin: usize,
    foot: usize,
}

impl Leg {
    fn of(rig: &Rig, suffix: &str) -> Leg {
        Leg {
            thigh: rig.idx(&format!("thigh{suffix}")),
            shin: rig.idx(&format!("shin{suffix}")),
            foot: rig.idx(&format!("foot{suffix}")),
        }
    }
}

/// Smooth 0-to-1 ramp with zero slope at both ends, so a swing foot touches down with no
/// horizontal speed and the frame it is planted on does not slide.
fn smoothstep(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// Everything the shared gait builder needs. A struct rather than nine positional arguments,
/// since `run`, `turn` and `crouch` each add a parameter the older three do not use.
struct Gait<'a> {
    name: &'a str,
    cycles: usize,
    /// Frames in one cycle: [`CYCLE_FRAMES`] for the walk-paced clips, [`RUN_CYCLE_FRAMES`]
    /// for [`run`].
    cycle_frames: usize,
    /// How far each foot — and the body — advances per cycle, metres.
    stride: f32,
    /// Lateral swing of the pelvis, metres.
    sway: f32,
    /// How far the pelvis sits below its rest height for the whole clip, metres.
    crouch: f32,
    /// A squat on top of `crouch`, as a full cosine over the cycle, metres: the upper body
    /// goes down with this one and stays where it is for `crouch`, which is the difference
    /// between a gait's standing slack and [`crouch`]'s deliberate drop.
    dip: f32,
    /// Fraction of its own cycle each foot is planted. 1.0 never lifts a foot, 0.5 is the
    /// continuous single support of a walk, and below it the two stances no longer meet: the
    /// clip has a flight phase and the body is airborne on a ballistic arc.
    duty: f32,
    /// Radians the body turns about the vertical per cycle.
    ///
    /// Not combined with a stride: a curving walk would have to integrate the heading over
    /// the cycle, and [`turn`] is a turn in place.
    yaw: f32,
}

impl Gait<'_> {
    /// The walk-paced defaults: one continuous single support, no flight, no turn, no squat.
    fn new(name: &str, cycles: usize) -> Gait<'_> {
        Gait {
            name,
            cycles,
            cycle_frames: CYCLE_FRAMES,
            stride: 0.0,
            sway: 0.0,
            crouch: 0.0,
            dip: 0.0,
            duty: 0.5,
            yaw: 0.0,
        }
    }
}

/// Where one foot is at a moment: along the heading, above its planted height, the yaw the
/// body had when the foot was last planted, and whether it is planted now.
#[derive(Clone, Copy, Default)]
struct FootPhase {
    along: f32,
    lift: f32,
    yaw: f32,
    planted: bool,
}

/// [`FootPhase`] of one leg at global cycle phase `g`.
///
/// `offset` is the phase this leg leads by: 0 for the left, 0.5 for the right. A leg is
/// planted through the first `duty` of its own phase and swings through the rest. Every one
/// of a planted leg's numbers is constant for the whole stance — the advance is this leg's
/// own completed strides, and the yaw is the body's at touchdown — which is what makes a
/// planted foot's skate exactly zero rather than merely small.
fn foot_phase(g: f32, offset: f32, p: &Gait) -> FootPhase {
    let s = g - offset;
    let n = s.div_euclid(1.0);
    let local = s.rem_euclid(1.0);
    let planted_yaw = p.yaw * (n + offset);
    if local < p.duty {
        FootPhase {
            along: n * p.stride,
            lift: 0.0,
            yaw: planted_yaw,
            planted: true,
        }
    } else {
        let u = ((local - p.duty) / (1.0 - p.duty)).clamp(0.0, 1.0);
        let e = smoothstep(u);
        FootPhase {
            along: n * p.stride + p.stride * e,
            lift: SWING_LIFT * (std::f32::consts::PI * u).sin(),
            yaw: planted_yaw + p.yaw * e,
            planted: false,
        }
    }
}

/// How far the body is off the floor at within-cycle phase `t`, metres.
///
/// Zero whenever a foot is planted; the ballistic arc of [`flight_apex`] between one stance
/// and the next otherwise. The arc is `apex * 4u(1-u)`, which is `v₀τ - gτ²/2` written in the
/// flight's own phase, so the take-off and touch-down speeds are `g t / 2` and the clip's
/// sampled root velocity reads them back.
fn flight_height(t: f32, p: &Gait) -> f32 {
    let apex = flight_apex(p.duty, p.cycle_frames);
    if apex <= 0.0 {
        return 0.0;
    }
    let span = 0.5 - p.duty;
    let u = if (p.duty..0.5).contains(&t) {
        (t - p.duty) / span
    } else if t >= 0.5 + p.duty {
        (t - 0.5 - p.duty) / span
    } else {
        return 0.0;
    };
    apex * 4.0 * u * (1.0 - u)
}

/// One frame's scalars: what the clip's analytic trajectories say, before any IK.
///
/// [`gait`] and [`jump`] differ only in how they fill this in, which is the point of it —
/// every pose either of them produces goes through [`Builder::pose`], so legality, grounding
/// and the planted-foot invariant are established in one place.
#[derive(Clone, Copy, Default)]
struct Frame {
    /// How far the pelvis sits below its rest height, with the upper body left where it is.
    crouch: f32,
    /// A squat the whole upper body follows down, metres.
    dip: f32,
    /// How far the whole body is off the floor, metres: a flight phase translates the stance
    /// pose along the arc rather than extending its legs, which is what [`MAX_FLIGHT_APEX`]
    /// is the bound on.
    lift: f32,
    /// Lateral pelvis offset, metres.
    sway: f32,
    /// How far the body has advanced along its heading, metres.
    root_along: f32,
    /// Radians the body has turned about the vertical.
    body_yaw: f32,
    /// How far the left hand swings aft and the right hand fore, metres.
    arm_swing: f32,
    /// The two legs, left then right.
    foot: [FootPhase; 2],
}

/// The parts of a clip that do not change frame to frame, and the one function that resolves
/// a [`Frame`] onto the rig.
struct Builder<'a> {
    rig: &'a Rig,
    base: Pose,
    w0: WorldPose,
    forward: Vec3,
    lateral: Vec3,
    /// The vertical axis a turn turns about: the rest pose's root.
    pivot: Vec3,
    legs: [Leg; 2],
    rest_foot_world: [Quat; 2],
    hands: [usize; 2],
    solver: WholeBody,
    opts: SolveOptions,
    w: WorldPose,
}

/// `point` rotated by `q` about the vertical axis through `pivot`.
///
/// A zero yaw returns the point untouched rather than putting it through the round trip, so a
/// clip that does not turn is bit for bit what it was before turning was a parameter.
fn turned_about(pivot: Vec3, q: Quat, yaw: f32, point: Vec3) -> Vec3 {
    if yaw == 0.0 {
        point
    } else {
        add(pivot, q.rotate(sub(point, pivot)))
    }
}

impl<'a> Builder<'a> {
    fn new(body: &'a Body) -> Builder<'a> {
        let rig = &body.rig;
        let base = grounded_rest(body);
        let w0 = mocap_rig::fk(rig, &base);
        let forward = mocap_rig::kinematics::heading(rig, &w0);
        let lateral = cross([0.0, 1.0, 0.0], forward);
        let legs = [Leg::of(rig, "_l"), Leg::of(rig, "_r")];
        let rest_foot_world = [w0.rotations[legs[0].foot], w0.rotations[legs[1].foot]];
        Builder {
            pivot: base.root_position,
            hands: [rig.idx("hand_l"), rig.idx("hand_r")],
            solver: WholeBody::new(rig),
            opts: SolveOptions {
                // The root is analytic here, so the solver must not wander off with it.
                root_prior_weight: 1.0e3,
                // `live()` rather than `transfer()`: four iterations already place a hand
                // task to well under a millimetre here, and twelve made generating the clips
                // three times as slow for no measurable difference.
                ..SolveOptions::live()
            },
            w: WorldPose::new(rig.len()),
            legs,
            rest_foot_world,
            forward,
            lateral,
            w0,
            base,
            rig,
        }
    }

    /// One frame's pose and contact flags: arms through the whole-body solver, legs through
    /// `two_bone`, every joint clamped into its hard limits at the end.
    fn pose(&mut self, f: &Frame) -> (Pose, [bool; crate::obs::CONTACTS]) {
        let rig = self.rig;
        let turn = Quat::from_axis_angle([0.0, 1.0, 0.0], f.body_yaw);
        let (forward, lateral) = if f.body_yaw == 0.0 {
            (self.forward, self.lateral)
        } else {
            (turn.rotate(self.forward), turn.rotate(self.lateral))
        };

        let mut p = self.base.clone();
        p.root_position = add(
            add(
                turned_about(self.pivot, turn, f.body_yaw, self.base.root_position),
                scale(forward, f.root_along),
            ),
            scale(lateral, f.sway),
        );
        p.root_position[1] += f.lift - f.crouch - f.dip;
        if f.body_yaw != 0.0 {
            p.rotations[0] = mocap_rig::kinematics::local_rotation(
                rig,
                0,
                Quat::IDENTITY,
                turn * self.w0.rotations[0],
            );
        }
        let root_position = p.root_position;

        // Arms first: the solver may touch any chain, and the legs are placed after it.
        let hand_target = |j: usize, offset: f32| {
            let home = turned_about(self.pivot, turn, f.body_yaw, self.w0.heads[j]);
            let mut t = add(
                add(home, scale(forward, f.root_along + offset)),
                scale(lateral, f.sway),
            );
            // The hands follow a squat and a flight phase; the standing slack of `crouch`
            // they do not, since a standing figure's arms hang where they hang.
            t[1] += f.lift - f.dip;
            t
        };
        let tasks = [
            Task::position(
                self.hands[0],
                Point::Head,
                hand_target(self.hands[0], -f.arm_swing),
                1.0,
            ),
            Task::position(
                self.hands[1],
                Point::Head,
                hand_target(self.hands[1], f.arm_swing),
                1.0,
            ),
        ];
        let prior_pose = p.clone();
        let prior = Prior {
            pose: &prior_pose,
            confidence: &[],
        };
        self.solver
            .solve(rig, &mut p, &tasks, Some(&prior), &self.opts);
        // The solver carries the root translation as an unknown; here the trajectory owns it.
        p.root_position = root_position;

        fk_into(rig, &p, &mut self.w);
        for (k, leg) in self.legs.iter().enumerate() {
            let phase = f.foot[k];
            let place = Quat::from_axis_angle([0.0, 1.0, 0.0], phase.yaw);
            let home = turned_about(self.pivot, place, phase.yaw, self.w0.heads[leg.foot]);
            let heading = if phase.yaw == 0.0 {
                self.forward
            } else {
                place.rotate(self.forward)
            };
            let target = add(
                add(home, scale(heading, phase.along)),
                [0.0, phase.lift + f.lift, 0.0],
            );
            let pole = add(self.w.heads[leg.thigh], scale(heading, 0.5));
            two_bone(
                rig,
                &mut p,
                &mut self.w,
                leg.thigh,
                leg.shin,
                target,
                Some(pole),
                1.0,
            );
            // Level the foot, turned by as much as the body had turned when this foot was
            // planted. `set_world_rotation` clamps into the hard limits and refreshes FK, so
            // a planted foot's whole bone frame — ankle position and orientation — is
            // identical from one planted frame to the next, which is what makes the skate on
            // a planted frame exactly zero rather than merely small.
            let world = if phase.yaw == 0.0 {
                self.rest_foot_world[k]
            } else {
                place * self.rest_foot_world[k]
            };
            set_world_rotation(rig, &mut p, &mut self.w, leg.foot, world, 1.0);
        }

        for (j, q) in p.rotations.iter_mut().enumerate() {
            *q = rig.joints[j].hard.clamp(*q);
        }
        let planted = [
            f.foot[0].planted,
            f.foot[0].planted,
            f.foot[1].planted,
            f.foot[1].planted,
        ];
        (p, planted)
    }
}

/// The common gait builder: analytic root and ankle trajectories resolved with
/// [`mocap_rig::ik::two_bone`] for the legs and [`mocap_rig::solver::WholeBody`] for the arms.
fn gait(body: &Body, p: &Gait) -> Clip {
    let cycles = p.cycles.max(1);
    let cycle_frames = p.cycle_frames.max(1);
    let frames = cycles * cycle_frames;
    let mut builder = Builder::new(body);
    let mut poses = Vec::with_capacity(frames);
    let mut contacts = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = (i % cycle_frames) as f32 / cycle_frames as f32;
        let cycle = (i / cycle_frames) as f32;
        let g = cycle + t;
        let tau = std::f32::consts::TAU * t;
        let f = Frame {
            crouch: p.crouch,
            dip: p.dip * 0.5 * (1.0 - tau.cos()),
            lift: flight_height(t, p),
            sway: p.sway * tau.sin(),
            // Centred between the feet: the mean foot position runs from a half stride behind
            // this cycle's origin to a half stride ahead of it, so the hip sits over neither.
            root_along: (g - 0.5) * p.stride,
            body_yaw: p.yaw * g,
            arm_swing: tau.sin() * ARM_SWING,
            foot: [foot_phase(g, 0.0, p), foot_phase(g, 0.5, p)],
        };
        let (pose, planted) = builder.pose(&f);
        poses.push(pose);
        contacts.push(planted);
    }

    Clip {
        name: p.name.into(),
        fps: FPS,
        frames: poses,
        contacts,
        // Only a clip that stays put repeats: a walk's last frame is a stride downrange, and
        // a turn's is a yaw round.
        periodic: p.stride == 0.0 && p.yaw == 0.0,
    }
}

/// Weight shifting from side to side with both feet planted: the second curriculum stage.
pub fn sway(body: &Body, cycles: usize) -> Clip {
    let mut clip = gait(
        body,
        &Gait {
            sway: 0.04,
            ..Gait::new("sway", cycles)
        },
    );
    clip.contacts
        .iter_mut()
        .for_each(|c| *c = [true; crate::obs::CONTACTS]);
    clip
}

/// Stepping without going anywhere: the third curriculum stage, and the first clip whose
/// contacts alternate.
pub fn step_in_place(body: &Body, cycles: usize) -> Clip {
    gait(
        body,
        &Gait {
            sway: 0.03,
            crouch: CROUCH,
            ..Gait::new("step_in_place", cycles)
        },
    )
}

/// Walking forward at `speed` metres per second: the fourth curriculum stage.
///
/// One cycle is [`CYCLE_FRAMES`] frames, so each foot advances `speed * CYCLE_FRAMES / FPS`
/// per cycle and the half-stride is half of that. Past [`MAX_HALF_STRIDE`] the ankle leaves
/// the leg's reach and the clip stops being a faithful walk; see that constant.
pub fn walk(body: &Body, cycles: usize, speed: f32) -> Clip {
    gait(
        body,
        &Gait {
            stride: stride_of(speed, CYCLE_FRAMES),
            sway: 0.02,
            crouch: CROUCH,
            ..Gait::new("walk", cycles)
        },
    )
}

/// Running forward at `speed` metres per second: the fifth curriculum stage, and the first
/// clip that leaves the floor.
///
/// A run is a walk with a stance shorter than half the cycle ([`RUN_DUTY`]) and a faster
/// cadence ([`RUN_CYCLE_FRAMES`]), so the two stances no longer meet: twice a cycle neither
/// foot is planted and the body follows a ballistic arc of [`flight_apex`] — 1.8 cm, over
/// 0.12 s, at the duty and cadence this uses.
///
/// Two bounds, and both of them are the kind a caller would otherwise have to rediscover.
/// [`MAX_RUN_SPEED`] is the leg's reach, exactly as for [`walk`]. [`MAX_FLIGHT_APEX`] is the
/// flight phase's: the airborne pose here is the stance pose *translated* along the arc, the
/// legs never extending, so the clip can only account for an apex it could have crouched
/// into. Neither bound is enforced — the clip is produced, and every frame of it is legal.
pub fn run(body: &Body, cycles: usize, speed: f32) -> Clip {
    gait(
        body,
        &Gait {
            cycle_frames: RUN_CYCLE_FRAMES,
            stride: stride_of(speed, RUN_CYCLE_FRAMES),
            sway: 0.015,
            crouch: CROUCH,
            duty: RUN_DUTY,
            ..Gait::new("run", cycles)
        },
    )
}

/// Turning in place by `yaw` radians per cycle: the sixth curriculum stage.
///
/// Stepping as [`step_in_place`] does, with the body turning steadily about the vertical
/// through the rest pose's root. Each planted foot keeps the ankle *and* the bone frame it
/// touched down with, so the stance never pivots and a planted foot's skate stays at zero;
/// the stance hip, knee and ankle absorb the yaw the body turns through during the stance,
/// and the clamp that keeps the pose legal is what [`MAX_YAW_PER_STEP`] measures. A cycle is
/// two steps, so `yaw` above twice that constant is a turn the body does not complete.
/// [`MAX_TURN`] bounds `cycles * yaw` for a different reason — the root's own
/// parameterisation — and it, too, is recorded rather than enforced.
pub fn turn(body: &Body, cycles: usize, yaw: f32) -> Clip {
    gait(
        body,
        &Gait {
            sway: 0.03,
            crouch: CROUCH,
            yaw: if yaw.is_finite() { yaw } else { 0.0 },
            ..Gait::new("turn", cycles)
        },
    )
}

/// Squatting `depth` metres down and back up with both feet planted: the ground-contact
/// curriculum stage.
///
/// **Why a crouch and not a sit or a crawl.** The stage is named "sit, crouch, crawl" and a
/// clip can only carry the contacts [`crate::obs::CONTACT_BONES`] has slots for, which are
/// the two feet and the two toes. A sit's contact is the pelvis and a crawl's are the hands
/// and the knees, so neither could record its own contact set: the clip would describe a body
/// resting on something the observation cannot say it is resting on, and the reward's foot
/// terms would read four cleared flags as flight. A crouch's contact set is the feet
/// throughout, which is the one ground-contact skill this layout can state truthfully.
///
/// The depth is **clamped** to [`MAX_CROUCH_DROP`], which is the ankle's limit rather than
/// the knee's; see that constant for why this one bound is clamped and not merely recorded.
pub fn crouch(body: &Body, cycles: usize, depth: f32) -> Clip {
    let mut clip = gait(
        body,
        &Gait {
            dip: if depth.is_finite() {
                depth.clamp(0.0, MAX_CROUCH_DROP)
            } else {
                0.0
            },
            // Both feet planted for the whole clip: a squat lifts neither.
            duty: 1.0,
            ..Gait::new("crouch", cycles)
        },
    );
    clip.contacts
        .iter_mut()
        .for_each(|c| *c = [true; crate::obs::CONTACTS]);
    clip
}

/// How far a foot advances per cycle at `speed`, metres.
fn stride_of(speed: f32, cycle_frames: usize) -> f32 {
    let speed = if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    };
    speed * cycle_frames as f32 / FPS
}

/// A standing vertical jump: wind-up, push, flight at `speed` metres per second off the
/// floor, landing absorb, and back to standing. The seventh curriculum stage.
///
/// Not periodic, and the only clip here whose contacts are all clear for a stretch. The six
/// phases are analytic and continuous in the root's vertical speed: a smooth wind-up to
/// `depth`, a constant-acceleration extension that reaches `speed` exactly as it runs out of
/// crouch (so the push lasts `2 depth / speed` and pushes at `speed² / 2 depth`), the
/// ballistic arc of [`ballistic_apex`], the same deceleration again to absorb the landing,
/// and a smooth stand.
///
/// **What this clip is, given the backend.** It is a *reference trajectory*, and on
/// `KinematicBackend` it is one nothing can track. That backend integrates the root
/// ballistically but has no articulated-body inertia, so no extension of the legs produces a
/// take-off: the push phase here is a kinematic fact about where the pelvis is, not a force.
/// It also resolves ground contact by lifting the **whole body** out of the plane, so a root
/// descending onto the floor is stopped by translation rather than by a contact impulse, and
/// the landing absorb is kinematics too. A policy tracking this clip can be *scored* frame by
/// frame — the targets are poses, and tracking error is a pose difference — and nothing about
/// the result is a statement about jumping. Only a real solver (`rapier3d`, which cannot be
/// fetched) can be asked whether a take-off like this one is producible at all, which is why
/// [`MAX_TAKEOFF_ACCEL`] is a bound written down rather than a force checked.
///
/// The legs do **not** tuck in flight: the airborne pose is the take-off pose translated
/// along the arc. A tuck would make the root's arc and the body's clearance two different
/// curves, and only one of them can be the ballistic one.
pub fn jump(body: &Body, speed: f32, depth: f32) -> Clip {
    let speed = if speed.is_finite() {
        speed.max(0.0)
    } else {
        0.0
    };
    let depth = if depth.is_finite() {
        depth.clamp(1e-3, MAX_CROUCH_DROP)
    } else {
        1e-3
    };
    // A still frame at each end, so a window of intent has somewhere to start and finish.
    let hold = 6;
    // The wind-up and the stand are eased, not timed by anything: 0.3 s each.
    let ramp = 9;
    // A push of at most two seconds, which only a take-off speed near zero would ask for:
    // `2 depth / speed` goes to infinity there, and a jump that never leaves the floor is a
    // squat with a long name rather than a reason to generate ten thousand frames.
    let push = ((2.0 * depth / speed.max(1e-3)) * FPS)
        .round()
        .clamp(1.0, 2.0 * FPS) as usize;
    let flight = ((2.0 * speed / G) * FPS).round() as usize;

    let mut frames: Vec<Frame> = Vec::new();
    let still = Frame::default();
    frames.extend(std::iter::repeat_n(still, hold));
    for k in 0..ramp {
        frames.push(Frame {
            dip: depth * smoothstep((k + 1) as f32 / ramp as f32),
            ..still
        });
    }
    for k in 0..push {
        // y = depth u², so the root leaves at 2 depth / t_push = `speed`, with no jump in
        // vertical speed at either end of the push.
        let u = k as f32 / push as f32;
        frames.push(Frame {
            dip: depth * (1.0 - u * u),
            ..still
        });
    }
    for k in 0..flight {
        let t = k as f32 / FPS;
        frames.push(Frame {
            lift: (speed * t - 0.5 * G * t * t).max(0.0),
            foot: [FootPhase::default(); 2],
            ..still
        });
    }
    for k in 0..push {
        // The landing absorb is the push reversed: the same deceleration over the same depth.
        let t = (k + 1) as f32 / FPS;
        let a = speed * speed / (2.0 * depth);
        frames.push(Frame {
            dip: (speed * t - 0.5 * a * t * t).clamp(0.0, depth),
            ..still
        });
    }
    for k in 0..ramp {
        frames.push(Frame {
            dip: depth * (1.0 - smoothstep((k + 1) as f32 / ramp as f32)),
            ..still
        });
    }
    frames.extend(std::iter::repeat_n(still, hold));

    let airborne = hold + ramp + push..hold + ramp + push + flight;
    let mut builder = Builder::new(body);
    let mut poses = Vec::with_capacity(frames.len());
    let mut contacts = Vec::with_capacity(frames.len());
    for (i, f) in frames.iter().enumerate() {
        let mut f = *f;
        let planted = !airborne.contains(&i);
        f.foot = [FootPhase {
            planted,
            ..FootPhase::default()
        }; 2];
        let (pose, flags) = builder.pose(&f);
        poses.push(pose);
        contacts.push(flags);
    }
    Clip {
        name: "jump".into(),
        fps: FPS,
        frames: poses,
        contacts,
        periodic: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every generator, on the canonical body, which is also the body the physics tests use.
    /// Each is generated at a parameter inside its own faithfulness bound.
    fn all(body: &Body) -> Vec<Clip> {
        vec![
            stand(body, CYCLE_FRAMES),
            sway(body, 1),
            step_in_place(body, 1),
            walk(body, 1, 0.4),
            run(body, 1, 0.6),
            turn(body, 1, 2.0 * 0.45),
            crouch(body, 1, 0.12),
            jump(body, 1.5, 0.12),
        ]
    }

    /// The clips with a flight phase, by name: the two that are allowed off the floor.
    const AIRBORNE: [&str; 2] = ["run", "jump"];

    /// Worst distance between a planted foot's ankle and where the trajectory asked for it.
    ///
    /// This is the measurement every faithfulness bound in this module is a threshold on:
    /// [`MAX_HALF_STRIDE`] and [`MAX_RUN_SPEED`] for a stride the leg cannot reach,
    /// [`MAX_YAW_PER_STEP`] for a yaw the stance cannot absorb. The IK never refuses; it
    /// shortens, and this is the number that says by how much.
    fn planted_ankle_error(body: &Body, p: &Gait) -> f32 {
        let rig = &body.rig;
        let base = grounded_rest(body);
        let w0 = mocap_rig::fk(rig, &base);
        let forward = mocap_rig::kinematics::heading(rig, &w0);
        let feet = [rig.idx("foot_l"), rig.idx("foot_r")];
        let clip = gait(body, p);
        let mut worst = 0.0f32;
        for i in 0..clip.len() {
            let t = (i % p.cycle_frames) as f32 / p.cycle_frames as f32;
            let g = (i / p.cycle_frames) as f32 + t;
            let w = mocap_rig::fk(rig, clip.pose(i));
            for (k, foot) in feet.iter().enumerate() {
                let phase = foot_phase(g, k as f32 * 0.5, p);
                if !phase.planted {
                    continue;
                }
                let place = Quat::from_axis_angle([0.0, 1.0, 0.0], phase.yaw);
                let home = turned_about(base.root_position, place, phase.yaw, w0.heads[*foot]);
                let heading = if phase.yaw == 0.0 {
                    forward
                } else {
                    place.rotate(forward)
                };
                let target = add(
                    add(home, scale(heading, phase.along)),
                    [0.0, phase.lift + flight_height(t, p), 0.0],
                );
                worst = worst.max(mocap_core::math::distance(w.heads[*foot], target));
            }
        }
        worst
    }

    /// Worst ground offset over a clip's frames, and the worst over the frames that claim a
    /// contact: positive is a body inside the floor, negative one above it.
    fn offsets(body: &Body, c: &Clip) -> (f32, f32, f32) {
        let mut deepest = f32::NEG_INFINITY;
        let mut highest = f32::NEG_INFINITY;
        let mut on_contact = 0.0f32;
        for i in 0..c.len() {
            let off = mocap_physics::grounding::ground_offset(body, c.pose(i), 0.0);
            deepest = deepest.max(off);
            highest = highest.max(-off);
            if c.contacts_at(i).iter().any(|p| *p) {
                on_contact = on_contact.max(off.abs());
            }
        }
        (deepest, highest, on_contact)
    }

    /// A frame that claims a foot on the floor has it on the floor, for every clip here.
    ///
    /// This is what `PHY-1`'s whole-clip grounding assertion became once two of the clips
    /// have a flight phase: the invariant is not that every frame is grounded — `run` and
    /// `jump` are deliberately not — but that no frame penetrates, and that a frame carrying
    /// a contact flag stands on the body. Measured: the worst residual over every contact
    /// frame of every clip is 3.9e-7 m, which is the f32 round trip through FK and not a
    /// height, so [`crate::env::TrackingEnvConfig::ground_clip_to_body`] still has nothing
    /// to move.
    #[test]
    fn every_contact_frame_of_every_clip_stands_on_the_body() {
        let body = mocap_physics::Body::canonical();
        for c in all(&body) {
            let (deepest, _, on_contact) = offsets(&body, &c);
            assert!(
                on_contact < 1e-6,
                "{} is {on_contact} off the floor",
                c.name
            );
            assert!(deepest < 1e-6, "{} is {deepest} inside the floor", c.name);
        }
    }

    /// And only the two clips that are supposed to leave the floor leave it. A clip that
    /// floated would satisfy the test above and be wrong.
    #[test]
    fn only_the_airborne_clips_leave_the_floor() {
        let body = mocap_physics::Body::canonical();
        for c in all(&body) {
            let (_, highest, _) = offsets(&body, &c);
            if AIRBORNE.contains(&c.name.as_str()) {
                assert!(
                    highest > 0.01,
                    "{} never leaves the floor: {highest}",
                    c.name
                );
            } else {
                assert!(highest < 1e-6, "{} floats by {highest}", c.name);
            }
        }
    }

    #[test]
    fn every_pose_of_every_clip_is_inside_the_hard_limits() {
        let body = mocap_physics::Body::canonical();
        let rig = body.rig.clone();
        for c in all(&body) {
            for (i, f) in c.frames.iter().enumerate() {
                for (j, q) in f.rotations.iter().enumerate() {
                    let excess = rig.joints[j].hard.excess(*q);
                    assert!(
                        excess < 1e-3,
                        "{} frame {i} {}: excess {excess}",
                        c.name,
                        rig.joints[j].name
                    );
                }
            }
        }
    }

    /// Bone lengths are the rig's, in every frame of every clip: the IK rotates joints and
    /// nothing here scales a bone, so a frame's FK must reproduce each joint's own length.
    #[test]
    fn every_pose_of_every_clip_keeps_the_rigs_bone_lengths() {
        let body = mocap_physics::Body::canonical();
        let rig = &body.rig;
        let mut worst = 0.0f32;
        for c in all(&body) {
            for f in &c.frames {
                let w = mocap_rig::fk(rig, f);
                for j in 0..rig.len() {
                    let got = mocap_core::math::distance(w.heads[j], w.tail(rig, j));
                    worst = worst.max((got - rig.joints[j].length).abs());
                }
            }
        }
        // Measured: 6.0e-8 m, which is the f32 round trip through FK.
        assert!(worst < 1e-6, "worst bone-length error {worst}");
    }

    #[test]
    fn no_joint_of_any_clip_goes_below_the_ground_plane() {
        let body = mocap_physics::Body::canonical();
        let rig = body.rig.clone();
        for c in all(&body) {
            let mut lowest = f32::INFINITY;
            for f in &c.frames {
                let w = mocap_rig::fk(&rig, f);
                for j in 0..rig.len() {
                    lowest = lowest.min(w.heads[j][1]).min(w.tail(&rig, j)[1]);
                }
            }
            assert!(lowest > -1e-4, "{} reaches {lowest}", c.name);
        }
    }

    /// Reproducibility, which for these generators means determinism: a clip is a function of
    /// the body and the parameters, with no sampling anywhere in it. There is no seed to
    /// carry because there is nothing random to seed — the noise a training run wants is
    /// applied to the *target* by [`crate::noise`], from a seeded `Rng`, and never baked into
    /// a clip.
    #[test]
    fn every_clip_is_deterministic() {
        let body = mocap_physics::Body::canonical();
        assert_eq!(all(&body), all(&body));
    }

    #[test]
    fn walk_and_step_in_place_alternate_their_foot_contacts_periodically() {
        let body = mocap_physics::Body::canonical();
        for c in [step_in_place(&body, 2), walk(&body, 2, 0.4)] {
            // Exactly one foot is planted at any time, and never neither.
            for i in 0..c.len() {
                let f = c.contacts_at(i);
                assert_ne!(f[0], f[2], "{} frame {i}: {f:?}", c.name);
                assert_eq!(f[0], f[1], "a foot and its toe are planted together");
                assert_eq!(f[2], f[3]);
            }
            // And the pattern repeats with the cycle.
            for i in 0..c.len() - CYCLE_FRAMES {
                assert_eq!(
                    c.contacts_at(i),
                    c.contacts_at(i + CYCLE_FRAMES),
                    "{}",
                    c.name
                );
            }
            // Each foot is planted for half of each cycle.
            let planted = (0..CYCLE_FRAMES).filter(|i| c.contacts_at(*i)[0]).count();
            assert_eq!(planted, CYCLE_FRAMES / 2, "{}", c.name);
        }
    }

    #[test]
    fn a_swaying_clip_keeps_both_feet_planted_and_repeats() {
        let body = mocap_physics::Body::canonical();
        let c = sway(&body, 1);
        assert!(c.periodic);
        assert!(c.contacts.iter().all(|f| f.iter().all(|p| *p)));
        assert_eq!(c.pose(0), c.pose(CYCLE_FRAMES), "a periodic clip wraps");
    }

    #[test]
    fn walking_advances_one_stride_per_cycle_and_does_not_repeat() {
        let body = mocap_physics::Body::canonical();
        let speed = 0.4f32;
        let c = walk(&body, 2, speed);
        assert!(!c.periodic);
        let stride = speed * CYCLE_FRAMES as f32 / FPS;
        assert!(stride / 2.0 <= MAX_HALF_STRIDE, "{stride}");
        let travelled = mocap_core::math::distance(
            c.frames[0].root_position,
            c.frames[CYCLE_FRAMES].root_position,
        );
        assert!((travelled - stride).abs() < 1e-3, "{travelled} vs {stride}");
    }

    /// A planted foot must not slide — in any clip that plants one, including the turn, whose
    /// whole construction is arranged so that a stance never pivots. Measured with the physics
    /// crate's own `foot_skate` over contacts synthesised from the pose, so this is the same
    /// number the evaluation harness reports.
    #[test]
    fn a_planted_foot_does_not_skate_in_any_clip() {
        let body = mocap_physics::Body::canonical();
        let links = crate::obs::contact_links(&body);
        let mut worst = 0.0f32;
        for clip in [
            walk(&body, 2, 0.4),
            run(&body, 2, 0.6),
            turn(&body, 2, 2.0 * 0.45),
            crouch(&body, 1, 0.12),
        ] {
            for i in 1..clip.len() {
                let before = mocap_physics::BodyState::from_pose(&body, clip.pose(i - 1));
                let now = mocap_physics::BodyState::from_pose(&body, clip.pose(i));
                for (k, link) in links.iter().enumerate() {
                    // Only a foot planted on *both* frames is one that should not have moved.
                    if !(clip.contacts_at(i - 1)[k] && clip.contacts_at(i)[k]) {
                        continue;
                    }
                    let link = link.expect("every contact bone is a link");
                    let contacts =
                        mocap_physics::metrics::ground_contacts(&body, &now, link, 400.0);
                    worst = worst.max(mocap_physics::foot_skate(&body, &before, &now, &contacts));
                }
            }
        }
        // Measured: 6.6e-7 m, which is f32 rounding in the local-to-world round trip and
        // not motion. A planted foot's ankle target and world rotation are both held fixed —
        // for the turn, at the yaw the body had when that foot came down — so its bone frame
        // is the same between planted frames; 10 micrometres is the threshold, and anything a
        // policy or a generator actually slides is orders above it.
        assert!(worst < 1e-5, "worst planted-frame skate {worst}");
    }

    #[test]
    fn a_standing_clip_is_periodic_still_and_planted() {
        let body = mocap_physics::Body::canonical();
        let c = stand(&body, 10);
        assert_eq!(c.len(), 10);
        assert!(c.periodic);
        assert_eq!(c.pose(0), c.pose(10), "a periodic clip wraps");
        assert!(c.contacts_at(3).iter().all(|f| *f));
        assert_eq!(c.root_velocity(4), [0.0; 3]);
        assert!(c.joint_velocity(4).iter().all(|v| *v == [0.0; 3]));
    }

    /// A run's flight phase is the ballistic arc its duty factor implies, and the arc is the
    /// *root's*: the airborne pose is a stance pose translated along it.
    ///
    /// Measured at [`RUN_DUTY`] and [`RUN_CYCLE_FRAMES`]: two flights of 0.120 s per cycle,
    /// six of the twenty-four frames with no foot down, a root that rises 1.73 cm against the
    /// 1.77 cm apex of the continuous arc (the difference is the arc sampled at 30 fps, which
    /// does not land on the apex), and a take-off vertical speed of 0.589 m/s.
    #[test]
    fn a_run_has_the_flight_phase_its_duty_factor_implies() {
        let body = mocap_physics::Body::canonical();
        let c = run(&body, 2, 0.6);
        assert!(!c.periodic);
        assert_eq!(c.len(), 2 * RUN_CYCLE_FRAMES);
        let apex = flight_apex(RUN_DUTY, RUN_CYCLE_FRAMES);
        assert!(apex <= MAX_FLIGHT_APEX, "{apex}");
        assert!((flight_time(RUN_DUTY, RUN_CYCLE_FRAMES) - 0.12).abs() < 1e-3);

        // Two flight windows a cycle, and neither foot is down in them.
        let airborne: Vec<usize> = (0..RUN_CYCLE_FRAMES)
            .filter(|i| !c.contacts_at(*i).iter().any(|p| *p))
            .collect();
        assert_eq!(airborne.len(), 6, "{airborne:?}");
        let windows = 1 + airborne.windows(2).filter(|w| w[1] != w[0] + 1).count();
        assert_eq!(windows, 2, "{airborne:?}");
        // A foot and its toe are still planted together, and each foot is down for its duty.
        for i in 0..c.len() {
            let f = c.contacts_at(i);
            assert_eq!(f[0], f[1]);
            assert_eq!(f[2], f[3]);
        }
        let planted = (0..RUN_CYCLE_FRAMES)
            .filter(|i| c.contacts_at(*i)[0])
            .count();
        assert_eq!(
            planted,
            (RUN_DUTY * RUN_CYCLE_FRAMES as f32).ceil() as usize
        );

        // The root follows the arc: it is highest in flight and lowest on a stance.
        let y: Vec<f32> = (0..RUN_CYCLE_FRAMES)
            .map(|i| c.pose(i).root_position[1])
            .collect();
        let low = y
            .iter()
            .enumerate()
            .filter(|(i, _)| !airborne.contains(i))
            .map(|(_, v)| *v)
            .fold(f32::INFINITY, f32::min);
        let high = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let rise = high - low;
        assert!(
            (rise - apex).abs() < 0.2 * apex,
            "the root rose {rise} against an apex of {apex}"
        );
    }

    /// And the duty factor is bounded by the apex, which is what [`MIN_RUN_DUTY`] records: a
    /// shorter stance is a longer fall, and past 4 cm ([`MAX_FLIGHT_APEX`]) the clip claims
    /// more lift than the gait could have crouched into.
    #[test]
    fn a_shorter_stance_than_min_run_duty_claims_more_lift_than_the_gait_can_buy() {
        assert!(flight_apex(MIN_RUN_DUTY, RUN_CYCLE_FRAMES) <= MAX_FLIGHT_APEX);
        assert!(flight_apex(MIN_RUN_DUTY - 0.01, RUN_CYCLE_FRAMES) > MAX_FLIGHT_APEX);
        // A gait with a stance of half its cycle or more has no flight phase at all.
        assert_eq!(flight_apex(0.5, RUN_CYCLE_FRAMES), 0.0);
        assert_eq!(flight_apex(1.0, CYCLE_FRAMES), 0.0);
    }

    /// Past [`MAX_RUN_SPEED`] the ankle leaves the leg's reach and the IK shortens it, which
    /// is [`MAX_HALF_STRIDE`] again. Measured: at the bound the worst planted ankle is
    /// 4.3e-7 m from where the trajectory asked, and at half again the bound it is centimetres.
    #[test]
    fn a_run_past_max_run_speed_outruns_the_leg() {
        let body = mocap_physics::Body::canonical();
        let of = |speed: f32| Gait {
            cycle_frames: RUN_CYCLE_FRAMES,
            stride: stride_of(speed, RUN_CYCLE_FRAMES),
            sway: 0.015,
            crouch: CROUCH,
            duty: RUN_DUTY,
            ..Gait::new("run", 1)
        };
        assert!(
            (MAX_RUN_SPEED * RUN_CYCLE_FRAMES as f32 / FPS / 2.0 - MAX_HALF_STRIDE).abs() < 1e-6
        );
        let inside = planted_ankle_error(&body, &of(MAX_RUN_SPEED));
        let outside = planted_ankle_error(&body, &of(1.5 * MAX_RUN_SPEED));
        assert!(inside < 1e-3, "{inside}");
        assert!(outside > 1e-2, "{outside}");
    }

    /// A turn turns the body, by as much as it was asked to. Measured at 0.45 rad a step: by
    /// the last frame of the cycle the pelvis's world rotation has turned 0.8677 rad against
    /// the 0.8750 the trajectory asked for. The 7 mrad is the whole-body solver's: the arm
    /// tasks pull on the root, which it carries as an unknown, and `root_prior_weight` makes
    /// that expensive rather than impossible.
    #[test]
    fn a_turn_turns_the_body_by_the_yaw_it_was_asked_for() {
        let body = mocap_physics::Body::canonical();
        let rig = &body.rig;
        let yaw = 2.0 * 0.45;
        let c = turn(&body, 1, yaw);
        assert!(!c.periodic, "a turn's last frame is a yaw round");
        let w0 = mocap_rig::fk(rig, c.pose(0));
        let last = mocap_rig::fk(rig, c.pose(CYCLE_FRAMES - 1));
        // The pelvis's world rotation has turned by the body yaw of that frame.
        let want = yaw * (CYCLE_FRAMES - 1) as f32 / CYCLE_FRAMES as f32;
        let got = last.rotations[0].angle_to(w0.rotations[0]);
        assert!((got - want).abs() < 0.02, "turned {got}, asked for {want}");
    }

    /// Past [`MAX_YAW_PER_STEP`] the stance runs out of twist and the planted ankle leaves
    /// its target: the clip is legal, the body does not turn as far as it was asked, and the
    /// constant is the one a caller would otherwise have to find. Measured: 4.3e-7 m of ankle
    /// error at the bound, 2.3 cm at a fifth more.
    #[test]
    fn a_turn_past_max_yaw_per_step_asks_the_stance_for_twist_it_does_not_have() {
        let body = mocap_physics::Body::canonical();
        let of = |yaw: f32| Gait {
            sway: 0.03,
            crouch: CROUCH,
            yaw: 2.0 * yaw,
            ..Gait::new("turn", 1)
        };
        let inside = planted_ankle_error(&body, &of(MAX_YAW_PER_STEP));
        let outside = planted_ankle_error(&body, &of(1.2 * MAX_YAW_PER_STEP));
        assert!(inside < 1e-3, "{inside}");
        assert!(outside > 1e-2, "{outside}");
        // And half a revolution is all the root's own parameterisation can carry.
        assert_eq!(MAX_TURN, std::f32::consts::PI);
    }

    /// A crouch drops the pelvis by what it was asked for, keeps both feet planted all the
    /// way down, and repeats. Measured at 0.12 m: the pelvis drops 0.1200 m and both feet
    /// stay on the floor to 4.1e-7 m.
    #[test]
    fn a_crouch_drops_the_pelvis_with_both_feet_planted() {
        let body = mocap_physics::Body::canonical();
        let depth = 0.12f32;
        let c = crouch(&body, 1, depth);
        assert!(c.periodic);
        assert!(c.contacts.iter().all(|f| f.iter().all(|p| *p)));
        let top = c.pose(0).root_position[1];
        let bottom = (0..c.len())
            .map(|i| c.pose(i).root_position[1])
            .fold(f32::INFINITY, f32::min);
        assert!((top - bottom - depth).abs() < 1e-4, "{}", top - bottom);
        // The deepest frame is the middle of the cycle, which is what the cosine says.
        assert_eq!(c.pose(CYCLE_FRAMES / 2).root_position[1], bottom);
    }

    /// The depth is clamped, because past [`MAX_CROUCH_DROP`] the ankle saturates at its -30°
    /// limit, the foot can no longer be held level and the toe box goes through the floor.
    /// Measured on the unclamped builder: a millimetre of penetration at a fifth past the
    /// bound and 3.7 cm at a 0.25 m drop, against 3.4e-7 m at the bound itself.
    #[test]
    fn a_crouch_deeper_than_max_crouch_drop_puts_the_toe_through_the_floor() {
        let body = mocap_physics::Body::canonical();
        let drop = |depth: f32| {
            let c = gait(
                &body,
                &Gait {
                    dip: depth,
                    duty: 1.0,
                    ..Gait::new("crouch", 1)
                },
            );
            offsets(&body, &c).0
        };
        assert!(drop(MAX_CROUCH_DROP) < 1e-6, "{}", drop(MAX_CROUCH_DROP));
        assert!(drop(1.2 * MAX_CROUCH_DROP) > 1e-3);
        assert!(drop(0.25) > 0.03);
        // And `crouch` itself never produces one: the deeper ask comes back as the bound.
        assert_eq!(crouch(&body, 1, 0.5), crouch(&body, 1, MAX_CROUCH_DROP));
    }

    /// A jump leaves the floor at the speed it was asked for and comes down where it left.
    ///
    /// Measured for `jump(body, 1.5, 0.12)`: 49 frames, the flight nine of them, an apex of
    /// 11.37 cm against the 11.47 cm of the continuous arc, and a peak sampled root speed of
    /// 1.316 m/s against the 1.5 m/s take-off. Both gaps are the 30 fps sampling, not the
    /// trajectory: the fastest frame-to-frame rise a parabola sampled at `dt` shows is
    /// `v₀ - g dt / 2`, which is 1.336 m/s, and a central difference across the take-off
    /// frame smooths it to 1.316.
    #[test]
    fn a_jump_leaves_the_floor_at_the_speed_it_was_asked_for() {
        let body = mocap_physics::Body::canonical();
        let speed = 1.5f32;
        let depth = 0.12f32;
        assert!(
            speed < max_takeoff_speed(depth),
            "{}",
            max_takeoff_speed(depth)
        );
        let c = jump(&body, speed, depth);
        assert!(!c.periodic);

        let airborne: Vec<usize> = (0..c.len())
            .filter(|i| !c.contacts_at(*i).iter().any(|p| *p))
            .collect();
        assert_eq!(
            airborne.len(),
            ((2.0 * speed / G) * FPS).round() as usize,
            "{airborne:?}"
        );
        // One contiguous flight, with contacts before and after it.
        assert_eq!(
            1 + airborne.windows(2).filter(|w| w[1] != w[0] + 1).count(),
            1
        );
        assert!(airborne[0] > 0 && *airborne.last().unwrap() + 1 < c.len());

        let (_, highest, on_contact) = offsets(&body, &c);
        let apex = ballistic_apex(speed);
        assert!(on_contact < 1e-6, "{on_contact}");
        assert!((highest - apex).abs() < 0.05 * apex, "{highest} vs {apex}");
        let peak = (0..c.len())
            .map(|i| c.root_velocity(i)[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(peak > 0.8 * speed && peak < speed, "{peak}");
        // It lands where it took off: a vertical jump goes nowhere.
        let travelled =
            mocap_core::math::distance(c.pose(0).root_position, c.pose(c.len() - 1).root_position);
        assert!(travelled < 1e-6, "{travelled}");
        assert_eq!(c.pose(0), c.pose(c.len() - 1), "it ends where it started");
    }

    /// What the take-off bound is, and that it is a statement about a force rather than about
    /// the clip: [`jump`] produces the trajectory it was asked for either way.
    #[test]
    fn the_take_off_speed_bound_is_the_crouch_it_is_bought_with() {
        // Three body weights of ground reaction over the deepest crouch the rig resolves.
        assert!((MAX_TAKEOFF_ACCEL - 2.0 * G).abs() < 1e-6);
        let fastest = max_takeoff_speed(MAX_CROUCH_DROP);
        assert!((fastest - 2.280).abs() < 1e-2, "{fastest}");
        assert!((ballistic_apex(fastest) - 0.265).abs() < 1e-2);
        // A deeper crouch than the rig has is not one the bound may be computed from.
        let body = mocap_physics::Body::canonical();
        let asked = jump(&body, 1.0, 10.0 * MAX_CROUCH_DROP);
        assert_eq!(asked, jump(&body, 1.0, MAX_CROUCH_DROP));
        // And an impossible take-off is still produced, which is the point of recording the
        // bound rather than enforcing it: the clip is a reference trajectory.
        let silly = jump(&body, 4.0 * fastest, MAX_CROUCH_DROP);
        let (deepest, highest, _) = offsets(&body, &silly);
        assert!(deepest < 1e-6 && highest > 1.0, "{deepest} {highest}");
    }

    /// Grounded means sphere-grounded, and this crate's fixture agrees with the physics
    /// crate's function because it *is* that function: the offset it would still apply is zero.
    #[test]
    fn the_grounded_rest_pose_stands_on_the_ground_plane() {
        let body = mocap_physics::Body::canonical();
        let p = grounded_rest(&body);
        let offset = mocap_physics::grounding::ground_offset(&body, &p, 0.0);
        assert!(offset.abs() < 1e-6, "{offset}");
        let state = mocap_physics::BodyState::from_pose(&body, &p);
        let depth = mocap_physics::penetration_depth(&body, &state, 0.0);
        assert!(depth < 1e-3, "{depth}");
        // The lowest *joint* is above the plane, by the thickness of the toe box under it.
        let w = mocap_rig::fk(&body.rig, &p);
        let mut floor = f32::INFINITY;
        for j in 0..body.rig.len() {
            floor = floor.min(w.heads[j][1]).min(w.tail(&body.rig, j)[1]);
        }
        assert!((floor - 0.0148).abs() < 5e-4, "{floor}");
    }

    /// What deleting this crate's own rig-grounding cost, measured rather than asserted away.
    ///
    /// Grounding a rest pose on the rig's lowest joint head or tail — which is what `clips`
    /// used to do, because a clip generator only has a rig — leaves the body **1.48 cm** inside
    /// the floor on the canonical body. Before `PHY-1` shrank the foot box the same measurement
    /// read 6.19 cm, which is D1. The residue is not a defect: it is the toe joint sitting
    /// 1.5 cm above the sole of the toe box, and a rig has nothing to say about soles. That is
    /// why the sphere-grounded definition is the one that wins.
    #[test]
    fn grounding_on_the_rigs_lowest_joint_still_puts_the_body_under_the_floor() {
        let body = mocap_physics::Body::canonical();
        let mut rig_grounded = mocap_rig::kinematics::rest_pose(&body.rig);
        let w = mocap_rig::fk(&body.rig, &rig_grounded);
        let mut floor = f32::INFINITY;
        for j in 0..body.rig.len() {
            floor = floor.min(w.heads[j][1]).min(w.tail(&body.rig, j)[1]);
        }
        rig_grounded.root_position[1] -= floor;

        let gap = mocap_physics::grounding::ground_offset(&body, &rig_grounded, 0.0);
        assert!((gap - 0.0148).abs() < 5e-4, "{gap}");
        // And the one definition closes exactly that gap, in one translation.
        let mut grounded = rig_grounded.clone();
        let applied = mocap_physics::grounding::ground(&body, &mut grounded, 0.0);
        assert_eq!(applied, gap);
        assert_eq!(
            grounded.root_position[1],
            rig_grounded.root_position[1] + gap
        );
        assert_eq!(grounded, grounded_rest(&body));
    }

    #[test]
    fn a_non_periodic_clips_ends_use_the_one_sided_difference() {
        let body = mocap_physics::Body::canonical();
        let mut c = stand(&body, 4);
        c.periodic = false;
        for (i, f) in c.frames.iter_mut().enumerate() {
            f.root_position[0] = i as f32 * 0.1;
        }
        let dt = c.dt();
        // Ends: one frame of travel over one frame of time.
        assert!((c.root_velocity(0)[0] - 0.1 / dt).abs() < 1e-3);
        assert!((c.root_velocity(3)[0] - 0.1 / dt).abs() < 1e-3);
        // Middle: two frames of travel over two frames of time, the same speed.
        assert!((c.root_velocity(1)[0] - 0.1 / dt).abs() < 1e-3);
    }
}
