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
//! [`walk`], [`run`], [`turn`], [`jump`], [`crouch`], [`sit`] and [`crawl`]. The crawl was
//! the last to land (`RL-12`), and for a reason that was never its generator: it could be
//! *placed* — `mocap_rig::solver::WholeBody` puts both hands and both knees on the floor to
//! 1.7e-7 m — but not *stated* until the contact slots named the links that rest on the floor,
//! the thigh and the fingertip, rather than the shin and the palm.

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

/// What a clip says about one frame's contacts: a stated set, or **no statement at all**.
///
/// The distinction `RL-13` exists for. [`Clip::contacts_at`] used to answer
/// `[false; CONTACTS]` for a clip that carried no contact data, and all-clear is a statement
/// in its own right — [`crate::obs::Support::Flight`], a body in the air — so a clip that had
/// never said anything was read as airborne by the observation, by the skate metric and, since
/// `RL-9`, by the fall guard. Every clip [`crate::clips`] generates fills its vector, so this
/// case arrives with the first clip from outside: a Take-derived one, which is what
/// `mocap rollout` and the bake produce.
///
/// Each consumer decides for itself what to do with [`Unstated`](ClipContacts::Unstated), and
/// the point is that it has to decide: there is no flag set to read out of it, so nothing can
/// get a zero by accident. This is a change to [`Clip`] only — [`crate::obs::CONTACT_BONES`],
/// the contact block's width and the observation layout are untouched, so no checkpoint is
/// invalidated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipContacts {
    /// The clip states this frame's contact set. All clear is a *statement*: nothing is
    /// planted, the body is airborne.
    Stated([bool; crate::obs::CONTACTS]),
    /// The clip states nothing about this frame — it carries no contact data, or none that
    /// reaches this frame. Distinct from `Stated([false; CONTACTS])`, which claims flight.
    Unstated,
}

impl ClipContacts {
    /// The stated flags, or `None` when the clip does not state them. The only way to a flag
    /// set, deliberately: a caller that wants one has to say what it does without one.
    pub fn stated(self) -> Option<[bool; crate::obs::CONTACTS]> {
        match self {
            ClipContacts::Stated(f) => Some(f),
            ClipContacts::Unstated => None,
        }
    }

    pub fn is_stated(self) -> bool {
        matches!(self, ClipContacts::Stated(_))
    }

    /// What the clip says is holding the body up, or `None` when it does not say.
    ///
    /// The observation layer's answer to `RL-13`: [`crate::obs::support`] classifies a *stated*
    /// set into one of [`crate::obs::Support`]'s three cases and is never handed a silence, so
    /// a clip that says nothing cannot come back as [`crate::obs::Support::Flight`]. A caller
    /// that needs a [`Support`](crate::obs::Support) and gets `None` has to decide, which is
    /// the whole of the fix at this layer.
    pub fn support(self) -> Option<crate::obs::Support> {
        self.stated().as_ref().map(crate::obs::support)
    }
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

    /// What this clip **says** about frame `i`'s contacts: a stated set, or no statement at
    /// all ([`ClipContacts`], `RL-13`).
    ///
    /// Not `[false; CONTACTS]` for a clip that carries no contact data, which is what this
    /// used to answer: all-clear is a statement — a flight phase — and a clip that never made
    /// one is a third case. Every generator in this module fills [`Clip::contacts`] on every
    /// frame, so every clip from here is [`ClipContacts::Stated`]; a clip from a Take, from
    /// `mocap rollout` or from the bake need not be.
    pub fn contacts_at(&self, i: usize) -> ClipContacts {
        match self.contacts.get(self.index(i)) {
            Some(f) => ClipContacts::Stated(*f),
            None => ClipContacts::Unstated,
        }
    }

    /// Whether the clip states a contact set for every frame it has.
    ///
    /// A clip is one or the other: the generators here fill the vector frame for frame, and a
    /// clip that carries a *partial* set says nothing about the frames past its end, which
    /// [`Clip::contacts_at`] reports per frame.
    pub fn states_contacts(&self) -> bool {
        self.contacts.len() >= self.frames.len() && !self.frames.is_empty()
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
        contacts: vec![crate::obs::FEET_PLANTED; frames],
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
        // Only the foot slots: a gait plants nothing else, and the pelvis, hand and shin
        // slots `RL-9` added stay clear rather than being filled with `true` for want of a
        // better value (`crate::obs::CONTACT_BONES`).
        let mut planted = [false; crate::obs::CONTACTS];
        planted[0] = f.foot[0].planted;
        planted[1] = f.foot[0].planted;
        planted[2] = f.foot[1].planted;
        planted[3] = f.foot[1].planted;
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
        .for_each(|c| *c = crate::obs::FEET_PLANTED);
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
/// **Why the stage's other two skills are not this builder's.** The stage is named "sit,
/// crouch, crawl", and the reason only a crouch came out of [`Gait`] is that a [`Gait`]
/// describes the pelvis with two scalars, `crouch` and `dip`, both clamped to
/// [`MAX_CROUCH_DROP`] = 0.1323 m because the ankle pins at -30° and the toe box goes through
/// the floor past it. A sit needs the pelvis on the floor: 0.8305 m of drop on the canonical
/// body, **6.3 times** the deepest drop the builder resolves, and reaching it means new ankle
/// targets (the feet forward, the hips flexed) and not a larger number in the same scalar —
/// which is why [`sit`] is written without a [`Builder`] at all. A crawl needs the root
/// *pitched* about 1.571 rad, and [`Gait::yaw`] is the only rotation the builder has: it turns
/// about the vertical.
///
/// So [`crawl`] is written without a [`Builder`] too, around the one thing this builder
/// assumes and a crawl cannot have: a root the trajectory owns. A planted knee is one bone
/// from the hip and leaves the root no freedom, so there the stance thigh's pitch is the
/// trajectory and the root is derived from it. `crouch`'s contact set being the feet
/// throughout is what makes it the one ground-contact skill this builder writes.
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
        .for_each(|c| *c = crate::obs::FEET_PLANTED);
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
/// the result is a statement about jumping. Only a real solver can be asked whether a take-off
/// like this one is producible at all. `mocap-physics`' `RapierBackend` is one since `PHY-4`,
/// but nothing has asked it yet, which is why [`MAX_TAKEOFF_ACCEL`] is still a bound written
/// down rather than a force checked.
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

/// How close a collision sphere has to be to the floor for a clip to call it a contact,
/// metres. A millimetre: well under the slack any pose here has, and well above the f32 round
/// trip through FK, which is 3.9e-7 m over every contact frame of every clip.
pub const PLANTED_TOLERANCE: f32 = 1e-3;

/// Lowest point of one link's collision spheres above the floor, metres; negative is inside it.
///
/// `mocap_physics::metrics::ground_contacts` puts one contact at the bottom of each of a
/// link's spheres, and those spheres are the same geometry `mocap_physics::grounding` resolves
/// against, so this is the per-link reading of `ground_offset` rather than a second definition
/// of a sole (DEC-1).
pub fn clearance(body: &Body, state: &mocap_physics::BodyState, link: usize) -> f32 {
    mocap_physics::metrics::ground_contacts(body, state, link, 1.0)
        .iter()
        .map(|c| c.position[1])
        .fold(f32::INFINITY, f32::min)
}

/// The contact slots of [`crate::obs::CONTACT_BONES`] whose link is within `tolerance` of the
/// floor in `pose`: a contact set **measured** from the pose rather than asserted about it.
///
/// What [`sit`] records its contacts with. A gait knows which foot it meant to plant and says
/// so ([`Builder::pose`]), but a pose that rests on whatever reaches the floor — which is what
/// a sit and a crawl are — has no such intention to read, and a clip that claimed a contact
/// the pose does not make would be exactly the defect `RL-9`'s slots exist to avoid.
///
/// It reads one **link** per slot, which is the slot's own meaning and not an approximation of
/// one: a bone's own collision shape, not the shape of everything welded below it. For the
/// pelvis, the feet and the toes those are the same thing; for a crawl's hand they are 0.0801 m
/// apart, because what a resting hand rests on is a fingertip (`RL-12`).
pub fn planted_on_floor(body: &Body, pose: &Pose, tolerance: f32) -> [bool; crate::obs::CONTACTS] {
    let state = mocap_physics::BodyState::from_pose(body, pose);
    let links = crate::obs::contact_links(body);
    std::array::from_fn(|i| links[i].is_some_and(|l| clearance(body, &state, l) <= tolerance))
}

/// Shallowest hip flexion [`sit`] resolves without putting a shin through the floor, radians.
///
/// This is [`sit`]'s [`MAX_CROUCH_DROP`], and like it this bound is **clamped** rather than
/// only recorded, for the same reason: past it the pose is not unfaithful but illegal, and this
/// module's contract is that every frame is legal and grounded.
///
/// Not the hip and not the knee: the **shin box**. A sit here is the rest pose with both hips
/// flexed and the knees straight, dropped until the pelvis rests on the floor, so the flexion
/// is what decides how far the straight leg hangs below hip height. At this angle the two
/// shins come to rest on the floor alongside the pelvis — the long-sit, and the contact set
/// `pelvis`, `shin_l`, `shin_r` — and a fifth of a milliradian below it the shin capsule is
/// already 0.176 mm inside the floor. Measured by bisection against a micrometre of
/// penetration in this module's tests: 1.498454 rad, **85.8551°**, recorded rounded up, which
/// is the safe way here because the illegal side is the shallow one.
pub const MIN_SIT_FLEXION: f32 = 1.4985;

/// Deepest hip flexion [`sit`] resolves before the hip itself saturates, radians.
///
/// The thigh's own hard x range on the canonical rig is [-125°, 30°], and flexion is the long
/// end, so this is 125° exactly. Past it `mocap_rig::limits::clamp` pins the hip at 125.000°:
/// the clip is still produced and every frame of it is still legal, and the legs are not where
/// the parameter asked — [`MAX_HALF_STRIDE`]'s kind of bound, so it is recorded and not
/// enforced. Between the two bounds the sit is a one-parameter family: at
/// [`MIN_SIT_FLEXION`] the shins are down, and anywhere above about 88.7° they are clear of
/// the floor and the pelvis alone is planted.
pub const MAX_SIT_FLEXION: f32 = 125.0 * std::f32::consts::PI / 180.0;

/// Sitting on the floor with the legs straight out in front: the ground-contact curriculum
/// stage `RL-9` unblocked.
///
/// Static, like [`stand`], and for the same reason — a sit is a pose held, not a trajectory —
/// so there is no gait, no cycle and no [`Builder`] in it. Both hips are flexed by `flexion`,
/// the knees are left straight, the torso is left upright and the whole body is dropped until
/// the pelvis rests on the floor. Nothing else is posed: the arms hang where a rest pose hangs
/// them, 0.26 m above the floor from a torso whose base is on it, so the clip claims no hand
/// contact. A sit that props on its hands is a different pose and would need the hand tasks
/// [`Builder`] uses.
///
/// **The contact set is measured, not declared** ([`planted_on_floor`]): the pelvis always, and
/// the two shins at the shallow end of the flexion range. That set is the whole of `RL-9` —
/// before it, `obs::CONTACT_BONES` had slots for the two feet and the two toes only, this
/// clip's four foot flags would all have been clear, and the observation would have described
/// a sit as a flight phase. The feet are clear here too: at [`MIN_SIT_FLEXION`] the heel sits
/// 0.0968 m above the floor.
///
/// `flexion` is clamped to [`MIN_SIT_FLEXION`] below, where a shin would otherwise go through
/// the floor; the upper bound [`MAX_SIT_FLEXION`] is recorded and not enforced.
pub fn sit(body: &Body, frames: usize, flexion: f32) -> Clip {
    let flexion = if flexion.is_finite() {
        flexion.max(MIN_SIT_FLEXION)
    } else {
        MIN_SIT_FLEXION
    };
    let mut p = mocap_rig::kinematics::rest_pose(&body.rig);
    for side in ["_l", "_r"] {
        let thigh = body.rig.idx(&format!("thigh{side}"));
        // Flexion is the negative end of the thigh's x range on this rig.
        p.rotations[thigh] =
            (Quat::from_rotation_vector([-flexion, 0.0, 0.0]) * p.rotations[thigh]).normalized();
    }
    for (j, q) in p.rotations.iter_mut().enumerate() {
        *q = body.rig.joints[j].hard.clamp(*q);
    }
    // Dropped onto the pelvis rather than through `grounding::ground`, which would lift the
    // body by whatever the *lowest* link is: at and above `MIN_SIT_FLEXION` that is the pelvis
    // or the shins, and the two agree to a micrometre, but the clamp above can move a joint and
    // the pelvis is the link this pose is defined to rest on.
    let pelvis = body
        .links
        .iter()
        .position(|l| l.joint == body.rig.idx("pelvis"))
        .expect("the pelvis is a simulated link");
    let state = mocap_physics::BodyState::from_pose(body, &p);
    p.root_position[1] -= clearance(body, &state, pelvis);
    let contacts = planted_on_floor(body, &p, PLANTED_TOLERANCE);
    let frames = frames.max(1);
    Clip {
        name: "sit".into(),
        fps: FPS,
        frames: vec![p; frames],
        contacts: vec![contacts; frames],
        periodic: true,
    }
}

/// Which way a hip flexes on this rig, as a sign on the thigh's local x: `-1`, since the
/// thigh's x range is [-125°, 30°] and the long end is flexion. The sign is asserted
/// rather than assumed by `a_sit_rests_on_its_pelvis_and_shins_rather_than_on_nothing`,
/// which checks that the flexion puts the ankle *in front of* the hip.
const FLEX: f32 = -1.0;

/// Knee fold a crawl's seed pose uses, radians: a right angle is not enough.
///
/// A right angle lays the shin along the floor behind the knee and leaves the **toe box**
/// 0.0181 m through it. The solve does not fix that, and is not asked to: the four
/// contacts are its only tasks and a foot is not one of them, so the ankle stays where the
/// prior put it. At 1.8 rad the shin rises behind the knee instead and the toe box clears
/// by 0.0870 m; the knee's own hinge allows 150°, so this costs nothing.
const KNEE_FOLD: f32 = 1.8;

/// Radius of `bone`'s collision capsule, metres.
///
/// Panics on a bone the body does not model as a capsule, which is the point: the two
/// figures `RL-12` turns on are the thigh's and the shin's radii, and a box there would
/// mean a different measurement rather than a tolerable approximation.
pub(crate) fn capsule_radius(body: &Body, bone: &str) -> f32 {
    let link = link_of(body, bone);
    match body.links[link].shape {
        mocap_physics::Shape::Capsule { radius, .. } => radius,
        ref other => panic!("{bone} is {other:?}, not a capsule"),
    }
}

fn link_of(body: &Body, bone: &str) -> usize {
    let joint = body.rig.idx(bone);
    body.links
        .iter()
        .position(|l| l.joint == joint)
        .expect("a simulated bone")
}

/// Whether `joint` is `bone` or hangs below it on the rig.
fn under(rig: &Rig, mut joint: usize, bone: usize) -> bool {
    loop {
        if joint == bone {
            return true;
        }
        match rig.joints[joint].parent {
            Some(p) => joint = p,
            None => return false,
        }
    }
}

/// Lowest point of `bone`'s link **and of every link below it**, metres above the floor,
/// with the name of the link it belongs to.
///
/// The distinction a crawl's hand turns on. [`clearance`] reads one link; a hand is a palm
/// capsule with fifteen finger links hanging off it, every one of them simulated, so the
/// height at which a hand rests on the floor is a fact about the assembly and the height
/// the contact slot speaks for is a fact about the palm. They differ by 0.0801 m.
pub(crate) fn assembly_clearance(body: &Body, pose: &Pose, bone: &str) -> (f32, String) {
    let bone = body.rig.idx(bone);
    let state = mocap_physics::BodyState::from_pose(body, pose);
    let mut lowest = (f32::INFINITY, String::new());
    for (l, link) in body.links.iter().enumerate() {
        if under(&body.rig, link.joint, bone) {
            let c = clearance(body, &state, l);
            if c < lowest.0 {
                lowest = (c, body.rig.joints[link.joint].name.clone());
            }
        }
    }
    lowest
}

/// Height a crawl's knee target has to sit at for the leg to rest on the floor without
/// going through it, metres: the **thigh's** capsule radius.
///
/// Not the shin's, which is what `RL-9` reasoned with. The knee is the shin's head as a
/// *joint*, but a capsule's contact spheres sit at its bone's head and tail
/// (`mocap_physics::Shape::contact_spheres`), so the sphere a kneeling body rests on is
/// the thigh's **distal** one — centred on that same joint and 0.0340 m fatter. The
/// thigh's radius is therefore the floor's distance from the knee joint whatever the shin
/// does, and `a_crawl_states_its_contacts_on_the_slots_rl_12_corrected` is what that costs.
pub(crate) fn knee_contact_height(body: &Body) -> f32 {
    capsule_radius(body, "thigh_l")
}

/// A crawl placed by **four-target whole-body IK**: both hand heads at `hand` metres and
/// both shin heads (the knees) at `knee` metres above the floor, as strict contact tasks.
///
/// Returns the pose and the worst of the four target errors. The solver is
/// [`mocap_rig::solver::WholeBody`], the one the clips already use for their hands, and
/// four simultaneous targets is not a new capability: [`WholeBody::solve`] takes a slice
/// of tasks and [`Task::contact`] puts them on priority level 1, which is solved before
/// everything weighted. Measured: it reaches all four to 1.7e-7 m in five iterations from
/// the seed below, with no joint outside its hard limits — which is why `RL-12`'s row no
/// longer says the generator is what blocks a crawl.
///
/// The seed is the hand-posed crawl this fixture used to be: the root pitched a right
/// angle about the lateral axis, the hips folded a right angle under it, the knees folded
/// [`KNEE_FOLD`] and the shoulders carrying the front half. Nothing in it is on the floor.
pub(crate) fn crawl_placed(body: &Body, knee: f32, hand: f32) -> (Pose, f32) {
    let rig = &body.rig;
    let base = grounded_rest(body);
    let w0 = mocap_rig::fk(rig, &base);
    let forward = mocap_rig::kinematics::heading(rig, &w0);
    let lateral = cross([0.0, 1.0, 0.0], forward);
    let quarter = std::f32::consts::FRAC_PI_2;

    let mut p = base.clone();
    for side in ["_l", "_r"] {
        let thigh = rig.idx(&format!("thigh{side}"));
        let shin = rig.idx(&format!("shin{side}"));
        let arm = rig.idx(&format!("upper_arm{side}"));
        p.rotations[thigh] = (Quat::from_rotation_vector([FLEX * quarter, 0.0, 0.0])
            * p.rotations[thigh])
            .normalized();
        p.rotations[shin] =
            (Quat::from_rotation_vector([KNEE_FOLD, 0.0, 0.0]) * p.rotations[shin]).normalized();
        p.rotations[arm] =
            (Quat::from_rotation_vector([quarter, 0.0, 0.0]) * p.rotations[arm]).normalized();
    }
    // The root is the pelvis, and a crawl's pelvis is horizontal: a quarter turn about the
    // lateral axis, which is the rotation `Gait` has no parameter for.
    let world = Quat::from_axis_angle(lateral, quarter) * w0.rotations[0];
    p.rotations[0] = mocap_rig::kinematics::local_rotation(rig, 0, Quat::IDENTITY, world);
    legalise(body, &mut p);

    // The four targets: each knee under its own hip, each hand on its own shoulder's
    // lateral offset, all of them at the heights the caller asked for. The hands sit
    // 0.55 m downrange of the rest root, a little ahead of where the pitched torso puts
    // the shoulders (0.461 m) so the arms slope forward rather than hanging vertically.
    let mut targets = Vec::with_capacity(4);
    for side in ["_l", "_r"] {
        let hip = w0.heads[rig.idx(&format!("thigh{side}"))];
        targets.push((rig.idx(&format!("shin{side}")), [hip[0], knee, 0.0]));
        let shoulder = w0.heads[rig.idx(&format!("upper_arm{side}"))];
        targets.push((
            rig.idx(&format!("hand{side}")),
            add([shoulder[0], hand, 0.0], scale(forward, 0.55)),
        ));
    }
    let tasks: Vec<Task> = targets
        .iter()
        .map(|(j, t)| Task::contact(*j, Point::Head, *t))
        .collect();

    let prior_pose = p.clone();
    let prior = Prior {
        pose: &prior_pose,
        confidence: &[],
    };
    // The root is an unknown here, unlike in `Builder`: a crawl's root height is whatever
    // puts the four contacts on the floor, and that is the half of the problem `Gait`'s
    // two pelvis scalars cannot express. Iterations to convergence rather than `live()`'s
    // four, since this is a fixture and not a frame of a clip.
    let opts = SolveOptions {
        smoothness: 0.0,
        ..SolveOptions::transfer()
    };
    WholeBody::new(rig).solve(rig, &mut p, &tasks, Some(&prior), &opts);
    legalise(body, &mut p);

    let w = mocap_rig::fk(rig, &p);
    let worst = targets
        .iter()
        .map(|(j, t)| mocap_core::math::distance(w.heads[*j], *t))
        .fold(0.0f32, f32::max);
    (p, worst)
}

/// Height a crawl's hand targets have to sit at for the hand **assembly** to rest on the
/// floor, metres: not a fact about the palm, which is the link the contact slot speaks for.
///
/// Found by placing and correcting by what the placement measures, which converges in
/// three placements: from a target on the floor the first correction overshoots by
/// 0.00276 m, and the second is inside a tenth of a millimetre. There is no closed form
/// for it, because what rests on the floor is a fingertip of a chain whose world
/// orientation the solve chooses.
pub(crate) fn crawl_hand_height(body: &Body) -> f32 {
    let knee = knee_contact_height(body);
    let mut hand = 0.0;
    for _ in 0..4 {
        let (p, _) = crawl_placed(body, knee, hand);
        let (low, _) = assembly_clearance(body, &p, "hand_l");
        if low.abs() < 1e-4 {
            break;
        }
        hand -= low;
    }
    hand
}

/// Clamps every joint into its hard limits, as [`Builder::pose`] does, and returns the
/// worst correction so a fixture can assert that it asked for nothing illegal.
pub(crate) fn legalise(body: &Body, p: &mut Pose) -> f32 {
    let mut worst = 0.0f32;
    for (j, q) in p.rotations.iter_mut().enumerate() {
        let clamped = body.rig.joints[j].hard.clamp(*q);
        worst = worst.max(crate::reward::rotation_error(*q, clamped));
        *q = clamped;
    }
    worst
}

/// Fastest crawl [`crawl`] resolves with its planted hand held where it was put, m/s.
///
/// This is [`crawl`]'s [`MAX_CROUCH_DROP`], and like it the bound is **clamped** rather than
/// only recorded, because past it the clip is not unfaithful but illegal.
///
/// Not the arm's reach, which is what a nearly straight arm suggests, and not the hip: the
/// **wrist**, whose z swing is ±30° on the canonical rig. A planted hand keeps its whole bone
/// frame for the stance — that is what holds the fingertip it rests on still — so the wrist
/// has to absorb everything the forearm does as the shoulder passes over it, and the forearm
/// leans further the longer the stride. At this speed the planted wrist is pinned at
/// **30.00°**; past it the hand can no longer be held, it turns with the forearm, and the
/// fingertips leave the floor one way and go through it the other — 0.11 mm of error a
/// thousandth of a metre per second past the bound and 2.9 mm of penetration at half again
/// the bound. Measured by bisection in this module's tests against a micrometre: 0.526211 m/s,
/// a stride of 0.631 m per [`CYCLE_FRAMES`], recorded rounded down. The arm is at 0.4718 m of
/// its 0.4890 m there, the stance hip at 101.3° of its 125° of flexion, and the stance thigh
/// pitches ±16.1° about the knee it rolls on.
pub const MAX_CRAWL_SPEED: f32 = 0.526;

/// How far a swinging knee is rolled outward at mid-swing, radians.
///
/// A knee is one bone from the root, so the only way to lift it without lifting the hip is to
/// swing the thigh out of the vertical plane it stands in. At this angle the thigh's distal
/// sphere clears the floor by `L (1 - cos)` at mid-swing — **0.0376 m** on the canonical body,
/// above `mocap_core::pose::CONTACT_ENTER_HEIGHT`, so a swinging knee is clear by the contact
/// band's standard as well as by [`PLANTED_TOLERANCE`]'s — and the hip's own z range of ±45°
/// is not approached.
const KNEE_SWING_OUT: f32 = 0.4;

/// Half the angle a crawl's stance thigh pitches through for a body advance of `stride` metres
/// per cycle, radians.
///
/// The stance knee **rolls**: the thigh's distal sphere, radius `r`, turns on the floor as the
/// hip passes over it, so a pitch from `-a` to `+a` carries the hip `2 L sin a` relative to the
/// knee and the knee `2 r a` along the floor. A cycle is two stances, so
/// `stride = 4 (L sin a + r a)`, which is monotonic on `[0, π/2]` and inverted here by
/// bisection.
fn crawl_half_pitch(stride: f32, thigh: f32, radius: f32) -> f32 {
    let quarter = 0.25 * stride.max(0.0);
    let (mut lo, mut hi) = (0.0f32, std::f32::consts::FRAC_PI_2);
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if thigh * mid.sin() + radius * mid < quarter {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The parts of a crawl that do not change frame to frame, and the function that resolves one
/// frame of it: [`Builder`]'s counterpart for a body on four limbs.
///
/// A crawl shares nothing with [`Gait`]. That builder owns the root — a height, a sway and a
/// yaw, with the legs solved underneath by `two_bone` — and a crawl's root is the one thing it
/// cannot own: a planted knee is a single bone from the hip, so it pins the hip to a sphere of
/// the thigh's length about itself and the root's height is whatever the stance thigh's pitch
/// makes it. So the roles are reversed here. The **stance thigh's pitch** is the trajectory,
/// the root is derived from it, and the arms are solved underneath by `two_bone`, which has
/// the second bone a knee lacks.
struct Crawler<'a> {
    body: &'a Body,
    /// The placed crawl ([`crawl_placed`]): its root rotation, its spine and its fingers are
    /// kept for the whole clip, and only the four limbs move.
    template: Pose,
    w0: WorldPose,
    forward: Vec3,
    lateral: Vec3,
    thigh: [usize; 2],
    shin: [usize; 2],
    upper_arm: [usize; 2],
    forearm: [usize; 2],
    hand: [usize; 2],
    /// Each thigh's world rotation hanging straight down from its hip, and the shin's with it.
    thigh_down: [Quat; 2],
    shin_world: [Quat; 2],
    /// `+1` or `-1`: which way along `lateral` is away from the body for each leg.
    outward: [f32; 2],
    /// The world rotation each hand keeps for the whole clip.
    hand_world: [Quat; 2],
    /// Where each wrist is when its hand rests under its shoulder, before any travel.
    hand_home: [Vec3; 2],
    knee_slot: [usize; 2],
    hand_slot: [usize; 2],
    /// The thigh's distal sphere: the height of a planted knee, and the radius it rolls on.
    knee_radius: f32,
    thigh_length: f32,
    w: WorldPose,
}

impl<'a> Crawler<'a> {
    fn new(body: &'a Body) -> Crawler<'a> {
        let rig = &body.rig;
        let knee_radius = knee_contact_height(body);
        let (template, _) = crawl_placed(body, knee_radius, crawl_hand_height(body));
        let w0 = mocap_rig::fk(rig, &template);
        let rest = mocap_rig::fk(rig, &grounded_rest(body));
        let forward = mocap_rig::kinematics::heading(rig, &rest);
        let lateral = cross([0.0, 1.0, 0.0], forward);
        let along = |p: Vec3| mocap_core::math::dot(p, forward);

        let sides = ["_l", "_r"];
        let joints = |name: &str| -> [usize; 2] {
            std::array::from_fn(|k| rig.idx(&format!("{name}{}", sides[k])))
        };
        let (thigh, shin) = (joints("thigh"), joints("shin"));
        let (upper_arm, forearm, hand) = (joints("upper_arm"), joints("forearm"), joints("hand"));

        // Each leg's neutral: the thigh hanging straight down from its hip and the shin
        // carried with it, so the knee is under the hip at a pitch of zero.
        let upright: [Quat; 2] = std::array::from_fn(|k| {
            Quat::between(
                mocap_core::math::normalize(sub(w0.heads[shin[k]], w0.heads[thigh[k]])),
                [0.0, -1.0, 0.0],
            )
        });
        // The hand's whole frame is held for the clip, so the fingertip it rests on is a
        // fixed offset below the wrist and the wrist's height is that offset exactly.
        let hand_home: [Vec3; 2] = std::array::from_fn(|k| {
            let (low, _) = assembly_clearance(body, &template, &format!("hand{}", sides[k]));
            let mut h = w0.heads[hand[k]];
            h[1] -= low;
            // Under the shoulder at the middle of its stance, not ahead of it where the
            // placed pose holds it: the arm is nearly straight there (0.4766 m of 0.4890 m),
            // and a hand planted ahead of the shoulder is out of reach as soon as the
            // shoulder has anywhere to come from.
            add(
                h,
                scale(
                    forward,
                    along(w0.heads[upper_arm[k]]) - along(w0.heads[hand[k]]),
                ),
            )
        });
        let slot = |name: &str| {
            crate::obs::CONTACT_BONES
                .iter()
                .position(|b| *b == name)
                .expect("a contact slot")
        };
        Crawler {
            thigh_down: std::array::from_fn(|k| upright[k] * w0.rotations[thigh[k]]),
            shin_world: std::array::from_fn(|k| upright[k] * w0.rotations[shin[k]]),
            outward: std::array::from_fn(|k| {
                mocap_core::math::dot(sub(w0.heads[thigh[k]], w0.heads[0]), lateral).signum()
            }),
            hand_world: [w0.rotations[hand[0]], w0.rotations[hand[1]]],
            hand_home,
            knee_slot: [slot("thigh_l"), slot("thigh_r")],
            hand_slot: [slot("middle_3_l"), slot("middle_3_r")],
            thigh_length: rig.joints[thigh[0]].length,
            knee_radius,
            w: WorldPose::new(rig.len()),
            thigh,
            shin,
            upper_arm,
            forearm,
            hand,
            forward,
            lateral,
            w0,
            template,
            body,
        }
    }

    /// The stance thigh's half pitch for `stride` metres of advance per cycle.
    fn half_pitch(&self, stride: f32) -> f32 {
        crawl_half_pitch(stride, self.thigh_length, self.knee_radius)
    }

    /// `cycles` cycles advancing `stride` metres each, **without** the clamp on the
    /// parameter: [`crawl`] is this inside [`MAX_CRAWL_SPEED`], and the tests cross the bound
    /// through here.
    fn clip(&mut self, cycles: usize, stride: f32) -> Clip {
        let rig = &self.body.rig;
        let (forward, lateral) = (self.forward, self.lateral);
        let along = |p: Vec3| mocap_core::math::dot(p, forward);
        let half_pitch = self.half_pitch(stride);
        let half = CYCLE_FRAMES / 2;
        let frames = cycles.max(1) * CYCLE_FRAMES;
        let mut poses = Vec::with_capacity(frames);
        let mut contacts = Vec::with_capacity(frames);

        for i in 0..frames {
            // A stance is half a cycle and the knees alternate: stance `n` is the left
            // knee's when `n` is even. There is no double support to overlap them with — two
            // planted knees pin two hips, and a pelvis that neither rolls nor yaws can only
            // satisfy both at the instant they swap — so the duty is exactly a half. The hand
            // planted with a knee is the opposite one: a diagonal couplet.
            let n = i / half;
            let u = (i % half) as f32 / half as f32;
            let stance = n % 2;
            let travelled = n as f32 * 0.5 * stride;
            let pitch = half_pitch * (2.0 * u - 1.0);
            let swing_pitch = half_pitch * (1.0 - 2.0 * smoothstep(u));
            let roll = KNEE_SWING_OUT * (std::f32::consts::PI * u).sin();

            let mut p = self.template.clone();
            fk_into(rig, &p, &mut self.w);
            for k in 0..2 {
                // A positive pitch about the lateral axis swings the knee back under the
                // hip, which is the hip passing forward over a planted knee.
                let world = if k == stance {
                    Quat::from_axis_angle(lateral, pitch) * self.thigh_down[k]
                } else {
                    Quat::from_axis_angle(forward, self.outward[k] * roll)
                        * Quat::from_axis_angle(lateral, swing_pitch)
                        * self.thigh_down[k]
                };
                set_world_rotation(rig, &mut p, &mut self.w, self.thigh[k], world, 1.0);
            }
            // The root is derived, not prescribed: it is wherever puts the stance knee on the
            // floor at the point its roll has carried it to. The knee is under the template's
            // hip at the middle of the first stance, and from there it advances by the arc
            // its sphere has turned through, which is what makes the contact a roll and its
            // skate zero rather than the slide of a sphere spun in place.
            let knee = self.w.heads[self.shin[stance]];
            let knee_along =
                along(self.w0.heads[self.thigh[stance]]) + travelled + self.knee_radius * pitch;
            p.root_position = add(
                p.root_position,
                add(
                    scale(forward, knee_along - along(knee)),
                    [0.0, self.knee_radius - knee[1], 0.0],
                ),
            );
            fk_into(rig, &p, &mut self.w);
            for k in 0..2 {
                // The shins keep their world orientation, rising behind the knee, so the
                // feet stay where the placed pose cleared them whatever the thigh does; a
                // swinging shin rolls out with its thigh, which keeps the knee a hinge.
                let world = if k == stance {
                    self.shin_world[k]
                } else {
                    Quat::from_axis_angle(forward, self.outward[k] * roll) * self.shin_world[k]
                };
                set_world_rotation(rig, &mut p, &mut self.w, self.shin[k], world, 1.0);
            }

            let mut planted = [false; crate::obs::CONTACTS];
            planted[self.knee_slot[stance]] = true;
            for k in 0..2 {
                // Where this wrist rests for the stance its hand is planted through: under
                // its shoulder at the middle of that stance.
                let home = add(self.hand_home[k], scale(forward, travelled));
                let target = if k != stance {
                    planted[self.hand_slot[k]] = true;
                    home
                } else {
                    // Swinging from where it rested for the stance before to where it will
                    // rest for the stance after, a whole stride on.
                    let mut t = add(home, scale(forward, stride * (smoothstep(u) - 0.5)));
                    t[1] += SWING_LIFT * (std::f32::consts::PI * u).sin();
                    t
                };
                // No pole: every frame starts from the template's arm, and the elbow keeps
                // the side the placed pose bent it to.
                two_bone(
                    rig,
                    &mut p,
                    &mut self.w,
                    self.upper_arm[k],
                    self.forearm[k],
                    target,
                    None,
                    1.0,
                );
                // The hand's bone frame — wrist position and orientation — is the same on
                // every planted frame, so the fingertip under it does not move at all.
                // `set_world_rotation` clamps into the wrist's hard limits, and that clamp is
                // what `MAX_CRAWL_SPEED` measures.
                set_world_rotation(
                    rig,
                    &mut p,
                    &mut self.w,
                    self.hand[k],
                    self.hand_world[k],
                    1.0,
                );
            }
            for (j, q) in p.rotations.iter_mut().enumerate() {
                *q = rig.joints[j].hard.clamp(*q);
            }
            poses.push(p);
            contacts.push(planted);
        }
        Clip {
            name: "crawl".into(),
            fps: FPS,
            frames: poses,
            contacts,
            // A crawl's last frame is a stride downrange.
            periodic: false,
        }
    }
}

/// Crawling forward on hands and knees at `speed` metres per second: the last of the
/// ground-contact curriculum stage's three skills (`RL-12`).
///
/// A diagonal gait at [`CYCLE_FRAMES`]: the left knee and the right hand are planted for half
/// a cycle while the right knee and the left hand swing, then the other pair. The contact set
/// is stated on every frame and it is never a foot — a stance thigh (`thigh_l/r`, the link
/// whose distal sphere a kneeling leg rests on) and the opposite fingertip (`middle_3_l/r`,
/// the link a resting hand rests on), which reads as
/// [`Support::Grounded`](crate::obs::Support::Grounded) throughout.
///
/// **Three things here are consequences of the knee being one bone from the root**, which is
/// the note `RL-12`'s row left for whoever wrote this:
///
/// * **The root's height is derived.** A planted knee pins its hip to a sphere of the thigh's
///   length, so the trajectory parameter is the stance thigh's pitch and the root is wherever
///   that puts it: the hip rides over the knee on an arc and the root bobs by
///   `L (1 - cos a)` — 6.0 mm at 0.3 m/s.
/// * **A planted knee rolls.** The thigh pitches about the knee for the whole stance, and a
///   sphere spun in place on a floor is a sliding contact — `foot_skate` would read
///   `r sin(Δθ)`, 1.6 mm a frame at 0.3 m/s. So the knee advances by the arc its sphere turns
///   through, `r Δθ`, which is rolling without slipping: the contact point's skate is then
///   third order in the per-frame pitch and measures under a micrometre. A stance carries the
///   knee `2 r a` and the hip `2 L sin a` beyond it.
/// * **A swinging knee is lifted sideways.** With the hip's height spoken for, the only lift
///   a one-bone leg has is out of its own plane ([`KNEE_SWING_OUT`]).
///
/// A planted hand is the opposite case and is solved the way a planted foot is: `two_bone`
/// puts the wrist on its target and the hand keeps one world rotation for the whole clip, so
/// its bone frame, and the fingertip under it, are identical from one planted frame to the
/// next.
///
/// `speed` is **clamped** to [`MAX_CRAWL_SPEED`], which is the wrist's limit; see that
/// constant for why this bound is clamped and not merely recorded.
pub fn crawl(body: &Body, cycles: usize, speed: f32) -> Clip {
    let speed = if speed.is_finite() {
        speed.clamp(0.0, MAX_CRAWL_SPEED)
    } else {
        0.0
    };
    Crawler::new(body).clip(cycles, stride_of(speed, CYCLE_FRAMES))
}

/// Every generator in this module, on one body, each at a parameter inside its own
/// faithfulness bound.
///
/// This is the module's own statement of what the clip set *is*, and it is public because a
/// consumer has to be able to check that it has kept up: `mocap-cli`'s `--clip` exposes these
/// by name, and `CLI-8` asks for an assertion that fails when this list grows. That assertion
/// used to read this file's source text, because this function was private to the tests below;
/// calling it is the same check without depending on how the source is formatted.
///
/// The parameters are the ones the tests need and not defaults for anybody else: `mocap-cli`
/// carries its own, and `crouch`, `sit` and `crawl` have bounds that *clamp*, so a caller
/// choosing its own value needs [`MAX_CROUCH_DROP`], [`MIN_SIT_FLEXION`] and
/// [`MAX_CRAWL_SPEED`] rather than these.
pub fn all(body: &Body) -> Vec<Clip> {
    vec![
        stand(body, CYCLE_FRAMES),
        sway(body, 1),
        step_in_place(body, 1),
        walk(body, 1, 0.4),
        run(body, 1, 0.6),
        turn(body, 1, 2.0 * 0.45),
        crouch(body, 1, 0.12),
        jump(body, 1.5, 0.12),
        sit(body, CYCLE_FRAMES, MIN_SIT_FLEXION),
        crawl(body, 1, 0.3),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stated flags of a frame of a clip this module generated.
    ///
    /// Every generator here states a set for every frame --
    /// `a_clip_that_does_not_state_its_contacts_is_not_a_flight_phase` ends by asserting that -- so a test over one of them may say so and unwrap. `ClipContacts`
    /// carries no `Index`, deliberately: outside this module a clip may state nothing, and
    /// `RL-13` exists because answering `false` for that was indistinguishable from airborne.
    fn flags(c: &Clip, i: usize) -> [bool; crate::obs::CONTACTS] {
        c.contacts_at(i)
            .stated()
            .unwrap_or_else(|| panic!("{} states frame {i}", c.name))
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
            if c.contacts_at(i)
                .stated()
                .expect("a generated clip states its contacts")
                .iter()
                .any(|p| *p)
            {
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
    /// `RL-13`: *this clip does not state its contacts* is a third answer, and it is not
    /// "nothing is planted".
    ///
    /// The clip here is a `walk` with its contact vector cleared, which is the shape a
    /// Take-derived clip has — `mocap rollout` and the bake both produce one — and the shape
    /// that used to come back as `[false; CONTACTS]`, i.e. as a flight phase, from the
    /// observation, the skate metric and the fall guard alike.
    #[test]
    fn a_clip_that_does_not_state_its_contacts_is_not_a_flight_phase() {
        let body = mocap_physics::Body::canonical();
        let mut c = walk(&body, 1, 0.4);
        assert!(c.states_contacts());
        c.contacts.clear();
        assert!(!c.states_contacts());

        for i in [0, 3, c.len() * 2] {
            assert_eq!(c.contacts_at(i), ClipContacts::Unstated);
            assert_eq!(c.contacts_at(i).stated(), None, "no flag set to read out");
            assert!(!c.contacts_at(i).is_stated());
            // The observation layer refuses to classify a silence (`ClipContacts::support`),
            // where it classifies a stated all-clear as a flight phase without hesitating.
            assert_eq!(c.contacts_at(i).support(), None);
        }
        assert_eq!(
            ClipContacts::Stated([false; crate::obs::CONTACTS]).support(),
            Some(crate::obs::Support::Flight),
            "all clear is a statement, and it says airborne"
        );
        assert_eq!(
            ClipContacts::Stated(crate::obs::FEET_PLANTED).support(),
            Some(crate::obs::Support::Feet)
        );

        // A partial vector states the frames it covers and nothing past them, rather than
        // reporting the frames past its end as airborne.
        let mut partial = walk(&body, 1, 0.4);
        let first = partial.contacts[0];
        partial.contacts.truncate(2);
        assert!(!partial.states_contacts());
        assert_eq!(partial.contacts_at(0), ClipContacts::Stated(first));
        assert_eq!(partial.contacts_at(2), ClipContacts::Unstated);

        // And every generator in this module states every frame, which is why nothing here
        // changed behaviour.
        for c in all(&body) {
            assert!(c.states_contacts(), "{}", c.name);
            assert!(
                (0..c.len()).all(|i| c.contacts_at(i).is_stated()),
                "{}",
                c.name
            );
        }
    }

    /// The other half of the same decision: a silence has no flags at all, so there is nothing
    /// to read `false` out of. `stated()` returns `None` and the caller decides what that
    /// means; it cannot be mistaken for nine cleared flags.
    ///
    /// This test used to be `#[should_panic]`, asserting that indexing such a clip panicked.
    /// The `Index` impl it tested is gone: its only consumer was `mocap-cli`'s skate gate,
    /// which now unwraps `stated()` with its reason at the call site, and a type whose purpose
    /// is to delete a silent wrong answer should not hand a panic to a consumer that never
    /// asked for one. What is left is the `Option`, which needs no panic to assert.
    #[test]
    fn a_clip_that_states_no_contacts_offers_no_flags_rather_than_false_ones() {
        let body = mocap_physics::Body::canonical();
        let mut c = stand(&body, 4);
        c.contacts.clear();
        assert!(
            c.contacts_at(0).stated().is_none(),
            "a cleared vector states nothing"
        );
    }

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
                let f = flags(&c, i);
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
            let planted = (0..CYCLE_FRAMES).filter(|i| flags(&c, *i)[0]).count();
            assert_eq!(planted, CYCLE_FRAMES / 2, "{}", c.name);
        }
    }

    #[test]
    fn a_swaying_clip_keeps_both_feet_planted_and_repeats() {
        let body = mocap_physics::Body::canonical();
        let c = sway(&body, 1);
        assert!(c.periodic);
        assert!(c.contacts.iter().all(|f| *f == crate::obs::FEET_PLANTED));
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
                    if !(flags(&clip, i - 1)[k] && flags(&clip, i)[k]) {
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
        // The feet and the toes, and not the pelvis, the hands or the shins: `[true; CONTACTS]`
        // would claim a standing body rests on all nine (`crate::obs::FEET_PLANTED`).
        assert_eq!(
            c.contacts_at(3),
            ClipContacts::Stated(crate::obs::FEET_PLANTED)
        );
        assert_eq!(
            c.contacts_at(3).support(),
            Some(crate::obs::Support::Feet),
            "a stated set is a claim, and this one claims the feet"
        );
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
            .filter(|i| {
                !c.contacts_at(*i)
                    .stated()
                    .expect("a generated clip states its contacts")
                    .iter()
                    .any(|p| *p)
            })
            .collect();
        assert_eq!(airborne.len(), 6, "{airborne:?}");
        let windows = 1 + airborne.windows(2).filter(|w| w[1] != w[0] + 1).count();
        assert_eq!(windows, 2, "{airborne:?}");
        // A foot and its toe are still planted together, and each foot is down for its duty.
        for i in 0..c.len() {
            let f = flags(&c, i);
            assert_eq!(f[0], f[1]);
            assert_eq!(f[2], f[3]);
        }
        let planted = (0..RUN_CYCLE_FRAMES).filter(|i| flags(&c, *i)[0]).count();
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
        assert!(c.contacts.iter().all(|f| *f == crate::obs::FEET_PLANTED));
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
            .filter(|i| {
                !c.contacts_at(*i)
                    .stated()
                    .expect("a generated clip states its contacts")
                    .iter()
                    .any(|p| *p)
            })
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

    /// [`sit`]'s own bound, measured the way every other bound in this module is: by bisection
    /// against a micrometre of floor penetration.
    ///
    /// Measured on the canonical body: the shallowest flexion that keeps every frame legal is
    /// **1.498454 rad, 85.8551°**, recorded rounded *up* as [`MIN_SIT_FLEXION`] because the
    /// illegal side is the shallow one. A fifth of a milliradian below it the shin capsule is
    /// already **0.176 mm** inside the floor; at 80° it is 8.87 cm inside. What saturates is
    /// the **shin box**, not a joint: the hip has 39° of flexion left at that angle and the
    /// knee is straight.
    #[test]
    fn a_sits_shallowest_legal_flexion_is_the_shin_reaching_the_floor() {
        let body = Body::canonical();
        // Not through `sit`, which clamps: the raw family, so the bound can be crossed.
        let offset = |flexion: f32| {
            let c = sit(&body, 1, flexion.max(0.0));
            let mut p = c.pose(0).clone();
            if flexion < MIN_SIT_FLEXION {
                // Undo the clamp by rebuilding the pose at the asked-for flexion.
                p = raw_sit_pose(&body, flexion);
            }
            mocap_physics::grounding::ground_offset(&body, &p, 0.0)
        };
        let (mut lo, mut hi) = (0.5f32, std::f32::consts::FRAC_PI_2);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if offset(mid) > 1e-6 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        assert!(
            (hi - 1.498454).abs() < 1e-4,
            "the bound moved: {hi} rad, {} deg",
            hi.to_degrees()
        );
        assert!(
            MIN_SIT_FLEXION >= hi,
            "{MIN_SIT_FLEXION} is below the measured bound {hi}"
        );
        // And it gets there fast, which is why this bound is clamped rather than recorded.
        let just_under = offset(hi - 2e-4);
        assert!(
            (just_under - 1.76e-4).abs() < 2e-5,
            "a fifth of a milliradian under reads {just_under} m"
        );
        let shallow = offset(80.0 * std::f32::consts::PI / 180.0);
        assert!((shallow - 0.0887).abs() < 5e-4, "80 deg reads {shallow} m");
        // The clamp is what keeps the clip legal: asked for 80 degrees, it sits at the bound.
        let clamped = sit(&body, 2, 80.0 * std::f32::consts::PI / 180.0);
        assert!(mocap_physics::grounding::ground_offset(&body, clamped.pose(0), 0.0) < 1e-6);
    }

    /// What a sit rests on, and the reason `RL-9` had to widen the contact block: the set is
    /// the **pelvis and the two shins** and not one foot or toe, so under the four-slot layout
    /// every flag of this clip would have been clear and the observation would have called a
    /// sit a flight phase.
    ///
    /// Measured at [`MIN_SIT_FLEXION`]: the pelvis and both shins within the millimetre
    /// [`PLANTED_TOLERANCE`] allows — the shins by 0.039 mm — the heels **0.0061 m** clear of
    /// the floor (`PHY-11`'s heel pad; the box's forefoot corner read 0.0388 m before the foot
    /// had a heel) and the toe boxes 0.1429 m, the root **0.8278 m** below where it stands — 6.26 times
    /// [`MAX_CROUCH_DROP`], which is why a sit is not a deeper crouch — and the hip clamp
    /// moving the pose by exactly 0 rad.
    #[test]
    fn a_sit_rests_on_its_pelvis_and_shins_rather_than_on_nothing() {
        let body = Body::canonical();
        let clip = sit(&body, 4, MIN_SIT_FLEXION);
        let slot = |name: &str| {
            crate::obs::CONTACT_BONES
                .iter()
                .position(|b| *b == name)
                .expect("a contact slot")
        };
        let flags = clip
            .contacts_at(0)
            .stated()
            .expect("a generated clip states its contacts");
        for name in ["pelvis", "shin_l", "shin_r"] {
            assert!(flags[slot(name)], "{name} should be planted");
        }
        for name in [
            "foot_l",
            "foot_r",
            "toe_l",
            "toe_r",
            "middle_3_l",
            "middle_3_r",
            "thigh_l",
            "thigh_r",
        ] {
            assert!(!flags[slot(name)], "{name} should not be planted");
        }
        // The reading `RL-9` exists for.
        assert_eq!(crate::obs::support(&flags), crate::obs::Support::Grounded);
        assert_eq!(&flags[..crate::obs::FOOT_CONTACTS], &[false; 4]);

        let pose = clip.pose(0);
        let state = mocap_physics::BodyState::from_pose(&body, pose);
        let link = |name: &str| {
            body.links
                .iter()
                .position(|l| l.joint == body.rig.idx(name))
                .expect("a link")
        };
        // Since `PHY-11` the foot link's lowest point is its heel pad, so this is the heel's
        // own clearance; 0.0388 m was the box's forefoot corner, with no heel to measure.
        let heel = clearance(&body, &state, link("foot_l"));
        assert!((heel - 0.0061).abs() < 5e-4, "the heel is {heel} m clear");
        let toe = clearance(&body, &state, link("toe_l"));
        assert!((toe - 0.1429).abs() < 5e-4, "the toe box is {toe} m clear");
        let shin = clearance(&body, &state, link("shin_l"));
        assert!(
            (0.0..PLANTED_TOLERANCE).contains(&shin),
            "the shin rests {shin} m off the floor"
        );

        let drop = grounded_rest(&body).root_position[1] - pose.root_position[1];
        assert!((drop - 0.8278).abs() < 5e-4, "the pelvis dropped {drop} m");
        assert!(
            (drop / MAX_CROUCH_DROP - 6.26).abs() < 0.02,
            "{} crouches",
            drop / MAX_CROUCH_DROP
        );

        // The sign of the flexion is the one a hip has: the ankle ends up in front of the
        // hip along the heading, not behind it. Measured: 0.8727 m of it.
        let w = mocap_rig::fk(&body.rig, pose);
        let heading = mocap_rig::kinematics::heading(&body.rig, &w);
        let along = |p: [f32; 3]| mocap_core::math::dot(p, heading);
        let reach =
            along(w.heads[body.rig.idx("foot_l")]) - along(w.heads[body.rig.idx("thigh_l")]);
        assert!(
            (reach - 0.8727).abs() < 5e-4,
            "the ankle is {reach} m along the heading from the hip"
        );

        // Legal before the clamp as well as after it: the clip asks for nothing out of range.
        let mut raw = raw_sit_pose(&body, MIN_SIT_FLEXION);
        let worst = fixtures::legalise(&body, &mut raw);
        assert_eq!(worst, 0.0, "the clamp moved the sit by {worst} rad");
        // Static, so there is nothing for a planted contact to slide along.
        assert!(clip.frames.windows(2).all(|w| w[0] == w[1]));
        assert!(clip.periodic);
    }

    /// The deep end is recorded and not enforced, exactly as [`MAX_HALF_STRIDE`] is: past
    /// [`MAX_SIT_FLEXION`] the hip is pinned at its own limit and the legs are not where the
    /// parameter asked. Measured: the thigh's x reads **-125.000°** at 150° of asked-for
    /// flexion, and the pose is still legal and still grounded.
    #[test]
    fn a_sit_past_its_deep_bound_pins_the_hip_and_stays_legal() {
        let body = Body::canonical();
        assert!(
            (MAX_SIT_FLEXION - 2.181662).abs() < 1e-5,
            "{MAX_SIT_FLEXION}"
        );
        let clip = sit(&body, 1, 150.0 * std::f32::consts::PI / 180.0);
        let thigh = body.rig.idx("thigh_l");
        let triple = mocap_rig::limits::decompose(clip.pose(0).rotations[thigh]);
        assert!(
            (triple[0].to_degrees() + 125.0).abs() < 1e-3,
            "the hip reads {} deg",
            triple[0].to_degrees()
        );
        assert!(mocap_physics::grounding::ground_offset(&body, clip.pose(0), 0.0) < 1e-6);
    }

    /// Where a **crawl** actually rests, and the contact slots `RL-12` corrected so it can say
    /// so ([DEC-12](../../../docs/adr/dec-12-contact-slots.md)).
    ///
    /// The generator was never the blocker. [`mocap_rig::solver::WholeBody`] takes four
    /// simultaneous strict contacts — both hand heads and both shin heads — and reaches all four
    /// to 1.7e-7 m in five iterations, from the old fixture as its seed, with no joint outside
    /// its hard limits and **nothing** through the floor.
    ///
    /// What a crawl could not do was **say** what it was resting on, and that is geometry rather
    /// than arithmetic. A capsule's contact spheres sit at its bone's head and its tail, so:
    ///
    /// * the sphere a kneeling leg rests on is the **thigh's distal** one, centred on the knee
    ///   joint with a radius of 0.09039 m against the shin's 0.05640 m. Resting the leg leaves
    ///   the shin's head **0.03399 m** above the floor: 34 times [`PLANTED_TOLERANCE`] and
    ///   0.00399 m outside `CONTACT_ENTER_HEIGHT`, and pulling the knee down until the shin's
    ///   head enters that band puts the thigh capsule 0.00399 m **inside** the floor. There is
    ///   no knee height at which both hold — so the knee needed a slot of its own.
    /// * a hand is a palm capsule with fifteen simulated finger links below it, and resting the
    ///   assembly rests it on a fingertip: the palm is then **0.0801 m** up.
    ///
    /// **The correction is asymmetric, and that is this test's main finding.** The decision's
    /// recommendation was to move `shin_l`/`shin_r` to the thighs. Measured here, that would have
    /// been wrong: a **sit plants the shins**, along their length, with no knee bend at all
    /// (`a_sit_rests_on_its_pelvis_and_shins_rather_than_on_nothing`), so the shin slot was never
    /// the misplaced one — it belongs to another skill. The thighs are therefore **added** and the
    /// shins kept, while the palm slot, which no clip plants at all, **moved** to the fingertip.
    /// Nine slots became eleven and [`crate::obs::OBS_SCHEMA`] went 2 → 3.
    ///
    /// Asserted at the end: with those slots a legal crawl states its contacts at **both**
    /// tolerances and reads as [`Support::Grounded`](crate::obs::Support::Grounded), and the two
    /// shin slots stay clear in it — the two skills do not collide on one slot.
    #[test]
    fn a_crawl_states_its_contacts_on_the_slots_rl_12_corrected() {
        let body = Body::canonical();
        let r_thigh = fixtures::capsule_radius(&body, "thigh_l");
        let r_shin = fixtures::capsule_radius(&body, "shin_l");
        assert!(
            (r_thigh - 0.09039).abs() < 5e-5,
            "the thigh is {r_thigh} thick"
        );
        assert!(
            (r_shin - 0.05640).abs() < 5e-5,
            "the shin is {r_shin} thick"
        );
        let band = mocap_core::pose::CONTACT_ENTER_HEIGHT;

        // The generator half: four targets, hit, legal, and not a millimetre through the floor.
        let knee = fixtures::knee_contact_height(&body);
        assert_eq!(knee, r_thigh);
        let hand = fixtures::crawl_hand_height(&body);
        // `fixtures::crawling` is this placement, built here so the solve can be measured.
        let (pose, worst) = fixtures::crawl_placed(&body, knee, hand);
        assert!(worst < 1e-5, "the four targets are {worst} m out");
        let (low, lowest) = fixtures::assembly_clearance(&body, &pose, "hand_l");
        assert!(low.abs() < 1e-4, "the hand rests {low} m off the floor");
        assert_eq!(lowest, "middle_3_l", "a crawl rests on {lowest}");
        let offset = mocap_physics::grounding::ground_offset(&body, &pose, 0.0);
        assert!(
            offset < 1e-6,
            "the crawl pose is {offset} m inside the floor"
        );
        let mut legal = pose.clone();
        let excess = fixtures::legalise(&body, &mut legal);
        assert!(excess < 1e-6, "the clamp moved the crawl by {excess} rad");

        // And it is a crawl: the root pitched to horizontal, on four limbs, with the feet up.
        let state = mocap_physics::BodyState::from_pose(&body, &pose);
        let tilt = mocap_physics::metrics::root_tilt(&body, &state);
        assert!((tilt - 1.5629).abs() < 5e-4, "{tilt} rad of root tilt");
        let link = |name: &str| {
            body.links
                .iter()
                .position(|l| l.joint == body.rig.idx(name))
                .expect("a link")
        };
        let clear = |name: &str| clearance(&body, &state, link(name));
        // The link that rests on the floor at the knee is the thigh, both sides.
        for side in ["thigh_l", "thigh_r"] {
            let c = clear(side);
            assert!(c.abs() < 1e-6, "{side} rests {c} m off the floor");
        }
        for (name, want) in [("foot_l", 0.1425f32), ("toe_l", 0.0870)] {
            let c = clear(name);
            assert!((c - want).abs() < 5e-4, "{name} clears {c} m");
        }

        // The knee slot: 0.0340 m up, which is 0.00399 m outside the contact band.
        let gap = clear("shin_l");
        assert!(
            (gap - (r_thigh - r_shin)).abs() < 1e-5,
            "the knee slot is {gap} m up"
        );
        assert!((gap - 0.03399).abs() < 5e-5, "the knee slot is {gap} m up");
        assert!(gap > band, "{gap} is inside the band after all");
        assert!(
            (gap - band - 0.00399).abs() < 5e-5,
            "{} outside the band",
            gap - band
        );
        // And the other way round costs exactly the same figure in penetration.
        let (sunk, _) = fixtures::crawl_placed(&body, r_shin + band, hand);
        let sunk_state = mocap_physics::BodyState::from_pose(&body, &sunk);
        assert!(
            (clearance(&body, &sunk_state, link("shin_l")) - band).abs() < 1e-5,
            "the knee slot did not reach the band"
        );
        let through = mocap_physics::grounding::ground_offset(&body, &sunk, 0.0);
        assert!(
            (through - (gap - band)).abs() < 1e-5 && (through - 0.00399).abs() < 5e-5,
            "the thigh is {through} m inside the floor"
        );

        // The hand slot: the palm 0.0801 m above the fingertip it rests on, and bringing it
        // into the band is 0.0506 m of finger inside the floor.
        let palm = clear("hand_l");
        assert!((palm - 0.0801).abs() < 5e-4, "the palm is {palm} m up");
        let (knuckled, _) = fixtures::crawl_placed(&body, knee, hand - (palm - band));
        let (fingers, _) = fixtures::assembly_clearance(&body, &knuckled, "hand_l");
        assert!(
            (fingers + 0.0506).abs() < 5e-4,
            "the fingers are {fingers} m off the floor"
        );

        // And now it states itself. The same pose, measured through the corrected slots, is a
        // crawl at the millimetre and at the contact band alike -- not a flight phase.
        let slot = |name: &str| {
            crate::obs::CONTACT_BONES
                .iter()
                .position(|b| *b == name)
                .expect("a contact slot")
        };
        let mut want = [false; crate::obs::CONTACTS];
        for name in ["middle_3_l", "middle_3_r", "thigh_l", "thigh_r"] {
            want[slot(name)] = true;
        }
        for tolerance in [PLANTED_TOLERANCE, band] {
            let flags = planted_on_floor(&body, &pose, tolerance);
            assert_eq!(flags, want, "at {tolerance} m");
            assert_eq!(crate::obs::support(&flags), crate::obs::Support::Grounded);
            assert_eq!(&flags[..crate::obs::FOOT_CONTACTS], &[false; 4]);
        }

        // The two skills do not collide on one slot: a crawl's knees are bent, so the shin heads
        // a *sit* rests on stay clear here by the same 0.03399 m measured above.
        let flags = planted_on_floor(&body, &pose, band);
        for name in ["shin_l", "shin_r", "pelvis"] {
            assert!(
                !flags[slot(name)],
                "{name} should not be planted in a crawl"
            );
        }
    }

    /// What a crawl clip measures, by the functions the rest of this module is measured with:
    /// the deepest penetration over its frames, the furthest a stated contact sits from the
    /// floor, and the worst skate of a contact stated on two consecutive frames.
    ///
    /// The skate is `mocap_physics::foot_skate` over the planted link's contact points **that
    /// are on the floor**, which matters for a thigh as it does not for a foot: a capsule has a
    /// sphere at each end, and the one at the hip is 0.48 m up and travelling at the body's own
    /// speed. It is not a contact, and counting it would measure the crawl's speed.
    fn crawl_errors(body: &Body, c: &Clip) -> (f32, f32, f32) {
        let links = crate::obs::contact_links(body);
        let (mut deepest, mut off_floor, mut skate) = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
        let mut before: Option<mocap_physics::BodyState> = None;
        for i in 0..c.len() {
            deepest = deepest.max(mocap_physics::grounding::ground_offset(
                body,
                c.pose(i),
                0.0,
            ));
            let now = mocap_physics::BodyState::from_pose(body, c.pose(i));
            for (k, link) in links.iter().enumerate() {
                if !flags(c, i)[k] {
                    continue;
                }
                let link = link.expect("every contact bone is a link");
                off_floor = off_floor.max(clearance(body, &now, link).abs());
                let Some(before) = before.as_ref().filter(|_| flags(c, i - 1)[k]) else {
                    continue;
                };
                let on_floor: Vec<_> =
                    mocap_physics::metrics::ground_contacts(body, &now, link, 400.0)
                        .into_iter()
                        .filter(|p| p.position[1] <= PLANTED_TOLERANCE)
                        .collect();
                skate = skate.max(mocap_physics::foot_skate(body, before, &now, &on_floor));
            }
            before = Some(now);
        }
        (deepest, off_floor, skate)
    }

    fn slot(name: &str) -> usize {
        crate::obs::CONTACT_BONES
            .iter()
            .position(|b| *b == name)
            .expect("a contact slot")
    }

    fn link(body: &Body, name: &str) -> usize {
        body.links
            .iter()
            .position(|l| l.joint == body.rig.idx(name))
            .expect("a link")
    }

    /// A crawl is a diagonal gait on hands and knees, it says so on every frame, and it goes
    /// where it was asked to (`RL-12`).
    ///
    /// Measured for `crawl(body, 2, 0.3)`: every frame states exactly one thigh and the
    /// opposite fingertip and nothing else, so every frame is `Support::Grounded` and none is
    /// a flight phase; each of the four is planted for 18 of the 36 frames; the root advances
    /// **0.3600 m** a cycle; and the root stays tilted 1.5629 rad for the whole clip, which is
    /// the placed pose's own tilt — the pitch `Gait` has no parameter for.
    #[test]
    fn a_crawl_is_a_diagonal_gait_on_its_knees_and_fingertips() {
        let body = Body::canonical();
        let speed = 0.3f32;
        let c = crawl(&body, 2, speed);
        assert_eq!(c.len(), 2 * CYCLE_FRAMES);
        assert!(!c.periodic, "a crawl's last frame is a stride downrange");
        assert!(c.states_contacts());
        let (knee, hand) = (
            [slot("thigh_l"), slot("thigh_r")],
            [slot("middle_3_l"), slot("middle_3_r")],
        );
        for i in 0..c.len() {
            let f = flags(&c, i);
            assert_ne!(f[knee[0]], f[knee[1]], "frame {i}: one knee at a time");
            assert_eq!(f[knee[0]], f[hand[1]], "frame {i}: the left knee's hand");
            assert_eq!(f[knee[1]], f[hand[0]], "frame {i}: the right knee's hand");
            assert_eq!(f.iter().filter(|p| **p).count(), 2, "frame {i}: {f:?}");
            assert_eq!(
                c.contacts_at(i).support(),
                Some(crate::obs::Support::Grounded)
            );
            let state = mocap_physics::BodyState::from_pose(&body, c.pose(i));
            let tilt = mocap_physics::metrics::root_tilt(&body, &state);
            assert!((tilt - 1.5629).abs() < 5e-4, "frame {i}: tilted {tilt} rad");
        }
        for s in knee.iter().chain(&hand) {
            let planted = (0..CYCLE_FRAMES).filter(|i| flags(&c, *i)[*s]).count();
            assert_eq!(planted, CYCLE_FRAMES / 2);
        }
        for i in 0..c.len() - CYCLE_FRAMES {
            assert_eq!(c.contacts_at(i), c.contacts_at(i + CYCLE_FRAMES));
        }
        let stride = speed * CYCLE_FRAMES as f32 / FPS;
        let travelled =
            mocap_core::math::distance(c.pose(0).root_position, c.pose(CYCLE_FRAMES).root_position);
        assert!((travelled - stride).abs() < 1e-4, "{travelled} vs {stride}");
        // Straight down the heading: nothing sideways, and the same height a cycle on.
        let w = mocap_rig::fk(&body.rig, &grounded_rest(&body));
        let heading = mocap_rig::kinematics::heading(&body.rig, &w);
        let gone = sub(c.pose(CYCLE_FRAMES).root_position, c.pose(0).root_position);
        assert!((mocap_core::math::dot(gone, heading) - stride).abs() < 1e-4);
    }

    /// The acceptance criterion's own sentence: every frame legal and grounded, a planted
    /// contact's skate at zero, and a stated contact that is on the floor.
    ///
    /// Measured for `crawl(body, 2, 0.3)`: nothing deeper than **2.4e-7 m** in the floor, every
    /// stated contact within **2.4e-7 m** of it, and a worst planted-contact skate of
    /// **3.2e-7 m** a frame — all three the f32 round trip through FK. The hand's is zero
    /// because its bone frame is held; the knee's is zero because it **rolls**, and the second
    /// half of the test is what that buys: the same planted knee read as a sphere spun in
    /// place — the contact point followed back without the knee's own advance — slides
    /// **1.60 mm** a frame, and over one stance the knee joint travels **0.0288 m** along the
    /// floor, which is `2 r a` for the 0.1595 rad the stance thigh pitches either side of
    /// vertical.
    #[test]
    fn a_planted_knee_rolls_and_a_planted_hand_holds_so_neither_skates() {
        let body = Body::canonical();
        let speed = 0.3f32;
        let c = crawl(&body, 2, speed);
        let (deepest, off_floor, skate) = crawl_errors(&body, &c);
        // Printed as well as bounded: the figures in this test's documentation and in the
        // SPEC are read from here.
        println!(
            "crawl at {speed} m/s: {deepest:e} m deep, stated contacts within {off_floor:e} m, \
             planted skate {skate:e} m"
        );
        assert!(deepest < 1e-6, "{deepest} m inside the floor");
        assert!(off_floor < 1e-6, "a stated contact is {off_floor} m off");
        assert!(skate < 1e-5, "worst planted-contact skate {skate} m");

        // The roll, read off the clip: over the left knee's first stance the knee joint
        // advances by the arc the thigh's sphere turned through.
        let rig = &body.rig;
        let radius = fixtures::capsule_radius(&body, "thigh_l");
        let half_pitch = Crawler::new(&body).half_pitch(stride_of(speed, CYCLE_FRAMES));
        assert!((half_pitch - 0.1595).abs() < 5e-4, "{half_pitch} rad");
        let half = CYCLE_FRAMES / 2;
        let knee = |i: usize| mocap_rig::fk(rig, c.pose(i)).heads[rig.idx("shin_l")];
        let (first, last) = (knee(0), knee(half - 1));
        assert!((first[1] - radius).abs() < 1e-6 && (last[1] - radius).abs() < 1e-6);
        // Seventeen of the stance's eighteen frame intervals are inside it.
        let rolled = mocap_core::math::distance(first, last);
        let want = radius * 2.0 * half_pitch * (half - 1) as f32 / half as f32;
        assert!((rolled - want).abs() < 1e-5, "rolled {rolled} m, {want} m");
        let whole = radius * 2.0 * half_pitch;
        assert!((whole - 0.0288).abs() < 5e-4, "a stance rolls {whole} m");
        // And what a knee that pivoted instead would have read as: `r sin(dtheta)` a frame.
        let per_frame = 2.0 * half_pitch / half as f32;
        let pivoting = radius * per_frame.sin();
        assert!((pivoting - 1.60e-3).abs() < 5e-5, "{pivoting} m a frame");
        assert!(pivoting > 100.0 * skate);
    }

    /// The root's height is not a parameter of a crawl: it is what the planted knee leaves it.
    ///
    /// On every frame the stance hip is the thigh's length from the stance knee, which is on
    /// the floor at the thigh's own radius — so the hip, and the root with it, rides an arc
    /// over the knee. Measured at 0.3 m/s: the root is highest with the hip over the knee, at
    /// **0.6036 m**, and **6.04 mm** lower at each end of a stance, which is `L (1 - cos a)`
    /// for the thigh's 0.4757 m and the stance's 0.1595 rad.
    #[test]
    fn a_crawls_root_height_is_what_its_planted_knee_leaves_it() {
        let body = Body::canonical();
        let rig = &body.rig;
        let speed = 0.3f32;
        let c = crawl(&body, 1, speed);
        let length = rig.joints[rig.idx("thigh_l")].length;
        let radius = fixtures::capsule_radius(&body, "thigh_l");
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for i in 0..c.len() {
            let w = mocap_rig::fk(rig, c.pose(i));
            let side = if flags(&c, i)[slot("thigh_l")] {
                "_l"
            } else {
                "_r"
            };
            let hip = w.heads[rig.idx(&format!("thigh{side}"))];
            let knee = w.heads[rig.idx(&format!("shin{side}"))];
            assert!(
                (knee[1] - radius).abs() < 1e-6,
                "frame {i}: knee at {}",
                knee[1]
            );
            let span = mocap_core::math::distance(hip, knee);
            assert!((span - length).abs() < 1e-6, "frame {i}: {span}");
            low = low.min(c.pose(i).root_position[1]);
            high = high.max(c.pose(i).root_position[1]);
        }
        let half_pitch = Crawler::new(&body).half_pitch(stride_of(speed, CYCLE_FRAMES));
        let bob = length * (1.0 - half_pitch.cos());
        assert!((high - 0.6036).abs() < 5e-4, "the root peaks at {high} m");
        assert!((high - low - bob).abs() < 1e-5, "{} vs {bob}", high - low);
        assert!((bob - 6.04e-3).abs() < 5e-5, "a bob of {bob} m");
        // Standing still it does not bob at all, and nothing about the clip is undefined.
        let still = crawl(&body, 1, 0.0);
        assert!(
            still
                .frames
                .iter()
                .all(|f| f.root_position == still.frames[0].root_position)
        );
        assert_eq!(crawl(&body, 1, f32::NAN), still);
    }

    /// A limb that is not stated as planted is off the floor once its swing is under way, by
    /// either tolerance, and nothing else ever touches.
    ///
    /// Measured at 0.3 m/s, at mid-swing: the swinging knee's sphere **0.0376 m** clear — the
    /// thigh rolled [`KNEE_SWING_OUT`] out of its plane, since a one-bone leg has no other
    /// lift — and the swinging fingertip 0.0600 m, so the contact set measured from the pose
    /// equals the stated one at [`PLANTED_TOLERANCE`] and at the contact band alike. Over the
    /// whole clip the toe boxes stay **0.108 m** up, the heels 0.162 m, the pelvis 0.46 m, and
    /// the shin heads — a *sit's* slots — the same **0.0340 m** the placed pose leaves them.
    #[test]
    fn a_swinging_knee_and_hand_clear_the_floor_and_nothing_else_touches() {
        let body = Body::canonical();
        let c = crawl(&body, 1, 0.3);
        let band = mocap_core::pose::CONTACT_ENTER_HEIGHT;
        let half = CYCLE_FRAMES / 2;
        for mid in [half / 2, half + half / 2] {
            let stated = flags(&c, mid);
            for tolerance in [PLANTED_TOLERANCE, band] {
                assert_eq!(
                    planted_on_floor(&body, c.pose(mid), tolerance),
                    stated,
                    "frame {mid} at {tolerance} m"
                );
            }
            let state = mocap_physics::BodyState::from_pose(&body, c.pose(mid));
            let (knee, tip) = if stated[slot("thigh_l")] {
                ("thigh_r", "middle_3_l")
            } else {
                ("thigh_l", "middle_3_r")
            };
            let lifted = clearance(&body, &state, link(&body, knee));
            assert!((lifted - 0.0376).abs() < 5e-4, "{knee} is {lifted} m up");
            assert!(lifted > band);
            let raised = clearance(&body, &state, link(&body, tip));
            assert!((raised - SWING_LIFT).abs() < 5e-4, "{tip} is {raised} m up");
        }
        // Every frame: a stated contact is measured, and the links no crawl plants stay up.
        let mut lowest = [f32::INFINITY; 4];
        for i in 0..c.len() {
            let measured = planted_on_floor(&body, c.pose(i), PLANTED_TOLERANCE);
            let stated = flags(&c, i);
            for k in 0..crate::obs::CONTACTS {
                assert!(!stated[k] || measured[k], "frame {i} slot {k}");
            }
            let state = mocap_physics::BodyState::from_pose(&body, c.pose(i));
            for (n, name) in ["toe", "foot", "shin"].iter().enumerate() {
                for side in ["_l", "_r"] {
                    let up = clearance(&body, &state, link(&body, &format!("{name}{side}")));
                    lowest[n] = lowest[n].min(up);
                }
            }
            lowest[3] = lowest[3].min(clearance(&body, &state, link(&body, "pelvis")));
        }
        for (got, want) in lowest.iter().zip([0.108f32, 0.162, 0.0340, 0.46]) {
            assert!((got - want).abs() < 2e-3, "{lowest:?}");
        }
    }

    /// [`crawl`]'s own bound, measured the way every other bound here is: by bisection
    /// against a micrometre, over the errors of `crawl_errors`.
    ///
    /// Measured on the canonical body: the fastest crawl whose planted contacts stay where
    /// they were put is **0.526211 m/s**, recorded rounded down as [`MAX_CRAWL_SPEED`]. What
    /// saturates is the **wrist**: at the bound a planted hand's z swing reads **30.00°** of
    /// the ±30° the rig allows, while the arm is at 0.4718 m of its 0.4890 m and the stance
    /// hip at 101.3° of 125°. A thousandth of a metre per second past it the error is
    /// **0.11 mm**; a tenth past it, 4.9 mm. Because that error includes fingers through the
    /// floor, the bound is clamped: a faster ask comes back as the bound.
    #[test]
    fn a_crawl_faster_than_max_crawl_speed_turns_a_planted_hand_on_its_wrist() {
        let body = Body::canonical();
        let mut crawler = Crawler::new(&body);
        let mut error = |speed: f32| {
            let c = crawler.clip(1, stride_of(speed, CYCLE_FRAMES));
            let (deepest, off_floor, skate) = crawl_errors(&body, &c);
            deepest.max(off_floor).max(skate)
        };
        let (mut lo, mut hi) = (0.4f32, 0.65f32);
        for _ in 0..18 {
            let mid = 0.5 * (lo + hi);
            if error(mid) > 1e-6 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        assert!((lo - 0.526211).abs() < 2e-4, "the bound moved: {lo} m/s");
        assert!(MAX_CRAWL_SPEED <= lo, "{MAX_CRAWL_SPEED} is above {lo}");
        let just_over = error(lo + 1e-3);
        assert!(
            (just_over - 1.1e-4).abs() < 3e-5,
            "a millimetre a second over reads {just_over} m"
        );
        let over = error(1.1 * lo);
        assert!(over > 1e-3, "a tenth over reads {over} m");
        let half_again = crawler.clip(1, stride_of(1.5 * lo, CYCLE_FRAMES));
        let sunk = crawl_errors(&body, &half_again).0;
        assert!(
            sunk > 1e-3,
            "half again the bound is {sunk} m inside the floor"
        );
        println!(
            "crawl bound {lo} m/s: {just_over:e} m at +0.001 m/s, {over:e} m at 1.1x, \
             {sunk:e} m of penetration at 1.5x"
        );

        // What saturates: the planted hand's wrist, on its z swing.
        let rig = &body.rig;
        let at_bound = crawler.clip(1, stride_of(MAX_CRAWL_SPEED, CYCLE_FRAMES));
        let (mut wrist, mut reach, mut hip) = (0.0f32, 0.0f32, 0.0f32);
        for i in 0..at_bound.len() {
            let w = mocap_rig::fk(rig, at_bound.pose(i));
            for side in ["_l", "_r"] {
                let planted_hand = flags(&at_bound, i)[slot(&format!("middle_3{side}"))];
                let hand = rig.idx(&format!("hand{side}"));
                if planted_hand {
                    let z = mocap_rig::limits::decompose(at_bound.pose(i).rotations[hand])[1];
                    wrist = wrist.max(z.abs());
                    let shoulder = rig.idx(&format!("upper_arm{side}"));
                    reach = reach.max(mocap_core::math::distance(w.heads[shoulder], w.heads[hand]));
                }
                let thigh = rig.idx(&format!("thigh{side}"));
                let x = mocap_rig::limits::decompose(at_bound.pose(i).rotations[thigh])[0];
                hip = hip.max(-x);
            }
        }
        println!(
            "at {MAX_CRAWL_SPEED} m/s: planted wrist z {} deg, reach {reach} m, hip flexion {} \
             deg, stance half pitch {} deg",
            wrist.to_degrees(),
            hip.to_degrees(),
            crawler
                .half_pitch(stride_of(MAX_CRAWL_SPEED, CYCLE_FRAMES))
                .to_degrees()
        );
        let limit = rig.joints[rig.idx("hand_l")].hard.z[1];
        assert!((limit.to_degrees() - 30.0).abs() < 1e-3);
        assert!(
            (wrist - limit).abs() < 2e-3,
            "the planted wrist reads {} deg",
            wrist.to_degrees()
        );
        let arm =
            rig.joints[rig.idx("upper_arm_l")].length + rig.joints[rig.idx("forearm_l")].length;
        assert!(
            (reach - 0.4718).abs() < 1e-3 && (arm - 0.4890).abs() < 1e-3,
            "{reach} of {arm}"
        );
        assert!(
            (hip.to_degrees() - 101.3).abs() < 0.5,
            "{} deg",
            hip.to_degrees()
        );

        // And `crawl` itself never produces the illegal clip.
        assert_eq!(crawl(&body, 1, 2.0), crawl(&body, 1, MAX_CRAWL_SPEED));
        let (deepest, off_floor, skate) = crawl_errors(&body, &crawl(&body, 1, 2.0));
        assert!(deepest.max(off_floor).max(skate) < 1e-5);
    }

    /// The raw sit pose at any flexion, clamp included but without the clamp on the
    /// *parameter*: what the bound tests cross the bound with.
    fn raw_sit_pose(body: &Body, flexion: f32) -> Pose {
        let mut p = mocap_rig::kinematics::rest_pose(&body.rig);
        for side in ["_l", "_r"] {
            let thigh = body.rig.idx(&format!("thigh{side}"));
            p.rotations[thigh] = (Quat::from_rotation_vector([-flexion, 0.0, 0.0])
                * p.rotations[thigh])
                .normalized();
        }
        for (j, q) in p.rotations.iter_mut().enumerate() {
            *q = body.rig.joints[j].hard.clamp(*q);
        }
        let pelvis = body
            .links
            .iter()
            .position(|l| l.joint == body.rig.idx("pelvis"))
            .expect("the pelvis is a link");
        let state = mocap_physics::BodyState::from_pose(body, &p);
        p.root_position[1] -= clearance(body, &state, pelvis);
        p
    }
}

/// The placed crawl pose as a test fixture: the one [`crawl`] is built around.
///
/// The placement itself ([`crawl_placed`]) is the generator's now and lives with it; what is
/// left here is the single pose the measurements of `RL-12`'s contact slots are taken on, and
/// the reward's and the termination's readings of a grounded pose, in [`crate::reward`] and
/// [`crate::episode`]. A sit used to have a fixture here too and does not need one any more:
/// it is [`sit`].
#[cfg(test)]
pub(crate) mod fixtures {
    use super::*;

    pub(crate) use super::{
        assembly_clearance, capsule_radius, crawl_hand_height, crawl_placed, knee_contact_height,
        legalise,
    };

    /// The legal crawl: on hands and knees, nothing through the floor.
    ///
    /// Exactly [`crawl_placed`] at [`knee_contact_height`] and [`crawl_hand_height`], which is
    /// how `a_crawl_states_its_contacts_on_the_slots_rl_12_corrected` builds it as well and
    /// the template [`crawl`] moves the four limbs of.
    pub(crate) fn crawling(body: &Body) -> Pose {
        crawl_placed(body, knee_contact_height(body), crawl_hand_height(body)).0
    }
}
