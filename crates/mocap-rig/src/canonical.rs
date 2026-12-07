//! Canonical solve (SPEC.md, "Canonical solve: IK replication"): incoming motion is replicated
//! on the Canonical Rig with its IK setup, giving Canonical Motion (root track, local rotations,
//! contacts, face weights, per-joint confidence) as [`PoseFrame`]s.
//!
//! - Confident measured rotations are used directly (FK).
//! - Measured positions drive effectors and IK resolves the chains, so bone lengths stay
//!   constant, limits hold and noise that violates the skeleton is removed.
//! - Foot contacts are detected and locked.
//!
//! **One contact gate, two modes.** Both modes decide a pivot is planted with
//! [`contact_gate`]: `mocap_core::pose`'s hysteresis band for the height, and the speed terms
//! of [`CanonicalOptions`] on top. The band is read from `mocap-core` and is not an option,
//! because two tunable heights are what let Transfer plant a foot at 6 cm while Live planted
//! it at 3 cm (D5).
//!
//! **Live** ([`LiveSolver`]): causal, per frame, analytic limb IK and one-pass spine/finger
//! solvers warm-started from the previous frame, causal contact detection with hysteresis.
//! **Transfer** ([`solve_clip`]): bidirectional smoothing of effector tracks, global foot-lock
//! planning over the clip, and the windowed whole-body solve.
//!
//! Accepts 3D (world-space) observations only; image-space subjects are skipped (the capability
//! the mapper declares, see mocap-core SPEC "Provenance and 2D vs 3D").

// Index loops below address several parallel arrays (or do index arithmetic) with the
// same counter, so iterating one of them would obscure rather than clarify.
#![allow(clippy::needless_range_loop)]

use crate::ik;
use crate::kinematics::{WorldPose, fk, fk_into, marker_position, rest_pose};
use crate::rig::Rig;
use crate::solver::{Point, Prior, SolveOptions, Task, WholeBody};
use mocap_core::math::{Quat, Vec3, add, cross, length, normalize, scale, sub};
use mocap_core::pose::{Contact, Pose, PoseFrame, contact_state_for};
use mocap_core::stream::{Frame, JointMeasurement, Space, Subject};
use mocap_core::topology;
use std::collections::BTreeMap;

/// A measured position for a point on a canonical joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    pub joint: usize,
    pub point: Point,
    pub position: Vec3,
    pub confidence: f32,
}

/// Everything the canonical solve uses from one subject in one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Measured {
    pub timestamp: f64,
    pub frame_index: u64,
    /// Measured local rotations (canonical topology) with confidence.
    pub rotations: Vec<Option<(Quat, f32)>>,
    pub targets: Vec<Target>,
    /// World root (pelvis) transform, if measured.
    pub root: Option<(Vec3, Quat, f32)>,
    /// World head orientation from the face head pose, if measured.
    pub head: Option<(Quat, f32)>,
    pub gaze: Option<(Vec3, f32)>,
    pub face: Vec<f32>,
}

/// Tuning of the canonical solve.
#[derive(Clone, Debug, PartialEq)]
pub struct CanonicalOptions {
    /// Measured rotations below this confidence are not applied directly.
    pub rotation_confidence: f32,
    pub ground_y: f32,
    /// A foot pivot enters contact when it is inside [`mocap_core::pose::CONTACT_ENTER_HEIGHT`]
    /// of its rest height above ground *and* moves slower than this (m/s).
    pub contact_speed: f32,
    /// ...and leaves it above [`mocap_core::pose::CONTACT_RELEASE_HEIGHT`] or above this speed.
    ///
    /// The height band is deliberately not an option: see the module doc on the contact gate.
    pub release_speed: f32,
    /// Transfer: minimum contact length in frames.
    pub min_contact_frames: usize,
    /// Transfer: standard deviation of the zero-phase smoothing, in frames.
    pub smoothing_sigma: f32,
    /// Transfer: frames per whole-body window and overlap between windows.
    pub window: usize,
    pub overlap: usize,
}

impl Default for CanonicalOptions {
    fn default() -> Self {
        CanonicalOptions {
            rotation_confidence: 0.3,
            ground_y: 0.0,
            contact_speed: 0.3,
            release_speed: 0.6,
            min_contact_frames: 3,
            smoothing_sigma: 1.0,
            window: 16,
            overlap: 4,
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum CanonicalError {
    #[error("subject {0} has no world-space observation")]
    NotWorldSpace(u64),
    #[error("subject {0} not in frame")]
    MissingSubject(u64),
}

/// The mapping from a stream topology joint to a point on the canonical rig.
fn mapping(rig: &Rig, skeleton: &str) -> Vec<Option<(usize, Point)>> {
    let Some(t) = topology::topology(skeleton) else {
        return vec![];
    };
    if skeleton == topology::CANONICAL_BODY {
        // By name, not by index: a rig profile without an optional bone has the canonical
        // bones in canonical *order* but not at canonical *indices*, so `0..rig.len()` would
        // feed the stream's toe measurement to the next bone along.
        return topology::canonical_body_names()
            .iter()
            .map(|n| rig.index(n).map(|j| (j, Point::Head)))
            .collect();
    }
    t.names.iter().map(|n| map_name(rig, n)).collect()
}

fn hand_point(rig: &Rig, side: &str, name: &str) -> Option<(usize, Point)> {
    let (digit, joint) = name.split_once('_')?;
    if name == "wrist" {
        return Some((rig.idx(&format!("hand_{side}")), Point::Head));
    }
    let (bone, point) = match (digit, joint) {
        ("thumb", "cmc") => (1, Point::Head),
        ("thumb", "mcp") => (2, Point::Head),
        ("thumb", "ip") => (3, Point::Head),
        ("thumb", "tip") => (3, Point::Tail),
        (_, "mcp") => (1, Point::Head),
        (_, "pip") => (2, Point::Head),
        (_, "dip") => (3, Point::Head),
        (_, "tip") => (3, Point::Tail),
        _ => return None,
    };
    Some((rig.index(&format!("{digit}_{bone}_{side}"))?, point))
}

fn map_name(rig: &Rig, n: &str) -> Option<(usize, Point)> {
    let (side, rest) = n
        .strip_prefix("left_")
        .map(|r| ("l", r))
        .or_else(|| n.strip_prefix("right_").map(|r| ("r", r)))?;
    if let Some(h) = rest.strip_prefix("hand_") {
        return hand_point(rig, side, h);
    }
    let (bone, point) = match rest {
        "shoulder" => ("upper_arm", Point::Head),
        "elbow" => ("forearm", Point::Head),
        "wrist" => ("hand", Point::Head),
        "hip" => ("thigh", Point::Head),
        "knee" => ("shin", Point::Head),
        "ankle" => ("foot", Point::Head),
        "eye" => ("eye", Point::Head),
        "big_toe" => ("toe", Point::Tail),
        "heel" => {
            let m = rig.marker(&format!("heel_{side}"))?;
            return Some((m.joint, Point::Local(m.local)));
        }
        _ => return None,
    };
    Some((rig.index(&format!("{bone}_{side}"))?, point))
}

fn world_space(space: &Space) -> bool {
    matches!(space, Space::World)
}

fn push_targets(
    out: &mut Vec<Target>,
    map: &[Option<(usize, Point)>],
    joints: &[JointMeasurement],
) {
    for j in joints {
        if let (Some(Some((joint, point))), Some(p)) = (map.get(j.joint_id as usize), j.position)
            && j.confidence > 0.0
        {
            out.push(Target {
                joint: *joint,
                point: *point,
                position: p,
                confidence: j.confidence,
            });
        }
    }
}

/// Extract the canonical-solve inputs from one subject.
pub fn measure(rig: &Rig, frame: &Frame, subject: &Subject) -> Result<Measured, CanonicalError> {
    let mut m = Measured {
        timestamp: frame.timestamp,
        frame_index: frame.frame_index,
        rotations: vec![None; rig.len()],
        targets: vec![],
        root: None,
        head: None,
        gaze: None,
        face: vec![],
    };
    let mut any = false;
    if let Some(b) = &subject.body
        && world_space(&b.space)
    {
        any = true;
        let map = mapping(rig, &b.skeleton_id);
        if b.skeleton_id == topology::CANONICAL_BODY {
            for j in &b.joints {
                if let Some(r) = j.rotation
                    && (j.joint_id as usize) < rig.len()
                {
                    m.rotations[j.joint_id as usize] = Some((Quat(r).normalized(), j.confidence));
                }
            }
        }
        push_targets(&mut m.targets, &map, &b.joints);
    }
    for (side, hand) in [("l", &subject.hands.left), ("r", &subject.hands.right)] {
        if let Some(h) = hand
            && world_space(&h.space)
        {
            any = true;
            let t = topology::topology(topology::HAND_21).expect("hand21 exists");
            let map: Vec<_> = t.names.iter().map(|n| hand_point(rig, side, n)).collect();
            push_targets(&mut m.targets, &map, &h.joints);
        }
    }
    if let Some(r) = &subject.root {
        any = true;
        m.root = Some((
            r.value.position,
            Quat(r.value.rotation).normalized(),
            r.confidence,
        ));
    }
    if let Some(f) = &subject.face {
        if let Some(h) = &f.head_pose {
            m.head = Some((Quat(h.value.rotation).normalized(), h.confidence));
        }
        if let Some(g) = &f.gaze {
            m.gaze = Some((normalize(g.value), g.confidence));
        }
        if let (Some(set), Some(w)) = (&f.blendshape_set, &f.blendshapes)
            && *set == rig.face_set
        {
            m.face = w.iter().map(|x| x.value).collect();
        }
    }
    if !any {
        return Err(CanonicalError::NotWorldSpace(subject.track_id));
    }
    // Strongest measurement per (joint, point) wins.
    m.targets.sort_by(|a, b| {
        b.confidence
            .partial_cmp(&a.confidence)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut seen: Vec<(usize, Point)> = vec![];
    m.targets.retain(|t| {
        if seen.contains(&(t.joint, t.point)) {
            false
        } else {
            seen.push((t.joint, t.point));
            true
        }
    });
    Ok(m)
}

impl Measured {
    fn target(&self, joint: usize, point: Point) -> Option<&Target> {
        self.targets
            .iter()
            .find(|t| t.joint == joint && t.point == point)
    }

    fn head_of(&self, joint: usize) -> Option<&Target> {
        self.target(joint, Point::Head)
    }
}

/// Indices of the bones the solve needs, resolved once.
#[derive(Clone, Debug)]
struct Bones {
    spine_chain: [usize; 4],
    head: usize,
    eyes: [usize; 2],
    upper_arm: [usize; 2],
    forearm: [usize; 2],
    hand: [usize; 2],
    digits: [[[usize; 3]; 5]; 2],
    thigh: [usize; 2],
    shin: [usize; 2],
    foot: [usize; 2],
    /// The bone whose *tail* is the foot's forward pivot: the toe, or — on a profile without
    /// toes — the foot itself, whose tail is the ball (SPEC.md, "Rig profiles").
    toe: [usize; 2],
    heel_marker: [usize; 2],
    /// Rest heights of the (heel, toe tip) pivots above the ground.
    pivot_rest_height: [[f32; 2]; 2],
}

impl Bones {
    fn new(rig: &Rig) -> Bones {
        let s = ["l", "r"];
        let i = |n: &str| rig.idx(n);
        let per = |p: &str| [i(&format!("{p}_l")), i(&format!("{p}_r"))];
        let digits = s
            .map(|side| topology::DIGITS.map(|d| [1, 2, 3].map(|k| i(&format!("{d}_{k}_{side}")))));
        let heel_marker = s.map(|side| {
            rig.markers
                .iter()
                .position(|m| m.name == format!("heel_{side}"))
                .expect("rig has heel markers")
        });
        let w = fk(rig, &rest_pose(rig));
        let toe = s.map(|side| {
            rig.folded(&format!("toe_{side}"))
                .expect("the toe folds into the foot")
        });
        let pivot_rest_height = [0, 1].map(|k| {
            [
                marker_position(rig, &w, heel_marker[k])[1],
                w.tail(rig, toe[k])[1],
            ]
        });
        Bones {
            spine_chain: ["spine", "chest", "upper_chest", "neck"].map(i),
            head: i("head"),
            eyes: per("eye"),
            upper_arm: per("upper_arm"),
            forearm: per("forearm"),
            hand: per("hand"),
            digits,
            thigh: per("thigh"),
            shin: per("shin"),
            foot: per("foot"),
            toe,
            heel_marker,
            pivot_rest_height,
        }
    }

    /// World positions of the (heel, toe tip) pivots of foot `k`.
    fn pivots(&self, rig: &Rig, w: &WorldPose, k: usize) -> [Vec3; 2] {
        [
            marker_position(rig, w, self.heel_marker[k]),
            w.tail(rig, self.toe[k]),
        ]
    }

    /// Pivot positions in the foot bone frame (relative to the ankle).
    fn pivot_locals(&self, rig: &Rig, k: usize) -> [Vec3; 2] {
        let foot = self.foot[k];
        let heel = rig.markers[self.heel_marker[k]].local;
        // Toe tail in the foot frame, at rest (the toe is not part of the foot roll).
        let w = fk(rig, &rest_pose(rig));
        let tip = w.tail(rig, self.toe[k]);
        let toe_local = w.rotations[foot].inverse().rotate(sub(tip, w.heads[foot]));
        [heel, toe_local]
    }
}

const SPINE_STIFFNESS: [f32; 4] = [0.3, 0.4, 0.5, 0.2];
const PIVOT_NAMES: [[&str; 2]; 2] = [["ik_heel_l", "ik_toe_l"], ["ik_heel_r", "ik_toe_r"]];

/// Pelvis world rotation from hip and spine positions (rest frame mapped onto the measured one).
fn pelvis_from_positions(rig: &Rig, b: &Bones, m: &Measured) -> Option<(Quat, f32)> {
    let hl = m.head_of(b.thigh[0])?;
    let hr = m.head_of(b.thigh[1])?;
    let up_t = m
        .head_of(b.spine_chain[1])
        .or_else(|| m.head_of(b.spine_chain[3]))
        .or_else(|| m.head_of(b.upper_arm[0]))?;
    let rest = fk(rig, &rest_pose(rig));
    let rest_up_joint = up_t.joint;
    let mid = scale(add(hl.position, hr.position), 0.5);
    let rest_mid = scale(add(rest.heads[b.thigh[0]], rest.heads[b.thigh[1]]), 0.5);
    let x = normalize(sub(hl.position, hr.position));
    let x0 = normalize(sub(rest.heads[b.thigh[0]], rest.heads[b.thigh[1]]));
    let up = sub(up_t.position, mid);
    let up0 = sub(rest.heads[rest_up_joint], rest_mid);
    let ortho = |u: Vec3, x: Vec3| normalize(sub(u, scale(x, mocap_core::math::dot(u, x))));
    let d = ik::frame_rotation(x0, ortho(up0, x0), x, ortho(up, x));
    let conf = hl.confidence.min(hr.confidence).min(up_t.confidence);
    Some((d * rig.joints[0].rest_rotation, conf))
}

/// Root (pelvis head) position from the measured hips when the pelvis is not measured directly.
fn root_from_hips(rig: &Rig, b: &Bones, m: &Measured, pelvis_world: Quat) -> Option<Vec3> {
    let hl = m.head_of(b.thigh[0])?;
    let hr = m.head_of(b.thigh[1])?;
    let mid = scale(add(hl.position, hr.position), 0.5);
    // Pelvis head relative to the hip midpoint, in the pelvis frame at rest.
    let rest = fk(rig, &rest_pose(rig));
    let rest_mid = scale(add(rest.heads[b.thigh[0]], rest.heads[b.thigh[1]]), 0.5);
    let off = rig.joints[0]
        .rest_rotation
        .inverse()
        .rotate(sub(rest.heads[0], rest_mid));
    Some(add(mid, pelvis_world.rotate(off)))
}

/// Palm or foot orientation from three measured points: rest frame onto measured frame.
fn orientation_from_points(rest: [Vec3; 3], now: [Vec3; 3], rest_rotation: Quat) -> Option<Quat> {
    let frame = |p: [Vec3; 3]| -> Option<(Vec3, Vec3)> {
        let u = sub(p[1], p[0]);
        let n = cross(u, sub(p[2], p[0]));
        if length(u) < 1e-5 || length(n) < 1e-8 {
            return None;
        }
        Some((normalize(u), normalize(n)))
    };
    let (u0, n0) = frame(rest)?;
    let (u1, n1) = frame(now)?;
    Some(ik::frame_rotation(u0, n0, u1, n1) * rest_rotation)
}

/// One analytic pass (both modes): FK where rotations are confident, then the chain solvers.
/// `locks[k]` holds locked world positions of foot `k`'s (heel, toe) pivots.
fn analytic_pass(
    rig: &Rig,
    b: &Bones,
    opts: &CanonicalOptions,
    m: &Measured,
    pose: &mut Pose,
    w: &mut WorldPose,
    locks: &[[Option<Vec3>; 2]; 2],
) {
    for (j, r) in m.rotations.iter().enumerate() {
        if let Some((q, c)) = r
            && *c >= opts.rotation_confidence
        {
            pose.rotations[j] = rig.joints[j].hard.clamp(pose.rotations[j].slerp(*q, *c));
        }
    }
    // Pelvis orientation and root position.
    let pelvis_rot = match (m.root, m.rotations[0]) {
        (Some((_, q, c)), _) if c >= opts.rotation_confidence => Some((q, c)),
        (_, Some((q, c))) if c >= opts.rotation_confidence => {
            Some((rig.joints[0].rest_rotation * q, c))
        }
        _ => pelvis_from_positions(rig, b, m),
    };
    if let Some((q, c)) = pelvis_rot {
        let target = rig.joints[0].rest_rotation.inverse() * q;
        pose.rotations[0] = pose.rotations[0].slerp(target.normalized(), c);
    }
    fk_into(rig, pose, w);
    let pelvis_world = w.rotations[0];
    let root = m
        .head_of(0)
        .map(|t| t.position)
        .or(m.root.map(|r| r.0))
        .or_else(|| root_from_hips(rig, b, m, pelvis_world));
    if let Some(r) = root {
        pose.root_position = r;
    }
    fk_into(rig, pose, w);

    // Spine and neck towards the head joint; then the head orientation.
    if let Some(t) = m.head_of(b.head) {
        ik::spine_chain(
            rig,
            pose,
            w,
            &b.spine_chain,
            &SPINE_STIFFNESS,
            t.position,
            t.confidence,
        );
    }
    if m.rotations[b.head].is_none_or(|(_, c)| c < opts.rotation_confidence)
        && let Some((q, c)) = m.head
    {
        ik::set_world_rotation(rig, pose, w, b.head, q, c);
    }

    for k in 0..2 {
        // Arm: wrist target, elbow as the pole.
        if let Some(t) = m.head_of(b.hand[k]) {
            let pole = m.head_of(b.forearm[k]).map(|e| e.position);
            ik::two_bone(
                rig,
                pose,
                w,
                b.upper_arm[k],
                b.forearm[k],
                t.position,
                pole,
                t.confidence,
            );
        }
        let digit_points = |d: usize| m.head_of(b.digits[k][d][0]).map(|t| t.position);
        if m.rotations[b.hand[k]].is_none_or(|(_, c)| c < opts.rotation_confidence)
            && let (Some(wrist), Some(index), Some(pinky)) = (
                m.head_of(b.hand[k]).map(|t| t.position),
                digit_points(1),
                digit_points(4),
            )
        {
            let rest = fk(rig, &rest_pose(rig));
            let r = [
                rest.heads[b.hand[k]],
                rest.heads[b.digits[k][1][0]],
                rest.heads[b.digits[k][4][0]],
            ];
            if let Some(q) = orientation_from_points(
                r,
                [wrist, index, pinky],
                rig.joints[b.hand[k]].rest_rotation,
            ) {
                ik::set_world_rotation(rig, pose, w, b.hand[k], q, 1.0);
            }
        }
        for (d, digit) in b.digits[k].iter().enumerate() {
            if let Some(t) = m.target(digit[2], Point::Tail) {
                ik::finger(rig, pose, w, *digit, d == 0, t.position, t.confidence);
            }
        }

        // Leg: ankle target (locked pivots win), knee as the pole, then the foot.
        // A confident measured foot rotation was already applied by FK above.
        let foot_rot = if m.rotations[b.foot[k]].is_some_and(|(_, c)| c >= opts.rotation_confidence)
        {
            None
        } else {
            let heel = m.target(b.foot[k], Point::Local(rig.markers[b.heel_marker[k]].local));
            let toe = m.target(b.toe[k], Point::Tail);
            let ankle = m.head_of(b.foot[k]);
            match (heel, toe, ankle) {
                (Some(h), Some(t), Some(a)) => {
                    let rest = fk(rig, &rest_pose(rig));
                    let r = [
                        marker_position(rig, &rest, b.heel_marker[k]),
                        rest.tail(rig, b.toe[k]),
                        rest.heads[b.foot[k]],
                    ];
                    orientation_from_points(
                        r,
                        [h.position, t.position, a.position],
                        rig.joints[b.foot[k]].rest_rotation,
                    )
                    .map(|q| (q, h.confidence.min(t.confidence)))
                }
                _ => None,
            }
        };
        let current_foot = foot_rot.map_or(w.rotations[b.foot[k]], |(q, _)| q);
        let pivots = b.pivot_locals(rig, k);
        let locked: Vec<(Vec3, Vec3)> = (0..2)
            .filter_map(|p| locks[k][p].map(|l| (pivots[p], l)))
            .collect();
        let ankle_target = ik::locked_ankle(current_foot, &locked)
            .map(|a| (a, 1.0))
            .or_else(|| m.head_of(b.foot[k]).map(|t| (t.position, t.confidence)));
        if let Some((a, c)) = ankle_target {
            let ground: Vec<Vec3> = (0..2)
                .map(|p| add(pivots[p], [0.0, -b.pivot_rest_height[k][p], 0.0]))
                .collect();
            let a = ik::ground_clamp(a, current_foot, &ground, opts.ground_y);
            let pole = m.head_of(b.shin[k]).map(|t| t.position);
            ik::two_bone(rig, pose, w, b.thigh[k], b.shin[k], a, pole, c);
        }
        // Keep the foot's orientation (measured, else as it was) so locked pivots stay put.
        match foot_rot {
            Some((q, c)) => ik::set_world_rotation(rig, pose, w, b.foot[k], q, c),
            None if !locked.is_empty() => {
                ik::set_world_rotation(rig, pose, w, b.foot[k], current_foot, 1.0)
            }
            None => {}
        }
    }

    // Eyes follow the gaze.
    if let Some((g, c)) = m.gaze {
        let mid = scale(add(w.heads[b.eyes[0]], w.heads[b.eyes[1]]), 0.5);
        let target = add(mid, scale(g, crate::kinematics::GAZE_DISTANCE));
        for e in b.eyes {
            ik::look_at(rig, pose, w, e, target, c);
        }
    }
    if !m.face.is_empty() {
        pose.face.clone_from(&m.face);
    }
}

/// Per-joint confidence of the output: measured rotation confidence, else the confidence of
/// the effector driving the joint's chain, else a low default for unobserved joints.
fn joint_confidence(rig: &Rig, m: &Measured) -> Vec<f32> {
    let mut c = vec![0.2f32; rig.len()];
    for (j, r) in m.rotations.iter().enumerate() {
        if let Some((_, conf)) = r {
            c[j] = c[j].max(*conf);
        }
    }
    for t in &m.targets {
        // An effector informs its joint and that joint's ancestors up to the chain root.
        let mut j = Some(t.joint);
        let mut depth = 0;
        while let Some(k) = j {
            c[k] = c[k].max(t.confidence);
            depth += 1;
            if depth > 3 {
                break;
            }
            j = rig.joints[k].parent;
        }
    }
    c
}

/// Which track the contact gate read a pivot's speed from (D3, decided by DEC-3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PivotSource {
    /// The pivot's own measured target: the heel marker, or the toe tip.
    Measured,
    /// The pivot's measured anchor joint plus the solved anchor-to-pivot offset.
    Anchored,
    /// Neither was measured: the pivots the solve placed, which is the reported fallback.
    Solved,
}

/// What the Live contact gate did with one frame's pivots, per track
/// ([`LiveSolver::contact_report`]). The fallback to the solved pivots is reported here
/// rather than taken silently: for the pivot it applies to it reinstates D3's blind spot,
/// and the inputs that need the gate most are the ones most likely to take it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactReport {
    /// Pivots read from their own measured target this frame.
    pub measured: u8,
    /// Pivots read from a measured anchor joint plus the solved offset.
    pub anchored: u8,
    /// Pivots read from the solved pivots, for want of either measurement.
    pub fell_back: u8,
    /// Frames of this track in which any pivot fell back.
    pub fallback_frames: u32,
    /// Largest gate speed over the four pivots this frame (m/s).
    pub speed: f32,
}

/// The contact gate's view of one frame's four pivots: where each is, and from which track.
#[derive(Clone, Copy, Debug)]
struct Gate {
    position: [[Vec3; 2]; 2],
    source: [[PivotSource; 2]; 2],
}

/// Pivot positions for the contact gate: the measurement the solve was driven from, in
/// preference to the pivots the solve placed (D3, decided by DEC-3). Once a pivot is locked
/// `locked_ankle` places it, so its solved speed is the solve's own correction and not the
/// subject's motion -- the gate has to read the observation instead.
///
/// Per pivot, in order:
/// 1. its own measured target -- the heel marker and the toe tip, which only a source with
///    foot keypoints (`coco_wholebody133`) carries;
/// 2. its measured *anchor* joint (the ankle for the heel, the toe joint for the tip) plus
///    the solved anchor-to-pivot offset. The position is then the measurement's and only the
///    few centimetres of offset are the solve's; this is the tier a `canonical55` or a
///    `coco17` source reaches, and it is the Live path's tier;
/// 3. the solved pivot, when neither is measured (a rotations-only source, a dropped joint,
///    zero confidence). That is D3's behaviour for that pivot, so it is reported.
fn gate_pivots(rig: &Rig, b: &Bones, m: &Measured, w: &WorldPose, solved: &[[Vec3; 2]; 2]) -> Gate {
    let mut out = *solved;
    let mut source = [[PivotSource::Solved; 2]; 2];
    for k in 0..2 {
        let heel = &rig.markers[b.heel_marker[k]];
        // (measured target, anchor joint) per pivot, in (heel, toe tip) order.
        let points = [
            ((heel.joint, Point::Local(heel.local)), b.foot[k]),
            ((b.toe[k], Point::Tail), b.toe[k]),
        ];
        for (p, &((joint, point), anchor)) in points.iter().enumerate() {
            if let Some(t) = m.target(joint, point) {
                out[k][p] = t.position;
                source[k][p] = PivotSource::Measured;
            } else if let Some(t) = m.head_of(anchor) {
                out[k][p] = add(t.position, sub(solved[k][p], w.heads[anchor]));
                source[k][p] = PivotSource::Anchored;
            }
        }
    }
    Gate {
        position: out,
        source,
    }
}

/// The contact gate for one pivot, shared by both modes: `mocap-core`'s height hysteresis band
/// ([`contact_state_for`]) with the speed terms on top. `was` is the previous state of *this*
/// pivot -- in Live whether its lock is held, in Transfer the previous frame's planned state.
///
/// The band covers the height term only (`contact_state_for`'s doc says so), so the speed
/// term is applied here and keeps its own two thresholds in [`CanonicalOptions`]: a speed is a
/// property of the source's sampling and noise, not of the ground, and `mocap-core` defines no
/// speed. The hysteresis is the same shape in both terms -- the looser bound applies once the
/// pivot is planted.
fn contact_gate(opts: &CanonicalOptions, height: f32, speed: f32, was: bool) -> bool {
    contact_state_for(height, was)
        && if was {
            speed <= opts.release_speed
        } else {
            speed < opts.contact_speed
        }
}

/// Causal contact detector for the (heel, toe) pivots of both feet.
#[derive(Clone, Debug, Default)]
struct ContactState {
    locked: [[Option<Vec3>; 2]; 2],
    /// Timestamp and gate pivots of the previous frame.
    previous: Option<(f64, Gate)>,
    report: ContactReport,
}

impl ContactState {
    /// `pivots` are the pivots the solve placed; `gate` is what the speed is read from
    /// ([`gate_pivots`]). The height stays on the solved pivots: while a pivot is pinned
    /// its solved height is what reports the pin becoming unreachable, a release in its own
    /// right, whereas its solved horizontal speed reports only the solve's own correction.
    fn update(
        &mut self,
        b: &Bones,
        opts: &CanonicalOptions,
        t: f64,
        pivots: [[Vec3; 2]; 2],
        gate: Gate,
    ) {
        let dt = self.previous.map(|(t0, _)| (t - t0).max(1e-6));
        let mut report = ContactReport {
            fallback_frames: self.report.fallback_frames,
            ..ContactReport::default()
        };
        for k in 0..2 {
            for p in 0..2 {
                match gate.source[k][p] {
                    PivotSource::Measured => report.measured += 1,
                    PivotSource::Anchored => report.anchored += 1,
                    PivotSource::Solved => report.fell_back += 1,
                }
                let h = pivots[k][p][1] - opts.ground_y - b.pivot_rest_height[k][p];
                let speed = match (dt, self.previous) {
                    // Differencing two different tracks would be a step, not a speed.
                    (Some(dt), Some((_, prev))) if prev.source[k][p] == gate.source[k][p] => {
                        let d = sub(gate.position[k][p], prev.position[k][p]);
                        (d[0] * d[0] + d[2] * d[2]).sqrt() / dt as f32
                    }
                    _ => 0.0,
                };
                report.speed = report.speed.max(speed);
                let lock = &mut self.locked[k][p];
                let planted = contact_gate(opts, h, speed, lock.is_some());
                match lock {
                    Some(_) if !planted => *lock = None,
                    None if planted => {
                        *lock = Some([
                            pivots[k][p][0],
                            opts.ground_y + b.pivot_rest_height[k][p],
                            pivots[k][p][2],
                        ]);
                    }
                    _ => {}
                }
            }
        }
        if report.fell_back > 0 {
            report.fallback_frames += 1;
        }
        self.report = report;
        self.previous = Some((t, gate));
    }

    fn contacts(&self) -> Vec<Contact> {
        let mut v = vec![];
        for k in 0..2 {
            for p in 0..2 {
                if let Some(l) = self.locked[k][p] {
                    v.push(Contact {
                        effector: PIVOT_NAMES[k][p].into(),
                        position: l,
                        confidence: 1.0,
                    });
                }
            }
        }
        v
    }
}

fn pose_frame(
    rig: &Rig,
    track_id: u64,
    m: &Measured,
    pose: Pose,
    contacts: Vec<Contact>,
) -> PoseFrame {
    PoseFrame {
        track_id,
        frame_index: m.frame_index,
        timestamp: m.timestamp,
        skeleton_id: topology::CANONICAL_BODY.into(),
        face_set: (!pose.face.is_empty()).then(|| rig.face_set.clone()),
        confidence: joint_confidence(rig, m),
        pose,
        contacts,
    }
}

#[derive(Clone, Debug)]
struct Track {
    pose: Pose,
    contacts: ContactState,
}

/// Causal canonical solve for Live sessions. State per track; no lookahead.
pub struct LiveSolver {
    rig: Rig,
    bones: Bones,
    pub options: CanonicalOptions,
    tracks: BTreeMap<u64, Track>,
    world: WorldPose,
}

impl LiveSolver {
    pub fn new(rig: Rig, options: CanonicalOptions) -> LiveSolver {
        LiveSolver {
            bones: Bones::new(&rig),
            world: WorldPose::new(rig.len()),
            rig,
            options,
            tracks: BTreeMap::new(),
        }
    }

    pub fn rig(&self) -> &Rig {
        &self.rig
    }

    /// Solve every world-space subject of `frame`; image-space-only subjects are skipped.
    pub fn frame(&mut self, frame: &Frame) -> Vec<PoseFrame> {
        let mut out = vec![];
        for s in &frame.subjects {
            if let Ok(m) = measure(&self.rig, frame, s) {
                out.push(self.solve(s.track_id, &m));
            }
        }
        out
    }

    pub fn solve(&mut self, track_id: u64, m: &Measured) -> PoseFrame {
        let rig = &self.rig;
        let track = self.tracks.entry(track_id).or_insert_with(|| Track {
            pose: rest_pose(rig),
            contacts: ContactState::default(),
        });
        let mut pose = track.pose.clone();
        analytic_pass(
            rig,
            &self.bones,
            &self.options,
            m,
            &mut pose,
            &mut self.world,
            &track.contacts.locked,
        );
        let pivots = [0, 1].map(|k| self.bones.pivots(rig, &self.world, k));
        let gate = gate_pivots(rig, &self.bones, m, &self.world, &pivots);
        track
            .contacts
            .update(&self.bones, &self.options, m.timestamp, pivots, gate);
        track.pose.clone_from(&pose);
        pose_frame(rig, track_id, m, pose, track.contacts.contacts())
    }

    /// What the contact gate did on `track_id`'s last frame: which track each pivot's speed
    /// came from, the largest of those speeds, and how many frames of this track have fallen
    /// back to the solved pivots. `None` before the track's first frame.
    pub fn contact_report(&self, track_id: u64) -> Option<ContactReport> {
        self.tracks.get(&track_id).map(|t| t.contacts.report)
    }

    /// Forget a track (e.g. on a track break).
    pub fn reset(&mut self, track_id: u64) {
        self.tracks.remove(&track_id);
    }
}

/// Zero-phase Gaussian smoothing of a confidence-weighted series (bidirectional). Samples
/// beyond the ends are point-reflected (`v(-k) = 2 v(0) - v(k)`), so linear trends at the clip
/// boundaries are not pulled inwards.
fn smooth_series(values: &[Option<(Vec3, f32)>], sigma: f32) -> Vec<Option<(Vec3, f32)>> {
    if sigma <= 0.0 || values.len() < 3 {
        return values.to_vec();
    }
    let n = values.len() as isize;
    let radius = (3.0 * sigma).ceil() as isize;
    let sample = |j: isize| -> Option<(Vec3, f32)> {
        if (0..n).contains(&j) {
            return values[j as usize];
        }
        let (edge, mirror) = if j < 0 {
            (0, -j)
        } else {
            (n - 1, 2 * (n - 1) - j)
        };
        let (e, ce) = values[edge as usize]?;
        let (m, cm) = values[mirror.clamp(0, n - 1) as usize]?;
        Some((sub(scale(e, 2.0), m), ce.min(cm)))
    };
    (0..n)
        .map(|i| {
            let (_, ci) = values[i as usize]?;
            let mut sum = [0.0; 3];
            let mut wsum = 0.0;
            for k in -radius..=radius {
                if let Some((v, c)) = sample(i + k) {
                    let w = (-(k * k) as f32 / (2.0 * sigma * sigma)).exp() * c;
                    sum = add(sum, scale(v, w));
                    wsum += w;
                }
            }
            Some((scale(sum, 1.0 / wsum), ci))
        })
        .collect()
}

/// Bidirectional smoothing of all effector tracks of a clip (in place).
fn smooth_targets(clip: &mut [Measured], sigma: f32) {
    let mut keys: Vec<(usize, Point)> = vec![];
    for m in clip.iter() {
        for t in &m.targets {
            if !keys.contains(&(t.joint, t.point)) {
                keys.push((t.joint, t.point));
            }
        }
    }
    for (joint, point) in keys {
        let series: Vec<_> = clip
            .iter()
            .map(|m| m.target(joint, point).map(|t| (t.position, t.confidence)))
            .collect();
        let smoothed = smooth_series(&series, sigma);
        for (m, s) in clip.iter_mut().zip(smoothed) {
            if let (Some(t), Some((p, _))) = (
                m.targets
                    .iter_mut()
                    .find(|t| t.joint == joint && t.point == point),
                s,
            ) {
                t.position = p;
            }
        }
    }
}

/// Global foot-lock planning: contact intervals per pivot from the whole clip, each locked at
/// the mean pivot position over its interval.
fn plan_contacts(
    b: &Bones,
    opts: &CanonicalOptions,
    times: &[f64],
    pivots: &[[[Vec3; 2]; 2]],
) -> Vec<[[Option<Vec3>; 2]; 2]> {
    let n = pivots.len();
    let mut locks = vec![[[None; 2]; 2]; n];
    for k in 0..2 {
        for p in 0..2 {
            let rest_h = b.pivot_rest_height[k][p];
            // The same gate the Live detector applies, run forward over the clip so the
            // hysteresis carries: the band is a state machine, and reading it statelessly is
            // what made Transfer enter contact at the release height (D5).
            let mut was = false;
            let in_contact: Vec<bool> = (0..n)
                .map(|t| {
                    let h = pivots[t][k][p][1] - opts.ground_y - rest_h;
                    // Central-difference speed (non-causal is fine in Transfer).
                    let (a, z) = (t.saturating_sub(1), (t + 1).min(n - 1));
                    let dt = (times[z] - times[a]).max(1e-6) as f32;
                    let d = sub(pivots[z][k][p], pivots[a][k][p]);
                    let speed = (d[0] * d[0] + d[2] * d[2]).sqrt() / dt;
                    was = contact_gate(opts, h, speed, was);
                    was
                })
                .collect();
            let mut t = 0;
            while t < n {
                if !in_contact[t] {
                    t += 1;
                    continue;
                }
                let start = t;
                while t < n && in_contact[t] {
                    t += 1;
                }
                if t - start < opts.min_contact_frames {
                    continue;
                }
                let mut mean = [0.0; 3];
                for f in start..t {
                    mean = add(mean, pivots[f][k][p]);
                }
                let mean = scale(mean, 1.0 / (t - start) as f32);
                let lock = [mean[0], opts.ground_y + rest_h, mean[2]];
                for l in locks.iter_mut().take(t).skip(start) {
                    l[k][p] = Some(lock);
                }
            }
        }
    }
    locks
}

fn tasks_for(rig: &Rig, b: &Bones, m: &Measured, locks: &[[Option<Vec3>; 2]; 2]) -> Vec<Task> {
    let mut tasks: Vec<Task> = m
        .targets
        .iter()
        .map(|t| Task::position(t.joint, t.point, t.position, t.confidence))
        .collect();
    // Measured rotations enter through the prior (per-joint confidence), not as tasks.
    if let Some((q, c)) = m.head {
        tasks.push(Task::orientation(b.head, q, 0.5 * c));
    }
    for k in 0..2 {
        let pivots = b.pivot_locals(rig, k);
        for p in 0..2 {
            if let Some(l) = locks[k][p] {
                tasks.push(Task::contact(b.foot[k], Point::Local(pivots[p]), l));
            }
        }
    }
    tasks
}

/// Transfer-mode canonical solve of one track over a whole clip (non-causal).
pub fn solve_clip(
    rig: &Rig,
    opts: &CanonicalOptions,
    frames: &[Frame],
    track_id: u64,
) -> Vec<PoseFrame> {
    solve_clip_with(rig, opts, frames, track_id, &mut |_, _| true).unwrap_or_default()
}

/// [`solve_clip`] with progress reporting: `progress(done, total)` is called per solver window
/// and returning `false` cancels (the result is then `None`).
pub fn solve_clip_with(
    rig: &Rig,
    opts: &CanonicalOptions,
    frames: &[Frame],
    track_id: u64,
    progress: &mut dyn FnMut(usize, usize) -> bool,
) -> Option<Vec<PoseFrame>> {
    let b = Bones::new(rig);
    let mut clip: Vec<Measured> = frames
        .iter()
        .filter_map(|f| f.subject(track_id).and_then(|s| measure(rig, f, s).ok()))
        .collect();
    if clip.is_empty() {
        return Some(vec![]);
    }
    smooth_targets(&mut clip, opts.smoothing_sigma);

    // 1. Analytic initialisation (no locks), warm-started frame to frame.
    let mut w = WorldPose::new(rig.len());
    let mut pose = rest_pose(rig);
    let none = [[None; 2]; 2];
    let mut init = Vec::with_capacity(clip.len());
    let mut pivots = Vec::with_capacity(clip.len());
    for m in &clip {
        analytic_pass(rig, &b, opts, m, &mut pose, &mut w, &none);
        pivots.push([0, 1].map(|k| b.pivots(rig, &w, k)));
        init.push(pose.clone());
    }

    // 2. Global foot-lock planning.
    let times: Vec<f64> = clip.iter().map(|m| m.timestamp).collect();
    let locks = plan_contacts(&b, opts, &times, &pivots);

    // 3. Windowed whole-body solve with lookahead over the clip.
    let mut solver = WholeBody::new(rig);
    let sopts = SolveOptions::transfer();
    let confs: Vec<Vec<f32>> = clip.iter().map(|m| joint_confidence(rig, m)).collect();
    let tasks: Vec<Vec<Task>> = clip
        .iter()
        .zip(&locks)
        .map(|(m, l)| tasks_for(rig, &b, m, l))
        .collect();
    let mut result = init.clone();
    let win = opts.window.max(2);
    let step = win.saturating_sub(opts.overlap).max(1);
    let mut start = 0;
    let anchor_conf = vec![1.0; rig.len()];
    let total = clip
        .len()
        .saturating_sub(opts.overlap)
        .div_ceil(step)
        .max(1);
    let mut done = 0;
    loop {
        if !progress(done, total) {
            return None;
        }
        let end = (start + win).min(clip.len());
        let mut poses: Vec<Pose> = result[start..end].to_vec();
        let anchors: Vec<Pose> = poses.clone();
        let priors: Vec<Option<Prior>> = (start..end)
            .map(|t| {
                // Frames shared with the previous window are anchored to its solution.
                if start > 0 && t < start + opts.overlap {
                    Some(Prior {
                        pose: &anchors[t - start],
                        confidence: &anchor_conf,
                    })
                } else {
                    Some(Prior {
                        pose: &init[t],
                        confidence: &confs[t],
                    })
                }
            })
            .collect();
        solver.solve_window(rig, &mut poses, &tasks[start..end], &priors, &sopts);
        result[start..end].clone_from_slice(&poses);
        done += 1;
        if end == clip.len() {
            break;
        }
        start += step;
    }
    progress(total, total);

    let out = clip
        .iter()
        .zip(result)
        .zip(&locks)
        .map(|((m, pose), lock)| {
            let contacts = (0..2)
                .flat_map(|k| (0..2).map(move |p| (k, p)))
                .filter_map(|(k, p)| {
                    lock[k][p].map(|position| Contact {
                        effector: PIVOT_NAMES[k][p].into(),
                        position,
                        confidence: 1.0,
                    })
                })
                .collect();
            pose_frame(rig, track_id, m, pose, contacts)
        })
        .collect();
    Some(out)
}

/// Subject proportions from a calibration segment (e.g. an A-pose, or any stretch of frames):
/// the median ratio of measured to rest segment lengths overall and per bone group.
pub fn fit_proportions(rig: &Rig, frames: &[Frame], track_id: u64) -> crate::rig::Proportions {
    let mut all = vec![];
    let mut groups: BTreeMap<crate::rig::Group, Vec<f32>> = BTreeMap::new();
    for f in frames {
        let Some(m) = f.subject(track_id).and_then(|s| measure(rig, f, s).ok()) else {
            continue;
        };
        for t in m.targets.iter().filter(|t| t.point == Point::Head) {
            let j = &rig.joints[t.joint];
            let (Some(p), rest) = (j.parent, length(j.rest_offset)) else {
                continue;
            };
            if rest < 0.02 {
                continue;
            }
            if let Some(pt) = m.head_of(p) {
                let r = mocap_core::math::distance(t.position, pt.position) / rest;
                all.push(r);
                groups.entry(rig.joints[p].group).or_default().push(r);
            }
        }
    }
    fn median(v: &mut [f32]) -> f32 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[v.len() / 2]
    }
    if all.is_empty() {
        return crate::rig::Proportions::default();
    }
    let scale = median(&mut all);
    crate::rig::Proportions {
        scale,
        groups: groups
            .into_iter()
            .map(|(g, mut v)| (g, median(&mut v) / scale))
            .collect(),
    }
}

/// Joint positions for a pose, as a canonical55 world-space body observation (for tests,
/// synthetic sources and BVH import).
pub fn observe(
    rig: &Rig,
    pose: &Pose,
    with_rotations: bool,
) -> mocap_core::stream::BodyObservation {
    let w = fk(rig, pose);
    // `joint_id` is an index into the canonical55 topology, which is the rig's own index only
    // on the full profile; on a profile missing an optional bone it is the name's position.
    let names = topology::canonical_body_names();
    mocap_core::stream::BodyObservation {
        skeleton_id: topology::CANONICAL_BODY.into(),
        space: Space::World,
        joints: (0..rig.len())
            .map(|j| JointMeasurement {
                joint_id: names
                    .iter()
                    .position(|n| *n == rig.joints[j].name)
                    .expect("a canonical bone") as u16,
                position: Some(w.heads[j]),
                rotation: with_rotations.then(|| pose.rotations[j].0),
                confidence: 1.0,
                covariance: None,
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{Lcg, random_pose};
    use mocap_core::math::distance;
    use mocap_core::stream::{HandObservation, Subject};

    fn frame_of(rig: &Rig, i: u64, pose: &Pose, rotations: bool) -> Frame {
        let mut f = Frame::new("t", i, i as f64 / 30.0);
        let mut s = Subject::new(1);
        s.body = Some(observe(rig, pose, rotations));
        f.subjects.push(s);
        f
    }

    fn walk(rig: &Rig, frames: usize) -> Vec<Pose> {
        // A simple synthetic stride: alternating hip swing with the root moving forward.
        (0..frames)
            .map(|i| {
                let mut p = rest_pose(rig);
                let ph = i as f32 * 0.25;
                for (k, s) in [("l", 1.0f32), ("r", -1.0f32)] {
                    let th = rig.idx(&format!("thigh_{k}"));
                    let sh = rig.idx(&format!("shin_{k}"));
                    p.rotations[th] = Quat::from_axis_angle([1.0, 0.0, 0.0], -0.4 * s * ph.sin());
                    p.rotations[sh] =
                        Quat::from_axis_angle([1.0, 0.0, 0.0], 0.3 * (1.0 + (ph + s).sin()));
                }
                p.root_position[2] += i as f32 * 0.02;
                p
            })
            .collect()
    }

    /// A frame whose body observation carries rotations but no positions, all at `confidence`.
    fn rotations_only_frame(rig: &Rig, pose: &Pose, confidence: f32) -> Frame {
        let mut f = frame_of(rig, 0, pose, true);
        let b = f.subjects[0].body.as_mut().expect("body");
        for j in &mut b.joints {
            j.position = None;
            j.confidence = confidence;
        }
        f
    }

    /// A frame whose body observation is `coco_wholebody133` -- the only shipped topology that
    /// carries foot keypoints, so the only one whose heel and toe tip the gate measures
    /// outright -- taken from `pose` shifted by `d`.
    fn wholebody_frame(rig: &Rig, i: u64, pose: &Pose, d: Vec3) -> Frame {
        let mut p = pose.clone();
        p.root_position = add(p.root_position, d);
        let w = fk(rig, &p);
        let t = topology::topology(topology::COCO_WHOLEBODY).expect("wholebody exists");
        let joints = t
            .names
            .iter()
            .enumerate()
            .filter_map(|(id, n)| {
                let (joint, point) = map_name(rig, n)?;
                let position = match point {
                    Point::Head => w.heads[joint],
                    Point::Tail => w.tail(rig, joint),
                    Point::Local(l) => w.point(joint, l),
                };
                Some(JointMeasurement {
                    joint_id: id as u16,
                    position: Some(position),
                    rotation: None,
                    confidence: 1.0,
                    covariance: None,
                })
            })
            .collect();
        let mut f = Frame::new("t", i, i as f64 / 30.0);
        let mut s = Subject::new(1);
        s.body = Some(mocap_core::stream::BodyObservation {
            skeleton_id: topology::COCO_WHOLEBODY.into(),
            space: Space::World,
            joints,
        });
        f.subjects.push(s);
        f
    }

    /// Cheap Transfer options: small windows keep the banded solve inside a test budget.
    fn small_windows() -> CanonicalOptions {
        CanonicalOptions {
            window: 4,
            overlap: 1,
            ..Default::default()
        }
    }

    /// A clip at the given root lifts, in metres above the rest pose, one frame per lift at
    /// 30 fps. Only the vertical offset changes, so the pivots have no horizontal speed and
    /// the height is the only thing the contact gate sees.
    fn lifted_clip(rig: &Rig, lifts: &[f32]) -> Vec<Frame> {
        lifts
            .iter()
            .enumerate()
            .map(|(i, lift)| {
                let mut p = rest_pose(rig);
                p.root_position[1] += lift;
                frame_of(rig, i as u64, &p, false)
            })
            .collect()
    }

    /// A clip that lowers the body onto the ground for `planted` frames and lifts it clear
    /// either side.
    fn touchdown(rig: &Rig, planted: usize) -> Vec<Frame> {
        let lifts: Vec<f32> = [0.25, 0.12]
            .into_iter()
            .chain(std::iter::repeat_n(0.0, planted))
            .chain([0.12, 0.25])
            .collect();
        lifted_clip(rig, &lifts)
    }

    /// Per-frame contact counts for one clip in both modes: `(Transfer, Live)`.
    fn planted_in_both(
        rig: &Rig,
        opts: &CanonicalOptions,
        clip: &[Frame],
    ) -> (Vec<usize>, Vec<usize>) {
        let transfer = solve_clip(rig, opts, clip, 1)
            .iter()
            .map(|f| f.contacts.len())
            .collect();
        let mut live = LiveSolver::new(rig.clone(), opts.clone());
        let live = clip
            .iter()
            .map(|f| live.frame(f)[0].contacts.len())
            .collect();
        (transfer, live)
    }

    /// The crate's central claim: observe a known pose, measure it back, solve, and recover the
    /// pose. `measure` must see every canonical joint as a confident rotation and a target.
    #[test]
    fn observe_measure_and_solve_round_trip_on_random_poses() {
        let rig = Rig::canonical();
        let mut solver = LiveSolver::new(rig.clone(), CanonicalOptions::default());
        let mut rng = Lcg(7);
        for i in 0..5 {
            let src = random_pose(&rig, &mut rng, 0.5);
            let frame = frame_of(&rig, i, &src, true);
            let m = measure(&rig, &frame, &frame.subjects[0]).expect("world-space observation");
            assert_eq!(m.frame_index, i);
            assert_eq!(m.targets.len(), rig.len());
            for (j, r) in m.rotations.iter().enumerate() {
                let (q, c) = r.expect("every canonical joint is observed");
                assert_eq!(c, 1.0);
                // angle_to has an f32 noise floor of a few 1e-4 rad.
                assert!(
                    q.angle_to(src.rotations[j]) < 2e-3,
                    "{}",
                    rig.joints[j].name
                );
            }
            let out = solver.solve(1, &m);
            assert_eq!(out.skeleton_id, topology::CANONICAL_BODY);
            let (w0, w1) = (fk(&rig, &src), fk(&rig, &out.pose));
            // With every rotation observed confidently the recovery is exact, not approximate.
            for (k, j) in rig.joints.iter().enumerate() {
                assert!(distance(w0.heads[k], w1.heads[k]) < 1e-5, "{}", j.name);
            }
        }
    }

    /// Only world-space 3D observations are accepted: an image-space body is reported as
    /// [`CanonicalError::NotWorldSpace`] rather than being guessed at or panicking.
    #[test]
    fn an_image_space_observation_is_rejected_as_not_world_space() {
        let rig = Rig::canonical();
        let mut f = frame_of(&rig, 0, &rest_pose(&rig), true);
        f.subjects[0].body.as_mut().unwrap().space = Space::Image {
            camera_id: "c".into(),
            depth_hint: true,
        };
        assert_eq!(
            measure(&rig, &f, &f.subjects[0]),
            Err(CanonicalError::NotWorldSpace(1))
        );
        // Both paths skip the subject rather than failing the frame.
        assert!(
            LiveSolver::new(rig.clone(), CanonicalOptions::default())
                .frame(&f)
                .is_empty()
        );
        assert!(solve_clip(&rig, &small_windows(), &[f], 1).is_empty());
    }

    /// An image-space *hand* next to a world-space body contributes nothing, and does not stop
    /// the body from being solved.
    #[test]
    fn an_image_space_hand_is_dropped_but_the_world_space_body_still_solves() {
        let rig = Rig::canonical();
        let src = rest_pose(&rig);
        let mut f = frame_of(&rig, 0, &src, true);
        let w = fk(&rig, &src);
        f.subjects[0].hands.right = Some(HandObservation {
            space: Space::Image {
                camera_id: "c".into(),
                depth_hint: false,
            },
            joints: (0..21)
                .map(|i| mocap_core::stream::world_joint(i as u16, Some([9.0, 9.0, 9.0]), None))
                .collect(),
        });
        let m = measure(&rig, &f, &f.subjects[0]).expect("the body is world-space");
        assert_eq!(
            m.targets.len(),
            rig.len(),
            "the image-space hand added targets"
        );
        assert!(
            m.targets
                .iter()
                .all(|t| distance(t.position, [9.0; 3]) > 1.0)
        );
        let out = LiveSolver::new(rig.clone(), CanonicalOptions::default()).frame(&f);
        assert_eq!(out.len(), 1);
        let hand = rig.idx("hand_r");
        assert!(distance(fk(&rig, &out[0].pose).heads[hand], w.heads[hand]) < 0.02);
    }

    /// `RIG-3`'s acceptance criterion: the two modes plant a foot over the *same* interval on
    /// the same clip, because both now put the height through `mocap_core::pose`'s hysteresis
    /// band and the speed through the same two-sided test ([`contact_gate`]).
    ///
    /// Two clips, one per half of the old disagreement. Transfer's smoothing is off in both:
    /// a bidirectionally smoothed effector track is a Transfer-only difference by design, and
    /// with it on it -- not the gate -- is what the comparison would measure (on the first
    /// clip it moves the descending frame's height by 4.4 cm).
    #[test]
    fn transfer_and_live_plant_a_foot_over_the_same_interval() {
        let rig = Rig::canonical();
        let opts = CanonicalOptions {
            smoothing_sigma: 0.0,
            ..small_windows()
        };

        // (a) The height half, which is what D5 describes. The clip descends through the band
        // (4.5 cm, between its 3 cm enter edge and its 6 cm release edge), plants for three
        // frames, and lifts back out through it. Measured before `RIG-3`: Transfer planted
        // frames 2..=6, Live 3..=6 -- one frame of disagreement, on the descent.
        let through_band = lifted_clip(&rig, &[0.2, 0.1, 0.045, 0.0, 0.0, 0.0, 0.045, 0.1, 0.2]);
        let (transfer, live) = planted_in_both(&rig, &opts, &through_band);
        assert_eq!(transfer, live, "transfer {transfer:?} vs live {live:?}");
        assert_eq!(transfer, vec![0, 0, 0, 4, 4, 4, 4, 0, 0], "{transfer:?}");

        // (b) The speed half, which D5 does not mention and which disagreed the other way
        // round: `plan_contacts` tested `speed < contact_speed` (0.3 m/s) on both edges, while
        // the Live detector released at `release_speed` (0.6 m/s), so a slide between the two
        // was planted in Live and not in Transfer. Four stationary frames, then five sliding
        // 1.5 cm per frame at 30 fps = 0.450 m/s. Measured before `RIG-3`: Transfer planted
        // the first four frames only, Live all nine -- five frames of disagreement, which is
        // the larger half of the defect.
        let slide: Vec<Frame> = (0..9)
            .map(|i| {
                let mut p = rest_pose(&rig);
                p.root_position[2] += 0.015 * (i as f32 - 3.0).max(0.0);
                frame_of(&rig, i, &p, false)
            })
            .collect();
        let (transfer, live) = planted_in_both(&rig, &opts, &slide);
        assert_eq!(transfer, live, "transfer {transfer:?} vs live {live:?}");
        assert_eq!(transfer, vec![4; 9], "{transfer:?}");
        // The agreed behaviour is Live's: a lock survives up to `release_speed`, and 0.45 m/s
        // is under it. Transfer used to break it at 0.3 m/s.
        let mut s = LiveSolver::new(rig.clone(), opts.clone());
        for f in &slide {
            s.frame(f);
        }
        let r = s.contact_report(1).expect("a solved track");
        assert!((r.speed - 0.45).abs() < 1e-3, "{} m/s", r.speed);
        assert!(r.speed < opts.release_speed && r.speed > opts.contact_speed);
    }

    /// `mocap_core::pose`'s band is the only contact-height definition this crate reads: the
    /// shipped half of every source file here names no such threshold, so neither mode has
    /// anywhere else to get one. Asserted on the source text because what D5 records is a
    /// *second* number existing, not a wrong one -- and a second one would be a one-line
    /// addition away.
    #[test]
    fn no_second_contact_height_threshold_survives_in_this_crate() {
        const SOURCES: [(&str, &str); 9] = [
            ("canonical.rs", include_str!("canonical.rs")),
            ("deformation.rs", include_str!("deformation.rs")),
            ("ik.rs", include_str!("ik.rs")),
            ("kinematics.rs", include_str!("kinematics.rs")),
            ("lib.rs", include_str!("lib.rs")),
            ("limits.rs", include_str!("limits.rs")),
            ("linalg.rs", include_str!("linalg.rs")),
            ("rig.rs", include_str!("rig.rs")),
            ("solver.rs", include_str!("solver.rs")),
        ];
        for (name, src) in SOURCES {
            // Everything before the first `#[cfg(test)]` is the shipped half of the file.
            let shipped = src.split("#[cfg(test)]").next().unwrap_or(src);
            for banned in ["contact_height", "release_height", "_HEIGHT: f32"] {
                assert!(
                    !shipped.contains(banned),
                    "{name} carries `{banned}`: the band has a second definition again"
                );
            }
        }
        // ...and the gate does read it.
        let gate = SOURCES[0]
            .1
            .split("#[cfg(test)]")
            .next()
            .expect("a shipped half");
        assert!(
            gate.contains("contact_state_for(height, was)"),
            "{}",
            gate.len()
        );
    }

    /// Both modes' band edges, measured, and the one residual difference left between them.
    ///
    /// The enter edge is `CONTACT_ENTER_HEIGHT` exactly in both. The release edge is
    /// `CONTACT_RELEASE_HEIGHT` exactly in Transfer, but Live needs 2.0 mm more root lift to
    /// reach it: `RIG-1`'s height gate deliberately reads the pivots the solve placed, and
    /// while a pivot is locked `ik::locked_ankle` holds the solved heel 2.0 mm below the
    /// measurement, whereas Transfer's planning pass runs with no locks fed back and so has
    /// nothing holding it down. That is lock feedback, not a threshold; unifying the band
    /// cannot remove it, so it is measured and pinned instead of being tuned away.
    #[test]
    fn the_band_edges_agree_and_the_residual_is_the_locks_own_feedback() {
        use mocap_core::pose::{CONTACT_ENTER_HEIGHT, CONTACT_RELEASE_HEIGHT};
        let rig = Rig::canonical();
        let opts = CanonicalOptions {
            smoothing_sigma: 0.0,
            ..small_windows()
        };

        // Both edges are bracketed at 0.1 mm either side rather than probed exactly on the
        // number: a lift is added to the root and the pivot height comes back out of FK, so
        // the height the gate sees is the band edge plus or minus f32 rounding. 0.1 mm is the
        // sweep resolution, not slack in the band.
        let near = 1e-4;

        // Enter: five frames held at one height, from no lock at all.
        let enters = |h: f32| {
            let (transfer, live) = planted_in_both(&rig, &opts, &lifted_clip(&rig, &[h; 5]));
            (transfer.iter().any(|&n| n > 0), live.iter().any(|&n| n > 0))
        };
        assert_eq!(enters(CONTACT_ENTER_HEIGHT - near), (true, true));
        assert_eq!(enters(CONTACT_ENTER_HEIGHT + near), (false, false));

        // Release: plant for four frames, then lift to one height for three.
        let holds = |h: f32| {
            let clip = lifted_clip(&rig, &[0.0, 0.0, 0.0, 0.0, h, h, h]);
            let (transfer, live) = planted_in_both(&rig, &opts, &clip);
            (transfer[6] > 0, live[6] > 0)
        };
        assert_eq!(holds(CONTACT_RELEASE_HEIGHT - near), (true, true));
        // Past the edge Transfer releases and Live does not: swept at 0.1 mm, Live's release
        // edge is a lift of 0.0620 m, where its solved heel reads 0.05995 m.
        assert_eq!(holds(CONTACT_RELEASE_HEIGHT + near), (false, true));
        assert_eq!(holds(CONTACT_RELEASE_HEIGHT + 3e-3), (false, false));

        // The 2.0 mm itself, read off the solved heel while the lock holds it: at a lift of
        // exactly the release edge the measurement is at the edge and the solved pivot is
        // below it, which is the whole of the residual.
        let b = Bones::new(&rig);
        let clip = lifted_clip(
            &rig,
            &[
                0.0,
                0.0,
                0.0,
                0.0,
                CONTACT_RELEASE_HEIGHT,
                CONTACT_RELEASE_HEIGHT,
            ],
        );
        let mut s = LiveSolver::new(rig.clone(), opts.clone());
        let last = clip
            .iter()
            .map(|f| s.frame(f).remove(0))
            .last()
            .expect("frames");
        assert_eq!(last.contacts.len(), 4);
        let w = fk(&rig, &last.pose);
        let solved = b.pivots(&rig, &w, 0)[0][1] - b.pivot_rest_height[0][0];
        let pin = CONTACT_RELEASE_HEIGHT - solved;
        assert!(
            (pin - 0.0020).abs() < 2e-4,
            "the lock pins the solved heel {pin} m below the measurement, expected 2.0 mm"
        );
    }

    /// `min_contact_frames` is a Transfer-only floor on the length of a planned lock: a touch
    /// shorter than it must not produce a contact.
    ///
    /// The smoothing is off here so that the floor is the only thing deciding. With it on, the
    /// zero-phase pass lifts the two touching frames of this clip to 5.2 cm -- inside the
    /// hysteresis band, above its enter edge -- and the touch never plants at all, whatever the
    /// floor says.
    #[test]
    fn a_touch_shorter_than_min_contact_frames_does_not_lock() {
        let rig = Rig::canonical();
        let brief = touchdown(&rig, 2);
        let short = CanonicalOptions {
            min_contact_frames: 3,
            smoothing_sigma: 0.0,
            ..small_windows()
        };
        let out = solve_clip(&rig, &short, &brief, 1);
        assert_eq!(out.len(), brief.len());
        assert!(
            out.iter().all(|f| f.contacts.is_empty()),
            "a 2-frame touch locked under min_contact_frames = 3: {:?}",
            out.iter().map(|f| f.contacts.len()).collect::<Vec<_>>()
        );
        // The same clip with the floor lowered to 2 does lock, so the clip really does touch.
        let permissive = CanonicalOptions {
            min_contact_frames: 2,
            smoothing_sigma: 0.0,
            ..small_windows()
        };
        let out = solve_clip(&rig, &permissive, &brief, 1);
        let locked: Vec<usize> = out.iter().map(|f| f.contacts.len()).collect();
        assert_eq!(locked, vec![0, 0, 4, 4, 0, 0], "{locked:?}");
    }

    /// A longer plant locks all four pivots, each at the mean position over its interval.
    ///
    /// The interval is asymmetric, and the band is why: Transfer's smoothing puts the frame
    /// either side of the plant at 4.4 cm, which is inside the hysteresis band. Descending,
    /// that is above the enter edge (3 cm), so frame 2 does not plant; ascending, it is below
    /// the release edge (6 cm), so frame 6 keeps the lock it has. Before `RIG-3` the planning
    /// pass read one threshold statelessly and planted frame 2 as well.
    #[test]
    fn a_sustained_plant_locks_every_pivot_over_the_whole_interval() {
        let rig = Rig::canonical();
        let clip = touchdown(&rig, 5);
        let out = solve_clip(&rig, &small_windows(), &clip, 1);
        let locked: Vec<usize> = out.iter().map(|f| f.contacts.len()).collect();
        assert_eq!(locked, vec![0, 0, 0, 4, 4, 4, 4, 0, 0], "{locked:?}");
        let names: Vec<&str> = out[3]
            .contacts
            .iter()
            .map(|c| c.effector.as_str())
            .collect();
        assert_eq!(
            names,
            ["ik_heel_l", "ik_toe_l", "ik_heel_r", "ik_toe_r"],
            "{names:?}"
        );
        // One lock position per pivot for the whole interval, at its rest height above ground.
        let b = Bones::new(&rig);
        for f in &out[3..7] {
            assert_eq!(
                f.contacts, out[3].contacts,
                "a lock moved during the interval"
            );
            for c in &f.contacts {
                assert_eq!(c.confidence, 1.0);
            }
        }
        for (k, p) in [0usize, 1].iter().flat_map(|&k| [(k, 0usize), (k, 1)]) {
            let name = PIVOT_NAMES[k][p];
            let c = out[3]
                .contacts
                .iter()
                .find(|c| c.effector == name)
                .unwrap_or_else(|| panic!("{name} not locked"));
            assert!(
                (c.position[1] - b.pivot_rest_height[k][p]).abs() < 1e-6,
                "{name} locked at {} not at its rest height {}",
                c.position[1],
                b.pivot_rest_height[k][p]
            );
        }
    }

    /// Warm a solver to a standing lock, then move the body by one frame's worth and report
    /// how many pivots are still locked and what the contact gate measured.
    fn lifted(rig: &Rig, opts: &CanonicalOptions, d: Vec3) -> (usize, ContactReport) {
        let planted = rest_pose(rig);
        let mut s = LiveSolver::new(rig.clone(), opts.clone());
        for i in 0..6 {
            s.frame(&frame_of(rig, i, &planted, false));
        }
        let mut p = planted.clone();
        p.root_position = add(p.root_position, d);
        let n = s.frame(&frame_of(rig, 6, &p, false))[0].contacts.len();
        (n, s.contact_report(1).expect("a solved track"))
    }

    /// How a held lock releases: on the speed of the *measured* pivots (D3, DEC-3).
    ///
    /// This test pinned the defect until `RIG-1`, as
    /// `a_held_lock_releases_on_the_speed_of_the_solved_pivots_not_the_measurement`: the gate
    /// read the pivots `locked_ankle` had placed, so cases (a) and (c) came out the other way
    /// round. The speeds it measured then are in the SPEC beside the ones measured here.
    #[test]
    fn a_held_lock_releases_on_the_speed_of_the_measured_pivots_not_the_solved_ones() {
        let rig = Rig::canonical();
        let opts = CanonicalOptions::default();

        // (a) A 5 mm *vertical* bob keeps every lock: the measured pivots have no horizontal
        // speed at all (under 1e-9 m/s, i.e. 0 in f32) and the gate now reads them. Re-solving
        // the pinned leg still swings the *solved* heel ~3.6 cm in z, which is the 1.075 m/s
        // the old gate read and broke all four locks on.
        for mm in [0.001, 0.005] {
            let (locks, r) = lifted(&rig, &opts, [0.0, mm, 0.0]);
            assert_eq!(
                locks, 4,
                "a {mm} m vertical bob released at {} m/s",
                r.speed
            );
            assert!(r.speed < 1e-3, "{} m/s of measured speed on a bob", r.speed);
        }

        // (b) The height gate is unchanged, and still on the solved pivots: with the speed
        // gate out of the way a 5 cm lift (under release_height) keeps the lock, and clearing
        // release_height releases it. While a pivot is pinned its solved height is what
        // reports the pin becoming unreachable.
        let no_speed_gate = CanonicalOptions {
            release_speed: 1e3,
            ..opts.clone()
        };
        assert_eq!(lifted(&rig, &no_speed_gate, [0.0, 0.05, 0.0]).0, 4);
        assert_eq!(lifted(&rig, &no_speed_gate, [0.0, 0.12, 0.0]).0, 0);

        // (c) The motion the speed gate exists to catch now trips it: a 3 cm *horizontal* step
        // in one frame -- 0.900 m/s of measured pivot motion at 30 fps -- breaks every lock.
        // The old gate read 1.8e-5 m/s here, on pivots `locked_ankle` was holding, and broke
        // none.
        let (locks, r) = lifted(&rig, &opts, [0.03, 0.0, 0.0]);
        assert_eq!(locks, 0, "a 3 cm slide at {} m/s held the lock", r.speed);
        assert!(
            (r.speed - 0.9).abs() < 1e-3,
            "{} m/s, expected 3 cm over 1/30 s",
            r.speed
        );
        // Every pivot came off the measured ankle and toe: `canonical55` carries neither the
        // heel marker nor the toe tip, so nothing fell back.
        assert_eq!(
            (r.measured, r.anchored, r.fell_back, r.fallback_frames),
            (0, 4, 0, 0),
            "{r:?}"
        );
    }

    /// A source with foot keypoints is read at the first tier: the heel marker and the toe
    /// tip are measured outright, so the gate never borrows the solve's offsets.
    #[test]
    fn foot_keypoints_are_gated_on_the_measured_heel_and_toe_themselves() {
        let rig = Rig::canonical();
        let planted = rest_pose(&rig);
        let mut s = LiveSolver::new(rig.clone(), CanonicalOptions::default());
        for i in 0..6 {
            s.frame(&wholebody_frame(&rig, i, &planted, [0.0; 3]));
        }
        let r = s.contact_report(1).expect("a solved track");
        assert_eq!((r.measured, r.anchored, r.fell_back), (4, 0, 0), "{r:?}");
        assert_eq!(
            s.frame(&wholebody_frame(&rig, 6, &planted, [0.0; 3]))[0]
                .contacts
                .len(),
            4
        );
        // The same 3 cm slide, measured on the heel and toe keypoints themselves.
        let out = s.frame(&wholebody_frame(&rig, 7, &planted, [0.03, 0.0, 0.0]));
        let r = s.contact_report(1).expect("a solved track");
        assert_eq!((r.measured, r.anchored, r.fell_back), (4, 0, 0), "{r:?}");
        assert!(
            (r.speed - 0.9).abs() < 1e-3,
            "{} m/s, expected 3 cm over 1/30 s",
            r.speed
        );
        assert!(out[0].contacts.is_empty(), "the slide must release");
    }

    /// With no measurement for a pivot or its anchor -- a rotations-only source -- the gate
    /// falls back to the pivots the solve placed. It still functions, and the fallback is
    /// reported rather than silent: a silent fallback would reproduce D3 invisibly for
    /// exactly the inputs most likely to need the gate.
    #[test]
    fn a_rotations_only_source_falls_back_to_the_solved_pivots_and_says_so() {
        let rig = Rig::canonical();
        let planted = rest_pose(&rig);
        let opts = CanonicalOptions::default();
        let mut s = LiveSolver::new(rig.clone(), opts.clone());
        let mut out = vec![];
        for i in 0..6 {
            let mut f = rotations_only_frame(&rig, &planted, 1.0);
            f.frame_index = i;
            f.timestamp = i as f64 / 30.0;
            out.push(s.frame(&f)[0].contacts.len());
        }
        // The first frame has no previous pivots, so its speed is 0 and the plant locks at once.
        assert_eq!(out, vec![4, 4, 4, 4, 4, 4], "{out:?}");
        let r = s.contact_report(1).expect("a solved track");
        assert_eq!(
            (r.measured, r.anchored, r.fell_back, r.fallback_frames),
            (0, 0, 4, 6),
            "{r:?}"
        );
        // The gate still releases on speed, now on the only track there is: swing both legs
        // forward from the hip and the solved pivots leave the lock.
        let mut swung = planted.clone();
        for side in ["l", "r"] {
            swung.rotations[rig.idx(&format!("thigh_{side}"))] =
                Quat::from_axis_angle([1.0, 0.0, 0.0], -1.0);
        }
        let mut f = rotations_only_frame(&rig, &swung, 1.0);
        f.frame_index = 6;
        f.timestamp = 6.0 / 30.0;
        let n = s.frame(&f)[0].contacts.len();
        let r = s.contact_report(1).expect("a solved track");
        // 1.65 m/s of solved-pivot speed: the gate works, on the only track there is.
        assert_eq!(n, 0, "the fallback gate did not release at {} m/s", r.speed);
        assert!(r.speed > opts.release_speed, "{} m/s", r.speed);
        assert_eq!((r.fell_back, r.fallback_frames), (4, 7), "{r:?}");
    }

    /// `solve_clip_with` cancels when `progress` returns false, and an always-true closure
    /// reproduces `solve_clip` exactly.
    #[test]
    fn a_cancelled_clip_solve_returns_none_and_an_accepted_one_matches_solve_clip() {
        let rig = Rig::canonical();
        let opts = small_windows();
        let clip = touchdown(&rig, 3);
        let mut seen = vec![];
        let accepted = solve_clip_with(&rig, &opts, &clip, 1, &mut |done, total| {
            seen.push((done, total));
            true
        })
        .expect("not cancelled");
        assert_eq!(accepted, solve_clip(&rig, &opts, &clip, 1));
        // progress is called once per window plus the final (total, total) report.
        assert!(seen.len() >= 2, "{seen:?}");
        let (_, total) = seen[0];
        assert_eq!(seen.last(), Some(&(total, total)));

        let mut calls = 0;
        let cancelled = solve_clip_with(&rig, &opts, &clip, 1, &mut |_, _| {
            calls += 1;
            false
        });
        assert_eq!(cancelled, None);
        assert_eq!(calls, 1, "cancellation must stop at the first window");

        // Cancelling partway through also yields None, not a partial clip.
        let mut calls = 0;
        let late = solve_clip_with(&rig, &opts, &clip, 1, &mut |_, _| {
            calls += 1;
            calls < 2
        });
        assert_eq!(late, None);
    }

    /// An empty clip (or an unknown track) is not an error: the result is an empty track.
    #[test]
    fn a_clip_without_the_track_solves_to_nothing() {
        let rig = Rig::canonical();
        let opts = small_windows();
        assert_eq!(solve_clip(&rig, &opts, &[], 1), vec![]);
        let clip = touchdown(&rig, 2);
        assert_eq!(solve_clip(&rig, &opts, &clip, 99), vec![]);
        assert_eq!(
            solve_clip_with(&rig, &opts, &[], 1, &mut |_, _| false),
            Some(vec![]),
            "an empty clip returns before the first progress call"
        );
    }

    /// `reset` forgets a track completely: solving after it is identical to solving on a fresh
    /// solver, and per-track state never leaks between tracks.
    #[test]
    fn reset_clears_per_track_state_and_tracks_are_independent() {
        let rig = Rig::canonical();
        let opts = CanonicalOptions::default();
        let poses = walk(&rig, 6);
        let frames: Vec<Frame> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| frame_of(&rig, i as u64, p, false))
            .collect();

        let fresh: Vec<Vec<PoseFrame>> = {
            let mut s = LiveSolver::new(rig.clone(), opts.clone());
            frames.iter().map(|f| s.frame(f)).collect()
        };
        // Warm the same solver on the whole clip, reset, and replay: identical output.
        let mut s = LiveSolver::new(rig.clone(), opts.clone());
        for f in &frames {
            s.frame(f);
        }
        s.reset(1);
        let replayed: Vec<Vec<PoseFrame>> = frames.iter().map(|f| s.frame(f)).collect();
        assert_eq!(replayed, fresh);
        // Resetting an unknown track is a no-op.
        s.reset(12345);

        // Two tracks in one frame: each keeps its own pose and contact state.
        let mut two = LiveSolver::new(rig.clone(), opts);
        // Track 2 walks the same stride backwards, so its state is never track 1's.
        let other = walk(&rig, 6);
        let joined: Vec<Frame> = frames
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let mut f = f.clone();
                let mut s2 = Subject::new(2);
                s2.body = Some(observe(&rig, &other[other.len() - 1 - i], false));
                f.subjects.push(s2);
                f
            })
            .collect();
        let out: Vec<Vec<PoseFrame>> = joined.iter().map(|f| two.frame(f)).collect();
        for (a, b) in out.iter().zip(&fresh) {
            assert_eq!(a.len(), 2);
            assert_eq!(a[0], b[0], "track 1 was disturbed by track 2");
        }
    }

    /// Measured rotations below `rotation_confidence` are not applied directly; above it they
    /// are blended in by their confidence.
    #[test]
    fn rotations_below_the_confidence_threshold_are_not_applied() {
        let rig = Rig::canonical();
        let opts = CanonicalOptions::default();
        let mut rng = Lcg(3);
        let src = random_pose(&rig, &mut rng, 0.3);
        let elbow = rig.idx("forearm_l");
        let theta = src.rotations[elbow].angle_to(Quat::IDENTITY);
        assert!(theta > 0.1, "pick a pose with a bent elbow");

        let low = opts.rotation_confidence - 0.1;
        let out = LiveSolver::new(rig.clone(), opts.clone())
            .frame(&rotations_only_frame(&rig, &src, low));
        let rest = rest_pose(&rig);
        for (j, joint) in rig.joints.iter().enumerate() {
            assert!(
                out[0].pose.rotations[j].angle_to(rest.rotations[j]) < 1e-6,
                "{}",
                joint.name
            );
        }

        let high = 0.9;
        let out = LiveSolver::new(rig.clone(), opts).frame(&rotations_only_frame(&rig, &src, high));
        let got = out[0].pose.rotations[elbow];
        // Blended by confidence: `high` of the way from rest to the measurement.
        assert!(
            got.angle_to(src.rotations[elbow]) < 1.5 * (1.0 - high) * theta,
            "{} vs {theta}",
            got.angle_to(src.rotations[elbow])
        );
        assert!(got.angle_to(Quat::IDENTITY) > 0.5 * theta);
    }

    /// Effector confidence scales how tightly a measured position is followed: a
    /// low-confidence wrist is tracked loosely, a confident one tightly.
    #[test]
    fn low_confidence_effectors_are_tracked_loosely_and_confident_ones_tightly() {
        let rig = Rig::canonical();
        let hand = rig.idx("hand_l");
        let rest = rest_pose(&rig);
        let w = fk(&rig, &rest);
        // 10 cm forward: inside the arm's reach, where the confidence blend is monotonic.
        let moved = [w.heads[hand][0], w.heads[hand][1], w.heads[hand][2] + 0.10];
        let solve_at = |c: f32| {
            let mut f = frame_of(&rig, 0, &rest, false);
            let b = f.subjects[0].body.as_mut().unwrap();
            let j = &mut b.joints[hand];
            j.position = Some(moved);
            j.confidence = c;
            let out = LiveSolver::new(rig.clone(), CanonicalOptions::default()).frame(&f);
            distance(fk(&rig, &out[0].pose).heads[hand], moved)
        };
        let (loose, half, tight) = (solve_at(0.1), solve_at(0.5), solve_at(1.0));
        assert!(tight < 0.01, "a confident wrist must be met: {tight}");
        // Monotone in confidence: looser confidence, looser track.
        assert!(
            loose > half && half > tight,
            "not monotone in confidence: {loose} / {half} / {tight}"
        );
        // Loose still means "moved towards the measurement", not "ignored".
        assert!(loose < distance(w.heads[hand], moved));
    }

    /// `fit_proportions` recovers a non-default profile from a clip: the uniform scale to
    /// within 2 % and each fitted group factor to within 5 %.
    #[test]
    fn fit_proportions_recovers_a_non_default_profile() {
        let rig = Rig::canonical();
        let mut truth = crate::rig::Proportions {
            scale: 1.15,
            ..Default::default()
        };
        truth.groups.insert(crate::rig::Group::Arm, 0.9);
        truth.groups.insert(crate::rig::Group::Leg, 1.05);
        let subject = rig.with_proportions(&truth);
        // A moving clip, not just a rest pose: the fit is a median over all observed segments.
        let frames: Vec<Frame> = walk(&subject, 8)
            .iter()
            .enumerate()
            .map(|(i, p)| frame_of(&subject, i as u64, p, false))
            .collect();
        let fit = fit_proportions(&rig, &frames, 1);
        assert!(
            (fit.scale - truth.scale).abs() < 0.02 * truth.scale,
            "{fit:?}"
        );
        for (g, want) in &truth.groups {
            let got = fit.groups.get(g).copied().unwrap_or(1.0);
            assert!(
                (got - want).abs() < 0.05 * want,
                "{g:?}: {got} vs {want} in {fit:?}"
            );
        }
        // A rig at the default profile fits back to ~1 everywhere.
        let frames: Vec<Frame> = (0..3)
            .map(|i| frame_of(&rig, i, &rest_pose(&rig), false))
            .collect();
        let fit = fit_proportions(&rig, &frames, 1);
        assert!((fit.scale - 1.0).abs() < 0.02, "{fit:?}");
        assert!(
            fit.groups.values().all(|v| (v - 1.0).abs() < 0.05),
            "{fit:?}"
        );
    }

    /// `fit_proportions` has nothing to measure without position targets, and says so by
    /// returning the default profile rather than a degenerate one.
    #[test]
    fn fit_proportions_falls_back_to_the_default_profile_without_targets() {
        let rig = Rig::canonical();
        let fit = fit_proportions(&rig, &[], 1);
        assert_eq!(fit, crate::rig::Proportions::default());
        let f = rotations_only_frame(&rig, &rest_pose(&rig), 1.0);
        assert_eq!(
            fit_proportions(&rig, &[f], 1),
            crate::rig::Proportions::default()
        );
    }

    #[test]
    fn measured_rotations_and_positions_reproduce_the_pose() {
        let rig = Rig::canonical();
        let mut solver = LiveSolver::new(rig.clone(), CanonicalOptions::default());
        let mut rng = Lcg(4);
        for i in 0..5 {
            let src = random_pose(&rig, &mut rng, 0.5);
            let out = solver.frame(&frame_of(&rig, i, &src, true));
            assert_eq!(out.len(), 1);
            let w0 = fk(&rig, &src);
            let w1 = fk(&rig, &out[0].pose);
            for j in ["hand_l", "foot_r", "head", "index_3_l"] {
                let k = rig.idx(j);
                assert!(
                    distance(w0.heads[k], w1.heads[k]) < 0.02,
                    "{j} off by {}",
                    distance(w0.heads[k], w1.heads[k])
                );
            }
        }
    }

    #[test]
    fn positions_only_drive_the_ik() {
        let rig = Rig::canonical();
        let mut solver = LiveSolver::new(rig.clone(), CanonicalOptions::default());
        let mut src = rest_pose(&rig);
        src.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 1.0);
        src.rotations[rig.idx("upper_arm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.6);
        src.rotations[rig.idx("shin_r")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.7);
        src.rotations[rig.idx("thigh_r")] = Quat::from_axis_angle([1.0, 0.0, 0.0], -0.5);
        src.root_position[1] -= 0.05;
        let out = solver.frame(&frame_of(&rig, 0, &src, false));
        let (w0, w1) = (fk(&rig, &src), fk(&rig, &out[0].pose));
        for j in ["hand_l", "forearm_l", "foot_r", "shin_r"] {
            let k = rig.idx(j);
            assert!(
                distance(w0.heads[k], w1.heads[k]) < 0.02,
                "{j} off by {}",
                distance(w0.heads[k], w1.heads[k])
            );
        }
        // Bone lengths are the rig's regardless of the input.
        let ua = rig.idx("upper_arm_l");
        assert!(
            (distance(w1.heads[ua], w1.heads[rig.idx("forearm_l")]) - rig.joints[ua].length).abs()
                < 1e-3
        );
    }

    #[test]
    fn coco_and_hand_topologies_are_mapped() {
        let rig = Rig::canonical();
        let mut src = rest_pose(&rig);
        src.rotations[rig.idx("forearm_r")] = Quat::from_axis_angle([1.0, 0.0, 0.0], 0.9);
        for (k, &j) in [
            rig.idx("index_1_r"),
            rig.idx("index_2_r"),
            rig.idx("index_3_r"),
        ]
        .iter()
        .enumerate()
        {
            src.rotations[j] = Quat::from_axis_angle([1.0, 0.0, 0.0], [0.5, 0.8, 0.5][k]);
        }
        let w = fk(&rig, &src);
        let coco = topology::topology(topology::COCO_17).unwrap();
        let joints = coco
            .names
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                map_name(&rig, n).map(|(j, p)| {
                    let pos = match p {
                        Point::Head => w.heads[j],
                        Point::Tail => w.tail(&rig, j),
                        Point::Local(l) => w.point(j, l),
                    };
                    mocap_core::stream::world_joint(i as u16, Some(pos), None)
                })
            })
            .collect();
        let h = topology::topology(topology::HAND_21).unwrap();
        let hand = h
            .names
            .iter()
            .enumerate()
            .filter_map(|(i, n)| {
                hand_point(&rig, "r", n).map(|(j, p)| {
                    let pos = if p == Point::Tail {
                        w.tail(&rig, j)
                    } else {
                        w.heads[j]
                    };
                    mocap_core::stream::world_joint(i as u16, Some(pos), None)
                })
            })
            .collect();
        let mut f = Frame::new("t", 0, 0.0);
        let mut s = Subject::new(3);
        s.body = Some(mocap_core::stream::BodyObservation {
            skeleton_id: topology::COCO_17.into(),
            space: Space::World,
            joints,
        });
        s.hands.right = Some(HandObservation {
            space: Space::World,
            joints: hand,
        });
        f.subjects.push(s);
        mocap_core::validate::validate_frame(&f, None).unwrap();
        let out = LiveSolver::new(rig.clone(), CanonicalOptions::default()).frame(&f);
        let w1 = fk(&rig, &out[0].pose);
        for j in ["hand_r", "index_3_r", "foot_l"] {
            let k = rig.idx(j);
            assert!(
                distance(w.tail(&rig, k), w1.tail(&rig, k)) < 0.03,
                "{j} off by {}",
                distance(w.tail(&rig, k), w1.tail(&rig, k))
            );
        }
    }

    #[test]
    fn image_space_subjects_are_skipped() {
        let rig = Rig::canonical();
        let mut f = frame_of(&rig, 0, &rest_pose(&rig), false);
        f.subjects[0].body.as_mut().unwrap().space = Space::Image {
            camera_id: "c".into(),
            depth_hint: true,
        };
        assert!(
            LiveSolver::new(rig, CanonicalOptions::default())
                .frame(&f)
                .is_empty()
        );
    }

    #[test]
    fn standing_feet_are_detected_and_locked() {
        let rig = Rig::canonical();
        let mut solver = LiveSolver::new(rig.clone(), CanonicalOptions::default());
        let rest = rest_pose(&rig);
        let mut last = vec![];
        for i in 0..5 {
            last = solver.frame(&frame_of(&rig, i, &rest, false));
        }
        assert_eq!(last[0].contacts.len(), 4, "{:?}", last[0].contacts);
        // A noisy ankle measurement does not make the locked foot slide.
        let mut noisy = rest.clone();
        noisy.root_position[0] += 0.01;
        let out = solver.frame(&frame_of(&rig, 5, &noisy, false));
        let w = fk(&rig, &out[0].pose);
        let heel = marker_position(
            &rig,
            &w,
            rig.markers.iter().position(|m| m.name == "heel_l").unwrap(),
        );
        let locked = out[0]
            .contacts
            .iter()
            .find(|c| c.effector == "ik_heel_l")
            .unwrap()
            .position;
        assert!(distance([heel[0], 0.0, heel[2]], [locked[0], 0.0, locked[2]]) < 3e-3);
    }

    /// Live is causal: perturbing frame t + k never changes the output at t.
    #[test]
    fn live_is_causal() {
        let rig = Rig::canonical();
        let poses = walk(&rig, 12);
        let frames: Vec<Frame> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| frame_of(&rig, i as u64, p, false))
            .collect();
        let run = |frames: &[Frame]| {
            let mut s = LiveSolver::new(rig.clone(), CanonicalOptions::default());
            frames.iter().map(|f| s.frame(f)).collect::<Vec<_>>()
        };
        let base = run(&frames);
        let mut perturbed = frames.clone();
        if let Some(b) = perturbed[8].subjects[0].body.as_mut() {
            for j in &mut b.joints {
                if let Some(p) = j.position.as_mut() {
                    p[1] += 0.3;
                }
            }
        }
        let other = run(&perturbed);
        assert_eq!(base[..8], other[..8]);
        assert_ne!(base[8], other[8]);
    }

    /// Planted feet, bending knees and waving arms: effectors that agree with the contacts.
    fn squat(rig: &Rig, frames: usize) -> Vec<Pose> {
        let rest = rest_pose(rig);
        let wr = fk(rig, &rest);
        let mut solver = WholeBody::new(rig);
        (0..frames)
            .map(|i| {
                let ph = i as f32 * 0.3;
                let mut p = rest.clone();
                p.rotations[rig.idx("upper_arm_l")] =
                    Quat::from_axis_angle([1.0, 0.0, 0.0], 0.8 + 0.5 * ph.sin());
                p.rotations[rig.idx("forearm_r")] =
                    Quat::from_axis_angle([1.0, 0.0, 0.0], 0.6 + 0.4 * ph.cos());
                p.root_position[1] -= 0.08 * (1.0 - ph.cos());
                // Keep the feet exactly where they stand at rest.
                let tasks: Vec<Task> = ["foot_l", "foot_r"]
                    .iter()
                    .flat_map(|n| {
                        let f = rig.idx(n);
                        [
                            Task::contact(f, Point::Head, wr.heads[f]),
                            Task::orientation(f, wr.rotations[f], 1.0),
                        ]
                    })
                    .collect();
                let src = p.clone();
                let conf = vec![1.0; rig.len()];
                let prior = Prior {
                    pose: &src,
                    confidence: &conf,
                };
                let mut o = SolveOptions::transfer();
                o.iterations = 20;
                solver.solve(rig, &mut p, &tasks, Some(&prior), &o);
                p
            })
            .collect()
    }

    #[test]
    fn transfer_solves_a_clip_with_contacts_and_follows_effectors() {
        let rig = Rig::canonical();
        let poses = squat(&rig, 24);
        let frames: Vec<Frame> = poses
            .iter()
            .enumerate()
            .map(|(i, p)| frame_of(&rig, i as u64, p, false))
            .collect();
        let out = solve_clip(&rig, &CanonicalOptions::default(), &frames, 1);
        assert_eq!(out.len(), 24);
        let b = Bones::new(&rig);
        let mut err = 0.0f32;
        let mut contacts = 0;
        for (src, o) in poses.iter().zip(&out) {
            let (w0, w1) = (fk(&rig, src), fk(&rig, &o.pose));
            for j in ["hand_l", "hand_r", "head", "shin_l", "foot_r"] {
                let k = rig.idx(j);
                err = err.max(distance(w0.heads[k], w1.heads[k]));
            }
            // Contacts are honoured exactly.
            for c in &o.contacts {
                contacts += 1;
                let k = if c.effector.ends_with("_l") { 0 } else { 1 };
                let piv = b.pivots(&rig, &w1, k);
                let p = if c.effector.starts_with("ik_heel") {
                    piv[0]
                } else {
                    piv[1]
                };
                assert!(
                    distance(p, c.position) < 5e-3,
                    "{} off by {}",
                    c.effector,
                    distance(p, c.position)
                );
            }
            for (i, j) in rig.joints.iter().enumerate() {
                assert!(j.hard.contains(o.pose.rotations[i]));
            }
        }
        assert!(contacts >= 24 * 4 - 8, "only {contacts} contacts");
        assert!(err < 0.03, "max effector error {err}");
    }

    #[test]
    fn proportions_are_recovered_from_a_calibration_segment() {
        let rig = Rig::canonical();
        let mut truth = crate::rig::Proportions {
            scale: 0.9,
            ..Default::default()
        };
        truth.groups.insert(crate::rig::Group::Leg, 1.1);
        let subject = rig.with_proportions(&truth);
        let frames: Vec<Frame> = (0..3)
            .map(|i| frame_of(&subject, i, &rest_pose(&subject), false))
            .collect();
        let fit = fit_proportions(&rig, &frames, 1);
        assert!((fit.scale - 0.9).abs() < 0.02, "{fit:?}");
        assert!(
            (fit.groups[&crate::rig::Group::Leg] - 1.1).abs() < 0.03,
            "{fit:?}"
        );
    }
}
