//! Episode boundaries: when to stop, and where to start.
//!
//! Early termination plus reference-state initialisation, as in DeepMimic: an episode begins
//! at a random frame of the reference clip, in that frame's pose *and* its finite-difference
//! velocity, and ends as soon as the body is down or has lost the target. Both halves matter
//! for the same reason — a policy that is only ever shown the first frame never learns the
//! rest of the clip, and a policy left running after a fall is trained on a reward signal
//! about lying on the floor.

use crate::clips::Clip;
use crate::reward::rotation_error;
use mocap_core::math::{Quat, distance, scale};
use mocap_physics::{Body, BodyState, FallOptions, fallen};

/// Why an episode ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminationReason {
    /// The root sank or tilted past [`FallOptions`].
    Fall,
    /// The body has lost the reference motion.
    TrackingError,
    /// The simulation produced a non-finite state. Always a bug somewhere, but ending the
    /// episode keeps it from spreading into the rollout.
    NotFinite,
    /// The step budget ran out. Not a failure: a truncation.
    TimeLimit,
}

impl TerminationReason {
    /// Whether this ending means the episode failed, as opposed to simply running out of
    /// time. A time limit must not be bootstrapped away in the value target.
    pub fn is_failure(&self) -> bool {
        !matches!(self, TerminationReason::TimeLimit)
    }

    /// The reason's name, as a debug record writes it (`crate::export`).
    pub fn name(&self) -> &'static str {
        match self {
            TerminationReason::Fall => "fall",
            TerminationReason::TrackingError => "tracking_error",
            TerminationReason::NotFinite => "not_finite",
            TerminationReason::TimeLimit => "time_limit",
        }
    }
}

/// When an episode ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Termination {
    pub fall: FallOptions,
    /// Mean rotation error over the actuated joints, radians, above which the target counts
    /// as lost.
    pub max_rotation_error: f32,
    /// Root position error, metres, above which the target counts as lost.
    pub max_root_error: f32,
    /// Control steps an episode may run for.
    pub max_steps: usize,
}

impl Default for Termination {
    /// Loose enough that a standing policy is not cut off for a wobble, tight enough that a
    /// body wandering off the clip stops collecting reward. Not tuned against any corpus.
    fn default() -> Termination {
        Termination {
            fall: FallOptions::default(),
            max_rotation_error: 1.0,
            max_root_error: 0.6,
            max_steps: 300,
        }
    }
}

/// Should the episode end after this step?
///
/// `target` is the reference pose for the current frame, or `None` when the episode is not
/// tracking anything, in which case only the fall and the step budget apply. `step` counts
/// control steps already taken.
pub fn terminated(
    body: &Body,
    state: &BodyState,
    target: Option<&mocap_core::pose::Pose>,
    step: usize,
    t: &Termination,
) -> Option<TerminationReason> {
    if !state.is_finite() {
        return Some(TerminationReason::NotFinite);
    }
    if fallen(body, state, &t.fall) {
        return Some(TerminationReason::Fall);
    }
    if let Some(p) = target {
        if distance(state.root.translation, p.root_position) > t.max_root_error {
            return Some(TerminationReason::TrackingError);
        }
        let n = body.joints.len().max(1) as f32;
        let mut sum = 0.0f32;
        for a in &body.joints {
            let have = state
                .rotations
                .get(a.joint)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            let want = p.rotations.get(a.joint).copied().unwrap_or(Quat::IDENTITY);
            sum += rotation_error(have, want);
        }
        if sum / n > t.max_rotation_error {
            return Some(TerminationReason::TrackingError);
        }
    }
    if step >= t.max_steps {
        return Some(TerminationReason::TimeLimit);
    }
    None
}

/// Reference-state initialisation: the body state that *is* frame `i` of `clip`.
///
/// The pose is copied exactly; the velocities are the clip's own central differences, so a
/// policy reset mid-clip starts out already moving the way the reference does instead of
/// having to catch up from standstill. `time` is the frame's own timestamp.
pub fn reference_state(clip: &Clip, i: usize, body: &Body) -> BodyState {
    let pose = clip.pose(i);
    let mut s = BodyState::from_pose(body, pose);
    s.root_velocity = clip.root_velocity(i);
    let omega = clip.joint_velocity(i);
    for (j, v) in omega.iter().enumerate() {
        if j < s.joint_velocity.len() {
            s.joint_velocity[j] = *v;
        }
    }
    // The root's angular velocity is the free base's, in world axes. The clip stores the
    // root's *local* rotation, and the rest-local factor is constant, so the two differ by a
    // fixed rotation and the finite difference of one is the finite difference of the other
    // conjugated by it; taking it through `rest_local` is what makes it a world rate.
    let rest_local = body.rig.joints[0].rest_local;
    let (a, b, span) = central(clip, i);
    let p = (rest_local * clip.frames[a].rotations[0]).normalized();
    let q = (rest_local * clip.frames[b].rotations[0]).normalized();
    let d = (q * p.inverse())
        .normalized()
        .canonical()
        .to_rotation_vector();
    s.root_angular = scale(d, 1.0 / (span as f32 * clip.dt()));
    s.joint_velocity[0] = [0.0; 3];
    s.time = f64::from(clip.index(i) as f32 * clip.dt());
    s.sync_root(body);
    s
}

/// The frames and span `Clip`'s own central difference uses, so the root's angular velocity
/// is taken over exactly the same window as everything else.
fn central(clip: &Clip, i: usize) -> (usize, usize, usize) {
    let n = clip.len();
    let i = clip.index(i);
    if n == 1 {
        (0, 0, 1)
    } else if clip.periodic {
        ((i + n - 1) % n, (i + 1) % n, 2)
    } else if i == 0 {
        (0, 1, 1)
    } else if i + 1 == n {
        (n - 2, n - 1, 1)
    } else {
        (i - 1, i + 1, 2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::{grounded_rest, stand};
    use mocap_core::math::sub;
    use mocap_core::pose::Pose;

    #[test]
    fn a_rest_state_never_terminates() {
        let body = Body::canonical();
        let t = Termination::default();
        let pose = grounded_rest(&body);
        let state = BodyState::from_pose(&body, &pose);
        assert_eq!(terminated(&body, &state, Some(&pose), 0, &t), None);
        assert_eq!(terminated(&body, &state, None, 0, &t), None);
    }

    #[test]
    fn a_root_below_the_fall_height_gives_fall() {
        let body = Body::canonical();
        let t = Termination::default();
        let mut pose = grounded_rest(&body);
        let mut state = BodyState::from_pose(&body, &pose);
        let rest = mocap_physics::metrics::rest_root_height(&body);
        state.root.translation[1] = rest * (t.fall.min_root_height - 0.1);
        pose.root_position = state.root.translation;
        assert_eq!(
            terminated(&body, &state, Some(&pose), 0, &t),
            Some(TerminationReason::Fall)
        );
    }

    #[test]
    fn a_tilted_root_gives_fall_before_the_tracking_error_is_consulted() {
        let body = Body::canonical();
        let t = Termination::default();
        let pose = grounded_rest(&body);
        let mut state = BodyState::from_pose(&body, &pose);
        let world =
            Quat::from_rotation_vector([t.fall.max_tilt + 0.3, 0.0, 0.0]) * state.root.rotation;
        state.set_root_world(&body, world);
        assert_eq!(
            terminated(&body, &state, Some(&pose), 0, &t),
            Some(TerminationReason::Fall)
        );
    }

    #[test]
    fn losing_the_targets_root_gives_tracking_error() {
        let body = Body::canonical();
        let t = Termination::default();
        let pose = grounded_rest(&body);
        let mut state = BodyState::from_pose(&body, &pose);
        state.root.translation[0] += t.max_root_error + 0.1;
        assert_eq!(
            terminated(&body, &state, Some(&pose), 0, &t),
            Some(TerminationReason::TrackingError)
        );
        // With nothing to track, the same state is fine.
        assert_eq!(terminated(&body, &state, None, 0, &t), None);
    }

    #[test]
    fn a_non_finite_state_terminates_before_anything_else_is_asked() {
        let body = Body::canonical();
        let t = Termination::default();
        let pose = grounded_rest(&body);
        let mut state = BodyState::from_pose(&body, &pose);
        state.root_velocity[0] = f32::NAN;
        assert_eq!(
            terminated(&body, &state, Some(&pose), 0, &t),
            Some(TerminationReason::NotFinite)
        );
    }

    #[test]
    fn the_step_budget_truncates_rather_than_failing() {
        let body = Body::canonical();
        let t = Termination {
            max_steps: 5,
            ..Termination::default()
        };
        let pose = grounded_rest(&body);
        let state = BodyState::from_pose(&body, &pose);
        assert_eq!(terminated(&body, &state, Some(&pose), 4, &t), None);
        assert_eq!(
            terminated(&body, &state, Some(&pose), 5, &t),
            Some(TerminationReason::TimeLimit)
        );
        assert!(!TerminationReason::TimeLimit.is_failure());
        assert!(TerminationReason::Fall.is_failure());
    }

    #[test]
    fn reference_state_initialisation_reproduces_the_clip_pose_to_one_micron() {
        let body = Body::canonical();
        let clip = stand(&body, 8);
        for i in 0..clip.len() {
            let s = reference_state(&clip, i, &body);
            let back = s.to_pose(&body);
            let want = clip.pose(i);
            assert!(distance(back.root_position, want.root_position) < 1e-6);
            for (j, q) in want.rotations.iter().enumerate() {
                // Component-wise: the copy is exact, and `angle_to` could not show that.
                let d = (0..4)
                    .map(|c| (back.rotations[j].0[c] - q.0[c]).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-6, "{}", body.rig.joints[j].name);
            }
        }
    }

    #[test]
    fn reference_state_initialisation_carries_the_clips_finite_difference_velocity() {
        let body = Body::canonical();
        let mut clip = stand(&body, 8);
        // A root sliding sideways and one joint turning, so there is something to difference.
        let j = body.joints[5].joint;
        for (i, f) in clip.frames.iter_mut().enumerate() {
            f.root_position[0] = i as f32 * 0.02;
            f.rotations[j] = Quat::from_rotation_vector([i as f32 * 0.01, 0.0, 0.0]);
        }
        clip.periodic = false;
        let dt = clip.dt();
        let i = 4usize;
        let s = reference_state(&clip, i, &body);
        // The independent central difference, computed here rather than reused from `Clip`.
        let want_root = scale(
            sub(
                clip.frames[i + 1].root_position,
                clip.frames[i - 1].root_position,
            ),
            1.0 / (2.0 * dt),
        );
        assert!(
            distance(s.root_velocity, want_root) < 1e-5,
            "{:?}",
            s.root_velocity
        );
        let want_omega = scale(
            (clip.frames[i + 1].rotations[j] * clip.frames[i - 1].rotations[j].inverse())
                .normalized()
                .canonical()
                .to_rotation_vector(),
            1.0 / (2.0 * dt),
        );
        assert!(distance(s.joint_velocity[j], want_omega) < 1e-5);
        // The root joint's own slot is unused: the free base's rate is `root_angular`.
        assert_eq!(s.joint_velocity[0], [0.0; 3]);
        assert!((s.time - f64::from(i as f32 * dt)).abs() < 1e-9);
    }

    #[test]
    fn a_still_clip_initialises_to_a_still_state() {
        let body = Body::canonical();
        let clip = stand(&body, 6);
        let s = reference_state(&clip, 3, &body);
        assert_eq!(s.root_velocity, [0.0; 3]);
        assert_eq!(s.root_angular, [0.0; 3]);
        assert!(s.joint_velocity.iter().all(|v| *v == [0.0; 3]));
    }

    #[test]
    fn terminating_on_a_pose_the_body_does_not_hold_is_a_tracking_error() {
        let body = Body::canonical();
        let t = Termination::default();
        let pose = grounded_rest(&body);
        let mut away: Pose = pose.clone();
        for a in &body.joints {
            away.rotations[a.joint] = Quat::from_rotation_vector([1.4, 0.0, 0.0]);
        }
        let state = BodyState::from_pose(&body, &pose);
        assert_eq!(
            terminated(&body, &state, Some(&away), 0, &t),
            Some(TerminationReason::TrackingError)
        );
    }
}
