//! Timing operators: ease in/out, hold, time warping around key poses, anticipation and
//! follow-through (SPEC.md, "Timing").
//!
//! All five are the same thing — a reparameterisation of the window's time — so they are all
//! built on one primitive, [`resample`], and differ only in the warp they hand it. Output frames
//! stay on the input's timestamp grid; what changes is *which* moment of the motion each frame
//! shows. Anticipation and follow-through reach a little outside the window and are extrapolated
//! along its end segments, which is what makes the overshoot an overshoot.
//!
//! Every warp is `u + s * f(u)`, so at `s = 0` it is the identity function exactly and
//! [`resample`] returns the frames it was given, bitwise.
//!
//! These are the only operators that invent a pose no input frame equals — they interpolate, and
//! at the window's ends they extrapolate — so they are the only ones that can carry a joint
//! outside the rig's hard limits from an input that was inside them. [`resample`] therefore
//! clamps, by the same rule the rest of the crate uses: a joint whose rotation this pass did not
//! change is not re-clamped, which is what keeps the identity at `s = 0` exact for a pose the
//! limits do not contain.

use crate::params::{Operator, OperatorContext, Window};
use mocap_core::math::distance;
use mocap_core::pose::{Pose, PoseFrame};
use mocap_rig::Rig;

/// A sample position this close to an existing frame *is* that frame, and the frame is taken
/// whole instead of interpolated. At 1e-4 of a frame interval (1.7 microseconds at 60 Hz) this
/// is far below anything an operator means to express, and it is what makes the identity exact:
/// a warp that returns `u` cannot be knocked off the frame by the rounding in `u * (n - 1)`.
const SNAP: f32 = 1e-4;

/// How far outside the window a sample may reach, in frames. The end segments are extrapolated,
/// which is only honest for a short reach.
const MAX_OVERSHOOT: f32 = 3.0;

/// Fraction of the window over which anticipation and follow-through ramp in.
const RAMP: f32 = 0.35;

/// Overshoot in frames at `s = 1`.
const OVERSHOOT_FRAMES: f32 = 2.0;

/// Longest hold, as a fraction of the window, at `s = 1`.
const HOLD_MAX: f32 = 0.3;

/// Resample a window through a time warp.
///
/// `warp` maps normalised output time in `[0, 1]` to normalised source time; it may leave
/// `[0, 1]` by up to [`MAX_OVERSHOOT`] frames, which is extrapolated along the first or last
/// segment. Each output frame keeps its own identity — index, timestamp, contacts — and takes
/// only its pose from the warped position, so the window stays on the frame grid the rest of the
/// pipeline expects.
///
/// A rotation the warp actually moved is clamped to the joint's hard limits, because an
/// extrapolated pose is a pose no input frame held and the body still has to be able to hold it
/// ([`crate::validity`]); a rotation the warp left alone is not touched, so a window the limits
/// do not contain comes back as it went in.
pub fn resample(rig: &Rig, w: &Window, warp: impl Fn(f32) -> f32) -> Window {
    let n = w.len();
    if n < 2 {
        return w.clone();
    }
    let last = (n - 1) as f32;
    let frames = (0..n)
        .map(|i| {
            let u = w.normalised(i);
            let v = warp(u);
            // A warp that returns a non-finite value is a bug in the warp, not a reason to
            // corrupt the motion; fall back to this frame's own time.
            let v = if v.is_finite() { v } else { u };
            sample(rig, w, v * last, i)
        })
        .collect();
    Window {
        frames,
        centre: w.centre,
    }
}

/// The frame at `at`, showing the pose at the (possibly fractional) frame position `pos`.
fn sample(rig: &Rig, w: &Window, pos: f32, at: usize) -> PoseFrame {
    let last = w.len() - 1;
    let pos = pos.clamp(-MAX_OVERSHOOT, last as f32 + MAX_OVERSHOOT);
    // The segment whose ends the sample is taken from; the end segments carry the extrapolation.
    let j = (pos.floor() as i64).clamp(0, last as i64 - 1) as usize;
    let t = pos - j as f32;
    let mut out = w.frames[at].clone();
    out.pose = if t.abs() < SNAP {
        w.frames[j].pose.clone()
    } else if (t - 1.0).abs() < SNAP {
        w.frames[j + 1].pose.clone()
    } else {
        w.frames[j].pose.interpolate(&w.frames[j + 1].pose, t)
    };
    // Only the rotations this sample actually moved: an untouched joint is not re-clamped.
    let held = &w.frames[at].pose.rotations;
    let n = rig.len().min(out.pose.rotations.len()).min(held.len());
    for (k, joint) in rig.joints.iter().enumerate().take(n) {
        if out.pose.rotations[k] != held[k] {
            out.pose.rotations[k] = joint.hard.clamp(out.pose.rotations[k]);
        }
    }
    out
}

fn smoothstep(u: f32) -> f32 {
    u * u * (3.0 - 2.0 * u)
}

/// Ramp that is 1 at `0` and 0 from `width` on, with a zero slope where it lands.
fn ramp(x: f32, width: f32) -> f32 {
    if x >= width || width <= 0.0 {
        return 0.0;
    }
    let k = 1.0 - x / width;
    k * k
}

/// How far apart two poses are: root travel plus total joint rotation. Not a metric anyone
/// should read a unit into, only a measure of how much is happening between two frames.
fn pose_change(a: &Pose, b: &Pose) -> f32 {
    let r = distance(a.root_position, b.root_position);
    let q: f32 = a
        .rotations
        .iter()
        .zip(&b.rotations)
        .map(|(x, y)| x.angle_to(*y))
        .sum();
    r + q
}

/// Ease in and out: the same motion, started and finished more gently.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ease;

impl Operator for Ease {
    fn name(&self) -> &str {
        "ease"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        *w = resample(ctx.rig, w, |u| u + s * (smoothstep(u) - u));
    }
}

/// Hold on the window's key pose: the centre frame is dwelt on, and the motion either side of it
/// is compressed to pay for it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hold;

impl Operator for Hold {
    fn name(&self) -> &str {
        "hold"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        let uc = w.centre_normalised();
        let h = s * HOLD_MAX;
        let a = (uc - h * 0.5).max(0.0);
        let b = (uc + h * 0.5).min(1.0);
        // A key pose at the very edge of the window has no room either side to pay for a hold.
        let room = a > 0.0 && b < 1.0;
        *w = resample(ctx.rig, w, |u| {
            if !room {
                u
            } else if u < a {
                u * uc / a
            } else if u <= b {
                uc
            } else {
                uc + (u - b) * (1.0 - uc) / (1.0 - b)
            }
        });
    }
}

/// Time warping around key poses: dwell where the motion is already slow (which is where the key
/// poses are) and hurry through the transitions between them.
#[derive(Clone, Copy, Debug, Default)]
pub struct TimeWarp;

impl Operator for TimeWarp {
    fn name(&self) -> &str {
        "time_warp"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        let n = w.len();
        if n < 3 {
            *w = resample(ctx.rig, w, |u| u);
            return;
        }
        // Dwell weight per segment: large where little happens.
        let weights: Vec<f32> = (0..n - 1)
            .map(|i| 1.0 / (pose_change(&w.frames[i].pose, &w.frames[i + 1].pose) + 1e-3))
            .collect();
        let total: f32 = weights.iter().sum();
        // `out[k]` is the output time at which source frame `k` is reached: the cumulative
        // dwell weight. Strictly increasing, 0 at the first frame and 1 at the last.
        let mut out = Vec::with_capacity(n);
        out.push(0.0f32);
        let mut acc = 0.0;
        for v in &weights {
            acc += v / total;
            out.push(acc);
        }
        *out.last_mut().expect("n >= 3") = 1.0;
        let last = (n - 1) as f32;
        *w = resample(ctx.rig, w, |u| {
            // Invert the map: find the source frame span holding the output time `u`.
            let k = out.iter().rposition(|y| *y <= u).unwrap_or(0).min(n - 2);
            let span = out[k + 1] - out[k];
            let v = if span > 0.0 {
                (k as f32 + (u - out[k]) / span) / last
            } else {
                k as f32 / last
            };
            u + s * (v - u)
        });
    }
}

/// Anticipation: just before the motion, the body moves the other way. Implemented by sampling
/// before the window starts, which extrapolates back along the opening motion, so the overshoot
/// is by construction opposite to what follows.
#[derive(Clone, Copy, Debug, Default)]
pub struct Anticipation;

impl Operator for Anticipation {
    fn name(&self) -> &str {
        "anticipation"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        let reach = s * OVERSHOOT_FRAMES / (w.len().max(2) - 1) as f32;
        *w = resample(ctx.rig, w, |u| u - reach * ramp(u, RAMP));
    }
}

/// Follow-through: the motion carries past its end before settling. The mirror image of
/// anticipation — sampled beyond the last frame, extrapolating along the closing motion.
#[derive(Clone, Copy, Debug, Default)]
pub struct FollowThrough;

impl Operator for FollowThrough {
    fn name(&self) -> &str {
        "follow_through"
    }

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32) {
        let reach = s * OVERSHOOT_FRAMES / (w.len().max(2) - 1) as f32;
        *w = resample(ctx.rig, w, |u| u + reach * ramp(1.0 - u, RAMP));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testwin::random_window;
    use mocap_rig::Rig;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::Lcg;

    fn operators() -> Vec<Box<dyn Operator>> {
        vec![
            Box::new(TimeWarp),
            Box::new(Ease),
            Box::new(Hold),
            Box::new(Anticipation),
            Box::new(FollowThrough),
        ]
    }

    /// The style grid used by the continuity tests: `s` from 0 to 1 in steps of 0.1.
    fn grid() -> impl Iterator<Item = f32> {
        (0..=10).map(|i| i as f32 / 10.0)
    }

    /// A window whose root travels one metre per frame along +X and nothing else moves, so
    /// "where in the motion is this frame" is readable straight off the root position.
    fn ramp_window(rig: &Rig, n: usize) -> Window {
        let frames = (0..n)
            .map(|i| {
                let mut pose = rest_pose(rig);
                pose.root_position = [i as f32, 1.0, 0.0];
                PoseFrame {
                    track_id: 1,
                    frame_index: i as u64,
                    timestamp: i as f64 / 60.0,
                    skeleton_id: rig.name.clone(),
                    face_set: None,
                    pose,
                    confidence: vec![],
                    contacts: vec![],
                }
            })
            .collect();
        Window::new(frames)
    }

    #[test]
    fn every_timing_operator_is_bitwise_identity_at_zero_temperature() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        for seed in 0..20u64 {
            for len in [2usize, 3, 9, 12] {
                let input = random_window(&rig, &mut Lcg(seed * 13 + 1), len);
                for mut op in operators() {
                    let mut w = input.clone();
                    op.apply(&ctx, &mut w, 0.0);
                    assert_eq!(w, input, "{} (seed {seed}, {len} frames)", op.name());
                }
            }
        }
    }

    #[test]
    fn timestamps_stay_strictly_increasing_across_the_style_grid() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = random_window(&rig, &mut Lcg(2), 11);
        for mut op in operators() {
            for s in grid() {
                let mut w = input.clone();
                op.apply(&ctx, &mut w, s);
                assert_eq!(w.len(), input.len(), "{}", op.name());
                for pair in w.frames.windows(2) {
                    assert!(
                        pair[1].timestamp > pair[0].timestamp,
                        "{} at s = {s}: {:?}",
                        op.name(),
                        (pair[0].timestamp, pair[1].timestamp)
                    );
                    assert!(pair[1].frame_index > pair[0].frame_index, "{}", op.name());
                }
            }
        }
    }

    /// The retimed motion never runs backwards: a monotone source motion stays monotone.
    #[test]
    fn the_retimed_motion_never_runs_backwards() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = ramp_window(&rig, 11);
        for mut op in operators() {
            for s in grid() {
                let mut w = input.clone();
                op.apply(&ctx, &mut w, s);
                for pair in w.frames.windows(2) {
                    let (a, b) = (pair[0].pose.root_position[0], pair[1].pose.root_position[0]);
                    assert!(b >= a - 1e-5, "{} at s = {s}: {a} then {b}", op.name());
                }
            }
        }
    }

    #[test]
    fn the_monotone_warps_pin_the_first_and_last_frame() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = random_window(&rig, &mut Lcg(4), 11);
        let last = input.len() - 1;
        let pinned: Vec<Box<dyn Operator>> =
            vec![Box::new(TimeWarp), Box::new(Ease), Box::new(Hold)];
        for mut op in pinned {
            for s in grid() {
                let mut w = input.clone();
                op.apply(&ctx, &mut w, s);
                assert_eq!(w.frames[0], input.frames[0], "{} at s = {s}", op.name());
                assert_eq!(
                    w.frames[last],
                    input.frames[last],
                    "{} at s = {s}",
                    op.name()
                );
            }
        }
    }

    /// Anticipation and follow-through overshoot their own end of the window, by design, and
    /// leave the other end pinned.
    #[test]
    fn the_overshoot_warps_pin_the_end_they_do_not_overshoot() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = random_window(&rig, &mut Lcg(6), 11);
        let last = input.len() - 1;
        for s in grid() {
            let mut a = input.clone();
            Anticipation.apply(&ctx, &mut a, s);
            assert_eq!(
                a.frames[last], input.frames[last],
                "anticipation at s = {s}"
            );
            let mut f = input.clone();
            FollowThrough.apply(&ctx, &mut f, s);
            assert_eq!(f.frames[0], input.frames[0], "follow_through at s = {s}");
        }
    }

    #[test]
    fn anticipation_overshoots_opposite_to_the_motion_that_follows() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = ramp_window(&rig, 11);
        // The motion that follows the first frame is +1 m per frame along X.
        let forwards =
            input.frames[1].pose.root_position[0] - input.frames[0].pose.root_position[0];
        assert!(forwards > 0.0);
        let mut w = input.clone();
        Anticipation.apply(&ctx, &mut w, 1.0);
        let overshoot = w.frames[0].pose.root_position[0] - input.frames[0].pose.root_position[0];
        assert!(
            overshoot < -0.5,
            "anticipation must move against the motion that follows: {overshoot}"
        );
        // Follow-through, by contrast, carries on in the direction it was already going.
        let mut f = input.clone();
        FollowThrough.apply(&ctx, &mut f, 1.0);
        let last = input.len() - 1;
        let carry = f.frames[last].pose.root_position[0] - input.frames[last].pose.root_position[0];
        assert!(
            carry > 0.5,
            "follow-through must carry past the end: {carry}"
        );
    }

    #[test]
    fn hold_dwells_on_the_key_pose() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        let input = ramp_window(&rig, 21);
        let mut w = input.clone();
        Hold.apply(&ctx, &mut w, 1.0);
        let key = input.frames[input.centre].pose.root_position[0];
        let dwelling = w
            .frames
            .iter()
            .filter(|f| (f.pose.root_position[0] - key).abs() < 0.25)
            .count();
        assert!(dwelling >= 3, "no hold on the key pose ({dwelling} frames)");
    }

    #[test]
    fn time_warp_slows_down_where_the_motion_is_slow() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        // Fast for the first half, nearly still for the second: the still part is the key pose.
        let n = 21;
        let frames = (0..n)
            .map(|i| {
                let mut pose = rest_pose(&rig);
                let x = if i < 10 {
                    i as f32
                } else {
                    10.0 + (i - 10) as f32 * 0.02
                };
                pose.root_position = [x, 1.0, 0.0];
                PoseFrame {
                    track_id: 1,
                    frame_index: i as u64,
                    timestamp: i as f64 / 60.0,
                    skeleton_id: rig.name.clone(),
                    face_set: None,
                    pose,
                    confidence: vec![],
                    contacts: vec![],
                }
            })
            .collect();
        let input = Window::new(frames);
        let mut w = input.clone();
        TimeWarp.apply(&ctx, &mut w, 1.0);
        // More of the output is now spent in the slow part than before.
        let slow = |win: &Window| {
            win.frames
                .iter()
                .filter(|f| f.pose.root_position[0] > 9.5)
                .count()
        };
        assert!(
            slow(&w) > slow(&input),
            "{} vs {} frames in the slow part",
            slow(&w),
            slow(&input)
        );
    }

    #[test]
    fn no_timing_operator_produces_a_non_finite_value() {
        let rig = Rig::canonical();
        let ctx = OperatorContext::new(&rig, 1.0 / 60.0);
        for seed in 0..5u64 {
            for len in [2usize, 3, 11] {
                let input = random_window(&rig, &mut Lcg(seed + 101), len);
                for mut op in operators() {
                    for s in grid() {
                        let mut w = input.clone();
                        op.apply(&ctx, &mut w, s);
                        for f in &w.frames {
                            assert!(
                                f.pose.root_position.iter().all(|v| v.is_finite()),
                                "{} root at s = {s}",
                                op.name()
                            );
                            assert!(
                                f.pose
                                    .rotations
                                    .iter()
                                    .all(|q| q.0.iter().all(|c| c.is_finite())),
                                "{} rotation at s = {s}",
                                op.name()
                            );
                            assert!(
                                f.pose.channels.values().all(|v| v.is_finite()),
                                "{} channel at s = {s}",
                                op.name()
                            );
                            assert!(f.timestamp.is_finite(), "{} timestamp", op.name());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn resampling_a_window_shorter_than_a_segment_is_a_copy() {
        let rig = Rig::canonical();
        let one = random_window(&rig, &mut Lcg(9), 1);
        assert_eq!(resample(&rig, &one, |_| 0.7), one);
        assert_eq!(resample(&rig, &Window::new(vec![]), |u| u).len(), 0);
    }

    #[test]
    fn a_non_finite_warp_falls_back_to_the_frames_own_time() {
        let rig = Rig::canonical();
        let input = random_window(&rig, &mut Lcg(12), 7);
        assert_eq!(resample(&rig, &input, |_| f32::NAN), input);
    }
}
