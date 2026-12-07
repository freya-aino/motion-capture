//! The observation layout: frozen, self-describing, and written in full on every encode.
//!
//! One vector per control step, laid out as nine contiguous blocks in this order:
//!
//! | block | width | contents |
//! |---|---|---|
//! | `rotations` | `4 * joints` | local rotation of each actuated joint, as a quaternion |
//! | `joint_velocity` | `3 * joints` | its angular velocity in the parent frame, rad/s |
//! | `root` | [`ROOT`] | root height, world rotation, linear and angular velocity |
//! | `contacts` | [`CONTACTS`] | one flag per contact link (both feet and both toes) |
//! | `intent` | `window * (4 * joints + 3)` | the Motion Intent window: target rotations and the target root offset from the current root |
//! | `confidence` | `joints` | per-joint confidence of the intent, `[0, 1]` |
//! | `style_s` | 1 | the style temperature `s` |
//! | `latent` | `latent_dims` | the style latent ([`mocap_style::LATENT_DIMS`]) |
//! | `phase` | 0 or 1 | the clip phase, when the layout carries one |
//!
//! Rotations are carried as quaternion components rather than as the swing/twist triple the
//! action uses, deliberately: `mocap_rig::limits::decompose` is not invertible outside the
//! swing ball of radius pi, so a triple is a lossy encoding of some legal rotations (see
//! [`crate::action`]) while four components never are.
//!
//! The `latent` block is a reserved slot, and today it carries
//! [`mocap_style::StyleParams::latent`] or zeros. `mocap-nn`'s VQVAE motion prior now exists
//! and [`crate::prior::MotionPrior::latent`] produces exactly this slot's width, so filling it
//! with the prior's latent instead of the style's is a decision nobody has made — and, because
//! the slot is already here, would not be a layout change either. What the prior is used for
//! so far is the reward's plausibility term ([`crate::prior`]).

use mocap_core::math::{Quat, Vec3, sub};
use mocap_core::pose::Pose;
use mocap_physics::{Body, BodyState, ContactPoint};
use mocap_style::{LATENT_DIMS, StyleParams};

/// Width of the `root` block: height (1), world rotation (4), linear velocity (3), angular
/// velocity (3).
pub const ROOT: usize = 11;

/// Width of the `contacts` block: one flag per link in [`contact_links`].
pub const CONTACTS: usize = 4;

/// Width of one intent frame per joint: a target quaternion.
pub const INTENT_PER_JOINT: usize = 4;

/// Width of an intent frame's root part: the target root position relative to the current one.
pub const INTENT_ROOT: usize = 3;

/// The links whose ground contact the observation carries, by rig bone name. Feet and toes:
/// the contacts balance and foot-skate depend on, and the only ones a reward reads.
pub const CONTACT_BONES: [&str; CONTACTS] = ["foot_l", "toe_l", "foot_r", "toe_r"];

/// Indices into [`Body::links`] of [`CONTACT_BONES`], in that order. A bone the body does not
/// weld into a link of its own is reported as `None` and observed as "never in contact".
pub fn contact_links(body: &Body) -> [Option<usize>; CONTACTS] {
    std::array::from_fn(|i| {
        let joint = body.rig.index(CONTACT_BONES[i])?;
        body.links.iter().position(|l| l.joint == joint)
    })
}

/// The shape of an observation vector. Frozen with the body and the window: a change here is
/// a change to every checkpoint's input shape, so [`ObsLayout::len`] has a golden test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObsLayout {
    /// Actuated joints, as in [`Body::joints`].
    pub joints: usize,
    /// Motion Intent frames, including the current target.
    pub window: usize,
    /// Style latent width; [`mocap_style::LATENT_DIMS`] for a canonical layout.
    pub latent_dims: usize,
    /// Whether a phase scalar is carried.
    pub phase: bool,
}

/// Where each block starts in an observation vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObsOffsets {
    pub rotations: usize,
    pub joint_velocity: usize,
    pub root: usize,
    pub contacts: usize,
    pub intent: usize,
    pub confidence: usize,
    pub style_s: usize,
    pub latent: usize,
    /// Start of the phase scalar; equal to [`ObsLayout::len`] when the layout has no phase.
    pub phase: usize,
}

/// Everything one observation is encoded from.
pub struct ObsContext<'a> {
    pub body: &'a Body,
    pub state: &'a BodyState,
    /// Contacts as of the last step, as the backend reported them.
    pub contacts: &'a [ContactPoint],
    /// The Motion Intent: target poses, nearest first. A short window is padded by repeating
    /// the last frame, and an empty one by the current state's own pose, so the intent block
    /// is always fully written and an episode's last frames need no special case.
    pub intent: &'a [Pose],
    /// Per actuated joint, in `[0, 1]`. Empty means full confidence.
    pub confidence: &'a [f32],
    pub style: &'a StyleParams,
    /// Clip phase in `[0, 1)`; ignored unless the layout carries a phase.
    pub phase: f32,
}

impl ObsLayout {
    /// The layout of `body` with a `window`-frame Motion Intent, a style latent and a phase.
    pub fn canonical(body: &Body, window: usize) -> ObsLayout {
        ObsLayout {
            joints: body.joints.len(),
            window,
            latent_dims: LATENT_DIMS,
            phase: true,
        }
    }

    /// Width of one intent frame.
    pub fn intent_frame(&self) -> usize {
        INTENT_PER_JOINT * self.joints + INTENT_ROOT
    }

    /// Flat width of an observation vector.
    pub fn len(&self) -> usize {
        let o = self.offsets();
        o.phase + usize::from(self.phase)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn offsets(&self) -> ObsOffsets {
        let rotations = 0;
        let joint_velocity = rotations + 4 * self.joints;
        let root = joint_velocity + 3 * self.joints;
        let contacts = root + ROOT;
        let intent = contacts + CONTACTS;
        let confidence = intent + self.window * self.intent_frame();
        let style_s = confidence + self.joints;
        let latent = style_s + 1;
        let phase = latent + self.latent_dims;
        ObsOffsets {
            rotations,
            joint_velocity,
            root,
            contacts,
            intent,
            confidence,
            style_s,
            latent,
            phase,
        }
    }

    /// Writes the whole observation into `out`.
    ///
    /// Every slot in `out[..len()]` is written, so a buffer prefilled with `NaN` comes back
    /// with none left — which is the test that proves the layout and this function agree.
    ///
    /// # Panics
    /// If `out` is shorter than [`len`](Self::len).
    pub fn encode(&self, ctx: &ObsContext, out: &mut [f32]) {
        assert!(
            out.len() >= self.len(),
            "an observation buffer of at least {} values, got {}",
            self.len(),
            out.len()
        );
        let o = self.offsets();
        let body = ctx.body;
        let s = ctx.state;

        for (k, j) in body.joints.iter().enumerate() {
            let q = s.rotations.get(j.joint).copied().unwrap_or(Quat::IDENTITY);
            out[o.rotations + 4 * k..o.rotations + 4 * k + 4].copy_from_slice(&q.0);
            let v = s.joint_velocity.get(j.joint).copied().unwrap_or([0.0; 3]);
            out[o.joint_velocity + 3 * k..o.joint_velocity + 3 * k + 3].copy_from_slice(&v);
        }
        // A layout wider than the body is padded rather than left uninitialised: the
        // `NaN` test is the contract, not a shape agreement nobody checks.
        for k in body.joints.len()..self.joints {
            out[o.rotations + 4 * k..o.rotations + 4 * k + 4].copy_from_slice(&Quat::IDENTITY.0);
            out[o.joint_velocity + 3 * k..o.joint_velocity + 3 * k + 3].copy_from_slice(&[0.0; 3]);
        }

        out[o.root] = s.root.translation[1];
        out[o.root + 1..o.root + 5].copy_from_slice(&s.root.rotation.0);
        out[o.root + 5..o.root + 8].copy_from_slice(&s.root_velocity);
        out[o.root + 8..o.root + 11].copy_from_slice(&s.root_angular);

        let links = contact_links(body);
        for (i, link) in links.iter().enumerate() {
            let touching = link.is_some_and(|l| ctx.contacts.iter().any(|c| c.link == l));
            out[o.contacts + i] = f32::from(touching);
        }

        let current = s.root.translation;
        for f in 0..self.window {
            let base = o.intent + f * self.intent_frame();
            let target = frame(ctx, f);
            let root: Vec3 = match target {
                Some(p) => sub(p.root_position, current),
                None => [0.0; 3],
            };
            for (k, j) in body.joints.iter().enumerate() {
                let q = target
                    .and_then(|p| p.rotations.get(j.joint).copied())
                    .unwrap_or_else(|| s.rotations.get(j.joint).copied().unwrap_or(Quat::IDENTITY));
                out[base + 4 * k..base + 4 * k + 4].copy_from_slice(&q.0);
            }
            for k in body.joints.len()..self.joints {
                out[base + 4 * k..base + 4 * k + 4].copy_from_slice(&Quat::IDENTITY.0);
            }
            let r = base + INTENT_PER_JOINT * self.joints;
            out[r..r + INTENT_ROOT].copy_from_slice(&root);
        }

        for k in 0..self.joints {
            out[o.confidence + k] = ctx
                .confidence
                .get(k)
                .copied()
                .unwrap_or(1.0)
                .clamp(0.0, 1.0);
        }

        out[o.style_s] = ctx.style.s;
        let latent = ctx.style.latent_or_zero();
        for k in 0..self.latent_dims {
            out[o.latent + k] = latent.get(k).copied().unwrap_or(0.0);
        }
        if self.phase {
            out[o.phase] = ctx.phase;
        }
    }
}

/// The `f`-th intent frame, with a short window padded by its last frame. `None` when there
/// is no intent at all, which the caller reads as "hold the current state".
fn frame<'a>(ctx: &'a ObsContext, f: usize) -> Option<&'a Pose> {
    if ctx.intent.is_empty() {
        None
    } else {
        Some(&ctx.intent[f.min(ctx.intent.len() - 1)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    /// Window used by the golden-width test and by `canonical_context`.
    const WINDOW: usize = 4;

    fn canonical_context<'a>(
        body: &'a Body,
        state: &'a BodyState,
        contacts: &'a [ContactPoint],
        intent: &'a [Pose],
        style: &'a StyleParams,
    ) -> ObsContext<'a> {
        ObsContext {
            body,
            state,
            contacts,
            intent,
            confidence: &[],
            style,
            phase: 0.25,
        }
    }

    #[test]
    fn the_canonical_observation_width_is_the_golden_literal() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        assert_eq!(l.joints, 51);
        assert_eq!(l.latent_dims, 32);
        assert!(l.phase);
        // 204 rotations + 153 velocities + 11 root + 4 contacts + 4 * 207 intent
        // + 51 confidence + 1 s + 32 latent + 1 phase.
        assert_eq!(l.len(), 1285);
        assert!(!l.is_empty());
    }

    #[test]
    fn the_offsets_partition_the_vector_without_a_gap_or_an_overlap() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        assert_eq!(o.rotations, 0);
        assert_eq!(o.joint_velocity, 4 * l.joints);
        assert_eq!(o.root, 7 * l.joints);
        assert_eq!(o.contacts, o.root + ROOT);
        assert_eq!(o.intent, o.contacts + CONTACTS);
        assert_eq!(o.confidence, o.intent + WINDOW * l.intent_frame());
        assert_eq!(o.style_s, o.confidence + l.joints);
        assert_eq!(o.latent, o.style_s + 1);
        assert_eq!(o.phase, o.latent + l.latent_dims);
        assert_eq!(l.len(), o.phase + 1);
    }

    #[test]
    fn a_layout_without_a_phase_ends_where_the_phase_would_start() {
        let body = Body::canonical();
        let mut l = ObsLayout::canonical(&body, WINDOW);
        l.phase = false;
        assert_eq!(l.len(), l.offsets().phase);
        assert_eq!(l.len() + 1, ObsLayout::canonical(&body, WINDOW).len());
    }

    #[test]
    fn encode_writes_every_slot_so_no_nan_survives() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let mut rng = Lcg(41);
        let state = BodyState::from_pose(&body, &random_pose(&body.rig, &mut rng, 0.7));
        let intent: Vec<Pose> = (0..WINDOW)
            .map(|_| random_pose(&body.rig, &mut rng, 0.7))
            .collect();
        let style = StyleParams::default();
        let ctx = canonical_context(&body, &state, &[], &intent, &style);
        let mut out = vec![f32::NAN; l.len()];
        l.encode(&ctx, &mut out);
        assert!(
            out.iter().all(|v| v.is_finite()),
            "{} slots left unwritten",
            out.iter().filter(|v| !v.is_finite()).count()
        );
    }

    #[test]
    fn encode_writes_every_slot_even_with_no_intent_and_no_contacts() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let state = BodyState::rest(&body);
        let style = StyleParams::default();
        let ctx = canonical_context(&body, &state, &[], &[], &style);
        let mut out = vec![f32::NAN; l.len()];
        l.encode(&ctx, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn s_and_the_latent_land_exactly_at_their_own_offsets() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        let state = BodyState::rest(&body);
        let style = StyleParams {
            s: 0.625,
            latent: (0..LATENT_DIMS).map(|i| i as f32 * 0.5).collect(),
            ..StyleParams::default()
        };
        let ctx = canonical_context(&body, &state, &[], &[], &style);
        let mut out = vec![0.0f32; l.len()];
        l.encode(&ctx, &mut out);
        assert_eq!(out[o.style_s], 0.625);
        for i in 0..LATENT_DIMS {
            assert_eq!(out[o.latent + i], i as f32 * 0.5, "latent slot {i}");
        }
        assert_eq!(out[o.phase], 0.25);
    }

    #[test]
    fn an_absent_latent_reads_as_zeros_rather_than_as_stale_values() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        let state = BodyState::rest(&body);
        let style = StyleParams::default();
        assert!(style.latent.is_empty());
        let ctx = canonical_context(&body, &state, &[], &[], &style);
        let mut out = vec![7.0f32; l.len()];
        l.encode(&ctx, &mut out);
        assert!(
            out[o.latent..o.latent + LATENT_DIMS]
                .iter()
                .all(|v| *v == 0.0)
        );
    }

    #[test]
    fn the_rotation_block_holds_the_actuated_joints_in_body_order() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        let mut rng = Lcg(53);
        let p = random_pose(&body.rig, &mut rng, 0.7);
        let state = BodyState::from_pose(&body, &p);
        let style = StyleParams::default();
        let ctx = canonical_context(&body, &state, &[], &[], &style);
        let mut out = vec![0.0f32; l.len()];
        l.encode(&ctx, &mut out);
        for (k, j) in body.joints.iter().enumerate() {
            assert_eq!(
                &out[o.rotations + 4 * k..o.rotations + 4 * k + 4],
                &p.rotations[j.joint].0,
                "{}",
                body.rig.joints[j.joint].name
            );
        }
    }

    #[test]
    fn the_intent_root_block_is_relative_to_the_current_root() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        let mut here = rest_pose(&body.rig);
        here.root_position = [1.0, 0.9, -2.0];
        let mut there = rest_pose(&body.rig);
        there.root_position = [1.5, 1.0, -2.25];
        let state = BodyState::from_pose(&body, &here);
        let style = StyleParams::default();
        let intent = [there];
        let ctx = canonical_context(&body, &state, &[], &intent, &style);
        let mut out = vec![0.0f32; l.len()];
        l.encode(&ctx, &mut out);
        let r = o.intent + INTENT_PER_JOINT * l.joints;
        let want = [0.5f32, 0.1, -0.25];
        for i in 0..3 {
            assert!((out[r + i] - want[i]).abs() < 1e-6, "{:?}", &out[r..r + 3]);
        }
        // The window is longer than the intent, so the last frame repeats.
        let r2 = o.intent + 3 * l.intent_frame() + INTENT_PER_JOINT * l.joints;
        assert_eq!(&out[r..r + 3], &out[r2..r2 + 3]);
    }

    #[test]
    fn a_contact_flag_is_set_only_for_the_link_that_touches() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        let links = contact_links(&body);
        assert!(links.iter().all(Option::is_some), "{links:?}");
        let foot_r = links[2].expect("foot_r is a link");
        let contacts = [ContactPoint {
            link: foot_r,
            position: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            force: 400.0,
            depth: 0.0,
        }];
        let state = BodyState::rest(&body);
        let style = StyleParams::default();
        let ctx = canonical_context(&body, &state, &contacts, &[], &style);
        let mut out = vec![0.0f32; l.len()];
        l.encode(&ctx, &mut out);
        assert_eq!(
            &out[o.contacts..o.contacts + CONTACTS],
            &[0.0, 0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn an_absent_confidence_reads_as_full_confidence() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        let state = BodyState::rest(&body);
        let style = StyleParams::default();
        let ctx = canonical_context(&body, &state, &[], &[], &style);
        let mut out = vec![0.0f32; l.len()];
        l.encode(&ctx, &mut out);
        assert!(
            out[o.confidence..o.confidence + l.joints]
                .iter()
                .all(|v| *v == 1.0)
        );
    }

    #[test]
    fn encoding_is_deterministic() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let mut rng = Lcg(67);
        let state = BodyState::from_pose(&body, &random_pose(&body.rig, &mut rng, 0.6));
        let style = StyleParams::default();
        let ctx = canonical_context(&body, &state, &[], &[], &style);
        let mut a = vec![0.0f32; l.len()];
        let mut b = vec![0.0f32; l.len()];
        l.encode(&ctx, &mut a);
        l.encode(&ctx, &mut b);
        assert_eq!(a, b);
    }
}
