//! The observation layout: frozen, self-describing, and written in full on every encode.
//!
//! One vector per control step, laid out as nine contiguous blocks in this order:
//!
//! | block | width | contents |
//! |---|---|---|
//! | `rotations` | `4 * joints` | local rotation of each actuated joint, as a quaternion |
//! | `joint_velocity` | `3 * joints` | its angular velocity in the parent frame, rad/s |
//! | `root` | [`ROOT`] | root height, world rotation, linear and angular velocity |
//! | `contacts` | [`CONTACTS`] | one flag per contact link ([`CONTACT_BONES`]) |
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
//! with the prior's latent instead of the style's is a decision — `DEC-32` — and, because
//! the slot is already here, not a layout change either. What the prior is used for
//! so far is the reward's plausibility term ([`crate::prior`]).
//!
//! **`DEC-32` takes it as a policy input and names the condition for wiring it.** "Instead of"
//! is the operative phrase: the two latents are the same 32 values, so the prior's displaces the
//! style's, and style conditioning then reaches the policy through `style_s` alone. That is the
//! price of keeping `OBS_SCHEMA` at 3; carrying both would cost schema 4 and every checkpoint.
//! It is **not wired yet**, because a prior trained on `clips`' analytic trajectories has learned
//! the generator rather than human motion -- filling the slot with that would be worse than the
//! zeros it replaces, which are at least honest.

use mocap_core::math::{Quat, Vec3, sub};
use mocap_core::pose::Pose;
use mocap_physics::{Body, BodyState, ContactPoint};
use mocap_style::{LATENT_DIMS, StyleParams};

/// Width of the `root` block: height (1), world rotation (4), linear velocity (3), angular
/// velocity (3).
pub const ROOT: usize = 11;

/// Width of the `contacts` block: one flag per link in [`contact_links`].
pub const CONTACTS: usize = 11;

/// How many of [`CONTACT_BONES`]' slots are feet, and they are the **first** ones.
///
/// The four foot and toe slots keep the indices and the order they had before `RL-9` widened
/// the block, so every consumer that already read slot 2 as `foot_r` still does. What changed
/// is that clearing those four no longer means the body is airborne: see [`support`].
pub const FOOT_CONTACTS: usize = 4;

/// Version of the **observation layout's meaning**, as [`ACTION_SCHEMA`] is of the action's.
///
/// It is part of [`ObsLayout::schema_hash`], which a checkpoint records, so a policy trained
/// against one layout is refused against another. Bump it whenever a slot's *meaning* changes
/// without its width changing — a reordering of [`CONTACT_BONES`], a block that starts
/// carrying something else — which is the case the widths in a checkpoint header cannot see.
///
/// `1` was the four-slot contact block (feet and toes only); `2` was the nine-slot block
/// `RL-9` widened it to; `3` is the eleven-slot block below, which `RL-12` corrected
/// ([DEC-12](../../../docs/adr/dec-12-contact-slots.md)).
///
/// [`ACTION_SCHEMA`]: mocap_physics::ACTION_SCHEMA
pub const OBS_SCHEMA: u32 = 3;

/// Width of one intent frame per joint: a target quaternion.
pub const INTENT_PER_JOINT: usize = 4;

/// Width of an intent frame's root part: the target root position relative to the current one.
pub const INTENT_ROOT: usize = 3;

/// The links whose ground contact the observation carries, by rig bone name.
///
/// The first [`FOOT_CONTACTS`] are the feet and the toes — the contacts balance and foot-skate
/// depend on — in the order and at the indices they have always had. The rest are what `RL-9`
/// added and `RL-12` corrected: the bones the curriculum's remaining ground-contact skills
/// actually plant. A sit rests on the **pelvis and the two shins** (the long-sit: straight legs
/// lying along the floor). A crawl rests on its **hands and knees**, and neither of those was
/// the link this block first named.
///
/// **`RL-12` measured where a crawl actually rests, and the correction was asymmetric**
/// ([DEC-12](../../../docs/adr/dec-12-contact-slots.md)). A capsule's contact spheres sit at
/// its bone's head *and* tail, so:
///
/// * the sphere a kneeling leg rests on is the **thigh's distal** one — centred on the knee
///   joint, radius 0.09039 m against the shin's 0.05640 m — which leaves the shin's head
///   0.03399 m up, 0.00399 m outside [`mocap_core::pose::CONTACT_ENTER_HEIGHT`]. There is no
///   knee height at which both the shin's head and the thigh capsule are legal. So the knee
///   needed `thigh_l`/`thigh_r`, and they are **added** rather than substituted: the decision's
///   own recommendation was to move `shin_l`/`shin_r`, and that was measured wrong here, because
///   a **sit plants the shins** — at 0.039 mm, along their length, with no knee bend at all.
///   The shin slot was never the misplaced one; it belongs to a different skill.
/// * a hand is a palm capsule with fifteen simulated finger links below it, and a resting hand
///   rests on a fingertip, leaving the palm 0.0801 m up. No clip plants `hand_l`/`hand_r` — a
///   sit asserts they are clear and nothing else reaches for them — so that slot *was* simply
///   the wrong link, and it **moved** to `middle_3_l`/`middle_3_r`, the link the assembly rests
///   on.
///
/// Together those bumped [`OBS_SCHEMA`] 2 → 3 and the block from nine slots to eleven. The
/// widening was free: there is no corpus and no trained policy, so there was no checkpoint to
/// invalidate, which is the whole timing argument for taking the decision when it was taken.
///
/// **Why that set and not a larger one.** Every slot here is a value in every observation of
/// every step, so a slot that nothing ever plants costs the whole corpus of trained policies to
/// buy a constant zero. The curriculum names three ground-contact skills — sit, crouch, crawl —
/// and between them they plant exactly these eleven links: the two feet and two toes (crouch,
/// and every gait), the pelvis and the two shins (sit), and the two fingertips and two thighs
/// (crawl). The obvious further candidates are deliberately out: a forearm (an elbow-propped
/// crawl), the chest or the upper back (lying down, a roll, a fall recovery) and the head belong
/// to skills the curriculum does not name and no clip here produces, and the next skill that
/// needs one pays the same invalidation again rather than this one paying it in advance for a
/// guess.
pub const CONTACT_BONES: [&str; CONTACTS] = [
    "foot_l",
    "toe_l",
    "foot_r",
    "toe_r",
    "pelvis",
    "middle_3_l",
    "middle_3_r",
    "shin_l",
    "shin_r",
    "thigh_l",
    "thigh_r",
];

/// What a set of contact flags says is holding the body up.
///
/// The distinction `RL-9` exists for. Before it, the block had four slots and all four clear
/// meant one thing — airborne — because the only links it could speak for were the feet. With
/// a sit's pelvis and a crawl's hands and knees in the block, four cleared foot flags are
/// ambiguous on their own and [`Flight`](Support::Flight) is a statement about all
/// [`CONTACTS`] of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    /// Nothing at all is planted: the body is airborne. `run`'s and `jump`'s flight phases.
    Flight,
    /// A foot or a toe is planted and nothing else is: every gait, and `crouch`.
    Feet,
    /// Something that is not a foot is planted — a sit's pelvis, a crawl's hands and knees —
    /// whether or not a foot is planted as well.
    Grounded,
}

/// Which of [`Support`]'s three cases a contact set is, read by slot rather than by bone name,
/// so it costs no lookup.
pub fn support(flags: &[bool; CONTACTS]) -> Support {
    if flags[FOOT_CONTACTS..].iter().any(|p| *p) {
        Support::Grounded
    } else if flags[..FOOT_CONTACTS].iter().any(|p| *p) {
        Support::Feet
    } else {
        Support::Flight
    }
}

/// A contact set with the feet planted and nothing else: what every clip in [`crate::clips`]
/// but `jump`'s flight phase and `sit` carries, and the value a caller that means "standing on
/// its feet" should write rather than `[true; CONTACTS]`, which would also claim the pelvis,
/// the hands and the knees.
pub const FEET_PLANTED: [bool; CONTACTS] = {
    let mut f = [false; CONTACTS];
    let mut i = 0;
    while i < FOOT_CONTACTS {
        f[i] = true;
        i += 1;
    }
    f
};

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

    /// Hash of what this layout *means*, not only of how wide it is.
    ///
    /// The observation is frozen because a policy is a function of it, and a checkpoint
    /// records this number so one trained against another layout is refused instead of
    /// silently misread ([`crate::train::Trainer::load`]). It is the same mechanism
    /// `mocap_physics::Body::desc_hash` is for the body and the action mapping (`PHY-8`),
    /// extended rather than reinvented: that hash cannot speak for this layout, because the
    /// observation belongs to this crate and nothing about it reaches the body description.
    ///
    /// What goes in: [`OBS_SCHEMA`], every block's name and width in layout order, and
    /// [`CONTACT_BONES`] by name and in order. The names and the schema are what make it a
    /// hash of the meaning: a width check alone cannot see a reordered contact block or a
    /// block that starts carrying something else, and both of those are changes a policy
    /// cannot survive.
    pub fn schema_hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.bytes(&OBS_SCHEMA.to_le_bytes());
        for (name, width) in [
            ("rotations", 4 * self.joints),
            ("joint_velocity", 3 * self.joints),
            ("root", ROOT),
            ("contacts", CONTACTS),
            ("intent", self.window * self.intent_frame()),
            ("confidence", self.joints),
            ("style_s", 1),
            ("latent", self.latent_dims),
            ("phase", usize::from(self.phase)),
        ] {
            h.str(name);
            h.bytes(&(width as u64).to_le_bytes());
        }
        for bone in CONTACT_BONES {
            h.str(bone);
        }
        h.finish()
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

/// FNV-1a, as `mocap-physics` hashes a body description with: the same function, so the two
/// hashes in a checkpoint header are read the same way. It is four lines of arithmetic and not
/// a dependency, and `mocap-physics`' own copy is `pub(crate)` there.
struct Fnv(u64);

impl Fnv {
    fn new() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, b: &[u8]) {
        for byte in b {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    /// Terminated, so `["ab", "c"]` and `["a", "bc"]` are different hashes.
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
        self.bytes(&[0]);
    }

    fn finish(self) -> u64 {
        self.0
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
        // 204 rotations + 153 velocities + 11 root + 11 contacts + 4 * 207 intent
        // + 51 confidence + 1 s + 32 latent + 1 phase. It was 1285 with the four-slot
        // contact block `RL-9` replaced and 1290 with the nine-slot block `RL-12` corrected.
        assert_eq!(l.len(), 1292);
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
        let mut want = [0.0f32; CONTACTS];
        want[2] = 1.0;
        assert_eq!(&out[o.contacts..o.contacts + CONTACTS], &want);
    }

    /// `RL-9`: the bones a sit and a crawl plant have slots of their own, and they resolve to
    /// links on the canonical body.
    #[test]
    fn every_contact_bone_resolves_to_a_link_on_the_canonical_body() {
        let body = Body::canonical();
        let links = contact_links(&body);
        for (i, l) in links.iter().enumerate() {
            let l = l.unwrap_or_else(|| panic!("{} is not a link", CONTACT_BONES[i]));
            assert_eq!(
                body.rig.joints[body.links[l].joint].name, CONTACT_BONES[i],
                "slot {i}"
            );
        }
        // The feet kept their indices, so no consumer that already read slot 2 as `foot_r`
        // reads something else now.
        assert_eq!(
            &CONTACT_BONES[..FOOT_CONTACTS],
            &["foot_l", "toe_l", "foot_r", "toe_r"]
        );
        // And the seven that are not feet are the sit's and the crawl's.
        assert_eq!(
            &CONTACT_BONES[FOOT_CONTACTS..],
            &[
                "pelvis",
                "middle_3_l",
                "middle_3_r",
                "shin_l",
                "shin_r",
                "thigh_l",
                "thigh_r"
            ]
        );
    }

    /// The toe-less 53-joint profile (`mocap_rig::Profile::Toeless`), which is the one shipped
    /// rig that lacks a contact bone. The two toe slots must behave the way a missing bone
    /// already behaved — `None`, observed as never in contact — and the other nine must
    /// resolve, including the five `RL-9` added and the two `RL-12` did.
    ///
    /// The body has to be built with the toe *segments* dropped as well: `Body::build` refuses
    /// a description naming a bone the rig does not have, so a toe-less body is a toe-less rig
    /// and a description to match. That is a property of the body builder, not of this layout.
    #[test]
    fn the_toe_slots_are_absent_on_the_toeless_profile_and_the_rest_resolve() {
        let mut desc = mocap_physics::BodyDesc::canonical();
        desc.segments
            .retain(|s| !s.bones.iter().any(|b| b.starts_with("toe_")));
        let body = Body::build(
            &mocap_rig::Rig::toeless(),
            &desc,
            &mocap_physics::Subject::default(),
        )
        .expect("a toe-less body");
        assert_eq!(body.rig.len(), 53);
        let links = contact_links(&body);
        for (i, name) in CONTACT_BONES.iter().enumerate() {
            if name.starts_with("toe_") {
                assert_eq!(links[i], None, "{name} is not on this rig");
            } else {
                assert!(links[i].is_some(), "{name} should be a link");
            }
        }

        // And an absent bone observes as "never in contact", which is what the four-slot
        // layout already did for a missing bone: every link of the body is touching, and the
        // toe slots are still zero.
        let l = ObsLayout::canonical(&body, WINDOW);
        let o = l.offsets();
        let contacts: Vec<ContactPoint> = (0..body.links.len())
            .map(|link| ContactPoint {
                link,
                position: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                force: 1.0,
                depth: 0.0,
            })
            .collect();
        let state = BodyState::rest(&body);
        let style = StyleParams::default();
        let ctx = canonical_context(&body, &state, &contacts, &[], &style);
        let mut out = vec![f32::NAN; l.len()];
        l.encode(&ctx, &mut out);
        let flags: Vec<f32> = out[o.contacts..o.contacts + CONTACTS].to_vec();
        for (i, name) in CONTACT_BONES.iter().enumerate() {
            let want = if name.starts_with("toe_") { 0.0 } else { 1.0 };
            assert_eq!(flags[i], want, "{name}");
        }
    }

    /// Four cleared foot flags are no longer a statement that the body is airborne: that is
    /// the whole of `RL-9`'s reason for existing.
    #[test]
    fn a_sit_and_a_crawl_are_grounded_rather_than_in_flight() {
        assert_eq!(support(&[false; CONTACTS]), Support::Flight);
        assert_eq!(support(&FEET_PLANTED), Support::Feet);
        assert_eq!(support(&[true; CONTACTS]), Support::Grounded);

        let slot = |name: &str| {
            CONTACT_BONES
                .iter()
                .position(|b| *b == name)
                .expect("a contact slot")
        };
        // A sit: the pelvis down, the feet off the floor. Under the four-slot layout this was
        // bit-for-bit a flight phase.
        let mut sit = [false; CONTACTS];
        sit[slot("pelvis")] = true;
        assert_eq!(support(&sit), Support::Grounded);
        assert_eq!(sit[..FOOT_CONTACTS], [false; FOOT_CONTACTS]);

        // A crawl: hands and knees, no foot.
        let mut crawl = [false; CONTACTS];
        for b in ["middle_3_l", "middle_3_r", "thigh_l", "thigh_r"] {
            crawl[slot(b)] = true;
        }
        assert_eq!(support(&crawl), Support::Grounded);
        assert_eq!(crawl[..FOOT_CONTACTS], [false; FOOT_CONTACTS]);
    }

    /// The invalidation mechanism: the hash is a hash of the layout's *meaning*, so it moves
    /// when a slot's meaning moves and not only when the width does.
    #[test]
    fn the_schema_hash_sees_a_reordering_a_width_check_cannot() {
        let body = Body::canonical();
        let l = ObsLayout::canonical(&body, WINDOW);
        let h = l.schema_hash();
        assert_ne!(h, 0, "zero is reserved for a checkpoint that carries none");
        // Deterministic, and a property of the layout rather than of a run.
        assert_eq!(h, ObsLayout::canonical(&body, WINDOW).schema_hash());

        // The same widths under a different meaning. `CONTACT_BONES` is a constant, so the
        // reordering is applied to a copy of exactly what the hash reads.
        let reordered = {
            let mut h = Fnv::new();
            h.bytes(&OBS_SCHEMA.to_le_bytes());
            for (name, width) in [
                ("rotations", 4 * l.joints),
                ("joint_velocity", 3 * l.joints),
                ("root", ROOT),
                ("contacts", CONTACTS),
                ("intent", l.window * l.intent_frame()),
                ("confidence", l.joints),
                ("style_s", 1),
                ("latent", l.latent_dims),
                ("phase", 1),
            ] {
                h.str(name);
                h.bytes(&(width as u64).to_le_bytes());
            }
            // `foot_r` and `foot_l` swapped: same width, a different observation.
            for bone in [
                "foot_r",
                "toe_l",
                "foot_l",
                "toe_r",
                "pelvis",
                "middle_3_l",
                "middle_3_r",
                "shin_l",
                "shin_r",
                "thigh_l",
                "thigh_r",
            ] {
                h.str(bone);
            }
            h.finish()
        };
        assert_ne!(h, reordered, "a reordered contact block hashes the same");

        // And it moves with every dimension of the layout, which is the easy half.
        let mut narrow = l;
        narrow.window = WINDOW - 1;
        assert_ne!(h, narrow.schema_hash());
        let mut unphased = l;
        unphased.phase = false;
        assert_ne!(h, unphased.schema_hash());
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
