//! Deformation layer (SPEC.md, "Deformation layer"): channels on top of the deform skeleton that
//! rigid bodies cannot produce. This module defines how channel values become bone scales,
//! rotations and root compensation; *computing* the values (from velocity, impacts and style)
//! is post-processing in mocap-retarget / mocap-style.
//!
//! Invariants: every channel is bounded by the rig file, and all channels at 0 (as at `s = 0`)
//! leave the pose exactly unchanged.

use crate::kinematics::{WorldPose, fk};
use crate::rig::{ChannelKind, Rig};
use mocap_core::math::{Quat, Vec3, add, scale, sub};
use mocap_core::pose::Pose;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

const X: Vec3 = [1.0, 0.0, 0.0];
const Z: Vec3 = [0.0, 0.0, 1.0];

/// The bundled Canonical Rig, built once per process.
///
/// The deformation channels name *canonical* bones, so resolving one onto another rig needs the
/// canonical rig to say which bone a channel means ([`channel_joints`]). Built once because
/// `bone_scales` runs per frame.
fn canonical_rig() -> &'static Rig {
    static CANONICAL: OnceLock<Rig> = OnceLock::new();
    CANONICAL.get_or_init(Rig::canonical)
}

/// Which joint of `rig` each bone the channels name is, or nothing for a bone `rig` does not
/// carry.
///
/// **Why this exists.** A channel's `bones` are canonical bone names, because the canonical rig
/// owns the deformation layer and a target carries its channels unchanged — while the target's
/// own bones may have been dropped, inserted and *renamed* by the character
/// (`mocap_retarget::target::build` does all three, and `mocap-io`'s glTF writer hands this
/// module the target rig). The name a channel spells and the names the rig answers to are
/// therefore two vocabularies, and only this says which bone of *this* rig a channel means.
/// Before `RIG-9` made the name index live, `Rig::idx` answered a renamed target with the
/// *canonical* index and the scale was written onto whatever bone had moved into it: the panic
/// `RIG-9` turned that into is what found this.
///
/// **The rule, in order.** The bone's **baseline** (Rigify meta-rig) names first, which is the
/// canonical bone's identity rather than its spelling: a rename rewrites `Joint::name` and
/// nothing else, a drop clones the joints it keeps, and an inserted bone carries no baseline at
/// all, so a derived target still names its canonical bones here. Then the canonical spelling,
/// for a rig that carries no baseline data — an armature imported from outside this crate
/// ([`Rig::from_armature`], `IO-6`), which claims no identity on purpose — and for a channel on
/// a bone the canonical rig does not have at all, which can only be meant by name. An imported
/// rig declares no channels, so that branch is reachable only for one *given* channels after
/// import. Then nothing: the bone is absent and the channel writes nothing
/// for it — see [`bone_scales`].
///
/// Identity before spelling, which is the other way round from `mocap-io`'s `bind_joint`
/// (`IO-5`): there a miss costs a 1 mm triangle's bind, here it deforms the character, so the
/// key that cannot be fooled by a character reusing a canonical spelling for another bone goes
/// first. The **lowest** index wins a tie, as `Rig::reindex` does.
///
/// Resolving by bone *group* was the other candidate and is too coarse to address a channel:
/// `Group::Arm` is both arms (`stretch_arm_l` and `stretch_arm_r` are one group), it holds
/// bones no channel drives (`pelvis` is `Torso`, `clavicle_l` is `Arm`), and the limb channels
/// mean a specific chain. `RIG-4`'s per-group ranges are a *bound* on what a channel may ask
/// for, not an addressing scheme.
fn channel_joints<'a>(rig: &'a Rig) -> BTreeMap<&'a str, usize> {
    let canonical = canonical_rig();
    let mut by_baseline: BTreeMap<&[String], &'static str> = BTreeMap::new();
    for j in &canonical.joints {
        if !j.baseline.is_empty() {
            by_baseline.entry(j.baseline.as_slice()).or_insert(&j.name);
        }
    }
    let mut out: BTreeMap<&'a str, usize> = BTreeMap::new();
    for (i, j) in rig.joints.iter().enumerate() {
        if let Some(c) = by_baseline.get(j.baseline.as_slice()) {
            out.entry(c).or_insert(i);
        }
    }
    for j in &canonical.joints {
        if let Some(i) = rig.index(&j.name) {
            out.entry(&j.name).or_insert(i);
        }
    }
    for b in rig.channels.iter().flat_map(|c| &c.bones) {
        if canonical.index(b).is_none()
            && let Some(i) = rig.index(b)
        {
            out.entry(b).or_insert(i);
        }
    }
    out
}

/// What a target's declared deformation channels amount to, against the canonical rig's ranges
/// and shape names (SPEC.md, "Deformation layer").
///
/// This is the rig-side half of the conformance report's channel check: the canonical rig owns
/// the ranges, so it owns the comparison. `mocap_retarget::conformance` fills `Report::channels`
/// from `target.channels` and is where this report is meant to be folded in.
///
/// Note what cannot appear here from a *file*: a channel wider than the bone group it drives
/// allows, because [`Rig::from_toml`] refuses such a description outright, and target rigs load
/// through the same loader as the canonical one. `out_of_range` is the tighter comparison, per
/// channel rather than per group, so it is reachable only by a hand-built [`Rig`]. A target that is narrower, or that declares
/// fewer channels, is conformant; those are the two things a character is free to do.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChannelSupport {
    /// Canonical channels the target declares, with its own range inside the canonical one.
    pub supported: Vec<String>,
    /// Canonical channels the target does not declare. Not a fault: they are ignored.
    pub unsupported: Vec<String>,
    /// Channels the target declares that the canonical rig does not define, so nothing would
    /// ever compute them. A fault: the character is waiting for a channel that cannot arrive.
    pub unknown: Vec<String>,
    /// `(channel, target range)` where the target asks for more than the canonical range. A
    /// fault, and one only a hand-built `Rig` can reach.
    pub out_of_range: Vec<(String, [f32; 2])>,
    /// Shape channels the target declares whose name is not in the canonical shape-name list:
    /// a morph target nothing would ever write to. The other direction is not a fault and
    /// shows up in `unsupported`, because the canonical list *is* the canonical shape
    /// channels.
    pub shape_mismatch: Vec<String>,
}

impl ChannelSupport {
    /// Is the target's declaration usable: nothing unknown, nothing out of range?
    pub fn is_conformant(&self) -> bool {
        self.unknown.is_empty() && self.out_of_range.is_empty() && self.shape_mismatch.is_empty()
    }

    /// Every fault, one per line, naming the channels. Empty when there is nothing to say:
    /// an unsupported channel is not a warning, so a target that declares none says nothing.
    pub fn describe(&self) -> String {
        let mut s = String::new();
        if !self.unknown.is_empty() {
            let _ = writeln!(s, "unknown channels: {}", self.unknown.join(", "));
        }
        for (name, r) in &self.out_of_range {
            let _ = writeln!(
                s,
                "channel {name}: range [{}, {}] is wider than the canonical one",
                r[0], r[1]
            );
        }
        if !self.shape_mismatch.is_empty() {
            let _ = writeln!(
                s,
                "deformation shapes not in the rig's shape list: {}",
                self.shape_mismatch.join(", ")
            );
        }
        s
    }
}

/// Check `target`'s declared deformation channels against `canonical`'s ranges and shape names.
pub fn channel_support(canonical: &Rig, target: &Rig) -> ChannelSupport {
    let mut out = ChannelSupport::default();
    for c in &target.channels {
        match canonical.channel(&c.name) {
            None => out.unknown.push(c.name.clone()),
            Some(k) => {
                if c.min < k.min || c.max > k.max {
                    out.out_of_range.push((c.name.clone(), [c.min, c.max]));
                } else {
                    out.supported.push(c.name.clone());
                }
                if c.kind == ChannelKind::Shape && !canonical.deformation.shapes.contains(&c.name) {
                    out.shape_mismatch.push(c.name.clone());
                }
            }
        }
    }
    out.unsupported = canonical
        .channels
        .iter()
        .filter(|c| target.channel(&c.name).is_none())
        .map(|c| c.name.clone())
        .collect();
    out
}

/// Clamp every channel to its range and drop unknown ones.
pub fn clamp_channels(rig: &Rig, pose: &mut Pose) {
    pose.channels.retain(|k, _| rig.channel(k).is_some());
    for (k, v) in pose.channels.iter_mut() {
        let c = rig.channel(k).expect("retained above");
        *v = v.clamp(c.min, c.max);
    }
}

/// Scale all channels by the style temperature `s` in `[0, 1]` (exactly zero at `s = 0`).
pub fn scale_channels(pose: &mut Pose, s: f32) {
    for v in pose.channels.values_mut() {
        *v *= s.clamp(0.0, 1.0);
    }
}

/// Per-joint bone-local scale `(x, y, z)`, Y along the bone, from axial and limb channels.
/// Axial: `y = 1 + v`, `x = z = 1 / sqrt(1 + v)` (volume preserving). Limb: `y *= 1 + v` on each
/// segment of the chain (the chain length factor distributed over its segments).
///
/// The scales are for `rig` — the rig the caller writes them to, which is the *target* rig in
/// `mocap-io`'s glTF writer — so each channel's bones are resolved against it by
/// [`channel_joints`] and not by canonical name. A bone the rig does not carry (a dropped
/// optional bone such as `upper_chest`, or a character this crate cannot identify) takes **no
/// scale**: the channel's other bones still take theirs, and nothing is written onto a bone
/// that is not the one the channel means. An absent bone's scale is deliberately *not* folded
/// onto its parent the way its rotation would be (`Rig::folded`): a scale on an ancestor scales
/// every bone under it, which is the wrong bones rather than a near-enough one. Both the axial
/// and the limb factor are per bone, so a shorter chain still scales the bones it has by the
/// factor the channel asked for.
pub fn bone_scales(rig: &Rig, pose: &Pose) -> Vec<Vec3> {
    let mut s = vec![[1.0f32; 3]; rig.len()];
    let bones = channel_joints(rig);
    for c in &rig.channels {
        let v = pose
            .channels
            .get(&c.name)
            .copied()
            .unwrap_or(0.0)
            .clamp(c.min, c.max);
        if v == 0.0 {
            continue;
        }
        for b in &c.bones {
            let Some(j) = bones.get(b.as_str()).copied() else {
                continue;
            };
            match c.kind {
                ChannelKind::Axial => {
                    let sa = 1.0 + v;
                    let sp = 1.0 / sa.sqrt();
                    s[j] = [s[j][0] * sp, s[j][1] * sa, s[j][2] * sp];
                }
                ChannelKind::Limb => s[j][1] *= 1.0 + v,
                _ => {}
            }
        }
    }
    s
}

/// Fold the spine-curve channels into rotations: the total forward (about local X, flexion)
/// and lateral (about local Z) bend is distributed evenly over the chain.
///
/// The chain is resolved against `rig` ([`channel_joints`]), and the bend is distributed over
/// the bones `rig` actually carries, so a character without an `upper_chest` bends by the angle
/// the channel asked for over three bones instead of four. Unlike a scale, a rotation *is* the
/// thing the optional-bone rule folds into the parent, so keeping the total is the faithful
/// reading of "total bend distributed over the chain".
pub fn apply_spine_curve(rig: &Rig, pose: &mut Pose) {
    let bones = channel_joints(rig);
    for c in rig
        .channels
        .iter()
        .filter(|c| c.kind == ChannelKind::SpineCurve)
    {
        let v = pose
            .channels
            .get(&c.name)
            .copied()
            .unwrap_or(0.0)
            .clamp(c.min, c.max);
        let chain: Vec<usize> = c
            .bones
            .iter()
            .filter_map(|b| bones.get(b.as_str()).copied())
            .collect();
        if v == 0.0 || chain.is_empty() {
            continue;
        }
        let axis = if c.name.ends_with("lateral") { Z } else { X };
        let per = Quat::from_axis_angle(axis, v / chain.len() as f32);
        for j in chain {
            pose.rotations[j] = (pose.rotations[j] * per).normalized();
        }
    }
}

/// FK with bone scales: a child's head offset is scaled in its parent's bone frame, and each
/// bone's length by its own Y scale.
pub fn fk_scaled(rig: &Rig, pose: &Pose, scales: &[Vec3]) -> WorldPose {
    let mut w = fk(rig, pose);
    for (i, j) in rig.joints.iter().enumerate() {
        if let Some(p) = j.parent {
            let s = scales[p];
            let o = j.rest_offset;
            let scaled = [o[0] * s[0], o[1] * s[1], o[2] * s[2]];
            let wp = w.rotations[p];
            w.heads[i] = add(w.heads[p], wp.rotate(scaled));
        }
    }
    w
}

/// What a squash keeps fixed (SPEC.md, "Squash pivot").
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pivot {
    /// A world contact point (e.g. a locked foot), given as a joint and a local point.
    Contact {
        joint: usize,
        local: Vec3,
    },
    Pelvis,
    Head,
}

/// Root translation that keeps the pivot where it is without scales, once scales are applied.
pub fn pivot_compensation(rig: &Rig, pose: &Pose, scales: &[Vec3], pivot: Pivot) -> Vec3 {
    let plain = fk(rig, pose);
    let scaled = fk_scaled(rig, pose, scales);
    let (before, after) = match pivot {
        Pivot::Contact { joint, local } => {
            let s = scales[joint];
            let l = [local[0] * s[0], local[1] * s[1], local[2] * s[2]];
            (plain.point(joint, local), scaled.point(joint, l))
        }
        Pivot::Pelvis => (plain.heads[0], scaled.heads[0]),
        Pivot::Head => {
            let h = rig.idx("head");
            (plain.heads[h], scaled.heads[h])
        }
    };
    sub(before, after)
}

/// Smear vector from the root velocity (m/s), scaled by `gain` and bounded to the rig's range.
pub fn smear_from_velocity(rig: &Rig, velocity: Vec3, gain: f32) -> [(String, f32); 3] {
    let v = scale(velocity, gain);
    ["smear_x", "smear_y", "smear_z"]
        .iter()
        .zip(v)
        .map(|(n, x)| {
            let c = rig.channel(n);
            let x = c.map_or(x, |c| x.clamp(c.min, c.max));
            (n.to_string(), x)
        })
        .collect::<Vec<_>>()
        .try_into()
        .expect("three components")
}

/// Overlap (follow-through): spring-damper rotation offsets that lag behind the motion of the
/// chain's parent, per the rig's overlap chains. Causal; one state per performer.
#[derive(Clone, Debug, Default)]
pub struct OverlapState {
    /// Per chain: offset rotation vector and its angular velocity, plus the parent's previous
    /// world rotation.
    chains: Vec<(Vec3, Vec3, Option<Quat>)>,
}

impl OverlapState {
    /// Advance by `dt` and apply the offsets (scaled by `amount`, 0 = off) to `pose`.
    pub fn step(&mut self, rig: &Rig, pose: &mut Pose, dt: f32, amount: f32) {
        if self.chains.len() != rig.overlap.len() {
            self.chains = vec![([0.0; 3], [0.0; 3], None); rig.overlap.len()];
        }
        if dt <= 0.0 {
            return;
        }
        let w = fk(rig, pose);
        for (o, state) in rig.overlap.iter().zip(self.chains.iter_mut()) {
            let first = rig.idx(&o.chain[0]);
            let parent_world = rig.joints[first]
                .parent
                .map_or(w.rotations[0], |p| w.rotations[p]);
            // The parent's angular velocity drives the lagging offset (opposite direction).
            let omega = match state.2 {
                Some(prev) => scale(
                    (parent_world * prev.inverse())
                        .canonical()
                        .to_rotation_vector(),
                    1.0 / dt,
                ),
                None => [0.0; 3],
            };
            state.2 = Some(parent_world);
            let (x, v) = (state.0, state.1);
            // x'' = -k x - c x' - omega' (drag): semi-implicit Euler, impulse from the parent's motion.
            let acc = sub(scale(x, -o.stiffness), scale(v, o.damping));
            let v = add(
                add(v, scale(acc, dt)),
                scale(omega, -1.0 / o.chain.len() as f32 * 0.5),
            );
            let x = add(x, scale(v, dt));
            state.0 = x;
            state.1 = v;
            if amount == 0.0 {
                continue;
            }
            let per = scale(x, amount / o.chain.len() as f32);
            for b in &o.chain {
                let j = rig.idx(b);
                // World-space offset expressed in the joint's local frame.
                let local = w.rotations[j].inverse().rotate(per);
                pose.rotations[j] = rig.joints[j]
                    .hard
                    .clamp((pose.rotations[j] * Quat::from_rotation_vector(local)).normalized());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kinematics::rest_pose;
    use mocap_core::math::distance;

    /// A rig shaped like `mocap-cli`'s foreign character: `upper_chest` dropped — which shifts
    /// every index after it — and every bone renamed, with the name index repaired the way
    /// `mocap_retarget::target::build` does (`RIG-9`). The rest of the rig (groups, baselines,
    /// channels) is untouched, which is what a derivation leaves behind.
    fn foreign(rig: &Rig) -> Rig {
        let (drop, chest) = (rig.idx("upper_chest"), rig.idx("chest"));
        let shift = |k: usize| if k < drop { k } else { k - 1 };
        let mut out = rig.clone();
        out.joints.remove(drop);
        for j in out.joints.iter_mut() {
            j.parent = j
                .parent
                .map(|p| if p == drop { shift(chest) } else { shift(p) });
            j.children.clear();
            j.mirror = shift(j.mirror);
            j.name = format!("char:{}", j.name);
        }
        for i in 0..out.joints.len() {
            if let Some(p) = out.joints[i].parent {
                out.joints[p].children.push(i);
            }
        }
        out.system.clear();
        out.markers.clear();
        out.reindex();
        out
    }

    /// The channels name canonical bones and `bone_scales` writes onto the rig it is
    /// handed, which in the glTF writer is the *target* rig. A character that renamed its bones
    /// must get its scales on the bones the channel means.
    ///
    /// This is the test that should have existed. Before `RIG-9` the stale name index answered
    /// `idx("spine")` with the canonical index and the scale was written onto whatever bone had
    /// moved into it — on this rig, `upper_chest`'s canonical index holds `neck` — so the
    /// assertions below would have failed; after `RIG-9` and before this fix, `idx` panicked on
    /// the same lookup, which is how the wrong-bone write was finally found.
    #[test]
    fn a_renamed_target_takes_its_scales_on_the_bones_the_channel_means() {
        let canonical = Rig::canonical();
        let target = foreign(&canonical);
        assert_eq!(target.len(), canonical.len() - 1);
        for n in ["spine", "chest", "upper_chest", "neck", "upper_arm_l"] {
            assert!(target.index(n).is_none(), "the target spells no bone '{n}'");
        }
        let joint = |n: &str| target.index(&format!("char:{n}")).expect("renamed bone");

        let mut p = rest_pose(&target);
        p.channels.insert("stretch_torso".into(), 0.4);
        p.channels.insert("limb_arm_l".into(), 0.2);
        let s = bone_scales(&target, &p);

        // The torso channel drives `spine`, `chest` and the absent `upper_chest`; the arm's
        // limb channel drives the left arm chain. Everything else is exactly unscaled, which is
        // what a wrong-bone write would break.
        let want: BTreeMap<usize, f32> = [
            (joint("spine"), 1.4),
            (joint("chest"), 1.4),
            (joint("upper_arm_l"), 1.2),
            (joint("forearm_l"), 1.2),
        ]
        .into_iter()
        .collect();
        for (i, v) in s.iter().enumerate() {
            match want.get(&i) {
                Some(y) => assert!((v[1] - y).abs() < 1e-6, "{} {v:?}", target.joints[i].name),
                None => assert_eq!(*v, [1.0; 3], "{} took a scale", target.joints[i].name),
            }
        }
        // Named for the record: the bone that now sits at the canonical `upper_chest` index is
        // `neck`, and the dropped bone's scale must not have landed on it (nor on its parent).
        assert_eq!(joint("neck"), canonical.idx("upper_chest"));
        assert_eq!(s[joint("neck")], [1.0; 3]);
    }

    /// The other half: a target that *dropped* optional bones. An absent bone takes
    /// no scale at all — the channel's remaining bones take theirs — and nothing panics, for the
    /// shipped toe-less profile (`RIG-5`) as well as for a dropped `upper_chest`.
    ///
    /// A spine-curve channel is the one exception to "the absent bone's share is dropped": a
    /// rotation is what the optional-bone rule folds into the parent, so the total bend the
    /// channel asked for is distributed over the bones the rig has.
    #[test]
    fn an_absent_bone_takes_no_scale_and_the_bend_keeps_its_total() {
        let canonical = Rig::canonical();
        let toeless = Rig::toeless();
        let mut p = rest_pose(&toeless);
        p.channels.insert("stretch_foot_l".into(), 0.3);
        let s = bone_scales(&toeless, &p);
        assert!((s[toeless.idx("foot_l")][1] - 1.3).abs() < 1e-6);
        assert_eq!(s.len(), toeless.len());
        for (i, v) in s.iter().enumerate() {
            assert!(i == toeless.idx("foot_l") || *v == [1.0; 3]);
        }

        // A dropped `upper_chest`, with the names renamed too: two of the three torso bones
        // take the scale and the third's share is simply not written.
        let target = foreign(&canonical);
        let joint = |n: &str| target.index(&format!("char:{n}")).expect("renamed bone");
        let mut p = rest_pose(&target);
        p.channels.insert("stretch_torso".into(), 0.4);
        let scaled = bone_scales(&target, &p)
            .iter()
            .filter(|v| **v != [1.0; 3])
            .count();
        assert_eq!(scaled, 2, "only the torso bones the target carries");

        // The spine curve runs over the chain the target has: `spine`, `chest`, `neck`, and the
        // total is the 0.6 rad the channel asked for.
        let mut p = rest_pose(&target);
        p.channels.insert("spine_bend_forward".into(), 0.6);
        apply_spine_curve(&target, &mut p);
        let bent: Vec<f32> = p
            .rotations
            .iter()
            .map(|r| r.angle_to(Quat::IDENTITY))
            .collect();
        for n in ["spine", "chest", "neck"] {
            assert!(
                (bent[joint(n)] - 0.2).abs() < 1e-5,
                "{n}: {}",
                bent[joint(n)]
            );
        }
        assert!((bent.iter().sum::<f32>() - 0.6).abs() < 1e-5, "{bent:?}");
    }

    /// `RIG-4`, target side: a character that declares the canonical channels is supported, a
    /// narrower range is its own business, and the two things that are faults are named.
    ///
    /// The toe-less profile is here too (`RIG-5`): it carries the canonical deformation layer
    /// unchanged, so the report has nothing to warn about.
    #[test]
    fn a_target_is_checked_against_the_canonical_channel_ranges() {
        let rig = Rig::canonical();
        let full = channel_support(&rig, &rig);
        assert!(full.is_conformant());
        assert_eq!(full.supported.len(), rig.channels.len());
        assert!(full.unsupported.is_empty());
        assert_eq!(
            full.describe(),
            "",
            "the identity target warns about nothing"
        );

        // A toe-less target is accepted with no spurious warnings.
        let toeless = channel_support(&rig, &Rig::toeless());
        assert_eq!(toeless, full);

        // A character that supports two channels, one of them narrowed, is conformant and the
        // seven it does not support are listed without being faults.
        let mut thin = rig.clone();
        thin.channels
            .retain(|c| c.name.starts_with("stretch_torso") || c.name == "body_squash");
        thin.channels[0].max = 0.1;
        let r = channel_support(&rig, &thin);
        assert!(r.is_conformant(), "{}", r.describe());
        assert_eq!(r.supported, ["stretch_torso", "body_squash"]);
        assert_eq!(r.unsupported.len(), rig.channels.len() - 2);
        assert_eq!(r.describe(), "");

        // Wider than the canonical range, and a channel nothing computes: both faults, both
        // named. A rig description cannot reach the first (the loader refuses it), so this is
        // the hand-built case.
        let mut bad = rig.clone();
        bad.channels[0].max = 0.9;
        bad.channels.push(crate::rig::Channel {
            name: "tail_wag".into(),
            kind: ChannelKind::Shape,
            bones: vec![],
            min: 0.0,
            max: 1.0,
        });
        let r = channel_support(&rig, &bad);
        assert!(!r.is_conformant());
        assert_eq!(
            r.out_of_range,
            [(rig.channels[0].name.clone(), [-0.3, 0.9])]
        );
        assert_eq!(r.unknown, ["tail_wag"]);
        let d = r.describe();
        assert!(
            d.contains("tail_wag") && d.contains(&rig.channels[0].name),
            "{d}"
        );

        // A shape channel whose name is not in the rig's shape list is a mismatch: the
        // character would carry a morph target nothing ever writes to.
        let mut shape = rig.clone();
        let i = shape
            .channels
            .iter()
            .position(|c| c.name == "body_squash")
            .unwrap();
        shape.channels[i].name = "stretch_torso".into();
        let r = channel_support(&rig, &shape);
        assert_eq!(r.shape_mismatch, ["stretch_torso"]);
        assert!(!r.is_conformant());
    }

    /// The `s = 0` invariant, asserted bitwise and for a pose that carries no channel entries
    /// at all (not just entries that happen to be zero).
    #[test]
    fn a_pose_without_channels_is_left_exactly_unchanged() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        assert!(p.channels.is_empty());
        let before = p.clone();
        clamp_channels(&rig, &mut p);
        assert_eq!(p, before);
        scale_channels(&mut p, 1.0);
        assert_eq!(p, before);
        apply_spine_curve(&rig, &mut p);
        assert_eq!(p, before);
        let s = bone_scales(&rig, &p);
        assert!(s.iter().all(|v| *v == [1.0; 3]));
        // Unit scales are bit-identical to plain FK, and need no pivot compensation.
        assert_eq!(fk_scaled(&rig, &p, &s), fk(&rig, &p));
        for pivot in [
            Pivot::Pelvis,
            Pivot::Head,
            Pivot::Contact {
                joint: rig.idx("foot_l"),
                local: [0.01, 0.02, 0.03],
            },
        ] {
            assert_eq!(
                pivot_compensation(&rig, &p, &s, pivot),
                [0.0; 3],
                "{pivot:?}"
            );
        }
    }

    /// Every pivot choice keeps its own point fixed once the compensation is applied.
    #[test]
    fn pivot_compensation_keeps_each_pivot_choice_fixed() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_torso".into(), 0.25);
        p.channels.insert("stretch_leg_l".into(), -0.2);
        p.channels.insert("stretch_leg_r".into(), -0.2);
        clamp_channels(&rig, &mut p);
        let s = bone_scales(&rig, &p);
        let plain = fk(&rig, &p);
        let head = rig.idx("head");
        let foot = rig.idx("foot_r");
        let local = [0.0, 0.0, 0.05];
        for pivot in [
            Pivot::Pelvis,
            Pivot::Head,
            Pivot::Contact { joint: foot, local },
        ] {
            let comp = pivot_compensation(&rig, &p, &s, pivot);
            let mut q = p.clone();
            q.root_position = add(q.root_position, comp);
            let scaled = fk_scaled(&rig, &q, &s);
            let (before, after) = match pivot {
                Pivot::Pelvis => (plain.heads[0], scaled.heads[0]),
                Pivot::Head => (plain.heads[head], scaled.heads[head]),
                Pivot::Contact { joint, local } => {
                    let sj = s[joint];
                    (
                        plain.point(joint, local),
                        scaled.point(
                            joint,
                            [local[0] * sj[0], local[1] * sj[1], local[2] * sj[2]],
                        ),
                    )
                }
            };
            assert!(distance(before, after) < 1e-4, "{pivot:?}: {comp:?}");
        }
        // The pelvis pivot is the degenerate one: the root is the thing being moved.
        assert_eq!(pivot_compensation(&rig, &p, &s, Pivot::Pelvis), [0.0; 3]);
    }

    #[test]
    fn a_non_positive_dt_leaves_the_pose_and_the_overlap_state_unchanged() {
        let rig = Rig::canonical();
        let mut o = OverlapState::default();
        let mut p = rest_pose(&rig);
        p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], 0.6);
        let before = p.clone();
        for dt in [0.0, -1.0 / 60.0] {
            o.step(&rig, &mut p, dt, 1.0);
            assert_eq!(p, before, "dt {dt}");
        }
        // The state is still cold, so the first real step sees no parent velocity and the
        // pose comes through untouched.
        o.step(&rig, &mut p, 1.0 / 60.0, 1.0);
        assert_eq!(p, before);
    }

    #[test]
    fn overlap_offsets_decay_once_the_parent_stops() {
        let rig = Rig::canonical();
        let mut o = OverlapState::default();
        let head = rig.idx("head");
        let drive = |o: &mut OverlapState, i: usize| {
            let mut p = rest_pose(&rig);
            let yaw = (i as f32 / 15.0).min(1.0) * 0.8;
            p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], yaw);
            let before = p.rotations[head];
            o.step(&rig, &mut p, 1.0 / 60.0, 1.0);
            p.rotations[head].angle_to(before)
        };
        // Turn for a quarter second, then hold still and watch the lag come back to zero.
        let mut lags = vec![];
        for i in 0..180 {
            let lag = drive(&mut o, i);
            if i >= 15 {
                lags.push(lag);
            }
        }
        let peak = lags[0];
        assert!(peak > 0.01, "no follow-through to decay ({peak})");
        // The spring is underdamped, so the lag crosses zero once and rebounds before it
        // settles; what has to hold is that the *envelope* shrinks window after window.
        let window = |a: usize, b: usize| lags[a..b].iter().cloned().fold(0.0f32, f32::max);
        let env: Vec<f32> = [(0, 8), (8, 18), (18, 30), (30, 60), (60, 165)]
            .iter()
            .map(|&(a, b)| window(a, b))
            .collect();
        for w in env.windows(2) {
            assert!(w[0] > w[1], "envelope did not shrink: {env:?}");
        }
        assert!(env[4] < 0.01 * env[0], "did not decay: {env:?}");
        assert!(lags.last().copied().unwrap() < 1e-3);
    }

    /// `amount` scales the applied offset linearly and 0 applies none, while the spring state
    /// advances the same way regardless.
    #[test]
    fn the_overlap_amount_scales_the_offset_linearly() {
        let rig = Rig::canonical();
        let head = rig.idx("head");
        let run = |amount: f32| {
            let mut o = OverlapState::default();
            let mut peak = 0.0f32;
            for i in 0..60 {
                let mut p = rest_pose(&rig);
                p.rotations[0] =
                    Quat::from_axis_angle([0.0, 1.0, 0.0], (i as f32 / 15.0).min(1.0) * 0.8);
                let before = p.rotations[head];
                o.step(&rig, &mut p, 1.0 / 60.0, amount);
                peak = peak.max(p.rotations[head].angle_to(before));
            }
            peak
        };
        let full = run(1.0);
        let half = run(0.5);
        assert!(full > 0.01, "no follow-through ({full})");
        assert_eq!(run(0.0), 0.0, "amount 0 must apply nothing");
        assert!(
            (half / full - 0.5).abs() < 0.05,
            "not linear in amount: {half} vs {full}"
        );
    }

    #[test]
    fn zero_channels_are_identity() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        for c in &rig.channels {
            p.channels.insert(c.name.clone(), 0.0);
        }
        let before = p.clone();
        apply_spine_curve(&rig, &mut p);
        assert_eq!(p, before);
        assert!(bone_scales(&rig, &p).iter().all(|s| *s == [1.0; 3]));
        let mut o = OverlapState::default();
        o.step(&rig, &mut p, 1.0 / 60.0, 0.0);
        assert_eq!(p, before);
    }

    #[test]
    fn style_temperature_zero_zeroes_every_channel() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_torso".into(), 0.3);
        p.channels.insert("unknown".into(), 5.0);
        clamp_channels(&rig, &mut p);
        assert!(!p.channels.contains_key("unknown"));
        scale_channels(&mut p, 0.0);
        assert!(p.channels.values().all(|v| *v == 0.0));
    }

    #[test]
    fn axial_stretch_preserves_volume_and_is_bounded() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_head".into(), 10.0);
        clamp_channels(&rig, &mut p);
        let s = bone_scales(&rig, &p)[rig.idx("head")];
        assert!((s[0] * s[1] * s[2] - 1.0).abs() < 1e-5);
        assert!((s[1] - 1.4).abs() < 1e-5);
    }

    #[test]
    fn limb_stretch_extends_reach() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("limb_arm_l".into(), 0.2);
        let s = bone_scales(&rig, &p);
        let w = fk_scaled(&rig, &p, &s);
        let (sh, hand) = (rig.idx("upper_arm_l"), rig.idx("hand_l"));
        let w0 = fk(&rig, &p);
        let ratio = distance(w.heads[sh], w.heads[hand]) / distance(w0.heads[sh], w0.heads[hand]);
        assert!((ratio - 1.2).abs() < 0.02, "{ratio}");
    }

    #[test]
    fn spine_curve_bends_forward() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        let head = rig.idx("head");
        let z0 = fk(&rig, &p).heads[head][2];
        p.channels.insert("spine_bend_forward".into(), 0.5);
        apply_spine_curve(&rig, &mut p);
        assert!(fk(&rig, &p).heads[head][2] > z0 + 0.05);
    }

    #[test]
    fn squash_pivot_keeps_the_foot_planted() {
        let rig = Rig::canonical();
        let mut p = rest_pose(&rig);
        p.channels.insert("stretch_leg_l".into(), -0.3);
        p.channels.insert("stretch_leg_r".into(), -0.3);
        let s = bone_scales(&rig, &p);
        let foot = rig.idx("foot_l");
        let comp = pivot_compensation(
            &rig,
            &p,
            &s,
            Pivot::Contact {
                joint: foot,
                local: [0.0; 3],
            },
        );
        assert!(
            comp[1] < -0.1,
            "body must drop when the legs squash: {comp:?}"
        );
        let mut q = p.clone();
        q.root_position = add(q.root_position, comp);
        let before = fk(&rig, &p).heads[foot];
        let after = fk_scaled(&rig, &q, &s).heads[foot];
        assert!(distance(before, after) < 1e-4);
    }

    #[test]
    fn overlap_lags_then_settles() {
        let rig = Rig::canonical();
        let mut o = OverlapState::default();
        let mut peak = 0.0f32;
        let head = rig.idx("head");
        for i in 0..240 {
            let mut p = rest_pose(&rig);
            // Turn the torso quickly for a quarter second, then hold.
            let yaw = (i as f32 / 15.0).min(1.0) * 0.8;
            p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], yaw);
            let before = p.rotations[head];
            o.step(&rig, &mut p, 1.0 / 60.0, 1.0);
            let lag = p.rotations[head].angle_to(before);
            peak = peak.max(lag);
            if i == 239 {
                assert!(lag < 1e-3, "overlap must settle, still {lag}");
            }
        }
        assert!(peak > 0.01, "no follow-through ({peak})");
    }
}
