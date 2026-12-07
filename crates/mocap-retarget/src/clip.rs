//! Keyframe reduction and layer separation for the Blender writer (SPEC.md, "Animation
//! post-processing" and "Export").
//!
//! A retargeted take is a dense sample: one [`PoseFrame`] per source frame, every curve keyed
//! on every frame. Blender wants the opposite - as few keys as the motion actually needs, in
//! separate layers (actions) for body, hands, face and deformation, so an animator can replace
//! one without touching the others. This module is the bridge, and it is only ever asked two
//! questions:
//!
//! - **What are the curves?** [`Clip::curves`] enumerates them: the root translation, one
//!   rotation per bone, one weight per face shape, one value per deformation channel the clip
//!   uses. [`Clip::layers`] assigns each to exactly one [`Layer`]. The assignment is a
//!   *partition*: no curve is in two layers and none is dropped, which is the only property
//!   that makes "replace the hands layer" safe.
//! - **Which frames have to be keyed?** [`reduce`] answers per curve, measuring against the
//!   interpolation the player will actually use (lerp for positions and weights, slerp for
//!   rotations), so a dropped frame is one the player reconstructs within tolerance by
//!   definition rather than by hope. The first and last frames are always keys.
//!
//! [`Curve`] and [`ReduceOptions`] themselves live in [`mocap_core::clip`] and are re-exported
//! here, because [`mocap_core::protocol`]'s `Command::Bake` and `Event::BakeKeys` have to name
//! them and the protocol may not depend on this crate. The *algorithm* did not move: `reduce`,
//! `settle`, [`Reduced`] and the layer partition are still here, and the properties the move
//! could have broken are re-asserted below: the fixed point on the re-exported options, and
//! [`angle`]'s f64 accumulation, which is the thing a tolerance of 1e-3 rad depends on.
//!
//! The reduction is a fixed point, which is the sense in which it is idempotent: [`reduce`]
//! fits forward greedily and then *settles* the result ([`settle`]) so that no key is redundant
//! and no frame is missing one, so [`Reduced::again`] (the operator applied to its own output)
//! returns it unchanged. Re-reducing the *reconstruction* is a different question with a
//! different answer, because the reconstruction is smoother than the take; the tests measure
//! that too, so the distinction cannot quietly rot.

pub use mocap_core::clip::{Curve, ReduceOptions};

use mocap_core::math::{Quat, Vec3, distance, lerp};
use mocap_core::pose::{Pose, PoseFrame};
use mocap_rig::rig::{Group, Rig};
use std::collections::{BTreeMap, BTreeSet};

/// One animation layer. The Blender writer emits one action per layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Layer {
    /// Root translation and every bone that is not a finger or a face bone.
    Body,
    /// The wrist and the five digits of each hand.
    Hands,
    /// Face shape-key weights and the face bones (jaw, eyes).
    Face,
    /// The deformation-layer channels (squash, stretch, spine curve, smear, shapes).
    Deformation,
}

impl Layer {
    pub const ALL: [Layer; 4] = [Layer::Body, Layer::Hands, Layer::Face, Layer::Deformation];

    pub fn name(&self) -> &'static str {
        match self {
            Layer::Body => "body",
            Layer::Hands => "hands",
            Layer::Face => "face",
            Layer::Deformation => "deformation",
        }
    }
}

/// The value of a curve on one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sample {
    Position(Vec3),
    Rotation(Quat),
    Scalar(f32),
}

impl Sample {
    /// Interpolate as the player will: lerp for positions and scalars, slerp for rotations.
    ///
    /// Mismatched kinds cannot arise from one curve, so they hold the left-hand value.
    pub fn interpolate(self, other: Sample, t: f32) -> Sample {
        match (self, other) {
            (Sample::Position(a), Sample::Position(b)) => Sample::Position(lerp(a, b, t)),
            (Sample::Rotation(a), Sample::Rotation(b)) => Sample::Rotation(a.slerp(b, t)),
            (Sample::Scalar(a), Sample::Scalar(b)) => Sample::Scalar(a + (b - a) * t),
            (a, _) => a,
        }
    }

    /// Distance to another sample, in the unit of its kind (metres, radians, or weight).
    pub fn error(self, other: Sample) -> f32 {
        match (self, other) {
            (Sample::Position(a), Sample::Position(b)) => distance(a, b),
            (Sample::Rotation(a), Sample::Rotation(b)) => angle(a, b),
            (Sample::Scalar(a), Sample::Scalar(b)) => (a - b).abs(),
            _ => f32::INFINITY,
        }
    }
}

/// Angle between two rotations in radians, accumulated in `f64`.
///
/// Not `Quat::angle_to`, and the difference decides whether a reduction can work at all: that
/// is `2 * acos` of an `f32` dot product, so near the identity it does not have a floor so much
/// as a *quantum* — its readings are the `f32`-representable dot products and nothing in
/// between. Measured here, in
/// `the_reduction_still_measures_rotations_below_quat_angle_tos_noise_floor`: a true
/// separation of **1e-4 rad reads as exactly 0.0**, the first non-zero reading is
/// **6.9053395e-4** (which is also what two rotations one `f32` ulp apart read), and the next is
/// **9.765625e-4**, which is what a true 1e-3 rad reads. The ~7e-4 this used to call the floor
/// is that first step, not a floor (SPEC.md, "Measurement notes"). A 1e-3 rad keyframe tolerance
/// lands inside those first two steps, so a reduction measured through `angle_to` would read
/// "exact" for frames that are a millirad out and drop them.
pub fn angle(a: Quat, b: Quat) -> f32 {
    let norm = |q: &Quat| {
        (0..4)
            .map(|i| f64::from(q.0[i]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let d: f64 = (0..4).map(|i| f64::from(a.0[i]) * f64::from(b.0[i])).sum();
    let n = norm(&a) * norm(&b);
    if n < 1e-12 {
        return 0.0;
    }
    (2.0 * (d / n).abs().clamp(0.0, 1.0).acos()) as f32
}

/// A retargeted take: the dense frames, on one skeleton.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Clip {
    pub skeleton_id: String,
    pub face_set: Option<String>,
    pub frames: Vec<PoseFrame>,
}

impl Clip {
    /// Collect the frames of one track, in the order they arrive.
    pub fn new(frames: Vec<PoseFrame>) -> Clip {
        Clip {
            skeleton_id: frames
                .first()
                .map(|f| f.skeleton_id.clone())
                .unwrap_or_default(),
            face_set: frames.first().and_then(|f| f.face_set.clone()),
            frames,
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Longest face-weight vector in the clip.
    pub fn face_len(&self) -> usize {
        self.frames
            .iter()
            .map(|f| f.pose.face.len())
            .max()
            .unwrap_or(0)
    }

    /// Every deformation channel any frame of the clip carries, in name order.
    pub fn channel_names(&self) -> BTreeSet<String> {
        self.frames
            .iter()
            .flat_map(|f| f.pose.channels.keys().cloned())
            .collect()
    }

    /// Every curve of the clip, in a stable order: root, bones, face weights, channels.
    pub fn curves(&self, rig: &Rig) -> Vec<Curve> {
        let mut v = Vec::with_capacity(1 + rig.len() + self.face_len());
        v.push(Curve::Root);
        v.extend((0..rig.len()).map(Curve::Bone));
        v.extend((0..self.face_len()).map(Curve::Face));
        v.extend(self.channel_names().into_iter().map(Curve::Channel));
        v
    }

    /// The curves of the clip split into layers.
    ///
    /// A partition by construction: every curve is placed by [`layer_of`], which is a total
    /// function, and each is placed once.
    pub fn layers(&self, rig: &Rig) -> BTreeMap<Layer, Vec<Curve>> {
        let mut out: BTreeMap<Layer, Vec<Curve>> =
            Layer::ALL.iter().map(|l| (*l, vec![])).collect();
        for c in self.curves(rig) {
            out.entry(layer_of(rig, &c)).or_default().push(c);
        }
        out
    }

    /// Value of `c` on frame `i`. A curve the frame does not carry reads as its rest value.
    pub fn sample(&self, c: &Curve, i: usize) -> Sample {
        sample(&self.frames[i].pose, c)
    }
}

/// Value of `c` in `pose`; an absent face weight or channel reads as zero, as `Pose` documents.
pub fn sample(pose: &Pose, c: &Curve) -> Sample {
    match c {
        Curve::Root => Sample::Position(pose.root_position),
        Curve::Bone(i) => {
            Sample::Rotation(pose.rotations.get(*i).copied().unwrap_or(Quat::IDENTITY))
        }
        Curve::Face(k) => Sample::Scalar(pose.face.get(*k).copied().unwrap_or(0.0)),
        Curve::Channel(n) => Sample::Scalar(pose.channels.get(n).copied().unwrap_or(0.0)),
    }
}

/// The layer a curve belongs to. Total, and the same for every clip on a given rig.
pub fn layer_of(rig: &Rig, c: &Curve) -> Layer {
    match c {
        Curve::Root => Layer::Body,
        Curve::Bone(i) => match rig.joints.get(*i).map(|j| j.group) {
            Some(Group::Hand) | Some(Group::Finger) => Layer::Hands,
            Some(Group::Face) => Layer::Face,
            _ => Layer::Body,
        },
        Curve::Face(_) => Layer::Face,
        Curve::Channel(_) => Layer::Deformation,
    }
}

/// The frames each curve has to be keyed on.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reduced {
    keys: BTreeMap<Curve, Vec<usize>>,
    frames: usize,
}

impl Reduced {
    /// Frames the dense clip had.
    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn curves(&self) -> impl Iterator<Item = &Curve> {
        self.keys.keys()
    }

    /// Frames `c` is keyed on, ascending; empty for a curve that was not reduced.
    pub fn keys_of(&self, c: &Curve) -> &[usize] {
        self.keys.get(c).map_or(&[], |v| v.as_slice())
    }

    /// Total keys over every curve: what the writer will actually emit.
    pub fn total(&self) -> usize {
        self.keys.values().map(|v| v.len()).sum()
    }

    /// Keys of one layer only, for the writer's per-layer action.
    pub fn layer(&self, rig: &Rig, layer: Layer) -> BTreeMap<Curve, Vec<usize>> {
        self.keys
            .iter()
            .filter(|(c, _)| layer_of(rig, c) == layer)
            .map(|(c, k)| (c.clone(), k.clone()))
            .collect()
    }

    /// `c`'s value on frame `i`, reconstructed from its keys alone.
    pub fn eval(&self, clip: &Clip, c: &Curve, i: usize) -> Sample {
        let keys = self.keys_of(c);
        if keys.is_empty() {
            return clip.sample(c, i.min(clip.len().saturating_sub(1)));
        }
        // The segment `i` falls in: `hi` is the first key at or after it.
        let hi = keys.partition_point(|k| *k < i);
        if hi == 0 {
            return clip.sample(c, keys[0]);
        }
        if hi == keys.len() {
            return clip.sample(c, keys[keys.len() - 1]);
        }
        let (a, b) = (keys[hi - 1], keys[hi]);
        // A frame that *is* a key reads its own value, not an interpolation that lands on it:
        // `slerp(.., 1.0)` is only equal to its endpoint up to a renormalisation, and a
        // reconstruction whose keys are a few ulps off would make the reduction non-idempotent.
        if b == a || b == i {
            return clip.sample(c, b);
        }
        let t = (i - a) as f32 / (b - a) as f32;
        clip.sample(c, a).interpolate(clip.sample(c, b), t)
    }

    /// The dense clip the keys reconstruct: frame metadata from `clip`, values from the keys.
    pub fn reconstruct(&self, clip: &Clip, rig: &Rig) -> Clip {
        let curves = clip.curves(rig);
        let mut out = clip.clone();
        for (i, f) in out.frames.iter_mut().enumerate() {
            for c in &curves {
                match (c, self.eval(clip, c, i)) {
                    (Curve::Root, Sample::Position(p)) => f.pose.root_position = p,
                    (Curve::Bone(j), Sample::Rotation(q)) => {
                        if let Some(slot) = f.pose.rotations.get_mut(*j) {
                            *slot = q;
                        }
                    }
                    (Curve::Face(k), Sample::Scalar(v)) => {
                        if f.pose.face.len() <= *k {
                            f.pose.face.resize(*k + 1, 0.0);
                        }
                        f.pose.face[*k] = v;
                    }
                    (Curve::Channel(n), Sample::Scalar(v)) => {
                        f.pose.channels.insert(n.clone(), v);
                    }
                    _ => {}
                }
            }
        }
        out
    }

    /// The reduction operator applied to its own output: the fixed point [`reduce`] returns.
    ///
    /// Two things are checked per curve and both are what "reduced" means: *sufficiency* - no
    /// frame needs a key it has not got, so a segment that does not fit is split - and
    /// *minimality* - no key is redundant, so a key its neighbours already reconstruct within
    /// tolerance is dropped. Running it on a reduction changes nothing, which is the sense in
    /// which the reduction is idempotent.
    ///
    /// Note that this is *not* the same as reducing the reconstruction. The reconstruction is
    /// smoother than the take it came from - that is the point of it - so a fit-based
    /// reduction may properly run further on it and land on different, equally valid keys.
    pub fn again(&self, clip: &Clip, rig: &Rig, opts: &ReduceOptions) -> Reduced {
        let mut keys = BTreeMap::new();
        for c in clip.curves(rig) {
            let values: Vec<Sample> = (0..clip.len()).map(|i| clip.sample(&c, i)).collect();
            let tol = opts.tolerance(&c);
            let mut k = self.keys_of(&c).to_vec();
            if k.is_empty() {
                k = reduce_curve(&values, tol);
            }
            keys.insert(c, settle(&values, k, tol));
        }
        Reduced {
            keys,
            frames: clip.len(),
        }
    }

    /// Worst reconstruction error per kind: `(position in m, rotation in rad, weight)`.
    pub fn error(&self, clip: &Clip, rig: &Rig) -> (f32, f32, f32) {
        let (mut p, mut r, mut w) = (0.0f32, 0.0f32, 0.0f32);
        for c in clip.curves(rig) {
            for i in 0..clip.len() {
                let e = clip.sample(&c, i).error(self.eval(clip, &c, i));
                match c {
                    Curve::Root => p = p.max(e),
                    Curve::Bone(_) => r = r.max(e),
                    Curve::Face(_) | Curve::Channel(_) => w = w.max(e),
                }
            }
        }
        (p, r, w)
    }
}

/// Reduce every curve of `clip` to the frames it has to be keyed on.
///
/// An empty clip reduces to no keys; a one-frame clip keys every curve on frame 0 (a single
/// frame is a pose, and a pose has to survive the trip).
pub fn reduce(clip: &Clip, rig: &Rig, opts: &ReduceOptions) -> Reduced {
    let mut keys = BTreeMap::new();
    for c in clip.curves(rig) {
        let values: Vec<Sample> = (0..clip.len()).map(|i| clip.sample(&c, i)).collect();
        let tol = opts.tolerance(&c);
        // Greedy then settled: the forward fit is not minimal on its own, because the
        // deviation of a chord is not monotonic in its end. Measured on the test take, the
        // greedy pass keeps a key that the chord over it fits perfectly well (a bone key at
        // frame 43 whose neighbours are 30 and 54), so `reduce` returns the settled set and
        // is therefore already the fixed point `Reduced::again` looks for.
        keys.insert(c, settle(&values, reduce_curve(&values, tol), tol));
    }
    Reduced {
        keys,
        frames: clip.len(),
    }
}

/// Greedy forward fit on one curve: each key is the furthest frame whose chord from the
/// previous key still reproduces everything between them within `tol`.
///
/// Not minimal on its own - see the note in [`reduce`], which settles the result.
///
/// Always keeps the ends. A tolerance of 0 keeps every frame whose value differs at all from
/// the chord, which is the lossless setting.
pub fn reduce_curve(values: &[Sample], tol: f32) -> Vec<usize> {
    if values.len() < 2 {
        return (0..values.len()).collect();
    }
    let n = values.len();
    let mut keys = vec![0];
    let mut a = 0;
    while a + 1 < n {
        // Extend the segment while every frame inside it stays within tolerance of the chord.
        let mut end = a + 1;
        let mut b = a + 2;
        while b < n && fits(values, a, b, tol) {
            end = b;
            b += 1;
        }
        keys.push(end);
        a = end;
    }
    keys
}

/// Make `keys` sufficient and minimal for `values` at `tol` (see [`Reduced::again`]).
pub fn settle(values: &[Sample], keys: Vec<usize>, tol: f32) -> Vec<usize> {
    if values.len() < 2 || keys.len() < 2 {
        return keys;
    }
    // Sufficiency: any segment the chord cannot cover is reduced on its own and put back in.
    let mut out: Vec<usize> = Vec::with_capacity(keys.len());
    for w in keys.windows(2) {
        let (a, b) = (w[0], w[1]);
        if fits(values, a, b, tol) {
            out.push(a);
            continue;
        }
        out.extend(reduce_curve(&values[a..=b], tol).into_iter().map(|i| i + a));
        out.pop();
    }
    out.push(*keys.last().expect("checked above"));
    out.dedup();
    // Minimality: drop a key its neighbours already reconstruct.
    let mut i = 1;
    while i + 1 < out.len() {
        if fits(values, out[i - 1], out[i + 1], tol) {
            out.remove(i);
        } else {
            i += 1;
        }
    }
    out
}

/// Does the chord from `a` to `b` reproduce every frame between them within `tol`?
fn fits(values: &[Sample], a: usize, b: usize, tol: f32) -> bool {
    let span = (b - a) as f32;
    ((a + 1)..b).all(|i| {
        let t = (i - a) as f32 / span;
        values[i].error(values[a].interpolate(values[b], t)) <= tol
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_rig::kinematics::rest_pose;
    use mocap_rig::testutil::Lcg;

    /// A take with smooth, band-limited motion: the case reduction is for.
    fn clip(rig: &Rig, frames: usize) -> Clip {
        let mut rng = Lcg(55);
        let mut out = Vec::with_capacity(frames);
        // A few random harmonics per joint, so the curves are smooth but not trivial.
        let phase: Vec<f32> = (0..rig.len())
            .map(|_| rng.range(0.0, std::f32::consts::TAU))
            .collect();
        for i in 0..frames {
            let t = i as f32 / 60.0;
            let mut pose = rest_pose(rig);
            for (j, ph) in phase.iter().enumerate().skip(1) {
                let a = 0.2 * (t * 2.0 + ph).sin();
                pose.rotations[j] = Quat::from_rotation_vector([a, 0.0, 0.5 * a]);
            }
            pose.root_position = [0.3 * t.sin(), 1.0 + 0.02 * (3.0 * t).sin(), 0.1 * t];
            pose.face = (0..52).map(|k| 0.5 + 0.5 * (t + k as f32).sin()).collect();
            pose.channels.insert("stretch_torso".into(), 0.1 * t.sin());
            pose.channels
                .insert("smear_x".into(), 0.05 * (2.0 * t).cos());
            out.push(PoseFrame {
                track_id: 1,
                frame_index: i as u64,
                timestamp: t as f64,
                skeleton_id: rig.name.clone(),
                face_set: Some("arkit52".into()),
                pose,
                confidence: vec![],
                contacts: vec![],
            });
        }
        Clip::new(out)
    }

    #[test]
    fn the_reduced_clip_reconstructs_the_dense_one_within_the_stated_tolerance() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 120);
        let opts = ReduceOptions::default();
        let r = reduce(&dense, &rig, &opts);
        let (p, rot, w) = r.error(&dense, &rig);
        assert!(p <= opts.position, "root off by {p} m");
        assert!(rot <= opts.rotation, "a bone off by {rot} rad");
        assert!(w <= opts.weight, "a weight off by {w}");
        // And the reconstruction is the dense clip, curve by curve, to the same bound.
        let back = r.reconstruct(&dense, &rig);
        assert_eq!(back.len(), dense.len());
        for c in dense.curves(&rig) {
            for i in 0..dense.len() {
                let e = dense.sample(&c, i).error(back.sample(&c, i));
                assert!(e <= opts.tolerance(&c), "{c:?} frame {i}: {e}");
            }
        }
        // Worth having: it really does drop most of the keys.
        let full = dense.curves(&rig).len() * dense.len();
        assert!(r.total() * 4 < full, "{} of {full} keys kept", r.total());
    }

    #[test]
    fn reduction_is_idempotent() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 120);
        let opts = ReduceOptions::default();
        let once = reduce(&dense, &rig, &opts);
        // The operator on its own output: nothing to add, nothing to drop.
        let twice = once.again(&dense, &rig, &opts);
        for c in dense.curves(&rig) {
            assert_eq!(once.keys_of(&c), twice.keys_of(&c), "{c:?}");
        }
        assert_eq!(once, twice);
        assert_eq!(twice.again(&dense, &rig, &opts), once, "and again");
    }

    /// Why `again` and not "reduce the reconstruction": measured, so the reason stays on file.
    /// Re-asserted because the types moved: `Curve` and `ReduceOptions` are now
    /// `mocap-core`'s, and this is the property that would break silently if the move had left
    /// the reduction measuring rotations with anything else.
    ///
    /// `Quat::angle_to` is `2 * acos` of an `f32` dot product, so near the identity it does not
    /// resolve the house tolerance at all. It has a quantum rather than a floor, and this test
    /// measures it (`RET-9`, re-measured in this crate rather than taken from `CORE-7`): a true
    /// separation of 1e-4 rad reads as **exactly 0.0**, the first non-zero reading is
    /// **6.9053395e-4** — the same reading two rotations one `f32` ulp apart give, which is the
    /// ~7e-4 this crate used to call the floor — and the next one up is **9.765625e-4**, which
    /// is what a true 1e-3 rad reads. A reduction measured through it would call a frame a
    /// millirad out "exact" and drop it, so `ReduceOptions::lossless()` would not be lossless.
    /// [`angle`] accumulates the dot product and the norms in `f64` instead.
    #[test]
    fn the_reduction_still_measures_rotations_below_quat_angle_tos_noise_floor() {
        let a = Quat::IDENTITY;
        for true_angle in [1e-4f32, 5e-4, 1e-3] {
            let b = Quat::from_rotation_vector([true_angle, 0.0, 0.0]);
            assert!(
                (angle(a, b) - true_angle).abs() < 1e-6,
                "angle read {} for {true_angle}",
                angle(a, b)
            );
        }
        // The quantum itself, measured rather than asserted from memory: the readings are
        // exact, so they are compared exactly and a change in them is a named failure.
        let one_tenth_mrad = Quat::from_rotation_vector([1e-4, 0.0, 0.0]);
        assert_eq!(
            a.angle_to(one_tenth_mrad),
            0.0,
            "angle_to cannot see a tenth of a millirad at all"
        );
        // One f32 ulp of dot product is the first step above zero, and it is the ~7e-4 that
        // used to be written down here as the floor.
        let one_ulp = Quat([0.0, 0.0, 0.0, f32::from_bits(1.0f32.to_bits() - 1)]);
        assert_eq!(a.angle_to(one_ulp), 6.9053395e-4);
        assert_eq!(
            a.angle_to(Quat::from_rotation_vector([5e-4, 0.0, 0.0])),
            6.9053395e-4,
            "a true 5e-4 reads as the first step"
        );
        assert_eq!(
            a.angle_to(Quat::from_rotation_vector([1e-3, 0.0, 0.0])),
            9.765625e-4,
            "and the house tolerance itself reads as the second"
        );

        // The consequence, through the reduction itself: a middle frame a tenth of a millirad
        // off its chord is a key at zero tolerance, which it would not be through `angle_to`.
        let bent = Quat::from_rotation_vector([1e-4, 0.0, 0.0]);
        let end = Quat::from_rotation_vector([2e-4, 0.0, 0.0]);
        let values = vec![
            Sample::Rotation(a),
            Sample::Rotation(bent * bent),
            Sample::Rotation(end),
        ];
        assert_eq!(
            reduce_curve(&values, 0.0),
            vec![0, 1, 2],
            "a lossless reduction must keep a frame that is off its chord at all"
        );
    }

    /// The other property the move could have broken: `reduce` returns the fixed point, with the
    /// tolerances now coming from `mocap_core::clip`. Asserted here on the re-exported path and
    /// on the core type by its full name, so a future divergence between the two is a compile
    /// error rather than a silent second definition.
    #[test]
    fn the_moved_tolerances_are_mocap_cores_own_and_reduce_is_still_their_fixed_point() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 90);
        let opts: mocap_core::clip::ReduceOptions = ReduceOptions::default();
        assert_eq!(opts, mocap_core::clip::ReduceOptions::default());
        assert_eq!(opts.tolerance(&mocap_core::clip::Curve::Root), 1e-3);
        let once = reduce(&dense, &rig, &opts);
        assert_eq!(once.again(&dense, &rig, &opts), once, "still a fixed point");
        // And with the lossless tolerances, where the f64 angle is what makes it exact.
        let lossless = reduce(&dense, &rig, &ReduceOptions::lossless());
        assert_eq!(
            lossless.again(&dense, &rig, &ReduceOptions::lossless()),
            lossless
        );
        assert_eq!(
            lossless.keys_of(&Curve::Bone(rig.idx("forearm_l"))).len(),
            dense.len(),
            "lossless keeps every frame of a moving bone"
        );
    }

    #[test]
    fn re_reducing_the_reconstruction_lands_elsewhere_and_no_further() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 120);
        let opts = ReduceOptions::default();
        let once = reduce(&dense, &rig, &opts);
        let rebuilt = once.reconstruct(&dense, &rig);
        let again = reduce(&rebuilt, &rig, &opts);
        // The reconstruction is smoother than the take, so the fit runs at least as far.
        assert!(
            again.total() <= once.total(),
            "{} vs {}",
            again.total(),
            once.total()
        );
        // The two key sets need not agree, and measured here they do not: the segment ends
        // move by a frame or two. That is why idempotence is asserted on the operator rather
        // than on this composition.
        assert_ne!(again.keys_of(&Curve::Root), once.keys_of(&Curve::Root));
        // Both are reductions of their own clip, and both are stable under the operator.
        assert_eq!(again.again(&rebuilt, &rig, &opts), again);
        let (p, rot, w) = again.error(&rebuilt, &rig);
        assert!(p <= opts.position && rot <= opts.rotation && w <= opts.weight);
    }

    #[test]
    fn settle_adds_a_key_a_short_key_set_is_missing_and_drops_a_redundant_one() {
        // A triangle wave: [0, n-1] alone cannot cover the apex, so `settle` must add it.
        let n = 41;
        let values: Vec<Sample> = (0..n)
            .map(|i| {
                Sample::Scalar(if i <= n / 2 {
                    i as f32
                } else {
                    (n - 1 - i) as f32
                })
            })
            .collect();
        assert_eq!(settle(&values, vec![0, n - 1], 1e-6), vec![0, n / 2, n - 1]);
        // And on a straight ramp every interior key is redundant.
        let ramp: Vec<Sample> = (0..n).map(|i| Sample::Scalar(i as f32)).collect();
        assert_eq!(
            settle(&ramp, vec![0, 5, 11, 23, n - 1], 1e-6),
            vec![0, n - 1]
        );
        // Degenerate inputs come back untouched rather than panicking.
        assert_eq!(settle(&values, vec![0], 1e-6), vec![0]);
        assert_eq!(settle(&[], vec![], 1e-6), Vec::<usize>::new());
    }

    #[test]
    fn the_layers_partition_the_curve_set_exactly() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 8);
        let curves = dense.curves(&rig);
        let layers = dense.layers(&rig);
        assert_eq!(layers.len(), Layer::ALL.len(), "every layer is present");
        let mut seen: BTreeMap<Curve, Layer> = BTreeMap::new();
        for (l, cs) in &layers {
            for c in cs {
                assert!(
                    seen.insert(c.clone(), *l).is_none(),
                    "{c:?} is in two layers"
                );
            }
        }
        // Nothing dropped, nothing invented.
        assert_eq!(seen.len(), curves.len(), "the counts must match");
        for c in &curves {
            assert!(seen.contains_key(c), "{c:?} is in no layer");
        }
        let total: usize = layers.values().map(|v| v.len()).sum();
        assert_eq!(total, curves.len());
        // And the split is the one the writer needs.
        assert_eq!(layers[&Layer::Deformation].len(), 2, "the clip's channels");
        assert!(
            layers[&Layer::Face].len() >= 52,
            "52 ARKit weights plus the face bones"
        );
        assert!(layers[&Layer::Body].contains(&Curve::Root));
        assert!(layers[&Layer::Hands].contains(&Curve::Bone(rig.idx("thumb_1_l"))));
        assert!(layers[&Layer::Hands].contains(&Curve::Bone(rig.idx("hand_l"))));
        assert!(layers[&Layer::Body].contains(&Curve::Bone(rig.idx("forearm_l"))));
        assert!(layers[&Layer::Face].contains(&Curve::Bone(rig.idx("jaw"))));
    }

    #[test]
    fn every_curve_lands_in_exactly_one_layer_for_every_bone_of_the_rig() {
        let rig = Rig::canonical();
        // `layer_of` is total: no joint, face index or channel name can fall through it.
        for i in 0..rig.len() {
            let l = layer_of(&rig, &Curve::Bone(i));
            assert!(Layer::ALL.contains(&l), "{}", rig.joints[i].name);
        }
        assert_eq!(layer_of(&rig, &Curve::Bone(rig.len() + 99)), Layer::Body);
        assert_eq!(layer_of(&rig, &Curve::Face(0)), Layer::Face);
        assert_eq!(
            layer_of(&rig, &Curve::Channel("no_such_channel".into())),
            Layer::Deformation
        );
    }

    #[test]
    fn a_single_frame_clip_survives() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 1);
        let r = reduce(&dense, &rig, &ReduceOptions::default());
        assert_eq!(r.frames(), 1);
        for c in dense.curves(&rig) {
            assert_eq!(r.keys_of(&c), [0], "{c:?}");
        }
        let back = r.reconstruct(&dense, &rig);
        assert_eq!(back, dense, "one frame must come back bit-identical");
        // Idempotent there too.
        assert_eq!(reduce(&back, &rig, &ReduceOptions::default()), r);
    }

    #[test]
    fn an_empty_clip_reduces_to_nothing_without_panicking() {
        let rig = Rig::canonical();
        let empty = Clip::new(vec![]);
        assert!(empty.is_empty());
        let r = reduce(&empty, &rig, &ReduceOptions::default());
        assert_eq!(r.frames(), 0);
        assert_eq!(r.total(), 0);
        assert_eq!(r.reconstruct(&empty, &rig), empty);
        assert_eq!(r.error(&empty, &rig), (0.0, 0.0, 0.0));
    }

    #[test]
    fn a_two_frame_clip_keeps_both_ends_and_a_constant_curve_keeps_only_them() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 2);
        let r = reduce(&dense, &rig, &ReduceOptions::default());
        for c in dense.curves(&rig) {
            assert_eq!(r.keys_of(&c), [0, 1], "{c:?}");
        }
        // A curve that never moves needs exactly the two ends, however long the take.
        let flat = vec![Sample::Scalar(0.25); 200];
        assert_eq!(reduce_curve(&flat, 1e-3), vec![0, 199]);
        // A straight ramp too: every interior frame is exactly on the chord.
        let ramp: Vec<Sample> = (0..200).map(|i| Sample::Scalar(i as f32 / 199.0)).collect();
        assert_eq!(reduce_curve(&ramp, 1e-6), vec![0, 199]);
    }

    #[test]
    fn a_lossless_reduction_keeps_every_frame_that_is_not_on_its_chord() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 30);
        let r = reduce(&dense, &rig, &ReduceOptions::lossless());
        // Zero tolerance on a moving curve means every frame is a key.
        assert_eq!(r.keys_of(&Curve::Root).len(), 30);
        // Exact to the representation, which is as exact as it gets: `Sample::error` goes
        // through `Quat::angle_to`, where one f32 ulp reads as ~7e-4 rad (SPEC.md,
        // "Measurement notes"), so the house tolerance is the floor of this measurement and
        // the f64 angle is what shows there is nothing under it.
        let (p, rot, w) = r.error(&dense, &rig);
        assert_eq!(
            (p, w),
            (0.0, 0.0),
            "positions and weights are exactly exact"
        );
        assert!(rot < 1e-3, "{rot} rad");
        let back = r.reconstruct(&dense, &rig);
        for i in 0..dense.len() {
            for j in 0..rig.len() {
                let (x, y) = (
                    dense.frames[i].pose.rotations[j],
                    back.frames[i].pose.rotations[j],
                );
                assert!(
                    crate::fixture::angle_between(x, y) < 1e-6,
                    "{} frame {i}",
                    rig.joints[j].name
                );
            }
        }
        assert_eq!(r.reconstruct(&dense, &rig).frames[7], dense.frames[7]);
    }

    #[test]
    fn a_corner_is_kept_while_the_straights_around_it_are_dropped() {
        // A triangle wave: only the apex can be kept, and it must be.
        let n = 41;
        let values: Vec<Sample> = (0..n)
            .map(|i| {
                let v = if i <= n / 2 {
                    i as f32
                } else {
                    (n - 1 - i) as f32
                };
                Sample::Scalar(v)
            })
            .collect();
        assert_eq!(reduce_curve(&values, 1e-6), vec![0, n / 2, n - 1]);
    }

    #[test]
    fn the_layer_keys_are_the_whole_reduction_split_up() {
        let rig = Rig::canonical();
        let dense = clip(&rig, 60);
        let r = reduce(&dense, &rig, &ReduceOptions::default());
        let mut total = 0;
        for l in Layer::ALL {
            let keys = r.layer(&rig, l);
            assert!(!keys.is_empty(), "{} is empty", l.name());
            for (c, k) in &keys {
                assert_eq!(k, r.keys_of(c), "{c:?}");
                assert_eq!(layer_of(&rig, c), l);
            }
            total += keys.values().map(|v| v.len()).sum::<usize>();
        }
        assert_eq!(total, r.total(), "the layers must account for every key");
    }

    #[test]
    fn sampling_an_absent_weight_or_channel_reads_as_rest() {
        let rig = Rig::canonical();
        let pose = rest_pose(&rig);
        assert!(pose.face.is_empty() && pose.channels.is_empty());
        assert_eq!(sample(&pose, &Curve::Face(3)), Sample::Scalar(0.0));
        assert_eq!(
            sample(&pose, &Curve::Channel("stretch_torso".into())),
            Sample::Scalar(0.0)
        );
        assert_eq!(
            sample(&pose, &Curve::Bone(rig.len() + 1)),
            Sample::Rotation(Quat::IDENTITY)
        );
        assert_eq!(
            Sample::Scalar(1.0).error(Sample::Position([0.0; 3])),
            f32::INFINITY,
            "mismatched kinds never compare equal"
        );
    }
}
