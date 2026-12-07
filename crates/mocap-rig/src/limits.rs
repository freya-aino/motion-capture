//! Swing/twist joint limits. Twist is about the bone axis (local Y); swing is the remaining
//! rotation, bounded per component about local X and Z.
//!
//! **The chart.** A rotation is described by three numbers: the X and Z components of its
//! swing *rotation vector* and its twist angle. [`decompose`] reads them off a quaternion and
//! [`compose`] builds the quaternion back, but only the open swing ball of radius pi is a
//! chart: see [`compose`]'s documented domain. A limit box's legal set is therefore the box
//! **intersected with that ball**, and the two shoulders (`x` in `[-60, 170]` degrees with `z`
//! in `+-90`) are the joints where that bites — their corner sits at a swing radius of 192.4
//! degrees, which is not a rotation at all. [`Limits::project`] is the projection onto the
//! intersection; [`Limits::clamp`] is it under its old name.

use mocap_core::math::Quat;
use std::f32::consts::PI;

const Y: [f32; 3] = [0.0, 1.0, 0.0];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// Swing about local X, `[min, max]` radians.
    pub x: [f32; 2],
    /// Swing about local Z.
    pub z: [f32; 2],
    /// Twist about local Y.
    pub twist: [f32; 2],
}

/// Radius of the swing ball [`compose`] and [`decompose`] are inverses on, less the margin
/// that keeps [`decompose`] of a projected rotation unambiguous.
///
/// At a swing radius of exactly pi the chart identifies a rotation vector with its negation
/// (`compose` gives `w = 0`, and `decompose` canonicalises on the sign of `w`), so whether
/// such a rotation is *inside* an asymmetric box is not decidable in f32. [`Limits::project`]
/// therefore targets the closed disc of this radius, giving up 1e-5 rad of a half-turn swing
/// in exchange for `contains(project(q))` being a fact rather than a coin toss.
///
/// `PHY-8` deleted `mocap_physics::state::MAX_SWING`, a second coarser (pi - 0.01) copy of this
/// on the action parameterisation's side; folding it into this one is `PHY-8`.
pub const MAX_SWING: f32 = PI - 1e-5;

/// `(swing x, swing z, twist)` angles of a local rotation.
///
/// Total: every rotation has a swing radius in `[0, pi]` and a twist in `[-pi, pi]`, because
/// the swing and twist quaternions are read in their canonical (`w >= 0`) form. It is
/// [`compose`] that has the restricted domain, not this.
pub fn decompose(q: Quat) -> [f32; 3] {
    let (swing, twist) = q.canonical().swing_twist(Y);
    let s = swing.canonical().to_rotation_vector();
    let t = twist.canonical();
    let angle = 2.0 * t.0[1].atan2(t.0[3]);
    [s[0], s[2], wrap(angle)]
}

/// Inverse of [`decompose`] **on the open swing ball**: for `|(x, z)| < pi` and
/// `|twist| < pi`, `decompose(compose(a)) == a` to f32 rounding (measured worst component
/// 4.8e-7 over the sweep in the tests below).
///
/// Outside the ball it is not an inverse and not an injection, and the way it fails is exact
/// rather than fuzzy: the composed rotation's swing vector is the antipodal representative,
///
/// ```text
/// decompose(compose([v, t]))  =  [v * (1 - 2*pi/|v|), t]      for |v| > pi
/// ```
///
/// so the swing comes back with the opposite sign and a radius of `2*pi - |v|`. At the
/// shoulder's far corner `v = (170, 90)` degrees, `|v| = 192.4` degrees, and the round trip
/// returns `(-148.2, -78.4)` degrees — a different rotation, 1.54 rad outside the box the
/// corner came from. `limits_stop_being_inverses_outside_the_pi_ball` pins the formula.
///
/// Keep this pair for **display** and for the action parameterisation's normalised triple,
/// where the caller owns the domain. Anything that has to land inside a limit box goes
/// through [`Limits::project`], which only ever calls `compose` inside the ball.
pub fn compose(a: [f32; 3]) -> Quat {
    Quat::from_rotation_vector([a[0], 0.0, a[1]]) * Quat::from_axis_angle(Y, a[2])
}

fn wrap(a: f32) -> f32 {
    let mut a = a;
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

/// How far outside its range a component may be and still count as inside the box: the
/// round-trip residue of [`compose`]/[`decompose`], not slack in the limit. It is what makes
/// [`Limits::project`]'s identity and idempotence **bitwise** rather than approximate.
const IN_BOX: f32 = 1e-4;

fn unlimited(r: [f32; 2]) -> bool {
    r[0] <= -PI + 1e-3 && r[1] >= PI - 1e-3
}

impl Limits {
    pub fn new(x: [f32; 2], z: [f32; 2], twist: [f32; 2]) -> Limits {
        Limits { x, z, twist }
    }

    pub fn is_unlimited(&self) -> bool {
        unlimited(self.x) && unlimited(self.z) && unlimited(self.twist)
    }

    /// The same limits shrunk towards zero by `ratio` (soft limits).
    pub fn scaled(&self, ratio: f32) -> Limits {
        let s = |r: [f32; 2]| {
            if unlimited(r) {
                r
            } else {
                [r[0] * ratio, r[1] * ratio]
            }
        };
        Limits::new(s(self.x), s(self.z), s(self.twist))
    }

    fn ranges(&self) -> [[f32; 2]; 3] {
        [self.x, self.z, self.twist]
    }

    pub fn contains(&self, q: Quat) -> bool {
        self.excess(q) <= IN_BOX
    }

    /// Largest angle (radians) by which any component exceeds its range.
    pub fn excess(&self, q: Quat) -> f32 {
        if self.is_unlimited() {
            return 0.0;
        }
        self.excess_of(decompose(q))
    }

    /// [`excess`](Self::excess) of coordinates already in hand, so that [`project`](Self::project)
    /// decomposes once rather than twice on the hot path.
    fn excess_of(&self, a: [f32; 3]) -> f32 {
        self.ranges()
            .iter()
            .zip(a)
            .map(|(r, v)| (r[0] - v).max(v - r[1]).max(0.0))
            .fold(0.0, f32::max)
    }

    /// The nearest legal rotation: the projection of `q` onto this limit box.
    ///
    /// **The metric.** "Nearest" is measured in the chart, not on the quaternion: the squared
    /// swing error `dx^2 + dz^2` plus the twist error, with the swing and twist independent.
    /// That is the metric the limit box is written in — a box is a box in these coordinates
    /// and nothing else — and it is the choice that makes the result predictable per axis (a
    /// component that is already in range is never moved by one that is not). It is *not* the
    /// geodesic distance on the rotation group, and for a swing far outside the box the two
    /// disagree; a geodesic projection would be a different function and is not what the
    /// solvers' barrier terms are written against.
    ///
    /// **The legal set.** The box intersected with the swing disc of radius [`MAX_SWING`].
    /// The intersection of a rectangle and a disc is convex, so the nearest point exists, is
    /// unique, and projecting it again returns it — which is where the asserted properties
    /// below come from rather than from luck.
    ///
    /// Properties, each pinned by a test:
    /// - an already-legal rotation comes back **bitwise unchanged** (the early return);
    /// - `project(project(q)) == project(q)` bitwise, because the result is legal;
    /// - `self.contains(self.project(q))` for every `q`, including at and beyond a box corner
    ///   that lies outside the ball;
    /// - it is never further from `q` than the old per-component clamp was.
    pub fn project(&self, q: Quat) -> Quat {
        if self.is_unlimited() {
            return q;
        }
        let a = decompose(q);
        if self.excess_of(a) <= IN_BOX {
            return q;
        }
        compose(self.project_components(a))
    }

    /// [`project`](Self::project) in the chart: the nearest point of the box intersected with
    /// the swing disc of radius [`MAX_SWING`].
    ///
    /// Public because the action parameterisation needs the same projection on *coordinates*
    /// it never had a rotation for — a normalised target of `1` on both swing axes asks for
    /// the box corner, which may be outside the ball (`PHY-8`).
    pub fn project_components(&self, a: [f32; 3]) -> [f32; 3] {
        let r = self.ranges();
        let twist = a[2].clamp(r[2][0], r[2][1]);
        let p = [a[0], a[1]];
        let c = [p[0].clamp(r[0][0], r[0][1]), p[1].clamp(r[1][0], r[1][1])];
        // The box's own projection, when it is inside the disc, is the answer: the legal set
        // is a subset of the box. Every shipped range contains zero, so clamping towards it
        // cannot grow the swing radius and this is the branch the canonical rig always takes.
        let s = if radius(c) <= MAX_SWING {
            c
        } else {
            project_disc(p, r[0], r[1])
        };
        [s[0], s[1], twist]
    }

    /// The projection, under its old name. Kept because every caller in the workspace spells
    /// it `clamp`; it is no longer a per-component clamp.
    pub fn clamp(&self, q: Quat) -> Quat {
        self.project(q)
    }
}

fn radius(p: [f32; 2]) -> f32 {
    (p[0] * p[0] + p[1] * p[1]).sqrt()
}

/// Nearest point of `[x] x [z]` intersected with the disc of radius [`MAX_SWING`] to `p`,
/// for a `p` whose box projection is outside the disc.
///
/// Both sets are convex, so the minimiser is unique and the circle constraint is active (the
/// box projection, the only candidate with it inactive, is infeasible by assumption). With
/// no box bound also active the minimiser is the radial point; with one active it is a point
/// where the circle crosses a box edge. That is at most nine candidates, so they are simply
/// enumerated: a closed form per candidate beats an iteration whose convergence would have to
/// be argued for in a hot loop.
fn project_disc(p: [f32; 2], x: [f32; 2], z: [f32; 2]) -> [f32; 2] {
    let edge = |v: f32| {
        let d = MAX_SWING * MAX_SWING - v * v;
        if d < 0.0 { 0.0 } else { d.sqrt() }
    };
    let mut best: Option<([f32; 2], f32)> = None;
    let mut offer = |c: [f32; 2]| {
        // A candidate is feasible if it is in the box and on or inside the circle, both to a
        // slack that covers the sqrt and the radial division; the winner is tightened below.
        let slack = 1e-5;
        let inside = c[0] >= x[0] - slack
            && c[0] <= x[1] + slack
            && c[1] >= z[0] - slack
            && c[1] <= z[1] + slack
            && radius(c) <= MAX_SWING + slack;
        if !inside {
            return;
        }
        let d = (c[0] - p[0]) * (c[0] - p[0]) + (c[1] - p[1]) * (c[1] - p[1]);
        if best.is_none_or(|(_, b)| d < b) {
            best = Some((c, d));
        }
    };
    let r = radius(p);
    if r > 1e-6 {
        offer([p[0] / r * MAX_SWING, p[1] / r * MAX_SWING]);
    }
    for v in x {
        offer([v, edge(v)]);
        offer([v, -edge(v)]);
    }
    for v in z {
        offer([edge(v), v]);
        offer([-edge(v), v]);
    }
    // No feasible candidate means the box misses the disc entirely: no rotation satisfies
    // these limits. Shrink the box projection along its own direction, which is the old
    // behaviour, and leave the caller with a legal *rotation* if not a legal pose.
    let c = best.map_or([p[0].clamp(x[0], x[1]), p[1].clamp(z[0], z[1])], |(c, _)| c);
    let c = [c[0].clamp(x[0], x[1]), c[1].clamp(z[0], z[1])];
    let r = radius(c);
    if r > MAX_SWING {
        [c[0] / r * MAX_SWING, c[1] / r * MAX_SWING]
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excess_is_zero_inside_and_the_largest_overshoot_outside() {
        let l = Limits::new([0.0, 1.0], [-0.2, 0.2], [-0.5, 0.5]);
        // Inside, including on the boundary.
        for a in [
            [0.0, 0.0, 0.0],
            [1.0, 0.2, 0.5],
            [0.0, -0.2, -0.5],
            [0.5, 0.1, 0.0],
        ] {
            let q = compose(a);
            assert!(l.excess(q) < 1e-4, "{a:?} -> {}", l.excess(q));
            assert!(l.contains(q), "{a:?}");
        }
        // Outside on two axes at once: the excess is the larger of the two, not their sum.
        let q = compose([1.3, 0.2, -0.9]);
        assert!((l.excess(q) - 0.4).abs() < 1e-3, "{}", l.excess(q));
        assert!(!l.contains(q));
        // Below the minimum counts just as much as above the maximum.
        let q = compose([-0.25, 0.0, 0.0]);
        assert!((l.excess(q) - 0.25).abs() < 1e-3, "{}", l.excess(q));
    }

    #[test]
    fn scaled_shrinks_limited_axes_and_leaves_unlimited_ones() {
        // Only Z is unlimited, so the whole Limits is not `is_unlimited`.
        let l = Limits::new([-0.8, 1.2], [-PI, PI], [-0.5, 0.5]);
        assert!(!l.is_unlimited());
        let half = l.scaled(0.5);
        assert_eq!(half.x, [-0.4, 0.6]);
        assert_eq!(half.twist, [-0.25, 0.25]);
        assert_eq!(half.z, l.z, "an unlimited axis is never shrunk");
        assert_eq!(l.scaled(1.0), l);
        // Collapsed to a single point: only the exact rest rotation is inside.
        let zero = l.scaled(0.0);
        assert_eq!(zero.x, [0.0, 0.0]);
        assert_eq!(zero.twist, [0.0, 0.0]);
        assert!(zero.contains(Quat::IDENTITY));
        assert!(!zero.contains(compose([0.3, 0.0, 0.0])));
        // A free Z axis still swings freely under the collapsed limits.
        assert!(zero.contains(compose([0.0, 1.5, 0.0])));
    }

    #[test]
    fn a_free_axis_reports_no_excess_while_its_neighbours_are_clamped() {
        let l = Limits::new([-PI, PI], [-0.2, 0.2], [-PI, PI]);
        assert!(!l.is_unlimited());
        // Large swing about the free X and free twist: no excess from those components.
        let q = compose([2.0, 0.0, 2.5]);
        assert!(l.excess(q) < 1e-3, "{}", l.excess(q));
        // The bounded Z component is still enforced, and clamping only touches it.
        let q = compose([2.0, 0.9, 2.5]);
        assert!((l.excess(q) - 0.7).abs() < 1e-2, "{}", l.excess(q));
        let c = decompose(l.clamp(q));
        assert!((c[1] - 0.2).abs() < 1e-4, "{c:?}");
        assert!(l.contains(l.clamp(q)));
    }

    #[test]
    fn decompose_compose_round_trip() {
        for a in [[0.3, -0.2, 0.5], [0.0, 0.0, -1.0], [1.0, 0.4, 0.0]] {
            let q = compose(a);
            let b = decompose(q);
            for i in 0..3 {
                assert!((a[i] - b[i]).abs() < 1e-4, "{a:?} vs {b:?}");
            }
        }
    }

    /// The shoulder's hard limits, the one shipped box with corners outside the swing ball.
    fn shoulder() -> Limits {
        Limits::new(
            [-60f32.to_radians(), 170f32.to_radians()],
            [-90f32.to_radians(), 90f32.to_radians()],
            [-90f32.to_radians(), 90f32.to_radians()],
        )
    }

    /// The old per-component clamp, kept here so the no-regression comparison is against the
    /// code that was replaced rather than against a description of it.
    fn old_clamp(l: &Limits, q: Quat) -> Quat {
        if l.is_unlimited() {
            return q;
        }
        let a = decompose(q);
        let r = l.ranges();
        let c: [f32; 3] = std::array::from_fn(|i| a[i].clamp(r[i][0], r[i][1]));
        if c == a { q } else { compose(c) }
    }

    /// The metric [`Limits::project`] projects under: Euclidean on the swing pair, plus the
    /// twist, as one 3-vector.
    fn chart_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
        (0..3)
            .map(|i| (a[i] - b[i]) * (a[i] - b[i]))
            .sum::<f32>()
            .sqrt()
    }

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// The domain of [`compose`]: inside the ball it inverts [`decompose`], outside it is the
    /// antipodal map, exactly. Pinned so the limitation is a recorded fact and not something
    /// the next reader has to rediscover from a wrong pose.
    #[test]
    fn limits_stop_being_inverses_outside_the_pi_ball() {
        // Inside: worst component over a sweep up to a radius of pi - 1e-3.
        let mut worst = 0.0f32;
        for i in 0..64 {
            let angle = i as f32 / 64.0 * std::f32::consts::TAU;
            for frac in [0.01, 0.5, 0.9, 0.999] {
                let r = (PI - 1e-3) * frac;
                let a = [r * angle.cos(), r * angle.sin(), 0.7];
                let b = decompose(compose(a));
                for i in 0..3 {
                    worst = worst.max((a[i] - b[i]).abs());
                }
            }
        }
        assert!(
            worst < 5e-7,
            "inside the ball the round trip is exact: {worst}"
        );

        // Outside: the swing comes back as `v * (1 - 2*pi/|v|)` and the twist survives.
        for a in [[2.9f32, 1.5, 0.3], [3.3, 0.5, -1.1], [-2.5, -2.5, 0.0]] {
            let v = (a[0] * a[0] + a[1] * a[1]).sqrt();
            assert!(v > PI, "{a:?} is meant to be outside the ball");
            let f = 1.0 - std::f32::consts::TAU / v;
            let b = decompose(compose(a));
            assert!((b[0] - a[0] * f).abs() < 1e-5, "{a:?} -> {b:?}");
            assert!((b[1] - a[1] * f).abs() < 1e-5, "{a:?} -> {b:?}");
            assert!((b[2] - a[2]).abs() < 1e-5, "{a:?} -> {b:?}");
        }

        // The shoulder's far corner, in degrees, as the measurement the specs quote.
        let l = shoulder();
        let corner = [l.x[1], l.z[1], 0.0];
        let back = decompose(compose(corner));
        assert!((back[0].to_degrees() + 148.2).abs() < 0.1, "{back:?}");
        assert!((back[1].to_degrees() + 78.4).abs() < 0.1, "{back:?}");
        // Which is to say: the corner is not a rotation, and the rotation `compose` hands
        // back for it is 1.54 rad outside the very box the corner is a corner of.
        assert!(
            (l.excess(compose(corner)) - 1.539).abs() < 1e-2,
            "{}",
            l.excess(compose(corner))
        );
    }

    /// The shoulder's far corner is the case D4 names. `project` is a projection there.
    #[test]
    fn project_is_a_projection_at_the_shoulders_far_corner() {
        let l = shoulder();
        // The rotation `compose` gives for the far corner: a legitimate rotation, far outside
        // the box (see the test above), and the hardest input this joint has.
        let q = compose([l.x[1], l.z[1], 0.0]);
        let p = l.project(q);
        assert_eq!(
            l.clamp(q),
            p,
            "`clamp` is this projection, not a second function"
        );
        assert!(l.contains(p), "{}", l.excess(p));
        assert_eq!(l.project(p), p, "idempotent, bitwise");
        // The old path's result and the new one coincide to f32 here, which is the honest
        // finding: 1.4282 rad of geodesic correction either way (see SPEC.md).
        let old = old_clamp(&l, q);
        assert!((q.angle_to(p) - 1.4282).abs() < 1e-3, "{}", q.angle_to(p));
        assert!(p.angle_to(old) < 1e-5, "{}", p.angle_to(old));

        // An in-box rotation is returned bitwise, including on the box's own boundary and at
        // the attainable corner of the swing disc.
        for a in [
            [0.0, 0.0, 0.0],
            [l.x[1], 0.0, 0.0],
            [0.0, l.z[0], l.twist[1]],
            [159f32.to_radians(), 84f32.to_radians(), 0.0],
        ] {
            let q = compose(a);
            assert!(l.contains(q), "{a:?} is meant to be legal: {}", l.excess(q));
            assert_eq!(l.project(q), q, "{a:?}");
        }
    }

    /// Beyond the corner, where the box projection itself leaves the ball: only a box with a
    /// range that excludes zero can get there, so the rectangle-disc geometry is exercised
    /// with one. The shipped rig has none, which is why the canonical joints never left the
    /// ball under the old clamp either.
    #[test]
    fn project_lands_in_the_box_for_corners_past_the_swing_ball() {
        let l = Limits::new([2.0, 3.0], [-0.2, 2.6], [-0.5, 0.5]);
        // `x` excludes zero, so clamping *grows* the swing radius: the box projection of
        // `(0.5, 3.0)` is `(2.0, 2.6)` at a radius of 3.28, past the ball, and the old clamp
        // composed straight through the singularity and landed 3.8 rad outside the box.
        for a in [[0.5, 3.0, 0.0], [0.2, 3.1, 0.0]] {
            let q = compose(a);
            let bad = old_clamp(&l, q);
            assert!(
                l.excess(bad) > 3.5,
                "the old clamp is meant to fail this box: {a:?} -> {}",
                l.excess(bad)
            );
            let p = l.project(q);
            assert!(l.contains(p), "{a:?} -> excess {}", l.excess(p));
        }
        // And the projection is the nearest point of the box-disc sliver, not a radial
        // shrink of the box projection: `(2.0, 2.4228)`, where the circle crosses `x = 2`.
        let p = decompose(l.project(compose([0.5, 3.0, 0.0])));
        assert!(
            (p[0] - 2.0).abs() < 1e-4 && (p[1] - 2.4228).abs() < 1e-3,
            "{p:?}"
        );
        let mut state = 7u64;
        for _ in 0..2000 {
            let q = Quat([
                lcg(&mut state),
                lcg(&mut state),
                lcg(&mut state),
                lcg(&mut state),
            ])
            .normalized();
            let p = l.project(q);
            assert!(l.contains(p), "{:?} -> excess {}", q.0, l.excess(p));
            assert_eq!(l.project(p), p, "idempotent, bitwise");
        }
        // A disjoint box and disc has no legal rotation at all; the fallback still returns
        // one inside the ball rather than a wrapped rotation.
        let empty = Limits::new([3.1, 3.2], [3.1, 3.2], [-0.5, 0.5]);
        let p = empty.project(compose([3.15, 3.15, 0.0]));
        let a = decompose(p);
        assert!(
            (a[0] * a[0] + a[1] * a[1]).sqrt() <= MAX_SWING + 1e-5,
            "{a:?}"
        );
    }

    /// Over random rotations and every shipped-shaped box: in the box, idempotent, and never
    /// further from the input than the per-component clamp was.
    #[test]
    fn project_never_moves_further_than_the_old_component_clamp() {
        let boxes = [
            shoulder(),
            Limits::new([-0.5, 2.9], [-1.5, 1.5], [-PI, PI]),
            Limits::new([0.0, 1.0], [-0.2, 0.2], [-0.5, 0.5]),
            Limits::new([-PI, PI], [-0.2, 0.2], [-PI, PI]),
        ];
        let mut state = 3u64;
        let mut worst_excess = 0.0f32;
        let mut worst_regression = 0.0f32;
        for l in boxes {
            for _ in 0..5000 {
                let q = Quat([
                    lcg(&mut state),
                    lcg(&mut state),
                    lcg(&mut state),
                    lcg(&mut state),
                ])
                .normalized();
                let p = l.project(q);
                worst_excess = worst_excess.max(l.excess(p));
                assert_eq!(l.project(p), p);
                // Compared in the metric the projection is defined under, not with
                // `angle_to`, whose `acos` of an f32 dot has a noise floor near 9e-4 rad.
                let a = decompose(q);
                worst_regression = worst_regression.max(
                    chart_distance(a, decompose(p))
                        - chart_distance(a, decompose(old_clamp(&l, q))),
                );
            }
        }
        // Measured: the projection is never the worse of the two on these boxes — the worst
        // regression is **0** — and on the shipped rig it is the same function (see SPEC.md).
        // The worst excess is 6.4e-5 and is not a residue of `compose`: it is an input that
        // was already inside the box to within `IN_BOX` and so was returned untouched.
        assert!(worst_excess < IN_BOX, "worst excess {worst_excess}");
        assert!(
            worst_regression < 1e-5,
            "the projection moved further than the old clamp by {worst_regression}"
        );
    }

    #[test]
    fn clamps_each_component() {
        let l = Limits::new([0.0, 1.0], [-0.2, 0.2], [-0.5, 0.5]);
        let q = compose([1.5, 0.1, -0.9]);
        let c = decompose(l.clamp(q));
        assert!(
            (c[0] - 1.0).abs() < 1e-4 && (c[1] - 0.1).abs() < 1e-4 && (c[2] + 0.5).abs() < 1e-4
        );
        assert!(l.contains(l.clamp(q)));
        assert!((l.excess(q) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn unlimited_leaves_rotation_alone() {
        let l = Limits::new([-PI, PI], [-PI, PI], [-PI, PI]);
        let q = Quat::from_axis_angle([1.0, 1.0, 0.0], 2.5);
        assert_eq!(l.clamp(q), q);
        assert_eq!(l.scaled(0.5), l);
    }
}
