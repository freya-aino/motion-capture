//! Swing/twist joint limits. Twist is about the bone axis (local Y); swing is the remaining
//! rotation, bounded per component about local X and Z.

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

/// `(swing x, swing z, twist)` angles of a local rotation.
pub fn decompose(q: Quat) -> [f32; 3] {
    let (swing, twist) = q.canonical().swing_twist(Y);
    let s = swing.canonical().to_rotation_vector();
    let t = twist.canonical();
    let angle = 2.0 * t.0[1].atan2(t.0[3]);
    [s[0], s[2], wrap(angle)]
}

/// Inverse of [`decompose`].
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
        self.excess(q) <= 1e-4
    }

    /// Largest angle (radians) by which any component exceeds its range.
    pub fn excess(&self, q: Quat) -> f32 {
        if self.is_unlimited() {
            return 0.0;
        }
        let a = decompose(q);
        self.ranges()
            .iter()
            .zip(a)
            .map(|(r, v)| (r[0] - v).max(v - r[1]).max(0.0))
            .fold(0.0, f32::max)
    }

    /// Nearest rotation (per component) inside the limits.
    pub fn clamp(&self, q: Quat) -> Quat {
        if self.is_unlimited() {
            return q;
        }
        let a = decompose(q);
        let r = self.ranges();
        let c: [f32; 3] = std::array::from_fn(|i| a[i].clamp(r[i][0], r[i][1]));
        if c == a { q } else { compose(c) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
