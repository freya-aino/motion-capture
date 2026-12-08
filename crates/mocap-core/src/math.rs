//! Quaternion, dual-quaternion and rigid-transform maths.
//!
//! Convention: `[x, y, z, w]` quaternions, right-handed, Y-up, metres (see README.md).
//! Everything here is allocation-free so it can run on the Live hot path.

use serde::{Deserialize, Serialize};
use std::ops::Neg;

pub type Vec3 = [f32; 3];

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn length(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

pub fn distance(a: Vec3, b: Vec3) -> f32 {
    length(sub(a, b))
}

/// Unit vector, or zero for a zero input.
pub fn normalize(a: Vec3) -> Vec3 {
    let n = length(a);
    if n == 0.0 {
        [0.0; 3]
    } else {
        scale(a, 1.0 / n)
    }
}

pub fn lerp(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    add(a, scale(sub(b, a), t))
}

/// Any unit vector perpendicular to `a` (which must be non-zero).
pub fn any_perpendicular(a: Vec3) -> Vec3 {
    let helper = if a[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    normalize(cross(a, helper))
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Quat(pub [f32; 4]);

impl Default for Quat {
    fn default() -> Self {
        Quat::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Quat = Quat([0.0, 0.0, 0.0, 1.0]);

    pub fn norm(self) -> f32 {
        self.0.iter().map(|c| c * c).sum::<f32>().sqrt()
    }

    pub fn normalized(self) -> Quat {
        let n = self.norm();
        if n == 0.0 || !n.is_finite() {
            return Quat::IDENTITY;
        }
        Quat(self.0.map(|c| c / n))
    }

    pub fn conjugate(self) -> Quat {
        let [x, y, z, w] = self.0;
        Quat([-x, -y, -z, w])
    }

    /// Inverse of a unit quaternion (its conjugate).
    pub fn inverse(self) -> Quat {
        self.conjugate()
    }

    pub fn dot(self, o: Quat) -> f32 {
        self.0.iter().zip(o.0).map(|(a, b)| a * b).sum()
    }

    /// Same rotation with `w >= 0`.
    pub fn canonical(self) -> Quat {
        if self.0[3] < 0.0 { self.neg() } else { self }
    }

    pub fn vector(self) -> Vec3 {
        [self.0[0], self.0[1], self.0[2]]
    }

    /// Rotate a vector by this (unit) quaternion.
    pub fn rotate(self, v: Vec3) -> Vec3 {
        // v' = v + 2w (q x v) + 2 q x (q x v)
        let q = self.vector();
        let w = self.0[3];
        let t = scale(cross(q, v), 2.0);
        add(add(v, scale(t, w)), cross(q, t))
    }

    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Quat {
        let n = length(axis);
        if n == 0.0 {
            return Quat::IDENTITY;
        }
        let (s, c) = (angle * 0.5).sin_cos();
        Quat([axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, c])
    }

    /// `(unit axis, angle in [0, pi])`; the axis is arbitrary for the identity.
    pub fn to_axis_angle(self) -> (Vec3, f32) {
        let q = self.normalized().canonical();
        let s = length(q.vector());
        if s < 1e-8 {
            return ([1.0, 0.0, 0.0], 0.0);
        }
        (scale(q.vector(), 1.0 / s), 2.0 * s.atan2(q.0[3]))
    }

    /// Exponential map: rotation vector (axis * angle) to quaternion.
    pub fn from_rotation_vector(v: Vec3) -> Quat {
        let angle = length(v);
        if angle < 1e-8 {
            // First-order expansion keeps the map smooth through zero.
            return Quat([v[0] * 0.5, v[1] * 0.5, v[2] * 0.5, 1.0]).normalized();
        }
        Quat::from_axis_angle(v, angle)
    }

    /// Logarithm map: quaternion to rotation vector with angle in `[0, pi]`.
    pub fn to_rotation_vector(self) -> Vec3 {
        let (axis, angle) = self.to_axis_angle();
        scale(axis, angle)
    }

    /// Shortest-arc rotation taking direction `from` onto direction `to`.
    pub fn between(from: Vec3, to: Vec3) -> Quat {
        let a = normalize(from);
        let b = normalize(to);
        let d = dot(a, b);
        if d < -0.999_999 {
            return Quat::from_axis_angle(any_perpendicular(a), std::f32::consts::PI);
        }
        let c = cross(a, b);
        Quat([c[0], c[1], c[2], 1.0 + d]).normalized()
    }

    /// Spherical linear interpolation along the shorter arc.
    pub fn slerp(self, other: Quat, t: f32) -> Quat {
        let mut b = other;
        let mut d = self.dot(b);
        if d < 0.0 {
            b = b.neg();
            d = -d;
        }
        if d > 0.9995 {
            let r = Quat(std::array::from_fn(|i| {
                self.0[i] + (b.0[i] - self.0[i]) * t
            }));
            return r.normalized();
        }
        let theta = d.clamp(-1.0, 1.0).acos();
        let s = theta.sin();
        let wa = ((1.0 - t) * theta).sin() / s;
        let wb = (t * theta).sin() / s;
        Quat(std::array::from_fn(|i| self.0[i] * wa + b.0[i] * wb))
    }

    /// Angle in radians between two rotations.
    pub fn angle_to(self, other: Quat) -> f32 {
        let d = self.dot(other).abs().clamp(0.0, 1.0);
        2.0 * d.acos()
    }

    /// Split into `(swing, twist)` with `self = swing * twist`, twist about the unit `axis`.
    pub fn swing_twist(self, axis: Vec3) -> (Quat, Quat) {
        let q = self.normalized();
        let p = scale(axis, dot(q.vector(), axis));
        let twist = Quat([p[0], p[1], p[2], q.0[3]]);
        let twist = if twist.norm() < 1e-8 {
            Quat::IDENTITY
        } else {
            twist.normalized()
        };
        (q * twist.conjugate(), twist)
    }

    /// Row-major 3x3 rotation matrix.
    pub fn to_matrix(self) -> [[f32; 3]; 3] {
        let [x, y, z, w] = self.0;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// From a row-major 3x3 rotation matrix (Shepperd's method).
    pub fn from_matrix(m: [[f32; 3]; 3]) -> Quat {
        let tr = m[0][0] + m[1][1] + m[2][2];
        let q = if tr > 0.0 {
            let s = (tr + 1.0).sqrt() * 2.0;
            [
                (m[2][1] - m[1][2]) / s,
                (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s,
                0.25 * s,
            ]
        } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
            let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
            [
                0.25 * s,
                (m[0][1] + m[1][0]) / s,
                (m[0][2] + m[2][0]) / s,
                (m[2][1] - m[1][2]) / s,
            ]
        } else if m[1][1] > m[2][2] {
            let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
            [
                (m[0][1] + m[1][0]) / s,
                0.25 * s,
                (m[1][2] + m[2][1]) / s,
                (m[0][2] - m[2][0]) / s,
            ]
        } else {
            let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
            [
                (m[0][2] + m[2][0]) / s,
                (m[1][2] + m[2][1]) / s,
                0.25 * s,
                (m[1][0] - m[0][1]) / s,
            ]
        };
        Quat(q).normalized()
    }

    /// Euler angles (radians) applied in the given order, each about a fixed (extrinsic) axis
    /// in the order listed, which equals Blender's `rotation_mode` of the same name.
    pub fn from_euler(order: EulerOrder, angles: Vec3) -> Quat {
        let axis = |i: usize| -> Quat {
            let mut a = [0.0; 3];
            a[i] = 1.0;
            Quat::from_axis_angle(a, angles[i])
        };
        let [a, b, c] = order.axes();
        axis(c) * axis(b) * axis(a)
    }

    /// Inverse of [`Quat::from_euler`]; the middle angle is in `[-pi/2, pi/2]`.
    pub fn to_euler(self, order: EulerOrder) -> Vec3 {
        let m = self.normalized().to_matrix();
        let [i, j, k] = order.axes();
        // Even permutations of (0, 1, 2) are cyclic.
        let sign = if (j + 3 - i) % 3 == 1 { 1.0 } else { -1.0 };
        let mut out = [0.0; 3];
        out[j] = (-sign * m[k][i]).clamp(-1.0, 1.0).asin();
        if m[k][i].abs() < 0.999_999 {
            out[i] = (sign * m[k][j]).atan2(m[k][k]);
            out[k] = (sign * m[j][i]).atan2(m[i][i]);
        } else {
            // Gimbal lock: put everything into the first angle.
            out[i] = (-sign * m[j][k]).atan2(m[j][j]);
            out[k] = 0.0;
        }
        out
    }
}

impl std::ops::Neg for Quat {
    type Output = Quat;

    /// Flips all four components: the same rotation, opposite sign.
    fn neg(self) -> Quat {
        Quat(self.0.map(|c| -c))
    }
}

impl std::ops::Mul for Quat {
    type Output = Quat;

    /// Hamilton product `self * rhs` (apply `rhs` first, then `self`).
    fn mul(self, rhs: Quat) -> Quat {
        let [ax, ay, az, aw] = self.0;
        let [bx, by, bz, bw] = rhs.0;
        Quat([
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ])
    }
}

/// Euler rotation order, named like Blender's `rotation_mode` (first letter applied first).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EulerOrder {
    #[default]
    XYZ,
    XZY,
    YXZ,
    YZX,
    ZXY,
    ZYX,
}

impl EulerOrder {
    fn axes(self) -> [usize; 3] {
        match self {
            EulerOrder::XYZ => [0, 1, 2],
            EulerOrder::XZY => [0, 2, 1],
            EulerOrder::YXZ => [1, 0, 2],
            EulerOrder::YZX => [1, 2, 0],
            EulerOrder::ZXY => [2, 0, 1],
            EulerOrder::ZYX => [2, 1, 0],
        }
    }
}

/// Rigid transform: rotate, then translate.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rigid {
    pub rotation: Quat,
    pub translation: Vec3,
}

impl Default for Rigid {
    fn default() -> Self {
        Rigid::IDENTITY
    }
}

impl Rigid {
    pub const IDENTITY: Rigid = Rigid {
        rotation: Quat::IDENTITY,
        translation: [0.0; 3],
    };

    pub fn new(rotation: Quat, translation: Vec3) -> Rigid {
        Rigid {
            rotation,
            translation,
        }
    }

    pub fn apply(&self, p: Vec3) -> Vec3 {
        add(self.rotation.rotate(p), self.translation)
    }

    pub fn inverse(&self) -> Rigid {
        let r = self.rotation.inverse();
        Rigid::new(r, scale(r.rotate(self.translation), -1.0))
    }

    pub fn to_dual(&self) -> DualQuat {
        DualQuat::from_rigid(self.rotation, self.translation)
    }
}

impl std::ops::Mul for Rigid {
    type Output = Rigid;

    /// `self * rhs`: apply `rhs` first.
    fn mul(self, rhs: Rigid) -> Rigid {
        Rigid::new(self.rotation * rhs.rotation, self.apply(rhs.translation))
    }
}

/// Unit dual quaternion `real + eps * dual` for rigid transforms (roadmap "double-quaternion, 6DoF").
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DualQuat {
    pub real: Quat,
    pub dual: Quat,
}

impl DualQuat {
    pub const IDENTITY: DualQuat = DualQuat {
        real: Quat::IDENTITY,
        dual: Quat([0.0; 4]),
    };

    pub fn from_rigid(rotation: Quat, translation: Vec3) -> DualQuat {
        let t = Quat([translation[0], translation[1], translation[2], 0.0]);
        let d = t * rotation;
        DualQuat {
            real: rotation,
            dual: Quat(d.0.map(|c| c * 0.5)),
        }
    }

    pub fn rotation(&self) -> Quat {
        self.real
    }

    pub fn translation(&self) -> Vec3 {
        let t = self.dual * self.real.conjugate();
        [t.0[0] * 2.0, t.0[1] * 2.0, t.0[2] * 2.0]
    }

    pub fn to_rigid(&self) -> Rigid {
        Rigid::new(self.real, self.translation())
    }

    /// Normalise so `real` is unit and orthogonal to `dual`.
    pub fn normalized(&self) -> DualQuat {
        let n = self.real.norm();
        if n == 0.0 {
            return DualQuat::IDENTITY;
        }
        let real = Quat(self.real.0.map(|c| c / n));
        let dual = Quat(self.dual.0.map(|c| c / n));
        let d = real.dot(dual);
        DualQuat {
            real,
            dual: Quat(std::array::from_fn(|i| dual.0[i] - real.0[i] * d)),
        }
    }

    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.to_rigid().apply(p)
    }

    /// Dual-quaternion linear blending (normalised), the standard skinning blend.
    pub fn blend(items: &[(DualQuat, f32)]) -> DualQuat {
        let Some((first, _)) = items.first() else {
            return DualQuat::IDENTITY;
        };
        let mut real = [0.0f32; 4];
        let mut dual = [0.0f32; 4];
        for (dq, w) in items {
            let sign = if dq.real.dot(first.real) < 0.0 {
                -1.0
            } else {
                1.0
            };
            for i in 0..4 {
                real[i] += dq.real.0[i] * w * sign;
                dual[i] += dq.dual.0[i] * w * sign;
            }
        }
        DualQuat {
            real: Quat(real),
            dual: Quat(dual),
        }
        .normalized()
    }
}

impl std::ops::Mul for DualQuat {
    type Output = DualQuat;

    fn mul(self, rhs: DualQuat) -> DualQuat {
        let a = self.real * rhs.dual;
        let b = self.dual * rhs.real;
        DualQuat {
            real: self.real * rhs.real,
            dual: Quat(std::array::from_fn(|i| a.0[i] + b.0[i])),
        }
    }
}

/// Coordinate conversion at the edges: Blender is Z-up with characters facing -Y,
/// this system is Y-up with characters facing +Z. The map is `(x, y, z)_blender -> (x, z, -y)`.
pub mod blender {
    use super::{Quat, Vec3};

    /// The rotation taking Blender axes onto ours (-90 degrees about X).
    pub fn axis_rotation() -> Quat {
        Quat::from_axis_angle([1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_2)
    }

    pub fn position_from_blender(p: Vec3) -> Vec3 {
        [p[0], p[2], -p[1]]
    }

    pub fn position_to_blender(p: Vec3) -> Vec3 {
        [p[0], -p[2], p[1]]
    }

    /// A world-space orientation expressed in Blender axes, re-expressed in ours.
    pub fn rotation_from_blender(q: Quat) -> Quat {
        let c = axis_rotation();
        c * q * c.conjugate()
    }

    pub fn rotation_to_blender(q: Quat) -> Quat {
        let c = axis_rotation();
        c.conjugate() * q * c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, PI};

    fn close(a: Vec3, b: Vec3) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    fn qclose(a: Quat, b: Quat) -> bool {
        a.angle_to(b) < 1e-3
    }

    #[test]
    fn rotates_x_to_y_about_z() {
        let q = Quat::from_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2);
        assert!(close(q.rotate([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0]));
    }

    #[test]
    fn conjugate_inverts_unit_rotation() {
        let q = Quat::from_axis_angle([1.0, 2.0, 3.0], 0.7);
        let id = q * q.conjugate();
        assert!(close([id.0[0], id.0[1], id.0[2]], [0.0; 3]));
        assert!((id.0[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn zero_quat_normalizes_to_identity() {
        assert_eq!(Quat([0.0; 4]).normalized(), Quat::IDENTITY);
    }

    #[test]
    fn rotation_vector_round_trip() {
        for v in [[0.3, -0.2, 0.9], [0.0, 0.0, 1e-9], [PI - 1e-3, 0.0, 0.0]] {
            let q = Quat::from_rotation_vector(v);
            assert!(qclose(
                Quat::from_rotation_vector(q.to_rotation_vector()),
                q
            ));
        }
    }

    #[test]
    fn between_maps_directions_including_opposite() {
        for (a, b) in [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
            ([1.0, 2.0, 3.0], [-3.0, 0.5, 1.0]),
        ] {
            let q = Quat::between(a, b);
            assert!(close(q.rotate(normalize(a)), normalize(b)));
        }
    }

    #[test]
    fn slerp_endpoints_and_midpoint() {
        let a = Quat::IDENTITY;
        let b = Quat::from_axis_angle([0.0, 1.0, 0.0], 1.0);
        assert!(qclose(a.slerp(b, 0.0), a));
        assert!(qclose(a.slerp(b, 1.0), b));
        assert!(qclose(
            a.slerp(b, 0.5),
            Quat::from_axis_angle([0.0, 1.0, 0.0], 0.5)
        ));
    }

    #[test]
    fn swing_twist_recomposes() {
        let q = Quat::from_axis_angle([0.3, 0.8, -0.2], 1.1);
        let axis = [0.0, 1.0, 0.0];
        let (swing, twist) = q.swing_twist(axis);
        assert!(qclose(swing * twist, q));
        // Twist is purely about the axis, swing leaves no rotation about it.
        let tv = twist.vector();
        assert!(tv[0].abs() < 1e-6 && tv[2].abs() < 1e-6);
        assert!(swing.vector()[1].abs() < 1e-5);
    }

    #[test]
    fn matrix_round_trip() {
        for q in [
            Quat::from_axis_angle([1.0, 0.0, 0.0], 3.0),
            Quat::from_axis_angle([0.2, -0.5, 0.7], 2.0),
            Quat::from_axis_angle([0.0, 0.0, 1.0], PI),
        ] {
            assert!(qclose(Quat::from_matrix(q.to_matrix()), q));
        }
    }

    #[test]
    fn euler_xyz_applies_x_first() {
        let q = Quat::from_euler(EulerOrder::XYZ, [FRAC_PI_2, 0.0, FRAC_PI_2]);
        // X first takes y to z; then Z leaves z alone.
        assert!(close(q.rotate([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]));
    }

    #[test]
    fn euler_round_trip_in_every_order() {
        let orders = [
            EulerOrder::XYZ,
            EulerOrder::XZY,
            EulerOrder::YXZ,
            EulerOrder::YZX,
            EulerOrder::ZXY,
            EulerOrder::ZYX,
        ];
        for o in orders {
            for a in [[0.3, -0.5, 1.2], [-2.0, 0.2, 0.1], [0.0, 1.5, -3.0]] {
                let q = Quat::from_euler(o, a);
                let back = Quat::from_euler(o, q.to_euler(o));
                assert!(qclose(q, back), "{o:?} {a:?}");
            }
            let lock = Quat::from_euler(o, {
                let mut v = [0.2, 0.2, 0.2];
                v[o.axes()[1]] = FRAC_PI_2;
                v
            });
            assert!(
                qclose(Quat::from_euler(o, lock.to_euler(o)), lock),
                "{o:?} gimbal"
            );
        }
    }

    #[test]
    fn rigid_compose_and_inverse() {
        let a = Rigid::new(Quat::from_axis_angle([0.0, 1.0, 0.0], 0.4), [1.0, 2.0, 3.0]);
        let b = Rigid::new(
            Quat::from_axis_angle([1.0, 0.0, 0.0], -0.9),
            [0.5, 0.0, -1.0],
        );
        let p = [0.3, 0.2, 0.1];
        assert!(close((a * b).apply(p), a.apply(b.apply(p))));
        assert!(close((a * a.inverse()).apply(p), p));
    }

    #[test]
    fn dual_quat_matches_rigid() {
        let a = Rigid::new(
            Quat::from_axis_angle([0.0, 1.0, 1.0], 0.8),
            [1.0, -2.0, 0.5],
        );
        let b = Rigid::new(Quat::from_axis_angle([1.0, 0.0, 0.0], 0.3), [0.0, 1.0, 2.0]);
        let p = [0.4, -0.7, 2.0];
        assert!(close(a.to_dual().apply(p), a.apply(p)));
        assert!(close(a.to_dual().translation(), a.translation));
        assert!(close(
            (a.to_dual() * b.to_dual()).apply(p),
            (a * b).apply(p)
        ));
        let blended = DualQuat::blend(&[(a.to_dual(), 1.0), (a.to_dual(), 1.0)]);
        assert!(close(blended.apply(p), a.apply(p)));
    }

    #[test]
    fn blender_conversion_round_trips_and_maps_up() {
        let p = [1.0, 2.0, 3.0];
        assert!(close(
            blender::position_to_blender(blender::position_from_blender(p)),
            p
        ));
        // Blender up (+Z) is our up (+Y); Blender forward (-Y) is our +Z.
        assert!(close(
            blender::position_from_blender([0.0, 0.0, 1.0]),
            [0.0, 1.0, 0.0]
        ));
        assert!(close(
            blender::position_from_blender([0.0, -1.0, 0.0]),
            [0.0, 0.0, 1.0]
        ));
        let c = blender::axis_rotation();
        assert!(close(c.rotate([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]));
        // A rotation about Blender Z is a rotation about our Y.
        let qb = Quat::from_axis_angle([0.0, 0.0, 1.0], 0.5);
        let q = blender::rotation_from_blender(qb);
        assert!(qclose(q, Quat::from_axis_angle([0.0, 1.0, 0.0], 0.5)));
        assert!(qclose(blender::rotation_to_blender(q), qb));
    }
}
