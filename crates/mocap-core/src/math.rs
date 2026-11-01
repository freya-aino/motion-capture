//! Minimal quaternion maths. Convention: `[x, y, z, w]`, right-handed, Y-up (spec 02).

pub type Vec3 = [f32; 3];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat(pub [f32; 4]);

impl Quat {
    pub const IDENTITY: Quat = Quat([0.0, 0.0, 0.0, 1.0]);

    pub fn norm(self) -> f32 {
        self.0.iter().map(|c| c * c).sum::<f32>().sqrt()
    }

    pub fn normalized(self) -> Quat {
        let n = self.norm();
        if n == 0.0 {
            return Quat::IDENTITY;
        }
        Quat(self.0.map(|c| c / n))
    }

    pub fn conjugate(self) -> Quat {
        let [x, y, z, w] = self.0;
        Quat([-x, -y, -z, w])
    }

    /// Rotate a vector by this (unit) quaternion.
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let p = Quat([v[0], v[1], v[2], 0.0]);
        let r = self * p * self.conjugate();
        [r.0[0], r.0[1], r.0[2]]
    }

    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Quat {
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if n == 0.0 {
            return Quat::IDENTITY;
        }
        let (s, c) = (angle * 0.5).sin_cos();
        Quat([axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, c])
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    fn close(a: Vec3, b: Vec3) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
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
}
