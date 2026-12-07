//! The Canonical Rig: reference humanoid skeleton, forward kinematics, the IK setup and the
//! canonical solve (see SPEC.md). Neutral crate: depends on `mocap-core` only.

pub mod canonical;
pub mod deformation;
pub mod ik;
pub mod kinematics;
pub mod limits;
pub mod linalg;
pub mod rig;
pub mod solver;

pub use kinematics::{WorldPose, fk, fk_into, rest_pose};
pub use rig::{Group, Profile, Rig};

/// Deterministic generators for invariant tests, shared with the crates that build on the
/// rig. Behind the `testutil` feature and outside the public API guarantee: it exists so
/// that the mapper crates assert against *these* limit semantics rather than a stale copy.
#[cfg(any(test, feature = "testutil"))]
pub mod testutil {
    use crate::rig::Rig;
    use mocap_core::math::Quat;
    use mocap_core::pose::Pose;

    /// Small deterministic generator for test poses.
    pub struct Lcg(pub u64);

    impl Lcg {
        /// The next value in `[0, 1)`.
        pub fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
        }

        /// The next value in `[lo, hi)`.
        pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next_f32()
        }
    }

    /// A random pose inside the hard limits, with each component at most `amount` of its range.
    pub fn random_pose(rig: &Rig, rng: &mut Lcg, amount: f32) -> Pose {
        let mut p = crate::kinematics::rest_pose(rig);
        for (i, j) in rig.joints.iter().enumerate() {
            if i == 0 {
                p.rotations[0] = Quat::from_rotation_vector([
                    rng.range(-0.3, 0.3),
                    rng.range(-3.0, 3.0),
                    rng.range(-0.3, 0.3),
                ]);
                continue;
            }
            let l = j.hard.scaled(amount);
            let a = [
                rng.range(l.x[0], l.x[1]),
                rng.range(l.z[0], l.z[1]),
                rng.range(l.twist[0], l.twist[1]),
            ];
            p.rotations[i] = crate::limits::compose(a);
        }
        p.root_position = [rng.range(-1.0, 1.0), 1.0, rng.range(-1.0, 1.0)];
        p
    }
}
