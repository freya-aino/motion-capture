//! The seam every simulator sits behind.
//!
//! One trait for all of them (SPEC.md, "Simulation backends"): the dependency-free
//! [`crate::KinematicBackend`] used in CI, the Rapier multibody backend, and later the
//! GPU-parallel simulator. Backends are batched: `envs()` environments share one [`Body`] and
//! step together, which is what the GPU backend needs and what a single-environment Live run
//! degenerates to.

use crate::{Action, Body, BodyState, ContactPoint};
use mocap_core::math::Vec3;

/// An external wrench on the free root link, in world axes (`DEC-41`'s refinement layer).
///
/// This is **residual force control**: the help a refiner gives the body so it can follow a
/// reference it could not follow under its own joint actuators alone — most plainly, a
/// reference that balances without a trained balance policy, or one that floats. It is not
/// hidden: whoever applies it can report it, and how much of it a reference needs is the
/// measure of how far that reference is from something the body could do unaided
/// ([`crate::align`]). The force acts at the root link's centre of mass; the torque is about it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RootWrench {
    /// Newtons, world axes.
    pub force: Vec3,
    /// Newton metres, world axes.
    pub torque: Vec3,
}

/// Whether a fall is reachable in a backend at all, and why not when it is not (`PHY-9`).
///
/// This is a statement about the **simulator**, not about a policy or a run: a backend with no
/// constraint solver and no free-base rotation cannot produce the state [`crate::fallen`] is
/// looking for, however badly a policy behaves. A consumer that counts falls needs it in order
/// to tell a run in which nothing fell from a run in which nothing *could* fall — the two are
/// the same number and not the same claim.
///
/// It lives here, beside [`PhysicsBackend::fall_reachability`], rather than in the consumer
/// that reads it: `mocap-rl` carried a local `FallCapable` trait with one implementation until
/// `RL-11`/`PHY-9` moved the declaration onto the trait, and a backend written outside this
/// workspace could be handed to a consumer that had never been told whether falls happen in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallReachability {
    /// A fall is producible, so counting them measures something.
    Reachable,
    /// It is not, and this is why. A fall rate from such a backend is a structural zero, and
    /// the reason travels verbatim into whatever reports the absence of a number.
    Unreachable(&'static str),
}

impl FallReachability {
    pub fn is_reachable(&self) -> bool {
        matches!(self, FallReachability::Reachable)
    }
}

/// Why a backend that does not implement [`PhysicsBackend::fall_reachability`] reports falls as
/// unreachable rather than reachable.
///
/// The default has to be the answer that **cannot be mistaken for a measurement** (`PHY-9`):
/// `Reachable` would turn a backend's silence into a fall rate of zero, which is exactly the
/// structural zero the type exists to remove, while `Unreachable` makes the rate absent until
/// someone declares otherwise. A backend that can fall says so in one line; one that says
/// nothing is read as not having answered.
pub const UNDECLARED_FALL_REACHABILITY: &str = "this backend does not declare whether a fall is reachable in it \
     (PhysicsBackend::fall_reachability), so a count of falls on it is not a measurement";

/// Every `env` argument must be below [`PhysicsBackend::envs`]; a backend may panic otherwise.
pub trait PhysicsBackend {
    type Error: std::error::Error;

    /// Whether [`crate::fallen`]'s criteria are reachable in this backend at all (`PHY-9`).
    ///
    /// Part of what a backend declares about itself, like [`PhysicsBackend::envs`]: a
    /// kinematic stand-in that lifts the whole body out of the ground plane and never rotates
    /// the free base cannot put the root below a fraction of its rest height or tilt it past
    /// an angle, so a fall rate measured on it is a property of the simulator and not of the
    /// policy. [`crate::KinematicBackend`] answers [`FallReachability::Unreachable`] with
    /// [`crate::KINEMATIC_CANNOT_FALL`]; a solver that can drop a body answers
    /// [`FallReachability::Reachable`].
    ///
    /// **The default is `Unreachable`** ([`UNDECLARED_FALL_REACHABILITY`]) and deliberately
    /// so: a backend that has not answered has not said falls are measurable, and a consumer
    /// must report their absence rather than a zero.
    fn fall_reachability(&self) -> FallReachability {
        FallReachability::Unreachable(UNDECLARED_FALL_REACHABILITY)
    }

    /// The body every environment simulates. Shared, so `desc_hash` identifies the whole batch.
    fn body(&self) -> &Body;

    /// Number of parallel environments; at least 1.
    fn envs(&self) -> usize;

    /// Start a new episode in `env` from `state`: velocities, contacts and the clock as given.
    fn reset(&mut self, env: usize, state: &BodyState);

    /// Overwrite the state of `env` without ending the episode (used for replay and for
    /// resetting to a reference frame mid-episode).
    fn set_state(&mut self, env: usize, state: &BodyState);

    fn state(&self, env: usize) -> &BodyState;

    /// Advance every environment by `dt` seconds under one action each (`actions.len()` must
    /// equal `envs()`).
    fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), Self::Error>;

    /// Contacts of `env` as of the last [`PhysicsBackend::step`].
    fn contacts(&self, env: usize) -> &[ContactPoint];

    /// Whether this backend honours [`PhysicsBackend::set_root_wrench`].
    ///
    /// A declaration, like [`PhysicsBackend::fall_reachability`], and for the same reason
    /// **the default is the answer that cannot be mistaken for help given**: `false`. A backend
    /// that silently ignored the wrench would leave a refiner believing the body was being held
    /// on the reference while it fell, so a consumer that needs it refuses a backend that has
    /// not declared it ([`crate::align::Aligner::new`]).
    fn supports_root_wrench(&self) -> bool {
        false
    }

    /// Apply `wrench` to the root of `env` throughout the **next** [`PhysicsBackend::step`]
    /// only; it is cleared after that step, so a stale wrench is never carried forward.
    ///
    /// The default ignores it, and [`PhysicsBackend::supports_root_wrench`] says so.
    fn set_root_wrench(&mut self, _env: usize, _wrench: RootWrench) {}
}

/// A boxed backend is a backend, so a consumer can choose one at run time — the daemon picks
/// `KinematicBackend` or `RapierBackend` per configuration — and still hand it to code generic
/// over the trait ([`crate::align::Aligner`]). Every method forwards; nothing is defaulted, so
/// a box never answers differently from what it holds.
impl<B: PhysicsBackend + ?Sized> PhysicsBackend for Box<B> {
    type Error = B::Error;
    fn fall_reachability(&self) -> FallReachability {
        (**self).fall_reachability()
    }
    fn body(&self) -> &Body {
        (**self).body()
    }
    fn envs(&self) -> usize {
        (**self).envs()
    }
    fn reset(&mut self, env: usize, state: &BodyState) {
        (**self).reset(env, state)
    }
    fn set_state(&mut self, env: usize, state: &BodyState) {
        (**self).set_state(env, state)
    }
    fn state(&self, env: usize) -> &BodyState {
        (**self).state(env)
    }
    fn step(&mut self, actions: &[Action], dt: f32) -> Result<(), Self::Error> {
        (**self).step(actions, dt)
    }
    fn contacts(&self, env: usize) -> &[ContactPoint] {
        (**self).contacts(env)
    }
    fn supports_root_wrench(&self) -> bool {
        (**self).supports_root_wrench()
    }
    fn set_root_wrench(&mut self, env: usize, wrench: RootWrench) {
        (**self).set_root_wrench(env, wrench)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PhysicsError;

    /// Compile assertion: the trait stays usable behind a trait object, which is what the
    /// daemon and the RL crate need in order to pick a backend at run time.
    fn _object_safe(_: &dyn PhysicsBackend<Error = PhysicsError>) {}

    /// A backend that declares nothing is read as *not having answered*, never as a backend
    /// where falls happen and none did (`PHY-9`). The one line this test needs is the whole
    /// hazard: a fall rate of zero from such a backend would be indistinguishable from a good
    /// result.
    #[test]
    fn a_backend_that_declares_nothing_says_a_fall_is_unreachable() {
        struct Undeclared;
        impl PhysicsBackend for Undeclared {
            type Error = PhysicsError;
            fn body(&self) -> &Body {
                unimplemented!("not stepped")
            }
            fn envs(&self) -> usize {
                1
            }
            fn reset(&mut self, _env: usize, _state: &BodyState) {}
            fn set_state(&mut self, _env: usize, _state: &BodyState) {}
            fn state(&self, _env: usize) -> &BodyState {
                unimplemented!("not stepped")
            }
            fn step(&mut self, _actions: &[Action], _dt: f32) -> Result<(), Self::Error> {
                Ok(())
            }
            fn contacts(&self, _env: usize) -> &[ContactPoint] {
                &[]
            }
        }
        assert_eq!(
            Undeclared.fall_reachability(),
            FallReachability::Unreachable(UNDECLARED_FALL_REACHABILITY)
        );
        assert!(!Undeclared.fall_reachability().is_reachable());
    }
}
