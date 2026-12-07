//! Device selection, the one place a Burn device is constructed.
//!
//! Burn 0.22 is used backend-erased here (`Tensor<4>` rather than `Tensor<B, D>`), so there is
//! no backend type to thread through the workspace: choosing a backend is a compile-time
//! feature choice, and choosing a *device* is the runtime decision this module owns.
//!
//! Which kinds exist depends on the features the crate was built with. `flex` (CPU) is the
//! default and is always present; `wgpu` adds [`DeviceKind::Gpu`]. Asking for a kind that was
//! not compiled in falls back to the CPU rather than failing, so callers can prefer the GPU
//! unconditionally.

use burn::tensor::Device;

/// A device family, independent of which Burn backend provides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Pure-Rust CPU backend. Always available, and the reference for tests.
    Cpu,
    /// Vendor-agnostic GPU backend (Vulkan / Metal / DX12). Needs the `wgpu` feature.
    Gpu,
}

/// The device kinds this build can actually use, most preferred first.
pub fn available() -> &'static [DeviceKind] {
    #[cfg(feature = "wgpu")]
    {
        &[DeviceKind::Gpu, DeviceKind::Cpu]
    }
    #[cfg(not(feature = "wgpu"))]
    {
        &[DeviceKind::Cpu]
    }
}

/// The kind to use when the caller has no preference: the GPU when this build has one.
pub fn default_device() -> DeviceKind {
    available()[0]
}

/// Constructs a device of `kind`, falling back to the CPU when that kind was not compiled in.
///
/// The fallback is deliberate: a caller that prefers the GPU should not have to know whether
/// this build has one. Use [`available`] to find out before reporting what is in use.
pub fn device(kind: DeviceKind) -> Device {
    match kind {
        DeviceKind::Gpu => gpu_device(),
        DeviceKind::Cpu => Device::flex(),
    }
}

// `burn::tensor::DeviceKind` is Burn's adapter selector and has nothing to do with the
// [`DeviceKind`] above: `DefaultDevice` lets wgpu's own heuristics pick the adapter. The
// constructor is lazy, so a machine with no driver fails at first use rather than here —
// [`crate::smoke`] is what answers whether there is one.
#[cfg(feature = "wgpu")]
fn gpu_device() -> Device {
    Device::wgpu(burn::tensor::DeviceKind::DefaultDevice)
}

#[cfg(not(feature = "wgpu"))]
fn gpu_device() -> Device {
    Device::flex()
}

/// A device set up for training: autodiff enabled and the RNG seeded.
///
/// Burn's seed is global to the device, so two trainers sharing a device also share the
/// generator. Tests that assert on initial weights must therefore serialise against each other.
pub fn train_device(kind: DeviceKind, seed: u64) -> Device {
    let device = device(kind).autodiff();
    device.seed(seed);
    device
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cpu_is_always_available_and_is_the_fallback() {
        assert!(available().contains(&DeviceKind::Cpu));
        // Asking for a GPU never fails, even without the feature.
        let _ = device(DeviceKind::Gpu);
        let _ = device(DeviceKind::Cpu);
    }

    #[test]
    fn the_default_device_is_the_most_preferred_available_one() {
        assert_eq!(default_device(), available()[0]);
    }

    #[test]
    fn available_lists_the_gpu_first_only_when_compiled_in() {
        let has_gpu = available().contains(&DeviceKind::Gpu);
        assert_eq!(has_gpu, cfg!(feature = "wgpu"));
        if has_gpu {
            assert_eq!(available()[0], DeviceKind::Gpu);
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_random_tensor() {
        let _guard = crate::seed_guard();
        let draw = |seed| {
            let device = train_device(DeviceKind::Cpu, seed);
            burn::tensor::Tensor::<1>::random([8], burn::tensor::Distribution::Default, &device)
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("f32 data")
        };
        assert_eq!(draw(7), draw(7));
        assert_ne!(draw(7), draw(8));
    }
}
