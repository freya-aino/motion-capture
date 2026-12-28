//! The GPU device smoke check: does a `wgpu` device construct on this machine, and if not, why?
//!
//! Everything GPU-gated in this workspace waits behind that one question, and until now it was
//! answered by inference: [`backend::device`](crate::backend::device) falls back to the CPU when
//! the `wgpu` feature is absent, and a `wgpu` build that cannot reach a driver fails the same way
//! as one whose backend is broken. This module separates the four cases and names which one it
//! found, so the GPU track's first step is a check rather than an investigation:
//!
//! 1. [`Outcome::FeatureAbsent`] — the `wgpu` feature was not compiled in; nothing was attempted.
//! 2. [`Outcome::NoDevice`] — the backend is compiled in and the platform offers no device.
//! 3. [`Outcome::Constructed`] — a device came up and the smoke operation is right.
//! 4. [`Outcome::Failing`] — a device came up and the smoke operation is wrong or errors.
//!
//! The operation is the cheapest thing that would catch a broken backend: a four-element tensor
//! through [`convert`](crate::convert) and one scalar multiply-add whose answer is computed here
//! in Rust. Every value is a dyadic fraction, so the comparison is exact and a tolerance would
//! only hide a fault. Cross-backend numeric agreement is a different, larger test and belongs to
//! `mocap-burn`; this says only *a device exists and arithmetic on it is not obviously broken*.
//!
//! `cargo run -p mocap-nn --example gpu_smoke --features wgpu` prints the report; the unit test
//! below runs the same `check` in `cargo test -p mocap-nn` and skips with its reason where there
//! is no device. See README.md.

/// What the check found. Exactly one of the four outcomes.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// (1) The `wgpu` feature is not compiled in, so no device was attempted. This says nothing
    /// about the machine's drivers.
    FeatureAbsent,
    /// (2) The backend is compiled in, but no device could be constructed — the platform offers
    /// none. The fields are the facts that tell "no driver installed" from "backend broken".
    NoDevice {
        /// The graphics APIs the `wgpu` build can even try, from `enabled_backend_features`.
        backends: String,
        /// How many devices the `wgpu` runtime enumerated. Zero means no adapter at all.
        enumerated: usize,
        /// The initialisation error verbatim, or the panic message where it panicked.
        error: String,
    },
    /// (3) A device constructed and the smoke operation is correct.
    Constructed(DeviceFacts),
    /// (4) A device constructed and the smoke operation is wrong or errors. The outcome most
    /// likely to waste a day, which is why it is not reported as (2).
    Failing {
        /// What did construct.
        facts: DeviceFacts,
        /// How the operation failed: a mismatch value by value, or the panic message.
        failure: String,
    },
}

/// What a constructed device is, from the adapter the runtime actually picked.
///
/// The limits are the cheap ones, and are what a VRAM footprint report would later build on;
/// they are the adapter's advertised maxima, not a measurement of free memory.
#[derive(Clone, Debug)]
pub struct DeviceFacts {
    /// The adapter as it names itself.
    pub adapter: String,
    /// The graphics API it came up on: Vulkan, Metal, Dx12, Gl or BrowserWebGpu.
    pub backend: String,
    /// Discrete, integrated, virtual, CPU or other.
    pub device_type: String,
    /// Driver name and version, which is the field that identifies an ICD.
    pub driver: String,
    /// Cheaply available limits, name and value.
    pub limits: Vec<(&'static str, u64)>,
}

impl Outcome {
    /// Whether a device exists and its arithmetic is broken — outcome (4), and the only outcome
    /// that is a fault of this workspace's stack rather than of the machine.
    pub fn is_failing(&self) -> bool {
        matches!(self, Outcome::Failing { .. })
    }

    /// The reason to skip a GPU-gated test, or `None` where a device is usable.
    ///
    /// (4) is deliberately not a skip: a device that computes the wrong answer must fail.
    pub fn skip_reason(&self) -> Option<String> {
        match self {
            Outcome::FeatureAbsent => Some(
                "the `wgpu` feature is not compiled in, so no GPU device was attempted; this \
                 says nothing about this machine's drivers"
                    .to_string(),
            ),
            Outcome::NoDevice {
                backends,
                enumerated,
                error,
            } => Some(format!(
                "the `wgpu` backend is compiled in but constructed no device: {enumerated} \
                 device(s) enumerated over {backends}; {error}"
            )),
            Outcome::Constructed(_) | Outcome::Failing { .. } => None,
        }
    }

    /// The multi-line report, which is what the example prints and the test logs.
    pub fn report(&self) -> String {
        let mut out = String::from("mocap-nn GPU device smoke check (NN-2)\n");
        match self {
            Outcome::FeatureAbsent => out.push_str(
                "outcome 1/4: the `wgpu` feature is not compiled in — nothing was attempted.\n  \
                 This is a build fact, not a driver problem: no adapter was enumerated and no\n  \
                 device was requested. Re-run with:\n    cargo run -p mocap-nn --example \
                 gpu_smoke --features wgpu\n",
            ),
            Outcome::NoDevice {
                backends,
                enumerated,
                error,
            } => {
                out.push_str(
                    "outcome 2/4: the `wgpu` backend is compiled in, but no device \
                     constructed.\n",
                );
                out.push_str(&format!("  graphics APIs this build can try: {backends}\n"));
                out.push_str(&format!(
                    "  devices the wgpu runtime enumerated: {enumerated}\n"
                ));
                out.push_str(&format!("  initialisation error: {error}\n"));
                out.push_str(
                    "  With no adapter there is nothing to run on, so this is a platform fact \
                     rather\n  than a broken backend. On Linux it is either no Vulkan ICD for \
                     the card or no\n  loader to find one: check `ls \
                     /usr/share/vulkan/icd.d` (NixOS:\n  \
                     `/run/opengl-driver/share/vulkan/icd.d`) for the manifests and `libvulkan.so.1`\
                     \n  for the loader — manifests alone are not a working Vulkan.\n",
                );
            }
            Outcome::Constructed(facts) => {
                out.push_str(
                    "outcome 3/4: a wgpu device constructed and the smoke operation is right.\n",
                );
                out.push_str(&facts.lines());
                out.push_str(
                    "  This proves only that a device exists and that one multiply-add on it is\n  \
                     right. It says nothing about throughput, nor about numeric agreement with \
                     the\n  CPU backend beyond that operation.\n",
                );
            }
            Outcome::Failing { facts, failure } => {
                out.push_str(
                    "outcome 4/4: a wgpu device constructed, but the smoke operation FAILED.\n",
                );
                out.push_str(&facts.lines());
                out.push_str(&format!("  failure: {failure}\n"));
                out.push_str(
                    "  A device exists, so this is not a missing driver: the backend, the driver \
                     or\n  the kernel compiler is wrong on this machine. Nothing GPU-gated should \
                     be\n  believed until it is fixed.\n",
                );
            }
        }
        out
    }
}

impl DeviceFacts {
    /// The facts as report lines, shared by outcomes (3) and (4).
    fn lines(&self) -> String {
        let mut out = format!(
            "  adapter: {}\n  backend: {}\n  device type: {}\n  driver: {}\n",
            self.adapter, self.backend, self.device_type, self.driver
        );
        for (name, value) in &self.limits {
            out.push_str(&format!("  limit {name}: {value}\n"));
        }
        out
    }
}

/// Runs the check. Never panics: a panic anywhere in the backend becomes part of an outcome.
///
/// Probed once per process and remembered: the runtime registers once, so a second probe would
/// be asking a different question from the first.
pub fn check() -> Outcome {
    static OUTCOME: std::sync::OnceLock<Outcome> = std::sync::OnceLock::new();
    OUTCOME.get_or_init(probe).clone()
}

#[cfg(not(feature = "wgpu"))]
fn probe() -> Outcome {
    Outcome::FeatureAbsent
}

#[cfg(feature = "wgpu")]
fn probe() -> Outcome {
    use burn::tensor::wgpu::wgpu;
    use burn::tensor::{Device, DeviceType};

    // Both of these can fail; neither failing is yet an answer, so they are facts for the
    // report rather than outcomes of their own.
    let backends = format!("{:?}", wgpu::Instance::enabled_backend_features());
    let enumerated = caught(|| Device::enumerate(DeviceType::Wgpu).into_vec().len()).unwrap_or(0);

    // One call acquires the adapter, registers the runtime and hands back both the Burn device
    // and the wgpu handles the facts come from.
    let init = caught(|| Device::wgpu_options().init_with_setup());
    let (device, setup) = match init {
        Ok(Ok(pair)) => pair,
        // The runtime registers once per process, so a process that has already used a `wgpu`
        // device — a second check, or a test that ran on the default device first — is refused
        // here. That is a device that exists, not a platform without one: run the smoke
        // operation on it. The adapter's facts belong to whoever initialised it.
        Ok(Err(error)) if error.to_string().contains(ALREADY_INITIALISED) => {
            let device = crate::backend::device(crate::backend::DeviceKind::Gpu);
            let facts = DeviceFacts {
                adapter: "not read: the wgpu runtime was already initialised in this process"
                    .into(),
                backend: backends,
                device_type: "not read".into(),
                driver: "not read".into(),
                limits: Vec::new(),
            };
            return match caught(|| smoke_op(&device)) {
                Ok(Ok(())) => Outcome::Constructed(facts),
                Ok(Err(failure)) => Outcome::Failing { facts, failure },
                Err(panic) => Outcome::Failing {
                    facts,
                    failure: format!("the operation panicked: {panic}"),
                },
            };
        }
        Ok(Err(error)) => {
            return Outcome::NoDevice {
                backends,
                enumerated,
                error: error.to_string(),
            };
        }
        Err(panic) => {
            return Outcome::NoDevice {
                backends,
                enumerated,
                error: format!("initialisation panicked: {panic}"),
            };
        }
    };

    let info = setup.adapter.get_info();
    let limits = setup.device.limits();
    let facts = DeviceFacts {
        adapter: info.name,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        driver: format!("{} {}", info.driver, info.driver_info),
        limits: vec![
            ("max_buffer_size", limits.max_buffer_size),
            (
                "max_storage_buffer_binding_size",
                limits.max_storage_buffer_binding_size,
            ),
            (
                "max_compute_invocations_per_workgroup",
                limits.max_compute_invocations_per_workgroup as u64,
            ),
            (
                "max_compute_workgroups_per_dimension",
                limits.max_compute_workgroups_per_dimension as u64,
            ),
        ],
    };

    match caught(|| smoke_op(&device)) {
        Ok(Ok(())) => Outcome::Constructed(facts),
        Ok(Err(failure)) => Outcome::Failing { facts, failure },
        Err(panic) => Outcome::Failing {
            facts,
            failure: format!("the operation panicked: {panic}"),
        },
    }
}

/// What CubeCL's error says when the process already holds a `wgpu` runtime (cubecl 0.11.3's
/// `ServiceCreationError`). Matched as text because the error type carries nothing else.
#[cfg(feature = "wgpu")]
const ALREADY_INITIALISED: &str = "already initialized";

/// The smoke operation: a tensor round trip through [`crate::convert`] and one multiply-add.
///
/// Kept to four values and one kernel on purpose. The expected answer is computed here, so a
/// backend that returns zeros, stale memory or an unflushed buffer is caught by value.
#[cfg(feature = "wgpu")]
fn smoke_op(device: &burn::tensor::Device) -> Result<(), String> {
    use mocap_data::TensorF32;

    let input = [1.5f32, -2.0, 0.25, 3.0];
    let want: Vec<f32> = input.iter().map(|x| x * 2.0 + 1.0).collect();

    let tensor = TensorF32::new(vec![input.len()], input.to_vec()).expect("consistent input");
    let computed = crate::convert::to_burn::<1>(&tensor, device)
        .mul_scalar(2.0)
        .add_scalar(1.0);
    let got = crate::convert::from_burn(computed);

    if got.shape() != [input.len()].as_slice() {
        return Err(format!(
            "shape {:?} came back for {} inputs",
            got.shape(),
            input.len()
        ));
    }
    // Every value here is exact in f32, so a tolerance would only hide a fault.
    if got.data() != want.as_slice() {
        return Err(format!(
            "x * 2 + 1 over {input:?} gave {:?}, not {want:?}",
            got.data()
        ));
    }
    Ok(())
}

/// Runs `f`, turning a panic into its message.
///
/// A backend with no driver behind it is as likely to panic as to return an error, and the
/// difference is not one the caller of this check cares about. The default panic hook still
/// prints the panic, so nothing is swallowed.
#[cfg(feature = "wgpu")]
fn caught<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic carrying no message".to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The check itself, run in the ordinary suite. It reports and skips where there is no
    /// device — the convention `mocap-io`'s Blender test uses — and fails only for outcome (4),
    /// a device that computes the wrong answer.
    #[test]
    fn the_gpu_smoke_check_reports_what_this_machine_offers() {
        let outcome = check();
        eprintln!("{}", outcome.report());
        if let Some(reason) = outcome.skip_reason() {
            eprintln!("SKIP: {reason}");
            assert!(!outcome.is_failing(), "a skipped outcome is not a failure");
            return;
        }
        assert!(
            !outcome.is_failing(),
            "a wgpu device constructed but failed the smoke operation:\n{}",
            outcome.report()
        );
    }

    /// The runtime registers once per process, and the suite's other tests run on the default
    /// device, so the check is usually not the first to touch it. Found on the first machine
    /// with a GPU: the check then reported "no device" beside tests that were using one.
    #[test]
    fn a_check_after_the_runtime_is_up_reaches_the_same_outcome() {
        let first = check();
        let second = check();
        assert_eq!(
            first.skip_reason().is_some(),
            second.skip_reason().is_some(),
            "first:\n{}\nsecond:\n{}",
            first.report(),
            second.report()
        );
        assert_eq!(first.is_failing(), second.is_failing());
    }

    /// Without the `wgpu` feature the answer is the build's, not the machine's, and must not be
    /// confusable with a missing driver.
    #[test]
    #[cfg(not(feature = "wgpu"))]
    fn without_the_feature_nothing_is_attempted() {
        let outcome = check();
        assert!(matches!(outcome, Outcome::FeatureAbsent));
        let report = outcome.report();
        assert!(report.contains("outcome 1/4"), "{report}");
        assert!(!report.contains("ICD"), "{report}");
    }

    /// Each outcome's report names its number and the facts that distinguish it, so the four
    /// are told apart by the output alone. The two device outcomes cannot be reached on a
    /// machine with no driver, so their reports are built from facts here instead.
    #[test]
    fn every_outcome_reports_itself_distinguishably() {
        let facts = DeviceFacts {
            adapter: "Example Adapter".into(),
            backend: "Vulkan".into(),
            device_type: "DiscreteGpu".into(),
            driver: "example 1.0".into(),
            limits: vec![("max_buffer_size", 1 << 28)],
        };
        let absent = Outcome::FeatureAbsent.report();
        let none = Outcome::NoDevice {
            backends: "Backends(VULKAN)".into(),
            enumerated: 0,
            error: "no adapter".into(),
        }
        .report();
        let ok = Outcome::Constructed(facts.clone()).report();
        let bad = Outcome::Failing {
            facts,
            failure: "gave [0.0], not [4.0]".into(),
        }
        .report();

        assert!(absent.contains("outcome 1/4") && absent.contains("not compiled in"));
        assert!(none.contains("outcome 2/4") && none.contains("no Vulkan ICD"));
        assert!(ok.contains("outcome 3/4") && ok.contains("Example Adapter"));
        assert!(bad.contains("outcome 4/4") && bad.contains("not a missing driver"));
        for report in [&absent, &none, &ok, &bad] {
            assert_eq!(
                ["outcome 1/4", "outcome 2/4", "outcome 3/4", "outcome 4/4"]
                    .iter()
                    .filter(|tag| report.contains(**tag))
                    .count(),
                1,
                "exactly one outcome per report:\n{report}"
            );
        }
        assert!(Outcome::FeatureAbsent.skip_reason().is_some());
        assert!(
            Outcome::Constructed(DeviceFacts {
                adapter: "Example Adapter".into(),
                backend: "Vulkan".into(),
                device_type: "DiscreteGpu".into(),
                driver: "example 1.0".into(),
                limits: vec![],
            })
            .skip_reason()
            .is_none()
        );
    }
}
