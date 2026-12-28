//! A real [`GpuProbe`]: Linux DRM counters, read from sysfs and procfs (`DMN-1`, `CLI-2`).
//!
//! The kernel publishes two different things about a GPU, and they are measurements of two
//! different things. Keeping them apart is the whole design of this module.
//!
//! * **The device, every process on it** — `<card>/device/gpu_busy_percent`,
//!   `mem_info_vram_used` and `mem_info_vram_total` in sysfs. These are amdgpu's counters. They
//!   include the compositor, a browser, a game and anything else that has the card open, so they
//!   are **not this process's share** and are never offered as one: they are [`DeviceLoad`],
//!   which a report prints as context and which nothing decides on. The one exception is the
//!   *total*, which is a fact about the device rather than about anybody's use of it, and is
//!   exactly what [`GpuProbe::vram_total`] asks for.
//! * **This process** — `/proc/self/fdinfo/*`, where every DRM file a process holds carries
//!   that DRM client's own engine time (`drm-engine-*`, cumulative nanoseconds) and memory
//!   (`drm-resident-vram`). These are what [`GpuProbe::utilisation`] and
//!   [`GpuProbe::vram_used`] answer with, because those two are held against the Live caps and
//!   the caps are on what the daemon costs, not on what the machine is doing: a governor fed the
//!   whole-device figure would walk a session down the quality ladder because a game is running,
//!   which is the situation Live exists for.
//!
//! **Unmeasured stays unmeasured.** A process that holds no DRM client on the device has no
//! fdinfo entry to read, and the answer is `None`, not zero. That is the daemon's situation
//! today — its reference pipeline is CPU-side and opens no device — so on that pipeline this
//! probe measures the device's total and nothing about the process. Reporting zero instead would
//! be a true statement about a pipeline with no GPU stage and would read as a satisfied GPU cap.
//! A file that is absent, unreadable or not a number is `None` as well, and so is a total of
//! zero, which no device has.
//!
//! Nothing here is Linux-only at compile time: on another platform the paths do not exist, every
//! figure is unmeasured, and the probe behaves as [`NoGpu`](crate::governor::NoGpu) does.

use crate::governor::GpuProbe;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Where the kernel lists DRM cards.
pub const DRM_ROOT: &str = "/sys/class/drm";

/// Where the kernel lists this process's open files, DRM clients among them.
pub const FDINFO_ROOT: &str = "/proc/self/fdinfo";

/// What a whole device is doing, **all processes together**.
///
/// Context for a report, never an input to a cap: none of it can be attributed to this process.
/// Every figure is optional and `None` means unmeasured, never zero.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceLoad {
    /// `gpu_busy_percent` as a fraction in `[0, 1]`: the driver's own recent-activity figure for
    /// the device, at the instant it was read.
    pub busy: Option<f32>,
    /// `mem_info_vram_used`, bytes, every process on the device.
    pub vram_used: Option<u64>,
    /// `mem_info_vram_total`, bytes.
    pub vram_total: Option<u64>,
}

/// One DRM card, as sysfs describes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    /// The DRM name, `card0`, `card1`, ….
    pub name: String,
    /// The card's `device` directory, where the counters live.
    pub dir: PathBuf,
    /// PCI address (`0000:03:00.0`), which is how an fdinfo entry names its device.
    pub pci: Option<String>,
    /// PCI vendor and device id (`1002:7550`).
    pub id: Option<String>,
    /// Kernel driver bound to it (`amdgpu`).
    pub driver: Option<String>,
}

impl Card {
    /// Reads a card's identity from `<dir>/uevent`. Missing keys are simply absent.
    fn read(name: &str, dir: PathBuf) -> Card {
        let uevent = std::fs::read_to_string(dir.join("uevent")).unwrap_or_default();
        let key = |k: &str| {
            uevent
                .lines()
                .find_map(|l| l.strip_prefix(k)?.strip_prefix('='))
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        Card {
            name: name.to_string(),
            pci: key("PCI_SLOT_NAME"),
            id: key("PCI_ID").map(|v| v.to_lowercase()),
            driver: key("DRIVER"),
            dir,
        }
    }

    /// The device-wide counters, each one unmeasured where its file is absent or not a number.
    pub fn load(&self) -> DeviceLoad {
        DeviceLoad {
            busy: read_u64(&self.dir.join("gpu_busy_percent"))
                .filter(|p| *p <= 100)
                .map(|p| p as f32 / 100.0),
            vram_used: read_u64(&self.dir.join("mem_info_vram_used")),
            // No device has zero bytes of memory. A zero here is a driver with nothing to say,
            // and a cap that is a fraction of it would be a cap of nothing.
            vram_total: read_u64(&self.dir.join("mem_info_vram_total")).filter(|t| *t > 0),
        }
    }
}

/// A sysfs counter: one unsigned decimal number. Anything else is unmeasured.
fn read_u64(path: &Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The cards under `drm_root`, in name order. Connectors (`card1-DP-1`) are not cards.
pub fn cards(drm_root: &Path) -> Vec<Card> {
    let Ok(entries) = std::fs::read_dir(drm_root) else {
        return vec![];
    };
    let mut names: Vec<String> = entries
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| {
            n.strip_prefix("card")
                .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    names.sort();
    names
        .iter()
        .map(|n| Card::read(n, drm_root.join(n).join("device")))
        .filter(|c| c.dir.is_dir())
        .collect()
}

/// Why a card was the one read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chosen {
    /// This process holds a DRM client on it: it is where this process's GPU work runs.
    ByClient,
    /// No client of this process anywhere, so the card with the most VRAM: the discrete card
    /// rather than the integrated one. A guess about where work *would* run, and labelled as one.
    LargestVram,
    /// Named by the caller.
    Explicit,
}

/// What this process's own DRM clients on one device add up to, from fdinfo.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProcessClients {
    /// Distinct DRM clients (an fd duplicated or inherited is the same client, counted once).
    pub clients: usize,
    /// Bytes resident in VRAM across those clients, when every one of them reports it. A buffer
    /// shared between two clients of this process is counted in both, so this is an upper bound.
    pub vram: Option<u64>,
    /// Cumulative busy time per engine, nanoseconds, summed across the clients.
    pub engine_ns: BTreeMap<String, u64>,
}

/// The fields of one fdinfo file that describe a DRM client; `None` when it is not one.
struct Client {
    pdev: Option<String>,
    id: String,
    vram: Option<u64>,
    engine_ns: BTreeMap<String, u64>,
}

/// `"41260 KiB"` in bytes. A bare number is bytes; an unknown unit is unmeasured.
fn parse_size(v: &str) -> Option<u64> {
    let mut parts = v.split_whitespace();
    let n: u64 = parts.next()?.parse().ok()?;
    let scale = match parts.next() {
        None => 1,
        Some("KiB") => 1 << 10,
        Some("MiB") => 1 << 20,
        Some("GiB") => 1 << 30,
        Some(_) => return None,
    };
    n.checked_mul(scale)
}

fn parse_client(text: &str) -> Option<Client> {
    let mut pdev = None;
    let mut id = None;
    let mut resident = None;
    let mut legacy = None;
    let mut engine_ns = BTreeMap::new();
    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        match k {
            "drm-pdev" => pdev = Some(v.to_string()),
            "drm-client-id" => id = Some(v.to_string()),
            "drm-resident-vram" => resident = parse_size(v),
            // amdgpu's older spelling of the same figure, for kernels before the common keys.
            "drm-memory-vram" => legacy = parse_size(v),
            _ => {
                // `drm-engine-gfx: 123 ns`, but not `drm-engine-capacity-gfx: 2`.
                if let Some(engine) = k.strip_prefix("drm-engine-")
                    && !engine.starts_with("capacity-")
                    && let Some(ns) = v.strip_suffix("ns")
                    && let Ok(ns) = ns.trim().parse::<u64>()
                {
                    engine_ns.insert(engine.to_string(), ns);
                }
            }
        }
    }
    Some(Client {
        pdev,
        id: id?,
        vram: resident.or(legacy),
        engine_ns,
    })
}

/// Every distinct DRM client in an fdinfo directory.
fn clients_in(fdinfo: &Path) -> Vec<Client> {
    let Ok(entries) = std::fs::read_dir(fdinfo) else {
        return vec![];
    };
    let mut seen = BTreeSet::new();
    let mut out = vec![];
    for e in entries.flatten() {
        // A file can close between the listing and the read; that is not an error.
        let Ok(text) = std::fs::read_to_string(e.path()) else {
            continue;
        };
        if let Some(c) = parse_client(&text)
            && seen.insert((c.pdev.clone(), c.id.clone()))
        {
            out.push(c);
        }
    }
    out
}

/// A probe over one DRM card and this process's clients on it.
///
/// As a [`GpuProbe`] it answers with **this process's share** for utilisation and used VRAM, and
/// with the device's total. The whole-device load is [`LinuxGpu::device_load`], kept off the
/// seam on purpose: see the module documentation.
#[derive(Debug)]
pub struct LinuxGpu {
    card: Option<Card>,
    chosen: Chosen,
    fdinfo: PathBuf,
    /// The previous engine-time reading, which a utilisation is a difference against.
    last: Option<(Instant, BTreeMap<String, u64>)>,
}

impl LinuxGpu {
    /// The probe for this machine and this process: [`DRM_ROOT`] and [`FDINFO_ROOT`].
    pub fn discover() -> LinuxGpu {
        LinuxGpu::discover_in(Path::new(DRM_ROOT), Path::new(FDINFO_ROOT))
    }

    /// As [`LinuxGpu::discover`], over a given sysfs and fdinfo tree.
    ///
    /// Which card: the one this process already holds a DRM client on, because that is where its
    /// work runs; failing that, the one with the most VRAM. With two candidates of either kind
    /// the larger total wins and then the lower name, so the choice is a function of the tree.
    pub fn discover_in(drm_root: &Path, fdinfo: &Path) -> LinuxGpu {
        let all = cards(drm_root);
        let held: BTreeSet<String> = clients_in(fdinfo)
            .into_iter()
            .filter_map(|c| c.pdev)
            .collect();
        let with_client: Vec<&Card> = all
            .iter()
            .filter(|c| c.pci.as_ref().is_some_and(|p| held.contains(p)))
            .collect();
        let (candidates, chosen) = if with_client.is_empty() {
            (all.iter().collect::<Vec<_>>(), Chosen::LargestVram)
        } else {
            (with_client, Chosen::ByClient)
        };
        // `max_by_key` keeps the last maximum, so walk the names downwards to prefer the lowest.
        let card = candidates
            .into_iter()
            .rev()
            .max_by_key(|c| c.load().vram_total)
            .cloned();
        LinuxGpu {
            card,
            chosen,
            fdinfo: fdinfo.to_path_buf(),
            last: None,
        }
    }

    /// A probe over a card the caller names, by its `device` directory.
    pub fn at(card_device_dir: &Path, fdinfo: &Path) -> LinuxGpu {
        let name = card_device_dir
            .parent()
            .and_then(|p| p.file_name())
            .map_or_else(|| "card".to_string(), |n| n.to_string_lossy().into_owned());
        LinuxGpu {
            card: card_device_dir
                .is_dir()
                .then(|| Card::read(&name, card_device_dir.to_path_buf())),
            chosen: Chosen::Explicit,
            fdinfo: fdinfo.to_path_buf(),
            last: None,
        }
    }

    /// The card being read, if the machine has one.
    pub fn card(&self) -> Option<&Card> {
        self.card.as_ref()
    }

    /// Why that card.
    pub fn chosen(&self) -> Chosen {
        self.chosen
    }

    /// The whole device's load, every process on it. Not this process's share.
    pub fn device_load(&self) -> DeviceLoad {
        self.card.as_ref().map(Card::load).unwrap_or_default()
    }

    /// This process's DRM clients on the card, summed.
    pub fn process_clients(&self) -> ProcessClients {
        let Some(card) = &self.card else {
            return ProcessClients::default();
        };
        let mine: Vec<Client> = clients_in(&self.fdinfo)
            .into_iter()
            .filter(|c| c.pdev.is_some() && c.pdev == card.pci)
            .collect();
        let mut out = ProcessClients {
            clients: mine.len(),
            // Every client must report, or the sum is a sum of some of them.
            vram: mine
                .iter()
                .map(|c| c.vram)
                .try_fold(0u64, |a, v| a.checked_add(v?))
                .filter(|_| !mine.is_empty()),
            engine_ns: BTreeMap::new(),
        };
        for c in &mine {
            for (engine, ns) in &c.engine_ns {
                let total = out.engine_ns.entry(engine.clone()).or_default();
                *total = total.saturating_add(*ns);
            }
        }
        out
    }

    /// The card in one line, for a report: name, PCI address, id, driver and why it was chosen.
    pub fn describe(&self) -> String {
        let Some(c) = &self.card else {
            return "no DRM card found".into();
        };
        let mut s = c.name.clone();
        if let Some(p) = &c.pci {
            s += &format!(" {p}");
        }
        if let Some(i) = &c.id {
            s += &format!(" [{i}]");
        }
        if let Some(d) = &c.driver {
            s += &format!(" {d}");
        }
        s + match self.chosen {
            Chosen::ByClient => " (this process holds a DRM client on it)",
            Chosen::LargestVram => {
                " (chosen as the card with the most VRAM; this process holds no DRM client)"
            }
            Chosen::Explicit => " (named explicitly)",
        }
    }

    /// Why this process's share is unmeasured right now, or `None` when it has clients to read.
    pub fn why_no_process_share(&self) -> Option<&'static str> {
        if self.card.is_none() {
            Some("no DRM card found on this machine")
        } else if self.process_clients().clients == 0 {
            Some("this process holds no DRM client, so it has no GPU work to read")
        } else {
            None
        }
    }

    /// Utilisation between `then` and `now`: the busiest engine's share of the wall time.
    ///
    /// The busiest rather than the sum, because engines run side by side and a sum of them is not
    /// a fraction of anything. A counter that went backwards (a client closed) counts as no time.
    fn share(
        then: &BTreeMap<String, u64>,
        now: &BTreeMap<String, u64>,
        wall_ns: f64,
    ) -> Option<f32> {
        if wall_ns <= 0.0 {
            return None;
        }
        now.iter()
            .map(|(engine, ns)| ns.saturating_sub(then.get(engine).copied().unwrap_or(0)))
            .max()
            .map(|busy| (busy as f64 / wall_ns).clamp(0.0, 1.0) as f32)
    }

    /// [`GpuProbe::utilisation`] with the clock passed in, so a test owns the interval.
    pub fn utilisation_at(&mut self, now: Instant) -> Option<f32> {
        let p = self.process_clients();
        let previous = self.last.replace((now, p.engine_ns.clone()));
        if p.clients == 0 || p.engine_ns.is_empty() {
            return None;
        }
        // The first reading is only a baseline, as `CpuProbe`'s is.
        let (then, before) = previous?;
        LinuxGpu::share(
            &before,
            &p.engine_ns,
            now.duration_since(then).as_nanos() as f64,
        )
    }
}

impl GpuProbe for LinuxGpu {
    /// This process's share: the busiest engine's time spent on this process's DRM clients since
    /// the previous call, as a fraction of the wall time between the two.
    fn utilisation(&mut self) -> Option<f32> {
        self.utilisation_at(Instant::now())
    }

    /// This process's share: VRAM resident for this process's DRM clients.
    fn vram_used(&mut self) -> Option<u64> {
        self.process_clients().vram
    }

    /// The device's total, which is a fact about the device and nobody's share of it.
    fn vram_total(&mut self) -> Option<u64> {
        self.device_load().vram_total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    /// A fresh directory per call: tests run in parallel within one process.
    fn tmp(name: &str) -> PathBuf {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mocap-gpu-test-{}-{}-{name}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// Writes `<root>/drm/<name>/device` with the given files, and returns the `device` dir.
    fn card(root: &Path, name: &str, pci: &str, files: &[(&str, &str)]) -> PathBuf {
        let dir = root.join("drm").join(name).join("device");
        std::fs::create_dir_all(&dir).expect("card dir");
        std::fs::write(
            dir.join("uevent"),
            format!("DRIVER=amdgpu\nPCI_CLASS=30000\nPCI_ID=1002:7550\nPCI_SLOT_NAME={pci}\n"),
        )
        .expect("uevent");
        for (f, v) in files {
            std::fs::write(dir.join(f), v).expect("counter");
        }
        dir
    }

    /// An fdinfo entry as amdgpu writes it on Linux 6.18, trimmed to the keys that matter and a
    /// few that must be ignored.
    fn fdinfo(root: &Path, fd: u32, pdev: &str, client: u32, vram_kib: u64, gfx_ns: u64) {
        let dir = root.join("fdinfo");
        std::fs::create_dir_all(&dir).expect("fdinfo dir");
        std::fs::write(
            dir.join(fd.to_string()),
            format!(
                "pos:\t0\nflags:\t02100002\nmnt_id:\t36\nino:\t835\ndrm-driver:\tamdgpu\n\
                 drm-client-id:\t{client}\ndrm-pdev:\t{pdev}\npasid:\t169\n\
                 drm-total-vram:\t{} KiB\ndrm-shared-vram:\t14080 KiB\n\
                 drm-resident-vram:\t{vram_kib} KiB\ndrm-memory-vram:\t{} KiB\n\
                 drm-memory-gtt: \t14600 KiB\namd-evicted-vram:\t0 KiB\n\
                 drm-engine-gfx:\t{gfx_ns} ns\n",
                vram_kib + 7,
                vram_kib + 7,
            ),
        )
        .expect("fdinfo");
    }

    /// A file that is not a DRM client: a socket, as the daemon has plenty of.
    fn plain_fd(root: &Path, fd: u32) {
        let dir = root.join("fdinfo");
        std::fs::create_dir_all(&dir).expect("fdinfo dir");
        std::fs::write(
            dir.join(fd.to_string()),
            "pos:\t0\nflags:\t02\nmnt_id:\t9\nino:\t1\n",
        )
        .expect("fdinfo");
    }

    const FULL: [(&str, &str); 3] = [
        ("gpu_busy_percent", "6\n"),
        ("mem_info_vram_used", "1182855168\n"),
        ("mem_info_vram_total", "17095983104\n"),
    ];

    #[test]
    fn a_cards_counters_are_read_as_the_whole_devices_load() {
        let root = tmp("whole-device");
        card(&root, "card1", "0000:03:00.0", &FULL);
        let gpu = LinuxGpu::discover_in(&root.join("drm"), &root.join("fdinfo"));
        assert_eq!(
            gpu.device_load(),
            DeviceLoad {
                busy: Some(0.06),
                vram_used: Some(1_182_855_168),
                vram_total: Some(17_095_983_104),
            }
        );
        let c = gpu.card().expect("one card");
        assert_eq!(
            (c.name.as_str(), c.pci.as_deref(), c.id.as_deref()),
            ("card1", Some("0000:03:00.0"), Some("1002:7550"))
        );
        assert_eq!(c.driver.as_deref(), Some("amdgpu"));
    }

    /// The contract of the seam, on the real probe: whatever the device is doing, a process with
    /// no DRM client reads **unmeasured** for its own share, not the device's figure and not
    /// zero. Only the total, which is nobody's share, comes through.
    #[test]
    fn the_whole_devices_load_is_never_reported_as_this_processs_share() {
        let root = tmp("attribution");
        card(
            &root,
            "card1",
            "0000:03:00.0",
            &[
                ("gpu_busy_percent", "93\n"),
                ("mem_info_vram_used", "16000000000\n"),
                ("mem_info_vram_total", "17095983104\n"),
            ],
        );
        plain_fd(&root, 3);
        let mut gpu = LinuxGpu::discover_in(&root.join("drm"), &root.join("fdinfo"));
        let t = Instant::now();
        for i in 0..3 {
            assert_eq!(
                gpu.utilisation_at(t + Duration::from_secs(i)),
                None,
                "a busy device is not this process being busy"
            );
            assert_ne!(gpu.utilisation(), Some(0.0), "and unmeasured is not zero");
        }
        assert_eq!(gpu.vram_used(), None, "somebody else's 16 GB");
        assert_ne!(gpu.vram_used(), Some(0));
        assert_eq!(gpu.vram_total(), Some(17_095_983_104));
        assert_eq!(
            gpu.device_load().busy,
            Some(0.93),
            "still reported, as load"
        );
        assert!(gpu.why_no_process_share().is_some());
        assert_eq!(gpu.chosen(), Chosen::LargestVram);
    }

    #[test]
    fn a_machine_with_no_card_reports_every_figure_unmeasured_and_never_zero() {
        let root = tmp("no-card");
        for drm in [root.join("drm"), root.join("absent")] {
            std::fs::create_dir_all(root.join("drm")).expect("empty drm root");
            let mut gpu = LinuxGpu::discover_in(&drm, &root.join("fdinfo"));
            assert!(gpu.card().is_none());
            assert_eq!(gpu.device_load(), DeviceLoad::default());
            assert_eq!(gpu.utilisation(), None);
            assert_eq!(gpu.utilisation(), None, "nor on the second reading");
            assert_eq!(gpu.vram_used(), None);
            assert_eq!(gpu.vram_total(), None);
            assert_ne!(gpu.vram_total(), Some(0));
            assert_eq!(gpu.describe(), "no DRM card found");
            assert!(
                gpu.why_no_process_share()
                    .expect("a reason")
                    .contains("no DRM card")
            );
        }
    }

    /// A card from a driver without amdgpu's counters is still a card; each missing counter is
    /// unmeasured on its own, and the ones present are still read.
    #[test]
    fn a_card_without_the_counters_degrades_one_figure_at_a_time() {
        let root = tmp("partial");
        card(&root, "card0", "0000:00:02.0", &[]);
        let mut gpu = LinuxGpu::discover_in(&root.join("drm"), &root.join("fdinfo"));
        assert!(gpu.card().is_some(), "the card is found");
        assert_eq!(gpu.device_load(), DeviceLoad::default());
        assert_eq!(gpu.vram_total(), None);

        let dir = card(
            &root,
            "card0",
            "0000:00:02.0",
            &[("mem_info_vram_total", "536870912\n")],
        );
        let gpu = LinuxGpu::at(&dir, &root.join("fdinfo"));
        assert_eq!(
            gpu.device_load(),
            DeviceLoad {
                busy: None,
                vram_used: None,
                vram_total: Some(536_870_912),
            }
        );
        assert_eq!(gpu.chosen(), Chosen::Explicit);
        assert_eq!(gpu.card().expect("card").name, "card0");
    }

    #[test]
    fn a_counter_that_is_not_a_number_is_unmeasured_rather_than_zero() {
        let root = tmp("garbage");
        for (busy, used, total) in [
            ("", "", ""),
            ("n/a\n", "unknown\n", "-1\n"),
            ("101\n", "1.5e9\n", "0x400\n"),
            ("-3\n", " \n", "17 GiB\n"),
        ] {
            let dir = card(
                &root,
                "card1",
                "0000:03:00.0",
                &[
                    ("gpu_busy_percent", busy),
                    ("mem_info_vram_used", used),
                    ("mem_info_vram_total", total),
                ],
            );
            let load = LinuxGpu::at(&dir, &root.join("fdinfo")).device_load();
            assert_eq!(load, DeviceLoad::default(), "{busy:?} {used:?} {total:?}");
        }
        // A measured zero is a measurement: an idle device, nothing allocated.
        let dir = card(
            &root,
            "card1",
            "0000:03:00.0",
            &[
                ("gpu_busy_percent", "0\n"),
                ("mem_info_vram_used", "0\n"),
                ("mem_info_vram_total", "0\n"),
            ],
        );
        let load = LinuxGpu::at(&dir, &root.join("fdinfo")).device_load();
        assert_eq!(load.busy, Some(0.0));
        assert_eq!(load.vram_used, Some(0));
        assert_eq!(load.vram_total, None, "but no device has zero memory");
    }

    #[test]
    fn connectors_are_not_cards_and_the_card_with_the_most_vram_is_read() {
        let root = tmp("two-cards");
        card(
            &root,
            "card0",
            "0000:10:00.0",
            &[("mem_info_vram_total", "536870912\n")],
        );
        card(&root, "card1", "0000:03:00.0", &FULL);
        card(&root, "card2", "0000:04:00.0", &[]);
        std::fs::create_dir_all(root.join("drm/card1-DP-1/device")).expect("connector");
        std::fs::write(root.join("drm/version"), "drm 1.1.0 20060810").expect("version");
        let names: Vec<String> = cards(&root.join("drm"))
            .into_iter()
            .map(|c| c.name)
            .collect();
        assert_eq!(names, ["card0", "card1", "card2"]);
        let gpu = LinuxGpu::discover_in(&root.join("drm"), &root.join("fdinfo"));
        assert_eq!(
            gpu.card().expect("card").name,
            "card1",
            "{}",
            gpu.describe()
        );
        assert_eq!(gpu.chosen(), Chosen::LargestVram);
        assert!(gpu.describe().contains("most VRAM"), "{}", gpu.describe());
    }

    /// The card the workload runs on outranks the bigger one: a process with a client on the
    /// integrated card is measured there.
    #[test]
    fn the_card_this_process_holds_a_client_on_is_the_one_read() {
        let root = tmp("by-client");
        card(
            &root,
            "card0",
            "0000:10:00.0",
            &[("mem_info_vram_total", "536870912\n")],
        );
        card(&root, "card1", "0000:03:00.0", &FULL);
        fdinfo(&root, 7, "0000:10:00.0", 12, 2048, 0);
        let mut gpu = LinuxGpu::discover_in(&root.join("drm"), &root.join("fdinfo"));
        assert_eq!(
            gpu.card().expect("card").name,
            "card0",
            "{}",
            gpu.describe()
        );
        assert_eq!(gpu.chosen(), Chosen::ByClient);
        assert_eq!(gpu.vram_total(), Some(536_870_912));
        assert_eq!(gpu.vram_used(), Some(2048 * 1024));
        assert_eq!(gpu.why_no_process_share(), None);
    }

    #[test]
    fn this_processs_vram_is_its_own_clients_and_a_duplicated_fd_counts_once() {
        let root = tmp("process-vram");
        let dir = card(&root, "card1", "0000:03:00.0", &FULL);
        plain_fd(&root, 0);
        // Client 170 through three fds, as a real process holds it; client 171 once; and a
        // client on another device, which is not this card's.
        for fd in [21, 26, 27] {
            fdinfo(&root, fd, "0000:03:00.0", 170, 41260, 1_000);
        }
        fdinfo(&root, 30, "0000:03:00.0", 171, 1000, 500);
        fdinfo(&root, 31, "0000:10:00.0", 5, 999_999, 9_999);
        let mut gpu = LinuxGpu::at(&dir, &root.join("fdinfo"));
        let p = gpu.process_clients();
        assert_eq!(p.clients, 2);
        assert_eq!(p.vram, Some((41260 + 1000) * 1024), "resident, not total");
        assert_eq!(p.engine_ns.get("gfx"), Some(&1_500));
        assert_eq!(gpu.vram_used(), p.vram);
        assert_ne!(
            gpu.vram_used(),
            gpu.device_load().vram_used,
            "the device's figure is everybody's"
        );
    }

    /// A client that has allocated nothing is a *measured* zero: the kernel said so. That is the
    /// only way this probe answers zero.
    #[test]
    fn a_client_holding_nothing_is_a_measured_zero_and_no_client_is_unmeasured() {
        let root = tmp("measured-zero");
        let dir = card(&root, "card1", "0000:03:00.0", &FULL);
        let mut gpu = LinuxGpu::at(&dir, &root.join("fdinfo"));
        assert_eq!(gpu.vram_used(), None, "no client: nothing to read");
        fdinfo(&root, 4, "0000:03:00.0", 9, 0, 0);
        assert_eq!(gpu.vram_used(), Some(0), "a client with nothing resident");
        let t = Instant::now();
        assert_eq!(gpu.utilisation_at(t), None, "a baseline is not a reading");
        assert_eq!(
            gpu.utilisation_at(t + Duration::from_secs(1)),
            Some(0.0),
            "an idle client over a second"
        );
    }

    #[test]
    fn utilisation_is_engine_time_over_wall_time_between_two_readings() {
        let root = tmp("utilisation");
        let dir = card(&root, "card1", "0000:03:00.0", &FULL);
        fdinfo(&root, 4, "0000:03:00.0", 9, 100, 5_000_000_000);
        let mut gpu = LinuxGpu::at(&dir, &root.join("fdinfo"));
        let t = Instant::now();
        assert_eq!(
            gpu.utilisation_at(t),
            None,
            "the first reading is a baseline"
        );
        // 250 ms of engine time in one second of wall time.
        fdinfo(&root, 4, "0000:03:00.0", 9, 100, 5_250_000_000);
        let u = gpu
            .utilisation_at(t + Duration::from_secs(1))
            .expect("two readings");
        assert!((u - 0.25).abs() < 1e-6, "{u}");
        // More engine time than wall time cannot be more than all of it.
        fdinfo(&root, 4, "0000:03:00.0", 9, 100, 9_000_000_000);
        assert_eq!(gpu.utilisation_at(t + Duration::from_secs(2)), Some(1.0));
        // The client closes: nothing to read, and not a zero.
        std::fs::remove_file(root.join("fdinfo/4")).expect("close");
        assert_eq!(gpu.utilisation_at(t + Duration::from_secs(3)), None);
        // A new client's counter starts at its creation, which was after the last reading.
        fdinfo(&root, 5, "0000:03:00.0", 10, 100, 100_000_000);
        let u = gpu
            .utilisation_at(t + Duration::from_secs(4))
            .expect("a client again");
        assert!((u - 0.1).abs() < 1e-6, "{u}");
    }

    /// amdgpu writes an engine line only once a client has run something on that engine — a
    /// freshly opened render node on Linux 6.18 has none. No engine line is nothing to read, so
    /// the utilisation is unmeasured until there is one, and the first work is then counted from
    /// zero.
    #[test]
    fn a_client_that_has_run_nothing_has_no_engine_time_to_read() {
        let root = tmp("no-engine");
        let dir = card(&root, "card1", "0000:03:00.0", &FULL);
        let idle = "drm-driver:\tamdgpu\ndrm-client-id:\t9\ndrm-pdev:\t0000:03:00.0\n\
                    drm-resident-vram:\t12 KiB\n";
        std::fs::create_dir_all(root.join("fdinfo")).expect("fdinfo dir");
        std::fs::write(root.join("fdinfo/4"), idle).expect("fdinfo");
        let mut gpu = LinuxGpu::at(&dir, &root.join("fdinfo"));
        let t = Instant::now();
        assert_eq!(gpu.utilisation_at(t), None);
        assert_eq!(gpu.utilisation_at(t + Duration::from_secs(1)), None);
        assert_eq!(gpu.vram_used(), Some(12 * 1024), "its memory is readable");
        std::fs::write(
            root.join("fdinfo/4"),
            format!("{idle}drm-engine-gfx:\t500000000 ns\n"),
        )
        .expect("fdinfo");
        let u = gpu
            .utilisation_at(t + Duration::from_secs(2))
            .expect("an engine line now");
        assert!((u - 0.5).abs() < 1e-6, "{u}");
    }

    #[test]
    fn utilisation_is_the_busiest_engine_and_not_the_sum_of_them() {
        let then = BTreeMap::from([("gfx".to_string(), 100), ("compute".to_string(), 0)]);
        let now = BTreeMap::from([
            ("gfx".to_string(), 400_000_100),
            ("compute".to_string(), 700_000_000),
            ("dec".to_string(), 0),
        ]);
        let u = LinuxGpu::share(&then, &now, 1e9).expect("engines");
        assert!((u - 0.7).abs() < 1e-6, "{u}");
        assert_eq!(LinuxGpu::share(&then, &now, 0.0), None, "no interval");
        assert_eq!(LinuxGpu::share(&then, &BTreeMap::new(), 1e9), None);
        let back = BTreeMap::from([("gfx".to_string(), 50)]);
        assert_eq!(LinuxGpu::share(&then, &back, 1e9), Some(0.0));
    }

    #[test]
    fn fdinfo_fields_are_parsed_as_the_kernel_writes_them() {
        assert_eq!(parse_size("41260 KiB"), Some(41260 * 1024));
        assert_eq!(parse_size("3 MiB"), Some(3 << 20));
        assert_eq!(parse_size("0"), Some(0));
        assert_eq!(parse_size("12 parsecs"), None);
        assert_eq!(parse_size(""), None);
        assert!(parse_client("pos:\t0\nflags:\t02\n").is_none(), "not DRM");
        let c = parse_client(
            "drm-driver:\ti915\ndrm-client-id:\t7\ndrm-pdev:\t0000:00:02.0\n\
             drm-engine-render:\t42 ns\ndrm-engine-capacity-video:\t2\n\
             drm-resident-system0:\t512 KiB\n",
        )
        .expect("a client");
        assert_eq!(c.engine_ns, BTreeMap::from([("render".to_string(), 42)]));
        assert_eq!(c.vram, None, "another driver's regions are not VRAM");
        // Before the common memory keys, amdgpu spelt it `drm-memory-vram`.
        let old = parse_client("drm-client-id:\t1\ndrm-memory-vram:\t8 KiB\n").expect("client");
        assert_eq!(old.vram, Some(8192));
    }

    /// A client whose VRAM the driver does not report leaves the sum unmeasured, rather than
    /// being counted as holding nothing.
    #[test]
    fn a_client_that_reports_no_vram_makes_the_sum_unmeasured() {
        let root = tmp("partial-vram");
        let dir = card(&root, "card1", "0000:03:00.0", &FULL);
        fdinfo(&root, 4, "0000:03:00.0", 9, 100, 0);
        std::fs::write(
            root.join("fdinfo/5"),
            "drm-client-id:\t10\ndrm-pdev:\t0000:03:00.0\ndrm-engine-gfx:\t7 ns\n",
        )
        .expect("fdinfo");
        let mut gpu = LinuxGpu::at(&dir, &root.join("fdinfo"));
        assert_eq!(gpu.process_clients().clients, 2);
        assert_eq!(gpu.vram_used(), None);
    }

    /// What this machine offers, reported, and held only to the contract: a figure is either
    /// unmeasured or plausible, never a zero standing in for "unknown". Which of the two it is
    /// depends on the machine, so nothing here asserts that a counter exists.
    #[test]
    fn the_real_probe_reports_what_this_machine_offers() {
        let mut gpu = LinuxGpu::discover();
        eprintln!("card    {}", gpu.describe());
        let load = gpu.device_load();
        eprintln!("device  {load:?} (every process on the card)");
        let Some(card) = gpu.card().cloned() else {
            eprintln!("SKIP: no DRM card under {DRM_ROOT}");
            assert_eq!(load, DeviceLoad::default());
            assert_eq!(gpu.vram_total(), None);
            return;
        };
        if load == DeviceLoad::default() {
            eprintln!("SKIP: {} exposes none of the counters", card.name);
            assert_eq!(gpu.vram_total(), None);
            return;
        }
        if let Some(b) = load.busy {
            assert!((0.0..=1.0).contains(&b), "{b}");
        }
        assert_ne!(load.vram_total, Some(0));
        if let (Some(used), Some(total)) = (load.vram_used, load.vram_total) {
            assert!(used <= total, "{used} of {total}");
        }
        assert_eq!(
            gpu.vram_total(),
            load.vram_total,
            "the seam carries the total"
        );
        // This process's own share needs a DRM client, so open the card's render node; where
        // that is not possible the share stays unmeasured and the test says so.
        let node = std::fs::read_dir(card.dir.join("drm")).ok().and_then(|d| {
            d.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .find(|n| n.starts_with("renderD"))
        });
        let Some(file) = node.and_then(|n| std::fs::File::open(Path::new("/dev/dri").join(n)).ok())
        else {
            eprintln!("SKIP: no render node of {} could be opened", card.name);
            return;
        };
        let mut gpu = LinuxGpu::discover();
        let p = gpu.process_clients();
        eprintln!("card    {}", gpu.describe());
        eprintln!("process {p:?}");
        if p.clients == 0 {
            eprintln!("SKIP: this kernel publishes no fdinfo for a DRM client");
            assert_eq!(gpu.vram_used(), None);
            return;
        }
        assert_eq!(gpu.chosen(), Chosen::ByClient);
        assert_eq!(gpu.why_no_process_share(), None);
        if let Some(v) = gpu.vram_used() {
            assert!(
                load.vram_total.is_none_or(|t| v <= t),
                "this process's {v} B exceeds the device"
            );
        }
        let _ = gpu.utilisation();
        if let Some(u) = gpu.utilisation() {
            assert!((0.0..=1.0).contains(&u), "{u}");
        }
        drop(file);
    }
}
