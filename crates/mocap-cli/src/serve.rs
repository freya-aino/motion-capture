//! `mocap serve`: run the daemon until it is shut down (`CLI-5`).
//!
//! [`mocap_daemon`] is a library, and before this subcommand **nothing in the repository
//! started a daemon a client could connect to**: `record` *attaches* to one, and `replay`,
//! `bake` and `bench` start one in this process on a loopback port of the kernel's choosing,
//! which no other process can find. The Blender addon exists to talk to a daemon, so its launch
//! path had nothing but a shell script to point at (`ADD-5`).
//!
//! **This is wiring, not policy.** Every decision it looks like it is making belongs to
//! [`mocap_daemon`]: the default socket is [`DaemonConfig::default_socket`]
//! (`$XDG_RUNTIME_DIR/mocap.sock`), the default TCP listener is loopback on the published
//! [`mocap_daemon::DEFAULT_TCP_PORT`], non-loopback addresses are refused because remote daemons
//! are out of scope, and the stages a session runs are [`DaemonConfig::stages`]' — the shipped
//! factory, which styles (`DMN-7`). This module chooses none of them; it picks the listeners from
//! the command line and blocks. The one thing it sets that the library leaves unset is the GPU
//! probe (`CLI-2`): [`DaemonConfig::new`] defaults to no probe so that the library does not
//! depend on the machine, and a daemon run for somebody reads the real card through
//! [`mocap_daemon::gpu::LinuxGpu`], which is the daemon's own type and the daemon's own rules.
//!
//! **Shutdown.** [`mocap_daemon::Daemon::wait`] returns when a client sends the protocol's
//! `Shutdown`, closes the sessions and removes the socket file, so the socket does not outlive
//! the process. A signal is the one case it cannot cover — this crate has no signal handling and
//! will not grow a dependency for one — so a daemon killed with Ctrl-C leaves its socket behind;
//! the next daemon's bind clears a stale socket itself ([`mocap_daemon::Daemon::start`]), and the
//! command says so rather than leaving a reader to find out.

use mocap_daemon::gpu::LinuxGpu;
use mocap_daemon::{Client, DEFAULT_TCP_PORT, Daemon, DaemonConfig};
use mocap_rig::Rig;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// `mocap serve`: options as parsed from the command line.
pub struct ServeOptions {
    /// Unix socket to listen on; `None` means the per-user default, unless `--tcp` was given.
    pub socket: Option<PathBuf>,
    /// Loopback TCP address to listen on. Remote addresses are refused.
    pub tcp: Option<SocketAddr>,
    /// Physics alignment for a session that does not ask for its own, on this simulator
    /// (`DaemonConfig::align`); `None` aligns only the sessions that ask (`DMN-21`).
    pub align: Option<mocap_core::protocol::AlignSimulator>,
}

impl ServeOptions {
    /// The one thing worth refusing before anything is bound. The daemon enforces the same rule
    /// ([`mocap_daemon::server::ServeError::NotLoopback`]); checking it here means a bad request
    /// costs nothing, names the flag the user typed, and creates no socket on the way out.
    pub fn check(&self) -> Result<(), String> {
        if let Some(a) = self.tcp
            && !a.ip().is_loopback()
        {
            return Err(format!(
                "--tcp {a} is not a loopback address: remote daemons are out of scope, so the \
                 daemon refuses them (try 127.0.0.1:{DEFAULT_TCP_PORT})"
            ));
        }
        if !cfg!(unix) && self.socket.is_some() {
            return Err(
                "--socket needs Unix domain sockets, which this platform does not have: use \
                 --tcp instead"
                    .into(),
            );
        }
        Ok(())
    }

    /// Which listeners this run asks for: `(socket, tcp)`.
    ///
    /// A run that names neither gets the per-user socket, which is where every client looks by
    /// default. `--tcp` alone means TCP alone: also opening the per-user socket behind the
    /// user's back would collide with a daemon already holding it. Where there are no Unix
    /// sockets the loopback transport is the only one, so the default is the published port.
    pub fn listeners(&self) -> (Option<PathBuf>, Option<SocketAddr>) {
        if !cfg!(unix) {
            return (
                None,
                Some(self.tcp.unwrap_or_else(DaemonConfig::default_tcp)),
            );
        }
        let socket = match (&self.socket, self.tcp) {
            (Some(p), _) => Some(p.clone()),
            (None, Some(_)) => None,
            (None, None) => Some(DaemonConfig::default_socket()),
        };
        (socket, self.tcp)
    }
}

/// Starts the daemon the options describe, without waiting for it.
///
/// Separated from [`serve`] so a test can start one, talk to it and shut it down; the command
/// itself blocks.
pub fn start(opts: &ServeOptions) -> Fallible<Daemon> {
    opts.check()?;
    let (socket, tcp) = opts.listeners();
    // Everything else is the daemon's default, deliberately: the rig is the Canonical Rig, the
    // budget is docs/modes.md's, and `stages` is the shipped factory (which styles, `DMN-7`).
    let mut config = DaemonConfig::new(Rig::canonical());
    config.socket = socket;
    config.tcp = tcp;
    // The one thing that is not the library's default: the library's probe is `NoGpu`, so that
    // nothing it does depends on the machine, and a daemon somebody runs reads the real card.
    // Each session's governor gets this process's own share and the device's total (`CLI-2`).
    config.gpu = std::sync::Arc::new(|| Box::new(LinuxGpu::discover()));
    if let Some(simulator) = opts.align {
        // Refused here, before anything is bound, if this build cannot honour it — rather than
        // on the first session a client creates.
        mocap_daemon::align::AlignBackend::from_request(simulator)?;
        config.align = Some(mocap_core::protocol::AlignRequest { simulator });
    }
    Ok(Daemon::start(config)?)
}

/// Runs the daemon until a client shuts it down.
pub fn serve(opts: &ServeOptions) -> Fallible<()> {
    let daemon = start(opts)?;
    if let Some(p) = &daemon.socket {
        println!("listening on {}", p.display());
    }
    if let Some(a) = daemon.tcp_addr {
        println!("listening on tcp {a}");
    }
    match opts.align {
        None => println!(
            "stages  the daemon's shipped factory: pass-through extraction, the canonical solve \
             behind the procedural style stack, post-processing, an identity retarget, the \
             engine resampler; physics alignment for a session that asks for it"
        ),
        Some(simulator) => println!(
            "stages  the shipped factory, with physics alignment on {simulator:?} between the \
             style stack and post-processing for every session that does not ask for its own. \
             The joints follow the solve under the oracle action, not a trained policy, and the \
             root is held on it by a residual wrench"
        ),
    }
    println!("{}", gpu_line(&LinuxGpu::discover()));
    // Said on every run, because a daemon that is listening is not a motion capture system:
    // nothing here pushes frames, and nothing here extracts anything from a camera.
    println!(
        "note    camera capture, calibration and clock sync are external to this workspace, so \
         nothing pushes frames into this daemon: a Push session will sit idle until a capture \
         client feeds it. A Take source (mocap record --from, mocap replay --socket) is the one \
         source that exists here."
    );
    println!(
        "shut down with `mocap shutdown` (the protocol's Shutdown command); the socket is \
         removed then. A signal is still not handled -- DEC-25 chose the protocol route over a \
         signal-handling dependency -- so Ctrl-C leaves the socket behind and the next daemon's \
         bind clears it."
    );
    // Blocks until `Shutdown`; closes the sessions and removes the socket file.
    daemon.wait();
    println!("daemon shut down");
    Ok(())
}

/// What the Live governor's GPU probe reads on this machine, in one line.
///
/// The caps are held against this process's own share, and the shipped stages are CPU-side, so
/// today the share is unmeasured and the governor has no GPU opinion; what it does get is the
/// device's total, which is what a tier's VRAM reservation is refused against.
fn gpu_line(gpu: &LinuxGpu) -> String {
    let total = match gpu.device_load().vram_total {
        Some(t) => format!("{:.0} MiB of VRAM in total", t as f64 / 1048576.0),
        None => "VRAM total not measured".to_string(),
    };
    let share = match gpu.why_no_process_share() {
        Some(why) => format!("this daemon's own GPU share is not measured ({why})"),
        None => "this daemon's own GPU share is read from its DRM clients".to_string(),
    };
    format!(
        "gpu     the Live governor reads {}: {total}; {share}",
        gpu.describe()
    )
}

/// Stop a running daemon by sending the protocol's `Shutdown` (`CLI-7`,
/// [`DEC-25`](../../../docs/adr/dec-25-daemon-shutdown.md)).
///
/// This is the half of `CLI-7` that needed no dependency. The row recorded the item as blocked
/// on a "no-new-dependencies rule" for `libc`/`signal-hook`; that rule was written down nowhere
/// (`DEC-23`), and `DEC-25` then chose this route anyway, because `serve` already handles
/// `Shutdown` -- closing the sessions and removing the socket -- and nothing sent it.
///
/// What this does **not** do is handle signals. A daemon stopped by SIGTERM from a shell, a
/// service manager or a crash still dies without cleanup, which `DEC-25` accepts.
pub fn shutdown(socket: Option<&Path>) -> Fallible<()> {
    let path = socket.map_or_else(DaemonConfig::default_socket, Path::to_path_buf);
    let target = path.to_str().ok_or("socket path is not valid UTF-8")?;
    // Reachability, not absence: the path can also be unusable, and saying "no daemon is
    // running" would send the reader looking in the wrong place (as `Attached::attach` notes).
    let mut client = Client::connect(target, "mocap shutdown").map_err(|e| {
        format!(
            "cannot reach a daemon at {}: {e} (is one running? --socket selects another)",
            path.display()
        )
    })?;
    client
        .request(mocap_core::protocol::Command::Shutdown)
        .map_err(|e| format!("shutdown was refused: {e}"))?;
    println!("daemon at {} shut down", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line `serve` prints about the probe never offers a figure it does not have.
    #[test]
    fn the_gpu_line_names_what_is_read_and_what_is_not() {
        let nowhere = Path::new("/nonexistent-mocap-test");
        let line = gpu_line(&LinuxGpu::discover_in(nowhere, nowhere));
        assert!(line.contains("no DRM card found"), "{line}");
        assert!(line.contains("VRAM total not measured"), "{line}");
        assert!(line.contains("GPU share is not measured"), "{line}");
        assert!(!line.contains(" 0 MiB"), "{line}");
        // And on this machine, whatever it has.
        eprintln!("{}", gpu_line(&LinuxGpu::discover()));
    }
    use mocap_core::protocol::{Command, Reply};
    use mocap_daemon::Client;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-cli-serve-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir.join(name)
    }

    #[test]
    fn a_run_that_names_nothing_listens_on_the_per_user_socket() {
        let (socket, tcp) = ServeOptions {
            socket: None,
            tcp: None,
            align: None,
        }
        .listeners();
        assert_eq!(tcp, None);
        if cfg!(unix) {
            assert_eq!(socket, Some(DaemonConfig::default_socket()));
        } else {
            assert!(socket.is_none());
        }
    }

    #[test]
    fn tcp_alone_does_not_also_open_the_per_user_socket() {
        let addr: SocketAddr = "127.0.0.1:9510".parse().expect("loopback");
        let opts = ServeOptions {
            socket: None,
            tcp: Some(addr),
            align: None,
        };
        opts.check().expect("loopback is allowed");
        let (socket, tcp) = opts.listeners();
        assert_eq!(socket, None, "the user asked for TCP only");
        assert_eq!(tcp, Some(addr));
    }

    #[test]
    fn a_non_loopback_address_is_refused_before_anything_is_bound() {
        let opts = ServeOptions {
            socket: Some(tmp("never-created.sock")),
            tcp: Some("10.0.0.1:9510".parse().expect("address")),
            align: None,
        };
        let e = opts.check().expect_err("remote daemons are out of scope");
        assert!(e.contains("--tcp"), "{e}");
        assert!(e.contains("loopback"), "{e}");
        // `start` refuses on the same check, so the socket it was also asked for is never made.
        let socket = tmp("never-created.sock");
        let _ = std::fs::remove_file(&socket);
        assert!(start(&opts).is_err());
        assert!(
            !socket.exists(),
            "nothing may be bound by a refused request"
        );
    }

    /// The default port is part of the protocol contract, not a local choice: a client with no
    /// way to be told a port (the addon's connection panel) defaults to it.
    #[test]
    fn the_default_tcp_listener_is_the_published_loopback_port() {
        let a = DaemonConfig::default_tcp();
        assert!(a.ip().is_loopback());
        assert_eq!(a.port(), DEFAULT_TCP_PORT);
    }

    /// A served daemon is a daemon: a client connects to it over the socket it was given,
    /// speaks the protocol, and shuts it down — after which the socket file is gone.
    ///
    /// Here the client is in this process; `tests/serve.rs` does the same thing from a *separate*
    /// process against the real binary, which is the claim `CLI-5` is about.
    #[cfg(unix)]
    #[test]
    fn a_served_daemon_answers_a_client_and_cleans_up_its_socket() {
        let socket = tmp("serve-unit.sock");
        let _ = std::fs::remove_file(&socket);
        let daemon = start(&ServeOptions {
            socket: Some(socket.clone()),
            tcp: None,
            align: None,
        })
        .expect("serve");
        assert_eq!(daemon.socket.as_deref(), Some(socket.as_path()));
        assert!(socket.exists(), "the socket is bound before any client");
        let mut c =
            Client::connect(socket.to_str().expect("utf-8"), "serve test").expect("connect");
        let Reply::Sessions(sessions) = c.request(Command::ListSessions).expect("list") else {
            panic!("expected a session list");
        };
        assert!(sessions.is_empty(), "a fresh daemon has no sessions");
        c.request(Command::Shutdown).expect("shutdown");
        // The same wait the command blocks on: it returns on `Shutdown` and removes the socket.
        daemon.wait();
        assert!(!socket.exists(), "the socket must not outlive the daemon");
    }
    /// `CLI-7`'s acceptance criterion, on the half that needed no dependency: the subcommand
    /// stops a running daemon and the socket does not outlive it. Before `DEC-25` nothing sent
    /// `Shutdown`, so the only stop path in the whole system was the signal the daemon does not
    /// handle.
    #[cfg(unix)]
    #[test]
    fn the_shutdown_subcommand_stops_a_daemon_and_removes_its_socket() {
        let socket = tmp("shutdown-unit.sock");
        let _ = std::fs::remove_file(&socket);
        let daemon = start(&ServeOptions {
            socket: Some(socket.clone()),
            tcp: None,
            align: None,
        })
        .expect("serve");
        assert!(socket.exists(), "the socket is bound before any client");
        super::shutdown(Some(socket.as_path())).expect("shutdown");
        daemon.wait();
        assert!(!socket.exists(), "the socket must not outlive the daemon");
    }

    /// Phrased as reachability, not absence -- the same distinction `Attached::attach` makes:
    /// the path can be unusable rather than unserved, and claiming no daemon is running would
    /// send the reader looking in the wrong place.
    #[cfg(unix)]
    #[test]
    fn stopping_a_daemon_that_is_not_there_reports_reachability_not_absence() {
        let socket = tmp("shutdown-absent.sock");
        let _ = std::fs::remove_file(&socket);
        let err = super::shutdown(Some(socket.as_path()))
            .expect_err("nothing is listening")
            .to_string();
        assert!(err.contains("cannot reach a daemon at"), "{err}");
        assert!(err.contains("--socket selects another"), "{err}");
    }
}
