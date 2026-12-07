//! `mocap serve` from the outside (`CLI-5`).
//!
//! The claim `CLI-5` is about cannot be tested in process: it is that a daemon runs in *its own*
//! process and that other processes can connect to it. Everything in this file therefore drives
//! the real `mocap` binary — a served daemon in one process, `mocap record` in a second, and a
//! protocol client in this one — rather than a [`mocap_daemon::Daemon`] built in a test.
//!
//! Before `serve`, nothing in the repository could do this, which is why the Blender addon's
//! launch path is tested against a shell script that only creates the socket path (`ADD-5`).

use mocap_core::mode::Mode;
use mocap_core::protocol::{Command as Request, Reply};
use mocap_core::stream::{Frame, Subject};
use mocap_daemon::Client;
use mocap_io::take::{TakeHeader, TakeReader, TakeWriter};
use mocap_rig::Rig;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// The binary under test: the one Cargo just built, which is also the one an addon user points
/// their preferences at.
const MOCAP: &str = env!("CARGO_BIN_EXE_mocap");

/// How long a wait for the daemon to come up or go down may take. Generous: a loaded machine is
/// not the subject of these tests.
const BUDGET: Duration = Duration::from_secs(60);

/// A served daemon, killed if the test fails before shutting it down properly.
struct Served {
    child: Child,
    socket: PathBuf,
}

impl Drop for Served {
    fn drop(&mut self) {
        // Only reached when the test did not shut the daemon down itself.
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = std::fs::remove_file(&self.socket);
        }
    }
}

fn dir() -> PathBuf {
    let d = std::env::temp_dir().join(format!("mocap-cli-serve-bin-{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

fn write_take(path: &Path, frames: u64) {
    let rig = Rig::canonical();
    let mut w = TakeWriter::create(path, TakeHeader::new("serve-test", Mode::Transfer))
        .expect("create take");
    for i in 0..frames {
        let p = mocap_rig::rest_pose(&rig);
        let mut f = Frame::new("serve-test", i, i as f64 / 30.0);
        let mut s = Subject::new(1);
        s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
        f.subjects.push(s);
        w.push(f).expect("push");
    }
    w.finish().expect("finish");
}

/// Starts `mocap serve --socket <socket>` and waits, bounded, until a client can connect.
fn serve(socket: &Path) -> Served {
    let _ = std::fs::remove_file(socket);
    let child = Command::new(MOCAP)
        .args(["serve", "--socket"])
        .arg(socket)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn mocap serve");
    let served = Served {
        child,
        socket: socket.to_path_buf(),
    };
    let target = socket.to_str().expect("utf-8 socket path");
    let deadline = Instant::now() + BUDGET;
    while Instant::now() < deadline {
        if Client::connect(target, "serve readiness").is_ok() {
            return served;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("the served daemon never accepted a connection on {target}");
}

/// A separate process records a Take through a daemon `serve` is running, and a third process
/// (this one) shuts that daemon down afterwards.
///
/// This is the whole of `CLI-5`: `record` attaches, it has something to attach to, and the
/// daemon outlives neither its process nor its socket.
#[cfg(unix)]
#[test]
fn a_served_daemon_records_a_take_for_a_separate_process() {
    let socket = dir().join("serve-record.sock");
    let src = dir().join("serve-in.take");
    let out = dir().join("serve-out.take");
    write_take(&src, 24);
    let mut served = serve(&socket);

    // Process two: the CLI's own `record`, attaching over the socket. Its default is to look
    // for a daemon at the per-user socket, so this is the ordinary client path.
    let recorded = Command::new(MOCAP)
        .arg("record")
        .arg(&out)
        .arg("--socket")
        .arg(&socket)
        .args(["--mode", "transfer", "--from"])
        .arg(&src)
        .output()
        .expect("run mocap record");
    let stderr = String::from_utf8_lossy(&recorded.stderr).to_string();
    assert!(
        recorded.status.success(),
        "record against a served daemon failed: {stderr}"
    );
    let mut r = TakeReader::open(&out).expect("open the recording");
    assert_eq!(r.frames(), 24, "every frame of the source");
    assert_eq!(r.read_all().expect("read").len(), 24);

    // Process three: a protocol client, which sees the same daemon and shuts it down.
    let mut c = Client::connect(socket.to_str().expect("utf-8"), "serve test").expect("connect");
    let Reply::Sessions(sessions) = c.request(Request::ListSessions).expect("list") else {
        panic!("expected a session list");
    };
    assert!(sessions.is_empty(), "the recording closed its session");
    c.request(Request::Shutdown).expect("shutdown");
    let status = served.child.wait().expect("wait for the daemon");
    assert!(status.success(), "serve exited with {status}");
    assert!(
        !socket.exists(),
        "the socket must not outlive the process: {}",
        socket.display()
    );
}

/// Remote daemons are out of scope, so a non-loopback address is refused — by the CLI, before
/// anything is bound, and with the flag the user typed in the message.
#[test]
fn serving_a_non_loopback_address_is_refused_and_binds_nothing() {
    let socket = dir().join("serve-refused.sock");
    let _ = std::fs::remove_file(&socket);
    let out = Command::new(MOCAP)
        .args(["serve", "--tcp", "10.0.0.1:9510", "--socket"])
        .arg(&socket)
        .output()
        .expect("run mocap serve");
    assert!(!out.status.success(), "a remote address must be refused");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--tcp"), "{stderr}");
    assert!(stderr.contains("loopback"), "{stderr}");
    assert!(
        !socket.exists(),
        "a refused request must not create a socket"
    );
}

/// The daemon a client finds is the one the shipped stage factory builds, and a Take source
/// through it is the same conversation `replay` has in process: `--socket` makes `replay` attach
/// instead of starting its own.
#[cfg(unix)]
#[test]
fn replay_attaches_to_a_served_daemon() {
    let socket = dir().join("serve-replay.sock");
    let src = dir().join("serve-replay-in.take");
    write_take(&src, 12);
    let mut served = serve(&socket);
    let out = Command::new(MOCAP)
        .arg("replay")
        .arg(&src)
        .arg("--socket")
        .arg(&socket)
        .output()
        .expect("run mocap replay");
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "replay failed: {stderr}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("12 frame(s)"), "{stdout}");
    let mut c = Client::connect(socket.to_str().expect("utf-8"), "serve test").expect("connect");
    c.request(Request::Shutdown).expect("shutdown");
    assert!(served.child.wait().expect("wait").success());
    assert!(!socket.exists(), "the socket must not outlive the process");
}
