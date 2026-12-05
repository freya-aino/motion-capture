//! Transfer jobs: process a Take with the non-causal canonical solve, with progress events and
//! cancellation. `Retarget` writes a glTF clip; `Bake` streams the poses to the requesting client.

use crate::queue::Policy;
use crate::session::Outbox;
use mocap_core::protocol::{Event, JobId, JobOutcome, ServerMessage};
use mocap_io::take::TakeReader;
use mocap_rig::Rig;
use mocap_rig::canonical::{CanonicalOptions, solve_clip_with};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

pub enum JobKind {
    Retarget {
        take: String,
        output: String,
        track_id: Option<u64>,
    },
    Bake {
        take: String,
        start: Option<u64>,
        end: Option<u64>,
        step: u64,
    },
}

pub struct Job {
    pub id: JobId,
    cancel: Arc<AtomicBool>,
    handle: Mutex<Option<JoinHandle<()>>>,
    finished: Arc<AtomicBool>,
}

impl Job {
    pub fn start(id: JobId, kind: JobKind, rig: Arc<Rig>, outbox: Arc<Outbox>) -> Arc<Job> {
        let cancel = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let (c, f) = (cancel.clone(), finished.clone());
        let handle = std::thread::Builder::new()
            .name(format!("job-{id}"))
            .spawn(move || {
                let send = |e: Event| {
                    outbox.push(ServerMessage::Event(e), Policy::Block);
                };
                let outcome = match run(id, kind, &rig, &c, &send) {
                    Ok(Some((frames, output))) => JobOutcome::Completed { frames, output },
                    Ok(None) => JobOutcome::Cancelled,
                    Err(error) => JobOutcome::Failed { error },
                };
                send(Event::JobFinished { job: id, outcome });
                f.store(true, Ordering::SeqCst);
            })
            .expect("spawn job");
        Arc::new(Job {
            id,
            cancel,
            handle: Mutex::new(Some(handle)),
            finished,
        })
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst)
    }

    pub fn join(&self) {
        if let Some(h) = self.handle.lock().expect("lock").take() {
            let _ = h.join();
        }
    }
}

type Done = Option<(u64, Option<String>)>;

fn run(
    id: JobId,
    kind: JobKind,
    rig: &Rig,
    cancel: &AtomicBool,
    send: &dyn Fn(Event),
) -> Result<Done, String> {
    let take = match &kind {
        JobKind::Retarget { take, .. } | JobKind::Bake { take, .. } => take.clone(),
    };
    let mut reader = TakeReader::open(&take).map_err(|e| format!("{take}: {e}"))?;
    let frames = reader.read_all().map_err(|e| e.to_string())?;
    let track = match &kind {
        JobKind::Retarget {
            track_id: Some(t), ..
        } => *t,
        _ => frames
            .iter()
            .find_map(|f| f.subjects.first().map(|s| s.track_id))
            .ok_or("take has no subjects")?,
    };
    let mut progress = |done: usize, total: usize| {
        send(Event::Progress {
            job: id,
            done: done as u64,
            total: total as u64,
        });
        !cancel.load(Ordering::SeqCst)
    };
    let Some(poses) = solve_clip_with(
        rig,
        &CanonicalOptions::default(),
        &frames,
        track,
        &mut progress,
    ) else {
        return Ok(None);
    };
    if poses.is_empty() {
        return Err(format!("track {track} has no world-space observations"));
    }
    match kind {
        JobKind::Retarget { output, .. } => {
            let name = std::path::Path::new(&take)
                .file_stem()
                .map_or("take".into(), |s| s.to_string_lossy().into_owned());
            mocap_io::gltf::write_clip(&output, rig, &poses, &name).map_err(|e| e.to_string())?;
            Ok(Some((poses.len() as u64, Some(output))))
        }
        JobKind::Bake {
            start, end, step, ..
        } => {
            let (s, e) = (start.unwrap_or(0), end.unwrap_or(u64::MAX));
            let mut n = 0;
            for p in poses
                .into_iter()
                .filter(|p| p.frame_index >= s && p.frame_index < e)
                .step_by(step.max(1) as usize)
            {
                if cancel.load(Ordering::SeqCst) {
                    return Ok(None);
                }
                send(Event::Pose {
                    source: id,
                    frame: p,
                });
                n += 1;
            }
            Ok(Some((n, None)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::Queue;
    use mocap_core::math::Quat;
    use mocap_core::mode::Mode;
    use mocap_core::stream::{Frame, Subject};
    use mocap_io::take::{TakeHeader, TakeWriter};
    use mocap_rig::testutil::{Lcg, random_pose};
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-jobs-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        dir.join(name)
    }

    /// A Take long enough to span several solver windows, so a job can be caught mid-flight.
    fn take(path: &Path, frames: u64) -> Arc<Rig> {
        let rig = Rig::canonical();
        let mut rng = Lcg(0xb0b5 ^ frames);
        let mut w =
            TakeWriter::create(path, TakeHeader::new("jobs", Mode::Transfer)).expect("create");
        for i in 0..frames {
            let p = random_pose(&rig, &mut rng, 0.4);
            let mut f = Frame::new("jobs", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(mocap_rig::canonical::observe(&rig, &p, true));
            f.subjects.push(s);
            w.push(f).expect("push");
        }
        w.finish().expect("finish");
        Arc::new(rig)
    }

    /// Drains the outbox until the job reports its outcome. Each pop also releases one blocked
    /// `send`, which is how the cancellation test holds the job still.
    fn outcome(outbox: &Outbox, id: JobId) -> (JobOutcome, usize) {
        let mut progress = 0;
        loop {
            match outbox.pop_timeout(Duration::from_secs(30)) {
                Some(ServerMessage::Event(Event::Progress { .. })) => progress += 1,
                Some(ServerMessage::Event(Event::JobFinished { job, outcome })) if job == id => {
                    return (outcome, progress);
                }
                Some(_) => {}
                None => panic!("job {id} went silent without reporting an outcome"),
            }
        }
    }

    #[test]
    fn a_bake_job_streams_the_requested_range_and_completes() {
        let path = tmp("bake.take");
        let rig = take(&path, 12);
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        let job = Job::start(
            7,
            JobKind::Bake {
                take: path.display().to_string(),
                start: Some(2),
                end: Some(10),
                step: 3,
            },
            rig,
            outbox.clone(),
        );
        assert_eq!(job.id, 7);
        let mut indices = vec![];
        let got = loop {
            match outbox.pop_timeout(Duration::from_secs(30)) {
                Some(ServerMessage::Event(Event::Pose { source, frame })) => {
                    assert_eq!(source, 7, "poses are tagged with the job, not a session");
                    indices.push(frame.frame_index);
                }
                Some(ServerMessage::Event(Event::JobFinished { outcome, .. })) => break outcome,
                Some(_) => {}
                None => panic!("silent"),
            }
        };
        assert_eq!(indices, [2, 5, 8]);
        assert_eq!(
            got,
            JobOutcome::Completed {
                frames: 3,
                output: None
            }
        );
        job.join();
        assert!(job.is_finished());
    }

    /// Cancellation mid-job, deterministically: the outbox holds one message, so the job parks
    /// in its second `send` from the progress closure until the test drains it. Cancelling while
    /// it is parked means the next progress callback is the one that refuses to continue - no
    /// sleeping and no race with a fast machine finishing the solve first.
    #[test]
    fn a_cancelled_job_reports_cancelled_instead_of_hanging() {
        let path = tmp("cancel.take");
        let rig = take(&path, 48);
        let outbox: Arc<Outbox> = Arc::new(Queue::new(1));
        let job = Job::start(
            3,
            JobKind::Bake {
                take: path.display().to_string(),
                start: None,
                end: None,
                step: 1,
            },
            rig,
            outbox.clone(),
        );
        // Nothing is drained yet, so the job cannot have run more than one solver window.
        job.cancel();
        let (got, progress) = outcome(&outbox, 3);
        assert_eq!(got, JobOutcome::Cancelled);
        assert!(
            progress > 0,
            "the solve must have started before cancelling"
        );
        // The thread is joinable: a cancelled job unwinds rather than leaking.
        job.join();
        assert!(job.is_finished());
        job.join();
        // Cancelling a finished job is harmless.
        job.cancel();
    }

    #[test]
    fn a_retarget_job_writes_a_clip() {
        let path = tmp("retarget.take");
        let out = tmp("retarget.glb");
        let rig = take(&path, 12);
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        let job = Job::start(
            9,
            JobKind::Retarget {
                take: path.display().to_string(),
                output: out.display().to_string(),
                track_id: Some(1),
            },
            rig,
            outbox.clone(),
        );
        assert_eq!(
            outcome(&outbox, 9).0,
            JobOutcome::Completed {
                frames: 12,
                output: Some(out.display().to_string())
            }
        );
        job.join();
        assert!(mocap_io::gltf::read_glb(&std::fs::read(&out).expect("glb")).is_some());
    }

    #[test]
    fn a_job_reports_why_it_failed() {
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        let job = Job::start(
            1,
            JobKind::Retarget {
                take: "/nonexistent.take".into(),
                output: tmp("never.glb").display().to_string(),
                track_id: None,
            },
            Arc::new(Rig::canonical()),
            outbox.clone(),
        );
        match outcome(&outbox, 1).0 {
            JobOutcome::Failed { error } => assert!(error.contains("nonexistent.take"), "{error}"),
            other => panic!("{other:?}"),
        }
        job.join();

        // An unknown track is a failure, not an empty success.
        let path = tmp("wrong-track.take");
        let rig = take(&path, 8);
        let job = Job::start(
            2,
            JobKind::Retarget {
                take: path.display().to_string(),
                output: tmp("never2.glb").display().to_string(),
                track_id: Some(404),
            },
            rig,
            outbox.clone(),
        );
        match outcome(&outbox, 2).0 {
            JobOutcome::Failed { error } => assert!(error.contains("404"), "{error}"),
            other => panic!("{other:?}"),
        }
        job.join();
    }

    /// `step = 0` would be an infinite loop; the job clamps it to 1.
    #[test]
    fn a_zero_step_is_clamped() {
        let path = tmp("step0.take");
        let rig = take(&path, 8);
        let outbox: Arc<Outbox> = Arc::new(Queue::new(256));
        let job = Job::start(
            5,
            JobKind::Bake {
                take: path.display().to_string(),
                start: None,
                end: None,
                step: 0,
            },
            rig,
            outbox.clone(),
        );
        assert_eq!(
            outcome(&outbox, 5).0,
            JobOutcome::Completed {
                frames: 8,
                output: None
            }
        );
        job.join();
    }

    /// The same Take through the same job twice gives bit-identical poses: docs/modes.md,
    /// *Transfer: fully reproducible*.
    #[test]
    fn transfer_jobs_are_reproducible() {
        let path = tmp("determinism.take");
        let rig = take(&path, 12);
        let run = || {
            let outbox: Arc<Outbox> = Arc::new(Queue::new(512));
            let job = Job::start(
                1,
                JobKind::Bake {
                    take: path.display().to_string(),
                    start: None,
                    end: None,
                    step: 1,
                },
                rig.clone(),
                outbox.clone(),
            );
            let mut poses = vec![];
            loop {
                match outbox.pop_timeout(Duration::from_secs(30)) {
                    Some(ServerMessage::Event(Event::Pose { frame, .. })) => poses.push(frame),
                    Some(ServerMessage::Event(Event::JobFinished { .. })) => break,
                    Some(_) => {}
                    None => panic!("silent"),
                }
            }
            job.join();
            poses
        };
        let (a, b) = (run(), run());
        assert_eq!(a.len(), 12);
        // Bit-identical, not merely close: `PoseFrame` compares every quaternion component, and
        // `Quat::angle_to` could not see a difference below ~9e-4 rad anyway.
        assert_eq!(a, b, "a Transfer job must be reproducible");
        assert!(
            a.iter().any(|p| p.pose.rotations[1] != Quat::IDENTITY),
            "the comparison must be against real motion"
        );
    }
}
