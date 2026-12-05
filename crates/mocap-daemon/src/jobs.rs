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
