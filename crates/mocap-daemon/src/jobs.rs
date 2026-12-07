//! Transfer jobs: process a Take with the non-causal canonical solve, with progress events and
//! cancellation. `Retarget` writes a glTF clip; `Bake` streams the poses to the requesting client.
//!
//! A `Bake` may also ask for *reduced keys* (`ADD-3`): see [`keys`], which is the one place this
//! crate answers "which frames does a curve have to be keyed on", and answers it by calling
//! `mocap_retarget::clip::reduce` rather than by having an opinion of its own.

use crate::queue::Policy;
use crate::session::Outbox;
use mocap_core::protocol::{Event, JobId, JobOutcome, ServerMessage};
use mocap_io::take::TakeReader;
use mocap_retarget::clip::{Clip, Curve, ReduceOptions};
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
        /// `Command::Bake`'s own field: `None` is the dense stream, `Some` asks for the key set
        /// (gated on `capability::BAKE_REDUCE`, which this daemon advertises).
        reduce: Option<ReduceOptions>,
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
                report(id, kind, &rig, &c, &|e: Event| {
                    outbox.push(ServerMessage::Event(e), Policy::Block);
                });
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

/// Run one job to completion, reporting its progress and then its outcome through `send`.
///
/// This is the whole job: [`Job::start`] is this function on a thread of its own with an
/// [`Outbox`] for `send`, and nothing else. Keeping it callable without a thread is what lets
/// the tests drive a job on their own thread, so that what they assert — the clip written, the
/// range streamed, two runs being identical — does not depend on a worker being scheduled
/// (`DMN-18`).
fn report(id: JobId, kind: JobKind, rig: &Rig, cancel: &AtomicBool, send: &dyn Fn(Event)) {
    let outcome = match run(id, kind, rig, cancel, send) {
        Ok(Some((frames, output))) => JobOutcome::Completed { frames, output },
        Ok(None) => JobOutcome::Cancelled,
        Err(error) => JobOutcome::Failed { error },
    };
    send(Event::JobFinished { job: id, outcome });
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
            start,
            end,
            step,
            reduce,
            ..
        } => {
            let (s, e) = (start.unwrap_or(0), end.unwrap_or(u64::MAX));
            // The frames this bake will deliver, decided before anything is sent: the key set
            // has to be computed over exactly these and has to arrive before the first of them.
            let clip = Clip::new(
                poses
                    .into_iter()
                    .filter(|p| p.frame_index >= s && p.frame_index < e)
                    .step_by(step.max(1) as usize)
                    .collect(),
            );
            if let Some(opts) = reduce {
                // Checked here and not only per pose: the reduction is `O(frames * curves)`
                // work between the last progress report and the first pose, so a client that
                // cancelled during the solve would otherwise wait it out.
                if cancel.load(Ordering::SeqCst) {
                    return Ok(None);
                }
                send(Event::BakeKeys {
                    job: id,
                    keys: keys(&clip, rig, &opts),
                });
            }
            let mut n = 0;
            for p in clip.frames {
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

/// The key set a reduced bake resolved to, in the shape [`Event::BakeKeys`] carries.
///
/// The algorithm is `mocap_retarget::clip::reduce`'s and stays there: this is a translation of
/// its answer into the protocol's numbering, and nothing else. A second reduction in the daemon
/// — or in a client — would be a second answer to a question that has a fixed point.
///
/// `clip` holds exactly the frames the bake will deliver, range and step already applied. Two
/// reasons, and they point the same way: a key set naming a frame the client is never sent is a
/// key it cannot place, and reducing over the undelivered frames would measure motion the client
/// cannot see, so the keys it did get would not reconstruct what it was given.
///
/// The indices are translated out of the clip's own `0..n` into the take's `frame_index`, which
/// is what `PoseFrame` carries and therefore the only numbering both sides can name a frame in.
/// `reduce` returns an entry per curve, so the "a curve with no entry is keyed on every frame"
/// case `Event::BakeKeys` documents is a client-side allowance, not something this sends.
fn keys(clip: &Clip, rig: &Rig, opts: &ReduceOptions) -> Vec<(Curve, Vec<u64>)> {
    let reduced = mocap_retarget::clip::reduce(clip, rig, opts);
    reduced
        .curves()
        .map(|c| {
            let frames = reduced
                .keys_of(c)
                .iter()
                .map(|i| clip.frames[*i].frame_index)
                .collect();
            (c.clone(), frames)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::queue::Queue;
    use mocap_core::math::Quat;
    use mocap_core::mode::Mode;
    use mocap_core::pose::PoseFrame;
    use mocap_core::stream::{Frame, Subject};
    use mocap_io::take::{TakeHeader, TakeWriter};
    use mocap_rig::testutil::{Lcg, random_pose};
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};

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

    /// A Take that holds one pose for every frame: the fixture a reduction can be measured on.
    ///
    /// `take` above draws an independent random pose per frame, which is noise rather than
    /// motion -- at a 1 mrad tolerance a reduction of it drops nothing, so it cannot show a
    /// reduction working. A hold can: every curve is constant, and a constant curve's reduction
    /// is exactly its two ends.
    fn held_take(path: &Path, frames: u64) -> Arc<Rig> {
        let rig = Rig::canonical();
        let p = random_pose(&rig, &mut Lcg(0x5711), 0.4);
        let body = mocap_rig::canonical::observe(&rig, &p, true);
        let mut w =
            TakeWriter::create(path, TakeHeader::new("held", Mode::Transfer)).expect("create");
        for i in 0..frames {
            let mut f = Frame::new("held", i, i as f64 / 30.0);
            let mut s = Subject::new(1);
            s.body = Some(body.clone());
            f.subjects.push(s);
            w.push(f).expect("push");
        }
        w.finish().expect("finish");
        Arc::new(rig)
    }

    /// Runs a job on the test's own thread, returning its outcome and the events it sent, in
    /// order.
    ///
    /// `DMN-18`: these tests used to read a job's events out of an `Outbox` with a 30 s
    /// `pop_timeout`, which reported a worker thread that had not been scheduled yet as a job
    /// that had gone silent — the same words a real deadlock produces, which is what made the
    /// failures worth discounting. Nothing they assert needs a thread: [`report`] is the whole
    /// job body with `send` injected, so the fixture calls it directly. A test that waits on no
    /// other thread cannot flake on the scheduler, and a job that really hangs now hangs inside
    /// the solve, in this test's own backtrace, instead of being reported as silence 30 seconds
    /// later. The thread itself is covered by
    /// `a_started_job_runs_on_its_own_thread_and_is_joinable`, which waits by joining it.
    fn run_job(id: JobId, kind: JobKind, rig: &Rig) -> (JobOutcome, Vec<Event>) {
        let events = RefCell::new(Vec::new());
        report(id, kind, rig, &AtomicBool::new(false), &|e| {
            events.borrow_mut().push(e)
        });
        let mut events = events.into_inner();
        let Some(Event::JobFinished { job, outcome }) = events.pop() else {
            panic!(
                "a job's last event must be its outcome, not {:?}",
                events.last()
            );
        };
        assert_eq!(job, id, "the outcome names the job it belongs to");
        (outcome, events)
    }

    fn progress(events: &[Event]) -> usize {
        events
            .iter()
            .filter(|e| matches!(e, Event::Progress { .. }))
            .count()
    }

    /// The poses a bake streamed, each asserted to be tagged with the job and not a session.
    fn poses(events: Vec<Event>, job: JobId) -> Vec<PoseFrame> {
        events
            .into_iter()
            .filter_map(|e| match e {
                Event::Pose { source, frame } => {
                    assert_eq!(source, job, "poses are tagged with the job, not a session");
                    Some(frame)
                }
                _ => None,
            })
            .collect()
    }

    /// A dense bake: `Command::Bake` with no `reduce`, which is every older client's bake.
    fn bake(take: &Path, start: Option<u64>, end: Option<u64>, step: u64) -> JobKind {
        JobKind::Bake {
            take: take.display().to_string(),
            start,
            end,
            step,
            reduce: None,
        }
    }

    /// The same bake asking for reduced keys at `opts`.
    fn reduced(take: &Path, step: u64, opts: ReduceOptions) -> JobKind {
        JobKind::Bake {
            take: take.display().to_string(),
            start: None,
            end: None,
            step,
            reduce: Some(opts),
        }
    }

    /// The key set of a reduced bake, and the poses that followed it.
    ///
    /// The ordering is the assertion that cannot be made later: a client allocates its curves
    /// from this event, so a key set arriving after the first pose is a key set that arrived
    /// too late. Asserted on the event *sequence* rather than by timing anything.
    fn bake_keys(events: &[Event], job: JobId) -> Vec<(Curve, Vec<u64>)> {
        let first_pose = events
            .iter()
            .position(|e| matches!(e, Event::Pose { .. }))
            .expect("a completed bake sent poses");
        let position = events
            .iter()
            .position(|e| matches!(e, Event::BakeKeys { .. }))
            .expect("a reduced bake sends its key set");
        assert!(
            position < first_pose,
            "the key set must arrive before the first pose"
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, Event::BakeKeys { .. }))
                .count(),
            1,
            "one key set per job"
        );
        match &events[position] {
            Event::BakeKeys { job: j, keys } => {
                assert_eq!(*j, job, "the key set names the job it belongs to");
                keys.clone()
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_bake_job_streams_the_requested_range_and_completes() {
        let path = tmp("bake.take");
        let rig = take(&path, 12);
        let (outcome, events) = run_job(7, bake(&path, Some(2), Some(10), 3), &rig);
        let indices: Vec<u64> = poses(events, 7).iter().map(|p| p.frame_index).collect();
        assert_eq!(indices, [2, 5, 8]);
        assert_eq!(
            outcome,
            JobOutcome::Completed {
                frames: 3,
                output: None
            }
        );
    }

    /// A reduced bake, and the three things that can only be wrong together (`ADD-3`).
    ///
    /// The fixture **holds one pose** for every frame, which is the cheapest motion with a
    /// known reduction: a constant curve is reconstructed exactly by the chord over its ends,
    /// so `reduce` has to answer two keys per curve whatever the frame count — the ends, which
    /// it always keeps. Random per-frame poses, which the other tests here use, keep every
    /// frame at a 1 mrad tolerance (noise is not smooth), so they could not tell a working
    /// reduction from one that dropped the field.
    ///
    /// What is asserted: the key set arrives before the first pose (`bake_keys`); its indices
    /// are the take's `frame_index`, not the clip's `0..n` — the range starts at 4, so the two
    /// are disjoint and a missing translation cannot pass; and the pose stream stays dense, so
    /// a client that ignores the key set still receives the take it asked for.
    #[test]
    fn a_reduced_bake_sends_the_key_set_the_retargeter_resolved_before_its_poses() {
        let path = tmp("reduced.take");
        let rig = held_take(&path, 24);
        let (outcome, events) = run_job(
            21,
            JobKind::Bake {
                take: path.display().to_string(),
                start: Some(4),
                end: Some(20),
                step: 1,
                reduce: Some(ReduceOptions::default()),
            },
            &rig,
        );
        let keys = bake_keys(&events, 21);
        let delivered: Vec<u64> = poses(events, 21).iter().map(|p| p.frame_index).collect();
        assert_eq!(
            delivered,
            (4..20).collect::<Vec<u64>>(),
            "the stream is dense"
        );
        assert_eq!(
            outcome,
            JobOutcome::Completed {
                frames: 16,
                output: None
            }
        );
        // One entry per curve of the clip: the root, every joint of the rig, and nothing else
        // (this fixture carries no face weights and no deformation channels).
        assert_eq!(keys.len(), 1 + rig.len());
        assert!(keys.iter().any(|(c, _)| *c == Curve::Root));
        assert!(
            keys.iter()
                .all(|(c, _)| matches!(c, Curve::Root | Curve::Bone(_)))
        );
        for (curve, frames) in &keys {
            assert_eq!(
                frames,
                &vec![4, 19],
                "{curve:?} holds still, so its keys are the ends of the delivered range"
            );
        }
        // The measurement the item exists for: 112 keys where a dense bake writes 896, an
        // eighth, which for a hold is `2 / frames` by construction.
        let total: usize = keys.iter().map(|(_, f)| f.len()).sum();
        let dense = (1 + rig.len()) * delivered.len();
        assert_eq!((total, dense), (112, 896));
        assert_eq!(total * 8, dense);
    }

    /// The tolerance is honoured, not approximated: at `ReduceOptions::lossless` every
    /// delivered frame is a key, so the key set is the dense stream spelled out.
    ///
    /// Measured on *moving* frames, because a lossless reduction of a held pose is still two
    /// keys — a chord through identical values has zero error at any tolerance. So this takes
    /// the random fixture, and asserts a joint that demonstrably moves rather than the total,
    /// which a constant curve would flatter.
    #[test]
    fn a_lossless_reduction_keys_every_delivered_frame() {
        let path = tmp("lossless.take");
        let rig = take(&path, 12);
        let (outcome, events) = run_job(22, reduced(&path, 1, ReduceOptions::lossless()), &rig);
        assert!(matches!(outcome, JobOutcome::Completed { frames: 12, .. }));
        let keys = bake_keys(&events, 22);
        let dense: Vec<u64> = (0..12).collect();
        let moving = keys
            .iter()
            .find(|(c, _)| *c == Curve::Bone(1))
            .expect("the rig has a joint 1");
        assert_eq!(moving.1, dense, "nothing may be dropped at tolerance 0");
        // And the fixture really does move, or the assertion above would hold vacuously.
        let poses = poses(events, 22);
        assert!(
            poses
                .iter()
                .any(|p| p.pose.rotations[1] != poses[0].pose.rotations[1])
        );
    }

    /// A dense bake sends no key set at all, so an older daemon's answer and this one's are the
    /// same bytes for a client that did not ask: the capability buys the field, nothing else.
    #[test]
    fn a_bake_that_asked_for_no_reduction_sends_no_key_set() {
        let path = tmp("dense.take");
        let rig = take(&path, 8);
        let (_, events) = run_job(23, bake(&path, None, None, 1), &rig);
        assert!(!events.iter().any(|e| matches!(e, Event::BakeKeys { .. })));
        assert_eq!(poses(events, 23).len(), 8);
    }

    /// Cancellation mid-job, deterministically: the cancel flag is set from inside the first
    /// progress callback, so the next callback is the one that refuses to continue. The old
    /// version arranged the same thing with a one-slot outbox that parked the worker until the
    /// test drained it — a thread-timing trick for a decision that is not about timing.
    #[test]
    fn a_cancelled_job_reports_cancelled_instead_of_hanging() {
        let path = tmp("cancel.take");
        let rig = take(&path, 48);
        let cancel = AtomicBool::new(false);
        let seen = RefCell::new(0usize);
        let events = RefCell::new(Vec::new());
        report(3, bake(&path, None, None, 1), &rig, &cancel, &|e| {
            if matches!(e, Event::Progress { .. }) {
                *seen.borrow_mut() += 1;
                cancel.store(true, Ordering::SeqCst);
            }
            events.borrow_mut().push(e);
        });
        let events = events.into_inner();
        assert_eq!(
            events.last(),
            Some(&Event::JobFinished {
                job: 3,
                outcome: JobOutcome::Cancelled
            })
        );
        assert!(
            *seen.borrow() > 0,
            "the solve must have started before cancelling"
        );
        // Cancelling stops the stream rather than finishing it quietly: a 48-frame bake would
        // have sent 48 poses.
        assert!(poses(events, 3).len() < 48);
    }

    #[test]
    fn a_retarget_job_writes_a_clip() {
        let path = tmp("retarget.take");
        let out = tmp("retarget.glb");
        let rig = take(&path, 12);
        let (outcome, _) = run_job(
            9,
            JobKind::Retarget {
                take: path.display().to_string(),
                output: out.display().to_string(),
                track_id: Some(1),
            },
            &rig,
        );
        assert_eq!(
            outcome,
            JobOutcome::Completed {
                frames: 12,
                output: Some(out.display().to_string())
            }
        );
        assert!(mocap_io::gltf::read_glb(&std::fs::read(&out).expect("glb")).is_some());
    }

    #[test]
    fn a_job_reports_why_it_failed() {
        let rig = Rig::canonical();
        let (outcome, _) = run_job(
            1,
            JobKind::Retarget {
                take: "/nonexistent.take".into(),
                output: tmp("never.glb").display().to_string(),
                track_id: None,
            },
            &rig,
        );
        match outcome {
            JobOutcome::Failed { error } => assert!(error.contains("nonexistent.take"), "{error}"),
            other => panic!("{other:?}"),
        }

        // An unknown track is a failure, not an empty success.
        let path = tmp("wrong-track.take");
        let rig = take(&path, 8);
        let (outcome, _) = run_job(
            2,
            JobKind::Retarget {
                take: path.display().to_string(),
                output: tmp("never2.glb").display().to_string(),
                track_id: Some(404),
            },
            &rig,
        );
        match outcome {
            JobOutcome::Failed { error } => assert!(error.contains("404"), "{error}"),
            other => panic!("{other:?}"),
        }
    }

    /// `step = 0` would be an infinite loop; the job clamps it to 1.
    #[test]
    fn a_zero_step_is_clamped() {
        let path = tmp("step0.take");
        let rig = take(&path, 8);
        let (outcome, events) = run_job(5, bake(&path, None, None, 0), &rig);
        assert_eq!(
            outcome,
            JobOutcome::Completed {
                frames: 8,
                output: None
            }
        );
        assert_eq!(poses(events, 5).len(), 8);
    }

    /// The same Take through the same job twice gives bit-identical poses: docs/modes.md,
    /// *Transfer: fully reproducible*.
    #[test]
    fn transfer_jobs_are_reproducible() {
        let path = tmp("determinism.take");
        let rig = take(&path, 12);
        let run = || {
            let (outcome, events) = run_job(1, bake(&path, None, None, 1), &rig);
            assert!(matches!(outcome, JobOutcome::Completed { frames: 12, .. }));
            poses(events, 1)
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

    /// The one test about the thread rather than the job: `Job::start` runs the body elsewhere,
    /// `join` waits for it and `is_finished` reports it.
    ///
    /// It waits by joining the thread, which has no deadline at all — so a worker the scheduler
    /// has not got to yet is simply waited for, and a worker that is stuck is a hung test whose
    /// backtrace names where, neither of which can be mistaken for a job that reported nothing
    /// (`DMN-18`). The outbox is drained only after the join, and only through a closed queue,
    /// so no pop can wait either.
    #[test]
    fn a_started_job_runs_on_its_own_thread_and_is_joinable() {
        let path = tmp("threaded.take");
        let rig = take(&path, 12);
        // Room for every event, so the worker never parks in `push` and the join cannot be the
        // test's own back-pressure deadlocking it.
        let outbox: Arc<Outbox> = Arc::new(Queue::new(512));
        let job = Job::start(11, bake(&path, None, None, 1), rig, outbox.clone());
        assert_eq!(job.id, 11);
        job.join();
        assert!(job.is_finished());
        // Joining twice, and cancelling after the fact, are both harmless.
        job.join();
        job.cancel();
        outbox.close();
        let events: Vec<Event> = std::iter::from_fn(|| outbox.pop())
            .map(|m| match m {
                ServerMessage::Event(e) => e,
                other => panic!("a job sends events, not {other:?}"),
            })
            .collect();
        assert!(progress(&events) > 0, "the solve must report progress");
        assert_eq!(
            events.last(),
            Some(&Event::JobFinished {
                job: 11,
                outcome: JobOutcome::Completed {
                    frames: 12,
                    output: None
                }
            })
        );
        assert_eq!(poses(events, 11).len(), 12);
    }
}
