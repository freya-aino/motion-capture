//! The glTF clip recorder: a Live session's engine output recorded as a glTF animation clip
//! (docs/modes.md, "Engine-ready output", delivery (b)).
//!
//! The daemon's part is the session plumbing — start, accumulate, stop, and the file landing on
//! disk complete. The document itself belongs to [`mocap_io::gltf`], which is where it is
//! validated and where the Blender import test lives; nothing here writes glTF.
//!
//! What is recorded is the **engine feed**, not the mapper's poses: the clip is the same output
//! an engine would have streamed, at the same fixed rate and with the same timestamps, so a
//! recorded clip and a live stream of the same session do not disagree. Contacts and the system
//! bones they name are already gone by then ([`crate::pipeline::EngineResampler`]).
//!
//! The clip is held in memory until it is stopped, because a glTF document is written whole:
//! there is no append-as-you-go form of it. A long Live session therefore costs one `PoseFrame`
//! per recorded sample — the reason a Take (streamed to disk by `mocap_io::take`)
//! remains the way to record a long session for re-processing.

use mocap_core::pose::PoseFrame;
use mocap_rig::Rig;
use std::path::{Path, PathBuf};

/// Extension that selects the clip recorder over the Take writer.
///
/// `Command::StartRecording` carries only a path, so the path's extension is what chooses the
/// recorder. A command of its own belongs with the protocol work in this crate's SPEC.
pub const CLIP_EXTENSION: &str = "glb";

/// True when a recording path names a glTF clip rather than a Take.
pub fn is_clip_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(CLIP_EXTENSION))
}

pub struct ClipRecorder {
    path: PathBuf,
    name: String,
    /// The track the clip belongs to. A glTF clip is one animation on one skeleton, so the
    /// first track seen owns it; later tracks are counted and left out rather than interleaved
    /// into one animation, which would be silently wrong.
    track: Option<u64>,
    skipped: u64,
    frames: Vec<PoseFrame>,
}

impl ClipRecorder {
    pub fn new(path: impl Into<PathBuf>, name: impl Into<String>) -> ClipRecorder {
        ClipRecorder {
            path: path.into(),
            name: name.into(),
            track: None,
            skipped: 0,
            frames: vec![],
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Samples recorded so far.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Samples left out because they belong to a track other than the clip's.
    pub fn skipped(&self) -> u64 {
        self.skipped
    }

    /// Record one engine sample.
    pub fn push(&mut self, sample: &PoseFrame) {
        let track = *self.track.get_or_insert(sample.track_id);
        if sample.track_id != track {
            self.skipped += 1;
            return;
        }
        self.frames.push(sample.clone());
    }

    /// Write the clip and return how many samples it holds.
    ///
    /// The document is built in memory and moved into place, so the path either does not exist
    /// yet or holds a complete clip — a reader never meets a half-written one. Stopping in the
    /// middle of a session is therefore an ordinary stop: the clip holds every sample accepted
    /// up to that point and is as complete as one recorded to the end.
    pub fn finish(self, rig: &Rig) -> Result<u64, String> {
        if self.frames.is_empty() {
            return Err("no engine samples were recorded".into());
        }
        let bytes =
            mocap_io::gltf::clip_glb(rig, &self.frames, &self.name).map_err(|e| e.to_string())?;
        let part = self
            .path
            .with_extension(format!("{CLIP_EXTENSION}.part-{}", std::process::id()));
        std::fs::write(&part, &bytes).map_err(|e| format!("{}: {e}", part.display()))?;
        std::fs::rename(&part, &self.path).map_err(|e| {
            let _ = std::fs::remove_file(&part);
            format!("{}: {e}", self.path.display())
        })?;
        Ok(self.frames.len() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::pose::Contact;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-clip-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        dir.join(name)
    }

    fn samples(rig: &Rig, n: u64, track: u64) -> Vec<PoseFrame> {
        let mut rng = Lcg(0xc11b);
        (0..n)
            .map(|i| PoseFrame {
                track_id: track,
                frame_index: i / 2,
                timestamp: i as f64 / 60.0,
                skeleton_id: mocap_core::topology::CANONICAL_BODY.into(),
                face_set: None,
                pose: random_pose(rig, &mut rng, 0.3),
                confidence: vec![],
                contacts: vec![],
            })
            .collect()
    }

    #[test]
    fn a_recorded_clip_is_a_document_mocap_io_reads_back() {
        let rig = Rig::canonical();
        let path = tmp("clip.glb");
        let mut r = ClipRecorder::new(&path, "session-1");
        for s in samples(&rig, 8, 1) {
            r.push(&s);
        }
        assert_eq!(r.len(), 8);
        assert_eq!(r.finish(&rig).expect("write"), 8);
        let bytes = std::fs::read(&path).expect("the clip landed");
        let (doc, bin) = mocap_io::gltf::read_glb(&bytes).expect("mocap-io accepts the clip");
        assert!(!bin.is_empty());
        // The structure is mocap-io's contract, asserted there; here it is enough that the
        // clip is one animation over the rig's skeleton and that it arrived whole.
        assert_eq!(doc["animations"].as_array().expect("animations").len(), 1);
        assert_eq!(
            doc["nodes"].as_array().expect("nodes").len(),
            rig.joints.len() + 2,
            "the deform bones, `root` and the placeholder mesh"
        );
    }

    /// Nothing recorded is an error, not an empty file: a path that exists must hold a clip.
    #[test]
    fn stopping_a_clip_that_recorded_nothing_writes_no_file() {
        let rig = Rig::canonical();
        let path = tmp("empty.glb");
        let _ = std::fs::remove_file(&path);
        let r = ClipRecorder::new(&path, "session-1");
        assert!(r.finish(&rig).is_err());
        assert!(!path.exists(), "an empty clip must not leave a file behind");
    }

    /// One animation on one skeleton: a second track is counted, not interleaved.
    #[test]
    fn a_second_track_is_left_out_of_the_clip() {
        let rig = Rig::canonical();
        let path = tmp("two-tracks.glb");
        let mut r = ClipRecorder::new(&path, "session-1");
        for s in samples(&rig, 4, 1) {
            r.push(&s);
        }
        for s in samples(&rig, 4, 2) {
            r.push(&s);
        }
        assert_eq!((r.len(), r.skipped()), (4, 4));
        assert_eq!(r.finish(&rig).expect("write"), 4);
    }

    /// The recorder takes the feed's samples as they are; it does not add anything that the
    /// feed drops, which is how the system-bone invariant reaches the file as well.
    #[test]
    fn the_recorder_records_the_samples_it_is_given() {
        let rig = Rig::canonical();
        let mut r = ClipRecorder::new(tmp("contacts.glb"), "session-1");
        let mut s = samples(&rig, 1, 1).remove(0);
        s.contacts = vec![Contact {
            effector: "ik_foot_l".into(),
            position: [0.0; 3],
            confidence: 1.0,
        }];
        r.push(&s);
        assert_eq!(r.frames[0].contacts, s.contacts, "no filtering of its own");
    }

    #[test]
    fn the_path_extension_chooses_the_recorder() {
        assert!(is_clip_path("/tmp/a.glb"));
        assert!(is_clip_path("/tmp/a.GLB"));
        assert!(!is_clip_path("/tmp/a.take"));
        assert!(!is_clip_path("/tmp/a"));
        assert!(!is_clip_path("/tmp/a.glb.take"));
    }
}
