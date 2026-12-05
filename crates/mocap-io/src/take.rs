//! Take files: a recorded Perception Stream on disk (see SPEC.md and mocap-core SPEC
//! "Wire and file formats").
//!
//! Layout: the 8-byte magic `MOCAPTAK`, a little-endian `u16` container version, then
//! length-prefixed CBOR records ([`mocap_core::wire`]): one [`TakeHeader`], any number of
//! [`Chunk`]s, and, when the writer finished cleanly, an [`Index`] followed by a 16-byte trailer
//! (`u64` index offset, magic `MCTKIDX1`). The index gives random access; without it (a crashed
//! recording) the chunks are still read sequentially. Source video is referenced, not embedded.

use mocap_core::calibration::Calibration;
use mocap_core::mode::Mode;
use mocap_core::protocol::TakeSummary;
use mocap_core::stream::{Frame, SCHEMA_VERSION, Value, compatible};
use mocap_core::validate::{StreamValidator, ValidationError};
use mocap_core::wire::{self, WireError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

pub const MAGIC: &[u8; 8] = b"MOCAPTAK";
pub const INDEX_MAGIC: &[u8; 8] = b"MCTKIDX1";
pub const CONTAINER_VERSION: u16 = 1;
/// Frames per chunk unless the header says otherwise.
pub const DEFAULT_CHUNK_FRAMES: u32 = 64;

#[derive(Debug, thiserror::Error)]
pub enum TakeError {
    #[error("i/o on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(transparent)]
    Wire(#[from] WireError),
    #[error("not a take file (bad magic)")]
    BadMagic,
    #[error("take container version {0} is not supported")]
    ContainerVersion(u16),
    #[error("take schema {theirs:?} is incompatible with {ours:?}")]
    Schema {
        ours: (u16, u16),
        theirs: (u16, u16),
    },
    #[error("frame {index}: {source}")]
    Invalid { index: u64, source: ValidationError },
    #[error("unexpected record: {0}")]
    Record(String),
    #[error("frame {0} is out of range")]
    OutOfRange(u64),
}

/// A source video referenced by a take (never embedded).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VideoRef {
    pub camera_id: String,
    pub path: String,
    /// Session-clock time of the video's first frame.
    pub start_time: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TakeHeader {
    pub schema: (u16, u16),
    pub session_id: String,
    pub mode: Mode,
    /// Topology ids used by the frames (body, hand, face sets).
    pub topologies: Vec<String>,
    #[serde(default)]
    pub calibration: Option<Calibration>,
    #[serde(default)]
    pub source_video: Vec<VideoRef>,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
    pub chunk_frames: u32,
}

impl TakeHeader {
    pub fn new(session_id: impl Into<String>, mode: Mode) -> TakeHeader {
        TakeHeader {
            schema: SCHEMA_VERSION,
            session_id: session_id.into(),
            mode,
            topologies: vec![],
            calibration: None,
            source_video: vec![],
            metadata: BTreeMap::new(),
            chunk_frames: DEFAULT_CHUNK_FRAMES,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Chunk {
    pub first_frame: u64,
    pub frames: Vec<Frame>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexEntry {
    /// Byte offset of the chunk's length prefix.
    pub offset: u64,
    pub first_frame: u64,
    pub first_timestamp: f64,
    pub frames: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Index {
    pub chunks: Vec<IndexEntry>,
    pub frames: u64,
    pub first_timestamp: f64,
    pub last_timestamp: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
enum Record {
    Header(TakeHeader),
    Chunk(Chunk),
    Index(Index),
}

fn io_err(path: &Path) -> impl Fn(std::io::Error) -> TakeError + '_ {
    move |source| TakeError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Streaming writer; frames are validated (ranges, ids, monotonic timestamps) as they arrive.
pub struct TakeWriter {
    path: PathBuf,
    out: BufWriter<File>,
    offset: u64,
    header: TakeHeader,
    pending: Vec<Frame>,
    index: Index,
    validator: StreamValidator,
}

impl TakeWriter {
    pub fn create(path: impl AsRef<Path>, header: TakeHeader) -> Result<TakeWriter, TakeError> {
        let path = path.as_ref().to_path_buf();
        let file = File::create(&path).map_err(io_err(&path))?;
        let mut out = BufWriter::new(file);
        out.write_all(MAGIC).map_err(io_err(&path))?;
        out.write_all(&CONTAINER_VERSION.to_le_bytes())
            .map_err(io_err(&path))?;
        let mut offset = 10;
        offset += wire::write_message(&mut out, &Record::Header(header.clone()))? as u64;
        Ok(TakeWriter {
            path,
            out,
            offset,
            pending: Vec::with_capacity(header.chunk_frames as usize),
            header,
            index: Index {
                chunks: vec![],
                frames: 0,
                first_timestamp: 0.0,
                last_timestamp: 0.0,
            },
            validator: StreamValidator::default(),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn frames(&self) -> u64 {
        self.index.frames
    }

    pub fn push(&mut self, frame: Frame) -> Result<(), TakeError> {
        self.validator
            .check(&frame)
            .map_err(|source| TakeError::Invalid {
                index: self.index.frames,
                source,
            })?;
        if self.index.frames == 0 {
            self.index.first_timestamp = frame.timestamp;
        }
        self.index.last_timestamp = frame.timestamp;
        self.index.frames += 1;
        self.pending.push(frame);
        if self.pending.len() >= self.header.chunk_frames.max(1) as usize {
            self.flush_chunk()?;
        }
        Ok(())
    }

    fn flush_chunk(&mut self) -> Result<(), TakeError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let frames = std::mem::take(&mut self.pending);
        let entry = IndexEntry {
            offset: self.offset,
            first_frame: self.index.frames - frames.len() as u64,
            first_timestamp: frames[0].timestamp,
            frames: frames.len() as u32,
        };
        let chunk = Chunk {
            first_frame: entry.first_frame,
            frames,
        };
        self.offset += wire::write_message(&mut self.out, &Record::Chunk(chunk))? as u64;
        self.index.chunks.push(entry);
        // Keep what is written durable enough to survive a crash of the recorder.
        self.out.flush().map_err(io_err(&self.path))?;
        Ok(())
    }

    /// Flush, write the index and trailer, and close.
    pub fn finish(mut self) -> Result<Index, TakeError> {
        self.flush_chunk()?;
        let index_offset = self.offset;
        wire::write_message(&mut self.out, &Record::Index(self.index.clone()))?;
        self.out
            .write_all(&index_offset.to_le_bytes())
            .map_err(io_err(&self.path))?;
        self.out
            .write_all(INDEX_MAGIC)
            .map_err(io_err(&self.path))?;
        self.out.flush().map_err(io_err(&self.path))?;
        Ok(self.index)
    }
}

/// Reader with random access through the index (or a sequential scan if it is missing).
pub struct TakeReader {
    path: PathBuf,
    file: BufReader<File>,
    pub header: TakeHeader,
    index: Index,
    /// Whether the file had a trailer index (finished cleanly).
    pub complete: bool,
    validate: bool,
}

impl TakeReader {
    /// Open and validate every frame on load (SPEC: validation runs on file load).
    pub fn open(path: impl AsRef<Path>) -> Result<TakeReader, TakeError> {
        let mut reader = Self::open_unvalidated(path)?;
        let mut v = StreamValidator::default();
        for e in 0..reader.index.chunks.len() {
            let chunk = reader.read_chunk(e)?;
            for (k, f) in chunk.frames.iter().enumerate() {
                v.check(f).map_err(|source| TakeError::Invalid {
                    index: chunk.first_frame + k as u64,
                    source,
                })?;
            }
        }
        reader.validate = true;
        Ok(reader)
    }

    /// Open without validating frames (faster; for trusted files).
    pub fn open_unvalidated(path: impl AsRef<Path>) -> Result<TakeReader, TakeError> {
        let path = path.as_ref().to_path_buf();
        let f = File::open(&path).map_err(io_err(&path))?;
        let mut file = BufReader::new(f);
        let mut magic = [0u8; 10];
        file.read_exact(&mut magic)
            .map_err(|_| TakeError::BadMagic)?;
        if &magic[..8] != MAGIC {
            return Err(TakeError::BadMagic);
        }
        let version = u16::from_le_bytes([magic[8], magic[9]]);
        if version != CONTAINER_VERSION {
            return Err(TakeError::ContainerVersion(version));
        }
        let header = match wire::read_message::<_, Record>(&mut file)? {
            Some(Record::Header(h)) => h,
            other => return Err(TakeError::Record(format!("expected header, got {other:?}"))),
        };
        if !compatible(SCHEMA_VERSION, header.schema) {
            return Err(TakeError::Schema {
                ours: SCHEMA_VERSION,
                theirs: header.schema,
            });
        }
        let (index, complete) = match Self::read_trailer(&mut file)? {
            Some(i) => (i, true),
            None => (Self::scan(&mut file)?, false),
        };
        Ok(TakeReader {
            path,
            file,
            header,
            index,
            complete,
            validate: false,
        })
    }

    fn read_trailer(file: &mut BufReader<File>) -> Result<Option<Index>, TakeError> {
        let len = file.seek(SeekFrom::End(0)).map_err(WireError::Io)?;
        if len < 10 + 16 {
            return Ok(None);
        }
        file.seek(SeekFrom::End(-16)).map_err(WireError::Io)?;
        let mut t = [0u8; 16];
        file.read_exact(&mut t).map_err(WireError::Io)?;
        if &t[8..] != INDEX_MAGIC {
            return Ok(None);
        }
        let offset = u64::from_le_bytes(t[..8].try_into().expect("8 bytes"));
        file.seek(SeekFrom::Start(offset)).map_err(WireError::Io)?;
        match wire::read_message::<_, Record>(file)? {
            Some(Record::Index(i)) => Ok(Some(i)),
            _ => Ok(None),
        }
    }

    /// Rebuild the index from the chunks (unfinished file); a truncated last chunk is dropped.
    fn scan(file: &mut BufReader<File>) -> Result<Index, TakeError> {
        file.seek(SeekFrom::Start(10)).map_err(WireError::Io)?;
        let _header = wire::read_raw(file)?;
        let mut index = Index {
            chunks: vec![],
            frames: 0,
            first_timestamp: 0.0,
            last_timestamp: 0.0,
        };
        loop {
            let offset = file.stream_position().map_err(WireError::Io)?;
            let rec = match wire::read_message::<_, Record>(file) {
                Ok(Some(r)) => r,
                Ok(None) | Err(_) => break,
            };
            let Record::Chunk(c) = rec else {
                break;
            };
            if c.frames.is_empty() {
                continue;
            }
            if index.frames == 0 {
                index.first_timestamp = c.frames[0].timestamp;
            }
            index.last_timestamp = c.frames.last().expect("non-empty").timestamp;
            index.chunks.push(IndexEntry {
                offset,
                first_frame: c.first_frame,
                first_timestamp: c.frames[0].timestamp,
                frames: c.frames.len() as u32,
            });
            index.frames += c.frames.len() as u64;
        }
        Ok(index)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn frames(&self) -> u64 {
        self.index.frames
    }

    pub fn duration(&self) -> f64 {
        if self.index.frames == 0 {
            0.0
        } else {
            self.index.last_timestamp - self.index.first_timestamp
        }
    }

    pub fn index(&self) -> &Index {
        &self.index
    }

    fn read_chunk(&mut self, entry: usize) -> Result<Chunk, TakeError> {
        let e = &self.index.chunks[entry];
        self.file
            .seek(SeekFrom::Start(e.offset))
            .map_err(io_err(&self.path))?;
        match wire::read_message::<_, Record>(&mut self.file)? {
            Some(Record::Chunk(c)) => Ok(c),
            other => Err(TakeError::Record(format!("expected chunk, got {other:?}"))),
        }
    }

    /// Random access to frame `i`.
    pub fn frame(&mut self, i: u64) -> Result<Frame, TakeError> {
        let entry = self
            .index
            .chunks
            .iter()
            .position(|c| i >= c.first_frame && i < c.first_frame + c.frames as u64)
            .ok_or(TakeError::OutOfRange(i))?;
        let first = self.index.chunks[entry].first_frame;
        let chunk = self.read_chunk(entry)?;
        Ok(chunk.frames[(i - first) as usize].clone())
    }

    /// Index of the last frame at or before `t` (session clock), if any.
    pub fn frame_at(&mut self, t: f64) -> Result<Option<u64>, TakeError> {
        let Some(entry) = self
            .index
            .chunks
            .iter()
            .rposition(|c| c.first_timestamp <= t)
        else {
            return Ok(None);
        };
        let chunk = self.read_chunk(entry)?;
        let k = chunk
            .frames
            .iter()
            .rposition(|f| f.timestamp <= t)
            .unwrap_or(0);
        Ok(Some(chunk.first_frame + k as u64))
    }

    /// All frames in order.
    pub fn read_all(&mut self) -> Result<Vec<Frame>, TakeError> {
        let mut out = Vec::with_capacity(self.index.frames as usize);
        for e in 0..self.index.chunks.len() {
            out.extend(self.read_chunk(e)?.frames);
        }
        Ok(out)
    }

    /// Frames `[start, end)` in order.
    pub fn range(&mut self, start: u64, end: u64) -> Result<Vec<Frame>, TakeError> {
        let mut out = vec![];
        for e in 0..self.index.chunks.len() {
            let c = &self.index.chunks[e];
            if c.first_frame + c.frames as u64 <= start || c.first_frame >= end {
                continue;
            }
            let chunk = self.read_chunk(e)?;
            for (k, f) in chunk.frames.into_iter().enumerate() {
                let i = chunk.first_frame + k as u64;
                if i >= start && i < end {
                    out.push(f);
                }
            }
        }
        Ok(out)
    }

    pub fn summary(&self) -> TakeSummary {
        TakeSummary {
            path: self.path.display().to_string(),
            schema: self.header.schema,
            session_id: self.header.session_id.clone(),
            frames: self.frames(),
            duration_s: self.duration(),
            topologies: self.header.topologies.clone(),
            source_video: self
                .header
                .source_video
                .iter()
                .map(|v| v.path.clone())
                .collect(),
        }
    }

    /// Whether frames were validated on open.
    pub fn validated(&self) -> bool {
        self.validate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::Quat;
    use mocap_core::stream::{
        BodyObservation, ClassDistribution, FaceObservation, HandObservation, Hands, LatentVector,
        Measurement, SourceInfo, Space, Subject, Transform, world_joint,
    };
    use mocap_core::topology;
    use mocap_rig::Rig;
    use mocap_rig::testutil::{Lcg, random_pose};

    fn frame(i: u64) -> Frame {
        let mut f = Frame::new("s", i, i as f64 / 30.0);
        let mut s = Subject::new(1);
        s.body = Some(BodyObservation {
            skeleton_id: mocap_core::topology::COCO_17.into(),
            space: Space::World,
            joints: vec![world_joint(0, Some([i as f32, 0.0, 0.0]), None)],
        });
        f.subjects.push(s);
        f
    }

    fn tmp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-io-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn header() -> TakeHeader {
        let mut h = TakeHeader::new("s", Mode::Live);
        h.chunk_frames = 8;
        h.topologies.push(mocap_core::topology::COCO_17.into());
        h.source_video.push(VideoRef {
            camera_id: "cam0".into(),
            path: "cam0.mp4".into(),
            start_time: 0.0,
        });
        h
    }

    #[test]
    fn round_trip_with_random_access() {
        let path = tmp("a.take");
        let mut w = TakeWriter::create(&path, header()).unwrap();
        for i in 0..50 {
            w.push(frame(i)).unwrap();
        }
        let idx = w.finish().unwrap();
        assert_eq!(idx.frames, 50);
        assert_eq!(idx.chunks.len(), 7);
        let mut r = TakeReader::open(&path).unwrap();
        assert!(r.complete && r.validated());
        assert_eq!(r.frames(), 50);
        assert_eq!(r.header, header());
        assert_eq!(r.frame(37).unwrap(), frame(37));
        assert_eq!(
            r.read_all().unwrap(),
            (0..50).map(frame).collect::<Vec<_>>()
        );
        assert_eq!(r.range(5, 12).unwrap().len(), 7);
        assert_eq!(r.frame_at(10.0 / 30.0 + 1e-6).unwrap(), Some(10));
        assert_eq!(r.frame_at(-1.0).unwrap(), None);
        assert!(matches!(r.frame(50), Err(TakeError::OutOfRange(50))));
        let s = r.summary();
        assert_eq!((s.frames, s.source_video.len()), (50, 1));
        assert!((s.duration_s - 49.0 / 30.0).abs() < 1e-9);
    }

    #[test]
    fn unfinished_take_is_still_readable() {
        let path = tmp("b.take");
        let mut w = TakeWriter::create(&path, header()).unwrap();
        for i in 0..20 {
            w.push(frame(i)).unwrap();
        }
        // Dropped without finish(): the two full chunks are on disk, the partial one is lost.
        drop(w);
        let mut r = TakeReader::open(&path).unwrap();
        assert!(!r.complete);
        assert_eq!(r.frames(), 16);
        assert_eq!(r.frame(15).unwrap(), frame(15));
    }

    #[test]
    fn rejects_bad_files_and_frames() {
        let path = tmp("c.take");
        std::fs::write(&path, b"not a take at all").unwrap();
        assert!(matches!(TakeReader::open(&path), Err(TakeError::BadMagic)));
        let mut w = TakeWriter::create(tmp("d.take"), header()).unwrap();
        w.push(frame(1)).unwrap();
        assert!(matches!(w.push(frame(0)), Err(TakeError::Invalid { .. })));
    }

    #[test]
    fn incompatible_major_is_refused() {
        let path = tmp("e.take");
        let mut h = header();
        h.schema = (SCHEMA_VERSION.0 + 1, 0);
        TakeWriter::create(&path, h).unwrap().finish().unwrap();
        assert!(matches!(
            TakeReader::open(&path),
            Err(TakeError::Schema { .. })
        ));
    }

    /// A frame carrying every observation kind the Perception Stream defines, so that a
    /// round trip exercises every branch of the CBOR encoding.
    fn rich_frame(rig: &Rig, i: u64) -> Frame {
        let mut rng = Lcg(0x5eed_0000 + i);
        let pose = random_pose(rig, &mut rng, 0.5);
        let mut f = Frame::new("rich", i, i as f64 / 60.0);
        f.quality = 0.75;
        f.set_mode(Mode::Transfer, "large");
        f.set_latency_ms(3.5);
        f.metadata.insert("fps".into(), Value::Float(60.0));
        f.metadata.insert("flag".into(), Value::Bool(true));
        f.metadata.insert("step".into(), Value::Int(-2));
        f.metadata.insert(
            "list".into(),
            Value::List(vec![Value::Int(1), Value::Text("x".into())]),
        );
        f.metadata.insert(
            "map".into(),
            Value::Map(BTreeMap::from([("k".to_string(), Value::Float(0.5))])),
        );

        let hand = || HandObservation {
            space: Space::World,
            joints: (0..21)
                .map(|k| world_joint(k, Some([k as f32 * 0.01, 1.0, 0.0]), None))
                .collect(),
        };
        let mut s = Subject::new(1);
        s.body = Some(mocap_rig::canonical::observe(rig, &pose, true));
        s.face = Some(FaceObservation {
            landmark_set: Some(topology::FACE_68.into()),
            space: Space::Image {
                camera_id: "cam0".into(),
                depth_hint: true,
            },
            landmarks: (0..68)
                .map(|k| world_joint(k, Some([k as f32, 2.0 * k as f32, 0.5]), None))
                .collect(),
            blendshape_set: Some(topology::ARKIT_52.into()),
            blendshapes: Some(
                (0..52)
                    .map(|k| Measurement::certain(k as f32 / 52.0))
                    .collect(),
            ),
            head_pose: Some(Measurement::certain(Transform {
                position: [0.0, 1.6, 0.0],
                rotation: Quat::IDENTITY.0,
            })),
            gaze: Some(Measurement::certain([0.0, 0.0, 1.0])),
        });
        s.hands = Hands {
            left: Some(hand()),
            right: Some(hand()),
        };
        s.latents = vec![LatentVector {
            name: "vae".into(),
            model_id: "m1".into(),
            values: vec![0.1, -0.2, 0.3],
        }];
        s.classes = vec![ClassDistribution {
            name: "expression".into(),
            labels: vec!["smile".into(), "frown".into()],
            probs: vec![0.25, 0.75],
        }];
        s.root = Some(Measurement::certain(Transform {
            position: pose.root_position,
            rotation: Quat::IDENTITY.0,
        }));
        f.subjects.push(s);

        // A second subject seen only in one camera's image space.
        let mut s2 = Subject::new(2);
        s2.body = Some(BodyObservation {
            skeleton_id: topology::COCO_17.into(),
            space: Space::Image {
                camera_id: "cam1".into(),
                depth_hint: false,
            },
            joints: (0..17)
                .map(|k| world_joint(k, Some([k as f32, 1.0, 0.0]), None))
                .collect(),
        });
        f.subjects.push(s2);
        f.sources = vec![
            SourceInfo {
                source_id: "cam0".into(),
                camera_id: Some("cam0".into()),
            },
            SourceInfo {
                source_id: "bvh".into(),
                camera_id: None,
            },
        ];
        f
    }

    /// Write a take of `frames` small frames, three per chunk, and return it and its bytes.
    fn sample_bytes(frames: u64, finish: bool) -> (Vec<Frame>, Vec<u8>) {
        let path = tmp(&format!("source-{frames}-{finish}.take"));
        let mut h = header();
        h.chunk_frames = 3;
        let mut w = TakeWriter::create(&path, h).unwrap();
        let want: Vec<Frame> = (0..frames).map(frame).collect();
        for f in &want {
            w.push(f.clone()).unwrap();
        }
        if finish {
            w.finish().unwrap();
        } else {
            drop(w);
        }
        (want, std::fs::read(&path).unwrap())
    }

    /// Whatever a reader accepts must be self-consistent: `read_all` agrees with the index,
    /// random access agrees with `read_all`, and every frame is one the writer wrote.
    /// Returns how many frames came back, or `None` if the file was rejected.
    fn check_prefix(label: &str, path: &Path, want: &[Frame]) -> Option<usize> {
        let mut r = TakeReader::open(path).ok()?;
        let got = r
            .read_all()
            .unwrap_or_else(|e| panic!("{label}: the index disagreed with the chunks: {e}"));
        assert_eq!(
            got.len() as u64,
            r.frames(),
            "{label}: read_all disagrees with the index"
        );
        assert!(
            got.len() <= want.len(),
            "{label}: {} frames read, only {} were written",
            got.len(),
            want.len()
        );
        assert_eq!(
            got,
            want[..got.len()],
            "{label}: the frames read are not a prefix of what was written"
        );
        for i in 0..r.frames() {
            assert_eq!(
                r.frame(i).unwrap(),
                want[i as usize],
                "{label}: random access to frame {i}"
            );
        }
        assert!(
            matches!(r.frame(r.frames()), Err(TakeError::OutOfRange(_))),
            "{label}: one frame past the end must be out of range"
        );
        Some(got.len())
    }

    /// Truncating the file at *every* byte length yields either a valid prefix of the frames
    /// or a clean `TakeError` -- never a panic, never a frame the writer did not write.
    #[test]
    fn every_truncation_reads_a_frame_prefix_or_errors_cleanly() {
        let (want, bytes) = sample_bytes(10, true);
        let cut = tmp("truncated.take");
        let mut accepted = 0;
        for n in 0..=bytes.len() {
            std::fs::write(&cut, &bytes[..n]).unwrap();
            if check_prefix(&format!("truncated to {n} of {}", bytes.len()), &cut, &want).is_some()
            {
                accepted += 1;
            }
        }
        // Every truncation that keeps the magic and the header is readable, so the sweep is
        // not vacuously passing on rejections alone.
        assert!(
            accepted > bytes.len() / 2,
            "only {accepted} of {} truncations were readable at all",
            bytes.len() + 1
        );
        // Only the complete file reports all ten frames.
        std::fs::write(&cut, &bytes).unwrap();
        assert_eq!(check_prefix("complete", &cut, &want), Some(10));
    }

    /// Flipping any single byte never panics, never reports a frame that fails validation,
    /// and keeps the index and the chunks consistent with each other.
    ///
    /// Note what is deliberately *not* claimed: the container carries no checksum, so a flip
    /// inside a chunk's CBOR payload can decode to a well-formed but different frame. About
    /// 6% of the flips in this sweep do (`silent` below); catching them would need a
    /// per-chunk digest (see SPEC.md, "Integrity"). The guarantee tested here is that the
    /// *container* never breaks: no panic, no partial frame, no index/chunk disagreement.
    #[test]
    fn single_byte_corruption_never_panics_and_never_yields_invalid_frames() {
        let (want, bytes) = sample_bytes(10, true);
        let path = tmp("corrupt.take");
        let mut rng = Lcg(0xc0ffee);
        let mut silent = 0;
        for trial in 0..600 {
            let at = (rng.next_f32() * bytes.len() as f32) as usize % bytes.len();
            let delta = 1 + (rng.next_f32() * 254.0) as u8;
            let mut b = bytes.clone();
            b[at] = b[at].wrapping_add(delta);
            std::fs::write(&path, &b).unwrap();
            let label = format!("trial {trial}: byte {at} += {delta}");
            let Ok(mut r) = TakeReader::open(&path) else {
                continue;
            };
            let Ok(got) = r.read_all() else { continue };
            if got != want {
                silent += 1;
            }
            assert_eq!(
                got.len() as u64,
                r.frames(),
                "{label}: index/chunk mismatch"
            );
            let mut previous = None;
            for (i, f) in got.iter().enumerate() {
                mocap_core::validate::validate_frame(f, previous)
                    .unwrap_or_else(|e| panic!("{label}: frame {i} is invalid: {e}"));
                previous = Some(f.timestamp);
                assert_eq!(&r.frame(i as u64).unwrap(), f, "{label}: frame {i}");
            }
        }
        // Most flips are caught by CBOR or by the length prefixes; the few that are not
        // changed frame data without the container noticing. Pinned so that adding a digest
        // (or regressing to accept everything) is a visible change.
        assert!(
            (20..80).contains(&silent),
            "{silent} of 600 single-byte flips changed frame data undetected"
        );
        // The magic and the container version are the one region that is always caught.
        for at in 0..10 {
            let mut b = bytes.clone();
            b[at] = b[at].wrapping_add(1);
            std::fs::write(&path, &b).unwrap();
            assert!(
                matches!(
                    TakeReader::open(&path),
                    Err(TakeError::BadMagic | TakeError::ContainerVersion(_))
                ),
                "corrupting byte {at} of the magic/version must be rejected"
            );
        }
    }

    /// A recorder that crashed leaves chunks with no index and no trailer; its frames must
    /// still come back, and the rebuilt index must agree with the chunks on disk.
    #[test]
    fn crashed_recording_without_an_index_still_yields_its_frames() {
        let (want, bytes) = sample_bytes(9, false);
        assert!(
            !bytes.ends_with(INDEX_MAGIC),
            "an unfinished take must not carry the index trailer"
        );
        let path = tmp("crashed.take");
        std::fs::write(&path, &bytes).unwrap();
        let mut r = TakeReader::open(&path).unwrap();
        assert!(!r.complete, "a take with no trailer is not complete");
        assert_eq!(r.frames(), 9);
        assert_eq!(r.read_all().unwrap(), want);
        assert_eq!(r.index().chunks.len(), 3);
        // The rebuilt offsets really point at the chunks they claim to.
        for (e, entry) in r.index().chunks.clone().iter().enumerate() {
            assert_eq!(entry.first_frame, e as u64 * 3);
            assert_eq!(entry.frames, 3);
            assert_eq!(r.frame(entry.first_frame).unwrap(), want[e * 3]);
        }
    }

    /// Every observation kind survives the container, and the indexed read and the
    /// sequential (index-less) read of the same bytes return exactly the same frames.
    #[test]
    fn index_and_sequential_reads_agree_on_every_observation_kind() {
        let rig = Rig::canonical();
        let want: Vec<Frame> = (0..7).map(|i| rich_frame(&rig, i)).collect();
        let indexed = tmp("rich.take");
        let mut h = TakeHeader::new("rich", Mode::Transfer);
        h.chunk_frames = 2;
        h.topologies = vec![
            topology::CANONICAL_BODY.into(),
            topology::COCO_17.into(),
            topology::HAND_21.into(),
            topology::FACE_68.into(),
            topology::ARKIT_52.into(),
        ];
        h.metadata.insert("fps".into(), Value::Float(60.0));
        let mut w = TakeWriter::create(&indexed, h.clone()).unwrap();
        for f in &want {
            w.push(f.clone()).unwrap();
        }
        let idx = w.finish().unwrap();
        assert_eq!((idx.frames, idx.chunks.len()), (7, 4));

        let mut r = TakeReader::open(&indexed).unwrap();
        assert!(r.complete && r.validated());
        assert_eq!(r.header, h);
        assert_eq!(r.read_all().unwrap(), want);
        for i in 0..7 {
            assert_eq!(r.frame(i).unwrap(), want[i as usize], "frame {i}");
        }

        // Cut the index and the trailer off: the same bytes must now be scanned sequentially.
        let bytes = std::fs::read(&indexed).unwrap();
        let index_offset = u64::from_le_bytes(bytes[bytes.len() - 16..][..8].try_into().unwrap());
        let sequential = tmp("rich-noindex.take");
        std::fs::write(&sequential, &bytes[..index_offset as usize]).unwrap();
        let mut s = TakeReader::open(&sequential).unwrap();
        assert!(!s.complete);
        assert_eq!(s.read_all().unwrap(), r.read_all().unwrap());
        assert_eq!(s.index().chunks, r.index().chunks);
        assert_eq!(s.frames(), r.frames());
        assert_eq!(s.duration(), r.duration());
    }
}
