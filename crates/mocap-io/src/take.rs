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
    use mocap_core::stream::{BodyObservation, Space, Subject, world_joint};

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
}
