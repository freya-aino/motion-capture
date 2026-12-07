//! Take files: a recorded Perception Stream on disk (see SPEC.md and mocap-core SPEC
//! "Wire and file formats").
//!
//! Layout: the 8-byte magic `MOCAPTAK`, a little-endian `u16` container version, then CBOR
//! records ([`mocap_core::wire`]): one [`TakeHeader`], any number of [`Chunk`]s, and, when the
//! writer finished cleanly, an [`Index`] followed by a 16-byte trailer (`u64` index offset,
//! magic `MCTKIDX1`). The index gives random access; without it (a crashed recording) the
//! chunks are still read sequentially. Source video is referenced, not embedded.
//!
//! Each record is framed by a 4-byte little-endian length and, since container version 2, an
//! 8-byte little-endian [`digest`] of the record's payload. The digest detects corruption, not
//! tampering: it is an unkeyed FNV-1a hash, so anyone who can rewrite a payload can rewrite the
//! digest with it. A version-1 file has no digest field and still reads, with the weaker
//! guarantee that a flip inside a payload cannot be detected at all (see SPEC.md, "Integrity").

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
/// What the writer emits: records carry a payload digest. Version 1 (no digest) is still read.
pub const CONTAINER_VERSION: u16 = 2;
/// The oldest container version this reader accepts.
pub const MIN_CONTAINER_VERSION: u16 = 1;
/// Frames per chunk unless the header says otherwise.
pub const DEFAULT_CHUNK_FRAMES: u32 = 64;

/// FNV-1a (64-bit) over a record's payload, the same hash `mocap-train`'s `CacheKey` uses.
///
/// Chosen because it needs no dependency (this crate owns no hash crate and the workspace
/// avoids new ones) and is a few lines of arithmetic, which is all a corruption check needs:
/// it detects damaged bytes, **not** tampering, since it is unkeyed and anyone rewriting a
/// payload can rewrite its digest too.
pub fn digest(payload: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in payload {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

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
    #[error("{record}: corrupt payload (hashes to {found:#018x}, the file says {expected:#018x})")]
    Digest {
        /// Which record failed: `"chunk 3 (frames 9..12)"`, `"the header"`, `"the index"`.
        record: String,
        expected: u64,
        found: u64,
    },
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

/// Write one record: length prefix, payload digest, payload. Returns the bytes written.
fn write_record<W: Write>(w: &mut W, record: &Record) -> Result<u64, TakeError> {
    let body = wire::encode(record)?;
    if body.len() > wire::MAX_MESSAGE_BYTES {
        return Err(WireError::TooLarge(body.len()).into());
    }
    w.write_all(&(body.len() as u32).to_le_bytes())
        .map_err(WireError::Io)?;
    w.write_all(&digest(&body).to_le_bytes())
        .map_err(WireError::Io)?;
    w.write_all(&body).map_err(WireError::Io)?;
    Ok(body.len() as u64 + 12)
}

/// Read one record's payload, checking its digest when the container carries one; `Ok(None)` on
/// a clean end of stream before the length prefix. `what` names the record for the error.
fn read_payload<R: Read>(
    r: &mut R,
    version: u16,
    what: impl FnOnce() -> String,
) -> Result<Option<Vec<u8>>, TakeError> {
    if version < 2 {
        // Version 1 has no digest field, so there is nothing to check (see SPEC.md).
        return Ok(wire::read_raw(r)?);
    }
    let mut head = [0u8; 12];
    let mut got = 0;
    while got < 12 {
        match r.read(&mut head[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => return Err(WireError::Io(std::io::ErrorKind::UnexpectedEof.into()).into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(WireError::Io(e).into()),
        }
    }
    let len = u32::from_le_bytes(head[..4].try_into().expect("4 bytes")) as usize;
    if len > wire::MAX_MESSAGE_BYTES {
        return Err(WireError::TooLarge(len).into());
    }
    let expected = u64::from_le_bytes(head[4..].try_into().expect("8 bytes"));
    let mut body = vec![0u8; len];
    r.read_exact(&mut body).map_err(WireError::Io)?;
    let found = digest(&body);
    if found != expected {
        return Err(TakeError::Digest {
            record: what(),
            expected,
            found,
        });
    }
    Ok(Some(body))
}

/// [`read_payload`] plus the CBOR decode.
fn read_record<R: Read>(
    r: &mut R,
    version: u16,
    what: impl FnOnce() -> String,
) -> Result<Option<Record>, TakeError> {
    match read_payload(r, version, what)? {
        Some(body) => Ok(Some(wire::decode(&body)?)),
        None => Ok(None),
    }
}

/// How a chunk is named in a [`TakeError::Digest`].
fn chunk_name(first_frame: u64, frames: u32, at: usize) -> String {
    format!(
        "chunk {at} (frames {first_frame}..{})",
        first_frame + frames as u64
    )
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
        offset += write_record(&mut out, &Record::Header(header.clone()))?;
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
        self.offset += write_record(&mut self.out, &Record::Chunk(chunk))?;
        self.index.chunks.push(entry);
        // Keep what is written durable enough to survive a crash of the recorder.
        self.out.flush().map_err(io_err(&self.path))?;
        Ok(())
    }

    /// Flush, write the index and trailer, and close.
    pub fn finish(mut self) -> Result<Index, TakeError> {
        self.flush_chunk()?;
        let index_offset = self.offset;
        write_record(&mut self.out, &Record::Index(self.index.clone()))?;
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
    /// The container version the file on disk was written with (see [`MIN_CONTAINER_VERSION`]).
    pub container_version: u16,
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
        if !(MIN_CONTAINER_VERSION..=CONTAINER_VERSION).contains(&version) {
            return Err(TakeError::ContainerVersion(version));
        }
        let header = match read_record(&mut file, version, || "the header".into())? {
            Some(Record::Header(h)) => h,
            other => return Err(TakeError::Record(format!("expected header, got {other:?}"))),
        };
        if !compatible(SCHEMA_VERSION, header.schema) {
            return Err(TakeError::Schema {
                ours: SCHEMA_VERSION,
                theirs: header.schema,
            });
        }
        let (index, complete) = match Self::read_trailer(&mut file, version)? {
            Some(i) => (i, true),
            None => (Self::scan(&mut file, version)?, false),
        };
        Ok(TakeReader {
            path,
            file,
            header,
            container_version: version,
            index,
            complete,
            validate: false,
        })
    }

    fn read_trailer(file: &mut BufReader<File>, version: u16) -> Result<Option<Index>, TakeError> {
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
        // A corrupt index payload is an error rather than a fall back to scanning: the file
        // says where its index is, and reading something else from that offset is a defect in
        // the file, not a recording that never finished.
        match read_record(file, version, || "the index".into())? {
            Some(Record::Index(i)) => Ok(Some(i)),
            _ => Ok(None),
        }
    }

    /// Rebuild the index from the chunks (unfinished file); a truncated last chunk is dropped.
    fn scan(file: &mut BufReader<File>, version: u16) -> Result<Index, TakeError> {
        file.seek(SeekFrom::Start(10)).map_err(WireError::Io)?;
        let _header = read_payload(file, version, || "the header".into())?;
        let mut index = Index {
            chunks: vec![],
            frames: 0,
            first_timestamp: 0.0,
            last_timestamp: 0.0,
        };
        loop {
            let offset = file.stream_position().map_err(WireError::Io)?;
            // A chunk that does not decode -- or whose digest does not match -- ends the
            // scan, exactly as a truncated one does: what is read stays a prefix of what was
            // written, and no frame from a damaged chunk is ever returned.
            let rec = match read_record(file, version, || format!("the chunk at byte {offset}")) {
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
        let (first_frame, frames) = (e.first_frame, e.frames);
        let what = move || chunk_name(first_frame, frames, entry);
        match read_record(&mut self.file, self.container_version, what)? {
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
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = tmp(&format!("source-{frames}-{finish}-{n}.take"));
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

    /// Write a container-**version-1** take: the old framing, with no payload digest. Four
    /// lines of it, so the compatibility claim is tested against bytes this crate can still
    /// produce rather than against a committed blob that would pin an old `Frame` encoding;
    /// keeping the old writer in-tree is also what lets the corruption sweep below re-measure
    /// the *old* rate instead of quoting it from history.
    fn v1_bytes(frames: u64) -> (Vec<Frame>, Vec<u8>) {
        let mut h = header();
        h.chunk_frames = 3;
        let want: Vec<Frame> = (0..frames).map(frame).collect();
        let mut out: Vec<u8> = vec![];
        out.write_all(MAGIC).unwrap();
        out.write_all(&1u16.to_le_bytes()).unwrap();
        let mut offset = 10;
        offset += wire::write_message(&mut out, &Record::Header(h.clone())).unwrap() as u64;
        let mut index = Index {
            chunks: vec![],
            frames,
            first_timestamp: want[0].timestamp,
            last_timestamp: want.last().unwrap().timestamp,
        };
        for group in want.chunks(h.chunk_frames as usize) {
            index.chunks.push(IndexEntry {
                offset,
                first_frame: group[0].frame_index,
                first_timestamp: group[0].timestamp,
                frames: group.len() as u32,
            });
            let chunk = Record::Chunk(Chunk {
                first_frame: group[0].frame_index,
                frames: group.to_vec(),
            });
            offset += wire::write_message(&mut out, &chunk).unwrap() as u64;
        }
        wire::write_message(&mut out, &Record::Index(index)).unwrap();
        out.write_all(&offset.to_le_bytes()).unwrap();
        out.write_all(INDEX_MAGIC).unwrap();
        (want, out)
    }

    /// Flip one byte of `bytes` per trial and read the result back. Nothing may panic, no
    /// frame that comes back may fail validation, and the index must keep agreeing with the
    /// chunks. Returns how many trials returned frames that are **not** what was written
    /// without any error at all: the silently-wrong reads.
    fn corruption_sweep(label: &str, bytes: &[u8], want: &[Frame], trials: u32) -> u32 {
        let path = tmp(&format!("corrupt-{label}.take"));
        let mut rng = Lcg(0xc0ffee);
        let mut silent = 0;
        for trial in 0..trials {
            let at = (rng.next_f32() * bytes.len() as f32) as usize % bytes.len();
            let delta = 1 + (rng.next_f32() * 254.0) as u8;
            let mut b = bytes.to_vec();
            b[at] = b[at].wrapping_add(delta);
            std::fs::write(&path, &b).unwrap();
            let trial = format!("{label} trial {trial}: byte {at} += {delta}");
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
                "{trial}: index/chunk mismatch"
            );
            let mut previous = None;
            for (i, f) in got.iter().enumerate() {
                mocap_core::validate::validate_frame(f, previous)
                    .unwrap_or_else(|e| panic!("{trial}: frame {i} is invalid: {e}"));
                previous = Some(f.timestamp);
                assert_eq!(&r.frame(i as u64).unwrap(), f, "{trial}: frame {i}");
            }
        }
        silent
    }

    /// Flipping any single byte never panics, never reports a frame that fails validation, and
    /// keeps the index and the chunks consistent with each other -- and, since container
    /// version 2, never returns a well-formed frame with different numbers in it.
    ///
    /// Both versions are swept, because the v2 figure only means something next to the v1 one:
    /// version 1 carried no digest, so a flip inside a chunk's CBOR payload decoded to a
    /// different frame and nothing noticed (see SPEC.md, "Integrity").
    #[test]
    fn single_byte_corruption_never_panics_and_never_yields_invalid_frames() {
        let (want, v2) = sample_bytes(10, true);
        let (v1_want, v1) = v1_bytes(10);
        assert_eq!(v1_want, want, "both writers must write the same frames");

        let silent_v1 = corruption_sweep("v1", &v1, &want, 600);
        let silent_v2 = corruption_sweep("v2", &v2, &want, 600);
        // Measured 2026-12-06 with this seed: 39 of 600 flips (6.5 %) were silently wrong
        // under version 1, and 0 of 600 are under version 2 -- the digest catches every flip
        // that CBOR and the length prefixes let through. Pinned both ways: dropping the digest
        // shows up here, and so does a sweep that stops reaching the chunk payloads at all.
        assert!(
            (20..80).contains(&silent_v1),
            "v1: {silent_v1} of 600 single-byte flips changed frame data undetected"
        );
        assert_eq!(
            silent_v2, 0,
            "v2: {silent_v2} of 600 single-byte flips changed frame data undetected"
        );

        // The magic and the container version are the one region that is always caught.
        for at in 0..10 {
            let mut b = v2.clone();
            b[at] = b[at].wrapping_add(1);
            let magic = tmp(&format!("corrupt-magic-{at}.take"));
            std::fs::write(&magic, &b).unwrap();
            assert!(
                matches!(
                    TakeReader::open(&magic),
                    Err(TakeError::BadMagic | TakeError::ContainerVersion(_))
                ),
                "corrupting byte {at} of the magic/version must be rejected"
            );
        }
    }

    /// A chunk whose digest does not match its payload is an error that names the chunk -- not
    /// a decoded frame, and not a panic.
    #[test]
    fn a_corrupt_chunk_payload_is_named_in_the_error() {
        let (_want, bytes) = sample_bytes(10, true);
        let path = tmp("named.take");
        // Byte 23 is inside the first chunk's payload: magic and version (10), then the
        // header's 12-byte frame and its body, then the chunk's own 12-byte frame.
        let first_chunk = 10 + 12 + u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        let mut b = bytes.clone();
        b[first_chunk + 12 + 3] ^= 0x40;
        std::fs::write(&path, &b).unwrap();
        let mut r = TakeReader::open_unvalidated(&path).unwrap();
        let err = r
            .read_all()
            .expect_err("a flipped payload byte must not decode to frames");
        assert!(
            matches!(&err, TakeError::Digest { record, .. } if record == "chunk 0 (frames 0..3)"),
            "expected a digest error naming the chunk, got {err}"
        );
        // Validation on open reaches the same chunk, so `open` refuses the file outright.
        assert!(matches!(
            TakeReader::open(&path),
            Err(TakeError::Digest { .. })
        ));
    }

    /// A container-version-1 file still reads: the digest field it has no room for only means
    /// its payloads cannot be checked, which is a property of the file and not a reader bug.
    /// The writer never emits version 1.
    #[test]
    fn version_1_files_still_read_and_the_writer_never_writes_them() {
        let (want, bytes) = v1_bytes(10);
        let path = tmp("compat-v1.take");
        std::fs::write(&path, &bytes).unwrap();
        let mut r = TakeReader::open(&path).unwrap();
        assert_eq!(r.container_version, 1);
        assert!(r.complete && r.validated());
        assert_eq!(r.frames(), 10);
        assert_eq!(r.read_all().unwrap(), want);
        assert_eq!(r.frame(7).unwrap(), want[7]);
        assert_eq!(check_prefix("v1", &path, &want), Some(10));

        // A v1 recording that never finished is scanned with the old framing too.
        let index_offset = u64::from_le_bytes(bytes[bytes.len() - 16..][..8].try_into().unwrap());
        let crashed = tmp("compat-v1-crashed.take");
        std::fs::write(&crashed, &bytes[..index_offset as usize]).unwrap();
        let mut c = TakeReader::open(&crashed).unwrap();
        assert!(!c.complete);
        assert_eq!(c.read_all().unwrap(), want);

        // And the writer's own output is version 2, never 1.
        let (_, fresh) = sample_bytes(4, true);
        assert_eq!(u16::from_le_bytes([fresh[8], fresh[9]]), 2);
        assert_eq!(CONTAINER_VERSION, 2);
        // A version this reader does not know is refused rather than guessed at.
        let mut future = fresh.clone();
        future[8] = 3;
        std::fs::write(&path, &future).unwrap();
        assert!(matches!(
            TakeReader::open(&path),
            Err(TakeError::ContainerVersion(3))
        ));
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
