//! MPII Human Pose reader (16 body joints per person).
//!
//! MPII itself distributes a MATLAB `.mat` struct, which cannot be read here. The format this
//! module reads is the JSON conversion the prototype used (`trainval.json`, as redistributed
//! by the common PyTorch MPII loaders): a **top-level array**, one object per annotated
//! person:
//!
//! ```json
//! [{"image": "005808361.jpg",
//!   "joints": [[620.0, 394.0], [616.0, 269.0], … 16 pairs …],
//!   "joints_vis": [1, 1, 0, …],
//!   "center": [594.0, 257.0],
//!   "scale": 3.02}]
//! ```
//!
//! `joints_vis` is per joint, `1` visible and `0` not annotated — there is no third state, so
//! a joint is either [`Visibility::Visible`] or [`Visibility::Absent`].
//!
//! **MPII ships no bounding box.** [`Person::bbox`] derives one from the visible joints, which
//! is what the prototype did. That box is an **assumption of this reader**, not a property of
//! the data: it is the tight hull of the labelled joints, so it excludes the head above
//! `head_top`, the hands beyond the wrists and any occluded limb, and it is not the box any
//! MPII-trained detector was evaluated against. `center`/`scale` are kept as stored for
//! callers that prefer MPII's own crop convention, and a caller that needs a person box should
//! prefer them.
//!
//! **The `.mat` distribution is refused, not read.** MPII's own release is a MATLAB struct;
//! [`refuse_unsupported_container`] detects one (both the v5 and the v7.3/HDF5 flavours) and
//! fails naming [`EXPECTED_CONVERSION`], the JSON this module does read. A JSON file with the
//! wrong fields is refused the same way, naming what was found. See
//! [`refuse_unsupported_container`] for why reading the `.mat` was not taken on.
//!
//! **Verified against hand-written fixtures only**: no MPII corpus is available here.

use crate::jsonfield::{self, JsonField};
use crate::sample::decode_rgb;
use crate::{BBox, DataError, Dataset, Keypoint, ObjectStore, Sample, Visibility};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Joints per person, in annotation order.
pub const JOINTS: usize = 16;
/// The point order [`JOINT_NAMES`] is **declared** to be in, which is what a horizontal flip
/// permutes by (`mocap_core::flip::MPII_16`, derived from the same names).
pub const TOPOLOGY: &str = mocap_core::flip::MPII_16;

/// MPII's joint order.
pub const JOINT_NAMES: [&str; JOINTS] = [
    "right_ankle",
    "right_knee",
    "right_hip",
    "left_hip",
    "left_knee",
    "left_ankle",
    "pelvis",
    "thorax",
    "upper_neck",
    "head_top",
    "right_wrist",
    "right_elbow",
    "right_shoulder",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
];

/// The conversion this module reads, named in every refusal so that being handed the wrong
/// file is actionable in one read instead of a debugging session.
pub const EXPECTED_CONVERSION: &str = "a JSON array of objects, one per annotated person, each \
     with `image` (string: the image file name), `joints` (16 `[x, y]` pairs in \
     `mpii::JOINT_NAMES` order), `joints_vis` (16 flags, each 0 or 1) and optionally `center` \
     (`[x, y]`) and `scale` (number, in units of 200 px) — the `trainval.json` the common \
     PyTorch MPII loaders redistribute";

/// The fields a record must carry, used both to read it and to diagnose a different conversion.
const REQUIRED_FIELDS: [&str; 3] = ["image", "joints", "joints_vis"];

/// One annotated person.
#[derive(Clone, Debug, PartialEq)]
pub struct Person {
    /// Image file name as stored (no directory).
    pub image: String,
    /// 16 joints in pixels, in [`JOINT_NAMES`] order.
    pub joints: Vec<Keypoint>,
    /// MPII's own crop centre, if present.
    pub center: Option<[f32; 2]>,
    /// MPII's own crop scale (in units of 200 px), if present.
    pub scale: Option<f32>,
}

impl Person {
    /// The tight box around the visible joints, or `None` if none is visible.
    pub fn bbox(&self) -> Option<BBox> {
        Keypoint::bounds(&self.joints)
    }
}

fn parse_err(what: &str, msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: what.into(),
        msg: msg.into(),
    }
}

/// Refuse an annotation file this module cannot read, naming what it is and what it needs.
///
/// **The decision not to read the `.mat`.** MPII distributes
/// `mpii_human_pose_v1_u12_1.mat`, a MATLAB struct. The container format is documented and
/// self-describing, so a parser is writable — but MATLAB has written v5 data elements
/// *zlib-compressed* (`miCOMPRESSED`) by default since release 7, and inflate is a dependency
/// this crate does not have; the v7.3 flavour is HDF5, which is a larger dependency still
/// (`DATA-4` records the same blocker for COFW). A hand-rolled inflate plus a cell-array
/// walker, tested only against a fixture built from the format spec and never against the real
/// release, would be a second unvalidated reader in front of the one we already have. So this
/// is a refusal, and it is loud: the message names the file, the container that was detected,
/// and [`EXPECTED_CONVERSION`].
///
/// Detection is on the bytes, not the extension, so a `.mat` renamed `.json` is still caught.
pub fn refuse_unsupported_container(key: &str, bytes: &[u8]) -> Result<(), DataError> {
    // MATLAB v5: a 116-byte text header, then a subsystem offset and a 2-byte version, then
    // the endian indicator `MI`/`IM` at offset 126. v7.3 is an HDF5 file with its own magic.
    let header: String = bytes
        .iter()
        .take(116)
        .map(|&b| {
            if b.is_ascii_graphic() || b == b' ' {
                b as char
            } else {
                ' '
            }
        })
        .collect();
    let text = header.trim();
    let detected = if bytes.starts_with(b"\x89HDF\r\n\x1a\n") {
        Some("an HDF5 file, i.e. a MATLAB v7.3 `.mat`".to_string())
    } else if bytes.len() >= 128
        && matches!(&bytes[126..128], b"MI" | b"IM")
        && text.contains("MAT-file")
    {
        Some(format!("a MATLAB `.mat` file (header: {text:?})"))
    } else if text.starts_with("MATLAB") {
        Some(format!("a MATLAB file (header: {text:?})"))
    } else {
        None
    };
    match detected {
        Some(what) => Err(parse_err(
            key,
            format!(
                "this is {what}, which this reader does not read: MATLAB compresses v5 data \
                 elements with zlib and v7.3 files are HDF5, and this crate has a dependency \
                 for neither. Convert the release to {EXPECTED_CONVERSION}"
            ),
        )),
        None => Ok(()),
    }
}

/// Name the mismatch when a file parses as JSON but is a *different* conversion: the right
/// extension and the wrong fields.
fn refuse_wrong_conversion(what: &str, record: &serde_json::Value) -> Result<(), DataError> {
    let Some(map) = record.as_object() else {
        return Err(parse_err(
            what,
            format!(
                "a record is a {}, not an object; expected {EXPECTED_CONVERSION}",
                match record {
                    serde_json::Value::Null => "null",
                    serde_json::Value::Bool(_) => "bool",
                    serde_json::Value::Number(_) => "number",
                    serde_json::Value::String(_) => "string",
                    serde_json::Value::Array(_) => "array",
                    serde_json::Value::Object(_) => "object",
                }
            ),
        ));
    };
    let missing: Vec<&str> = REQUIRED_FIELDS
        .iter()
        .copied()
        .filter(|f| !map.contains_key(*f))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let present: Vec<&str> = map.keys().map(String::as_str).collect();
    Err(parse_err(
        what,
        format!(
            "this is a different MPII conversion: no {} field (the record has {:?}). \
             This reader needs {EXPECTED_CONVERSION}",
            missing
                .iter()
                .map(|f| format!("`{f}`"))
                .collect::<Vec<_>>()
                .join(" or "),
            present
        ),
    ))
}

/// Parse `trainval.json` (or `train.json` / `valid.json`, which have the same shape). A file
/// that is a MATLAB `.mat`, or a JSON conversion with other field names, is refused naming
/// [`EXPECTED_CONVERSION`] rather than failing one field at a time.
pub fn parse_annotations(text: &str) -> Result<Vec<Person>, DataError> {
    refuse_unsupported_container("MPII annotations", text.as_bytes())?;
    let root = jsonfield::parse(text, "MPII annotations")?;
    let records = match root.as_array() {
        Some(records) => records.as_slice(),
        None => {
            let found = match root.as_object() {
                Some(map) => format!(
                    "an object with the keys {:?}",
                    map.keys().map(String::as_str).collect::<Vec<_>>()
                ),
                None => "not an array".to_string(),
            };
            return Err(parse_err(
                "MPII annotations",
                format!(
                    "the document is {found}; this reader needs {EXPECTED_CONVERSION}, and the \
                     top level must be the array"
                ),
            ));
        }
    };
    let mut out = Vec::with_capacity(records.len());
    for (i, rec) in records.iter().enumerate() {
        let what = format!("MPII annotations[{i}]");
        refuse_wrong_conversion(&what, rec)?;
        let joints = rec.field(&what, "joints")?.arr(&what)?;
        let vis = rec.field(&what, "joints_vis")?.arr(&what)?;
        if joints.len() != JOINTS {
            return Err(parse_err(
                &what,
                format!("expected {JOINTS} joints, got {}", joints.len()),
            ));
        }
        if vis.len() != joints.len() {
            return Err(parse_err(
                &what,
                format!(
                    "`joints_vis` has {} entries but `joints` has {}",
                    vis.len(),
                    joints.len()
                ),
            ));
        }
        let mut points = Vec::with_capacity(JOINTS);
        for (j, (joint, v)) in joints.iter().zip(vis).enumerate() {
            let jw = format!("{what}.joints[{j}]");
            let xy = joint.nums(&jw)?;
            if xy.len() != 2 {
                return Err(parse_err(
                    &jw,
                    format!("a joint needs 2 coordinates, got {}", xy.len()),
                ));
            }
            if !xy.iter().all(|c| c.is_finite()) {
                return Err(parse_err(&jw, "non-finite coordinate"));
            }
            // MPII's flag is two-state; anything but 0 or 1 means the file is not this format.
            let visibility = match v.num(&format!("{what}.joints_vis[{j}]"))? {
                0.0 => Visibility::Absent,
                1.0 => Visibility::Visible,
                other => {
                    return Err(parse_err(
                        &what,
                        format!("`joints_vis[{j}]` is {other}, expected 0 or 1"),
                    ));
                }
            };
            points.push(Keypoint::new(xy[0], xy[1], visibility));
        }

        let center = match rec.get("center") {
            Some(c) => {
                let v = c.nums(&format!("{what}.center"))?;
                if v.len() != 2 {
                    return Err(parse_err(
                        &what,
                        format!("`center` needs 2 coordinates, got {}", v.len()),
                    ));
                }
                Some([v[0], v[1]])
            }
            None => None,
        };
        out.push(Person {
            image: rec.field(&what, "image")?.text(&what)?.to_string(),
            joints: points,
            center,
            scale: match rec.get("scale") {
                Some(s) => Some(s.num(&format!("{what}.scale"))?),
                None => None,
            },
        });
    }
    Ok(out)
}

/// One image's worth of people.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub key: String,
    pub boxes: Vec<BBox>,
    pub joints: Vec<Vec<Keypoint>>,
}

pub struct Mpii {
    store: Arc<dyn ObjectStore>,
    records: Vec<Record>,
}

impl Mpii {
    /// Read an annotation file and resolve image keys against `image_dir`.
    pub fn open(
        store: Arc<dyn ObjectStore>,
        annotation_key: &str,
        image_dir: &str,
    ) -> Result<Mpii, DataError> {
        let bytes = store.get(annotation_key)?;
        // Before the UTF-8 decode, so being handed the `.mat` reads as a format refusal naming
        // the conversion needed rather than as a byte-offset decoding error.
        refuse_unsupported_container(annotation_key, &bytes)?;
        let text = String::from_utf8(bytes).map_err(|e| {
            parse_err(
                annotation_key,
                format!("{e}; this reader needs {EXPECTED_CONVERSION}"),
            )
        })?;
        Ok(Mpii::from_people(
            store,
            &parse_annotations(&text)?,
            image_dir,
        ))
    }

    /// Group people by image. People with no visible joint (and so no derivable box) are
    /// dropped, as are images left with nobody.
    pub fn from_people(store: Arc<dyn ObjectStore>, people: &[Person], image_dir: &str) -> Mpii {
        let dir = image_dir.trim_end_matches('/');
        let mut order: Vec<String> = Vec::new();
        let mut grouped: BTreeMap<String, Record> = BTreeMap::new();
        for p in people {
            let Some(bbox) = p.bbox() else { continue };
            let key = if dir.is_empty() {
                p.image.clone()
            } else {
                format!("{dir}/{}", p.image)
            };
            if !grouped.contains_key(&key) {
                order.push(key.clone());
            }
            let record = grouped.entry(key.clone()).or_insert_with(|| Record {
                key,
                boxes: Vec::new(),
                joints: Vec::new(),
            });
            record.boxes.push(bbox);
            record.joints.push(p.joints.clone());
        }
        let records = order
            .into_iter()
            .filter_map(|k| grouped.remove(&k))
            .collect();
        Mpii { store, records }
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }
}

impl Dataset for Mpii {
    type Item = Sample;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Result<Sample, DataError> {
        let r = self.records.get(index).ok_or(DataError::OutOfRange {
            index,
            len: self.records.len(),
        })?;
        let image = decode_rgb(&r.key, &self.store.get(&r.key)?)?;
        Ok(Sample {
            id: r.key.clone(),
            image,
            boxes: r.boxes.clone(),
            box_attrs: BTreeMap::new(),
            keypoints: r.joints.clone(),
            keypoint_topology: Some(TOPOLOGY),
        })
    }

    fn keypoint_topologies(&self) -> Vec<&'static str> {
        // Every MPII record is 16 joints; the box is derived from them.
        vec![TOPOLOGY]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    /// Two people in one image plus one in another, with MPII's field names. The first
    /// person has two unannotated joints; the third person has none visible at all.
    fn fixture() -> String {
        let joints = |dx: f32| {
            (0..JOINTS)
                .map(|j| format!("[{}, {}]", dx + j as f32, 100.0 + j as f32 * 2.0))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let vis = |absent: &[usize]| {
            (0..JOINTS)
                .map(|j| if absent.contains(&j) { "0" } else { "1" })
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            r#"[
              {{"image": "005808361.jpg", "joints": [{}], "joints_vis": [{}],
                "center": [594.0, 257.0], "scale": 3.021}},
              {{"image": "005808361.jpg", "joints": [{}], "joints_vis": [{}],
                "center": [100.0, 200.0], "scale": 1.5}},
              {{"image": "073199394.jpg", "joints": [{}], "joints_vis": [{}],
                "center": [0.0, 0.0], "scale": 1.0}}
            ]"#,
            joints(10.0),
            vis(&[0, 15]),
            joints(500.0),
            vis(&[]),
            joints(1.0),
            vis(&(0..JOINTS).collect::<Vec<_>>())
        )
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([9, 9, 9]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn parses_sixteen_joints_with_two_state_visibility() {
        let p = parse_annotations(&fixture()).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].image, "005808361.jpg");
        assert_eq!(p[0].joints.len(), JOINTS);
        assert_eq!(p[0].joints[0].visibility, Visibility::Absent);
        assert_eq!(
            p[0].joints[1],
            Keypoint::new(11.0, 102.0, Visibility::Visible)
        );
        assert_eq!(p[0].joints[15].visibility, Visibility::Absent);
        assert_eq!(p[0].center, Some([594.0, 257.0]));
        assert_eq!(p[0].scale, Some(3.021));
    }

    #[test]
    fn bbox_is_derived_from_the_visible_joints_only() {
        let p = parse_annotations(&fixture()).unwrap();
        // joints 1..=14 are visible: x in 11..=24, y in 102..=128.
        assert_eq!(
            p[0].bbox(),
            Some(BBox {
                x0: 11.0,
                y0: 102.0,
                x1: 24.0,
                y1: 128.0
            })
        );
        // Nobody visible means no box.
        assert_eq!(p[2].bbox(), None);
    }

    #[test]
    fn people_are_grouped_per_image_and_the_invisible_one_is_dropped() {
        let p = parse_annotations(&fixture()).unwrap();
        let ds = Mpii::from_people(Arc::new(MemoryStore::new()), &p, "images");
        assert_eq!(ds.len(), 1);
        assert_eq!(ds.records()[0].key, "images/005808361.jpg");
        assert_eq!(ds.records()[0].boxes.len(), 2);
        assert_eq!(ds.records()[0].joints[1][0].x, 500.0);
    }

    #[test]
    fn malformed_annotations_error_rather_than_panic() {
        let f = fixture();
        for (text, needle) in [
            // not an array at the top level
            (r#"{"image":"a"}"#.to_string(), "array"),
            // truncated file (serde_json reports EOF with a line and column)
            (f[..f.len() / 2].to_string(), "EOF"),
            // wrong joint count
            (
                r#"[{"image":"a","joints":[[1,2]],"joints_vis":[1]}]"#.to_string(),
                "expected 16 joints",
            ),
            // joints_vis length disagrees with joints
            (
                format!(
                    r#"[{{"image":"a","joints":[{}],"joints_vis":[1]}}]"#,
                    (0..JOINTS).map(|_| "[1,2]").collect::<Vec<_>>().join(",")
                ),
                "joints_vis",
            ),
            // a joint with three coordinates
            (
                format!(
                    r#"[{{"image":"a","joints":[[1,2,3],{}],"joints_vis":[{}]}}]"#,
                    (1..JOINTS).map(|_| "[1,2]").collect::<Vec<_>>().join(","),
                    (0..JOINTS).map(|_| "1").collect::<Vec<_>>().join(",")
                ),
                "2 coordinates",
            ),
            // non-numeric coordinate
            (
                format!(
                    r#"[{{"image":"a","joints":[["x",2],{}],"joints_vis":[{}]}}]"#,
                    (1..JOINTS).map(|_| "[1,2]").collect::<Vec<_>>().join(","),
                    (0..JOINTS).map(|_| "1").collect::<Vec<_>>().join(",")
                ),
                "number",
            ),
            // visibility outside {0, 1}
            (
                format!(
                    r#"[{{"image":"a","joints":[{}],"joints_vis":[2,{}]}}]"#,
                    (0..JOINTS).map(|_| "[1,2]").collect::<Vec<_>>().join(","),
                    (1..JOINTS).map(|_| "1").collect::<Vec<_>>().join(",")
                ),
                "expected 0 or 1",
            ),
            // missing `image`
            (
                format!(
                    r#"[{{"joints":[{}],"joints_vis":[{}]}}]"#,
                    (0..JOINTS).map(|_| "[1,2]").collect::<Vec<_>>().join(","),
                    (0..JOINTS).map(|_| "1").collect::<Vec<_>>().join(",")
                ),
                "image",
            ),
        ] {
            let e = parse_annotations(&text).unwrap_err().to_string();
            assert!(e.contains(needle), "expected {needle:?} in {e:?}");
        }
    }

    #[test]
    fn opens_from_store_and_loads_samples() {
        let store = Arc::new(MemoryStore::new());
        store
            .put("mpii/annot/trainval.json", fixture().as_bytes())
            .unwrap();
        store
            .put("mpii/images/005808361.jpg", &png(40, 30))
            .unwrap();
        let ds = Mpii::open(store, "mpii/annot/trainval.json", "mpii/images").unwrap();
        let s = ds.get(0).unwrap();
        assert_eq!((s.image.width, s.image.height), (40, 30));
        assert_eq!(s.boxes.len(), 2);
        assert_eq!(s.keypoints[0].len(), JOINTS);
        assert!(s.box_attrs.is_empty());
        assert!(matches!(ds.get(3), Err(DataError::OutOfRange { .. })));
    }

    #[test]
    fn missing_annotation_file_is_a_not_found_error() {
        let store = Arc::new(MemoryStore::new());
        assert!(matches!(
            Mpii::open(store, "mpii/annot/absent.json", "img"),
            Err(DataError::NotFound(_))
        ));
    }

    /// A MATLAB v5 `.mat`, built byte by byte from the format's own header layout: 116 bytes of
    /// description text, 8 bytes of subsystem offset, a 2-byte version and the 2-byte endian
    /// indicator at offset 126, then one `miCOMPRESSED` (type 15) data element — which is how
    /// MATLAB 7 and later write v5 files, and the reason this reader refuses them.
    fn mat_v5() -> Vec<u8> {
        let mut out = Vec::new();
        let text = b"MATLAB 5.0 MAT-file, Platform: GLNXA64, Created on: Mon Jan  1 00:00:00 2007";
        out.extend_from_slice(text);
        out.resize(116, b' ');
        out.extend_from_slice(&[0u8; 8]); // subsystem data offset: unused
        out.extend_from_slice(&0x0100u16.to_le_bytes()); // version
        out.extend_from_slice(b"IM"); // little-endian indicator
        assert_eq!(out.len(), 128, "the v5 header is exactly 128 bytes");
        out.extend_from_slice(&15u32.to_le_bytes()); // miCOMPRESSED
        out.extend_from_slice(&4u32.to_le_bytes()); // byte count
        out.extend_from_slice(&[0x78, 0x9c, 0x01, 0x00]); // a zlib stream we cannot inflate
        out
    }

    /// MATLAB v7.3, which is an HDF5 file: its signature, nothing more.
    fn mat_v73() -> Vec<u8> {
        let mut out = b"\x89HDF\r\n\x1a\n".to_vec();
        out.extend_from_slice(&[0u8; 16]);
        out
    }

    #[test]
    fn the_mat_distribution_is_refused_naming_the_conversion_it_needs() {
        for (name, bytes) in [("v5", mat_v5()), ("v7.3", mat_v73())] {
            let store = Arc::new(MemoryStore::new());
            // Named `.json`, so that detection is on the bytes and not on the extension.
            store
                .put("mpii/annot/trainval.json", &bytes)
                .expect("put must succeed");
            let Err(e) = Mpii::open(store, "mpii/annot/trainval.json", "mpii/images") else {
                panic!("a {name} .mat must not be read as the JSON conversion");
            };
            let m = e.to_string();
            assert!(
                m.contains("mpii/annot/trainval.json"),
                "names the file: {m}"
            );
            assert!(m.contains("MATLAB") || m.contains("HDF5"), "names it: {m}");
            assert!(m.contains("`joints_vis`"), "names the fields needed: {m}");
            assert!(m.contains("16 `[x, y]` pairs"), "names the shapes: {m}");
        }
    }

    /// The other half of the refusal: a file with the right extension and the wrong fields.
    /// This is the shape of the conversions that carry MPII's own `annolist`/`annorect` names.
    #[test]
    fn a_different_json_conversion_is_refused_naming_the_mismatch() {
        // A top-level object, as a direct `.mat`-to-JSON dump of `RELEASE` would be.
        let Err(e) = parse_annotations(r#"{"annolist": [], "img_train": [1]}"#) else {
            panic!("a top-level object must be refused");
        };
        let m = e.to_string();
        assert!(m.contains("annolist"), "names what was found: {m}");
        assert!(m.contains("top level must be the array"), "{m}");

        // The right container, other field names: MPII's own `annorect` vocabulary.
        let Err(e) =
            parse_annotations(r#"[{"name": "005808361.jpg", "annorect": {"x1": 1}, "vidx": 2}]"#)
        else {
            panic!("a record with other field names must be refused");
        };
        let m = e.to_string();
        assert!(m.contains("different MPII conversion"), "{m}");
        assert!(
            m.contains("`image` or `joints` or `joints_vis`"),
            "names every missing field: {m}"
        );
        assert!(
            m.contains("annorect") && m.contains("vidx"),
            "names the keys the record does have: {m}"
        );
        assert!(m.contains("JOINT_NAMES"), "names the order expected: {m}");

        // A record that is not an object at all.
        assert!(
            parse_annotations("[1, 2]")
                .unwrap_err()
                .to_string()
                .contains("not an object")
        );
    }

    /// The valid fixture must not be caught by either refusal.
    #[test]
    fn the_json_conversion_passes_the_container_guard() {
        refuse_unsupported_container("mpii/annot/trainval.json", fixture().as_bytes()).unwrap();
        assert_eq!(parse_annotations(&fixture()).unwrap().len(), 3);
    }
}
