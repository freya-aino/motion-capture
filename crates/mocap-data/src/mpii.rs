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
//! a joint is either [`Visibility::Visible`] or [`Visibility::Absent`]. MPII ships no bounding
//! box; [`Person::bbox`] derives one from the visible joints (what the prototype did), and
//! `center`/`scale` are kept as stored for callers that prefer MPII's own crop convention.
//!
//! **Verified against hand-written fixtures only**: no MPII corpus is available here, and the
//! `.mat` original is not read at all.

use crate::jsonfield::{self, JsonField};
use crate::sample::decode_rgb;
use crate::{BBox, DataError, Dataset, Keypoint, ObjectStore, Sample, Visibility};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Joints per person, in annotation order.
pub const JOINTS: usize = 16;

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

/// Parse `trainval.json` (or `train.json` / `valid.json`, which have the same shape).
pub fn parse_annotations(text: &str) -> Result<Vec<Person>, DataError> {
    let root = jsonfield::parse(text, "MPII annotations")?;
    let records = root.arr("MPII annotations")?;
    let mut out = Vec::with_capacity(records.len());
    for (i, rec) in records.iter().enumerate() {
        let what = format!("MPII annotations[{i}]");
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
        let text = String::from_utf8(store.get(annotation_key)?)
            .map_err(|e| parse_err(annotation_key, e.to_string()))?;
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
        })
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
}
