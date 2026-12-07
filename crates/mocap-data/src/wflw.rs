//! WFLW reader (98 facial landmarks, face rectangle and six per-face attributes).
//!
//! Expected layout under `prefix`: `images/<name>.jpg` plus the annotation lists
//! `annotations/train.txt` and `annotations/validation.txt` (the files WFLW distributes as
//! `list_98pt_rect_attr_train.txt` / `…_test.txt`).
//!
//! One line per face, space separated, 207 fields in this order:
//!
//! | fields | meaning |
//! |---|---|
//! | `0..196` | 98 landmarks as `x y` pairs, in pixels, fractional |
//! | `196..200` | face rectangle as `x_min y_min x_max y_max` (**not** `x y w h`) |
//! | `200..206` | attributes, each `0` or `1`: pose, expression, illumination, make-up, occlusion, blur |
//! | `206` | image name relative to `images/` |
//!
//! WFLW gives no per-landmark visibility flag (the occlusion attribute is per face), so every
//! landmark is [`Visibility::Visible`]. Several lines may name the same image, one per face;
//! they are grouped, keeping the order in which images first appear.
//!
//! **Verified against hand-written fixtures only**: no WFLW corpus is available here.

use crate::sample::decode_rgb;
use crate::{BBox, DataError, Dataset, Keypoint, ObjectStore, Sample, Visibility};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Landmarks per face.
pub const LANDMARKS: usize = 98;
/// The point order these landmarks are **declared** to be in, which is what a horizontal flip
/// permutes by (`mocap_core::flip::WFLW_98`; the map is a block table over WFLW's contours).
pub const TOPOLOGY: &str = mocap_core::flip::WFLW_98;
/// Fields per annotation line: 196 landmark coordinates, 4 rectangle, 6 attributes, 1 name.
pub const FIELDS: usize = LANDMARKS * 2 + 4 + 6 + 1;

pub const ATTRIBUTES: [&str; 6] = [
    "pose",
    "expression",
    "illumination",
    "make_up",
    "occlusion",
    "blur",
];

#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub bbox: BBox,
    /// 98 landmarks in pixels.
    pub landmarks: Vec<Keypoint>,
    /// One flag per entry of [`ATTRIBUTES`].
    pub attrs: [u8; 6],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// Object key of the image.
    pub key: String,
    pub faces: Vec<Face>,
}

/// Parse an annotation list. `image_dir` is prepended to each image name to form the key.
pub fn parse_annotations(text: &str, image_dir: &str) -> Result<Vec<Record>, DataError> {
    let dir = image_dir.trim_end_matches('/');
    let err = |line: usize, msg: String| DataError::Parse {
        what: format!("WFLW annotations (line {})", line + 1),
        msg,
    };
    // Grouped by key, remembering first-appearance order.
    let mut order: Vec<String> = Vec::new();
    let mut groups: BTreeMap<String, Vec<Face>> = BTreeMap::new();

    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() != FIELDS {
            return Err(err(
                n,
                format!("expected {FIELDS} fields, got {}", fields.len()),
            ));
        }
        let nums: Vec<f32> = fields[..FIELDS - 1]
            .iter()
            .map(|t| {
                t.parse::<f32>()
                    .map_err(|_| err(n, format!("`{t}` is not a number")))
            })
            .collect::<Result<_, _>>()?;
        if nums.iter().any(|v| !v.is_finite()) {
            return Err(err(n, "non-finite coordinate".into()));
        }

        let landmarks: Vec<Keypoint> = nums[..LANDMARKS * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| Keypoint::new(p[0], p[1], Visibility::Visible))
            .collect();

        let rect = &nums[LANDMARKS * 2..LANDMARKS * 2 + 4];
        if rect[2] < rect[0] || rect[3] < rect[1] {
            return Err(err(
                n,
                format!(
                    "rectangle is inverted: x_min={} x_max={} y_min={} y_max={}",
                    rect[0], rect[2], rect[1], rect[3]
                ),
            ));
        }
        let bbox = BBox {
            x0: rect[0],
            y0: rect[1],
            x1: rect[2],
            y1: rect[3],
        };

        let mut attrs = [0u8; 6];
        for (slot, (name, v)) in attrs
            .iter_mut()
            .zip(ATTRIBUTES.iter().zip(&nums[LANDMARKS * 2 + 4..]))
        {
            if *v != 0.0 && *v != 1.0 {
                return Err(err(
                    n,
                    format!("attribute `{name}` is {v}, expected 0 or 1"),
                ));
            }
            *slot = *v as u8;
        }

        let name = fields[FIELDS - 1];
        let key = if dir.is_empty() {
            name.to_string()
        } else {
            format!("{dir}/{name}")
        };
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        groups.entry(key).or_default().push(Face {
            bbox,
            landmarks,
            attrs,
        });
    }

    Ok(order
        .into_iter()
        .map(|key| Record {
            faces: groups.remove(&key).unwrap_or_default(),
            key,
        })
        .collect())
}

pub struct Wflw {
    store: Arc<dyn ObjectStore>,
    records: Vec<Record>,
}

impl Wflw {
    /// Read both annotation lists under `prefix`; drop images with more than `max_faces` faces.
    pub fn open(
        store: Arc<dyn ObjectStore>,
        prefix: &str,
        max_faces: usize,
    ) -> Result<Wflw, DataError> {
        let prefix = prefix.trim_matches('/');
        let join = |rel: String| {
            if prefix.is_empty() {
                rel
            } else {
                format!("{prefix}/{rel}")
            }
        };
        let mut records = Vec::new();
        for list in ["train", "validation"] {
            let key = join(format!("annotations/{list}.txt"));
            let text = String::from_utf8(store.get(&key)?).map_err(|e| DataError::Parse {
                what: key.clone(),
                msg: e.to_string(),
            })?;
            records.extend(parse_annotations(&text, &join("images".into()))?);
        }
        records.retain(|r| !r.faces.is_empty() && r.faces.len() <= max_faces);
        Ok(Wflw { store, records })
    }

    pub fn from_records(store: Arc<dyn ObjectStore>, records: Vec<Record>) -> Wflw {
        Wflw { store, records }
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }
}

impl Dataset for Wflw {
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
        let mut box_attrs = BTreeMap::new();
        for (j, name) in ATTRIBUTES.iter().enumerate() {
            box_attrs.insert(
                (*name).to_string(),
                r.faces.iter().map(|f| f.attrs[j]).collect(),
            );
        }
        Ok(Sample {
            id: r.key.clone(),
            image,
            boxes: r.faces.iter().map(|f| f.bbox).collect(),
            box_attrs,
            keypoints: r.faces.iter().map(|f| f.landmarks.clone()).collect(),
            keypoint_topology: Some(TOPOLOGY),
        })
    }

    fn keypoint_topologies(&self) -> Vec<&'static str> {
        // Every WFLW record is 98 landmarks; there is no detection-only row in the format.
        vec![TOPOLOGY]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    /// Build one annotation line: landmarks `(i, i + 0.5)`, the given rectangle and attributes.
    fn line(name: &str, rect: [f32; 4], attrs: [u8; 6]) -> String {
        let mut f: Vec<String> = Vec::with_capacity(FIELDS);
        for i in 0..LANDMARKS {
            f.push(format!("{}.0", i));
            f.push(format!("{}.5", i));
        }
        f.extend(rect.iter().map(|v| format!("{v}")));
        f.extend(attrs.iter().map(|v| format!("{v}")));
        f.push(name.to_string());
        f.join(" ")
    }

    fn fixture() -> String {
        format!(
            "{}\n{}\n{}\n",
            line(
                "0--Parade/a.jpg",
                [10.0, 20.0, 110.0, 140.0],
                [0, 1, 0, 1, 0, 1]
            ),
            line(
                "0--Parade/a.jpg",
                [5.0, 5.0, 25.0, 30.0],
                [1, 0, 0, 0, 0, 0]
            ),
            line("1--Street/b.jpg", [0.0, 0.0, 8.0, 9.0], [0, 0, 1, 0, 1, 0]),
        )
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([1, 2, 3]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn parses_98_landmarks_rectangle_and_attributes() {
        let r = parse_annotations(&fixture(), "images").unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].key, "images/0--Parade/a.jpg");
        let face = &r[0].faces[0];
        assert_eq!(face.landmarks.len(), LANDMARKS);
        assert_eq!(
            face.landmarks[0],
            Keypoint::new(0.0, 0.5, Visibility::Visible)
        );
        assert_eq!(
            face.landmarks[97],
            Keypoint::new(97.0, 97.5, Visibility::Visible)
        );
        assert_eq!(
            face.bbox,
            BBox {
                x0: 10.0,
                y0: 20.0,
                x1: 110.0,
                y1: 140.0
            }
        );
        assert_eq!(face.attrs, [0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn rectangle_is_xyxy_not_xywh() {
        let r = parse_annotations(&fixture(), "images").unwrap();
        // 110 - 10, not 110 + 10: a width of 100, not 120.
        assert_eq!(r[0].faces[0].bbox.width(), 100.0);
        assert_eq!(r[0].faces[0].bbox.height(), 120.0);
    }

    #[test]
    fn faces_of_one_image_are_grouped_in_first_appearance_order() {
        let r = parse_annotations(&fixture(), "images").unwrap();
        assert_eq!(r[0].faces.len(), 2);
        assert_eq!(r[1].key, "images/1--Street/b.jpg");
        assert_eq!(r[1].faces.len(), 1);
        assert_eq!(r[0].faces[1].bbox.width(), 20.0);
    }

    #[test]
    fn malformed_lines_error_rather_than_panic() {
        let good = line("a.jpg", [0.0, 0.0, 1.0, 1.0], [0; 6]);
        // too few fields
        let short: String = good
            .split_whitespace()
            .skip(1)
            .collect::<Vec<_>>()
            .join(" ");
        let e = parse_annotations(&short, "i").unwrap_err();
        assert!(e.to_string().contains("expected 207 fields"), "{e}");
        // too many fields
        assert!(parse_annotations(&format!("{good} extra"), "i").is_err());
        // a truncated line (the usual way a text dump breaks)
        assert!(parse_annotations(&good[..good.len() / 2], "i").is_err());
        // non-numeric coordinate
        assert!(parse_annotations(&good.replacen("0.0", "nan_x", 1), "i").is_err());
        // attribute outside {0, 1}
        let bad_attr = line("a.jpg", [0.0, 0.0, 1.0, 1.0], [0, 0, 0, 0, 0, 3]);
        let e = parse_annotations(&bad_attr, "i").unwrap_err();
        assert!(e.to_string().contains("blur"), "{e}");
        // inverted rectangle
        let inverted = line("a.jpg", [10.0, 0.0, 5.0, 1.0], [0; 6]);
        assert!(parse_annotations(&inverted, "i").is_err());
        // blank lines are skipped, not an error
        assert_eq!(parse_annotations("\n\n", "i").unwrap().len(), 0);
    }

    #[test]
    fn opens_from_store_filters_and_loads_samples() {
        let store = Arc::new(MemoryStore::new());
        store
            .put("wflw/annotations/train.txt", fixture().as_bytes())
            .unwrap();
        store.put("wflw/annotations/validation.txt", b"").unwrap();
        store
            .put("wflw/images/0--Parade/a.jpg", &png(32, 24))
            .unwrap();

        // max_faces = 1 drops the two-face image.
        let one = Wflw::open(store.clone(), "wflw", 1).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one.records()[0].key, "wflw/images/1--Street/b.jpg");

        let ds = Wflw::open(store, "wflw/", 5).unwrap();
        assert_eq!(ds.len(), 2);
        let s = ds.get(0).unwrap();
        assert_eq!((s.image.width, s.image.height), (32, 24));
        assert_eq!(s.boxes.len(), 2);
        assert_eq!(s.keypoints.len(), 2);
        assert_eq!(s.keypoints[0].len(), LANDMARKS);
        assert_eq!(s.box_attrs["expression"], vec![1, 0]);
        assert_eq!(s.box_attrs["pose"], vec![0, 1]);
        // b.jpg was never uploaded.
        assert!(matches!(ds.get(1), Err(DataError::NotFound(_))));
        assert!(matches!(ds.get(9), Err(DataError::OutOfRange { .. })));
    }

    #[test]
    fn missing_annotation_file_is_a_not_found_error() {
        let store = Arc::new(MemoryStore::new());
        assert!(matches!(
            Wflw::open(store, "wflw", 1),
            Err(DataError::NotFound(_))
        ));
    }
}
