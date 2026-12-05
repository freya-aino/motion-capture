//! COCO 2017 readers: person keypoints, COCO-WholeBody and panoptic, over an [`ObjectStore`].
//!
//! All three share one container: a single JSON object with `images`, `annotations` and
//! `categories`. `images` joins an `id` to a `file_name`; every annotation references an image
//! by `image_id`, carries a `bbox` as `[x, y, width, height]` in pixels, and — for the keypoint
//! tasks — a flat `keypoints` array of `(x, y, v)` triplets, where `v` is
//! [`Visibility`](crate::Visibility): `0` unannotated, `1` annotated but occluded, `2` visible.
//!
//! COCO-WholeBody extends each person annotation with `foot_kpts`, `face_kpts`,
//! `lefthand_kpts` and `righthand_kpts` plus `face_box`, `lefthand_box`, `righthand_box` and
//! the matching `*_valid` flags. [`Instance::wholebody_keypoints`] concatenates them in the
//! canonical order (body 17, foot 6, face 68, left hand 21, right hand 21 = 133).
//!
//! The panoptic annotations have a different shape — one record per image with a
//! `segments_info` list — and are read by [`parse_panoptic`]. Only the boxes and category ids
//! are read; the PNG segment maps are a separate concern.
//!
//! **Verified against hand-written fixtures only** (see the tests): no COCO corpus is available
//! in this repository.

use crate::jsonfield::{self, JsonField};
use crate::sample::decode_rgb;
use crate::{BBox, DataError, Dataset, Keypoint, ObjectStore, Sample, Visibility};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The keypoint sets COCO-WholeBody adds, in canonical concatenation order after the body.
pub const WHOLEBODY_PARTS: [(&str, usize); 4] = [
    ("foot_kpts", 6),
    ("face_kpts", 68),
    ("lefthand_kpts", 21),
    ("righthand_kpts", 21),
];

/// The sub-boxes COCO-WholeBody adds, each gated on a `*_valid` flag.
pub const WHOLEBODY_BOXES: [(&str, &str); 3] = [
    ("face_box", "face_valid"),
    ("lefthand_box", "lefthand_valid"),
    ("righthand_box", "righthand_valid"),
];

fn parse_err(what: &str, msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: what.into(),
        msg: msg.into(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub id: i64,
    pub file_name: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Category {
    pub id: i64,
    pub name: String,
    /// Keypoint names, in annotation order (empty for a detection-only category).
    pub keypoint_names: Vec<String>,
}

/// One annotated object.
#[derive(Clone, Debug, PartialEq)]
pub struct Instance {
    pub id: i64,
    pub image_id: i64,
    pub category_id: i64,
    /// Converted from the stored `[x, y, w, h]` to xyxy, in pixels.
    pub bbox: BBox,
    pub area: f32,
    pub iscrowd: bool,
    /// `num_keypoints` as stored, if present. COCO defines it as the number of keypoints with
    /// `v > 0`; it is kept as-is rather than recomputed so that a disagreement stays visible.
    pub num_keypoints: Option<usize>,
    /// Body keypoints; empty for a detection-only annotation.
    pub keypoints: Vec<Keypoint>,
    /// WholeBody part keypoints by field name (see [`WHOLEBODY_PARTS`]).
    pub part_keypoints: BTreeMap<String, Vec<Keypoint>>,
    /// WholeBody sub-boxes by field name, present only when the matching `*_valid` flag is set.
    pub part_boxes: BTreeMap<String, BBox>,
}

impl Instance {
    /// Keypoints with `v > 0`, i.e. the ones whose coordinates mean something.
    pub fn labelled_keypoints(&self) -> usize {
        self.keypoints
            .iter()
            .filter(|k| k.visibility.is_labelled())
            .count()
    }

    /// The 133-point WholeBody concatenation: body, foot, face, left hand, right hand. Errors
    /// if a part is missing or has the wrong length, so a body-only annotation cannot silently
    /// be read as whole-body.
    pub fn wholebody_keypoints(&self) -> Result<Vec<Keypoint>, DataError> {
        let what = format!("COCO-WholeBody annotation {}", self.id);
        if self.keypoints.len() != 17 {
            return Err(parse_err(
                &what,
                format!("expected 17 body keypoints, got {}", self.keypoints.len()),
            ));
        }
        let mut out = self.keypoints.clone();
        for (field, count) in WHOLEBODY_PARTS {
            let part = self
                .part_keypoints
                .get(field)
                .ok_or_else(|| parse_err(&what, format!("missing `{field}`")))?;
            if part.len() != count {
                return Err(parse_err(
                    &what,
                    format!("`{field}` has {} keypoints, expected {count}", part.len()),
                ));
            }
            out.extend_from_slice(part);
        }
        Ok(out)
    }
}

/// A parsed COCO annotation file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Annotations {
    pub images: Vec<Image>,
    pub instances: Vec<Instance>,
    pub categories: Vec<Category>,
}

/// `[x, y, w, h]` in pixels, with a non-negative extent.
fn bbox_from_json(value: &Value, what: &str) -> Result<BBox, DataError> {
    let v = value.nums(what)?;
    if v.len() != 4 {
        return Err(parse_err(
            what,
            format!("bbox needs 4 numbers, got {}", v.len()),
        ));
    }
    if !v.iter().all(|f| f.is_finite()) {
        return Err(parse_err(what, "bbox has a non-finite coordinate"));
    }
    if v[2] < 0.0 || v[3] < 0.0 {
        return Err(parse_err(
            what,
            format!("bbox has a negative extent: {}x{}", v[2], v[3]),
        ));
    }
    Ok(BBox::from_xywh(v[0], v[1], v[2], v[3]))
}

/// A flat `[x, y, v, …]` triplet array.
fn keypoints_from_json(value: &Value, what: &str) -> Result<Vec<Keypoint>, DataError> {
    let flat = value.nums(what)?;
    if flat.len() % 3 != 0 {
        return Err(parse_err(
            what,
            format!(
                "keypoint array length {} is not a multiple of 3",
                flat.len()
            ),
        ));
    }
    flat.as_chunks::<3>()
        .0
        .iter()
        .map(|t| {
            Ok(Keypoint::new(
                t[0],
                t[1],
                Visibility::from_coco(t[2]).map_err(|e| parse_err(what, e.to_string()))?,
            ))
        })
        .collect()
}

impl Annotations {
    /// Parse one `person_keypoints_*.json`, `coco_wholebody_*.json` or `instances_*.json`.
    pub fn parse(text: &str) -> Result<Annotations, DataError> {
        let what = "COCO annotations";
        let root = jsonfield::parse(text, what)?;

        let mut images = Vec::new();
        let mut seen_ids = BTreeSet::new();
        for (i, img) in root
            .field(what, "images")?
            .arr("COCO `images`")?
            .iter()
            .enumerate()
        {
            let w = format!("COCO `images[{i}]`");
            let id = img.field(&w, "id")?.int(&w)?;
            if !seen_ids.insert(id) {
                return Err(parse_err(&w, format!("duplicate image id {id}")));
            }
            images.push(Image {
                id,
                file_name: img.field(&w, "file_name")?.text(&w)?.to_string(),
                width: img.field(&w, "width")?.int(&w)?.max(0) as u32,
                height: img.field(&w, "height")?.int(&w)?.max(0) as u32,
            });
        }

        let mut categories = Vec::new();
        // `categories` is absent from some derived files; treat that as "unconstrained".
        if let Some(cats) = root.get("categories") {
            for (i, cat) in cats.arr("COCO `categories`")?.iter().enumerate() {
                let w = format!("COCO `categories[{i}]`");
                let keypoint_names = match cat.get("keypoints") {
                    Some(k) => k
                        .arr(&w)?
                        .iter()
                        .map(|n| n.text(&w).map(str::to_string))
                        .collect::<Result<_, _>>()?,
                    None => Vec::new(),
                };
                categories.push(Category {
                    id: cat.field(&w, "id")?.int(&w)?,
                    name: cat.field(&w, "name")?.text(&w)?.to_string(),
                    keypoint_names,
                });
            }
        }
        let known_categories: BTreeSet<i64> = categories.iter().map(|c| c.id).collect();

        let mut instances = Vec::new();
        for (i, ann) in root
            .field(what, "annotations")?
            .arr("COCO `annotations`")?
            .iter()
            .enumerate()
        {
            let w = format!("COCO `annotations[{i}]`");
            let image_id = ann.field(&w, "image_id")?.int(&w)?;
            if !seen_ids.contains(&image_id) {
                return Err(parse_err(
                    &w,
                    format!("image_id {image_id} is not in `images`"),
                ));
            }
            let category_id = ann.field(&w, "category_id")?.int(&w)?;
            if !known_categories.is_empty() && !known_categories.contains(&category_id) {
                return Err(parse_err(
                    &w,
                    format!("category_id {category_id} is not in `categories`"),
                ));
            }
            let keypoints = match ann.get("keypoints") {
                Some(k) => keypoints_from_json(k, &format!("{w}.keypoints"))?,
                None => Vec::new(),
            };
            let mut part_keypoints = BTreeMap::new();
            for (field, _) in WHOLEBODY_PARTS {
                if let Some(k) = ann.get(field) {
                    part_keypoints.insert(
                        field.to_string(),
                        keypoints_from_json(k, &format!("{w}.{field}"))?,
                    );
                }
            }
            let mut part_boxes = BTreeMap::new();
            for (field, valid) in WHOLEBODY_BOXES {
                let is_valid = match ann.get(valid) {
                    Some(v) => v.flag(&format!("{w}.{valid}"))?,
                    None => continue,
                };
                if let (true, Some(b)) = (is_valid, ann.get(field)) {
                    part_boxes.insert(
                        field.to_string(),
                        bbox_from_json(b, &format!("{w}.{field}"))?,
                    );
                }
            }
            instances.push(Instance {
                id: ann.field(&w, "id")?.int(&w)?,
                image_id,
                category_id,
                bbox: bbox_from_json(ann.field(&w, "bbox")?, &format!("{w}.bbox"))?,
                area: match ann.get("area") {
                    Some(a) => a.num(&w)?,
                    None => 0.0,
                },
                iscrowd: match ann.get("iscrowd") {
                    Some(c) => c.flag(&format!("{w}.iscrowd"))?,
                    None => false,
                },
                num_keypoints: match ann.get("num_keypoints") {
                    Some(n) => Some(n.int(&w)?.max(0) as usize),
                    None => None,
                },
                keypoints,
                part_keypoints,
                part_boxes,
            });
        }

        Ok(Annotations {
            images,
            instances,
            categories,
        })
    }

    pub fn image(&self, id: i64) -> Option<&Image> {
        self.images.iter().find(|i| i.id == id)
    }

    /// Merge another file's contents (train + val are usually read together). Ids are assumed
    /// to be disjoint across splits, as they are in COCO.
    pub fn extend(&mut self, other: Annotations) {
        self.images.extend(other.images);
        self.instances.extend(other.instances);
        for c in other.categories {
            if !self.categories.iter().any(|k| k.id == c.id) {
                self.categories.push(c);
            }
        }
    }
}

/// One panoptic record: an image plus the boxes of its segments.
#[derive(Clone, Debug, PartialEq)]
pub struct PanopticRecord {
    pub image_id: i64,
    /// The segment-map PNG's name, as stored.
    pub file_name: String,
    pub segments: Vec<Segment>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub id: i64,
    pub category_id: i64,
    pub bbox: BBox,
    pub area: f32,
    pub iscrowd: bool,
}

/// Parse `panoptic_train2017.json` / `panoptic_val2017.json`. Only `segments_info` boxes and
/// categories are read.
pub fn parse_panoptic(text: &str) -> Result<Vec<PanopticRecord>, DataError> {
    let root = jsonfield::parse(text, "COCO panoptic")?;
    let mut out = Vec::new();
    for (i, ann) in root
        .field("COCO panoptic", "annotations")?
        .arr("COCO panoptic `annotations`")?
        .iter()
        .enumerate()
    {
        let w = format!("COCO panoptic `annotations[{i}]`");
        let mut segments = Vec::new();
        for (j, seg) in ann
            .field(&w, "segments_info")?
            .arr(&format!("{w}.segments_info"))?
            .iter()
            .enumerate()
        {
            let sw = format!("{w}.segments_info[{j}]");
            segments.push(Segment {
                id: seg.field(&sw, "id")?.int(&sw)?,
                category_id: seg.field(&sw, "category_id")?.int(&sw)?,
                bbox: bbox_from_json(seg.field(&sw, "bbox")?, &format!("{sw}.bbox"))?,
                area: match seg.get("area") {
                    Some(a) => a.num(&sw)?,
                    None => 0.0,
                },
                iscrowd: match seg.get("iscrowd") {
                    Some(c) => c.flag(&format!("{sw}.iscrowd"))?,
                    None => false,
                },
            });
        }
        out.push(PanopticRecord {
            image_id: ann.field(&w, "image_id")?.int(&w)?,
            file_name: ann.field(&w, "file_name")?.text(&w)?.to_string(),
            segments,
        });
    }
    Ok(out)
}

/// Which keypoint layout a [`Coco`] dataset yields per instance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// The `keypoints` field as stored (17 points for person keypoints, none for detection).
    #[default]
    Body,
    /// The 133-point WholeBody concatenation; requires all parts to be present.
    WholeBody,
}

/// Filters applied when building a dataset, mirroring the prototype's loader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Drop instances whose box is narrower or shorter than this, in pixels.
    pub min_bbox_size: f32,
    /// Drop images with more than this many kept instances.
    pub max_instances: usize,
    /// Drop instances with no labelled keypoint.
    pub require_keypoints: bool,
    /// Keep `iscrowd` instances.
    pub include_crowd: bool,
    pub layout: Layout,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            min_bbox_size: 0.0,
            max_instances: usize::MAX,
            require_keypoints: false,
            include_crowd: true,
            layout: Layout::Body,
        }
    }
}

/// One image's worth of annotations, resolved to an object key.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub key: String,
    pub boxes: Vec<BBox>,
    pub keypoints: Vec<Vec<Keypoint>>,
    pub category_ids: Vec<i64>,
    pub iscrowd: Vec<u8>,
}

pub struct Coco {
    store: Arc<dyn ObjectStore>,
    records: Vec<Record>,
}

impl Coco {
    /// Read the given annotation keys (e.g. the train and val files) and resolve image keys
    /// against `image_dir`.
    pub fn open(
        store: Arc<dyn ObjectStore>,
        annotation_keys: &[&str],
        image_dir: &str,
        options: Options,
    ) -> Result<Coco, DataError> {
        let mut all = Annotations::default();
        for key in annotation_keys {
            let text =
                String::from_utf8(store.get(key)?).map_err(|e| parse_err(key, e.to_string()))?;
            all.extend(Annotations::parse(&text)?);
        }
        Coco::from_annotations(store, &all, image_dir, options)
    }

    pub fn from_annotations(
        store: Arc<dyn ObjectStore>,
        annotations: &Annotations,
        image_dir: &str,
        options: Options,
    ) -> Result<Coco, DataError> {
        let dir = image_dir.trim_end_matches('/');
        let mut grouped: BTreeMap<i64, Record> = BTreeMap::new();
        for inst in &annotations.instances {
            if !options.include_crowd && inst.iscrowd {
                continue;
            }
            if inst.bbox.width() < options.min_bbox_size
                || inst.bbox.height() < options.min_bbox_size
            {
                continue;
            }
            let keypoints = match options.layout {
                Layout::Body => inst.keypoints.clone(),
                Layout::WholeBody => inst.wholebody_keypoints()?,
            };
            if options.require_keypoints && !keypoints.iter().any(|k| k.visibility.is_labelled()) {
                continue;
            }
            let image = annotations.image(inst.image_id).ok_or_else(|| {
                parse_err(
                    "COCO annotations",
                    format!("image_id {} is not in `images`", inst.image_id),
                )
            })?;
            let record = grouped.entry(inst.image_id).or_insert_with(|| Record {
                key: if dir.is_empty() {
                    image.file_name.clone()
                } else {
                    format!("{dir}/{}", image.file_name)
                },
                boxes: Vec::new(),
                keypoints: Vec::new(),
                category_ids: Vec::new(),
                iscrowd: Vec::new(),
            });
            record.boxes.push(inst.bbox);
            record.keypoints.push(keypoints);
            record.category_ids.push(inst.category_id);
            record.iscrowd.push(u8::from(inst.iscrowd));
        }
        let records = grouped
            .into_values()
            .filter(|r| !r.boxes.is_empty() && r.boxes.len() <= options.max_instances)
            .collect();
        Ok(Coco { store, records })
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }
}

impl Dataset for Coco {
    type Item = Sample;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Result<Sample, DataError> {
        let r = self.records.get(index).ok_or(DataError::OutOfRange {
            index,
            len: self.records.len(),
        })?;
        let bytes = self.store.get(&r.key)?;
        let image = decode_rgb(&r.key, &bytes)?;
        let mut box_attrs = BTreeMap::new();
        box_attrs.insert("iscrowd".to_string(), r.iscrowd.clone());
        box_attrs.insert(
            "category_id".to_string(),
            r.category_ids
                .iter()
                .map(|c| (*c).clamp(0, 255) as u8)
                .collect(),
        );
        Ok(Sample {
            id: r.key.clone(),
            image,
            boxes: r.boxes.clone(),
            box_attrs,
            keypoints: r.keypoints.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    /// A faithful miniature of `person_keypoints_val2017.json`: two images, three annotations
    /// (one a crowd with no keypoints, one small), with the real field names and 17 triplets.
    const KEYPOINTS: &str = r#"{
      "info": {"description": "fixture"},
      "licenses": [],
      "images": [
        {"id": 100, "file_name": "000000000100.jpg", "width": 640, "height": 480,
         "license": 1, "coco_url": "http://example.invalid/100.jpg"},
        {"id": 200, "file_name": "000000000200.jpg", "width": 320, "height": 240}
      ],
      "annotations": [
        {"id": 1, "image_id": 100, "category_id": 1, "iscrowd": 0, "area": 20000.0,
         "bbox": [10.0, 20.0, 100.0, 200.0], "num_keypoints": 3,
         "keypoints": [11,21,2, 0,0,0, 30,40,1, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0,
                       0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 50,60,2]},
        {"id": 2, "image_id": 100, "category_id": 1, "iscrowd": 1, "area": 100.0,
         "bbox": [0.0, 0.0, 5.0, 5.0], "num_keypoints": 0,
         "keypoints": [0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0,
                       0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0]},
        {"id": 3, "image_id": 200, "category_id": 1, "iscrowd": 0, "area": 400.0,
         "bbox": [1.5, 2.5, 20.0, 20.0], "num_keypoints": 1,
         "keypoints": [5,6,2, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0,
                       0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0, 0,0,0]}
      ],
      "categories": [
        {"id": 1, "name": "person", "supercategory": "person",
         "keypoints": ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
                       "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                       "left_wrist", "right_wrist", "left_hip", "right_hip",
                       "left_knee", "right_knee", "left_ankle", "right_ankle"],
         "skeleton": [[16, 14], [14, 12]]}
      ]
    }"#;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([7, 8, 9]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn parses_images_annotations_and_categories() {
        let a = Annotations::parse(KEYPOINTS).unwrap();
        assert_eq!(a.images.len(), 2);
        assert_eq!(a.image(200).unwrap().file_name, "000000000200.jpg");
        assert_eq!(
            (a.image(100).unwrap().width, a.image(100).unwrap().height),
            (640, 480)
        );
        assert_eq!(a.categories[0].keypoint_names.len(), 17);
        assert_eq!(a.categories[0].keypoint_names[0], "nose");
        assert_eq!(a.instances.len(), 3);
    }

    #[test]
    fn bbox_is_converted_from_xywh_to_xyxy() {
        let a = Annotations::parse(KEYPOINTS).unwrap();
        assert_eq!(
            a.instances[0].bbox,
            BBox {
                x0: 10.0,
                y0: 20.0,
                x1: 110.0,
                y1: 220.0
            }
        );
        assert_eq!(a.instances[2].bbox.width(), 20.0);
    }

    #[test]
    fn keypoint_triplets_carry_coordinates_and_visibility() {
        let a = Annotations::parse(KEYPOINTS).unwrap();
        let kp = &a.instances[0].keypoints;
        assert_eq!(kp.len(), 17);
        assert_eq!(kp[0], Keypoint::new(11.0, 21.0, Visibility::Visible));
        assert_eq!(kp[1], Keypoint::new(0.0, 0.0, Visibility::Absent));
        assert_eq!(kp[2], Keypoint::new(30.0, 40.0, Visibility::Occluded));
        assert_eq!(kp[16].visibility, Visibility::Visible);
        assert_eq!(a.instances[0].labelled_keypoints(), 3);
        assert_eq!(a.instances[0].num_keypoints, Some(3));
        assert_eq!(a.instances[1].labelled_keypoints(), 0);
    }

    #[test]
    fn iscrowd_is_read_as_zero_one_or_boolean() {
        let a = Annotations::parse(KEYPOINTS).unwrap();
        assert!(!a.instances[0].iscrowd);
        assert!(a.instances[1].iscrowd);
        let b = Annotations::parse(&KEYPOINTS.replacen("\"iscrowd\": 1", "\"iscrowd\": true", 1))
            .unwrap();
        assert!(b.instances[1].iscrowd);
    }

    #[test]
    fn malformed_annotations_error_rather_than_panic() {
        let cases: [(&str, &str); 8] = [
            // truncated document (serde_json reports EOF with a line and column)
            (&KEYPOINTS[..KEYPOINTS.len() / 2], "eof"),
            // bbox with the wrong field count
            (
                r#"{"images":[{"id":1,"file_name":"a","width":2,"height":2}],
                    "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[1,2,3]}]}"#,
                "4 numbers",
            ),
            // non-numeric bbox entry
            (
                r#"{"images":[{"id":1,"file_name":"a","width":2,"height":2}],
                    "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[1,2,"3",4]}]}"#,
                "number",
            ),
            // negative extent
            (
                r#"{"images":[{"id":1,"file_name":"a","width":2,"height":2}],
                    "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[1,2,-3,4]}]}"#,
                "negative",
            ),
            // keypoint array not a multiple of three
            (
                r#"{"images":[{"id":1,"file_name":"a","width":2,"height":2}],
                    "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,1,1],
                                    "keypoints":[1,2]}]}"#,
                "multiple of 3",
            ),
            // visibility out of range
            (
                r#"{"images":[{"id":1,"file_name":"a","width":2,"height":2}],
                    "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,1,1],
                                    "keypoints":[1,2,7]}]}"#,
                "0, 1 or 2",
            ),
            // dangling image_id
            (
                r#"{"images":[{"id":1,"file_name":"a","width":2,"height":2}],
                    "annotations":[{"id":1,"image_id":99,"category_id":1,"bbox":[0,0,1,1]}]}"#,
                "not in `images`",
            ),
            // missing required field
            (
                r#"{"images":[{"id":1,"width":2,"height":2}],"annotations":[]}"#,
                "file_name",
            ),
        ];
        for (text, needle) in cases {
            let e = Annotations::parse(text)
                .unwrap_err()
                .to_string()
                .to_lowercase();
            assert!(
                e.contains(&needle.to_lowercase()),
                "expected {needle:?} in {e:?}"
            );
        }
        // Duplicate image ids and an unknown category are rejected too.
        assert!(
            Annotations::parse(
                r#"{"images":[{"id":1,"file_name":"a","width":1,"height":1},
                          {"id":1,"file_name":"b","width":1,"height":1}],"annotations":[]}"#
            )
            .is_err()
        );
        assert!(
            Annotations::parse(
                r#"{"images":[{"id":1,"file_name":"a","width":1,"height":1}],
                "annotations":[{"id":1,"image_id":1,"category_id":7,"bbox":[0,0,1,1]}],
                "categories":[{"id":1,"name":"person"}]}"#
            )
            .is_err()
        );
    }

    /// Malformed *JSON* (as opposed to a well-formed file with bad contents) must come back as
    /// an error naming the file, with the line and column, through the reader's own entry point.
    #[test]
    fn malformed_json_documents_error_rather_than_panic() {
        for bad in [
            "",
            "{",
            "}",
            "[1,]",
            "[1 2]",
            "{\"a\" 1}",
            "{a:1}",
            "{\"a\":}",
            "nul",
            "truthy",
            "01",
            "-",
            "1.",
            "1e",
            "1e+",
            ".5",
            "\"unterminated",
            "\"\\q\"",
            "\"\\u00\"",
            "\"\\ud800\"",
            "{} trailing",
            "NaN",
            "Infinity",
            "1e999",
            // and a nesting depth no annotation file reaches: an error, not a stack overflow
            &format!("{}{}", "[".repeat(5000), "]".repeat(5000)),
        ] {
            let Err(e) = Annotations::parse(bad) else {
                panic!("{bad:?} must not parse");
            };
            assert!(
                e.to_string().contains("COCO annotations"),
                "the error must name the file: {e}"
            );
        }
        assert!(parse_panoptic("{\"annotations\": [").is_err());
    }

    /// File names are JSON strings, so escapes and non-ASCII must reach the object key intact.
    #[test]
    fn escaped_and_non_ascii_file_names_decode_into_the_object_key() {
        let json = r#"{
          "images": [{"id": 1, "file_name": "caf\u00e9/a\"b\\c\ud83d\ude00.jpg",
                      "width": 4, "height": 4}],
          "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 4, 4]}]
        }"#;
        let a = Annotations::parse(json).unwrap();
        assert_eq!(a.images[0].file_name, "café/a\"b\\c😀.jpg");
        let ds = Coco::from_annotations(
            Arc::new(MemoryStore::new()),
            &a,
            "val2017",
            Options::default(),
        )
        .unwrap();
        assert_eq!(ds.records()[0].key, "val2017/café/a\"b\\c😀.jpg");
    }

    #[test]
    fn groups_instances_per_image_and_applies_filters() {
        let a = Annotations::parse(KEYPOINTS).unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(MemoryStore::new());
        let all = Coco::from_annotations(store.clone(), &a, "val2017", Options::default()).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all.records()[0].key, "val2017/000000000100.jpg");
        assert_eq!(all.records()[0].boxes.len(), 2);

        let big = Coco::from_annotations(
            store.clone(),
            &a,
            "val2017",
            Options {
                min_bbox_size: 50.0,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(big.records().len(), 1);
        assert_eq!(big.records()[0].boxes.len(), 1);

        let no_crowd = Coco::from_annotations(
            store.clone(),
            &a,
            "val2017",
            Options {
                include_crowd: false,
                require_keypoints: true,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(
            no_crowd
                .records()
                .iter()
                .map(|r| r.boxes.len())
                .sum::<usize>(),
            2
        );

        let few = Coco::from_annotations(
            store,
            &a,
            "val2017",
            Options {
                max_instances: 1,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(few.len(), 1);
    }

    #[test]
    fn loads_samples_with_boxes_keypoints_and_attributes() {
        let store = Arc::new(MemoryStore::new());
        store.put("coco/ann.json", KEYPOINTS.as_bytes()).unwrap();
        store
            .put("coco/val2017/000000000100.jpg", &png(16, 12))
            .unwrap();
        store
            .put("coco/val2017/000000000200.jpg", &png(8, 8))
            .unwrap();
        let ds = Coco::open(
            store,
            &["coco/ann.json"],
            "coco/val2017",
            Options::default(),
        )
        .unwrap();
        let s = ds.get(0).unwrap();
        assert_eq!((s.image.width, s.image.height), (16, 12));
        assert_eq!(s.boxes.len(), 2);
        assert_eq!(s.keypoints.len(), 2);
        assert_eq!(
            s.keypoints[0][0],
            Keypoint::new(11.0, 21.0, Visibility::Visible)
        );
        assert_eq!(s.box_attrs["iscrowd"], vec![0, 1]);
        assert_eq!(s.box_attrs["category_id"], vec![1, 1]);
        assert!(matches!(ds.get(5), Err(DataError::OutOfRange { .. })));
    }

    #[test]
    fn missing_annotation_file_is_a_not_found_error() {
        let store = Arc::new(MemoryStore::new());
        assert!(matches!(
            Coco::open(store, &["coco/absent.json"], "img", Options::default()),
            Err(DataError::NotFound(_))
        ));
    }

    /// A WholeBody annotation: the extra keypoint sets and the `*_valid`-gated sub-boxes.
    fn wholebody_json() -> String {
        let triplets = |n: usize, v: i32| {
            (0..n)
                .map(|i| format!("{i},{i},{v}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        format!(
            r#"{{
              "images": [{{"id": 1, "file_name": "a.jpg", "width": 64, "height": 64}}],
              "annotations": [{{
                "id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0, "bbox": [0,0,64,64],
                "num_keypoints": 17,
                "keypoints": [{}], "foot_kpts": [{}], "face_kpts": [{}],
                "lefthand_kpts": [{}], "righthand_kpts": [{}],
                "face_box": [1,2,3,4], "lefthand_box": [5,6,7,8], "righthand_box": [9,10,11,12],
                "face_valid": true, "lefthand_valid": true, "righthand_valid": false
              }}],
              "categories": [{{"id": 1, "name": "person"}}]
            }}"#,
            triplets(17, 2),
            triplets(6, 2),
            triplets(68, 1),
            triplets(21, 2),
            triplets(21, 0)
        )
    }

    #[test]
    fn wholebody_parts_concatenate_to_133_keypoints() {
        let a = Annotations::parse(&wholebody_json()).unwrap();
        let inst = &a.instances[0];
        assert_eq!(inst.part_keypoints["face_kpts"].len(), 68);
        let all = inst.wholebody_keypoints().unwrap();
        assert_eq!(all.len(), 133);
        // body 17, then foot 6, then face 68 …
        assert_eq!(all[17].visibility, Visibility::Visible); // first foot point
        assert_eq!(all[23].visibility, Visibility::Occluded); // first face point
        assert_eq!(all[132].visibility, Visibility::Absent); // last right-hand point
    }

    #[test]
    fn wholebody_subboxes_are_gated_on_their_valid_flag() {
        let a = Annotations::parse(&wholebody_json()).unwrap();
        let inst = &a.instances[0];
        assert_eq!(
            inst.part_boxes["face_box"],
            BBox::from_xywh(1.0, 2.0, 3.0, 4.0)
        );
        assert!(inst.part_boxes.contains_key("lefthand_box"));
        assert!(
            !inst.part_boxes.contains_key("righthand_box"),
            "righthand_valid is false"
        );
    }

    #[test]
    fn wholebody_layout_rejects_a_body_only_annotation() {
        let a = Annotations::parse(KEYPOINTS).unwrap();
        let Err(e) = Coco::from_annotations(
            Arc::new(MemoryStore::new()),
            &a,
            "img",
            Options {
                layout: Layout::WholeBody,
                ..Options::default()
            },
        ) else {
            panic!("a body-only annotation must not read as whole-body");
        };
        assert!(e.to_string().contains("foot_kpts"), "{e}");
    }

    const PANOPTIC: &str = r#"{
      "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 100, "height": 50}],
      "annotations": [
        {"image_id": 1, "file_name": "000000000001.png", "segments_info": [
          {"id": 3819400, "category_id": 1, "iscrowd": 0, "bbox": [10, 20, 30, 40], "area": 900},
          {"id": 7000000, "category_id": 200, "iscrowd": 1, "bbox": [0, 0, 100, 50], "area": 500}
        ]},
        {"image_id": 1, "file_name": "empty.png", "segments_info": []}
      ],
      "categories": [{"id": 1, "name": "person", "isthing": 1},
                     {"id": 200, "name": "wall", "isthing": 0}]
    }"#;

    #[test]
    fn panoptic_records_carry_segment_boxes_and_categories() {
        let r = parse_panoptic(PANOPTIC).unwrap();
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].file_name, "000000000001.png");
        assert_eq!(r[0].segments.len(), 2);
        assert_eq!(
            r[0].segments[0].bbox,
            BBox::from_xywh(10.0, 20.0, 30.0, 40.0)
        );
        assert_eq!(r[0].segments[1].category_id, 200);
        assert!(r[0].segments[1].iscrowd);
        assert!(r[1].segments.is_empty());
    }

    #[test]
    fn malformed_panoptic_errors_rather_than_panics() {
        assert!(parse_panoptic("{}").is_err());
        assert!(parse_panoptic(r#"{"annotations":[{"image_id":1,"file_name":"a"}]}"#).is_err());
        assert!(
            parse_panoptic(
                r#"{"annotations":[{"image_id":1,"file_name":"a","segments_info":[
                     {"id":1,"category_id":1,"bbox":[1,2]}]}]}"#
            )
            .is_err()
        );
        assert!(parse_panoptic(&PANOPTIC[..40]).is_err());
    }
}
