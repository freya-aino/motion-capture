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
//! canonical order (body 17, foot 6, face 68, left hand 21, right hand 21 = 133). That order is
//! **declared** by [`WHOLEBODY_LAYOUT`] and **checked** by
//! [`Instance::check_wholebody_layout`], which every whole-body read goes through; see that
//! function for what the check can and cannot catch.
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

/// One slice of the 133-point COCO-WholeBody concatenation.
///
/// This is the declaration the readers work from: the order is written down once, here, and
/// [`Instance::check_wholebody_layout`] checks the file against it instead of trusting it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    /// Short name used in guard messages: `body`, `foot`, `face`, `lefthand`, `righthand`.
    pub part: &'static str,
    /// The annotation field the slice is read from.
    pub field: &'static str,
    /// Points in the slice.
    pub count: usize,
    /// The slice's first point's index in the 133-point concatenation.
    pub offset: usize,
    /// The sub-box that must contain this slice, with the `*_valid` flag gating it. `None` for
    /// the body (bounded only by the instance `bbox`) and for the feet (which ship no box; see
    /// the guard, which checks them against the body's ankles instead).
    pub containing_box: Option<(&'static str, &'static str)>,
}

/// The canonical COCO-WholeBody order: body 17, foot 6, face 68, left hand 21, right hand 21.
///
/// Nothing in a COCO-WholeBody file states this order, so it is a declaration, not a reading.
pub const WHOLEBODY_LAYOUT: [Slice; 5] = [
    Slice {
        part: "body",
        field: "keypoints",
        count: 17,
        offset: 0,
        containing_box: None,
    },
    Slice {
        part: "foot",
        field: "foot_kpts",
        count: 6,
        offset: 17,
        containing_box: None,
    },
    Slice {
        part: "face",
        field: "face_kpts",
        count: 68,
        offset: 23,
        containing_box: Some(("face_box", "face_valid")),
    },
    Slice {
        part: "lefthand",
        field: "lefthand_kpts",
        count: 21,
        offset: 91,
        containing_box: Some(("lefthand_box", "lefthand_valid")),
    },
    Slice {
        part: "righthand",
        field: "righthand_kpts",
        count: 21,
        offset: 112,
        containing_box: Some(("righthand_box", "righthand_valid")),
    },
];

/// Points in the whole-body concatenation.
pub const WHOLEBODY_POINTS: usize = 133;

/// Index of the left and right ankle in the 17-point body slice, which the foot points are
/// checked against.
const BODY_ANKLES: [usize; 2] = [15, 16];

/// How far outside its declared sub-box a labelled point may fall before the layout guard
/// refuses the file, as a fraction of the box's longer side, plus [`BOX_SLACK_PX`].
///
/// Half a box is deliberately generous: no real file has ever been read here, so the margin is
/// set to swallow a sloppy conversion rather than to measure annotation quality. A part that
/// has been *swapped* with another lands whole body-widths away, which is many multiples of a
/// hand- or face-sized box.
pub const BOX_SLACK: f32 = 0.5;

/// Absolute slack added to [`BOX_SLACK`], for a conversion that rounds coordinates.
pub const BOX_SLACK_PX: f32 = 2.0;

/// How far a labelled foot point may fall from the body ankle it belongs to, as a fraction of
/// the instance box's diagonal. A foot sits within a few per cent of a person's height of its
/// ankle; a head or a hand does not.
pub const ANKLE_SLACK: f32 = 0.25;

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

    /// The points of one declared slice, or `None` if the annotation does not carry the field.
    fn slice_points(&self, slice: &Slice) -> Option<&[Keypoint]> {
        if slice.part == "body" {
            Some(&self.keypoints)
        } else {
            self.part_keypoints.get(slice.field).map(Vec::as_slice)
        }
    }

    /// The 133-point WholeBody concatenation: body, foot, face, left hand, right hand, in
    /// [`WHOLEBODY_LAYOUT`] order. Runs [`Instance::check_wholebody_layout`] first, so a
    /// body-only annotation cannot silently be read as whole-body and neither can a file whose
    /// parts disagree with the boxes describing them.
    pub fn wholebody_keypoints(&self) -> Result<Vec<Keypoint>, DataError> {
        self.check_wholebody_layout()?;
        let mut out = Vec::with_capacity(WHOLEBODY_POINTS);
        for slice in &WHOLEBODY_LAYOUT {
            // `check_wholebody_layout` has already established that every slice is present
            // with its declared length.
            out.extend_from_slice(self.slice_points(slice).unwrap_or(&[]));
        }
        Ok(out)
    }

    /// Check this annotation against the declared [`WHOLEBODY_LAYOUT`] and refuse it by name if
    /// it disagrees. Always on: every whole-body read goes through it.
    ///
    /// Nothing in a COCO-WholeBody file states the part order, so the order cannot be read —
    /// only the data's own structure can be checked against the declaration. Three things are
    /// checked, in this order:
    ///
    /// 1. **Slice lengths.** Each declared field must be present with its declared count. This
    ///    alone pins four of the five slices to their fields, because 17, 6 and 68 are unique
    ///    lengths: the *only* pair of parts a converter could swap without changing any array's
    ///    length is the two 21-point hands.
    /// 2. **Box containment.** Every labelled point of a slice that declares a sub-box must lie
    ///    inside that box, grown by [`BOX_SLACK`] of its longer side plus [`BOX_SLACK_PX`].
    ///    This is what catches the one swap the lengths miss — a left hand inside the right
    ///    hand's box is body-widths outside it — and also catches a conversion that filled
    ///    `face_kpts` with something that is not the face.
    /// 3. **Feet near the ankles.** COCO-WholeBody ships no foot box, so the three left foot
    ///    points are checked against body point [`BODY_ANKLES`]`[0]` and the three right ones
    ///    against `[1]`, within [`ANKLE_SLACK`] of the instance box's diagonal. This is the
    ///    only check on the body slice's own order, and it is weak.
    ///
    /// **What this cannot catch**, and must not be read as catching:
    ///
    /// - A permutation *within* a slice: the 68 face points, the 21 points of either hand or
    ///   the body's non-ankle joints in a different order all stay inside the same box. Only
    ///   slice boundaries are checked, never the order inside one.
    /// - A left/right hand swap in a file where `lefthand_valid`/`righthand_valid` are false,
    ///   or where the boxes were swapped along with the points. No box, no check — a part whose
    ///   `*_valid` flag is clear is accepted unchecked, and so is a part all of whose points
    ///   are [`Visibility::Absent`].
    /// - Any reordering that preserves every box relationship. This is the general statement of
    ///   the two above: the guard tests the data against the boxes the format carries, so a
    ///   reordering consistent with those boxes is **undetectable here** and would need a real
    ///   file, or the converter's own documentation, to find.
    pub fn check_wholebody_layout(&self) -> Result<(), DataError> {
        // Built only on the failing path: this runs once per instance of a corpus.
        let what = || format!("COCO-WholeBody annotation {}", self.id);

        for slice in &WHOLEBODY_LAYOUT {
            let points = self.slice_points(slice).ok_or_else(|| {
                parse_err(
                    &what(),
                    format!("missing `{}` (the {} slice)", slice.field, slice.part),
                )
            })?;
            if points.len() != slice.count {
                return Err(parse_err(
                    &what(),
                    format!(
                        "`{}` has {} keypoints, expected {} for the {} slice at offset {}",
                        slice.field,
                        points.len(),
                        slice.count,
                        slice.part,
                        slice.offset
                    ),
                ));
            }
        }

        for slice in &WHOLEBODY_LAYOUT {
            let Some((box_field, valid_field)) = slice.containing_box else {
                continue;
            };
            // An invalid or absent box is not a disagreement: there is nothing to compare to.
            let Some(bbox) = self.part_boxes.get(box_field) else {
                continue;
            };
            let points = self.slice_points(slice).unwrap_or(&[]);
            let side = bbox.width().max(bbox.height());
            let slack = side * BOX_SLACK + BOX_SLACK_PX;
            let mut labelled = 0usize;
            let mut outside = 0usize;
            let mut worst: Option<(usize, f32)> = None;
            for (i, k) in points.iter().enumerate() {
                if !k.visibility.is_labelled() {
                    continue;
                }
                labelled += 1;
                let dx = (bbox.x0 - k.x).max(k.x - bbox.x1).max(0.0);
                let dy = (bbox.y0 - k.y).max(k.y - bbox.y1).max(0.0);
                let out = dx.max(dy);
                if out > slack {
                    outside += 1;
                    if worst.is_none_or(|(_, d)| out > d) {
                        worst = Some((i, out));
                    }
                }
            }
            if let Some((i, distance)) = worst {
                let k = points[i];
                return Err(parse_err(
                    &what(),
                    format!(
                        "the {part} slice disagrees with `{box_field}`: {outside} of {count} \
                         labelled `{field}` points lie outside it, worst `{field}`[{i}] at \
                         ({x}, {y}), {distance} px outside the box \
                         x {x0}..{x1}, y {y0}..{y1} (longer side {side}, allowed slack \
                         {slack} px, `{valid_field}` is set). A file whose parts are ordered \
                         differently puts points outside the box that describes them; the \
                         expected order is `coco::WHOLEBODY_LAYOUT`",
                        part = slice.part,
                        field = slice.field,
                        count = labelled,
                        x = k.x,
                        y = k.y,
                        x0 = bbox.x0,
                        x1 = bbox.x1,
                        y0 = bbox.y0,
                        y1 = bbox.y1,
                    ),
                ));
            }
        }

        self.check_feet_against_ankles()
    }

    /// Step 3 of [`Instance::check_wholebody_layout`]: the feet have no box of their own, so
    /// they are checked against the body's ankles.
    fn check_feet_against_ankles(&self) -> Result<(), DataError> {
        let foot = WHOLEBODY_LAYOUT
            .iter()
            .find(|s| s.part == "foot")
            .expect("the layout declares a foot slice");
        let points = self.slice_points(foot).unwrap_or(&[]);
        let diagonal = (self.bbox.width().powi(2) + self.bbox.height().powi(2)).sqrt();
        let allowed = diagonal * ANKLE_SLACK;
        // Three points per foot, left first: big toe, small toe, heel.
        let per_foot = foot.count / BODY_ANKLES.len();
        for (i, k) in points.iter().enumerate() {
            if !k.visibility.is_labelled() {
                continue;
            }
            let ankle_index = BODY_ANKLES[(i / per_foot).min(BODY_ANKLES.len() - 1)];
            let ankle = self.keypoints[ankle_index];
            if !ankle.visibility.is_labelled() {
                continue;
            }
            let distance = ((k.x - ankle.x).powi(2) + (k.y - ankle.y).powi(2)).sqrt();
            if distance > allowed {
                return Err(parse_err(
                    &format!("COCO-WholeBody annotation {}", self.id),
                    format!(
                        "the foot slice disagrees with the body slice: `foot_kpts`[{i}] at \
                         ({}, {}) is {distance} px from `keypoints`[{ankle_index}], the ankle \
                         it belongs to, at ({}, {}) — more than {allowed} px \
                         ({ANKLE_SLACK} of the instance box's {diagonal} px diagonal). Either \
                         the foot points are not feet or the body slice is not in \
                         `coco::WHOLEBODY_LAYOUT` order",
                        k.x, k.y, ankle.x, ankle.y
                    ),
                ));
            }
        }
        Ok(())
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
            let mut part_boxes = BTreeMap::new();
            for slice in WHOLEBODY_LAYOUT.iter().filter(|s| s.part != "body") {
                let field = slice.field;
                if let Some(k) = ann.get(field) {
                    part_keypoints.insert(
                        field.to_string(),
                        keypoints_from_json(k, &format!("{w}.{field}"))?,
                    );
                }
                let Some((box_field, valid)) = slice.containing_box else {
                    continue;
                };
                let is_valid = match ann.get(valid) {
                    Some(v) => v.flag(&format!("{w}.{valid}"))?,
                    None => continue,
                };
                if let (true, Some(b)) = (is_valid, ann.get(box_field)) {
                    part_boxes.insert(
                        box_field.to_string(),
                        bbox_from_json(b, &format!("{w}.{box_field}"))?,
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

impl Layout {
    /// The point order this layout's `keypoints` are **declared** to be in, which is what a
    /// horizontal flip permutes by. `Body`'s 17 points are `coco17`; the 133-point
    /// concatenation is `coco_wholebody133`, whose flip map exchanges the two hand blocks and
    /// splices in `face68`'s. The declaration is only as good as the order really being that
    /// one, which is what `Instance::check_wholebody_layout` guards on arrival.
    pub fn topology(self) -> &'static str {
        match self {
            Layout::Body => mocap_core::topology::COCO_17,
            Layout::WholeBody => mocap_core::topology::COCO_WHOLEBODY,
        }
    }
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
    layout: Layout,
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
        Ok(Coco {
            store,
            records,
            layout: options.layout,
        })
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
            keypoint_topology: Some(self.layout.topology()),
        })
    }

    fn keypoint_topologies(&self) -> Vec<&'static str> {
        // What this file *has*, not what its layout could describe: a detection-only COCO
        // (`instances_*.json`) carries no `keypoints` field at all, so every row is empty and
        // the samples come out with no landmarks. Declaring `coco17` for such a file would
        // refuse a perfectly collatable detection-plus-landmark `Combined` — the arrangement
        // the pipeline test builds — so the declaration is taken from the records, which are
        // already in memory after `open`.
        if self
            .records
            .iter()
            .any(|r| r.keypoints.iter().any(|k| !k.is_empty()))
        {
            vec![self.layout.topology()]
        } else {
            Vec::new()
        }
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

    // --- WholeBody fixtures ---------------------------------------------------------------
    //
    // One person standing in a 256x256 image, with the geometry a real file would have: the
    // face and hand points inside the boxes that describe them and the foot points at the
    // ankles. The mis-ordered fixtures below are this one with slices moved about, which is
    // what a wrongly converted corpus looks like.

    /// The instance box, `x y w h`: x 50..150, y 20..240.
    const PERSON_BOX: [f32; 4] = [50.0, 20.0, 100.0, 220.0];
    /// 17 body points in COCO order, ending with the two ankles at indices 15 and 16.
    const BODY: [[f32; 2]; 17] = [
        [100.0, 40.0],  // nose
        [105.0, 35.0],  // left eye
        [95.0, 35.0],   // right eye
        [112.0, 38.0],  // left ear
        [88.0, 38.0],   // right ear
        [120.0, 70.0],  // left shoulder
        [80.0, 70.0],   // right shoulder
        [128.0, 110.0], // left elbow
        [72.0, 110.0],  // right elbow
        [132.0, 145.0], // left wrist
        [68.0, 145.0],  // right wrist
        [115.0, 140.0], // left hip
        [85.0, 140.0],  // right hip
        [118.0, 190.0], // left knee
        [82.0, 190.0],  // right knee
        [120.0, 235.0], // left ankle
        [80.0, 235.0],  // right ankle
    ];
    /// 6 foot points: left big toe, small toe, heel, then the same on the right.
    const FOOT: [[f32; 2]; 6] = [
        [126.0, 242.0],
        [116.0, 243.0],
        [120.0, 239.0],
        [74.0, 242.0],
        [84.0, 243.0],
        [80.0, 239.0],
    ];
    const FACE_BOX: [f32; 4] = [86.0, 28.0, 28.0, 22.0];
    const LEFTHAND_BOX: [f32; 4] = [128.0, 143.0, 12.0, 14.0];
    const RIGHTHAND_BOX: [f32; 4] = [60.0, 143.0, 12.0, 14.0];

    /// `n` points spread over `bbox` (`x y w h`), so a slice sits inside the box that claims it.
    fn inside(bbox: [f32; 4], n: usize) -> Vec<[f32; 2]> {
        (0..n)
            .map(|i| {
                let t = i as f32 / (n.max(2) - 1) as f32;
                let u = ((i * 3) % n) as f32 / (n.max(2) - 1) as f32;
                [bbox[0] + bbox[2] * t, bbox[1] + bbox[3] * u]
            })
            .collect()
    }

    fn triplets(points: &[[f32; 2]], v: i32) -> String {
        points
            .iter()
            .map(|p| format!("{},{},{v}", p[0], p[1]))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Every slice and flag of one whole-body annotation, so a test can move one and leave the
    /// rest plausible. Each `(points, visibility)` pair is written out as COCO triplets.
    struct Wb {
        body: (Vec<[f32; 2]>, i32),
        foot: (Vec<[f32; 2]>, i32),
        face: (Vec<[f32; 2]>, i32),
        lefthand: (Vec<[f32; 2]>, i32),
        righthand: (Vec<[f32; 2]>, i32),
        face_box: [f32; 4],
        lefthand_box: [f32; 4],
        righthand_box: [f32; 4],
        valid: [bool; 3],
    }

    impl Wb {
        /// The plausible file: all slices where they belong. `righthand_valid` is false and the
        /// right hand's points are unlabelled, as a real annotation's often are.
        fn plausible() -> Wb {
            Wb {
                body: (BODY.to_vec(), 2),
                foot: (FOOT.to_vec(), 2),
                face: (inside(FACE_BOX, 68), 1),
                lefthand: (inside(LEFTHAND_BOX, 21), 2),
                righthand: (inside(RIGHTHAND_BOX, 21), 0),
                face_box: FACE_BOX,
                lefthand_box: LEFTHAND_BOX,
                righthand_box: RIGHTHAND_BOX,
                valid: [true, true, false],
            }
        }

        /// The same file with every sub-box valid and both hands labelled, which is what makes
        /// a left/right swap detectable at all.
        fn both_hands_valid() -> Wb {
            Wb {
                righthand: (inside(RIGHTHAND_BOX, 21), 2),
                valid: [true, true, true],
                ..Wb::plausible()
            }
        }

        fn json(&self) -> String {
            let b = |v: [f32; 4]| format!("[{},{},{},{}]", v[0], v[1], v[2], v[3]);
            format!(
                r#"{{
                  "images": [{{"id": 1, "file_name": "a.jpg", "width": 256, "height": 256}}],
                  "annotations": [{{
                    "id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0, "bbox": {},
                    "num_keypoints": 17,
                    "keypoints": [{}], "foot_kpts": [{}], "face_kpts": [{}],
                    "lefthand_kpts": [{}], "righthand_kpts": [{}],
                    "face_box": {}, "lefthand_box": {}, "righthand_box": {},
                    "face_valid": {}, "lefthand_valid": {}, "righthand_valid": {}
                  }}],
                  "categories": [{{"id": 1, "name": "person"}}]
                }}"#,
                b(PERSON_BOX),
                triplets(&self.body.0, self.body.1),
                triplets(&self.foot.0, self.foot.1),
                triplets(&self.face.0, self.face.1),
                triplets(&self.lefthand.0, self.lefthand.1),
                triplets(&self.righthand.0, self.righthand.1),
                b(self.face_box),
                b(self.lefthand_box),
                b(self.righthand_box),
                self.valid[0],
                self.valid[1],
                self.valid[2],
            )
        }

        /// Parse and read the 133 points, which is where the layout guard runs.
        fn read(&self) -> Result<Vec<Keypoint>, DataError> {
            Annotations::parse(&self.json())?.instances[0].wholebody_keypoints()
        }
    }

    fn wholebody_json() -> String {
        Wb::plausible().json()
    }

    /// The declaration has to be a partition of the 133 points, and the argument that the
    /// length check pins four of the five slices depends on only the hands sharing a length.
    #[test]
    fn the_declared_layout_is_a_partition_of_the_133_points() {
        let mut offset = 0;
        for slice in &WHOLEBODY_LAYOUT {
            assert_eq!(slice.offset, offset, "{} is not contiguous", slice.part);
            offset += slice.count;
        }
        assert_eq!(offset, WHOLEBODY_POINTS);
        let equal_lengths: Vec<&str> = WHOLEBODY_LAYOUT
            .iter()
            .filter(|a| {
                WHOLEBODY_LAYOUT
                    .iter()
                    .any(|b| b.part != a.part && b.count == a.count)
            })
            .map(|s| s.part)
            .collect();
        assert_eq!(
            equal_lengths,
            vec!["lefthand", "righthand"],
            "the length check pins every slice but the two hands; if that changes, the \
             containment check is carrying more weight than its docs claim"
        );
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
        // … and the offsets the layout declares are the ones the concatenation uses.
        for slice in &WHOLEBODY_LAYOUT {
            let points = inst.slice_points(slice).unwrap();
            assert_eq!(all[slice.offset], points[0], "{} offset", slice.part);
        }
    }

    #[test]
    fn wholebody_subboxes_are_gated_on_their_valid_flag() {
        let a = Annotations::parse(&wholebody_json()).unwrap();
        let inst = &a.instances[0];
        assert_eq!(
            inst.part_boxes["face_box"],
            BBox::from_xywh(FACE_BOX[0], FACE_BOX[1], FACE_BOX[2], FACE_BOX[3])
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

    /// The swap the length check cannot see: the two hands are both 21 points, so only the
    /// boxes tell them apart. The refusal must name the slice, the box and the overshoot.
    #[test]
    fn mis_ordered_wholebody_hands_are_refused_by_name() {
        let good = Wb::both_hands_valid();
        good.read().expect("the plausible file must still read");
        let swapped = Wb {
            lefthand: good.righthand.clone(),
            righthand: good.lefthand.clone(),
            ..Wb::both_hands_valid()
        };
        let Err(e) = swapped.read() else {
            panic!("a file with the hands swapped must be refused");
        };
        let m = e.to_string();
        assert!(m.contains("lefthand"), "names the slice: {m}");
        assert!(m.contains("lefthand_box"), "names the box: {m}");
        assert!(m.contains("21 of 21"), "counts the points outside: {m}");
        assert!(m.contains("px outside the box"), "measures it: {m}");
        assert!(m.contains("WHOLEBODY_LAYOUT"), "names the declaration: {m}");
    }

    /// A conversion that filled `face_kpts` with 68 points taken from the whole body, which is
    /// the shape of a tool that wrote the slices at the wrong offsets.
    #[test]
    fn a_face_slice_that_is_not_the_face_is_refused_by_name() {
        let wrong = Wb {
            face: (inside(PERSON_BOX, 68), 2),
            ..Wb::plausible()
        };
        let Err(e) = wrong.read() else {
            panic!("68 body-spread points in `face_kpts` must be refused");
        };
        let m = e.to_string();
        assert!(
            m.contains("the face slice disagrees with `face_box`"),
            "{m}"
        );
        assert!(m.contains("`face_kpts`["), "names the worst point: {m}");
    }

    /// The feet carry no box, so they are checked against the body's ankles. Head-height foot
    /// points — a slice written at the wrong offset — must be refused.
    #[test]
    fn foot_points_far_from_the_ankles_are_refused_by_name() {
        let wrong = Wb {
            foot: (BODY[..6].to_vec(), 2),
            ..Wb::plausible()
        };
        let Err(e) = wrong.read() else {
            panic!("foot points at head height must be refused");
        };
        let m = e.to_string();
        assert!(
            m.contains("the foot slice disagrees with the body slice"),
            "{m}"
        );
        assert!(m.contains("the ankle it belongs to"), "{m}");
        assert!(m.contains("diagonal"), "measures the allowance: {m}");
    }

    /// The same check is the only one that touches the body slice's own order: rotate the body
    /// and the ankles are no longer at 15 and 16.
    #[test]
    fn a_rotated_body_slice_is_refused_through_the_ankle_check() {
        let mut body = BODY.to_vec();
        body.rotate_left(1);
        let wrong = Wb {
            body: (body, 2),
            ..Wb::plausible()
        };
        let Err(e) = wrong.read() else {
            panic!("a body slice whose ankles have moved must be refused");
        };
        assert!(e.to_string().contains("`foot_kpts`["), "{e}");
    }

    /// The limits, asserted so they cannot quietly stop being true. Both of these files are
    /// wrong and both are accepted: the guard tests the data against the boxes the format
    /// carries, and these two keep every box relationship intact.
    #[test]
    fn the_layout_guard_cannot_catch_a_swap_that_preserves_the_boxes() {
        // Hands swapped *with* their boxes: every point is still inside the box next to it.
        let good = Wb::both_hands_valid();
        let boxes_too = Wb {
            lefthand: good.righthand.clone(),
            righthand: good.lefthand.clone(),
            lefthand_box: RIGHTHAND_BOX,
            righthand_box: LEFTHAND_BOX,
            ..Wb::both_hands_valid()
        };
        assert!(
            boxes_too.read().is_ok(),
            "undetectable here: a reordering consistent with the boxes"
        );

        // A permutation inside a slice stays inside the same box.
        let mut face = inside(FACE_BOX, 68);
        face.reverse();
        let shuffled = Wb {
            face: (face, 1),
            ..Wb::plausible()
        };
        assert!(
            shuffled.read().is_ok(),
            "undetectable here: only slice boundaries are checked, never the order inside one"
        );

        // And with `righthand_valid` clear there is no box to check the right hand against.
        let unchecked = Wb {
            righthand: (inside(LEFTHAND_BOX, 21), 2),
            ..Wb::plausible()
        };
        assert!(
            unchecked.read().is_ok(),
            "undetectable here: no valid box, no containment check"
        );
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
