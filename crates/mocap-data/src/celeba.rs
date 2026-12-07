//! CelebA reader (face box, five landmarks, forty binary attributes).
//!
//! CelebA ships one annotation list per kind, all in the same shape: a count line, a header
//! line of column names, then one row per image starting with the file name. Column counts
//! differ per file, so each list is parsed generically by [`List::parse`] and then validated:
//!
//! | file | columns after the name | values |
//! |---|---|---|
//! | `list_bbox_celeba.txt` | `x_1 y_1 width height` | pixels, `x y w h` |
//! | `list_landmarks_celeba.txt` | 10 | `lefteye_x lefteye_y … rightmouth_y`, pixels |
//! | `list_attr_celeba.txt` | 40 | `-1` (absent) or `1` (present) |
//!
//! The header of `list_bbox_celeba.txt` includes the `image_id` column while the other two
//! leave it out; both are accepted. Landmarks carry no visibility flag, so all five are
//! [`Visibility::Visible`].
//!
//! **Column names are checked, not just counted.** Each list's names are declared —
//! [`BBOX_COLUMNS`], [`LANDMARK_COLUMNS`], [`ATTRIBUTE_NAMES`] — and a header with the right
//! number of wrong names is refused naming the position and both names. The names are taken
//! from the published headers and have themselves never been compared against a real file; if
//! a real file disagrees, the refusal says exactly where.
//!
//! **The coordinate frame is declared and checked.** CelebA ships two image sets, and this
//! reader reads only one: [`COORDINATES`] is [`Coordinates::Unaligned`]. The aligned lists are
//! refused by name ([`ALIGNED_LIST_FILES`]), and the landmarks are checked to lie inside the
//! box the box list gives for the same image, which is what catches a list in another frame
//! (aligned, normalised, or from a different crop). See [`LANDMARK_SLACK`] for the margin and
//! for what the check cannot catch.
//!
//! Only the box list is required. If a landmark or attribute list is given it must cover every
//! image in the box list — a missing row is an error rather than a silently empty annotation.
//!
//! **Verified against hand-written fixtures only**: no CelebA corpus is available here.

use crate::sample::decode_rgb;
use crate::{BBox, DataError, Dataset, Keypoint, ObjectStore, Sample, Visibility};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// The five landmarks, in file order.
pub const LANDMARK_NAMES: [&str; 5] = ["lefteye", "righteye", "nose", "leftmouth", "rightmouth"];

/// The point order [`LANDMARK_NAMES`] is **declared** to be in, which is what a horizontal
/// flip permutes by (`mocap_core::flip::CELEBA_5`, derived from the same names).
pub const TOPOLOGY: &str = mocap_core::flip::CELEBA_5;

/// The header of `list_bbox_celeba.txt` after the `image_id` column.
pub const BBOX_COLUMNS: [&str; 4] = ["x_1", "y_1", "width", "height"];

/// The header of `list_landmarks_celeba.txt`: [`LANDMARK_NAMES`] with an `_x`/`_y` suffix.
pub const LANDMARK_COLUMNS: [&str; 10] = [
    "lefteye_x",
    "lefteye_y",
    "righteye_x",
    "righteye_y",
    "nose_x",
    "nose_y",
    "leftmouth_x",
    "leftmouth_y",
    "rightmouth_x",
    "rightmouth_y",
];

/// The header of `list_attr_celeba.txt`: the forty attributes, in file order.
pub const ATTRIBUTE_NAMES: [&str; 40] = [
    "5_o_Clock_Shadow",
    "Arched_Eyebrows",
    "Attractive",
    "Bags_Under_Eyes",
    "Bald",
    "Bangs",
    "Big_Lips",
    "Big_Nose",
    "Black_Hair",
    "Blond_Hair",
    "Blurry",
    "Brown_Hair",
    "Bushy_Eyebrows",
    "Chubby",
    "Double_Chin",
    "Eyeglasses",
    "Goatee",
    "Gray_Hair",
    "Heavy_Makeup",
    "High_Cheekbones",
    "Male",
    "Mouth_Slightly_Open",
    "Mustache",
    "Narrow_Eyes",
    "No_Beard",
    "Oval_Face",
    "Pale_Skin",
    "Pointy_Nose",
    "Receding_Hairline",
    "Rosy_Cheeks",
    "Sideburns",
    "Smiling",
    "Straight_Hair",
    "Wavy_Hair",
    "Wearing_Earrings",
    "Wearing_Hat",
    "Wearing_Lipstick",
    "Wearing_Necklace",
    "Wearing_Necktie",
    "Young",
];

/// Columns in `list_attr_celeba.txt` after the file name.
pub const ATTRIBUTE_COLUMNS: usize = ATTRIBUTE_NAMES.len();

/// The column every list may prefix its header with; only the box list actually does.
const IMAGE_ID_COLUMN: &str = "image_id";

/// Which of CelebA's two coordinate frames a list is in. The frames differ by a per-image crop
/// and warp, so reading one as the other is silent, uniform, plausible-looking error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coordinates {
    /// `img_celeba`: the original images, coordinates in original pixels. The box list exists
    /// only in this frame.
    Unaligned,
    /// `img_align_celeba`: every face cropped and warped to a fixed 178x218, with its own
    /// landmark list. Not read here, and not interchangeable with the above.
    Aligned,
}

/// The frame this reader reads, declared rather than assumed. Checked per image by the
/// containment test described at [`LANDMARK_SLACK`].
pub const COORDINATES: Coordinates = Coordinates::Unaligned;

/// The aligned-frame list files, refused by name so that one cannot be read as if it were in
/// [`COORDINATES`].
pub const ALIGNED_LIST_FILES: [&str; 1] = ["list_landmarks_align_celeba.txt"];

/// How far outside the image's face box a landmark may fall, as a fraction of the box's longer
/// side plus 1 px.
///
/// The five landmarks are interior face features, so they sit well inside a face box: in the
/// two real rows this module's fixtures reproduce, their hull spans 0.28–0.45 of the box. A
/// quarter of the longer side is therefore slack, not a measurement of annotation quality.
///
/// **What it cannot catch.** This is a consistency test between two lists, not a reading of
/// either one's frame. An aligned landmark list renamed to the unaligned name still lands
/// *inside* a large unaligned box — aligned coordinates are bounded by 178x218, so for a face
/// box much bigger than that the points fall in its top-left corner and are accepted. The
/// decisive signal there is the file name, which is why [`ALIGNED_LIST_FILES`] is refused
/// outright, and the image size, which this crate does not check.
pub const LANDMARK_SLACK: f32 = 0.25;

fn err(what: &str, line: usize, msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: format!("CelebA {what} (line {})", line + 1),
        msg: msg.into(),
    }
}

/// Check a header line's names against the declaration for that file, allowing the optional
/// leading [`IMAGE_ID_COLUMN`]. A header with the right number of wrong names is refused
/// naming the column position, the name found and the name expected.
fn check_columns(what: &str, found: &[String], expected: &[&str]) -> Result<(), DataError> {
    let named: Vec<&str> = match found.split_first() {
        Some((first, rest)) if first == IMAGE_ID_COLUMN => {
            rest.iter().map(String::as_str).collect()
        }
        _ => found.iter().map(String::as_str).collect(),
    };
    if named.len() != expected.len() {
        return Err(err(
            what,
            1,
            format!(
                "header names {} columns after the file name, expected {}: found {:?}, \
                 expected {:?}",
                named.len(),
                expected.len(),
                named,
                expected
            ),
        ));
    }
    for (i, (got, want)) in named.iter().zip(expected).enumerate() {
        if got != want {
            return Err(err(
                what,
                1,
                format!(
                    "header column {i} after the file name is `{got}`, expected `{want}`; the \
                     whole header must be {expected:?}, optionally prefixed with \
                     `{IMAGE_ID_COLUMN}`"
                ),
            ));
        }
    }
    Ok(())
}

/// One of CelebA's annotation lists, parsed but not yet interpreted.
#[derive(Clone, Debug, PartialEq)]
pub struct List {
    /// The header line's column names, as written (may or may not include `image_id`).
    pub columns: Vec<String>,
    /// `(file name, values)` in file order.
    pub rows: Vec<(String, Vec<String>)>,
}

impl List {
    /// Count line, header line, then `name value…` rows. `what` names the file in errors.
    pub fn parse(text: &str, what: &str) -> Result<List, DataError> {
        let mut lines = text.lines().enumerate();
        let (n, count_line) = lines
            .next()
            .ok_or_else(|| err(what, 0, "file is empty: expected a count line"))?;
        let count: usize = count_line.trim().parse().map_err(|_| {
            err(
                what,
                n,
                format!("`{}` is not a row count", count_line.trim()),
            )
        })?;
        let (n, header) = lines
            .next()
            .ok_or_else(|| err(what, 1, "missing header line"))?;
        let columns: Vec<String> = header.split_whitespace().map(str::to_string).collect();
        if columns.is_empty() {
            return Err(err(what, n, "header line has no columns"));
        }

        let mut rows = Vec::new();
        for (n, line) in lines {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut fields = line.split_whitespace();
            let name = fields
                .next()
                .ok_or_else(|| err(what, n, "row has no file name"))?;
            rows.push((
                name.to_string(),
                fields.map(str::to_string).collect::<Vec<_>>(),
            ));
        }
        if rows.len() != count {
            return Err(err(
                what,
                0,
                format!("count line says {count} rows, found {}", rows.len()),
            ));
        }
        Ok(List { columns, rows })
    }

    /// Every row's values as numbers, requiring exactly `columns` of them.
    fn numbers(&self, what: &str, columns: usize) -> Result<Vec<(String, Vec<f32>)>, DataError> {
        self.rows
            .iter()
            .enumerate()
            .map(|(i, (name, values))| {
                // +2 for the count and header lines.
                let line = i + 2;
                if values.len() != columns {
                    return Err(err(
                        what,
                        line,
                        format!("`{name}` has {} values, expected {columns}", values.len()),
                    ));
                }
                let nums = values
                    .iter()
                    .map(|v| {
                        v.parse::<f32>()
                            .map_err(|_| err(what, line, format!("`{v}` is not a number")))
                            .and_then(|f| {
                                if f.is_finite() {
                                    Ok(f)
                                } else {
                                    Err(err(what, line, format!("`{v}` is not finite")))
                                }
                            })
                    })
                    .collect::<Result<_, _>>()?;
                Ok((name.clone(), nums))
            })
            .collect()
    }
}

/// `list_bbox_celeba.txt`: boxes as `x y w h` in pixels.
pub fn parse_bbox_list(text: &str) -> Result<Vec<(String, BBox)>, DataError> {
    let what = "list_bbox_celeba.txt";
    let list = List::parse(text, what)?;
    check_columns(what, &list.columns, &BBOX_COLUMNS)?;
    list.numbers(what, BBOX_COLUMNS.len())?
        .into_iter()
        .enumerate()
        .map(|(i, (name, v))| {
            if v[2] < 0.0 || v[3] < 0.0 {
                return Err(err(
                    what,
                    i + 2,
                    format!("`{name}` has a negative extent: {}x{}", v[2], v[3]),
                ));
            }
            Ok((name, BBox::from_xywh(v[0], v[1], v[2], v[3])))
        })
        .collect()
}

/// `list_landmarks_celeba.txt`: five landmarks in [`LANDMARK_NAMES`] order.
pub fn parse_landmark_list(text: &str) -> Result<Vec<(String, Vec<Keypoint>)>, DataError> {
    let what = "list_landmarks_celeba.txt";
    let list = List::parse(text, what)?;
    check_columns(what, &list.columns, &LANDMARK_COLUMNS)?;
    Ok(list
        .numbers(what, LANDMARK_COLUMNS.len())?
        .into_iter()
        .map(|(name, v)| {
            let points = v
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| Keypoint::new(p[0], p[1], Visibility::Visible))
                .collect();
            (name, points)
        })
        .collect())
}

/// The attribute list: names, plus one row of flags per image.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttributeTable {
    pub names: Vec<String>,
    /// `(file name, one flag per entry of `names`)`, in file order.
    pub rows: Vec<(String, Vec<bool>)>,
}

/// `list_attr_celeba.txt`: forty `-1`/`1` flags per image.
pub fn parse_attr_list(text: &str) -> Result<AttributeTable, DataError> {
    let what = "list_attr_celeba.txt";
    let list = List::parse(text, what)?;
    check_columns(what, &list.columns, &ATTRIBUTE_NAMES)?;
    let names: Vec<String> = ATTRIBUTE_NAMES.iter().map(|n| (*n).to_string()).collect();
    let rows = list
        .numbers(what, ATTRIBUTE_COLUMNS)?
        .into_iter()
        .enumerate()
        .map(|(i, (name, v))| {
            let flags = v
                .iter()
                .zip(&names)
                .map(|(value, attr)| match *value {
                    -1.0 => Ok(false),
                    1.0 => Ok(true),
                    other => Err(err(
                        what,
                        i + 2,
                        format!("`{name}` attribute `{attr}` is {other}, expected -1 or 1"),
                    )),
                })
                .collect::<Result<_, _>>()?;
            Ok((name, flags))
        })
        .collect::<Result<_, _>>()?;
    Ok(AttributeTable { names, rows })
}

/// Check that one image's landmarks are in the same frame as its box, i.e. [`COORDINATES`].
/// See [`LANDMARK_SLACK`] for the margin and for what this cannot catch.
fn check_landmarks_in_box(name: &str, bbox: BBox, points: &[Keypoint]) -> Result<(), DataError> {
    let side = bbox.width().max(bbox.height());
    let slack = side * LANDMARK_SLACK + 1.0;
    for (i, k) in points.iter().enumerate() {
        let dx = (bbox.x0 - k.x).max(k.x - bbox.x1).max(0.0);
        let dy = (bbox.y0 - k.y).max(k.y - bbox.y1).max(0.0);
        let outside = dx.max(dy);
        if outside > slack {
            let landmark = LANDMARK_NAMES.get(i).copied().unwrap_or("?");
            return Err(DataError::Parse {
                what: "CelebA list_landmarks_celeba.txt".into(),
                msg: format!(
                    "`{name}`: the `{landmark}` landmark at ({}, {}) is {outside} px outside \
                     that image's box from list_bbox_celeba.txt, x {}..{}, y {}..{} (longer \
                     side {side}, allowed slack {slack} px). The two lists are not in the same \
                     coordinate frame; this reader reads {COORDINATES:?} coordinates only, and \
                     the aligned landmark list ({:?}) is a different frame",
                    k.x, k.y, bbox.x0, bbox.x1, bbox.y0, bbox.y1, ALIGNED_LIST_FILES,
                ),
            });
        }
    }
    Ok(())
}

/// One image: a face box, optionally landmarks and attributes.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub key: String,
    pub bbox: BBox,
    pub landmarks: Vec<Keypoint>,
    /// One flag per entry of [`CelebA::attribute_names`], empty if no attribute list was read.
    pub attributes: Vec<bool>,
}

pub struct CelebA {
    store: Arc<dyn ObjectStore>,
    records: Vec<Record>,
    attribute_names: Vec<String>,
}

impl CelebA {
    /// Read the lists under `annotation_dir` and resolve image keys against `image_dir`.
    /// `list_bbox_celeba.txt` is required; the landmark and attribute lists are optional and
    /// are skipped if absent from the store.
    pub fn open(
        store: Arc<dyn ObjectStore>,
        annotation_dir: &str,
        image_dir: &str,
    ) -> Result<CelebA, DataError> {
        let dir = annotation_dir.trim_matches('/');
        let key = |name: &str| {
            if dir.is_empty() {
                name.to_string()
            } else {
                format!("{dir}/{name}")
            }
        };
        let read = |name: &str| -> Result<Option<String>, DataError> {
            let k = key(name);
            match store.get(&k) {
                Ok(bytes) => String::from_utf8(bytes)
                    .map(Some)
                    .map_err(|e| DataError::Parse {
                        what: k,
                        msg: e.to_string(),
                    }),
                Err(DataError::NotFound(_)) => Ok(None),
                Err(e) => Err(e),
            }
        };

        let boxes = read("list_bbox_celeba.txt")?
            .ok_or_else(|| DataError::NotFound(key("list_bbox_celeba.txt")))?;
        let landmarks = read("list_landmarks_celeba.txt")?;
        // A real `Anno/` holds both landmark lists, which is fine. What is not fine is falling
        // back to the aligned one — a different coordinate frame — when the unaligned list is
        // missing, which before this check read as "no landmarks at all".
        if landmarks.is_none() {
            for aligned in ALIGNED_LIST_FILES {
                if read(aligned)?.is_some() {
                    return Err(DataError::Parse {
                        what: key(aligned),
                        msg: format!(
                            "this list is in {:?} coordinates, and this reader reads \
                             {COORDINATES:?} ones; list_landmarks_celeba.txt, which is the \
                             {COORDINATES:?} list, is not in {dir}. Landmarks are not being \
                             silently skipped: convert or fetch the unaligned list",
                            Coordinates::Aligned,
                        ),
                    });
                }
            }
        }
        let attrs = read("list_attr_celeba.txt")?;
        CelebA::from_lists(
            store,
            &boxes,
            landmarks.as_deref(),
            attrs.as_deref(),
            image_dir,
        )
    }

    /// Join already-read list contents. A landmark or attribute list that does not cover every
    /// image in the box list is an error.
    pub fn from_lists(
        store: Arc<dyn ObjectStore>,
        bbox_list: &str,
        landmark_list: Option<&str>,
        attr_list: Option<&str>,
        image_dir: &str,
    ) -> Result<CelebA, DataError> {
        let dir = image_dir.trim_end_matches('/');
        let boxes = parse_bbox_list(bbox_list)?;
        let landmarks: BTreeMap<String, Vec<Keypoint>> = match landmark_list {
            Some(text) => parse_landmark_list(text)?.into_iter().collect(),
            None => BTreeMap::new(),
        };
        let (attribute_names, attrs) = match attr_list {
            Some(text) => {
                let table = parse_attr_list(text)?;
                (table.names, table.rows.into_iter().collect())
            }
            None => (Vec::new(), BTreeMap::new()),
        };

        let mut seen = BTreeSet::new();
        let mut records = Vec::with_capacity(boxes.len());
        for (name, bbox) in boxes {
            if !seen.insert(name.clone()) {
                return Err(DataError::Parse {
                    what: "CelebA list_bbox_celeba.txt".into(),
                    msg: format!("duplicate row for `{name}`"),
                });
            }
            let missing = |what: &str| DataError::Parse {
                what: format!("CelebA {what}"),
                msg: format!("no row for `{name}`, which the box list names"),
            };
            let landmark_points = if landmark_list.is_some() {
                let points = landmarks
                    .get(&name)
                    .cloned()
                    .ok_or_else(|| missing("list_landmarks_celeba.txt"))?;
                check_landmarks_in_box(&name, bbox, &points)?;
                points
            } else {
                Vec::new()
            };
            let attributes = if attr_list.is_some() {
                attrs
                    .get(&name)
                    .cloned()
                    .ok_or_else(|| missing("list_attr_celeba.txt"))?
            } else {
                Vec::new()
            };
            records.push(Record {
                key: if dir.is_empty() {
                    name
                } else {
                    format!("{dir}/{name}")
                },
                bbox,
                landmarks: landmark_points,
                attributes,
            });
        }
        Ok(CelebA {
            store,
            records,
            attribute_names,
        })
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }

    /// Attribute names in `attributes` order (empty if no attribute list was read).
    pub fn attribute_names(&self) -> &[String] {
        &self.attribute_names
    }
}

impl Dataset for CelebA {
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
        for (name, flag) in self.attribute_names.iter().zip(&r.attributes) {
            box_attrs.insert(name.clone(), vec![u8::from(*flag)]);
        }
        Ok(Sample {
            id: r.key.clone(),
            image,
            boxes: vec![r.bbox],
            box_attrs,
            keypoints: if r.landmarks.is_empty() {
                Vec::new()
            } else {
                vec![r.landmarks.clone()]
            },
            keypoint_topology: Some(TOPOLOGY),
        })
    }

    fn keypoint_topologies(&self) -> Vec<&'static str> {
        // Every CelebA record is the same five landmarks.
        vec![TOPOLOGY]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    const BBOX: &str = "\
2
image_id x_1 y_1 width height
000001.jpg    95  71 226 313
000002.jpg    72  94 221 306
";

    const LANDMARKS: &str = "\
2
lefteye_x lefteye_y righteye_x righteye_y nose_x nose_y leftmouth_x leftmouth_y rightmouth_x rightmouth_y
000001.jpg  165  184  244  176  196  249  194  271  266  260
000002.jpg  140  146  215  146  177  195  145  233  216  232
";

    /// The real file names all 40 attributes; the fixture uses those names, with values for
    /// two rows.
    fn attr_fixture() -> String {
        let names: Vec<&str> = ATTRIBUTE_NAMES.to_vec();
        let row = |name: &str, first: i32| {
            let values: Vec<String> = (0..ATTRIBUTE_COLUMNS)
                .map(|i| {
                    if i == 0 {
                        first.to_string()
                    } else if i % 2 == 0 {
                        "1".into()
                    } else {
                        "-1".into()
                    }
                })
                .collect();
            format!("{name} {}", values.join(" "))
        };
        format!(
            "2\n{}\n{}\n{}\n",
            names.join(" "),
            row("000001.jpg", 1),
            row("000002.jpg", -1)
        )
    }

    fn png(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([4, 5, 6]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn bbox_list_is_xywh_in_pixels() {
        let b = parse_bbox_list(BBOX).unwrap();
        assert_eq!(b.len(), 2);
        assert_eq!(b[0].0, "000001.jpg");
        assert_eq!(b[0].1, BBox::from_xywh(95.0, 71.0, 226.0, 313.0));
        assert_eq!(b[0].1.x1, 321.0);
    }

    #[test]
    fn landmark_list_gives_five_visible_points() {
        let l = parse_landmark_list(LANDMARKS).unwrap();
        assert_eq!(l[0].1.len(), LANDMARK_NAMES.len());
        assert_eq!(l[0].1[0], Keypoint::new(165.0, 184.0, Visibility::Visible));
        assert_eq!(l[0].1[4], Keypoint::new(266.0, 260.0, Visibility::Visible));
    }

    #[test]
    fn attribute_list_maps_minus_one_and_one_to_flags() {
        let t = parse_attr_list(&attr_fixture()).unwrap();
        assert_eq!(t.names.len(), ATTRIBUTE_COLUMNS);
        assert_eq!(t.names[0], "5_o_Clock_Shadow");
        assert_eq!(t.names[39], "Young");
        assert!(t.rows[0].1[0]);
        assert!(!t.rows[1].1[0]);
        assert!(!t.rows[0].1[1]);
        assert!(t.rows[0].1[2]);
    }

    #[test]
    fn malformed_lists_error_rather_than_panic() {
        // count line disagrees with the number of rows
        let e = parse_bbox_list(&BBOX.replacen("2\n", "5\n", 1)).unwrap_err();
        assert!(e.to_string().contains("says 5 rows"), "{e}");
        // no count line, or a non-numeric one
        assert!(parse_bbox_list("").is_err());
        assert!(parse_bbox_list("lots\nimage_id x\n").is_err());
        // header missing
        assert!(parse_bbox_list("0\n").is_err());
        // wrong number of values in a row (truncated line)
        assert!(parse_bbox_list("1\nimage_id x_1 y_1 width height\na.jpg 1 2 3\n").is_err());
        // non-numeric value
        assert!(parse_bbox_list("1\nimage_id x_1 y_1 width height\na.jpg 1 2 x 4\n").is_err());
        // negative extent
        assert!(parse_bbox_list("1\nimage_id x_1 y_1 width height\na.jpg 1 2 -3 4\n").is_err());
        // landmark row with 9 instead of 10 values
        assert!(parse_landmark_list(&LANDMARKS.replacen("  266  260", "  266", 1)).is_err());
        // attribute value outside {-1, 1}
        let bad = attr_fixture().replacen("000001.jpg 1 ", "000001.jpg 0 ", 1);
        let e = parse_attr_list(&bad).unwrap_err();
        assert!(e.to_string().contains("5_o_Clock_Shadow"), "{e}");
        // header with the wrong number of attribute names
        assert!(parse_attr_list("1\nOne Two\na.jpg 1 -1\n").is_err());
    }

    #[test]
    fn lists_are_joined_on_the_file_name() {
        let store = Arc::new(MemoryStore::new());
        let ds = CelebA::from_lists(
            store,
            BBOX,
            Some(LANDMARKS),
            Some(&attr_fixture()),
            "img_celeba",
        )
        .unwrap();
        assert_eq!(ds.len(), 2);
        assert_eq!(ds.records()[1].key, "img_celeba/000002.jpg");
        assert_eq!(ds.records()[1].landmarks[0].x, 140.0);
        assert_eq!(ds.records()[1].attributes.len(), ATTRIBUTE_COLUMNS);
        assert_eq!(ds.attribute_names().len(), ATTRIBUTE_COLUMNS);
    }

    #[test]
    fn a_list_not_covering_every_image_is_rejected() {
        // The first row of `LANDMARKS`, so the only thing wrong with this list is the row it
        // does not have.
        let short = "1\nlefteye_x lefteye_y righteye_x righteye_y nose_x nose_y leftmouth_x leftmouth_y rightmouth_x rightmouth_y\n000001.jpg  165  184  244  176  196  249  194  271  266  260\n";
        let Err(e) = CelebA::from_lists(Arc::new(MemoryStore::new()), BBOX, Some(short), None, "i")
        else {
            panic!("a landmark list missing an image must be rejected");
        };
        assert!(e.to_string().contains("000002.jpg"), "{e}");
    }

    #[test]
    fn the_box_list_alone_is_enough() {
        let ds = CelebA::from_lists(Arc::new(MemoryStore::new()), BBOX, None, None, "i").unwrap();
        assert_eq!(ds.len(), 2);
        assert!(ds.records()[0].landmarks.is_empty());
        assert!(ds.attribute_names().is_empty());
    }

    #[test]
    fn opens_from_store_and_loads_samples() {
        let store = Arc::new(MemoryStore::new());
        store
            .put("celeba/Anno/list_bbox_celeba.txt", BBOX.as_bytes())
            .unwrap();
        store
            .put(
                "celeba/Anno/list_landmarks_celeba.txt",
                LANDMARKS.as_bytes(),
            )
            .unwrap();
        store
            .put(
                "celeba/Anno/list_attr_celeba.txt",
                attr_fixture().as_bytes(),
            )
            .unwrap();
        store
            .put("celeba/img_celeba/000001.jpg", &png(10, 20))
            .unwrap();

        let ds = CelebA::open(store, "celeba/Anno", "celeba/img_celeba").unwrap();
        assert_eq!(ds.len(), 2);
        let s = ds.get(0).unwrap();
        assert_eq!((s.image.width, s.image.height), (10, 20));
        assert_eq!(s.boxes, vec![BBox::from_xywh(95.0, 71.0, 226.0, 313.0)]);
        assert_eq!(s.keypoints[0].len(), 5);
        assert_eq!(s.box_attrs["5_o_Clock_Shadow"], vec![1]);
        assert_eq!(s.box_attrs["Arched_Eyebrows"], vec![0]);
        assert!(matches!(ds.get(1), Err(DataError::NotFound(_))));
    }

    /// Each list with the right number of *wrong* column names: a plausible file — another
    /// face corpus's lists, or a conversion that renamed the columns — that must be refused by
    /// name rather than read as CelebA.
    #[test]
    fn a_header_with_the_right_count_and_wrong_names_is_refused_by_name() {
        // `x y w h` instead of `x_1 y_1 width height`: four columns, four numbers, all valid.
        let e = parse_bbox_list(&BBOX.replacen("x_1 y_1 width height", "x y w h", 1)).unwrap_err();
        let m = e.to_string();
        assert!(m.contains("list_bbox_celeba.txt"), "names the file: {m}");
        assert!(
            m.contains("is `x`, expected `x_1`"),
            "names both names: {m}"
        );
        assert!(m.contains("column 0"), "names the position: {m}");

        // Ten landmark columns in the other eye order — the mistake that silently mirrors
        // every face.
        let swapped = LANDMARKS.replacen(
            "lefteye_x lefteye_y righteye_x righteye_y",
            "righteye_x righteye_y lefteye_x lefteye_y",
            1,
        );
        let e = parse_landmark_list(&swapped).unwrap_err();
        assert!(
            e.to_string()
                .contains("is `righteye_x`, expected `lefteye_x`"),
            "{e}"
        );

        // Forty attribute columns, one renamed.
        let e = parse_attr_list(&attr_fixture().replacen("Eyeglasses", "Glasses", 1)).unwrap_err();
        let m = e.to_string();
        assert!(m.contains("is `Glasses`, expected `Eyeglasses`"), "{m}");
        assert!(m.contains("column 15"), "names the position: {m}");

        // `image_id` is only optional in front: anywhere else it is a fifth column.
        let e = parse_bbox_list(&BBOX.replacen(
            "image_id x_1 y_1 width height",
            "x_1 y_1 width height image_id",
            1,
        ))
        .unwrap_err();
        assert!(e.to_string().contains("names 5 columns"), "{e}");
    }

    /// `image_id` is optional on every list, which is what makes the count check too weak on
    /// its own: both spellings must still be accepted.
    #[test]
    fn the_optional_image_id_column_is_accepted_on_every_list() {
        assert_eq!(parse_bbox_list(BBOX).unwrap().len(), 2);
        let with_id = LANDMARKS.replacen("lefteye_x", "image_id lefteye_x", 1);
        assert_eq!(parse_landmark_list(&with_id).unwrap().len(), 2);
        let with_id = attr_fixture().replacen("5_o_Clock_Shadow", "image_id 5_o_Clock_Shadow", 1);
        assert_eq!(parse_attr_list(&with_id).unwrap().names.len(), 40);
    }

    /// A landmark list that is not in [`COORDINATES`]: normalised to `[0, 1]`, as several
    /// conversions store landmarks. The refusal must name the file, the image, the landmark and
    /// the measured distance.
    #[test]
    fn a_landmark_list_in_another_coordinate_frame_is_refused_by_name() {
        let normalised = "\
2
lefteye_x lefteye_y righteye_x righteye_y nose_x nose_y leftmouth_x leftmouth_y rightmouth_x rightmouth_y
000001.jpg 0.31 0.33 0.52 0.31 0.37 0.47 0.36 0.53 0.57 0.50
000002.jpg 0.31 0.33 0.52 0.31 0.37 0.47 0.36 0.53 0.57 0.50
";
        let Err(e) = CelebA::from_lists(
            Arc::new(MemoryStore::new()),
            BBOX,
            Some(normalised),
            None,
            "i",
        ) else {
            panic!("landmarks in another frame must be refused");
        };
        let m = e.to_string();
        assert!(
            m.contains("list_landmarks_celeba.txt"),
            "names the file: {m}"
        );
        assert!(m.contains("`000001.jpg`"), "names the image: {m}");
        assert!(m.contains("`lefteye`"), "names the landmark: {m}");
        assert!(m.contains("px outside"), "measures the disagreement: {m}");
        assert!(m.contains("Unaligned"), "names the frame it reads: {m}");
    }

    /// The limit of the containment check, asserted so it is not mistaken for a frame reader:
    /// aligned coordinates are bounded by 178x218, so against a face box this big they land
    /// *inside* it and are accepted. The file name is what catches this case — see
    /// `the_aligned_list_is_refused_by_name_rather_than_used`.
    #[test]
    fn the_box_check_cannot_catch_aligned_coordinates_inside_a_large_box() {
        // `000001.jpg` and `000002.jpg` as `list_landmarks_align_celeba.txt` has them.
        let aligned = "\
2
lefteye_x lefteye_y righteye_x righteye_y nose_x nose_y leftmouth_x leftmouth_y rightmouth_x rightmouth_y
000001.jpg   69  109  106  113   77  142   73  152  108  154
000002.jpg   69  110  107  112   81  135   70  151  108  153
";
        // The box is x 95..321, y 71..384 with a 313 px longer side, so the slack is 79.25 px
        // and the worst point (lefteye at x = 69) is 26 px outside: accepted.
        let ds = CelebA::from_lists(Arc::new(MemoryStore::new()), BBOX, Some(aligned), None, "i")
            .expect("undetectable here: aligned points inside an unaligned box");
        assert_eq!(ds.records()[0].landmarks[0].x, 69.0);
    }

    /// Falling back to the aligned list when the unaligned one is absent would be a silent
    /// change of frame, so it is a refusal naming the file. A directory holding both lists —
    /// which the real `Anno/` does — is fine.
    #[test]
    fn the_aligned_list_is_refused_by_name_rather_than_used() {
        let store = Arc::new(MemoryStore::new());
        store
            .put("celeba/Anno/list_bbox_celeba.txt", BBOX.as_bytes())
            .unwrap();
        store
            .put(
                "celeba/Anno/list_landmarks_align_celeba.txt",
                LANDMARKS.as_bytes(),
            )
            .unwrap();
        let Err(e) = CelebA::open(store.clone(), "celeba/Anno", "celeba/img_celeba") else {
            panic!("the aligned list must not stand in for the unaligned one");
        };
        let m = e.to_string();
        assert!(
            m.contains("celeba/Anno/list_landmarks_align_celeba.txt"),
            "names the file: {m}"
        );
        assert!(m.contains("Aligned"), "names the frame: {m}");

        // With the unaligned list present as well, both files are fine.
        store
            .put(
                "celeba/Anno/list_landmarks_celeba.txt",
                LANDMARKS.as_bytes(),
            )
            .unwrap();
        let ds = CelebA::open(store, "celeba/Anno", "celeba/img_celeba").unwrap();
        assert_eq!(ds.len(), 2);
    }

    #[test]
    fn a_missing_box_list_is_a_not_found_error() {
        let store = Arc::new(MemoryStore::new());
        assert!(matches!(
            CelebA::open(store, "celeba/Anno", "img"),
            Err(DataError::NotFound(_))
        ));
    }
}
