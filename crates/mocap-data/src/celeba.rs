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
/// Columns in `list_landmarks_celeba.txt` after the file name.
pub const LANDMARK_COLUMNS: usize = LANDMARK_NAMES.len() * 2;
/// Columns in `list_attr_celeba.txt` after the file name.
pub const ATTRIBUTE_COLUMNS: usize = 40;

fn err(what: &str, line: usize, msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: format!("CelebA {what} (line {})", line + 1),
        msg: msg.into(),
    }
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
    list.numbers(what, 4)?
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
    Ok(list
        .numbers(what, LANDMARK_COLUMNS)?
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
    let names: Vec<String> = list
        .columns
        .iter()
        .filter(|c| c.as_str() != "image_id")
        .cloned()
        .collect();
    if names.len() != ATTRIBUTE_COLUMNS {
        return Err(err(
            what,
            1,
            format!(
                "header names {} attributes, expected {ATTRIBUTE_COLUMNS}",
                names.len()
            ),
        ));
    }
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
                landmarks
                    .get(&name)
                    .cloned()
                    .ok_or_else(|| missing("list_landmarks_celeba.txt"))?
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
        })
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

    /// The real file names all 40 attributes; the fixture keeps them, with values for two rows.
    fn attr_fixture() -> String {
        let names: Vec<String> = (0..ATTRIBUTE_COLUMNS)
            .map(|i| format!("Attr_{i}"))
            .collect();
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
        assert_eq!(t.names[0], "Attr_0");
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
        assert!(e.to_string().contains("Attr_0"), "{e}");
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
        let short = "1\nlefteye_x lefteye_y righteye_x righteye_y nose_x nose_y leftmouth_x leftmouth_y rightmouth_x rightmouth_y\n000001.jpg 1 2 3 4 5 6 7 8 9 10\n";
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
        assert_eq!(s.box_attrs["Attr_0"], vec![1]);
        assert_eq!(s.box_attrs["Attr_1"], vec![0]);
        assert!(matches!(ds.get(1), Err(DataError::NotFound(_))));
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
