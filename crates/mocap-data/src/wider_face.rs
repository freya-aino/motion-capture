//! WIDER Face reader (face boxes + per-face attributes) over an [`ObjectStore`].
//!
//! Expected layout under `prefix`:
//! `train/images/<name>.jpg`, `train/train_bbx_gt.txt`, `val/images/…`, `val/val_bbx_gt.txt`.
//!
//! Annotation format, per image: file name line, face-count line, then one line per face
//! `x y w h blur expression illumination invalid occlusion pose`. Images with zero faces still
//! carry one all-zero placeholder line.

use crate::{BBox, DataError, Dataset, ImageBuf, ObjectStore, Sample};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const ATTRIBUTES: [&str; 6] = [
    "blur",
    "expression",
    "illumination",
    "invalid",
    "occlusion",
    "pose",
];

#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    /// Object key of the image.
    pub key: String,
    pub boxes: Vec<BBox>,
    /// One `[u8; 6]` per face, in [`ATTRIBUTES`] order.
    pub attrs: Vec<[u8; 6]>,
}

/// Parse an annotation file. `image_dir` is prepended to each file name to form the image key.
pub fn parse_annotations(text: &str, image_dir: &str) -> Result<Vec<Record>, DataError> {
    let err = |line: usize, msg: String| DataError::Parse {
        what: format!("WIDER Face annotations (line {})", line + 1),
        msg,
    };
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let name = lines[i];
        let count: usize = lines
            .get(i + 1)
            .ok_or_else(|| err(i, "missing face count".into()))?
            .parse()
            .map_err(|_| err(i + 1, "face count is not an integer".into()))?;
        let face_lines = count.max(1); // zero-face images have one placeholder line
        if i + 2 + face_lines > lines.len() {
            return Err(err(
                i,
                format!("expected {face_lines} face line(s) for {name}"),
            ));
        }
        let mut boxes = Vec::new();
        let mut attrs = Vec::new();
        for (k, line) in lines[i + 2..i + 2 + face_lines]
            .iter()
            .enumerate()
            .take(count)
        {
            let nums: Vec<i64> = line
                .split_whitespace()
                .map(|t| t.parse::<i64>())
                .collect::<Result<_, _>>()
                .map_err(|_| err(i + 2 + k, "non-integer field".into()))?;
            if nums.len() < 10 {
                return Err(err(
                    i + 2 + k,
                    format!("expected 10 fields, got {}", nums.len()),
                ));
            }
            boxes.push(BBox::from_xywh(
                nums[0] as f32,
                nums[1] as f32,
                nums[2] as f32,
                nums[3] as f32,
            ));
            let mut a = [0u8; 6];
            for (slot, v) in a.iter_mut().zip(&nums[4..10]) {
                *slot = (*v).clamp(0, 255) as u8;
            }
            attrs.push(a);
        }
        out.push(Record {
            key: format!("{image_dir}/{name}"),
            boxes,
            attrs,
        });
        i += 2 + face_lines;
    }
    Ok(out)
}

pub struct WiderFace {
    store: Arc<dyn ObjectStore>,
    records: Vec<Record>,
}

impl WiderFace {
    /// Load train and val annotations. Images with no faces or more than `max_faces` faces are
    /// skipped, as in the legacy loader.
    pub fn open(
        store: Arc<dyn ObjectStore>,
        prefix: &str,
        max_faces: usize,
    ) -> Result<WiderFace, DataError> {
        let prefix = prefix.trim_matches('/');
        let join = |rel: String| {
            if prefix.is_empty() {
                rel
            } else {
                format!("{prefix}/{rel}")
            }
        };
        let mut records = Vec::new();
        for split in ["train", "val"] {
            let ann_key = join(format!("{split}/{split}_bbx_gt.txt"));
            let text = String::from_utf8(store.get(&ann_key)?).map_err(|e| DataError::Parse {
                what: ann_key.clone(),
                msg: e.to_string(),
            })?;
            records.extend(parse_annotations(&text, &join(format!("{split}/images")))?);
        }
        records.retain(|r| !r.boxes.is_empty() && r.boxes.len() <= max_faces);
        Ok(WiderFace { store, records })
    }

    pub fn from_records(store: Arc<dyn ObjectStore>, records: Vec<Record>) -> WiderFace {
        WiderFace { store, records }
    }

    pub fn records(&self) -> &[Record] {
        &self.records
    }
}

pub fn decode_image(key: &str, bytes: &[u8]) -> Result<ImageBuf, DataError> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| DataError::Decode {
            key: key.into(),
            msg: e.to_string(),
        })?
        .to_rgb8();
    ImageBuf::new(img.width(), img.height(), img.into_raw())
}

impl Dataset for WiderFace {
    type Item = Sample;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Result<Sample, DataError> {
        let r = self.records.get(index).ok_or(DataError::OutOfRange {
            index,
            len: self.records.len(),
        })?;
        let image = decode_image(&r.key, &self.store.get(&r.key)?)?;
        let mut box_attrs = BTreeMap::new();
        for (j, name) in ATTRIBUTES.iter().enumerate() {
            box_attrs.insert((*name).to_string(), r.attrs.iter().map(|a| a[j]).collect());
        }
        Ok(Sample {
            id: r.key.clone(),
            image,
            boxes: r.boxes.clone(),
            box_attrs,
            keypoints: Vec::new(), // WIDER Face annotates boxes only
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemoryStore;

    const ANN: &str = "\
0--Parade/a.jpg
2
449 330 122 149 0 0 0 0 0 0
10 20 30 40 1 1 1 1 2 1
0--Parade/b.jpg
0
0 0 0 0 0 0 0 0 0 0
0--Parade/c.jpg
1
5 5 10 10 0 0 0 0 0 0
";

    #[test]
    fn parses_counts_attributes_and_zero_face_placeholder() {
        let r = parse_annotations(ANN, "d").unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(r[0].key, "d/0--Parade/a.jpg");
        assert_eq!(r[0].boxes[0], BBox::from_xywh(449.0, 330.0, 122.0, 149.0));
        assert_eq!(r[0].attrs[1], [1, 1, 1, 1, 2, 1]);
        assert!(r[1].boxes.is_empty());
        assert_eq!(r[2].boxes.len(), 1);
    }

    #[test]
    fn reports_malformed_input_with_line_numbers() {
        let e = parse_annotations("a.jpg\nx\n", "d").unwrap_err();
        assert!(e.to_string().contains("line 2"), "{e}");
        assert!(parse_annotations("a.jpg\n2\n1 2 3\n", "d").is_err());
        assert!(parse_annotations("a.jpg\n1\n1 2 3\n", "d").is_err());
    }

    fn png_bytes(w: u32, h: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([10, 20, 30]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    #[test]
    fn empty_prefix_gives_keys_without_leading_slash() {
        let store = Arc::new(MemoryStore::new());
        store
            .put("train/train_bbx_gt.txt", b"a.jpg\n1\n1 1 4 4 0 0 0 0 0 0\n")
            .unwrap();
        store.put("val/val_bbx_gt.txt", b"").unwrap();
        let ds = WiderFace::open(store, "", 5).unwrap();
        assert_eq!(ds.records()[0].key, "train/images/a.jpg");
    }

    #[test]
    fn opens_from_store_filters_and_loads_samples() {
        let store = Arc::new(MemoryStore::new());
        store
            .put("w/train/train_bbx_gt.txt", ANN.as_bytes())
            .unwrap();
        store
            .put("w/val/val_bbx_gt.txt", b"v.jpg\n1\n1 1 4 4 0 0 0 0 0 0\n")
            .unwrap();
        store
            .put("w/train/images/0--Parade/a.jpg", &png_bytes(64, 48))
            .unwrap();
        store.put("w/val/images/v.jpg", &png_bytes(8, 8)).unwrap();

        // max_faces = 1 drops `a.jpg` (2 faces) and the zero-face image `b.jpg`.
        let ds = WiderFace::open(store.clone(), "w/", 1).unwrap();
        assert_eq!(ds.len(), 2);
        assert!(matches!(ds.get(0), Err(DataError::NotFound(_)))); // c.jpg was never uploaded

        let ds = WiderFace::open(store, "w", 5).unwrap();
        let s = ds.get(0).unwrap();
        assert_eq!((s.image.width, s.image.height), (64, 48));
        assert_eq!(s.boxes.len(), 2);
        assert_eq!(s.box_attrs["occlusion"], vec![0, 2]);
        assert_eq!(&s.image.data[0..3], &[10, 20, 30]);
    }
}
