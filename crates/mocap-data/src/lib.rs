//! Framework-agnostic data model.
//!
//! Everything here is plain Rust buffers and traits: no tensor library, no DL framework.
//! A training backend only ever sees [`Batch`] / [`TensorF32`], so the framework behind the
//! `TrainBackend` trait in `mocap-train` can be swapped without touching datasets, storage,
//! transforms or the training loop.

pub mod augment;
pub mod batch;
pub mod celeba;
pub mod coco;
pub mod conformance;
pub mod dataset;
pub mod error;
pub mod feature_cache;
mod jsonfield;
pub mod mpii;
pub mod prefetch;
pub mod rng;
pub mod s3;
#[cfg(feature = "s3-http")]
pub mod s3_http;
pub mod sample;
pub mod sigv4;
pub mod split;
pub mod store;
pub mod tensor;
pub mod transform;
pub mod weights;
pub mod wflw;
pub mod wider_face;

pub use batch::{Batch, BatchKeypoints, DataLoader};
pub use dataset::{Combined, Dataset, Subset, one_keypoint_topology};
pub use error::DataError;
pub use feature_cache::FeatureCache;
pub use prefetch::PrefetchLoader;
pub use s3::{Addressing, Credentials, S3Config, S3Store, Signer, Transport};
pub use sample::{BBox, Example, ExampleKeypoints, ImageBuf, Keypoint, Sample, Visibility};
pub use split::Split;
pub use store::{LocalStore, MemoryStore, ObjectStore};
pub use tensor::TensorF32;
pub use weights::WeightMap;

/// The pieces of this crate are built and tested separately; this is the one place that proves
/// they compose into the pipeline the SPEC describes — two readers behind one `Combined`, a
/// stored split, preprocessing, prefetching worker threads, and a feature cache.
#[cfg(test)]
mod pipeline_tests {
    use crate::transform::{Preprocess, Preprocessed};
    use crate::*;
    use std::sync::Arc;

    fn png(w: u32, h: u32, grey: u8) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(w, h, image::Rgb([grey, grey, grey]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Png).unwrap();
        out.into_inner()
    }

    /// A store holding a tiny COCO file, a tiny WFLW list, and the images both name.
    fn store() -> Arc<MemoryStore> {
        let store = Arc::new(MemoryStore::new());
        let coco = r#"{
          "images": [{"id": 1, "file_name": "a.jpg", "width": 20, "height": 10},
                     {"id": 2, "file_name": "b.jpg", "width": 20, "height": 10}],
          "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0, "bbox": [1, 2, 8, 4]},
            {"id": 2, "image_id": 2, "category_id": 1, "iscrowd": 0, "bbox": [0, 0, 5, 5]}],
          "categories": [{"id": 1, "name": "person"}]
        }"#;
        store.put("coco/ann.json", coco.as_bytes()).unwrap();
        store.put("coco/images/a.jpg", &png(20, 10, 60)).unwrap();
        store.put("coco/images/b.jpg", &png(20, 10, 90)).unwrap();

        let mut fields: Vec<String> = (0..wflw::LANDMARKS * 2).map(|i| i.to_string()).collect();
        fields.extend(["0", "0", "6", "6"].map(str::to_string)); // xyxy rectangle
        fields.extend(["0"; 6].map(str::to_string)); // attributes
        fields.push("c.jpg".to_string());
        let line = format!("{}\n", fields.join(" "));
        store
            .put("wflw/annotations/train.txt", line.as_bytes())
            .unwrap();
        store.put("wflw/annotations/validation.txt", b"").unwrap();
        store.put("wflw/images/c.jpg", &png(12, 12, 200)).unwrap();
        store
    }

    #[test]
    fn two_readers_a_stored_split_prefetching_and_a_feature_cache_compose() {
        let store = store();
        let shared: Arc<dyn ObjectStore> = store.clone();

        let coco = coco::Coco::open(
            shared.clone(),
            &["coco/ann.json"],
            "coco/images",
            coco::Options::default(),
        )
        .unwrap();
        let faces = wflw::Wflw::open(shared.clone(), "wflw", 4).unwrap();

        // One dataset over both, despite different image sizes and annotation kinds.
        let combined: Combined<Sample> = Combined::new(vec![Box::new(coco), Box::new(faces)]);
        assert_eq!(combined.len(), 3);

        // Preprocessing brings everything to one tensor shape, so a batch can hold all three.
        let prepared = Arc::new(Preprocessed::new(
            combined,
            Preprocess {
                image_size: (8, 8),
                max_boxes: 2,
            },
        ));

        // A stored split, reloaded, selects the same samples.
        let split = Split::load_or_derive(
            &*shared,
            "splits/s.txt",
            3,
            &[0.67, 0.33],
            5,
            &["train", "val"],
        )
        .unwrap();
        let reloaded = Split::load(&*shared, "splits/s.txt").unwrap();
        assert_eq!(split, reloaded);
        let train = reloaded.subset("train", prepared.as_ref()).unwrap();
        assert_eq!(train.len() + reloaded.part("val").unwrap().len(), 3);

        // Prefetching workers produce exactly what the plain loader does.
        let plain: Vec<_> = DataLoader::new(prepared.as_ref(), 2)
            .epoch(0)
            .map(Result::unwrap)
            .collect();
        let mut loader = PrefetchLoader::new(prepared.clone(), 2);
        loader.num_workers = 3;
        let prefetched: Vec<_> = loader.epoch(0).map(Result::unwrap).collect();
        assert_eq!(prefetched, plain);
        assert_eq!(prefetched[0].images.shape(), &[2, 3, 8, 8]);

        // Keypoints through the whole of it (`DATA-7`): the WFLW sample's 98 landmarks reach
        // the batch, and the two COCO samples — a detection-only file, no landmarks — ride
        // along as unannotated points rather than making the batch unbuildable or costing
        // WFLW its annotation. One of the batches holds the face sample; find it.
        let landmarked = prefetched
            .iter()
            .find(|b| b.ids.iter().any(|id| id.contains("c.jpg")))
            .expect("the WFLW sample is in some batch");
        let kps = landmarked
            .keypoints
            .as_ref()
            .expect("a batch holding the face sample carries its landmarks");
        assert_eq!(kps.topology, wflw::TOPOLOGY);
        assert_eq!(
            kps.points.shape(),
            &[landmarked.len(), 2, wflw::LANDMARKS, 3]
        );
        // And the detection corpus declares no topology, so the loader over both is buildable:
        // the earlier refusal fires on a mix of *landmark* topologies, not on this.
        assert!(DataLoader::checked(prepared.as_ref(), 2).is_ok());

        // Features keyed by the ids the batches carry, cached and read back.
        let cache = FeatureCache::new(shared, "cache", "fake_backbone@8").unwrap();
        for batch in &prefetched {
            for id in &batch.ids {
                let features = cache
                    .get_or_insert_with(id, &[4], || {
                        TensorF32::new(vec![4], vec![id.len() as f32; 4])
                    })
                    .unwrap();
                assert_eq!(features.shape(), &[4]);
            }
        }
        let mut ids = cache.ids().unwrap();
        ids.sort();
        assert_eq!(
            ids,
            vec![
                "coco/images/a.jpg",
                "coco/images/b.jpg",
                "wflw/images/c.jpg"
            ]
        );
        // Second pass: every sample is a hit, so the backbone is not needed at all.
        for batch in &prefetched {
            for id in &batch.ids {
                assert!(cache.get_shaped(id, &[4]).unwrap().is_some());
            }
        }
    }
}

/// What this crate's readers declare about their landmark order, checked against the maps
/// `mocap-core` derives — the two halves of one claim, as `mocap-core`'s SPEC puts it.
///
/// `mocap-core` depends on no other workspace crate, so the name lists for the three
/// topologies it does not register are declared there as copies of what these readers
/// publish; a copy can drift. The cross-check used to live in `mocap_vision::flip`'s tests,
/// which could name both sides, and `CORE-9` recorded that its home is here once this crate
/// consumes the maps — which `DATA-3` is.
#[cfg(test)]
mod reader_topology_tests {
    use crate::{celeba, coco, mpii, wflw};
    use mocap_core::flip::{self, CELEBA_5, MPII_16, WFLW_98, WFLW_98_POINTS};

    #[test]
    fn declared_name_lists_agree_with_these_readers() {
        assert_eq!(flip::declared_names(MPII_16), Some(&mpii::JOINT_NAMES[..]));
        assert_eq!(
            flip::declared_names(CELEBA_5),
            Some(&celeba::LANDMARK_NAMES[..])
        );
        assert_eq!(WFLW_98_POINTS, wflw::LANDMARKS);
    }

    #[test]
    fn every_readers_declared_topology_has_a_map_of_its_own_length() {
        // The one check that connects a reader to the flip it will undergo: the topology it
        // names must exist and must be over exactly as many points as the reader emits.
        for (topology, points) in [
            (wflw::TOPOLOGY, wflw::LANDMARKS),
            (mpii::TOPOLOGY, mpii::JOINTS),
            (celeba::TOPOLOGY, celeba::LANDMARK_NAMES.len()),
            (coco::Layout::Body.topology(), 17),
            (coco::Layout::WholeBody.topology(), coco::WHOLEBODY_POINTS),
        ] {
            let map = flip::flip_map(topology).unwrap_or_else(|| panic!("{topology}: no map"));
            assert_eq!(map.len(), points, "{topology}");
        }
    }

    #[test]
    fn wflws_map_is_not_the_identity_it_would_derive_to() {
        // WFLW's landmarks are bare contour positions, so a name-derived map would be the
        // identity and silently wrong; `mocap-core` declares a block table instead. This
        // reader is the consumer, so it is worth pinning here that what it gets moves points.
        assert!(!flip::flip_map(WFLW_98).expect("wflw98").is_identity());
    }
}
