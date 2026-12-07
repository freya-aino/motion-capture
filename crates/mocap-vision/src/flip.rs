//! Keypoint left/right flip index maps: a re-export of [`mocap_core::flip`], plus the part of
//! the surface that is about *this* crate's output contracts (SPEC.md "Keypoint flip maps").
//!
//! The maps themselves, their derivation, their declared block tables and all of their
//! properties live in `mocap-core`, beside the name lists they are derived from: `mocap-data`
//! is where `DATA-3`'s keypoint-aware preprocessing consumes them, `mocap-data` is a *neutral*
//! crate, and `tools/check_deps.py` forbids a neutral crate from depending on an extraction
//! crate such as this one. What stays here is what `mocap-core` cannot express:
//!
//! - [`flip_map_for`], which keys a map by an [`OutputSet`] rather than by a topology id, so
//!   that "every topology a head emits can be flipped" is checkable against `OutputSet::ALL`.
//!
//! The cross-check of `mocap-core`'s declared `wflw98`/`mpii16`/`celeba5` name lists against
//! the readers they came from used to live here too, because this crate could name both sides.
//! It is now `mocap_data::reader_topology_tests`, where `DATA-3` consumes the maps and where
//! two further assertions can be made that this crate cannot (`VIS-9`); it is not duplicated
//! here.

use crate::outputs::OutputSet;

pub use mocap_core::flip::*;

/// The flip map of what a head emits, for the output sets that are keypoint or weight
/// topologies. `None` for boxes, head pose and gaze, which are not topologies (a box and a
/// gaze pair do flip, but neither is an index permutation over a name list).
pub fn flip_map_for(set: OutputSet) -> Option<&'static FlipMap> {
    flip_map(set.topology_id()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_topology_a_head_emits_has_a_map() {
        // The acceptance criterion, read off `outputs` rather than restated: anything a head
        // declares as a named topology can be flipped.
        for set in OutputSet::ALL {
            match set.topology_id() {
                Some(id) => {
                    let m = flip_map_for(set).unwrap_or_else(|| panic!("{id} has no flip map"));
                    assert_eq!(m.len(), set.width(), "{id}");
                }
                None => assert!(flip_map_for(set).is_none(), "{set:?}"),
            }
        }
    }
}
