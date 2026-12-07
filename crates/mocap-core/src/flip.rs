//! Keypoint left/right **flip index maps**: for each topology, the permutation that takes a
//! point's index to the index of its mirror image (README.md "Keypoint flip maps").
//!
//! A horizontal flip is two separate operations and only one of them is here. Reflecting the
//! *coordinates* (`x -> width - 1 - x`) depends on the image and belongs to whatever does the
//! flipping; relabelling the *points* (a left wrist in a mirrored image is a right wrist)
//! depends only on the point ordering, and that is what this module supplies.
//!
//! # Why the map lives beside the topologies and not beside the dataset
//!
//! A flip map is a function of the *name at each index*, nothing else. Two datasets that both
//! really are, say, `coco17` index their points in the same order by definition, so the only
//! map either of them can have is the same one -- a dataset that needed a different map would
//! be a dataset whose point order is *not* the topology it claims, which is a different
//! topology (and is exactly what `mocap-data`'s `DATA-2` layout guards refuse). So there is
//! nothing per-dataset to store, and a per-dataset table would be N copies of one permutation
//! with N chances to be wrong. See the SPEC for the decision.
//!
//! The maps live *here*, beside the name lists they read, rather than in `mocap-vision` where
//! `VIS-5` first wrote them: `mocap-data` is where `DATA-3`'s keypoint-aware preprocessing
//! consumes them, `mocap-data` is a *neutral* crate, and `tools/check_deps.py` forbids a
//! neutral crate from depending on an extraction crate. `mocap_vision::flip` re-exports this
//! module and keeps only what is about the extraction side's own output sets.
//!
//! This crate names no other workspace crate, so the two name lists below are declared here
//! and pinned against the readers they came from by a test in `mocap_vision::flip`, which may
//! depend on both.
//!
//! # Derived, not typed
//!
//! Every map that *can* be derived is derived, from the topology's own name list, by mirroring
//! the side token in each name and looking the result up ([`mirror_name`]). A point whose name
//! carries no side maps to itself. A hand-typed 133-entry permutation is precisely the table
//! that is silently wrong in one place forever, so none is typed here.
//!
//! Four topologies cannot be derived, and each says so and declares its exception:
//!
//! | Topology | Why derivation fails | What is declared instead |
//! | --- | --- | --- |
//! | `face68` | The 68 iBUG landmarks are named `face_0..face_67`: the index *is* the name, and it carries no side | [`FACE68_BLOCKS`], a block table over the contour layout |
//! | `wflw98` | Same, and WFLW is not a registered [`topology`] at all | [`WFLW98_BLOCKS`] |
//! | `coco_wholebody133` | Its body, foot and hand names carry sides, but points 23..91 are the `face68` block under `face_*` names | Derived by name, then the `face68` map spliced in at the offset of `face_0` |
//! | `hand21` | Nothing in it carries a side -- and that is the right answer, not a gap | The identity, with the reasoning in [`HAND21_IS_IDENTITY`] |
//!
//! # The 21-point hand: two different operations
//!
//! Mirroring a *left hand's* 21 points and *swapping the left and right hands* of a whole body
//! are not the same operation, and both are needed:
//!
//! - In `hand21` the names are anatomical (`thumb_tip`, `index_mcp`) and side-free, because the
//!   topology describes *a* hand, not a particular one. A mirrored left hand is a right hand
//!   with the same joints in the same order, so the index map is the **identity** and the only
//!   thing the flip changes is the coordinates -- plus the sample's own handedness label, which
//!   is not expressible as an index map and is therefore the caller's job. A flipped left-hand
//!   crop is a right-hand crop and must be labelled as one.
//! - In `coco_wholebody133` the two hands are both present as `left_hand_*` and `right_hand_*`,
//!   so the flip really does exchange two 21-point blocks. That falls out of the name
//!   derivation and needs no special case.
//!
//! # Blendshapes
//!
//! `arkit52` is weights, not points, so its map permutes weights and no coordinate is
//! reflected. It derives cleanly from ARKit's `Left`/`Right` suffixes. Note that four of the
//! sided shapes name a *direction* rather than an anatomical side (`jawLeft`/`jawRight`,
//! `mouthLeft`/`mouthRight`): the suffix rule is still correct for them, because mirroring a
//! face turns a leftward jaw shift into a rightward one, and the test pins that it is meant.

use crate::topology;
use std::sync::OnceLock;

/// WFLW's 98 facial landmarks. This crate registers no [`topology`] for them (the reader is
/// `mocap_data::wflw`), so the id and the length are declared here; the test
/// `wflw_length_agrees_with_the_reader` in `mocap_vision::flip` pins them against the reader.
pub const WFLW_98: &str = "wflw98";
/// Points in [`WFLW_98`].
pub const WFLW_98_POINTS: usize = 98;

/// MPII Human Pose's 16 body joints (`mocap_data::mpii::JOINT_NAMES`), likewise unregistered
/// as a [`topology`].
pub const MPII_16: &str = "mpii16";

/// CelebA's five face landmarks (`mocap_data::celeba::LANDMARK_NAMES`), likewise unregistered.
pub const CELEBA_5: &str = "celeba5";

/// `hand21`'s flip map is the identity. This is a declared result, not an unfilled table: see
/// the module docs ("The 21-point hand"). The names in `hand21` are anatomical and side-free,
/// so no index moves, and the handedness of the sample is the caller's to flip.
pub const HAND21_IS_IDENTITY: bool = true;

/// How a name carries its side, as a (left token, right token) rewrite.
///
/// Tried in this order against every name. The repository's name lists use four conventions
/// and all four are here rather than normalised, because the name lists are the published
/// orders of other people's formats and are not ours to rename.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideConvention {
    /// `left_wrist` / `right_wrist` -- COCO, MPII, SMPL-X, COCO-WholeBody.
    PrefixUnderscore,
    /// `clavicle_l` / `clavicle_r` -- the Canonical Rig.
    SuffixUnderscore,
    /// `eyeBlinkLeft` / `eyeBlinkRight` -- ARKit blendshapes.
    SuffixCamel,
    /// `lefteye` / `righteye` -- CelebA, which uses no separator.
    PrefixBare,
}

impl SideConvention {
    /// Every convention, in the order [`mirror_name`] tries them.
    pub const ALL: [SideConvention; 4] = [
        SideConvention::PrefixUnderscore,
        SideConvention::SuffixUnderscore,
        SideConvention::SuffixCamel,
        SideConvention::PrefixBare,
    ];

    /// The (left, right) token pair this convention matches on.
    fn tokens(self) -> (&'static str, &'static str) {
        match self {
            SideConvention::PrefixUnderscore => ("left_", "right_"),
            SideConvention::SuffixUnderscore => ("_l", "_r"),
            SideConvention::SuffixCamel => ("Left", "Right"),
            SideConvention::PrefixBare => ("left", "right"),
        }
    }

    fn is_prefix(self) -> bool {
        matches!(
            self,
            SideConvention::PrefixUnderscore | SideConvention::PrefixBare
        )
    }

    /// `name` with its side token exchanged, if this convention matches it.
    fn mirror(self, name: &str) -> Option<String> {
        let (l, r) = self.tokens();
        for (from, to) in [(l, r), (r, l)] {
            if self.is_prefix() {
                if let Some(rest) = name.strip_prefix(from) {
                    return Some(format!("{to}{rest}"));
                }
            } else if let Some(rest) = name.strip_suffix(from) {
                return Some(format!("{rest}{to}"));
            }
        }
        None
    }
}

/// `name` with its side mirrored, or `None` if it names no side.
///
/// Conventions are tried in [`SideConvention::ALL`] order and the first match wins. Several
/// can match one name (`left_wrist` matches both prefix conventions) but they then agree on
/// the result, which `no_name_is_ambiguous_between_conventions` asserts for every name in
/// every topology here -- a name where they disagreed would be a name this module must not
/// guess at.
pub fn mirror_name(name: &str) -> Option<String> {
    SideConvention::ALL.iter().find_map(|c| c.mirror(name))
}

/// One declared symmetry of an index-ordered landmark contour, for the topologies whose names
/// carry no side. Each variant states *why* the indices move the way they do, which a typed
/// list of pairs would not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Block {
    /// `len` points on the midline, each its own mirror (a nose bridge, a chin).
    Midline { start: usize, len: usize },
    /// One run that mirrors onto *itself* reversed: `start + i <-> start + len - 1 - i`. A
    /// contour traced from one side to the other across the midline (the jaw line, a lip).
    /// An odd `len` leaves its centre point on the midline.
    Palindrome { start: usize, len: usize },
    /// Two runs traced the same way round that exchange **reversed**:
    /// `left + i <-> right + len - 1 - i`. Mirroring reverses the direction of travel, so two
    /// contours both traced (say) outer-to-inner land on each other back to front -- an
    /// eyebrow onto an eyebrow, an eye onto an eye.
    Mirrored {
        left: usize,
        right: usize,
        len: usize,
    },
    /// Two runs that exchange index for index: `left + i <-> right + i`. For runs whose order
    /// is not a direction of travel (the two pupils).
    Paired {
        left: usize,
        right: usize,
        len: usize,
    },
}

impl Block {
    /// The pairs this block declares, as `(a, b)` with `a` and `b` each other's mirror.
    fn pairs(self) -> Vec<(usize, usize)> {
        match self {
            Block::Midline { start, len } => (0..len).map(|i| (start + i, start + i)).collect(),
            Block::Palindrome { start, len } => {
                (0..len).map(|i| (start + i, start + len - 1 - i)).collect()
            }
            Block::Mirrored { left, right, len } => (0..len)
                .flat_map(|i| {
                    let (a, b) = (left + i, right + len - 1 - i);
                    [(a, b), (b, a)]
                })
                .collect(),
            Block::Paired { left, right, len } => (0..len)
                .flat_map(|i| [(left + i, right + i), (right + i, left + i)])
                .collect(),
        }
    }
}

/// What can go wrong building a map. Every variant names the topology and the offending index.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum FlipError {
    #[error(
        "{topology}: `{name}` (index {index}) names a side but `{partner}` is not in the topology"
    )]
    Unpaired {
        topology: String,
        index: usize,
        name: String,
        partner: String,
    },
    #[error(
        "{topology}: the declared blocks claim index {index} as the mirror of both {first} and {second}"
    )]
    BlockConflict {
        topology: String,
        index: usize,
        first: usize,
        second: usize,
    },
    #[error("{topology}: index {index} is covered by no declared block")]
    Uncovered { topology: String, index: usize },
    #[error(
        "{topology}: a declared block reaches index {index}, past the topology's {len} entries"
    )]
    OutOfRange {
        topology: String,
        index: usize,
        len: usize,
    },
}

/// The left/right permutation of one topology: `indices()[i]` is the mirror of point `i`.
///
/// Guaranteed by construction and asserted per map in this module's tests: an involution, a
/// bijection, and the identity on any point with no side.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlipMap {
    id: &'static str,
    to: Vec<usize>,
}

impl FlipMap {
    /// The map derived from a topology's own name list: each sided name maps to the index of
    /// its mirrored name, each side-free name to itself.
    pub fn derive(id: &'static str, names: &[String]) -> Result<FlipMap, FlipError> {
        let mut to = Vec::with_capacity(names.len());
        for (index, name) in names.iter().enumerate() {
            let target =
                match mirror_name(name) {
                    None => index,
                    Some(partner) => names.iter().position(|n| *n == partner).ok_or_else(|| {
                        FlipError::Unpaired {
                            topology: id.to_string(),
                            index,
                            name: name.clone(),
                            partner,
                        }
                    })?,
                };
            to.push(target);
        }
        Ok(FlipMap { id, to })
    }

    /// The map declared by a block table, for a topology whose names carry no side.
    ///
    /// Every index must be claimed by at least one block, and two blocks must not disagree
    /// about where an index goes: a hole or a contradiction is an error, which is what makes a
    /// block table checkable where a typed list of pairs is not.
    pub fn from_blocks(
        id: &'static str,
        len: usize,
        blocks: &[Block],
    ) -> Result<FlipMap, FlipError> {
        let mut to: Vec<Option<usize>> = vec![None; len];
        for block in blocks {
            for (a, b) in block.pairs() {
                for index in [a, b] {
                    if index >= len {
                        return Err(FlipError::OutOfRange {
                            topology: id.to_string(),
                            index,
                            len,
                        });
                    }
                }
                match to[a] {
                    Some(first) if first != b => {
                        return Err(FlipError::BlockConflict {
                            topology: id.to_string(),
                            index: a,
                            first,
                            second: b,
                        });
                    }
                    _ => to[a] = Some(b),
                }
            }
        }
        let mut out = Vec::with_capacity(len);
        for (index, slot) in to.into_iter().enumerate() {
            out.push(slot.ok_or_else(|| FlipError::Uncovered {
                topology: id.to_string(),
                index,
            })?);
        }
        Ok(FlipMap { id, to: out })
    }

    /// This map with `other` spliced in at `offset`, for a topology that embeds another one as
    /// a contiguous block (`coco_wholebody133`'s `face68` block).
    ///
    /// Panics if the block does not fit, which is a declaration error rather than input.
    pub fn with_block_at(mut self, offset: usize, other: &FlipMap) -> FlipMap {
        for (i, &t) in other.to.iter().enumerate() {
            self.to[offset + i] = offset + t;
        }
        self
    }

    /// The topology id this map belongs to.
    pub fn id(&self) -> &'static str {
        self.id
    }

    /// `to[i]`: the index point `i` takes after a horizontal flip.
    pub fn mirror_of(&self, index: usize) -> Option<usize> {
        self.to.get(index).copied()
    }

    /// The whole permutation.
    pub fn indices(&self) -> &[usize] {
        &self.to
    }

    pub fn len(&self) -> usize {
        self.to.len()
    }

    pub fn is_empty(&self) -> bool {
        self.to.is_empty()
    }

    /// Whether no index moves (`hand21`; see the module docs).
    pub fn is_identity(&self) -> bool {
        self.to.iter().enumerate().all(|(i, &t)| i == t)
    }

    /// `values` (one entry per point) reordered into mirrored order, or `None` if `values` is
    /// not the length this map is for. This is the index half of a flip only: a caller holding
    /// coordinates must still reflect them.
    pub fn permute<T: Clone>(&self, values: &[T]) -> Option<Vec<T>> {
        if values.len() != self.to.len() {
            return None;
        }
        Some(self.to.iter().map(|&t| values[t].clone()).collect())
    }
}

/// The 68 iBUG face landmarks, whose names (`face_0..face_67`) carry no side. Declared from
/// the published contour layout: jaw 0..16, eyebrows 17..26, nose bridge 27..30, nose base
/// 31..35, eyes 36..47, outer lip 48..59, inner lip 60..67.
pub const FACE68_BLOCKS: [Block; 10] = [
    // The jaw line is traced ear to ear across the chin, so it mirrors onto itself reversed;
    // 8 is the chin point and stays put.
    Block::Palindrome { start: 0, len: 17 },
    // Eyebrows, each traced inner-to-outer... in opposite directions, hence reversed.
    Block::Mirrored {
        left: 17,
        right: 22,
        len: 5,
    },
    Block::Midline { start: 27, len: 4 },
    Block::Palindrome { start: 31, len: 5 },
    // Each eye is six points: four along the top (outer corner, two upper lid, inner corner)
    // and two along the bottom lid, which the published order lists as separate runs.
    Block::Mirrored {
        left: 36,
        right: 42,
        len: 4,
    },
    Block::Mirrored {
        left: 40,
        right: 46,
        len: 2,
    },
    Block::Palindrome { start: 48, len: 7 },
    Block::Palindrome { start: 55, len: 5 },
    Block::Palindrome { start: 60, len: 5 },
    Block::Palindrome { start: 65, len: 3 },
];

/// WFLW's 98 landmarks, indexed by contour position with no names at all. Declared from the
/// published layout: contour 0..32, eyebrows 33..50, nose bridge 51..54, nose base 55..59,
/// eyes 60..75, outer lip 76..87, inner lip 88..95, pupils 96..97.
pub const WFLW98_BLOCKS: [Block; 12] = [
    // 33 contour points ear to ear; 16 is the chin.
    Block::Palindrome { start: 0, len: 33 },
    // Each eyebrow is nine points: five along the top then four along the bottom.
    Block::Mirrored {
        left: 33,
        right: 42,
        len: 5,
    },
    Block::Mirrored {
        left: 38,
        right: 47,
        len: 4,
    },
    Block::Midline { start: 51, len: 4 },
    Block::Palindrome { start: 55, len: 5 },
    // Each eye is eight points: five round the top then three along the bottom.
    Block::Mirrored {
        left: 60,
        right: 68,
        len: 5,
    },
    Block::Mirrored {
        left: 65,
        right: 73,
        len: 3,
    },
    Block::Palindrome { start: 76, len: 7 },
    Block::Palindrome { start: 83, len: 5 },
    Block::Palindrome { start: 88, len: 5 },
    Block::Palindrome { start: 93, len: 3 },
    // The two pupil centres; a single point each, so there is no direction to reverse.
    Block::Paired {
        left: 96,
        right: 97,
        len: 1,
    },
];

/// MPII's joint order, declared here rather than imported: this crate depends on no other
/// workspace crate, so it cannot name `mocap_data::mpii::JOINT_NAMES` at all. The test
/// `reader_name_lists_agree` in `mocap_vision::flip` -- which may depend on both -- pins the
/// two copies together, so a reader that reordered its joints fails rather than drifting.
pub const MPII16_NAMES: [&str; 16] = [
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

/// CelebA's five landmarks, in file order. Declared here rather than taken from
/// `mocap_data::celeba::LANDMARK_NAMES`, and pinned against it, for the same reason as
/// [`MPII16_NAMES`].
pub const CELEBA5_NAMES: [&str; 5] = ["lefteye", "righteye", "nose", "leftmouth", "rightmouth"];

/// The declared name list of a topology that is not registered in [`topology`], or `None` for
/// one that is (whose names come from there) or one declared by block table.
///
/// `mocap_vision::flip`'s tests read this to check a reader against the list a map was built
/// from, which is the point of declaring the lists in public.
pub fn declared_names(id: &str) -> Option<&'static [&'static str]> {
    match id {
        MPII_16 => Some(&MPII16_NAMES),
        CELEBA_5 => Some(&CELEBA5_NAMES),
        _ => None,
    }
}

fn names_of(id: &str) -> Vec<String> {
    topology::topology(id)
        .expect("mocap-core knows every topology this module names")
        .names
        .clone()
}

fn all() -> &'static [FlipMap] {
    static ALL: OnceLock<Vec<FlipMap>> = OnceLock::new();
    ALL.get_or_init(|| {
        let built = |id: &'static str| {
            FlipMap::derive(id, &names_of(id)).unwrap_or_else(|e| panic!("{id}: {e}"))
        };
        let face68 = FlipMap::from_blocks(topology::FACE_68, 68, &FACE68_BLOCKS)
            .expect("the face68 block table covers all 68 points exactly once");
        // `coco_wholebody133` is derived by name -- which is right for its body, foot and hand
        // points and wrong for its `face_*` block, where a side-free name derives to itself --
        // and then has the face68 map spliced in at the offset of `face_0`. The offset is
        // looked up rather than written as 23 so that a reordering of the concatenation cannot
        // silently misplace 68 points.
        let wholebody = topology::topology(topology::COCO_WHOLEBODY)
            .expect("mocap-core knows coco_wholebody133");
        let face_offset = wholebody
            .index_of("face_0")
            .expect("the whole-body concatenation contains the face68 block");
        vec![
            built(topology::CANONICAL_BODY),
            built(topology::COCO_17),
            built(topology::COCO_WHOLEBODY).with_block_at(face_offset, &face68),
            built(topology::HAND_21),
            built(topology::ARKIT_52),
            face68,
            FlipMap::from_blocks(WFLW_98, WFLW_98_POINTS, &WFLW98_BLOCKS)
                .expect("the wflw98 block table covers all 98 points exactly once"),
            FlipMap::derive(MPII_16, &MPII16_NAMES.map(String::from)).expect("mpii16 names pair"),
            FlipMap::derive(CELEBA_5, &CELEBA5_NAMES.map(String::from))
                .expect("celeba5 names pair"),
        ]
    })
}

/// The flip map of a topology, by id.
pub fn flip_map(id: &str) -> Option<&'static FlipMap> {
    all().iter().find(|m| m.id == id)
}

/// Every topology that has a flip map.
pub fn ids() -> impl Iterator<Item = &'static str> {
    all().iter().map(|m| m.id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Every map, so that the properties below are asserted for all of them and not for a
    /// sample. A new map added to `all()` is covered without touching the tests.
    fn maps() -> &'static [FlipMap] {
        all()
    }

    #[test]
    fn every_map_builds_and_is_registered_once() {
        let ids: Vec<&str> = ids().collect();
        assert_eq!(
            ids.len(),
            ids.iter().collect::<HashSet<_>>().len(),
            "duplicate id in {ids:?}"
        );
        for id in [
            topology::CANONICAL_BODY,
            topology::COCO_17,
            topology::COCO_WHOLEBODY,
            topology::HAND_21,
            topology::ARKIT_52,
            topology::FACE_68,
            WFLW_98,
            MPII_16,
            CELEBA_5,
        ] {
            assert!(flip_map(id).is_some(), "{id}");
        }
        assert_eq!(ids.len(), 9);
        assert!(flip_map("nope").is_none());
    }

    // `every_topology_a_head_emits_has_a_map` is in `mocap_vision::flip`: it walks
    // `OutputSet::ALL`, which is the extraction side's declaration and not this crate's.

    // --- The four properties, for every map. ---

    #[test]
    fn every_map_is_an_involution() {
        for m in maps() {
            for i in 0..m.len() {
                let once = m.mirror_of(i).expect("in range");
                let twice = m.mirror_of(once).expect("in range");
                assert_eq!(twice, i, "{} index {i} -> {once} -> {twice}", m.id);
            }
            assert_eq!(m.mirror_of(m.len()), None, "{}", m.id);
        }
    }

    #[test]
    fn every_map_is_a_permutation() {
        for m in maps() {
            let image: HashSet<usize> = m.indices().iter().copied().collect();
            assert_eq!(image.len(), m.len(), "{} is not injective", m.id);
            assert!(
                image.iter().all(|&i| i < m.len()),
                "{} leaves the index set",
                m.id
            );
        }
    }

    #[test]
    fn a_point_with_no_side_maps_to_itself() {
        // For the named topologies this is checkable from the names. The two that have no
        // names (`face68`, `wflw98`) declare their midline points as `Block::Midline` and are
        // checked below by block instead, as is the `face_*` block inside the whole-body
        // concatenation, whose names are side-free *and* do not map to themselves.
        for m in maps() {
            let Some(names) = named(m.id) else { continue };
            let spliced = block_governed(m.id);
            for (i, name) in names.iter().enumerate() {
                if spliced.contains(&i) {
                    continue;
                }
                if mirror_name(name).is_none() {
                    assert_eq!(m.mirror_of(i), Some(i), "{} `{name}`", m.id);
                }
            }
        }
    }

    /// The index range of a topology whose own names are side-free because another topology's
    /// declared map is spliced in there. Empty for everything but `coco_wholebody133`.
    fn block_governed(id: &str) -> std::ops::Range<usize> {
        if id == topology::COCO_WHOLEBODY {
            let offset = topology::topology(id)
                .expect("wholebody")
                .index_of("face_0")
                .expect("face block");
            offset..offset + 68
        } else {
            0..0
        }
    }

    #[test]
    fn every_named_left_maps_to_the_named_right() {
        let mut checked = 0;
        for m in maps() {
            let Some(names) = named(m.id) else { continue };
            for (i, name) in names.iter().enumerate() {
                let Some(partner) = mirror_name(name) else {
                    continue;
                };
                let j = names
                    .iter()
                    .position(|n| *n == partner)
                    .unwrap_or_else(|| panic!("{} `{name}` has no `{partner}`", m.id));
                assert_eq!(m.mirror_of(i), Some(j), "{} `{name}` -> `{partner}`", m.id);
                assert_ne!(i, j, "{} `{name}` is its own mirror", m.id);
                checked += 1;
            }
        }
        // Guards the loop itself: a bug that made `named` return nothing would otherwise pass.
        assert!(checked >= 180, "only {checked} sided names checked");
    }

    /// The name list a map was derived from, or `None` for the two declared by block table.
    /// `coco_wholebody133` *is* named, but only outside its `face_*` block, so it is checked
    /// by name there and by splice below.
    fn named(id: &str) -> Option<Vec<String>> {
        match id {
            WFLW_98 | topology::FACE_68 => None,
            MPII_16 => Some(MPII16_NAMES.map(String::from).into()),
            CELEBA_5 => Some(CELEBA5_NAMES.map(String::from).into()),
            _ => Some(names_of(id)),
        }
    }

    // --- The declared exceptions. ---

    #[test]
    fn hand21_is_the_identity_and_that_is_the_answer() {
        let h = flip_map(topology::HAND_21).expect("hand21");
        assert!(HAND21_IS_IDENTITY && h.is_identity());
        // Not a gap: no name in hand21 carries a side, because the topology describes *a*
        // hand. Mirroring it moves no joint; it changes the sample's handedness, which no
        // index map can express.
        for name in &names_of(topology::HAND_21) {
            assert_eq!(mirror_name(name), None, "`{name}` looks sided");
        }
        // The other operation -- exchanging the two hands of a whole body -- is a different
        // map on a different topology, and it is not the identity.
        let wb = flip_map(topology::COCO_WHOLEBODY).expect("wholebody");
        let t = topology::topology(topology::COCO_WHOLEBODY).expect("wholebody");
        let (l, r) = (
            t.index_of("left_hand_thumb_tip").expect("left thumb tip"),
            t.index_of("right_hand_thumb_tip").expect("right thumb tip"),
        );
        assert_eq!(wb.mirror_of(l), Some(r));
        assert_eq!(wb.mirror_of(r), Some(l));
        assert!(!wb.is_identity());
    }

    #[test]
    fn face68_is_declared_by_block_because_its_names_carry_no_side() {
        let f = flip_map(topology::FACE_68).expect("face68");
        // Every name derives to itself, which is why derivation is not used here: a derived
        // face68 map would be the identity, and silently wrong for 60 of its 68 points.
        let names = names_of(topology::FACE_68);
        assert!(names.iter().all(|n| mirror_name(n).is_none()));
        assert!(
            FlipMap::derive(topology::FACE_68, &names)
                .expect("side-free names always derive")
                .is_identity()
        );
        assert!(!f.is_identity());
        // Anchors from the published iBUG layout, one per block kind.
        for (a, b) in [
            (0, 16),  // jaw, ear to ear
            (8, 8),   // the chin, on the midline
            (17, 26), // eyebrow outer ends
            (21, 22), // eyebrow inner ends
            (27, 27), // nose bridge, midline
            (33, 33), // nose base centre
            (31, 35), // nostril edges
            (36, 45), // eye outer corners
            (39, 42), // eye inner corners
            (41, 46), // lower lids
            (48, 54), // mouth corners
            (51, 51), // upper lip centre
            (57, 57), // lower lip centre
            (62, 62), // inner upper lip centre
            (66, 66), // inner lower lip centre
        ] {
            assert_eq!(f.mirror_of(a), Some(b), "face68 {a} -> {b}");
        }
        assert_eq!(
            f.indices()
                .iter()
                .enumerate()
                .filter(|(i, t)| i == *t)
                .count(),
            10,
            "the midline: the chin, the 4 bridge points, the nose base centre, and the \
             4 lip centres (outer and inner, upper and lower)"
        );
    }

    #[test]
    fn wflw98_is_declared_by_block_and_has_no_mocap_core_topology() {
        assert!(topology::topology(WFLW_98).is_none(), "see the SPEC");
        let w = flip_map(WFLW_98).expect("wflw98");
        assert_eq!(w.len(), WFLW_98_POINTS);
        for (a, b) in [
            (0, 32),  // contour ends
            (16, 16), // the chin
            (33, 46), // eyebrow outer ends
            (37, 42), // eyebrow inner ends
            (41, 47), // eyebrow lower runs
            (51, 51), // nose bridge, midline
            (55, 59), // nostril edges
            (57, 57), // nose base centre
            (60, 72), // eye outer corners
            (64, 68), // eye inner corners
            (67, 73), // lower lids
            (76, 82), // mouth corners
            (79, 79), // upper lip centre
            (85, 85), // lower lip centre
            (96, 97), // the pupils
        ] {
            assert_eq!(w.mirror_of(a), Some(b), "wflw98 {a} -> {b}");
        }
    }

    #[test]
    fn wholebody_splices_the_face68_block_in_at_the_offset_it_finds() {
        let t = topology::topology(topology::COCO_WHOLEBODY).expect("wholebody");
        let offset = t.index_of("face_0").expect("face block");
        assert_eq!(
            offset, 23,
            "the published concatenation: body 17, foot 6, face 68"
        );
        let wb = flip_map(topology::COCO_WHOLEBODY).expect("wholebody");
        let face = flip_map(topology::FACE_68).expect("face68");
        for i in 0..face.len() {
            assert_eq!(
                wb.mirror_of(offset + i),
                face.mirror_of(i).map(|t| offset + t),
                "face point {i}"
            );
        }
        // And nothing outside the block moved into it, nor the reverse.
        for i in 0..wb.len() {
            let inside = (offset..offset + face.len()).contains(&i);
            let lands_inside = (offset..offset + face.len()).contains(&wb.mirror_of(i).unwrap());
            assert_eq!(inside, lands_inside, "index {i}");
        }
    }

    #[test]
    fn arkit52_direction_shapes_mirror_as_directions() {
        let a = flip_map(topology::ARKIT_52).expect("arkit52");
        let t = topology::topology(topology::ARKIT_52).expect("arkit52");
        let index = |n: &str| t.index_of(n).unwrap_or_else(|| panic!("{n}"));
        // `jawLeft`/`mouthLeft` name a direction, not an anatomical side. The suffix rule is
        // still right: mirroring a face turns a leftward shift into a rightward one.
        for (l, r) in [("jawLeft", "jawRight"), ("mouthLeft", "mouthRight")] {
            assert_eq!(a.mirror_of(index(l)), Some(index(r)), "{l}");
        }
        // The side-free shapes, which are the only ARKit exceptions and are self-mapped.
        for n in [
            "jawForward",
            "jawOpen",
            "mouthClose",
            "mouthFunnel",
            "mouthPucker",
            "mouthRollLower",
            "mouthRollUpper",
            "mouthShrugLower",
            "mouthShrugUpper",
            "browInnerUp",
            "cheekPuff",
            "tongueOut",
        ] {
            let i = index(n);
            assert_eq!(a.mirror_of(i), Some(i), "{n}");
        }
        assert_eq!(
            a.indices()
                .iter()
                .enumerate()
                .filter(|(i, t)| i == *t)
                .count(),
            12,
            "exactly those twelve shapes are side-free"
        );
    }

    #[test]
    fn canonical55_and_coco17_derive_from_their_own_conventions() {
        let c = flip_map(topology::CANONICAL_BODY).expect("canonical55");
        let t = topology::topology(topology::CANONICAL_BODY).expect("canonical55");
        let index = |n: &str| t.index_of(n).unwrap_or_else(|| panic!("{n}"));
        for (l, r) in [
            ("eye_l", "eye_r"),
            ("clavicle_l", "clavicle_r"),
            ("thumb_1_l", "thumb_1_r"),
            ("toe_l", "toe_r"),
        ] {
            assert_eq!(c.mirror_of(index(l)), Some(index(r)), "{l}");
        }
        for n in [
            "pelvis",
            "spine",
            "chest",
            "upper_chest",
            "neck",
            "head",
            "jaw",
        ] {
            assert_eq!(c.mirror_of(index(n)), Some(index(n)), "{n}");
        }
        assert_eq!(
            c.indices()
                .iter()
                .enumerate()
                .filter(|(i, t)| i == *t)
                .count(),
            7,
            "the seven spine-and-jaw bones are the only side-free ones"
        );

        let k = flip_map(topology::COCO_17).expect("coco17");
        // COCO-17's one side-free point is the nose, at index 0, and the rest alternate.
        assert_eq!(k.mirror_of(0), Some(0));
        for i in (1..17).step_by(2) {
            assert_eq!(k.mirror_of(i), Some(i + 1), "coco17 {i}");
        }
    }

    // --- The conventions themselves. ---

    #[test]
    fn no_name_is_ambiguous_between_conventions() {
        // Several conventions may match one name (`left_wrist` matches both prefix rules);
        // they must agree, or this module would be guessing.
        for id in ids() {
            let Some(names) = named(id) else { continue };
            for name in &names {
                let mirrors: HashSet<String> = SideConvention::ALL
                    .iter()
                    .filter_map(|c| c.mirror(name))
                    .collect();
                assert!(mirrors.len() <= 1, "`{name}` in {id}: {mirrors:?}");
            }
        }
    }

    #[test]
    fn each_convention_mirrors_both_ways_and_leaves_side_free_names_alone() {
        for (c, l, r) in [
            (
                SideConvention::PrefixUnderscore,
                "left_wrist",
                "right_wrist",
            ),
            (SideConvention::SuffixUnderscore, "clavicle_l", "clavicle_r"),
            (SideConvention::SuffixCamel, "eyeBlinkLeft", "eyeBlinkRight"),
            (SideConvention::PrefixBare, "lefteye", "righteye"),
        ] {
            assert_eq!(c.mirror(l).as_deref(), Some(r));
            assert_eq!(c.mirror(r).as_deref(), Some(l));
            assert_eq!(mirror_name(l).as_deref(), Some(r));
            assert_eq!(mirror_name(r).as_deref(), Some(l));
        }
        for n in ["pelvis", "nose", "face_12", "browInnerUp", "thumb_tip"] {
            assert_eq!(mirror_name(n), None, "{n}");
        }
    }

    // --- Construction refuses what it cannot check. ---

    #[test]
    fn a_sided_name_with_no_partner_is_refused_naming_both() {
        let names = ["left_wrist", "nose"].map(String::from);
        let e = FlipMap::derive("broken", &names).expect_err("no right_wrist");
        assert_eq!(
            e,
            FlipError::Unpaired {
                topology: "broken".to_string(),
                index: 0,
                name: "left_wrist".to_string(),
                partner: "right_wrist".to_string(),
            }
        );
        assert!(e.to_string().contains("right_wrist"), "{e}");
    }

    #[test]
    fn a_block_table_that_misses_or_double_claims_an_index_is_refused() {
        let gap = FlipMap::from_blocks("gappy", 4, &[Block::Midline { start: 0, len: 3 }])
            .expect_err("index 3 uncovered");
        assert_eq!(
            gap,
            FlipError::Uncovered {
                topology: "gappy".to_string(),
                index: 3
            }
        );
        let clash = FlipMap::from_blocks(
            "clashy",
            4,
            &[
                Block::Midline { start: 0, len: 4 },
                Block::Paired {
                    left: 0,
                    right: 1,
                    len: 1,
                },
            ],
        )
        .expect_err("index 0 claimed twice");
        assert!(
            matches!(clash, FlipError::BlockConflict { index: 0, .. }),
            "{clash}"
        );
        let over = FlipMap::from_blocks("over", 2, &[Block::Palindrome { start: 0, len: 3 }])
            .expect_err("reaches index 2");
        assert_eq!(
            over,
            FlipError::OutOfRange {
                topology: "over".to_string(),
                index: 2,
                len: 2
            }
        );
    }

    #[test]
    fn dropping_one_pair_from_a_block_table_is_caught_by_the_property_tests() {
        // The point of the block tables: a table with a hole does not build at all, so the
        // "silently wrong permutation" failure mode is unreachable rather than merely tested
        // for.
        let mut blocks = FACE68_BLOCKS.to_vec();
        blocks.remove(0);
        assert!(matches!(
            FlipMap::from_blocks(topology::FACE_68, 68, &blocks),
            Err(FlipError::Uncovered { index: 0, .. })
        ));
    }

    // --- The seam with the readers. ---
    //
    // `reader_name_lists_agree` and `wflw_length_agrees_with_the_reader` are in
    // `mocap_vision::flip`: they pin the lists declared above against `mocap_data`'s readers,
    // which this crate cannot name. What is checkable here is that the declared lists are
    // reachable ([`declared_names`]) and that the maps built from them are right:

    #[test]
    fn the_declared_lists_are_the_ones_the_maps_were_built_from() {
        // The hook the cross-check in `mocap-vision` hangs on: if this returned nothing, that
        // test would pass vacuously, so the lengths are pinned here too.
        assert_eq!(declared_names(MPII_16), Some(&MPII16_NAMES[..]));
        assert_eq!(declared_names(CELEBA_5), Some(&CELEBA5_NAMES[..]));
        assert_eq!(declared_names(WFLW_98), None, "wflw98 has no names at all");
        assert_eq!(declared_names(topology::COCO_17), None, "registered");
        assert_eq!(flip_map(MPII_16).expect("mpii16").len(), MPII16_NAMES.len());
        assert_eq!(
            flip_map(CELEBA_5).expect("celeba5").len(),
            CELEBA5_NAMES.len()
        );
        assert_eq!(flip_map(WFLW_98).expect("wflw98").len(), WFLW_98_POINTS);
    }

    #[test]
    fn mpii_and_celeba_pair_across_their_own_orderings() {
        // MPII lists right before left and interleaves nothing; CelebA uses a bare prefix.
        let m = flip_map(MPII_16).expect("mpii16");
        for (a, b) in [(0, 5), (1, 4), (2, 3), (10, 15), (11, 14), (12, 13)] {
            assert_eq!(m.mirror_of(a), Some(b), "mpii16 {a}");
        }
        for i in [6, 7, 8, 9] {
            assert_eq!(m.mirror_of(i), Some(i), "mpii16 {i}");
        }
        let c = flip_map(CELEBA_5).expect("celeba5");
        assert_eq!(c.indices(), [1, 0, 2, 4, 3]);
    }

    // --- The helper a consumer uses. ---

    #[test]
    fn permute_reorders_one_entry_per_point_and_refuses_a_wrong_length() {
        let c = flip_map(CELEBA_5).expect("celeba5");
        assert_eq!(
            c.permute(&["le", "re", "no", "lm", "rm"]),
            Some(vec!["re", "le", "no", "rm", "lm"])
        );
        // Applying it twice is the identity on the values too, which is the involution
        // property seen from the consumer's side.
        let once = c.permute(&[0, 1, 2, 3, 4]).expect("length 5");
        assert_eq!(c.permute(&once), Some(vec![0, 1, 2, 3, 4]));
        assert_eq!(c.permute(&[0, 1, 2]), None);
    }
}
