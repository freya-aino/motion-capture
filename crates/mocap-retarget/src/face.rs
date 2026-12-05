//! Face transfer (SPEC.md, "Solve" stage 5).
//!
//! The stream already carries ARKit-52 weights, so for a Faceit-rigged character the mapping is
//! the identity plus a per-shape gain and limits; other characters declare their own weighted
//! combinations. Mutually exclusive pairs (a shape and its opposite, e.g. `jawOpen` against a
//! closed-mouth corrective) are resolved by keeping the stronger of the two.

use crate::RetargetError;
use mocap_core::topology::{ARKIT_52, ARKIT52_NAMES};

/// One output shape of the target: a weighted combination of source weights, a gain and a range.
#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    /// Shape-key or face-bone channel name on the character.
    pub name: String,
    /// `(source weight index, coefficient)` terms; empty leaves the shape at zero.
    pub terms: Vec<(usize, f32)>,
    /// Per-shape gain applied to the combination.
    pub gain: f32,
    /// Output range, intersected with `[0, 1]`.
    pub limits: [f32; 2],
}

impl Shape {
    /// A shape driven one-to-one by source weight `source`.
    pub fn direct(name: &str, source: usize) -> Shape {
        Shape {
            name: name.to_string(),
            terms: vec![(source, 1.0)],
            gain: 1.0,
            limits: [0.0, 1.0],
        }
    }
}

/// A target's face mapping: which of its shapes each source weight drives.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceMap {
    /// Source face set, e.g. `arkit52`.
    pub set: String,
    /// Number of source weights expected.
    pub sources: usize,
    pub shapes: Vec<Shape>,
    /// Index pairs that must never both be positive.
    pub exclusive: Vec<(usize, usize)>,
}

impl Default for FaceMap {
    fn default() -> FaceMap {
        FaceMap::arkit_identity()
    }
}

impl FaceMap {
    /// The ARKit-52 identity: 52 shapes named per the Faceit/ARKit set, gain 1, range `[0, 1]`.
    pub fn arkit_identity() -> FaceMap {
        FaceMap {
            set: ARKIT_52.to_string(),
            sources: ARKIT52_NAMES.len(),
            shapes: ARKIT52_NAMES
                .iter()
                .enumerate()
                .map(|(i, n)| Shape::direct(n, i))
                .collect(),
            exclusive: vec![],
        }
    }

    /// An empty mapping for a character with no face shapes at all.
    pub fn none() -> FaceMap {
        FaceMap {
            set: ARKIT_52.to_string(),
            sources: ARKIT52_NAMES.len(),
            shapes: vec![],
            exclusive: vec![],
        }
    }

    pub fn names(&self) -> Vec<String> {
        self.shapes.iter().map(|s| s.name.clone()).collect()
    }

    /// Index of an output shape by name.
    pub fn shape(&self, name: &str) -> Option<usize> {
        self.shapes.iter().position(|s| s.name == name)
    }

    /// Declare that two output shapes may never both be positive.
    pub fn exclude(&mut self, a: &str, b: &str) -> Result<(), RetargetError> {
        let i = self
            .shape(a)
            .ok_or_else(|| RetargetError::Invalid(format!("no face shape '{a}'")))?;
        let j = self
            .shape(b)
            .ok_or_else(|| RetargetError::Invalid(format!("no face shape '{b}'")))?;
        self.exclusive.push((i, j));
        Ok(())
    }

    /// Every term refers to an existing source weight and every range is usable.
    pub fn validate(&self) -> Result<(), RetargetError> {
        for s in &self.shapes {
            for &(i, _) in &s.terms {
                if i >= self.sources {
                    return Err(RetargetError::Invalid(format!(
                        "face shape '{}' reads source weight {i} of {}",
                        s.name, self.sources
                    )));
                }
            }
            if s.limits[0] > s.limits[1] {
                return Err(RetargetError::Invalid(format!(
                    "face shape '{}' has an empty range",
                    s.name
                )));
            }
        }
        for &(a, b) in &self.exclusive {
            if a.max(b) >= self.shapes.len() {
                return Err(RetargetError::Invalid(
                    "exclusive pair refers to a missing shape".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Map source face weights onto the target's shapes: weighted combination, gain, limits
/// intersected with `[0, 1]`, then mutual-exclusion resolution.
///
/// Missing source weights read as zero, so a short or empty input is not an error.
pub fn map_face(map: &FaceMap, weights: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = map
        .shapes
        .iter()
        .map(|s| {
            let sum: f32 = s
                .terms
                .iter()
                .map(|&(i, c)| c * weights.get(i).copied().unwrap_or(0.0))
                .sum();
            (sum * s.gain).clamp(s.limits[0].max(0.0), s.limits[1].min(1.0))
        })
        .collect();
    for &(a, b) in &map.exclusive {
        if out[a] > 0.0 && out[b] > 0.0 {
            // Keep the stronger; a tie resolves to the first, so the result is deterministic.
            if out[a] >= out[b] {
                out[b] = 0.0;
            } else {
                out[a] = 0.0;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Vec<f32> {
        (0..n).map(|i| (i as f32) / (n as f32)).collect()
    }

    #[test]
    fn the_arkit_identity_map_reproduces_its_input_exactly() {
        let map = FaceMap::arkit_identity();
        let w = ramp(52);
        let out = map_face(&map, &w);
        assert_eq!(out.len(), 52);
        for (i, (a, b)) in out.iter().zip(&w).enumerate() {
            assert_eq!(a, b, "{}", ARKIT52_NAMES[i]);
        }
        assert_eq!(map.names(), ARKIT52_NAMES.map(String::from).to_vec());
    }

    #[test]
    fn gains_and_limits_clamp_the_output_into_zero_one() {
        let mut map = FaceMap::arkit_identity();
        for s in map.shapes.iter_mut() {
            s.gain = 4.0;
        }
        map.shapes[0].limits = [0.0, 0.25];
        let out = map_face(&map, &vec![1.0; 52]);
        assert_eq!(out[0], 0.25, "{}", ARKIT52_NAMES[0]);
        for (i, v) in out.iter().enumerate() {
            assert!((0.0..=1.0).contains(v), "{}: {v}", ARKIT52_NAMES[i]);
        }
        // A negative combination is clamped up to zero, not passed through.
        let mut neg = FaceMap::arkit_identity();
        neg.shapes[1].terms = vec![(1, -1.0)];
        assert_eq!(map_face(&neg, &vec![1.0; 52])[1], 0.0);
    }

    #[test]
    fn a_mutually_exclusive_pair_is_never_both_positive() {
        let mut map = FaceMap::arkit_identity();
        map.exclude("jawOpen", "mouthClose").expect("both exist");
        let (a, b) = (
            map.shape("jawOpen").expect("jawOpen"),
            map.shape("mouthClose").expect("mouthClose"),
        );
        for (wa, wb) in [(0.8, 0.3), (0.3, 0.8), (0.5, 0.5), (0.0, 0.0)] {
            let mut w = vec![0.0; 52];
            w[a] = wa;
            w[b] = wb;
            let out = map_face(&map, &w);
            assert!(
                out[a] <= 0.0 || out[b] <= 0.0,
                "jawOpen {} and mouthClose {} are both positive",
                out[a],
                out[b]
            );
            assert_eq!(
                out[a].max(out[b]),
                wa.max(wb),
                "the stronger shape survives"
            );
        }
    }

    #[test]
    fn short_and_empty_inputs_read_as_zero() {
        let map = FaceMap::arkit_identity();
        assert_eq!(map_face(&map, &[]), vec![0.0; 52]);
        let out = map_face(&map, &[0.5, 0.25]);
        assert_eq!(out[0], 0.5);
        assert_eq!(out[1], 0.25);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn validate_rejects_out_of_range_terms_and_empty_ranges() {
        let mut map = FaceMap::arkit_identity();
        map.validate().expect("the identity is valid");
        map.shapes[0].terms = vec![(99, 1.0)];
        assert!(map.validate().is_err());
        let mut map = FaceMap::arkit_identity();
        map.shapes[0].limits = [1.0, 0.0];
        assert!(map.validate().is_err());
    }

    #[test]
    fn a_character_with_no_face_shapes_maps_to_nothing() {
        assert!(map_face(&FaceMap::none(), &ramp(52)).is_empty());
    }
}
