//! Range and sanity checks for Perception Stream frames (spec 02, "Validation").

use crate::stream::{Frame, JointMeasurement, Subject};

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ValidationError {
    #[error("timestamp {0} is not finite")]
    BadTimestamp(f64),
    #[error("timestamp {current} does not follow previous {previous}")]
    NonMonotonic { previous: f64, current: f64 },
    #[error("{what} confidence {value} is outside [0, 1]")]
    Confidence { what: String, value: f32 },
    #[error("{what} rotation is not a unit quaternion (norm {norm})")]
    NonUnitQuaternion { what: String, norm: f32 },
    #[error("{what} contains a non-finite value")]
    NonFinite { what: String },
    #[error("class distribution {name} has {labels} labels but {probs} probabilities")]
    ClassShape {
        name: String,
        labels: usize,
        probs: usize,
    },
}

const QUAT_TOLERANCE: f32 = 1e-3;

fn unit_interval(what: &str, value: f32) -> Result<(), ValidationError> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(ValidationError::Confidence {
            what: what.into(),
            value,
        })
    }
}

fn joint(what: &str, j: &JointMeasurement) -> Result<(), ValidationError> {
    let what = format!("{what} joint {}", j.joint_id);
    unit_interval(&what, j.confidence)?;
    if let Some(p) = j.position
        && p.iter().any(|c| !c.is_finite())
    {
        return Err(ValidationError::NonFinite { what });
    }
    if let Some(r) = j.rotation {
        if r.iter().any(|c| !c.is_finite()) {
            return Err(ValidationError::NonFinite { what });
        }
        let norm = r.iter().map(|c| c * c).sum::<f32>().sqrt();
        if (norm - 1.0).abs() > QUAT_TOLERANCE {
            return Err(ValidationError::NonUnitQuaternion { what, norm });
        }
    }
    Ok(())
}

fn subject(s: &Subject) -> Result<(), ValidationError> {
    let id = format!("subject {}", s.track_id);
    if let Some(b) = &s.body {
        b.joints
            .iter()
            .try_for_each(|j| joint(&format!("{id} body"), j))?;
    }
    if let Some(f) = &s.face {
        f.landmarks
            .iter()
            .try_for_each(|j| joint(&format!("{id} face"), j))?;
    }
    for (side, hand) in [("left", &s.hands.left), ("right", &s.hands.right)] {
        if let Some(h) = hand {
            h.joints
                .iter()
                .try_for_each(|j| joint(&format!("{id} {side} hand"), j))?;
        }
    }
    for c in &s.classes {
        if c.labels.len() != c.probs.len() {
            return Err(ValidationError::ClassShape {
                name: c.name.clone(),
                labels: c.labels.len(),
                probs: c.probs.len(),
            });
        }
    }
    Ok(())
}

/// Validate one frame. `previous_timestamp` enables the monotonicity check.
pub fn validate_frame(
    frame: &Frame,
    previous_timestamp: Option<f64>,
) -> Result<(), ValidationError> {
    if !frame.timestamp.is_finite() {
        return Err(ValidationError::BadTimestamp(frame.timestamp));
    }
    if let Some(previous) = previous_timestamp
        && frame.timestamp <= previous
    {
        return Err(ValidationError::NonMonotonic {
            previous,
            current: frame.timestamp,
        });
    }
    unit_interval("frame quality", frame.quality)?;
    frame.subjects.iter().try_for_each(subject)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::*;
    use std::collections::BTreeMap;

    fn frame_with(joint: JointMeasurement) -> Frame {
        Frame {
            session_id: "s".into(),
            frame_index: 0,
            timestamp: 1.0,
            quality: 1.0,
            subjects: vec![Subject {
                track_id: 1,
                body: Some(BodyObservation {
                    skeleton_id: "coco17".into(),
                    joints: vec![joint],
                }),
                face: None,
                hands: Hands::default(),
                latents: vec![],
                classes: vec![],
                root: None,
            }],
            sources: vec![],
            metadata: BTreeMap::new(),
        }
    }

    fn good_joint() -> JointMeasurement {
        JointMeasurement {
            joint_id: 0,
            position: Some([0.0, 1.0, 2.0]),
            rotation: Some([0.0, 0.0, 0.0, 1.0]),
            confidence: 0.9,
            covariance: None,
        }
    }

    #[test]
    fn accepts_valid_frame() {
        assert_eq!(validate_frame(&frame_with(good_joint()), None), Ok(()));
    }

    #[test]
    fn rejects_bad_confidence() {
        let mut j = good_joint();
        j.confidence = 1.5;
        assert!(matches!(
            validate_frame(&frame_with(j), None),
            Err(ValidationError::Confidence { .. })
        ));
    }

    #[test]
    fn rejects_non_unit_quaternion() {
        let mut j = good_joint();
        j.rotation = Some([0.0, 0.0, 0.0, 2.0]);
        assert!(matches!(
            validate_frame(&frame_with(j), None),
            Err(ValidationError::NonUnitQuaternion { .. })
        ));
    }

    #[test]
    fn rejects_non_monotonic_timestamp() {
        let f = frame_with(good_joint());
        assert!(matches!(
            validate_frame(&f, Some(1.0)),
            Err(ValidationError::NonMonotonic { .. })
        ));
    }

    #[test]
    fn frame_clone_equals_original() {
        let f = frame_with(good_joint());
        assert_eq!(f.clone(), f);
    }
}
