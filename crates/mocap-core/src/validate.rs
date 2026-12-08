//! Range and sanity checks for Perception Stream frames (see README.md, "Validation").
//!
//! Runs in debug builds and on file load: confidences in `[0, 1]`, unit quaternions, finite
//! values, monotonic timestamps, and ids that resolve against [`crate::topology`].

use crate::stream::{
    Frame, JointMeasurement, MAX_LATENT_VALUES_PER_SUBJECT, Measurement, Space, Subject, Transform,
};
use crate::topology::{self, TopologyKind};
use std::collections::HashSet;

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
    #[error("class distribution {name} is not a probability distribution (sum {sum})")]
    NotADistribution { name: String, sum: f32 },
    #[error("unknown {kind} topology '{id}'")]
    UnknownTopology { kind: &'static str, id: String },
    #[error("{what}: joint id {id} is out of range for '{topology}' ({len} joints)")]
    JointOutOfRange {
        what: String,
        id: u16,
        topology: String,
        len: usize,
    },
    #[error("{what}: joint id {id} appears twice")]
    DuplicateJoint { what: String, id: u16 },
    #[error("{what}: {got} blendshape weights for '{set}' ({want} expected)")]
    BlendshapeCount {
        what: String,
        set: String,
        got: usize,
        want: usize,
    },
    #[error("{what}: blendshape weights given without a blendshape set")]
    MissingBlendshapeSet { what: String },
    #[error("{what}: value {value} is outside [0, 1]")]
    Weight { what: String, value: f32 },
    #[error("{what}: gaze is not a unit vector (length {length})")]
    NonUnitGaze { what: String, length: f32 },
    #[error("{what}: image-space depth must be 0 without a depth hint")]
    UnexpectedDepth { what: String },
    #[error("track id {0} appears twice in one frame")]
    DuplicateTrack(u64),
    #[error("{what}: {values} latent values exceed the inline budget of {cap} per subject")]
    LatentBudget {
        what: String,
        values: usize,
        cap: usize,
    },
}

const QUAT_TOLERANCE: f32 = 1e-3;
const DISTRIBUTION_TOLERANCE: f32 = 1e-3;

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

fn finite(what: &str, values: &[f32]) -> Result<(), ValidationError> {
    if values.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(ValidationError::NonFinite { what: what.into() })
    }
}

fn unit_quat(what: &str, r: &[f32; 4]) -> Result<(), ValidationError> {
    finite(what, r)?;
    let norm = r.iter().map(|c| c * c).sum::<f32>().sqrt();
    if (norm - 1.0).abs() > QUAT_TOLERANCE {
        return Err(ValidationError::NonUnitQuaternion {
            what: what.into(),
            norm,
        });
    }
    Ok(())
}

fn measurement<T>(what: &str, m: &Measurement<T>) -> Result<(), ValidationError> {
    unit_interval(what, m.confidence)?;
    if let Some(c) = &m.covariance {
        finite(what, c)?;
    }
    Ok(())
}

fn transform(what: &str, m: &Measurement<Transform>) -> Result<(), ValidationError> {
    measurement(what, m)?;
    finite(what, &m.value.position)?;
    unit_quat(what, &m.value.rotation)
}

fn joint(what: &str, j: &JointMeasurement, space: &Space) -> Result<(), ValidationError> {
    let what = format!("{what} joint {}", j.joint_id);
    unit_interval(&what, j.confidence)?;
    if let Some(p) = j.position {
        finite(&what, &p)?;
        if let Space::Image {
            depth_hint: false, ..
        } = space
            && p[2] != 0.0
        {
            return Err(ValidationError::UnexpectedDepth { what });
        }
    }
    if let Some(r) = &j.rotation {
        unit_quat(&what, r)?;
    }
    if let Some(c) = &j.covariance {
        finite(&what, c)?;
    }
    Ok(())
}

fn joints(
    what: &str,
    topology_id: &str,
    kind: TopologyKind,
    kind_name: &'static str,
    js: &[JointMeasurement],
    space: &Space,
) -> Result<(), ValidationError> {
    let t = topology::topology(topology_id)
        .filter(|t| t.kind == kind)
        .ok_or_else(|| ValidationError::UnknownTopology {
            kind: kind_name,
            id: topology_id.into(),
        })?;
    let mut seen = HashSet::new();
    for j in js {
        if j.joint_id as usize >= t.len() {
            return Err(ValidationError::JointOutOfRange {
                what: what.into(),
                id: j.joint_id,
                topology: topology_id.into(),
                len: t.len(),
            });
        }
        if !seen.insert(j.joint_id) {
            return Err(ValidationError::DuplicateJoint {
                what: what.into(),
                id: j.joint_id,
            });
        }
        joint(what, j, space)?;
    }
    Ok(())
}

fn subject(s: &Subject) -> Result<(), ValidationError> {
    let id = format!("subject {}", s.track_id);
    if let Some(b) = &s.body {
        joints(
            &format!("{id} body"),
            &b.skeleton_id,
            TopologyKind::Body,
            "body",
            &b.joints,
            &b.space,
        )?;
    }
    if let Some(f) = &s.face {
        let what = format!("{id} face");
        if !f.landmarks.is_empty() || f.landmark_set.is_some() {
            let set = f.landmark_set.as_deref().unwrap_or("");
            joints(
                &what,
                set,
                TopologyKind::FaceLandmarks,
                "landmark",
                &f.landmarks,
                &f.space,
            )?;
        }
        if let Some(w) = &f.blendshapes {
            let set = f
                .blendshape_set
                .as_deref()
                .ok_or_else(|| ValidationError::MissingBlendshapeSet { what: what.clone() })?;
            let t = topology::topology(set)
                .filter(|t| t.kind == TopologyKind::Blendshapes)
                .ok_or_else(|| ValidationError::UnknownTopology {
                    kind: "blendshape",
                    id: set.into(),
                })?;
            if w.len() != t.len() {
                return Err(ValidationError::BlendshapeCount {
                    what,
                    set: set.into(),
                    got: w.len(),
                    want: t.len(),
                });
            }
            for (name, m) in t.names.iter().zip(w) {
                let what = format!("{what} {name}");
                measurement(&what, m)?;
                if !(0.0..=1.0).contains(&m.value) {
                    return Err(ValidationError::Weight {
                        what,
                        value: m.value,
                    });
                }
            }
        }
        if let Some(h) = &f.head_pose {
            transform(&format!("{what} head pose"), h)?;
        }
        if let Some(g) = &f.gaze {
            let what = format!("{what} gaze");
            measurement(&what, g)?;
            finite(&what, &g.value)?;
            let length = crate::math::length(g.value);
            if (length - 1.0).abs() > QUAT_TOLERANCE {
                return Err(ValidationError::NonUnitGaze { what, length });
            }
        }
    }
    for (side, hand) in [("left", &s.hands.left), ("right", &s.hands.right)] {
        if let Some(h) = hand {
            joints(
                &format!("{id} {side} hand"),
                topology::HAND_21,
                TopologyKind::Hand,
                "hand",
                &h.joints,
                &h.space,
            )?;
        }
    }
    for l in &s.latents {
        finite(&format!("{id} latent {}", l.name), &l.values)?;
    }
    // Latents ride inline (README.md, "Latents"), so the budget is what keeps a wide low-rate
    // code from inflating every frame. Over budget the frame is refused, never truncated:
    // a silently shortened latent decodes into a vector of the wrong width.
    let values = s.latent_values();
    if values > MAX_LATENT_VALUES_PER_SUBJECT {
        return Err(ValidationError::LatentBudget {
            what: id.clone(),
            values,
            cap: MAX_LATENT_VALUES_PER_SUBJECT,
        });
    }
    for c in &s.classes {
        if c.labels.len() != c.probs.len() {
            return Err(ValidationError::ClassShape {
                name: c.name.clone(),
                labels: c.labels.len(),
                probs: c.probs.len(),
            });
        }
        let sum: f32 = c.probs.iter().sum();
        if c.probs.iter().any(|p| !(0.0..=1.0).contains(p))
            || (sum - 1.0).abs() > DISTRIBUTION_TOLERANCE
        {
            return Err(ValidationError::NotADistribution {
                name: c.name.clone(),
                sum,
            });
        }
    }
    if let Some(r) = &s.root {
        transform(&format!("{id} root"), r)?;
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
    let mut tracks = HashSet::new();
    for s in &frame.subjects {
        if !tracks.insert(s.track_id) {
            return Err(ValidationError::DuplicateTrack(s.track_id));
        }
        subject(s)?;
    }
    Ok(())
}

/// Validates a sequence, tracking timestamps; use one per stream.
#[derive(Debug, Default)]
pub struct StreamValidator {
    previous: Option<f64>,
}

impl StreamValidator {
    pub fn check(&mut self, frame: &Frame) -> Result<(), ValidationError> {
        validate_frame(frame, self.previous)?;
        self.previous = Some(frame.timestamp);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::*;
    use crate::topology::{ARKIT_52, COCO_17};

    fn frame_with(joint: JointMeasurement) -> Frame {
        let mut f = Frame::new("s", 0, 1.0);
        let mut s = Subject::new(1);
        s.body = Some(BodyObservation {
            skeleton_id: COCO_17.into(),
            space: Space::World,
            joints: vec![joint],
        });
        f.subjects.push(s);
        f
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

    fn face(blendshapes: Vec<f32>) -> Frame {
        let mut f = frame_with(good_joint());
        f.subjects[0].face = Some(FaceObservation {
            landmark_set: None,
            space: Space::World,
            landmarks: vec![],
            blendshape_set: Some(ARKIT_52.into()),
            blendshapes: Some(blendshapes.into_iter().map(Measurement::certain).collect()),
            head_pose: None,
            gaze: Some(Measurement::certain([0.0, 0.0, 1.0])),
        });
        f
    }

    #[test]
    fn accepts_valid_frame() {
        assert_eq!(validate_frame(&frame_with(good_joint()), None), Ok(()));
        assert_eq!(validate_frame(&face(vec![0.5; 52]), None), Ok(()));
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
        let mut v = StreamValidator::default();
        v.check(&f).unwrap();
        assert!(v.check(&f).is_err());
    }

    #[test]
    fn rejects_unknown_ids() {
        let mut f = frame_with(good_joint());
        f.subjects[0].body.as_mut().unwrap().skeleton_id = "made_up".into();
        assert!(matches!(
            validate_frame(&f, None),
            Err(ValidationError::UnknownTopology { .. })
        ));
        let mut j = good_joint();
        j.joint_id = 17;
        assert!(matches!(
            validate_frame(&frame_with(j), None),
            Err(ValidationError::JointOutOfRange { .. })
        ));
    }

    #[test]
    fn rejects_duplicate_joints_and_tracks() {
        let mut f = frame_with(good_joint());
        f.subjects[0]
            .body
            .as_mut()
            .unwrap()
            .joints
            .push(good_joint());
        assert!(matches!(
            validate_frame(&f, None),
            Err(ValidationError::DuplicateJoint { .. })
        ));
        let mut f = frame_with(good_joint());
        f.subjects.push(f.subjects[0].clone());
        assert_eq!(
            validate_frame(&f, None),
            Err(ValidationError::DuplicateTrack(1))
        );
    }

    #[test]
    fn checks_blendshapes_and_gaze() {
        assert!(matches!(
            validate_frame(&face(vec![0.5; 51]), None),
            Err(ValidationError::BlendshapeCount { .. })
        ));
        assert!(matches!(
            validate_frame(&face(vec![1.5; 52]), None),
            Err(ValidationError::Weight { .. })
        ));
        let mut f = face(vec![0.0; 52]);
        f.subjects[0].face.as_mut().unwrap().gaze = Some(Measurement::certain([0.0, 0.0, 2.0]));
        assert!(matches!(
            validate_frame(&f, None),
            Err(ValidationError::NonUnitGaze { .. })
        ));
    }

    #[test]
    fn checks_image_space_depth_and_distributions() {
        let mut f = frame_with(good_joint());
        f.subjects[0].body.as_mut().unwrap().space = Space::Image {
            camera_id: "c".into(),
            depth_hint: false,
        };
        assert!(matches!(
            validate_frame(&f, None),
            Err(ValidationError::UnexpectedDepth { .. })
        ));
        let mut f = frame_with(good_joint());
        f.subjects[0].classes.push(ClassDistribution {
            name: "expr".into(),
            labels: vec!["a".into(), "b".into()],
            probs: vec![0.5, 0.6],
        });
        assert!(matches!(
            validate_frame(&f, None),
            Err(ValidationError::NotADistribution { .. })
        ));
    }

    #[test]
    fn frame_clone_equals_original() {
        let f = frame_with(good_joint());
        assert_eq!(f.clone(), f);
    }
}
