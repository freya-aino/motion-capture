//! Resolving the protocol's camera *name* to the geometry `mocap-style`'s staging operator needs.
//!
//! `protocol::Style` names a camera and carries no geometry, so something on the daemon side has
//! to turn that name into a position, a target and a lens. The session already holds a client-
//! populated table of named cameras: `calibration::Calibration`, pushed by
//! `ClientMessage::PushCalibration` or read from a Take header, whose `camera_id`s are names of
//! exactly that kind. [`CameraTable`] is that table viewed as staging geometry, so the operator
//! fires today without widening the protocol — see this crate's SPEC for what that does and does
//! not reach.
//!
//! **Nothing here invents a camera.** A name the table does not hold, and a camera whose
//! projection the capture system did not report, both resolve to `None`, and the operator then
//! abstains: staging against a view nobody asked for would silently restage the shot.

use mocap_core::calibration::{Calibration, CameraCalibration};
use mocap_core::math::Rigid;
use mocap_core::protocol::CameraView;
use mocap_style::params::{Camera, Lens};
use std::collections::BTreeMap;

/// Sensor width the resolved [`Lens`] is expressed against, in millimetres (full frame, which is
/// Blender's default camera). Only the ratio matters: the staging metric reads a lens through
/// `Lens::horizontal_fov` alone, so the focal length is whatever reproduces the calibrated
/// camera's horizontal field of view on this sensor.
const SENSOR_WIDTH_MM: f32 = 36.0;

/// Distance along the view direction at which the resolved camera's `target` is placed, in
/// metres. `Camera` aims by a point rather than a direction and normalises the difference, so
/// the distance is arbitrary and only has to be well clear of the degenerate case.
const TARGET_DISTANCE_M: f32 = 1.0;

/// The session's named cameras as staging geometry, keyed by `camera_id`.
///
/// Built from a [`Calibration`] and replaced wholesale when a new one arrives, so a session's
/// cameras are the ones its latest calibration describes and never a merge of two.
#[derive(Clone, Debug, Default)]
pub struct CameraTable {
    cameras: BTreeMap<String, Camera>,
    /// Cameras in the calibration that could not be resolved, which is a count of abstentions
    /// rather than an error: extrinsics without a projection are a valid calibration.
    unresolved: usize,
}

impl CameraTable {
    pub fn from_calibration(calibration: &Calibration) -> CameraTable {
        let mut table = CameraTable::default();
        for c in &calibration.cameras {
            match stage_camera(c) {
                Some(camera) => {
                    table.cameras.insert(c.camera_id.clone(), camera);
                }
                None => table.unresolved += 1,
            }
        }
        table
    }

    /// The geometry for `name`, or `None` for a camera this session does not know.
    pub fn get(&self, name: &str) -> Option<&Camera> {
        self.cameras.get(name)
    }

    /// Resolves the camera a [`mocap_core::protocol::Style`] selects. `None` — no name, or a name
    /// that does not resolve — is the abstention the staging operator reads as "no view".
    pub fn resolve(&self, selected: Option<&str>) -> Option<&Camera> {
        self.get(selected?)
    }

    pub fn len(&self) -> usize {
        self.cameras.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cameras.is_empty()
    }

    /// How many of the calibration's cameras did not resolve.
    pub fn unresolved(&self) -> usize {
        self.unresolved
    }
}

/// The geometry a [`CameraView`] carries, as the staging operator needs it (`DMN-14`).
///
/// This is the camera no calibration can hold: a client's own scene camera, which is what the
/// Blender addon points at and what `DMN-6` found the daemon abstaining on. `CORE-6` put the
/// geometry on the message in *this* crate's conventions — right-handed, Y-up, metres, a look-at
/// point rather than a direction — so the conversion is a move rather than a transform, and the
/// lens travels as a focal length and a sensor width because that is what `Lens` already is.
///
/// **Still an abstention rather than a default.** A view whose position and target coincide has
/// no direction (`Camera::forward` would silently answer `+Z`), one with a non-positive focal
/// length or sensor width has no field of view ([`CameraView::horizontal_fov`] says so once, for
/// every consumer), and a non-finite number is not geometry; each reads as `None`, and the
/// operator then does nothing.
pub fn stage_view(view: &CameraView) -> Option<Camera> {
    view.horizontal_fov()?;
    let finite = |v: [f32; 3]| v.iter().all(|x| x.is_finite());
    if !finite(view.position) || !finite(view.target) {
        return None;
    }
    let d = mocap_core::math::sub(view.target, view.position);
    if mocap_core::math::length(d) < 1e-6 {
        return None;
    }
    Some(Camera::new(
        view.position,
        view.target,
        Lens {
            focal_length_mm: view.focal_length_mm,
            sensor_width_mm: view.sensor_width_mm,
        },
    ))
}

/// One calibrated camera as staging geometry, or `None` without a projection to take a field of
/// view from.
///
/// What survives the conversion is the position, the view direction and the horizontal field of
/// view. What does not is the camera's roll and its vision-convention Y-down axis: `Camera`
/// carries no up vector, and `mocap-style`'s `View` reconstructs an upright basis from world up,
/// so a rolled camera is staged for as if it were upright.
pub fn stage_camera(c: &CameraCalibration) -> Option<Camera> {
    let k = c.pinhole.as_ref()?;
    // NaN is checked explicitly: a non-finite focal length would otherwise pass a bare
    // comparison and poison the view basis.
    if !k.fx.is_finite() || k.fx <= 0.0 || k.width == 0 {
        return None;
    }
    let pose = Rigid::from(&c.world_from_camera);
    let position = pose.translation;
    // Camera axes are +X right, +Y down, +Z forward (mocap-core's calibration convention), so
    // the view direction is the rotated +Z.
    let forward = pose.rotation.rotate([0.0, 0.0, 1.0]);
    let target = mocap_core::math::add(
        position,
        mocap_core::math::scale(mocap_core::math::normalize(forward), TARGET_DISTANCE_M),
    );
    // hfov = 2 * atan(width / 2fx) for the pinhole, and 2 * atan(sensor / 2f) for the lens;
    // equating them gives the focal length on this sensor.
    let focal_length_mm = SENSOR_WIDTH_MM * k.fx / k.width as f32;
    if !focal_length_mm.is_finite() || focal_length_mm <= 0.0 {
        return None;
    }
    Some(Camera::new(
        position,
        target,
        Lens {
            focal_length_mm,
            sensor_width_mm: SENSOR_WIDTH_MM,
        },
    ))
}

/// A resolvable camera 4 m in front of the subject at chest height, looking back at it: the
/// vision convention is +Z forward, so the camera is turned by half a turn about world up.
///
/// Shared by this crate's unit tests; `tests/causality.rs` builds its own, since an integration
/// test sees only the public API.
#[cfg(test)]
pub(crate) fn front_calibration() -> Calibration {
    Calibration {
        cameras: vec![CameraCalibration {
            camera_id: "front".into(),
            world_from_camera: Rigid::new(
                mocap_core::math::Quat::from_axis_angle([0.0, 1.0, 0.0], std::f32::consts::PI),
                [0.0, 1.3, 4.0],
            )
            .into(),
            pinhole: Some(mocap_core::calibration::Pinhole {
                fx: 1000.0,
                fy: 1000.0,
                cx: 960.0,
                cy: 540.0,
                width: 1920,
                height: 1080,
            }),
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::calibration::Pinhole;
    use mocap_core::math::Quat;

    fn pinhole(fx: f32, width: u32) -> Pinhole {
        Pinhole {
            fx,
            fy: fx,
            cx: width as f32 * 0.5,
            cy: 0.5 * width as f32,
            width,
            height: width,
        }
    }

    fn calibrated(id: &str, pinhole: Option<Pinhole>) -> CameraCalibration {
        CameraCalibration {
            camera_id: id.into(),
            world_from_camera: Rigid::new(Quat::IDENTITY, [0.0, 1.3, -4.0]).into(),
            pinhole,
        }
    }

    #[test]
    fn the_shared_front_camera_fixture_looks_at_the_subject() {
        let cam = CameraTable::from_calibration(&front_calibration());
        let front = cam.get("front").expect("resolves");
        assert_eq!(front.position, [0.0, 1.3, 4.0]);
        let f = front.forward();
        assert!(
            f[2] < -0.99,
            "the fixture must look back down -Z, got {f:?}"
        );
    }

    #[test]
    fn a_calibrated_camera_resolves_to_its_position_and_view_direction() {
        let c = calibrated("front", Some(pinhole(960.0, 1920)));
        let cam = stage_camera(&c).expect("resolves");
        assert_eq!(cam.position, [0.0, 1.3, -4.0]);
        // Identity rotation looks down +Z, so a camera at z = -4 looks towards the origin.
        assert_eq!(cam.forward(), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn the_resolved_lens_reproduces_the_pinholes_field_of_view() {
        // fx = width/2 is a 90 degree horizontal field of view.
        let cam = stage_camera(&calibrated("c", Some(pinhole(960.0, 1920)))).expect("resolves");
        let hfov = cam.lens.horizontal_fov();
        assert!(
            (hfov - std::f32::consts::FRAC_PI_2).abs() < 1.0e-4,
            "hfov {hfov}"
        );
    }

    #[test]
    fn a_camera_without_a_projection_does_not_resolve() {
        // Extrinsics alone are a valid calibration, but the staging metric reads the pose
        // through a field of view, and the daemon has no business choosing one.
        assert!(stage_camera(&calibrated("c", None)).is_none());
        assert!(stage_camera(&calibrated("c", Some(pinhole(0.0, 1920)))).is_none());
        assert!(stage_camera(&calibrated("c", Some(pinhole(960.0, 0)))).is_none());
    }

    #[test]
    fn the_table_resolves_by_name_and_nothing_else() {
        let table = CameraTable::from_calibration(&Calibration {
            cameras: vec![
                calibrated("front", Some(pinhole(960.0, 1920))),
                calibrated("extrinsics-only", None),
            ],
        });
        assert_eq!(table.len(), 1);
        assert_eq!(table.unresolved(), 1);
        assert!(table.resolve(Some("front")).is_some());
        // The unresolvable camera is named by the calibration and still does not resolve.
        assert!(table.resolve(Some("extrinsics-only")).is_none());
        assert!(table.resolve(Some("Camera")).is_none());
        assert!(table.resolve(None).is_none());
        assert!(CameraTable::default().resolve(Some("front")).is_none());
    }
}
