//! Camera calibration as supplied by the external multi-device capture system.
//!
//! That system applies intrinsic calibration to the frames itself (lens distortion is already
//! corrected) and provides the extrinsics upstream. This crate only carries the values; it never
//! estimates them. Frames reference cameras by `camera_id`; the calibration travels separately
//! (Take header, a protocol message), not inside every frame.

use crate::math::{Rigid, Vec3, sub};
use crate::stream::Transform;
use serde::{Deserialize, Serialize};

/// Ideal pinhole model of an already-undistorted image, in pixels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pinhole {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub width: u32,
    pub height: u32,
}

/// One camera. Camera axes follow the usual vision convention: +X right, +Y down, +Z forward.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraCalibration {
    pub camera_id: String,
    /// Camera pose in the session world frame (Y-up, metres): maps camera coordinates to world.
    pub world_from_camera: Transform,
    /// Projection of the corrected image, when the capture system reports it.
    #[serde(default)]
    pub pinhole: Option<Pinhole>,
}

impl CameraCalibration {
    /// Project a world point to pixels; `None` without a pinhole model or behind the camera.
    pub fn project(&self, world: Vec3) -> Option<[f32; 2]> {
        let k = self.pinhole.as_ref()?;
        let c = Rigid::from(&self.world_from_camera).inverse().apply(world);
        if c[2] <= 0.0 {
            return None;
        }
        Some([k.fx * c[0] / c[2] + k.cx, k.fy * c[1] / c[2] + k.cy])
    }

    /// World-space ray `(origin, unit direction)` through a pixel.
    pub fn ray(&self, pixel: [f32; 2]) -> Option<(Vec3, Vec3)> {
        let k = self.pinhole.as_ref()?;
        let pose = Rigid::from(&self.world_from_camera);
        let dir_cam = [(pixel[0] - k.cx) / k.fx, (pixel[1] - k.cy) / k.fy, 1.0];
        let tip = pose.apply(dir_cam);
        Some((
            pose.translation,
            crate::math::normalize(sub(tip, pose.translation)),
        ))
    }
}

/// All cameras of a session.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    pub cameras: Vec<CameraCalibration>,
}

impl Calibration {
    pub fn camera(&self, id: &str) -> Option<&CameraCalibration> {
        self.cameras.iter().find(|c| c.camera_id == id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Quat;

    #[test]
    fn projection_and_ray_agree() {
        let cam = CameraCalibration {
            camera_id: "a".into(),
            world_from_camera: Transform {
                position: [0.0, 1.5, -3.0],
                rotation: Quat::from_axis_angle([0.0, 1.0, 0.0], 0.2).0,
            },
            pinhole: Some(Pinhole {
                fx: 800.0,
                fy: 800.0,
                cx: 640.0,
                cy: 360.0,
                width: 1280,
                height: 720,
            }),
        };
        let p = [0.3, 1.2, 0.5];
        let px = cam.project(p).unwrap();
        let (o, d) = cam.ray(px).unwrap();
        let to_p = crate::math::normalize(sub(p, o));
        assert!(crate::math::dot(to_p, d) > 0.999_99);
    }

    #[test]
    fn no_pinhole_no_projection() {
        let cam = CameraCalibration {
            camera_id: "a".into(),
            world_from_camera: Rigid::IDENTITY.into(),
            pinhole: None,
        };
        assert!(cam.project([0.0, 0.0, 1.0]).is_none());
    }
}
