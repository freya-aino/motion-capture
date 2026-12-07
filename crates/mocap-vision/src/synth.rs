//! The synthetic multi-view harness the fusion measurements run on.
//!
//! Canonical motion is generated in this crate (`mocap-rl`'s clips are a mapper crate and
//! `tools/check_deps.py` forbids importing them), driven through `mocap-rig`'s FK, and projected
//! into N pinhole cameras with known extrinsics. The ground truth is therefore **exact**: the
//! joint positions the projection came from, to floating point.
//!
//! What this harness is not: a camera. Every error mode here is **invented** -- a plausible
//! shape with a hand-picked magnitude, not a measured statistic. Measured per-joint bias,
//! jitter, dropout and occlusion are `VIS-6` and need labelled corpora; the file format that
//! will carry them is [`crate::noise`], which is a *3D position* profile in metres for the RL
//! seam and so cannot express the pixel-space error a camera actually makes. That is why
//! [`ErrorModel`] exists separately and states its units in pixels.
//!
//! | Error mode | Knob | Shape |
//! | --- | --- | --- |
//! | Jitter | [`ErrorModel::jitter_px`] | Zero-mean Gaussian per keypoint per frame, pixels |
//! | Bias | [`ErrorModel::bias_px`] | A constant per-camera pixel offset |
//! | Dropout | [`ErrorModel::dropout_prob`] | Independent per keypoint per frame |
//! | Occlusion | [`ErrorModel::occlusion_prob`], [`ErrorModel::occlusion_mean_frames`] | Runs of consecutive missing frames |
//! | Out of frame | -- | A keypoint outside the image is simply absent |
//!
//! The reported keypoint confidence is `1 / (1 + jitter_px / CONFIDENCE_HALF_PX)`
//! ([`ErrorModel::confidence`]): a noisier camera says so, which is what makes confidence
//! weighting mean anything in the measurements. It, too, is invented.

use crate::fusion::{CameraView, Keypoint2, ViewSubject};
use mocap_core::calibration::{Calibration, CameraCalibration};
use mocap_core::math::{Quat, Rigid, Vec3, add, cross, normalize, scale, sub};
use mocap_core::pose::Pose;
use mocap_core::stream::Transform;
use mocap_rig::kinematics::{fk, rest_pose};
use mocap_rig::rig::Rig;

/// Small deterministic generator, so every measurement is reproducible from its seed.
#[derive(Clone, Debug)]
pub struct Lcg(pub u64);

impl Lcg {
    /// The next value in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// The next value in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    /// A standard normal sample (Box-Muller).
    pub fn gauss(&mut self) -> f32 {
        let u = self.next_f32().max(1e-7);
        let v = self.next_f32();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// Jitter at which the reported confidence is 0.5, pixels. Invented, like the rest of the
/// noise model.
pub const CONFIDENCE_HALF_PX: f32 = 4.0;

/// The error modes of one synthetic camera (see the module docs; all invented).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorModel {
    /// Standard deviation of the per-keypoint per-frame jitter, pixels.
    pub jitter_px: f32,
    /// Constant offset added to every keypoint of this camera, pixels.
    pub bias_px: [f32; 2],
    /// Chance a keypoint is missing in a frame, independently.
    pub dropout_prob: f32,
    /// Chance an occlusion *run* starts on a keypoint in a frame.
    pub occlusion_prob: f32,
    /// Mean length of an occlusion run, frames.
    pub occlusion_mean_frames: f32,
}

impl ErrorModel {
    /// No error at all: the exact projection.
    pub fn clean() -> ErrorModel {
        ErrorModel {
            jitter_px: 0.0,
            bias_px: [0.0, 0.0],
            dropout_prob: 0.0,
            occlusion_prob: 0.0,
            occlusion_mean_frames: 0.0,
        }
    }

    /// Jitter only, which is the knob the fused-versus-single-view sweep moves.
    pub fn jitter(jitter_px: f32) -> ErrorModel {
        ErrorModel {
            jitter_px,
            ..ErrorModel::clean()
        }
    }

    /// The confidence a camera with this jitter reports, in `[0, 1]`.
    pub fn confidence(&self) -> f32 {
        1.0 / (1.0 + self.jitter_px / CONFIDENCE_HALF_PX)
    }
}

/// `n` cameras on a circle of `radius` metres at `height`, all aimed at `target`.
///
/// Camera axes follow `mocap-core`'s convention (+X right, +Y down, +Z forward), 1280x720 with
/// a 900 px focal length (about a 70-degree horizontal field of view).
pub fn aimed_cameras(n: usize, radius: f32, height: f32, target: Vec3) -> Calibration {
    Calibration {
        cameras: (0..n)
            .map(|i| {
                let a = std::f32::consts::TAU * i as f32 / n.max(1) as f32;
                let pos = [radius * a.sin(), height, -radius * a.cos()];
                camera(&format!("cam{i}"), pos, target)
            })
            .collect(),
    }
}

/// [`aimed_cameras`] aimed at chest height over the origin, the default rig for the
/// measurements.
pub fn ring_cameras(n: usize, radius: f32, height: f32) -> Calibration {
    aimed_cameras(n, radius, height, [0.0, 1.1, 0.0])
}

/// One camera at `position` looking at `target`, with the usual pinhole model.
pub fn camera(id: &str, position: Vec3, target: Vec3) -> CameraCalibration {
    let f = normalize(sub(target, position));
    // +X right, +Y down, +Z forward and right-handed (`mocap-core`'s convention): x = f x up,
    // y = f x x. A camera aimed along the world up axis has no such frame, so the reference
    // axis falls back to world +Z for a straight-up or straight-down view.
    let world_up = [0.0, 1.0, 0.0];
    let reference = if cross(f, world_up).iter().map(|v| v * v).sum::<f32>() > 1e-6 {
        world_up
    } else {
        [0.0, 0.0, 1.0]
    };
    let x = normalize(cross(f, reference));
    let y = cross(f, x);
    let m: [[f32; 3]; 3] = std::array::from_fn(|r| [x[r], y[r], f[r]]);
    CameraCalibration {
        camera_id: id.into(),
        world_from_camera: Transform {
            position,
            rotation: Quat::from_matrix(m).normalized().0,
        },
        pinhole: Some(mocap_core::calibration::Pinhole {
            fx: 900.0,
            fy: 900.0,
            cx: 640.0,
            cy: 360.0,
            width: 1280,
            height: 720,
        }),
    }
}

/// One frame of a parameterised stride: hip and shoulder swing at 1 Hz with the root
/// translating at `velocity` from `offset`, clamped to the rig's hard limits so the motion is
/// one the rig can actually hold.
pub fn walk_pose(rig: &Rig, frame: usize, offset: Vec3, velocity: Vec3) -> Pose {
    const FPS: f32 = 30.0;
    let t = frame as f32 / FPS;
    let phase = std::f32::consts::TAU * t;
    let mut p = rest_pose(rig);
    p.root_position = add(
        add(p.root_position, offset),
        add(scale(velocity, t), [0.0, 0.015 * (2.0 * phase).sin(), 0.0]),
    );
    let swing = |bone: &str, amount: f32| -> Option<(usize, Quat)> {
        let i = rig.index(bone)?;
        Some((i, Quat::from_axis_angle([1.0, 0.0, 0.0], amount)))
    };
    let s = phase.sin();
    let c = phase.cos();
    let set = [
        ("thigh_l", 0.45 * s),
        ("thigh_r", -0.45 * s),
        ("shin_l", 0.5 * (1.0 - c) * 0.5),
        ("shin_r", 0.5 * (1.0 + c) * 0.5),
        ("upper_arm_l", -0.35 * s),
        ("upper_arm_r", 0.35 * s),
        ("forearm_l", 0.25 * (1.0 - c) * 0.5),
        ("forearm_r", 0.25 * (1.0 + c) * 0.5),
        ("spine", 0.05 * c),
        ("chest", 0.04 * c),
    ];
    for (bone, amount) in set {
        if let Some((i, q)) = swing(bone, amount) {
            p.rotations[i] = rig.joints[i].hard.clamp(q);
        }
    }
    p
}

/// Exact world joint positions of a pose: the harness's ground truth.
pub fn truth(rig: &Rig, pose: &Pose) -> Vec<Vec3> {
    fk(rig, pose).heads
}

/// Where a world point lands in `cam`'s image, or `None` if it is behind the camera or outside
/// the frame.
pub fn project_in_frame(cam: &CameraCalibration, p: Vec3) -> Option<[f32; 2]> {
    let k = cam.pinhole.as_ref()?;
    let px = cam.project(p)?;
    let inside = px[0] >= 0.0 && px[1] >= 0.0 && px[0] < k.width as f32 && px[1] < k.height as f32;
    inside.then_some(px)
}

/// Exact projections of every subject into every camera, full confidence: the noise-free input.
pub fn clean_views(cal: &Calibration, rig: &Rig, poses: &[Pose]) -> Vec<CameraView> {
    let mut r = Renderer::new(vec![ErrorModel::clean(); cal.cameras.len()], 1);
    r.frame(cal, rig, poses)
}

/// The stateful part of the harness: occlusion runs have to persist across frames.
#[derive(Clone, Debug)]
pub struct Renderer {
    /// One per camera, in calibration order.
    pub models: Vec<ErrorModel>,
    rng: Lcg,
    /// Frames of occlusion left, `[camera][subject][joint]`.
    occluded: Vec<Vec<Vec<u32>>>,
}

impl Renderer {
    pub fn new(models: Vec<ErrorModel>, seed: u64) -> Renderer {
        Renderer {
            models,
            rng: Lcg(seed),
            occluded: vec![],
        }
    }

    /// The same model on every camera.
    pub fn uniform(cameras: usize, model: ErrorModel, seed: u64) -> Renderer {
        Renderer::new(vec![model; cameras], seed)
    }

    /// Project and corrupt one frame. Subjects keep their index, which is what the association
    /// measurements compare the groups against.
    pub fn frame(&mut self, cal: &Calibration, rig: &Rig, poses: &[Pose]) -> Vec<CameraView> {
        let truths: Vec<Vec<Vec3>> = poses.iter().map(|p| truth(rig, p)).collect();
        self.frame_of_points(cal, &truths)
    }

    /// [`Renderer::frame`] from joint positions directly, for callers that have their own
    /// ground truth.
    pub fn frame_of_points(&mut self, cal: &Calibration, truths: &[Vec<Vec3>]) -> Vec<CameraView> {
        if self.occluded.len() != cal.cameras.len() {
            self.occluded = vec![vec![]; cal.cameras.len()];
        }
        let mut out = Vec::with_capacity(cal.cameras.len());
        for (ci, cam) in cal.cameras.iter().enumerate() {
            let m = self.models.get(ci).copied().unwrap_or(ErrorModel::clean());
            let conf = m.confidence();
            self.occluded[ci].resize(truths.len(), vec![]);
            let mut subjects = Vec::with_capacity(truths.len());
            for (si, joints) in truths.iter().enumerate() {
                self.occluded[ci][si].resize(joints.len(), 0);
                let mut keypoints = Vec::with_capacity(joints.len());
                for (j, p) in joints.iter().enumerate() {
                    let left = &mut self.occluded[ci][si][j];
                    if *left > 0 {
                        *left -= 1;
                        keypoints.push(None);
                        continue;
                    }
                    if m.occlusion_prob > 0.0 && self.rng.next_f32() < m.occlusion_prob {
                        // Geometric run length with the declared mean.
                        let u = self.rng.next_f32().max(1e-6);
                        *left = (m.occlusion_mean_frames.max(1.0) * -u.ln()).round() as u32;
                        keypoints.push(None);
                        continue;
                    }
                    if m.dropout_prob > 0.0 && self.rng.next_f32() < m.dropout_prob {
                        keypoints.push(None);
                        continue;
                    }
                    let Some(px) = project_in_frame(cam, *p) else {
                        keypoints.push(None);
                        continue;
                    };
                    let jitter = [
                        m.jitter_px * self.rng.gauss(),
                        m.jitter_px * self.rng.gauss(),
                    ];
                    keypoints.push(Some(Keypoint2::new(
                        [
                            px[0] + m.bias_px[0] + jitter[0],
                            px[1] + m.bias_px[1] + jitter[1],
                        ],
                        conf,
                    )));
                }
                subjects.push(ViewSubject {
                    keypoints,
                    descriptor: None,
                });
            }
            out.push(CameraView {
                camera_id: cam.camera_id.clone(),
                subjects,
            });
        }
        out
    }
}

/// The keypoint's viewing ray placed at the ground-truth depth: the best 3D a single view could
/// give if its monocular depth were perfect.
///
/// The single-view baseline the fusion is measured against. It is deliberately generous --
/// there is no monocular lift in this repo (only the declared contract for one,
/// `mocap_vision::outputs::MonocularLift`) and a real one would be far worse -- so a
/// fusion that beats it has earned the second camera under any lift.
pub fn oracle_depth_point(cam: &CameraCalibration, pixel: [f32; 2], truth: Vec3) -> Option<Vec3> {
    let (o, d) = cam.ray(pixel)?;
    let inv = Rigid::from(&cam.world_from_camera).inverse();
    let depth = inv.apply(truth)[2];
    let along = inv.rotation.rotate(d)[2];
    if along.abs() < 1e-6 {
        return None;
    }
    Some(add(o, scale(d, depth / along)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::{distance, dot, length};

    #[test]
    fn a_camera_looks_at_its_target_with_an_upright_image() {
        let cam = camera("c", [0.0, 1.5, -4.0], [0.0, 1.1, 0.0]);
        let centre = cam.project([0.0, 1.1, 0.0]).unwrap();
        assert!((centre[0] - 640.0).abs() < 1e-2, "{centre:?}");
        assert!((centre[1] - 360.0).abs() < 1e-2, "{centre:?}");
        // Higher in the world is higher in the image (smaller v): +Y camera is down.
        let up = cam.project([0.0, 1.6, 0.0]).unwrap();
        assert!(up[1] < centre[1], "{up:?} vs {centre:?}");
        // World +X is to the *left* of a camera looking along world +Z: the world frame is
        // right-handed and Y-up, so +X is to the right only as seen from +Z, and this camera
        // stands at -Z. Getting this backwards would mirror every synthetic image.
        let plus_x = cam.project([0.5, 1.1, 0.0]).unwrap();
        assert!(plus_x[0] < centre[0], "{plus_x:?}");
        // From the other side it is the other way round.
        let behind = camera("c", [0.0, 1.5, 4.0], [0.0, 1.1, 0.0]);
        assert!(behind.project([0.5, 1.1, 0.0]).unwrap()[0] > 640.0);
        // The rotation is a rotation: project/ray already agree, so only handedness is at risk.
        let r = Quat(cam.world_from_camera.rotation).to_matrix();
        let det = dot(
            [r[0][0], r[1][0], r[2][0]],
            cross([r[0][1], r[1][1], r[2][1]], [r[0][2], r[1][2], r[2][2]]),
        );
        assert!((det - 1.0).abs() < 1e-4, "determinant {det}");
    }

    #[test]
    fn the_ring_surrounds_the_subject() {
        let cal = ring_cameras(4, 3.0, 1.4);
        assert_eq!(cal.cameras.len(), 4);
        for c in &cal.cameras {
            let p = c.world_from_camera.position;
            assert!((length([p[0], 0.0, p[2]]) - 3.0).abs() < 1e-3);
            // Everyone sees the subject centre.
            assert!(c.project([0.0, 1.1, 0.0]).is_some());
        }
    }

    #[test]
    fn the_walk_moves_and_stays_inside_the_limits() {
        let rig = Rig::canonical();
        let a = walk_pose(&rig, 0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]);
        let b = walk_pose(&rig, 15, [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]);
        assert!(distance(a.root_position, b.root_position) > 0.2);
        let (wa, wb) = (truth(&rig, &a), truth(&rig, &b));
        let moved = wa
            .iter()
            .zip(&wb)
            .map(|(x, y)| distance(*x, *y))
            .fold(0.0f32, f32::max);
        assert!(moved > 0.3, "the stride barely moves: {moved} m");
        for (i, j) in rig.joints.iter().enumerate().skip(1) {
            assert!(j.hard.contains(a.rotations[i]), "{} out of limits", j.name);
        }
    }

    #[test]
    fn clean_views_are_the_exact_projection() {
        let rig = Rig::canonical();
        let cal = ring_cameras(3, 3.5, 1.4);
        let pose = walk_pose(&rig, 5, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let views = clean_views(&cal, &rig, std::slice::from_ref(&pose));
        let t = truth(&rig, &pose);
        assert_eq!(views.len(), 3);
        for (v, cam) in views.iter().zip(&cal.cameras) {
            assert_eq!(v.camera_id, cam.camera_id);
            for (j, k) in v.subjects[0].keypoints.iter().enumerate() {
                let expected = project_in_frame(cam, t[j]);
                match (k, expected) {
                    (Some(k), Some(e)) => {
                        assert!((k.pixel[0] - e[0]).abs() < 1e-4);
                        assert_eq!(k.confidence, 1.0);
                    }
                    (None, None) => {}
                    other => panic!("joint {j}: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn the_error_modes_do_what_they_say() {
        let rig = Rig::canonical();
        let cal = ring_cameras(2, 3.5, 1.4);
        let pose = walk_pose(&rig, 2, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let t = truth(&rig, &pose);
        // Bias: a constant offset, no randomness.
        let mut biased = Renderer::uniform(
            2,
            ErrorModel {
                bias_px: [3.0, -2.0],
                ..ErrorModel::clean()
            },
            7,
        );
        let v = biased.frame(&cal, &rig, std::slice::from_ref(&pose));
        let clean = clean_views(&cal, &rig, std::slice::from_ref(&pose));
        for (b, c) in v[0].subjects[0]
            .keypoints
            .iter()
            .zip(&clean[0].subjects[0].keypoints)
        {
            if let (Some(b), Some(c)) = (b, c) {
                assert!((b.pixel[0] - c.pixel[0] - 3.0).abs() < 1e-4);
                assert!((b.pixel[1] - c.pixel[1] + 2.0).abs() < 1e-4);
            }
        }
        // Jitter: zero mean, roughly the declared standard deviation, and a lower confidence.
        let mut jittery = Renderer::uniform(2, ErrorModel::jitter(5.0), 11);
        let mut n = 0;
        let mut sum = 0.0;
        let mut sq = 0.0;
        for _ in 0..200 {
            let v = jittery.frame(&cal, &rig, std::slice::from_ref(&pose));
            for (k, c) in v[0].subjects[0]
                .keypoints
                .iter()
                .zip(&clean[0].subjects[0].keypoints)
            {
                if let (Some(k), Some(c)) = (k, c) {
                    let d = k.pixel[0] - c.pixel[0];
                    sum += d;
                    sq += d * d;
                    n += 1;
                    assert!(k.confidence < 0.5, "{}", k.confidence);
                }
            }
        }
        let mean = sum / n as f32;
        let std = (sq / n as f32 - mean * mean).sqrt();
        assert!(mean.abs() < 0.5, "jitter mean {mean}");
        assert!((std - 5.0).abs() < 0.8, "jitter std {std}");
        // Dropout: about the declared fraction missing.
        let mut dropped = Renderer::uniform(
            2,
            ErrorModel {
                dropout_prob: 0.25,
                ..ErrorModel::clean()
            },
            13,
        );
        let mut seen = 0;
        let mut total = 0;
        for _ in 0..100 {
            let v = dropped.frame(&cal, &rig, std::slice::from_ref(&pose));
            for k in &v[0].subjects[0].keypoints {
                total += 1;
                seen += k.is_some() as usize;
            }
        }
        let rate = 1.0 - seen as f32 / total as f32;
        assert!((rate - 0.25).abs() < 0.05, "dropout rate {rate}");
        // Occlusion: missing in runs, not independently. A run has to be longer than one frame.
        let mut occ = Renderer::uniform(
            2,
            ErrorModel {
                occlusion_prob: 0.05,
                occlusion_mean_frames: 8.0,
                ..ErrorModel::clean()
            },
            17,
        );
        let joint = 10;
        let mut runs = vec![];
        let mut run = 0;
        for _ in 0..400 {
            let v = occ.frame(&cal, &rig, std::slice::from_ref(&pose));
            if v[0].subjects[0].keypoints[joint].is_none() {
                run += 1;
            } else if run > 0 {
                runs.push(run);
                run = 0;
            }
        }
        assert!(!runs.is_empty(), "no occlusion in 400 frames");
        let mean_run = runs.iter().sum::<usize>() as f32 / runs.len() as f32;
        assert!(mean_run > 2.0, "occlusions are not runs: mean {mean_run}");
        assert_eq!(t.len(), rig.len());
    }

    #[test]
    fn the_oracle_depth_point_is_the_truth_on_a_clean_keypoint() {
        let cal = ring_cameras(3, 3.5, 1.4);
        let p = [0.2, 1.0, -0.1];
        for c in &cal.cameras {
            let px = c.project(p).unwrap();
            let q = oracle_depth_point(c, px, p).unwrap();
            assert!(distance(p, q) < 1e-4, "{q:?} vs {p:?}");
        }
    }
}
