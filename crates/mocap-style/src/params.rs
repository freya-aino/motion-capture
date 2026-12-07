//! Style parameters, the window the operators work on and the operator seam itself.
//!
//! The style layer is a stack of operators applied to a window of Motion Intent frames. Every
//! operator is driven by one scalar, the style temperature `s` in `[0, 1]` (SPEC.md): `s = 0` is
//! physical realism and the operators are the identity, `s = 1` is fully interpreted motion.
//!
//! Identity at `s = 0` is *exact*, per operator, and there is no `s == 0` bypass anywhere in the
//! crate. The mechanism is uniform: an operator computes its full-strength offset, multiplies it
//! by `s` (so the offset is bitwise zero at `s = 0`) and skips the write when the offset is zero.
//! A zero *offset* is cheap to check and cannot lie about a broken operator; a zero *temperature*
//! short-circuit would hide one.

use mocap_core::math::{Quat, Vec3};
use mocap_core::pose::PoseFrame;
use mocap_core::protocol::Style;
use mocap_rig::Rig;
use serde::{Deserialize, Serialize};

/// Width of the style latent (text embedding and learned-module conditioning).
///
/// This is the observation layout other crates size their style block to; it is deliberately a
/// constant rather than a runtime value so the layout can be frozen.
pub const LATENT_DIMS: usize = 32;

/// Compose a rotation offset (an axis-angle vector) onto `q`, or leave `q` exactly as it is when
/// the offset is zero.
///
/// This is where the crate's identity guarantee is cashed in. Every operator writes its result as
/// an offset scaled by `s`, so at `s = 0` the offset is bitwise zero and the rotation is returned
/// untouched; without the guard the exp map and the quaternion product would move the stored bits
/// even for a zero offset. The condition is on the offset, never on `s`.
pub fn offset_rotation(q: Quat, offset: Vec3) -> Quat {
    if offset == [0.0; 3] {
        return q;
    }
    (Quat::from_rotation_vector(offset) * q).normalized()
}

/// Pinhole lens, as a client (Blender) reports it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lens {
    pub focal_length_mm: f32,
    pub sensor_width_mm: f32,
}

impl Default for Lens {
    fn default() -> Self {
        // Blender's default camera.
        Lens {
            focal_length_mm: 50.0,
            sensor_width_mm: 36.0,
        }
    }
}

impl Lens {
    /// Horizontal field of view in radians.
    pub fn horizontal_fov(&self) -> f32 {
        2.0 * (self.sensor_width_mm * 0.5).atan2(self.focal_length_mm)
    }
}

/// The camera a style pass is staged for (SPEC.md, "Camera-referenced staging").
///
/// Only the geometry the staging work needs: where the camera is, what it looks at and how wide
/// it sees. It reaches an operator through [`OperatorContext::camera`] and nowhere else, so that
/// a pass has exactly one view: the caller resolves its camera and builds the context with it
/// ([`OperatorContext::with_camera`]).
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Camera {
    pub position: Vec3,
    /// Point the camera is aimed at.
    pub target: Vec3,
    pub lens: Lens,
}

impl Camera {
    pub fn new(position: Vec3, target: Vec3, lens: Lens) -> Camera {
        Camera {
            position,
            target,
            lens,
        }
    }

    /// Unit view direction, or `+Z` for a degenerate camera.
    pub fn forward(&self) -> Vec3 {
        let d = mocap_core::math::sub(self.target, self.position);
        if mocap_core::math::length(d) < 1e-6 {
            [0.0, 0.0, 1.0]
        } else {
            mocap_core::math::normalize(d)
        }
    }
}

/// Resolved style controls for one pass.
///
/// [`Style`] is the wire form; this is what the operators read. The latent is held here rather
/// than on the wire type: the text encoder that fills it is deferred, and widening the protocol
/// for a field nothing writes yet would freeze a layout we cannot honour.
///
/// The pass's *camera* is deliberately not here. It is geometry the caller resolves — from the
/// wire type's [`Style::view`], or from its camera *name* against the session `Calibration`, as
/// `mocap-daemon` does — and it reaches the operators through [`OperatorContext::camera`]. A
/// second copy on the controls would be a second seam with no rule for which of the two wins.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
// Every field optional, but no field this type does not have: a preset is written by hand, so a
// key nothing reads -- `camera`, which lives on the operator context and not here -- is a
// mistake to report rather than to ignore in silence.
#[serde(default, deny_unknown_fields)]
pub struct StyleParams {
    /// Style temperature in `[0, 1]`.
    pub s: f32,
    /// Style latent; empty means "no text guidance", which reads as zeros.
    pub latent: Vec<f32>,
    /// Whether the deformation operators may write squash/stretch channels.
    pub squash_stretch: bool,
}

impl StyleParams {
    /// Style controls from the wire type. The latent is zero-filled: the text encoder that would
    /// fill it from [`Style::text`] is deferred. Neither of the wire type's camera fields is
    /// read here: [`Style::camera`] is a *name*, which only the caller holding the session's
    /// cameras can resolve, and [`Style::view`] is geometry the caller prefers over that name.
    /// Both end up in the same place, and it is not here — a camera reaches an operator through
    /// [`OperatorContext::camera`] and nowhere else.
    pub fn from_protocol(style: &Style) -> StyleParams {
        StyleParams {
            s: style.s,
            latent: vec![0.0; LATENT_DIMS],
            squash_stretch: style.squash_stretch,
        }
    }

    /// The latent as a fixed-width block: missing or short latents read as zeros, longer ones are
    /// truncated, so the observation layout never depends on what the caller supplied.
    pub fn latent_or_zero(&self) -> [f32; LATENT_DIMS] {
        let mut out = [0.0; LATENT_DIMS];
        for (o, v) in out.iter_mut().zip(&self.latent) {
            *o = *v;
        }
        out
    }

    /// Whether this pass is the identity, i.e. physical realism.
    ///
    /// Exactly `s == 0.0`, not `s < eps`: `s = 0` is the regression baseline and must be
    /// reproducible, so a temperature that is merely small is still a styled pass.
    pub fn is_identity(&self) -> bool {
        self.s == 0.0
    }
}

/// Read a style preset from TOML, the form a config file or a client's preset library holds it
/// in. Every field is optional and defaults to the identity pass.
pub fn preset_from_toml(text: &str) -> Result<StyleParams, toml::de::Error> {
    toml::from_str(text)
}

/// A window of consecutive frames of one track, with the frame the pass is centred on.
///
/// Operators may rewrite every frame (time warps resample the whole window); `centre` is the
/// frame the caller wants out of the pass, and the key pose the timing operators work around.
#[derive(Clone, Debug, PartialEq)]
pub struct Window {
    pub frames: Vec<PoseFrame>,
    pub centre: usize,
}

impl Window {
    /// A window centred on its middle frame.
    pub fn new(frames: Vec<PoseFrame>) -> Window {
        let centre = frames.len() / 2;
        Window { frames, centre }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// The frame the pass is centred on, if the window is not empty.
    pub fn centre_frame(&self) -> Option<&PoseFrame> {
        self.frames.get(self.centre)
    }

    /// Normalised time in `[0, 1]` of frame `i` across the window.
    pub fn normalised(&self, i: usize) -> f32 {
        if self.frames.len() < 2 {
            0.0
        } else {
            i as f32 / (self.frames.len() - 1) as f32
        }
    }

    /// Normalised time of the centre frame.
    pub fn centre_normalised(&self) -> f32 {
        self.normalised(self.centre)
    }
}

/// What an operator may look at besides the window itself.
#[derive(Clone, Copy, Debug)]
pub struct OperatorContext<'a> {
    pub rig: &'a Rig,
    /// Frame interval in seconds.
    pub dt: f32,
    pub camera: Option<&'a Camera>,
}

impl<'a> OperatorContext<'a> {
    pub fn new(rig: &'a Rig, dt: f32) -> OperatorContext<'a> {
        OperatorContext {
            rig,
            dt,
            camera: None,
        }
    }

    pub fn with_camera(mut self, camera: Option<&'a Camera>) -> OperatorContext<'a> {
        self.camera = camera;
        self
    }
}

/// One style operator: a transformation of a window whose strength is `s`.
///
/// Contract: `apply(.., 0.0)` leaves the window bitwise unchanged, on its own and in any
/// combination with the others.
/// `Send` because a styled stage runs on the daemon's session thread: `mocap_daemon`'s
/// `Mapper` is `Send`, so anything it owns must be. Operators hold only their own causal
/// state, so this costs nothing.
pub trait Operator: Send {
    fn name(&self) -> &str;

    fn apply(&mut self, ctx: &OperatorContext, w: &mut Window, s: f32);

    /// Whether this operator writes deformation channels, and so runs only when the pass asked
    /// for squash and stretch ([`StyleParams::squash_stretch`]).
    fn writes_deformation(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_protocol_maps_temperature_and_squash_flag() {
        let style = Style {
            s: 0.75,
            text: Some("bouncy".into()),
            // Both camera seams of the wire type are set, and neither reaches the controls:
            // the camera is the caller's to resolve and lives on the operator context.
            camera: Some("Camera".into()),
            view: Some(mocap_core::protocol::CameraView {
                position: [0.0, 1.3, 4.0],
                target: [0.0, 1.1, 0.0],
                focal_length_mm: 50.0,
                sensor_width_mm: 36.0,
            }),
            squash_stretch: true,
        };
        let p = StyleParams::from_protocol(&style);
        assert_eq!(p.s, 0.75);
        assert!(p.squash_stretch);
        assert_eq!(p.latent.len(), LATENT_DIMS);
        assert!(p.latent.iter().all(|v| *v == 0.0));
        let plain = StyleParams::from_protocol(&Style::default());
        assert_eq!(plain.s, 0.0);
        assert!(!plain.squash_stretch);
    }

    #[test]
    fn latent_or_zero_is_all_zeros_without_a_latent() {
        let p = StyleParams::default();
        assert!(p.latent.is_empty());
        assert_eq!(p.latent_or_zero(), [0.0; LATENT_DIMS]);
    }

    #[test]
    fn latent_or_zero_pads_and_truncates_to_the_fixed_width() {
        let short = StyleParams {
            latent: vec![1.0, 2.0],
            ..StyleParams::default()
        };
        let got = short.latent_or_zero();
        assert_eq!(got[0], 1.0);
        assert_eq!(got[1], 2.0);
        assert!(got[2..].iter().all(|v| *v == 0.0));
        let long = StyleParams {
            latent: vec![3.0; LATENT_DIMS * 2],
            ..StyleParams::default()
        };
        assert_eq!(long.latent_or_zero(), [3.0; LATENT_DIMS]);
    }

    #[test]
    fn is_identity_is_exact_not_approximate() {
        let at = |s: f32| StyleParams {
            s,
            ..StyleParams::default()
        };
        assert!(at(0.0).is_identity());
        assert!(!at(f32::MIN_POSITIVE).is_identity());
        assert!(!at(1e-9).is_identity());
        assert!(!at(1.0).is_identity());
    }

    #[test]
    fn a_preset_round_trips_through_toml_and_defaults_to_the_identity() {
        let p = StyleParams {
            s: 0.6,
            latent: vec![0.5; LATENT_DIMS],
            squash_stretch: true,
        };
        let text = toml::to_string(&p).expect("serialisable");
        assert_eq!(preset_from_toml(&text).expect("parses"), p);
        let empty = preset_from_toml("").expect("every field is optional");
        assert!(empty.is_identity());
        assert_eq!(empty, StyleParams::default());
        assert_eq!(preset_from_toml("s = 0.3").expect("partial preset").s, 0.3);
    }

    #[test]
    fn window_centre_is_the_middle_frame() {
        let frame = |i: u64| PoseFrame {
            track_id: 0,
            frame_index: i,
            timestamp: i as f64 / 60.0,
            skeleton_id: "canonical55".into(),
            face_set: None,
            pose: mocap_core::pose::Pose::rest(1, [0.0; 3]),
            confidence: vec![],
            contacts: vec![],
        };
        let w = Window::new((0..5).map(frame).collect());
        assert_eq!(w.centre, 2);
        assert_eq!(w.centre_frame().map(|f| f.frame_index), Some(2));
        assert_eq!(w.normalised(0), 0.0);
        assert_eq!(w.normalised(4), 1.0);
        assert_eq!(w.centre_normalised(), 0.5);
        let one = Window::new(vec![frame(0)]);
        assert_eq!(one.normalised(0), 0.0);
        assert!(Window::new(vec![]).is_empty());
    }

    #[test]
    fn lens_fov_widens_as_the_focal_length_shortens() {
        let wide = Lens {
            focal_length_mm: 18.0,
            sensor_width_mm: 36.0,
        };
        assert!(wide.horizontal_fov() > Lens::default().horizontal_fov());
        let c = Camera::new([0.0, 1.0, -4.0], [0.0, 1.0, 0.0], Lens::default());
        assert_eq!(c.forward(), [0.0, 0.0, 1.0]);
        // A camera sitting on its own target still has a usable forward direction.
        assert_eq!(Camera::default().forward(), [0.0, 0.0, 1.0]);
    }
}
