//! Stage 3 of the per-camera hierarchy (SPEC.md "Hierarchy (per camera)", `VIS-2`): association
//! into stable `track_id`s, causal temporal smoothing, track lifetime across a gap, and
//! track-break events in metadata.
//!
//! | Part | What it is | Where |
//! | --- | --- | --- |
//! | Association | IoU of the predicted box against the detection box, cheapest-first greedy merging behind a gate; appearance behind the same caller-supplied-descriptor seam [`crate::fusion`] uses | [`Tracker::update`] |
//! | Smoothing | A **causal** One-Euro or constant-velocity Kalman filter per keypoint coordinate, on confidence-weighted measurements | [`Smoothing`], [`FilterOptions`] |
//! | Lifetime | A track with no measurement coasts on its velocity estimate for [`TrackConfig::max_age_frames`] frames before it is retired | [`Tracker::update`] |
//! | Breaks | A retired track and a plausible continuation of one are **reported**, never silently reassigned | [`TrackBreak`], [`TrackUpdate::apply_to`] |
//!
//! # Declared lookahead: zero
//!
//! [`LOOKAHEAD_FRAMES`] is 0 and that is asserted, not asserted-about: `tests/track.rs` runs
//! `mocap-daemon`'s method (perturb frame `p`, every output at `t < p` must be **bit-identical**,
//! tolerance exactly zero) against the tracker itself, because this crate cannot depend on the
//! daemon. Nothing here looks forward: every filter consumes one measurement at a time and
//! keeps only its own past, a gap is bridged by extrapolating the velocity estimate the past
//! already produced, and a break event is emitted on the frame the evidence for it arrives.
//! The cost of zero lookahead is the usual one and it is measured in `tests/track.rs`: on clean
//! input the filter *lags*, so it adds error where a bidirectional Transfer-mode filter would
//! not (the SPEC's "Other mode differences" is where that trade is declared).
//!
//! # Every number measured about this module is synthetic
//!
//! The measurements project canonical motion into pinhole cameras and inject an **invented**
//! noise model ([`crate::synth`]). No camera has fed this tracker; tracking a real crowd is not
//! evidenced by tracking synthetic dots. Measured noise statistics are `VIS-6`.

use crate::config::ConfigError;
use crate::fusion::{Keypoint2, ViewSubject, appearance_distance};
use crate::stages::{Smoothing, TrackConfig};
use mocap_core::stream::{Frame, Value};
use std::collections::BTreeMap;

/// Frames of future context the tracker reads: **none**. Checked by the causality harness in
/// `tests/track.rs` at tolerance zero, which is where `mocap-daemon` holds the Live path.
pub const LOOKAHEAD_FRAMES: u32 = 0;

/// The frame metadata key the break events are carried under.
///
/// `mocap_core::stream::keys` is the well-known set and this crate cannot add to it, so the key
/// is declared here; the value is an ordinary `metadata` entry, which `mocap-core` defines as a
/// free-form `map<string, Value>`. The entry is a [`Value::List`] of [`Value::Map`]s, one per
/// event, in the order they happened.
pub const TRACK_BREAKS_KEY: &str = "track_breaks";

/// An axis-aligned box in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Box2 {
    pub min: [f32; 2],
    pub max: [f32; 2],
}

impl Box2 {
    /// The tight box around the keypoints that are present; `None` if none are (a detection
    /// with no visible keypoint has no box, and is not given a zero-sized one at the origin).
    pub fn of_keypoints(keypoints: &[Option<Keypoint2>]) -> Option<Box2> {
        let mut b: Option<Box2> = None;
        for k in keypoints.iter().flatten() {
            b = Some(match b {
                None => Box2 {
                    min: k.pixel,
                    max: k.pixel,
                },
                Some(b) => Box2 {
                    min: [b.min[0].min(k.pixel[0]), b.min[1].min(k.pixel[1])],
                    max: [b.max[0].max(k.pixel[0]), b.max[1].max(k.pixel[1])],
                },
            });
        }
        b
    }

    pub fn centre(&self) -> [f32; 2] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
        ]
    }

    pub fn size(&self) -> [f32; 2] {
        [
            (self.max[0] - self.min[0]).max(0.0),
            (self.max[1] - self.min[1]).max(0.0),
        ]
    }

    pub fn area(&self) -> f32 {
        let s = self.size();
        s[0] * s[1]
    }

    pub fn translated(&self, d: [f32; 2]) -> Box2 {
        Box2 {
            min: [self.min[0] + d[0], self.min[1] + d[1]],
            max: [self.max[0] + d[0], self.max[1] + d[1]],
        }
    }

    /// Intersection over union in `[0, 1]`.
    ///
    /// A degenerate box (a person seen edge-on, or a single keypoint) has zero area and so
    /// zero IoU with anything, which would make it untrackable; the union is therefore floored
    /// at one square pixel so that two coincident degenerate boxes still read as the same
    /// subject.
    pub fn iou(&self, other: &Box2) -> f32 {
        let lo = [self.min[0].max(other.min[0]), self.min[1].max(other.min[1])];
        let hi = [self.max[0].min(other.max[0]), self.max[1].min(other.max[1])];
        let w = (hi[0] - lo[0]).max(0.0);
        let h = (hi[1] - lo[1]).max(0.0);
        let inter = w * h;
        let union = self.area() + other.area() - inter;
        if union <= 1.0 {
            // Both degenerate: overlapping at all is as much agreement as a box can express.
            return if w > 0.0 && h > 0.0 { 1.0 } else { inter };
        }
        (inter / union).clamp(0.0, 1.0)
    }
}

/// One subject as stage 0-2 handed it to the tracker, for one camera in one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    /// Per joint of the camera's topology; `None` where the joint is missing. Absent is never
    /// zero-filled, as `mocap-core` requires.
    pub keypoints: Vec<Option<Keypoint2>>,
    /// The appearance seam, exactly as in [`crate::fusion::ViewSubject`]: caller-supplied,
    /// `None` today, and ignored entirely unless [`TrackConfig::appearance_dims`] is non-zero.
    pub descriptor: Option<Vec<f32>>,
    /// The detector's box, when stage 0 supplied one. `None` means "use the keypoints".
    pub bbox: Option<Box2>,
}

impl Detection {
    pub fn new(keypoints: Vec<Option<Keypoint2>>) -> Detection {
        Detection {
            keypoints,
            descriptor: None,
            bbox: None,
        }
    }

    pub fn with_descriptor(mut self, descriptor: Vec<f32>) -> Detection {
        self.descriptor = Some(descriptor);
        self
    }

    pub fn with_box(mut self, bbox: Box2) -> Detection {
        self.bbox = Some(bbox);
        self
    }

    /// What one camera of the fusion harness produced, as a detection: the same keypoints and
    /// the same descriptor seam, so the synthetic harness drives both modules unchanged.
    pub fn from_view_subject(s: &ViewSubject) -> Detection {
        Detection {
            keypoints: s.keypoints.clone(),
            descriptor: s.descriptor.clone(),
            bbox: None,
        }
    }

    /// The box association uses: the detector's if it gave one, otherwise the keypoints'.
    pub fn box2(&self) -> Option<Box2> {
        self.bbox.or_else(|| Box2::of_keypoints(&self.keypoints))
    }

    /// Keypoints that are present.
    pub fn observed(&self) -> usize {
        self.keypoints.iter().flatten().count()
    }
}

/// Tuning of the smoothing filter. Every field is causal by construction: all of them weight
/// *this* measurement against the filter's own past.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilterOptions {
    /// One-Euro: cutoff at zero speed, Hz. Lower smooths a standing subject harder.
    pub min_cutoff_hz: f32,
    /// One-Euro: Hz of cutoff per pixel/second of estimated speed. This is what trades jitter
    /// against lag, and the trade is measured rather than asserted.
    pub beta: f32,
    /// One-Euro: cutoff of the speed estimate itself, Hz.
    pub derivative_cutoff_hz: f32,
    /// Cutoff of the *association* prediction's velocity estimate, Hz -- the low pass on the
    /// measured box centre's finite difference. Higher follows an accelerating subject sooner
    /// at the cost of letting detection noise into the predicted box; the acceleration a track
    /// survives is a direct consequence and is measured in `tests/track.rs`.
    pub velocity_cutoff_hz: f32,
    /// Kalman: acceleration standard deviation of the process model, px/s^2.
    pub accel_std_px: f32,
    /// Kalman: measurement standard deviation at confidence 1, px. The actual measurement
    /// variance is this divided by the reported confidence, which is how "confidence-weighted
    /// measurements" is implemented on this branch.
    pub measurement_std_px: f32,
    /// Floor on the confidence a measurement is weighted by, so a zero-confidence keypoint
    /// cannot divide by zero (Kalman) or freeze the filter outright (One-Euro).
    pub min_confidence: f32,
}

impl Default for FilterOptions {
    fn default() -> FilterOptions {
        FilterOptions {
            min_cutoff_hz: 1.0,
            // Swept in `tests/track.rs`: 0.4 Hz of cutoff per px/s is the end of the sweep
            // where One-Euro stops costing more lag than the jitter it removes at the walking
            // speeds the harness generates.
            beta: 0.4,
            derivative_cutoff_hz: 1.0,
            velocity_cutoff_hz: 5.0,
            // Swept in `tests/track.rs` against the harness's jitter levels: at 2000 px/s^2
            // and a 3 px measurement the Kalman branch costs 0.6 px of lag on clean input and
            // wins from about 3 px of jitter upwards.
            accel_std_px: 2000.0,
            measurement_std_px: 3.0,
            min_confidence: 0.05,
        }
    }
}

/// One-Euro's smoothing factor for a cutoff and a timestep.
fn alpha(cutoff_hz: f32, dt: f32) -> f32 {
    let tau = 1.0 / (std::f32::consts::TAU * cutoff_hz.max(1e-4));
    (dt / (tau + dt)).clamp(0.0, 1.0)
}

/// One scalar coordinate's filter state. Three branches so that [`Smoothing`]'s three variants
/// are all implemented rather than two implemented and one declared.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Coord {
    /// [`Smoothing::None`]: the measurement, with a finite-difference velocity so that the
    /// track can still coast through a gap.
    Hold { x: f32, v: f32 },
    /// [`Smoothing::OneEuro`]: a low-pass whose cutoff rises with the estimated speed.
    Euro { x: f32, v: f32 },
    /// [`Smoothing::Kalman`]: constant-velocity, position measured.
    Kalman { x: f32, v: f32, p: [[f32; 2]; 2] },
}

impl Coord {
    fn seed(kind: Smoothing, x: f32, o: &FilterOptions) -> Coord {
        match kind {
            Smoothing::None => Coord::Hold { x, v: 0.0 },
            Smoothing::OneEuro => Coord::Euro { x, v: 0.0 },
            Smoothing::Kalman => Coord::Kalman {
                x,
                v: 0.0,
                // The seed is one measurement: its position is known to the measurement noise
                // and its velocity is not known at all.
                p: [
                    [o.measurement_std_px * o.measurement_std_px, 0.0],
                    [0.0, (10.0 * o.accel_std_px).max(1.0)],
                ],
            },
        }
    }

    fn value(&self) -> f32 {
        match self {
            Coord::Hold { x, .. } | Coord::Euro { x, .. } | Coord::Kalman { x, .. } => *x,
        }
    }

    /// Fold in one measurement, weighted by `confidence`. Reads nothing but its own state.
    fn update(&mut self, measurement: f32, dt: f32, confidence: f32, o: &FilterOptions) {
        let c = confidence.clamp(o.min_confidence, 1.0);
        match self {
            Coord::Hold { x, v } => {
                *v = (measurement - *x) / dt;
                *x = measurement;
            }
            Coord::Euro { x, v } => {
                let raw = (measurement - *x) / dt;
                let ad = alpha(o.derivative_cutoff_hz, dt);
                *v += ad * (raw - *v);
                let cutoff = o.min_cutoff_hz + o.beta * v.abs();
                // Confidence scales the gain: a keypoint the detector doubts moves the
                // estimate less, which is the "confidence-weighted measurement" the SPEC asks
                // for, expressed in the only parameter One-Euro has.
                let a = (alpha(cutoff, dt) * c).clamp(0.0, 1.0);
                *x += a * (measurement - *x);
            }
            Coord::Kalman { x, v, p } => {
                predict_kalman(x, v, p, dt, o);
                let r = (o.measurement_std_px / c).powi(2);
                let s = p[0][0] + r;
                if s <= 0.0 {
                    return;
                }
                let k = [p[0][0] / s, p[1][0] / s];
                let residual = measurement - *x;
                *x += k[0] * residual;
                *v += k[1] * residual;
                let (p00, p01) = (p[0][0], p[0][1]);
                let (p10, p11) = (p[1][0], p[1][1]);
                *p = [
                    [p00 - k[0] * p00, p01 - k[0] * p01],
                    [p10 - k[1] * p00, p11 - k[1] * p01],
                ];
            }
        }
    }

    /// Advance with no measurement: constant-velocity extrapolation, which is what keeps an
    /// occluded track's box over the subject instead of over where it stood.
    fn coast(&mut self, dt: f32, o: &FilterOptions) {
        match self {
            Coord::Hold { x, v } | Coord::Euro { x, v } => *x += *v * dt,
            Coord::Kalman { x, v, p } => predict_kalman(x, v, p, dt, o),
        }
    }
}

/// The constant-velocity prediction step, shared by the measured and the coasting path so the
/// two cannot drift apart.
fn predict_kalman(x: &mut f32, v: &mut f32, p: &mut [[f32; 2]; 2], dt: f32, o: &FilterOptions) {
    *x += *v * dt;
    let (p00, p01, p10, p11) = (p[0][0], p[0][1], p[1][0], p[1][1]);
    let a = o.accel_std_px * o.accel_std_px;
    *p = [
        [
            p00 + dt * (p01 + p10) + dt * dt * p11 + a * dt.powi(4) / 4.0,
            p01 + dt * p11 + a * dt.powi(3) / 2.0,
        ],
        [p10 + dt * p11 + a * dt.powi(3) / 2.0, p11 + a * dt * dt],
    ];
}

/// One keypoint's two coordinates plus the confidence last reported for it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct JointFilter {
    x: Coord,
    y: Coord,
    confidence: f32,
}

impl JointFilter {
    fn seed(kind: Smoothing, k: Keypoint2, o: &FilterOptions) -> JointFilter {
        JointFilter {
            x: Coord::seed(kind, k.pixel[0], o),
            y: Coord::seed(kind, k.pixel[1], o),
            confidence: k.confidence,
        }
    }

    fn update(&mut self, k: Keypoint2, dt: f32, o: &FilterOptions) {
        self.x.update(k.pixel[0], dt, k.confidence, o);
        self.y.update(k.pixel[1], dt, k.confidence, o);
        self.confidence = k.confidence;
    }

    fn coast(&mut self, dt: f32, o: &FilterOptions) {
        self.x.coast(dt, o);
        self.y.coast(dt, o);
    }

    fn keypoint(&self) -> Keypoint2 {
        Keypoint2::new([self.x.value(), self.y.value()], self.confidence)
    }
}

/// Why a `track_id` stopped being used, or started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackBreakKind {
    /// The track went unmeasured for longer than [`TrackConfig::max_age_frames`] and was
    /// retired. Its id is never reused.
    Lost,
    /// A new track was created whose box is where a recently retired track was heading, so it
    /// is probably the same subject with a new id. The tracker **says so** instead of quietly
    /// resurrecting the old id, which is the behaviour the SPEC's "identity switches" row asks
    /// for: a consumer that must stitch the two halves has the evidence to.
    Reassigned,
}

impl TrackBreakKind {
    pub fn as_str(self) -> &'static str {
        match self {
            TrackBreakKind::Lost => "lost",
            TrackBreakKind::Reassigned => "reassigned",
        }
    }

    pub fn parse(s: &str) -> Option<TrackBreakKind> {
        match s {
            "lost" => Some(TrackBreakKind::Lost),
            "reassigned" => Some(TrackBreakKind::Reassigned),
            _ => None,
        }
    }
}

/// One track-break event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackBreak {
    pub kind: TrackBreakKind,
    /// The track the event is about: the one retired ([`TrackBreakKind::Lost`]) or the one just
    /// created ([`TrackBreakKind::Reassigned`]).
    pub track_id: u64,
    /// The id this one probably continues; `Some` only for [`TrackBreakKind::Reassigned`].
    pub previous_track_id: Option<u64>,
    /// The frame the event was emitted on.
    pub frame_index: u64,
    /// Frames between the last measurement of the older track and this frame.
    pub gap_frames: u64,
}

impl TrackBreak {
    /// The event as a `mocap-core` metadata value.
    pub fn to_value(self) -> Value {
        let mut m = BTreeMap::new();
        m.insert("kind".into(), Value::Text(self.kind.as_str().into()));
        m.insert("track_id".into(), Value::Int(self.track_id as i64));
        if let Some(p) = self.previous_track_id {
            m.insert("previous_track_id".into(), Value::Int(p as i64));
        }
        m.insert("frame_index".into(), Value::Int(self.frame_index as i64));
        m.insert("gap_frames".into(), Value::Int(self.gap_frames as i64));
        Value::Map(m)
    }

    /// The inverse of [`TrackBreak::to_value`]; `None` if the entry is not one of these events.
    pub fn from_value(v: &Value) -> Option<TrackBreak> {
        let Value::Map(m) = v else { return None };
        let int = |k: &str| match m.get(k) {
            Some(Value::Int(i)) => Some(*i as u64),
            _ => None,
        };
        Some(TrackBreak {
            kind: TrackBreakKind::parse(m.get("kind")?.as_str()?)?,
            track_id: int("track_id")?,
            previous_track_id: int("previous_track_id"),
            frame_index: int("frame_index")?,
            gap_frames: int("gap_frames")?,
        })
    }
}

/// Append break events to a frame's metadata under [`TRACK_BREAKS_KEY`], keeping any already
/// there (a frame may carry events from more than one camera's tracker).
pub fn write_breaks(frame: &mut Frame, breaks: &[TrackBreak]) {
    if breaks.is_empty() {
        return;
    }
    let mut list = match frame.metadata.remove(TRACK_BREAKS_KEY) {
        Some(Value::List(l)) => l,
        Some(other) => vec![other],
        None => vec![],
    };
    list.extend(breaks.iter().map(|b| b.to_value()));
    frame
        .metadata
        .insert(TRACK_BREAKS_KEY.into(), Value::List(list));
}

/// The break events a frame carries, in order. Entries that are not events are skipped rather
/// than guessed at.
pub fn breaks_of(frame: &Frame) -> Vec<TrackBreak> {
    match frame.metadata.get(TRACK_BREAKS_KEY) {
        Some(Value::List(l)) => l.iter().filter_map(TrackBreak::from_value).collect(),
        _ => vec![],
    }
}

/// What the tracker holds for one live track, as a caller may read it.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackOutput {
    pub track_id: u64,
    /// Smoothed keypoints: the measured ones filtered, the unmeasured ones extrapolated.
    pub keypoints: Vec<Option<Keypoint2>>,
    /// The box the next frame's association is gated against: this frame's measurement, or the
    /// last measured one carried forward on the velocity estimate. **Not** the smoothed
    /// keypoints' box, for the measured reason in [`Tracker::update`].
    pub bbox: Option<Box2>,
    /// Mean keypoint velocity, px/s, from the filter's own past.
    pub velocity_px_s: [f32; 2],
    /// Frames since the last measurement: 0 if this frame measured it.
    pub age: u64,
    /// Measurements this track has ever had.
    pub hits: u64,
    /// Whether this frame's detections included this track.
    pub measured: bool,
}

/// One frame of tracking.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackUpdate {
    pub frame_index: u64,
    /// Per input detection, the track it was assigned. `None` never happens today -- an
    /// unmatched detection starts a track -- but the shape leaves room for a detector gate.
    pub assignments: Vec<Option<u64>>,
    /// Every live track after this frame, measured or coasting, in id order.
    pub tracks: Vec<TrackOutput>,
    /// Breaks this frame produced, in the order they happened.
    pub breaks: Vec<TrackBreak>,
}

impl TrackUpdate {
    pub fn track(&self, track_id: u64) -> Option<&TrackOutput> {
        self.tracks.iter().find(|t| t.track_id == track_id)
    }

    /// Relabel a frame's subjects with the ids this update assigned and record the breaks in
    /// its metadata.
    ///
    /// The frame's subjects must be in the detection order this update was built from. If they
    /// are not the same length nothing is changed and this returns `false`: relabelling by a
    /// mismatched index is precisely the silent identity switch this module exists to report.
    pub fn apply_to(&self, frame: &mut Frame) -> bool {
        if frame.subjects.len() != self.assignments.len() {
            return false;
        }
        for (s, a) in frame.subjects.iter_mut().zip(&self.assignments) {
            if let Some(id) = a {
                s.track_id = *id;
            }
        }
        write_breaks(frame, &self.breaks);
        true
    }
}

/// Tuning of [`Tracker`].
#[derive(Clone, Debug, PartialEq)]
pub struct TrackOptions {
    /// The declared stage-3 config: the IoU gate, the embedding width, the track lifetime and
    /// which filter to run.
    pub config: TrackConfig,
    pub filter: FilterOptions,
    /// IoU-cost units one unit of descriptor cosine distance is worth. 0 (the default) ranks on
    /// IoU alone. Appearance **ranks** pairs; the IoU gate alone vetoes them, exactly as in
    /// [`crate::fusion`], so a descriptor cannot conjure an association out of no overlap.
    pub appearance_weight: f32,
    /// How long a retired track is remembered, for attributing a [`TrackBreakKind::Reassigned`]
    /// event to it. Zero reports no reassignments at all.
    pub break_memory_frames: u64,
    /// Timestep used for the first frame, and whenever the timestamps do not advance.
    pub nominal_dt: f32,
}

impl Default for TrackOptions {
    fn default() -> TrackOptions {
        TrackOptions {
            config: TrackConfig::default(),
            filter: FilterOptions::default(),
            appearance_weight: 0.0,
            break_memory_frames: 60,
            nominal_dt: 1.0 / 30.0,
        }
    }
}

/// A retired track, remembered only long enough to attribute a reassignment to it.
#[derive(Clone, Copy, Debug)]
struct Retired {
    track_id: u64,
    bbox: Option<Box2>,
    velocity_px_s: [f32; 2],
    last_seen: u64,
    retired_at: u64,
}

#[derive(Clone, Debug)]
struct Track {
    id: u64,
    filters: Vec<Option<JointFilter>>,
    descriptor: Option<Vec<f32>>,
    /// The box association is gated on: the last measured box, carried forward on
    /// [`Track::velocity_px_s`] for every frame that did not measure it. Deliberately not the
    /// smoothed keypoints' box -- see [`Tracker::update`].
    bbox: Option<Box2>,
    /// The last box actually *measured*, never carried forward, and the time since it was
    /// measured. The velocity estimate is a difference of measurements: differencing against
    /// the carried-forward box instead would read a perfect prediction as zero motion and
    /// decay the estimate to nothing across a gap.
    measured_box: Option<Box2>,
    since_measured: f32,
    /// Low-passed velocity of the measured box centre, px/s.
    velocity_px_s: [f32; 2],
    last_seen: u64,
    age: u64,
    hits: u64,
}

impl Track {
    fn keypoints(&self) -> Vec<Option<Keypoint2>> {
        self.filters
            .iter()
            .map(|f| f.map(|f| f.keypoint()))
            .collect()
    }

    /// Fold in a measured box: the box itself becomes the association box, and its centre's
    /// finite difference updates the velocity estimate. The first difference a track ever sees
    /// is taken as the velocity outright -- there is nothing to low-pass it against, and a
    /// track that starts out believing it is stationary cannot predict its second frame.
    fn observe_box(&mut self, bbox: Option<Box2>, velocity_cutoff_hz: f32) {
        let Some(new) = bbox else {
            return;
        };
        if let Some(old) = self.measured_box {
            let elapsed = self.since_measured.max(1e-4);
            let (a, b) = (new.centre(), old.centre());
            let raw = [(a[0] - b[0]) / elapsed, (a[1] - b[1]) / elapsed];
            if self.hits <= 1 {
                self.velocity_px_s = raw;
            } else {
                let ad = alpha(velocity_cutoff_hz, elapsed);
                for (v, raw) in self.velocity_px_s.iter_mut().zip(raw) {
                    *v += ad * (raw - *v);
                }
            }
        }
        self.measured_box = Some(new);
        self.since_measured = 0.0;
        self.bbox = Some(new);
    }

    fn output(&self, measured: bool) -> TrackOutput {
        TrackOutput {
            track_id: self.id,
            keypoints: self.keypoints(),
            bbox: self.bbox,
            velocity_px_s: self.velocity_px_s,
            age: self.age,
            hits: self.hits,
            measured,
        }
    }
}

/// Stage 3 for one camera: detections in, stable `track_id`s and smoothed keypoints out.
///
/// Causal by construction (see the module docs): [`Tracker::update`] is called once per frame in
/// order and sees only that frame.
#[derive(Clone, Debug)]
pub struct Tracker {
    opts: TrackOptions,
    tracks: Vec<Track>,
    retired: Vec<Retired>,
    next_id: u64,
    last_timestamp: Option<f64>,
}

impl Tracker {
    /// Validates the stage-3 config first, so an unusable IoU gate or a zero lifetime is
    /// refused here rather than producing a tracker that starts a track per frame.
    pub fn new(opts: TrackOptions) -> Result<Tracker, ConfigError> {
        opts.config.validate()?;
        Ok(Tracker {
            opts,
            tracks: vec![],
            retired: vec![],
            next_id: 1,
            last_timestamp: None,
        })
    }

    /// The default stage-3 config with the default filter.
    pub fn with_defaults() -> Tracker {
        Tracker::new(TrackOptions::default()).expect("the default TrackConfig is valid")
    }

    pub fn options(&self) -> &TrackOptions {
        &self.opts
    }

    /// Live tracks, in id order.
    pub fn tracks(&self) -> Vec<TrackOutput> {
        self.tracks.iter().map(|t| t.output(t.age == 0)).collect()
    }

    /// The descriptor comparison, or `None` when the seam is unused: either the config declares
    /// no embedding, the weight is zero, a side is absent, or the widths disagree with the
    /// declared [`TrackConfig::appearance_dims`].
    fn appearance(&self, a: Option<&Vec<f32>>, b: Option<&Vec<f32>>) -> Option<f32> {
        let dims = self.opts.config.appearance_dims;
        if dims == 0 || self.opts.appearance_weight == 0.0 {
            return None;
        }
        let (a, b) = (a?, b?);
        if a.len() != dims || b.len() != dims {
            return None;
        }
        appearance_distance(Some(a), Some(b))
    }

    /// One frame. `frame_index` and `timestamp` are the frame's own, in the session clock.
    pub fn update(
        &mut self,
        frame_index: u64,
        timestamp: f64,
        detections: &[Detection],
    ) -> TrackUpdate {
        let dt = match self.last_timestamp {
            Some(prev) if timestamp > prev => (timestamp - prev) as f32,
            _ => self.opts.nominal_dt,
        }
        .max(1e-4);
        self.last_timestamp = Some(timestamp);
        let kind = self.opts.config.smoothing;
        let filter = self.opts.filter;

        // Predict: every live track's *measured* box moves on the velocity its own past
        // produced. This is what makes a track survive a gap over a moving subject, and it
        // reads no future.
        //
        // Association is gated on the measured box and never on the smoothed keypoints' box,
        // because the filter lags and the lag tightens the gate. The first version of this
        // module did gate on the smoothed box, and the largest survivable step came out
        // between 20 and 40 px/frame instead of the gate's own 43 (which `tests/track.rs`
        // pins): the filter would have been silently deciding how fast a subject may move.
        let predicted: Vec<Option<Box2>> = self
            .tracks
            .iter()
            .map(|t| {
                t.bbox
                    .map(|b| b.translated([t.velocity_px_s[0] * dt, t.velocity_px_s[1] * dt]))
            })
            .collect();

        // Gated candidate pairs, cheapest first. Greedy, for the reason `fusion::associate`
        // gives: a complete assignment would pair a detection with whatever is left over, and a
        // wrong match is worse than an unmatched detection the caller can see.
        let mut pairs: Vec<(f32, usize, usize)> = vec![];
        for (ti, t) in self.tracks.iter().enumerate() {
            let Some(pb) = predicted[ti] else { continue };
            for (di, d) in detections.iter().enumerate() {
                let Some(db) = d.box2() else { continue };
                let iou = pb.iou(&db);
                if iou < self.opts.config.iou_threshold {
                    continue;
                }
                let app = self.appearance(t.descriptor.as_ref(), d.descriptor.as_ref());
                let cost = (1.0 - iou) + self.opts.appearance_weight * app.unwrap_or(0.0);
                pairs.push((cost, ti, di));
            }
        }
        pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut track_of_det: Vec<Option<usize>> = vec![None; detections.len()];
        let mut det_of_track: Vec<Option<usize>> = vec![None; self.tracks.len()];
        for (_, ti, di) in pairs {
            if det_of_track[ti].is_some() || track_of_det[di].is_some() {
                continue;
            }
            det_of_track[ti] = Some(di);
            track_of_det[di] = Some(ti);
        }

        // Matched tracks absorb their measurement; unmatched ones coast and age.
        let mut breaks = vec![];
        let mut retire: Vec<usize> = vec![];
        for (ti, t) in self.tracks.iter_mut().enumerate() {
            match det_of_track[ti] {
                Some(di) => {
                    let d = &detections[di];
                    if t.filters.len() != d.keypoints.len() {
                        t.filters.resize(d.keypoints.len(), None);
                    }
                    for (f, k) in t.filters.iter_mut().zip(&d.keypoints) {
                        match (f.as_mut(), k) {
                            (Some(f), Some(k)) => f.update(*k, dt, &filter),
                            // A joint that comes back after an absence is re-seeded rather
                            // than smoothed towards from a stale position.
                            (None, Some(k)) => *f = Some(JointFilter::seed(kind, *k, &filter)),
                            (Some(f), None) => f.coast(dt, &filter),
                            (None, None) => {}
                        }
                    }
                    if d.descriptor.is_some() {
                        t.descriptor = d.descriptor.clone();
                    }
                    t.since_measured += dt;
                    t.observe_box(d.box2(), filter.velocity_cutoff_hz);
                    t.age = 0;
                    t.hits += 1;
                    t.last_seen = frame_index;
                }
                None => {
                    for f in t.filters.iter_mut().flatten() {
                        f.coast(dt, &filter);
                    }
                    t.age += 1;
                    t.since_measured += dt;
                    t.bbox = t
                        .bbox
                        .map(|b| b.translated([t.velocity_px_s[0] * dt, t.velocity_px_s[1] * dt]));
                    if t.age > self.opts.config.max_age_frames as u64 {
                        retire.push(ti);
                    }
                }
            }
        }

        // Ids by the index association used, taken *before* any retirement reshuffles the
        // vector: a track retired this frame sits in front of tracks that were matched.
        let id_of_index: Vec<u64> = self.tracks.iter().map(|t| t.id).collect();

        for &ti in retire.iter().rev() {
            let t = self.tracks.remove(ti);
            breaks.push(TrackBreak {
                kind: TrackBreakKind::Lost,
                track_id: t.id,
                previous_track_id: None,
                frame_index,
                gap_frames: frame_index.saturating_sub(t.last_seen),
            });
            self.retired.push(Retired {
                track_id: t.id,
                bbox: t.bbox,
                velocity_px_s: t.velocity_px_s,
                last_seen: t.last_seen,
                retired_at: frame_index,
            });
        }
        self.retired
            .retain(|r| frame_index.saturating_sub(r.retired_at) <= self.opts.break_memory_frames);

        // Unmatched detections start tracks. A new track over a recently retired one's
        // predicted box is reported as a reassignment rather than given the old id back: the
        // evidence that they are the same subject is an overlap, which is exactly the evidence
        // that was not good enough to keep the track alive.
        let mut assignments: Vec<Option<u64>> = vec![None; detections.len()];
        for (di, d) in detections.iter().enumerate() {
            if let Some(ti) = track_of_det[di] {
                assignments[di] = Some(id_of_index[ti]);
                continue;
            }
            let id = self.next_id;
            self.next_id += 1;
            let filters: Vec<Option<JointFilter>> = d
                .keypoints
                .iter()
                .map(|k| k.map(|k| JointFilter::seed(kind, k, &filter)))
                .collect();
            let t = Track {
                id,
                filters,
                descriptor: d.descriptor.clone(),
                bbox: d.box2(),
                measured_box: d.box2(),
                since_measured: 0.0,
                velocity_px_s: [0.0, 0.0],
                last_seen: frame_index,
                age: 0,
                hits: 1,
            };
            if let Some(previous) = self.continuation_of(d, frame_index) {
                breaks.push(TrackBreak {
                    kind: TrackBreakKind::Reassigned,
                    track_id: id,
                    previous_track_id: Some(previous.0),
                    frame_index,
                    gap_frames: frame_index.saturating_sub(previous.1),
                });
                self.retired.retain(|r| r.track_id != previous.0);
            }
            assignments[di] = Some(id);
            self.tracks.push(t);
        }

        self.tracks.sort_by_key(|t| t.id);
        let measured: Vec<u64> = assignments.iter().flatten().copied().collect();
        TrackUpdate {
            frame_index,
            assignments,
            tracks: self
                .tracks
                .iter()
                .map(|t| t.output(measured.contains(&t.id)))
                .collect(),
            breaks,
        }
    }

    /// The retired track this detection most plausibly continues: `(id, last_seen)`, by IoU of
    /// the detection against the retired box carried forward on its last velocity, gated by the
    /// same IoU threshold association uses.
    fn continuation_of(&self, d: &Detection, frame_index: u64) -> Option<(u64, u64)> {
        let db = d.box2()?;
        let mut best: Option<(f32, u64, u64)> = None;
        for r in &self.retired {
            let Some(rb) = r.bbox else { continue };
            let gap = frame_index.saturating_sub(r.retired_at) as f32;
            let dt = self.opts.nominal_dt * gap;
            let moved = rb.translated([r.velocity_px_s[0] * dt, r.velocity_px_s[1] * dt]);
            let iou = moved.iou(&db);
            if iou < self.opts.config.iou_threshold {
                continue;
            }
            let better = match best {
                None => true,
                Some((b, _, _)) => iou > b,
            };
            if better {
                best = Some((iou, r.track_id, r.last_seen));
            }
        }
        best.map(|(_, id, seen)| (id, seen))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kp(x: f32, y: f32) -> Option<Keypoint2> {
        Some(Keypoint2::new([x, y], 1.0))
    }

    /// A square box as four corner keypoints, so a detection is one line to write.
    fn square(cx: f32, cy: f32, half: f32) -> Detection {
        Detection::new(vec![
            kp(cx - half, cy - half),
            kp(cx + half, cy - half),
            kp(cx - half, cy + half),
            kp(cx + half, cy + half),
        ])
    }

    #[test]
    fn iou_is_the_usual_one_and_survives_a_degenerate_box() {
        let a = Box2 {
            min: [0.0, 0.0],
            max: [10.0, 10.0],
        };
        assert_eq!(a.iou(&a), 1.0);
        let shifted = a.translated([5.0, 0.0]);
        // Intersection 50, union 150.
        assert!(
            (a.iou(&shifted) - 1.0 / 3.0).abs() < 1e-6,
            "{}",
            a.iou(&shifted)
        );
        let apart = a.translated([100.0, 0.0]);
        assert_eq!(a.iou(&apart), 0.0);
        // A single point has no area, and two coincident points are still the same subject.
        let p = Box2 {
            min: [3.0, 3.0],
            max: [3.0, 3.0],
        };
        assert_eq!(p.iou(&p), 0.0);
        assert_eq!(a.iou(&p), 0.0);
    }

    #[test]
    fn a_box_comes_from_the_keypoints_that_are_present() {
        let d = Detection::new(vec![kp(1.0, 2.0), None, kp(5.0, 1.0)]);
        let b = d.box2().expect("two keypoints");
        assert_eq!(b.min, [1.0, 1.0]);
        assert_eq!(b.max, [5.0, 2.0]);
        assert_eq!(d.observed(), 2);
        // No keypoint at all is no box, not a box at the origin.
        assert!(Detection::new(vec![None, None]).box2().is_none());
        // A detector box wins over the keypoints', since that is what stage 0 gated on.
        let given = Box2 {
            min: [0.0, 0.0],
            max: [9.0, 9.0],
        };
        assert_eq!(d.clone().with_box(given).box2(), Some(given));
    }

    #[test]
    fn a_still_subject_keeps_one_id_under_every_filter() {
        for kind in [Smoothing::None, Smoothing::OneEuro, Smoothing::Kalman] {
            let mut tr = Tracker::new(TrackOptions {
                config: TrackConfig {
                    smoothing: kind,
                    ..TrackConfig::default()
                },
                ..TrackOptions::default()
            })
            .expect("valid");
            let mut ids = vec![];
            for f in 0..20u64 {
                let u = tr.update(f, f as f64 / 30.0, &[square(100.0, 100.0, 20.0)]);
                assert!(u.breaks.is_empty(), "{kind:?} broke a still track");
                ids.push(u.assignments[0].expect("assigned"));
            }
            assert!(ids.iter().all(|i| *i == ids[0]), "{kind:?}: {ids:?}");
        }
    }

    #[test]
    fn an_invalid_stage_three_config_is_refused_at_construction() {
        let bad = TrackOptions {
            config: TrackConfig {
                max_age_frames: 0,
                ..TrackConfig::default()
            },
            ..TrackOptions::default()
        };
        let e = Tracker::new(bad).expect_err("a zero lifetime is unusable");
        assert!(format!("{e}").contains("max_age_frames"), "{e}");
    }

    #[test]
    fn the_filters_reduce_jitter_and_the_pass_through_does_not() {
        // A standing subject, 4 px of deterministic zig-zag: smoothing should cut it, and
        // `Smoothing::None` should reproduce it exactly, which is what makes it a baseline.
        for (kind, want) in [
            (Smoothing::None, false),
            (Smoothing::OneEuro, true),
            (Smoothing::Kalman, true),
        ] {
            let mut tr = Tracker::new(TrackOptions {
                config: TrackConfig {
                    smoothing: kind,
                    ..TrackConfig::default()
                },
                ..TrackOptions::default()
            })
            .expect("valid");
            let mut err = 0.0f32;
            let mut n = 0.0f32;
            for f in 0..40u64 {
                let wobble = if f % 2 == 0 { 4.0 } else { -4.0 };
                let u = tr.update(f, f as f64 / 30.0, &[square(100.0 + wobble, 100.0, 20.0)]);
                if f >= 10 {
                    let k = u.tracks[0].keypoints[0].expect("keypoint");
                    err += (k.pixel[0] - 80.0).abs();
                    n += 1.0;
                }
            }
            let mean = err / n;
            if want {
                assert!(mean < 3.0, "{kind:?} smoothed nothing: {mean} px");
            } else {
                assert!(
                    (mean - 4.0).abs() < 1e-3,
                    "{kind:?} is not pass-through: {mean} px"
                );
            }
        }
    }

    #[test]
    fn a_break_event_round_trips_through_frame_metadata() {
        let events = [
            TrackBreak {
                kind: TrackBreakKind::Lost,
                track_id: 7,
                previous_track_id: None,
                frame_index: 12,
                gap_frames: 31,
            },
            TrackBreak {
                kind: TrackBreakKind::Reassigned,
                track_id: 8,
                previous_track_id: Some(7),
                frame_index: 12,
                gap_frames: 33,
            },
        ];
        let mut frame = Frame::new("s", 12, 0.4);
        write_breaks(&mut frame, &events);
        assert_eq!(breaks_of(&frame), events);
        // Appending keeps what a second camera's tracker already put there.
        write_breaks(&mut frame, &events[..1]);
        assert_eq!(breaks_of(&frame).len(), 3);
        // The key is an ordinary metadata entry, so a consumer that does not know it is
        // unaffected, and one that does gets a list.
        assert!(matches!(
            frame.metadata.get(TRACK_BREAKS_KEY),
            Some(Value::List(_))
        ));
    }

    #[test]
    fn apply_to_refuses_a_frame_whose_subjects_are_not_the_detections() {
        let mut tr = Tracker::with_defaults();
        let u = tr.update(0, 0.0, &[square(100.0, 100.0, 20.0)]);
        let mut frame = Frame::new("s", 0, 0.0);
        assert!(!u.apply_to(&mut frame), "no subjects, one detection");
        assert!(frame.metadata.is_empty());
        frame.subjects.push(mocap_core::stream::Subject::new(0));
        assert!(u.apply_to(&mut frame));
        assert_eq!(frame.subjects[0].track_id, u.assignments[0].unwrap());
    }

    #[test]
    fn a_retirement_does_not_renumber_the_tracks_matched_in_the_same_frame() {
        // The retired track sits in front of a matched one, so anything that read the matched
        // track by the index association used would hand out the wrong id -- or panic.
        let mut tr = Tracker::new(TrackOptions {
            config: TrackConfig {
                max_age_frames: 2,
                ..TrackConfig::default()
            },
            ..TrackOptions::default()
        })
        .expect("valid");
        let (left, right) = (square(100.0, 100.0, 20.0), square(500.0, 100.0, 20.0));
        let both = [left.clone(), right.clone()];
        let first = tr.update(0, 0.0, &both);
        let (a, b) = (
            first.assignments[0].expect("a"),
            first.assignments[1].expect("b"),
        );
        assert!(a < b, "the left subject was seen first: {a} {b}");
        // The left subject disappears; the right one is measured every frame, including the
        // frame the left track is retired on.
        let mut ids = vec![];
        let mut breaks = vec![];
        for f in 1..6u64 {
            let u = tr.update(f, f as f64 / 30.0, std::slice::from_ref(&right));
            ids.push(u.assignments[0].expect("the right subject is still there"));
            breaks.extend(u.breaks);
        }
        assert!(
            ids.iter().all(|i| *i == b),
            "the right subject was renumbered: {ids:?}"
        );
        assert_eq!(breaks.len(), 1, "{breaks:?}");
        assert_eq!(breaks[0].kind, TrackBreakKind::Lost);
        assert_eq!(breaks[0].track_id, a);
    }

    #[test]
    fn the_appearance_seam_is_off_unless_both_knobs_are_set() {
        // Declared width 0 (or weight 0) means the descriptor is not consulted at all, which is
        // the default and the state of this repo: there is no embedding model.
        let off = Tracker::with_defaults();
        assert!(
            off.appearance(Some(&vec![1.0, 0.0]), Some(&vec![0.0, 1.0]))
                .is_none()
        );
        let on = Tracker::new(TrackOptions {
            config: TrackConfig {
                appearance_dims: 2,
                ..TrackConfig::default()
            },
            appearance_weight: 1.0,
            ..TrackOptions::default()
        })
        .expect("valid");
        let d = on
            .appearance(Some(&vec![1.0, 0.0]), Some(&vec![0.0, 1.0]))
            .expect("orthogonal descriptors");
        assert!((d - 1.0).abs() < 1e-6, "{d}");
        // A width that disagrees with the declared one is not compared rather than compared
        // wrongly.
        assert!(on.appearance(Some(&vec![1.0]), Some(&vec![1.0])).is_none());
    }
}
