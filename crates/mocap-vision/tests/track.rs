//! The stage-3 tracking measurements (SPEC.md "Hierarchy (per camera)", `VIS-2`).
//!
//! Every number this file prints or asserts comes from **synthetic projections of canonical
//! motion with an invented noise model** ([`mocap_vision::synth`]), or from boxes written down by
//! hand. No camera has fed this tracker, and tracking two synthetic walkers is not evidence
//! about tracking a real crowd. A tracker that never switches identity has not been tested, so
//! the conditions under which this one does are found here rather than in the field.
//!
//! Run with `cargo test -p mocap-vision --test track -- --nocapture` to see the numbers.

use mocap_core::calibration::Calibration;
use mocap_core::pose::Pose;
use mocap_core::stream::{Frame, Subject};
use mocap_rig::rig::Rig;
use mocap_vision::fusion::Keypoint2;
use mocap_vision::stages::{Smoothing, TrackConfig};
use mocap_vision::synth::{self, ErrorModel, Renderer};
use mocap_vision::track::{
    Box2, Detection, FilterOptions, LOOKAHEAD_FRAMES, TrackBreakKind, TrackOptions, TrackOutput,
    Tracker, breaks_of,
};

const FPS: f64 = 30.0;
const FRAMES: usize = 40;

/// One camera 3.5 m in front of the subjects at chest height. Tracking is per camera, so one
/// camera is the whole of stage 3's input; fusion across cameras is the other module.
fn front_camera() -> Calibration {
    Calibration {
        cameras: vec![synth::camera("cam0", [0.0, 1.4, -3.5], [0.0, 1.1, 0.0])],
    }
}

/// A square detection written as four corner keypoints, for the measurements that are about the
/// association gate rather than about a projection.
fn square(centre: [f32; 2], half: f32) -> Detection {
    let k = |x: f32, y: f32| Some(Keypoint2::new([x, y], 1.0));
    Detection::new(vec![
        k(centre[0] - half, centre[1] - half),
        k(centre[0] + half, centre[1] - half),
        k(centre[0] - half, centre[1] + half),
        k(centre[0] + half, centre[1] + half),
    ])
}

fn tracker(config: TrackConfig) -> Tracker {
    Tracker::new(TrackOptions {
        config,
        nominal_dt: (1.0 / FPS) as f32,
        ..TrackOptions::default()
    })
    .expect("valid config")
}

/// Two subjects, one camera, rendered and tracked: what `track_id` each **true** subject held in
/// each frame.
///
/// The detections are **permuted every other frame** and a hidden subject is simply missing, so
/// detection order carries no identity information at all: the ids that come back are
/// association's work and not the input's. A frame where a subject is hidden repeats its last
/// id, since nothing new was claimed about it.
fn two_subject_ids(
    poses: &dyn Fn(&Rig, usize) -> [Pose; 2],
    hidden: &dyn Fn(usize) -> Option<usize>,
    model: ErrorModel,
    descriptors: bool,
    seed: u64,
) -> Vec<[u64; 2]> {
    let rig = Rig::canonical();
    let cal = front_camera();
    let mut renderer = Renderer::uniform(1, model, seed);
    let mut tr = Tracker::new(TrackOptions {
        config: TrackConfig {
            appearance_dims: if descriptors { 2 } else { 0 },
            ..TrackConfig::default()
        },
        appearance_weight: if descriptors { 4.0 } else { 0.0 },
        nominal_dt: (1.0 / FPS) as f32,
        ..TrackOptions::default()
    })
    .expect("valid config");
    let mut out: Vec<[u64; 2]> = vec![];
    let mut last = [0u64; 2];
    for f in 0..FRAMES {
        let poses = poses(&rig, f);
        let views = renderer.frame(&cal, &rig, &poses);
        let mut dets: Vec<(usize, Detection)> = views[0]
            .subjects
            .iter()
            .enumerate()
            .filter(|(i, _)| hidden(f) != Some(*i))
            .map(|(i, s)| {
                let mut d = Detection::from_view_subject(s);
                if descriptors {
                    d.descriptor = Some(if i == 0 {
                        vec![1.0, 0.0]
                    } else {
                        vec![0.0, 1.0]
                    });
                }
                (i, d)
            })
            .collect();
        if f % 2 == 1 {
            dets.reverse();
        }
        let only: Vec<Detection> = dets.iter().map(|(_, d)| d.clone()).collect();
        let u = tr.update(f as u64, f as f64 / FPS, &only);
        let mut row = last;
        for (slot, (truth, _)) in dets.iter().enumerate() {
            row[*truth] = u.assignments[slot].expect("every detection is assigned");
        }
        last = row;
        out.push(row);
    }
    out
}

/// Frames in which a true subject does not hold the id it started with.
fn switches(ids: &[[u64; 2]]) -> usize {
    let first = ids[0];
    ids.iter().filter(|row| **row != first).count()
}

/// How many distinct ids the run ever used: 2 means every failure was a *swap*, more means the
/// gate *refused* and started a track instead.
fn distinct(ids: &[[u64; 2]]) -> usize {
    let mut v: Vec<u64> = ids.iter().flatten().copied().collect();
    v.sort_unstable();
    v.dedup();
    v.len()
}

/// Two walkers crossing in the image, `separation` metres apart in depth, on different stride
/// phases.
fn crossing(separation: f32) -> impl Fn(&Rig, usize) -> [Pose; 2] {
    move |rig, f| {
        [
            synth::walk_pose(rig, f, [-0.6, 0.0, -0.5 * separation], [0.9, 0.0, 0.0]),
            synth::walk_pose(rig, f + 7, [0.6, 0.0, 0.5 * separation], [-0.9, 0.0, 0.0]),
        ]
    }
}

#[test]
fn stable_ids_through_a_crossing_and_the_case_that_cannot_be_earned() {
    println!("two walkers crossing in one camera, clean projections, {FRAMES} frames:");
    for sep in [1.0f32, 0.5, 0.25, 0.1, 0.0] {
        let ids = two_subject_ids(&crossing(sep), &|_| None, ErrorModel::clean(), false, 0x7a0);
        println!(
            "  depth separation {sep:>4} m: {:>2}/{FRAMES} frames with a changed id, {} ids used",
            switches(&ids),
            distinct(&ids)
        );
        // What holds, down to and including a crossing at the same depth: the constant-velocity
        // prediction is what earns this. The two subjects walk through each other and keep
        // their ids, because the box each track predicts is on the side it was heading for.
        assert_eq!(switches(&ids), 0, "{sep} m separation switched identity");
    }

    // Where it stops: two subjects in the same place *moving the same way*. Then the predicted
    // boxes coincide too, the IoU of either pairing is the same number, and no pairing is more
    // correct than the other. This is the same failure fusion's geometric association has
    // (SPEC.md "Association against its failure case") and the same thing an appearance
    // embedding would fix.
    let same_place = |rig: &Rig, f: usize| {
        [
            synth::walk_pose(rig, f, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            synth::walk_pose(rig, f, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ]
    };
    let coincident = two_subject_ids(&same_place, &|_| None, ErrorModel::clean(), false, 0x7a0);
    println!(
        "  coincident subjects on the same stride phase: {:>2}/{FRAMES} changed, {} ids used",
        switches(&coincident),
        distinct(&coincident)
    );
    assert!(
        switches(&coincident) > 0,
        "two coincident subjects kept their ids, which cannot be earned: {coincident:?}"
    );
    assert_eq!(
        distinct(&coincident),
        2,
        "the failure should be a swap, not a refusal: {coincident:?}"
    );

    // And with the appearance seam filled in -- by two hand-written orthogonal descriptors,
    // because there is no embedding model in this repo -- the same case is correct. That is
    // what the seam is for and all this says.
    let rescued = two_subject_ids(&same_place, &|_| None, ErrorModel::clean(), true, 0x7a0);
    println!(
        "  the same, with 2-d hand-written descriptors: {:>2}/{FRAMES} changed",
        switches(&rescued)
    );
    assert_eq!(
        switches(&rescued),
        0,
        "the seam did not separate them: {rescued:?}"
    );
}

#[test]
fn ids_survive_jitter_until_the_ranking_goes_wrong() {
    println!("the crossing at 0.25 m depth separation, by injected pixel jitter:");
    let mut swaps = vec![];
    for px in [0.0f32, 3.0, 10.0, 30.0, 60.0] {
        let ids = two_subject_ids(
            &crossing(0.25),
            &|_| None,
            ErrorModel::jitter(px),
            false,
            0x51d,
        );
        println!(
            "  {px:>4} px jitter: {:>2}/{FRAMES} frames with a changed id, {} ids used",
            switches(&ids),
            distinct(&ids)
        );
        if switches(&ids) > 0 {
            swaps.push((px, distinct(&ids)));
        }
    }
    for px in [0.0f32, 3.0, 10.0] {
        let ids = two_subject_ids(
            &crossing(0.25),
            &|_| None,
            ErrorModel::jitter(px),
            false,
            0x51d,
        );
        assert_eq!(switches(&ids), 0, "{px} px jitter switched identity");
    }
    // Where it stops, and *how* it stops, which is the part that matters: at 30 px and above the
    // jittered boxes still overlap (the jitter inflates them), so the gate does not refuse the
    // pair -- the ranking just gets it wrong and the ids **swap**. Fusion's association fails
    // the other way at gross noise, by refusing; a swap is the worse failure, because it
    // produces a confidently wrong track rather than a visible gap.
    assert_eq!(
        swaps.iter().map(|s| s.0).collect::<Vec<_>>(),
        vec![30.0, 60.0],
        "the jitter boundary moved: {swaps:?}"
    );
    assert!(
        swaps.iter().all(|(_, ids)| *ids == 2),
        "these should be swaps, not refusals: {swaps:?}"
    );
}

#[test]
fn a_track_survives_being_hidden_through_a_crossing() {
    // The far subject is occluded by the near one across the crossing, which is the case
    // SPEC.md "Failure modes" means by "occlusion / out of frame".
    println!("the crossing at 0.1 m separation with the far subject hidden across it:");
    for hidden_frames in [2usize, 6, 12, 20] {
        let mid = FRAMES / 2;
        let hide = move |f: usize| {
            (f >= mid - hidden_frames / 2 && f < mid + hidden_frames.div_ceil(2)).then_some(1)
        };
        let ids = two_subject_ids(&crossing(0.1), &hide, ErrorModel::clean(), false, 0x7a0);
        println!(
            "  hidden {hidden_frames:>2} frames: {:>2}/{FRAMES} changed, {} ids used",
            switches(&ids),
            distinct(&ids)
        );
        assert_eq!(
            switches(&ids),
            0,
            "hidden {hidden_frames} frames across the crossing lost the identity: {ids:?}"
        );
        assert_eq!(distinct(&ids), 2, "extra tracks appeared: {ids:?}");
    }

    // Where that stops: the prediction is constant-velocity, so it is only right about a
    // subject that keeps going. One that **reverses while it is hidden** reappears where the
    // prediction is not, and the only cue the tracker has is the cue that is now wrong.
    println!("the same subject reversing direction at the moment it becomes hidden (0.9 m/s):");
    let mut survived = vec![];
    for hidden_frames in [1usize, 2, 4, 8, 9, 10, 12] {
        let h = 14usize;
        let poses = move |rig: &Rig, f: usize| {
            // Walks -x until frame h, then +x: the reversal is hidden, so nothing reports it.
            let x = if f <= h {
                0.6 - 0.9 * f as f32 / FPS as f32
            } else {
                0.6 - 0.9 * h as f32 / FPS as f32 + 0.9 * (f - h) as f32 / FPS as f32
            };
            [
                synth::walk_pose(rig, f, [-0.6, 0.0, -0.1], [0.9, 0.0, 0.0]),
                {
                    let mut p = synth::walk_pose(rig, f + 7, [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]);
                    p.root_position[0] += x;
                    p
                },
            ]
        };
        let hide = move |f: usize| (f > h && f <= h + hidden_frames).then_some(1);
        let ids = two_subject_ids(&poses, &hide, ErrorModel::clean(), false, 0x7a0);
        println!(
            "  reversed and hidden {hidden_frames:>2} frames: {:>2}/{FRAMES} changed, {} ids used",
            switches(&ids),
            distinct(&ids)
        );
        if switches(&ids) == 0 {
            survived.push(hidden_frames);
        }
    }
    println!(
        "  longest hidden reversal the identity survives: {:?} frames",
        survived.last()
    );
    // Measured: up to 9 frames hidden (about 0.3 s, ~140 px of accumulated prediction error at
    // this speed) the re-acquisition is still correct; from 10 frames the predicted box no
    // longer overlaps the detection, the gate **refuses** it, and the subject comes back as a
    // new track -- with the old one still coasting as a ghost until it ages out, which is
    // visible as a third id.
    assert_eq!(
        survived,
        vec![1, 2, 4, 8, 9],
        "the reversal boundary moved: {survived:?}"
    );
    let h = 14usize;
    let hide = move |f: usize| (f > h && f <= h + 12).then_some(1);
    let poses = move |rig: &Rig, f: usize| {
        let x = if f <= h {
            0.6 - 0.9 * f as f32 / FPS as f32
        } else {
            0.6 - 0.9 * h as f32 / FPS as f32 + 0.9 * (f - h) as f32 / FPS as f32
        };
        [
            synth::walk_pose(rig, f, [-0.6, 0.0, -0.1], [0.9, 0.0, 0.0]),
            {
                let mut p = synth::walk_pose(rig, f + 7, [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]);
                p.root_position[0] += x;
                p
            },
        ]
    };
    let lost = two_subject_ids(&poses, &hide, ErrorModel::clean(), false, 0x7a0);
    assert!(
        switches(&lost) > 0,
        "12 hidden frames kept the identity: {lost:?}"
    );
    assert_eq!(
        distinct(&lost),
        3,
        "this failure is a refusal, so it costs an id: {lost:?}"
    );
}

#[test]
fn a_track_survives_a_gap_for_exactly_as_long_as_it_is_configured_to() {
    // A standing subject whose detections disappear for `gap` frames.
    let run = |max_age: usize, gap: u64| {
        let mut tr = tracker(TrackConfig {
            max_age_frames: max_age,
            ..TrackConfig::default()
        });
        let det = square([400.0, 300.0], 40.0);
        let mut before = 0;
        for f in 0..6u64 {
            before = tr
                .update(f, f as f64 / FPS, std::slice::from_ref(&det))
                .assignments[0]
                .unwrap();
        }
        let mut breaks = vec![];
        let mut alive_through_gap = true;
        for f in 6..6 + gap {
            let u = tr.update(f, f as f64 / FPS, &[]);
            breaks.extend(u.breaks);
            alive_through_gap &= u.tracks.iter().any(|t| t.track_id == before);
        }
        let u = tr.update(6 + gap, (6 + gap) as f64 / FPS, std::slice::from_ref(&det));
        breaks.extend(u.breaks.clone());
        (before, u.assignments[0].unwrap(), alive_through_gap, breaks)
    };

    println!("a standing track through a gap in its detections (last measured at frame 5):");
    for max_age in [5usize, 30] {
        for gap in [1u64, 5, 6, 30, 31] {
            let (before, after, alive, breaks) = run(max_age, gap);
            println!(
                "  max_age_frames {max_age:>2}, gap {gap:>2}: id {before} -> {after}, alive \
                 through the gap {alive}, breaks {:?}",
                breaks
                    .iter()
                    .map(|b| (b.kind, b.gap_frames))
                    .collect::<Vec<_>>()
            );
            if gap <= max_age as u64 {
                assert_eq!(before, after, "max_age {max_age}, gap {gap}: id changed");
                assert!(alive, "max_age {max_age}, gap {gap}: the track died early");
                assert!(
                    breaks.is_empty(),
                    "max_age {max_age}, gap {gap}: {breaks:?}"
                );
            } else {
                // Past the configured lifetime the track is retired and the subject comes back
                // with a new id -- reported, not silently reassigned.
                assert_ne!(before, after, "max_age {max_age}, gap {gap}: id survived");
                let lost = breaks
                    .iter()
                    .find(|b| b.kind == TrackBreakKind::Lost)
                    .expect("a retirement is reported");
                assert_eq!(lost.track_id, before);
                // The track is retired on the first frame whose age exceeds the lifetime, so
                // it is `max_age + 1` frames since the last measurement.
                assert_eq!(lost.gap_frames, max_age as u64 + 1);
                let reassigned = breaks
                    .iter()
                    .find(|b| b.kind == TrackBreakKind::Reassigned)
                    .expect("the new track continues the retired one");
                assert_eq!(reassigned.track_id, after);
                assert_eq!(reassigned.previous_track_id, Some(before));
                // Frames since the last *measurement*, which is one more than the gap of
                // detection-less frames.
                assert_eq!(reassigned.gap_frames, gap + 1);
            }
        }
    }
}

#[test]
fn the_break_events_reach_the_frame_metadata() {
    // The second half of the acceptance criterion: the event is in `mocap-core`'s `metadata`,
    // on the frame the evidence arrived on, and reads back as what was written.
    let mut tr = tracker(TrackConfig {
        max_age_frames: 2,
        ..TrackConfig::default()
    });
    let det = square([400.0, 300.0], 40.0);
    for f in 0..4u64 {
        tr.update(f, f as f64 / FPS, std::slice::from_ref(&det));
    }
    let mut events = vec![];
    for f in 4..8u64 {
        let u = tr.update(f, f as f64 / FPS, &[]);
        let mut frame = Frame::new("track", f, f as f64 / FPS);
        assert!(
            u.apply_to(&mut frame),
            "no subjects and no detections is a match"
        );
        assert_eq!(breaks_of(&frame), u.breaks, "metadata round trip");
        events.extend(u.breaks);
    }
    let u = tr.update(8, 8.0 / FPS, std::slice::from_ref(&det));
    let mut frame = Frame::new("track", 8, 8.0 / FPS);
    frame.subjects.push(Subject::new(0));
    assert!(u.apply_to(&mut frame));
    assert_eq!(frame.subjects[0].track_id, u.assignments[0].unwrap());
    events.extend(breaks_of(&frame));
    println!("break events over one retirement and one re-acquisition: {events:?}");
    assert_eq!(events.len(), 2, "{events:?}");
    assert_eq!(events[0].kind, TrackBreakKind::Lost);
    assert_eq!(events[1].kind, TrackBreakKind::Reassigned);
    assert_eq!(events[1].previous_track_id, Some(events[0].track_id));
    // Nothing else in the frame is touched: a consumer that does not know the key is unaffected.
    assert_eq!(frame.metadata.len(), 1);
}

/// One run of the tracker over a clip of per-frame detections: the assignments and the smoothed
/// output of every frame, which is everything a downstream stage can see.
fn run_clip(clip: &[Vec<Detection>]) -> Vec<(Vec<Option<u64>>, Vec<TrackOutput>)> {
    let mut tr = tracker(TrackConfig::default());
    clip.iter()
        .enumerate()
        .map(|(f, dets)| {
            let u = tr.update(f as u64, f as f64 / FPS, dets);
            (u.assignments, u.tracks)
        })
        .collect()
}

#[test]
fn the_tracker_declares_zero_lookahead_and_is_held_to_it() {
    // `mocap-daemon`'s causality method (`causality.rs`), applied to the tracker itself: this
    // crate cannot depend on the daemon, and a smoothing filter is exactly the component that
    // could smuggle in lookahead, so the check is made here against the same rule -- perturb
    // frame `p`, and every output at `t` with `p - t >` lookahead must be **bit-identical**, at
    // tolerance exactly zero rather than merely close.
    assert_eq!(LOOKAHEAD_FRAMES, 0, "the declared lookahead changed");
    let rig = Rig::canonical();
    let cal = front_camera();
    let clip: Vec<Vec<Detection>> = {
        let mut renderer = Renderer::uniform(
            1,
            ErrorModel {
                jitter_px: 3.0,
                dropout_prob: 0.1,
                occlusion_prob: 0.02,
                occlusion_mean_frames: 6.0,
                ..ErrorModel::clean()
            },
            0xc0f,
        );
        (0..24)
            .map(|f| {
                let p = synth::walk_pose(&rig, f, [-0.3, 0.0, 0.0], [0.4, 0.0, 0.0]);
                renderer.frame(&cal, &rig, std::slice::from_ref(&p))[0]
                    .subjects
                    .iter()
                    .map(Detection::from_view_subject)
                    .collect()
            })
            .collect()
    };
    let baseline = run_clip(&clip);

    for p in [1usize, 5, 11, 17, 23] {
        let mut perturbed = clip.clone();
        // Observable, and it need not be plausible: every keypoint of frame `p` moves 7 px.
        for d in &mut perturbed[p] {
            for k in d.keypoints.iter_mut().flatten() {
                k.pixel[0] += 7.0;
                k.pixel[1] -= 7.0;
            }
        }
        let run = run_clip(&perturbed);
        for t in 0..p {
            assert_eq!(
                baseline[t].0,
                run[t].0,
                "frame {t} was re-assigned after frame {p} was perturbed (k = {})",
                p - t
            );
            assert_eq!(
                baseline[t].1,
                run[t].1,
                "frame {t}'s smoothed output moved after frame {p} was perturbed (k = {})",
                p - t
            );
        }
        // The perturbation has to be visible somewhere, or the check proves nothing.
        assert_ne!(
            baseline[p].1, run[p].1,
            "frame {p}'s own output did not move, so this proves nothing"
        );
    }
}

/// Mean per-keypoint pixel error of the raw detections and of the smoothed track against the
/// exact projection of the same motion: a measurement of the filter and of nothing else.
fn filter_error(kind: Smoothing, filter: FilterOptions, jitter: f32, speed: f32) -> (f32, f32) {
    let rig = Rig::canonical();
    let cal = front_camera();
    let mut renderer = Renderer::uniform(1, ErrorModel::jitter(jitter), 0x5f1);
    let mut tr = Tracker::new(TrackOptions {
        config: TrackConfig {
            smoothing: kind,
            ..TrackConfig::default()
        },
        filter,
        nominal_dt: (1.0 / FPS) as f32,
        ..TrackOptions::default()
    })
    .expect("valid config");
    let (mut raw, mut filtered, mut n) = (0.0f32, 0.0f32, 0.0f32);
    for f in 0..FRAMES {
        let p = synth::walk_pose(&rig, f, [-0.3, 0.0, 0.0], [speed, 0.0, 0.0]);
        let truth = synth::truth(&rig, &p);
        let dets: Vec<Detection> = renderer.frame(&cal, &rig, std::slice::from_ref(&p))[0]
            .subjects
            .iter()
            .map(Detection::from_view_subject)
            .collect();
        let u = tr.update(f as u64, f as f64 / FPS, &dets);
        if f < 8 {
            continue; // the filter is still converging from its seed
        }
        for (j, k) in dets[0].keypoints.iter().enumerate() {
            let (Some(k), Some(fk)) = (k, u.tracks[0].keypoints[j]) else {
                continue;
            };
            let Some(exact) = synth::project_in_frame(&cal.cameras[0], truth[j]) else {
                continue;
            };
            raw += (k.pixel[0] - exact[0]).hypot(k.pixel[1] - exact[1]);
            filtered += (fk.pixel[0] - exact[0]).hypot(fk.pixel[1] - exact[1]);
            n += 1.0;
        }
    }
    (raw / n, filtered / n)
}

#[test]
fn smoothing_wins_above_a_measured_noise_level_and_loses_below_it() {
    println!(
        "mean per-keypoint error against the exact projection, walk at 0.35 m/s, 3.5 m from the \
         camera (fx = 900 px), frames 8-{FRAMES}:"
    );
    let default = FilterOptions::default();
    let mut crossovers = vec![];
    for kind in [Smoothing::None, Smoothing::OneEuro, Smoothing::Kalman] {
        let mut crossover = None;
        for jitter in [0.0f32, 1.0, 3.0, 8.0, 20.0] {
            let (raw, filtered) = filter_error(kind, default, jitter, 0.35);
            println!(
                "  {kind:?} at {jitter:>4} px jitter: raw {raw:>6.2} px, tracked {filtered:>6.2} px \
                 ({:>5.2}x)",
                raw / filtered.max(1e-6)
            );
            if filtered < raw && crossover.is_none() {
                crossover = Some(jitter);
            }
        }
        crossovers.push((kind, crossover));
    }
    println!("  lowest jitter at which the filter beats the raw measurement: {crossovers:?}");

    // `Smoothing::None` is the baseline and must be exactly the measurement, or the comparison
    // above means nothing.
    for jitter in [0.0f32, 3.0, 20.0] {
        let (raw, filtered) = filter_error(Smoothing::None, default, jitter, 0.35);
        assert!(
            (raw - filtered).abs() < 1e-3,
            "Smoothing::None is not pass-through: {filtered} vs {raw}"
        );
    }
    // What holds: both filters cut the error at the harness's higher jitter levels.
    for kind in [Smoothing::OneEuro, Smoothing::Kalman] {
        for jitter in [8.0f32, 20.0] {
            let (raw, filtered) = filter_error(kind, default, jitter, 0.35);
            assert!(
                filtered < raw,
                "{kind:?} at {jitter} px made it worse: {filtered} vs {raw}"
            );
        }
    }
    // Where it stops, and this is the cost of the zero lookahead the causality test pins: a
    // causal filter can only lag, so below a noise level that depends on how fast the subject
    // moves it *adds* error. Measured here: the Kalman branch crosses over at 3 px of jitter
    // and One-Euro only at 8 px, and on clean input both are worse than doing nothing. A
    // bidirectional Transfer-mode filter has no such floor, which is exactly why SPEC.md's
    // "Other mode differences" gives Transfer a different one.
    assert_eq!(
        crossovers,
        vec![
            (Smoothing::None, None),
            (Smoothing::OneEuro, Some(8.0)),
            (Smoothing::Kalman, Some(3.0)),
        ],
        "the crossover moved"
    );
    for kind in [Smoothing::OneEuro, Smoothing::Kalman] {
        let (raw, filtered) = filter_error(kind, default, 0.0, 0.35);
        assert!(raw < 1e-3, "the clean projection is not clean: {raw} px");
        println!("  pure lag on clean input, {kind:?}: {filtered:.2} px");
        assert!(
            filtered > raw,
            "{kind:?} beat the exact input, which no causal filter can do"
        );
    }
}

#[test]
fn the_one_euro_beta_is_the_lag_against_jitter_knob() {
    println!("One-Euro beta: lag on clean input, and error at 5 px jitter, by subject speed:");
    let mut rows = vec![];
    for beta in [0.0f32, 0.02, 0.1, 0.4, 2.0] {
        let f = FilterOptions {
            beta,
            ..FilterOptions::default()
        };
        let (_, lag_still) = filter_error(Smoothing::OneEuro, f, 0.0, 0.0);
        let (raw_still, still) = filter_error(Smoothing::OneEuro, f, 5.0, 0.0);
        let (_, lag_walk) = filter_error(Smoothing::OneEuro, f, 0.0, 0.9);
        let (raw_walk, walk) = filter_error(Smoothing::OneEuro, f, 5.0, 0.9);
        println!(
            "  beta {beta:>5}: standing lag {lag_still:>5.2} px, at 5 px jitter {still:>5.2} px \
             (raw {raw_still:.2}); walking 0.9 m/s lag {lag_walk:>5.2} px, at 5 px jitter \
             {walk:>5.2} px (raw {raw_walk:.2})"
        );
        rows.push((beta, lag_walk, still, walk, raw_still, raw_walk));
    }
    // The knob does what it says: more beta, less lag, monotonically.
    for w in rows.windows(2) {
        assert!(
            w[1].1 <= w[0].1 + 1e-3,
            "beta {} lagged more than beta {}: {rows:?}",
            w[1].0,
            w[0].0
        );
    }
    // And the honest half. At 5 px of jitter the filter is worth having on a subject standing
    // in place only from beta 0.1 upwards -- below that the fixed 1 Hz cutoff over-smooths the
    // limb swing and costs more than the jitter it removes -- and it is worth **nothing at any
    // beta** on a subject walking at 0.9 m/s, because at that speed the lag is larger than the
    // noise. The filter's benefit is a function of the subject's speed, not of tuning.
    for (beta, _, still, walk, raw_still, raw_walk) in rows {
        let wins_standing = still < raw_still;
        assert_eq!(
            wins_standing,
            beta >= 0.1,
            "beta {beta} standing: {still} vs raw {raw_still}"
        );
        assert!(
            walk > raw_walk,
            "beta {beta}: a gain at 0.9 m/s that the lag should forbid ({walk} vs {raw_walk})"
        );
    }
}

#[test]
fn where_the_iou_gate_breaks_a_track() {
    // The association gate's failure condition in the unit it is defined in: how far a box may
    // move between frames. Plain boxes, so this is the gate's geometry and not a projection.
    const HALF: f32 = 40.0; // an 80 px box: about a person's width at 3.5 m with fx = 900 px
    let breaks_at = |step: f32, from: usize| -> bool {
        let mut tr = tracker(TrackConfig::default());
        let mut first = None;
        let mut broken = false;
        for f in 0..12usize {
            let x = if f >= from {
                400.0 + step * (f - from + 1) as f32
            } else {
                400.0
            };
            let u = tr.update(f as u64, f as f64 / FPS, &[square([x, 300.0], HALF)]);
            let id = u.assignments[0].unwrap();
            match first {
                None => first = Some(id),
                Some(i) => broken |= id != i,
            }
        }
        broken
    };

    println!("an 80 px box at the default 0.3 IoU gate, 30 fps:");
    let (mut acquisition, mut abrupt) = (0.0f32, 0.0f32);
    for step in [5.0f32, 20.0, 40.0, 43.0, 44.0, 60.0, 120.0, 400.0] {
        // From frame 1 every frame moves by `step`, including the second, where the track has
        // no velocity estimate yet; from frame 6, one jump after five still frames.
        let (at_start, jump) = (breaks_at(step, 1), breaks_at(step, 6));
        println!("  {step:>5.0} px/frame: breaks at acquisition {at_start}, on a jump {jump}");
        if !at_start {
            acquisition = step;
        }
        if !jump {
            abrupt = step;
        }
    }
    // The bound is the gate's own and it is the same bound both times: two 80 px boxes offset
    // by `d` overlap at `(80 - d) / (80 + d)`, which crosses 0.3 at **43.1 px**, i.e. 54 % of
    // the box width per frame. It applies to acquisition (where there is no velocity estimate
    // yet) and to any change of velocity, since the prediction is then wrong by the change.
    assert_eq!(acquisition, 43.0, "the acquisition bound moved");
    assert_eq!(abrupt, 43.0, "the abrupt-change bound moved");

    // The consequence worth stating plainly: a subject that is *already* moving faster than
    // that when it appears is not merely broken once, it is untrackable -- a new id every
    // frame, because a track needs two associated frames before it has a velocity to predict
    // with.
    let mut ids = vec![];
    let mut tr = tracker(TrackConfig::default());
    for f in 0..12usize {
        let u = tr.update(
            f as u64,
            f as f64 / FPS,
            &[square([400.0 + 120.0 * f as f32, 300.0], HALF)],
        );
        ids.push(u.assignments[0].unwrap());
    }
    println!("  entering at 120 px/frame: ids {ids:?}");
    assert_eq!(distinct_ids(&ids), ids.len(), "a track was kept: {ids:?}");

    // And what the prediction does buy: speed that is *reached* gradually. The bound is then
    // on acceleration, and it is set by how fast the velocity estimate follows
    // (`FilterOptions::velocity_cutoff_hz`, 5 Hz by default), not by the gate alone.
    let ramp = |accel: f32, velocity_cutoff_hz: f32| -> (usize, f32) {
        let mut tr = Tracker::new(TrackOptions {
            config: TrackConfig::default(),
            filter: FilterOptions {
                velocity_cutoff_hz,
                ..FilterOptions::default()
            },
            nominal_dt: (1.0 / FPS) as f32,
            ..TrackOptions::default()
        })
        .expect("valid config");
        let mut ids = vec![];
        let (mut x, mut v) = (400.0f32, 0.0f32);
        for f in 0..24usize {
            let u = tr.update(f as u64, f as f64 / FPS, &[square([x, 300.0], HALF)]);
            ids.push(u.assignments[0].unwrap());
            v = (v + accel).min(200.0);
            x += v;
        }
        (distinct_ids(&ids), v)
    };
    println!("  the same track accelerating to 200 px/frame, by acceleration:");
    let mut survived = 0.0f32;
    for accel in [5.0f32, 10.0, 20.0, 22.0, 24.0, 40.0, 43.0] {
        let (ids, top) = ramp(accel, FilterOptions::default().velocity_cutoff_hz);
        println!("    {accel:>4} px/frame^2 (to {top} px/frame): {ids} id(s)");
        if ids == 1 {
            survived = accel;
        }
    }
    println!("  largest acceleration that keeps one id: {survived} px/frame^2");
    // Measured: 22 px/frame^2 survives and 24 does not, well short of the gate's own 43,
    // because the velocity estimate is low-passed and so lags a *changing* speed. Opening that
    // low pass right up recovers the gate's bound exactly -- at the price of putting detection
    // noise straight into the predicted box, which is the trade the knob exists to make.
    assert_eq!(survived, 22.0, "the acceleration bound moved");
    assert_eq!(
        ramp(40.0, 1.0e6).0,
        1,
        "an unfiltered velocity should reach the gate's bound"
    );
    assert_eq!(
        ramp(44.0, 1.0e6).0,
        24,
        "and no further than the gate's bound"
    );
    // Reached gradually, any speed in this sweep is then held: at 20 px/frame^2 the track runs
    // up to 200 px/frame -- 2.5x the box width per frame -- on one id.
    assert_eq!(
        ramp(20.0, FilterOptions::default().velocity_cutoff_hz),
        (1, 200.0)
    );
}

fn distinct_ids(ids: &[u64]) -> usize {
    let mut v = ids.to_vec();
    v.sort_unstable();
    v.dedup();
    v.len()
}

#[test]
fn a_degenerate_detection_does_not_become_a_track_at_the_origin() {
    // Absent is absent (`mocap-core`'s rule): a detection with no visible keypoint has no box,
    // so it cannot be associated, and it is not invented at [0, 0] either.
    let mut tr = tracker(TrackConfig::default());
    let empty = Detection::new(vec![None, None, None, None]);
    let u = tr.update(0, 0.0, std::slice::from_ref(&empty));
    assert!(u.tracks[0].bbox.is_none());
    assert!(u.tracks[0].keypoints.iter().all(|k| k.is_none()));
    // A box-less track matches nothing, so the next real detection starts a track rather than
    // this one teleporting onto it.
    let v = tr.update(1, 1.0 / FPS, &[square([400.0, 300.0], 40.0)]);
    assert_ne!(v.assignments[0], u.assignments[0], "{:?}", v.assignments);
    assert_eq!(Box2::of_keypoints(&empty.keypoints), None);
}
