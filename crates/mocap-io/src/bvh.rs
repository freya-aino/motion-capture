//! BVH import (retarget-in to the Canonical Rig) and export.
//!
//! Import parses the hierarchy and motion, converts units and axes to this project's
//! conventions (Y-up, metres, character facing +Z with its left on +X), maps joints onto
//! canonical bones by name, and expresses the motion as Perception Stream frames on the
//! `canonical55` topology with confidence 1, so the mapper can be developed on clean data.
//!
//! Retarget-in works in world space, so chains with more or fewer segments than the canonical
//! rig fold naturally. For each mapped bone, the rest-pose difference between the source (often
//! a T-pose) and the canonical A-pose is removed with the shortest-arc rotation `D` between the
//! two rest bone directions: `W_canonical(t) = W_source(t) * D * R_canonical_rest`.

use mocap_core::math::{EulerOrder, Quat, Vec3, add, distance, length, scale, sub};
use mocap_core::stream::{Frame, JointMeasurement, Measurement, Space, Subject, Transform};
use mocap_core::topology;
use mocap_rig::Rig;
use mocap_rig::kinematics::{fk, local_from_world};
use std::fmt::Write as _;

/// Deepest `JOINT` nesting the recursive-descent hierarchy parser accepts.
pub const MAX_DEPTH: usize = 256;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum BvhError {
    #[error("line {line}: {message}")]
    Parse { line: usize, message: String },
    #[error("frame {frame} has {got} values, expected {want}")]
    FrameWidth {
        frame: usize,
        got: usize,
        want: usize,
    },
    #[error("no joint maps to the canonical pelvis (looked for hips/pelvis)")]
    NoRoot,
    /// Only [`armature`] raises this: a motion import never needs a bone's length, but a
    /// character is bone lengths.
    #[error("joint '{0}' has no length: no child to point at and no End Site")]
    NoLength(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Xposition,
    Yposition,
    Zposition,
    Xrotation,
    Yrotation,
    Zrotation,
}

impl Channel {
    fn parse(s: &str) -> Option<Channel> {
        Some(match s.to_ascii_lowercase().as_str() {
            "xposition" => Channel::Xposition,
            "yposition" => Channel::Yposition,
            "zposition" => Channel::Zposition,
            "xrotation" => Channel::Xrotation,
            "yrotation" => Channel::Yrotation,
            "zrotation" => Channel::Zrotation,
            _ => return None,
        })
    }

    fn axis(self) -> usize {
        match self {
            Channel::Xposition | Channel::Xrotation => 0,
            Channel::Yposition | Channel::Yrotation => 1,
            Channel::Zposition | Channel::Zrotation => 2,
        }
    }

    fn is_rotation(self) -> bool {
        matches!(
            self,
            Channel::Xrotation | Channel::Yrotation | Channel::Zrotation
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BvhJoint {
    pub name: String,
    pub parent: Option<usize>,
    pub offset: Vec3,
    pub channels: Vec<Channel>,
    pub end_site: Option<Vec3>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bvh {
    pub joints: Vec<BvhJoint>,
    pub frame_time: f32,
    /// One row of channel values per frame (degrees for rotations).
    pub frames: Vec<Vec<f32>>,
}

struct Tokens<'a> {
    items: Vec<(usize, &'a str)>,
    pos: usize,
}

impl<'a> Tokens<'a> {
    fn new(text: &'a str) -> Tokens<'a> {
        let items = text
            .lines()
            .enumerate()
            .flat_map(|(i, l)| l.split_whitespace().map(move |t| (i + 1, t)))
            .collect();
        Tokens { items, pos: 0 }
    }

    fn line(&self) -> usize {
        self.items
            .get(self.pos)
            .or(self.items.last())
            .map_or(0, |t| t.0)
    }

    fn err<T>(&self, message: impl Into<String>) -> Result<T, BvhError> {
        Err(BvhError::Parse {
            line: self.line(),
            message: message.into(),
        })
    }

    fn next(&mut self) -> Result<&'a str, BvhError> {
        match self.items.get(self.pos) {
            Some(t) => {
                self.pos += 1;
                Ok(t.1)
            }
            None => self.err("unexpected end of file"),
        }
    }

    fn peek(&self) -> Option<&'a str> {
        self.items.get(self.pos).map(|t| t.1)
    }

    fn expect(&mut self, want: &str) -> Result<(), BvhError> {
        let got = self.next()?;
        if got.eq_ignore_ascii_case(want) {
            Ok(())
        } else {
            self.err(format!("expected '{want}', found '{got}'"))
        }
    }

    fn number(&mut self) -> Result<f32, BvhError> {
        let t = self.next()?;
        t.parse()
            .or_else(|_| self.err(format!("expected a number, found '{t}'")))
    }
}

impl Bvh {
    pub fn parse(text: &str) -> Result<Bvh, BvhError> {
        let mut t = Tokens::new(text);
        t.expect("HIERARCHY")?;
        let mut joints = vec![];
        t.expect("ROOT")?;
        Self::joint(&mut t, &mut joints, None, 0)?;
        t.expect("MOTION")?;
        t.expect("Frames:")?;
        let n = t.number()? as usize;
        t.expect("Frame")?;
        t.expect("Time:")?;
        let frame_time = t.number()?;
        // Negated on purpose: `<= 0.0` would accept NaN, this rejects it. Infinity has to go
        // too, or `frame_index * frame_time` makes the first timestamp `0 * inf` = NaN.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(frame_time > 0.0) || !frame_time.is_finite() {
            return t.err("frame time must be positive and finite");
        }
        let width: usize = joints.iter().map(|j: &BvhJoint| j.channels.len()).sum();
        // `Frames:` is untrusted, so it only hints at the capacity: a header claiming
        // billions of frames must fail on the missing data below, not on a huge allocation.
        let mut frames = Vec::with_capacity(n.min(4096));
        for f in 0..n {
            let mut row = Vec::with_capacity(width);
            for _ in 0..width {
                if t.peek().is_none() {
                    return Err(BvhError::FrameWidth {
                        frame: f,
                        got: row.len(),
                        want: width,
                    });
                }
                row.push(t.number()?);
            }
            frames.push(row);
        }
        Ok(Bvh {
            joints,
            frame_time,
            frames,
        })
    }

    fn joint(
        t: &mut Tokens,
        joints: &mut Vec<BvhJoint>,
        parent: Option<usize>,
        depth: usize,
    ) -> Result<(), BvhError> {
        // The hierarchy is parsed by recursion, so a pathological file would otherwise
        // overflow the stack instead of returning an error. Real rigs nest ~10 deep.
        if depth > MAX_DEPTH {
            return t.err(format!(
                "hierarchy is nested deeper than {MAX_DEPTH} joints"
            ));
        }
        let name = t.next()?.to_string();
        t.expect("{")?;
        t.expect("OFFSET")?;
        let offset = [t.number()?, t.number()?, t.number()?];
        let me = joints.len();
        joints.push(BvhJoint {
            name,
            parent,
            offset,
            channels: vec![],
            end_site: None,
        });
        loop {
            match t.next()? {
                "CHANNELS" => {
                    let n = t.number()? as usize;
                    for _ in 0..n {
                        let c = t.next()?;
                        let ch = Channel::parse(c)
                            .map_or_else(|| t.err(format!("unknown channel '{c}'")), Ok)?;
                        joints[me].channels.push(ch);
                    }
                }
                "JOINT" => Self::joint(t, joints, Some(me), depth + 1)?,
                "End" => {
                    t.expect("Site")?;
                    t.expect("{")?;
                    t.expect("OFFSET")?;
                    joints[me].end_site = Some([t.number()?, t.number()?, t.number()?]);
                    t.expect("}")?;
                }
                "}" => return Ok(()),
                other => return t.err(format!("unexpected '{other}'")),
            }
        }
    }

    pub fn children(&self, j: usize) -> impl Iterator<Item = usize> + '_ {
        self.joints
            .iter()
            .enumerate()
            .filter(move |(_, x)| x.parent == Some(j))
            .map(|(i, _)| i)
    }

    /// Local transform of every joint in frame `f`: `(rotation, translation)` in the parent frame.
    pub fn local(&self, f: usize) -> Vec<(Quat, Vec3)> {
        let row = &self.frames[f];
        let mut k = 0;
        self.joints
            .iter()
            .map(|j| {
                let mut r = Quat::IDENTITY;
                let mut p = j.offset;
                for c in &j.channels {
                    let v = row[k];
                    k += 1;
                    if c.is_rotation() {
                        let mut axis = [0.0; 3];
                        axis[c.axis()] = 1.0;
                        // Channels compose left to right (intrinsic).
                        r = r * Quat::from_axis_angle(axis, v.to_radians());
                    } else {
                        // Position channels are absolute (they replace the offset), as in
                        // most exporters and importers.
                        p[c.axis()] = v;
                    }
                }
                (r, p)
            })
            .collect()
    }

    /// World `(rotation, position)` of every joint in frame `f` (`None`: the rest pose).
    pub fn world(&self, f: Option<usize>) -> Vec<(Quat, Vec3)> {
        let local = match f {
            Some(f) => self.local(f),
            None => self
                .joints
                .iter()
                .map(|j| (Quat::IDENTITY, j.offset))
                .collect(),
        };
        let mut w: Vec<(Quat, Vec3)> = Vec::with_capacity(local.len());
        for (i, j) in self.joints.iter().enumerate() {
            let (r, p) = local[i];
            w.push(match j.parent {
                Some(par) => {
                    let (pr, pp) = w[par];
                    ((pr * r).normalized(), add(pp, pr.rotate(p)))
                }
                None => (r, p),
            });
        }
        w
    }
}

/// Lower-case, namespace (`a:b`) and `mixamorig` stripped, non-alphanumerics removed.
fn normalise(name: &str) -> String {
    let base = name.rsplit(':').next().unwrap_or(name).to_ascii_lowercase();
    base.replace("mixamorig", "")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

/// Name aliases per canonical bone, most specific first.
fn aliases(canonical: &str) -> Vec<String> {
    let side = |s: &str| -> (&str, &str, &str) {
        if s == "l" {
            ("left", "l", "L")
        } else {
            ("right", "r", "R")
        }
    };
    let list = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    match canonical {
        "pelvis" => list(&["hips", "pelvis", "hip", "root"]),
        "spine" => list(&["spine", "lowerback", "abdomen", "spine01", "spinelower"]),
        "chest" => list(&["spine1", "chest", "spine02", "spinemiddle"]),
        "upper_chest" => list(&["spine2", "upperchest", "chest2", "spine03", "spineupper"]),
        "neck" => list(&["neck", "neck01", "neck1"]),
        "head" => list(&["head"]),
        "jaw" => list(&["jaw"]),
        _ => {
            let (name, s) = canonical.rsplit_once('_').unwrap_or((canonical, ""));
            let (long, short, _) = side(s);
            let p = |stems: &[&str]| -> Vec<String> {
                stems
                    .iter()
                    .flat_map(|stem| {
                        [
                            format!("{long}{stem}"),
                            format!("{short}{stem}"),
                            format!("{stem}{short}"),
                            format!("{stem}{long}"),
                        ]
                    })
                    .collect()
            };
            match name {
                "eye" => p(&["eye"]),
                "clavicle" => p(&["shoulder", "collar", "clavicle"]),
                "upper_arm" => p(&["arm", "upperarm", "shldr", "uparm"]),
                "forearm" => p(&["forearm", "lowerarm", "elbow"]),
                "hand" => p(&["hand", "wrist"]),
                "thigh" => p(&["upleg", "thigh", "upperleg", "hip"]),
                "shin" => p(&["leg", "shin", "lowerleg", "knee", "calf"]),
                "foot" => p(&["foot", "ankle"]),
                "toe" => p(&["toebase", "toe", "toes", "ball"]),
                _ => {
                    // Phalanx: `<digit>_<i>`.
                    let (digit, i) = name.rsplit_once('_').unwrap_or((name, "1"));
                    let mut v = vec![];
                    for d in [digit, if digit == "pinky" { "little" } else { digit }] {
                        v.extend([
                            format!("{long}hand{d}{i}"),
                            format!("{long}{d}{i}"),
                            format!("{short}{d}{i}"),
                            format!("{d}{i}{short}"),
                            format!("{d}0{i}{short}"),
                            format!("{d}{i}{long}"),
                        ]);
                    }
                    v
                }
            }
        }
    }
}

/// How BVH joints map onto the canonical rig.
#[derive(Clone, Debug, PartialEq)]
pub struct Mapping {
    /// Per canonical bone: the BVH joint, if any.
    pub joints: Vec<Option<usize>>,
}

impl Mapping {
    pub fn by_name(rig: &Rig, bvh: &Bvh) -> Mapping {
        let names: Vec<&str> = bvh.joints.iter().map(|j| j.name.as_str()).collect();
        Mapping::by_names(rig, &names)
    }

    /// The same match over a bare list of bone names, which the glTF skin reader uses: one
    /// alias table for both routes rather than a second one written beside it. `names` are raw
    /// source spellings; the normalisation is here.
    pub(crate) fn by_names(rig: &Rig, names: &[&str]) -> Mapping {
        let names: Vec<String> = names.iter().map(|n| normalise(n)).collect();
        let mut used = vec![false; names.len()];
        let joints = rig
            .joints
            .iter()
            .map(|c| {
                for a in aliases(&c.name) {
                    if let Some(i) = names.iter().position(|n| *n == a)
                        && !used[i]
                    {
                        used[i] = true;
                        return Some(i);
                    }
                }
                None
            })
            .collect();
        Mapping { joints }
    }

    pub fn mapped(&self) -> usize {
        self.joints.iter().filter(|j| j.is_some()).count()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImportOptions {
    /// Metres per BVH unit; `None` guesses from the skeleton height (cm, inches or metres).
    pub unit_scale: Option<f32>,
    /// The file is Z-up (most BVH is Y-up).
    pub z_up: bool,
    pub session_id: String,
    pub track_id: u64,
}

impl Default for ImportOptions {
    fn default() -> Self {
        ImportOptions {
            unit_scale: None,
            z_up: false,
            session_id: "bvh".into(),
            track_id: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Import {
    pub frames: Vec<Frame>,
    pub mapping: Mapping,
    /// Canonical bones without a source joint (left at rest, omitted from the frames).
    pub unmapped: Vec<String>,
    pub unit_scale: f32,
    pub frame_time: f32,
}

fn guess_unit(height: f32) -> f32 {
    // A standing adult is 1.5-2 m: metres, centimetres or inches.
    if height < 4.0 {
        1.0
    } else if height < 100.0 {
        0.0254
    } else {
        0.01
    }
}

/// The skeleton's rest extent along the file's up axis, in the file's own units.
///
/// The one definition of that height: [`conventions`] guesses the unit from it, and
/// [`guess_unit_scale`] exposes the same guess so that a caller supplying an explicit
/// `unit_scale` can report what it is overriding (`CLI-10`).
pub fn rest_height(bvh: &Bvh, z_up: bool) -> f32 {
    let rest = bvh.world(None);
    let ups = rest.iter().map(|(_, p)| if z_up { p[2] } else { p[1] });
    let (lo, hi) = ups.fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), y| {
        (a.min(y), b.max(y))
    });
    hi - lo
}

/// Metres per BVH unit as [`import`] and [`armature`] guess it when `unit_scale` is `None`.
///
/// **The guess is total**: every positive height falls in one of three buckets — under 4 is
/// metres, under 100 is inches, otherwise centimetres — so there is no "the guess failed" case
/// for an explicit option to fill in, and an explicit `unit_scale` necessarily overrides a
/// guess that *succeeded*. Exposed so that a caller can say which figure it is overriding and
/// what height that leaves the character; nothing here refuses the override, because a 30 cm
/// figurine and a 4 m creature are both legitimate and a three-bucket heuristic is not entitled
/// to overrule the user about either.
pub fn guess_unit_scale(bvh: &Bvh, z_up: bool) -> f32 {
    guess_unit(rest_height(bvh, z_up))
}

/// The source's axis change `C` and metres-per-unit, from its rest pose.
///
/// Shared by [`import`] and [`armature`] rather than written twice: a take and a character
/// imported from the same file have to land in the same conventions, or the motion and the
/// skeleton it is retargeted onto disagree about which way the character faces.
fn conventions(
    rig: &Rig,
    bvh: &Bvh,
    mapping: &Mapping,
    unit_scale: Option<f32>,
    z_up: bool,
) -> (Quat, f32) {
    let rest = bvh.world(None);
    let unit = unit_scale.unwrap_or_else(|| guess_unit(rest_height(bvh, z_up)));
    // Axis conversion C: Z-up -> Y-up, then turn the character so its left is +X.
    let mut conv = if z_up {
        Quat::from_axis_angle([1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_2)
    } else {
        Quat::IDENTITY
    };
    let (tl, tr) = (rig.idx("thigh_l"), rig.idx("thigh_r"));
    if let (Some(l), Some(r)) = (mapping.joints[tl], mapping.joints[tr]) {
        let across = conv.rotate(sub(rest[l].1, rest[r].1));
        // Yaw so that `across` points along +X.
        let yaw = (-across[2]).atan2(across[0]);
        conv = Quat::from_axis_angle([0.0, 1.0, 0.0], yaw) * conv;
    }
    (conv, unit)
}

/// Primary child used for a canonical bone's direction.
fn direction_child(rig: &Rig, c: usize) -> Option<usize> {
    let name = &rig.joints[c].name;
    let pick = |n: &str| rig.index(n);
    let side = name.rsplit('_').next().unwrap_or("");
    match name.as_str() {
        "pelvis" => pick("spine"),
        "upper_chest" | "chest" | "spine" => rig.joints[c].children.iter().copied().find(|&k| {
            let n = &rig.joints[k].name;
            n == "chest" || n == "upper_chest" || n == "neck"
        }),
        "neck" => pick("head"),
        _ if name.starts_with("hand_") => pick(&format!("middle_1_{side}")),
        _ => rig.joints[c].children.first().copied(),
    }
}

/// Import a parsed BVH onto the canonical rig.
pub fn import(rig: &Rig, bvh: &Bvh, opts: &ImportOptions) -> Result<Import, BvhError> {
    let mapping = Mapping::by_name(rig, bvh);
    let hips = mapping.joints[0].ok_or(BvhError::NoRoot)?;
    let rest = bvh.world(None);
    let (conv, unit) = conventions(rig, bvh, &mapping, opts.unit_scale, opts.z_up);
    let to_ours = |p: Vec3| scale(conv.rotate(p), unit);
    let rest_pos: Vec<Vec3> = rest.iter().map(|(_, p)| to_ours(*p)).collect();

    // Rest alignment per mapped canonical bone.
    let rw = fk(rig, &mocap_rig::rest_pose(rig));
    let mut align = vec![Quat::IDENTITY; rig.len()];
    for c in 0..rig.len() {
        let Some(b) = mapping.joints[c] else { continue };
        let target = direction_child(rig, c)
            .and_then(|k| mapping.joints[k].map(|bk| (rw.heads[k], rest_pos[bk])))
            .or_else(|| {
                bvh.joints[b].end_site.map(|e| {
                    (
                        rw.tail(rig, c),
                        add(rest_pos[b], scale(conv.rotate(e), unit)),
                    )
                })
            });
        align[c] = match target {
            Some((canon_end, src_end)) => {
                let dc = sub(canon_end, rw.heads[c]);
                let ds = sub(src_end, rest_pos[b]);
                if length(dc) > 1e-6 && length(ds) > 1e-6 {
                    Quat::between(dc, ds)
                } else {
                    Quat::IDENTITY
                }
            }
            // Leaves without direction information inherit the parent's alignment.
            None => rig.joints[c].parent.map_or(Quat::IDENTITY, |p| align[p]),
        };
    }

    // Root: the source hip position scaled by the ratio of hip heights above the lowest point
    // (joints and end sites), so a different-sized performer stays on the ground.
    let lowest =
        |pts: &mut dyn Iterator<Item = Vec3>| pts.map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let src_ends = bvh.joints.iter().enumerate().filter_map(|(i, j)| {
        j.end_site
            .map(|e| add(rest_pos[i], scale(conv.rotate(e), unit)))
    });
    let src_low = lowest(&mut rest_pos.iter().copied().chain(src_ends));
    let canon_low = lowest(&mut (0..rig.len()).flat_map(|j| [rw.heads[j], rw.tail(rig, j)]));
    let src_hip_h = rest_pos[hips][1] - src_low;
    let canon_hip_h = rw.heads[0][1] - canon_low;
    let ratio = if src_hip_h > 1e-3 {
        canon_hip_h / src_hip_h
    } else {
        1.0
    };

    let unmapped: Vec<String> = rig
        .joints
        .iter()
        .zip(&mapping.joints)
        .filter(|(_, m)| m.is_none())
        .map(|(j, _)| j.name.clone())
        .collect();
    let mut frames = Vec::with_capacity(bvh.frames.len());
    let mut world = vec![Quat::IDENTITY; rig.len()];
    for f in 0..bvh.frames.len() {
        let w = bvh.world(Some(f));
        for c in 0..rig.len() {
            world[c] = match mapping.joints[c] {
                Some(b) => {
                    (conv * w[b].0 * conv.inverse()) * align[c] * rig.joints[c].rest_rotation
                }
                // Unmapped bones keep their rest orientation relative to the parent.
                None => {
                    let parent = rig.joints[c].parent.map_or(Quat::IDENTITY, |p| world[p]);
                    parent * rig.joints[c].rest_local
                }
            };
        }
        let hip = to_ours(w[hips].1);
        let root = scale(hip, ratio);
        let pose = local_from_world(rig, &world, root);
        let posed = fk(rig, &pose);
        let mut frame = Frame::new(
            opts.session_id.clone(),
            f as u64,
            f as f64 * bvh.frame_time as f64,
        );
        frame.set_mode(mocap_core::mode::Mode::Transfer, "bvh");
        let mut s = Subject::new(opts.track_id);
        s.body = Some(mocap_core::stream::BodyObservation {
            skeleton_id: topology::CANONICAL_BODY.into(),
            space: Space::World,
            joints: (0..rig.len())
                .filter(|&c| mapping.joints[c].is_some())
                .map(|c| JointMeasurement {
                    joint_id: c as u16,
                    position: Some(posed.heads[c]),
                    rotation: Some(pose.rotations[c].0),
                    confidence: 1.0,
                    covariance: None,
                })
                .collect(),
        });
        s.root = Some(Measurement::certain(Transform {
            position: root,
            rotation: posed.rotations[0].0,
        }));
        frame.subjects.push(s);
        frame.sources.push(mocap_core::stream::SourceInfo {
            source_id: "bvh".into(),
            camera_id: None,
        });
        frames.push(frame);
    }
    Ok(Import {
        frames,
        mapping,
        unmapped,
        unit_scale: unit,
        frame_time: bvh.frame_time,
    })
}

/// Options for [`armature`].
#[derive(Clone, Debug, PartialEq)]
pub struct ArmatureOptions {
    /// Metres per BVH unit; `None` guesses from the skeleton height, as [`import`] does.
    pub unit_scale: Option<f32>,
    /// The file is Z-up (most BVH is Y-up).
    pub z_up: bool,
    /// The character's name, which becomes the rig's.
    pub name: String,
}

impl Default for ArmatureOptions {
    fn default() -> Self {
        ArmatureOptions {
            unit_scale: None,
            z_up: false,
            name: "bvh".into(),
        }
    }
}

/// Import a BVH **hierarchy** as an armature: the character, not the motion (`IO-6`).
///
/// [`import`] reads the same file's `MOTION` block onto the Canonical Rig; this reads its
/// `HIERARCHY` block as a skeleton in its own right, so a BVH file can be the *target* of a
/// retarget and not only its source. [`mocap_rig::Rig::from_armature`] turns the result into a
/// `Rig`, and `mocap-retarget` decides whether that rig is a usable target — this crate is
/// NEUTRAL and names no mapper crate, which is also why the mapping is not computed here.
///
/// **BVH, not glTF.** `IO-6`'s acceptance criterion allowed either; BVH is what this crate
/// already parses, unit-guesses and axis-converts, so the importer is a hierarchy walk over
/// [`Bvh::world`] rather than a second file format. The glTF skin route landed afterwards as
/// `IO-7` ([`crate::gltf::skin_armature`]), and it recovers the bone frames this one cannot —
/// while a hierarchy's `End Site` still states a *leaf's* tail, which a skin does not.
///
/// **Deriving what a hierarchy does not carry.** A BVH joint has an offset and no bone frame,
/// so each bone's frame is the minimal-twist one: local Y along the direction from its head to
/// its tail ([`Quat::between`] from `+Y`), with no roll, because the file states none. The tail
/// is, in order: the joint the canonical bone's `direction_child` maps to (so a hips joint
/// points up its spine and not down a leg), else the child furthest from the head, else the
/// `End Site`. A joint with none of those has no length and is refused
/// ([`BvhError::NoLength`]) rather than imported as a zero-length bone, which would make every
/// proportion measured off it a lie.
///
/// Units and axes are `conventions`' — the same conversion `import` applies, so the clip and
/// the character from one file agree on which way it faces.
pub fn armature(
    rig: &Rig,
    bvh: &Bvh,
    opts: &ArmatureOptions,
) -> Result<mocap_rig::rig::Armature, BvhError> {
    use mocap_rig::rig::{Armature, ArmatureBone};

    let mapping = Mapping::by_name(rig, bvh);
    let (conv, unit) = conventions(rig, bvh, &mapping, opts.unit_scale, opts.z_up);
    let rest = bvh.world(None);
    let rest_pos: Vec<Vec3> = rest
        .iter()
        .map(|(_, p)| scale(conv.rotate(*p), unit))
        .collect();
    // The canonical bone each source joint was found for, which is `ArmatureBone::like`: a
    // hint for the per-bone parameters an armature file does not carry, not a mapping.
    let mut like: Vec<Option<String>> = vec![None; bvh.joints.len()];
    for (c, m) in mapping.joints.iter().enumerate() {
        if let Some(b) = m {
            like[*b] = Some(rig.joints[c].name.clone());
        }
    }
    let mut bones = Vec::with_capacity(bvh.joints.len());
    for (b, j) in bvh.joints.iter().enumerate() {
        let head = rest_pos[b];
        let tail = like[b]
            .as_deref()
            .and_then(|n| rig.index(n))
            .and_then(|c| direction_child(rig, c))
            .and_then(|k| mapping.joints[k])
            .map(|bk| rest_pos[bk])
            .or_else(|| {
                bvh.children(b)
                    .max_by(|&x, &y| {
                        distance(rest_pos[x], head).total_cmp(&distance(rest_pos[y], head))
                    })
                    .map(|k| rest_pos[k])
            })
            .or_else(|| j.end_site.map(|e| add(head, scale(conv.rotate(e), unit))))
            .ok_or_else(|| BvhError::NoLength(j.name.clone()))?;
        let dir = sub(tail, head);
        if length(dir) <= 1e-6 {
            return Err(BvhError::NoLength(j.name.clone()));
        }
        bones.push(ArmatureBone {
            name: j.name.clone(),
            parent: j.parent,
            rest_head: head,
            rest_rotation: Quat::between([0.0, 1.0, 0.0], dir),
            length: length(dir),
            like: like[b].clone(),
        });
    }
    Ok(Armature {
        name: opts.name.clone(),
        source: "BVH hierarchy".into(),
        bones,
    })
}

/// Write canonical poses as BVH (Y-up, metres, ZXY rotation channels, canonical bone names).
/// The BVH rest pose is the canonical rest with identity joint rotations.
pub fn export(rig: &Rig, poses: &[mocap_core::pose::Pose], frame_time: f32) -> String {
    let mut s = String::from("HIERARCHY\n");
    let rest = fk(rig, &mocap_rig::rest_pose(rig));
    fn write_joint(s: &mut String, rig: &Rig, rest: &mocap_rig::WorldPose, j: usize, depth: usize) {
        let ind = "  ".repeat(depth);
        let joint = &rig.joints[j];
        let off = match joint.parent {
            Some(p) => sub(rest.heads[j], rest.heads[p]),
            None => rest.heads[j],
        };
        let kw = if joint.parent.is_none() {
            "ROOT"
        } else {
            "JOINT"
        };
        let _ = writeln!(s, "{ind}{kw} {}\n{ind}{{", joint.name);
        let _ = writeln!(s, "{ind}  OFFSET {} {} {}", off[0], off[1], off[2]);
        if joint.parent.is_none() {
            let _ = writeln!(
                s,
                "{ind}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
            );
        } else {
            let _ = writeln!(s, "{ind}  CHANNELS 3 Zrotation Xrotation Yrotation");
        }
        if joint.children.is_empty() {
            let tail = sub(rest.tail(rig, j), rest.heads[j]);
            let _ = writeln!(
                s,
                "{ind}  End Site\n{ind}  {{\n{ind}    OFFSET {} {} {}\n{ind}  }}",
                tail[0], tail[1], tail[2]
            );
        }
        for &c in &joint.children {
            write_joint(s, rig, rest, c, depth + 1);
        }
        let _ = writeln!(s, "{ind}}}");
    }
    write_joint(&mut s, rig, &rest, 0, 0);
    let order: Vec<usize> = {
        fn walk(rig: &Rig, j: usize, out: &mut Vec<usize>) {
            out.push(j);
            for &c in &rig.joints[j].children {
                walk(rig, c, out);
            }
        }
        let mut v = vec![];
        walk(rig, 0, &mut v);
        v
    };
    let _ = writeln!(
        s,
        "MOTION\nFrames: {}\nFrame Time: {}",
        poses.len(),
        frame_time
    );
    for p in poses {
        let w = fk(rig, p);
        let mut row: Vec<String> = Vec::with_capacity(3 + 3 * rig.len());
        for &j in &order {
            // BVH local rotation: delta of this joint relative to the rest, in the parent's
            // rest-aligned frame (BVH rest rotations are identity).
            let d = w.delta(rig, j);
            let pd = rig.joints[j]
                .parent
                .map_or(Quat::IDENTITY, |par| w.delta(rig, par));
            let local = pd.inverse() * d;
            // ZXY channels compose as Rz * Rx * Ry = from_euler(YXZ).
            let e = local.to_euler(EulerOrder::YXZ);
            if rig.joints[j].parent.is_none() {
                for c in p.root_position {
                    row.push(format!("{c}"));
                }
            }
            for a in [e[2], e[0], e[1]] {
                row.push(format!("{}", a.to_degrees()));
            }
        }
        let _ = writeln!(s, "{}", row.join(" "));
    }
    s
}

/// Mean distance between canonical joint positions of two imports (diagnostics and tests).
pub fn mean_joint_distance(a: &Frame, b: &Frame) -> Option<f32> {
    let ja = &a.subjects.first()?.body.as_ref()?.joints;
    let jb = &b.subjects.first()?.body.as_ref()?.joints;
    let mut sum = 0.0;
    let mut n = 0;
    for x in ja {
        if let Some(y) = jb.iter().find(|y| y.joint_id == x.joint_id)
            && let (Some(p), Some(q)) = (x.position, y.position)
        {
            sum += distance(p, q);
            n += 1;
        }
    }
    (n > 0).then(|| sum / n as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mocap_core::math::normalize;
    use mocap_core::pose::Pose;
    use mocap_rig::rest_pose;
    use mocap_rig::testutil::{Lcg, random_pose};

    const TINY: &str = "HIERARCHY
ROOT Hips
{
  OFFSET 0 90 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT LeftUpLeg
  {
    OFFSET 10 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -80 0
    }
  }
  JOINT RightUpLeg
  {
    OFFSET -10 0 0
    CHANNELS 3 Zrotation Xrotation Yrotation
    End Site
    {
      OFFSET 0 -80 0
    }
  }
}
MOTION
Frames: 2
Frame Time: 0.0333333
0 90 0 0 0 0 0 0 0 0 0 0
5 90 0 0 90 0 0 0 0 0 0 0
";

    #[test]
    fn parses_hierarchy_and_motion() {
        let b = Bvh::parse(TINY).unwrap();
        assert_eq!(b.joints.len(), 3);
        assert_eq!(b.joints[1].parent, Some(0));
        assert_eq!(b.frames.len(), 2);
        assert_eq!(b.joints[0].channels.len(), 6);
        let w = b.world(Some(1));
        // Hips rotated 90 degrees about X: the left hip offset (10, 0, 0) is unchanged.
        assert!(distance(w[1].1, [15.0, 90.0, 0.0]) < 1e-4);
    }

    #[test]
    fn reports_parse_errors_with_lines() {
        let bad = TINY.replace("OFFSET 10 0 0", "OFFSET 10 zero 0");
        assert!(matches!(
            Bvh::parse(&bad),
            Err(BvhError::Parse { line: 8, .. })
        ));
        let short = TINY.replace("5 90 0 0 90 0 0 0 0 0 0 0", "5 90 0");
        assert!(matches!(
            Bvh::parse(&short),
            Err(BvhError::FrameWidth { .. })
        ));
    }

    #[test]
    fn names_from_common_conventions_map() {
        let rig = Rig::canonical();
        for (src, canon) in [
            ("mixamorig:LeftForeArm", "forearm_l"),
            ("RightUpLeg", "thigh_r"),
            ("LeftHandIndex2", "index_2_l"),
            ("RHand", "hand_r"),
            ("Spine1", "chest"),
            ("LeftToeBase", "toe_l"),
            ("RightHandPinky3", "pinky_3_r"),
        ] {
            let n = normalise(src);
            assert!(aliases(canon).contains(&n), "{src} -> {canon} ({n})");
        }
        let _ = rig;
    }

    fn sample_poses(rig: &Rig) -> Vec<Pose> {
        (0..4)
            .map(|i| {
                let mut p = rest_pose(rig);
                let a = i as f32 * 0.2;
                p.rotations[rig.idx("forearm_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], a + 0.3);
                p.rotations[rig.idx("upper_arm_r")] =
                    Quat::from_euler(EulerOrder::XYZ, [0.4, -a, 0.2]);
                p.rotations[rig.idx("thigh_l")] = Quat::from_axis_angle([1.0, 0.0, 0.0], -a);
                p.rotations[rig.idx("index_2_r")] = Quat::from_axis_angle([1.0, 0.0, 0.0], a);
                p.rotations[0] = Quat::from_axis_angle([0.0, 1.0, 0.0], a);
                p.root_position[2] += a;
                p
            })
            .collect()
    }

    /// Canonical poses -> BVH -> import recovers the same joint positions and rotations.
    #[test]
    fn export_import_round_trip() {
        let rig = Rig::canonical();
        let poses = sample_poses(&rig);
        let text = export(&rig, &poses, 1.0 / 30.0);
        let bvh = Bvh::parse(&text).unwrap();
        let imp = import(&rig, &bvh, &ImportOptions::default()).unwrap();
        assert!(imp.unmapped.is_empty(), "{:?}", imp.unmapped);
        assert_eq!(imp.unit_scale, 1.0);
        for (p, f) in poses.iter().zip(&imp.frames) {
            mocap_core::validate::validate_frame(f, None).unwrap();
            let w = fk(&rig, p);
            for j in &f.subjects[0].body.as_ref().unwrap().joints {
                let c = j.joint_id as usize;
                assert!(
                    distance(j.position.unwrap(), w.heads[c]) < 2e-3,
                    "{}",
                    rig.joints[c].name
                );
                assert!(
                    Quat(j.rotation.unwrap()).angle_to(p.rotations[c]) < 5e-3,
                    "{}",
                    rig.joints[c].name
                );
            }
        }
    }

    /// A T-pose source in centimetres facing -Z with Mixamo names still lands on the A-pose rig.
    #[test]
    fn retargets_a_foreign_t_pose_skeleton() {
        let rig = Rig::canonical();
        let text = "HIERARCHY
ROOT mixamorig:Hips
{
  OFFSET 0 100 0
  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
  JOINT mixamorig:Spine { OFFSET 0 10 0 CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT mixamorig:Spine1 { OFFSET 0 15 0 CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT mixamorig:Spine2 { OFFSET 0 15 0 CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:Neck { OFFSET 0 15 0 CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT mixamorig:Head { OFFSET 0 10 0 CHANNELS 3 Zrotation Xrotation Yrotation End Site { OFFSET 0 20 0 } } }
        JOINT mixamorig:LeftShoulder { OFFSET -5 10 0 CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT mixamorig:LeftArm { OFFSET -12 0 0 CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT mixamorig:LeftForeArm { OFFSET -28 0 0 CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT mixamorig:LeftHand { OFFSET -25 0 0 CHANNELS 3 Zrotation Xrotation Yrotation End Site { OFFSET -18 0 0 } } } } }
        JOINT mixamorig:RightShoulder { OFFSET 5 10 0 CHANNELS 3 Zrotation Xrotation Yrotation
          JOINT mixamorig:RightArm { OFFSET 12 0 0 CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT mixamorig:RightForeArm { OFFSET 28 0 0 CHANNELS 3 Zrotation Xrotation Yrotation
              JOINT mixamorig:RightHand { OFFSET 25 0 0 CHANNELS 3 Zrotation Xrotation Yrotation End Site { OFFSET 18 0 0 } } } } } } } }
  JOINT mixamorig:LeftUpLeg { OFFSET -10 0 0 CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT mixamorig:LeftLeg { OFFSET 0 -45 0 CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT mixamorig:LeftFoot { OFFSET 0 -45 0 CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:LeftToeBase { OFFSET 0 -8 -12 CHANNELS 3 Zrotation Xrotation Yrotation End Site { OFFSET 0 0 -6 } } } } }
  JOINT mixamorig:RightUpLeg { OFFSET 10 0 0 CHANNELS 3 Zrotation Xrotation Yrotation
    JOINT mixamorig:RightLeg { OFFSET 0 -45 0 CHANNELS 3 Zrotation Xrotation Yrotation
      JOINT mixamorig:RightFoot { OFFSET 0 -45 0 CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:RightToeBase { OFFSET 0 -8 -12 CHANNELS 3 Zrotation Xrotation Yrotation End Site { OFFSET 0 0 -6 } } } } }
}
MOTION
Frames: 2
Frame Time: 0.04
";
        // Frame 0: rest (T-pose). Frame 1: left elbow bent 90 degrees (about the source's Y).
        let width = 6 + 3 * 21;
        let rest_row = vec!["0"; width].join(" ").replacen("0 0 0", "0 100 0", 1);
        let mut bent: Vec<String> = rest_row.split(' ').map(String::from).collect();
        // LeftForeArm is the 9th joint in file order (index 8): channels at 6 + 3 * 7.
        bent[6 + 3 * 7 + 2] = "-90".into();
        let text = format!("{text}{rest_row}\n{}\n", bent.join(" "));
        let bvh = Bvh::parse(&text).unwrap();
        let imp = import(&rig, &bvh, &ImportOptions::default()).unwrap();
        assert_eq!(imp.unit_scale, 0.01);
        assert!(imp.mapping.mapped() >= 19);
        // Frame 0 is the source T-pose: arms horizontal on the canonical rig, left arm on +X.
        let f0 = &imp.frames[0].subjects[0].body.as_ref().unwrap().joints;
        let pos = |js: &[JointMeasurement], n: &str| {
            js.iter()
                .find(|j| j.joint_id as usize == rig.idx(n))
                .unwrap()
                .position
                .unwrap()
        };
        let (sh, hand) = (pos(f0, "upper_arm_l"), pos(f0, "hand_l"));
        assert!(
            hand[0] > sh[0] + 0.4,
            "left arm must point to +X: {sh:?} {hand:?}"
        );
        assert!(
            (hand[1] - sh[1]).abs() < 0.05,
            "T-pose arm must be horizontal"
        );
        // Feet stay on the ground at rest; toes point forward (+Z).
        let (ankle, toe) = (pos(f0, "foot_l"), pos(f0, "toe_l"));
        assert!(toe[2] > ankle[2]);
        // Frame 1: the forearm bends, the hand moves away from the straight line.
        let f1 = &imp.frames[1].subjects[0].body.as_ref().unwrap().joints;
        let elbow = pos(f1, "forearm_l");
        let hand1 = pos(f1, "hand_l");
        assert!(
            (hand1[0] - elbow[0]).abs() < 0.05,
            "forearm should be perpendicular after bending"
        );
    }

    // --- Source skeletons built in the test, so the rest pose and the chain lengths can
    // --- differ from the canonical rig's.

    #[derive(Clone, Debug)]
    struct Node {
        name: String,
        parent: Option<usize>,
        offset: Vec3,
        end_site: Option<Vec3>,
    }

    /// One frame of source motion: the root's absolute position channels, and a local
    /// rotation per node (written as the ZXY channels the hierarchy declares).
    #[derive(Clone, Debug)]
    struct Row {
        root: Vec3,
        rotations: Vec<Quat>,
    }

    /// A source skeleton with canonical bone names whose BVH rest pose (all rotations
    /// identity) reproduces `rest`.
    fn nodes_from_pose(rig: &Rig, rest: &Pose) -> Vec<Node> {
        let w = fk(rig, rest);
        rig.joints
            .iter()
            .enumerate()
            .map(|(j, joint)| Node {
                name: joint.name.clone(),
                parent: joint.parent,
                offset: match joint.parent {
                    Some(p) => sub(w.heads[j], w.heads[p]),
                    None => w.heads[j],
                },
                end_site: joint
                    .children
                    .is_empty()
                    .then(|| sub(w.tail(rig, j), w.heads[j])),
            })
            .collect()
    }

    /// Channel order of a BVH file: depth first, children in node order.
    fn dfs(nodes: &[Node], j: usize, out: &mut Vec<usize>) {
        out.push(j);
        for (k, n) in nodes.iter().enumerate() {
            if n.parent == Some(j) {
                dfs(nodes, k, out);
            }
        }
    }

    fn write_bvh(nodes: &[Node], motion: &[Row], frame_time: f32) -> String {
        fn emit(s: &mut String, nodes: &[Node], j: usize, depth: usize) {
            let ind = "  ".repeat(depth);
            let n = &nodes[j];
            let kw = if n.parent.is_none() { "ROOT" } else { "JOINT" };
            let _ = writeln!(s, "{ind}{kw} {}\n{ind}{{", n.name);
            let _ = writeln!(
                s,
                "{ind}  OFFSET {} {} {}",
                n.offset[0], n.offset[1], n.offset[2]
            );
            let _ = if n.parent.is_none() {
                writeln!(
                    s,
                    "{ind}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
                )
            } else {
                writeln!(s, "{ind}  CHANNELS 3 Zrotation Xrotation Yrotation")
            };
            if let Some(e) = n.end_site {
                let _ = writeln!(
                    s,
                    "{ind}  End Site\n{ind}  {{\n{ind}    OFFSET {} {} {}\n{ind}  }}",
                    e[0], e[1], e[2]
                );
            }
            for (k, c) in nodes.iter().enumerate() {
                if c.parent == Some(j) {
                    emit(s, nodes, k, depth + 1);
                }
            }
            let _ = writeln!(s, "{ind}}}");
        }
        let mut s = String::from("HIERARCHY\n");
        emit(&mut s, nodes, 0, 0);
        let order = {
            let mut v = vec![];
            dfs(nodes, 0, &mut v);
            v
        };
        let _ = writeln!(
            s,
            "MOTION\nFrames: {}\nFrame Time: {frame_time}",
            motion.len()
        );
        for row in motion {
            let mut out: Vec<String> = vec![];
            for &j in &order {
                if nodes[j].parent.is_none() {
                    for c in row.root {
                        out.push(format!("{c}"));
                    }
                }
                // ZXY channels compose as Rz * Rx * Ry = from_euler(YXZ).
                let e = row.rotations[j].to_euler(EulerOrder::YXZ);
                for a in [e[2], e[0], e[1]] {
                    out.push(format!("{}", a.to_degrees()));
                }
            }
            let _ = writeln!(s, "{}", out.join(" "));
        }
        s
    }

    /// Re-express a source in a frame rotated by `r` and scaled by `s`: offsets rotate and
    /// scale, local rotations are conjugated (the BVH rest rotations stay identity).
    fn transform_source(nodes: &[Node], motion: &[Row], r: Quat, s: f32) -> (Vec<Node>, Vec<Row>) {
        let nodes = nodes
            .iter()
            .map(|n| Node {
                offset: scale(r.rotate(n.offset), s),
                end_site: n.end_site.map(|e| scale(r.rotate(e), s)),
                ..n.clone()
            })
            .collect();
        let motion = motion
            .iter()
            .map(|row| Row {
                root: scale(r.rotate(row.root), s),
                rotations: row
                    .rotations
                    .iter()
                    .map(|q| (r * *q * r.inverse()).normalized())
                    .collect(),
            })
            .collect();
        (nodes, motion)
    }

    /// Frame 0 is the source at its own rest; later frames rotate every node a little and
    /// walk the root forward.
    fn source_motion(nodes: &[Node], frames: usize, seed: u64) -> Vec<Row> {
        let mut rng = Lcg(seed);
        (0..frames)
            .map(|f| Row {
                root: add(nodes[0].offset, [0.0, 0.0, 0.1 * f as f32]),
                rotations: nodes
                    .iter()
                    .map(|_| {
                        if f == 0 {
                            Quat::IDENTITY
                        } else {
                            Quat::from_rotation_vector([
                                rng.range(-0.25, 0.25),
                                rng.range(-0.25, 0.25),
                                rng.range(-0.25, 0.25),
                            ])
                        }
                    })
                    .collect(),
            })
            .collect()
    }

    /// Remove a node, hanging its children off its parent with the offsets added, the way a
    /// source with a shorter chain would have them.
    fn drop_node(nodes: &[Node], motion: &[Row], name: &str) -> (Vec<Node>, Vec<Row>) {
        let at = nodes.iter().position(|n| n.name == name).expect("node");
        let parent = nodes[at].parent.expect("not the root");
        let mut kept: Vec<Node> = vec![];
        let mut remap = vec![usize::MAX; nodes.len()];
        let leaf = !nodes.iter().any(|n| n.parent == Some(at));
        for (i, n) in nodes.iter().enumerate() {
            if i == at {
                continue;
            }
            remap[i] = kept.len();
            let mut n = n.clone();
            if n.parent == Some(at) {
                n.parent = Some(parent);
                n.offset = add(n.offset, nodes[at].offset);
            }
            kept.push(n);
        }
        if leaf {
            // The parent becomes the leaf, so it inherits the removed bone as its End Site.
            kept[remap[parent]].end_site = Some(add(
                nodes[at].offset,
                nodes[at].end_site.unwrap_or([0.0; 3]),
            ));
        }
        for n in &mut kept {
            n.parent = n.parent.map(|p| remap[p]);
        }
        let motion = motion
            .iter()
            .map(|r| Row {
                root: r.root,
                rotations: (0..nodes.len())
                    .filter(|&i| i != at)
                    .map(|i| r.rotations[i])
                    .collect(),
            })
            .collect();
        (kept, motion)
    }

    /// A source rest pose that differs from the canonical A-pose everywhere except the pelvis
    /// and the thighs, which stay at rest so that the importer's axis guess (taken from the
    /// hip axis) is the identity -- see `a_canonical_rest_source_imports_as_the_canonical_rest`.
    fn foreign_rest(rig: &Rig, seed: u64) -> Pose {
        let mut rng = Lcg(seed);
        let mut p = rest_pose(rig);
        for (j, joint) in rig.joints.iter().enumerate() {
            if j == 0 || joint.name.starts_with("thigh_") {
                continue;
            }
            p.rotations[j] = Quat::from_rotation_vector([
                rng.range(-0.3, 0.3),
                rng.range(-0.3, 0.3),
                rng.range(-0.3, 0.3),
            ]);
        }
        p
    }

    fn body_of(frame: &Frame) -> &[JointMeasurement] {
        &frame.subjects[0].body.as_ref().expect("body").joints
    }

    fn pos_of(frame: &Frame, c: usize) -> Option<Vec3> {
        body_of(frame)
            .iter()
            .find(|j| j.joint_id as usize == c)?
            .position
    }

    /// Unit direction from bone `c`'s head to its direction child's head, or `None` when
    /// either end is missing from the observation.
    fn dir_of(rig: &Rig, frame: &Frame, c: usize) -> Option<Vec3> {
        let k = direction_child(rig, c)?;
        Some(normalize(sub(pos_of(frame, k)?, pos_of(frame, c)?)))
    }

    /// Rebuild the canonical pose an imported frame describes; bones the source did not have
    /// are left at rest, which is exactly what the importer wrote.
    fn pose_from_frame(rig: &Rig, frame: &Frame) -> Pose {
        let mut p = rest_pose(rig);
        let s = &frame.subjects[0];
        p.root_position = s.root.as_ref().expect("root").value.position;
        for j in body_of(frame) {
            p.rotations[j.joint_id as usize] = Quat(j.rotation.expect("rotation"));
        }
        p
    }

    fn imported(rig: &Rig, nodes: &[Node], motion: &[Row], opts: &ImportOptions) -> Import {
        let bvh = Bvh::parse(&write_bvh(nodes, motion, 1.0 / 50.0)).expect("parses");
        import(rig, &bvh, opts).expect("imports")
    }

    /// A fixed-seed clip of canonical poses survives export to BVH and re-import.
    ///
    /// Tolerances: the exporter writes each local rotation as ZXY Euler degrees in decimal
    /// `f32` text and the importer rebuilds world rotations through `Quat::between` and
    /// `local_from_world`, so error accumulates down a chain of up to five bones. 5e-3 rad is
    /// comfortably above the ~9e-4 rad noise floor of `Quat::angle_to` (2*acos of an f32 dot
    /// product) and still far below a visible error; positions follow from those rotations
    /// times bone lengths under 0.5 m, hence 2 mm.
    #[test]
    fn export_then_import_preserves_a_random_clip() {
        let rig = Rig::canonical();
        let mut rng = Lcg(0xb00c);
        let poses: Vec<Pose> = (0..8).map(|_| random_pose(&rig, &mut rng, 0.4)).collect();
        let text = export(&rig, &poses, 1.0 / 30.0);
        let bvh = Bvh::parse(&text).unwrap();
        assert_eq!(bvh.frames.len(), 8);
        assert!((bvh.frame_time - 1.0 / 30.0).abs() < 1e-7);
        let imp = import(&rig, &bvh, &ImportOptions::default()).unwrap();
        assert!(imp.unmapped.is_empty(), "{:?}", imp.unmapped);
        assert_eq!(imp.unit_scale, 1.0);
        assert_eq!(imp.mapping.mapped(), rig.len());
        for (f, (pose, frame)) in poses.iter().zip(&imp.frames).enumerate() {
            mocap_core::validate::validate_frame(frame, None).unwrap();
            // `Frame Time` is an f32 field, so a 30 Hz clip's timestamps carry the f32
            // rounding of 1/30 (~2e-9 per frame), not exact f64 thirtieths.
            let step = (1.0f32 / 30.0) as f64;
            assert!((frame.timestamp - f as f64 * step).abs() < 1e-12);
            assert_eq!(frame.mode(), Some(mocap_core::mode::Mode::Transfer));
            // The reference observation: what the daemon publishes for this pose.
            let want = mocap_rig::canonical::observe(&rig, pose, true);
            let got = &frame.subjects[0].body.as_ref().unwrap();
            assert_eq!(got.skeleton_id, want.skeleton_id);
            assert_eq!(got.space, want.space);
            assert_eq!(got.joints.len(), want.joints.len());
            for (g, w) in got.joints.iter().zip(&want.joints) {
                let c = g.joint_id as usize;
                let name = &rig.joints[c].name;
                assert_eq!(g.joint_id, w.joint_id);
                assert_eq!(g.confidence, 1.0, "{name}");
                assert!(
                    distance(g.position.unwrap(), w.position.unwrap()) < 2e-3,
                    "frame {f} position of {name}"
                );
                assert!(
                    Quat(g.rotation.unwrap()).angle_to(Quat(w.rotation.unwrap())) < 5e-3,
                    "frame {f} rotation of {name}"
                );
            }
        }
    }

    /// A source whose rest pose *is* the canonical rest needs no axis conversion: frame 0 of
    /// the import reproduces the canonical rest. The tests below rely on this, because it
    /// pins the importer's axis guess to the identity for sources built this way.
    #[test]
    fn a_canonical_rest_source_imports_as_the_canonical_rest() {
        let rig = Rig::canonical();
        let nodes = nodes_from_pose(&rig, &rest_pose(&rig));
        let imp = imported(
            &rig,
            &nodes,
            &source_motion(&nodes, 1, 1),
            &ImportOptions::default(),
        );
        assert!(imp.unmapped.is_empty(), "{:?}", imp.unmapped);
        let rw = fk(&rig, &rest_pose(&rig));
        for c in 0..rig.len() {
            assert!(
                distance(pos_of(&imp.frames[0], c).unwrap(), rw.heads[c]) < 1e-3,
                "{}",
                rig.joints[c].name
            );
        }
    }

    /// The rest-pose difference `D` is removed, so a source with a different rest pose lands
    /// on the canonical rig in the source's own rest orientation, and from there every bone
    /// follows the source's world rotation: `W_canonical(t) = W_source(t) * D * R_rest`.
    ///
    /// Tolerance 5e-3 on unit directions (~0.3 degrees): the source rotations go through
    /// decimal ZXY degrees and `Quat::between`, and a direction is read back from two f32
    /// joint positions that are up to 2 m from the origin.
    #[test]
    fn rest_pose_difference_is_removed_and_world_deltas_follow_the_source() {
        let rig = Rig::canonical();
        let src_rest = foreign_rest(&rig, 0x5e1f);
        let nodes = nodes_from_pose(&rig, &src_rest);
        let motion = source_motion(&nodes, 4, 0xd1ff);
        let bvh = Bvh::parse(&write_bvh(&nodes, &motion, 1.0 / 60.0)).unwrap();
        let imp = import(&rig, &bvh, &ImportOptions::default()).unwrap();
        assert!(imp.unmapped.is_empty(), "{:?}", imp.unmapped);
        let sw = fk(&rig, &src_rest);
        // Frame 0 is the source at rest: `D` has turned every canonical bone onto the
        // source's rest direction, even though the canonical rest points elsewhere.
        let mut moved = 0;
        for c in 0..rig.len() {
            let Some(k) = direction_child(&rig, c) else {
                continue;
            };
            let want = normalize(sub(sw.heads[k], sw.heads[c]));
            let rest_dir = normalize(sub(
                fk(&rig, &rest_pose(&rig)).heads[k],
                fk(&rig, &rest_pose(&rig)).heads[c],
            ));
            if distance(want, rest_dir) > 0.05 {
                moved += 1;
            }
            let got = dir_of(&rig, &imp.frames[0], c).unwrap();
            assert!(
                distance(got, want) < 5e-3,
                "rest direction of {}: {got:?} vs {want:?}",
                rig.joints[c].name
            );
        }
        assert!(
            moved > 20,
            "only {moved} bones actually differ from the rest"
        );
        // Later frames: the canonical direction is the source's world rotation applied to
        // the frame-0 direction, because `D * R_rest` is the only thing between them.
        for f in 1..motion.len() {
            let w = bvh.world(Some(f));
            for c in 0..rig.len() {
                if direction_child(&rig, c).is_none() {
                    continue;
                }
                let b = imp.mapping.joints[c].unwrap();
                let want = normalize(w[b].0.rotate(dir_of(&rig, &imp.frames[0], c).unwrap()));
                let got = dir_of(&rig, &imp.frames[f], c).unwrap();
                assert!(
                    distance(got, want) < 5e-3,
                    "frame {f} direction of {}: {got:?} vs {want:?}",
                    rig.joints[c].name
                );
            }
        }
    }

    /// The guess and the height it is taken from are **exposed**, so a caller supplying an
    /// explicit `unit_scale` can report what it overrode (`CLI-10`).
    ///
    /// Measured on the canonical-proportioned source: ~1.7 units tall in metres guesses 1.0,
    /// the same source x100 is ~170 units and guesses 0.01, and x(1/0.0254) is ~67 and guesses
    /// 0.0254. `rest_height` is read along the file's up axis, so a Z-up source read as Y-up
    /// reports its *depth* instead -- which is exactly why `z_up` is an argument here and not
    /// something the file could answer.
    #[test]
    fn the_unit_guess_and_the_height_it_is_taken_from_are_exposed() {
        let rig = Rig::canonical();
        let base = nodes_from_pose(&rig, &foreign_rest(&rig, 0x1111));
        let motion = source_motion(&base, 2, 0x2222);
        for (factor, want) in [(1.0, 1.0), (100.0, 0.01), (1.0 / 0.0254, 0.0254)] {
            let (n, m) = transform_source(&base, &motion, Quat::IDENTITY, factor);
            let bvh = Bvh::parse(&write_bvh(&n, &m, 1.0 / 50.0)).expect("parses");
            let h = rest_height(&bvh, false);
            assert_eq!(guess_unit_scale(&bvh, false), want, "x{factor}: {h} units");
            // The guess is the one the import applies when no scale is given.
            let imp = imported(&rig, &n, &m, &ImportOptions::default());
            assert_eq!(imp.unit_scale, guess_unit_scale(&bvh, false));
            // The height in metres is the figure a unit is sanity-checked against.
            assert!(
                (1.5..2.0).contains(&(h * want)),
                "x{factor}: {} m",
                h * want
            );
        }

        // Read along the wrong axis, the height is the character's depth and the guess follows
        // it: there is no "the guess failed" case, only a guess from the wrong number.
        let bvh = Bvh::parse(&write_bvh(&base, &motion, 1.0 / 50.0)).expect("parses");
        let across = rest_height(&bvh, true);
        assert!(
            across < 1.0,
            "a standing character is not 1 m deep: {across}"
        );
        assert_eq!(guess_unit_scale(&bvh, true), 1.0);
    }

    /// Units are guessed from the skeleton height -- metres, centimetres or inches -- and an
    /// explicit `unit_scale` overrides the guess. All of them land on the same motion.
    #[test]
    fn units_are_guessed_from_the_skeleton_height_and_can_be_overridden() {
        let rig = Rig::canonical();
        let base = nodes_from_pose(&rig, &foreign_rest(&rig, 0x1111));
        let motion = source_motion(&base, 2, 0x2222);
        let metres = imported(&rig, &base, &motion, &ImportOptions::default());
        assert_eq!(metres.unit_scale, 1.0);
        for (factor, want) in [(100.0, 0.01), (1.0 / 0.0254, 0.0254)] {
            let (n, m) = transform_source(&base, &motion, Quat::IDENTITY, factor);
            let imp = imported(&rig, &n, &m, &ImportOptions::default());
            assert_eq!(imp.unit_scale, want, "source scaled by {factor}");
            for (f, (a, b)) in metres.frames.iter().zip(&imp.frames).enumerate() {
                let d = mean_joint_distance(a, b).unwrap();
                assert!(d < 2e-3, "scaled by {factor}, frame {f}: {d} m apart");
            }
        }
        // An explicit scale wins over the guess, right or wrong.
        let (n, m) = transform_source(&base, &motion, Quat::IDENTITY, 100.0);
        for s in [0.01, 0.001] {
            let opts = ImportOptions {
                unit_scale: Some(s),
                ..Default::default()
            };
            assert_eq!(imported(&rig, &n, &m, &opts).unit_scale, s);
        }
    }

    /// Axis conversion: a Z-up source and a source facing -Z both land on the project's
    /// convention (Y-up, metres, character facing +Z with its left on +X).
    #[test]
    fn z_up_and_backwards_facing_sources_are_converted_to_y_up_facing_plus_z() {
        let rig = Rig::canonical();
        let base = nodes_from_pose(&rig, &foreign_rest(&rig, 0x3333));
        let motion = source_motion(&base, 3, 0x4444);
        let plain = imported(&rig, &base, &motion, &ImportOptions::default());
        // The reference import really does face +Z with its left on +X.
        let f0 = &plain.frames[0];
        assert!(
            pos_of(f0, rig.idx("thigh_l")).unwrap()[0] > pos_of(f0, rig.idx("thigh_r")).unwrap()[0],
            "left hip must be on +X"
        );

        for (what, r, z_up) in [
            (
                "z-up",
                Quat::from_axis_angle([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2),
                true,
            ),
            (
                "back-facing",
                Quat::from_axis_angle([0.0, 1.0, 0.0], std::f32::consts::PI),
                false,
            ),
        ] {
            let (n, m) = transform_source(&base, &motion, r, 1.0);
            let opts = ImportOptions {
                z_up,
                ..Default::default()
            };
            let imp = imported(&rig, &n, &m, &opts);
            for (f, (a, b)) in plain.frames.iter().zip(&imp.frames).enumerate() {
                let d = mean_joint_distance(a, b).unwrap();
                assert!(d < 3e-3, "{what} frame {f}: {d} m apart");
            }
        }
    }

    /// The module docs claim chains fold naturally. An extra, unmapped twist bone inside the
    /// forearm must not change the canonical motion at all.
    #[test]
    fn an_extra_unmapped_chain_segment_leaves_the_motion_unchanged() {
        let rig = Rig::canonical();
        let base = nodes_from_pose(&rig, &foreign_rest(&rig, 0x7a1));
        let motion = source_motion(&base, 3, 0xbeef);
        let plain = imported(&rig, &base, &motion, &ImportOptions::default());

        // Split forearm_l -> hand_l in two with a bone the name map does not know.
        let (fa, hand) = (rig.idx("forearm_l"), rig.idx("hand_l"));
        let mut nodes = base.clone();
        let twist = nodes.len();
        nodes.push(Node {
            name: "forearm_twist_l".into(),
            parent: Some(fa),
            offset: scale(base[hand].offset, 0.5),
            end_site: None,
        });
        nodes[hand].parent = Some(twist);
        nodes[hand].offset = scale(base[hand].offset, 0.5);
        let mut longer = motion.clone();
        for row in &mut longer {
            row.rotations.push(Quat::IDENTITY);
        }
        let bvh = Bvh::parse(&write_bvh(&nodes, &longer, 1.0 / 50.0)).unwrap();
        assert_eq!(bvh.joints.len(), base.len() + 1);
        assert!(
            bvh.joints.iter().any(|j| j.name == "forearm_twist_l"),
            "the extra bone must be in the file"
        );
        let imp = import(&rig, &bvh, &ImportOptions::default()).unwrap();
        assert_eq!(imp.mapping.mapped(), plain.mapping.mapped());
        assert!(imp.unmapped.is_empty(), "{:?}", imp.unmapped);
        for (f, (a, b)) in plain.frames.iter().zip(&imp.frames).enumerate() {
            let d = mean_joint_distance(a, b).unwrap();
            assert!(
                d < 1e-4,
                "frame {f}: the extra segment moved the result {d} m"
            );
        }
    }

    /// And fewer: a source missing `upper_chest` and both toes still imports. The missing
    /// bones are reported and left out of the observation, the bones around the gap keep the
    /// source's directions, and the foot takes its direction from the source's End Site.
    #[test]
    fn a_source_with_fewer_chain_segments_reports_the_gap_and_keeps_directions() {
        let rig = Rig::canonical();
        let src_rest = foreign_rest(&rig, 0x9ab);
        let full = nodes_from_pose(&rig, &src_rest);
        let motion = source_motion(&full, 2, 0xcafe);
        // Keep the dropped bones' own rotations at identity, so the shorter source has the
        // same geometry as the long one and only the chain length differs.
        let mut motion = motion;
        for name in ["upper_chest", "toe_l", "toe_r"] {
            let j = rig.idx(name);
            for row in &mut motion {
                row.rotations[j] = Quat::IDENTITY;
            }
        }
        let mut nodes = full;
        for name in ["upper_chest", "toe_l", "toe_r"] {
            let (n, m) = drop_node(&nodes, &motion, name);
            nodes = n;
            motion = m;
        }
        assert_eq!(nodes.len(), rig.len() - 3);

        let imp = imported(&rig, &nodes, &motion, &ImportOptions::default());
        let mut missing = imp.unmapped.clone();
        missing.sort();
        assert_eq!(missing, ["toe_l", "toe_r", "upper_chest"]);
        let frame = &imp.frames[0];
        mocap_core::validate::validate_frame(frame, None).unwrap();
        for name in ["upper_chest", "toe_l", "toe_r"] {
            assert!(
                pos_of(frame, rig.idx(name)).is_none(),
                "{name} has no source joint, so it must not be observed"
            );
        }
        assert_eq!(body_of(frame).len(), rig.len() - 3);

        // Every bone that still has a mapped direction child keeps the source's direction.
        let sw = fk(&rig, &src_rest);
        let mut checked = 0;
        for c in 0..rig.len() {
            let Some(got) = dir_of(&rig, frame, c) else {
                continue;
            };
            let k = direction_child(&rig, c).unwrap();
            let want = normalize(sub(sw.heads[k], sw.heads[c]));
            assert!(
                distance(got, want) < 5e-3,
                "{}: {got:?} vs {want:?}",
                rig.joints[c].name
            );
            checked += 1;
        }
        assert!(checked > 20, "only {checked} directions were checkable");

        // The toes are gone, so the source's foot is a leaf: the canonical foot's tail
        // follows its End Site instead.
        let w = fk(&rig, &pose_from_frame(&rig, frame));
        for side in ["l", "r"] {
            let foot = rig.idx(&format!("foot_{side}"));
            let toe = rig.idx(&format!("toe_{side}"));
            let got = normalize(sub(w.tail(&rig, foot), w.heads[foot]));
            let want = normalize(sub(sw.tail(&rig, toe), sw.heads[foot]));
            assert!(
                distance(got, want) < 5e-3,
                "foot_{side} end site: {got:?} vs {want:?}"
            );
        }
    }

    /// Malformed BVH comes back as an error naming what went wrong, never as a panic.
    #[test]
    fn malformed_bvh_errors_cleanly_with_a_useful_message() {
        let cases: Vec<(&str, String, &str)> = vec![
            (
                "no header keyword",
                TINY.replace("HIERARCHY", "GARBAGE"),
                "expected 'HIERARCHY', found 'GARBAGE'",
            ),
            (
                "missing brace",
                TINY.replacen("{\n  OFFSET 0 90 0", "  OFFSET 0 90 0", 1),
                "expected '{', found 'OFFSET'",
            ),
            (
                "stray token in a joint",
                TINY.replace("  JOINT LeftUpLeg", "  WAT\n  JOINT LeftUpLeg"),
                "unexpected 'WAT'",
            ),
            (
                "unknown channel",
                TINY.replace(
                    "Zrotation Xrotation Yrotation",
                    "Wrotation Xrotation Yrotation",
                ),
                "unknown channel 'Wrotation'",
            ),
            (
                "channel count too high",
                TINY.replacen(
                    "CHANNELS 3 Zrotation Xrotation Yrotation",
                    "CHANNELS 4 Zrotation Xrotation Yrotation",
                    1,
                ),
                "unknown channel 'End'",
            ),
            (
                "channel count too low",
                TINY.replacen(
                    "CHANNELS 3 Zrotation Xrotation Yrotation",
                    "CHANNELS 2 Zrotation Xrotation Yrotation",
                    1,
                ),
                "unexpected 'Yrotation'",
            ),
            (
                "non-numeric offset",
                TINY.replace("OFFSET 10 0 0", "OFFSET 10 zero 0"),
                "expected a number, found 'zero'",
            ),
            (
                "non-numeric motion data",
                TINY.replace("5 90 0 0 90 0 0 0 0 0 0 0", "5 90 0 0 ninety 0 0 0 0 0 0 0"),
                "expected a number, found 'ninety'",
            ),
            (
                "truncated hierarchy",
                "HIERARCHY\nROOT Hips\n".to_string(),
                "unexpected end of file",
            ),
            (
                "zero frame time",
                TINY.replace("Frame Time: 0.0333333", "Frame Time: 0"),
                "frame time must be positive",
            ),
            (
                "negative frame time",
                TINY.replace("Frame Time: 0.0333333", "Frame Time: -0.04"),
                "frame time must be positive",
            ),
            (
                "NaN frame time",
                TINY.replace("Frame Time: 0.0333333", "Frame Time: NaN"),
                "frame time must be positive",
            ),
            (
                "infinite frame time",
                TINY.replace("Frame Time: 0.0333333", "Frame Time: inf"),
                "frame time must be positive",
            ),
        ];
        for (what, text, want) in cases {
            let e = Bvh::parse(&text).unwrap_err();
            let message = e.to_string();
            assert!(message.contains(want), "{what}: {message:?} omits {want:?}");
            assert!(
                matches!(e, BvhError::Parse { line, .. } if line > 0),
                "{what}: {message:?} carries no line number"
            );
        }
        // A short motion block names the frame it ran out on and the width it wanted.
        let short = TINY.replace("5 90 0 0 90 0 0 0 0 0 0 0", "5 90 0");
        assert_eq!(
            Bvh::parse(&short).unwrap_err(),
            BvhError::FrameWidth {
                frame: 1,
                got: 3,
                want: 12
            }
        );
        // A `Frames:` count the data cannot back fails on the missing data, not on a huge
        // allocation for the frame vector.
        let huge = TINY.replace("Frames: 2", "Frames: 900000000");
        assert!(matches!(
            Bvh::parse(&huge),
            Err(BvhError::FrameWidth { frame: 2, .. })
        ));
    }

    /// A pathological hierarchy is rejected instead of overflowing the recursive-descent
    /// parser's stack, and a skeleton with no hip-like joint cannot be retargeted at all.
    #[test]
    fn deep_hierarchies_and_rootless_skeletons_are_rejected() {
        let chain = |n: usize| {
            let mut s = String::from(
                "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Zrotation Xrotation Yrotation\n",
            );
            for i in 0..n {
                let _ = writeln!(
                    s,
                    "JOINT J{i}\n{{\nOFFSET 0 1 0\nCHANNELS 3 Zrotation Xrotation Yrotation"
                );
            }
            for _ in 0..=n {
                s.push_str("}\n");
            }
            s.push_str("MOTION\nFrames: 0\nFrame Time: 0.03\n");
            s
        };
        let e = Bvh::parse(&chain(MAX_DEPTH + 10)).unwrap_err();
        assert!(
            e.to_string().contains("nested deeper than"),
            "{e} should name the depth limit"
        );
        // A chain just inside the limit still parses, so the limit is not in anyone's way.
        assert_eq!(
            Bvh::parse(&chain(MAX_DEPTH - 1)).unwrap().joints.len(),
            MAX_DEPTH
        );

        let rig = Rig::canonical();
        let bvh = Bvh::parse(&TINY.replace("Hips", "Thorax")).unwrap();
        assert_eq!(
            import(&rig, &bvh, &ImportOptions::default()),
            Err(BvhError::NoRoot)
        );
        assert!(BvhError::NoRoot.to_string().contains("hips/pelvis"));
    }
    /// The hierarchy of a canonical export, imported back as an **armature**: the skeleton the
    /// file describes, not the motion in it (`IO-6`).
    ///
    /// Bone **heads** come back to 0.1 mm for all 55 (the export writes offsets as decimal
    /// text). Bone **frames and lengths** come back for 50 of them, and the five exceptions are
    /// pinned here with their measured deviation rather than tolerated by a loose bound,
    /// because they are a property of the format and not of this importer: a BVH hierarchy
    /// states where the *next joint* is, never where a bone ends or how it is rolled, so a bone
    /// whose canonical tail is not its child's head cannot come back.
    ///
    /// Measured, canonical rest pose, angle between the canonical bone direction and the
    /// imported one: **`head` 2.063 rad** -- its children are the jaw and the eyes, not the top
    /// of the skull, so the imported head bone points at the jaw; **both clavicles 0.108 rad**
    /// and **both hands 0.126 rad**, whose tails sit past the shoulder and the knuckle the
    /// chain continues from. Everything else is within `FRAME_TOL`.
    ///
    /// None of that makes the import wrong: the retarget's rest alignment is what removes a
    /// rest-frame difference (`mocap_retarget::align`), and conformance reports it as rest
    /// deviation. It is, however, exactly what a glTF **skin** does not lose, since each joint
    /// is a node with a rotation and so states the whole frame:
    /// [`crate::gltf::skin_armature`] recovers all 55 (`IO-7`), and its own test asserts the
    /// five pinned here with it.
    #[test]
    fn a_canonical_hierarchy_imports_back_as_the_canonical_skeleton() {
        /// Tolerance on a bone direction, rad: above `Quat::angle_to`'s ~9e-4 noise floor and
        /// the decimal text's.
        const FRAME_TOL: f32 = 2e-3;
        /// The bones a hierarchy cannot state, and the measured deviation of each.
        const UNSTATEABLE: [(&str, f32); 5] = [
            ("head", 2.063),
            ("clavicle_l", 0.108),
            ("clavicle_r", 0.108),
            ("hand_l", 0.126),
            ("hand_r", 0.126),
        ];

        let rig = Rig::canonical();
        let text = export(&rig, &[rest_pose(&rig)], 1.0 / 30.0);
        let bvh = Bvh::parse(&text).unwrap();
        let a = armature(&rig, &bvh, &ArmatureOptions::default()).unwrap();
        assert_eq!(a.bones.len(), rig.len(), "one bone per canonical bone");
        assert_eq!(a.source, "BVH hierarchy");
        let rw = fk(&rig, &rest_pose(&rig));
        for b in &a.bones {
            let c = rig.index(&b.name).expect("a canonical name");
            assert_eq!(b.like.as_deref(), Some(b.name.as_str()), "{}", b.name);
            assert!(distance(b.rest_head, rw.heads[c]) < 1e-4, "{}", b.name);
            let want = normalize(sub(rw.tail(&rig, c), rw.heads[c]));
            let got = b.rest_rotation.rotate([0.0, 1.0, 0.0]);
            let off = Quat::between(want, got).to_axis_angle().1;
            match UNSTATEABLE.iter().find(|(n, _)| *n == b.name) {
                Some((_, measured)) => assert!(
                    (off - measured).abs() < 0.01,
                    "{}: {off} rad, the pinned measurement is {measured}",
                    b.name
                ),
                None => {
                    assert!(off < FRAME_TOL, "{}: {off} rad", b.name);
                    assert!(
                        (b.length - rig.joints[c].length).abs() < 1e-4,
                        "{}: {} vs {}",
                        b.name,
                        b.length,
                        rig.joints[c].length
                    );
                }
            }
        }

        // And the rig it builds: the world rest pose of the import is the rest pose of the
        // armature, which is what makes the derived local transforms right rather than merely
        // present.
        let imported = mocap_rig::Rig::from_armature(&a).expect("a valid armature");
        let iw = fk(&imported, &rest_pose(&imported));
        for (i, b) in a.bones.iter().enumerate() {
            assert!(distance(iw.heads[i], b.rest_head) < 1e-5, "{}", b.name);
        }
    }

    /// A centimetre, Z-up, Mixamo-named hierarchy imports to metres and Y-up, through the same
    /// `conventions` the motion import uses -- which is the point of sharing it.
    #[test]
    fn an_imported_armature_lands_in_this_projects_conventions() {
        let rig = Rig::canonical();
        let text = export(&rig, &[rest_pose(&rig)], 1.0 / 30.0);
        // Centimetres and Z-up: scale every offset by 100 and swap the Y and Z columns.
        let zup = |t: &str| -> String {
            t.lines()
                .map(|l| match l.trim().strip_prefix("OFFSET ") {
                    Some(v) => {
                        let n: Vec<f32> = v
                            .split_whitespace()
                            .map(|x| x.parse::<f32>().unwrap() * 100.0)
                            .collect();
                        format!("  OFFSET {} {} {}", n[0], -n[2], n[1])
                    }
                    None => l.to_string(),
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let bvh = Bvh::parse(&zup(&text)).unwrap();
        let a = armature(
            &rig,
            &bvh,
            &ArmatureOptions {
                z_up: true,
                name: "zup".into(),
                ..Default::default()
            },
        )
        .unwrap();
        let rw = fk(&rig, &rest_pose(&rig));
        for b in &a.bones {
            let c = rig.index(&b.name).expect("a canonical name");
            // 0.1 mm again: the conversion is a rotation and a scale, so the error is the
            // decimal text's, multiplied by the 0.01 unit guess.
            assert!(
                distance(b.rest_head, rw.heads[c]) < 1e-4,
                "{}: {:?} vs {:?}",
                b.name,
                b.rest_head,
                rw.heads[c]
            );
        }
    }

    /// A source bone no canonical bone was found for carries no identity at all, and the bone
    /// it hangs off still does. This is the twist-bone case, and the reason `like` is optional.
    #[test]
    fn a_source_bone_with_no_canonical_bone_takes_no_identity() {
        let rig = Rig::canonical();
        let text = export(&rig, &[rest_pose(&rig)], 1.0 / 30.0)
            // An extra segment between the forearm and the hand, as a twist rig has.
            .replace(
                "JOINT hand_l",
                "JOINT forearm_twist_l\n{\nOFFSET 0 0 0\nCHANNELS 3 Zrotation Xrotation Yrotation\nJOINT hand_l",
            );
        // The inserted block needs its closing brace, which goes at the end of the file's
        // last subtree, and its three channels need three more values in the one motion row.
        // Every rotation channel of a rest frame is zero, so where in the row they sit does
        // not matter; re-parsing decides whether both were done right.
        let text = text
            .replacen("MOTION", "}\nMOTION", 1)
            .trim_end()
            .to_string()
            + " 0 0 0\n";
        let bvh = Bvh::parse(&text).unwrap();
        let a = armature(&rig, &bvh, &ArmatureOptions::default()).unwrap();
        let twist = a
            .bones
            .iter()
            .position(|b| b.name == "forearm_twist_l")
            .expect("the extra bone is in the armature");
        assert_eq!(a.bones[twist].like, None, "nothing identified it");
        let imported = mocap_rig::Rig::from_armature(&a).expect("a valid armature");
        let j = &imported.joints[twist];
        assert!(j.baseline.is_empty(), "an imported bone claims no identity");
        assert!(j.optional, "a bone nothing drives is not required");
        // It inherits the forearm's parameters from its nearest templated ancestor, so a
        // cleanup clamp on it is the forearm's clamp and not an open or a closed one.
        let forearm = &imported.joints[imported.index("forearm_l").unwrap()];
        assert_eq!(j.group, forearm.group);
        assert_eq!(j.hard, rig.joints[rig.idx("forearm_l")].hard);
    }

    /// A leaf with no `End Site` has no length, and a bone with no length is refused rather
    /// than imported as a point: every proportion measured off it would be a lie.
    #[test]
    fn a_bone_with_no_length_is_refused() {
        let rig = Rig::canonical();
        let no_end = TINY
            .replace("    End Site\n    {\n      OFFSET 0 -80 0\n    }\n", "")
            .replace("End Site", "Ignored");
        let bvh = Bvh::parse(&no_end).unwrap();
        assert!(
            bvh.joints.iter().all(|j| j.end_site.is_none()),
            "the fixture has no End Site left"
        );
        let e = armature(&rig, &bvh, &ArmatureOptions::default()).unwrap_err();
        assert_eq!(e, BvhError::NoLength("LeftUpLeg".into()));
        assert!(e.to_string().contains("has no length"), "{e}");
    }
}
