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
        Self::joint(&mut t, &mut joints, None)?;
        t.expect("MOTION")?;
        t.expect("Frames:")?;
        let n = t.number()? as usize;
        t.expect("Frame")?;
        t.expect("Time:")?;
        let frame_time = t.number()?;
        // Negated on purpose: `<= 0.0` would accept NaN, this rejects it.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(frame_time > 0.0) {
            return t.err("frame time must be positive");
        }
        let width: usize = joints.iter().map(|j: &BvhJoint| j.channels.len()).sum();
        let mut frames = Vec::with_capacity(n);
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
    ) -> Result<(), BvhError> {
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
                "JOINT" => Self::joint(t, joints, Some(me))?,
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
        let names: Vec<String> = bvh.joints.iter().map(|j| normalise(&j.name)).collect();
        let mut used = vec![false; bvh.joints.len()];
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
    let height = {
        let ys = rest
            .iter()
            .map(|(_, p)| if opts.z_up { p[2] } else { p[1] });
        let (lo, hi) = ys.fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), y| {
            (a.min(y), b.max(y))
        });
        hi - lo
    };
    let unit = opts.unit_scale.unwrap_or_else(|| guess_unit(height));

    // Axis conversion C: Z-up -> Y-up, then turn the character so its left is +X.
    let mut conv = if opts.z_up {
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
    use mocap_core::pose::Pose;
    use mocap_rig::rest_pose;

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
}
