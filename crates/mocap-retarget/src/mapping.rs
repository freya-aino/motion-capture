//! Auto-mapping: canonical bone name -> target bone name (SPEC.md, "Auto-mapping").
//!
//! Five passes, each only filling bones the earlier ones left unmapped and only consuming
//! target bones no earlier pass took, so the result is injective by construction:
//!
//! 1. **Baseline** - `mocap_rig::rig::Joint::baseline`, the Rigify meta-rig names. Taken
//!    all-or-nothing on coverage, because the baseline spine chain (`spine`, `spine.001`, ...)
//!    is shifted by one relative to the canonical names and would mis-map a target that is
//!    *not* a baseline character.
//! 2. **Canonical names** - a target already speaking `canonical55`.
//! 3. **Naming tables** - `data/naming.toml` (Mixamo, Unreal, Unity, Biped, Rigify deform).
//! 4. **Name heuristics** - the same aliases as substrings, with the side having to agree, for
//!    prefixed/suffixed exports (`Character1_LeftArm`, `mixamorig:LeftArm_end`).
//! 5. **Topology** - matching from the pelvis down, pairing children by subtree shape and rest
//!    direction, which resolves left/right by the rest pose's symmetry.

use mocap_rig::rig::Rig;
use serde::Deserialize;
use std::collections::BTreeMap;

const NAMING: &str = include_str!("../data/naming.toml");

/// Fraction of the canonical bones the baseline names must cover for pass 1 to be believed.
const BASELINE_COVERAGE: f32 = 0.6;

#[derive(Debug, Deserialize)]
struct BoneNames {
    canonical: String,
    names: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct NamingTable {
    bone: Vec<BoneNames>,
}

/// Case- and separator-insensitive form of a bone name.
///
/// Lowercases, drops the `mixamorig` namespace prefix and removes `_ . - : ` and spaces, so
/// `mixamorig:LeftFoot`, `Left Foot` and `left_foot` all become `leftfoot`.
pub fn normalize(name: &str) -> String {
    let lower = name.to_lowercase();
    let body = lower
        .strip_prefix("mixamorig:")
        .or_else(|| lower.strip_prefix("mixamorig"))
        .unwrap_or(&lower);
    body.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// Aliases of every canonical bone, normalized, from `data/naming.toml`.
fn aliases() -> BTreeMap<String, Vec<String>> {
    let table: NamingTable = toml::from_str(NAMING).expect("bundled naming table is valid");
    table
        .bone
        .into_iter()
        .map(|b| {
            let mut names: Vec<String> = b.names.iter().map(|n| normalize(n)).collect();
            // Two conventions often spell a name the same once folded (`LeftShoulder` and
            // `Left Shoulder`); one entry is enough.
            names.dedup();
            names.sort();
            names.dedup();
            (b.canonical, names)
        })
        .collect()
}

/// `left` / `right` side of a normalized name, if it declares one.
fn side_of(norm: &str) -> Option<char> {
    if norm.contains("left") {
        return Some('l');
    }
    if norm.contains("right") {
        return Some('r');
    }
    match norm.chars().last() {
        Some('l') => Some('l'),
        Some('r') => Some('r'),
        _ => None,
    }
}

struct Pool<'a> {
    rig: &'a Rig,
    /// Normalized target name -> index, for the names no two bones share.
    by_norm: BTreeMap<String, Option<usize>>,
    taken: Vec<bool>,
}

impl<'a> Pool<'a> {
    fn new(rig: &'a Rig) -> Pool<'a> {
        let mut by_norm: BTreeMap<String, Option<usize>> = BTreeMap::new();
        for (i, j) in rig.joints.iter().enumerate() {
            by_norm
                .entry(normalize(&j.name))
                // An ambiguous spelling is worth nothing, so poison it rather than guess.
                .and_modify(|e| *e = None)
                .or_insert(Some(i));
        }
        Pool {
            rig,
            by_norm,
            taken: vec![false; rig.len()],
        }
    }

    fn free(&self, i: usize) -> bool {
        !self.taken[i]
    }

    fn find(&self, norm: &str) -> Option<usize> {
        self.by_norm
            .get(norm)
            .copied()
            .flatten()
            .filter(|&i| self.free(i))
    }

    fn take(&mut self, out: &mut BTreeMap<String, String>, canonical: &str, i: usize) {
        self.taken[i] = true;
        out.insert(canonical.to_string(), self.rig.joints[i].name.clone());
    }
}

/// Subtree size and height of every joint.
fn shape(rig: &Rig) -> (Vec<usize>, Vec<usize>) {
    let n = rig.len();
    let (mut size, mut height) = (vec![1usize; n], vec![0usize; n]);
    // Parents precede children, so one reverse sweep is enough.
    for i in (0..n).rev() {
        if let Some(p) = rig.joints[i].parent {
            size[p] += size[i];
            height[p] = height[p].max(height[i] + 1);
        }
    }
    (size, height)
}

/// Map `canonical` onto `target` (SPEC.md, "Auto-mapping"). Keys are canonical bone names,
/// values target bone names; the result is injective and may leave bones unmapped.
pub fn automap(canonical: &Rig, target: &Rig) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut pool = Pool::new(target);
    let table = aliases();

    // Pass 1: baseline (Rigify) names, all-or-nothing on coverage.
    let mut baseline: Vec<(usize, usize)> = vec![];
    let mut used: Vec<usize> = vec![];
    for (s, j) in canonical.joints.iter().enumerate() {
        for b in &j.baseline {
            if let Some(t) = pool.find(&normalize(b)).filter(|t| !used.contains(t)) {
                baseline.push((s, t));
                used.push(t);
                break;
            }
        }
    }
    if baseline.len() as f32 >= BASELINE_COVERAGE * canonical.len() as f32 {
        for (s, t) in baseline {
            pool.take(&mut out, &canonical.joints[s].name, t);
        }
    }

    // Pass 2: the canonical names themselves. Pass 3: the naming tables.
    for pass in 0..2 {
        for j in &canonical.joints {
            if out.contains_key(&j.name) {
                continue;
            }
            let names: Vec<String> = if pass == 0 {
                vec![normalize(&j.name)]
            } else {
                table.get(&j.name).cloned().unwrap_or_default()
            };
            if let Some(t) = names.iter().find_map(|n| pool.find(n)) {
                pool.take(&mut out, &j.name, t);
            }
        }
    }

    // Pass 4: aliases as substrings, with the side having to agree.
    for j in &canonical.joints {
        if out.contains_key(&j.name) {
            continue;
        }
        let want = side_of(&normalize(&j.name));
        let mut names = table.get(&j.name).cloned().unwrap_or_default();
        names.push(normalize(&j.name));
        let mut best: Option<(usize, usize)> = None;
        for (t, tj) in target.joints.iter().enumerate() {
            if !pool.free(t) {
                continue;
            }
            let norm = normalize(&tj.name);
            if side_of(&norm) != want {
                continue;
            }
            // The longest alias that is a substring wins: a longer match is more specific.
            if let Some(len) = names
                .iter()
                .filter(|a| a.len() >= 4 && norm.contains(a.as_str()))
                .map(|a| a.len())
                .max()
                && best.is_none_or(|(b, _)| len > b)
            {
                best = Some((len, t));
            }
        }
        if let Some((_, t)) = best {
            pool.take(&mut out, &j.name, t);
        }
    }

    // Pass 5: topology from the pelvis down.
    topology_pass(canonical, target, &mut pool, &mut out);
    out
}

/// Pelvis-rooted structural matching: walk both hierarchies together, pairing the children of
/// an already-matched bone by subtree shape and rest direction.
fn topology_pass(
    canonical: &Rig,
    target: &Rig,
    pool: &mut Pool,
    out: &mut BTreeMap<String, String>,
) {
    let (csize, cheight) = shape(canonical);
    let (tsize, theight) = shape(target);
    let troots: Vec<usize> = (0..target.len())
        .filter(|&i| target.joints[i].parent.is_none())
        .collect();
    // Seed: the already-mapped pairs, plus pelvis-to-root if the root is still free.
    let mut queue: Vec<(usize, usize)> = canonical
        .joints
        .iter()
        .enumerate()
        .filter_map(|(s, j)| {
            out.get(&j.name)
                .and_then(|t| crate::joint_index(target, t))
                .map(|t| (s, t))
        })
        .collect();
    if !out.contains_key(&canonical.joints[0].name)
        && let Some(&t) = troots.first()
        && pool.free(t)
    {
        pool.take(out, &canonical.joints[0].name, t);
        queue.push((0, t));
    }
    let mut head = 0;
    while head < queue.len() {
        let (s, t) = queue[head];
        head += 1;
        let mut free: Vec<usize> = target.joints[t]
            .children
            .iter()
            .copied()
            .filter(|&c| pool.free(c))
            .collect();
        for &c in &canonical.joints[s].children {
            if let Some(known) = out
                .get(&canonical.joints[c].name)
                .and_then(|n| crate::joint_index(target, n))
            {
                queue.push((c, known));
                continue;
            }
            // Cost: subtree shape first (it is discrete and decisive), then geometry.
            let cost = |k: usize| -> f32 {
                1e3 * (csize[c] as f32 - tsize[k] as f32).abs()
                    + 1e3 * (cheight[c] as f32 - theight[k] as f32).abs()
                    + direction_cost(canonical, c, target, k)
            };
            let best = free
                .iter()
                .copied()
                .enumerate()
                .min_by(|&(_, a), &(_, b)| cost(a).total_cmp(&cost(b)));
            if let Some((at, k)) = best {
                free.remove(at);
                pool.take(out, &canonical.joints[c].name, k);
                queue.push((c, k));
            }
        }
    }
}

/// How differently two bones leave their parent at rest: angle between the rest offsets plus
/// the relative length difference. Zero for a geometrically identical clone.
fn direction_cost(canonical: &Rig, c: usize, target: &Rig, k: usize) -> f32 {
    use mocap_core::math::{dot, length, normalize as unit};
    let (a, b) = (
        canonical.joints[c].rest_offset,
        target.joints[k].rest_offset,
    );
    let angle = if length(a) < 1e-6 || length(b) < 1e-6 {
        0.0
    } else {
        dot(unit(a), unit(b)).clamp(-1.0, 1.0).acos()
    };
    let (la, lb) = (canonical.joints[c].length, target.joints[k].length);
    angle + (la - lb).abs() / la.max(lb).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture;
    use std::collections::BTreeSet;

    fn required(rig: &Rig) -> Vec<&str> {
        rig.joints
            .iter()
            .filter(|j| !j.optional)
            .map(|j| j.name.as_str())
            .collect()
    }

    #[test]
    fn no_alias_is_listed_under_two_canonical_bones() {
        let mut seen: BTreeMap<String, String> = BTreeMap::new();
        for (bone, names) in aliases() {
            for n in names {
                if let Some(other) = seen.insert(n.clone(), bone.clone()) {
                    panic!("alias '{n}' is listed under both '{other}' and '{bone}'");
                }
            }
        }
    }

    #[test]
    fn every_canonical_bone_has_a_naming_table_entry_except_the_face() {
        let rig = Rig::canonical();
        let table = aliases();
        for j in &rig.joints {
            assert!(table.contains_key(&j.name), "{}", j.name);
        }
    }

    #[test]
    fn automapping_the_canonical_rig_onto_itself_is_the_identity() {
        let rig = Rig::canonical();
        let m = automap(&rig, &rig);
        assert_eq!(m.len(), rig.len());
        for j in &rig.joints {
            assert_eq!(m.get(&j.name), Some(&j.name), "{}", j.name);
        }
    }

    #[test]
    fn a_mixamo_named_clone_maps_every_required_bone() {
        let rig = Rig::canonical();
        let target = fixture::mixamo(&rig);
        let m = automap(&rig, &target);
        for n in required(&rig) {
            let i = crate::joint_index(&rig, n).expect("canonical bone");
            assert_eq!(m.get(n), Some(&target.joints[i].name), "{n}");
        }
    }

    #[test]
    fn a_scrambled_clone_still_covers_the_required_set_through_topology() {
        let rig = Rig::canonical();
        let target = fixture::scrambled(&rig);
        let m = automap(&rig, &target);
        for n in required(&rig) {
            let t = m.get(n).unwrap_or_else(|| panic!("{n} unmapped"));
            let i = crate::joint_index(&target, t).expect("mapped bone exists");
            // The structural match must land on the bone that *is* that canonical bone.
            assert_eq!(
                i,
                crate::joint_index(&rig, n).expect("canonical bone"),
                "{n}"
            );
        }
    }

    #[test]
    fn mappings_are_injective() {
        let rig = Rig::canonical();
        for target in [
            rig.clone(),
            fixture::mixamo(&rig),
            fixture::scrambled(&rig),
            fixture::with_helper(&rig, "twist_forearm_l", "forearm_l"),
            fixture::without(&rig, &["upper_chest", "toe_l", "toe_r"]),
        ] {
            let m = automap(&rig, &target);
            let values: BTreeSet<&String> = m.values().collect();
            assert_eq!(values.len(), m.len(), "target {}", target.len());
            for v in values {
                assert!(crate::joint_index(&target, v).is_some(), "{v}");
            }
        }
    }

    #[test]
    fn a_rigify_baseline_named_target_maps_through_the_baseline_pass() {
        let rig = Rig::canonical();
        // Rename every bone to its first baseline (Rigify meta-rig) name; the spine chain is
        // then shifted by one relative to the canonical names, which only pass 1 gets right.
        let target = fixture::renamed(&rig, |n| {
            let j = rig.joint(n).expect("canonical bone");
            j.baseline.first().cloned().unwrap_or_else(|| n.to_string())
        });
        let m = automap(&rig, &target);
        assert_eq!(m.get("pelvis").map(String::as_str), Some("spine"));
        assert_eq!(m.get("spine").map(String::as_str), Some("spine.001"));
        assert_eq!(m.get("head").map(String::as_str), Some("spine.006"));
        assert_eq!(m.get("forearm_l").map(String::as_str), Some("forearm.L"));
    }

    #[test]
    fn a_helper_bone_is_never_mapped() {
        let rig = Rig::canonical();
        let target = fixture::with_helper(&rig, "twist_forearm_l", "forearm_l");
        let m = automap(&rig, &target);
        assert!(
            !m.values().any(|v| v == "twist_forearm_l"),
            "twist_forearm_l must stay undriven"
        );
    }

    #[test]
    fn normalization_folds_case_separators_and_the_mixamo_prefix() {
        assert_eq!(normalize("mixamorig:LeftFoot"), "leftfoot");
        assert_eq!(normalize("Left Foot"), "leftfoot");
        assert_eq!(normalize("left_foot"), "leftfoot");
        assert_eq!(normalize("DEF-upper_arm.L"), "defupperarml");
    }

    #[test]
    fn side_detection_reads_words_before_suffixes() {
        assert_eq!(side_of("leftupleg"), Some('l'));
        assert_eq!(side_of("rightupleg"), Some('r'));
        assert_eq!(side_of("thighl"), Some('l'));
        assert_eq!(side_of("pelvis"), None);
    }
}
