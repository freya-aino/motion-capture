//! `--target <rig.toml>`: the output character a bake retargets onto.
//!
//! **The description and the builder moved** (`CORE-10`). The description is a protocol type
//! now — [`mocap_core::protocol::TargetCharacter`] — because a client creating a session over
//! the socket names its character with the same shape `mocap bake --target` reads from a file,
//! and two definitions of one shape are two things to keep in step. The builder that turns a
//! description into a [`TargetRig`] went to [`mocap_retarget::target::build`], since
//! `mocap-core` depends on no workspace crate and so cannot name a `Rig`.
//!
//! What is left here is this crate's own half: reading the TOML file the flag names. The
//! refusals are unchanged and still come from the places that own them — a schema this build
//! does not read, a bone the canonical rig does not have, and a character that does not conform,
//! whose message *is* `mocap-retarget`'s conformance report.

use mocap_retarget::TargetRig;
use mocap_rig::Rig;
use std::path::Path;

pub use mocap_core::protocol::TargetCharacter as TargetDesc;
pub use mocap_retarget::target::build;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// Reads a target and sets up the character it describes.
///
/// **Two formats, told apart by extension** (`IO-6`): a `.bvh` file is an *armature* and is
/// imported as one, anything else is the diff-against-canonical TOML description above. The
/// diff is still what a client sends over the socket — it is a protocol type — and it is still
/// the only way to say "the Canonical Rig, but shorter arms"; what it cannot say is "this
/// character", which is why an armature is read from a file and not from the description.
///
/// Extension and not content sniffing: `--target` names a file the user chose, the two formats
/// are not confusable to a *reader* but a BVH file handed to a TOML parser fails on line 1 with
/// a message about TOML, and an unknown extension is refused by name instead of being guessed
/// at.
pub fn load(path: &Path) -> Fallible<TargetRig> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase());
    match ext.as_deref() {
        Some("bvh") => armature(path),
        Some("toml") | None => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let desc: TargetDesc =
                toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(build(&desc)?)
        }
        Some(other) => Err(format!(
            "{}: a target is a .toml character description or a .bvh armature, not a .{other}",
            path.display()
        )
        .into()),
    }
}

/// Reads a BVH armature as the target character.
///
/// The character's name is the file stem, since an armature file carries no name of its own.
/// The mapping is [`mocap_retarget::automap`]'s (through [`TargetRig::automapped`]) and the
/// verdict on it is the conformance report's, exactly as for a described character: an imported
/// armature gets no easier a ride than a described one, and a BVH skeleton missing a required
/// bone is refused with the same report.
fn armature(path: &Path) -> Fallible<TargetRig> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bvh = mocap_io::bvh::Bvh::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let canonical = Rig::canonical();
    let opts = mocap_io::bvh::ArmatureOptions {
        name: path
            .file_stem()
            .map_or_else(|| "armature".to_string(), |s| s.to_string_lossy().into()),
        ..Default::default()
    };
    let a = mocap_io::bvh::armature(&canonical, &bvh, &opts)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let rig = Rig::from_armature(&a).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(TargetRig::automapped(&canonical, rig)?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mocap_retarget::target::SCHEMA;

    /// A deliberately **foreign** character as a `--target` file: Mixamo naming so nothing
    /// matches by canonical name, a different chain count both ways (no `upper_chest`, an extra
    /// undriven neck segment), missing optional bones and different proportions.
    ///
    /// The builder's own assertions about it live with the builder (`mocap_retarget::target`,
    /// which builds the same character as a value); this is the TOML path — that a file a user
    /// writes decodes to that description — and the fixture the bake tests bake onto.
    pub(crate) fn foreign_toml() -> String {
        let mut s = String::from(
            "schema = 1\n\
             name = \"foreign\"\n\
             drop = [\"upper_chest\", \"toe_l\", \"toe_r\"]\n\n\
             [[insert]]\n\
             name = \"neck_twist\"\n\
             above = \"head\"\n\n\
             [proportions]\n\
             group = { arm = 0.85, leg = 1.15 }\n\n\
             [names]\n",
        );
        for (canonical, target) in mixamo_names() {
            s += &format!("{canonical:?} = {target:?}\n");
        }
        s
    }

    /// The Mixamo name of every bone the foreign character has. Spelled out rather than
    /// derived, so a change to the canonical bone list shows up as a test failure here
    /// instead of silently renaming nothing.
    fn mixamo_names() -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = [
            ("pelvis", "Hips"),
            ("spine", "Spine"),
            ("chest", "Spine1"),
            ("neck", "Neck"),
            ("neck_twist", "NeckTwist"),
            ("head", "Head"),
            ("jaw", "JawRoot"),
        ]
        .iter()
        .map(|(c, t)| (c.to_string(), t.to_string()))
        .collect();
        for (suffix, side) in [("_l", "Left"), ("_r", "Right")] {
            for (base, mixamo) in [
                ("eye", "Eye"),
                ("clavicle", "Shoulder"),
                ("upper_arm", "Arm"),
                ("forearm", "ForeArm"),
                ("hand", "Hand"),
                ("thigh", "UpLeg"),
                ("shin", "Leg"),
                ("foot", "Foot"),
            ] {
                out.push((format!("{base}{suffix}"), format!("{side}{mixamo}")));
            }
            for digit in ["thumb", "index", "middle", "ring", "pinky"] {
                for i in 1..=3 {
                    let mut c = digit.chars();
                    let cap = c
                        .next()
                        .map(|f| f.to_uppercase().to_string())
                        .unwrap_or_default()
                        + c.as_str();
                    out.push((
                        format!("{digit}_{i}{suffix}"),
                        format!("{side}Hand{cap}{i}"),
                    ));
                }
            }
        }
        out.into_iter()
            .map(|(c, t)| (c, format!("mixamorig:{t}")))
            .collect()
    }

    /// The foreign description with `bone` dropped: both the `drop` list and the `[names]`
    /// entry, since a name for a bone the character does not have is a mistake of its own.
    pub(crate) fn foreign_without(bone: &str) -> String {
        foreign_toml()
            .lines()
            .filter(|l| !l.starts_with(&format!("{bone:?} = ")))
            .collect::<Vec<_>>()
            .join("\n")
            .replace("\"upper_chest\"", &format!("\"upper_chest\", {bone:?}"))
            + "\n"
    }

    /// A **foreign armature** as a `--target` file (`IO-6`): the hierarchy of a canonical BVH
    /// export with every joint renamed, Mixamo where Mixamo has a name for it and `vendor_`
    /// otherwise, so nothing matches by canonical spelling.
    ///
    /// The motion in the file is one rest frame and is never read: `--target` reads the
    /// `HIERARCHY` block as a character. This is the format's whole point -- a description
    /// cannot express a character it has no `drop`/`insert`/`names` entry for, and this file
    /// says what the skeleton *is*.
    pub(crate) fn foreign_bvh() -> String {
        let rig = mocap_rig::Rig::canonical();
        let text = mocap_io::bvh::export(&rig, &[mocap_rig::rest_pose(&rig)], 1.0 / 30.0);
        let names: std::collections::BTreeMap<String, String> =
            mixamo_names().into_iter().collect();
        text.lines()
            .map(|l| {
                let t = l.trim_start();
                let Some((kw, name)) = t
                    .split_once(' ')
                    .filter(|(k, _)| *k == "ROOT" || *k == "JOINT")
                else {
                    return l.to_string();
                };
                let indent = &l[..l.len() - t.len()];
                let renamed = names
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| format!("vendor_{name}"));
                format!("{indent}{kw} {renamed}")
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    /// The armature half: a `.bvh` file is read as a character, by the same `--target` flag,
    /// and the character it builds is the one the file describes.
    ///
    /// Measured on the fixture above: all **55** bones arrive and all 55 are driven -- the
    /// three Mixamo has no name for (`upper_chest`, both toes) are spelled `vendor_<canonical>`
    /// and `automap`'s name heuristic still finds them, which is its job and not this flag's.
    /// Nothing here gives an imported character an easier ride than a described one: the
    /// mapping is `automap`'s and the verdict is the conformance report's, so an armature
    /// missing a required bone is refused with that report.
    #[test]
    fn a_bvh_armature_loads_as_a_target_character() {
        let dir = std::env::temp_dir().join(format!("mocap-cli-armature-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("foreign_rig.bvh");
        std::fs::write(&path, foreign_bvh()).expect("write");
        let t = load(&path).expect("the armature conforms");

        // The file stem is the character's name: an armature file carries none.
        assert_eq!(t.rig.name, "foreign_rig");
        assert_eq!(t.rig.len(), 55);
        assert_eq!(t.pairs().count(), 55, "{:?}", t.mapping);
        for (canonical, target) in [("pelvis", "mixamorig:Hips"), ("head", "mixamorig:Head")] {
            assert_eq!(t.mapping.get(canonical).map(String::as_str), Some(target));
            // The name index of an imported rig answers for the bones it has (`RIG-9`).
            assert_eq!(t.rig.index(target), t.bone(canonical));
        }
        assert_eq!(t.rig.index("pelvis"), None, "it is not the canonical rig");
        let report = t.report(&mocap_rig::Rig::canonical());
        assert!(report.is_conformant(), "{}", report.describe());
        assert!(report.missing_required.is_empty());
        assert!(report.missing_optional.is_empty(), "{}", report.describe());
        assert!(report.helper_bones.is_empty(), "every bone is driven");
        // An imported character declares no deformation channels, so every canonical one is
        // unsupported -- which is not a conformance fault (see `Rig::from_armature`).
        assert!(report.channels.is_empty());
        assert!(!report.channel_support.unsupported.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `--target` this build cannot read is refused by name, and the refusal names both
    /// formats rather than leaving the user to guess which one the flag wanted.
    #[test]
    fn a_target_must_be_a_description_or_an_armature() {
        let err = load(Path::new("/nonexistent/character.fbx")).expect_err("not a target");
        assert!(err.to_string().contains(".toml"), "{err}");
        assert!(err.to_string().contains(".bvh"), "{err}");
        assert!(err.to_string().contains("character.fbx"), "{err}");

        // A `.bvh` that is not a BVH file fails as a BVH file, naming the path -- not as TOML.
        let dir = std::env::temp_dir().join(format!("mocap-cli-badbvh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("broken.bvh");
        std::fs::write(&path, "schema = 1\n").expect("write");
        let err = load(&path).expect_err("not a BVH");
        assert!(err.to_string().contains("broken.bvh"), "{err}");
        assert!(err.to_string().contains("HIERARCHY"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The TOML half, which is what stayed in this crate: the file a user writes decodes to the
    /// protocol description, and the character it builds is the foreign one.
    #[test]
    fn a_target_file_decodes_to_the_protocol_description_and_builds_it() {
        let desc: TargetDesc = toml::from_str(&foreign_toml()).expect("the fixture parses");
        assert_eq!(desc.schema, SCHEMA);
        assert_eq!(desc.name, "foreign");
        assert_eq!(desc.drop.len(), 3);
        assert_eq!(desc.insert[0].above, "head");
        assert_eq!(desc.names["pelvis"], "mixamorig:Hips");
        let t = build(&desc).expect("the foreign character conforms");
        assert_eq!(t.rig.name, "foreign");

        // An unknown key is a mistake rather than something to ignore: the description's field
        // set is pinned by its own `schema`.
        assert!(toml::from_str::<TargetDesc>("schema = 1\nname = \"x\"\nwibble = 3").is_err());
    }

    /// The file path is part of the refusal, which is this function's own contract.
    #[test]
    fn a_missing_or_unreadable_target_file_names_the_path() {
        let err = load(Path::new("/nonexistent/target.toml")).expect_err("no such file");
        assert!(
            err.to_string().contains("/nonexistent/target.toml"),
            "{err}"
        );

        let dir = std::env::temp_dir().join(format!("mocap-cli-target-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("broken.toml");
        std::fs::write(&path, "schema = 1\nname = ").expect("write");
        let err = load(&path).expect_err("not TOML");
        assert!(err.to_string().contains("broken.toml"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
