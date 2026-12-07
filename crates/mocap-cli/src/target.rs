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
use std::path::Path;

pub use mocap_core::protocol::TargetCharacter as TargetDesc;
pub use mocap_retarget::target::build;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// Reads a target description and sets up the character it describes.
pub fn load(path: &Path) -> Fallible<TargetRig> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let desc: TargetDesc = toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(build(&desc)?)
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
