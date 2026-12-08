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
//!
//! **Importer options** (`CLI-10`) are the armature half's: an armature file is *imported*, and
//! `mocap_io::bvh::ArmatureOptions` carries two facts a BVH file cannot state about itself. See
//! [`ImportFlags`].

use mocap_retarget::TargetRig;
use mocap_rig::Rig;
use std::path::Path;

pub use mocap_core::protocol::TargetCharacter as TargetDesc;
pub use mocap_retarget::target::build;

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

/// Importer options behind `--target` (`CLI-10`).
///
/// **Flags, and not a sidecar or the file.** A BVH `HIERARCHY` block states an `OFFSET` in
/// unnamed units and declares no up axis, so *the file cannot answer either question* — there
/// is no field to read and nothing to sniff, and the number alone names no unit: a 170-unit
/// skeleton is a centimetre human or a 170 m one. A sidecar file was rejected: it would be a third
/// `--target` artefact, with its own schema and its own refusals, that can sit beside the wrong
/// armature or disagree with it and that nothing makes a user write, to carry two scalars. The
/// `.toml` description could carry them, but it is
/// [`mocap_core::protocol::TargetCharacter`] — a protocol type a client sends over the socket,
/// owned by `mocap-core` — and on that path there is no file to import, so they would be dead
/// keys on a shared type. Flags are in `--help`, are in the shell history of the run that
/// produced the `.glb`, and are reported back on every bake.
///
/// **An explicit `unit_scale` overrides a guess that succeeded, and is reported for doing so.**
/// `mocap_io::bvh` guesses metres-per-unit from the skeleton's height, and that guess is
/// **total**: three buckets over every positive height, with no failure case for an option to
/// fill in only when the guess gave up. So "override only a failed guess" was not available —
/// not rejected on taste, simply absent — and the override is `mocap-io`'s existing behaviour
/// (`units_are_guessed_from_the_skeleton_height_and_can_be_overridden`: an explicit scale wins,
/// right or wrong).
///
/// What keeps that from being a confidently wrong answer is not a refusal but the report: a
/// bake prints the guess, the scale used, whether the flag overrode the guess, and the height
/// the character ends up at, so `--target-unit-scale 1.0` on a centimetre file reads as a 170 m
/// human on the run's own output. **Refusing a disagreement was rejected**: a 30 cm
/// figurine and a 4 m creature are both legitimate characters, and a three-bucket heuristic is
/// not entitled to overrule an explicit statement about either.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImportFlags {
    /// `--target-up z`: the armature file is Z-up. **Not a guess being overridden** — nothing
    /// in `mocap-io` infers an up axis, so this is the only statement of the fact. Inferring it
    /// was rejected: `conventions` is shared with the motion import, so a guess would change
    /// every take as well, and the obvious heuristic (the longest extent) is wrong for exactly
    /// the characters that need the flag — one lying down, or T-posed wider than tall.
    pub z_up: bool,
    /// `--target-unit-scale`: metres per file unit. `None` takes `mocap-io`'s height guess.
    pub unit_scale: Option<f32>,
}

impl ImportFlags {
    /// Refused before anything is read, because both refusals are about the request's shape.
    ///
    /// A non-positive or non-finite scale is not a unit. Importer options on a **described**
    /// character are refused by name rather than ignored: a `.toml` target imports no file, so
    /// a user who passed them has misunderstood which format they are using, and silently
    /// dropping them is how a Z-up flag goes unnoticed.
    pub fn check(&self, path: &Path) -> Result<(), String> {
        if let Some(s) = self.unit_scale
            && (!s.is_finite() || s <= 0.0)
        {
            return Err(format!(
                "--target-unit-scale must be a positive number of metres per file unit, got {s}"
            ));
        }
        if *self == ImportFlags::default() {
            return Ok(());
        }
        if extension(path).as_deref() != Some("bvh") {
            return Err(format!(
                "--target-up and --target-unit-scale are importer options for a .bvh armature; \
                 {} is a character description, which states its own proportions",
                path.display()
            ));
        }
        Ok(())
    }
}

/// A loaded `--target`: the character, and the conventions it was imported under if it was
/// imported at all.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub target: TargetRig,
    /// `None` for a `.toml` description, which is not imported from a file.
    pub conventions: Option<Conventions>,
}

/// The conventions an armature was read under, as the bake reports them (`CLI-10`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conventions {
    pub z_up: bool,
    /// Metres per file unit actually used.
    pub unit_scale: f32,
    /// What `mocap-io` would have guessed from the skeleton's height.
    pub guess: f32,
    /// Whether `unit_scale` came from the flag rather than from the guess.
    pub explicit: bool,
    /// The imported skeleton's height in metres: `unit_scale` applied, and the one figure a
    /// human can sanity-check a unit against.
    pub height: f32,
}

impl Conventions {
    /// Whether an explicit scale disagreed with the guess, which is the case worth naming.
    pub fn overrode_the_guess(&self) -> bool {
        self.explicit && self.unit_scale != self.guess
    }

    /// One line for the bake's report.
    pub fn describe(&self) -> String {
        let axis = if self.z_up { "Z-up" } else { "Y-up" };
        let unit = if self.overrode_the_guess() {
            format!(
                "{} m/unit (--target-unit-scale, overriding the guess {})",
                self.unit_scale, self.guess
            )
        } else if self.explicit {
            format!(
                "{} m/unit (--target-unit-scale, the guess agrees)",
                self.unit_scale
            )
        } else {
            format!(
                "{} m/unit (guessed from the skeleton's height)",
                self.unit_scale
            )
        };
        format!(
            "{axis}, {unit}; the imported skeleton is {:.3} m tall",
            self.height
        )
    }
}

/// Reads a target and sets up the character it describes.
///
/// **Two formats, told apart by extension** (`IO-6`): a `.bvh` file is an *armature* and is
/// imported as one, anything else is the diff-against-canonical TOML description above. The
/// diff is one of the two forms a client sends over the socket — `CORE-13` put an inline
/// armature beside it in `TargetSpec` — and it is still the only way to say "the Canonical Rig,
/// but shorter arms"; what it cannot say is "this character". This command reads an armature from
/// a file because it has one to read; a socket client sends the bones themselves.
///
/// Extension and not content sniffing: `--target` names a file the user chose, the two formats
/// are not confusable to a *reader* but a BVH file handed to a TOML parser fails on line 1 with
/// a message about TOML, and an unknown extension is refused by name instead of being guessed
/// at.
pub fn load(path: &Path, flags: &ImportFlags) -> Fallible<Loaded> {
    flags.check(path)?;
    match extension(path).as_deref() {
        Some("bvh") => armature(path, flags),
        Some("toml") | None => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let desc: TargetDesc =
                toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(Loaded {
                target: build(&desc)?,
                conventions: None,
            })
        }
        Some(other) => Err(format!(
            "{}: a target is a .toml character description or a .bvh armature, not a .{other}",
            path.display()
        )
        .into()),
    }
}

/// The `--target` file's extension, lowercased.
fn extension(path: &Path) -> Option<String> {
    path.extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
}

/// Reads a BVH armature as the target character.
///
/// The character's name is the file stem, since an armature file carries no name of its own.
/// The mapping is [`mocap_retarget::automap`]'s (through [`TargetRig::automapped`]) and the
/// verdict on it is the conformance report's, exactly as for a described character: an imported
/// armature gets no easier a ride than a described one, and a BVH skeleton missing a required
/// bone is refused with the same report.
fn armature(path: &Path, flags: &ImportFlags) -> Fallible<Loaded> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bvh = mocap_io::bvh::Bvh::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let canonical = Rig::canonical();
    let opts = mocap_io::bvh::ArmatureOptions {
        name: path
            .file_stem()
            .map_or_else(|| "armature".to_string(), |s| s.to_string_lossy().into()),
        unit_scale: flags.unit_scale,
        z_up: flags.z_up,
    };
    // Read before importing, so the report can say what the flag overrode.
    let guess = mocap_io::bvh::guess_unit_scale(&bvh, flags.z_up);
    let raw_height = mocap_io::bvh::rest_height(&bvh, flags.z_up);
    let unit_scale = flags.unit_scale.unwrap_or(guess);
    let a = mocap_io::bvh::armature(&canonical, &bvh, &opts)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let rig = Rig::from_armature(&a).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Loaded {
        target: TargetRig::automapped(&canonical, rig)?,
        conventions: Some(Conventions {
            z_up: flags.z_up,
            unit_scale,
            guess,
            explicit: flags.unit_scale.is_some(),
            height: raw_height * unit_scale,
        }),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use mocap_retarget::target::SCHEMA;
    use std::path::PathBuf;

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
        let l = load(&path, &ImportFlags::default()).expect("the armature conforms");
        let t = &l.target;

        // Imported with the defaults, which are now *reported* defaults (`CLI-10`): the file
        // was exported from the canonical rest pose in metres, so the guess is 1.0 m/unit, the
        // scale used is the guess, and no flag overrode it.
        let c = l.conventions.expect("an armature reports its conventions");
        assert!(!c.z_up);
        assert!(!c.explicit);
        assert!(!c.overrode_the_guess());
        assert_eq!(c.unit_scale, 1.0);
        assert_eq!(c.guess, 1.0);
        // A canonical skeleton is 1.6-1.8 m tall, which is the figure a unit is checked against.
        assert!((1.5..2.0).contains(&c.height), "{} m", c.height);
        assert!(c.describe().contains("Y-up"), "{}", c.describe());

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

    /// The same armature written **Z-up and in centimetres**, which is what the importer
    /// options exist for (`CLI-10`).
    ///
    /// Only the `OFFSET`s change, since `--target` reads the `HIERARCHY` block. `mocap-io`
    /// converts Z-up to Y-up by rotating -90 deg about X, i.e. `(x, y, z) -> (x, z, -y)`, so
    /// the file is built with that rotation's inverse, `(x, y, z) -> (x, -z, y)`, and then
    /// scaled by 100.
    fn foreign_bvh_z_up_centimetres() -> String {
        foreign_bvh()
            .lines()
            .map(|l| {
                let t = l.trim_start();
                let Some(rest) = t.strip_prefix("OFFSET ") else {
                    return l.to_string();
                };
                let v: Vec<f32> = rest
                    .split_whitespace()
                    .map(|n| n.parse().expect("a BVH offset is a number"))
                    .collect();
                assert_eq!(v.len(), 3, "{l}");
                let indent = &l[..l.len() - t.len()];
                format!(
                    "{indent}OFFSET {} {} {}",
                    100.0 * v[0],
                    -100.0 * v[2],
                    100.0 * v[1]
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }

    /// The rest-pose bone heads of a loaded character, and its height, in metres.
    fn rest_heads(t: &TargetRig) -> (Vec<[f32; 3]>, f32) {
        let w = mocap_rig::fk(&t.rig, &mocap_rig::rest_pose(&t.rig));
        let (lo, hi) = w
            .heads
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), p| {
                (a.min(p[1]), b.max(p[1]))
            });
        (w.heads.clone(), hi - lo)
    }

    fn write_fixture(tag: &str, name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-cli-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join(name);
        std::fs::write(&path, text).expect("write");
        path
    }

    /// **The measurement `CLI-10` is about.** A Z-up, centimetre armature imported with the
    /// defaults is a different character from the same armature imported correctly, and until
    /// `--target` reached `ArmatureOptions` nothing could say so.
    ///
    /// Measured on the Mixamo-renamed canonical export, rewritten Z-up and x100:
    ///
    /// - With `--target-up z` (units guessed) every one of the 55 bone heads lands within
    ///   **1e-4 m** of the plain Y-up metre import, and the height agrees to 1e-4 m. The guess
    ///   gets the centimetres on its own, because the skeleton is ~170 units tall read along
    ///   the right axis.
    /// - With the **defaults** the heights differ by more than **0.5 m**: read along Y, a Z-up
    ///   skeleton's extent is its depth, so both the axis and the unit guess are wrong.
    /// - `--target-unit-scale 0.01` with `--target-up z` reproduces the guess exactly and the
    ///   report says the guess agreed; it is an override only when it disagrees.
    #[test]
    fn a_z_up_non_metre_armature_imports_correctly_only_when_the_flags_say_so() {
        let plain = write_fixture("armature-y", "foreign_rig.bvh", &foreign_bvh());
        let zcm = write_fixture(
            "armature-z",
            "foreign_rig.bvh",
            &foreign_bvh_z_up_centimetres(),
        );

        let want = load(&plain, &ImportFlags::default()).expect("the Y-up metre armature");
        let (want_heads, want_height) = rest_heads(&want.target);

        let flags = ImportFlags {
            z_up: true,
            unit_scale: None,
        };
        let got = load(&zcm, &flags).expect("the Z-up centimetre armature");
        let c = got
            .conventions
            .expect("an armature reports its conventions");
        assert!(c.z_up);
        assert_eq!(c.guess, 0.01, "~170 units tall is centimetres");
        assert_eq!(c.unit_scale, 0.01);
        assert!(!c.explicit);
        let (got_heads, got_height) = rest_heads(&got.target);
        assert_eq!(got.target.rig.len(), want.target.rig.len());
        assert!(
            (got_height - want_height).abs() < 1e-4,
            "{got_height} vs {want_height}"
        );
        for (i, (a, b)) in got_heads.iter().zip(&want_heads).enumerate() {
            for k in 0..3 {
                assert!(
                    (a[k] - b[k]).abs() < 1e-4,
                    "bone {i} axis {k}: {} vs {}",
                    a[k],
                    b[k]
                );
            }
        }

        // The same file with the defaults: a different character, which is the bug.
        let defaulted = load(&zcm, &ImportFlags::default()).expect("it still imports");
        let (_, wrong_height) = rest_heads(&defaulted.target);
        assert!(
            (wrong_height - want_height).abs() > 0.5,
            "the defaults should not land on the right character: {wrong_height} vs {want_height}"
        );

        // An explicit scale that agrees with the guess is not an override, and says so.
        let explicit = load(
            &zcm,
            &ImportFlags {
                z_up: true,
                unit_scale: Some(0.01),
            },
        )
        .expect("explicit centimetres");
        let c = explicit.conventions.expect("conventions");
        assert!(c.explicit);
        assert!(!c.overrode_the_guess());
        assert!(
            c.describe().contains("the guess agrees"),
            "{}",
            c.describe()
        );

        // And one that disagrees is followed, and named as an override, with the height it
        // leaves the character at so that a wrong answer is visible rather than confident.
        let wrong = load(
            &zcm,
            &ImportFlags {
                z_up: true,
                unit_scale: Some(1.0),
            },
        )
        .expect("an explicit scale wins, right or wrong");
        let c = wrong.conventions.expect("conventions");
        assert!(c.overrode_the_guess());
        assert!(c.height > 100.0, "{} m", c.height);
        let d = c.describe();
        assert!(d.contains("overriding the guess 0.01"), "{d}");
        assert!(d.contains("Z-up"), "{d}");

        let _ = std::fs::remove_dir_all(plain.parent().expect("dir"));
        let _ = std::fs::remove_dir_all(zcm.parent().expect("dir"));
    }

    /// The importer options are refused rather than ignored where they cannot apply, and a
    /// scale that is not a unit is refused before anything is read (`CLI-10`).
    #[test]
    fn importer_options_are_refused_where_they_cannot_apply() {
        // A described character imports no file, so the flags are a misunderstanding of which
        // format is in use and are named rather than dropped.
        let desc = Path::new("rig.toml");
        for flags in [
            ImportFlags {
                z_up: true,
                unit_scale: None,
            },
            ImportFlags {
                z_up: false,
                unit_scale: Some(0.01),
            },
        ] {
            let e = flags.check(desc).expect_err("not an armature");
            assert!(e.contains("--target-up"), "{e}");
            assert!(e.contains("--target-unit-scale"), "{e}");
            assert!(e.contains("rig.toml"), "{e}");
        }
        // The defaults are not "options passed", so a plain description is accepted.
        assert_eq!(ImportFlags::default().check(desc), Ok(()));

        // A scale that is not a positive, finite number of metres is not a unit. Checked on a
        // path that does not exist, because the refusal precedes reading anything.
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let flags = ImportFlags {
                z_up: false,
                unit_scale: Some(bad),
            };
            let e = flags
                .check(Path::new("/nonexistent/rig.bvh"))
                .expect_err("{bad}");
            assert!(e.contains("--target-unit-scale"), "{bad}: {e}");
        }
    }

    /// A `--target` this build cannot read is refused by name, and the refusal names both
    /// formats rather than leaving the user to guess which one the flag wanted.
    #[test]
    fn a_target_must_be_a_description_or_an_armature() {
        let err = load(
            Path::new("/nonexistent/character.fbx"),
            &ImportFlags::default(),
        )
        .expect_err("not a target");
        assert!(err.to_string().contains(".toml"), "{err}");
        assert!(err.to_string().contains(".bvh"), "{err}");
        assert!(err.to_string().contains("character.fbx"), "{err}");

        // A `.bvh` that is not a BVH file fails as a BVH file, naming the path -- not as TOML.
        let dir = std::env::temp_dir().join(format!("mocap-cli-badbvh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("broken.bvh");
        std::fs::write(&path, "schema = 1\n").expect("write");
        let err = load(&path, &ImportFlags::default()).expect_err("not a BVH");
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
        let err = load(
            Path::new("/nonexistent/target.toml"),
            &ImportFlags::default(),
        )
        .expect_err("no such file");
        assert!(
            err.to_string().contains("/nonexistent/target.toml"),
            "{err}"
        );

        let dir = std::env::temp_dir().join(format!("mocap-cli-target-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("broken.toml");
        std::fs::write(&path, "schema = 1\nname = ").expect("write");
        let err = load(&path, &ImportFlags::default()).expect_err("not TOML");
        assert!(err.to_string().contains("broken.toml"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
