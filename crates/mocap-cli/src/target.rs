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
//!
//! **Two armature formats, and they lose different things** (`CLI-11`). A `.bvh` hierarchy and a
//! `.glb` glTF skin are both read as characters, by [`mocap_io::bvh::armature`] and
//! [`mocap_io::gltf::skin_armature`]. They are not interchangeable and the difference is
//! measured, not stylistic:
//!
//! - A BVH joint states an offset and **no frame**, so the importer derives the minimal-twist
//!   one from where the next joint is. That is right for 50 of the Canonical Rig's 55 bones and
//!   wrong for the five whose tail is not a child's head: `head` by 2.063 rad, the clavicles by
//!   0.108, the hands by 0.126. A skin states every frame, roll included, and returns all 55 at
//!   a worst deviation of 0 rad.
//! - A glTF joint is a *node* — a point with a frame — and carries **no bone length at all**, so
//!   a leaf bone (15 of the 55: the fingertips, the toes, the jaw, the eyes) has no tail in the
//!   file. A BVH `End Site` does state those. That is the one respect in which a hierarchy
//!   carries more, and it is why [`ImportFlags::leaf_length`] exists.
//!
//! So neither route is simply better, and the reporting is per route: a hierarchy reports the
//! unit and axis it was read under ([`Conventions`]), a skin reports how many bone lengths were
//! stated, derived and assumed ([`Lengths`]). [`Imported`] is the one of the two a given run
//! got.

use mocap_io::gltf::{BindDeviation, LeafLength, SkinOptions};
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
    /// `--target-leaf-length`: what a **glTF skin**'s leaf bone takes for the tail the file does
    /// not carry, as a multiple of its parent's length. `None` — the default — refuses the file
    /// and names the bones, which is [`LeafLength::Refuse`] (`CLI-11`).
    ///
    /// **A flag, and not a default**, because the stand-in is bad by measurement: the parent's
    /// length is **4.6612×** the real one on `eye_r` and 3.1148× on Blender's own leaf (`IO-7`),
    /// and `TargetRig::group_ratio` measures proportions off exactly these lengths, so an
    /// invented one is a wrong number presented as a measured one. **And it has to be
    /// reachable**, because every real skeleton has leaves and a file not written by this
    /// workspace states no `extras.boneLength`: a reader that can only refuse is unusable on a
    /// foreign character. The compromise is the one `CLI-10` arrived at for the unit guess —
    /// the user says it, and the run's own line says how many bones took it.
    pub leaf_length: Option<f32>,
}

impl ImportFlags {
    /// Refused before anything is read, because both refusals are about the request's shape.
    ///
    /// A non-positive or non-finite scale is not a unit, and neither is such a leaf factor.
    /// Importer options are refused **by name** wherever they cannot apply, rather than being
    /// ignored: a user who passed them has misunderstood which format they are using, and
    /// silently dropping them is how a Z-up flag goes unnoticed. That is `CLI-10`'s rule for a
    /// `.toml` description, and `CLI-11` applies it in both directions between the two armature
    /// formats, because each carries exactly what the other's options are about:
    ///
    /// - `--target-up` and `--target-unit-scale` do not apply to a `.glb`. glTF is metres,
    ///   Y-up and right-handed **by specification** (`IO-7`), so there is no guess to override
    ///   and nothing to state; a scale belongs on the file's own node transforms, which the
    ///   importer honours.
    /// - `--target-leaf-length` does not apply to a `.bvh`. A hierarchy states a leaf's tail in
    ///   its `End Site`, so there is nothing to stand in for; a BVH joint with no child *and*
    ///   no `End Site` is refused by `mocap-io`, and this flag does not promise to invent one.
    pub fn check(&self, path: &Path) -> Result<(), String> {
        if let Some(s) = self.unit_scale
            && (!s.is_finite() || s <= 0.0)
        {
            return Err(format!(
                "--target-unit-scale must be a positive number of metres per file unit, got {s}"
            ));
        }
        if let Some(f) = self.leaf_length
            && (!f.is_finite() || f <= 0.0)
        {
            return Err(format!(
                "--target-leaf-length must be a positive multiple of the parent bone's length, \
                 got {f}"
            ));
        }
        let hierarchy = self.z_up || self.unit_scale.is_some();
        match extension(path).as_deref() {
            Some("bvh") if self.leaf_length.is_none() => Ok(()),
            Some("bvh") => Err(format!(
                "--target-leaf-length is an importer option for a .glb skin, in which a leaf \
                 bone has no tail at all; {} is a BVH hierarchy, which states a leaf's tail in \
                 its End Site",
                path.display()
            )),
            Some("glb") if !hierarchy => Ok(()),
            Some("glb") => Err(format!(
                "--target-up and --target-unit-scale are importer options for a .bvh armature; \
                 {} is a glTF skin, which is metres and Y-up by specification",
                path.display()
            )),
            _ if !hierarchy && self.leaf_length.is_none() => Ok(()),
            _ => Err(format!(
                "--target-up, --target-unit-scale and --target-leaf-length are importer options \
                 for a .bvh or .glb armature; {} is a character description, which states its \
                 own proportions",
                path.display()
            )),
        }
    }
}

/// A loaded `--target`: the character, and what the import of it stated if it was imported from
/// an armature file at all.
#[derive(Clone, Debug)]
pub struct Loaded {
    pub target: TargetRig,
    /// `None` for a `.toml` description, which is not imported from a file.
    pub imported: Option<Imported>,
}

/// What an armature import came back with, in the terms its own format states (`CLI-11`).
///
/// One variant per format rather than one flat record, because the two have no fact in common
/// to report: a hierarchy's unit and up axis are *guesses or flags* and a skin has neither
/// (glTF fixes both), while a skin's three qualities of bone length are the thing a hierarchy
/// never has to distinguish (every BVH bone's tail is stated or is a child's head).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Imported {
    /// A `.bvh` hierarchy (`CLI-10`).
    Hierarchy(Conventions),
    /// A `.glb` glTF skin (`CLI-11`).
    Skin(Lengths),
}

impl Imported {
    /// One line for the bake's report.
    pub fn describe(&self) -> String {
        match self {
            Imported::Hierarchy(c) => c.describe(),
            Imported::Skin(l) => l.describe(),
        }
    }

    /// A second line when the import found something the run should not swallow, or `None`.
    pub fn warning(&self) -> Option<String> {
        match self {
            Imported::Hierarchy(_) => None,
            Imported::Skin(l) => l.warning(),
        }
    }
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
            "a BVH hierarchy, {axis}, {unit}; the imported skeleton is {:.3} m tall",
            self.height
        )
    }
}

/// What a glTF skin's bone lengths came from, which is the one thing that format does not carry
/// (`CLI-11`).
///
/// Three different qualities of number, counted separately because they are not equally true:
/// a **stated** length is read from `extras.boneLength`, a **derived** one is a child joint's
/// head projected onto the bone's own +Y axis (exact in direction, a scalar guess in extent —
/// and 0.1128 m against a true 0.1983 on `head`, `IO-7`), and an **assumed** one is nothing but
/// the parent's length times `--target-leaf-length`. The run's own line says which it got, for
/// the reason `CLI-10`'s unit report exists: `TargetRig::group_ratio` measures the character's
/// proportions off these lengths, so an assumed tail is a made-up number in a measurement, and
/// the only thing that keeps it from being a confident wrong answer is saying it out loud.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lengths {
    /// Bones the skin imported, which includes the `root` node a file written by this workspace
    /// carries above the 55 deform bones.
    pub bones: usize,
    /// Read from `extras.boneLength` (`mocap_io::gltf::BONE_LENGTH`).
    pub stated: usize,
    /// Projected from a child joint's head onto the bone's own axis.
    pub derived: usize,
    /// Leaf bones that took `--target-leaf-length` times the parent's length. Nothing in the
    /// file says how long these are.
    pub assumed: usize,
    /// The `--target-leaf-length` factor, or `None` when a leaf with no stated length would
    /// have been refused (the default, which is why `assumed` is then 0).
    pub leaf_factor: Option<f32>,
    /// The imported skeleton's height in metres — the rest extent over the bone heads, the same
    /// figure [`Conventions::height`] reports, and the one a human can sanity-check.
    pub height: f32,
    /// How far the skin's `inverseBindMatrices` disagreed with its node hierarchy, or `None`
    /// when it declares none. Reported, never resolved by preference: they are two different
    /// statements (bind-time pose against rest pose) and a file may legitimately carry both.
    pub bind_deviation: Option<BindDeviation>,
}

impl Lengths {
    /// Above this much rotation disagreement between the node chain and the inverse bind
    /// matrices, the run names it. `IO-7` measures Blender's own export back to **2e-3 rad**,
    /// so the bound sits above that noise floor; its deliberate disagreement is 0.5 rad.
    const BIND_ROTATION: f32 = 5e-3;
    /// The same for a head position, in metres. Blender's own export reads back to 1e-4 m.
    const BIND_HEAD: f32 = 1e-3;

    /// One line for the bake's report.
    pub fn describe(&self) -> String {
        let assumed = match self.leaf_factor {
            Some(f) => format!(
                "{} assumed at {f}x the parent's length (--target-leaf-length, a stand-in and \
                 not a measurement)",
                self.assumed
            ),
            None => format!(
                "{} assumed (a leaf with no length is refused)",
                self.assumed
            ),
        };
        format!(
            "a glTF skin, metres and Y-up by specification; {} bones, {} length(s) stated, {} \
             derived from a child, {assumed}; the imported skeleton is {:.3} m tall",
            self.bones, self.stated, self.derived, self.height
        )
    }

    /// The bind-matrix disagreement, when it is past the float noise of a round trip.
    pub fn warning(&self) -> Option<String> {
        let d = self.bind_deviation?;
        (d.rotation > Lengths::BIND_ROTATION || d.head > Lengths::BIND_HEAD).then(|| {
            format!(
                "the skin's inverseBindMatrices disagree with its node hierarchy by {:.4} rad \
                 and {:.4} m. The nodes are the rest pose and were used; the bind matrices are \
                 the pose a mesh was skinned in, which is a different statement and is not \
                 resolved here",
                d.rotation, d.head
            )
        })
    }
}

/// Reads a target and sets up the character it describes.
///
/// **Three formats, told apart by extension** (`IO-6`, `CLI-11`): a `.bvh` file is an *armature*
/// and is imported as one, a `.glb` is a glTF skin and is imported as one, anything else is the
/// diff-against-canonical TOML description above. The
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
        Some("glb") => skin(path, flags),
        // The JSON-plus-external-buffers form of glTF, which this build does not read: named
        // rather than handed to `read_glb` to come back as "no `glTF` magic", which is true and
        // unhelpful about a file whose extension already said what it is.
        Some("gltf") => Err(format!(
            "{}: a glTF target is read from the binary container; re-export as .glb",
            path.display()
        )
        .into()),
        Some("toml") | None => {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let desc: TargetDesc =
                toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(Loaded {
                target: build(&desc)?,
                imported: None,
            })
        }
        Some(other) => Err(format!(
            "{}: a target is a .toml character description, a .bvh armature or a .glb glTF \
             skin, not a .{other}",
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
        imported: Some(Imported::Hierarchy(Conventions {
            z_up: flags.z_up,
            unit_scale,
            guess,
            explicit: flags.unit_scale.is_some(),
            height: raw_height * unit_scale,
        })),
    })
}

/// Reads a glTF skin as the target character (`CLI-11`).
///
/// The same shape as [`armature`] and deliberately so: the importer is `mocap-io`'s
/// ([`mocap_io::gltf::skin_armature`]), the rig is [`Rig::from_armature`]'s, the mapping is
/// `automap`'s and the verdict is the conformance report's, so a skin gets no easier a ride
/// than a hierarchy or a description. What differs is only what the format can state — no unit
/// or axis to resolve, and a leaf tail that is simply absent.
///
/// **The whole point of the route**: a skin states every bone's frame, so the five bones whose
/// tail is not a child's head (`head`, both clavicles, both hands) arrive oriented as the
/// character's author left them instead of pointing at the next joint. That is 55 of 55 bone
/// frames against the BVH route's 50, and it is asserted here on the same canonical export.
///
/// Which skin: `None`, i.e. `mocap-io`'s own choice — the skin reached through the node that
/// uses one, falling back to a sole skin. A `--target-skin <n>` flag was **rejected for now**:
/// nothing in this workspace writes a multi-skin file, `SkinOptions::skin` is there when a real
/// one turns up, and a flag whose only test would be a fixture invented to need it is a flag
/// with no measurement behind it.
fn skin(path: &Path, flags: &ImportFlags) -> Fallible<Loaded> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let canonical = Rig::canonical();
    let opts = SkinOptions {
        name: path
            .file_stem()
            .map_or_else(|| "skin".to_string(), |s| s.to_string_lossy().into()),
        skin: None,
        leaf_length: match flags.leaf_length {
            Some(f) => LeafLength::FromParent(f),
            None => LeafLength::Refuse,
        },
    };
    let im = mocap_io::gltf::skin_armature(&canonical, &bytes, &opts)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    // The height before `from_armature`, over the same thing `bvh::rest_height` measures: the
    // rest extent of the bone heads, in metres, since glTF has no other unit.
    let (lo, hi) = im
        .armature
        .bones
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), bone| {
            (a.min(bone.rest_head[1]), b.max(bone.rest_head[1]))
        });
    let lengths = Lengths {
        bones: im.armature.bones.len(),
        stated: im.stated_lengths,
        derived: im.derived_lengths,
        assumed: im.assumed_lengths,
        leaf_factor: flags.leaf_length,
        height: hi - lo,
        bind_deviation: im.bind_deviation,
    };
    let rig = Rig::from_armature(&im.armature).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Loaded {
        target: TargetRig::automapped(&canonical, rig)?,
        imported: Some(Imported::Skin(lengths)),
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

    /// The canonical skeleton under the same foreign names [`foreign_bvh`] gives it, as a `Rig`.
    ///
    /// Built through [`Rig::from_armature`] rather than by editing a file, because that is the
    /// one way a renamed skeleton can be *exported*: the glTF writer writes a rig's joint names,
    /// so the rename has to happen before the file exists. Every frame, head and length is the
    /// canonical rig's own, so the file below differs from a canonical export in the names and
    /// in nothing else -- which is what makes it the same fixture the `.bvh` path uses.
    fn renamed_canonical() -> Rig {
        use mocap_rig::rig::{Armature, ArmatureBone};
        let canonical = Rig::canonical();
        let names: std::collections::BTreeMap<String, String> =
            mixamo_names().into_iter().collect();
        let bones = canonical
            .joints
            .iter()
            .map(|j| ArmatureBone {
                name: names
                    .get(&j.name)
                    .cloned()
                    .unwrap_or_else(|| format!("vendor_{}", j.name)),
                parent: j.parent,
                rest_head: j.rest_head,
                rest_rotation: j.rest_rotation,
                length: j.length,
                like: Some(j.name.clone()),
            })
            .collect();
        Rig::from_armature(&Armature {
            name: "foreign".into(),
            source: "the canonical rest pose, renamed".into(),
            bones,
        })
        .expect("a rename changes no geometry")
    }

    /// A **foreign skin** as a `--target` file (`CLI-11`): the same canonical export the `.bvh`
    /// fixture renames, written through this crate's glTF writer instead.
    ///
    /// The clip handed to the writer is **posed**, deliberately: a skin is the character and
    /// the animation is the motion, so the rest skeleton must come back out of the node
    /// hierarchy whatever the animation keys say. One frame, since nothing here reads the
    /// motion back -- `--target` reads the skin.
    pub(crate) fn foreign_glb() -> Vec<u8> {
        let rig = renamed_canonical();
        let mut p = mocap_rig::rest_pose(&rig);
        p.rotations[rig.idx("mixamorig:LeftForeArm")] =
            mocap_core::math::Quat::from_axis_angle([1.0, 0.0, 0.0], 0.4);
        p.root_position[2] += 0.2;
        let frame = mocap_core::pose::PoseFrame {
            track_id: 1,
            frame_index: 0,
            timestamp: 0.0,
            skeleton_id: rig.name.clone(),
            face_set: None,
            pose: p,
            confidence: vec![],
            contacts: vec![],
        };
        mocap_io::gltf::clip_glb(&rig, &[frame], "rest").expect("the glTF writer")
    }

    /// The same file with the length key **misspelled**, which is what every glTF skin this
    /// workspace did not write looks like: `extras.boneLength` is this crate's own escape hatch
    /// and no other exporter states it (`IO-7`).
    ///
    /// Spelled over in place with a key of exactly the same length, so the JSON chunk's length
    /// and the container's framing are untouched and the fixture is this crate's own export with
    /// one key no reader knows. Asserted to be a replacement of equal length, so that renaming
    /// the constant breaks this here rather than producing a truncated file.
    fn foreign_glb_without_lengths() -> Vec<u8> {
        let key = mocap_io::gltf::BONE_LENGTH.as_bytes();
        let unknown = b"vendorThin";
        assert_eq!(
            key.len(),
            unknown.len(),
            "the replacement must fit in place"
        );
        let bytes = foreign_glb();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0;
        let mut hits = 0;
        while i < bytes.len() {
            if bytes[i..].starts_with(key) {
                out.extend_from_slice(unknown);
                i += key.len();
                hits += 1;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        assert_eq!(hits, Rig::canonical().len(), "one per joint node");
        assert_eq!(out.len(), bytes.len());
        out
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
        let Some(Imported::Hierarchy(c)) = l.imported else {
            panic!("an armature reports the conventions it was read under")
        };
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
            leaf_length: None,
        };
        let got = load(&zcm, &flags).expect("the Z-up centimetre armature");
        let Some(Imported::Hierarchy(c)) = got.imported else {
            panic!("an armature reports the conventions it was read under")
        };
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
                leaf_length: None,
            },
        )
        .expect("explicit centimetres");
        let Some(Imported::Hierarchy(c)) = explicit.imported else {
            panic!("conventions")
        };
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
                leaf_length: None,
            },
        )
        .expect("an explicit scale wins, right or wrong");
        let Some(Imported::Hierarchy(c)) = wrong.imported else {
            panic!("conventions")
        };
        assert!(c.overrode_the_guess());
        assert!(c.height > 100.0, "{} m", c.height);
        let d = c.describe();
        assert!(d.contains("overriding the guess 0.01"), "{d}");
        assert!(d.contains("Z-up"), "{d}");

        let _ = std::fs::remove_dir_all(plain.parent().expect("dir"));
        let _ = std::fs::remove_dir_all(zcm.parent().expect("dir"));
    }

    /// A `.glb` fixture written where a user would put one. Bytes, not text, so it cannot go
    /// through [`write_fixture`].
    fn write_glb(tag: &str, bytes: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mocap-cli-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("foreign_rig.glb");
        std::fs::write(&path, bytes).expect("write");
        path
    }

    /// The skin half (`CLI-11`): a `.glb` is read as a character by the same `--target` flag,
    /// and the character it builds is the one the file describes.
    ///
    /// Measured on the fixture above: **56** bones arrive and **55** of them are driven. The
    /// extra one is `root` -- a glTF skin is reached through a node and this crate's exporter
    /// writes the root motion bone above the 55 deform bones, so a skin written here imports one
    /// bone more than the same skeleton's BVH hierarchy, whose `ROOT` is the pelvis. It arrives
    /// as a **helper bone** in the conformance report: nothing drives it, every required bone is
    /// still mapped, and the character conforms. It is not stripped by name here -- for a
    /// foreign file the first node is the character's own root and dropping it would delete a
    /// bone, so what to do with an undriven root is `automap`'s verdict and not this flag's.
    ///
    /// The lengths are all **stated** but for one: this crate's exporter writes
    /// `extras.boneLength` per joint node, and `root` is a system bone with no length of its
    /// own, so its length is the one derived from a child (the pelvis above it).
    ///
    /// The height, 1.8941 m, is the rest extent over the bone heads and is 0.0167 m more than
    /// the same skeleton's BVH figure (1.8774 m): the skin's `root` head sits on the floor and
    /// the lowest head of the 55 is a toe's, 0.0167 m above it.
    #[test]
    fn a_gltf_skin_loads_as_a_target_character() {
        let path = write_glb("skin", &foreign_glb());
        let l = load(&path, &ImportFlags::default()).expect("the skin conforms");
        let t = &l.target;
        let Some(Imported::Skin(s)) = l.imported else {
            panic!("a skin reports what its lengths came from")
        };
        assert_eq!(s.bones, 56);
        assert_eq!(s.stated, 55, "one `extras.boneLength` per deform bone");
        assert_eq!(s.derived, 1, "`root` has no length of its own");
        assert_eq!(s.assumed, 0, "nothing was invented");
        assert_eq!(s.leaf_factor, None);
        assert!((s.height - 1.8941).abs() < 1e-3, "{} m", s.height);
        let d = s.describe();
        assert!(d.contains("metres and Y-up by specification"), "{d}");
        assert!(d.contains("55 length(s) stated"), "{d}");
        assert!(d.contains("1 derived from a child"), "{d}");
        // The node chain and the skin's `inverseBindMatrices` agree to the float noise on this
        // crate's own export (0 rad, 6.27e-7 m), so there is nothing to warn about.
        let dev = s.bind_deviation.expect("the exporter writes them");
        assert!(dev.rotation == 0.0 && dev.head < 1e-6, "{dev:?}");
        assert_eq!(s.warning(), None);

        // The file stem is the character's name, as for a hierarchy: a skin carries none.
        assert_eq!(t.rig.name, "foreign_rig");
        assert_eq!(t.rig.len(), 56);
        assert_eq!(t.pairs().count(), 55, "{:?}", t.mapping);
        for (canonical, target) in [("pelvis", "mixamorig:Hips"), ("head", "mixamorig:Head")] {
            assert_eq!(t.mapping.get(canonical).map(String::as_str), Some(target));
            assert_eq!(t.rig.index(target), t.bone(canonical));
        }
        assert_eq!(t.rig.index("pelvis"), None, "it is not the canonical rig");
        let report = t.report(&mocap_rig::Rig::canonical());
        assert!(report.is_conformant(), "{}", report.describe());
        assert!(report.missing_required.is_empty());
        assert!(report.missing_optional.is_empty(), "{}", report.describe());
        assert_eq!(
            report.helper_bones,
            vec!["root".to_string()],
            "the root motion bone is the one thing nothing drives"
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("dir"));
    }

    /// **The measurement `CLI-11` is about**, at the level of the flag: the same character
    /// through both armature routes, from the same canonical export, differing only in the
    /// format it was written to.
    ///
    /// Two ways of asking what came back, because they give two different answers:
    ///
    /// - By **bone direction** -- the angle between the canonical bone's head-to-tail direction
    ///   and the imported bone's own +Y -- the hierarchy loses exactly the five bones whose
    ///   tail is not a child's head: `head` by **0.76902 rad**, both clavicles by **0.10826**,
    ///   both hands by **0.12607**. The other 50 land within 2e-3. The skin loses none: worst
    ///   1.6125e-7 rad.
    /// - By the **whole frame**, roll included, the hierarchy returns **12 of 55** within 2e-3,
    ///   worst **3.1415927 rad** -- a half-turn roll about the bone's own axis, on a bone whose
    ///   direction is right. A BVH `OFFSET` states where the next joint is and nothing about
    ///   how the bone is rolled, so the importer's minimal-twist frame is all it can be. The
    ///   skin returns **55 of 55**, worst **0 rad**: a glTF joint is a node, and a node states a
    ///   rotation.
    ///
    /// `head`'s 0.76902 is **not** the 2.063 rad `mocap-io`'s own test pins, and the difference
    /// is the fixture, not a disagreement: the names here are foreign, so `bvh::armature` cannot
    /// resolve the canonical bone's `direction_child` by name and falls back to the child
    /// furthest from the head (an eye), where a canonically-named file points the head bone at
    /// the jaw. Both are wrong about the top of the skull; the one a user gets from a foreign
    /// file is this one.
    ///
    /// None of this makes the BVH route wrong -- the retarget's rest alignment is what removes a
    /// rest-frame difference -- but it is what `--target x.bvh` costs on a file whose author
    /// rolled the bones, and until this item there was no way to ask for the file that keeps
    /// them.
    #[test]
    fn a_skin_keeps_the_bone_frames_a_hierarchy_cannot_state() {
        use mocap_core::math::{Quat, normalize, sub};
        /// Tolerance on a frame or a direction, rad: `mocap-io`'s own bound, above
        /// `Quat::angle_to`'s ~9e-4 noise floor.
        const TOL: f32 = 2e-3;
        /// The five bones a hierarchy cannot point, and the deviation measured *through this
        /// flag, on a foreign-named file*, in radians.
        const UNSTATEABLE: [(&str, f32); 5] = [
            ("head", 0.76902),
            ("clavicle_l", 0.10826),
            ("clavicle_r", 0.10826),
            ("hand_l", 0.12607),
            ("hand_r", 0.12607),
        ];

        let bvh = write_fixture("both-bvh", "foreign_rig.bvh", &foreign_bvh());
        let glb = write_glb("both-glb", &foreign_glb());
        let hierarchy = load(&bvh, &ImportFlags::default()).expect("the hierarchy");
        let skin = load(&glb, &ImportFlags::default()).expect("the skin");

        let canonical = Rig::canonical();
        let rest = mocap_rig::fk(&canonical, &mocap_rig::rest_pose(&canonical));
        // Both routes drive the same 55 canonical bones, which is what makes them comparable.
        assert_eq!(hierarchy.target.pairs().count(), 55);
        assert_eq!(skin.target.pairs().count(), 55);

        let rotation = |t: &TargetRig, name: &str| {
            t.rig.joints[t.bone(name).expect("every canonical bone is mapped")].rest_rotation
        };
        let (mut frames_bvh, mut frames_glb) = (0, 0);
        let (mut worst_bvh, mut worst_glb, mut worst_dir) = (0.0f32, 0.0f32, 0.0f32);
        for (c, j) in canonical.joints.iter().enumerate() {
            let want = normalize(sub(rest.tail(&canonical, c), rest.heads[c]));
            let direction = |t: &TargetRig| {
                Quat::between(want, rotation(t, &j.name).rotate([0.0, 1.0, 0.0]))
                    .to_axis_angle()
                    .1
            };
            // The hierarchy's direction: the pinned deviation for the five, within TOL for the
            // other 50.
            let off = direction(&hierarchy.target);
            match UNSTATEABLE.iter().find(|(n, _)| *n == j.name.as_str()) {
                Some((_, measured)) => assert!(
                    (off - measured).abs() < 0.01,
                    "{}: {off} rad, the pinned measurement is {measured}",
                    j.name
                ),
                None => assert!(off < TOL, "{}: {off} rad", j.name),
            }
            // The skin's direction: every bone, the five included.
            worst_dir = worst_dir.max(direction(&skin.target));
            // And the whole frame, which is the thing a hierarchy states nothing about.
            let fb = rotation(&hierarchy.target, &j.name).angle_to(j.rest_rotation);
            let fg = rotation(&skin.target, &j.name).angle_to(j.rest_rotation);
            if fb < TOL {
                frames_bvh += 1;
            } else {
                worst_bvh = worst_bvh.max(fb);
            }
            if fg < TOL {
                frames_glb += 1;
            }
            worst_glb = worst_glb.max(fg);
        }
        assert!(
            worst_dir < 1e-6,
            "the skin points every bone: {worst_dir} rad"
        );
        assert_eq!(
            frames_glb, 55,
            "all 55 frames, which is the point of the route"
        );
        assert!(worst_glb < 1e-6, "measured 0 rad: {worst_glb}");
        assert_eq!(frames_bvh, 12, "a hierarchy states no roll");
        // The worst case is a half-turn: 3.1415927 rad, which is pi to f32, so the constant is
        // named rather than spelled out.
        assert!(
            (worst_bvh - std::f32::consts::PI).abs() < 0.01,
            "a half-turn roll is the worst case: {worst_bvh} rad"
        );

        let _ = std::fs::remove_dir_all(bvh.parent().expect("dir"));
        let _ = std::fs::remove_dir_all(glb.parent().expect("dir"));
    }

    /// **The leaf problem, and why the policy is a flag** (`CLI-11`). A glTF node says where a
    /// joint *is* and never where a bone ends, so the 15 Canonical Rig bones with no child --
    /// the ten fingertips, the two toes, the jaw and the two eyes -- have no tail in a file that
    /// states no `extras.boneLength`, which is every glTF skin this workspace did not write.
    ///
    /// Measured on this crate's own export with the length key spelled over, so that the file is
    /// identical except for carrying a key no reader knows:
    ///
    /// - With the default, the import is **refused** and the 15 bones are named. That is
    ///   `mocap-io`'s refusal, passed through with the path, and it is the right default because
    ///   the stand-in is bad by measurement: the parent's length is **4.661157x** the real one
    ///   on `eye_r`, 1.9586x on the jaw, 1.9233x on a toe, and `TargetRig::group_ratio` measures
    ///   the character's proportions off exactly these numbers.
    /// - With `--target-leaf-length 1`, the same file imports: **0** lengths stated, **41**
    ///   derived from a child, **15** assumed. The character conforms, and the run's own line
    ///   says all three counts and that the 15 are a stand-in -- which is the whole of what this
    ///   flag promises. It does not promise that they are right.
    ///
    /// A file in this state also loses the five *derived* lengths it could otherwise state
    /// (`head` comes back 0.1128 m against a true 0.1983), which is `IO-7`'s measurement and
    /// not re-asserted here.
    #[test]
    fn a_skin_leaf_has_no_tail_and_only_the_flag_can_stand_one_in() {
        /// The leaf bones of the Canonical Rig: fingertips, toes, jaw, eyes.
        const LEAVES: usize = 15;
        let path = write_glb("skin-nolen", &foreign_glb_without_lengths());

        let e = load(&path, &ImportFlags::default())
            .expect_err("a leaf with no tail is refused by default")
            .to_string();
        assert!(e.contains("foreign_rig.glb"), "{e}");
        assert!(e.contains("15 bone(s) state no length"), "{e}");
        for named in ["mixamorig:RightEye", "vendor_toe_l", "mixamorig:JawRoot"] {
            assert!(e.contains(named), "the bones are named: {e}");
        }
        assert!(e.contains("boneLength"), "{e}");

        let flags = ImportFlags {
            z_up: false,
            unit_scale: None,
            leaf_length: Some(1.0),
        };
        let l = load(&path, &flags).expect("the flag is the opt-in");
        let Some(Imported::Skin(s)) = l.imported else {
            panic!("a skin reports what its lengths came from")
        };
        assert_eq!(s.stated, 0, "no other exporter writes the key");
        assert_eq!(s.assumed, LEAVES);
        assert_eq!(s.derived, s.bones - LEAVES, "every other bone has a child");
        assert_eq!(s.leaf_factor, Some(1.0));
        let d = s.describe();
        assert!(d.contains("15 assumed at 1x the parent's length"), "{d}");
        assert!(d.contains("not a measurement"), "{d}");
        assert!(l.target.report(&Rig::canonical()).is_conformant());

        // Why the default refuses: the stand-in is not close. `eye_r` takes the head bone's
        // length, which is 4.661157x its own.
        let canonical = Rig::canonical();
        for (bone, ratio) in [
            ("eye_r", 4.661157),
            ("jaw", 1.9586023),
            ("toe_l", 1.9232987),
        ] {
            let i = l.target.bone(bone).expect("mapped");
            let got = l.target.rig.joints[i].length / canonical.joints[canonical.idx(bone)].length;
            assert!(
                (got - ratio).abs() < 0.001,
                "{bone}: {got}x, pinned {ratio}x"
            );
        }
        let _ = std::fs::remove_dir_all(path.parent().expect("dir"));
    }

    /// The reporting rule for a bind-matrix disagreement, on constructed figures rather than on
    /// a file: `mocap_io::gltf` decides *whether* the two statements differ and by how much
    /// (`IO-7`), and what is this crate's is only when to put it on the run's own line.
    ///
    /// The bound is **5e-3 rad / 1e-3 m**, which sits above the noise a round trip measures --
    /// this crate's own export agrees to 0 rad and 6.27e-7 m, Blender's to 2e-3 rad and 1e-4 m
    /// -- so the line means a real disagreement and not float error. `IO-7`'s deliberately
    /// disagreeing fixture is 0.5 rad out, and that is what a user should hear about.
    #[test]
    fn a_bind_matrix_disagreement_is_named_only_past_the_noise_of_a_round_trip() {
        let lengths = |dev: Option<BindDeviation>| Lengths {
            bones: 56,
            stated: 55,
            derived: 1,
            assumed: 0,
            leaf_factor: None,
            height: 1.8941,
            bind_deviation: dev,
        };
        // A skin that declares no inverse bind matrices states no second opinion to differ from.
        assert_eq!(lengths(None).warning(), None);
        // The float noise of a round trip, ours and Blender's, is not a disagreement.
        for quiet in [
            BindDeviation {
                rotation: 0.0,
                head: 6.27e-7,
            },
            BindDeviation {
                rotation: 2e-3,
                head: 1e-4,
            },
        ] {
            assert_eq!(lengths(Some(quiet)).warning(), None, "{quiet:?}");
        }
        // Half a radian is a pose, not noise: named, with both figures, and said to be
        // unresolved rather than silently preferred one way.
        let w = lengths(Some(BindDeviation {
            rotation: 0.5,
            head: 0.02,
        }))
        .warning()
        .expect("a real disagreement is named");
        assert!(w.contains("0.5000 rad"), "{w}");
        assert!(w.contains("0.0200 m"), "{w}");
        assert!(w.contains("inverseBindMatrices"), "{w}");
        assert!(w.contains("not resolved here"), "{w}");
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
                leaf_length: None,
            },
            ImportFlags {
                z_up: false,
                unit_scale: Some(0.01),
                leaf_length: None,
            },
            ImportFlags {
                z_up: false,
                unit_scale: None,
                leaf_length: Some(1.0),
            },
        ] {
            let e = flags.check(desc).expect_err("not an armature");
            assert!(e.contains("--target-up"), "{e}");
            assert!(e.contains("--target-unit-scale"), "{e}");
            assert!(e.contains("--target-leaf-length"), "{e}");
            assert!(e.contains("rig.toml"), "{e}");
        }

        // And between the two armature formats, in both directions (`CLI-11`), because each
        // carries exactly what the other's option is about. A skin is metres and Y-up by
        // specification, so there is no unit guess to override and no axis to state.
        let skin = Path::new("rig.glb");
        for flags in [
            ImportFlags {
                z_up: true,
                unit_scale: None,
                leaf_length: None,
            },
            ImportFlags {
                z_up: false,
                unit_scale: Some(0.01),
                leaf_length: Some(1.0),
            },
        ] {
            let e = flags.check(skin).expect_err("not a hierarchy");
            assert!(e.contains("--target-up"), "{e}");
            assert!(e.contains("--target-unit-scale"), "{e}");
            assert!(e.contains("metres and Y-up by specification"), "{e}");
            assert!(e.contains("rig.glb"), "{e}");
        }
        // A hierarchy states a leaf's tail in its `End Site`, so there is nothing to stand in.
        let e = ImportFlags {
            z_up: true,
            unit_scale: Some(0.01),
            leaf_length: Some(1.0),
        }
        .check(Path::new("rig.bvh"))
        .expect_err("not a skin");
        assert!(e.contains("--target-leaf-length"), "{e}");
        assert!(e.contains("End Site"), "{e}");
        assert!(e.contains("rig.bvh"), "{e}");
        // The options each format does own are accepted on it.
        assert_eq!(
            ImportFlags {
                z_up: true,
                unit_scale: Some(0.01),
                leaf_length: None,
            }
            .check(Path::new("rig.bvh")),
            Ok(())
        );
        assert_eq!(
            ImportFlags {
                z_up: false,
                unit_scale: None,
                leaf_length: Some(0.5),
            }
            .check(skin),
            Ok(())
        );
        // The defaults are not "options passed", so a plain description is accepted.
        assert_eq!(ImportFlags::default().check(desc), Ok(()));

        // A scale that is not a positive, finite number of metres is not a unit. Checked on a
        // path that does not exist, because the refusal precedes reading anything.
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let flags = ImportFlags {
                z_up: false,
                unit_scale: Some(bad),
                leaf_length: None,
            };
            let e = flags
                .check(Path::new("/nonexistent/rig.bvh"))
                .expect_err("{bad}");
            assert!(e.contains("--target-unit-scale"), "{bad}: {e}");
            let flags = ImportFlags {
                z_up: false,
                unit_scale: None,
                leaf_length: Some(bad),
            };
            let e = flags
                .check(Path::new("/nonexistent/rig.glb"))
                .expect_err("{bad}");
            assert!(e.contains("--target-leaf-length"), "{bad}: {e}");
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
        assert!(err.to_string().contains(".glb"), "{err}");
        assert!(err.to_string().contains("character.fbx"), "{err}");

        // A `.bvh` that is not a BVH file fails as a BVH file, naming the path -- not as TOML.
        let dir = std::env::temp_dir().join(format!("mocap-cli-badbvh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("broken.bvh");
        std::fs::write(&path, "schema = 1\n").expect("write");
        let err = load(&path, &ImportFlags::default()).expect_err("not a BVH");
        assert!(err.to_string().contains("broken.bvh"), "{err}");
        assert!(err.to_string().contains("HIERARCHY"), "{err}");

        // The same for a `.glb` that is not one: it fails as a container, naming the path.
        let path = dir.join("broken.glb");
        std::fs::write(&path, "HIERARCHY\n").expect("write");
        let err = load(&path, &ImportFlags::default()).expect_err("not a glb");
        assert!(err.to_string().contains("broken.glb"), "{err}");
        assert!(err.to_string().contains("glTF binary container"), "{err}");

        // `.gltf` -- the JSON-plus-external-buffers form -- is named rather than handed to the
        // container reader, whose honest complaint ("no `glTF` magic") would be unhelpful about
        // a file whose extension already said what it is.
        let err = load(Path::new("/nonexistent/c.gltf"), &ImportFlags::default())
            .expect_err("not the binary container");
        assert!(err.to_string().contains("re-export as .glb"), "{err}");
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
