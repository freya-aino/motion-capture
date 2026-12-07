//! Target corruption: jitter, bias and dropout on the Motion Intent, read as data.
//!
//! The SPEC's point is that a policy which only ever sees clean targets learns to follow them
//! blindly, so the extraction system's measured error statistics are used to corrupt the
//! *training targets* and the policy has to fall back on dynamics when the input is bad.
//!
//! Those statistics live in `mocap-vision`, which is an extraction crate and therefore
//! unreachable from here (`tools/check_deps.py`). It does not need to be reachable:
//! `mocap-vision` writes a self-describing TOML noise profile precisely so the mapper side can
//! read it as **data**. [`NoiseProfile::from_toml`] parses that shape with `toml` directly.
//!
//! **Which profiles this reader accepts, and why it refuses the rest.** The format has two
//! kinds, because the two sides measure different things: a `kind = "position"` profile is
//! keypoint error in metres, a `kind = "rotation"` profile is joint error in radians. This
//! crate corrupts *joint rotations*, because that is what a Motion Intent is made of, so the
//! rotation kind is the only one it can use: `bias` is a rotation vector (axis × angle) in
//! radians and `jitter_std` an angular standard deviation. A position profile is **refused by
//! name** rather than reinterpreted — metres-sized numbers applied as radians would be a
//! silent bias of tens of degrees, which is exactly the defect (D8) this reader now closes.
//! An absent `kind` means `position` by the format's own rule, so an old file is refused too.
//!
//! The rules below are a **second copy** of rules the format owns in `mocap-vision`'s
//! `noise` module (its SPEC's "Noise profile file format"): this crate may not depend on an
//! extraction crate (`tools/check_deps.py`), and the point of the profile being
//! hand-inspectable text is that both sides can read it without a shared dependency. Every
//! duplicated constant and rule below names that owner, so a divergence is findable.
//!
//! The probabilities are read as written. `dropout_prob` and `occlusion_prob` are folded into
//! one per-frame chance of losing a joint (the probability of either), and
//! `occlusion_mean_frames` becomes how long a loss lasts, so a dropout comes in runs rather
//! than as isolated frames.

use crate::RlError;
use mocap_core::math::Quat;
use mocap_core::pose::Pose;
use mocap_data::rng::Rng;
use mocap_physics::Body;
use mocap_rig::Rig;
use serde::Deserialize;

// The four constants below are copies of `mocap_vision::noise`'s (`FORMAT`, `FORMAT_VERSION`,
// `UNITS_METRES`, `UNITS_RADIANS`, `ProfileKind::as_str`), which owns the format. They are
// duplicated rather than imported because `tools/check_deps.py` forbids this crate from
// depending on an extraction crate.

/// The `format` field a `mocap-vision` noise profile carries.
pub const FORMAT: &str = "mocap-noise-profile";

/// The newest `format_version` this reader accepts. `kind` deliberately did not bump it:
/// the format owner's pairing rule already makes a reader that predates `kind` fail closed.
pub const FORMAT_VERSION: u32 = 1;

/// The `kind` of profile this reader can use: joint rotation error.
pub const KIND_ROTATION: &str = "rotation";

/// The other `kind`, which this reader refuses: keypoint position error.
pub const KIND_POSITION: &str = "position";

/// The unit a rotation profile declares.
pub const UNITS_RADIANS: &str = "radians";

/// The unit a position profile declares, and what an absent `units` means.
pub const UNITS_METRES: &str = "metres";

/// How badly one joint's target is measured.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NoiseProfile {
    /// Standard deviation of each component of the per-frame jitter rotation vector, radians.
    pub jitter_rad: f32,
    /// Constant offset applied as a rotation vector, radians.
    pub bias_rad: [f32; 3],
    /// Chance per frame that this joint's target is lost entirely.
    pub dropout: f32,
    /// How many frames a loss lasts. Below 1 it is a single frame.
    pub occlusion_frames: f32,
}

impl NoiseProfile {
    /// No noise at all: the clean-input baseline.
    pub const IDENTITY: NoiseProfile = NoiseProfile {
        jitter_rad: 0.0,
        bias_rad: [0.0; 3],
        dropout: 0.0,
        occlusion_frames: 0.0,
    };

    /// Whether this profile changes nothing.
    pub fn is_identity(&self) -> bool {
        *self == NoiseProfile::IDENTITY
    }

    /// How many frames one loss of this joint lasts, at least one.
    pub fn occlusion_run(&self) -> u32 {
        if self.occlusion_frames.is_finite() && self.occlusion_frames > 1.0 {
            self.occlusion_frames.round() as u32
        } else {
            1
        }
    }

    /// The profile's `[defaults]` block: the noise a joint with no entry of its own gets.
    ///
    /// `name` is how the file is named in an error and is not otherwise read, so a caller with
    /// the text but no path may pass anything that identifies it.
    pub fn from_toml(name: &str, text: &str) -> Result<NoiseProfile, RlError> {
        let file: ProfileFile = toml::from_str(text)?;
        file.check(name)?;
        Ok(file.defaults.resolve(&JointNoiseFile::default()))
    }

    /// One profile per joint of `rig`, in topology order: each joint's own `[[joints]]` entry
    /// with the `[defaults]` block filling its gaps, and zero where neither says anything.
    ///
    /// A `[[joints]]` entry naming a bone `rig` does not have is ignored rather than rejected:
    /// the profile is written against the extraction system's topology, which is allowed to
    /// know bones this rig does not.
    pub fn per_joint_from_toml(
        name: &str,
        text: &str,
        rig: &Rig,
    ) -> Result<Vec<NoiseProfile>, RlError> {
        let file: ProfileFile = toml::from_str(text)?;
        file.check(name)?;
        Ok(rig
            .joints
            .iter()
            .map(|j| {
                let own = file
                    .joints
                    .iter()
                    .find(|e| e.name == j.name)
                    .map(|e| &e.noise)
                    .cloned()
                    .unwrap_or_default();
                file.defaults.resolve(&own)
            })
            .collect())
    }
}

/// The on-disk shape, exactly as `mocap-vision` writes it. Unknown fields are ignored, which
/// is what makes the format forward compatible.
#[derive(Debug, Default, Deserialize)]
struct ProfileFile {
    #[serde(default)]
    format: String,
    #[serde(default)]
    format_version: u32,
    /// What the numbers measure. Absent means `position` — the format owner's rule, because
    /// every file written before the field existed is a position profile.
    #[serde(default)]
    kind: Option<String>,
    /// The unit the numbers are in. Absent means metres, also the owner's rule, so a rotation
    /// profile has to say `radians` and cannot be mistaken for one by omission.
    #[serde(default)]
    units: Option<String>,
    #[serde(default)]
    defaults: JointNoiseFile,
    #[serde(default)]
    joints: Vec<JointEntryFile>,
}

impl ProfileFile {
    /// `name` appears in every message, because the one thing a caller has to do about a
    /// refusal is find the file and look at its header.
    fn check(&self, name: &str) -> Result<(), RlError> {
        if self.format != FORMAT {
            return Err(RlError::Profile(format!(
                "{name}: format is {:?}, expected {FORMAT:?}",
                self.format
            )));
        }
        if self.format_version == 0 || self.format_version > FORMAT_VERSION {
            return Err(RlError::Profile(format!(
                "{name}: format_version {} is not one this reader supports (1..={FORMAT_VERSION})",
                self.format_version
            )));
        }
        // Absent `kind` means position, absent `units` means metres: both are the format
        // owner's rules (`mocap-vision`, `noise`), restated here because this reader cannot
        // import them. Guessing either way is what D8 was.
        let kind = self.kind.as_deref().unwrap_or(KIND_POSITION);
        let units = self.units.as_deref().unwrap_or(UNITS_METRES);
        if units != UNITS_METRES && units != UNITS_RADIANS {
            return Err(RlError::Profile(format!(
                "{name}: unknown units {units:?}; version {FORMAT_VERSION} defines \
                 {UNITS_METRES:?} for kind = {KIND_POSITION:?} and {UNITS_RADIANS:?} for \
                 kind = {KIND_ROTATION:?}"
            )));
        }
        let expected = match kind {
            KIND_ROTATION => UNITS_RADIANS,
            KIND_POSITION => UNITS_METRES,
            other => {
                return Err(RlError::Profile(format!(
                    "{name}: unknown kind {other:?}; version {FORMAT_VERSION} defines \
                     {KIND_POSITION:?} and {KIND_ROTATION:?}"
                )));
            }
        };
        // The layout is identical across the kinds, so the declared pair is the only thing
        // that says what the numbers mean. A pair that disagrees is refused, never coerced.
        if units != expected {
            return Err(RlError::Profile(format!(
                "{name}: kind = {kind:?} and units = {units:?} disagree: a {kind} profile is \
                 measured in {expected:?}"
            )));
        }
        if kind != KIND_ROTATION {
            let absent = if self.kind.is_none() {
                " (by omitting `kind`, which the format defines as position)"
            } else {
                ""
            };
            return Err(RlError::Profile(format!(
                "{name}: declares kind = {KIND_POSITION:?} in {units:?}{absent}, but this \
                 consumer corrupts joint rotations and needs a rotation profile in \
                 {UNITS_RADIANS:?}: its bias is a rotation vector (axis × angle) in radians \
                 and its jitter_std an angular standard deviation. Reading a position \
                 profile's metres as radians is the misreading this refusal exists to stop"
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
struct JointNoiseFile {
    bias: Option<[f32; 3]>,
    jitter_std: Option<f32>,
    dropout_prob: Option<f32>,
    occlusion_prob: Option<f32>,
    occlusion_mean_frames: Option<f32>,
}

impl JointNoiseFile {
    /// `own` first, this block second, zero last.
    fn resolve(&self, own: &JointNoiseFile) -> NoiseProfile {
        let pick = |f: fn(&JointNoiseFile) -> Option<f32>| {
            f(own).or_else(|| f(self)).unwrap_or(0.0).max(0.0)
        };
        let drop = pick(|n| n.dropout_prob).min(1.0);
        let occlude = pick(|n| n.occlusion_prob).min(1.0);
        NoiseProfile {
            jitter_rad: pick(|n| n.jitter_std),
            bias_rad: own.bias.or(self.bias).unwrap_or([0.0; 3]),
            // The chance of either happening, not their sum.
            dropout: drop + occlude - drop * occlude,
            occlusion_frames: pick(|n| n.occlusion_mean_frames),
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct JointEntryFile {
    name: String,
    #[serde(flatten)]
    noise: JointNoiseFile,
}

/// A running corruption: per-joint profiles plus the per-environment state a dropout needs to
/// last for more than one frame.
#[derive(Clone, Debug)]
pub struct Corruption {
    /// One per rig joint, in topology order.
    profiles: Vec<NoiseProfile>,
    seed: u64,
    rng: Vec<Rng>,
    /// Episodes started in each environment, so successive episodes see different noise while
    /// the whole sequence stays reproducible from `seed`.
    episode: Vec<u64>,
    /// Frames of loss left per environment, per rig joint.
    remaining: Vec<Vec<u32>>,
    /// Rig joint index of each actuated joint, so a confidence slot can be found from a joint.
    actuated: Vec<usize>,
}

impl Corruption {
    /// The same profile on every joint.
    pub fn uniform(profile: NoiseProfile, body: &Body, envs: usize, seed: u64) -> Corruption {
        Corruption::new(vec![profile; body.rig.len()], body, envs, seed)
    }

    /// One profile per rig joint, in topology order. A short list is padded with
    /// [`NoiseProfile::IDENTITY`].
    pub fn new(mut profiles: Vec<NoiseProfile>, body: &Body, envs: usize, seed: u64) -> Corruption {
        let n = body.rig.len();
        profiles.resize(n, NoiseProfile::IDENTITY);
        let envs = envs.max(1);
        let mut c = Corruption {
            profiles,
            seed,
            rng: vec![Rng::new(seed); envs],
            episode: vec![0; envs],
            remaining: vec![vec![0; n]; envs],
            actuated: body.joints.iter().map(|a| a.joint).collect(),
        };
        for env in 0..envs {
            c.reset(env);
        }
        c
    }

    /// Reads a `mocap-vision` rotation noise profile and applies it per joint. `name` is how
    /// the file is named in a refusal.
    pub fn from_toml(
        name: &str,
        text: &str,
        body: &Body,
        envs: usize,
        seed: u64,
    ) -> Result<Corruption, RlError> {
        let profiles = NoiseProfile::per_joint_from_toml(name, text, &body.rig)?;
        Ok(Corruption::new(profiles, body, envs, seed))
    }

    /// Whether this corruption changes nothing on any joint.
    pub fn is_identity(&self) -> bool {
        self.profiles.iter().all(NoiseProfile::is_identity)
    }

    pub fn profiles(&self) -> &[NoiseProfile] {
        &self.profiles
    }

    /// Starts a new episode in `env`: a fresh stream, derived from the seed and the episode
    /// number so the whole run is reproducible and no two episodes see the same noise.
    pub fn reset(&mut self, env: usize) {
        let e = self.episode[env];
        self.episode[env] = e.wrapping_add(1);
        self.rng[env] = Rng::from_parts(&[self.seed, env as u64, e]);
        self.remaining[env].iter_mut().for_each(|r| *r = 0);
    }

    /// Corrupts one environment's intent window in place and writes its confidences.
    ///
    /// A dropped joint has its confidence set to `0` and its **pose left untouched**: losing
    /// a measurement does not move a joint, it only stops saying anything about it. A joint
    /// that is not dropped is biased and jittered, then clamped into its hard limits, so a
    /// corrupted target is still a pose the body could hold.
    ///
    /// `confidence` is one value per actuated joint, in [`Body::joints`] order. It is
    /// overwritten in full.
    pub fn corrupt(
        &mut self,
        env: usize,
        body: &Body,
        intent: &mut [Pose],
        confidence: &mut [f32],
    ) {
        confidence.iter_mut().for_each(|c| *c = 1.0);
        if self.is_identity() {
            return;
        }
        let rig = &body.rig;
        // Rig joint -> confidence slot, built once per call rather than searched per joint.
        let mut slot = vec![usize::MAX; rig.len()];
        for (k, j) in self.actuated.iter().enumerate() {
            if *j < slot.len() {
                slot[*j] = k;
            }
        }
        for j in 0..rig.len() {
            let p = self.profiles[j];
            if p.is_identity() {
                continue;
            }
            let rng = &mut self.rng[env];
            let lost = if self.remaining[env][j] > 0 {
                self.remaining[env][j] -= 1;
                true
            } else if p.dropout > 0.0 && rng.next_f32() < p.dropout {
                self.remaining[env][j] = p.occlusion_run().saturating_sub(1);
                true
            } else {
                false
            };
            if lost {
                if let Some(c) = slot.get(j).copied().filter(|k| *k != usize::MAX)
                    && let Some(v) = confidence.get_mut(c)
                {
                    *v = 0.0;
                }
                continue;
            }
            let bias = p.bias_rad;
            for frame in intent.iter_mut() {
                let Some(q) = frame.rotations.get_mut(j) else {
                    continue;
                };
                let jitter: [f32; 3] = std::array::from_fn(|_| {
                    if p.jitter_rad > 0.0 {
                        p.jitter_rad * standard_normal(rng)
                    } else {
                        0.0
                    }
                });
                let offset = [
                    bias[0] + jitter[0],
                    bias[1] + jitter[1],
                    bias[2] + jitter[2],
                ];
                if offset == [0.0; 3] {
                    continue;
                }
                let noisy = (Quat::from_rotation_vector(offset) * *q).normalized();
                *q = rig.joints[j].hard.clamp(noisy);
            }
        }
    }
}

/// One draw from a standard normal, by Box-Muller. `mocap-nn` has its own copy of this behind
/// a private function; duplicating six lines is cheaper than widening that crate's API.
fn standard_normal(rng: &mut Rng) -> f32 {
    let u = rng.next_f32().max(1e-7);
    let v = rng.next_f32();
    (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clips::walk;
    use mocap_core::math::length;

    /// A rotation profile in exactly the shape `mocap-vision` emits, with the fields it
    /// writes. Every number here is radians, and none of them is measured.
    const SAMPLE: &str = r#"
format = "mocap-noise-profile"
format_version = 1
topology = "canonical55"
kind = "rotation"
units = "radians"
source = "a fixture, not a measurement"

[defaults]
jitter_std = 0.02
dropout_prob = 0.01
occlusion_prob = 0.0
occlusion_mean_frames = 4.0

[[joints]]
name = "hand_l"
jitter_std = 0.2
bias = [0.05, 0.0, -0.05]
dropout_prob = 0.5

[[joints]]
name = "a_bone_this_rig_does_not_have"
jitter_std = 9.0
"#;

    /// The zero profile, declared as a rotation profile: zero is zero in both units, but the
    /// file still has to say which one it is.
    const IDENTITY_TOML: &str = r#"
format = "mocap-noise-profile"
format_version = 1
topology = "canonical55"
kind = "rotation"
units = "radians"
"#;

    /// What `mocap-vision` actually measures today, and what this reader must refuse.
    const POSITION_TOML: &str = r#"
format = "mocap-noise-profile"
format_version = 1
topology = "canonical55"
kind = "position"
units = "metres"

[defaults]
bias = [0.05, 0.0, -0.05]
jitter_std = 0.02
"#;

    /// A file written before `kind` existed. The format says an absent `kind` is position.
    const NO_KIND_TOML: &str = r#"
format = "mocap-noise-profile"
format_version = 1
topology = "canonical55"
units = "metres"

[defaults]
jitter_std = 0.02
"#;

    fn body() -> Body {
        Body::canonical()
    }

    #[test]
    fn the_defaults_block_is_what_from_toml_returns() {
        let p = NoiseProfile::from_toml("sample.toml", SAMPLE).expect("reads");
        assert_eq!(p.jitter_rad, 0.02);
        assert_eq!(p.dropout, 0.01);
        assert_eq!(p.occlusion_frames, 4.0);
        assert_eq!(p.bias_rad, [0.0; 3]);
        assert_eq!(p.occlusion_run(), 4);
    }

    #[test]
    fn a_joints_own_entry_overrides_the_defaults_and_an_unknown_bone_is_ignored() {
        let rig = Rig::canonical();
        let all = NoiseProfile::per_joint_from_toml("sample.toml", SAMPLE, &rig).expect("reads");
        assert_eq!(all.len(), rig.len());
        let hand = all[rig.idx("hand_l")];
        assert_eq!(hand.jitter_rad, 0.2);
        assert_eq!(hand.bias_rad, [0.05, 0.0, -0.05]);
        assert_eq!(hand.dropout, 0.5);
        // Inherited from `[defaults]`, because the entry does not mention it.
        assert_eq!(hand.occlusion_frames, 4.0);
        // Every other joint gets the defaults.
        let other = all[rig.idx("hand_r")];
        assert_eq!(other.jitter_rad, 0.02);
        assert_eq!(other.bias_rad, [0.0; 3]);
    }

    #[test]
    fn a_file_that_is_not_a_noise_profile_is_rejected() {
        assert!(NoiseProfile::from_toml("x.toml", "jitter_std = 1.0").is_err());
        assert!(
            NoiseProfile::from_toml(
                "x.toml",
                "format = \"mocap-noise-profile\"\nformat_version = 7\ntopology = \"x\"\n"
            )
            .is_err()
        );
        assert!(NoiseProfile::from_toml("x.toml", "not = [valid").is_err());
    }

    #[test]
    fn a_zero_profile_is_a_bitwise_identity() {
        let body = body();
        let clip = walk(&body, 1, 0.4);
        let mut c =
            Corruption::from_toml("identity.toml", IDENTITY_TOML, &body, 2, 7).expect("reads");
        assert!(c.is_identity());
        let mut intent: Vec<Pose> = clip.frames.iter().take(4).cloned().collect();
        let before = intent.clone();
        let mut conf = vec![0.5f32; body.joints.len()];
        c.corrupt(0, &body, &mut intent, &mut conf);
        assert_eq!(intent, before, "not one bit may change");
        assert!(conf.iter().all(|v| *v == 1.0));
    }

    #[test]
    fn dropout_zeroes_the_confidence_and_leaves_the_pose_untouched() {
        let body = body();
        let clip = walk(&body, 1, 0.4);
        // Certain loss, no jitter and no bias: only the confidence may move.
        let profile = NoiseProfile {
            dropout: 1.0,
            jitter_rad: 0.5,
            bias_rad: [0.5, 0.5, 0.5],
            occlusion_frames: 0.0,
        };
        let mut c = Corruption::uniform(profile, &body, 1, 11);
        let mut intent: Vec<Pose> = clip.frames.iter().take(3).cloned().collect();
        let before = intent.clone();
        let mut conf = vec![1.0f32; body.joints.len()];
        c.corrupt(0, &body, &mut intent, &mut conf);
        assert_eq!(intent, before, "a lost measurement does not move a joint");
        assert!(conf.iter().all(|v| *v == 0.0), "{conf:?}");
    }

    #[test]
    fn an_occlusion_lasts_for_the_frames_the_profile_says() {
        let body = body();
        let clip = walk(&body, 1, 0.4);
        let profile = NoiseProfile {
            dropout: 1.0,
            occlusion_frames: 3.0,
            ..NoiseProfile::IDENTITY
        };
        assert_eq!(profile.occlusion_run(), 3);
        let mut c = Corruption::uniform(profile, &body, 1, 13);
        let mut intent: Vec<Pose> = clip.frames.iter().take(2).cloned().collect();
        let mut conf = vec![1.0f32; body.joints.len()];
        // Three consecutive calls are all lost: the first starts the run, the next two are
        // the rest of it. With `dropout = 1` every call would be lost anyway, so what this
        // pins is that the countdown is spent rather than ignored.
        for _ in 0..3 {
            c.corrupt(0, &body, &mut intent, &mut conf);
            assert!(conf.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn a_corrupted_clip_stays_inside_the_hard_limits() {
        let body = body();
        let clip = walk(&body, 1, 0.4);
        // Violent noise, so the clamp is what keeps the target legal.
        let profile = NoiseProfile {
            jitter_rad: 1.5,
            bias_rad: [1.0, -1.0, 1.0],
            dropout: 0.0,
            occlusion_frames: 0.0,
        };
        let mut c = Corruption::uniform(profile, &body, 1, 17);
        let mut conf = vec![1.0f32; body.joints.len()];
        for start in 0..8 {
            let mut intent: Vec<Pose> = (0..4).map(|f| clip.pose(start * 4 + f).clone()).collect();
            c.corrupt(0, &body, &mut intent, &mut conf);
            for (f, p) in intent.iter().enumerate() {
                for (j, q) in p.rotations.iter().enumerate() {
                    let excess = body.rig.joints[j].hard.excess(*q);
                    assert!(
                        excess < 2e-3,
                        "{} frame {f}: excess {excess}",
                        body.rig.joints[j].name
                    );
                }
            }
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_corruption_and_a_different_one_does_not() {
        let body = body();
        let clip = walk(&body, 1, 0.4);
        let profile = NoiseProfile {
            jitter_rad: 0.1,
            bias_rad: [0.01, 0.0, 0.0],
            dropout: 0.2,
            occlusion_frames: 2.0,
        };
        let run = |seed: u64| {
            let mut c = Corruption::uniform(profile, &body, 2, seed);
            let mut trace: Vec<f32> = Vec::new();
            for step in 0..5 {
                let mut intent: Vec<Pose> =
                    (0..3).map(|f| clip.pose(step * 3 + f).clone()).collect();
                let mut conf = vec![1.0f32; body.joints.len()];
                c.corrupt(1, &body, &mut intent, &mut conf);
                trace.extend_from_slice(&conf);
                for p in &intent {
                    trace.extend(p.rotations.iter().flat_map(|q| q.0));
                }
            }
            trace
        };
        assert_eq!(run(23), run(23));
        assert_ne!(run(23), run(29));
    }

    #[test]
    fn successive_episodes_of_one_environment_see_different_noise() {
        let body = body();
        let clip = walk(&body, 1, 0.4);
        let profile = NoiseProfile {
            jitter_rad: 0.1,
            ..NoiseProfile::IDENTITY
        };
        let mut c = Corruption::uniform(profile, &body, 1, 31);
        let episode = |c: &mut Corruption| {
            c.reset(0);
            let mut intent = vec![clip.pose(0).clone()];
            let mut conf = vec![1.0f32; body.joints.len()];
            c.corrupt(0, &body, &mut intent, &mut conf);
            intent[0].rotations.clone()
        };
        let a = episode(&mut c);
        let b = episode(&mut c);
        assert_ne!(a, b);
    }

    #[test]
    fn jitter_moves_a_joint_by_roughly_the_standard_deviation_it_declares() {
        let body = body();
        let clip = walk(&body, 1, 0.4);
        let profile = NoiseProfile {
            jitter_rad: 0.05,
            ..NoiseProfile::IDENTITY
        };
        let mut c = Corruption::uniform(profile, &body, 1, 37);
        let clean = clip.pose(5).clone();
        let mut total = 0.0f32;
        let n = 40;
        for _ in 0..n {
            let mut intent = vec![clean.clone()];
            let mut conf = vec![1.0f32; body.joints.len()];
            c.corrupt(0, &body, &mut intent, &mut conf);
            let j = body.rig.idx("spine");
            total += crate::reward::rotation_error(clean.rotations[j], intent[0].rotations[j]);
        }
        let mean = total / n as f32;
        // Three components at 0.05 rad each: the mean magnitude of the offset is a little
        // under 0.08 rad. Wide bounds on purpose — this checks the scale, not the
        // distribution.
        assert!(mean > 0.02 && mean < 0.2, "{mean}");
        assert!(length(profile.bias_rad) == 0.0);
    }

    #[test]
    fn a_position_profile_is_refused_by_name() {
        let err = NoiseProfile::from_toml("vision/hand_profile.toml", POSITION_TOML)
            .expect_err("a position profile is not readable here");
        let msg = err.to_string();
        // The three things a reader of the message needs: which file, what it declares, and
        // what this consumer wanted instead.
        assert!(msg.contains("vision/hand_profile.toml"), "{msg}");
        assert!(
            msg.contains("\"position\"") && msg.contains("\"metres\""),
            "{msg}"
        );
        assert!(
            msg.contains("rotation") && msg.contains("\"radians\""),
            "{msg}"
        );
        // And the per-joint reader refuses it on the same rule, not only the defaults one.
        let rig = Rig::canonical();
        let err =
            NoiseProfile::per_joint_from_toml("vision/hand_profile.toml", POSITION_TOML, &rig)
                .expect_err("refused");
        assert!(err.to_string().contains("vision/hand_profile.toml"));
    }

    #[test]
    fn a_file_with_no_kind_is_refused_as_the_position_profile_the_format_says_it_is() {
        let err = NoiseProfile::from_toml("old_profile.toml", NO_KIND_TOML).expect_err("refused");
        let msg = err.to_string();
        assert!(msg.contains("old_profile.toml"), "{msg}");
        assert!(msg.contains("position"), "{msg}");
        // Stated in the message, because omission is the one case where the file does not say
        // the thing it is being refused for.
        assert!(msg.contains("omitting `kind`"), "{msg}");
    }

    #[test]
    fn a_declared_pair_that_disagrees_or_is_unknown_is_refused_rather_than_coerced() {
        let header = "format = \"mocap-noise-profile\"\nformat_version = 1\ntopology = \"x\"\n";
        // Rotation numbers under a metres label: the file contradicts itself, so neither the
        // kind nor the unit is believed.
        let msg = NoiseProfile::from_toml(
            "mixed.toml",
            &format!("{header}kind = \"rotation\"\nunits = \"metres\"\n"),
        )
        .expect_err("refused")
        .to_string();
        assert!(msg.contains("mixed.toml"), "{msg}");
        assert!(msg.contains("disagree"), "{msg}");
        assert!(
            msg.contains("\"rotation\"") && msg.contains("\"metres\""),
            "{msg}"
        );
        // A rotation profile that omits `units` is this same refusal, because absent means
        // metres: it cannot become a rotation profile by omission.
        let msg = NoiseProfile::from_toml("terse.toml", &format!("{header}kind = \"rotation\"\n"))
            .expect_err("refused")
            .to_string();
        assert!(msg.contains("disagree"), "{msg}");
        // Unknown *values* of either field are refused; unknown *fields* are still ignored.
        assert!(
            NoiseProfile::from_toml("u.toml", &format!("{header}units = \"furlongs\"\n"))
                .expect_err("refused")
                .to_string()
                .contains("unknown units")
        );
        assert!(
            NoiseProfile::from_toml(
                "k.toml",
                &format!("{header}kind = \"torque\"\nunits = \"radians\"\n")
            )
            .expect_err("refused")
            .to_string()
            .contains("unknown kind")
        );
        assert!(
            NoiseProfile::from_toml(
                "f.toml",
                &format!("{header}kind = \"rotation\"\nunits = \"radians\"\nfuture_field = 3\n")
            )
            .is_ok()
        );
    }

    /// The unit pinned by arithmetic rather than by a field name: `bias = [0, 0.1, 0]` in the
    /// file has to come out as a rotation of **0.1 rad about +y**, whose quaternion is
    /// `[0, sin(0.05), 0, cos(0.05)]`. If the number were read as anything else — metres, or
    /// degrees — the components below would not match.
    #[test]
    fn a_bias_of_a_tenth_in_the_file_rotates_the_target_by_a_tenth_of_a_radian() {
        let body = body();
        let j = body.rig.idx("spine");
        let text = r#"
format = "mocap-noise-profile"
format_version = 1
topology = "canonical55"
kind = "rotation"
units = "radians"

[[joints]]
name = "spine"
bias = [0.0, 0.1, 0.0]
"#;
        let mut c = Corruption::from_toml("rotation.toml", text, &body, 1, 3).expect("reads");
        assert_eq!(c.profiles()[j].bias_rad, [0.0, 0.1, 0.0]);
        let mut intent = vec![Pose::rest(body.rig.len(), [0.0, 0.0, 0.0])];
        let mut conf = vec![1.0f32; body.joints.len()];
        c.corrupt(0, &body, &mut intent, &mut conf);
        // Hand-computed: half-angle 0.05 rad, so (x, y, z, w) = (0, 0.049979169, 0, 0.99875026).
        let q = intent[0].rotations[j];
        let want = [0.0, 0.049_979_17, 0.0, 0.998_750_26];
        for (k, (got, want)) in q.0.iter().zip(want).enumerate() {
            assert!((got - want).abs() < 1e-6, "component {k}: {got} vs {want}");
        }
        // The same statement read back the other way: the angle is 0.1 rad, 5.73 degrees.
        let angle = length(q.to_rotation_vector());
        assert!((angle - 0.1).abs() < 1e-6, "{angle}");
        assert!((angle.to_degrees() - 5.729_578).abs() < 1e-4);
        // Every other joint is untouched, so the bias landed on the joint the file named.
        let other = body.rig.idx("hand_l");
        assert_eq!(
            intent[0].rotations[other],
            Pose::rest(1, [0.0; 3]).rotations[0]
        );
    }
}
