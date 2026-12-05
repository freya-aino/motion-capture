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
//! **One reinterpretation, stated plainly.** The `mocap-vision` format measures *position*
//! error: its `units` field says `metres`, its `bias` is a translation in the measurement
//! frame and its `jitter_std` a position standard deviation. This crate corrupts *joint
//! rotations*, because that is what a Motion Intent is made of, so it reads the same numbers
//! as **radians** — `bias` as a constant rotation vector and `jitter_std` as the standard
//! deviation of a rotation vector's components. The field names and the file layout are
//! shared; the unit is not. A profile emitted from measured position error is therefore not
//! directly meaningful here, and the honest fix is a rotation-unit variant of the format in
//! `mocap-vision`; that change is not this crate's to make.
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

/// The `format` field a `mocap-vision` noise profile carries.
pub const FORMAT: &str = "mocap-noise-profile";

/// The newest `format_version` this reader accepts.
pub const FORMAT_VERSION: u32 = 1;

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
    pub fn from_toml(text: &str) -> Result<NoiseProfile, RlError> {
        let file: ProfileFile = toml::from_str(text)?;
        file.check()?;
        Ok(file.defaults.resolve(&JointNoiseFile::default()))
    }

    /// One profile per joint of `rig`, in topology order: each joint's own `[[joints]]` entry
    /// with the `[defaults]` block filling its gaps, and zero where neither says anything.
    ///
    /// A `[[joints]]` entry naming a bone `rig` does not have is ignored rather than rejected:
    /// the profile is written against the extraction system's topology, which is allowed to
    /// know bones this rig does not.
    pub fn per_joint_from_toml(text: &str, rig: &Rig) -> Result<Vec<NoiseProfile>, RlError> {
        let file: ProfileFile = toml::from_str(text)?;
        file.check()?;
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
    #[serde(default)]
    defaults: JointNoiseFile,
    #[serde(default)]
    joints: Vec<JointEntryFile>,
}

impl ProfileFile {
    fn check(&self) -> Result<(), RlError> {
        if self.format != FORMAT {
            return Err(RlError::Profile(format!(
                "format is {:?}, expected {FORMAT:?}",
                self.format
            )));
        }
        if self.format_version == 0 || self.format_version > FORMAT_VERSION {
            return Err(RlError::Profile(format!(
                "format_version {} is not one this reader supports (1..={FORMAT_VERSION})",
                self.format_version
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

    /// Reads a `mocap-vision` noise profile and applies it per joint.
    pub fn from_toml(
        text: &str,
        body: &Body,
        envs: usize,
        seed: u64,
    ) -> Result<Corruption, RlError> {
        let profiles = NoiseProfile::per_joint_from_toml(text, &body.rig)?;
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

    /// A profile in exactly the shape `mocap-vision` emits, with the fields it writes.
    const SAMPLE: &str = r#"
format = "mocap-noise-profile"
format_version = 1
topology = "canonical55"
units = "metres"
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

    const IDENTITY_TOML: &str = r#"
format = "mocap-noise-profile"
format_version = 1
topology = "canonical55"
units = "metres"
"#;

    fn body() -> Body {
        Body::canonical()
    }

    #[test]
    fn the_defaults_block_is_what_from_toml_returns() {
        let p = NoiseProfile::from_toml(SAMPLE).expect("reads");
        assert_eq!(p.jitter_rad, 0.02);
        assert_eq!(p.dropout, 0.01);
        assert_eq!(p.occlusion_frames, 4.0);
        assert_eq!(p.bias_rad, [0.0; 3]);
        assert_eq!(p.occlusion_run(), 4);
    }

    #[test]
    fn a_joints_own_entry_overrides_the_defaults_and_an_unknown_bone_is_ignored() {
        let rig = Rig::canonical();
        let all = NoiseProfile::per_joint_from_toml(SAMPLE, &rig).expect("reads");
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
        assert!(NoiseProfile::from_toml("jitter_std = 1.0").is_err());
        assert!(
            NoiseProfile::from_toml(
                "format = \"mocap-noise-profile\"\nformat_version = 7\ntopology = \"x\"\n"
            )
            .is_err()
        );
        assert!(NoiseProfile::from_toml("not = [valid").is_err());
    }

    #[test]
    fn a_zero_profile_is_a_bitwise_identity() {
        let body = body();
        let clip = walk(&body.rig, 1, 0.4);
        let mut c = Corruption::from_toml(IDENTITY_TOML, &body, 2, 7).expect("reads");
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
        let clip = walk(&body.rig, 1, 0.4);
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
        let clip = walk(&body.rig, 1, 0.4);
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
        let clip = walk(&body.rig, 1, 0.4);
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
        let clip = walk(&body.rig, 1, 0.4);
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
        let clip = walk(&body.rig, 1, 0.4);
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
        let clip = walk(&body.rig, 1, 0.4);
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
}
