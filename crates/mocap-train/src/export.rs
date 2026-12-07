//! `mocap export`: the inference artefact an exported model ships as.
//!
//! Layout: `"MEXP"`, version `u8`, header length `u32 LE`, a `key=value` text header, then the
//! opaque inference payload. The header is text because an exported model outlives the build
//! that wrote it and has to be inspectable without this crate; the payload is opaque because
//! its contents are a framework matter.
//!
//! What is here is framework-free: the envelope, the metadata and the validity checks. What is
//! not here, by `mocap-burn`'s SPEC, is the production of the payload — folding multi-branch
//! training blocks into plain convolutions, and the optional f16/int8 quantisation. This side
//! records what was done ([`ExportMeta::fused`], [`ExportMeta::precision`]) and refuses an
//! artefact whose metadata contradicts the mode it claims to serve.

use crate::checkpoint::Checkpoint;

const MAGIC: &[u8; 4] = b"MEXP";
const VERSION: u8 = 1;
const PREFIX: usize = 4 + 1 + 4;

/// Which operating mode the artefact is for ([modes](../../../docs/modes.md)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Transfer,
    Live,
}

/// Numeric format of the payload. Quantisation is `mocap-burn`'s decision per model; this
/// records which one was taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    F32,
    F16,
    Int8,
}

impl Tier {
    fn as_str(self) -> &'static str {
        match self {
            Tier::Transfer => "transfer",
            Tier::Live => "live",
        }
    }

    fn parse(s: &str) -> Option<Tier> {
        match s {
            "transfer" => Some(Tier::Transfer),
            "live" => Some(Tier::Live),
            _ => None,
        }
    }
}

impl Precision {
    /// The name the header and the file name carry, which is also what a caller names in a
    /// message about a precision it could not honour.
    pub fn as_str(self) -> &'static str {
        match self {
            Precision::F32 => "f32",
            Precision::F16 => "f16",
            Precision::Int8 => "int8",
        }
    }

    fn parse(s: &str) -> Option<Precision> {
        match s {
            "f32" => Some(Precision::F32),
            "f16" => Some(Precision::F16),
            "int8" => Some(Precision::Int8),
            _ => None,
        }
    }
}

/// Everything an inference runtime, or a human, needs to know about an exported model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportMeta {
    /// Run or model name this came from.
    pub model: String,
    pub backbone: String,
    pub tier: Tier,
    pub precision: Precision,
    /// Epoch of the checkpoint the weights came from.
    pub epoch: u64,
    /// Fixed inference shape `[N, C, H, W]`.
    pub input: [usize; 4],
    /// Box slots the head emits.
    pub max_boxes: usize,
    /// Box parameterisation of the head output (`center_size` or `raw`).
    pub box_param: String,
    /// Multi-branch training blocks have been folded into plain convolutions.
    pub fused: bool,
    /// Frames of lookahead the model needs. Zero for a strictly causal model, and zero for a
    /// Transfer model, which sees the whole clip and has no frame-wise lookahead to declare.
    pub lookahead: usize,
}

impl ExportMeta {
    /// Conventional file name, e.g. `face-detector.live-int8.mexp`.
    pub fn file_name(&self) -> String {
        format!(
            "{}.{}-{}.mexp",
            self.model,
            self.tier.as_str(),
            self.precision.as_str()
        )
    }

    /// Copies the epoch of the checkpoint the weights were taken from.
    pub fn at_checkpoint(mut self, ck: &Checkpoint) -> ExportMeta {
        self.epoch = ck.epoch;
        self
    }

    fn header(&self) -> String {
        let fields: [(&str, String); 11] = [
            ("model", self.model.clone()),
            ("backbone", self.backbone.clone()),
            ("tier", self.tier.as_str().into()),
            ("precision", self.precision.as_str().into()),
            ("epoch", self.epoch.to_string()),
            ("input_n", self.input[0].to_string()),
            ("input_c", self.input[1].to_string()),
            ("input_h", self.input[2].to_string()),
            ("input_w", self.input[3].to_string()),
            ("max_boxes", self.max_boxes.to_string()),
            ("box_param", self.box_param.clone()),
        ];
        let mut s: String = fields
            .iter()
            .map(|(k, v)| format!("{k}={v}\n"))
            .collect::<Vec<_>>()
            .concat();
        s += &format!("fused={}\nlookahead={}\n", self.fused, self.lookahead);
        s
    }

    fn parse_header(text: &str) -> Result<ExportMeta, ExportError> {
        let bad = |line: &str| ExportError::Header(line.to_string());
        let mut f: std::collections::BTreeMap<&str, &str> = std::collections::BTreeMap::new();
        for line in text.lines().filter(|l| !l.is_empty()) {
            let (k, v) = line.split_once('=').ok_or_else(|| bad(line))?;
            if f.insert(k, v).is_some() {
                return Err(bad(line));
            }
        }
        let take = |k: &str| -> Result<String, ExportError> {
            f.get(k)
                .map(|v| (*v).to_string())
                .ok_or_else(|| ExportError::Header(format!("missing `{k}`")))
        };
        let num = |k: &str| -> Result<usize, ExportError> {
            take(k)?
                .parse()
                .map_err(|_| ExportError::Header(format!("`{k}` is not a number")))
        };
        let meta = ExportMeta {
            model: take("model")?,
            backbone: take("backbone")?,
            tier: Tier::parse(&take("tier")?)
                .ok_or_else(|| ExportError::Header("unknown tier".into()))?,
            precision: Precision::parse(&take("precision")?)
                .ok_or_else(|| ExportError::Header("unknown precision".into()))?,
            epoch: take("epoch")?
                .parse()
                .map_err(|_| ExportError::Header("`epoch` is not a number".into()))?,
            input: [
                num("input_n")?,
                num("input_c")?,
                num("input_h")?,
                num("input_w")?,
            ],
            max_boxes: num("max_boxes")?,
            box_param: take("box_param")?,
            fused: take("fused")? == "true",
            lookahead: num("lookahead")?,
        };
        let known = [
            "model",
            "backbone",
            "tier",
            "precision",
            "epoch",
            "input_n",
            "input_c",
            "input_h",
            "input_w",
            "max_boxes",
            "box_param",
            "fused",
            "lookahead",
        ];
        if let Some(k) = f.keys().find(|k| !known.contains(*k)) {
            return Err(ExportError::Header(format!("unknown field `{k}`")));
        }
        Ok(meta)
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum ExportError {
    #[error("not an export (bad magic or too short)")]
    Invalid,
    #[error("unsupported export version {0}")]
    Version(u8),
    #[error("malformed export header: {0}")]
    Header(String),
    #[error("invalid export: {0}")]
    Validity(String),
}

/// An export envelope: validated metadata plus the inference payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Export {
    pub meta: ExportMeta,
    /// Inference weights, in whatever form the framework reads back.
    pub weights: Vec<u8>,
}

impl Export {
    /// Checks the metadata before anything is written, so an unusable artefact never exists.
    pub fn new(meta: ExportMeta, weights: Vec<u8>) -> Result<Export, ExportError> {
        let e = Export { meta, weights };
        e.validate()?;
        Ok(e)
    }

    /// The checks that do not need a framework.
    pub fn validate(&self) -> Result<(), ExportError> {
        let m = &self.meta;
        let fail = |s: String| Err(ExportError::Validity(s));
        for (what, value) in [
            ("model", &m.model),
            ("backbone", &m.backbone),
            ("box_param", &m.box_param),
        ] {
            if value.is_empty() {
                return fail(format!("`{what}` is empty"));
            }
            if value.contains(['=', '\n', '\r']) {
                return fail(format!("`{what}` contains a header separator"));
            }
        }
        if !["center_size", "raw"].contains(&m.box_param.as_str()) {
            return fail(format!(
                "unknown box parameterisation `{}` (center_size, raw)",
                m.box_param
            ));
        }
        if self.weights.is_empty() {
            return fail("payload is empty; nothing would be exported".into());
        }
        if m.input[0] == 0 || m.input[2] == 0 || m.input[3] == 0 {
            return fail(format!("inference shape {:?} has a zero extent", m.input));
        }
        if m.input[1] != 3 {
            return fail(format!(
                "inference shape {:?} is not 3-channel RGB",
                m.input
            ));
        }
        if m.max_boxes == 0 {
            return fail("a head with no box slots cannot predict anything".into());
        }
        // A Live artefact goes to an engine: the graph must be fixed, so the multi-branch
        // blocks have to be folded first (mocap-burn's SPEC).
        if m.tier == Tier::Live && !m.fused {
            return fail("a Live export must have its multi-branch blocks folded".into());
        }
        // Transfer is non-causal over the whole clip; a frame-wise lookahead is meaningless
        // there, and declaring one usually means the tier is wrong.
        if m.tier == Tier::Transfer && m.lookahead != 0 {
            return fail(format!(
                "a Transfer export declares lookahead {}; it sees the whole clip",
                m.lookahead
            ));
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, ExportError> {
        self.validate()?;
        let header = self.meta.header();
        let mut out = Vec::with_capacity(PREFIX + header.len() + self.weights.len());
        out.extend_from_slice(MAGIC);
        out.push(VERSION);
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&self.weights);
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Export, ExportError> {
        if bytes.len() < PREFIX || &bytes[..4] != MAGIC {
            return Err(ExportError::Invalid);
        }
        if bytes[4] != VERSION {
            return Err(ExportError::Version(bytes[4]));
        }
        let len = u32::from_le_bytes(bytes[5..9].try_into().unwrap()) as usize;
        let end = PREFIX.checked_add(len).ok_or(ExportError::Invalid)?;
        if end > bytes.len() {
            return Err(ExportError::Invalid);
        }
        let text = std::str::from_utf8(&bytes[PREFIX..end])
            .map_err(|_| ExportError::Header("header is not UTF-8".into()))?;
        let e = Export {
            meta: ExportMeta::parse_header(text)?,
            weights: bytes[end..].to_vec(),
        };
        e.validate()?;
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> ExportMeta {
        ExportMeta {
            model: "face-detector".into(),
            backbone: "convnextv2_atto".into(),
            tier: Tier::Transfer,
            precision: Precision::F32,
            epoch: 49,
            input: [1, 3, 224, 224],
            max_boxes: 5,
            box_param: "center_size".into(),
            fused: false,
            lookahead: 0,
        }
    }

    fn live() -> ExportMeta {
        ExportMeta {
            tier: Tier::Live,
            precision: Precision::Int8,
            fused: true,
            lookahead: 2,
            ..meta()
        }
    }

    #[test]
    fn the_envelope_round_trips() {
        let e = Export::new(meta(), vec![7, 8, 9]).unwrap();
        assert_eq!(Export::decode(&e.encode().unwrap()).unwrap(), e);
        let l = Export::new(live(), vec![1]).unwrap();
        assert_eq!(Export::decode(&l.encode().unwrap()).unwrap(), l);
    }

    #[test]
    fn the_file_name_states_tier_and_precision() {
        assert_eq!(meta().file_name(), "face-detector.transfer-f32.mexp");
        assert_eq!(live().file_name(), "face-detector.live-int8.mexp");
    }

    #[test]
    fn the_epoch_comes_from_the_checkpoint_it_was_exported_from() {
        let ck = Checkpoint {
            epoch: 12,
            best_val_loss: 0.1,
            state: vec![1],
        };
        assert_eq!(meta().at_checkpoint(&ck).epoch, 12);
    }

    #[test]
    fn garbage_and_future_versions_are_rejected() {
        assert_eq!(Export::decode(b"nope"), Err(ExportError::Invalid));
        let mut b = Export::new(meta(), vec![1]).unwrap().encode().unwrap();
        b[4] = 9;
        assert_eq!(Export::decode(&b), Err(ExportError::Version(9)));
    }

    #[test]
    fn a_truncated_envelope_is_rejected() {
        let full = Export::new(meta(), vec![1, 2, 3])
            .unwrap()
            .encode()
            .unwrap();
        for cut in [PREFIX + 1, full.len() - 20] {
            assert!(Export::decode(&full[..cut]).is_err(), "{cut}");
        }
    }

    #[test]
    fn an_empty_payload_is_refused() {
        let r = Export::new(meta(), Vec::new());
        assert!(matches!(r, Err(ExportError::Validity(_))), "{r:?}");
    }

    #[test]
    fn a_shape_that_cannot_be_an_rgb_batch_is_refused() {
        for input in [[1, 3, 0, 224], [0, 3, 224, 224], [1, 1, 224, 224]] {
            let r = Export::new(ExportMeta { input, ..meta() }, vec![1]);
            assert!(matches!(r, Err(ExportError::Validity(_))), "{input:?}");
        }
    }

    #[test]
    fn an_unfused_live_export_is_refused() {
        let r = Export::new(
            ExportMeta {
                fused: false,
                ..live()
            },
            vec![1],
        );
        assert!(matches!(r, Err(ExportError::Validity(_))), "{r:?}");
    }

    #[test]
    fn a_transfer_export_may_not_declare_lookahead() {
        let r = Export::new(
            ExportMeta {
                lookahead: 2,
                ..meta()
            },
            vec![1],
        );
        assert!(matches!(r, Err(ExportError::Validity(_))), "{r:?}");
    }

    #[test]
    fn empty_or_unknown_metadata_is_refused() {
        for m in [
            ExportMeta {
                model: String::new(),
                ..meta()
            },
            ExportMeta {
                model: "a=b".into(),
                ..meta()
            },
            ExportMeta {
                box_param: "sigmoid".into(),
                ..meta()
            },
            ExportMeta {
                max_boxes: 0,
                ..meta()
            },
        ] {
            assert!(
                matches!(
                    Export::new(m.clone(), vec![1]),
                    Err(ExportError::Validity(_))
                ),
                "{m:?}"
            );
        }
    }

    #[test]
    fn a_header_with_an_unknown_or_missing_field_is_rejected() {
        let e = Export::new(meta(), vec![1]).unwrap();
        let bytes = e.encode().unwrap();
        let text = std::str::from_utf8(&bytes[PREFIX..PREFIX + e.meta.header().len()]).unwrap();

        for broken in [
            text.replace("epoch=49\n", ""),
            format!("{text}colour=blue\n"),
            text.replace("tier=transfer", "tier=sideways"),
            text.replace("input_h=224", "input_h=big"),
            text.replace("max_boxes=5\n", "max_boxes=5\nmax_boxes=6\n"),
        ] {
            assert!(ExportMeta::parse_header(&broken).is_err(), "{broken:?}");
        }
    }
}
