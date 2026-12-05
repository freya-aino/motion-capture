//! Typed field access on a [`serde_json::Value`].
//!
//! **Parsing is `serde_json`'s job** — dataset annotation files are large, third-party and
//! varied, which is the last place to run a bespoke parser. This module contains no parsing at
//! all. It turns a missing member or a type mismatch into a [`DataError::Parse`] that names the
//! field path it happened on, so a reader never unwraps, never panics, and never loses the path
//! to the bad value. [`parse`] routes `serde_json`'s own error — which carries the line and
//! column — into the same error type.
//!
//! `serde_json` is compiled without the `unbounded_depth` feature, so its deserializer enforces
//! a recursion limit (128) by default: deeply nested input is rejected as an error rather than
//! overflowing the stack. That is the protection a reader of untrusted files needs, and it is
//! asserted by a test here rather than taken on trust.
//!
//! No `serde_json` type appears in this crate's public API: readers take `&str` and return their
//! own typed records, so a caller never needs the dependency.

use crate::DataError;
use serde_json::Value;

/// Parse a whole document. `what` names the file in the error, which also carries
/// `serde_json`'s line and column.
pub(crate) fn parse(text: &str, what: &str) -> Result<Value, DataError> {
    serde_json::from_str(text).map_err(|e| DataError::Parse {
        what: what.into(),
        msg: e.to_string(),
    })
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn err(what: &str, msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: what.into(),
        msg: msg.into(),
    }
}

fn wrong_type(what: &str, wanted: &str, got: &Value) -> DataError {
    err(what, format!("expected {wanted}, got {}", type_name(got)))
}

/// Accessors that fail with the field path instead of returning `None`.
pub(crate) trait JsonField {
    /// An object member that must be present.
    fn field(&self, what: &str, key: &str) -> Result<&Value, DataError>;
    fn arr(&self, what: &str) -> Result<&[Value], DataError>;
    fn text(&self, what: &str) -> Result<&str, DataError>;
    /// A number that is exactly an integer (every COCO id is).
    fn int(&self, what: &str) -> Result<i64, DataError>;
    fn num(&self, what: &str) -> Result<f32, DataError>;
    /// A flag written either as a JSON boolean or, as COCO does for `iscrowd`, as 0/1.
    fn flag(&self, what: &str) -> Result<bool, DataError>;
    /// An array of numbers, e.g. a `bbox` or a flat keypoint list. The failing element's index
    /// is part of the path.
    fn nums(&self, what: &str) -> Result<Vec<f32>, DataError>;
}

impl JsonField for Value {
    fn field(&self, what: &str, key: &str) -> Result<&Value, DataError> {
        match self {
            Value::Object(map) => map
                .get(key)
                .ok_or_else(|| err(what, format!("missing field `{key}`"))),
            other => Err(wrong_type(what, "an object", other)),
        }
    }

    fn arr(&self, what: &str) -> Result<&[Value], DataError> {
        self.as_array()
            .map(Vec::as_slice)
            .ok_or_else(|| wrong_type(what, "an array", self))
    }

    fn text(&self, what: &str) -> Result<&str, DataError> {
        self.as_str()
            .ok_or_else(|| wrong_type(what, "a string", self))
    }

    fn int(&self, what: &str) -> Result<i64, DataError> {
        let Value::Number(n) = self else {
            return Err(wrong_type(what, "a number", self));
        };
        // An id written as `1.0` is still an integer; `1.5` is not.
        n.as_i64()
            .or_else(|| {
                n.as_f64()
                    .filter(|f| f.is_finite() && f.fract() == 0.0)
                    .map(|f| f as i64)
            })
            .ok_or_else(|| err(what, format!("expected an integer, got {n}")))
    }

    fn num(&self, what: &str) -> Result<f32, DataError> {
        self.as_f64()
            .map(|v| v as f32)
            .ok_or_else(|| wrong_type(what, "a number", self))
    }

    fn flag(&self, what: &str) -> Result<bool, DataError> {
        match self {
            Value::Bool(b) => Ok(*b),
            Value::Number(n) if n.as_f64() == Some(0.0) => Ok(false),
            Value::Number(n) if n.as_f64() == Some(1.0) => Ok(true),
            other => Err(wrong_type(what, "a flag (true/false/0/1)", other)),
        }
    }

    fn nums(&self, what: &str) -> Result<Vec<f32>, DataError> {
        self.arr(what)?
            .iter()
            .enumerate()
            .map(|(i, v)| v.num(&format!("{what}[{i}]")))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parse_error_names_the_file_and_carries_line_and_column() {
        let e = parse("{\n  \"a\": ,\n}", "COCO annotations").unwrap_err();
        let text = e.to_string();
        assert!(text.contains("COCO annotations"), "{text}");
        assert!(text.contains("line 2"), "{text}");
        assert!(text.contains("column"), "{text}");
    }

    #[test]
    fn accessors_name_the_field_they_failed_on() {
        let v = parse(r#"{"bbox": "nope", "id": 1.5, "n": 3}"#, "ann").unwrap();
        let e = v.field("ann", "bbox").unwrap().nums("bbox").unwrap_err();
        assert!(e.to_string().contains("bbox"), "{e}");
        let e = v.field("ann", "area").unwrap_err();
        assert!(e.to_string().contains("missing field `area`"), "{e}");
        let e = v.field("ann", "id").unwrap().int("id").unwrap_err();
        assert!(e.to_string().contains("integer"), "{e}");
        let e = parse("[1]", "x").unwrap().field("root", "a").unwrap_err();
        assert!(e.to_string().contains("expected an object"), "{e}");
        // The failing element of a number array is identified by index.
        let v = parse(r#"{"bbox": [1, 2, "x", 4]}"#, "ann").unwrap();
        let e = v.field("ann", "bbox").unwrap().nums("bbox").unwrap_err();
        assert!(e.to_string().contains("bbox[2]"), "{e}");
    }

    #[test]
    fn integers_flags_and_numbers_accept_the_forms_annotations_use() {
        let v = parse(
            r#"{"i": 7, "f": 1.0, "x": 1.5, "t": true, "z": 0, "o": 1}"#,
            "a",
        )
        .unwrap();
        assert_eq!(v.field("a", "i").unwrap().int("i").unwrap(), 7);
        assert_eq!(v.field("a", "f").unwrap().int("f").unwrap(), 1);
        assert!(v.field("a", "x").unwrap().int("x").is_err());
        assert!(v.field("a", "t").unwrap().flag("t").unwrap());
        assert!(!v.field("a", "z").unwrap().flag("z").unwrap());
        assert!(v.field("a", "o").unwrap().flag("o").unwrap());
        assert!(v.field("a", "i").unwrap().flag("i").is_err());
        assert_eq!(v.field("a", "x").unwrap().num("x").unwrap(), 1.5);
        assert!(v.field("a", "t").unwrap().num("t").is_err());
        assert!(v.field("a", "i").unwrap().text("i").is_err());
        assert!(v.field("a", "i").unwrap().arr("i").is_err());
    }

    /// Annotation files are untrusted input, so nesting must be an error, not a stack overflow.
    /// `serde_json`'s own recursion limit provides this; the test pins it down.
    #[test]
    fn deep_nesting_is_rejected_instead_of_overflowing_the_stack() {
        let deep = format!("{}{}", "[".repeat(5000), "]".repeat(5000));
        let e = parse(&deep, "ann").unwrap_err();
        assert!(
            e.to_string().contains("recursion limit exceeded"),
            "serde_json must enforce a depth limit, got: {e}"
        );
    }
}
