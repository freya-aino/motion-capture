//! A small, dependency-free JSON reader for dataset annotation files.
//!
//! COCO, COCO-WholeBody and MPII annotations are JSON. The crate deliberately has no JSON
//! dependency (see the crate docs on staying framework- and dependency-light), so this module
//! provides exactly what a reader needs: a parsed [`Json`] tree and accessors that fail with a
//! [`DataError::Parse`] carrying the field path instead of panicking.
//!
//! It is a strict RFC 8259 reader — no comments, no trailing commas, no NaN — with a nesting
//! limit so that adversarial input errors instead of overflowing the stack. Numbers are `f64`,
//! which represents every integer id COCO uses exactly.

use crate::DataError;
use std::collections::BTreeMap;

/// Maximum nesting depth; real annotation files nest about six deep.
const MAX_DEPTH: usize = 128;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

fn err(what: &str, msg: impl Into<String>) -> DataError {
    DataError::Parse {
        what: what.into(),
        msg: msg.into(),
    }
}

impl Json {
    /// Parse a whole document. Trailing non-whitespace is an error.
    pub fn parse(text: &str) -> Result<Json, DataError> {
        let mut p = Parser {
            b: text.as_bytes(),
            i: 0,
            depth: 0,
        };
        p.skip_ws();
        let v = p.value()?;
        p.skip_ws();
        if p.i != p.b.len() {
            return Err(p.fail("trailing data after the top-level value"));
        }
        Ok(v)
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Json::Null => "null",
            Json::Bool(_) => "bool",
            Json::Num(_) => "number",
            Json::Str(_) => "string",
            Json::Arr(_) => "array",
            Json::Obj(_) => "object",
        }
    }

    /// An object member, or `None` for a missing member or a non-object.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(key),
            _ => None,
        }
    }

    /// An object member that must be present. `what` names the enclosing value in the error.
    pub fn field(&self, what: &str, key: &str) -> Result<&Json, DataError> {
        match self {
            Json::Obj(m) => m
                .get(key)
                .ok_or_else(|| err(what, format!("missing field `{key}`"))),
            other => Err(err(
                what,
                format!("expected an object, got {}", other.type_name()),
            )),
        }
    }

    pub fn as_array(&self, what: &str) -> Result<&[Json], DataError> {
        match self {
            Json::Arr(v) => Ok(v),
            other => Err(err(
                what,
                format!("expected an array, got {}", other.type_name()),
            )),
        }
    }

    pub fn as_object(&self, what: &str) -> Result<&BTreeMap<String, Json>, DataError> {
        match self {
            Json::Obj(m) => Ok(m),
            other => Err(err(
                what,
                format!("expected an object, got {}", other.type_name()),
            )),
        }
    }

    pub fn as_str(&self, what: &str) -> Result<&str, DataError> {
        match self {
            Json::Str(s) => Ok(s),
            other => Err(err(
                what,
                format!("expected a string, got {}", other.type_name()),
            )),
        }
    }

    pub fn as_f64(&self, what: &str) -> Result<f64, DataError> {
        match self {
            Json::Num(n) => Ok(*n),
            other => Err(err(
                what,
                format!("expected a number, got {}", other.type_name()),
            )),
        }
    }

    pub fn as_f32(&self, what: &str) -> Result<f32, DataError> {
        Ok(self.as_f64(what)? as f32)
    }

    /// A number that is exactly an integer (every COCO id is).
    pub fn as_i64(&self, what: &str) -> Result<i64, DataError> {
        let n = self.as_f64(what)?;
        if n.fract() != 0.0 || !n.is_finite() || n.abs() > 9.007_199_254_740_992e15 {
            return Err(err(what, format!("expected an integer, got {n}")));
        }
        Ok(n as i64)
    }

    /// A flag written either as a JSON boolean or, as COCO does for `iscrowd`, as 0/1.
    pub fn as_flag(&self, what: &str) -> Result<bool, DataError> {
        match self {
            Json::Bool(b) => Ok(*b),
            Json::Num(n) if *n == 0.0 => Ok(false),
            Json::Num(n) if *n == 1.0 => Ok(true),
            other => Err(err(
                what,
                format!(
                    "expected a flag (true/false/0/1), got {}",
                    other.type_name()
                ),
            )),
        }
    }

    /// An array of numbers, e.g. a `bbox` or a flat keypoint list.
    pub fn as_f32_array(&self, what: &str) -> Result<Vec<f32>, DataError> {
        self.as_array(what)?
            .iter()
            .enumerate()
            .map(|(i, v)| v.as_f32(&format!("{what}[{i}]")))
            .collect()
    }
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
    depth: usize,
}

impl Parser<'_> {
    fn fail(&self, msg: impl Into<String>) -> DataError {
        err(&format!("JSON at byte {}", self.i), msg)
    }

    fn skip_ws(&mut self) {
        while matches!(self.b.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn peek(&self) -> Result<u8, DataError> {
        self.b
            .get(self.i)
            .copied()
            .ok_or_else(|| self.fail("unexpected end of input"))
    }

    fn literal(&mut self, word: &str, value: Json) -> Result<Json, DataError> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(value)
        } else {
            Err(self.fail(format!("expected `{word}`")))
        }
    }

    fn value(&mut self) -> Result<Json, DataError> {
        if self.depth >= MAX_DEPTH {
            return Err(self.fail(format!("nested deeper than {MAX_DEPTH}")));
        }
        match self.peek()? {
            b'n' => self.literal("null", Json::Null),
            b't' => self.literal("true", Json::Bool(true)),
            b'f' => self.literal("false", Json::Bool(false)),
            b'"' => Ok(Json::Str(self.string()?)),
            b'[' => self.array(),
            b'{' => self.object(),
            b'-' | b'0'..=b'9' => self.number(),
            c => Err(self.fail(format!("unexpected byte `{}`", c as char))),
        }
    }

    fn array(&mut self) -> Result<Json, DataError> {
        self.i += 1; // '['
        self.depth += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek()? == b']' {
            self.i += 1;
            self.depth -= 1;
            return Ok(Json::Arr(out));
        }
        loop {
            self.skip_ws();
            out.push(self.value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Json::Arr(out));
                }
                c => return Err(self.fail(format!("expected `,` or `]`, got `{}`", c as char))),
            }
        }
    }

    fn object(&mut self) -> Result<Json, DataError> {
        self.i += 1; // '{'
        self.depth += 1;
        let mut out = BTreeMap::new();
        self.skip_ws();
        if self.peek()? == b'}' {
            self.i += 1;
            self.depth -= 1;
            return Ok(Json::Obj(out));
        }
        loop {
            self.skip_ws();
            if self.peek()? != b'"' {
                return Err(self.fail("expected a quoted member name"));
            }
            let key = self.string()?;
            self.skip_ws();
            if self.peek()? != b':' {
                return Err(self.fail("expected `:` after a member name"));
            }
            self.i += 1;
            self.skip_ws();
            let value = self.value()?;
            out.insert(key, value);
            self.skip_ws();
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    self.depth -= 1;
                    return Ok(Json::Obj(out));
                }
                c => return Err(self.fail(format!("expected `,` or `}}`, got `{}`", c as char))),
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, DataError> {
        let end = self.i + 4;
        let s = self
            .b
            .get(self.i..end)
            .ok_or_else(|| self.fail("truncated `\\u` escape"))?;
        let s = std::str::from_utf8(s).map_err(|_| self.fail("invalid `\\u` escape"))?;
        let v = u32::from_str_radix(s, 16).map_err(|_| self.fail("invalid `\\u` escape"))?;
        self.i = end;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, DataError> {
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            match self.peek()? {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.i += 1;
                    let e = self.peek()?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            // A surrogate pair is two escapes; a lone surrogate is an error.
                            let ch = if (0xd800..0xdc00).contains(&hi) {
                                if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return Err(self.fail("lone high surrogate"));
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xdc00..0xe000).contains(&lo) {
                                    return Err(self.fail("expected a low surrogate"));
                                }
                                0x1_0000 + ((hi - 0xd800) << 10) + (lo - 0xdc00)
                            } else {
                                hi
                            };
                            out.push(
                                char::from_u32(ch)
                                    .ok_or_else(|| self.fail("escape is not a character"))?,
                            );
                        }
                        c => {
                            return Err(self.fail(format!("unknown escape `\\{}`", c as char)));
                        }
                    }
                }
                c if c < 0x20 => return Err(self.fail("unescaped control character in a string")),
                _ => {
                    // Copy one whole UTF-8 character.
                    let start = self.i;
                    let len = utf8_len(self.b[self.i]);
                    let bytes = self
                        .b
                        .get(start..start + len)
                        .ok_or_else(|| self.fail("truncated UTF-8 sequence"))?;
                    let s = std::str::from_utf8(bytes)
                        .map_err(|_| self.fail("invalid UTF-8 in a string"))?;
                    out.push_str(s);
                    self.i += len;
                }
            }
        }
    }

    fn number(&mut self) -> Result<Json, DataError> {
        let start = self.i;
        if self.peek()? == b'-' {
            self.i += 1;
        }
        let int_start = self.i;
        while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
            self.i += 1;
        }
        if self.i == int_start {
            return Err(self.fail("expected a digit"));
        }
        if self.i - int_start > 1 && self.b[int_start] == b'0' {
            return Err(self.fail("number has a leading zero"));
        }
        if self.b.get(self.i) == Some(&b'.') {
            self.i += 1;
            let frac_start = self.i;
            while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                self.i += 1;
            }
            if self.i == frac_start {
                return Err(self.fail("expected a digit after `.`"));
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            let exp_start = self.i;
            while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                self.i += 1;
            }
            if self.i == exp_start {
                return Err(self.fail("expected a digit in the exponent"));
            }
        }
        let text = std::str::from_utf8(&self.b[start..self.i]).unwrap_or("");
        let n: f64 = text.parse().map_err(|_| self.fail("invalid number"))?;
        if !n.is_finite() {
            return Err(self.fail("number is out of range"));
        }
        Ok(Json::Num(n))
    }
}

fn utf8_len(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_shapes_coco_uses() {
        let v = Json::parse(
            r#"{"images":[{"id":1,"file_name":"a.jpg","width":640,"height":480}],
                "annotations":[{"image_id":1,"bbox":[1.5,2,3,4],"iscrowd":0,"ok":true,"x":null}],
                "e":[],"o":{},"neg":-1.25e2}"#,
        )
        .unwrap();
        let img = &v
            .field("root", "images")
            .unwrap()
            .as_array("images")
            .unwrap()[0];
        assert_eq!(img.field("image", "id").unwrap().as_i64("id").unwrap(), 1);
        assert_eq!(
            img.field("image", "file_name")
                .unwrap()
                .as_str("file_name")
                .unwrap(),
            "a.jpg"
        );
        let ann = &v
            .field("root", "annotations")
            .unwrap()
            .as_array("annotations")
            .unwrap()[0];
        assert_eq!(
            ann.field("ann", "bbox")
                .unwrap()
                .as_f32_array("bbox")
                .unwrap(),
            vec![1.5, 2.0, 3.0, 4.0]
        );
        assert!(!ann.field("ann", "iscrowd").unwrap().as_flag("c").unwrap());
        assert!(ann.field("ann", "ok").unwrap().as_flag("ok").unwrap());
        assert_eq!(ann.get("x"), Some(&Json::Null));
        assert_eq!(v.get("neg").unwrap().as_f64("neg").unwrap(), -125.0);
        assert!(v.get("e").unwrap().as_array("e").unwrap().is_empty());
    }

    #[test]
    fn decodes_string_escapes_and_surrogate_pairs() {
        let v = Json::parse(r#""a\"b\\c\n\u00e9\ud83d\ude00\u0041""#).unwrap();
        assert_eq!(v.as_str("s").unwrap(), "a\"b\\c\né😀A");
        // Non-ASCII that is not escaped survives too.
        assert_eq!(
            Json::parse("\"héllo wörld\"").unwrap().as_str("s").unwrap(),
            "héllo wörld"
        );
    }

    #[test]
    fn malformed_documents_error_rather_than_panic() {
        for bad in [
            "",
            "{",
            "}",
            "[1,]",
            "[1 2]",
            "{\"a\" 1}",
            "{a:1}",
            "{\"a\":}",
            "nul",
            "truthy",
            "01",
            "-",
            "1.",
            "1e",
            "1e+",
            ".5",
            "\"unterminated",
            "\"\\q\"",
            "\"\\u00\"",
            "\"\\ud800\"",
            "\"\\ud800\\u0041\"",
            "\"raw\nnewline\"",
            "{} trailing",
            "NaN",
            "Infinity",
            "1e999",
        ] {
            assert!(
                Json::parse(bad).is_err(),
                "{bad:?} should not parse, got {:?}",
                Json::parse(bad)
            );
        }
    }

    #[test]
    fn deep_nesting_is_rejected_instead_of_overflowing_the_stack() {
        let deep = format!("{}{}", "[".repeat(5000), "]".repeat(5000));
        let e = Json::parse(&deep).unwrap_err();
        assert!(e.to_string().contains("nested deeper"), "{e}");
    }

    #[test]
    fn accessors_name_the_field_they_failed_on() {
        let v = Json::parse(r#"{"bbox":"nope"}"#).unwrap();
        let e = v
            .field("ann", "bbox")
            .unwrap()
            .as_f32_array("bbox")
            .unwrap_err();
        assert!(e.to_string().contains("bbox"), "{e}");
        let e = v.field("ann", "area").unwrap_err();
        assert!(e.to_string().contains("area"), "{e}");
        let e = Json::parse("[1]").unwrap().field("root", "a").unwrap_err();
        assert!(e.to_string().contains("expected an object"), "{e}");
        let e = Json::parse("1.5").unwrap().as_i64("id").unwrap_err();
        assert!(e.to_string().contains("integer"), "{e}");
    }
}
