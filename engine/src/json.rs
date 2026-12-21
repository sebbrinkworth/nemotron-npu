//! Pure-Rust, zero-dependency JSON parser and serializer.
//! Objects preserve key insertion order.

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn object() -> Self {
        JsonValue::Object(Vec::new())
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        if let JsonValue::Object(m) = self {
            for (k, v) in m {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut JsonValue> {
        if let JsonValue::Object(m) = self {
            for (k, v) in m {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            JsonValue::String(s) => s.trim().parse().ok(),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(n) if n.is_finite() => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, JsonValue)]> {
        match self {
            JsonValue::Object(o) => Some(o),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, JsonValue::Null)
    }

    pub fn is_object(&self) -> bool {
        matches!(self, JsonValue::Object(_))
    }

    pub fn is_array(&self) -> bool {
        matches!(self, JsonValue::Array(_))
    }

    pub fn is_sequence(&self) -> bool {
        matches!(self, JsonValue::Array(_))
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    /// Compact serialization; if `sort_keys` is true object keys are sorted
    /// recursively (Python `json.dumps(..., sort_keys=True)` compatible when
    /// combined with `ensure_ascii`).
    pub fn to_json_string_with(&self, sort_keys: bool, ensure_ascii: bool) -> String {
        let mut out = String::new();
        self.write_json_opts(&mut out, sort_keys, ensure_ascii);
        out
    }

    pub fn write_json(&self, out: &mut String) {
        self.write_json_opts(out, false, false);
    }

    fn write_json_opts(&self, out: &mut String, sort_keys: bool, ensure_ascii: bool) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Number(n) => write_number(*n, out),
            JsonValue::String(s) => write_json_string_opt(s, out, ensure_ascii),
            JsonValue::Array(a) => {
                out.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_json_opts(out, sort_keys, ensure_ascii);
                }
                out.push(']');
            }
            JsonValue::Object(o) => {
                out.push('{');
                let mut idx: Vec<usize> = (0..o.len()).collect();
                if sort_keys {
                    idx.sort_by(|&a, &b| o[a].0.cmp(&o[b].0));
                }
                for (j, &i) in idx.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    write_json_string_opt(&o[i].0, out, ensure_ascii);
                    out.push(':');
                    o[i].1.write_json_opts(out, sort_keys, ensure_ascii);
                }
                out.push('}');
            }
        }
    }
}

fn write_number(n: f64, out: &mut String) {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 9.0e15 {
        let _ = write!(out, "{}", n as i64);
    } else if n.is_finite() {
        let _ = write!(out, "{}", n);
    } else {
        out.push_str("null");
    }
}

pub fn write_json_string(s: &str, out: &mut String) {
    write_json_string_opt(s, out, false);
}

pub fn write_json_string_opt(s: &str, out: &mut String, ensure_ascii: bool) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if ensure_ascii && (c as u32) > 0x7f => {
                let u = c as u32;
                if u <= 0xffff {
                    let _ = write!(out, "\\u{:04x}", u);
                } else {
                    let v = u - 0x10000;
                    let hi = 0xd800 + (v >> 10);
                    let lo = 0xdc00 + (v & 0x3ff);
                    let _ = write!(out, "\\u{:04x}\\u{:04x}", hi, lo);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    write_json_string(s, &mut out);
    out
}

pub fn parse(input: &[u8]) -> Result<JsonValue, String> {
    let mut p = Parser { d: input, i: 0 };
    p.skip_ws();
    let v = p.value()?;
    p.skip_ws();
    if p.i != p.d.len() {
        return Err(format!("trailing bytes at {}", p.i));
    }
    Ok(v)
}

pub fn parse_str(input: &str) -> Result<JsonValue, String> {
    parse(input.as_bytes())
}

struct Parser<'a> {
    d: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.d.len() {
            match self.d[self.i] {
                b' ' | b'\t' | b'\n' | b'\r' => self.i += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.d.get(self.i).copied()
    }

    fn bump(&mut self) -> Result<u8, String> {
        let b = *self.d.get(self.i).ok_or_else(|| "unexpected eof".to_string())?;
        self.i += 1;
        Ok(b)
    }

    fn value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek().ok_or_else(|| "eof in value".to_string())? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => Ok(JsonValue::String(self.string()?)),
            b't' => {
                self.lit(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            b'f' => {
                self.lit(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            b'n' => {
                self.lit(b"null")?;
                Ok(JsonValue::Null)
            }
            b'-' | b'0'..=b'9' => self.number(),
            c => Err(format!("unexpected byte {} at {}", c, self.i)),
        }
    }

    fn lit(&mut self, s: &[u8]) -> Result<(), String> {
        if self.d.len() >= self.i + s.len() && &self.d[self.i..self.i + s.len()] == s {
            self.i += s.len();
            Ok(())
        } else {
            Err(format!("bad literal at {}", self.i))
        }
    }

    fn number(&mut self) -> Result<JsonValue, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.i += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.d[start..self.i]).map_err(|e| e.to_string())?;
        let n: f64 = s.parse().map_err(|_| format!("bad number {}", s))?;
        Ok(JsonValue::Number(n))
    }

    fn string(&mut self) -> Result<String, String> {
        if self.bump()? != b'"' {
            return Err("expected quote".into());
        }
        let mut out = String::new();
        let mut chunk_start = self.i;
        loop {
            let b = self.bump()?;
            if b == b'"' {
                if self.i - 1 > chunk_start {
                    let s = std::str::from_utf8(&self.d[chunk_start..self.i - 1])
                        .map_err(|e| e.to_string())?;
                    out.push_str(s);
                }
                return Ok(out);
            }
            if b == b'\\' {
                if self.i - 1 > chunk_start {
                    let s = std::str::from_utf8(&self.d[chunk_start..self.i - 1])
                        .map_err(|e| e.to_string())?;
                    out.push_str(s);
                }
                let e = self.bump()?;
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let cp = self.hex4()?;
                        if (0xD800..0xDC00).contains(&cp) {
                            if self.bump()? != b'\\' || self.bump()? != b'u' {
                                return Err("bad surrogate".into());
                            }
                            let lo = self.hex4()?;
                            if !(0xDC00..0xE000).contains(&lo) {
                                return Err("bad low surrogate".into());
                            }
                            let c = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            out.push(char::from_u32(c).ok_or("bad codepoint")?);
                        } else if (0xDC00..0xE000).contains(&cp) {
                            return Err("lone low surrogate".into());
                        } else {
                            out.push(char::from_u32(cp).ok_or("bad codepoint")?);
                        }
                    }
                    _ => return Err(format!("bad escape at {}", self.i)),
                }
                chunk_start = self.i;
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..4 {
            let b = self.bump()?;
            let n = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err("bad hex".into()),
            };
            v = v * 16 + n;
        }
        Ok(v)
    }

    fn array(&mut self) -> Result<JsonValue, String> {
        self.bump()?;
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.value()?);
            self.skip_ws();
            match self.bump()? {
                b',' => continue,
                b']' => break,
                _ => return Err(format!("bad array at {}", self.i)),
            }
        }
        Ok(JsonValue::Array(arr))
    }

    fn object(&mut self) -> Result<JsonValue, String> {
        self.bump()?;
        let mut obj = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JsonValue::Object(obj));
        }
        loop {
            self.skip_ws();
            let k = self.string()?;
            self.skip_ws();
            if self.bump()? != b':' {
                return Err("expected colon".into());
            }
            let v = self.value()?;
            obj.push((k, v));
            self.skip_ws();
            match self.bump()? {
                b',' => continue,
                b'}' => break,
                _ => return Err(format!("bad object at {}", self.i)),
            }
        }
        Ok(JsonValue::Object(obj))
    }
}
