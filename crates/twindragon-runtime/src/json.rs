// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Minimal zero-dependency JSON parser for HuggingFace config.json, safetensors headers, and tokenizer.json.

use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(HashMap<String, Json>),
}

impl Json {
    pub fn as_obj(&self) -> Option<&HashMap<String, Json>> {
        match self {
            Json::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|n| n as usize)
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&Json> {
        self.as_obj()?.get(key)
    }

    /// Serialize this `Json` tree back into compact valid JSON.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => {
                if !n.is_finite() {
                    out.push_str("null");
                } else if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                    out.push_str(&format!("{}", *n as i64));
                } else {
                    out.push_str(&format!("{n}"));
                }
            }
            Json::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        '\x08' => out.push_str("\\b"),
                        '\x0C' => out.push_str("\\f"),
                        c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Json::Arr(a) => {
                out.push('[');
                for (i, item) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Json::Obj(m) => {
                out.push('{');
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    Json::Str((*k).clone()).write_json(out);
                    out.push(':');
                    m[*k].write_json(out);
                }
                out.push('}');
            }
        }
    }
}

pub fn parse_json(input: &str) -> Result<Json, String> {
    let mut p = Parser {
        b: input.as_bytes(),
        i: 0,
    };
    let val = p.parse_value()?;
    Ok(val)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.i < self.b.len() {
            match self.b[self.i] {
                b' ' | b'\n' | b'\r' | b'\t' => self.i += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        match self.b[self.i] {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_str().map(Json::Str),
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(Json::Bool(true))
                } else {
                    Err("invalid token".into())
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(Json::Bool(false))
                } else {
                    Err("invalid token".into())
                }
            }
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(Json::Null)
                } else {
                    Err("invalid token".into())
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte {} at {}", c as char, self.i)),
        }
    }

    fn parse_obj(&mut self) -> Result<Json, String> {
        self.i += 1; // '{'
        let mut map = HashMap::new();
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == b'}' {
            self.i += 1;
            return Ok(Json::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.i >= self.b.len() || self.b[self.i] != b':' {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            if self.i >= self.b.len() {
                return Err("unterminated object".into());
            }
            match self.b[self.i] {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    break;
                }
                c => return Err(format!("unexpected '{}' in object at {}", c as char, self.i)),
            }
        }
        Ok(Json::Obj(map))
    }

    fn parse_arr(&mut self) -> Result<Json, String> {
        self.i += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.i < self.b.len() && self.b[self.i] == b']' {
            self.i += 1;
            return Ok(Json::Arr(arr));
        }
        loop {
            arr.push(self.parse_value()?);
            self.skip_ws();
            if self.i >= self.b.len() {
                return Err("unterminated array".into());
            }
            match self.b[self.i] {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    break;
                }
                c => return Err(format!("unexpected '{}' in array at {}", c as char, self.i)),
            }
        }
        Ok(Json::Arr(arr))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.i >= self.b.len() || self.b[self.i] != b'"' {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let start = self.i;
        // Fast path for strings with no escapes
        let mut has_escape = false;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c == b'"' {
                let s = std::str::from_utf8(&self.b[start..self.i])
                    .map_err(|e| e.to_string())?
                    .to_string();
                self.i += 1;
                return Ok(s);
            }
            if c == b'\\' {
                has_escape = true;
                break;
            }
            self.i += 1;
        }
        if !has_escape {
            return Err("unterminated string".into());
        }

        // Slow path with escape decoding
        let mut out = String::from(
            std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?,
        );
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err("unterminated escape".into());
                }
                let esc = self.b[self.i];
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.i + 6 <= self.b.len()
                            && self.b[self.i] == b'\\'
                            && self.b[self.i + 1] == b'u'
                        {
                            self.i += 2;
                            let low = self.parse_hex4()?;
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(combined) {
                                out.push(ch);
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(esc as char),
                }
            } else {
                // Copy UTF-8 chunk until next escape or quote
                let chunk_start = self.i - 1;
                while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\' {
                    self.i += 1;
                }
                out.push_str(
                    std::str::from_utf8(&self.b[chunk_start..self.i]).map_err(|e| e.to_string())?,
                );
            }
        }
        Err("unterminated string".into())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\u escape".into());
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
        self.i += 4;
        u16::from_str_radix(s, 16).map_err(|e| e.to_string())
    }

    fn parse_num(&mut self) -> Result<Json, String> {
        let start = self.i;
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9' => self.i += 1,
                _ => break,
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        let n: f64 = s.parse().map_err(|e| format!("bad number '{s}': {e}"))?;
        Ok(Json::Num(n))
    }
}

/// Insertion-order-preserving JSON value used for exact Python/Jinja `| tojson`
/// serialization of OpenAI `tools` schemas (preserving original key order and
/// `", "` / `": "` spacing so prompt tokenization matches vLLM / llama.cpp 1:1).
#[derive(Debug, Clone)]
enum OrderedJson {
    Null,
    Bool(bool),
    RawNum(String),
    Str(String),
    Arr(Vec<OrderedJson>),
    Obj(Vec<(String, OrderedJson)>),
}

impl OrderedJson {
    fn to_python_json_string(&self) -> String {
        let mut out = String::new();
        self.write_python_json(&mut out);
        out
    }

    fn write_python_json(&self, out: &mut String) {
        match self {
            OrderedJson::Null => out.push_str("null"),
            OrderedJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            OrderedJson::RawNum(s) => out.push_str(s),
            OrderedJson::Str(s) => Json::Str(s.clone()).write_json(out),
            OrderedJson::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_python_json(out);
                }
                out.push(']');
            }
            OrderedJson::Obj(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    Json::Str(k.clone()).write_json(out);
                    out.push_str(": ");
                    v.write_python_json(out);
                }
                out.push('}');
            }
        }
    }
}

impl<'a> Parser<'a> {
    fn parse_ordered_value(&mut self) -> Result<OrderedJson, String> {
        self.skip_ws();
        if self.i >= self.b.len() {
            return Err("unexpected EOF".into());
        }
        match self.b[self.i] {
            b'{' => {
                self.i += 1;
                let mut entries = Vec::new();
                self.skip_ws();
                if self.i < self.b.len() && self.b[self.i] == b'}' {
                    self.i += 1;
                    return Ok(OrderedJson::Obj(entries));
                }
                loop {
                    self.skip_ws();
                    let key = self.parse_str()?;
                    self.skip_ws();
                    if self.i >= self.b.len() || self.b[self.i] != b':' {
                        return Err(format!("expected ':' at {}", self.i));
                    }
                    self.i += 1;
                    let val = self.parse_ordered_value()?;
                    entries.push((key, val));
                    self.skip_ws();
                    if self.i >= self.b.len() {
                        return Err("unterminated object".into());
                    }
                    match self.b[self.i] {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            break;
                        }
                        c => return Err(format!("unexpected '{}' in object at {}", c as char, self.i)),
                    }
                }
                Ok(OrderedJson::Obj(entries))
            }
            b'[' => {
                self.i += 1;
                let mut arr = Vec::new();
                self.skip_ws();
                if self.i < self.b.len() && self.b[self.i] == b']' {
                    self.i += 1;
                    return Ok(OrderedJson::Arr(arr));
                }
                loop {
                    arr.push(self.parse_ordered_value()?);
                    self.skip_ws();
                    if self.i >= self.b.len() {
                        return Err("unterminated array".into());
                    }
                    match self.b[self.i] {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            break;
                        }
                        c => return Err(format!("unexpected '{}' in array at {}", c as char, self.i)),
                    }
                }
                Ok(OrderedJson::Arr(arr))
            }
            b'"' => self.parse_str().map(OrderedJson::Str),
            b't' => {
                if self.b[self.i..].starts_with(b"true") {
                    self.i += 4;
                    Ok(OrderedJson::Bool(true))
                } else {
                    Err("invalid token".into())
                }
            }
            b'f' => {
                if self.b[self.i..].starts_with(b"false") {
                    self.i += 5;
                    Ok(OrderedJson::Bool(false))
                } else {
                    Err("invalid token".into())
                }
            }
            b'n' => {
                if self.b[self.i..].starts_with(b"null") {
                    self.i += 4;
                    Ok(OrderedJson::Null)
                } else {
                    Err("invalid token".into())
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = self.i;
                while self.i < self.b.len() {
                    match self.b[self.i] {
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9' => self.i += 1,
                        _ => break,
                    }
                }
                let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
                Ok(OrderedJson::RawNum(s.to_string()))
            }
            c => Err(format!("unexpected byte {} at {}", c as char, self.i)),
        }
    }
}

/// Extract the elements of a top-level array field (e.g. `"tools"`) from a raw JSON
/// object string, serialized in Python/Jinja `json.dumps(..., ensure_ascii=False)` style
/// (`", "` and `": "`, preserving exact key insertion order).
pub fn extract_top_level_array_python_json(input: &str, target_key: &str) -> Option<Vec<String>> {
    let mut p = Parser {
        b: input.as_bytes(),
        i: 0,
    };
    let OrderedJson::Obj(entries) = p.parse_ordered_value().ok()? else {
        return None;
    };
    for (k, v) in entries {
        if k == target_key {
            if let OrderedJson::Arr(items) = v {
                return Some(items.iter().map(|it| it.to_python_json_string()).collect());
            }
            return None;
        }
    }
    None
}
