// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The JSON subset the DX-COM v9 schema uses: objects, arrays, unescaped strings,
//! unsigned integers, booleans and null. Other scalar encodings are rejected instead
//! of guessed.

use crate::{Error, Result, require};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Json {
    Object(BTreeMap<String, Json>),
    Array(Vec<Json>),
    String(String),
    /// Decimal digits exactly as written.
    Number(String),
    Boolean,
    Null,
}

static MISSING: Json = Json::Null;

impl Json {
    pub fn parse(text: &str) -> Result<Json> {
        let mut p = Parser { s: text.as_bytes(), at: 0 };
        let j = p.value(0)?;
        p.space();
        require(p.at == p.s.len(), "trailing JSON data")?;
        Ok(j)
    }

    /// Field lookup that fails like a missing key.
    pub fn get(&self, key: &str) -> Result<&Json> {
        match self {
            Json::Object(fields) => fields.get(key).ok_or_else(|| Error::new(format!("missing {key}"))),
            _ => Err(Error::new(format!("missing {key}"))),
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    pub fn list(&self) -> Result<&[Json]> {
        match self {
            Json::Array(items) => Ok(items),
            _ => Err(Error::new("expected array")),
        }
    }

    pub fn str(&self) -> Result<&str> {
        match self {
            Json::String(s) => Ok(s),
            _ => Err(Error::new("expected string")),
        }
    }

    /// Any JSON number (tensor scales and biases).
    pub fn f64(&self) -> Result<f64> {
        match self {
            Json::Number(n) => n.parse::<f64>().map_err(|_| Error::new("expected number")),
            _ => Err(Error::new("expected number")),
        }
    }

    pub fn u32(&self) -> Result<u32> {
        match self {
            Json::Number(n) => n.parse::<u32>().map_err(|_| Error::new("expected uint32")),
            _ => Err(Error::new("expected uint32")),
        }
    }

    /// `self[key]` that yields null for absent optional fields.
    pub fn field(&self, key: &str) -> &Json {
        self.get(key).unwrap_or(&MISSING)
    }
}

struct Parser<'a> {
    s: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.at < self.s.len() && matches!(self.s[self.at], b' ' | b'\r' | b'\n' | b'\t') {
            self.at += 1;
        }
    }

    fn take(&mut self, token: &[u8]) -> bool {
        self.space();
        if self.s[self.at..].starts_with(token) {
            self.at += token.len();
            true
        } else {
            false
        }
    }

    fn quoted(&mut self) -> Result<String> {
        require(self.take(b"\""), "expected quoted string")?;
        let rest = &self.s[self.at..];
        let end = rest.iter().position(|&c| c == b'"' || c == b'\\');
        let n = match end {
            Some(n) if rest[n] == b'"' && rest[..n].iter().all(|&c| c >= 32) => n,
            _ => return Err(Error::new("invalid or escaped string")),
        };
        let text = std::str::from_utf8(&rest[..n]).map_err(|_| Error::new("invalid or escaped string"))?;
        self.at += n + 1;
        Ok(text.to_owned())
    }

    fn value(&mut self, depth: u32) -> Result<Json> {
        require(depth < 48, "JSON nesting limit")?;
        if self.take(b"{") {
            let mut fields = BTreeMap::new();
            if self.take(b"}") {
                return Ok(Json::Object(fields));
            }
            loop {
                let key = self.quoted()?;
                require(self.take(b":"), "expected colon")?;
                let value = self.value(depth + 1)?;
                require(fields.insert(key, value).is_none(), "duplicate key")?;
                if !self.take(b",") {
                    break;
                }
            }
            require(self.take(b"}"), "expected object end")?;
            Ok(Json::Object(fields))
        } else if self.take(b"[") {
            let mut items = Vec::new();
            if self.take(b"]") {
                return Ok(Json::Array(items));
            }
            loop {
                items.push(self.value(depth + 1)?);
                if !self.take(b",") {
                    break;
                }
            }
            require(self.take(b"]"), "expected array end")?;
            Ok(Json::Array(items))
        } else if self.s[self.at..].starts_with(b"\"") {
            Ok(Json::String(self.quoted()?))
        } else if self.take(b"true") || self.take(b"false") {
            Ok(Json::Boolean)
        } else if self.take(b"null") {
            Ok(Json::Null)
        } else {
            // A JSON number: optional minus, integer part, optional fraction and exponent
            // (scales and biases are written as `0.99998` or `-128.0`).
            let rest = &self.s[self.at..];
            let digits = |from: usize| rest[from..].iter().take_while(|c| c.is_ascii_digit()).count();
            let mut n = usize::from(rest.first() == Some(&b'-'));
            let int = digits(n);
            require(int > 0 && (int == 1 || rest[n] != b'0'), "unsupported JSON scalar")?;
            n += int;
            if rest.get(n) == Some(&b'.') {
                let frac = digits(n + 1);
                require(frac > 0, "unsupported JSON scalar")?;
                n += 1 + frac;
            }
            if matches!(rest.get(n), Some(b'e' | b'E')) {
                n += 1;
                if matches!(rest.get(n), Some(b'+' | b'-')) {
                    n += 1;
                }
                let exp = digits(n);
                require(exp > 0, "unsupported JSON scalar")?;
                n += exp;
            }
            let text = std::str::from_utf8(&rest[..n]).map_err(|_| Error::new("unsupported JSON scalar"))?;
            self.at += n;
            Ok(Json::Number(text.to_owned()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_the_schema_subset() {
        let j = Json::parse(r#" { "a" : [1, 20, {"b": null}], "c": "x-y", "d": true, "e": false } "#).unwrap();
        assert_eq!(j.get("a").unwrap().list().unwrap()[1].u32().unwrap(), 20);
        assert_eq!(j.get("c").unwrap().str().unwrap(), "x-y");
        assert!(j.get("a").unwrap().list().unwrap()[2].get("b").unwrap().is_null());
        assert!(j.field("zz").is_null());
        // Fractions, signs and exponents parse (as text); only plain digits are a u32.
        let j = Json::parse(r#"{"scale": 0.9999847412109375, "bias": -128.0, "e": 1e-6, "f": 2E+3}"#).unwrap();
        assert_eq!(j.get("bias").unwrap(), &Json::Number("-128.0".into()));
        assert!(j.get("scale").unwrap().u32().is_err());
        for bad in ["-", "1.", ".5", "1e", "-01", "1e+"] {
            assert!(Json::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rejects_other_encodings() {
        for bad in ["1.5", "-1", "01", r#""a\"b""#, "{\"a\":1,\"a\":2}", "[1,]", "{} x", "\"\u{1}\"", "4294967296"] {
            let parsed = Json::parse(bad);
            let rejected = match parsed {
                Err(_) => true,
                Ok(j) => j.u32().is_err(),
            };
            assert!(rejected, "{bad}");
        }
        let deep = "[".repeat(49) + &"]".repeat(49);
        assert!(Json::parse(&deep).is_err());
        let ok = "[".repeat(48) + &"]".repeat(48);
        assert!(Json::parse(&ok).is_ok());
    }

    #[test]
    fn reads_fractional_and_negative_numbers() {
        let j = Json::parse(r#"{"scale": 0.9999847412109375, "bias": -128.0, "e": 1.5e-3}"#).unwrap();
        assert_eq!(j.get("scale").unwrap().f64().unwrap(), 0.9999847412109375);
        assert_eq!(j.get("bias").unwrap().f64().unwrap(), -128.0);
        assert_eq!(j.get("e").unwrap().f64().unwrap(), 1.5e-3);
        assert!(j.get("bias").unwrap().u32().is_err() && j.get("scale").unwrap().u32().is_err());
        for bad in ["1.", ".5", "-", "1e", "01.5", "--1"] {
            assert!(Json::parse(bad).is_err(), "{bad}");
        }
    }
}
