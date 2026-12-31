pub use serde_json::Value;
use std::fmt::{self, Display};

pub type Object = serde_json::Map<String, Value>;
pub type Result<T> = std::result::Result<T, Error>;
pub use Error::*;

#[derive(Debug)]
pub enum Error {
    Invalid(&'static str),
    Unsupported(String),
    Policy(&'static str),
    Limit(&'static str),
    Io(std::io::Error),
}

impl Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Invalid(s) => write!(f, "malformed data: {s}"),
            Unsupported(s) => write!(f, "unsupported: {s}"),
            Policy(s) => write!(f, "policy refusal: {s}"),
            Limit(s) => write!(f, "resource limit: {s}"),
            Io(e) => write!(f, "I/O: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

pub fn check(ok: bool, reason: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(Invalid(reason)) }
}

pub fn object(v: &Value) -> Result<&Object> {
    v.as_object().ok_or(Invalid("expected dictionary"))
}

pub fn fields(v: &Value, names: &[&str]) -> Result<()> {
    let obj = object(v)?;
    check(
        obj.len() == names.len() && names.iter().all(|s| obj.contains_key(*s)),
        "record fields",
    )
}

pub fn list(v: &Value) -> Result<&[Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or(Invalid("expected list"))
}

pub fn tuple<const N: usize>(v: &Value) -> Result<&[Value; N]> {
    list(v)?.try_into().map_err(|_| Invalid("tuple length"))
}

pub fn text(v: &Value) -> Result<&str> {
    v.as_str()
        .filter(|s| !s.is_empty())
        .ok_or(Invalid("expected nonempty string"))
}

pub fn is_id(s: &str) -> bool {
    (1..=255).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphabetic()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
}

pub fn id(v: &Value) -> Result<&str> {
    let s = text(v)?;
    check(is_id(s), "id")?;
    Ok(s)
}

pub fn qualified(s: &str) -> bool {
    s.split_once('/').is_some_and(|(a, b)| {
        is_id(a)
            && is_id(b)
            && (matches!(
                a,
                "xyloq"
                    | "std"
                    | "text"
                    | "data"
                    | "example"
                    | "mock"
                    | "app"
                    | "test"
                    | "research"
            ) || (a.contains('.')
                && a.split('.').all(|label| {
                    (1..=63).contains(&label.len())
                        && !label.starts_with('-')
                        && !label.ends_with('-')
                        && label
                            .bytes()
                            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
                })))
    })
}

pub fn is_row(s: &str) -> bool {
    is_id(s) || s.split_once(':').is_some_and(|(a, b)| is_id(a) && is_id(b))
}

pub fn uint(v: &Value, max: u64) -> Result<u64> {
    v.as_u64()
        .filter(|&n| n <= max)
        .ok_or(Invalid("integer out of range"))
}

pub fn version(v: &Value) -> Result<u64> {
    let n = uint(v, 2147483647)?;
    check(n != 0, "version")?;
    Ok(n)
}

pub type Type = &'static str;
pub const TYPES: [Type; 14] = [
    "blob", "bool", "u8", "i8", "i16", "u16", "i32", "i64", "f16", "bf16", "f32", "f64", "u32",
    "u64",
];

pub fn dtype(v: &Value) -> Result<Type> {
    let s = text(v)?;
    TYPES[1..]
        .iter()
        .copied()
        .find(|&t| s == t)
        .ok_or(Invalid("dtype"))
}

pub fn size(t: &str, dims: &[u64]) -> Result<u64> {
    let width: u64 = match t {
        "bool" | "i8" | "u8" => 1,
        "i16" | "u16" | "f16" | "bf16" => 2,
        "i32" | "u32" | "f32" => 4,
        "i64" | "u64" | "f64" => 8,
        _ => return Err(Invalid("expected tensor")),
    };
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter()
        .try_fold(width, |n, d| n.checked_mul(*d))
        .filter(|n| *n <= 1 << 40)
        .ok_or(Invalid("tensor too large"))
}

fn canonical(v: &Value, depth: u8) -> Result<()> {
    if v.is_object() || v.is_array() {
        check(depth < 48, "JSON nesting")?;
    }
    match v {
        Value::Object(obj) => {
            for (k, child) in obj {
                check(
                    (1..=511).contains(&k.len()) && k.bytes().all(|c| (32..=126).contains(&c)),
                    "dictionary key",
                )?;
                canonical(child, depth + 1)?;
            }
        }
        Value::Array(a) => {
            for child in a {
                canonical(child, depth + 1)?;
            }
        }
        Value::String(s) => check(s.bytes().all(|c| c >= 32), "control character")?,
        Value::Number(n) => check(
            n.as_i64().is_some_and(|i| i.unsigned_abs() < (1 << 53)),
            "JSON number",
        )?,
        _ => {}
    }
    Ok(())
}

// Cargo feature unification can change serde_json's map ordering. Sort the
// keys explicitly for comparisons, writes, and digests under either setting.
pub(crate) fn canonical_bytes(value: &Value) -> Result<Vec<u8>> {
    fn encode(out: &mut Vec<u8>, value: &Value, depth: u8) -> Result<()> {
        if value.is_array() || value.is_object() {
            check(depth < 48, "JSON nesting")?;
        }
        match value {
            Value::Object(obj) => {
                let mut pairs: Vec<_> = obj.iter().collect();
                pairs.sort_unstable_by_key(|(key, _)| *key);
                out.push(b'{');
                for (i, (key, val)) in pairs.into_iter().enumerate() {
                    if i != 0 {
                        out.push(b',');
                    }
                    serde_json::to_writer(&mut *out, key).map_err(|_| Invalid("JSON key"))?;
                    out.push(b':');
                    encode(out, val, depth + 1)?;
                }
                out.push(b'}');
            }
            Value::Array(values) => {
                out.push(b'[');
                for (i, val) in values.iter().enumerate() {
                    if i != 0 {
                        out.push(b',');
                    }
                    encode(out, val, depth + 1)?;
                }
                out.push(b']');
            }
            other => serde_json::to_writer(out, other).map_err(|_| Invalid("JSON value"))?,
        }
        Ok(())
    }

    let mut out = Vec::new();
    encode(&mut out, value, 0)?;
    Ok(out)
}

pub fn manifest(bytes: &[u8]) -> Result<Value> {
    let v: Value = serde_json::from_slice(bytes).map_err(|_| Invalid("JSON"))?;
    canonical(&v, 0)?;
    // Re-encoding also rejects duplicate keys lost during parsing.
    check(canonical_bytes(&v)? == bytes, "noncanonical JSON")?;
    // Validate both feature dictionaries before negotiating support.
    let optional = object(&v["optional"])?;
    let required = object(&v["requires"])?;
    check(
        required.keys().all(|k| !optional.contains_key(k)),
        "feature conflict",
    )?;
    for dict in [required, optional] {
        for (key, feature) in dict {
            check(qualified(key), "feature key")?;
            let [v, since] = tuple(feature)?;
            version(v)?;
            text(since)?;
        }
    }
    for (key, feature) in required {
        let [v, since] = tuple(feature)?;
        let n = version(v)?;
        let since = text(since)?;
        let support = matches!(
            key.as_str(),
            "xyloq/core" | "xyloq/dispatch" | "xyloq/state-bounds"
        )
        .then_some(1);
        if support != Some(n) {
            let local = if support.is_some() { "v1" } else { "unknown" };
            return Err(Unsupported(format!(
                "{key} v{n} since {since:?}, local {local}"
            )));
        }
    }
    fields(
        &v,
        &[
            "requires", "optional", "index", "graph", "assets", "programs", "extra",
        ],
    )?;
    object(&v["extra"])?;
    Ok(v)
}

/// This first pass sees member names before serde_json collects them into maps.
pub(crate) fn text_document(input: &[u8]) -> Result<Value> {
    use std::collections::BTreeSet;
    if input.len() > crate::DEFAULT_BUDGET
        || input.iter().filter(|&&b| b == b',' || b == b':').count() > crate::DEFAULT_BUDGET / 32
    {
        return Err(Limit("text JSON budget"));
    }
    let parsed = serde_json::from_slice(input).map_err(|_| Invalid("text JSON"))?;
    let mut containers: Vec<Option<BTreeSet<String>>> = Vec::new();
    let mut bytes = input.iter().enumerate();
    let mut member = false;
    while let Some((start, &byte)) = bytes.next() {
        match byte {
            b'{' | b'[' => {
                check(containers.len() < 48, "text nesting")?;
                member = byte == b'{';
                containers.push(member.then(BTreeSet::new));
            }
            b'}' | b']' => {
                containers.pop();
                member = false;
            }
            b',' => member = containers.last().is_some_and(Option::is_some),
            b'"' => {
                let end = loop {
                    match bytes.next() {
                        Some((end, b'"')) => break end,
                        Some((_, b'\\')) => {
                            bytes.next();
                        }
                        Some(_) => (),
                        None => return Err(Invalid("text string")),
                    }
                };
                if member {
                    let key = serde_json::from_slice(&input[start..=end])
                        .map_err(|_| Invalid("text key"))?;
                    if let Some(Some(keys)) = containers.last_mut() {
                        check(keys.insert(key), "duplicate text key")?;
                    }
                    member = false;
                }
            }
            _ => (),
        }
    }
    Ok(parsed)
}
