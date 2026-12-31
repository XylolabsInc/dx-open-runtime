use crate::{
    graph::Functions,
    reader::{Rows, blob},
    schema::*,
};
use std::collections::BTreeMap;

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub struct Site {
    pub at: u64,
    pub bytes: usize,
    pub mask: u64,
    pub expected: u64,
}
pub type Sites = BTreeMap<String, Vec<Site>>;

fn digest(v: &Value) -> Result<()> {
    let s = text(v)?;
    check(
        s.len() == 64
            && s.bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
        "digest format",
    )
}

fn number(v: &Value) -> Result<u64> {
    uint(v, u64::MAX)
}

fn promise(v: &Value) -> Result<()> {
    if v == "exact" {
        return Ok(());
    }
    let [tag, kind, input, reference, count, x, y] = tuple(v)?;
    digest(input)?;
    digest(reference)?;
    let x = number(x)?;
    let y = number(y)?;
    check(
        tag == "measured"
            && number(count)? > 0
            && match text(kind)? {
                "lm" => y <= 1_000_000_000,
                "values" => y <= x,
                _ => false,
            },
        "program promise",
    )
}

pub fn validate(doc: &Value, rows: &Rows<'_>, functions: &Functions<'_>) -> Result<Sites> {
    for (name, asset) in object(&doc["assets"])? {
        let [format, v, row] = tuple(asset)?;
        check(is_id(name) && qualified(text(format)?), "asset")?;
        version(v)?;
        blob(rows, text(row)?)?;
    }
    let mut subjects = BTreeMap::new();
    for (name, p) in object(&doc["programs"])? {
        check(
            is_id(name) && doc["requires"].get("xyloq/dispatch").is_some(),
            "dispatch declaration",
        )?;
        fields(
            p,
            &["fn", "target", "subject", "needs", "promise", "schedule"],
        )?;
        let k = text(&p["fn"])?;
        check(functions.contains_key(k), "program function")?;
        if !subjects.contains_key(k) {
            subjects.insert(k, crate::reader::program_subject(&doc["graph"], rows, k)?);
        }
        check(text(&p["subject"])? == subjects[k], "program subject")?;
        let [backend, v, n] = tuple(&p["target"])?;
        check(qualified(text(backend)?) && uint(n, 65536)? > 0, "target")?;
        version(v)?;
        object(&p["needs"])?;
        if !p["promise"].is_null() {
            promise(&p["promise"])?;
        }
        check(
            blob(rows, text(&p["schedule"])?)?.part == 0,
            "schedule must be inline",
        )?;
    }
    Ok(Sites::new())
}
