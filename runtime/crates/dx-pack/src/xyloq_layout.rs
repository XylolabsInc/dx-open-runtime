// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Shared XyloQ 1.0 row naming and manifest layout constants for DEEPX `.dxpack` bundles.
//!
//! Both the compiler writer (`dxcc-pack`) and the runtime reader (`dx-pack`) import this module
//! so the on-disk XyloQ layout is defined in one place.

use serde_json::{Value, json};
use std::path::Path;

/// XyloQ 1.0 file magic (`58 59 4c 4f 51 0d 0a 1a`).
pub const XYLOQ_MAGIC: &[u8; 8] = b"XYLOQ\r\n\x1a";

/// File extension selecting XyloQ output on bundle writers.
pub const XYLOQ_EXTENSION: &str = "xyloq";

/// Key inside the XyloQ manifest `extra` object holding the `.dxpack` layout metadata.
pub const EXTRA_KEY: &str = "dxpack";
/// Format tag key inside `extra["dxpack"]`.
pub const EXTRA_FORMAT_KEY: &str = "format";
/// Format tag value identifying a `.dxpack` bundle stored in XyloQ 1.0.
pub const EXTRA_FORMAT_VALUE: &str = "dxpack-xyloq";
/// Layout schema version key inside `extra["dxpack"]`.
pub const EXTRA_VERSION_KEY: &str = "version";
/// Current `.dxpack`-in-XyloQ layout schema version.
pub const XYLOQ_LAYOUT_VERSION: u32 = 1;
/// Key inside `extra["dxpack"]` naming the blob row that stores the `.dxpack` JSON manifest.
pub const EXTRA_MANIFEST_ROW_KEY: &str = "manifest_row";
/// Key inside `extra["dxpack"]` holding the ordered section table
/// `[[section_id, kind_u16, row_name_or_null, byte_len], ...]`.
pub const EXTRA_SECTIONS_KEY: &str = "sections";

/// Row name for the opaque blob holding the exact UTF-8 JSON bytes of `DxPackManifest`.
pub const MANIFEST_ROW: &str = "dxpack:manifest";
/// XyloQ `assets` entry ID referencing [`MANIFEST_ROW`].
pub const MANIFEST_ASSET_ID: &str = "dxpack_manifest";
/// Standard XyloQ `assets` entry ID for an embedded tokenizer (`SPEC.md` §5).
pub const TOKENIZER_ASSET_ID: &str = "tokenizer";
/// Standard XyloQ `assets` entry ID for an embedded chat template (`SPEC.md` §5).
pub const CHAT_TEMPLATE_ASSET_ID: &str = "template";
/// Standard XyloQ asset format for JSON payloads (`SPEC.md` §5).
pub const ASSET_FORMAT_JSON: &str = "data/json";
/// Standard XyloQ asset format for UTF-8 text payloads (`SPEC.md` §5).
pub const ASSET_FORMAT_UTF8: &str = "text/utf8";
/// Standard XyloQ asset format version.
pub const ASSET_FORMAT_VERSION: u32 = 1;

/// Placeholder graph entry name satisfying XyloQ 1.0's non-empty `graph.entries` invariant.
pub const GRAPH_ENTRY_ID: &str = "dxpack";
/// Placeholder graph function name referenced by [`GRAPH_ENTRY_ID`].
pub const GRAPH_FN_ID: &str = "dxpack_noop";

/// Maximum accepted byte length of the embedded `DxPackManifest` JSON row (64 MiB).
pub const MAX_MANIFEST_BYTES: u64 = 64 << 20;

/// XyloQ row scopes per `.dxpack` section kind.
pub const SCOPE_WEIGHT_POOL: &str = "pool";
pub const SCOPE_GRAPH_RMAP: &str = "rmap";
pub const SCOPE_GRAPH_META: &str = "meta";
pub const SCOPE_HOST_TENSOR: &str = "host";
pub const SCOPE_ASSET: &str = "asset";
pub const SCOPE_XYLO_EXT: &str = "ext";
pub const SCOPE_CUSTOM: &str = "custom";

/// Maximum byte length of the local `id` portion of a XyloQ row name (`SPEC.md` §1).
const MAX_ID_LEN: usize = 255;

/// Returns `true` when `path` ends with the `.xyloq` extension (ASCII case-insensitive).
pub fn is_xyloq_path(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(XYLOQ_EXTENSION))
}

/// Returns `true` when `prefix` starts with the 8-byte XyloQ 1.0 magic.
pub fn has_xyloq_magic(prefix: &[u8]) -> bool {
    prefix.len() >= XYLOQ_MAGIC.len() && &prefix[..XYLOQ_MAGIC.len()] == XYLOQ_MAGIC
}

/// Map a `SectionKind` numeric discriminant (`1..=8`) to its XyloQ row scope.
pub const fn section_scope(kind_u16: u16) -> &'static str {
    match kind_u16 {
        1 => SCOPE_WEIGHT_POOL,
        2 => SCOPE_GRAPH_RMAP,
        3 => SCOPE_GRAPH_META,
        4 => SCOPE_HOST_TENSOR,
        5 | 6 => SCOPE_ASSET,
        7 => SCOPE_XYLO_EXT,
        _ => SCOPE_CUSTOM,
    }
}

/// Construct a deterministic, collision-free XyloQ 1.0 row name (`scope:sNNNNNN[_slug]`)
/// guaranteed to satisfy `SPEC.md` §1 (`[A-Za-z][A-Za-z0-9_.-]{0,254}` for both scope and id).
pub fn section_row_name(section_id: u32, kind_u16: u16, label: Option<&str>) -> String {
    let scope = section_scope(kind_u16);
    let mut local = format!("s{section_id:06}");
    if let Some(raw) = label
        && !raw.is_empty()
        && local.len() < MAX_ID_LEN
    {
        local.push('_');
        for ch in raw.chars() {
            if local.len() >= MAX_ID_LEN {
                break;
            }
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
                local.push(ch);
            } else {
                local.push('_');
            }
        }
    }
    format!("{scope}:{local}")
}

/// Minimal valid XyloQ 1.0 `graph` object (identity `u8` entry) used when a `.dxpack` bundle
/// carries compiled DX-M1 graphs rather than portable XyloQ IR.
pub fn placeholder_graph() -> Value {
    let mut functions = serde_json::Map::new();
    functions.insert(
        GRAPH_FN_ID.to_owned(),
        json!({
            "in": [["x", "u8"]],
            "body": [],
            "out": ["x"]
        }),
    );
    let mut entries = serde_json::Map::new();
    entries.insert(
        GRAPH_ENTRY_ID.to_owned(),
        json!({
            "fn": GRAPH_FN_ID,
            "in": [["x", "u8", [], "1"]],
            "out": [["y", "u8", [], "1"]],
            "bounds": {},
            "read": [],
            "write": []
        }),
    );
    json!({
        "sets": {},
        "resources": {},
        "states": {},
        "functions": Value::Object(functions),
        "entries": Value::Object(entries)
    })
}

/// Build the canonical-JSON-safe `extra` object for a `.dxpack` bundle stored in XyloQ 1.0.
///
/// Every number is an integer well below `2^53` and every string is printable ASCII without
/// control characters, satisfying XyloQ 1.0 canonical JSON rules (`SPEC.md` §1).
pub fn extra_metadata(manifest_row: &str, sections: &[(u32, u16, Option<&str>, u64)]) -> Value {
    let rows: Vec<Value> = sections
        .iter()
        .map(|&(id, kind, row, byte_len)| match row {
            Some(name) => json!([id, kind, name, byte_len]),
            None => json!([id, kind, Value::Null, byte_len]),
        })
        .collect();
    let mut inner = serde_json::Map::new();
    inner.insert(EXTRA_FORMAT_KEY.to_owned(), json!(EXTRA_FORMAT_VALUE));
    inner.insert(EXTRA_VERSION_KEY.to_owned(), json!(XYLOQ_LAYOUT_VERSION));
    inner.insert(EXTRA_MANIFEST_ROW_KEY.to_owned(), json!(manifest_row));
    inner.insert(EXTRA_SECTIONS_KEY.to_owned(), Value::Array(rows));
    let mut outer = serde_json::Map::new();
    outer.insert(EXTRA_KEY.to_owned(), Value::Object(inner));
    Value::Object(outer)
}

/// One parsed section descriptor from `manifest["extra"]["dxpack"]["sections"]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedXyloqSection {
    pub section_id: u32,
    pub kind_u16: u16,
    pub row_name: Option<String>,
    pub byte_len: u64,
}

/// Parsed `.dxpack` layout metadata extracted from a XyloQ 1.0 manifest's `extra` object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedXyloqMeta {
    pub manifest_row: String,
    pub sections: Vec<ParsedXyloqSection>,
}

/// Parse and validate `manifest["extra"]["dxpack"]` from an opened XyloQ 1.0 manifest.
pub fn parse_extra_metadata(manifest: &Value) -> std::result::Result<ParsedXyloqMeta, String> {
    let dxpack = manifest
        .get("extra")
        .and_then(|e| e.get(EXTRA_KEY))
        .and_then(Value::as_object)
        .ok_or_else(|| "XyloQ file does not contain extra.dxpack bundle metadata".to_owned())?;

    let format = dxpack
        .get(EXTRA_FORMAT_KEY)
        .and_then(Value::as_str)
        .ok_or_else(|| "extra.dxpack missing format field".to_owned())?;
    if format != EXTRA_FORMAT_VALUE {
        return Err(format!("unsupported extra.dxpack format '{format}'"));
    }

    let version = dxpack
        .get(EXTRA_VERSION_KEY)
        .and_then(Value::as_u64)
        .ok_or_else(|| "extra.dxpack missing version field".to_owned())?;
    if version != u64::from(XYLOQ_LAYOUT_VERSION) {
        return Err(format!("unsupported extra.dxpack version {version}"));
    }

    let manifest_row = dxpack
        .get(EXTRA_MANIFEST_ROW_KEY)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "extra.dxpack missing manifest_row".to_owned())?
        .to_owned();

    let raw_sections = dxpack
        .get(EXTRA_SECTIONS_KEY)
        .and_then(Value::as_array)
        .ok_or_else(|| "extra.dxpack missing sections array".to_owned())?;

    let mut sections = Vec::with_capacity(raw_sections.len());
    for (idx, item) in raw_sections.iter().enumerate() {
        let arr = item
            .as_array()
            .filter(|a| a.len() == 4)
            .ok_or_else(|| format!("extra.dxpack.sections[{idx}] must be a 4-element array"))?;
        let sec_id = arr[0]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("extra.dxpack.sections[{idx}] invalid section_id"))?;
        if sec_id as usize != idx {
            return Err(format!("extra.dxpack.sections[{idx}] has mismatched section_id {sec_id}"));
        }
        let kind_u16 = arr[1]
            .as_u64()
            .and_then(|v| u16::try_from(v).ok())
            .ok_or_else(|| format!("extra.dxpack.sections[{idx}] invalid section kind"))?;
        let byte_len = arr[3]
            .as_u64()
            .ok_or_else(|| format!("extra.dxpack.sections[{idx}] invalid byte_len"))?;
        let row_name = if byte_len == 0 {
            if !arr[2].is_null() {
                return Err(format!("extra.dxpack.sections[{idx}] empty section must have null row"));
            }
            None
        } else {
            let name = arr[2]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("extra.dxpack.sections[{idx}] non-empty section missing row name"))?;
            Some(name.to_owned())
        };
        sections.push(ParsedXyloqSection { section_id: sec_id, kind_u16, row_name, byte_len });
    }

    Ok(ParsedXyloqMeta { manifest_row, sections })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_valid_id(s: &str) -> bool {
        (1..=MAX_ID_LEN).contains(&s.len())
            && s.as_bytes()[0].is_ascii_alphabetic()
            && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
    }

    fn is_valid_row(s: &str) -> bool {
        s.split_once(':').is_some_and(|(a, b)| is_valid_id(a) && is_valid_id(b))
    }

    #[test]
    fn path_and_magic_helpers() {
        assert!(is_xyloq_path(Path::new("model.xyloq")));
        assert!(is_xyloq_path(Path::new("/tmp/foo.XYLOQ")));
        assert!(!is_xyloq_path(Path::new("model.dxpack")));
        assert!(!is_xyloq_path(Path::new("xyloq")));

        assert!(has_xyloq_magic(b"XYLOQ\r\n\x1aextra"));
        assert!(!has_xyloq_magic(b"XYLOQ\r\n"));
        assert!(!has_xyloq_magic(b"DXPK\x01\x00\x00\x00"));
    }

    #[test]
    fn row_names_always_satisfy_xyloq_grammar_and_stay_unique() {
        assert!(is_valid_row(MANIFEST_ROW));
        let long_label = "가나다/../../weird name:with*chars! ".repeat(20);
        let samples = [
            section_row_name(0, 1, Some("main_weights")),
            section_row_name(1, 2, Some("prefill_128")),
            section_row_name(2, 3, Some("prefill_128")),
            section_row_name(3, 4, Some("embed.bf16")),
            section_row_name(4, 5, Some("tokenizer")),
            section_row_name(5, 6, Some("chat_template")),
            section_row_name(6, 4, Some(&long_label)),
            section_row_name(7, 4, Some(&long_label)),
            section_row_name(8, 7, None),
            section_row_name(9, 8, Some("")),
        ];
        for name in &samples {
            assert!(is_valid_row(name), "invalid XyloQ row name: {name}");
        }
        assert_ne!(samples[6], samples[7]);
    }

    #[test]
    fn extra_metadata_roundtrips_and_rejects_bad_entries() {
        let extra = extra_metadata(
            MANIFEST_ROW,
            &[
                (0, 2, Some("rmap:s000000_decode"), 960),
                (1, 6, None, 0),
                (2, 1, Some("pool:s000002_main"), 4096),
            ],
        );
        let manifest = json!({ "extra": extra });
        let parsed = parse_extra_metadata(&manifest).unwrap();
        assert_eq!(parsed.manifest_row, MANIFEST_ROW);
        assert_eq!(parsed.sections.len(), 3);
        assert_eq!(parsed.sections[0].row_name.as_deref(), Some("rmap:s000000_decode"));
        assert_eq!(parsed.sections[1].row_name, None);
        assert_eq!(parsed.sections[1].byte_len, 0);
        assert_eq!(parsed.sections[2].byte_len, 4096);

        let mut bad_inner = serde_json::Map::new();
        bad_inner.insert(EXTRA_FORMAT_KEY.to_owned(), json!(EXTRA_FORMAT_VALUE));
        bad_inner.insert(EXTRA_VERSION_KEY.to_owned(), json!(XYLOQ_LAYOUT_VERSION));
        bad_inner.insert(EXTRA_MANIFEST_ROW_KEY.to_owned(), json!(MANIFEST_ROW));
        bad_inner.insert(EXTRA_SECTIONS_KEY.to_owned(), json!([[1, 2, "rmap:s000001", 64]]));
        let mut bad_extra = serde_json::Map::new();
        bad_extra.insert(EXTRA_KEY.to_owned(), Value::Object(bad_inner));
        let bad_id = json!({ "extra": Value::Object(bad_extra) });
        assert!(parse_extra_metadata(&bad_id).is_err());
    }
}
