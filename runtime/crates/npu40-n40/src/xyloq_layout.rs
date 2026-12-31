// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Shared XyloQ 1.0 row naming and manifest layout constants for `npu40` bundles.
//!
//! This module is defined in `npu40-n40` and re-exported by both `n40c-ext` (writer) and
//! `npu40-ext` (reader) so both sides share one canonical definition of the XyloQ container
//! layout for `.n40pack` bundles.
//!
//! # Row Naming
//!
//! Every XyloQ row stored for a `.n40pack` bundle is an inline (`part = 0`) opaque `"blob"` row
//! with an empty shape (`shape = []`). Using `"blob"` rows preserves every entry losslessly:
//! compiled `.n40` program images, quantized or raw host tensors (including `±inf` clip bounds
//! and packed `Q4`/`Q8` bytes), tokenizers, chat templates, configs, custom entries, and MoE
//! experts. Semantic tensor dtypes and shapes are preserved in the embedded `N40PackManifest`.
//!
//! Row names follow XyloQ's `scope:id` grammar (`[A-Za-z][A-Za-z0-9_.-]{0,254}` on each side):
//!
//! - [`MANIFEST_ROW_NAME`] (`"n40pack:manifest"`): UTF-8 JSON bytes of `N40PackManifest` with
//!   uncompressed storage metadata (`compression = "none"`, `stored_len = raw_len`,
//!   `comp_len = raw_len`, `file_offset = 0`).
//! - Bundle entries (`manifest.entries[i]` with `raw_len > 0`):
//!   `{scope}:e{i:06}_{sanitized}` (or `{scope}:e{i:06}` if the entry name is empty), produced by
//!   [`entry_row_name`]. `scope` comes from [`entry_kind_scope`] (`program`, `tensor`,
//!   `tokenizer`, `template`, `config`, `expert`, `chunk`, `custom`). Any byte of `entry.name`
//!   outside `[A-Za-z0-9_.-]` is replaced with `'_'`, and the local identifier is truncated to
//!   [`MAX_ID_BYTES`] (255) bytes. The zero-padded entry index guarantees uniqueness even when
//!   two entry names sanitize to the same string.
//! - MoE expert table blobs (`manifest.expert_table.experts` with `raw_len > 0`):
//!   `moe:l{layer_idx:04}_e{expert_idx:04}`, produced by [`expert_row_name`].
//! - Zero-byte entries and experts (`raw_len == 0`) have no XyloQ row because XyloQ requires
//!   row lengths in `1..=2^40`; their metadata (including empty CRC-32 and SHA-256) lives in
//!   `n40pack:manifest` and the reader returns an empty byte vector after checking the CRC-32.
//!
//! Because XyloQ requires rows to be appended in strictly increasing ASCII order of row name,
//! writers sort all planned rows by name before streaming them into `xyloq::Writer`.
//!
//! # XyloQ Manifest Layout
//!
//! The XyloQ manifest JSON uses only canonical values (printable ASCII keys, no control
//! characters, no floats, integers `< 2^53`):
//!
//! - `requires`: `{"xyloq/core": [1, "1.0"]}`
//! - `optional`: `{}`
//! - `graph`: minimal Core 1 passthrough function and entry named [`GRAPH_ENTRY_ID`]
//!   (`"npu40_bundle"`), satisfying XyloQ's non-empty graph entry requirement.
//! - `assets`:
//!   - [`MANIFEST_ASSET_ID`] (`"n40pack_manifest"`): `["data/json", 1, "n40pack:manifest"]`
//!   - [`TOKENIZER_ASSET_ID`] (`"tokenizer"`): `["text/tokenizer", 1, "<row>"]` when a non-empty
//!     `EntryKind::Tokenizer` entry is present (first such entry).
//!   - [`TEMPLATE_ASSET_ID`] (`"template"`): `["text/chat-template", 1, "<row>"]` when a
//!     non-empty `EntryKind::ChatTemplate` entry is present (first such entry).
//! - `programs`: `{}`
//! - `extra`:
//!   - [`EXTRA_FORMAT_KEY`] (`"n40pack_format"`): [`FORMAT_TAG`] (`"npu40-n40pack-v1"`)
//!   - [`EXTRA_MANIFEST_ROW_KEY`] (`"n40pack_manifest_row"`): [`MANIFEST_ROW_NAME`]
//!   - [`EXTRA_VERSION_KEY`] (`"n40pack_version"`): `N40PackHeader.version` (`u16`)
//!   - [`EXTRA_FLAGS_KEY`] (`"n40pack_flags"`): `N40PackHeader.flags` (`u16`, with
//!     `FLAG_COMPRESSED_CHUNKS` cleared because XyloQ rows hold uncompressed bytes)
//!   - [`EXTRA_RESERVED_KEY`] (`"n40pack_reserved"`): `N40PackHeader.reserved` (`u32`)

use std::path::Path;

/// 8-byte XyloQ 1.0 file magic (`"XYLOQ\r\n\x1a"`).
pub const XYLOQ_MAGIC: [u8; 8] = *b"XYLOQ\r\n\x1a";

/// File extension that selects XyloQ output in `n40c` bundle writers.
pub const XYLOQ_EXTENSION: &str = "xyloq";

/// Value stored under [`EXTRA_FORMAT_KEY`] to identify an `npu40` bundle wrapped in XyloQ.
pub const FORMAT_TAG: &str = "npu40-n40pack-v1";

/// XyloQ blob row holding the serialized `N40PackManifest` JSON bytes.
pub const MANIFEST_ROW_NAME: &str = "n40pack:manifest";

/// Asset key in `manifest.assets` referencing [`MANIFEST_ROW_NAME`].
pub const MANIFEST_ASSET_ID: &str = "n40pack_manifest";

/// Qualified XyloQ asset format for the embedded `N40PackManifest` JSON blob.
pub const MANIFEST_ASSET_FORMAT: &str = "data/json";

/// Optional asset key in `manifest.assets` for the primary non-empty tokenizer row.
pub const TOKENIZER_ASSET_ID: &str = "tokenizer";

/// Qualified XyloQ asset format for the tokenizer blob.
pub const TOKENIZER_ASSET_FORMAT: &str = "text/tokenizer";

/// Optional asset key in `manifest.assets` for the primary non-empty chat template row.
pub const TEMPLATE_ASSET_ID: &str = "template";

/// Qualified XyloQ asset format for the chat template blob.
pub const TEMPLATE_ASSET_FORMAT: &str = "text/chat-template";

/// Function and entry identifier in the minimal XyloQ Core 1 graph.
pub const GRAPH_ENTRY_ID: &str = "npu40_bundle";

/// `extra` key naming the bundle wrapper format tag ([`FORMAT_TAG`]).
pub const EXTRA_FORMAT_KEY: &str = "n40pack_format";

/// `extra` key naming the blob row holding `N40PackManifest` JSON ([`MANIFEST_ROW_NAME`]).
pub const EXTRA_MANIFEST_ROW_KEY: &str = "n40pack_manifest_row";

/// `extra` key carrying `N40PackHeader.version` (`u16`).
pub const EXTRA_VERSION_KEY: &str = "n40pack_version";

/// `extra` key carrying `N40PackHeader.flags` (`u16`).
pub const EXTRA_FLAGS_KEY: &str = "n40pack_flags";

/// `extra` key carrying `N40PackHeader.reserved` (`u32`).
pub const EXTRA_RESERVED_KEY: &str = "n40pack_reserved";

/// XyloQ row scope for `ExpertTable` offload blobs.
pub const MOE_EXPERT_SCOPE: &str = "moe";

/// Maximum byte length of a single XyloQ identifier (`is_id`).
pub const MAX_ID_BYTES: usize = 255;

/// Return `true` when `path` ends with the `.xyloq` extension (ASCII case-insensitive).
pub fn is_xyloq_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(XYLOQ_EXTENSION))
}

/// Map an `EntryKind` numeric code (`0..=7`) to its XyloQ row scope identifier.
pub fn entry_kind_scope(kind_code: u16) -> Option<&'static str> {
    match kind_code {
        0 => Some("program"),
        1 => Some("tensor"),
        2 => Some("tokenizer"),
        3 => Some("template"),
        4 => Some("config"),
        5 => Some("expert"),
        6 => Some("chunk"),
        7 => Some("custom"),
        _ => None,
    }
}

/// Deterministically derive the XyloQ row name for `manifest.entries[entry_index]`.
///
/// The result always satisfies XyloQ's `scope:id` row-name grammar and is unique across all
/// entries in a bundle.
pub fn entry_row_name(entry_index: usize, kind_code: u16, entry_name: &str) -> String {
    let scope = entry_kind_scope(kind_code).unwrap_or("custom");
    let mut local = format!("e{entry_index:06}");
    if !entry_name.is_empty() && local.len() < MAX_ID_BYTES {
        local.push('_');
        for b in entry_name.bytes() {
            if local.len() >= MAX_ID_BYTES {
                break;
            }
            let ch = if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-') {
                b as char
            } else {
                '_'
            };
            local.push(ch);
        }
    }
    format!("{scope}:{local}")
}

/// Deterministically derive the XyloQ row name for an `ExpertTable` entry.
pub fn expert_row_name(layer_idx: u32, expert_idx: u32) -> String {
    format!("{MOE_EXPERT_SCOPE}:l{layer_idx:04}_e{expert_idx:04}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn is_valid_id(s: &str) -> bool {
        (1..=MAX_ID_BYTES).contains(&s.len())
            && s.as_bytes()[0].is_ascii_alphabetic()
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'.' | b'-'))
    }

    fn is_valid_row(s: &str) -> bool {
        is_valid_id(s) || s.split_once(':').is_some_and(|(a, b)| is_valid_id(a) && is_valid_id(b))
    }

    #[test]
    fn row_names_satisfy_xyloq_grammar_and_uniqueness() {
        assert!(is_valid_row(MANIFEST_ROW_NAME));
        assert!(is_valid_id(GRAPH_ENTRY_ID));
        assert!(is_valid_id(MANIFEST_ASSET_ID));
        assert!(is_valid_id(TOKENIZER_ASSET_ID));
        assert!(is_valid_id(TEMPLATE_ASSET_ID));

        let long_name = format!("layer/0/{}.n40", "a".repeat(400));
        let names = [
            entry_row_name(0, 0, "decoder.n40"),
            entry_row_name(1, 0, "layer0/q_proj:shard0.n40"),
            entry_row_name(2, 1, "model.embed_tokens.weight"),
            entry_row_name(3, 2, "tokenizer.json"),
            entry_row_name(4, 3, "chat_template.jinja"),
            entry_row_name(5, 4, "config.json"),
            entry_row_name(6, 7, ""),
            entry_row_name(7, 7, "이름/특수 문자!@#"),
            entry_row_name(8, 0, &long_name),
            expert_row_name(0, 0),
            expert_row_name(127, 255),
        ];
        for name in &names {
            assert!(is_valid_row(name), "invalid XyloQ row name: {name}");
        }
        // Two names that sanitize identically still differ by entry index.
        assert_ne!(
            entry_row_name(0, 1, "a/b"),
            entry_row_name(1, 1, "a:b")
        );
    }

    #[test]
    fn detects_xyloq_extension() {
        assert!(is_xyloq_path(Path::new("model.xyloq")));
        assert!(is_xyloq_path(Path::new("/tmp/dir/MODEL.XYLOQ")));
        assert!(!is_xyloq_path(Path::new("model.n40pack")));
        assert!(!is_xyloq_path(Path::new("xyloq")));
    }
}
