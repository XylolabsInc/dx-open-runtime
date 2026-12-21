// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Cross-repo round trip: `tests/data/quant-pack` is dx-open-compiler's
//! `tests/fixtures/quant-pack` (commit 7c73798, rebuilt byte for byte by its `make.sh`), checked here
//! the way the loaders check a pack. Four `dxcc compile --plus --bits B --quant-meta` graphs at 8, 6, 4
//! and 6 bits (the last as two LM-head shards), the fused ShortConv graph packed at 6 bits with its
//! raw INT8 loads left as they are, each with an `xylo_ext` quant section, and the `pack/quant.json`
//! naming their widths. The compiler checks the same files in `crates/dxcc/tests/quant_pack_fixture.rs`.

use dx_pack::{GraphQuant, QuantFile, WeightBits, sha256_bytes, verify_graphs, verify_load};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/quant-pack")
}

const SHA: &str = "80cc48fa167f70c9d32f0653a1dea038a40d1ebaa8f8b8dc58a7fffe406171d7";

#[test]
fn vendored_files_match_the_compiler_sums() {
    let sums = std::fs::read_to_string(dir().join("SHA256SUMS")).unwrap();
    let mut n = 0;
    for line in sums.lines() {
        let (sum, file) = line.split_once("  ").unwrap();
        let bytes = std::fs::read(dir().join(file)).unwrap();
        let hex: String = sha256_bytes(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, sum, "{file}");
        n += 1;
    }
    assert_eq!(n, 7);
}

#[test]
fn compiler_written_pack_passes_the_load_checks() {
    let (pack, graphs) = (dir().join("pack"), dir().join("graphs"));
    let mut files: Vec<PathBuf> = std::fs::read_dir(&graphs).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    assert_eq!(files.len(), 6);
    assert_eq!(verify_graphs(&files).unwrap(), 6, "every graph carries a quant section");
    let s = verify_load(&pack, &[&graphs], &files).unwrap().expect("quant.json");
    assert_eq!((s.groups, s.graphs, s.method.as_deref()), (5, 6, Some("plus")));
    assert_eq!(s.groups_by_bits, BTreeMap::from([(4, 1), (6, 3), (8, 1)]));
    assert_eq!(s.imatrix.as_deref(), Some(SHA));
    let q = QuantFile::read(&pack.join("quant.json")).unwrap();
    assert_eq!(q.calibration.as_deref(), Some("dxcc testgen calibration rows"));
    let im = q.imatrix.as_ref().unwrap();
    assert_eq!(
        (im.format.as_str(), im.datasets.as_slice(), im.chunk_count, im.chunk_size),
        ("gguf", &["wiki-train-3m.txt".to_owned()][..], Some(256), Some(512))
    );
}

#[test]
fn compiler_written_xylo_ext_reads_field_for_field() {
    let want = [("head00", 6), ("head01", 6), ("l00_mlp_out", 4), ("l00_o", 6), ("l00_qkv", 8), ("l00_sconv", 6)];
    for (name, bits) in want {
        let g = GraphQuant::open(&dir().join("graphs").join(format!("{name}.dxnn"))).unwrap();
        g.verify().unwrap();
        let q = g.quant.as_ref().unwrap();
        assert_eq!(q.default_bits, WeightBits::from_bits(bits), "{name}");
        assert!(q.blocks.iter().all(|b| b.weight_bits.bits() == bits && b.cmd_range.is_none()), "{name}");
        assert!(g.tiles() > 0 && g.fetches.iter().filter(|f| f.tile).all(|f| f.bits == bits), "{name}");
        if name == "l00_sconv" {
            // Packed by `dxcc pack`; its raw INT8 loads (commands 20 and 26) are not weight tiles.
            assert_eq!(q.method.as_deref(), Some("gptq"));
            let raw: Vec<(usize, u8)> = g.fetches.iter().filter(|f| !f.tile).map(|f| (f.command, f.bits)).collect();
            assert_eq!(raw, [(20, 8), (26, 8)]);
        } else {
            assert_eq!(q.method.as_deref(), Some("plus"), "{name}");
            let im = q.imatrix.as_ref().unwrap();
            assert_eq!((im.sha256.as_str(), im.format.as_str()), (SHA, "gguf"), "{name}");
            assert_eq!(q.calibration.as_deref(), Some("dxcc testgen calibration rows"), "{name}");
            assert!(g.fetches.iter().all(|f| f.tile), "{name}");
        }
    }
}
