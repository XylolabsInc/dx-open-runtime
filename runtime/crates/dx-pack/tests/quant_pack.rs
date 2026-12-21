// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Cross-repo round trip: `tests/data/quant-pack` is dx-open-compiler's
//! `tests/fixtures/quant-pack` (commit 7c73798, rebuilt byte for byte by its `make.sh`), checked here
//! the way the loaders check a pack. Four `dxcc compile --plus --bits B --quant-meta` graphs at 8, 6, 4
//! and 6 bits (the last as two LM-head shards), the fused ShortConv graph packed at 6 bits with its
//! raw INT8 loads left as they are, each with an `xylo_ext` quant section, and the `pack/quant.json`
//! naming their widths. The compiler checks the same files in `crates/dxcc/tests/quant_pack_fixture.rs`.

use dx_pack::{GraphQuant, QuantFile, WeightBits, sha256_bytes, verify_graphs, verify_load, weight_fetches};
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

#[test]
fn fused_w6_graph_with_int8_gamma_loads_passes() {
    // dxcc pack --bits 6 took the three weight tiles; the RMSNorm gamma loads stay INT8 and the
    // graph declares W6 (default_bits and one whole-graph block). The raw loads are not counted.
    let path = dir().join("graphs/l00_sconv.dxnn");
    let g = GraphQuant::open(&path).unwrap();
    assert_eq!(g.quant.as_ref().unwrap().default_bits, Some(WeightBits::W6));
    assert_eq!((g.fetches.len(), g.tiles()), (5, 3));
    assert!(g.fetches.iter().all(|f| if f.tile { f.bits == 6 } else { f.bits == 8 }));
    assert_eq!(verify_graphs([&path]).unwrap(), 1);
    let q = QuantFile::parse(r#"{"version": 1, "bits": {"l00_sconv": 6}}"#).unwrap();
    assert_eq!(q.verify(&[dir().join("graphs")]).unwrap().graphs, 1);
}

/// A copy of the fixture in which the first weight tile of `graph` is stored at `bits` instead:
/// width field and both halves of the length word rewritten (the tile stays a tile by the packer's
/// rule), command checksum (word 237) recomputed.
fn with_one_tile_repacked(tag: &str, graph: &str, bits: u32) -> PathBuf {
    let out = std::env::temp_dir().join(format!("dx_pack_quant_pack_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    for sub in ["graphs", "pack"] {
        std::fs::create_dir_all(out.join(sub)).unwrap();
        for e in std::fs::read_dir(dir().join(sub)).unwrap() {
            let p = e.unwrap().path();
            std::fs::copy(&p, out.join(sub).join(p.file_name().unwrap())).unwrap();
        }
    }
    let path = out.join("graphs").join(format!("{graph}.dxnn"));
    let model = dxnn::inspect(&path).unwrap();
    let mut raw = std::fs::read(&path).unwrap();
    let at = model.rmap.offset as usize;
    let rmap = &raw[at..at + model.rmap.size as usize];
    let tile = *weight_fetches(rmap).unwrap().iter().find(|f| f.tile).unwrap();
    let (ctrl, len) = if tile.pe == 0 { (125, 131) } else { (210, 216) };
    let units = tile.bytes / 64;
    assert_eq!(units * bits % u32::from(tile.bits), 0, "{graph}: tile does not repack evenly");
    let units = units * bits / u32::from(tile.bits);
    let cmd = at + tile.command * 960;
    let word = |raw: &[u8], i: usize| u32::from_le_bytes(raw[cmd + 4 * i..cmd + 4 * i + 4].try_into().unwrap());
    let c = word(&raw, ctrl);
    for (i, v) in [(ctrl, (c & !0xF0) | ((bits / 2) << 4)), (len, (units << 16) | units)] {
        raw[cmd + 4 * i..cmd + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    let checksum = (0..237).fold(0, |x, i| x ^ word(&raw, i));
    raw[cmd + 4 * 237..cmd + 4 * 238].copy_from_slice(&checksum.to_le_bytes());
    std::fs::write(&path, raw).unwrap();
    out
}

#[test]
fn a_width_field_altered_alone_is_refused() {
    // Only the width field of one W6 tile of l00_o.dxnn changes (to W4); the length still holds W6
    // weights, so the fetch is an inconsistent weight fetch and the graph is refused.
    let out = std::env::temp_dir().join(format!("dx_pack_quant_pack_width_only_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    for sub in ["graphs", "pack"] {
        std::fs::create_dir_all(out.join(sub)).unwrap();
        for e in std::fs::read_dir(dir().join(sub)).unwrap() {
            let p = e.unwrap().path();
            std::fs::copy(&p, out.join(sub).join(p.file_name().unwrap())).unwrap();
        }
    }
    let (pack, graphs) = (out.join("pack"), out.join("graphs"));
    let path = graphs.join("l00_o.dxnn");
    let model = dxnn::inspect(&path).unwrap();
    let mut raw = std::fs::read(&path).unwrap();
    let at = model.rmap.offset as usize;
    let tile = *weight_fetches(&raw[at..at + model.rmap.size as usize]).unwrap().iter().find(|f| f.tile).unwrap();
    assert_eq!(tile.bits, 6);
    let w = at + tile.command * 960 + 4 * if tile.pe == 0 { 125 } else { 210 };
    let ctrl = u32::from_le_bytes(raw[w..w + 4].try_into().unwrap());
    raw[w..w + 4].copy_from_slice(&((ctrl & !0xF0) | (2 << 4)).to_le_bytes());
    std::fs::write(&path, raw).unwrap();

    let head = format!(
        "{}: command {} PE{}: inconsistent weight fetch: W4 width field",
        path.display(),
        tile.command,
        tile.pe
    );
    let err = GraphQuant::open(&path).unwrap_err();
    assert!(err.message.starts_with(&head), "{}", err.message);
    assert_eq!(verify_graphs([&path]).unwrap_err(), err);
    let files: Vec<PathBuf> = std::fs::read_dir(&graphs).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(verify_load(&pack, &[&graphs], &files).unwrap_err(), err);
    let (_, errors) = QuantFile::read(&pack.join("quant.json")).unwrap().check(&[&graphs]);
    assert_eq!(errors, [err]);
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn one_altered_tile_width_is_refused() {
    let out = with_one_tile_repacked("altered", "l00_o", 4);
    let (pack, graphs) = (out.join("pack"), out.join("graphs"));
    let path = graphs.join("l00_o.dxnn");
    let g = GraphQuant::open(&path).unwrap();
    let t = *g.fetches.iter().find(|f| f.tile && f.bits == 4).expect("the altered fetch is still a weight tile");
    assert!(g.fetches.iter().filter(|f| f.tile).any(|f| f.bits == 6), "the other tiles keep W6");
    let tail = format!("command {} PE{} fetches W4 weights", t.command, t.pe);
    // The graph's own quant section (a whole-graph W6 block and default_bits W6) refuses it ...
    let err = verify_graphs([&path]).unwrap_err();
    assert_eq!(err.message, format!("{}: {tail}; quant block l00_o declares W6", path.display()));
    let files: Vec<PathBuf> = std::fs::read_dir(&graphs).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(verify_load(&pack, &[&graphs], &files).unwrap_err(), err);
    // ... and so does quant.json (l00_o: 6), checked on its own.
    let (_, errors) = QuantFile::read(&pack.join("quant.json")).unwrap().check(&[&graphs]);
    let messages: Vec<&str> = errors.iter().map(|e| e.message.as_str()).collect();
    assert_eq!(messages, [format!("quant.json group l00_o: {}: {tail}; quant.json declares W6", path.display())]);
    // The untouched fixture still passes.
    assert!(verify_load(&dir().join("pack"), &[dir().join("graphs")], [dir().join("graphs/l00_o.dxnn")]).is_ok());
    std::fs::remove_dir_all(&out).unwrap();
}
