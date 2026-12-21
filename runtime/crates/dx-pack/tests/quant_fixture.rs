// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Weight widths of a real packed graph: `tests/data/ffn.packed.dxnn` is dx-open-compiler's
//! `tests/fixtures/pack/ffn.packed.dxnn`, a two-plane feed-forward graph from `dxcc ffn2` whose
//! tiles `dxcc pack --bits auto` stored at 4 and 6 bits. `ffn.packed.w8-ext.dxnn` is the same graph
//! with an `xylo_ext` quant section that declares W8 (`default_bits`), which every load path refuses.

use dx_pack::{GraphQuant, QuantBlock, QuantExt, WeightBits, WeightFetch, tile_widths, verify_graphs, verify_quant};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/ffn.packed.dxnn")
}

fn block(name: &str, cmd_range: [u32; 2], bits: WeightBits) -> QuantBlock {
    QuantBlock {
        name: name.to_owned(),
        cmd_range: Some(cmd_range),
        tile_indices: Vec::new(),
        weight_bits: bits,
        act_bits: None,
        two_plane_residual: false,
        group_size: None,
        scales: Vec::new(),
        zero_points: Vec::new(),
    }
}

#[test]
fn packed_ffn_fixture_widths() {
    let g = GraphQuant::open(&fixture()).unwrap();
    assert_eq!((g.commands, g.rmap_bytes, g.weight_bytes), (28, 28 * 960, 16_896));
    assert_eq!(g.quant, None);
    assert_eq!(
        g.fetches,
        vec![
            WeightFetch { command: 2, pe: 0, bits: 4, bytes: 4096, tile: true },
            WeightFetch { command: 2, pe: 1, bits: 4, bytes: 4096, tile: true },
            WeightFetch { command: 22, pe: 0, bits: 6, bytes: 6144, tile: true },
        ]
    );
    assert_eq!(tile_widths(&g.fetches), BTreeSet::from([4, 6]));

    // Metadata that matches the stream, and metadata that does not.
    let ext = QuantExt {
        default_bits: Some(WeightBits::W6),
        blocks: vec![block("ffn_in", [0, 21], WeightBits::W4)],
        ..QuantExt::default()
    };
    assert!(verify_quant(&ext, &g.fetches).is_ok());
    let ext = QuantExt { default_bits: Some(WeightBits::W4), ..QuantExt::default() };
    assert_eq!(
        verify_quant(&ext, &g.fetches).unwrap_err().message,
        "command 22 PE0 fetches W6 weights; default_bits declares W4"
    );
}

#[test]
fn packed_ffn_with_contradicting_xylo_ext() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/ffn.packed.w8-ext.dxnn");
    let g = GraphQuant::open(&path).unwrap();
    assert_eq!(g.fetches, GraphQuant::open(&fixture()).unwrap().fetches);
    let q = g.quant.as_ref().unwrap();
    assert_eq!((q.default_bits, q.method.as_deref()), (Some(WeightBits::W8), Some("plus")));
    let msg = format!("{}: command 2 PE0 fetches W4 weights; default_bits declares W8", path.display());
    assert_eq!(g.verify().unwrap_err().message, msg);
    assert_eq!(verify_graphs([&path]).unwrap_err().message, msg);
    // stock dxnn::inspect still reads it
    assert_eq!(dxnn::inspect(&path).unwrap().commands, 28);
}
