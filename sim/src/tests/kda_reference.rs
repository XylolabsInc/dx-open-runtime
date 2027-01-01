// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_llm::ling3::kda::{self, Shape, State, Weights};
use dxcc_sim::Graph;
use std::{fs, path::PathBuf};

fn relative(y: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(y.len(), reference.len());
    let mut diff = 0.;
    let mut norm = 0.;
    for (&a, &b) in y.iter().zip(reference) {
        diff += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(b).powi(2);
    }
    (diff / norm.max(1e-15)).sqrt()
}

#[test]
#[ignore = "requires Ling layer weights, eight trained projection rows and a KDA mixer"]
fn ling3_kda_reference() {
    let root = PathBuf::from(std::env::var_os("LING3_KDA_SOURCE").unwrap());
    let kit = PathBuf::from(std::env::var_os("LING3_KDA").unwrap());
    let layer: usize = std::env::var("LING3_KDA_LAYER").unwrap_or_else(|_| "1".into()).parse().unwrap();
    assert!(layer < 24 && layer % 4 != 3);
    let floats = |name: &str| -> Vec<f32> {
        let name = name.replace("{layer}", &format!("l{layer:02}"));
        fs::read(root.join(name)).unwrap().as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
    };
    let shape = Shape { heads: 16, head_dim: 128, taps: 4, lower_bound: -5., eps: 1e-6 };
    let c = floats("pack/{layer}/conv.f32");
    let w = Weights::new(
        shape,
        &c[..8192],
        &c[8192..16384],
        &c[16384..],
        &floats("pack/{layer}/A_log.f32"),
        &floats("pack/{layer}/dt_bias.f32"),
        &floats("pack/{layer}/o_norm.f32"),
    )
    .unwrap();
    let mut state = State::new(shape);
    let mut reference = vec![0.; 2048];
    let projections = floats("check/{layer}_qkv.y_emu.f32");
    assert_eq!(projections.len(), 8 * shape.row());
    let graph = Graph::read(kit.join("mixer.dxnn")).unwrap();
    let mut input = vec![0.; 290880];
    let mut rows = Vec::new();
    let mut oracle = Vec::new();
    let mut peak = [0f64; 3];
    for (i, x) in projections.chunks_exact(shape.row()).enumerate() {
        kda::step(shape, &w, &mut state, x, &mut reference, None);
        input[280576..280576 + shape.row()].copy_from_slice(x);
        rows.extend(input[280576..].iter().flat_map(|v| v.to_le_bytes()));
        let y = graph.run(&input).unwrap();
        assert_eq!(y.len(), 282624);
        let mut matrix = vec![0.; 262144];
        for (dst, src) in matrix.chunks_exact_mut(16384).zip(state.matrix().chunks_exact(16384)) {
            for k in 0..128 {
                for v in 0..128 {
                    dst[v * 128 + k] = src[k * 128 + v];
                }
            }
        }
        let errors = [
            relative(&y[..2048], &reference),
            relative(&y[2048..264192], &matrix),
            relative(&y[264192..], state.conv()),
        ];
        println!("KDA layer={layer} step={i} mixed/state/history relative_l2={errors:?}");
        for (worst, value) in peak.iter_mut().zip(errors) {
            assert!(value.is_finite());
            *worst = worst.max(value);
        }
        input[..280576].copy_from_slice(&y[2048..]);
        oracle.extend(y.iter().flat_map(|v| v.to_le_bytes()));
    }
    assert!(peak[0] < 0.025 && peak[1] < 0.025 && peak[2] < 0.0001, "{peak:?}");
    fs::write(kit.join("rows.bin"), rows).unwrap();
    fs::write(kit.join("reference.bin"), oracle).unwrap();
}
