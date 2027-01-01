// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_llm::ling3::mla::{self, Cache, Fold, Shape, Weights};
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
#[ignore = "requires Ling MLA weights and eight trained projection pairs"]
fn ling3_mla_reference() {
    let dir = PathBuf::from(std::env::var_os("LING3_MLA").unwrap());
    let pack = PathBuf::from(std::env::var_os("LING3_MLA_PACK").unwrap());
    let rows = PathBuf::from(std::env::var_os("LING3_MLA_CHECK").unwrap());
    let name = dir.file_name().unwrap().to_str().unwrap();
    let read = |p: PathBuf| -> Vec<f32> {
        let bytes = fs::read(p).unwrap();
        assert!(bytes.len().is_multiple_of(4));
        bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
    };
    let a = read(rows.join(format!("{name}_qa.y_emu.f32")));
    let b = read(rows.join(format!("{name}_qb.y_emu.f32")));
    assert_eq!((a.len(), b.len()), (8 * 848, 8 * 9216));
    let weights = |p: &str| read(pack.join(name).join(p));
    let s = Shape { heads: 16, q_rank: 256, kv_rank: 512, nope: 128, rope: 64, v_dim: 128, theta: 6e6, eps: 1e-6 };
    let mut kvb = vec![0.; 16 * 256 * 512];
    let uv = weights("wuv.f32");
    assert_eq!(uv.len(), 16 * 128 * 512);
    for (d, v) in kvb.chunks_exact_mut(256 * 512).zip(uv.chunks_exact(128 * 512)) {
        d[128 * 512..].copy_from_slice(v);
    }
    let w =
        Weights::with_fold(s, Fold { uk: true, uv: false }, &weights("q_a_norm.f32"), &weights("kv_a_norm.f32"), &kvb)
            .unwrap();
    let mut cache = Cache::new(s, 64);
    let mut matrices = vec![0f32; 64 * 4096];
    let mut masks = vec![0f32; 64 * 64];
    let (mut cos, mut sin) = ([0.; 32], [0.; 32]);
    for (pos, m) in matrices.chunks_exact_mut(4096).enumerate() {
        masks[pos * 64..=pos * 64 + pos].fill(1.);
        mla::rope_tables(&mla::inv_freq(s), pos, &mut cos, &mut sin);
        for i in 0..32 {
            let at = i * 64 + 2 * i;
            m[at] = cos[i];
            m[at + 1] = -sin[i];
            m[at + 2048] = sin[i];
            m[at + 2049] = cos[i];
        }
    }
    let prepare = Graph::read(dir.join("prepare.dxnn")).unwrap();
    let attend = Graph::read(dir.join("attend.dxnn")).unwrap();
    let mut prep = vec![0.; 4992];
    let mut att = vec![0.; 50304];
    let mut projected = Vec::new();
    let mut oracle = Vec::new();
    let mut peak = [0f64; 4];
    for (pos, (qa, qb)) in a.chunks_exact(848).zip(b.chunks_exact(9216)).enumerate() {
        let mut q = vec![];
        for h in 0..16 {
            q.extend_from_slice(&qb[h * 512..(h + 1) * 512]);
            q.extend_from_slice(&qb[8192 + h * 64..8192 + (h + 1) * 64]);
        }
        let mut norm = [0.; 256];
        let mut y = [0.; 2048];
        mla::q_input(s, &w, qa, &mut norm);
        mla::step(s, &w, &mut cache, qa, &q, &mut y, None).unwrap();
        prep[..4096].copy_from_slice(&matrices[pos * 4096..(pos + 1) * 4096]);
        prep[4096..4944].copy_from_slice(qa);
        projected.extend_from_slice(&prep[4096..]);
        projected.extend_from_slice(qb);
        let r = prepare.run(&prep).unwrap();
        att[..4096].copy_from_slice(&prep[..4096]);
        att[4096..13312].copy_from_slice(qb);
        att[13312..13376].copy_from_slice(&r[832..896]);
        att[13376..13440].copy_from_slice(&masks[pos * 64..(pos + 1) * 64]);
        att[13440 + pos * 512..13440 + (pos + 1) * 512].copy_from_slice(&r[256..768]);
        att[46208 + pos * 64..46208 + (pos + 1) * 64].copy_from_slice(&r[768..832]);
        let result = attend.run(&att).unwrap();
        let errors = [
            relative(&r[..256], &norm),
            relative(&r[256..768], &cache.latents()[pos * 512..]),
            relative(&r[768..832], &cache.rope_keys()[pos * 64..]),
            relative(&result, &y),
        ];
        println!("MLA {name} step={pos} q/c/k/mixed relative_l2={errors:?}");
        for (p, x) in peak.iter_mut().zip(errors) {
            assert!(x.is_finite());
            *p = p.max(x);
        }
        oracle.extend(r.iter().chain(&result).flat_map(|x| x.to_le_bytes()));
    }
    assert!(peak[..3].iter().all(|&x| x < 0.001) && peak[3] < 0.01, "{peak:?}");
    let as_bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    fs::write(dir.join("rotation.bin"), as_bytes(&matrices)).unwrap();
    fs::write(dir.join("masks.bin"), as_bytes(&masks)).unwrap();
    fs::write(dir.join("rows.bin"), as_bytes(&projected)).unwrap();
    fs::write(dir.join("reference.bin"), oracle).unwrap();
}
