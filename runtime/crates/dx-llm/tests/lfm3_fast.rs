// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The f32 LFM3 host kernels against `tests/data/lfm3_fast.golden`, produced from the AVX2
//! code of the shipped LFM3 runtime (`tests/cpp/lfm3_fast.cpp`, `build_fast.sh`). Every value
//! must match bit for bit.

use dx_llm::kernels::{attend_lfm3_f32, exp_cephes, swiglu_lfm3};
use std::collections::HashMap;

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 * (1.0 / 8_388_608.0) - 1.0
    }
}

fn values(seed: u32, n: usize) -> Vec<f32> {
    let mut g = Lcg(seed);
    (0..n).map(|_| g.next()).collect()
}

fn golden() -> HashMap<(String, usize), Vec<u32>> {
    include_str!("data/lfm3_fast.golden")
        .lines()
        .map(|line| {
            let mut w = line.split_whitespace();
            let tag = w.next().unwrap().to_owned();
            let n = w.next().unwrap().parse().unwrap();
            ((tag, n), w.map(|h| u32::from_str_radix(h, 16).unwrap()).collect())
        })
        .collect()
}

fn check(g: &HashMap<(String, usize), Vec<u32>>, tag: &str, n: usize, got: &[f32]) {
    let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
    assert_eq!(&got, &g[&(tag.to_owned(), n)], "{tag} {n}");
}

#[test]
fn lfm3_f32_kernels_match_the_avx2_build() {
    let g = golden();
    for scale in [1usize, 30, 100] {
        let x: Vec<f32> = values(41 * scale as u32, 64).iter().map(|v| v * scale as f32).collect();
        let y: Vec<f32> = x.iter().map(|&v| exp_cephes(v)).collect();
        check(&g, "exp", scale, &y);
    }
    for n in [20usize, 7680] {
        let gate: Vec<f32> = values(43 * n as u32, n).iter().map(|v| v * 12.0).collect();
        let up = values(47 * n as u32, n);
        let mut y = vec![0.0; n];
        swiglu_lfm3(&gate, &up, &mut y);
        check(&g, "swiglu", n, &y);
    }
    let (heads, kv, hd) = (16usize, 4usize, 128usize);
    for (slots, count, start) in [(40usize, 40usize, 0usize), (40, 13, 0), (24, 24, 7)] {
        let seed = |m: usize| (m * count + start) as u32;
        let q: Vec<f32> = values(seed(53), heads * hd).iter().map(|v| v * 3.0).collect();
        let (k, v) = (values(seed(59), slots * kv * hd), values(seed(61), slots * kv * hd));
        let gates = values(seed(67), heads);
        // The reference stores the ring position-major; the decoder keeps it head-major.
        let ring = |x: &[f32]| {
            let mut h = vec![0.0f32; slots * kv * hd];
            for s in 0..slots {
                for g in 0..kv {
                    h[(g * slots + s) * hd..(g * slots + s + 1) * hd].copy_from_slice(&x[(s * kv + g) * hd..][..hd]);
                }
            }
            h
        };
        let mut probs = vec![0.0; count * heads / kv];
        let mut out = vec![0.0; heads * hd];
        attend_lfm3_f32(&q, &ring(&k), &ring(&v), &gates, &mut probs, &mut out, kv, slots, start);
        check(&g, "attn", count * 100 + start, &out);
    }
}
