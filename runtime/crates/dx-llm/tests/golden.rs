// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host-math kernels against `tests/data/kernels.golden`, produced by the 3.0 C++ kernels
//! (`dot`, `rms`, RoPE rotate and the attention value update from `dx_open_llm.cpp`; `dot`
//! and `rms` from `lfm3.cpp`) built with GCC 15.2 `-O3 -march=native -fopenmp-simd` on a
//! Zen 5 DX-M1 host, the documented 3.0 build. Every value must match bit for bit.

use dx_llm::kernels::{axpy, dot, dot_f64, rms, rms_f64, rotate};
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
    let text = include_str!("data/kernels.golden");
    text.lines()
        .map(|line| {
            let mut w = line.split_whitespace();
            let tag = w.next().unwrap().to_owned();
            let n = w.next().unwrap().parse().unwrap();
            let bits = w.map(|h| u32::from_str_radix(h, 16).unwrap()).collect();
            ((tag, n), bits)
        })
        .collect()
}

fn check(g: &HashMap<(String, usize), Vec<u32>>, tag: &str, n: usize, got: &[f32]) {
    let want = &g[&(tag.to_owned(), n)];
    let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
    assert_eq!(&got, want, "{tag} {n}");
}

#[test]
fn dense_kernels_match_the_cpp_build() {
    let g = golden();
    for n in [3usize, 15, 16, 64, 100, 128, 576, 1000, 1024] {
        let (a, b) = (values(n as u32, n), values(n as u32 + 7, n));
        check(&g, "dot", n, &[dot(&a, &b)]);
    }
    for n in [64usize, 576, 1000] {
        let (x, w) = (values(3 * n as u32, n), values(5 * n as u32, n));
        let mut y = vec![0.0; n];
        rms(&x, &w, &mut y, 1e-6);
        check(&g, "rms", n, &y);
    }
    for d in [64usize, 128] {
        let (mut v, cs) = (values(11 * d as u32, d), values(13 * d as u32, d));
        let (cos, sin) = cs.split_at(d / 2);
        rotate(&mut v, cos, sin);
        check(&g, "rotate", d, &v);
    }
    for d in [64usize, 128] {
        let (mut r, v) = (values(17 * d as u32, d), values(19 * d as u32, d));
        for j in 0..9 {
            axpy(0.1 * (j + 1) as f32, &v, &mut r);
        }
        check(&g, "axpy", d, &r);
    }
}

#[test]
fn lfm3_kernels_match_the_cpp_build() {
    let g = golden();
    for n in [7usize, 16, 128, 2048, 2050] {
        let (a, b) = (values(23 * n as u32, n), values(29 * n as u32, n));
        check(&g, "dot64", n, &[dot_f64(&a, &b)]);
    }
    for n in [128usize, 2048] {
        let (x, w) = (values(31 * n as u32, n), values(37 * n as u32, n));
        let mut y = vec![0.0; n];
        rms_f64(&x, &w, &mut y, 1e-5);
        check(&g, "rms64", n, &y);
    }
}
