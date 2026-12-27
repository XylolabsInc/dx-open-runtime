// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Attention tiles with independent queries in the SIMD lanes.

use super::{DIM, KEY_TILE, Level, QUERY_BLOCK, WhisperSimd, exp8, exp16};
use std::arch::x86_64::*;

pub const KEYS: usize = 8;

pub type KeyPanel = [[f32; KEYS]; DIM];
pub type ValuePanel = [[f32; KEYS]; KEY_TILE];

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Lanes([f32; QUERY_BLOCK]);

impl Lanes {
    const ZERO: Self = Self([0.0; QUERY_BLOCK]);
}

/// Reused by one worker for every head and query block. A KV tile has at most
/// 128 rows. The remaining arrays hold one head and a maximum of 48 queries.
pub struct QueryBlock {
    queries: [Lanes; DIM],
    scores: [Lanes; KEY_TILE],
    context: [Lanes; DIM],
    max: Lanes,
    sum: Lanes,
    live: usize,
}

impl std::fmt::Debug for QueryBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryBlock").field("live", &self.live).finish_non_exhaustive()
    }
}

impl Default for QueryBlock {
    fn default() -> Self {
        Self {
            queries: [Lanes::ZERO; DIM],
            scores: [Lanes::ZERO; KEY_TILE],
            context: [Lanes::ZERO; DIM],
            max: Lanes::ZERO,
            sum: Lanes::ZERO,
            live: 0,
        }
    }
}

impl QueryBlock {
    pub fn reset(&mut self, rows: &[f32], width: usize, offset: usize, bias: &[f32]) {
        assert!(offset + DIM <= width && rows.len().is_multiple_of(width));
        self.live = rows.len() / width;
        assert!((1..=QUERY_BLOCK).contains(&self.live));
        self.max.0.fill(f32::NEG_INFINITY);
        self.sum.0.fill(0.0);
        self.context.fill(Lanes::ZERO);
        self.queries.fill(Lanes::ZERO);
        let bias = bias.get(offset..offset + DIM);
        for (row, q) in rows.chunks_exact(width).enumerate() {
            for (i, (v, &q)) in self.queries.iter_mut().zip(&q[offset..offset + DIM]).enumerate() {
                v.0[row] = bias.map_or(q, |b| q + b[i]);
            }
        }
    }

    pub fn visit(&mut self, simd: WhisperSimd, keys: &[KeyPanel], values: &[ValuePanel; DIM / KEYS], live: usize) {
        assert!((1..=KEY_TILE).contains(&live) && keys.len() == live.div_ceil(KEYS));
        match simd.0 {
            Level::Avx512 => {
                // SAFETY: the token establishes AVX-512F, AVX2 and FMA. Every input is padded to the
                // SIMD tile shape, and all vectors in the live or padded query lanes are initialized.
                unsafe {
                    match self.live.div_ceil(16) {
                        1 => self.visit_avx512::<1>(keys, values, live),
                        2 => self.visit_avx512::<2>(keys, values, live),
                        _ => self.visit_avx512::<3>(keys, values, live),
                    }
                }
            }
            Level::Avx2 => {
                // SAFETY: the token establishes AVX2 and FMA. Every input is padded to the
                // SIMD tile shape, and all vectors in the live or padded query lanes are initialized.
                unsafe {
                    match self.live.div_ceil(8) {
                        1 => self.visit_avx2::<1, 0>(keys, values, live),
                        2 => self.visit_avx2::<2, 0>(keys, values, live),
                        3 => self.visit_avx2::<3, 0>(keys, values, live),
                        4 => self.visit_avx2::<2, 2>(keys, values, live),
                        5 => self.visit_avx2::<3, 2>(keys, values, live),
                        _ => self.visit_avx2::<3, 3>(keys, values, live),
                    }
                }
            }
        }
    }

    pub fn scatter(&self, rows: &mut [f32], width: usize, offset: usize, mut finish: impl FnMut(&mut [f32])) {
        assert_eq!(rows.len(), self.live * width);
        for (r, row) in rows.chunks_exact_mut(width).enumerate() {
            let inverse = 1.0 / self.sum.0[r];
            for (dst, x) in row[offset..offset + DIM].iter_mut().zip(&self.context) {
                *dst = x.0[r] * inverse;
            }
            finish(row);
        }
    }

    #[target_feature(enable = "avx512f,avx2")]
    unsafe fn visit_avx512<const V: usize>(&mut self, k: &[KeyPanel], v: &[ValuePanel; DIM / KEYS], live: usize) {
        // SAFETY: see visit(). Each key or value panel has eight complete input rows.
        // The reduction always advances one position at a time, in reference order.
        unsafe {
            for (keys, scores) in k.iter().zip(self.scores.as_chunks_mut::<KEYS>().0.iter_mut()) {
                for (row, values) in scores.iter_mut().zip(dot::<V>(keys, &self.queries)) {
                    store(row, values);
                }
            }
            let decay = softmax::<V>(&mut self.scores[..live], &mut self.max, &mut self.sum);
            for (values, ctx) in v.iter().zip(self.context.as_chunks_mut::<KEYS>().0.iter_mut()) {
                for (out, update) in ctx.iter_mut().zip(dot::<V>(&values[..live], &self.scores[..live])) {
                    let mut next = update;
                    for i in 0..V {
                        next[i] = _mm512_add_ps(_mm512_mul_ps(load(out, i), decay[i]), next[i]);
                    }
                    store(out, next);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn visit_avx2<const Q1: usize, const Q2: usize>(
        &mut self,
        k: &[KeyPanel],
        v: &[ValuePanel; DIM / KEYS],
        live: usize,
    ) {
        let mut decay = [_mm256_setzero_ps(); 6];
        // SAFETY: see visit(). Q1 in 1..=3 and Q1 + Q2 <= 6, so every 8-lane vector index is in 0..6.
        // Each key or value panel is split into 4-row groups (or 8x1 when Q == 1) to stay within
        // 16 YMM registers while keeping exact per-lane FMA reduction order.
        unsafe {
            for (keys, scores) in k.iter().zip(self.scores.as_chunks_mut::<KEYS>().0.iter_mut()) {
                score_panel_avx2::<Q1>(keys, &self.queries, scores, 0);
                if Q2 != 0 {
                    score_panel_avx2::<Q2>(keys, &self.queries, scores, Q1);
                }
            }
            softmax_avx2(&mut self.scores[..live], &mut self.max, &mut self.sum, &mut decay[..Q1 + Q2]);
            for (values, ctx) in v.iter().zip(self.context.as_chunks_mut::<KEYS>().0.iter_mut()) {
                context_panel_avx2::<Q1>(&values[..live], &self.scores[..live], ctx, &decay[..Q1], 0);
                if Q2 != 0 {
                    context_panel_avx2::<Q2>(&values[..live], &self.scores[..live], ctx, &decay[Q1..Q1 + Q2], Q1);
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn load(row: &Lanes, n: usize) -> __m512 {
    // SAFETY: every caller uses only vector indices 0..3.
    unsafe { _mm512_load_ps(row.0.as_ptr().add(n * 16)) }
}

#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn store<const V: usize>(row: &mut Lanes, x: [__m512; V]) {
    // SAFETY: V never exceeds the three aligned vectors in a row.
    unsafe {
        for (i, x) in x.into_iter().enumerate() {
            _mm512_store_ps(row.0.as_mut_ptr().add(i * 16), x);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn dot<const V: usize>(a: &[[f32; KEYS]], b: &[Lanes]) -> [[__m512; V]; KEYS] {
    let z = _mm512_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = ([z; V], [z; V], [z; V], [z; V]);
    let (mut a4, mut a5, mut a6, mut a7) = ([z; V], [z; V], [z; V], [z; V]);
    // SAFETY: the input rows all cover the length of b. V is at most three.
    unsafe {
        for (a, row) in a.iter().zip(b) {
            let mut b = [z; V];
            for (i, v) in b.iter_mut().enumerate() {
                *v = load(row, i);
            }
            macro_rules! accum {
                ($acc:ident, $i:literal) => {
                    let v = _mm512_set1_ps(a[$i]);
                    for i in 0..V {
                        $acc[i] = _mm512_fmadd_ps(v, b[i], $acc[i]);
                    }
                };
            }
            accum!(a0, 0);
            accum!(a1, 1);
            accum!(a2, 2);
            accum!(a3, 3);
            accum!(a4, 4);
            accum!(a5, 5);
            accum!(a6, 6);
            accum!(a7, 7);
        }
    }
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn softmax<const V: usize>(scores: &mut [Lanes], max: &mut Lanes, sum: &mut Lanes) -> [__m512; V] {
    let mut decay = [_mm512_setzero_ps(); V];
    // SAFETY: V is at most three, and each score and state contains three aligned vectors.
    unsafe {
        for (i, decay) in decay.iter_mut().enumerate() {
            let previous = load(max, i);
            let peak = scores.iter().map(|row| load(row, i)).fold(previous, |a, b| _mm512_max_ps(b, a));
            let diff = _mm512_sub_ps(previous, peak);
            let live = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(diff, _mm512_set1_ps(-87.3));
            *decay = _mm512_maskz_mov_ps(live, exp16(diff));
            _mm512_store_ps(max.0.as_mut_ptr().add(i * 16), peak);
            let mut s = [_mm512_setzero_ps(); 8];
            let (groups, tail) = scores.as_chunks_mut::<8>();
            for rows in groups {
                for (s, row) in s.iter_mut().zip(rows) {
                    let p = exp16(_mm512_sub_ps(load(row, i), peak));
                    _mm512_store_ps(row.0.as_mut_ptr().add(i * 16), p);
                    *s = _mm512_add_ps(*s, p);
                }
            }
            let add = _mm512_add_ps;
            let mut subtotal = add(add(add(s[0], s[4]), add(s[2], s[6])), add(add(s[1], s[5]), add(s[3], s[7])));
            for row in tail {
                let p = exp16(_mm512_sub_ps(load(row, i), peak));
                _mm512_store_ps(row.0.as_mut_ptr().add(i * 16), p);
                subtotal = add(subtotal, p);
            }
            let total = add(_mm512_mul_ps(load(sum, i), *decay), subtotal);
            _mm512_store_ps(sum.0.as_mut_ptr().add(i * 16), total);
        }
    }
    decay
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn load256(row: &Lanes, n: usize) -> __m256 {
    // SAFETY: every caller uses only vector indices 0..6, and Lanes is 64-byte aligned.
    unsafe { _mm256_load_ps(row.0.as_ptr().add(n * 8)) }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn store256<const Q: usize>(row: &mut Lanes, q_off: usize, x: [__m256; Q]) {
    // SAFETY: caller ensures q_off + Q <= 6, covering aligned 256-bit vectors in Lanes.
    unsafe {
        for (i, x) in x.into_iter().enumerate() {
            _mm256_store_ps(row.0.as_mut_ptr().add((q_off + i) * 8), x);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot8_avx2_1(a: &[[f32; KEYS]], b: &[Lanes], q_off: usize) -> [__m256; KEYS] {
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (mut a4, mut a5, mut a6, mut a7) = (z, z, z, z);
    // SAFETY: a and b have matching lengths and q_off < 6.
    unsafe {
        for (a, row) in a.iter().zip(b) {
            let bv = load256(row, q_off);
            a0 = _mm256_fmadd_ps(_mm256_set1_ps(a[0]), bv, a0);
            a1 = _mm256_fmadd_ps(_mm256_set1_ps(a[1]), bv, a1);
            a2 = _mm256_fmadd_ps(_mm256_set1_ps(a[2]), bv, a2);
            a3 = _mm256_fmadd_ps(_mm256_set1_ps(a[3]), bv, a3);
            a4 = _mm256_fmadd_ps(_mm256_set1_ps(a[4]), bv, a4);
            a5 = _mm256_fmadd_ps(_mm256_set1_ps(a[5]), bv, a5);
            a6 = _mm256_fmadd_ps(_mm256_set1_ps(a[6]), bv, a6);
            a7 = _mm256_fmadd_ps(_mm256_set1_ps(a[7]), bv, a7);
        }
    }
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_avx2<const Q: usize>(a: &[[f32; KEYS]], b: &[Lanes], k_off: usize, q_off: usize) -> [[__m256; Q]; 4] {
    let z = _mm256_setzero_ps();
    let (mut a0, mut a1, mut a2, mut a3) = ([z; Q], [z; Q], [z; Q], [z; Q]);
    // SAFETY: a and b have matching lengths, k_off + 4 <= KEYS, and q_off + Q <= 6.
    unsafe {
        for (a, row) in a.iter().zip(b) {
            let mut bv = [z; Q];
            for (i, v) in bv.iter_mut().enumerate() {
                *v = load256(row, q_off + i);
            }
            macro_rules! accum {
                ($acc:ident, $k:expr) => {
                    let v = _mm256_set1_ps(a[k_off + $k]);
                    for (acc, &b_lane) in $acc.iter_mut().zip(&bv) {
                        *acc = _mm256_fmadd_ps(v, b_lane, *acc);
                    }
                };
            }
            accum!(a0, 0);
            accum!(a1, 1);
            accum!(a2, 2);
            accum!(a3, 3);
        }
    }
    [a0, a1, a2, a3]
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn score_panel_avx2<const Q: usize>(
    keys: &KeyPanel,
    queries: &[Lanes; DIM],
    scores: &mut [Lanes; KEYS],
    q_off: usize,
) {
    // SAFETY: q_off + Q <= 6 and scores has KEYS = 8 rows.
    unsafe {
        if Q == 1 {
            for (row, value) in scores.iter_mut().zip(dot8_avx2_1(keys, queries, q_off)) {
                store256(row, q_off, [value]);
            }
            return;
        }
        for k_off in [0usize, 4usize] {
            for (row, values) in scores[k_off..k_off + 4].iter_mut().zip(dot4_avx2::<Q>(keys, queries, k_off, q_off)) {
                store256(row, q_off, values);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn context_panel_avx2<const Q: usize>(
    values: &[[f32; KEYS]],
    scores: &[Lanes],
    ctx: &mut [Lanes; KEYS],
    decay: &[__m256],
    q_off: usize,
) {
    // SAFETY: q_off + Q <= 6, decay.len() == Q, values.len() == scores.len(), and ctx has KEYS = 8 rows.
    unsafe {
        if Q == 1 {
            let d = decay[0];
            for (out, update) in ctx.iter_mut().zip(dot8_avx2_1(values, scores, q_off)) {
                let next = _mm256_add_ps(_mm256_mul_ps(load256(out, q_off), d), update);
                store256(out, q_off, [next]);
            }
            return;
        }
        for k_off in [0usize, 4usize] {
            for (out, update) in ctx[k_off..k_off + 4].iter_mut().zip(dot4_avx2::<Q>(values, scores, k_off, q_off)) {
                let mut next = update;
                for i in 0..Q {
                    next[i] = _mm256_add_ps(_mm256_mul_ps(load256(out, q_off + i), decay[i]), next[i]);
                }
                store256(out, q_off, next);
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_avx2(scores: &mut [Lanes], max: &mut Lanes, sum: &mut Lanes, decay: &mut [__m256]) {
    // SAFETY: decay.len() <= 6, and each score and state row holds six aligned 256-bit vectors.
    unsafe {
        for (i, decay) in decay.iter_mut().enumerate() {
            let previous = load256(max, i);
            let peak = scores.iter().map(|row| load256(row, i)).fold(previous, |a, b| _mm256_max_ps(b, a));
            let diff = _mm256_sub_ps(previous, peak);
            let live = _mm256_cmp_ps::<_CMP_GT_OQ>(diff, _mm256_set1_ps(-87.3));
            *decay = _mm256_and_ps(exp8(diff), live);
            _mm256_store_ps(max.0.as_mut_ptr().add(i * 8), peak);
            let mut s = [_mm256_setzero_ps(); 8];
            let (groups, tail) = scores.as_chunks_mut::<8>();
            for rows in groups {
                for (s, row) in s.iter_mut().zip(rows) {
                    let p = exp8(_mm256_sub_ps(load256(row, i), peak));
                    _mm256_store_ps(row.0.as_mut_ptr().add(i * 8), p);
                    *s = _mm256_add_ps(*s, p);
                }
            }
            let add = _mm256_add_ps;
            let mut subtotal = add(add(add(s[0], s[4]), add(s[2], s[6])), add(add(s[1], s[5]), add(s[3], s[7])));
            for row in tail {
                let p = exp8(_mm256_sub_ps(load256(row, i), peak));
                _mm256_store_ps(row.0.as_mut_ptr().add(i * 8), p);
                subtotal = add(subtotal, p);
            }
            let total = add(_mm256_mul_ps(load256(sum, i), *decay), subtotal);
            _mm256_store_ps(sum.0.as_mut_ptr().add(i * 8), total);
        }
    }
}
