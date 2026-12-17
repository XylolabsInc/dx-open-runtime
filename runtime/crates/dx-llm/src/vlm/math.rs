// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host math of the VLM text decoders in the evaluation order of the C++ `dx_open_vlm`
//! (GCC 15, `-O3 -march=native -fopenmp` on the Zen 5 DX-M1 hosts), read from its object
//! code: [`dot`] runs 16 lanes as in [`kernels::dot`], [`dot_bf`] 32, RMSNorm sums squares
//! in f64, the softmax total is f64, and each `a + b * c` is fused or not exactly where that
//! build fuses it.

use crate::kernels::{self, bf16};
use std::hint::black_box;

pub use kernels::{argmax, dot};

/// Lanes of [`dot_bf`]: GCC vectorises its 16-bit loads 32 at a time.
const BF_LANES: usize = 32;

/// Dot product with a bfloat16 row, as the C++ runner's dense host check builds it: 32
/// lanes of fused multiply-adds, the tail added to lane 0 as rounded products, the lanes
/// summed in order from zero.
#[inline]
pub fn dot_bf(a: &[f32], b: &[u16]) -> f32 {
    let (xs, x_tail) = a.as_chunks::<BF_LANES>();
    let (ys, y_tail) = b[..a.len()].as_chunks::<BF_LANES>();
    let mut lanes = [0.0f32; BF_LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..BF_LANES {
            lanes[l] = x[l].mul_add(bf16(y[l]), lanes[l]);
        }
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        lanes[0] += x * bf16(*y);
    }
    let mut sum = 0.0f32;
    for l in black_box(lanes) {
        sum += l;
    }
    sum
}

/// `1 / sqrt(mean(x^2) + eps)` with the squares summed in order in f64.
#[inline]
fn rms_gain(x: &[f32], eps: f32) -> f32 {
    let mut ss = 0.0f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    (1.0 / (ss / x.len() as f64 + f64::from(eps)).sqrt()) as f32
}

/// RMSNorm into `out`: `(x * g) * w`, or `x * g` without a weight.
#[inline]
pub fn rms(x: &[f32], w: Option<&[f32]>, out: &mut [f32], eps: f32) {
    let g = rms_gain(x, eps);
    match w {
        Some(w) => {
            for ((o, &v), &w) in out.iter_mut().zip(x).zip(w) {
                *o = (v * g) * w;
            }
        }
        None => {
            for (o, &v) in out.iter_mut().zip(x) {
                *o = v * g;
            }
        }
    }
}

/// [`rms`] in place.
#[inline]
pub fn rms_in_place(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let g = rms_gain(x, eps);
    match w {
        Some(w) => {
            for (v, &w) in x.iter_mut().zip(w) {
                *v = (*v * g) * w;
            }
        }
        None => {
            for v in x.iter_mut() {
                *v *= g;
            }
        }
    }
}

/// [`rms`] selecting exact or fast SIMD reduction.
#[inline]
pub fn rms_mode(fast: bool, x: &[f32], w: Option<&[f32]>, out: &mut [f32], eps: f32) {
    if fast {
        crate::host_simd::rms_fast(x, w, out, eps);
    } else {
        rms(x, w, out, eps);
    }
}

/// [`rms_in_place`] selecting exact or fast SIMD reduction.
#[inline]
pub fn rms_in_place_mode(fast: bool, x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    if fast {
        crate::host_simd::rms_in_place_fast(x, w, eps);
    } else {
        rms_in_place(x, w, eps);
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `sqrt(2 / pi)` as the C++ float literal `0.7978845608028654f`.
#[allow(clippy::excessive_precision)]
const GELU_SCALE: f32 = 0.797_884_560_802_865_4;

/// `0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))`, the cubic term fused into the sum.
#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    let inner = ((0.044_715f32 * x) * x).mul_add(x, x);
    (0.5 * x) * (1.0 + (GELU_SCALE * inner).tanh())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// Rotate-half RoPE tables for one position: `cos` and `sin` of `pos * inv[i]`.
#[derive(Debug, Default)]
pub struct Rope {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

impl Rope {
    pub fn set(&mut self, inv: &[f32], pos: usize) {
        self.cos.resize(inv.len(), 0.0);
        self.sin.resize(inv.len(), 0.0);
        for ((c, s), &f) in self.cos.iter_mut().zip(self.sin.iter_mut()).zip(inv) {
            (*s, *c) = dx_uapi::sincosf(pos as f32 * f);
        }
    }

    /// Rotate the first `2 * cos.len()` values of one head.
    #[inline]
    pub fn apply(&self, v: &mut [f32]) {
        kernels::rotate(&mut v[..2 * self.cos.len()], &self.cos, &self.sin);
    }
}

/// Precomputed rotate-half RoPE tables for positions `0..rows`, using the exact same
/// `dx_uapi::sincosf(pos as f32 * f)` evaluation as [`Rope::set`].
#[derive(Debug, Default)]
pub struct RopeTable {
    half: usize,
    rows: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Cap eager table precomputation at 8,192 positions (~4 MiB for `half=64`); longer
/// positions compute on demand via [`Rope::set`].
const MAX_PRECOMPUTED_ROPE_ROWS: usize = 8192;

impl RopeTable {
    pub fn new(inv: &[f32], context: usize) -> Self {
        let half = inv.len();
        let max_rows = (16 * 1024 * 1024usize).checked_div(half).map_or(0, |r| r.min(MAX_PRECOMPUTED_ROPE_ROWS));
        let rows = context.min(max_rows);
        let len = rows.checked_mul(half).unwrap_or(0);
        let mut cos = vec![0.0f32; len];
        let mut sin = vec![0.0f32; len];
        for pos in 0..rows {
            let p = pos as f32;
            let c_row = &mut cos[pos * half..(pos + 1) * half];
            let s_row = &mut sin[pos * half..(pos + 1) * half];
            for ((c, s), &f) in c_row.iter_mut().zip(s_row.iter_mut()).zip(inv) {
                (*s, *c) = dx_uapi::sincosf(p * f);
            }
        }
        Self { half, rows, cos, sin }
    }

    #[inline]
    pub fn get(&self, pos: usize) -> Option<(&[f32], &[f32])> {
        if pos < self.rows {
            let at = pos * self.half;
            Some((&self.cos[at..at + self.half], &self.sin[at..at + self.half]))
        } else {
            None
        }
    }

    /// Populate `rope` from the precomputed table when in range, otherwise compute directly.
    #[inline]
    pub fn fill(&self, pos: usize, inv: &[f32], rope: &mut Rope) {
        if let Some((c, s)) = self.get(pos) {
            rope.cos.resize(c.len(), 0.0);
            rope.sin.resize(s.len(), 0.0);
            rope.cos.copy_from_slice(c);
            rope.sin.copy_from_slice(s);
        } else {
            rope.set(inv, pos);
        }
    }

    /// Rotate the first `2 * half` elements of `v` at `pos` with zero transcendental calls
    /// when `pos` is in the table.
    #[inline]
    pub fn apply(&self, pos: usize, inv: &[f32], fallback: &mut Rope, v: &mut [f32]) {
        if let Some((c, s)) = self.get(pos) {
            kernels::rotate(&mut v[..2 * self.half], c, s);
        } else {
            fallback.set(inv, pos);
            fallback.apply(v);
        }
    }
}

/// Causal softmax attention of one query head over a ring of `slots` cached positions.
/// `keys` and `values` start at the head's group; row `slot` begins at `slot * stride`.
/// Scores are [`dot`] times `scale` (4 keys per call over contiguous ring spans, bit-identical
/// to [`dot`]), the total is summed in order in f64, and the value rows accumulate with fused
/// multiply-adds.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    stride: usize,
    slots: usize,
    pos: usize,
    window: usize,
    scale: f32,
    probs: &mut [f32],
    out: &mut [f32],
) {
    attend_cached(q, keys, values, stride, slots, pos, window, scale, probs, out);
}

pub(super) trait KvValue: Copy + Default + Send + Sync {
    fn encode(x: f32) -> Self;
    fn score(query: &[f32], key: &[Self]) -> f32;
    fn score4(query: &[f32], keys: [&[Self]; 4]) -> [f32; 4] {
        [
            Self::score(query, keys[0]),
            Self::score(query, keys[1]),
            Self::score(query, keys[2]),
            Self::score(query, keys[3]),
        ]
    }
    fn accumulate(gain: f32, value: &[Self], out: &mut [f32]);
}

impl KvValue for f32 {
    fn encode(x: f32) -> Self {
        x
    }

    fn score(query: &[f32], key: &[Self]) -> f32 {
        dot(query, key)
    }

    fn score4(query: &[f32], keys: [&[Self]; 4]) -> [f32; 4] {
        kernels::dot4(query, keys)
    }

    fn accumulate(gain: f32, value: &[Self], out: &mut [f32]) {
        kernels::axpy(gain, value, out);
    }
}

impl KvValue for u16 {
    fn encode(x: f32) -> Self {
        let bits = x.to_bits();
        if x.is_nan() {
            return (bits >> 16) as u16 | 0x0040;
        }
        // Round bfloat16 to nearest, breaking ties toward the even mantissa.
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    fn score(query: &[f32], key: &[Self]) -> f32 {
        dot_bf(query, key)
    }

    fn accumulate(gain: f32, value: &[Self], out: &mut [f32]) {
        for (o, &v) in out.iter_mut().zip(value) {
            *o = gain.mul_add(kernels::bf16(v), *o);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend_cached<T: KvValue>(
    q: &[f32],
    keys: &[T],
    values: &[T],
    stride: usize,
    slots: usize,
    pos: usize,
    window: usize,
    scale: f32,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let hd = q.len();
    let count = (pos + 1).min(window);
    if count == 0 || slots == 0 {
        out.fill(0.0);
        return;
    }
    let start = pos + 1 - count;
    let ring_start = start % slots;
    let first = count.min(slots - ring_start);
    let second = count - first;
    let probs = &mut probs[..count];
    let mut peak = f32::NEG_INFINITY;
    let mut score_span = |base_slot: usize, dst: &mut [f32]| {
        let (blocks, tail) = dst.as_chunks_mut::<4>();
        for (bi, pb) in blocks.iter_mut().enumerate() {
            let s0 = (base_slot + bi * 4) * stride;
            let k = [
                &keys[s0..s0 + hd],
                &keys[s0 + stride..s0 + stride + hd],
                &keys[s0 + 2 * stride..s0 + 2 * stride + hd],
                &keys[s0 + 3 * stride..s0 + 3 * stride + hd],
            ];
            for (p, s) in pb.iter_mut().zip(T::score4(q, k)) {
                *p = s * scale;
                if peak < *p {
                    peak = *p;
                }
            }
        }
        let tail_base = base_slot + blocks.len() * 4;
        for (ti, p) in tail.iter_mut().enumerate() {
            let slot = (tail_base + ti) * stride;
            *p = T::score(q, &keys[slot..slot + hd]) * scale;
            if peak < *p {
                peak = *p;
            }
        }
    };
    score_span(ring_start, &mut probs[..first]);
    if second > 0 {
        score_span(0, &mut probs[first..]);
    }
    let mut total = 0.0f64;
    for p in probs.iter_mut() {
        *p = (*p - peak).exp();
        total += f64::from(*p);
    }
    let inv = (1.0 / total) as f32;
    out.fill(0.0);
    for (j, &p) in probs[..first].iter().enumerate() {
        let slot = (ring_start + j) * stride;
        T::accumulate(p * inv, &values[slot..slot + hd], out);
    }
    for (j, &p) in probs[first..].iter().enumerate() {
        let slot = j * stride;
        T::accumulate(p * inv, &values[slot..slot + hd], out);
    }
}

/// Fast SIMD causal attention over a ring of `slots` cached positions: 4-way SIMD dot
/// products, 8-lane polynomial softmax, and 4-way SIMD value accumulation.
#[allow(clippy::too_many_arguments)]
pub fn attend_fast(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    stride: usize,
    slots: usize,
    pos: usize,
    window: usize,
    scale: f32,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let hd = q.len();
    let count = (pos + 1).min(window);
    if count == 0 || slots == 0 {
        out.fill(0.0);
        return;
    }
    let start = pos + 1 - count;
    let ring_start = start % slots;
    let first = count.min(slots - ring_start);
    let second = count - first;
    let probs = &mut probs[..count];
    let score_span = |base_slot: usize, dst: &mut [f32]| {
        let (blocks, tail) = dst.as_chunks_mut::<4>();
        for (bi, pb) in blocks.iter_mut().enumerate() {
            let s0 = (base_slot + bi * 4) * stride;
            let k = [
                &keys[s0..s0 + hd],
                &keys[s0 + stride..s0 + stride + hd],
                &keys[s0 + 2 * stride..s0 + 2 * stride + hd],
                &keys[s0 + 3 * stride..s0 + 3 * stride + hd],
            ];
            for (p, s) in pb.iter_mut().zip(crate::host_simd::dot4_f32_fast(q, k)) {
                *p = s * scale;
            }
        }
        let tail_base = base_slot + blocks.len() * 4;
        for (ti, p) in tail.iter_mut().enumerate() {
            let slot = (tail_base + ti) * stride;
            *p = crate::host_simd::dot_f32_fast(q, &keys[slot..slot + hd]) * scale;
        }
    };
    score_span(ring_start, &mut probs[..first]);
    if second > 0 {
        score_span(0, &mut probs[first..]);
    }
    crate::host_simd::softmax_fast_in_place(probs);
    out.fill(0.0);
    let accum_span = |base_slot: usize, weights: &[f32], out: &mut [f32]| {
        let (blocks, tail) = weights.as_chunks::<4>();
        for (bi, &pb) in blocks.iter().enumerate() {
            let s0 = (base_slot + bi * 4) * stride;
            let v = [
                &values[s0..s0 + hd],
                &values[s0 + stride..s0 + stride + hd],
                &values[s0 + 2 * stride..s0 + 2 * stride + hd],
                &values[s0 + 3 * stride..s0 + 3 * stride + hd],
            ];
            crate::host_simd::axpy4_f32(pb, v, out);
        }
        let tail_base = base_slot + blocks.len() * 4;
        for (ti, &p) in tail.iter().enumerate() {
            let slot = (tail_base + ti) * stride;
            kernels::axpy(p, &values[slot..slot + hd], out);
        }
    };
    accum_span(ring_start, &probs[..first], out);
    if second > 0 {
        accum_span(0, &probs[first..], out);
    }
}

/// Dispatch [`attend`] (exact) or [`attend_fast`] (SIMD fast-math).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn attend_mode(
    fast: bool,
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    stride: usize,
    slots: usize,
    pos: usize,
    window: usize,
    scale: f32,
    probs: &mut [f32],
    out: &mut [f32],
) {
    if fast {
        attend_fast(q, keys, values, stride, slots, pos, window, scale, probs, out);
    } else {
        attend(q, keys, values, stride, slots, pos, window, scale, probs, out);
    }
}

/// `std::nth_element` of libstdc++ (GCC 15) on indices, ordered by `before`: the `nth`
/// element lands at its sorted place with every earlier element not after it. The exact
/// permutation matters because callers read the first `nth` indices in order.
pub fn nth_element(v: &mut [usize], nth: usize, before: &impl Fn(usize, usize) -> bool) {
    let n = v.len();
    if n == 0 || nth == n {
        return;
    }
    let depth = 2 * (usize::BITS - 1 - n.leading_zeros()) as usize;
    introselect(v, 0, nth, n, depth, before);
}

fn introselect(
    v: &mut [usize],
    mut first: usize,
    nth: usize,
    mut last: usize,
    mut depth: usize,
    before: &impl Fn(usize, usize) -> bool,
) {
    while last - first > 3 {
        if depth == 0 {
            heap_select(v, first, nth + 1, last, before);
            v.swap(first, nth);
            return;
        }
        depth -= 1;
        let cut = partition_pivot(v, first, last, before);
        if cut <= nth {
            first = cut;
        } else {
            last = cut;
        }
    }
    insertion_sort(v, first, last, before);
}

fn partition_pivot(v: &mut [usize], first: usize, last: usize, before: &impl Fn(usize, usize) -> bool) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, before);
    let pivot = v[first];
    let (mut lo, mut hi) = (first + 1, last);
    loop {
        while before(v[lo], pivot) {
            lo += 1;
        }
        hi -= 1;
        while before(pivot, v[hi]) {
            hi -= 1;
        }
        if lo >= hi {
            return lo;
        }
        v.swap(lo, hi);
        lo += 1;
    }
}

fn move_median_to_first(
    v: &mut [usize],
    result: usize,
    a: usize,
    b: usize,
    c: usize,
    before: &impl Fn(usize, usize) -> bool,
) {
    let pick = if before(v[a], v[b]) {
        if before(v[b], v[c]) {
            b
        } else if before(v[a], v[c]) {
            c
        } else {
            a
        }
    } else if before(v[a], v[c]) {
        a
    } else if before(v[b], v[c]) {
        c
    } else {
        b
    };
    v.swap(result, pick);
}

fn insertion_sort(v: &mut [usize], first: usize, last: usize, before: &impl Fn(usize, usize) -> bool) {
    if first == last {
        return;
    }
    for i in first + 1..last {
        let val = v[i];
        if before(val, v[first]) {
            v.copy_within(first..i, first + 1);
            v[first] = val;
        } else {
            let mut j = i;
            while before(val, v[j - 1]) {
                v[j] = v[j - 1];
                j -= 1;
            }
            v[j] = val;
        }
    }
}

fn heap_select(v: &mut [usize], first: usize, middle: usize, last: usize, before: &impl Fn(usize, usize) -> bool) {
    make_heap(v, first, middle, before);
    for i in middle..last {
        if before(v[i], v[first]) {
            // __pop_heap(first, middle, i): the heap top goes to i, i's value sifts in.
            let value = v[i];
            v[i] = v[first];
            adjust_heap(v, first, 0, middle - first, value, before);
        }
    }
}

fn make_heap(v: &mut [usize], first: usize, last: usize, before: &impl Fn(usize, usize) -> bool) {
    let len = last - first;
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[first + parent];
        adjust_heap(v, first, parent, len, value, before);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

/// libstdc++ `__adjust_heap`: sift the hole at `hole` down to a leaf, then push `value` up.
fn adjust_heap(
    v: &mut [usize],
    first: usize,
    mut hole: usize,
    len: usize,
    value: usize,
    before: &impl Fn(usize, usize) -> bool,
) {
    let top = hole;
    let mut child = hole;
    while child < (len - 1) / 2 {
        child = 2 * (child + 1);
        if before(v[first + child], v[first + child - 1]) {
            child -= 1;
        }
        v[first + hole] = v[first + child];
        hole = child;
    }
    if len & 1 == 0 && child == (len - 2) / 2 {
        child = 2 * (child + 1);
        v[first + hole] = v[first + child - 1];
        hole = child - 1;
    }
    // __push_heap
    let mut parent = (hole.wrapping_sub(1)) / 2;
    while hole > top && before(v[first + parent], value) {
        v[first + hole] = v[first + parent];
        hole = parent;
        parent = (hole.wrapping_sub(1)) / 2;
    }
    v[first + hole] = value;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nth_element_partitions() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for n in [1usize, 2, 3, 4, 5, 17, 100, 1000] {
            let keys: Vec<u64> = (0..n)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed % 50
                })
                .collect();
            for nth in [0, n / 3, n - 1] {
                let mut v: Vec<usize> = (0..n).collect();
                let before = |a: usize, b: usize| keys[a] > keys[b];
                nth_element(&mut v, nth, &before);
                let mut sorted = v.clone();
                sorted.sort_by(|&a, &b| keys[b].cmp(&keys[a]));
                assert_eq!(keys[v[nth]], keys[sorted[nth]]);
                assert!(v[..nth].iter().all(|&i| keys[i] >= keys[v[nth]]));
                assert!(v[nth..].iter().all(|&i| keys[i] <= keys[v[nth]]));
            }
        }
    }

    #[test]
    fn gelu_and_rms() {
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-5);
        let mut x = [3.0f32, 4.0];
        rms_in_place(&mut x, None, 0.0);
        assert!((x[0] - 0.848_528_1).abs() < 1e-6);
    }

    #[test]
    fn rope_table_is_bit_exact_with_dynamic_rope_set() {
        let inv: Vec<f32> = (0..64).map(|i| 1.0 / 1_000_000.0f32.powf(2.0 * i as f32 / 128.0)).collect();
        let table = RopeTable::new(&inv, 256);
        let (mut dyn_rope, mut tab_rope) = (Rope::default(), Rope::default());
        for pos in [0, 1, 7, 63, 128, 255, 512] {
            dyn_rope.set(&inv, pos);
            table.fill(pos, &inv, &mut tab_rope);
            assert_eq!(
                dyn_rope.cos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                tab_rope.cos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "cos mismatch at pos={pos}"
            );
            assert_eq!(
                dyn_rope.sin.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                tab_rope.sin.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "sin mismatch at pos={pos}"
            );
        }
    }

    #[test]
    fn ring_split_attend_is_bit_exact_and_attend_fast_matches() {
        let (hd, kv, slots) = (64usize, 2usize, 16usize);
        let stride = kv * hd;
        let mut seed = 12345u32;
        let mut next = |scale: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * scale
        };
        let q: Vec<f32> = (0..hd).map(|_| next(1.0)).collect();
        let keys: Vec<f32> = (0..slots * stride).map(|_| next(0.8)).collect();
        let values: Vec<f32> = (0..slots * stride).map(|_| next(1.2)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        for pos in [0usize, 3, 7, 15, 16, 19, 25, 39] {
            let count = (pos + 1).min(slots);
            let start = pos + 1 - count;
            // Naive modulo reference matching the original single-key loop.
            let mut ref_probs = vec![0.0f32; count];
            let mut peak = f32::NEG_INFINITY;
            for (j, p) in ref_probs.iter_mut().enumerate() {
                let slot = (start + j) % slots * stride;
                *p = dot(&q, &keys[slot..slot + hd]) * scale;
                peak = if peak < *p { *p } else { peak };
            }
            let mut total = 0.0f64;
            for p in &mut ref_probs {
                *p = (*p - peak).exp();
                total += f64::from(*p);
            }
            let inv = (1.0 / total) as f32;
            let mut ref_out = vec![0.0f32; hd];
            for (j, &p) in ref_probs.iter().enumerate() {
                let slot = (start + j) % slots * stride;
                kernels::axpy(p * inv, &values[slot..slot + hd], &mut ref_out);
            }

            let mut probs = vec![0.0f32; slots];
            let mut out = vec![0.0f32; hd];
            attend(&q, &keys, &values, stride, slots, pos, slots, scale, &mut probs, &mut out);
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "ring-split attend drifted at pos={pos}"
            );

            let mut fast_out = vec![0.0f32; hd];
            attend_fast(&q, &keys, &values, stride, slots, pos, slots, scale, &mut probs, &mut fast_out);
            let max_err = fast_out.iter().zip(&ref_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 2e-5, "attend_fast max_err={max_err} at pos={pos}");
        }
    }
}
