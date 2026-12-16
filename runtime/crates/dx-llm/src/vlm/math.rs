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

/// Causal softmax attention of one query head over a ring of `slots` cached positions.
/// `keys` and `values` start at the head's group; row `slot` begins at `slot * stride`.
/// Scores are [`dot`] times `scale`, the total is summed in order in f64, and the value
/// rows accumulate with fused multiply-adds.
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
    fn accumulate(gain: f32, value: &[Self], out: &mut [f32]);
}

impl KvValue for f32 {
    fn encode(x: f32) -> Self {
        x
    }

    fn score(query: &[f32], key: &[Self]) -> f32 {
        dot(query, key)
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
    let start = pos + 1 - count;
    let probs = &mut probs[..count];
    let mut peak = f32::NEG_INFINITY;
    for (j, p) in probs.iter_mut().enumerate() {
        let slot = (start + j) % slots * stride;
        *p = T::score(q, &keys[slot..slot + hd]) * scale;
        peak = if peak < *p { *p } else { peak };
    }
    let mut total = 0.0f64;
    for p in probs.iter_mut() {
        *p = (*p - peak).exp();
        total += f64::from(*p);
    }
    let inv = (1.0 / total) as f32;
    out.fill(0.0);
    for (j, &p) in probs.iter().enumerate() {
        let slot = (start + j) % slots * stride;
        T::accumulate(p * inv, &values[slot..slot + hd], out);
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
}
