// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host math with a fixed evaluation order.
//!
//! Every reduction and fused multiply-add below is spelled out, so results do not depend
//! on the compiler or CPU. The order matches the C++ 3.0 runtime built as documented
//! (GCC, `-O3 -march=native -fopenmp-simd` on the Zen 5 DX-M1 hosts): `omp simd`
//! reductions there run 16 lanes, the loop tail lands in lane 0, and the lanes are summed
//! in index order. The dense decoders were compiled with FMA contraction, LFM3 without.

use std::hint::black_box;

pub(crate) fn fp24_trunc(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & !0xff)
}

/// Round a wide intermediate to 16 significant bits, ties to even. Forming the product
/// of two FP32 values in f64 is exact and avoids rounding it first to f32.
pub(crate) fn fp24_round_wide(v: f64) -> f32 {
    let u = v.to_bits();
    let (drop, half) = (1u64 << 37, 1u64 << 36);
    let rest = u & (drop - 1);
    let mut rounded = u - rest;
    if rest > half || (rest == half && rounded & drop != 0) {
        rounded += drop;
    }
    f64::from_bits(rounded) as f32
}

pub(crate) fn fp24_mul(a: f32, b: f32) -> f32 {
    fp24_round_wide(f64::from(a) * f64::from(b))
}

/// Lanes of every vectorised reduction.
pub const LANES: usize = 16;

/// Dense-decoder dot product: 16 f32 lanes of separately rounded products, the tail
/// fused into lane 0, lanes summed in order from zero.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (xs, x_tail) = a.as_chunks::<LANES>();
    let (ys, y_tail) = b[..a.len()].as_chunks::<LANES>();
    let mut lanes = [0.0f32; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[l] += x[l] * y[l];
        }
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        lanes[0] = x.mul_add(*y, lanes[0]);
    }
    // Keeping the lanes opaque makes LLVM sum them from memory like GCC does; it otherwise
    // spills the running sum around every add. The order and values are unchanged.
    let mut sum = 0.0f32;
    for l in black_box(lanes) {
        sum += l;
    }
    sum
}

/// Four [`dot`] products of `q` with `k[0..4]`, each in the order of [`dot`]. The four
/// in-order lane sums interleave, which hides their add latency.
#[inline]
pub fn dot4(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len();
    let (qs, q_tail) = q.as_chunks::<LANES>();
    let ks = k.map(|k| k[..n].as_chunks::<LANES>());
    let mut lanes = [[0.0f32; LANES]; 4];
    for (c, qc) in qs.iter().enumerate() {
        for (lane, (kc, _)) in lanes.iter_mut().zip(&ks) {
            let kc = &kc[c];
            for l in 0..LANES {
                lane[l] += qc[l] * kc[l];
            }
        }
    }
    // As in `dot`: the opaque lanes are summed from memory.
    let lanes = black_box(lanes);
    let mut sums = [0.0f32; 4];
    for ((sum, lane), (_, k_tail)) in sums.iter_mut().zip(&lanes).zip(&ks) {
        let mut first = lane[0];
        for (x, y) in q_tail.iter().zip(*k_tail) {
            first = x.mul_add(*y, first);
        }
        *sum += first;
    }
    for l in 1..LANES {
        for (sum, lane) in sums.iter_mut().zip(&lanes) {
            *sum += lane[l];
        }
    }
    sums
}

/// Fast-math dot product: SIMD fused lanes reduced as a tree.
/// Not bit-identical to [`dot`] (about 1 ulp per add of difference).
#[inline]
pub fn dot_fast(a: &[f32], b: &[f32]) -> f32 {
    crate::host_simd::dot_f32_fast(a, b)
}

/// [`rms`] with SIMD [`crate::host_simd::sum_sq_f32`].
#[inline]
pub fn rms_fast(input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    if input.is_empty() {
        return;
    }
    let factor = 1.0 / (crate::host_simd::sum_sq_f32(input) / input.len() as f32 + epsilon).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(input).zip(weight) {
        *o = (x * factor) * w;
    }
}

/// [`rms_in_place`] with SIMD [`crate::host_simd::sum_sq_f32`].
#[inline]
pub fn rms_in_place_fast(x: &mut [f32], weight: &[f32], epsilon: f32) {
    if x.is_empty() {
        return;
    }
    let factor = 1.0 / (crate::host_simd::sum_sq_f32(x) / x.len() as f32 + epsilon).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = (*v * factor) * w;
    }
}

/// Dense-decoder RMSNorm into `out`.
#[inline]
pub fn rms(input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    let factor = 1.0 / (dot(input, input) / input.len() as f32 + epsilon).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(input).zip(weight) {
        *o = (x * factor) * w;
    }
}

/// In-place dense-decoder RMSNorm.
#[inline]
pub fn rms_in_place(x: &mut [f32], weight: &[f32], epsilon: f32) {
    let factor = 1.0 / (dot(x, x) / x.len() as f32 + epsilon).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = (*v * factor) * w;
    }
}

/// Dense-decoder rotary embedding on one head (`cos`, `sin` hold `len / 2` values):
/// `x = fma(a, c, -(b * s))`, `y = fma(b, c, a * s)`.
#[inline]
pub fn rotate(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = v.len() / 2;
    let (lo, hi) = v.split_at_mut(half);
    for (((a, b), &c), &s) in lo.iter_mut().zip(hi.iter_mut()).zip(&cos[..half]).zip(&sin[..half]) {
        let (x, y) = (*a, *b);
        *a = x.mul_add(c, -(y * s));
        *b = y.mul_add(c, x * s);
    }
}

/// `r[i] = fma(p, v[i], r[i])`.
#[inline]
pub fn axpy(p: f32, v: &[f32], r: &mut [f32]) {
    for (r, &v) in r.iter_mut().zip(v) {
        *r = p.mul_add(v, *r);
    }
}

/// SiLU(gate) * up, evaluated as `(g / (1 + exp(-g))) * u`.
#[inline]
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = (g / (1.0 + (-g).exp())) * u;
    }
}

/// `max(1e-8, max |x[i] * s[i]|)`. A maximum does not depend on the order it is taken in
/// (NaN products are skipped either way), so 16 lanes run independently.
#[inline]
pub fn scaled_absmax(x: &[f32], s: &[f32]) -> f32 {
    let n = x.len().min(s.len());
    let (xs, x_tail) = x[..n].as_chunks::<LANES>();
    let (ss, s_tail) = s[..n].as_chunks::<LANES>();
    let mut lanes = [1.0e-8f32; LANES];
    for (xc, sc) in xs.iter().zip(ss) {
        for l in 0..LANES {
            let a = (xc[l] * sc[l]).abs();
            lanes[l] = if lanes[l] < a { a } else { lanes[l] };
        }
    }
    let mut gain = 1.0e-8f32;
    for (&x, &s) in x_tail.iter().zip(s_tail) {
        let a = (x * s).abs();
        if gain < a {
            gain = a;
        }
    }
    for v in lanes {
        if gain < v {
            gain = v;
        }
    }
    gain
}

/// Per-token input normalisation before an INT8 projection: `scaled = (x * s) * (1 / gain)`
/// where `gain = max(1e-8, max |x * s|)`. Returns the gain.
#[inline]
pub fn normalize(input: &[f32], scale: &[f32], scaled: &mut [f32]) -> f32 {
    let gain = scaled_absmax(input, scale);
    let inverse = 1.0 / gain;
    for ((o, &x), &s) in scaled.iter_mut().zip(input).zip(scale) {
        *o = (x * s) * inverse;
    }
    gain
}

/// Index of the first maximum (`x[0]` when it is NaN; later NaNs are skipped). The
/// maximum is found over 16 independent lanes first, which does not depend on order, then
/// the first index holding it.
#[inline]
pub fn argmax(x: &[f32]) -> usize {
    let first = x[0];
    if first.is_nan() {
        return 0;
    }
    let (blocks, tail) = x.as_chunks::<LANES>();
    let mut lanes = [first; LANES];
    for b in blocks {
        for l in 0..LANES {
            lanes[l] = if lanes[l] < b[l] { b[l] } else { lanes[l] };
        }
    }
    let mut high = first;
    for &v in lanes.iter().chain(tail) {
        if high < v {
            high = v;
        }
    }
    x.iter().position(|&v| v == high).unwrap_or(0)
}

/// Dense-decoder attention for one token. `queries` holds `heads` rows of `head_dim`;
/// `keys` and `values` are head-major caches (`kv_heads` blocks of equal length, each a
/// run of `head_dim` rows by position) and `probs.len()` positions are live; `out` receives
/// `heads` rows. Scores use [`dot`] (four positions per call), the softmax sums in order,
/// and values accumulate with [`axpy`]. With `fast`, scores use [`dot_fast`] and the
/// softmax [`exp_cephes`].
#[allow(clippy::too_many_arguments)]
pub fn attend(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    head_dim: usize,
    fast: bool,
) {
    let positions = probs.len();
    let heads = queries.len() / head_dim;
    for (head, result) in out[..heads * head_dim].chunks_exact_mut(head_dim).enumerate() {
        let (k, v) = head_kv(keys, values, heads, kv_heads, head_dim, positions, head);
        attend_head(&queries[head * head_dim..(head + 1) * head_dim], k, v, probs, result, fast);
    }
}

/// [`attend`] with the heads spread over `pool`; `probs` holds one row of `positions`
/// scores per head. Each head computes exactly as in [`attend`].
#[allow(clippy::too_many_arguments)]
pub fn attend_on(
    pool: &rayon::ThreadPool,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    positions: usize,
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    head_dim: usize,
    fast: bool,
) {
    use rayon::prelude::*;
    let heads = queries.len() / head_dim;
    pool.install(|| {
        out[..heads * head_dim]
            .par_chunks_mut(head_dim)
            .zip(probs[..heads * positions].par_chunks_mut(positions))
            .enumerate()
            .for_each(|(head, (result, p))| {
                let (k, v) = head_kv(keys, values, heads, kv_heads, head_dim, positions, head);
                attend_head(&queries[head * head_dim..(head + 1) * head_dim], k, v, p, result, fast);
            });
    });
}

/// The live key and value rows that query head `head` reads.
fn head_kv<'a>(
    keys: &'a [f32],
    values: &'a [f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    positions: usize,
    head: usize,
) -> (&'a [f32], &'a [f32]) {
    let block = keys.len() / kv_heads;
    let g = head / (heads / kv_heads) * block;
    (&keys[g..g + positions * head_dim], &values[g..g + positions * head_dim])
}

fn attend_head(query: &[f32], k: &[f32], v: &[f32], probs: &mut [f32], result: &mut [f32], fast: bool) {
    let head_dim = query.len();
    if head_dim == 0 || probs.is_empty() {
        result.fill(0.0);
        return;
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    if fast {
        let (blocks, tail) = probs.as_chunks_mut::<4>();
        let mut rows = k.chunks_exact(head_dim);
        for p in blocks {
            let r: [&[f32]; 4] = std::array::from_fn(|_| rows.next().unwrap_or(&[]));
            for (p, s) in p.iter_mut().zip(crate::host_simd::dot4_f32_fast(query, r)) {
                *p = s * scale;
            }
        }
        for (p, row) in tail.iter_mut().zip(rows) {
            *p = crate::host_simd::dot_f32_fast(query, row) * scale;
        }
        crate::host_simd::softmax_fast_in_place(probs);
        result.fill(0.0);
        let (p_blocks, p_tail) = probs.as_chunks::<4>();
        let mut v_rows = v.chunks_exact(head_dim);
        for &p in p_blocks {
            let vr: [&[f32]; 4] = std::array::from_fn(|_| v_rows.next().unwrap_or(&[]));
            crate::host_simd::axpy4_f32(p, vr, result);
        }
        for (&p, row) in p_tail.iter().zip(v_rows) {
            axpy(p, row, result);
        }
        return;
    }
    let (blocks, tail) = probs.as_chunks_mut::<4>();
    let mut rows = k.chunks_exact(head_dim);
    for p in blocks {
        let r: [&[f32]; 4] = std::array::from_fn(|_| rows.next().unwrap_or(&[]));
        for (p, s) in p.iter_mut().zip(dot4(query, r)) {
            *p = s * scale;
        }
    }
    for (p, row) in tail.iter_mut().zip(rows) {
        *p = dot(query, row) * scale;
    }
    let high = max(probs);
    let mut total = 0.0f32;
    for p in probs.iter_mut() {
        *p = (*p - high).exp();
        total += *p;
    }
    result.fill(0.0);
    for (&p, row) in probs.iter().zip(v.chunks_exact(head_dim)) {
        axpy(p / total, row, result);
    }
}

/// LFM3 attention for one token over head-major rings of `slots` cached positions per KV
/// head (`start` is the oldest live position): [`dot_f64`] scores, an f64 softmax total,
/// f64 value sums and a sigmoid output gate per head.
#[allow(clippy::too_many_arguments)]
pub fn attend_lfm3(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    slots: usize,
    start: usize,
) {
    const HEAD_DIM: usize = 128;
    let heads = queries.len() / HEAD_DIM;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for h in 0..heads {
        let base = h / (heads / kv_heads) * slots * HEAD_DIM;
        let q = &queries[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        for (j, p) in probs.iter_mut().enumerate() {
            let kv = base + (start + j) % slots * HEAD_DIM;
            *p = dot_f64(q, &keys[kv..kv + HEAD_DIM]) * scale;
        }
        let peak = max(probs);
        let mut total = 0.0f64;
        for p in probs.iter_mut() {
            *p = (*p - peak).exp();
            total += f64::from(*p);
        }
        let mut sum = [0.0f64; HEAD_DIM];
        for (j, &p) in probs.iter().enumerate() {
            let kv = base + (start + j) % slots * HEAD_DIM;
            let p = f64::from(p / total as f32);
            for (s, &v) in sum.iter_mut().zip(&values[kv..kv + HEAD_DIM]) {
                *s += p * f64::from(v);
            }
        }
        let gate = 1.0 / (1.0 + (-gates[h]).exp());
        for (o, &s) in out[h * HEAD_DIM..(h + 1) * HEAD_DIM].iter_mut().zip(&sum) {
            *o = s as f32 * gate;
        }
    }
}

/// Maximum element (the first one on ties).
#[inline]
pub fn max(x: &[f32]) -> f32 {
    x[argmax(x)]
}

/// Cephes-style `exp` of the LFM3 host kernels (about 2 ulp): the argument is clamped to
/// [-87.3, 88.3], split as `n ln 2 + r` with `n` rounded to even, and the degree-6
/// polynomial runs as fused multiply-adds. Each step is one lane of the 8-wide AVX2 code of
/// the shipped LFM3 runtime, so results match it bit for bit.
#[inline]
pub fn exp_cephes(x: f32) -> f32 {
    let x = if x > -87.3 { x } else { -87.3 };
    let x = if x < 88.3 { x } else { 88.3 };
    exp_cephes_normal(x)
}

#[inline]
#[allow(clippy::excessive_precision)] // the literals are the reference's float constants
pub(crate) fn exp_cephes_normal(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(0.693_359_375, x);
    let r = (-n).mul_add(-2.121_944_40e-4, r);
    let mut y = 1.987_569_150_0e-4_f32;
    y = y.mul_add(r, 1.398_199_950_7e-3);
    y = y.mul_add(r, 8.333_451_907_3e-3);
    y = y.mul_add(r, 4.166_579_589_4e-2);
    y = y.mul_add(r, 1.666_666_545_9e-1);
    y = y.mul_add(r, 5.000_000_120_1e-1);
    // 2^n for the integral n in [-126, 127]: adding 1.5 * 2^23 leaves n exactly in the low
    // mantissa bits, which avoids a saturating float-to-int conversion (that one does not
    // vectorise). Same bits as `(n as i32 + 127) << 23`.
    let bits = (n + 12_582_912.0).to_bits().wrapping_sub(0x4B40_0000 - 127) << 23;
    y.mul_add(r * r, r + 1.0) * f32::from_bits(bits)
}

/// Horizontal sum of 8 lanes in the AVX2 order: `((0+4)+(2+6)) + ((1+5)+(3+7))`.
#[inline]
pub fn hsum8(v: [f32; 8]) -> f32 {
    let lo = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
    (lo[0] + lo[2]) + (lo[1] + lo[3])
}

/// `1 / (1 + exp(-x))` with the C library `exp`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// LFM3 SwiGLU, `out = (g / (1 + exp(-g))) * u`: blocks of 8 use [`exp_cephes`] of `0 - g`,
/// the tail the C library `exp`.
pub fn swiglu_lfm3(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let blocks = gate.len() / 8 * 8;
    for ((o, &g), &u) in out[..blocks].iter_mut().zip(&gate[..blocks]).zip(&up[..blocks]) {
        *o = (g / (1.0 + exp_cephes(0.0 - g))) * u;
    }
    for ((o, &g), &u) in out[blocks..gate.len()].iter_mut().zip(&gate[blocks..]).zip(&up[blocks..]) {
        *o = (g / (1.0 + (-g).exp())) * u;
    }
}

/// Query heads that share one KV head, at most.
pub const MAX_GROUP: usize = 8;

/// LFM3 attention in f32 for one token over head-major rings of `slots` cached positions
/// per KV head (`start` is the oldest live one). The query heads of each KV head run
/// together: scores accumulate in 8 fused lanes over `head_dim` and reduce with [`hsum8`];
/// the softmax exponentiates blocks of 8 positions with [`exp_cephes`] into per-lane sums
/// (the tail uses the C library `exp`), values accumulate as fused multiply-adds by
/// position, and the sigmoid gate scales each head. `probs` holds one row per head of a
/// group; its length fixes the live count.
#[allow(clippy::too_many_arguments)]
pub fn attend_lfm3_f32(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    slots: usize,
    start: usize,
) {
    let group = lfm3_group(queries, kv_heads);
    let count = probs.len() / group;
    for (g, o) in out[..queries.len()].chunks_exact_mut(group * LFM3_HD).enumerate() {
        attend_lfm3_group(queries, keys, values, gates, probs, o, g, slots, start, count);
    }
}

/// [`attend_lfm3_f32`] with the KV heads spread over `pool`; `probs` holds `count` scores
/// per query head. Each KV head computes exactly as in [`attend_lfm3_f32`].
#[allow(clippy::too_many_arguments)]
pub fn attend_lfm3_f32_on(
    pool: &rayon::ThreadPool,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    count: usize,
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    slots: usize,
    start: usize,
) {
    use rayon::prelude::*;
    let group = lfm3_group(queries, kv_heads);
    pool.install(|| {
        out[..queries.len()]
            .par_chunks_mut(group * LFM3_HD)
            .zip(probs[..kv_heads * group * count].par_chunks_mut(group * count))
            .enumerate()
            .for_each(|(g, (o, p))| attend_lfm3_group(queries, keys, values, gates, p, o, g, slots, start, count));
    });
}

const LFM3_HD: usize = 128;

fn lfm3_group(queries: &[f32], kv_heads: usize) -> usize {
    let heads = queries.len() / LFM3_HD;
    let group = heads / kv_heads;
    assert!((1..=MAX_GROUP).contains(&group) && group * kv_heads == heads, "unsupported LFM3 head grouping");
    group
}

/// The query heads of KV head `g`: scores, softmax and gated values into `out`.
/// Query heads per KV head in LFM3-1.7B.
const LFM3_GROUP: usize = 4;

/// Rows `start..start + count` of KV head `g` in a head-major ring of `slots` rows: at most
/// two contiguous runs, so the loops below need neither `%` nor per-row bounds checks.
fn ring_rows(m: &[f32], g: usize, slots: usize, start: usize, count: usize) -> (&[[f32; LFM3_HD]], &[[f32; LFM3_HD]]) {
    let rows = m[g * slots * LFM3_HD..(g + 1) * slots * LFM3_HD].as_chunks::<LFM3_HD>().0;
    let first = count.min(slots - start);
    (&rows[start..start + first], &rows[..count - first])
}

#[allow(clippy::too_many_arguments)]
fn attend_lfm3_group(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    g: usize,
    slots: usize,
    start: usize,
    count: usize,
) {
    if out.len() == LFM3_GROUP * LFM3_HD {
        attend_group::<LFM3_GROUP>(queries, keys, values, gates, probs, out, g, slots, start, count);
    } else {
        attend_group_any(queries, keys, values, gates, probs, out, g, slots, start, count);
    }
}

/// One KV group of `G` query heads. Per score: 8 fused lanes over the head dimension in index
/// order and the [`hsum8`] tree; softmax over blocks of 8 with [`exp_cephes`] and a C-library
/// tail; values summed over positions in order with fused multiply-adds. The fixed sizes let
/// the compiler keep the accumulators in vector registers.
#[allow(clippy::too_many_arguments)]
fn attend_group<const G: usize>(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    g: usize,
    slots: usize,
    start: usize,
    count: usize,
) {
    const HD: usize = LFM3_HD;
    let scale = 1.0 / (HD as f32).sqrt();
    let q: [&[[f32; 8]]; G] =
        std::array::from_fn(|h| queries[(g * G + h) * HD..(g * G + h + 1) * HD].as_chunks::<8>().0);
    let (k1, k2) = ring_rows(keys, g, slots, start, count);
    let (v1, v2) = ring_rows(values, g, slots, start, count);
    let probs = &mut probs[..G * count];
    for (j, k) in k1.iter().chain(k2).enumerate() {
        let k = k.as_chunks::<8>().0;
        let mut acc = [[0.0f32; 8]; G];
        for (c, kc) in k.iter().enumerate() {
            for (a, qh) in acc.iter_mut().zip(&q) {
                *a = std::array::from_fn(|l| qh[c][l].mul_add(kc[l], a[l]));
            }
        }
        for (h, a) in acc.into_iter().enumerate() {
            probs[h * count + j] = hsum8(a) * scale;
        }
    }
    for p in probs.chunks_exact_mut(count) {
        softmax_cephes(p);
    }
    let mut acc = [[0.0f32; HD]; G];
    for (j, v) in v1.iter().chain(v2).enumerate() {
        for (h, a) in acc.iter_mut().enumerate() {
            let p = probs[h * count + j];
            for (s, &x) in a.iter_mut().zip(v) {
                *s = p.mul_add(x, *s);
            }
        }
    }
    for (h, (a, o)) in acc.iter().zip(out.as_chunks_mut::<HD>().0).enumerate() {
        let gate = sigmoid(gates[g * G + h]);
        for (o, &s) in o.iter_mut().zip(a) {
            *o = s * gate;
        }
    }
}

/// Softmax of one score row in place: peak, `exp_cephes` on blocks of 8 with 8 lane sums and
/// the [`hsum8`] tree, C-library `exp` on the tail, then each weight times `1 / total`.
fn softmax_cephes(p: &mut [f32]) {
    let mut peak = f32::NEG_INFINITY;
    for &x in p.iter() {
        if peak < x {
            peak = x;
        }
    }
    let (blocks, tail) = p.as_chunks_mut::<8>();
    let mut sums = [0.0f32; 8];
    for b in blocks {
        for l in 0..8 {
            b[l] = exp_cephes(b[l] - peak);
            sums[l] += b[l];
        }
    }
    let mut total = hsum8(sums);
    for x in tail {
        *x = (*x - peak).exp();
        total += *x;
    }
    let inv = 1.0 / total;
    for x in p.iter_mut() {
        *x *= inv;
    }
}

/// [`attend_group`] for any number of query heads per KV head.
#[allow(clippy::too_many_arguments)]
fn attend_group_any(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    g: usize,
    slots: usize,
    start: usize,
    count: usize,
) {
    const HD: usize = LFM3_HD;
    let group = out.len() / HD;
    let scale = 1.0 / (HD as f32).sqrt();
    let qs = &queries[g * group * HD..(g + 1) * group * HD];
    let (k1, k2) = ring_rows(keys, g, slots, start, count);
    let (v1, v2) = ring_rows(values, g, slots, start, count);
    let probs = &mut probs[..group * count];
    for (j, k) in k1.iter().chain(k2).enumerate() {
        for (h, q) in qs.as_chunks::<HD>().0.iter().enumerate() {
            let mut acc = [0.0f32; 8];
            for (qc, kc) in q.as_chunks::<8>().0.iter().zip(k.as_chunks::<8>().0) {
                acc = std::array::from_fn(|l| qc[l].mul_add(kc[l], acc[l]));
            }
            probs[h * count + j] = hsum8(acc) * scale;
        }
    }
    for p in probs.chunks_exact_mut(count) {
        softmax_cephes(p);
    }
    for (h, o) in out.as_chunks_mut::<HD>().0.iter_mut().enumerate() {
        let mut acc = [0.0f32; HD];
        for (j, v) in v1.iter().chain(v2).enumerate() {
            let p = probs[h * count + j];
            for (s, &x) in acc.iter_mut().zip(v) {
                *s = p.mul_add(x, *s);
            }
        }
        let gate = sigmoid(gates[g * group + h]);
        for (o, &s) in o.iter_mut().zip(&acc) {
            *o = s * gate;
        }
    }
}

/// LFM3 dot product: 16 f64 lanes of exact products, tail into lane 0, lanes summed in
/// order from zero, rounded to f32.
#[inline]
pub fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
    let (xs, x_tail) = a.as_chunks::<LANES>();
    let (ys, y_tail) = b[..a.len()].as_chunks::<LANES>();
    let mut lanes = [0.0f64; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[l] += f64::from(x[l]) * f64::from(y[l]);
        }
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        lanes[0] += f64::from(*x) * f64::from(*y);
    }
    let mut sum = 0.0f64;
    for l in black_box(lanes) {
        sum += l;
    }
    sum as f32
}

/// [`dot_f64`] against a bfloat16 row.
#[inline]
pub fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let (xs, x_tail) = a.as_chunks::<LANES>();
    let (ys, y_tail) = b[..a.len()].as_chunks::<LANES>();
    let mut lanes = [0.0f64; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[l] += f64::from(x[l]) * f64::from(bf16(y[l]));
        }
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        lanes[0] += f64::from(*x) * f64::from(bf16(*y));
    }
    let mut sum = 0.0f64;
    for l in black_box(lanes) {
        sum += l;
    }
    sum as f32
}

/// LFM3 RMSNorm (`dot_f64`, no fused operations).
#[inline]
pub fn rms_f64(input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    let gain = 1.0 / (dot_f64(input, input) / input.len() as f32 + epsilon).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(input).zip(weight) {
        *o = (x * gain) * w;
    }
}

#[inline]
pub fn rms_f64_in_place(x: &mut [f32], weight: &[f32], epsilon: f32) {
    let gain = 1.0 / (dot_f64(x, x) / x.len() as f32 + epsilon).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = (*v * gain) * w;
    }
}

/// bfloat16 to f32.
#[inline]
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// IEEE half to f32 (subnormals scaled exactly, infinities and NaNs kept).
#[inline]
pub fn f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 31;
    let fraction = u32::from(bits & 1023);
    if exponent == 0 {
        let positive = fraction as f32 * f32::from_bits(0x3380_0000); // 2^-24
        return if sign != 0 { -positive } else { positive };
    }
    let shifted = if exponent == 31 { 255 } else { exponent + 112 };
    f32::from_bits(sign | (shifted << 23) | (fraction << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sequential(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0.0, |s, (x, y)| s + x * y)
    }

    #[test]
    fn lane_order_is_explicit() {
        // With 16 equal lanes the result is the in-order lane sum, not a tree.
        let a: Vec<f32> = (0..32).map(|i| 1.0 + i as f32 * 1e-3).collect();
        let lanes: Vec<f32> = (0..16).map(|l| a[l] * a[l] + a[l + 16] * a[l + 16]).collect();
        let want = lanes.iter().fold(0.0f32, |s, &x| s + x);
        assert_eq!(dot(&a, &a).to_bits(), want.to_bits());
        // Short vectors are a sequential fused chain in lane 0.
        let short = [1.5f32, -2.25, 3.0];
        let chain = short.iter().fold(0.0f32, |s, &x| x.mul_add(x, s));
        assert_eq!(dot(&short, &short).to_bits(), chain.to_bits());
        assert!((dot(&a, &a) - sequential(&a, &a)).abs() < 1e-3);
    }

    #[test]
    fn halves_convert_exactly() {
        assert_eq!(f16(0x3c00), 1.0);
        assert_eq!(f16(0xc000), -2.0);
        assert_eq!(f16(0x0001), 2f32.powi(-24));
        assert_eq!(f16(0x83ff), -(1023.0 * 2f32.powi(-24)));
        assert!(f16(0x7c00).is_infinite() && f16(0x7e00).is_nan());
        assert_eq!(bf16(0x3f80), 1.0);
    }

    #[test]
    fn normalize_scales_to_unit_peak() {
        let mut out = [0.0; 3];
        let g = normalize(&[1.0, -4.0, 2.0], &[1.0, 0.5, 1.0], &mut out);
        assert_eq!(g, 2.0);
        assert_eq!(out, [0.5, -1.0, 1.0]);
        let g = normalize(&[0.0; 2], &[1.0; 2], &mut out[..2]);
        assert_eq!(g, 1.0e-8);
    }

    #[test]
    fn threaded_attention_equals_the_serial_one() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let (heads, kv, hd, ctx, n) = (16, 8, 128, 80, 70);
        let (q, k, v) = (data(31, heads * hd), data(32, kv * ctx * hd), data(33, kv * ctx * hd));
        for fast in [false, true] {
            let (mut p1, mut p2) = (vec![0.0; n], vec![0.0; heads * n]);
            let (mut a, mut b) = (vec![0.0; heads * hd], vec![0.0; heads * hd]);
            attend(&q, &k, &v, &mut p1, &mut a, kv, hd, fast);
            attend_on(&pool, &q, &k, &v, n, &mut p2, &mut b, kv, hd, fast);
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "fast={fast}");
        }
        let (heads, kv, slots, live, start) = (16, 4, 40, 33, 9);
        let (q, k, v, gates) =
            (data(34, heads * hd), data(35, kv * slots * hd), data(36, kv * slots * hd), data(37, heads));
        let (mut p1, mut p2) = (vec![0.0; live * heads / kv], vec![0.0; live * heads]);
        let (mut a, mut b) = (vec![0.0; heads * hd], vec![0.0; heads * hd]);
        attend_lfm3_f32(&q, &k, &v, &gates, &mut p1, &mut a, kv, slots, start);
        attend_lfm3_f32_on(&pool, &q, &k, &v, &gates, live, &mut p2, &mut b, kv, slots, start);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    #[test]
    fn lane_argmax_equals_the_running_one() {
        let running = |x: &[f32]| {
            let (mut best, mut value) = (0, x[0]);
            for (i, &v) in x.iter().enumerate().skip(1) {
                if value < v {
                    (best, value) = (i, v);
                }
            }
            best
        };
        for n in [1usize, 5, 16, 33, 49_152] {
            let mut x = data(17 + n as u32, n);
            assert_eq!(argmax(&x), running(&x), "{n}");
            if n > 40 {
                (x[3], x[30], x[n - 1]) = (f32::NAN, 7.0, 7.0);
                assert_eq!(argmax(&x), running(&x), "{n} with NaN and ties");
                (x[0], x[9]) = (-0.0, 0.0);
                x.iter_mut().skip(1).for_each(|v| *v = if v.is_nan() { *v } else { v.min(0.0) });
                assert_eq!(argmax(&x), running(&x), "{n} signed zeros");
            }
        }
        assert_eq!(argmax(&[f32::NAN, 1.0, 2.0]), 0);
    }

    #[test]
    fn four_dots_equal_four_single_dots() {
        for n in [3usize, 16, 17, 64, 100, 128] {
            let q = data(3 + n as u32, n);
            let k: Vec<Vec<f32>> = (0..4).map(|d| data(11 * d + n as u32, n)).collect();
            let got = dot4(&q, [&k[0], &k[1], &k[2], &k[3]]);
            for d in 0..4 {
                assert_eq!(got[d].to_bits(), dot(&q, &k[d]).to_bits(), "{n} {d}");
            }
        }
    }

    #[test]
    fn lane_maximum_equals_the_sequential_one() {
        let sequential = |x: &[f32], s: &[f32]| {
            x.iter().zip(s).fold(1.0e-8f32, |g, (&x, &s)| if g < (x * s).abs() { (x * s).abs() } else { g })
        };
        for n in [0usize, 3, 16, 17, 2048, 7681] {
            let (mut x, s) = (data(5 + n as u32, n), data(9 + n as u32, n));
            if n > 20 {
                x[7] = f32::NAN;
                x[n - 2] = -40.0;
            }
            assert_eq!(scaled_absmax(&x, &s).to_bits(), sequential(&x, &s).to_bits(), "{n}");
        }
    }

    fn data(seed: u32, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn dispatched_attention_equals_the_scalar_composition() {
        let (heads, kv, hd, n, ctx) = (9, 3, 64, 77, 90);
        let (q, k, v) = (data(1, heads * hd), data(2, n * kv * hd), data(3, n * kv * hd));
        // Head-major copies with `ctx` rows per head, `n` of them live.
        let head_major = |x: &[f32]| {
            let mut h = vec![0.0f32; kv * ctx * hd];
            for j in 0..n {
                for g in 0..kv {
                    h[(g * ctx + j) * hd..(g * ctx + j + 1) * hd].copy_from_slice(&x[(j * kv + g) * hd..][..hd]);
                }
            }
            h
        };
        let (kh, vh) = (head_major(&k), head_major(&v));
        let (mut probs, mut out, mut fast) = (vec![0.0; n], vec![0.0; heads * hd], vec![0.0; heads * hd]);
        attend(&q, &kh, &vh, &mut probs, &mut out, kv, hd, false);
        attend(&q, &kh, &vh, &mut probs, &mut fast, kv, hd, true);
        assert!(out.iter().zip(&fast).all(|(a, b)| (a - b).abs() < 1e-5));
        let mut want = vec![0.0f32; heads * hd];
        for h in 0..heads {
            let g = h / (heads / kv) * hd;
            let mut p: Vec<f32> =
                (0..n).map(|j| dot(&q[h * hd..(h + 1) * hd], &k[j * kv * hd + g..][..hd]) * (1.0 / 8.0)).collect();
            let high = max(&p);
            let mut total = 0.0f32;
            for x in &mut p {
                *x = (*x - high).exp();
                total += *x;
            }
            for (j, &x) in p.iter().enumerate() {
                axpy(x / total, &v[j * kv * hd + g..][..hd], &mut want[h * hd..(h + 1) * hd]);
            }
        }
        assert!(out.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));

        let (heads, kv, hd, slots, live) = (16, 4, 128, 9, 7);
        let (q, k, v, gates) =
            (data(4, heads * hd), data(5, slots * kv * hd), data(6, slots * kv * hd), data(7, heads));
        let ring = |x: &[f32]| {
            let mut h = vec![0.0f32; slots * kv * hd];
            for s in 0..slots {
                for g in 0..kv {
                    h[(g * slots + s) * hd..(g * slots + s + 1) * hd].copy_from_slice(&x[(s * kv + g) * hd..][..hd]);
                }
            }
            h
        };
        let (mut probs, mut out) = (vec![0.0; live], vec![0.0; heads * hd]);
        attend_lfm3(&q, &ring(&k), &ring(&v), &gates, &mut probs, &mut out, kv, slots, 5);
        for h in 0..heads {
            let g = h / (heads / kv) * hd;
            let slot = |j: usize| (5 + j) % slots * kv * hd + g;
            let mut p: Vec<f32> = (0..live)
                .map(|j| dot_f64(&q[h * hd..(h + 1) * hd], &k[slot(j)..][..hd]) * (1.0 / (hd as f32).sqrt()))
                .collect();
            let peak = max(&p);
            let mut total = 0.0f64;
            for x in &mut p {
                *x = (*x - peak).exp();
                total += f64::from(*x);
            }
            let mut sum = [0.0f64; 128];
            for (j, &x) in p.iter().enumerate() {
                for (s, &val) in sum.iter_mut().zip(&v[slot(j)..][..hd]) {
                    *s += f64::from(x / total as f32) * f64::from(val);
                }
            }
            let gate = 1.0 / (1.0 + (-gates[h]).exp());
            for (i, &s) in sum.iter().enumerate() {
                assert_eq!(out[h * hd + i].to_bits(), (s as f32 * gate).to_bits());
            }
        }
    }

    #[test]
    fn argmax_takes_the_first_peak() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, -1.0]), 1);
        assert_eq!(argmax(&[5.0]), 0);
    }
}
