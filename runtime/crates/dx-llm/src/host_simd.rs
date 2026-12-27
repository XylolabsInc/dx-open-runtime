// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Vectorized host kernels for fast-math LLM/VLM decode and prefill: NEON on aarch64,
//! runtime-dispatched AVX2+FMA on x86_64, and portable multi-lane fallbacks.
//!
//! Default decoder paths preserve exact reference evaluation order; these kernels power
//! [`crate::Numerics::Fast`] (`--fast-math`) and bit-identical zero-copy head argmax.
//!
//! Fast dot-product parity contract: [`dot_f32_fast`] and [`dot4_f32_fast`] share an identical
//! 8-lane FMA accumulation order, pairwise horizontal reduction `((0+4)+(1+5)) + ((2+6)+(3+7))`,
//! and sequential `mul_add` tail across NEON, AVX2+FMA, and scalar fallback, so fast attention
//! is bit-identical across backends as well as between grouped and per-head paths. Compared with
//! the non-FMA ordered reference [`crate::kernels::dot`], individual cancellation terms can differ
//! by FMA rounding.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;

#[cfg(target_arch = "x86_64")]
mod avx2;

use crate::kernels::{LANES, exp_cephes, exp_cephes_normal};
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
use crate::kernels::{bf16, hsum8};
use crate::vlm::math::gelu_tanh;

/// Highest SIMD level used by this path's dispatchers. Qwen DeltaNet stops at AVX2.
pub(crate) fn simd_level(avx512: bool) -> Option<&'static str> {
    #[cfg(target_arch = "x86_64")]
    if avx2::has_avx2_fma() {
        return Some(if avx512 && avx2::has_avx512f() { "avx512" } else { "avx2" });
    }
    let _ = avx512;
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) { Some("neon") } else { None }
}

const ACT_LANES: usize = 8;
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
const DOT_LANES: usize = 8;

/// Pairwise 8-lane horizontal sum matching both NEON `vaddvq_f32(lo + hi)` and AVX2 `hsum256`:
/// `((0 + 4) + (1 + 5)) + ((2 + 6) + (3 + 7))`.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn hsum8_pairwise(v: [f32; DOT_LANES]) -> f32 {
    let s0 = v[0] + v[4];
    let s1 = v[1] + v[5];
    let s2 = v[2] + v[6];
    let s3 = v[3] + v[7];
    (s0 + s1) + (s2 + s3)
}

/// Fast SIMD dot product using deterministic 8-lane FMA reduction (bit-identical across
/// NEON, AVX2+FMA, scalar fallback, and [`dot4_f32_fast`]).
#[inline]
pub fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::dot_f32(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v) = avx2::dot_f32(a, b) {
            return v;
        }
        dot_f32_scalar(a, b)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        dot_f32_scalar(a, b)
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (xs, x_tail) = a[..n].as_chunks::<DOT_LANES>();
    let (ys, y_tail) = b[..n].as_chunks::<DOT_LANES>();
    let mut lanes = [0.0f32; DOT_LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..DOT_LANES {
            lanes[l] = x[l].mul_add(y[l], lanes[l]);
        }
    }
    let mut sum = hsum8_pairwise(lanes);
    for (&x, &y) in x_tail.iter().zip(y_tail) {
        sum = x.mul_add(y, sum);
    }
    sum
}

/// Four simultaneous SIMD dot products sharing loads of `q`, using the exact 8-lane FMA
/// accumulation and tail order of [`dot_f32_fast`] across NEON, AVX2+FMA, and scalar fallback.
#[inline]
pub fn dot4_f32_fast(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::dot4_f32(q, k)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v) = avx2::dot4_f32(q, k) {
            return v;
        }
        dot4_f32_scalar(q, k)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        dot4_f32_scalar(q, k)
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn dot4_f32_scalar(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len().min(k[0].len()).min(k[1].len()).min(k[2].len()).min(k[3].len());
    let (qs, q_tail) = q[..n].as_chunks::<DOT_LANES>();
    let ks = k.map(|row| row[..n].as_chunks::<DOT_LANES>());
    let mut lanes = [[0.0f32; DOT_LANES]; 4];
    for (c, qc) in qs.iter().enumerate() {
        for (acc, (kc, _)) in lanes.iter_mut().zip(&ks) {
            let kc = &kc[c];
            for l in 0..DOT_LANES {
                acc[l] = qc[l].mul_add(kc[l], acc[l]);
            }
        }
    }
    let mut out = [0.0f32; 4];
    for ((dst, acc), (_, k_tail)) in out.iter_mut().zip(&lanes).zip(&ks) {
        let mut s = hsum8_pairwise(*acc);
        for (&qv, &kv) in q_tail.iter().zip(*k_tail) {
            s = qv.mul_add(kv, s);
        }
        *dst = s;
    }
    out
}

/// Four fused `r[i] += sum_j p[j] * v[j][i]` updates in a single pass over `r`.
#[inline]
pub fn axpy4_f32(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::axpy4_f32(p, v, r);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::axpy4_f32(p, v, r) {
            return;
        }
        axpy4_f32_scalar(p, v, r);
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        axpy4_f32_scalar(p, v, r);
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn axpy4_f32_scalar(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) {
    let n = r.len().min(v[0].len()).min(v[1].len()).min(v[2].len()).min(v[3].len());
    let (rt, v0, v1, v2, v3) = (&mut r[..n], &v[0][..n], &v[1][..n], &v[2][..n], &v[3][..n]);
    for i in 0..n {
        let mut acc = rt[i];
        acc = p[0].mul_add(v0[i], acc);
        acc = p[1].mul_add(v1[i], acc);
        acc = p[2].mul_add(v2[i], acc);
        rt[i] = p[3].mul_add(v3[i], acc);
    }
}

/// Fast SIMD sum of squares (`sum_i x[i]^2`).
#[inline]
pub fn sum_sq_f32(x: &[f32]) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::sum_sq_f32(x)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v) = avx2::sum_sq_f32(x) {
            return v;
        }
        sum_sq_f32_scalar(x)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        sum_sq_f32_scalar(x)
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn sum_sq_f32_scalar(x: &[f32]) -> f32 {
    dot_f32_scalar(x, x)
}

/// Fast SIMD RMSNorm into `out`: `(x * g) * w` (or `x * g` without a weight).
#[inline]
pub fn rms_fast(x: &[f32], w: Option<&[f32]>, out: &mut [f32], eps: f32) {
    if x.is_empty() {
        return;
    }
    let g = 1.0 / (sum_sq_f32(x) / x.len() as f32 + eps).sqrt();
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

/// Fast SIMD RMSNorm in place.
#[inline]
pub fn rms_in_place_fast(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    if x.is_empty() {
        return;
    }
    let g = 1.0 / (sum_sq_f32(x) / x.len() as f32 + eps).sqrt();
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

/// Fast SIMD dot product of an FP32 vector with a raw BF16 row.
#[inline]
pub fn dot_bf16_fast(a: &[f32], b: &[u16]) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::dot_bf16(a, b)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v) = avx2::dot_bf16(a, b) {
            return v;
        }
        dot_bf16_scalar(a, b)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        dot_bf16_scalar(a, b)
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn dot_bf16_scalar(a: &[f32], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let (xs, x_tail) = a[..n].as_chunks::<LANES>();
    let (ys, y_tail) = b[..n].as_chunks::<LANES>();
    let mut lanes = [0.0f32; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[l] = x[l].mul_add(bf16(y[l]), lanes[l]);
        }
    }
    let mut half = [0.0f32; 8];
    for l in 0..8 {
        half[l] = lanes[l] + lanes[l + 8];
    }
    let mut sum = hsum8(half);
    for (&x, &y) in x_tail.iter().zip(y_tail) {
        sum = x.mul_add(bf16(y), sum);
    }
    sum
}

/// Bit-exact SIMD BF16-to-FP32 embedding unpack multiplied by `scale`.
#[inline]
pub fn bf16_scale_into(src: &[u16], dst: &mut [f32], scale: f32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::bf16_scale_into(src, dst, scale);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::bf16_scale_into(src, dst, scale) {
            return;
        }
        bf16_scale_into_scalar(src, dst, scale);
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        bf16_scale_into_scalar(src, dst, scale);
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
fn bf16_scale_into_scalar(src: &[u16], dst: &mut [f32], scale: f32) {
    for (o, &b) in dst.iter_mut().zip(src) {
        *o = bf16(b) * scale;
    }
}

/// Column-panel-tiled, bit-exact Gated DeltaNet recurrent step over `n = min(decays.len(), betas.len())`
/// rows of one value head (`state` is row-major `[dk, dv]`, `out` is contiguous `[n, dv]`, and row `r`
/// of `q`, `k`, `v` begins at `r * qkv_stride`).
///
/// Each output column `j` is algebraically independent across passes and rows before `delta_gate`, so
/// tiling across `j` keeps the active column panel in L1D and `kvmem`/`out` accumulators in SIMD
/// registers while executing the exact IEEE-754 operations and FMA order of the reference recurrence
/// (0 ULP difference across AVX2+FMA, NEON, and scalar fallback).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn deltanet_chunk_f32(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    qkv_stride: usize,
    decays: &[f32],
    betas: &[f32],
    out: &mut [f32],
    dk: usize,
    dv: usize,
) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::deltanet_chunk_f32(state, q, k, v, qkv_stride, decays, betas, out, dk, dv);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::deltanet_chunk_f32(state, q, k, v, qkv_stride, decays, betas, out, dk, dv) {
            return;
        }
        deltanet_chunk_f32_scalar(state, q, k, v, qkv_stride, decays, betas, out, dk, dv);
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        deltanet_chunk_f32_scalar(state, q, k, v, qkv_stride, decays, betas, out, dk, dv);
    }
}

/// Single-row convenience wrapper around [`deltanet_chunk_f32`].
#[inline]
pub fn deltanet_step_f32(
    state: &mut [f32],
    qi: &[f32],
    ki: &[f32],
    vi: &[f32],
    decay: f32,
    beta: f32,
    out: &mut [f32],
) {
    let dv = vi.len().min(out.len());
    if dv == 0 {
        return;
    }
    let dk = qi.len().min(ki.len()).min(state.len() / dv);
    deltanet_chunk_f32(state, qi, ki, vi, 0, &[decay], &[beta], &mut out[..dv], dk, dv);
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[allow(clippy::too_many_arguments)]
fn deltanet_chunk_f32_scalar(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    qkv_stride: usize,
    decays: &[f32],
    betas: &[f32],
    out: &mut [f32],
    dk: usize,
    dv: usize,
) {
    let n = decays.len().min(betas.len());
    if n == 0 || dv == 0 {
        return;
    }
    let out_need = n.checked_mul(dv).expect("deltanet out size overflow");
    assert!(out.len() >= out_need, "deltanet out shorter than n * dv");
    if dk == 0 {
        out[..out_need].fill(0.0);
        return;
    }
    let state_need = dk.checked_mul(dv).expect("deltanet state size overflow");
    let last_off = (n - 1).checked_mul(qkv_stride).expect("deltanet qkv_stride overflow");
    assert!(state.len() >= state_need, "deltanet state shorter than dk * dv");
    assert!(q.len() >= last_off.checked_add(dk).expect("deltanet q size overflow"));
    assert!(k.len() >= last_off.checked_add(dk).expect("deltanet k size overflow"));
    assert!(v.len() >= last_off.checked_add(dv).expect("deltanet v size overflow"));

    let mut j = 0usize;
    while dv - j >= 8 {
        for r in 0..n {
            let decay = decays[r];
            let beta = betas[r];
            let qi = &q[r * qkv_stride..r * qkv_stride + dk];
            let ki = &k[r * qkv_stride..r * qkv_stride + dk];
            let vi = &v[r * qkv_stride + j..r * qkv_stride + j + 8];
            let mut m = [0.0f32; 8];
            for (row, &kr) in state[..state_need].chunks_exact_mut(dv).zip(ki) {
                for (sv, mv) in row[j..j + 8].iter_mut().zip(&mut m) {
                    *sv *= decay;
                    *mv = sv.mul_add(kr, *mv);
                }
            }
            for (mv, &vv) in m.iter_mut().zip(vi) {
                *mv = (vv - *mv) * beta;
            }
            let mut o = [0.0f32; 8];
            for ((row, &kr), &qr) in state[..state_need].chunks_exact_mut(dv).zip(ki).zip(qi) {
                for ((sv, &mv), ov) in row[j..j + 8].iter_mut().zip(&m).zip(&mut o) {
                    *sv = kr.mul_add(mv, *sv);
                    *ov = sv.mul_add(qr, *ov);
                }
            }
            out[r * dv + j..r * dv + j + 8].copy_from_slice(&o);
        }
        j += 8;
    }
    for col in j..dv {
        for r in 0..n {
            let decay = decays[r];
            let beta = betas[r];
            let qi = &q[r * qkv_stride..r * qkv_stride + dk];
            let ki = &k[r * qkv_stride..r * qkv_stride + dk];
            let mut m = 0.0f32;
            for (row, &kr) in state[..state_need].chunks_exact_mut(dv).zip(ki) {
                let s = row[col] * decay;
                row[col] = s;
                m = s.mul_add(kr, m);
            }
            let delta = (v[r * qkv_stride + col] - m) * beta;
            let mut o = 0.0f32;
            for ((row, &kr), &qr) in state[..state_need].chunks_exact_mut(dv).zip(ki).zip(qi) {
                let s = kr.mul_add(delta, row[col]);
                row[col] = s;
                o = s.mul_add(qr, o);
            }
            out[r * dv + col] = o;
        }
    }
}

/// Six rows of `a` against one 16-lane panel in exact `i = 0..panel.len()` FMA order.
/// Runtime-dispatches to AVX-512F, AVX2+FMA, NEON, or portable scalar fallback (0 ULP identical).
#[inline]
pub(crate) fn vision_gemm_6x16(a: [&[f32]; 6], panel: &[[f32; 16]]) -> [[f32; 16]; 6] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::vision_gemm_6x16(a, panel)
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v) = avx2::vision_gemm_6x16(a, panel) {
            return v;
        }
        vision_gemm_6x16_scalar(a, panel)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        vision_gemm_6x16_scalar(a, panel)
    }
}

/// Six rows of `a` against two 16-lane panels in exact `i = 0..panel0.len()` FMA order.
/// Uses a fused 6x32 AVX-512F microkernel (12 ZMM accumulators) when AVX-512F is available.
#[inline]
pub(crate) fn vision_gemm_6x32(
    a: [&[f32]; 6],
    panel0: &[[f32; 16]],
    panel1: &[[f32; 16]],
) -> ([[f32; 16]; 6], [[f32; 16]; 6]) {
    assert_eq!(panel0.len(), panel1.len(), "vision_gemm_6x32: mismatched panel lengths");
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        (neon::vision_gemm_6x16(a, panel0), neon::vision_gemm_6x16(a, panel1))
    }
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(v) = avx2::vision_gemm_6x32(a, panel0, panel1) {
            return v;
        }
        (vision_gemm_6x16_scalar(a, panel0), vision_gemm_6x16_scalar(a, panel1))
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        (vision_gemm_6x16_scalar(a, panel0), vision_gemm_6x16_scalar(a, panel1))
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
#[inline]
pub(crate) fn vision_gemm_6x16_scalar(a: [&[f32]; 6], panel: &[[f32; 16]]) -> [[f32; 16]; 6] {
    #[inline(always)]
    fn add(sum: &mut [f32; 16], x: f32, lanes: &[f32; 16]) {
        for l in 0..16 {
            sum[l] = x.mul_add(lanes[l], sum[l]);
        }
    }
    let n = panel.len();
    let [a0, a1, a2, a3, a4, a5] = a.map(|row| &row[..n]);
    let zero = [0.0f32; 16];
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) = (zero, zero, zero, zero, zero, zero);
    for i in 0..n {
        let lanes = &panel[i];
        add(&mut s0, a0[i], lanes);
        add(&mut s1, a1[i], lanes);
        add(&mut s2, a2[i], lanes);
        add(&mut s3, a3[i], lanes);
        add(&mut s4, a4[i], lanes);
        add(&mut s5, a5[i], lanes);
    }
    [s0, s1, s2, s3, s4, s5]
}

/// Runtime-dispatched AVX-512F / AVX2+FMA softmax matching [`softmax_fast_in_place`] bit-for-bit.
/// Used only by opt-in fast paths so default behaviour stays unchanged.
#[inline]
pub(crate) fn softmax_fast_in_place_simd(probs: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2::softmax_fast_in_place(probs) {
            return;
        }
    }
    softmax_fast_in_place(probs);
}

/// `2 * sqrt(2 / pi)` for the branchless identity `0.5 * x * (1 + tanh(y)) = x / (1 + exp(-2y))`.
#[allow(clippy::excessive_precision)]
const TWO_GELU_SCALE: f32 = 1.595_769_121_605_730_8;

#[inline]
fn gelu_fast_scalar(x: f32) -> f32 {
    let inner = ((0.044_715f32 * x) * x).mul_add(x, x);
    x / (1.0 + exp_cephes(-TWO_GELU_SCALE * inner))
}

#[inline]
fn gelu_block(x: [f32; ACT_LANES]) -> [f32; ACT_LANES] {
    x.map(gelu_fast_scalar)
}

/// Fast vectorized GeGLU: `out[i] = gelu_tanh(gate[i]) * up[i]` (`<= 1e-6` rel err).
#[inline]
pub fn geglu_fast(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len().min(gate.len()).min(up.len());
    let (gb, gt) = gate[..n].as_chunks::<ACT_LANES>();
    let (ub, ut) = up[..n].as_chunks::<ACT_LANES>();
    let (ob, ot) = out[..n].as_chunks_mut::<ACT_LANES>();
    for ((g, u), o) in gb.iter().zip(ub).zip(ob) {
        let act = gelu_block(*g);
        for l in 0..ACT_LANES {
            o[l] = act[l] * u[l];
        }
    }
    for ((o, &g), &u) in ot.iter_mut().zip(gt).zip(ut) {
        *o = gelu_tanh(g) * u;
    }
}

/// Fast vectorized in-place `gate[i] = gelu_tanh(gate[i]) * scale[i]` (Gemma-4 PLE gate).
#[inline]
pub fn gelu_mul_in_place_fast(gate: &mut [f32], scale: &[f32]) {
    let n = gate.len().min(scale.len());
    let (gb, gt) = gate[..n].as_chunks_mut::<ACT_LANES>();
    let (sb, st) = scale[..n].as_chunks::<ACT_LANES>();
    for (g, s) in gb.iter_mut().zip(sb) {
        let act = gelu_block(*g);
        for l in 0..ACT_LANES {
            g[l] = act[l] * s[l];
        }
    }
    for (g, &s) in gt.iter_mut().zip(st) {
        *g = gelu_tanh(*g) * s;
    }
}

/// Fast vectorized in-place SiLU: `x[i] = x[i] / (1 + exp(-x[i]))`.
#[inline]
pub fn silu_in_place_fast(x: &mut [f32]) {
    let (blocks, tail) = x.as_chunks_mut::<ACT_LANES>();
    for b in blocks {
        for v in b.iter_mut() {
            *v = *v / (1.0 + exp_cephes(0.0 - *v));
        }
    }
    for v in tail {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// Fast vectorized in-place `out[i] *= silu(z[i])` (Qwen3.5 DeltaNet output gate).
#[inline]
pub fn silu_mul_in_place_fast(out: &mut [f32], z: &[f32]) {
    let n = out.len().min(z.len());
    let (ob, ot) = out[..n].as_chunks_mut::<ACT_LANES>();
    let (zb, zt) = z[..n].as_chunks::<ACT_LANES>();
    for (o, zv) in ob.iter_mut().zip(zb) {
        for l in 0..ACT_LANES {
            o[l] *= zv[l] / (1.0 + exp_cephes(0.0 - zv[l]));
        }
    }
    for (o, &zv) in ot.iter_mut().zip(zt) {
        *o *= zv / (1.0 + (-zv).exp());
    }
}

/// Fast vectorized in-place `out[i] *= sigmoid(g[i])` (Qwen3.5 full-attention gate).
#[inline]
pub fn sigmoid_mul_in_place_fast(out: &mut [f32], g: &[f32]) {
    let n = out.len().min(g.len());
    let (ob, ot) = out[..n].as_chunks_mut::<ACT_LANES>();
    let (gb, gt) = g[..n].as_chunks::<ACT_LANES>();
    for (o, gv) in ob.iter_mut().zip(gb) {
        for l in 0..ACT_LANES {
            let e = exp_cephes(0.0 - gv[l]);
            o[l] = if gv[l].is_nan() { f32::NAN } else { o[l] / (1.0 + e) };
        }
    }
    for (o, &gv) in ot.iter_mut().zip(gt) {
        *o /= 1.0 + (-gv).exp();
    }
}

/// Fast 8-lane softmax in place over `probs`, using [`exp_cephes_normal`] when the score
/// span stays inside the normal FP32 exponent range and falling back to libm otherwise.
#[inline]
pub fn softmax_fast_in_place(probs: &mut [f32]) {
    if probs.is_empty() {
        return;
    }
    let (blocks, tail) = probs.as_chunks::<ACT_LANES>();
    let mut hi = [f32::NEG_INFINITY; ACT_LANES];
    let mut lo = [f32::INFINITY; ACT_LANES];
    for b in blocks {
        for l in 0..ACT_LANES {
            let v = b[l];
            hi[l] = if hi[l] < v { v } else { hi[l] };
            lo[l] = if v.is_nan() {
                f32::NEG_INFINITY
            } else if v < lo[l] {
                v
            } else {
                lo[l]
            };
        }
    }
    let mut peak = hi.into_iter().fold(f32::NEG_INFINITY, |m, v| if m < v { v } else { m });
    let mut low = lo.into_iter().fold(f32::INFINITY, |m, v| if m < v { m } else { v });
    for &v in tail {
        if peak < v {
            peak = v;
        }
        if v.is_nan() {
            low = f32::NEG_INFINITY;
        } else if v < low {
            low = v;
        }
    }
    let mut total = 0.0f64;
    if peak - low <= 87.0 {
        let (blocks, tail) = probs.as_chunks_mut::<ACT_LANES>();
        for group in blocks.chunks_mut(8) {
            let mut sums = [0.0f32; ACT_LANES];
            for b in group {
                for l in 0..ACT_LANES {
                    let e = exp_cephes_normal(b[l] - peak);
                    b[l] = e;
                    sums[l] += e;
                }
            }
            total += sums.into_iter().map(f64::from).sum::<f64>();
        }
        for p in tail {
            *p = (*p - peak).exp();
            total += f64::from(*p);
        }
    } else {
        for p in probs.iter_mut() {
            *p = (*p - peak).exp();
            total += f64::from(*p);
        }
    }
    let inv = (1.0 / total) as f32;
    for p in probs.iter_mut() {
        *p *= inv;
    }
}

/// Bit-exact fused `(raw[i] - zero[i]) * (out_scale[i] * gain)` maximum finder for one
/// LM-head shard. Returns `(first_local_index, max_value)` matching `argmax` tie and NaN rules.
#[inline]
pub fn shard_argmax_scaled(raw: &[f32], zero: &[f32], out_scale: &[f32], gain: f32) -> (usize, f32) {
    shard_argmax_scaled_in_shard(raw, zero, out_scale, gain, true)
}

#[inline]
pub(crate) fn shard_argmax_scaled_in_shard(
    raw: &[f32],
    zero: &[f32],
    out_scale: &[f32],
    gain: f32,
    first_shard: bool,
) -> (usize, f32) {
    let n = raw.len().min(out_scale.len());
    if n == 0 {
        return (0, f32::NEG_INFINITY);
    }
    let eval = |i: usize| -> f32 {
        let z = zero.get(i).copied().unwrap_or(0.0);
        (raw[i] - z) * (out_scale[i] * gain)
    };
    let mut start = 0usize;
    let mut first = eval(0);
    if first.is_nan() {
        if first_shard {
            return (0, first);
        }
        let Some((idx, val)) = (1..n).map(|i| (i, eval(i))).find(|&(_, v)| !v.is_nan()) else {
            return (0, first);
        };
        start = idx;
        first = val;
    }
    let mut lanes = [first; LANES];
    if zero.is_empty() {
        let (rb, rt) = raw[start..n].as_chunks::<LANES>();
        let (sb, st) = out_scale[start..n].as_chunks::<LANES>();
        for (r, s) in rb.iter().zip(sb) {
            for l in 0..LANES {
                let v = r[l] * (s[l] * gain);
                if lanes[l] < v {
                    lanes[l] = v;
                }
            }
        }
        let mut high = first;
        for v in lanes {
            if high < v {
                high = v;
            }
        }
        for (&r, &s) in rt.iter().zip(st) {
            let v = r * (s * gain);
            if high < v {
                high = v;
            }
        }
        let idx = raw[start..n]
            .iter()
            .zip(&out_scale[start..n])
            .position(|(&r, &s)| r * (s * gain) == high)
            .map_or(start, |rel| start + rel);
        (idx, high)
    } else {
        let mut high = first;
        let mut best = start;
        for i in start + 1..n {
            let v = eval(i);
            if high < v {
                high = v;
                best = i;
            }
        }
        (best, high)
    }
}

/// Bit-exact fused `raw[i] * gain` maximum finder for dense LM-head shards without per-row
/// output scale tables.
#[inline]
pub fn shard_argmax_uniform(raw: &[f32], gain: f32) -> (usize, f32) {
    shard_argmax_uniform_in_shard(raw, gain, true)
}

#[inline]
pub(crate) fn shard_argmax_uniform_in_shard(raw: &[f32], gain: f32, first_shard: bool) -> (usize, f32) {
    if raw.is_empty() {
        return (0, f32::NEG_INFINITY);
    }
    let mut start = 0usize;
    let mut first = raw[0] * gain;
    if first.is_nan() {
        if first_shard {
            return (0, first);
        }
        let Some((idx, val)) = raw.iter().enumerate().skip(1).map(|(i, &r)| (i, r * gain)).find(|&(_, v)| !v.is_nan())
        else {
            return (0, first);
        };
        start = idx;
        first = val;
    }
    let (blocks, tail) = raw[start..].as_chunks::<LANES>();
    let mut lanes = [first; LANES];
    for b in blocks {
        for l in 0..LANES {
            let v = b[l] * gain;
            if lanes[l] < v {
                lanes[l] = v;
            }
        }
    }
    let mut high = first;
    for v in lanes {
        if high < v {
            high = v;
        }
    }
    for &r in tail {
        let v = r * gain;
        if high < v {
            high = v;
        }
    }
    let idx = raw[start..].iter().position(|&r| r * gain == high).map_or(start, |rel| start + rel);
    (idx, high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{argmax, axpy, bf16, dot};
    use crate::vlm::math::{dot_bf, rms, sigmoid, silu};

    fn seq(seed: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn simd_dot_axpy_rms_match_reference() {
        for n in [1, 3, 7, 15, 16, 31, 64, 128, 131, 513] {
            let a = seq(11, n, 1.5);
            let b0 = seq(23, n, 1.5);
            let b1 = seq(37, n, 1.5);
            let b2 = seq(53, n, 1.5);
            let b3 = seq(71, n, 1.5);
            assert!((dot_f32_fast(&a, &b0) - dot(&a, &b0)).abs() <= 1e-4 * (n as f32).sqrt());
            let d4 = dot4_f32_fast(&a, [&b0, &b1, &b2, &b3]);
            for (got, row) in d4.into_iter().zip([&b0, &b1, &b2, &b3]) {
                assert!((got - dot(&a, row)).abs() <= 1e-4 * (n as f32).sqrt());
            }

            let p = [0.17f32, -0.42, 0.88, 0.05];
            let mut r_fast = seq(91, n, 1.0);
            let mut r_ref = r_fast.clone();
            axpy4_f32(p, [&b0, &b1, &b2, &b3], &mut r_fast);
            for (&pi, row) in p.iter().zip([&b0, &b1, &b2, &b3]) {
                axpy(pi, row, &mut r_ref);
            }
            let max_axpy = r_fast.iter().zip(&r_ref).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_axpy <= 1e-5, "n={n} max_axpy={max_axpy}");

            let w = seq(109, n, 1.2);
            let (mut out_fast, mut out_ref) = (vec![0.0; n], vec![0.0; n]);
            rms_fast(&a, Some(&w), &mut out_fast, 1e-6);
            rms(&a, Some(&w), &mut out_ref, 1e-6);
            let max_rms = out_fast.iter().zip(&out_ref).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_rms <= 1e-5, "n={n} max_rms={max_rms}");

            let bf: Vec<u16> = b0.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            assert!((dot_bf16_fast(&a, &bf) - dot_bf(&a, &bf)).abs() <= 1e-4 * (n as f32).sqrt());

            let mut unpacked = vec![0.0; n];
            bf16_scale_into(&bf, &mut unpacked, 1.75);
            for (&got, &bits) in unpacked.iter().zip(&bf) {
                assert_eq!(got.to_bits(), (bf16(bits) * 1.75).to_bits());
            }
        }
    }

    #[test]
    fn fast_activations_and_softmax_stay_within_tolerance() {
        let g = seq(19, 261, 8.0);
        let u = seq(41, 261, 2.0);
        let mut out = vec![0.0; g.len()];
        geglu_fast(&g, &u, &mut out);
        for ((&got, &gv), &uv) in out.iter().zip(&g).zip(&u) {
            let want = gelu_tanh(gv) * uv;
            assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0));
        }

        let mut s = g.clone();
        silu_in_place_fast(&mut s);
        for (&got, &gv) in s.iter().zip(&g) {
            let want = silu(gv);
            assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0));
        }

        let mut sm = u.clone();
        sigmoid_mul_in_place_fast(&mut sm, &g);
        for ((&got, &uv), &gv) in sm.iter().zip(&u).zip(&g) {
            let want = uv * sigmoid(gv);
            assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0));
        }

        let mut p_fast = seq(83, 197, 5.0);
        let mut p_ref = p_fast.clone();
        softmax_fast_in_place(&mut p_fast);
        let peak = p_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total: f64 = p_ref.iter().map(|&v| f64::from((v - peak).exp())).sum();
        for v in &mut p_ref {
            *v = (*v - peak).exp() * (1.0 / total) as f32;
        }
        let max_sm = p_fast.iter().zip(&p_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_sm <= 1e-6, "max_sm={max_sm}");
    }

    #[test]
    fn fused_shard_argmax_is_bit_exact_with_materialized_logits() {
        let raw = seq(127, 4111, 10.0);
        let out_scale = seq(131, 4111, 2.0);
        let gain = 3.25f32;
        let materialized: Vec<f32> = raw.iter().zip(&out_scale).map(|(&r, &s)| r * (s * gain)).collect();
        let (idx, val) = shard_argmax_scaled(&raw, &[], &out_scale, gain);
        assert_eq!(idx, argmax(&materialized));
        assert_eq!(val.to_bits(), materialized[idx].to_bits());

        let zero = seq(149, 4111, 0.25);
        let mat_z: Vec<f32> =
            raw.iter().zip(&zero).zip(&out_scale).map(|((&r, &z), &s)| (r - z) * (s * gain)).collect();
        let (idx_z, val_z) = shard_argmax_scaled(&raw, &zero, &out_scale, gain);
        assert_eq!(idx_z, argmax(&mat_z));
        assert_eq!(val_z.to_bits(), mat_z[idx_z].to_bits());

        let mat_u: Vec<f32> = raw.iter().map(|&r| r * gain).collect();
        let (idx_u, val_u) = shard_argmax_uniform(&raw, gain);
        assert_eq!(idx_u, argmax(&mat_u));
        assert_eq!(val_u.to_bits(), mat_u[idx_u].to_bits());
    }

    #[test]
    fn simd_and_scalar_handle_mismatched_short_and_empty_slices_without_oob() {
        let lengths = [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 33, 40];
        let full_a = seq(211, 40, 1.5);
        let full_k = [seq(223, 40, 1.3), seq(227, 40, 1.1), seq(229, 40, 0.9), seq(233, 40, 0.7)];
        let full_bf: Vec<u16> = full_k[0].iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let p = [0.25f32, -0.5, 0.75, -0.125];

        for &short_len in &lengths {
            let short_a = &full_a[..short_len];
            let short_b = &full_k[0][..short_len];
            let short_bf = &full_bf[..short_len];
            let ref_dot = dot(short_a, short_b);
            let tol = 1e-4 * (short_len.max(1) as f32).sqrt();

            // dot_f32 (fast + scalar) with either side shorter
            assert!((dot_f32_fast(&full_a, short_b) - ref_dot).abs() <= tol);
            assert!((dot_f32_fast(short_a, &full_k[0]) - ref_dot).abs() <= tol);
            assert!((dot_f32_scalar(&full_a, short_b) - ref_dot).abs() <= tol);
            assert!((dot_f32_scalar(short_a, &full_k[0]) - ref_dot).abs() <= tol);
            assert!((crate::kernels::dot_fast(&full_a, short_b) - ref_dot).abs() <= tol);

            // sum_sq_f32 (fast + scalar)
            assert!((sum_sq_f32(short_a) - dot(short_a, short_a)).abs() <= tol);
            assert!((sum_sq_f32_scalar(short_a) - dot(short_a, short_a)).abs() <= tol);

            // dot_bf16 (fast + scalar) with either side shorter
            let ref_bf = dot_bf(short_a, short_bf);
            assert!((dot_bf16_fast(&full_a, short_bf) - ref_bf).abs() <= tol);
            assert!((dot_bf16_fast(short_a, &full_bf) - ref_bf).abs() <= tol);
            assert!((dot_bf16_scalar(&full_a, short_bf) - ref_bf).abs() <= tol);
            assert!((dot_bf16_scalar(short_a, &full_bf) - ref_bf).abs() <= tol);

            // bf16_scale_into (fast + scalar) with either side shorter
            let mut dst_fast = vec![-99.0f32; full_a.len()];
            let mut dst_scalar = vec![-99.0f32; full_a.len()];
            bf16_scale_into(short_bf, &mut dst_fast, 2.5);
            bf16_scale_into_scalar(short_bf, &mut dst_scalar, 2.5);
            assert_eq!(dst_fast, dst_scalar);
            assert!(dst_fast[short_len..].iter().all(|&v| v == -99.0));

            let mut dst_short = vec![0.0f32; short_len];
            bf16_scale_into(&full_bf, &mut dst_short, 2.5);
            for (got, &bits) in dst_short.iter().zip(short_bf) {
                assert_eq!(got.to_bits(), (bf16(bits) * 2.5).to_bits());
            }

            // dot4_f32 and axpy4_f32 with each of the 4 input rows shortened in turn (including &[])
            for short_slot in 0..4 {
                let mut k_rows: [&[f32]; 4] = [&full_k[0], &full_k[1], &full_k[2], &full_k[3]];
                k_rows[short_slot] = &full_k[short_slot][..short_len];

                let got_fast = dot4_f32_fast(&full_a, k_rows);
                let got_scalar = dot4_f32_scalar(&full_a, k_rows);
                for slot in 0..4 {
                    let want = dot(&full_a[..short_len], &full_k[slot][..short_len]);
                    assert!((got_fast[slot] - want).abs() <= tol, "dot4 fast len={short_len} slot={slot}");
                    assert!((got_scalar[slot] - want).abs() <= tol, "dot4 scalar len={short_len} slot={slot}");
                }

                let init = seq(239, 40, 1.0);
                let mut r_fast = init.clone();
                let mut r_scalar = init.clone();
                let mut r_ref = init.clone();
                axpy4_f32(p, k_rows, &mut r_fast);
                axpy4_f32_scalar(p, k_rows, &mut r_scalar);
                for (slot, &pi) in p.iter().enumerate() {
                    axpy(pi, &full_k[slot][..short_len], &mut r_ref[..short_len]);
                }
                for idx in 0..short_len {
                    assert!((r_fast[idx] - r_ref[idx]).abs() <= 1e-5, "axpy4 fast len={short_len} idx={idx}");
                    assert!((r_scalar[idx] - r_ref[idx]).abs() <= 1e-5, "axpy4 scalar len={short_len} idx={idx}");
                }
                // Elements past min length must remain untouched.
                assert_eq!(&r_fast[short_len..], &init[short_len..]);
                assert_eq!(&r_scalar[short_len..], &init[short_len..]);
            }

            // axpy4_f32 with short destination `r`
            let mut r_short = seq(241, short_len, 1.0);
            let mut r_short_ref = r_short.clone();
            let full_rows: [&[f32]; 4] = [&full_k[0], &full_k[1], &full_k[2], &full_k[3]];
            axpy4_f32(p, full_rows, &mut r_short);
            for (slot, &pi) in p.iter().enumerate() {
                axpy(pi, &full_k[slot][..short_len], &mut r_short_ref);
            }
            for idx in 0..short_len {
                assert!((r_short[idx] - r_short_ref[idx]).abs() <= 1e-5);
            }
        }
    }

    #[test]
    fn empty_nan_and_multishard_argmax_edge_cases() {
        // Empty RMSNorm and softmax must be safe no-ops.
        let mut empty = Vec::<f32>::new();
        rms_fast(&[], None, &mut empty, 1e-6);
        rms_in_place_fast(&mut empty, None, 1e-6);
        softmax_fast_in_place(&mut empty);

        // Empty shard_argmax must not panic.
        assert_eq!(shard_argmax_uniform(&[], 1.0), (0, f32::NEG_INFINITY));
        assert_eq!(shard_argmax_scaled(&[], &[], &[], 1.0), (0, f32::NEG_INFINITY));

        // sigmoid_mul_in_place_fast must propagate NaN in both SIMD blocks and tail.
        let mut out = vec![1.0f32; 11];
        let mut g = vec![0.5f32; 11];
        g[3] = f32::NAN;
        g[10] = f32::NAN;
        sigmoid_mul_in_place_fast(&mut out, &g);
        assert!(out[3].is_nan());
        assert!(out[10].is_nan());
        assert!(out[0].is_finite() && out[9].is_finite());

        // Multi-shard argmax with NaN at index 0 of shard 1 must still find higher finite value in shard 1.
        let full = [1.0f32, 2.0, f32::NAN, 5.0, 3.0];
        let scales = [1.0f32; 5];
        assert_eq!(argmax(&full), 3);

        let (i0, v0) = shard_argmax_uniform_in_shard(&full[..2], 1.0, true);
        let (i1, v1) = shard_argmax_uniform_in_shard(&full[2..], 1.0, false);
        assert_eq!((i0, v0), (1, 2.0));
        assert_eq!((i1, v1), (1, 5.0));
        assert_eq!(2 + i1, argmax(&full));

        let (si0, sv0) = shard_argmax_scaled_in_shard(&full[..2], &[], &scales[..2], 1.0, true);
        let (si1, sv1) = shard_argmax_scaled_in_shard(&full[2..], &[], &scales[2..], 1.0, false);
        assert_eq!((si0, sv0), (1, 2.0));
        assert_eq!((si1, sv1), (1, 5.0));
        assert_eq!(2 + si1, argmax(&full));

        // NaN at global index 0 (first shard) must return 0, matching `argmax`.
        let nan_first = [f32::NAN, 9.0, 10.0];
        assert_eq!(argmax(&nan_first), 0);
        let (ni, nv) = shard_argmax_uniform_in_shard(&nan_first, 1.0, true);
        assert_eq!(ni, 0);
        assert!(nv.is_nan());

        // All-NaN second shard returns NaN so caller skips it cleanly.
        let all_nan = [f32::NAN, f32::NAN];
        let (_, anv) = shard_argmax_uniform_in_shard(&all_nan, 1.0, false);
        assert!(anv.is_nan());
    }

    #[test]
    fn parallel_pool_propagates_panics_cleanly_without_hanging() {
        use rayon::prelude::*;

        let pool = crate::pool(2).unwrap().expect("2-thread pool");
        let mut buf = [0.0f32; 32];
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.install(|| {
                buf.par_chunks_mut(8).enumerate().for_each(|(i, chunk)| {
                    if i == 2 {
                        panic!("simulated worker panic");
                    }
                    chunk.fill(i as f32);
                });
            });
        }));
        assert!(res.is_err());

        // Pool remains healthy and usable after unwinding a worker panic.
        let sum: f32 = pool.install(|| (1..=16).into_par_iter().map(|v| v as f32).sum());
        assert_eq!(sum, 136.0);
    }

    #[test]
    fn fast_dot_and_dot4_are_bit_exact_across_simd_and_scalar_including_cancellation() {
        // Repro from cross-backend review: 64-element and 24-element cancellation probes where
        // 8-lane vs 16-lane reductions previously disagreed (1.0 vs 0.0).
        for dim in [24usize, 64] {
            let q = vec![1.0f32; dim];
            let mut k0 = vec![0.0f32; dim];
            k0[0] = 1e8;
            k0[8] = -1e8;
            k0[16] = 1.0;
            let k1 = vec![0.25f32; dim];
            let k2: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin()).collect();
            let k3: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.29).cos()).collect();
            let ks = [k0.as_slice(), k1.as_slice(), k2.as_slice(), k3.as_slice()];

            let simd4 = dot4_f32_fast(&q, ks);
            let scal4 = dot4_f32_scalar(&q, ks);
            assert_eq!(simd4[0].to_bits(), 1.0f32.to_bits(), "dim={dim} expected 1.0 on cancellation lane");
            for j in 0..4 {
                assert_eq!(simd4[j].to_bits(), scal4[j].to_bits(), "dim={dim} row {j}: dot4 SIMD != scalar");
                let single_simd = dot_f32_fast(&q, ks[j]);
                let single_scal = dot_f32_scalar(&q, ks[j]);
                assert_eq!(single_simd.to_bits(), single_scal.to_bits(), "dim={dim} row {j}: dot SIMD != scalar");
                assert_eq!(single_simd.to_bits(), simd4[j].to_bits(), "dim={dim} row {j}: dot != dot4");
            }
        }

        // Sweep non-multiples and multiples of 8/16/32 so tail order matches bit-for-bit everywhere.
        for dim in [0usize, 1, 3, 4, 7, 8, 9, 12, 15, 16, 17, 23, 24, 31, 32, 33, 64, 128, 131] {
            let q: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.37 - 1.2).sin()).collect();
            let rows: Vec<Vec<f32>> =
                (0..4).map(|r| (0..dim).map(|i| (((i + r * 17) as f32) * 0.23 + 0.4).cos()).collect()).collect();
            let ks = [rows[0].as_slice(), rows[1].as_slice(), rows[2].as_slice(), rows[3].as_slice()];
            let simd4 = dot4_f32_fast(&q, ks);
            let scal4 = dot4_f32_scalar(&q, ks);
            for j in 0..4 {
                assert_eq!(simd4[j].to_bits(), scal4[j].to_bits(), "dim={dim} row {j}: dot4 mismatch");
                assert_eq!(dot_f32_fast(&q, ks[j]).to_bits(), simd4[j].to_bits(), "dim={dim} row {j}: dot != dot4");
                assert_eq!(dot_f32_fast(&q, ks[j]).to_bits(), dot_f32_scalar(&q, ks[j]).to_bits());
            }
        }
    }

    #[test]
    fn deltanet_chunk_and_step_are_bit_exact_across_simd_scalar_and_reference() {
        let reference_step =
            |state: &mut [f32], qi: &[f32], ki: &[f32], vi: &[f32], decay: f32, beta: f32, out: &mut [f32]| {
                let dv = vi.len();
                let mut kvmem = vec![0.0f32; dv];
                for (row, &kr) in state.chunks_exact_mut(dv).zip(ki) {
                    for (r, m) in row.iter_mut().zip(kvmem.iter_mut()) {
                        *r *= decay;
                        *m = r.mul_add(kr, *m);
                    }
                }
                for (m, &vj) in kvmem.iter_mut().zip(vi) {
                    *m = (vj - *m) * beta;
                }
                out.fill(0.0);
                for ((row, &kr), &qr) in state.chunks_exact_mut(dv).zip(ki).zip(qi) {
                    for ((r, &m), o) in row.iter_mut().zip(kvmem.iter()).zip(out.iter_mut()) {
                        *r = kr.mul_add(m, *r);
                        *o = r.mul_add(qr, *o);
                    }
                }
            };

        for (dk, dv) in
            [(0usize, 8usize), (8, 0), (1, 1), (7, 13), (17, 31), (16, 32), (17, 33), (64, 64), (128, 128), (19, 131)]
        {
            for n in [1usize, 3, 16] {
                let stride = 2 * dk + 2 * dv;
                let init_state = seq(311 + dk as u32, dk * dv, 0.7);
                let packed = seq(317 + dv as u32 + n as u32, n * stride, 0.9);
                let decays: Vec<f32> = (0..n).map(|r| [0.0, 1e-6, 0.42, 0.9999, 1.0][r % 5]).collect();
                let betas: Vec<f32> = (0..n).map(|r| [0.05, 0.5, 0.97, 0.25][r % 4]).collect();

                let mut st_ref = init_state.clone();
                let mut out_ref = vec![-7.0f32; n * dv];
                if dv > 0 {
                    for r in 0..n {
                        let base = r * stride;
                        reference_step(
                            &mut st_ref,
                            &packed[base..base + dk],
                            &packed[base + dk..base + 2 * dk],
                            &packed[base + 2 * dk + dv..base + 2 * dk + 2 * dv],
                            decays[r],
                            betas[r],
                            &mut out_ref[r * dv..(r + 1) * dv],
                        );
                    }
                }

                let mut st_simd = init_state.clone();
                let mut out_simd = vec![-7.0f32; n * dv];
                let mut st_scal = init_state.clone();
                let mut out_scal = vec![-7.0f32; n * dv];
                let q_slice = &packed[..];
                let k_slice = &packed[dk.min(packed.len())..];
                let v_slice = &packed[(2 * dk + dv).min(packed.len())..];
                deltanet_chunk_f32(
                    &mut st_simd,
                    q_slice,
                    k_slice,
                    v_slice,
                    stride,
                    &decays,
                    &betas,
                    &mut out_simd,
                    dk,
                    dv,
                );
                deltanet_chunk_f32_scalar(
                    &mut st_scal,
                    q_slice,
                    k_slice,
                    v_slice,
                    stride,
                    &decays,
                    &betas,
                    &mut out_scal,
                    dk,
                    dv,
                );

                assert_eq!(
                    st_simd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    st_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "state SIMD != ref for dk={dk} dv={dv} n={n}"
                );
                assert_eq!(
                    st_scal.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    st_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "state scalar != ref for dk={dk} dv={dv} n={n}"
                );
                assert_eq!(
                    out_simd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "out SIMD != ref for dk={dk} dv={dv} n={n}"
                );
                assert_eq!(
                    out_scal.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "out scalar != ref for dk={dk} dv={dv} n={n}"
                );

                // Single-row wrapper must leave trailing out elements untouched and match row 0 bit-for-bit.
                if n == 1 {
                    let mut st_step = init_state.clone();
                    let mut out_step = vec![-99.0f32; dv + 5];
                    deltanet_step_f32(
                        &mut st_step,
                        &packed[..dk],
                        &packed[dk..2 * dk],
                        &packed[2 * dk + dv..2 * dk + 2 * dv],
                        decays[0],
                        betas[0],
                        &mut out_step,
                    );
                    assert_eq!(
                        st_step.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        st_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "step state != ref for dk={dk} dv={dv}"
                    );
                    assert_eq!(
                        out_step[..dv].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        out_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "step out != ref for dk={dk} dv={dv}"
                    );
                    assert!(out_step[dv..].iter().all(|&v| v == -99.0));
                }
            }
        }
    }

    #[test]
    fn vision_gemm_and_softmax_simd_are_bit_exact_with_scalar_reference() {
        for inner in [0usize, 1, 3, 7, 8, 15, 16, 17, 64, 128, 257] {
            let rows: Vec<Vec<f32>> = (0..6).map(|r| seq(311 + r as u32 * 19, inner, 2.5)).collect();
            let a: [&[f32]; 6] = std::array::from_fn(|r| rows[r].as_slice());
            let p0_flat = seq(401, inner * 16, 1.75);
            let p1_flat = seq(409, inner * 16, 1.75);
            let p0 = p0_flat.as_chunks::<16>().0;
            let p1 = p1_flat.as_chunks::<16>().0;

            let want0 = vision_gemm_6x16_scalar(a, p0);
            let want1 = vision_gemm_6x16_scalar(a, p1);
            let got0 = vision_gemm_6x16(a, p0);
            let (got32_0, got32_1) = vision_gemm_6x32(a, p0, p1);
            for r in 0..6 {
                for l in 0..16 {
                    assert_eq!(got0[r][l].to_bits(), want0[r][l].to_bits(), "6x16 inner={inner} r={r} l={l}");
                    assert_eq!(got32_0[r][l].to_bits(), want0[r][l].to_bits(), "6x32[0] inner={inner} r={r} l={l}");
                    assert_eq!(got32_1[r][l].to_bits(), want1[r][l].to_bits(), "6x32[1] inner={inner} r={r} l={l}");
                }
            }
        }

        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 35, 53, 63, 64, 65, 128, 197, 2304] {
            let input = seq(601 + n as u32, n, 25.0);
            let mut got = input.clone();
            let mut want = input;
            softmax_fast_in_place_simd(&mut got);
            softmax_fast_in_place(&mut want);
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "softmax n={n} i={i}: got {g} != want {w}");
            }
        }

        // Wide span (> 87.0) and non-finite inputs match the reference path bit-for-bit.
        let mut wide = seq(701, 135, 50.0);
        wide[0] = 60.0;
        wide[134] = -60.0;
        let mut wide_want = wide.clone();
        softmax_fast_in_place_simd(&mut wide);
        softmax_fast_in_place(&mut wide_want);
        for (i, (&g, &w)) in wide.iter().zip(&wide_want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "wide softmax i={i}");
        }

        let mut non_finite_cases: Vec<(&str, Vec<f32>)> = vec![
            ("all_nan_71", vec![f32::NAN; 71]),
            ("all_neg_inf_71", vec![f32::NEG_INFINITY; 71]),
            ("all_pos_inf_71", vec![f32::INFINITY; 71]),
            ("all_nan_17", vec![f32::NAN; 17]),
            ("all_neg_inf_17", vec![f32::NEG_INFINITY; 17]),
            ("all_pos_inf_17", vec![f32::INFINITY; 17]),
        ];
        for (tag, n, idx, val) in [
            ("nan_73_17", 73usize, 17usize, f32::NAN),
            ("nan_17_16", 17, 16, f32::NAN),
            ("pos_inf_17_16", 17, 16, f32::INFINITY),
            ("neg_inf_17_16", 17, 16, f32::NEG_INFINITY),
        ] {
            let mut v = seq(709, n, 4.0);
            v[idx] = val;
            non_finite_cases.push((tag, v));
        }
        for (tag, input) in non_finite_cases {
            let mut got = input.clone();
            let mut want = input;
            softmax_fast_in_place_simd(&mut got);
            softmax_fast_in_place(&mut want);
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                if w.is_nan() {
                    assert!(g.is_nan(), "{tag} softmax i={i}");
                } else {
                    assert_eq!(g.to_bits(), w.to_bits(), "{tag} softmax i={i}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "vision_gemm_6x32: mismatched panel lengths")]
    fn vision_gemm_6x32_rejects_mismatched_panel_lengths_on_all_backends() {
        let row = [1.0f32; 4];
        let a = [row.as_slice(); 6];
        let p0 = [[0.0f32; 16]; 2];
        let p1 = [[0.0f32; 16]; 3];
        let _ = vision_gemm_6x32(a, &p0, &p1);
    }
}
