// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Vectorized host kernels for fast-math LLM/VLM decode and prefill: NEON on aarch64,
//! runtime-dispatched AVX2+FMA on x86_64, and auto-vectorized multi-lane fallbacks.
//!
//! Default decoder paths preserve exact reference evaluation order; these kernels power
//! [`crate::Numerics::Fast`] (`--fast-math`) and bit-identical zero-copy head argmax.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;

#[cfg(target_arch = "x86_64")]
mod avx2;

use crate::kernels::{LANES, exp_cephes, exp_cephes_normal};
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
use crate::kernels::{bf16, hsum8};
use crate::vlm::math::gelu_tanh;

const ACT_LANES: usize = 8;

/// Fast SIMD dot product (`<= ~1e-6` relative rounding vs ordered reduction).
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

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    crate::kernels::dot_fast(a, b)
}

/// Four simultaneous SIMD dot products sharing loads of `q`.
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

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
fn dot4_f32_scalar(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len();
    let (qs, q_tail) = q.as_chunks::<LANES>();
    let ks = k.map(|row| row[..n].as_chunks::<LANES>());
    let mut lanes = [[0.0f32; LANES]; 4];
    for (c, qc) in qs.iter().enumerate() {
        for (acc, (kc, _)) in lanes.iter_mut().zip(&ks) {
            let kc = &kc[c];
            for l in 0..LANES {
                acc[l] = qc[l].mul_add(kc[l], acc[l]);
            }
        }
    }
    let mut out = [0.0f32; 4];
    for ((dst, acc), (_, k_tail)) in out.iter_mut().zip(&lanes).zip(&ks) {
        let mut half = [0.0f32; 8];
        for l in 0..8 {
            half[l] = acc[l] + acc[l + 8];
        }
        let mut s = hsum8(half);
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

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline]
fn axpy4_f32_scalar(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) {
    let n = r.len();
    for i in 0..n {
        let mut acc = r[i];
        acc = p[0].mul_add(v[0][i], acc);
        acc = p[1].mul_add(v[1][i], acc);
        acc = p[2].mul_add(v[2][i], acc);
        r[i] = p[3].mul_add(v[3][i], acc);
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
        crate::kernels::dot_fast(x, x)
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        crate::kernels::dot_fast(x, x)
    }
}

/// Fast SIMD RMSNorm into `out`: `(x * g) * w` (or `x * g` without a weight).
#[inline]
pub fn rms_fast(x: &[f32], w: Option<&[f32]>, out: &mut [f32], eps: f32) {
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

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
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
        for (o, &b) in dst.iter_mut().zip(src) {
            *o = bf16(b) * scale;
        }
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_feature = "neon"), target_arch = "x86_64")))]
    {
        for (o, &b) in dst.iter_mut().zip(src) {
            *o = bf16(b) * scale;
        }
    }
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
            o[l] /= 1.0 + exp_cephes(0.0 - gv[l]);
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
    let mut low = lo.into_iter().fold(f32::INFINITY, |m, v| if v < m { v } else { m });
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
    let n = raw.len().min(out_scale.len());
    debug_assert!(n > 0);
    let eval = |i: usize| -> f32 {
        let z = zero.get(i).copied().unwrap_or(0.0);
        (raw[i] - z) * (out_scale[i] * gain)
    };
    let first = eval(0);
    if first.is_nan() {
        return (0, first);
    }
    let mut lanes = [first; LANES];
    if zero.is_empty() {
        let (rb, rt) = raw[..n].as_chunks::<LANES>();
        let (sb, st) = out_scale[..n].as_chunks::<LANES>();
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
        let idx = raw[..n].iter().zip(&out_scale[..n]).position(|(&r, &s)| r * (s * gain) == high).unwrap_or(0);
        (idx, high)
    } else {
        let mut high = first;
        let mut best = 0usize;
        for i in 1..n {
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
    debug_assert!(!raw.is_empty());
    let first = raw[0] * gain;
    if first.is_nan() {
        return (0, first);
    }
    let (blocks, tail) = raw.as_chunks::<LANES>();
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
    let idx = raw.iter().position(|&r| r * gain == high).unwrap_or(0);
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
}
