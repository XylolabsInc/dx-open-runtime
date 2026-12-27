// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#![allow(unsafe_code)]

use std::arch::x86_64::*;

#[allow(clippy::excessive_precision)] // literals match `kernels::exp_cephes_normal`
const CEPHES_LN2_HI: f32 = 0.693_359_375;
#[allow(clippy::excessive_precision)]
const CEPHES_LN2_LO: f32 = -2.121_944_40e-4;
#[allow(clippy::excessive_precision)]
const CEPHES_P0: f32 = 1.987_569_150_0e-4;
#[allow(clippy::excessive_precision)]
const CEPHES_P1: f32 = 1.398_199_950_7e-3;
#[allow(clippy::excessive_precision)]
const CEPHES_P2: f32 = 8.333_451_907_3e-3;
#[allow(clippy::excessive_precision)]
const CEPHES_P3: f32 = 4.166_579_589_4e-2;
#[allow(clippy::excessive_precision)]
const CEPHES_P4: f32 = 1.666_666_545_9e-1;
#[allow(clippy::excessive_precision)]
const CEPHES_P5: f32 = 5.000_000_120_1e-1;
const CEPHES_MAGIC: f32 = 12_582_912.0;
const CEPHES_BIAS: i32 = (0x4B40_0000_u32 - 127) as i32;

#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
    {
        true
    }
    #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
}

#[inline]
pub(crate) fn has_avx512f() -> bool {
    #[cfg(target_feature = "avx512f")]
    {
        true
    }
    #[cfg(not(target_feature = "avx512f"))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
}

/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Extract the upper 256 bits (`lanes 8..16`) of an `__m512` using `avx512f`-only intrinsics.
#[inline]
#[target_feature(enable = "avx512f,avx2")]
fn hi256(v: __m512) -> __m256 {
    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)))
}

/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut sum = {
        // SAFETY: AVX2+FMA is active per caller contract; every load reads within `n <= min(a.len(), b.len())`.
        unsafe {
            let (mut pa, mut pb) = (a.as_ptr(), b.as_ptr());
            let mut s0 = _mm256_setzero_ps();
            while n - i >= 8 {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb), s0);
                pa = pa.add(8);
                pb = pb.add(8);
                i += 8;
            }
            hsum256(s0)
        }
    };
    for (&av, &bv) in a[i..n].iter().zip(&b[i..n]) {
        sum = av.mul_add(bv, sum);
    }
    sum
}

/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot4_f32_avx2(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len().min(k[0].len()).min(k[1].len()).min(k[2].len()).min(k[3].len());
    let mut i = 0usize;
    let mut out = {
        // SAFETY: AVX2+FMA is active per caller contract; every load reads within `n <= min(q, k[0..4])`.
        unsafe {
            let mut pq = q.as_ptr();
            let (mut p0, mut p1, mut p2, mut p3) = (k[0].as_ptr(), k[1].as_ptr(), k[2].as_ptr(), k[3].as_ptr());
            let (mut a0, mut a1, mut a2, mut a3) =
                (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            while n - i >= 16 {
                let q0 = _mm256_loadu_ps(pq);
                a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p0), a0);
                a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p1), a1);
                a2 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p2), a2);
                a3 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p3), a3);
                let q1 = _mm256_loadu_ps(pq.add(8));
                a0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), a0);
                a1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p1.add(8)), a1);
                a2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p2.add(8)), a2);
                a3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p3.add(8)), a3);
                pq = pq.add(16);
                p0 = p0.add(16);
                p1 = p1.add(16);
                p2 = p2.add(16);
                p3 = p3.add(16);
                i += 16;
            }
            while n - i >= 8 {
                let q0 = _mm256_loadu_ps(pq);
                a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p0), a0);
                a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p1), a1);
                a2 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p2), a2);
                a3 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p3), a3);
                pq = pq.add(8);
                p0 = p0.add(8);
                p1 = p1.add(8);
                p2 = p2.add(8);
                p3 = p3.add(8);
                i += 8;
            }
            [hsum256(a0), hsum256(a1), hsum256(a2), hsum256(a3)]
        }
    };
    let (qt, k0, k1, k2, k3) = (&q[i..n], &k[0][i..n], &k[1][i..n], &k[2][i..n], &k[3][i..n]);
    for idx in 0..qt.len() {
        let qv = qt[idx];
        out[0] = qv.mul_add(k0[idx], out[0]);
        out[1] = qv.mul_add(k1[idx], out[1]);
        out[2] = qv.mul_add(k2[idx], out[2]);
        out[3] = qv.mul_add(k3[idx], out[3]);
    }
    out
}

/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn axpy4_f32_avx2(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) {
    let n = r.len().min(v[0].len()).min(v[1].len()).min(v[2].len()).min(v[3].len());
    let mut i = 0usize;
    // SAFETY: AVX2+FMA is active per caller contract; every load/store stays within `n <= min(r, v[0..4])`.
    unsafe {
        let (vp0, vp1, vp2, vp3) =
            (_mm256_set1_ps(p[0]), _mm256_set1_ps(p[1]), _mm256_set1_ps(p[2]), _mm256_set1_ps(p[3]));
        let mut pr = r.as_mut_ptr();
        let (mut v0, mut v1, mut v2, mut v3) = (v[0].as_ptr(), v[1].as_ptr(), v[2].as_ptr(), v[3].as_ptr());
        while n - i >= 16 {
            let mut r0 = _mm256_loadu_ps(pr);
            let mut r1 = _mm256_loadu_ps(pr.add(8));
            r0 = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(v0), r0);
            r1 = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(v0.add(8)), r1);
            r0 = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(v1), r0);
            r1 = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(v1.add(8)), r1);
            r0 = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(v2), r0);
            r1 = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(v2.add(8)), r1);
            r0 = _mm256_fmadd_ps(vp3, _mm256_loadu_ps(v3), r0);
            r1 = _mm256_fmadd_ps(vp3, _mm256_loadu_ps(v3.add(8)), r1);
            _mm256_storeu_ps(pr, r0);
            _mm256_storeu_ps(pr.add(8), r1);
            pr = pr.add(16);
            v0 = v0.add(16);
            v1 = v1.add(16);
            v2 = v2.add(16);
            v3 = v3.add(16);
            i += 16;
        }
        while n - i >= 8 {
            let mut r0 = _mm256_loadu_ps(pr);
            r0 = _mm256_fmadd_ps(vp0, _mm256_loadu_ps(v0), r0);
            r0 = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(v1), r0);
            r0 = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(v2), r0);
            r0 = _mm256_fmadd_ps(vp3, _mm256_loadu_ps(v3), r0);
            _mm256_storeu_ps(pr, r0);
            pr = pr.add(8);
            v0 = v0.add(8);
            v1 = v1.add(8);
            v2 = v2.add(8);
            v3 = v3.add(8);
            i += 8;
        }
    }
    let (rt, v0, v1, v2, v3) = (&mut r[i..n], &v[0][i..n], &v[1][i..n], &v[2][i..n], &v[3][i..n]);
    for idx in 0..rt.len() {
        let acc = p[0].mul_add(v0[idx], rt[idx]);
        let acc = p[1].mul_add(v1[idx], acc);
        let acc = p[2].mul_add(v2[idx], acc);
        rt[idx] = p[3].mul_add(v3[idx], acc);
    }
}

/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn sum_sq_f32_avx2(x: &[f32]) -> f32 {
    let n = x.len();
    let mut i = 0usize;
    let mut sum = {
        // SAFETY: AVX2+FMA is active per caller contract; every load reads within `n == x.len()`.
        unsafe {
            let mut px = x.as_ptr();
            let (mut s0, mut s1, mut s2, mut s3) =
                (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
            while n - i >= 32 {
                let v0 = _mm256_loadu_ps(px);
                let v1 = _mm256_loadu_ps(px.add(8));
                let v2 = _mm256_loadu_ps(px.add(16));
                let v3 = _mm256_loadu_ps(px.add(24));
                s0 = _mm256_fmadd_ps(v0, v0, s0);
                s1 = _mm256_fmadd_ps(v1, v1, s1);
                s2 = _mm256_fmadd_ps(v2, v2, s2);
                s3 = _mm256_fmadd_ps(v3, v3, s3);
                px = px.add(32);
                i += 32;
            }
            while n - i >= 8 {
                let v0 = _mm256_loadu_ps(px);
                s0 = _mm256_fmadd_ps(v0, v0, s0);
                px = px.add(8);
                i += 8;
            }
            hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)))
        }
    };
    for &v in &x[i..n] {
        sum = v.mul_add(v, sum);
    }
    sum
}

/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_bf16_avx2(a: &[f32], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut sum = {
        // SAFETY: AVX2+FMA is active per caller contract; every load reads within `n <= min(a.len(), b.len())`.
        unsafe {
            let (mut pa, mut pb) = (a.as_ptr(), b.as_ptr());
            let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            while n - i >= 16 {
                let b0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                    pb.cast::<__m128i>(),
                ))));
                let b1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                    pb.add(8).cast::<__m128i>(),
                ))));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), b0, s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(8)), b1, s1);
                pa = pa.add(16);
                pb = pb.add(16);
                i += 16;
            }
            while n - i >= 8 {
                let b0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                    pb.cast::<__m128i>(),
                ))));
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), b0, s0);
                pa = pa.add(8);
                pb = pb.add(8);
                i += 8;
            }
            hsum256(_mm256_add_ps(s0, s1))
        }
    };
    for (&av, &bits) in a[i..n].iter().zip(&b[i..n]) {
        let bf = f32::from_bits(u32::from(bits) << 16);
        sum = av.mul_add(bf, sum);
    }
    sum
}

/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn bf16_scale_into_avx2(src: &[u16], dst: &mut [f32], scale: f32) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    // SAFETY: AVX2+FMA is active per caller contract; every load/store stays within `n <= min(src.len(), dst.len())`.
    unsafe {
        let vs = _mm256_set1_ps(scale);
        let (mut ps, mut pd) = (src.as_ptr(), dst.as_mut_ptr());
        while n - i >= 16 {
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                ps.cast::<__m128i>(),
            ))));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                ps.add(8).cast::<__m128i>(),
            ))));
            _mm256_storeu_ps(pd, _mm256_mul_ps(f0, vs));
            _mm256_storeu_ps(pd.add(8), _mm256_mul_ps(f1, vs));
            ps = ps.add(16);
            pd = pd.add(16);
            i += 16;
        }
        while n - i >= 8 {
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                ps.cast::<__m128i>(),
            ))));
            _mm256_storeu_ps(pd, _mm256_mul_ps(f0, vs));
            ps = ps.add(8);
            pd = pd.add(8);
            i += 8;
        }
    }
    for (o, &bits) in dst[i..n].iter_mut().zip(&src[i..n]) {
        *o = f32::from_bits(u32::from(bits) << 16) * scale;
    }
}

/// Column-panel-tiled, bit-exact Gated DeltaNet recurrent step over `n` rows of one value head.
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn deltanet_chunk_f32_avx2(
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
    // SAFETY: AVX2+FMA is active per caller contract; the asserts above guarantee every
    // `c * dv + j + lane` (< dk * dv), `r * qkv_stride + c` (< last_off + dk),
    // `r * qkv_stride + j + lane` (< last_off + dv), and `r * dv + j + lane` (< n * dv) is in bounds.
    unsafe {
        let sp = state.as_mut_ptr();
        let qp = q.as_ptr();
        let kp = k.as_ptr();
        let vp = v.as_ptr();
        let op = out.as_mut_ptr();
        let dp = decays.as_ptr();
        let bp = betas.as_ptr();

        while dv - j >= 32 {
            for r in 0..n {
                let vdecay = _mm256_set1_ps(*dp.add(r));
                let vbeta = _mm256_set1_ps(*bp.add(r));
                let row_q = qp.add(r * qkv_stride);
                let row_k = kp.add(r * qkv_stride);
                let (mut m0, mut m1, mut m2, mut m3) =
                    (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = _mm256_set1_ps(*row_k.add(c));
                    let r0 = _mm256_mul_ps(_mm256_loadu_ps(ps), vdecay);
                    let r1 = _mm256_mul_ps(_mm256_loadu_ps(ps.add(8)), vdecay);
                    let r2 = _mm256_mul_ps(_mm256_loadu_ps(ps.add(16)), vdecay);
                    let r3 = _mm256_mul_ps(_mm256_loadu_ps(ps.add(24)), vdecay);
                    _mm256_storeu_ps(ps, r0);
                    _mm256_storeu_ps(ps.add(8), r1);
                    _mm256_storeu_ps(ps.add(16), r2);
                    _mm256_storeu_ps(ps.add(24), r3);
                    m0 = _mm256_fmadd_ps(r0, vkr, m0);
                    m1 = _mm256_fmadd_ps(r1, vkr, m1);
                    m2 = _mm256_fmadd_ps(r2, vkr, m2);
                    m3 = _mm256_fmadd_ps(r3, vkr, m3);
                }
                let pv = vp.add(r * qkv_stride + j);
                m0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pv), m0), vbeta);
                m1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pv.add(8)), m1), vbeta);
                m2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pv.add(16)), m2), vbeta);
                m3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pv.add(24)), m3), vbeta);
                let (mut o0, mut o1, mut o2, mut o3) =
                    (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = _mm256_set1_ps(*row_k.add(c));
                    let vqr = _mm256_set1_ps(*row_q.add(c));
                    let r0 = _mm256_fmadd_ps(vkr, m0, _mm256_loadu_ps(ps));
                    let r1 = _mm256_fmadd_ps(vkr, m1, _mm256_loadu_ps(ps.add(8)));
                    let r2 = _mm256_fmadd_ps(vkr, m2, _mm256_loadu_ps(ps.add(16)));
                    let r3 = _mm256_fmadd_ps(vkr, m3, _mm256_loadu_ps(ps.add(24)));
                    _mm256_storeu_ps(ps, r0);
                    _mm256_storeu_ps(ps.add(8), r1);
                    _mm256_storeu_ps(ps.add(16), r2);
                    _mm256_storeu_ps(ps.add(24), r3);
                    o0 = _mm256_fmadd_ps(r0, vqr, o0);
                    o1 = _mm256_fmadd_ps(r1, vqr, o1);
                    o2 = _mm256_fmadd_ps(r2, vqr, o2);
                    o3 = _mm256_fmadd_ps(r3, vqr, o3);
                }
                let po = op.add(r * dv + j);
                _mm256_storeu_ps(po, o0);
                _mm256_storeu_ps(po.add(8), o1);
                _mm256_storeu_ps(po.add(16), o2);
                _mm256_storeu_ps(po.add(24), o3);
            }
            j += 32;
        }
        while dv - j >= 8 {
            for r in 0..n {
                let vdecay = _mm256_set1_ps(*dp.add(r));
                let vbeta = _mm256_set1_ps(*bp.add(r));
                let row_q = qp.add(r * qkv_stride);
                let row_k = kp.add(r * qkv_stride);
                let mut m0 = _mm256_setzero_ps();
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = _mm256_set1_ps(*row_k.add(c));
                    let r0 = _mm256_mul_ps(_mm256_loadu_ps(ps), vdecay);
                    _mm256_storeu_ps(ps, r0);
                    m0 = _mm256_fmadd_ps(r0, vkr, m0);
                }
                let pv = vp.add(r * qkv_stride + j);
                m0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(pv), m0), vbeta);
                let mut o0 = _mm256_setzero_ps();
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = _mm256_set1_ps(*row_k.add(c));
                    let vqr = _mm256_set1_ps(*row_q.add(c));
                    let r0 = _mm256_fmadd_ps(vkr, m0, _mm256_loadu_ps(ps));
                    _mm256_storeu_ps(ps, r0);
                    o0 = _mm256_fmadd_ps(r0, vqr, o0);
                }
                _mm256_storeu_ps(op.add(r * dv + j), o0);
            }
            j += 8;
        }
        for col in j..dv {
            for r in 0..n {
                let decay = *dp.add(r);
                let beta = *bp.add(r);
                let row_q = qp.add(r * qkv_stride);
                let row_k = kp.add(r * qkv_stride);
                let mut m = 0.0f32;
                for c in 0..dk {
                    let ps = sp.add(c * dv + col);
                    let s = *ps * decay;
                    *ps = s;
                    m = s.mul_add(*row_k.add(c), m);
                }
                let delta = (*vp.add(r * qkv_stride + col) - m) * beta;
                let mut o = 0.0f32;
                for c in 0..dk {
                    let ps = sp.add(c * dv + col);
                    let s = (*row_k.add(c)).mul_add(delta, *ps);
                    *ps = s;
                    o = s.mul_add(*row_q.add(c), o);
                }
                *op.add(r * dv + col) = o;
            }
        }
    }
}

/// Six rows of `a` against one 16-lane panel in exact `i = 0..n` FMA order (AVX-512F).
///
/// # Safety
/// Caller must ensure the current CPU supports `avx512f`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vision_gemm_6x16_avx512(a: [&[f32]; 6], panel: &[[f32; 16]]) -> [[f32; 16]; 6] {
    let n = panel.len();
    assert!(a.iter().all(|row| row.len() >= n), "vision_gemm_6x16: short input row");
    let mut out = [[0.0f32; 16]; 6];
    // SAFETY: AVX-512F is active per caller contract; `a[0..6].len() >= n == panel.len()`,
    // each `panel[i]` has 16 contiguous `f32` values, and `out[0..6]` has 16 writable `f32` values each.
    unsafe {
        let mut pb = panel.as_ptr().cast::<f32>();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) =
            (a[0].as_ptr(), a[1].as_ptr(), a[2].as_ptr(), a[3].as_ptr(), a[4].as_ptr(), a[5].as_ptr());
        let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        for _ in 0..n {
            let b = _mm512_loadu_ps(pb);
            s0 = _mm512_fmadd_ps(_mm512_set1_ps(*p0), b, s0);
            s1 = _mm512_fmadd_ps(_mm512_set1_ps(*p1), b, s1);
            s2 = _mm512_fmadd_ps(_mm512_set1_ps(*p2), b, s2);
            s3 = _mm512_fmadd_ps(_mm512_set1_ps(*p3), b, s3);
            s4 = _mm512_fmadd_ps(_mm512_set1_ps(*p4), b, s4);
            s5 = _mm512_fmadd_ps(_mm512_set1_ps(*p5), b, s5);
            pb = pb.add(16);
            p0 = p0.add(1);
            p1 = p1.add(1);
            p2 = p2.add(1);
            p3 = p3.add(1);
            p4 = p4.add(1);
            p5 = p5.add(1);
        }
        _mm512_storeu_ps(out[0].as_mut_ptr(), s0);
        _mm512_storeu_ps(out[1].as_mut_ptr(), s1);
        _mm512_storeu_ps(out[2].as_mut_ptr(), s2);
        _mm512_storeu_ps(out[3].as_mut_ptr(), s3);
        _mm512_storeu_ps(out[4].as_mut_ptr(), s4);
        _mm512_storeu_ps(out[5].as_mut_ptr(), s5);
    }
    out
}

/// Six rows of `a` against two 16-lane panels in exact `i = 0..n` FMA order (AVX-512F).
/// Uses 12 ZMM accumulators, 2 panel loads, and 1 shared broadcast per row (15 of 32 ZMMs).
///
/// # Safety
/// Caller must ensure the current CPU supports `avx512f`.
#[target_feature(enable = "avx512f")]
pub(crate) unsafe fn vision_gemm_6x32_avx512(
    a: [&[f32]; 6],
    panel0: &[[f32; 16]],
    panel1: &[[f32; 16]],
) -> ([[f32; 16]; 6], [[f32; 16]; 6]) {
    let n = panel0.len();
    assert_eq!(panel1.len(), n, "vision_gemm_6x32: mismatched panel lengths");
    assert!(a.iter().all(|row| row.len() >= n), "vision_gemm_6x32: short input row");
    let mut out0 = [[0.0f32; 16]; 6];
    let mut out1 = [[0.0f32; 16]; 6];
    // SAFETY: AVX-512F is active per caller contract; `a[0..6].len() >= n == panel0.len() == panel1.len()`,
    // each panel entry holds 16 contiguous `f32` values, and `out0`/`out1` each hold 6x16 writable `f32` values.
    unsafe {
        let mut pb0 = panel0.as_ptr().cast::<f32>();
        let mut pb1 = panel1.as_ptr().cast::<f32>();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) =
            (a[0].as_ptr(), a[1].as_ptr(), a[2].as_ptr(), a[3].as_ptr(), a[4].as_ptr(), a[5].as_ptr());
        let (mut s00, mut s10, mut s20, mut s30, mut s40, mut s50) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        let (mut s01, mut s11, mut s21, mut s31, mut s41, mut s51) = (
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
            _mm512_setzero_ps(),
        );
        for _ in 0..n {
            let b0 = _mm512_loadu_ps(pb0);
            let b1 = _mm512_loadu_ps(pb1);
            let va0 = _mm512_set1_ps(*p0);
            s00 = _mm512_fmadd_ps(va0, b0, s00);
            s01 = _mm512_fmadd_ps(va0, b1, s01);
            let va1 = _mm512_set1_ps(*p1);
            s10 = _mm512_fmadd_ps(va1, b0, s10);
            s11 = _mm512_fmadd_ps(va1, b1, s11);
            let va2 = _mm512_set1_ps(*p2);
            s20 = _mm512_fmadd_ps(va2, b0, s20);
            s21 = _mm512_fmadd_ps(va2, b1, s21);
            let va3 = _mm512_set1_ps(*p3);
            s30 = _mm512_fmadd_ps(va3, b0, s30);
            s31 = _mm512_fmadd_ps(va3, b1, s31);
            let va4 = _mm512_set1_ps(*p4);
            s40 = _mm512_fmadd_ps(va4, b0, s40);
            s41 = _mm512_fmadd_ps(va4, b1, s41);
            let va5 = _mm512_set1_ps(*p5);
            s50 = _mm512_fmadd_ps(va5, b0, s50);
            s51 = _mm512_fmadd_ps(va5, b1, s51);
            pb0 = pb0.add(16);
            pb1 = pb1.add(16);
            p0 = p0.add(1);
            p1 = p1.add(1);
            p2 = p2.add(1);
            p3 = p3.add(1);
            p4 = p4.add(1);
            p5 = p5.add(1);
        }
        _mm512_storeu_ps(out0[0].as_mut_ptr(), s00);
        _mm512_storeu_ps(out0[1].as_mut_ptr(), s10);
        _mm512_storeu_ps(out0[2].as_mut_ptr(), s20);
        _mm512_storeu_ps(out0[3].as_mut_ptr(), s30);
        _mm512_storeu_ps(out0[4].as_mut_ptr(), s40);
        _mm512_storeu_ps(out0[5].as_mut_ptr(), s50);
        _mm512_storeu_ps(out1[0].as_mut_ptr(), s01);
        _mm512_storeu_ps(out1[1].as_mut_ptr(), s11);
        _mm512_storeu_ps(out1[2].as_mut_ptr(), s21);
        _mm512_storeu_ps(out1[3].as_mut_ptr(), s31);
        _mm512_storeu_ps(out1[4].as_mut_ptr(), s41);
        _mm512_storeu_ps(out1[5].as_mut_ptr(), s51);
    }
    (out0, out1)
}

/// Six rows of `a` against one 16-lane panel in exact `i = 0..n` FMA order (AVX2+FMA).
/// Uses 12 YMM accumulators, 2 panel loads, and 1 broadcast (15 of 16 YMMs).
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn vision_gemm_6x16_avx2(a: [&[f32]; 6], panel: &[[f32; 16]]) -> [[f32; 16]; 6] {
    let n = panel.len();
    assert!(a.iter().all(|row| row.len() >= n), "vision_gemm_6x16: short input row");
    let mut out = [[0.0f32; 16]; 6];
    // SAFETY: AVX2+FMA is active per caller contract; `a[0..6].len() >= n == panel.len()`,
    // each `panel[i]` has 16 contiguous `f32` values, and `out[0..6]` has 16 writable `f32` values each.
    unsafe {
        let mut pb = panel.as_ptr().cast::<f32>();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) =
            (a[0].as_ptr(), a[1].as_ptr(), a[2].as_ptr(), a[3].as_ptr(), a[4].as_ptr(), a[5].as_ptr());
        let (mut s0l, mut s0h) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut s1l, mut s1h) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut s2l, mut s2h) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut s3l, mut s3h) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut s4l, mut s4h) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut s5l, mut s5h) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        for _ in 0..n {
            let bl = _mm256_loadu_ps(pb);
            let bh = _mm256_loadu_ps(pb.add(8));
            let va0 = _mm256_set1_ps(*p0);
            s0l = _mm256_fmadd_ps(va0, bl, s0l);
            s0h = _mm256_fmadd_ps(va0, bh, s0h);
            let va1 = _mm256_set1_ps(*p1);
            s1l = _mm256_fmadd_ps(va1, bl, s1l);
            s1h = _mm256_fmadd_ps(va1, bh, s1h);
            let va2 = _mm256_set1_ps(*p2);
            s2l = _mm256_fmadd_ps(va2, bl, s2l);
            s2h = _mm256_fmadd_ps(va2, bh, s2h);
            let va3 = _mm256_set1_ps(*p3);
            s3l = _mm256_fmadd_ps(va3, bl, s3l);
            s3h = _mm256_fmadd_ps(va3, bh, s3h);
            let va4 = _mm256_set1_ps(*p4);
            s4l = _mm256_fmadd_ps(va4, bl, s4l);
            s4h = _mm256_fmadd_ps(va4, bh, s4h);
            let va5 = _mm256_set1_ps(*p5);
            s5l = _mm256_fmadd_ps(va5, bl, s5l);
            s5h = _mm256_fmadd_ps(va5, bh, s5h);
            pb = pb.add(16);
            p0 = p0.add(1);
            p1 = p1.add(1);
            p2 = p2.add(1);
            p3 = p3.add(1);
            p4 = p4.add(1);
            p5 = p5.add(1);
        }
        _mm256_storeu_ps(out[0].as_mut_ptr(), s0l);
        _mm256_storeu_ps(out[0].as_mut_ptr().add(8), s0h);
        _mm256_storeu_ps(out[1].as_mut_ptr(), s1l);
        _mm256_storeu_ps(out[1].as_mut_ptr().add(8), s1h);
        _mm256_storeu_ps(out[2].as_mut_ptr(), s2l);
        _mm256_storeu_ps(out[2].as_mut_ptr().add(8), s2h);
        _mm256_storeu_ps(out[3].as_mut_ptr(), s3l);
        _mm256_storeu_ps(out[3].as_mut_ptr().add(8), s3h);
        _mm256_storeu_ps(out[4].as_mut_ptr(), s4l);
        _mm256_storeu_ps(out[4].as_mut_ptr().add(8), s4h);
        _mm256_storeu_ps(out[5].as_mut_ptr(), s5l);
        _mm256_storeu_ps(out[5].as_mut_ptr().add(8), s5h);
    }
    out
}

/// 16-lane AVX-512F `exp_cephes_normal` matching `crate::kernels::exp_cephes_normal` bit-for-bit
/// for inputs in `[-87.0, 0.0]`.
#[inline]
#[target_feature(enable = "avx512f")]
fn exp_cephes_normal_avx512(x: __m512) -> __m512 {
    let magic = _mm512_set1_ps(CEPHES_MAGIC);
    // In [-87.0, 0.0], `z = x * LOG2_E` lies in [-125.52, 0.0]; adding 1.5 * 2^23 rounds to
    // nearest-even integer (exact ULP = 1.0 in [2^23, 2^24)) and leaves `0x4B40_0000 + n` in bits.
    let magic_sum = _mm512_add_ps(_mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E)), magic);
    let n = _mm512_sub_ps(magic_sum, magic);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(CEPHES_LN2_HI), x);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(CEPHES_LN2_LO), r);
    let mut y = _mm512_set1_ps(CEPHES_P0);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(CEPHES_P1));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(CEPHES_P2));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(CEPHES_P3));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(CEPHES_P4));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(CEPHES_P5));
    let bits =
        _mm512_slli_epi32::<23>(_mm512_sub_epi32(_mm512_castps_si512(magic_sum), _mm512_set1_epi32(CEPHES_BIAS)));
    let poly = _mm512_fmadd_ps(y, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0)));
    _mm512_mul_ps(poly, _mm512_castsi512_ps(bits))
}

/// 8-lane AVX2+FMA `exp_cephes_normal` matching `crate::kernels::exp_cephes_normal` bit-for-bit
/// for inputs in `[-87.0, 0.0]`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp_cephes_normal_avx2(x: __m256) -> __m256 {
    let magic = _mm256_set1_ps(CEPHES_MAGIC);
    let magic_sum = _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)), magic);
    let n = _mm256_sub_ps(magic_sum, magic);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(CEPHES_LN2_HI), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(CEPHES_LN2_LO), r);
    let mut y = _mm256_set1_ps(CEPHES_P0);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(CEPHES_P1));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(CEPHES_P2));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(CEPHES_P3));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(CEPHES_P4));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(CEPHES_P5));
    let bits =
        _mm256_slli_epi32::<23>(_mm256_sub_epi32(_mm256_castps_si256(magic_sum), _mm256_set1_epi32(CEPHES_BIAS)));
    let poly = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    _mm256_mul_ps(poly, _mm256_castsi256_ps(bits))
}

/// Bit-exact AVX-512F implementation of [`super::softmax_fast_in_place`].
///
/// # Safety
/// Caller must ensure the current CPU supports `avx512f`, `avx2`, and `fma`.
#[target_feature(enable = "avx512f,avx2,fma")]
pub(crate) unsafe fn softmax_fast_in_place_avx512(probs: &mut [f32]) {
    let n = probs.len();
    if n == 0 {
        return;
    }

    let (peak, low) = {
        let mut hi_arr = [f32::NEG_INFINITY; 16];
        let mut lo_arr = [f32::INFINITY; 16];
        let mut nf_arr = [0.0f32; 16];
        let mut i = 0usize;
        // SAFETY: AVX-512F is active per caller contract; every load stays within `n == probs.len()`.
        unsafe {
            let mut p = probs.as_ptr();
            let mut hi0 = _mm512_set1_ps(f32::NEG_INFINITY);
            let mut hi1 = hi0;
            let mut lo0 = _mm512_set1_ps(f32::INFINITY);
            let mut lo1 = lo0;
            // For finite v, v - v == 0.0; for NaN or +/-Inf, v - v == NaN and persists under add.
            let mut nf = _mm512_setzero_ps();
            while n - i >= 32 {
                let v0 = _mm512_loadu_ps(p);
                let v1 = _mm512_loadu_ps(p.add(16));
                hi0 = _mm512_max_ps(v0, hi0);
                hi1 = _mm512_max_ps(v1, hi1);
                lo0 = _mm512_min_ps(v0, lo0);
                lo1 = _mm512_min_ps(v1, lo1);
                nf = _mm512_add_ps(nf, _mm512_sub_ps(v0, v0));
                nf = _mm512_add_ps(nf, _mm512_sub_ps(v1, v1));
                p = p.add(32);
                i += 32;
            }
            while n - i >= 16 {
                let v0 = _mm512_loadu_ps(p);
                hi0 = _mm512_max_ps(v0, hi0);
                lo0 = _mm512_min_ps(v0, lo0);
                nf = _mm512_add_ps(nf, _mm512_sub_ps(v0, v0));
                p = p.add(16);
                i += 16;
            }
            _mm512_storeu_ps(hi_arr.as_mut_ptr(), _mm512_max_ps(hi1, hi0));
            _mm512_storeu_ps(lo_arr.as_mut_ptr(), _mm512_min_ps(lo1, lo0));
            _mm512_storeu_ps(nf_arr.as_mut_ptr(), nf);
        }
        let mut peak = hi_arr.into_iter().fold(f32::NEG_INFINITY, |m, v| if m < v { v } else { m });
        let mut low = if nf_arr.iter().any(|v| v.is_nan()) {
            f32::NEG_INFINITY
        } else {
            lo_arr.into_iter().fold(f32::INFINITY, |m, v| if v < m { v } else { m })
        };
        for &v in &probs[i..n] {
            if peak < v {
                peak = v;
            }
            if v.is_nan() {
                low = f32::NEG_INFINITY;
            } else if v < low {
                low = v;
            }
        }
        (peak, low)
    };

    let mut total = 0.0f64;
    if peak - low <= 87.0 {
        let mut i = 0usize;
        // SAFETY: AVX-512F and AVX2+FMA are active per caller contract; every load/store
        // stays within `n == probs.len()`, and `sums_arr` holds 8 writable floats.
        unsafe {
            let vpeak512 = _mm512_set1_ps(peak);
            let vpeak256 = _mm256_set1_ps(peak);
            let mut p = probs.as_mut_ptr();
            let mut sums_arr = [0.0f32; 8];
            while n - i >= 64 {
                let e0 = exp_cephes_normal_avx512(_mm512_sub_ps(_mm512_loadu_ps(p), vpeak512));
                let e1 = exp_cephes_normal_avx512(_mm512_sub_ps(_mm512_loadu_ps(p.add(16)), vpeak512));
                let e2 = exp_cephes_normal_avx512(_mm512_sub_ps(_mm512_loadu_ps(p.add(32)), vpeak512));
                let e3 = exp_cephes_normal_avx512(_mm512_sub_ps(_mm512_loadu_ps(p.add(48)), vpeak512));
                _mm512_storeu_ps(p, e0);
                _mm512_storeu_ps(p.add(16), e1);
                _mm512_storeu_ps(p.add(32), e2);
                _mm512_storeu_ps(p.add(48), e3);
                // Preserve exact 8-block sequential lane-sum order of `softmax_fast_in_place`
                // directly from registers without reloading stored halves.
                let mut sums = _mm256_add_ps(_mm512_castps512_ps256(e0), hi256(e0));
                sums = _mm256_add_ps(sums, _mm512_castps512_ps256(e1));
                sums = _mm256_add_ps(sums, hi256(e1));
                sums = _mm256_add_ps(sums, _mm512_castps512_ps256(e2));
                sums = _mm256_add_ps(sums, hi256(e2));
                sums = _mm256_add_ps(sums, _mm512_castps512_ps256(e3));
                sums = _mm256_add_ps(sums, hi256(e3));
                _mm256_storeu_ps(sums_arr.as_mut_ptr(), sums);
                total += sums_arr.into_iter().map(f64::from).sum::<f64>();
                p = p.add(64);
                i += 64;
            }
            if n - i >= 8 {
                let mut sums = _mm256_setzero_ps();
                while n - i >= 8 {
                    let e = exp_cephes_normal_avx2(_mm256_sub_ps(_mm256_loadu_ps(p), vpeak256));
                    _mm256_storeu_ps(p, e);
                    sums = _mm256_add_ps(sums, e);
                    p = p.add(8);
                    i += 8;
                }
                _mm256_storeu_ps(sums_arr.as_mut_ptr(), sums);
                total += sums_arr.into_iter().map(f64::from).sum::<f64>();
            }
        }
        for p in &mut probs[i..n] {
            *p = (*p - peak).exp();
            total += f64::from(*p);
        }
    } else {
        for p in &mut *probs {
            *p = (*p - peak).exp();
        }
        total = probs.iter().fold(0.0, |sum, &p| sum + f64::from(p));
    }

    let inv = (1.0 / total) as f32;
    let mut i = 0usize;
    // SAFETY: AVX-512F is active per caller contract; every load/store stays within `n == probs.len()`.
    unsafe {
        let vinv = _mm512_set1_ps(inv);
        let mut p = probs.as_mut_ptr();
        while n - i >= 32 {
            _mm512_storeu_ps(p, _mm512_mul_ps(_mm512_loadu_ps(p), vinv));
            _mm512_storeu_ps(p.add(16), _mm512_mul_ps(_mm512_loadu_ps(p.add(16)), vinv));
            p = p.add(32);
            i += 32;
        }
        while n - i >= 16 {
            _mm512_storeu_ps(p, _mm512_mul_ps(_mm512_loadu_ps(p), vinv));
            p = p.add(16);
            i += 16;
        }
    }
    for p in &mut probs[i..n] {
        *p *= inv;
    }
}

/// Bit-exact AVX2+FMA implementation of [`super::softmax_fast_in_place`].
///
/// # Safety
/// Caller must ensure the current CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn softmax_fast_in_place_avx2(probs: &mut [f32]) {
    let n = probs.len();
    if n == 0 {
        return;
    }

    let (peak, low) = {
        let mut hi_arr = [f32::NEG_INFINITY; 8];
        let mut lo_arr = [f32::INFINITY; 8];
        let mut nf_arr = [0.0f32; 8];
        let mut i = 0usize;
        // SAFETY: AVX2+FMA is active per caller contract; every load stays within `n == probs.len()`.
        unsafe {
            let mut p = probs.as_ptr();
            let mut hi0 = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut hi1 = hi0;
            let mut lo0 = _mm256_set1_ps(f32::INFINITY);
            let mut lo1 = lo0;
            let mut nf = _mm256_setzero_ps();
            while n - i >= 16 {
                let v0 = _mm256_loadu_ps(p);
                let v1 = _mm256_loadu_ps(p.add(8));
                hi0 = _mm256_max_ps(v0, hi0);
                hi1 = _mm256_max_ps(v1, hi1);
                lo0 = _mm256_min_ps(v0, lo0);
                lo1 = _mm256_min_ps(v1, lo1);
                nf = _mm256_add_ps(nf, _mm256_sub_ps(v0, v0));
                nf = _mm256_add_ps(nf, _mm256_sub_ps(v1, v1));
                p = p.add(16);
                i += 16;
            }
            while n - i >= 8 {
                let v0 = _mm256_loadu_ps(p);
                hi0 = _mm256_max_ps(v0, hi0);
                lo0 = _mm256_min_ps(v0, lo0);
                nf = _mm256_add_ps(nf, _mm256_sub_ps(v0, v0));
                p = p.add(8);
                i += 8;
            }
            _mm256_storeu_ps(hi_arr.as_mut_ptr(), _mm256_max_ps(hi1, hi0));
            _mm256_storeu_ps(lo_arr.as_mut_ptr(), _mm256_min_ps(lo1, lo0));
            _mm256_storeu_ps(nf_arr.as_mut_ptr(), nf);
        }
        let mut peak = hi_arr.into_iter().fold(f32::NEG_INFINITY, |m, v| if m < v { v } else { m });
        let mut low = if nf_arr.iter().any(|v| v.is_nan()) {
            f32::NEG_INFINITY
        } else {
            lo_arr.into_iter().fold(f32::INFINITY, |m, v| if v < m { v } else { m })
        };
        for &v in &probs[i..n] {
            if peak < v {
                peak = v;
            }
            if v.is_nan() {
                low = f32::NEG_INFINITY;
            } else if v < low {
                low = v;
            }
        }
        (peak, low)
    };

    let mut total = 0.0f64;
    if peak - low <= 87.0 {
        let mut i = 0usize;
        // SAFETY: AVX2+FMA is active per caller contract; every load/store stays within `n == probs.len()`.
        unsafe {
            let vpeak = _mm256_set1_ps(peak);
            let mut p = probs.as_mut_ptr();
            let mut sums_arr = [0.0f32; 8];
            while n - i >= 64 {
                let mut sums = _mm256_setzero_ps();
                let mut b = 0usize;
                while b < 64 {
                    let e0 = exp_cephes_normal_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(b)), vpeak));
                    let e1 = exp_cephes_normal_avx2(_mm256_sub_ps(_mm256_loadu_ps(p.add(b + 8)), vpeak));
                    _mm256_storeu_ps(p.add(b), e0);
                    _mm256_storeu_ps(p.add(b + 8), e1);
                    sums = _mm256_add_ps(sums, e0);
                    sums = _mm256_add_ps(sums, e1);
                    b += 16;
                }
                _mm256_storeu_ps(sums_arr.as_mut_ptr(), sums);
                total += sums_arr.into_iter().map(f64::from).sum::<f64>();
                p = p.add(64);
                i += 64;
            }
            if n - i >= 8 {
                let mut sums = _mm256_setzero_ps();
                while n - i >= 8 {
                    let e = exp_cephes_normal_avx2(_mm256_sub_ps(_mm256_loadu_ps(p), vpeak));
                    _mm256_storeu_ps(p, e);
                    sums = _mm256_add_ps(sums, e);
                    p = p.add(8);
                    i += 8;
                }
                _mm256_storeu_ps(sums_arr.as_mut_ptr(), sums);
                total += sums_arr.into_iter().map(f64::from).sum::<f64>();
            }
        }
        for p in &mut probs[i..n] {
            *p = (*p - peak).exp();
            total += f64::from(*p);
        }
    } else {
        for p in &mut *probs {
            *p = (*p - peak).exp();
        }
        total = probs.iter().fold(0.0, |sum, &p| sum + f64::from(p));
    }

    let inv = (1.0 / total) as f32;
    let mut i = 0usize;
    // SAFETY: AVX2+FMA is active per caller contract; every load/store stays within `n == probs.len()`.
    unsafe {
        let vinv = _mm256_set1_ps(inv);
        let mut p = probs.as_mut_ptr();
        while n - i >= 16 {
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), vinv));
            _mm256_storeu_ps(p.add(8), _mm256_mul_ps(_mm256_loadu_ps(p.add(8)), vinv));
            p = p.add(16);
            i += 16;
        }
        while n - i >= 8 {
            _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), vinv));
            p = p.add(8);
            i += 8;
        }
    }
    for p in &mut probs[i..n] {
        *p *= inv;
    }
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> Option<f32> {
    // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
    has_avx2_fma().then(|| unsafe { dot_f32_avx2(a, b) })
}

#[inline]
pub(crate) fn dot4_f32(q: &[f32], k: [&[f32]; 4]) -> Option<[f32; 4]> {
    // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
    has_avx2_fma().then(|| unsafe { dot4_f32_avx2(q, k) })
}

#[inline]
pub(crate) fn axpy4_f32(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) -> bool {
    if has_avx2_fma() {
        // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
        unsafe { axpy4_f32_avx2(p, v, r) };
        true
    } else {
        false
    }
}

#[inline]
pub(crate) fn sum_sq_f32(x: &[f32]) -> Option<f32> {
    // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
    has_avx2_fma().then(|| unsafe { sum_sq_f32_avx2(x) })
}

#[inline]
pub(crate) fn dot_bf16(a: &[f32], b: &[u16]) -> Option<f32> {
    // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
    has_avx2_fma().then(|| unsafe { dot_bf16_avx2(a, b) })
}

#[inline]
pub(crate) fn bf16_scale_into(src: &[u16], dst: &mut [f32], scale: f32) -> bool {
    if has_avx2_fma() {
        // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
        unsafe { bf16_scale_into_avx2(src, dst, scale) };
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn deltanet_chunk_f32(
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
) -> bool {
    if has_avx2_fma() {
        // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
        unsafe { deltanet_chunk_f32_avx2(state, q, k, v, qkv_stride, decays, betas, out, dk, dv) };
        true
    } else {
        false
    }
}

#[inline]
pub(crate) fn vision_gemm_6x16(a: [&[f32]; 6], panel: &[[f32; 16]]) -> Option<[[f32; 16]; 6]> {
    if has_avx512f() {
        // SAFETY: guarded by runtime/compile-time AVX-512F feature check.
        return Some(unsafe { vision_gemm_6x16_avx512(a, panel) });
    }
    if has_avx2_fma() {
        // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
        return Some(unsafe { vision_gemm_6x16_avx2(a, panel) });
    }
    None
}

type VisionTile = [[f32; 16]; 6];

#[inline]
pub(crate) fn vision_gemm_6x32(
    a: [&[f32]; 6],
    panel0: &[[f32; 16]],
    panel1: &[[f32; 16]],
) -> Option<(VisionTile, VisionTile)> {
    if has_avx512f() {
        // SAFETY: guarded by runtime/compile-time AVX-512F feature check.
        return Some(unsafe { vision_gemm_6x32_avx512(a, panel0, panel1) });
    }
    if has_avx2_fma() {
        // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
        return Some(unsafe { (vision_gemm_6x16_avx2(a, panel0), vision_gemm_6x16_avx2(a, panel1)) });
    }
    None
}

#[inline]
pub(crate) fn softmax_fast_in_place(probs: &mut [f32]) -> bool {
    if has_avx512f() && has_avx2_fma() {
        // SAFETY: guarded by runtime/compile-time AVX-512F and AVX2+FMA feature checks.
        unsafe { softmax_fast_in_place_avx512(probs) };
        return true;
    }
    if has_avx2_fma() {
        // SAFETY: guarded by runtime/compile-time AVX2+FMA feature check.
        unsafe { softmax_fast_in_place_avx2(probs) };
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_seq(seed: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale
            })
            .collect()
    }

    fn assert_bits_or_nan(got: &[f32], want: &[f32], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "{label}[{i}]: got {g} != want {w}");
            }
        }
    }

    #[test]
    fn avx2_and_avx512_vision_kernels_match_scalar_bit_for_bit() {
        eprintln!("avx2={} avx512f={}", has_avx2_fma(), has_avx512f());
        for inner in [0usize, 1, 3, 7, 8, 15, 16, 17, 64, 128] {
            let rows: Vec<Vec<f32>> = (0..6).map(|r| test_seq(31 + r as u32 * 17, inner, 3.0)).collect();
            let a: [&[f32]; 6] = std::array::from_fn(|r| rows[r].as_slice());
            let p0_flat = test_seq(97, inner * 16, 2.5);
            let p1_flat = test_seq(131, inner * 16, 2.5);
            let p0 = p0_flat.as_chunks::<16>().0;
            let p1 = p1_flat.as_chunks::<16>().0;
            let want0 = super::super::vision_gemm_6x16_scalar(a, p0);
            let want1 = super::super::vision_gemm_6x16_scalar(a, p1);
            if has_avx2_fma() {
                // SAFETY: guarded by `has_avx2_fma()`.
                let got0 = unsafe { vision_gemm_6x16_avx2(a, p0) };
                for r in 0..6 {
                    assert_bits_or_nan(&got0[r], &want0[r], &format!("avx2 6x16 inner={inner} row={r}"));
                }
            }
            if has_avx512f() {
                // SAFETY: guarded by `has_avx512f()`.
                let got0 = unsafe { vision_gemm_6x16_avx512(a, p0) };
                // SAFETY: guarded by `has_avx512f()`.
                let (got32_0, got32_1) = unsafe { vision_gemm_6x32_avx512(a, p0, p1) };
                for r in 0..6 {
                    assert_bits_or_nan(&got0[r], &want0[r], &format!("avx512 6x16 inner={inner} row={r}"));
                    assert_bits_or_nan(&got32_0[r], &want0[r], &format!("avx512 6x32[0] inner={inner} row={r}"));
                    assert_bits_or_nan(&got32_1[r], &want1[r], &format!("avx512 6x32[1] inner={inner} row={r}"));
                }
            }
        }
    }

    #[test]
    fn avx2_and_avx512_softmax_match_reference_bit_for_bit() {
        eprintln!("avx2={} avx512f={}", has_avx2_fma(), has_avx512f());
        let mut cases: Vec<(String, Vec<f32>)> = Vec::new();
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 53, 63, 64, 65, 127, 128, 129, 197, 2304] {
            cases.push((format!("normal_{n}"), test_seq(500 + n as u32, n, 20.0)));
        }
        // Half-integer ties for x * LOG2_E, signed zeros, and -87.0 boundary.
        let inv_log2e = 1.0f32 / std::f32::consts::LOG2_E;
        let mut ties = vec![0.0f32; 80];
        for (i, dst) in ties.iter_mut().enumerate() {
            *dst = match i {
                0 => 0.0,
                1 => -0.0,
                2 => -87.0,
                _ => -((i as f32) - 0.5) * inv_log2e,
            };
        }
        cases.push(("ties_and_boundary".into(), ties));
        // Wide span (> 87.0) forcing libm fallback.
        let mut wide = test_seq(777, 131, 60.0);
        wide[0] = 50.0;
        wide[130] = -50.0;
        cases.push(("wide_span".into(), wide));
        // Non-finite inputs (NaN, +Inf, -Inf), including all-non-finite and < 64-element cases.
        for (tag, val, idx) in [
            ("nan_head", f32::NAN, 0usize),
            ("nan_mid", f32::NAN, 37),
            ("nan_tail", f32::NAN, 70),
            ("pos_inf", f32::INFINITY, 19),
            ("neg_inf", f32::NEG_INFINITY, 41),
        ] {
            let mut v = test_seq(901, 71, 5.0);
            v[idx] = val;
            cases.push((tag.into(), v));
        }
        for (tag, val) in [("all_nan", f32::NAN), ("all_neg_inf", f32::NEG_INFINITY), ("all_pos_inf", f32::INFINITY)] {
            cases.push((format!("{tag}_71"), vec![val; 71]));
            cases.push((format!("{tag}_17"), vec![val; 17]));
        }
        for (tag, val, idx) in [
            ("n17_nan_0", f32::NAN, 0usize),
            ("n17_nan_15", f32::NAN, 15),
            ("n17_nan_16", f32::NAN, 16),
            ("n17_pos_inf_16", f32::INFINITY, 16),
            ("n17_neg_inf_16", f32::NEG_INFINITY, 16),
        ] {
            let mut v = test_seq(953, 17, 5.0);
            v[idx] = val;
            cases.push((tag.into(), v));
        }

        for (label, input) in cases {
            let mut want = input.clone();
            super::super::softmax_fast_in_place(&mut want);
            if has_avx2_fma() {
                let mut got = input.clone();
                // SAFETY: guarded by `has_avx2_fma()`.
                unsafe { softmax_fast_in_place_avx2(&mut got) };
                assert_bits_or_nan(&got, &want, &format!("avx2 softmax {label}"));
            }
            if has_avx512f() && has_avx2_fma() {
                let mut got = input.clone();
                // SAFETY: guarded by `has_avx512f() && has_avx2_fma()`.
                unsafe { softmax_fast_in_place_avx512(&mut got) };
                assert_bits_or_nan(&got, &want, &format!("avx512 softmax {label}"));
            }
        }
    }
}
