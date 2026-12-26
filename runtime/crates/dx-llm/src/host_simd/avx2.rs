// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#![allow(unsafe_code)]

use std::arch::x86_64::*;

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
