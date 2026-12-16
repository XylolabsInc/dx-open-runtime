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

#[inline]
#[target_feature(enable = "avx2,fma")]
fn hsum256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: AVX2+FMA is active per target_feature; all loads stay within `n` elements.
    unsafe {
        let (mut i, mut pa, mut pb) = (0usize, a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) =
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        while i + 32 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb), s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(8)), _mm256_loadu_ps(pb.add(8)), s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(16)), _mm256_loadu_ps(pb.add(16)), s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(24)), _mm256_loadu_ps(pb.add(24)), s3);
            pa = pa.add(32);
            pb = pb.add(32);
            i += 32;
        }
        while i + 8 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb), s0);
            pa = pa.add(8);
            pb = pb.add(8);
            i += 8;
        }
        let mut sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
        while i < n {
            sum = (*a.get_unchecked(i)).mul_add(*b.get_unchecked(i), sum);
            i += 1;
        }
        sum
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn dot4_f32_avx2(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len();
    debug_assert!(k.iter().all(|row| row.len() >= n));
    // SAFETY: AVX2+FMA is active per target_feature; all loads stay within `n` elements.
    unsafe {
        let mut pq = q.as_ptr();
        let (mut p0, mut p1, mut p2, mut p3) = (k[0].as_ptr(), k[1].as_ptr(), k[2].as_ptr(), k[3].as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) =
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let (mut b0, mut b1, mut b2, mut b3) =
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0usize;
        while i + 16 <= n {
            let q0 = _mm256_loadu_ps(pq);
            let q1 = _mm256_loadu_ps(pq.add(8));
            a0 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p0), a0);
            b0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p0.add(8)), b0);
            a1 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p1), a1);
            b1 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p1.add(8)), b1);
            a2 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p2), a2);
            b2 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p2.add(8)), b2);
            a3 = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p3), a3);
            b3 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p3.add(8)), b3);
            pq = pq.add(16);
            p0 = p0.add(16);
            p1 = p1.add(16);
            p2 = p2.add(16);
            p3 = p3.add(16);
            i += 16;
        }
        while i + 8 <= n {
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
        let mut out = [
            hsum256(_mm256_add_ps(a0, b0)),
            hsum256(_mm256_add_ps(a1, b1)),
            hsum256(_mm256_add_ps(a2, b2)),
            hsum256(_mm256_add_ps(a3, b3)),
        ];
        while i < n {
            let qv = *q.get_unchecked(i);
            out[0] = qv.mul_add(*k[0].get_unchecked(i), out[0]);
            out[1] = qv.mul_add(*k[1].get_unchecked(i), out[1]);
            out[2] = qv.mul_add(*k[2].get_unchecked(i), out[2]);
            out[3] = qv.mul_add(*k[3].get_unchecked(i), out[3]);
            i += 1;
        }
        out
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn axpy4_f32_avx2(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) {
    let n = r.len();
    debug_assert!(v.iter().all(|row| row.len() >= n));
    // SAFETY: AVX2+FMA is active per target_feature; all loads/stores stay within `n` elements.
    unsafe {
        let (vp0, vp1, vp2, vp3) =
            (_mm256_set1_ps(p[0]), _mm256_set1_ps(p[1]), _mm256_set1_ps(p[2]), _mm256_set1_ps(p[3]));
        let mut pr = r.as_mut_ptr();
        let (mut v0, mut v1, mut v2, mut v3) = (v[0].as_ptr(), v[1].as_ptr(), v[2].as_ptr(), v[3].as_ptr());
        let mut i = 0usize;
        while i + 16 <= n {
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
        while i + 8 <= n {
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
        while i < n {
            let acc = *r.get_unchecked(i);
            let acc = p[0].mul_add(*v[0].get_unchecked(i), acc);
            let acc = p[1].mul_add(*v[1].get_unchecked(i), acc);
            let acc = p[2].mul_add(*v[2].get_unchecked(i), acc);
            *r.get_unchecked_mut(i) = p[3].mul_add(*v[3].get_unchecked(i), acc);
            i += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn sum_sq_f32_avx2(x: &[f32]) -> f32 {
    let n = x.len();
    // SAFETY: AVX2+FMA is active per target_feature; all loads stay within `n` elements.
    unsafe {
        let (mut i, mut px) = (0usize, x.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) =
            (_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps());
        while i + 32 <= n {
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
        while i + 8 <= n {
            let v0 = _mm256_loadu_ps(px);
            s0 = _mm256_fmadd_ps(v0, v0, s0);
            px = px.add(8);
            i += 8;
        }
        let mut sum = hsum256(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
        while i < n {
            let v = *x.get_unchecked(i);
            sum = v.mul_add(v, sum);
            i += 1;
        }
        sum
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn dot_bf16_avx2(a: &[f32], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: AVX2+FMA is active per target_feature; all loads stay within `n` elements.
    unsafe {
        let (mut i, mut pa, mut pb) = (0usize, a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        while i + 16 <= n {
            let b0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                pb as *const __m128i,
            ))));
            let b1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                pb.add(8) as *const __m128i
            ))));
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), b0, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(8)), b1, s1);
            pa = pa.add(16);
            pb = pb.add(16);
            i += 16;
        }
        while i + 8 <= n {
            let b0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                pb as *const __m128i,
            ))));
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa), b0, s0);
            pa = pa.add(8);
            pb = pb.add(8);
            i += 8;
        }
        let mut sum = hsum256(_mm256_add_ps(s0, s1));
        while i < n {
            let bf = f32::from_bits(u32::from(*b.get_unchecked(i)) << 16);
            sum = (*a.get_unchecked(i)).mul_add(bf, sum);
            i += 1;
        }
        sum
    }
}

#[target_feature(enable = "avx2,fma")]
pub(crate) fn bf16_scale_into_avx2(src: &[u16], dst: &mut [f32], scale: f32) {
    let n = src.len().min(dst.len());
    // SAFETY: AVX2+FMA is active per target_feature; all loads/stores stay within `n` elements.
    unsafe {
        let vs = _mm256_set1_ps(scale);
        let (mut i, mut ps, mut pd) = (0usize, src.as_ptr(), dst.as_mut_ptr());
        while i + 16 <= n {
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                ps as *const __m128i,
            ))));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                ps.add(8) as *const __m128i
            ))));
            _mm256_storeu_ps(pd, _mm256_mul_ps(f0, vs));
            _mm256_storeu_ps(pd.add(8), _mm256_mul_ps(f1, vs));
            ps = ps.add(16);
            pd = pd.add(16);
            i += 16;
        }
        while i + 8 <= n {
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                ps as *const __m128i,
            ))));
            _mm256_storeu_ps(pd, _mm256_mul_ps(f0, vs));
            ps = ps.add(8);
            pd = pd.add(8);
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = f32::from_bits(u32::from(*src.get_unchecked(i)) << 16) * scale;
            i += 1;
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
