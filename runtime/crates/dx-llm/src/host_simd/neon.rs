// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#![allow(unsafe_code)]

use std::arch::aarch64::*;

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: aarch64 always provides NEON; every pointer stays within `n` elements.
    unsafe {
        let (mut i, mut pa, mut pb) = (0usize, a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        while i + 16 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(pa), vld1q_f32(pb));
            s1 = vfmaq_f32(s1, vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4)));
            s2 = vfmaq_f32(s2, vld1q_f32(pa.add(8)), vld1q_f32(pb.add(8)));
            s3 = vfmaq_f32(s3, vld1q_f32(pa.add(12)), vld1q_f32(pb.add(12)));
            pa = pa.add(16);
            pb = pb.add(16);
            i += 16;
        }
        while i + 4 <= n {
            s0 = vfmaq_f32(s0, vld1q_f32(pa), vld1q_f32(pb));
            pa = pa.add(4);
            pb = pb.add(4);
            i += 4;
        }
        let sum_vec = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        let mut sum = vaddvq_f32(sum_vec);
        while i < n {
            sum = (*a.get_unchecked(i)).mul_add(*b.get_unchecked(i), sum);
            i += 1;
        }
        sum
    }
}

#[inline]
pub(crate) fn dot4_f32(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len();
    debug_assert!(k.iter().all(|row| row.len() >= n));
    // SAFETY: aarch64 always provides NEON; pointers stay within `n` elements.
    unsafe {
        let mut pq = q.as_ptr();
        let (mut p0, mut p1, mut p2, mut p3) = (k[0].as_ptr(), k[1].as_ptr(), k[2].as_ptr(), k[3].as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut b0, mut b1, mut b2, mut b3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut i = 0usize;
        while i + 8 <= n {
            let q0 = vld1q_f32(pq);
            let q1 = vld1q_f32(pq.add(4));
            a0 = vfmaq_f32(a0, q0, vld1q_f32(p0));
            b0 = vfmaq_f32(b0, q1, vld1q_f32(p0.add(4)));
            a1 = vfmaq_f32(a1, q0, vld1q_f32(p1));
            b1 = vfmaq_f32(b1, q1, vld1q_f32(p1.add(4)));
            a2 = vfmaq_f32(a2, q0, vld1q_f32(p2));
            b2 = vfmaq_f32(b2, q1, vld1q_f32(p2.add(4)));
            a3 = vfmaq_f32(a3, q0, vld1q_f32(p3));
            b3 = vfmaq_f32(b3, q1, vld1q_f32(p3.add(4)));
            pq = pq.add(8);
            p0 = p0.add(8);
            p1 = p1.add(8);
            p2 = p2.add(8);
            p3 = p3.add(8);
            i += 8;
        }
        while i + 4 <= n {
            let q0 = vld1q_f32(pq);
            a0 = vfmaq_f32(a0, q0, vld1q_f32(p0));
            a1 = vfmaq_f32(a1, q0, vld1q_f32(p1));
            a2 = vfmaq_f32(a2, q0, vld1q_f32(p2));
            a3 = vfmaq_f32(a3, q0, vld1q_f32(p3));
            pq = pq.add(4);
            p0 = p0.add(4);
            p1 = p1.add(4);
            p2 = p2.add(4);
            p3 = p3.add(4);
            i += 4;
        }
        let mut out = [
            vaddvq_f32(vaddq_f32(a0, b0)),
            vaddvq_f32(vaddq_f32(a1, b1)),
            vaddvq_f32(vaddq_f32(a2, b2)),
            vaddvq_f32(vaddq_f32(a3, b3)),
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

#[inline]
pub(crate) fn axpy4_f32(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) {
    let n = r.len();
    debug_assert!(v.iter().all(|row| row.len() >= n));
    // SAFETY: aarch64 always provides NEON; pointers stay within `n` elements.
    unsafe {
        let (vp0, vp1, vp2, vp3) = (vdupq_n_f32(p[0]), vdupq_n_f32(p[1]), vdupq_n_f32(p[2]), vdupq_n_f32(p[3]));
        let mut pr = r.as_mut_ptr();
        let (mut v0, mut v1, mut v2, mut v3) = (v[0].as_ptr(), v[1].as_ptr(), v[2].as_ptr(), v[3].as_ptr());
        let mut i = 0usize;
        while i + 8 <= n {
            let mut r0 = vld1q_f32(pr);
            let mut r1 = vld1q_f32(pr.add(4));
            r0 = vfmaq_f32(r0, vp0, vld1q_f32(v0));
            r1 = vfmaq_f32(r1, vp0, vld1q_f32(v0.add(4)));
            r0 = vfmaq_f32(r0, vp1, vld1q_f32(v1));
            r1 = vfmaq_f32(r1, vp1, vld1q_f32(v1.add(4)));
            r0 = vfmaq_f32(r0, vp2, vld1q_f32(v2));
            r1 = vfmaq_f32(r1, vp2, vld1q_f32(v2.add(4)));
            r0 = vfmaq_f32(r0, vp3, vld1q_f32(v3));
            r1 = vfmaq_f32(r1, vp3, vld1q_f32(v3.add(4)));
            vst1q_f32(pr, r0);
            vst1q_f32(pr.add(4), r1);
            pr = pr.add(8);
            v0 = v0.add(8);
            v1 = v1.add(8);
            v2 = v2.add(8);
            v3 = v3.add(8);
            i += 8;
        }
        while i + 4 <= n {
            let mut r0 = vld1q_f32(pr);
            r0 = vfmaq_f32(r0, vp0, vld1q_f32(v0));
            r0 = vfmaq_f32(r0, vp1, vld1q_f32(v1));
            r0 = vfmaq_f32(r0, vp2, vld1q_f32(v2));
            r0 = vfmaq_f32(r0, vp3, vld1q_f32(v3));
            vst1q_f32(pr, r0);
            pr = pr.add(4);
            v0 = v0.add(4);
            v1 = v1.add(4);
            v2 = v2.add(4);
            v3 = v3.add(4);
            i += 4;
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

#[inline]
pub(crate) fn sum_sq_f32(x: &[f32]) -> f32 {
    let n = x.len();
    // SAFETY: aarch64 always provides NEON; pointer stays within `n` elements.
    unsafe {
        let (mut i, mut px) = (0usize, x.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        while i + 16 <= n {
            let v0 = vld1q_f32(px);
            let v1 = vld1q_f32(px.add(4));
            let v2 = vld1q_f32(px.add(8));
            let v3 = vld1q_f32(px.add(12));
            s0 = vfmaq_f32(s0, v0, v0);
            s1 = vfmaq_f32(s1, v1, v1);
            s2 = vfmaq_f32(s2, v2, v2);
            s3 = vfmaq_f32(s3, v3, v3);
            px = px.add(16);
            i += 16;
        }
        while i + 4 <= n {
            let v0 = vld1q_f32(px);
            s0 = vfmaq_f32(s0, v0, v0);
            px = px.add(4);
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            let v = *x.get_unchecked(i);
            sum = v.mul_add(v, sum);
            i += 1;
        }
        sum
    }
}

#[inline]
pub(crate) fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    // SAFETY: aarch64 always provides NEON; pointers stay within `n` elements.
    unsafe {
        let (mut i, mut pa, mut pb) = (0usize, a.as_ptr(), b.as_ptr());
        let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        while i + 16 <= n {
            let b0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(pb)));
            let b1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(pb.add(4))));
            let b2 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(pb.add(8))));
            let b3 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(pb.add(12))));
            s0 = vfmaq_f32(s0, vld1q_f32(pa), b0);
            s1 = vfmaq_f32(s1, vld1q_f32(pa.add(4)), b1);
            s2 = vfmaq_f32(s2, vld1q_f32(pa.add(8)), b2);
            s3 = vfmaq_f32(s3, vld1q_f32(pa.add(12)), b3);
            pa = pa.add(16);
            pb = pb.add(16);
            i += 16;
        }
        while i + 4 <= n {
            let b0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(pb)));
            s0 = vfmaq_f32(s0, vld1q_f32(pa), b0);
            pa = pa.add(4);
            pb = pb.add(4);
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        while i < n {
            let bf = f32::from_bits(u32::from(*b.get_unchecked(i)) << 16);
            sum = (*a.get_unchecked(i)).mul_add(bf, sum);
            i += 1;
        }
        sum
    }
}

#[inline]
pub(crate) fn bf16_scale_into(src: &[u16], dst: &mut [f32], scale: f32) {
    let n = src.len().min(dst.len());
    // SAFETY: aarch64 always provides NEON; pointers stay within `n` elements.
    unsafe {
        let vs = vdupq_n_f32(scale);
        let (mut i, mut ps, mut pd) = (0usize, src.as_ptr(), dst.as_mut_ptr());
        while i + 16 <= n {
            let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps)));
            let f1 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps.add(4))));
            let f2 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps.add(8))));
            let f3 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps.add(12))));
            vst1q_f32(pd, vmulq_f32(f0, vs));
            vst1q_f32(pd.add(4), vmulq_f32(f1, vs));
            vst1q_f32(pd.add(8), vmulq_f32(f2, vs));
            vst1q_f32(pd.add(12), vmulq_f32(f3, vs));
            ps = ps.add(16);
            pd = pd.add(16);
            i += 16;
        }
        while i + 4 <= n {
            let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps)));
            vst1q_f32(pd, vmulq_f32(f0, vs));
            ps = ps.add(4);
            pd = pd.add(4);
            i += 4;
        }
        while i < n {
            *dst.get_unchecked_mut(i) = f32::from_bits(u32::from(*src.get_unchecked(i)) << 16) * scale;
            i += 1;
        }
    }
}
