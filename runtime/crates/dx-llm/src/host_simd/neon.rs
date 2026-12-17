// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#![allow(unsafe_code)]

use std::arch::aarch64::*;

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut sum = {
        // SAFETY: this module is compiled only when aarch64 NEON is enabled; every load reads within `n <= min(a.len(), b.len())`.
        unsafe {
            let (mut pa, mut pb) = (a.as_ptr(), b.as_ptr());
            let (mut s0, mut s1, mut s2, mut s3) =
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while n - i >= 16 {
                s0 = vfmaq_f32(s0, vld1q_f32(pa), vld1q_f32(pb));
                s1 = vfmaq_f32(s1, vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4)));
                s2 = vfmaq_f32(s2, vld1q_f32(pa.add(8)), vld1q_f32(pb.add(8)));
                s3 = vfmaq_f32(s3, vld1q_f32(pa.add(12)), vld1q_f32(pb.add(12)));
                pa = pa.add(16);
                pb = pb.add(16);
                i += 16;
            }
            while n - i >= 4 {
                s0 = vfmaq_f32(s0, vld1q_f32(pa), vld1q_f32(pb));
                pa = pa.add(4);
                pb = pb.add(4);
                i += 4;
            }
            let sum_vec = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            vaddvq_f32(sum_vec)
        }
    };
    for (&av, &bv) in a[i..n].iter().zip(&b[i..n]) {
        sum = av.mul_add(bv, sum);
    }
    sum
}

#[inline]
pub(crate) fn dot4_f32(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len().min(k[0].len()).min(k[1].len()).min(k[2].len()).min(k[3].len());
    let mut i = 0usize;
    let mut out = {
        // SAFETY: this module is compiled only when aarch64 NEON is enabled; every load reads within `n <= min(q, k[0..4])`.
        unsafe {
            let mut pq = q.as_ptr();
            let (mut p0, mut p1, mut p2, mut p3) = (k[0].as_ptr(), k[1].as_ptr(), k[2].as_ptr(), k[3].as_ptr());
            let (mut a0, mut a1, mut a2, mut a3) =
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b0, mut b1, mut b2, mut b3) =
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while n - i >= 8 {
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
            while n - i >= 4 {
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
            [
                vaddvq_f32(vaddq_f32(a0, b0)),
                vaddvq_f32(vaddq_f32(a1, b1)),
                vaddvq_f32(vaddq_f32(a2, b2)),
                vaddvq_f32(vaddq_f32(a3, b3)),
            ]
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

#[inline]
pub(crate) fn axpy4_f32(p: [f32; 4], v: [&[f32]; 4], r: &mut [f32]) {
    let n = r.len().min(v[0].len()).min(v[1].len()).min(v[2].len()).min(v[3].len());
    let mut i = 0usize;
    // SAFETY: this module is compiled only when aarch64 NEON is enabled; every load/store stays within `n <= min(r, v[0..4])`.
    unsafe {
        let (vp0, vp1, vp2, vp3) = (vdupq_n_f32(p[0]), vdupq_n_f32(p[1]), vdupq_n_f32(p[2]), vdupq_n_f32(p[3]));
        let mut pr = r.as_mut_ptr();
        let (mut v0, mut v1, mut v2, mut v3) = (v[0].as_ptr(), v[1].as_ptr(), v[2].as_ptr(), v[3].as_ptr());
        while n - i >= 8 {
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
        while n - i >= 4 {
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
    }
    let (rt, v0, v1, v2, v3) = (&mut r[i..n], &v[0][i..n], &v[1][i..n], &v[2][i..n], &v[3][i..n]);
    for idx in 0..rt.len() {
        let acc = p[0].mul_add(v0[idx], rt[idx]);
        let acc = p[1].mul_add(v1[idx], acc);
        let acc = p[2].mul_add(v2[idx], acc);
        rt[idx] = p[3].mul_add(v3[idx], acc);
    }
}

#[inline]
pub(crate) fn sum_sq_f32(x: &[f32]) -> f32 {
    let n = x.len();
    let mut i = 0usize;
    let mut sum = {
        // SAFETY: this module is compiled only when aarch64 NEON is enabled; every load reads within `n == x.len()`.
        unsafe {
            let mut px = x.as_ptr();
            let (mut s0, mut s1, mut s2, mut s3) =
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while n - i >= 16 {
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
            while n - i >= 4 {
                let v0 = vld1q_f32(px);
                s0 = vfmaq_f32(s0, v0, v0);
                px = px.add(4);
                i += 4;
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
        }
    };
    for &v in &x[i..n] {
        sum = v.mul_add(v, sum);
    }
    sum
}

#[inline]
pub(crate) fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0usize;
    let mut sum = {
        // SAFETY: this module is compiled only when aarch64 NEON is enabled; every load reads within `n <= min(a.len(), b.len())`.
        unsafe {
            let (mut pa, mut pb) = (a.as_ptr(), b.as_ptr());
            let (mut s0, mut s1, mut s2, mut s3) =
                (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while n - i >= 16 {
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
            while n - i >= 4 {
                let b0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(pb)));
                s0 = vfmaq_f32(s0, vld1q_f32(pa), b0);
                pa = pa.add(4);
                pb = pb.add(4);
                i += 4;
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
        }
    };
    for (&av, &bits) in a[i..n].iter().zip(&b[i..n]) {
        let bf = f32::from_bits(u32::from(bits) << 16);
        sum = av.mul_add(bf, sum);
    }
    sum
}

#[inline]
pub(crate) fn bf16_scale_into(src: &[u16], dst: &mut [f32], scale: f32) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    // SAFETY: this module is compiled only when aarch64 NEON is enabled; every load/store stays within `n <= min(src.len(), dst.len())`.
    unsafe {
        let vs = vdupq_n_f32(scale);
        let (mut ps, mut pd) = (src.as_ptr(), dst.as_mut_ptr());
        while n - i >= 16 {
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
        while n - i >= 4 {
            let f0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(ps)));
            vst1q_f32(pd, vmulq_f32(f0, vs));
            ps = ps.add(4);
            pd = pd.add(4);
            i += 4;
        }
    }
    for (o, &bits) in dst[i..n].iter_mut().zip(&src[i..n]) {
        *o = f32::from_bits(u32::from(bits) << 16) * scale;
    }
}
