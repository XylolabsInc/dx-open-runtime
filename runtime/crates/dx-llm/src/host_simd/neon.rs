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
            let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            while n - i >= 8 {
                s0 = vfmaq_f32(s0, vld1q_f32(pa), vld1q_f32(pb));
                s1 = vfmaq_f32(s1, vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4)));
                pa = pa.add(8);
                pb = pb.add(8);
                i += 8;
            }
            vaddvq_f32(vaddq_f32(s0, s1))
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

/// Column-panel-tiled, bit-exact Gated DeltaNet recurrent step over `n` rows of one value head.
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
    // SAFETY: this module is compiled only when aarch64 NEON is enabled; the asserts above guarantee
    // every `c * dv + j + lane` (< dk * dv), `r * qkv_stride + c` (< last_off + dk),
    // `r * qkv_stride + j + lane` (< last_off + dv), and `r * dv + j + lane` (< n * dv) is in bounds.
    unsafe {
        let sp = state.as_mut_ptr();
        let qp = q.as_ptr();
        let kp = k.as_ptr();
        let vp = v.as_ptr();
        let op = out.as_mut_ptr();
        let dp = decays.as_ptr();
        let bp = betas.as_ptr();

        while dv - j >= 16 {
            for r in 0..n {
                let vdecay = vdupq_n_f32(*dp.add(r));
                let vbeta = vdupq_n_f32(*bp.add(r));
                let row_q = qp.add(r * qkv_stride);
                let row_k = kp.add(r * qkv_stride);
                let (mut m0, mut m1, mut m2, mut m3) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = vdupq_n_f32(*row_k.add(c));
                    let r0 = vmulq_f32(vld1q_f32(ps), vdecay);
                    let r1 = vmulq_f32(vld1q_f32(ps.add(4)), vdecay);
                    let r2 = vmulq_f32(vld1q_f32(ps.add(8)), vdecay);
                    let r3 = vmulq_f32(vld1q_f32(ps.add(12)), vdecay);
                    vst1q_f32(ps, r0);
                    vst1q_f32(ps.add(4), r1);
                    vst1q_f32(ps.add(8), r2);
                    vst1q_f32(ps.add(12), r3);
                    m0 = vfmaq_f32(m0, r0, vkr);
                    m1 = vfmaq_f32(m1, r1, vkr);
                    m2 = vfmaq_f32(m2, r2, vkr);
                    m3 = vfmaq_f32(m3, r3, vkr);
                }
                let pv = vp.add(r * qkv_stride + j);
                m0 = vmulq_f32(vsubq_f32(vld1q_f32(pv), m0), vbeta);
                m1 = vmulq_f32(vsubq_f32(vld1q_f32(pv.add(4)), m1), vbeta);
                m2 = vmulq_f32(vsubq_f32(vld1q_f32(pv.add(8)), m2), vbeta);
                m3 = vmulq_f32(vsubq_f32(vld1q_f32(pv.add(12)), m3), vbeta);
                let (mut o0, mut o1, mut o2, mut o3) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = vdupq_n_f32(*row_k.add(c));
                    let vqr = vdupq_n_f32(*row_q.add(c));
                    let r0 = vfmaq_f32(vld1q_f32(ps), vkr, m0);
                    let r1 = vfmaq_f32(vld1q_f32(ps.add(4)), vkr, m1);
                    let r2 = vfmaq_f32(vld1q_f32(ps.add(8)), vkr, m2);
                    let r3 = vfmaq_f32(vld1q_f32(ps.add(12)), vkr, m3);
                    vst1q_f32(ps, r0);
                    vst1q_f32(ps.add(4), r1);
                    vst1q_f32(ps.add(8), r2);
                    vst1q_f32(ps.add(12), r3);
                    o0 = vfmaq_f32(o0, r0, vqr);
                    o1 = vfmaq_f32(o1, r1, vqr);
                    o2 = vfmaq_f32(o2, r2, vqr);
                    o3 = vfmaq_f32(o3, r3, vqr);
                }
                let po = op.add(r * dv + j);
                vst1q_f32(po, o0);
                vst1q_f32(po.add(4), o1);
                vst1q_f32(po.add(8), o2);
                vst1q_f32(po.add(12), o3);
            }
            j += 16;
        }
        while dv - j >= 4 {
            for r in 0..n {
                let vdecay = vdupq_n_f32(*dp.add(r));
                let vbeta = vdupq_n_f32(*bp.add(r));
                let row_q = qp.add(r * qkv_stride);
                let row_k = kp.add(r * qkv_stride);
                let mut m0 = vdupq_n_f32(0.0);
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = vdupq_n_f32(*row_k.add(c));
                    let r0 = vmulq_f32(vld1q_f32(ps), vdecay);
                    vst1q_f32(ps, r0);
                    m0 = vfmaq_f32(m0, r0, vkr);
                }
                let pv = vp.add(r * qkv_stride + j);
                m0 = vmulq_f32(vsubq_f32(vld1q_f32(pv), m0), vbeta);
                let mut o0 = vdupq_n_f32(0.0);
                for c in 0..dk {
                    let ps = sp.add(c * dv + j);
                    let vkr = vdupq_n_f32(*row_k.add(c));
                    let vqr = vdupq_n_f32(*row_q.add(c));
                    let r0 = vfmaq_f32(vld1q_f32(ps), vkr, m0);
                    vst1q_f32(ps, r0);
                    o0 = vfmaq_f32(o0, r0, vqr);
                }
                vst1q_f32(op.add(r * dv + j), o0);
            }
            j += 4;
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

/// Six rows of `a` against one 16-lane panel in exact `i = 0..n` FMA order (NEON).
#[inline]
pub(crate) fn vision_gemm_6x16(a: [&[f32]; 6], panel: &[[f32; 16]]) -> [[f32; 16]; 6] {
    let n = panel.len();
    assert!(a.iter().all(|row| row.len() >= n), "vision_gemm_6x16: short input row");
    let mut out = [[0.0f32; 16]; 6];
    // SAFETY: this module is compiled only when aarch64 NEON is enabled; `a[0..6].len() >= n == panel.len()`,
    // each `panel[i]` has 16 contiguous `f32` values, and `out[0..6]` has 16 writable `f32` values each.
    unsafe {
        let mut pb = panel.as_ptr().cast::<f32>();
        let (mut p0, mut p1, mut p2, mut p3, mut p4, mut p5) =
            (a[0].as_ptr(), a[1].as_ptr(), a[2].as_ptr(), a[3].as_ptr(), a[4].as_ptr(), a[5].as_ptr());
        let z = vdupq_n_f32(0.0);
        let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) = ([z; 4], [z; 4], [z; 4], [z; 4], [z; 4], [z; 4]);
        for _ in 0..n {
            let b0 = vld1q_f32(pb);
            let b1 = vld1q_f32(pb.add(4));
            let b2 = vld1q_f32(pb.add(8));
            let b3 = vld1q_f32(pb.add(12));
            let va0 = vdupq_n_f32(*p0);
            s0[0] = vfmaq_f32(s0[0], va0, b0);
            s0[1] = vfmaq_f32(s0[1], va0, b1);
            s0[2] = vfmaq_f32(s0[2], va0, b2);
            s0[3] = vfmaq_f32(s0[3], va0, b3);
            let va1 = vdupq_n_f32(*p1);
            s1[0] = vfmaq_f32(s1[0], va1, b0);
            s1[1] = vfmaq_f32(s1[1], va1, b1);
            s1[2] = vfmaq_f32(s1[2], va1, b2);
            s1[3] = vfmaq_f32(s1[3], va1, b3);
            let va2 = vdupq_n_f32(*p2);
            s2[0] = vfmaq_f32(s2[0], va2, b0);
            s2[1] = vfmaq_f32(s2[1], va2, b1);
            s2[2] = vfmaq_f32(s2[2], va2, b2);
            s2[3] = vfmaq_f32(s2[3], va2, b3);
            let va3 = vdupq_n_f32(*p3);
            s3[0] = vfmaq_f32(s3[0], va3, b0);
            s3[1] = vfmaq_f32(s3[1], va3, b1);
            s3[2] = vfmaq_f32(s3[2], va3, b2);
            s3[3] = vfmaq_f32(s3[3], va3, b3);
            let va4 = vdupq_n_f32(*p4);
            s4[0] = vfmaq_f32(s4[0], va4, b0);
            s4[1] = vfmaq_f32(s4[1], va4, b1);
            s4[2] = vfmaq_f32(s4[2], va4, b2);
            s4[3] = vfmaq_f32(s4[3], va4, b3);
            let va5 = vdupq_n_f32(*p5);
            s5[0] = vfmaq_f32(s5[0], va5, b0);
            s5[1] = vfmaq_f32(s5[1], va5, b1);
            s5[2] = vfmaq_f32(s5[2], va5, b2);
            s5[3] = vfmaq_f32(s5[3], va5, b3);
            pb = pb.add(16);
            p0 = p0.add(1);
            p1 = p1.add(1);
            p2 = p2.add(1);
            p3 = p3.add(1);
            p4 = p4.add(1);
            p5 = p5.add(1);
        }
        for (dst, acc) in out.iter_mut().zip([s0, s1, s2, s3, s4, s5]) {
            let ptr = dst.as_mut_ptr();
            vst1q_f32(ptr, acc[0]);
            vst1q_f32(ptr.add(4), acc[1]);
            vst1q_f32(ptr.add(8), acc[2]);
            vst1q_f32(ptr.add(12), acc[3]);
        }
    }
    out
}
