// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#![allow(unsafe_code)]

use super::{FP24_F64_MASK, FP24_F64_SHIFT, INPUT_INV, INPUT_OFF, RowInputConversion, TwoPlane};
use std::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
fn load(x: &[f32; 4]) -> float32x4_t {
    // SAFETY: NEON is enabled at compile time and x contains four readable floats.
    unsafe { vld1q_f32(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn wide_round(x: float64x2_t) -> float32x2_t {
    let bits = vreinterpretq_u64_f64(x);
    let tie = vandq_u64(vshrq_n_u64::<FP24_F64_SHIFT>(bits), vdupq_n_u64(1));
    let bias = vaddq_u64(vdupq_n_u64(FP24_F64_MASK >> 1), tie);
    let rounded = vandq_u64(vaddq_u64(bits, bias), vdupq_n_u64(!FP24_F64_MASK));
    vcvt_f32_f64(vreinterpretq_f64_u64(rounded))
}

#[inline]
#[target_feature(enable = "neon")]
fn mul_pair(x: float32x2_t, inv: float64x2_t) -> float32x2_t {
    wide_round(vmulq_f64(vcvt_f64_f32(x), inv))
}

#[inline]
#[target_feature(enable = "neon")]
fn product(x: float32x4_t, inv: f32) -> float32x4_t {
    let x = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(!0xff)));
    let inv = vdupq_n_f64(f64::from(inv));
    vcombine_f32(mul_pair(vget_low_f32(x), inv), mul_pair(vget_high_f32(x), inv))
}

#[inline]
#[target_feature(enable = "neon")]
fn fp24(x: float32x4_t) -> float32x4_t {
    let bits = vreinterpretq_u32_f32(x);
    let tie = vandq_u32(vshrq_n_u32::<8>(bits), vdupq_n_u32(1));
    let bias = vaddq_u32(vdupq_n_u32(0x7f), tie);
    vreinterpretq_f32_u32(vandq_u32(vaddq_u32(bits, bias), vdupq_n_u32(!0xff)))
}

#[inline]
#[target_feature(enable = "neon")]
fn bytes(x: float32x4_t) -> [u8; 4] {
    // FCVTNS maps NaN to zero. Narrowing saturates in each lane.
    let half = vqmovn_s32(vcvtnq_s32_f32(x));
    let packed = vqmovn_s16(vcombine_s16(half, half));
    vget_lane_u32::<0>(vreinterpret_u32_s8(packed)).to_ne_bytes()
}

pub(crate) fn single(x: &[f32; 64], dst: &mut [u8; 64]) {
    // SAFETY: this module is built only when neon is enabled.
    unsafe {
        for (x, d) in x.as_chunks::<4>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
            *d = bytes(fp24(vaddq_f32(product(load(x), INPUT_INV), vdupq_n_f32(INPUT_OFF))));
        }
    }
}

pub(crate) fn on_grid(grid: RowInputConversion, x: &[f32; 64], dst: &mut [u8; 64]) {
    // SAFETY: this module is built only when neon is enabled.
    unsafe {
        let off = vdupq_n_f64(f64::from(grid.off));
        for (x, d) in x.as_chunks::<4>().0.iter().zip(dst.as_chunks_mut::<4>().0) {
            let p = product(load(x), grid.inv);
            let lo = wide_round(vaddq_f64(vcvt_f64_f32(vget_low_f32(p)), off));
            let hi = wide_round(vaddq_f64(vcvt_f64_f32(vget_high_f32(p)), off));
            *d = bytes(vcombine_f32(lo, hi));
        }
    }
}

pub(super) fn two_plane(grid: TwoPlane, x: &[f32; 64], scale: &[f32; 64], hi: &mut [u8; 64], lo: &mut [u8; 64]) {
    // SAFETY: this module is built only when neon is enabled.
    unsafe {
        let scale = scale.as_chunks::<4>().0;
        let (hi, lo) = (hi.as_chunks_mut::<4>().0, lo.as_chunks_mut::<4>().0);
        for ((x, scale), (h, l)) in x.as_chunks::<4>().0.iter().zip(scale).zip(hi.iter_mut().zip(lo)) {
            let xs = product(vmulq_f32(load(x), load(scale)), grid.inv_x);
            let high = vrndnq_f32(xs);
            let low = fp24(vmulq_f32(vdupq_n_f32(grid.low_scale), fp24(vsubq_f32(xs, high))));
            (*h, *l) = (bytes(high), bytes(low));
        }
    }
}
