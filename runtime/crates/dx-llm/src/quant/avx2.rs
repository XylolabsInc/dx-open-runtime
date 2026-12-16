// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
#![allow(unsafe_code)]

use super::{
    FP24_F64_MASK, FP24_F64_SHIFT, GRID_MARGIN, INPUT_INV, INPUT_OFF, RowEncoder, RowInputConversion, TwoPlane,
};
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx2")]
fn load(x: &[f32; 8]) -> __m256 {
    // SAFETY: AVX2 is enabled at compile time and x contains eight readable floats.
    unsafe { _mm256_loadu_ps(x.as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn wide_round(x: __m256d) -> __m128 {
    let bits = _mm256_castpd_si256(x);
    let tie = _mm256_and_si256(_mm256_srli_epi64::<FP24_F64_SHIFT>(bits), _mm256_set1_epi64x(1));
    let bias = _mm256_add_epi64(_mm256_set1_epi64x((FP24_F64_MASK >> 1) as i64), tie);
    let rounded = _mm256_and_si256(_mm256_add_epi64(bits, bias), _mm256_set1_epi64x(!FP24_F64_MASK as i64));
    _mm256_cvtpd_ps(_mm256_castsi256_pd(rounded))
}

#[inline]
#[target_feature(enable = "avx2")]
fn mul_half(x: __m128, inv: __m256d) -> __m128 {
    wide_round(_mm256_mul_pd(_mm256_cvtps_pd(x), inv))
}

#[inline]
#[target_feature(enable = "avx2")]
fn product(x: __m256, inv: f32) -> __m256 {
    let x = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(!0xff)));
    let inv = _mm256_set1_pd(f64::from(inv));
    let lo = mul_half(_mm256_castps256_ps128(x), inv);
    let hi = mul_half(_mm256_extractf128_ps::<1>(x), inv);
    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
}

#[inline]
#[target_feature(enable = "avx2")]
fn fp24(x: __m256) -> __m256 {
    let bits = _mm256_castps_si256(x);
    let tie = _mm256_and_si256(_mm256_srli_epi32::<8>(bits), _mm256_set1_epi32(1));
    let bias = _mm256_add_epi32(_mm256_set1_epi32(0x7f), tie);
    _mm256_castsi256_ps(_mm256_and_si256(_mm256_add_epi32(bits, bias), _mm256_set1_epi32(!0xff)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn nearest(x: __m256) -> __m256 {
    _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x)
}

#[inline]
#[target_feature(enable = "avx2")]
fn bytes(x: __m256) -> [u8; 8] {
    pack(codes(x))
}

#[inline]
#[target_feature(enable = "avx2")]
fn codes(x: __m256) -> __m256i {
    let x = _mm256_and_ps(x, _mm256_cmp_ps::<_CMP_ORD_Q>(x, x));
    let x = _mm256_max_ps(_mm256_set1_ps(-128.0), _mm256_min_ps(_mm256_set1_ps(127.0), x));
    _mm256_cvttps_epi32(nearest(x))
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack(lanes: __m256i) -> [u8; 8] {
    let half = _mm_packs_epi32(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256::<1>(lanes));
    _mm_cvtsi128_si64(_mm_packs_epi16(half, half)).to_ne_bytes()
}

pub(crate) fn single(x: &[f32; 64], dst: &mut [u8; 64]) {
    // SAFETY: this module is built only when avx2 is enabled.
    unsafe {
        for (x, d) in x.as_chunks::<8>().0.iter().zip(dst.as_chunks_mut::<8>().0) {
            *d = bytes(fp24(_mm256_add_ps(product(load(x), INPUT_INV), _mm256_set1_ps(INPUT_OFF))));
        }
    }
}

pub(crate) fn on_grid(grid: RowInputConversion, x: &[f32; 64], dst: &mut [u8; 64]) {
    // SAFETY: this module is built only when avx2 is enabled.
    unsafe {
        let off = _mm256_set1_pd(f64::from(grid.off));
        for (x, d) in x.as_chunks::<8>().0.iter().zip(dst.as_chunks_mut::<8>().0) {
            *d = bytes(add_wide(product(load(x), grid.inv), off));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn add_wide(p: __m256, off: __m256d) -> __m256 {
    let lo = wide_round(_mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(p)), off));
    let hi = wide_round(_mm256_add_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(p)), off));
    _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi)
}

#[inline]
#[target_feature(enable = "avx2")]
fn grid_codes(x: __m256, grid: RowInputConversion, inv: __m256, below: __m256, above: __m256) -> __m256i {
    let bits = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(!0xff));
    let p = _mm256_mul_ps(_mm256_castsi256_ps(bits), inv);
    let lower = nearest(_mm256_add_ps(p, below));
    let upper = nearest(_mm256_add_ps(p, above));
    let ambiguous = _mm256_cmp_ps::<_CMP_NEQ_OQ>(lower, upper);
    if _mm256_movemask_ps(ambiguous) != 0 {
        codes(add_wide(product(x, grid.inv), _mm256_set1_pd(f64::from(grid.off))))
    } else {
        let q = _mm256_and_ps(lower, _mm256_cmp_ps::<_CMP_ORD_Q>(lower, lower));
        _mm256_cvttps_epi32(_mm256_max_ps(_mm256_set1_ps(-128.0), _mm256_min_ps(_mm256_set1_ps(127.0), q)))
    }
}

pub(super) fn row(encoder: RowEncoder, x: &[f32], norm: Option<(&[f32], f32)>, hi: &mut [u8], lo: &mut [u8]) {
    let (vectors, tail) = x.as_chunks::<8>();
    let (hi, hi_tail) = hi.as_chunks_mut::<8>();
    let (lo, lo_tail) = lo.as_chunks_mut::<8>();
    // SAFETY: this module is built only when avx2 is enabled.
    unsafe {
        let grid = encoder.grid;
        let (inv, off) = (_mm256_set1_ps(grid.inv), _mm256_set1_ps(grid.off));
        let (below, above) = (_mm256_set1_ps(grid.off - GRID_MARGIN), _mm256_set1_ps(grid.off + GRID_MARGIN));
        let norm = norm.map(|(scale, inverse)| (scale.as_chunks::<8>().0, _mm256_set1_ps(inverse)));
        let normalize = |i, x| {
            let v = load(x);
            norm.map_or(v, |(scale, inverse): (&[[f32; 8]], _)| {
                _mm256_mul_ps(_mm256_mul_ps(v, load(&scale[i])), inverse)
            })
        };
        if let Some(low_gain) = encoder.low_gain {
            let low_gain = _mm256_set1_ps(low_gain);
            for (i, ((x, h), l)) in vectors.iter().zip(hi).zip(lo).enumerate() {
                let u = normalize(i, x);
                let q = grid_codes(u, grid, inv, below, above);
                *h = pack(q);
                let back = _mm256_div_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(q), off), inv);
                let residual = _mm256_div_ps(_mm256_sub_ps(u, back), low_gain);
                *l = pack(grid_codes(residual, grid, inv, below, above));
            }
        } else {
            for (i, (x, h)) in vectors.iter().zip(hi).enumerate() {
                *h = pack(grid_codes(normalize(i, x), grid, inv, below, above));
            }
        }
    }
    if !tail.is_empty() {
        let norm = norm.map(|(scale, inverse)| (&scale[x.len() - tail.len()..], inverse));
        encoder.scalar(tail, norm, hi_tail, lo_tail);
    }
}

pub(super) fn two_plane(grid: TwoPlane, x: &[f32; 64], scale: &[f32; 64], hi: &mut [u8; 64], lo: &mut [u8; 64]) {
    // SAFETY: this module is built only when avx2 is enabled.
    unsafe {
        let scale = scale.as_chunks::<8>().0;
        let (hi, lo) = (hi.as_chunks_mut::<8>().0, lo.as_chunks_mut::<8>().0);
        for ((x, scale), (h, l)) in x.as_chunks::<8>().0.iter().zip(scale).zip(hi.iter_mut().zip(lo)) {
            let xs = product(_mm256_mul_ps(load(x), load(scale)), grid.inv_x);
            let high = nearest(xs);
            let low = fp24(_mm256_mul_ps(_mm256_set1_ps(grid.low_scale), fp24(_mm256_sub_ps(xs, high))));
            (*h, *l) = (bytes(high), bytes(low));
        }
    }
}
