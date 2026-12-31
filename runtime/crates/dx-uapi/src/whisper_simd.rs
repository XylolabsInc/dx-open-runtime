// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! AVX-512 and AVX2 + FMA kernels for the open Whisper host encoder.
//! The panel traversal and vector Cephes evaluation follow the Gemma-4 vision kernel.

#![allow(unsafe_code)]

use dx_math::{WHISPER_EXP_COEFFICIENTS, WHISPER_LN2};
use std::arch::x86_64::*;

pub const DIM: usize = 64;
pub const QUERY_BLOCK: usize = 48;
pub const KEY_TILE: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Avx512,
    Avx2,
}

/// A handle to the detected instruction set. Constructors check before any kernel call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperSimd(Level);

impl WhisperSimd {
    /// Detect the highest supported Whisper SIMD level: AVX-512F + AVX2 + FMA, else AVX2 + FMA.
    pub fn detect() -> Option<Self> {
        Self::detect_avx512().or_else(Self::detect_avx2)
    }

    /// Detect AVX-512F + AVX2 + FMA specifically.
    pub fn detect_avx512() -> Option<Self> {
        (is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
            .then_some(Self(Level::Avx512))
    }

    /// Detect AVX2 + FMA specifically (available on AVX-512 CPUs as well).
    pub fn detect_avx2() -> Option<Self> {
        (is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")).then_some(Self(Level::Avx2))
    }

    /// Cap a detected handle to AVX2 + FMA.
    pub const fn cap_avx2(self) -> Self {
        let _ = self;
        Self(Level::Avx2)
    }

    /// Path receipt level name: `"avx512"` or `"avx2"`.
    pub const fn level(self) -> &'static str {
        match self.0 {
            Level::Avx512 => "avx512",
            Level::Avx2 => "avx2",
        }
    }

    /// SmoothQuant and the orthonormal 128-wide Hadamard butterfly.
    pub fn rotate(self, block: &mut [f32; 128], scale: Option<&[f32; 128]>) {
        match self.0 {
            Level::Avx512 => {
                // SAFETY: the handle establishes AVX-512F and the blocks each have exactly 128 values.
                unsafe { rotate_avx512(block, scale) }
            }
            Level::Avx2 => {
                // SAFETY: the handle establishes AVX2 and the blocks each have exactly 128 values.
                unsafe { rotate_avx2(block, scale) }
            }
        }
    }

    /// Normalize one row using the reference's FP64 summation order.
    pub fn layer_norm(self, x: &[f32], w: &[f32], b: &[f32], scale: &[f32], eps: f64, out: &mut [f32]) {
        assert!(!x.is_empty() && x.len().is_multiple_of(8));
        assert_eq!(x.len(), out.len());
        assert_eq!(x.len(), w.len());
        assert_eq!(x.len(), b.len());
        assert!(scale.is_empty() || scale.len() == x.len());
        match self.0 {
            Level::Avx512 => {
                // SAFETY: the handle establishes AVX-512F + AVX2 and all participating rows cover the same groups of eight.
                unsafe { layer_norm_avx512(x, w, b, scale, eps, out) }
            }
            Level::Avx2 => {
                // SAFETY: the handle establishes AVX2 and all participating rows cover the same groups of eight.
                unsafe { layer_norm_avx2(x, w, b, scale, eps, out) }
            }
        }
    }

    /// Normalize a row band independently, in the same FP64 order as scalar LayerNorm.
    pub fn layer_norm_band(self, x: &[f32], w: &[f32], b: &[f32], scale: &[f32], eps: f64, out: &mut [f32]) {
        let d = w.len();
        assert!(d > 0 && d.is_multiple_of(8) && d <= (i32::MAX as usize) / 8);
        assert_eq!(x.len(), out.len());
        assert_eq!(b.len(), d);
        assert!(scale.is_empty() || scale.len() == d);
        assert!(x.len().is_multiple_of(d));
        for (src, dst) in x.chunks(8 * d).zip(out.chunks_mut(8 * d)) {
            if src.len() == 8 * d {
                match self.0 {
                    Level::Avx512 => {
                        // SAFETY: the handle establishes AVX-512F + AVX2, and the group contains
                        // eight complete rows with valid gather offsets.
                        unsafe { norm_eight_avx512(src, w, b, scale, eps, dst) }
                    }
                    Level::Avx2 => {
                        // SAFETY: the handle establishes AVX2, and the group contains
                        // eight complete rows with valid gather offsets.
                        unsafe { norm_eight_avx2(src, w, b, scale, eps, dst) }
                    }
                }
            } else {
                for (src, dst) in src.chunks_exact(d).zip(dst.chunks_exact_mut(d)) {
                    self.layer_norm(src, w, b, scale, eps, dst);
                }
            }
        }
    }

    /// Write one full FORMATTED INT8 frame on a zero-offset grid.
    pub fn pack_zero_offset(self, x: &[f32], width: usize, gains: &mut [f32], dst: &mut [u8], inv: f32, dynamic: bool) {
        assert!(width > 0 && width.is_multiple_of(DIM) && !gains.is_empty() && gains.len() <= KEY_TILE);
        assert_eq!(Some(x.len()), width.checked_mul(gains.len()));
        assert_eq!(dst.len(), x.len());
        match self.0 {
            Level::Avx512 => {
                // SAFETY: the handle establishes AVX-512F + AVX2, the shape covers every vector,
                // and the per-frame row count is bounded.
                unsafe { pack_zero_offset_avx512(x, width, gains, dst, inv, dynamic) }
            }
            Level::Avx2 => {
                // SAFETY: the handle establishes AVX2, the shape covers every vector,
                // and the per-frame row count is bounded.
                unsafe { pack_zero_offset_avx2(x, width, gains, dst, inv, dynamic) }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn layer_norm_avx512(x: &[f32], w: &[f32], b: &[f32], scale: &[f32], eps: f64, out: &mut [f32]) {
    let mean = x.iter().fold(0.0, |sum, &v| sum + f64::from(v)) / x.len() as f64;
    let mu = _mm512_set1_pd(mean);
    let mut var = 0.0;
    // SAFETY: the inputs and output contain a whole number of identical eight-value groups.
    unsafe {
        for v in x.as_chunks::<8>().0 {
            let delta = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(v.as_ptr())), mu);
            let sq = _mm512_mul_pd(delta, delta);
            let mut squares = [0.0; 8];
            _mm512_storeu_pd(squares.as_mut_ptr(), sq);
            for square in squares {
                var += square;
            }
        }
        let inv = 1.0 / (var / x.len() as f64 + eps).sqrt();
        affine_row_avx512(x, w, b, scale, mean, inv, out);
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn affine_row_avx512(x: &[f32], w: &[f32], b: &[f32], scale: &[f32], mean: f64, inv: f64, out: &mut [f32]) {
    let mu = _mm512_set1_pd(mean);
    let inv = _mm512_set1_pd(inv);
    // SAFETY: each row covers the same full groups of eight values.
    unsafe {
        for i in (0..x.len()).step_by(8) {
            let f64x8 = |v: &[f32]| _mm512_cvtps_pd(_mm256_loadu_ps(v.as_ptr().add(i)));
            let x = _mm512_mul_pd(_mm512_sub_pd(f64x8(x), mu), inv);
            let y = _mm512_add_pd(_mm512_mul_pd(x, f64x8(w)), f64x8(b));
            let y = _mm512_cvtpd_ps(y);
            let y = if scale.is_empty() { y } else { _mm256_mul_ps(y, _mm256_loadu_ps(scale.as_ptr().add(i))) };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), y);
        }
    }
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn norm_eight_avx512(x: &[f32], w: &[f32], b: &[f32], scale: &[f32], eps: f64, out: &mut [f32]) {
    let d = w.len();
    let stride = d as i32;
    let lanes = _mm256_setr_epi32(0, stride, 2 * stride, 3 * stride, 4 * stride, 5 * stride, 6 * stride, 7 * stride);
    let count = _mm512_set1_pd(d as f64);
    let mut mean = _mm512_setzero_pd();
    let mut var = _mm512_setzero_pd();
    // SAFETY: x has eight rows. The caller checked that every gather offset fits in i32.
    unsafe {
        for col in 0..d {
            let x = _mm512_cvtps_pd(_mm256_i32gather_ps::<4>(x.as_ptr().add(col), lanes));
            mean = _mm512_add_pd(mean, x);
        }
        let mean = _mm512_div_pd(mean, count);
        for col in 0..d {
            let x = _mm512_cvtps_pd(_mm256_i32gather_ps::<4>(x.as_ptr().add(col), lanes));
            let delta = _mm512_sub_pd(x, mean);
            var = _mm512_add_pd(var, _mm512_mul_pd(delta, delta));
        }
        let denom = _mm512_sqrt_pd(_mm512_add_pd(_mm512_div_pd(var, count), _mm512_set1_pd(eps)));
        let inv = _mm512_div_pd(_mm512_set1_pd(1.0), denom);
        let mut mu = [0.0; 8];
        let mut sig = [0.0; 8];
        _mm512_storeu_pd(mu.as_mut_ptr(), mean);
        _mm512_storeu_pd(sig.as_mut_ptr(), inv);
        for ((src, dst), (mean, inv)) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)).zip(mu.into_iter().zip(sig)) {
            affine_row_avx512(src, w, b, scale, mean, inv, dst);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn layer_norm_avx2(x: &[f32], w: &[f32], b: &[f32], scale: &[f32], eps: f64, out: &mut [f32]) {
    let mean = x.iter().fold(0.0, |sum, &v| sum + f64::from(v)) / x.len() as f64;
    let mu = _mm256_set1_pd(mean);
    let mut var = 0.0;
    // SAFETY: the inputs and output contain a whole number of identical eight-value groups.
    unsafe {
        for v in x.as_chunks::<8>().0 {
            let d_lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr())), mu);
            let d_hi = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr().add(4))), mu);
            let sq_lo = _mm256_mul_pd(d_lo, d_lo);
            let sq_hi = _mm256_mul_pd(d_hi, d_hi);
            let mut squares = [0.0; 8];
            _mm256_storeu_pd(squares.as_mut_ptr(), sq_lo);
            _mm256_storeu_pd(squares.as_mut_ptr().add(4), sq_hi);
            for square in squares {
                var += square;
            }
        }
        let inv = 1.0 / (var / x.len() as f64 + eps).sqrt();
        affine_row_avx2(x, w, b, scale, mean, inv, out);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn affine_row_avx2(x: &[f32], w: &[f32], b: &[f32], scale: &[f32], mean: f64, inv: f64, out: &mut [f32]) {
    let mu = _mm256_set1_pd(mean);
    let inv = _mm256_set1_pd(inv);
    // SAFETY: each row covers the same full groups of eight values (two four-value FP64 halves).
    unsafe {
        for i in (0..x.len()).step_by(8) {
            let eval4 = |off: usize| {
                let f64x4 = |v: &[f32]| _mm256_cvtps_pd(_mm_loadu_ps(v.as_ptr().add(off)));
                let xv = _mm256_mul_pd(_mm256_sub_pd(f64x4(x), mu), inv);
                let yv = _mm256_add_pd(_mm256_mul_pd(xv, f64x4(w)), f64x4(b));
                _mm256_cvtpd_ps(yv)
            };
            let y_lo = eval4(i);
            let y_hi = eval4(i + 4);
            let y = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(y_lo), y_hi);
            let y = if scale.is_empty() { y } else { _mm256_mul_ps(y, _mm256_loadu_ps(scale.as_ptr().add(i))) };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), y);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn norm_eight_avx2(x: &[f32], w: &[f32], b: &[f32], scale: &[f32], eps: f64, out: &mut [f32]) {
    let d = w.len();
    let stride = d as i32;
    let lanes = _mm256_setr_epi32(0, stride, 2 * stride, 3 * stride, 4 * stride, 5 * stride, 6 * stride, 7 * stride);
    let count = _mm256_set1_pd(d as f64);
    let eps_v = _mm256_set1_pd(eps);
    let one = _mm256_set1_pd(1.0);
    let (mut mean_lo, mut mean_hi) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let (mut var_lo, mut var_hi) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    // SAFETY: x has eight rows. The caller checked that every gather offset fits in i32.
    unsafe {
        for col in 0..d {
            let g = _mm256_i32gather_ps::<4>(x.as_ptr().add(col), lanes);
            mean_lo = _mm256_add_pd(mean_lo, _mm256_cvtps_pd(_mm256_castps256_ps128(g)));
            mean_hi = _mm256_add_pd(mean_hi, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(g)));
        }
        let mean_lo = _mm256_div_pd(mean_lo, count);
        let mean_hi = _mm256_div_pd(mean_hi, count);
        for col in 0..d {
            let g = _mm256_i32gather_ps::<4>(x.as_ptr().add(col), lanes);
            let d_lo = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(g)), mean_lo);
            let d_hi = _mm256_sub_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(g)), mean_hi);
            var_lo = _mm256_add_pd(var_lo, _mm256_mul_pd(d_lo, d_lo));
            var_hi = _mm256_add_pd(var_hi, _mm256_mul_pd(d_hi, d_hi));
        }
        let denom_lo = _mm256_sqrt_pd(_mm256_add_pd(_mm256_div_pd(var_lo, count), eps_v));
        let denom_hi = _mm256_sqrt_pd(_mm256_add_pd(_mm256_div_pd(var_hi, count), eps_v));
        let inv_lo = _mm256_div_pd(one, denom_lo);
        let inv_hi = _mm256_div_pd(one, denom_hi);
        let mut mu = [0.0; 8];
        let mut sig = [0.0; 8];
        _mm256_storeu_pd(mu.as_mut_ptr(), mean_lo);
        _mm256_storeu_pd(mu.as_mut_ptr().add(4), mean_hi);
        _mm256_storeu_pd(sig.as_mut_ptr(), inv_lo);
        _mm256_storeu_pd(sig.as_mut_ptr().add(4), inv_hi);
        for ((src, dst), (mean, inv)) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)).zip(mu.into_iter().zip(sig)) {
            affine_row_avx2(src, w, b, scale, mean, inv, dst);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx2")]
fn pack16_avx512(x: __m512, inv: __m512, wide_inv: __m512d, exact_f32: bool) -> __m128i {
    // The grid first truncates the input to FP24, then rounds the exact product
    // to FP24, then rounds to the nearest even signed byte. With a zero offset,
    // the second FP24 rounding is idempotent.
    const SHIFT: u32 = 37;
    const MASK: i64 = (1_i64 << SHIFT) - 1;
    let x = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x), _mm512_set1_epi32(!0xff)));
    let bits = _mm512_castps_si512(_mm512_mul_ps(x, inv));
    let low = _mm512_and_si512(bits, _mm512_set1_epi32(0xff));
    let ties = _mm512_cmpeq_epi32_mask(low, _mm512_set1_epi32(0x80));
    let even = _mm512_and_si512(_mm512_srli_epi32::<8>(bits), _mm512_set1_epi32(1));
    let bias = _mm512_add_epi32(even, _mm512_set1_epi32(0x7f));
    let f24 = _mm512_and_si512(_mm512_add_epi32(bits, bias), _mm512_set1_epi32(!0xff));
    let mut x_rounded = _mm512_castsi512_ps(f24);
    if !exact_f32 && ties != 0 {
        // The rounded FP32 product can cause a spurious FP24 tie only when the
        // eight discarded bits are exactly 0x80. Round those products from FP64.
        let f24_product = |x| {
            let bits = _mm512_castpd_si512(_mm512_mul_pd(_mm512_cvtps_pd(x), wide_inv));
            let tie = _mm512_and_si512(_mm512_srli_epi64::<SHIFT>(bits), _mm512_set1_epi64(1));
            let bias = _mm512_add_epi64(tie, _mm512_set1_epi64(MASK >> 1));
            let fp24 = _mm512_and_si512(_mm512_add_epi64(bits, bias), _mm512_set1_epi64(!MASK));
            _mm512_cvtpd_ps(_mm512_castsi512_pd(fp24))
        };
        let lo = f24_product(_mm512_castps512_ps256(x));
        let hi = f24_product(_mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(x))));
        let exact = _mm512_castpd_ps(_mm512_insertf64x4::<1>(
            _mm512_castpd256_pd512(_mm256_castps_pd(lo)),
            _mm256_castps_pd(hi),
        ));
        x_rounded = _mm512_mask_mov_ps(x_rounded, ties, exact);
    }
    let x = x_rounded;
    let nan = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(x, x);
    let x = _mm512_max_ps(_mm512_set1_ps(-128.0), _mm512_min_ps(_mm512_set1_ps(127.0), x));
    let x = _mm512_maskz_mov_ps(!nan, x);
    _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x))
}

#[target_feature(enable = "avx512f,avx2")]
unsafe fn pack_zero_offset_avx512(x: &[f32], width: usize, gains: &mut [f32], dst: &mut [u8], inv: f32, dynamic: bool) {
    let rows = gains.len();
    let mut reciprocals = [1.0_f32; KEY_TILE];
    // SAFETY: every input row consists of complete 64-channel blocks. Each output
    // band has 64 bytes per row for every input channel block.
    unsafe {
        if dynamic {
            for ((row, gain), reciprocal) in x.chunks_exact(width).zip(gains).zip(&mut reciprocals) {
                let mut peak = _mm512_set1_ps(1.0e-8_f32);
                for x in row.as_chunks::<16>().0 {
                    let v = _mm512_loadu_ps(x.as_ptr());
                    let abs =
                        _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(i32::MAX)));
                    peak = _mm512_max_ps(abs, peak);
                }
                *gain = _mm512_reduce_max_ps(peak);
                *reciprocal = 1.0 / *gain;
            }
        } else {
            gains.fill(1.0);
        }
        // FP24 supplies 16 significant bits. A grid with at most eight significant bits
        // gives an exact FP32 product (16 + 8 = 24 bits) at all magnitudes.
        let exact_f32 = inv.to_bits() & 0xffff == 0;
        let wide_inv = _mm512_set1_pd(f64::from(inv));
        let inv = _mm512_set1_ps(inv);
        for (channel, dst) in dst.chunks_exact_mut(rows * DIM).enumerate() {
            for ((row, dst), &reciprocal) in
                x.chunks_exact(width).zip(dst.as_chunks_mut::<DIM>().0.iter_mut()).zip(&reciprocals)
            {
                let src = row.as_ptr().add(channel * DIM);
                let reciprocal = _mm512_set1_ps(reciprocal);
                for lane in (0..DIM).step_by(16) {
                    let v = _mm512_loadu_ps(src.add(lane));
                    let v = if dynamic { _mm512_mul_ps(v, reciprocal) } else { v };
                    _mm_storeu_si128(dst.as_mut_ptr().add(lane).cast(), pack16_avx512(v, inv, wide_inv, exact_f32));
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack8_i32(x: __m256, inv: __m256, wide_inv: __m256d, exact_f32: bool) -> __m256i {
    const SHIFT: i32 = 37;
    const MASK: i64 = (1_i64 << SHIFT) - 1;
    let x = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(!0xff)));
    let bits = _mm256_castps_si256(_mm256_mul_ps(x, inv));
    let low = _mm256_and_si256(bits, _mm256_set1_epi32(0xff));
    let ties = _mm256_cmpeq_epi32(low, _mm256_set1_epi32(0x80));
    let even = _mm256_and_si256(_mm256_srli_epi32::<8>(bits), _mm256_set1_epi32(1));
    let bias = _mm256_add_epi32(even, _mm256_set1_epi32(0x7f));
    let f24 = _mm256_and_si256(_mm256_add_epi32(bits, bias), _mm256_set1_epi32(!0xff));
    let mut x_rounded = _mm256_castsi256_ps(f24);
    if !exact_f32 && _mm256_testz_si256(ties, ties) == 0 {
        let f24_product = |v: __m128| {
            let bits = _mm256_castpd_si256(_mm256_mul_pd(_mm256_cvtps_pd(v), wide_inv));
            let tie = _mm256_and_si256(_mm256_srli_epi64::<SHIFT>(bits), _mm256_set1_epi64x(1));
            let bias = _mm256_add_epi64(tie, _mm256_set1_epi64x(MASK >> 1));
            let fp24 = _mm256_and_si256(_mm256_add_epi64(bits, bias), _mm256_set1_epi64x(!MASK));
            _mm256_cvtpd_ps(_mm256_castsi256_pd(fp24))
        };
        let lo = f24_product(_mm256_castps256_ps128(x));
        let hi = f24_product(_mm256_extractf128_ps::<1>(x));
        let exact = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(lo), hi);
        x_rounded = _mm256_blendv_ps(x_rounded, exact, _mm256_castsi256_ps(ties));
    }
    let x = x_rounded;
    let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
    let x = _mm256_max_ps(_mm256_set1_ps(-128.0), _mm256_min_ps(_mm256_set1_ps(127.0), x));
    let x = _mm256_andnot_ps(nan, x);
    // Round to nearest even independent of MXCSR, matching _mm512_cvt_roundps_epi32(TO_NEAREST|NO_EXC).
    let rounded = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(x);
    _mm256_cvttps_epi32(rounded)
}

#[inline]
#[target_feature(enable = "avx2")]
fn pack16_avx2(lo: __m256, hi: __m256, inv: __m256, wide_inv: __m256d, exact_f32: bool) -> __m128i {
    let i_lo = pack8_i32(lo, inv, wide_inv, exact_f32);
    let i_hi = pack8_i32(hi, inv, wide_inv, exact_f32);
    // VPACKSSDW interleaves 128-bit lanes ([lo0..4, hi0..4 | lo4..8, hi4..8]); permute 64-bit
    // quarters with 0xD8 to restore linear order before VPACKSSWB saturates to 16 signed bytes.
    let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(i_lo, i_hi));
    _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16))
}

#[inline]
#[target_feature(enable = "avx2")]
fn reduce_max_256(a: __m256, b: __m256) -> f32 {
    let m256 = _mm256_max_ps(a, b);
    let m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps::<1>(m256));
    let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    _mm_cvtss_f32(_mm_max_ss(m64, _mm_movehdup_ps(m64)))
}

#[target_feature(enable = "avx2")]
unsafe fn pack_zero_offset_avx2(x: &[f32], width: usize, gains: &mut [f32], dst: &mut [u8], inv: f32, dynamic: bool) {
    let rows = gains.len();
    let mut reciprocals = [1.0_f32; KEY_TILE];
    // SAFETY: every input row consists of complete 64-channel blocks. Each output
    // band has 64 bytes per row for every input channel block.
    unsafe {
        if dynamic {
            let abs_mask = _mm256_set1_epi32(i32::MAX);
            for ((row, gain), reciprocal) in x.chunks_exact(width).zip(gains).zip(&mut reciprocals) {
                let mut peak_lo = _mm256_set1_ps(1.0e-8_f32);
                let mut peak_hi = peak_lo;
                for x in row.as_chunks::<16>().0 {
                    let lo = _mm256_loadu_ps(x.as_ptr());
                    let hi = _mm256_loadu_ps(x.as_ptr().add(8));
                    let abs_lo = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(lo), abs_mask));
                    let abs_hi = _mm256_castsi256_ps(_mm256_and_si256(_mm256_castps_si256(hi), abs_mask));
                    peak_lo = _mm256_max_ps(abs_lo, peak_lo);
                    peak_hi = _mm256_max_ps(abs_hi, peak_hi);
                }
                *gain = reduce_max_256(peak_lo, peak_hi);
                *reciprocal = 1.0 / *gain;
            }
        } else {
            gains.fill(1.0);
        }
        let exact_f32 = inv.to_bits() & 0xffff == 0;
        let wide_inv = _mm256_set1_pd(f64::from(inv));
        let inv = _mm256_set1_ps(inv);
        for (channel, dst) in dst.chunks_exact_mut(rows * DIM).enumerate() {
            for ((row, dst), &reciprocal) in
                x.chunks_exact(width).zip(dst.as_chunks_mut::<DIM>().0.iter_mut()).zip(&reciprocals)
            {
                let src = row.as_ptr().add(channel * DIM);
                let reciprocal = _mm256_set1_ps(reciprocal);
                for lane in (0..DIM).step_by(16) {
                    let lo = _mm256_loadu_ps(src.add(lane));
                    let hi = _mm256_loadu_ps(src.add(lane + 8));
                    let (lo, hi) =
                        if dynamic { (_mm256_mul_ps(lo, reciprocal), _mm256_mul_ps(hi, reciprocal)) } else { (lo, hi) };
                    _mm_storeu_si128(dst.as_mut_ptr().add(lane).cast(), pack16_avx2(lo, hi, inv, wide_inv, exact_f32));
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn exp16(x: __m512) -> __m512 {
    let x = _mm512_max_ps(x, _mm512_set1_ps(-87.3));
    let log2 = _mm512_mul_ps(x, _mm512_set1_ps(std::f32::consts::LOG2_E));
    let n = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(log2);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(WHISPER_LN2[0]), x);
    let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(WHISPER_LN2[1]), r);
    let [p0, p1, p2, p3, p4, p5] = WHISPER_EXP_COEFFICIENTS;
    let (p0, p1, p2, p3, p4, p5) = (
        _mm512_set1_ps(p0),
        _mm512_set1_ps(p1),
        _mm512_set1_ps(p2),
        _mm512_set1_ps(p3),
        _mm512_set1_ps(p4),
        _mm512_set1_ps(p5),
    );
    let y = _mm512_fmadd_ps(p0, r, p1);
    let y = _mm512_fmadd_ps(y, r, p2);
    let y = _mm512_fmadd_ps(y, r, p3);
    let y = _mm512_fmadd_ps(y, r, p4);
    let y = _mm512_fmadd_ps(y, r, p5);
    let poly = _mm512_fmadd_ps(y, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0)));
    _mm512_scalef_ps(poly, n)
}

/// Bit-equal to `exp16` for inputs up to 88. The softmax passes values that are at most zero.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp8(x: __m256) -> __m256 {
    let x = _mm256_max_ps(x, _mm256_set1_ps(-87.3));
    let log2 = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(log2);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(WHISPER_LN2[0]), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(WHISPER_LN2[1]), r);
    let [p0, p1, p2, p3, p4, p5] = WHISPER_EXP_COEFFICIENTS;
    let (p0, p1, p2, p3, p4, p5) = (
        _mm256_set1_ps(p0),
        _mm256_set1_ps(p1),
        _mm256_set1_ps(p2),
        _mm256_set1_ps(p3),
        _mm256_set1_ps(p4),
        _mm256_set1_ps(p5),
    );
    let y = _mm256_fmadd_ps(p0, r, p1);
    let y = _mm256_fmadd_ps(y, r, p2);
    let y = _mm256_fmadd_ps(y, r, p3);
    let y = _mm256_fmadd_ps(y, r, p4);
    let y = _mm256_fmadd_ps(y, r, p5);
    let poly = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0)));
    // Exact replacement for _mm512_scalef_ps(poly, n): split integer n clamped to [-252, 254]
    // into k1 + k2 with both in [-126, 127], so 2^k1 and 2^k2 are exact normal f32 powers of two.
    let n_clamped = _mm256_min_ps(_mm256_max_ps(n, _mm256_set1_ps(-252.0)), _mm256_set1_ps(254.0));
    let ni = _mm256_cvttps_epi32(n_clamped);
    let k1 = _mm256_srai_epi32::<1>(ni);
    let k2 = _mm256_sub_epi32(ni, k1);
    let bias = _mm256_set1_epi32(127);
    let s1 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k1, bias)));
    let s2 = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(k2, bias)));
    _mm256_mul_ps(_mm256_mul_ps(poly, s1), s2)
}

#[inline]
#[target_feature(enable = "avx512f")]
fn butterfly<const H: usize>(x: __m512) -> __m512 {
    const LANES: [i32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let indices = LANES.map(|i| i ^ H as i32);
    let mask = LANES.into_iter().fold(0, |bits, i| bits | (u16::from(i as usize & H != 0) << i));
    // SAFETY: indices is exactly one vector, and each permutation index is in 0..16.
    unsafe {
        let mate = _mm512_permutexvar_ps(_mm512_loadu_si512(indices.as_ptr().cast()), x);
        _mm512_mask_sub_ps(_mm512_add_ps(x, mate), mask, mate, x)
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn rotate_avx512(block: &mut [f32; 128], scale: Option<&[f32; 128]>) {
    // SAFETY: the source, destination, and optional scales contain eight full vectors.
    unsafe {
        let mut x: [__m512; 8] = std::array::from_fn(|i| {
            let x = _mm512_loadu_ps(block.as_ptr().add(i * 16));
            let x = scale.map_or(x, |s| _mm512_mul_ps(x, _mm512_loadu_ps(s.as_ptr().add(i * 16))));
            butterfly::<8>(butterfly::<4>(butterfly::<2>(butterfly::<1>(x))))
        });
        for h in [1, 2, 4] {
            for pair in x.chunks_exact_mut(2 * h) {
                let (left, right) = pair.split_at_mut(h);
                for (a, b) in left.iter_mut().zip(right) {
                    let (lo, hi) = (*a, *b);
                    *a = _mm512_add_ps(lo, hi);
                    *b = _mm512_sub_ps(lo, hi);
                }
            }
        }
        let scale = _mm512_set1_ps(0.088_388_35);
        for (i, x) in x.into_iter().enumerate() {
            _mm512_storeu_ps(block.as_mut_ptr().add(i * 16), _mm512_mul_ps(x, scale));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn butterfly_avx2(v: __m256) -> __m256 {
    // H = 1: swap adjacent lanes (0<->1, 2<->3, 4<->5, 6<->7).
    let mate = _mm256_permute_ps::<0b10_11_00_01>(v);
    let v = _mm256_blend_ps::<0b1010_1010>(_mm256_add_ps(v, mate), _mm256_sub_ps(mate, v));
    // H = 2: swap pairs (0<->2, 1<->3, 4<->6, 5<->7).
    let mate = _mm256_permute_ps::<0b01_00_11_10>(v);
    let v = _mm256_blend_ps::<0b1100_1100>(_mm256_add_ps(v, mate), _mm256_sub_ps(mate, v));
    // H = 4: swap 128-bit halves (0..4 <-> 4..8).
    let mate = _mm256_permute2f128_ps::<0x01>(v, v);
    _mm256_blend_ps::<0b1111_0000>(_mm256_add_ps(v, mate), _mm256_sub_ps(mate, v))
}

#[target_feature(enable = "avx2")]
unsafe fn rotate_avx2(block: &mut [f32; 128], scale: Option<&[f32; 128]>) {
    // SAFETY: the source, destination, and optional scales contain sixteen 8-lane vectors.
    unsafe {
        let mut x: [__m256; 16] = std::array::from_fn(|i| {
            let v = _mm256_loadu_ps(block.as_ptr().add(i * 8));
            let v = scale.map_or(v, |s| _mm256_mul_ps(v, _mm256_loadu_ps(s.as_ptr().add(i * 8))));
            butterfly_avx2(v)
        });
        // Inter-vector stages correspond to H = 8, 16, 32, 64 in exact butterfly order.
        for h in [1, 2, 4, 8] {
            for pair in x.chunks_exact_mut(2 * h) {
                let (left, right) = pair.split_at_mut(h);
                for (a, b) in left.iter_mut().zip(right) {
                    let (lo, hi) = (*a, *b);
                    *a = _mm256_add_ps(lo, hi);
                    *b = _mm256_sub_ps(lo, hi);
                }
            }
        }
        let scale = _mm256_set1_ps(0.088_388_35);
        for (i, x) in x.into_iter().enumerate() {
            _mm256_storeu_ps(block.as_mut_ptr().add(i * 8), _mm256_mul_ps(x, scale));
        }
    }
}

#[path = "query_lanes.rs"]
pub mod query_lanes;

#[cfg(test)]
mod tests {
    use super::*;
    use query_lanes::{KEYS, KeyPanel, QueryBlock, ValuePanel};

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9e37_79b9_7f4a_7c15)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn next_unit(&mut self) -> f32 {
            let bits = (self.next_u64() >> 40) as u32;
            (bits as f32 / 8_388_608.0) - 1.0
        }

        fn next_f32(&mut self, scale: f32) -> f32 {
            self.next_unit() * scale
        }

        /// Mix normal, very large, very small, subnormal, signed-zero and special values.
        fn next_mixed(&mut self, allow_non_finite: bool) -> f32 {
            match self.next_u64() & 0x1f {
                0 => 0.0,
                1 => -0.0,
                2 => f32::from_bits(1 + ((self.next_u64() as u32) & 0x007f_ffff)), // positive subnormal
                3 => f32::from_bits(0x8000_0001 | ((self.next_u64() as u32) & 0x007f_ffff)), // negative subnormal
                4 => self.next_f32(1.0e-35),
                5 => self.next_f32(1.0e34),
                6 if allow_non_finite => f32::INFINITY,
                7 if allow_non_finite => f32::NEG_INFINITY,
                8 if allow_non_finite => f32::NAN,
                9 => self.next_f32(128.0),
                _ => self.next_f32(4.0),
            }
        }
    }

    fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g} ({:#010x})", g.to_bits());
            } else {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{label}[{i}]: avx2 {g} ({:#010x}) != avx512 {w} ({:#010x})",
                    g.to_bits(),
                    w.to_bits()
                );
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn eval_exp16(input: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0; 16];
        // SAFETY: input and out each hold 16 f32 values.
        unsafe {
            _mm512_storeu_ps(out.as_mut_ptr(), exp16(_mm512_loadu_ps(input.as_ptr())));
        }
        out
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_exp8_pair(input: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0; 16];
        // SAFETY: input and out each hold 16 f32 values (two 8-lane halves).
        unsafe {
            _mm256_storeu_ps(out.as_mut_ptr(), exp8(_mm256_loadu_ps(input.as_ptr())));
            _mm256_storeu_ps(out.as_mut_ptr().add(8), exp8(_mm256_loadu_ps(input.as_ptr().add(8))));
        }
        out
    }

    #[test]
    fn exp_avx2_matches_avx512_bit_for_bit() {
        if WhisperSimd::detect_avx512().is_none() || WhisperSimd::detect_avx2().is_none() {
            return;
        }
        let mut rng = Rng::new(0x01);
        let mut specials = vec![
            0.0_f32,
            -0.0,
            -87.3,
            -87.299_995,
            -87.300_01,
            -87.0,
            -88.0,
            -1.0e38,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            1.0e-42,
            -1.0e-42,
            1.0e-38,
            88.0,
            88.5,
            88.722_83,
            88.722_84,
            89.0,
            100.0,
            1.0e6,
            1.0e10,
            1.0e38,
        ];
        // Exact half-integer rounding ties for x * LOG2_E across the whole normal range.
        for k in -126..=128 {
            specials.push((k as f32 - 0.5) / std::f32::consts::LOG2_E);
        }
        for _ in 0..4096 {
            specials.push(rng.next_f32(120.0));
            specials.push(rng.next_mixed(true));
        }
        // The callers pass a value minus the running maximum, so inputs never exceed zero.
        // Above 88 the AVX-512 result overflows and the two forms may differ.
        specials.retain(|x| x.is_nan() || *x <= 88.0);
        while !specials.len().is_multiple_of(16) {
            specials.push(0.0);
        }
        for (idx, chunk) in specials.as_chunks::<16>().0.iter().enumerate() {
            // SAFETY: both AVX-512F and AVX2+FMA were checked above.
            let (want, got) = unsafe { (eval_exp16(chunk), eval_exp8_pair(chunk)) };
            assert_bits_eq(&got, &want, &format!("exp chunk {idx}"));
        }
    }

    #[test]
    fn rotate_avx2_matches_avx512_bit_for_bit() {
        let (Some(avx512), Some(avx2)) = (WhisperSimd::detect_avx512(), WhisperSimd::detect_avx2()) else {
            return;
        };
        let mut rng = Rng::new(0x02);
        for trial in 0..128 {
            let input: [f32; 128] = std::array::from_fn(|_| match trial % 4 {
                0 => rng.next_f32(10.0),
                1 => rng.next_f32(1.0e-30),
                2 => rng.next_f32(1.0e30),
                _ => rng.next_mixed(true),
            });
            let scale: [f32; 128] = std::array::from_fn(|_| match trial % 3 {
                0 => rng.next_f32(2.0),
                1 => rng.next_f32(1.0e-20),
                _ => rng.next_mixed(false),
            });
            for use_scale in [false, true] {
                let sc = use_scale.then_some(&scale);
                let (mut a, mut b) = (input, input);
                avx512.rotate(&mut a, sc);
                avx2.rotate(&mut b, sc);
                assert_bits_eq(&b, &a, &format!("rotate trial={trial} scale={use_scale}"));
            }
        }
    }

    #[test]
    fn layer_norm_avx2_matches_avx512_bit_for_bit() {
        let (Some(avx512), Some(avx2)) = (WhisperSimd::detect_avx512(), WhisperSimd::detect_avx2()) else {
            return;
        };
        let mut rng = Rng::new(0x03);
        for &d in &[8usize, 16, 24, 40, 56, 72, 128, 136, 1280] {
            for trial in 0..12 {
                let x: Vec<f32> = match trial % 4 {
                    0 => (0..d).map(|_| rng.next_f32(5.0)).collect(),
                    1 => (0..d).map(|_| rng.next_f32(1.0e-25)).collect(),
                    2 => (0..d).map(|_| rng.next_f32(1.0e18)).collect(),
                    _ => (0..d).map(|_| rng.next_mixed(false)).collect(),
                };
                let w: Vec<f32> = (0..d).map(|_| rng.next_f32(3.0)).collect();
                let b: Vec<f32> = (0..d).map(|_| rng.next_f32(2.0)).collect();
                let scale: Vec<f32> = (0..d).map(|_| rng.next_f32(4.0)).collect();
                let eps = if trial % 2 == 0 { 1e-5 } else { 1e-12 };
                for sc in [&[][..], &scale[..]] {
                    let mut want = vec![0.0; d];
                    let mut got = vec![0.0; d];
                    avx512.layer_norm(&x, &w, &b, sc, eps, &mut want);
                    avx2.layer_norm(&x, &w, &b, sc, eps, &mut got);
                    assert_bits_eq(&got, &want, &format!("layer_norm d={d} trial={trial} scaled={}", !sc.is_empty()));
                }
            }
        }
    }

    #[test]
    fn layer_norm_band_avx2_matches_avx512_bit_for_bit() {
        let (Some(avx512), Some(avx2)) = (WhisperSimd::detect_avx512(), WhisperSimd::detect_avx2()) else {
            return;
        };
        let mut rng = Rng::new(0x04);
        for &d in &[8usize, 24, 40, 128, 320] {
            for &rows in &[1usize, 3, 7, 8, 9, 15, 16, 17, 25] {
                let x: Vec<f32> = (0..rows * d).map(|_| rng.next_mixed(false)).collect();
                let w: Vec<f32> = (0..d).map(|_| rng.next_f32(2.0)).collect();
                let b: Vec<f32> = (0..d).map(|_| rng.next_f32(1.5)).collect();
                let scale: Vec<f32> = (0..d).map(|_| rng.next_f32(3.0)).collect();
                for sc in [&[][..], &scale[..]] {
                    let mut want = vec![0.0; x.len()];
                    let mut got = vec![0.0; x.len()];
                    avx512.layer_norm_band(&x, &w, &b, sc, 1e-5, &mut want);
                    avx2.layer_norm_band(&x, &w, &b, sc, 1e-5, &mut got);
                    assert_bits_eq(
                        &got,
                        &want,
                        &format!("layer_norm_band rows={rows} d={d} scaled={}", !sc.is_empty()),
                    );
                }
            }
        }
    }

    #[test]
    fn pack_zero_offset_avx2_matches_avx512_bit_for_bit() {
        let (Some(avx512), Some(avx2)) = (WhisperSimd::detect_avx512(), WhisperSimd::detect_avx2()) else {
            return;
        };
        let mut rng = Rng::new(0x05);
        let invs = [127.0_f32, 32.0, 0.5, 127.589_4, 127.123_45, 0.333_333_34];
        for &width in &[64usize, 192, 320, 1280] {
            for &rows in &[1usize, 3, 7, 13, 17, 63, 125, 128] {
                let mut x: Vec<f32> = (0..rows * width).map(|_| rng.next_mixed(true)).collect();
                // Inject exact half-integer ties, boundary values, subnormals, and near-zero rows.
                let edge_vals = [
                    0.0,
                    -0.0,
                    0.5,
                    -0.5,
                    1.5,
                    -1.5,
                    2.5,
                    -2.5,
                    126.5,
                    127.0,
                    127.5,
                    -127.5,
                    -128.0,
                    -128.5,
                    1.0e-12,
                    1.0e-42,
                    1.0e38,
                    -1.0e38,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                ];
                for (i, &val) in edge_vals.iter().enumerate() {
                    if i < x.len() {
                        x[i] = val;
                    }
                }
                // Craft in-range inputs that hit FP24 tie bit 0x80 for non-exact inv = 127.589_4.
                let non_exact_inv = 127.589_4_f32;
                let mut crafted = 0usize;
                for k in 1u32..50_000 {
                    let candidate = f32::from_bits((0x3e00_0000 + (k << 8)) & !0xff);
                    let prod = (candidate * non_exact_inv).to_bits();
                    if (prod & 0xff) == 0x80 && 32 + crafted < x.len() {
                        x[32 + crafted] = candidate;
                        crafted += 1;
                        if crafted == 16 {
                            break;
                        }
                    }
                }
                // Make the last row tiny (< 1e-8) when rows > 1 to exercise the dynamic gain floor.
                if rows > 1 {
                    let last = (rows - 1) * width;
                    for v in &mut x[last..last + width] {
                        *v = rng.next_f32(1.0e-12);
                    }
                }
                for &inv in &invs {
                    for dynamic in [false, true] {
                        let mut want_gains = vec![0.0_f32; rows];
                        let mut got_gains = vec![0.0_f32; rows];
                        let mut want_dst = vec![0_u8; x.len()];
                        let mut got_dst = vec![0_u8; x.len()];
                        avx512.pack_zero_offset(&x, width, &mut want_gains, &mut want_dst, inv, dynamic);
                        avx2.pack_zero_offset(&x, width, &mut got_gains, &mut got_dst, inv, dynamic);
                        assert_bits_eq(
                            &got_gains,
                            &want_gains,
                            &format!("pack gains width={width} rows={rows} inv={inv} dynamic={dynamic}"),
                        );
                        assert_eq!(
                            got_dst, want_dst,
                            "pack bytes width={width} rows={rows} inv={inv} dynamic={dynamic}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn query_panels_avx2_matches_avx512_bit_for_bit() {
        let (Some(avx512), Some(avx2)) = (WhisperSimd::detect_avx512(), WhisperSimd::detect_avx2()) else {
            return;
        };
        let mut rng = Rng::new(0x06);
        let query_counts = [1usize, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 39, 40, 41, 47, 48];
        let tile_plans: &[&[usize]] = &[&[1], &[7], &[8], &[9], &[63], &[128], &[128, 128, 37], &[17, 128, 1]];

        for &q_live in &query_counts {
            for (plan_idx, &tiles) in tile_plans.iter().enumerate() {
                let width = DIM * 2;
                let offset = if plan_idx % 2 == 0 { 0 } else { DIM };
                let q_rows: Vec<f32> = (0..q_live * width).map(|_| rng.next_f32(2.0)).collect();
                let bias: Vec<f32> =
                    if plan_idx % 2 == 0 { Vec::new() } else { (0..width).map(|_| rng.next_f32(0.5)).collect() };

                let mut blk512 = QueryBlock::default();
                let mut blk2 = QueryBlock::default();
                blk512.reset(&q_rows, width, offset, &bias);
                blk2.reset(&q_rows, width, offset, &bias);

                for (t_idx, &live) in tiles.iter().enumerate() {
                    let k_panels = live.div_ceil(KEYS);
                    // Vary tile magnitudes so online softmax hits live decay, zeroed decay (<-87.3),
                    // subnormals, and large scores.
                    let k_scale = match (plan_idx + t_idx) % 4 {
                        0 => 1.5,
                        1 => 15.0,
                        2 => 1.0e-20,
                        _ => 40.0,
                    };
                    let keys: Vec<KeyPanel> = (0..k_panels)
                        .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| rng.next_f32(k_scale))))
                        .collect();
                    let values: [ValuePanel; DIM / KEYS] = std::array::from_fn(|_| {
                        std::array::from_fn(|_| std::array::from_fn(|_| rng.next_mixed(false)))
                    });
                    blk512.visit(avx512, &keys, &values, live);
                    blk2.visit(avx2, &keys, &values, live);
                }

                let mut out512 = vec![0.0_f32; q_live * width];
                let mut out2 = vec![0.0_f32; q_live * width];
                blk512.scatter(&mut out512, width, offset, |_| {});
                blk2.scatter(&mut out2, width, offset, |_| {});
                assert_bits_eq(&out2, &out512, &format!("query_panel q_live={q_live} plan={plan_idx}"));
            }
        }
    }

    #[test]
    fn pack_zero_offset_nine_bit_inv_matches_fp64_fp24() {
        let x = [60203.0_f32 / 65536.0_f32; DIM];
        for simd in [WhisperSimd::detect_avx512(), WhisperSimd::detect_avx2()].into_iter().flatten() {
            let mut gains = [0.0_f32; 1];
            let mut dst = [0_u8; DIM];
            simd.pack_zero_offset(&x, DIM, &mut gains, &mut dst, 95.25_f32, false);
            assert_eq!(dst[0] as i8, 87, "level={} double-rounded 9-bit inv", simd.level());
            assert!(dst.iter().all(|&b| b as i8 == 87));
        }
    }
}
