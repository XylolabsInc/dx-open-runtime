// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host encoders for the NPU's FORMATTED INT8 inputs.

use dx_rt::RowInputConversion;
use rayon::ThreadPool;
use rayon::prelude::*;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[path = "quant/neon.rs"]
mod block;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[path = "quant/avx2.rs"]
mod block;
mod row_encoding;

pub(crate) use row_encoding::{EncodeParallel, encode_vla_rows};

pub(crate) const INPUT_INV: f32 = 127.498_05; // exactly 127.498046875
pub(crate) const INPUT_OFF: f32 = -0.501_937_87; // exactly -0.5019378662109375
const FP24_F64_SHIFT: i32 = 37;
const FP24_F64_MASK: u64 = (1u64 << FP24_F64_SHIFT) - 1;

// When the unrounded sum is within [-127.75, 127.75], the product has
// magnitude <256 because the offset is in (-128, 127). Rounding the product
// to FP24 moves the sum by at most 2^-9 and keeps it within (-128, 128).
// Rounding the sum to FP24 adds at most 2^-10 (plus the FP64 addition's
// rounding). The ±2^-8 estimates bracket this error even after their FP32
// rounding. Beyond ±127.75, monotonicity gives the saturated endpoint.
// Use the wide sequence when the two estimates give different integers.
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "x86_64", target_feature = "avx2")
))]
const GRID_MARGIN: f32 = 1.0 / 256.0;

fn fp24_trunc(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & !0xff)
}

fn fp24_round(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits(bits.wrapping_add(0x7f + ((bits >> 8) & 1)) & !0xff)
}

fn fp24_round_wide(v: f64) -> f32 {
    let bits = v.to_bits();
    let bias = (FP24_F64_MASK >> 1) + ((bits >> FP24_F64_SHIFT) & 1);
    f64::from_bits(bits.wrapping_add(bias) & !FP24_F64_MASK) as f32
}

/// Exact product of two FP24 values, rounded once. A rounded f32 product can land
/// on an FP24 tie and round in the wrong direction.
fn fp24_mul(a: f32, b: f32) -> f32 {
    fp24_round_wide(f64::from(a) * f64::from(b))
}

fn fp24_flush(v: f32) -> f32 {
    if v.is_subnormal() { 0.0f32.copysign(v) } else { v }
}

/// FP24 addition for the FFN's reduction of device-produced down-projection planes.
pub(crate) fn fp24_add(a: f32, b: f32) -> f32 {
    fp24_flush(fp24_round_wide(f64::from(fp24_flush(a)) + f64::from(fp24_flush(b))))
}

/// The down projection's final low-plane multiplier is 2^-8, so its product is exact
/// except for underflow. DX-M1 rounds an underflowing nonzero product to positive zero.
pub(crate) fn fp24_down(low: f32) -> f32 {
    let low = fp24_flush(low);
    let scaled = fp24_mul(low, 1.0 / 256.0);
    if low != 0.0 && scaled.abs() < f32::MIN_POSITIVE { 0.0 } else { scaled }
}

fn encode_byte(value: f32) -> u8 {
    value.round_ties_even().clamp(-128.0, 127.0) as i8 as u8
}

/// The device's fixed [-1, 1] input grid, including the offset at zero.
pub(crate) fn device_input_q(v: f32) -> u8 {
    encode_byte(fp24_round(fp24_mul(fp24_trunc(v), INPUT_INV) + INPUT_OFF))
}

pub(crate) use block::single as device_input_block;

/// Row graphs can carry a different grid. Use a wide sum for the second rounding,
/// since an FP32 sum can itself round to an FP24 tie.
pub(crate) use block::on_grid as device_input_block_on_grid;

pub(crate) fn device_input_q_on_grid(v: f32, grid: RowInputConversion) -> u8 {
    let product = fp24_mul(fp24_trunc(v), grid.inv);
    encode_byte(fp24_round_wide(f64::from(product) + f64::from(grid.off)))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RowEncoder {
    pub grid: RowInputConversion,
    pub low_gain: Option<f32>,
}

impl RowEncoder {
    pub(crate) fn encode(self, x: &[f32], norm: Option<(&[f32], f32)>, hi: &mut [u8], lo: &mut [u8]) {
        block::row(self, x, norm, hi, lo);
    }

    pub(crate) fn zero(self) -> (u8, u8) {
        let hi = device_input_q_on_grid(0.0, self.grid);
        let lo = self.low_gain.map_or(0, |gain| self.residual(0.0, hi, gain));
        (hi, lo)
    }

    fn residual(self, u: f32, hi: u8, low_gain: f32) -> u8 {
        let back = (f32::from(hi as i8) - self.grid.off) / self.grid.inv;
        device_input_q_on_grid((u - back) / low_gain, self.grid)
    }

    fn scalar(self, x: &[f32], norm: Option<(&[f32], f32)>, hi: &mut [u8], lo: &mut [u8]) {
        let normalized = |i, v| norm.map_or(v, |(scale, inverse)| (v * scale[i]) * inverse);
        if let Some(low_gain) = self.low_gain {
            for (i, ((&v, h), l)) in x.iter().zip(hi).zip(lo).enumerate() {
                let u = normalized(i, v);
                *h = device_input_q_on_grid(u, self.grid);
                *l = self.residual(u, *h, low_gain);
            }
        } else {
            for (i, (&v, h)) in x.iter().zip(hi).enumerate() {
                *h = device_input_q_on_grid(normalized(i, v), self.grid);
            }
        }
    }
}

/// Static two-plane grid. The high plane is the integer part, and the low plane
/// represents its residual multiplied by `low_scale`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TwoPlane {
    pub inv_x: f32,
    pub low_scale: f32,
}

impl TwoPlane {
    pub(crate) fn encode_block(self, x: &[f32; 64], scale: &[f32; 64], hi: &mut [u8; 64], lo: &mut [u8; 64]) {
        block::two_plane(self, x, scale, hi, lo);
    }
}

#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "x86_64", target_feature = "avx2")
)))]
mod block {
    use super::*;

    pub(crate) fn single(x: &[f32; 64], dst: &mut [u8; 64]) {
        for (d, &v) in dst.iter_mut().zip(x) {
            *d = device_input_q(v);
        }
    }

    pub(crate) fn on_grid(grid: RowInputConversion, x: &[f32; 64], dst: &mut [u8; 64]) {
        for (d, &v) in dst.iter_mut().zip(x) {
            *d = device_input_q_on_grid(v, grid);
        }
    }

    pub(super) fn row(encoder: RowEncoder, x: &[f32], norm: Option<(&[f32], f32)>, hi: &mut [u8], lo: &mut [u8]) {
        encoder.scalar(x, norm, hi, lo);
    }

    pub(super) fn two_plane(grid: TwoPlane, x: &[f32; 64], scale: &[f32; 64], hi: &mut [u8; 64], lo: &mut [u8; 64]) {
        for (((h, l), &v), &s) in hi.iter_mut().zip(lo).zip(x).zip(scale) {
            let xs = fp24_mul(fp24_trunc(v * s), grid.inv_x);
            let high = xs.round_ties_even();
            let low = fp24_round(grid.low_scale * fp24_round(xs - high));
            (*h, *l) = (encode_byte(high), encode_byte(low));
        }
    }
}

/// The transfer area is block-major. Workers write disjoint 64-channel blocks
/// containing all token rows (and both planes, for a two-plane graph).
pub(crate) fn fill_blocks<F>(pool: Option<&ThreadPool>, region: &mut [u8], block: usize, f: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    match pool {
        Some(pool) => pool.install(|| region.par_chunks_exact_mut(block).enumerate().for_each(|(b, c)| f(b, c))),
        None => region.chunks_exact_mut(block).enumerate().for_each(|(b, c)| f(b, c)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The scalar FP24 multiplication and float-to-INT8 conversion used before block encoding.
    fn old_product(a: f32, b: f32) -> f32 {
        let bits = (f64::from(a) * f64::from(b)).to_bits();
        let (drop, half) = (1u64 << 37, 1u64 << 36);
        let rest = bits & (drop - 1);
        let mut rounded = bits - rest;
        if rest > half || (rest == half && rounded & drop != 0) {
            rounded += drop;
        }
        f64::from_bits(rounded) as f32
    }

    fn old_byte(v: f32) -> u8 {
        v.round_ties_even().clamp(-128.0, 127.0) as i8 as u8
    }

    #[test]
    fn fp24_products_round_once() {
        let mut twice = 0;
        for i in 1..200_000u32 {
            let a = fp24_trunc(i as f32 * 0.000_731);
            let b = 13.990_478_f32;
            let exact = f64::from(a) * f64::from(b);
            let got = fp24_mul(a, b);
            // within half an FP24 step of the exact product, and on the FP24 grid
            let step = f64::from(f32::from_bits(got.to_bits() & 0xff80_0000)) * 2f64.powi(-15);
            assert!((f64::from(got) - exact).abs() <= step / 2.0, "{a} * {b}");
            assert_eq!(got.to_bits() & 0xff, 0);
            twice += usize::from(fp24_round(a * b) != got);
        }
        assert!(twice > 0, "the f32 product never rounded twice: the test proves nothing");
    }

    #[test]
    fn two_plane_codes_reconstruct_the_input() {
        let (inv_x, k) = (7.088_501_f32, 256.0_f32);
        let grid = TwoPlane { inv_x, low_scale: k };
        let codes = |v| {
            let (mut hi, mut lo) = ([0; 64], [0; 64]);
            grid.encode_block(&[v; 64], &[1.0; 64], &mut hi, &mut lo);
            (hi[0] as i8, lo[0] as i8)
        };
        for i in -2000..=2000 {
            let v = i as f32 * 0.00873;
            let (hi, lo) = codes(v);
            let back = (f32::from(hi) + f32::from(lo) / k) / inv_x;
            assert!((back - v).abs() <= 1.5 / (k * inv_x) + v.abs() * 2e-5, "{v} -> {hi} {lo}");
        }
        assert_eq!(codes(1.0e6).0, 127);
        assert_eq!(codes(-1.0e6).0, -128);
    }

    #[test]
    fn matches_the_device_conversion() {
        assert_eq!(f64::from(INPUT_INV), 127.498046875);
        assert_eq!(f64::from(INPUT_OFF), -0.5019378662109375);
        assert_eq!(device_input_q(1.0), 127);
        assert_eq!(device_input_q(-1.0) as i8, -128);
        assert_eq!(device_input_q(0.0) as i8, -1);
        // FP32 x * INV + OFF is 2.500086 here and would round up; the device's FP24 steps give
        // 2.5 and round to even (observed on silicon, layer 5 operator_out).
        assert_eq!(device_input_q(2.354_564_7e-2), 2);
    }

    #[test]
    fn int8_blocks_equal_scalar_codes() {
        let grid = TwoPlane { inv_x: 117.125, low_scale: 201.3 };
        let mut state = 3u32;
        let mut x = [0.0; 64];
        let special = [0.0, -0.0, 1.0, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX];
        // Every FP24 input in [0.5, 1), both signs, plus arbitrary floats, half steps and neighbors.
        for block in 0..3072 {
            for (i, v) in x.iter_mut().enumerate() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let j = block * 64 + i;
                *v = match block {
                    0 if i < special.len() => special[i],
                    0..=1023 => {
                        f32::from_bits(0x3f00_0000 + ((j as u32 & 32767) << 8)) * if j < 32768 { 1.0 } else { -1.0 }
                    }
                    1024..=1087 => {
                        let tie = ((j % 256) as f32 - 127.5 - INPUT_OFF) / INPUT_INV;
                        f32::from_bits(tie.to_bits().wrapping_add((j / 256 % 16) as u32).wrapping_sub(8))
                    }
                    _ => f32::from_bits(state),
                };
            }
            let scale = std::array::from_fn(|i| if i < 32 { 1.0 } else { 0.6 });
            let (mut single, mut hi, mut lo) = ([0; 64], [0; 64], [0; 64]);
            device_input_block(&x, &mut single);
            grid.encode_block(&x, &scale, &mut hi, &mut lo);
            for (i, &v) in x.iter().enumerate() {
                assert_eq!(single[i], old_byte(fp24_round(old_product(fp24_trunc(v), INPUT_INV) + INPUT_OFF)));
                let xs = old_product(fp24_trunc(v * scale[i]), grid.inv_x);
                let h = xs.round_ties_even();
                let l = fp24_round(grid.low_scale * fp24_round(xs - h));
                assert_eq!((hi[i], lo[i]), (old_byte(h), old_byte(l)));
            }
        }
    }

    #[test]
    fn row_grids_match_the_conversion_model() {
        let mut state = 0x3210_abcd_u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 16_777_216.0
        };
        let round = |x: f64| {
            let exponent = ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
            let step = 2.0f64.powi(exponent.max(-126) - 15);
            (x / step).round_ties_even() * step
        };
        let zx = (f32::from_bits(0x42fd_ff00), f32::from_bits(0xbafd_ff00));
        let fixed = [zx, (1.0, 0.0), (1.0, 0.5), (151.847_66, -24.851_563)];
        for b in 0..1024 {
            let (inv, off) =
                fixed.get(b).copied().unwrap_or_else(|| (2.0 + random() * 250.0, 200.0 * random() - 100.0));
            let grid = RowInputConversion { inv, off, radius: (128.0 + off).min(127.0 - off) / inv };
            let even = (b % 256) as f32 - 128.0;
            let tie = (even + 0.5 - off) / inv;
            let x = std::array::from_fn(|i| match i {
                0 => 0.0,
                1 => -0.0,
                2 => tie,
                3..19 => f32::from_bits(tie.to_bits().wrapping_add(i as u32).wrapping_sub(11)),
                _ => 4.0 * random() - 2.0,
            });
            let mut encoded = [0; 64];
            device_input_block_on_grid(grid, &x, &mut encoded);
            for (&x, byte) in x.iter().zip(encoded) {
                let truncated = f64::from(f32::from_bits(x.to_bits() & !0xff));
                let q = round(round(truncated * f64::from(inv)) + f64::from(off)).round_ties_even();
                let expected = q.clamp(-128.0, 127.0) as i8 as u8;
                assert_eq!(byte, expected, "{x} on {inv} / {off}");
                assert_eq!(device_input_q_on_grid(x, grid), expected);
            }
        }
        let grid = RowInputConversion { inv: 1.0, off: 0.0, radius: 127.0 };
        let mut ties = [0; 64];
        device_input_block_on_grid(grid, &std::array::from_fn(|i| i as f32 - 31.5), &mut ties);
        assert_eq!(ties[31..35], [0, 0, 2, 2]);
    }

    #[test]
    fn fused_row_codes_match_the_wide_scalar_reference() {
        let mut state = 0x235a_71d9_u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        let fixed = [
            (f32::from_bits(0x42fd_ff00), f32::from_bits(0xbafd_ff00)),
            (INPUT_INV, INPUT_OFF),
            (1.0, 0.0),
            (1.0, 0.5),
            (151.847_66, -24.851_563),
            (f32::MAX, 126.75),
            (f32::from_bits(0x0380_0000), -127.75),
        ];
        let special = [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MAX, f32::from_bits(1)];
        for b in 0..4096 {
            let (inv, off) = fixed.get(b).copied().unwrap_or_else(|| {
                let inv = if b % 2 == 0 {
                    1.0 + (random() >> 16) as f32 * (1.0 / 256.0)
                } else {
                    f32::from_bits(0x0380_0000 + random() % 0x7c00_0000)
                };
                let off = (random() >> 16) as f32 * (1.0 / 256.0) - 128.0;
                (inv, off.clamp(-127.99, 126.99))
            });
            let grid = RowInputConversion { inv, off, radius: (128.0 + off).min(127.0 - off) / inv };
            let tie = ((b % 255) as f32 - 127.5 - off) / inv;
            let x: [f32; 103] = std::array::from_fn(|i| match i {
                i if i < special.len() => special[i],
                7..48 => f32::from_bits(tie.to_bits().wrapping_add((i as u32 - 7) * 32).wrapping_sub(640)),
                48..68 => (random() >> 16) as f32 * (1.0 / 8192.0) - 4.0,
                _ => f32::from_bits(random()),
            });
            let scale = x.map(|_| 0.25 + (random() >> 16) as f32 * (1.0 / 65536.0));
            for low_gain in [None, Some(33.0 / 8192.0)] {
                let encoder = RowEncoder { grid, low_gain };
                for norm in [None, Some((scale.as_slice(), 0.713_112_4))] {
                    let (mut hi, mut lo, mut want_hi, mut want_lo) = ([0; 103], [0; 103], [0; 103], [0; 103]);
                    let low_len = if low_gain.is_some() { x.len() } else { 0 };
                    encoder.encode(&x, norm, &mut hi, &mut lo[..low_len]);
                    encoder.scalar(&x, norm, &mut want_hi, &mut want_lo[..low_len]);
                    assert_eq!((hi, lo), (want_hi, want_lo), "grid {inv} / {off}, gain {low_gain:?}, case {b}");
                }
            }
        }
    }
}
