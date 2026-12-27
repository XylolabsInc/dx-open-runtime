// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Portable arithmetic for Whisper's attention softmax.

#![forbid(unsafe_code)]

/// Coefficients shared by the scalar and SIMD forms of the Cephes polynomial. They and [`WHISPER_LN2`] come from
/// `expf.c` of the Cephes Math Library 2.2, copyright 1984, 1987, 1989 by Stephen L. Moshier.
#[allow(clippy::excessive_precision)]
pub const WHISPER_EXP_COEFFICIENTS: [f32; 6] = [
    1.987_569_150_0e-4,
    1.398_199_950_7e-3,
    8.333_451_907_3e-3,
    4.166_579_589_4e-2,
    1.666_666_545_9e-1,
    5.000_000_120_1e-1,
];
#[allow(clippy::excessive_precision)]
pub const WHISPER_LN2: [f32; 2] = [0.693_359_375, -2.121_944_40e-4];

/// Cephes exponential used by the Whisper encoder, with the same clamping and fused operations as its scalar reference.
#[inline]
pub fn whisper_exp(x: f32) -> f32 {
    let x = if x > -87.3 { x } else { -87.3 };
    let x = if x < 88.3 { x } else { 88.3 };
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(WHISPER_LN2[0], x);
    let r = (-n).mul_add(WHISPER_LN2[1], r);
    let [p0, p1, p2, p3, p4, p5] = WHISPER_EXP_COEFFICIENTS;
    let y = p0.mul_add(r, p1).mul_add(r, p2).mul_add(r, p3).mul_add(r, p4).mul_add(r, p5);
    let bits = (n + 12_582_912.0).to_bits().wrapping_sub(0x4B40_0000 - 127) << 23;
    y.mul_add(r * r, r + 1.0) * f32::from_bits(bits)
}
