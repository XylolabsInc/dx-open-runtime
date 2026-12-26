// SPDX-License-Identifier: Apache-2.0
//! `dx_llm::kernels::f32_to_bf16` must preserve `NaN` bit patterns
//! as BF16 `NaN` rather than corrupting them into `±0.0` or `±INF`.

use dx_llm::kernels::{bf16, f32_to_bf16};

#[test]
fn f32_to_bf16_preserves_all_nan_patterns() {
    let nan_patterns = [
        0xFFFF_FFFFu32, // 0xFF DMA unwritten-output poison pattern (wrapped to +0.0 before fix)
        0x7FFF_FFFFu32, // max positive NaN payload (wrapped to -0.0 before fix)
        0x7F80_0001u32, // smallest positive signaling NaN (truncated to +INF before fix)
        0xFF80_0001u32, // smallest negative signaling NaN (truncated to -INF before fix)
        0x7FC0_0000u32, // canonical quiet NaN
        0xFFC0_0000u32, // negative quiet NaN
    ];

    for bits in nan_patterns {
        let x = f32::from_bits(bits);
        assert!(x.is_nan());
        let encoded = f32_to_bf16(x);
        let decoded = bf16(encoded);
        assert!(decoded.is_nan(), "NaN 0x{bits:08x} corrupted to bf16 0x{encoded:04x} ({decoded})",);
    }
}

#[test]
fn f32_to_bf16_preserves_normals_zeros_and_infinities() {
    assert_eq!(f32_to_bf16(0.0), 0x0000);
    assert_eq!(f32_to_bf16(-0.0), 0x8000);
    assert_eq!(f32_to_bf16(1.0), 0x3F80);
    assert_eq!(f32_to_bf16(-2.5), 0xC020);
    assert_eq!(f32_to_bf16(f32::INFINITY), 0x7F80);
    assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xFF80);
}
