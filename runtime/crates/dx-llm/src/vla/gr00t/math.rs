// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host math of GR00T-N1.7: Qwen3-VL patch order, position resampling and rotary tables, masked
//! multi-head attention, layer norms and the flow-time encodings.

use crate::kernels::dot;
use rayon::prelude::*;

/// Patch coordinates (row, column) in spatial-merge block order: block row, block column, then the
/// row and column inside the block.
pub(super) fn patch_positions([rows, cols]: [usize; 2], merge: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(rows * cols);
    for br in 0..rows / merge {
        for bc in 0..cols / merge {
            for ir in 0..merge {
                for ic in 0..merge {
                    out.push((br * merge + ir, bc * merge + ic));
                }
            }
        }
    }
    out
}

/// Normalized CHW pixels [3, height, width] to Qwen3-VL patch rows in block order. Each row holds
/// (channel, temporal copy, y, x); a still image repeats its frame over the temporal patch.
pub(super) fn patchify(
    pixels: &[f32],
    [height, width]: [usize; 2],
    patch: usize,
    merge: usize,
    temporal: usize,
) -> Vec<f32> {
    let grid = [height / patch, width / patch];
    let features = 3 * temporal * patch * patch;
    let mut out = vec![0.0; grid[0] * grid[1] * features];
    for ((row, col), dst) in patch_positions(grid, merge).into_iter().zip(out.chunks_exact_mut(features)) {
        let mut at = 0;
        for c in 0..3 {
            let plane = &pixels[c * height * width..][..height * width];
            for _ in 0..temporal {
                for y in 0..patch {
                    let line = &plane[(row * patch + y) * width + col * patch..][..patch];
                    dst[at..at + patch].copy_from_slice(line);
                    at += patch;
                }
            }
        }
    }
    out
}

/// Bilinear (align_corners) resampling of a square learned table [side_table^2, width] to the
/// patch grid, rows in block order.
pub(super) fn resample_positions(
    table: &[f32],
    side_table: usize,
    width: usize,
    grid: [usize; 2],
    merge: usize,
) -> Vec<f32> {
    let taps = |index: usize, count: usize| -> [(usize, f32); 2] {
        let src = index as f32 * (side_table - 1) as f32 / (count.max(2) - 1) as f32;
        let floor = src.floor();
        let f = floor as usize;
        let w1 = src - floor;
        [(f.min(side_table - 1), 1.0 - w1), ((f + 1).min(side_table - 1), w1)]
    };
    let mut out = vec![0.0; grid[0] * grid[1] * width];
    for ((row, col), dst) in patch_positions(grid, merge).into_iter().zip(out.chunks_exact_mut(width)) {
        for (hr, hw) in taps(row, grid[0]) {
            for (wc, ww) in taps(col, grid[1]) {
                let weight = hw * ww;
                let src = &table[(hr * side_table + wc) * width..][..width];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += s * weight;
                }
            }
        }
    }
    out
}

/// Rotary tables [rows, dim] for rotate-half rotation from per-frequency positions.
#[derive(Debug)]
pub(super) struct Rotary {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub dim: usize,
}

fn inverse_frequencies(dim: usize, theta: f32) -> Vec<f32> {
    (0..dim / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32)).collect()
}

impl Rotary {
    fn from_angles(angles: impl Iterator<Item = Vec<f32>>, dim: usize) -> Self {
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for half in angles {
            for _ in 0..2 {
                cos.extend(half.iter().map(|a| a.cos()));
                sin.extend(half.iter().map(|a| a.sin()));
            }
        }
        Self { cos, sin, dim }
    }

    /// Axial 2D rotary of the Qwen3-VL ViT: dim / 4 frequencies of the patch row, then the same of
    /// the patch column.
    pub fn vision(positions: &[(usize, usize)], dim: usize, theta: f32) -> Self {
        let inv = inverse_frequencies(dim / 2, theta);
        Self::from_angles(
            positions
                .iter()
                .map(|&(r, c)| inv.iter().map(|&f| r as f32 * f).chain(inv.iter().map(|&f| c as f32 * f)).collect()),
            dim,
        )
    }

    /// Interleaved multimodal rotary of the Qwen3-VL text model: frequency i takes the height
    /// position when i % 3 == 1 and i < 3 * sections[1], the width position when i % 3 == 2 and
    /// i < 3 * sections[2], and the temporal position otherwise.
    pub fn text(positions: &[[usize; 3]], dim: usize, theta: f32, sections: [usize; 3]) -> Self {
        let inv = inverse_frequencies(dim, theta);
        let axis: Vec<usize> = (0..dim / 2)
            .map(|i| match i % 3 {
                1 if i < 3 * sections[1] => 1,
                2 if i < 3 * sections[2] => 2,
                _ => 0,
            })
            .collect();
        Self::from_angles(
            positions.iter().map(|p| inv.iter().zip(&axis).map(|(&f, &a)| p[a] as f32 * f).collect()),
            dim,
        )
    }

    /// Rotate `heads` heads of width `dim` starting at `offset` in every `stride`-wide row.
    pub fn apply(&self, x: &mut [f32], stride: usize, offset: usize, heads: usize) {
        let dim = self.dim;
        let half = dim / 2;
        x.par_chunks_exact_mut(stride).enumerate().for_each(|(r, row)| {
            let (cos, sin) = (&self.cos[r * dim..][..dim], &self.sin[r * dim..][..dim]);
            for h in 0..heads {
                let v = &mut row[offset + h * dim..][..dim];
                let mut out = [0.0f32; 256];
                for i in 0..dim {
                    let rotated = if i < half { -v[i + half] } else { v[i - half] };
                    out[i] = v[i] * cos[i] + rotated * sin[i];
                }
                v.copy_from_slice(&out[..dim]);
            }
        });
    }
}

/// Text positions of a Qwen3-VL prompt: text tokens count up; each image is a grid of merged patches
/// starting at the running position, which then advances by the longer side. `None` unless the image
/// tokens stand for exactly the images of `grids` ([rows, columns] of merged patches), in order.
pub(super) fn prompt_positions(tokens: &[u32], image_token: u32, grids: &[[usize; 2]]) -> Option<Vec<[usize; 3]>> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut grids = grids.iter();
    let (mut pos, mut i) = (0, 0);
    while i < tokens.len() {
        if tokens[i] == image_token {
            let &[rows, cols] = grids.next()?;
            let n = rows * cols;
            if tokens.get(i..i + n)?.iter().any(|&t| t != image_token) {
                return None;
            }
            out.extend((0..n).map(|k| [pos, pos + k / cols, pos + k % cols]));
            pos += rows.max(cols);
            i += n;
        } else {
            out.push([pos; 3]);
            pos += 1;
            i += 1;
        }
    }
    grids.next().is_none().then_some(out)
}

/// Strided access to one head-major operand of an attention call.
#[derive(Clone, Copy)]
pub(super) struct Operand<'a> {
    pub data: &'a [f32],
    pub stride: usize,
    pub offset: usize,
}

impl Operand<'_> {
    fn head(&self, row: usize, head: usize, dim: usize) -> &[f32] {
        &self.data[row * self.stride + self.offset + head * dim..][..dim]
    }

    fn rows(&self) -> usize {
        self.data.len() / self.stride
    }
}

/// Softmax attention [queries, heads * dim] with grouped keys and values. `allow(i, j)` masks
/// key j for query i; a query with no allowed key returns zeros.
pub(super) fn attention(
    q: Operand<'_>,
    k: Operand<'_>,
    v: Operand<'_>,
    (heads, kv_heads, dim): (usize, usize, usize),
    allow: impl Fn(usize, usize) -> bool + Sync,
) -> Vec<f32> {
    let rows = q.rows();
    let keys = k.rows();
    let group = heads / kv_heads;
    let scale = (dim as f32).sqrt().recip();
    let mut out = vec![0.0f32; rows * heads * dim];
    out.par_chunks_exact_mut(heads * dim).enumerate().for_each(|(i, row)| {
        let mut scores = vec![0.0f32; keys];
        for h in 0..heads {
            let qh = q.head(i, h, dim);
            let kvh = h / group;
            let mut max = f32::NEG_INFINITY;
            let mut allowed = false;
            for (j, s) in scores.iter_mut().enumerate() {
                if !allow(i, j) {
                    *s = f32::NEG_INFINITY;
                    continue;
                }
                allowed = true;
                *s = dot(qh, k.head(j, kvh, dim)) * scale;
                // An overflowed score is an error, not a masked key; `f32::max` would drop a NaN.
                if !s.is_finite() {
                    max = f32::NAN;
                } else if *s > max {
                    max = *s;
                }
            }
            if !allowed {
                continue;
            }
            let mut sum = 0.0f32;
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                sum += *s;
            }
            let dst = &mut row[h * dim..][..dim];
            for (j, &p) in scores.iter().enumerate() {
                if p != 0.0 {
                    let w = p / sum;
                    for (d, &x) in dst.iter_mut().zip(v.head(j, kvh, dim)) {
                        *d += w * x;
                    }
                }
            }
        }
    });
    out
}

/// `1 / sqrt(x)`, or NaN when `x` overflowed: a gain of 0 would turn a broken row into ordinary
/// numbers.
fn norm_gain(x: f32) -> f32 {
    let gain = x.sqrt().recip();
    if gain > 0.0 && gain.is_finite() { gain } else { f32::NAN }
}

/// Layer norm of each `width` row with optional affine parameters.
pub(super) fn layer_norm(x: &mut [f32], width: usize, affine: Option<(&[f32], &[f32])>, eps: f32) {
    x.par_chunks_exact_mut(width).for_each(|row| {
        let n = row.len() as f32;
        let mean = row.iter().sum::<f32>() / n;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let gain = norm_gain(var + eps);
        match affine {
            Some((w, b)) => {
                for ((v, &w), &b) in row.iter_mut().zip(w).zip(b) {
                    *v = (*v - mean) * gain * w + b;
                }
            }
            None => row.iter_mut().for_each(|v| *v = (*v - mean) * gain),
        }
    });
}

/// RMS norm of one row with a weight.
pub(super) fn rms_row(row: &mut [f32], weight: &[f32], eps: f32) {
    let ms = row.iter().map(|&v| v * v).sum::<f32>() / row.len() as f32;
    let gain = norm_gain(ms + eps);
    for (v, &w) in row.iter_mut().zip(weight) {
        *v = w * (*v * gain);
    }
}

/// RMS norm of each `width` row with a weight.
pub(super) fn rms_norm(x: &mut [f32], width: usize, weight: &[f32], eps: f32) {
    x.par_chunks_exact_mut(width).for_each(|row| rms_row(row, weight, eps));
}

/// `erf` from its Maclaurin series below 3 and its continued fraction above, in FP64.
pub(super) fn erf(x: f64) -> f64 {
    let z = x.abs();
    let value = if z < 3.0 {
        let (mut term, mut sum) = (z, z);
        for n in 1..200 {
            term *= -z * z / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        let mut f = z;
        for n in (1..=100).rev() {
            f = z + (n as f64 / 2.0) / f;
        }
        1.0 - (-z * z).exp() / (std::f64::consts::PI.sqrt() * f)
    };
    value.copysign(x)
}

/// GELU with the exact error function (`torch.nn.GELU()`).
pub(super) fn gelu_erf(x: f32) -> f32 {
    (0.5 * f64::from(x) * (1.0 + erf(f64::from(x) * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// diffusers `Timesteps(channels, flip_sin_to_cos=True, downscale_freq_shift=1)` of one time.
pub(super) fn timestep_features(time: f32, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let ln = 10000f32.ln();
    let angles: Vec<f32> = (0..half).map(|i| time * (-ln * i as f32 / (half as f32 - 1.0)).exp()).collect();
    angles.iter().map(|a| a.cos()).chain(angles.iter().map(|a| a.sin())).collect()
}

/// GR00T's action-time encoding: `width / 2` sines then cosines of `time * 10000^(-i / half)`.
pub(super) fn action_time(time: f32, width: usize) -> Vec<f32> {
    let half = width / 2;
    let ln = 10000f32.ln() / half as f32;
    let angles: Vec<f32> = (0..half).map(|i| time * (-(i as f32) * ln).exp()).collect();
    angles.iter().map(|a| a.sin()).chain(angles.iter().map(|a| a.cos())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(data: &[f32]) -> Operand<'_> {
        Operand { data, stride: 2, offset: 0 }
    }

    #[test]
    fn erf_matches_reference_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.5, 0.999_593_047_982_555),
            (3.5, 0.999_999_256_901_627_7),
            (-1.0, -0.842_700_792_949_714_9),
        ] {
            assert!((erf(x) - want).abs() < 1e-9, "erf({x}) = {} vs {want}", erf(x));
        }
    }

    #[test]
    fn patch_order_and_positions_follow_merge_blocks() {
        let pos = patch_positions([4, 4], 2);
        assert_eq!(&pos[..6], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)]);
        // 8x8 image, patch 2, merge 2, temporal 2: patch 1 is row 0, column 1
        let px: Vec<f32> = (0..3 * 64).map(|i| i as f32).collect();
        let rows = patchify(&px, [8, 8], 2, 2, 2);
        let p1 = &rows[24..48];
        assert_eq!(&p1[..4], &[2.0, 3.0, 10.0, 11.0]);
        assert_eq!(&p1[4..8], &[2.0, 3.0, 10.0, 11.0]);
        assert_eq!(p1[8], 66.0);
    }

    #[test]
    fn resampling_keeps_corners_and_prompt_positions_follow_the_grid() {
        let table: Vec<f32> = (0..9).map(|i| i as f32).collect();
        let out = resample_positions(&table, 3, 1, [4, 4], 2);
        let pos = patch_positions([4, 4], 2);
        let at = |r, c| out[pos.iter().position(|&p| p == (r, c)).unwrap()];
        assert_eq!((at(0, 0), at(0, 3), at(3, 0), at(3, 3)), (0.0, 2.0, 6.0, 8.0));
        assert!((at(0, 1) - 2.0 / 3.0).abs() < 1e-6);
        let p = prompt_positions(&[5, 9, 9, 9, 9, 6], 9, &[[2, 2]]).unwrap();
        assert_eq!(p, vec![[0; 3], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3; 3]]);
    }

    #[test]
    fn wide_images_keep_their_rows_and_columns() {
        assert_eq!(patch_positions([2, 4], 2)[4..], [(0, 2), (0, 3), (1, 2), (1, 3)]);
        // 4x8 image, patch 2: patch 6 is row 1, column 2, so pixel (2, 4)
        let px: Vec<f32> = (0..3 * 32).map(|i| i as f32).collect();
        assert_eq!(patchify(&px, [4, 8], 2, 2, 1)[6 * 12..][..5], [20.0, 21.0, 28.0, 29.0, 52.0]);
        let table: Vec<f32> = (0..9).map(|i| i as f32).collect();
        let out = resample_positions(&table, 3, 1, [2, 4], 2);
        assert_eq!((out[0], out[5], out[2], out[7]), (0.0, 2.0, 6.0, 8.0));
    }

    #[test]
    fn prompt_positions_restart_after_the_longer_side_of_each_image() {
        // two 1x3 images with text around them, then two images without text between
        let p = prompt_positions(&[5, 9, 9, 9, 6, 9, 9, 9, 7], 9, &[[1, 3], [1, 3]]).unwrap();
        assert_eq!(p[1..5], [[1, 1, 1], [1, 1, 2], [1, 1, 3], [4; 3]]);
        assert_eq!(p[5..], [[5, 5, 5], [5, 5, 6], [5, 5, 7], [8; 3]]);
        let p = prompt_positions(&[9, 9, 9], 9, &[[2, 1], [1, 1]]).unwrap();
        assert_eq!(p, [[0, 0, 0], [0, 1, 0], [2, 2, 2]]);
        for (tokens, grids) in
            [(&[9, 9][..], &[[1, 3]][..]), (&[9, 5, 9], &[[1, 2]]), (&[9, 9], &[[1, 1]]), (&[9], &[[1, 1], [1, 1]])]
        {
            assert!(prompt_positions(tokens, 9, grids).is_none(), "{tokens:?} {grids:?}");
        }
    }

    #[test]
    fn masked_attention_matches_a_scalar_softmax() {
        let q = [1.0, 0.0, 0.5, 0.5];
        let k = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let out = attention(op(&q), op(&k), op(&v), (1, 1, 2), |_, j| j != 1);
        let s = 2f32.sqrt().recip();
        assert!((out[0] - 3.0).abs() < 1e-6 && (out[1] - 4.0).abs() < 1e-6, "{out:?}");
        let (a, b) = ((0.5 * s).exp(), s.exp());
        assert!((out[2] - (a + 5.0 * b) / (a + b)).abs() < 1e-6, "{out:?}");
        for at in [0, 3] {
            let mut bad = q;
            bad[at] = f32::NAN;
            let out = attention(op(&bad), op(&k), op(&v), (1, 1, 2), |_, j| j != 1);
            assert!(out[at / 2 * 2..][..2].iter().all(|v| v.is_nan()), "a NaN query must not give {out:?}");
        }
    }

    #[test]
    fn overflow_in_norms_and_scores_becomes_nan() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -1e30] {
            let mut row = [1.0, bad, -2.0, 0.5];
            layer_norm(&mut row, 4, None, 1e-6);
            assert!(row.iter().any(|v| v.is_nan()), "layer norm of {bad}: {row:?}");
            let mut row = [1.0, bad, -2.0, 0.5];
            rms_row(&mut row, &[1.0; 4], 1e-6);
            assert!(row.iter().any(|v| v.is_nan()), "RMS norm of {bad}: {row:?}");
        }
        let (k, v) = ([1e30, 0.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]);
        for q in [[1e30, 0.0], [-1e30, 0.0]] {
            let out = attention(op(&q), op(&k), op(&v), (1, 1, 2), |_, _| true);
            assert!(out.iter().all(|v| v.is_nan()), "{q:?}: {out:?}");
        }
        // a query without an allowed key still returns zeros
        assert_eq!(attention(op(&[1.0, 0.0]), op(&k), op(&v), (1, 1, 2), |_, _| false), [0.0; 2]);
    }
}
