// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{VisionTiming, measure, zeroed};
use crate::host_simd::{rms_fast, rms_in_place_fast, softmax_fast_in_place};
use crate::kernels::axpy;
use crate::prefill::each_row;
use crate::{Error, Result};
use rayon::ThreadPool;
use rayon::prelude::*;

pub(super) fn norm_into(pool: Option<&ThreadPool>, x: &[f32], weights: &[f32], eps: f32, y: &mut [f32]) -> Result<()> {
    let width = weights.len();
    each_row(pool, y, width, x.len() / width, |r, out| {
        rms_fast(&x[r * width..(r + 1) * width], Some(weights), out, eps);
        Ok(())
    })
}

pub(super) fn norm_in_place(
    pool: Option<&ThreadPool>,
    x: &mut [f32],
    width: usize,
    weights: Option<&[f32]>,
    eps: f32,
) -> Result<()> {
    each_row(pool, x, width, x.len() / width, |_, row| {
        rms_in_place_fast(row, weights, eps);
        Ok(())
    })
}

pub(super) fn rotary(
    pool: Option<&ThreadPool>,
    x: &mut [f32],
    width: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) -> Result<()> {
    each_row(pool, x, width, x.len() / width, |r, row| {
        let c = &cos[r * head_dim..(r + 1) * head_dim];
        let s = &sin[r * head_dim..(r + 1) * head_dim];
        let half = head_dim / 2;
        let quarter = half / 2;
        for head in row.chunks_exact_mut(head_dim) {
            // Each axis rotates its own half of the head.
            for axis in [0, half] {
                for j in axis..axis + quarter {
                    let k = j + quarter;
                    let (u, v) = (head[j], head[k]);
                    head[j] = u * c[j] - v * s[j];
                    head[k] = v * c[k] + u * s[k];
                }
            }
        }
        Ok(())
    })
}

pub(super) fn spatial_pool(
    pool: Option<&ThreadPool>,
    input: &[f32],
    width: usize,
    area: usize,
    members: &[usize],
    output: &mut [f32],
) -> Result<()> {
    let weight = 1.0 / area as f32;
    let root = (width as f32).sqrt();
    each_row(pool, output, width, members.len() / area, |r, out| {
        out.fill(0.0);
        for &i in &members[r * area..(r + 1) * area] {
            axpy(weight, &input[i * width..(i + 1) * width], out);
        }
        for x in out {
            *x *= root;
        }
        Ok(())
    })
}

/// Channels of one packed panel and rows of `a` per step of [`product`].
const PANEL: usize = 16;
const STEP: usize = 6;
/// Queries of one head per task: a multiple of `STEP`.
const QUERY_BLOCK: usize = 48;

/// Bidirectional attention with a scale of 1 over all valid patches, one head after another.
#[derive(Debug)]
pub(super) struct Attention {
    patches: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    /// Transposed keys, `[kv head][panel of 16 patches][dim][16]`.
    keys: Vec<[f32; PANEL]>,
    /// Values, `[kv head][panel of 16 channels][patches][16]`.
    values: Vec<[f32; PANEL]>,
    scores: Vec<f32>,
    context: Vec<f32>,
}

impl Attention {
    pub(super) fn new(patches: usize, heads: usize, dim: usize, kv_width: usize) -> Result<Self> {
        let kv_heads = kv_width / dim;
        let panels = |n: usize, rows: usize| -> Result<Vec<[f32; PANEL]>> {
            let size = kv_heads.checked_mul(n.div_ceil(PANEL)).and_then(|size| size.checked_mul(rows));
            let size = size.ok_or_else(|| Error::invalid("vision attention size overflow"))?;
            let mut data = Vec::new();
            data.try_reserve_exact(size)
                .map_err(|_| Error::runtime(format!("cannot allocate {size} attention panels")))?;
            data.resize(size, [0.0; PANEL]);
            Ok(data)
        };
        Ok(Self {
            patches,
            heads,
            kv_heads,
            dim,
            keys: panels(patches, dim)?,
            values: panels(dim, patches)?,
            scores: zeroed(patches, patches)?,
            context: zeroed(patches, dim)?,
        })
    }

    pub(super) fn run(
        &mut self,
        pool: Option<&ThreadPool>,
        [q, k, v]: [&[f32]; 3],
        out: &mut [f32],
        timing: &mut VisionTiming,
    ) -> Result<()> {
        let Self { patches, heads, kv_heads, dim, keys, values, scores, context } = self;
        let (patches, heads, kv_heads, dim) = (*patches, *heads, *kv_heads, *dim);
        let kv_width = kv_heads * dim;
        let (key_panels, value_panels) = (patches.div_ceil(PANEL), dim.div_ceil(PANEL));
        measure(&mut timing.qk, || {
            each_chunk(pool, keys, dim, |i, panel| {
                let (head, first) = (i / key_panels, i % key_panels * PANEL);
                for (d, lanes) in panel.iter_mut().enumerate() {
                    for (l, to) in lanes.iter_mut().enumerate().take(patches - first) {
                        *to = k[(first + l) * kv_width + head * dim + d];
                    }
                }
            });
        });
        measure(&mut timing.pv, || {
            each_chunk(pool, values, patches, |i, panel| {
                let (head, first) = (i / value_panels, i % value_panels * PANEL);
                let width = PANEL.min(dim - first);
                for (lanes, row) in panel.iter_mut().zip(v.chunks_exact(kv_width)) {
                    lanes[..width].copy_from_slice(&row[head * dim + first..][..width]);
                }
            });
        });
        for head in 0..heads {
            let kv = head / (heads / kv_heads);
            let keys = &keys[kv * key_panels * dim..][..key_panels * dim];
            let values = &values[kv * value_panels * patches..][..value_panels * patches];
            measure(&mut timing.qk, || {
                each_chunk(pool, scores, QUERY_BLOCK * patches, |block, scores| {
                    let query = |r: usize| &q[(block * QUERY_BLOCK + r) * heads * dim + head * dim..][..dim];
                    product(query, keys, dim, scores, patches);
                });
            });
            measure(&mut timing.softmax, || {
                each_row(pool, scores, patches, patches, |_, row| {
                    softmax_fast_in_place(row);
                    Ok(())
                })
            })?;
            let scores = &*scores;
            measure(&mut timing.pv, || {
                each_chunk(pool, context, QUERY_BLOCK * dim, |block, context| {
                    let probs = |r: usize| &scores[(block * QUERY_BLOCK + r) * patches..][..patches];
                    product(probs, values, patches, context, dim);
                });
                each_row(pool, out, heads * dim, patches, |r, row| {
                    row[head * dim..][..dim].copy_from_slice(&context[r * dim..][..dim]);
                    Ok(())
                })
            })?;
        }
        Ok(())
    }
}

/// Run `f(index, chunk)` over chunks of `size`, on `pool` when given.
fn each_chunk<T: Send>(pool: Option<&ThreadPool>, data: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    match pool {
        Some(pool) => pool.install(|| data.par_chunks_mut(size).enumerate().for_each(|(i, chunk)| f(i, chunk))),
        None => data.chunks_mut(size).enumerate().for_each(|(i, chunk)| f(i, chunk)),
    }
}

/// `out[r][c] = sum over i of a(r)[i] * b[c / 16][i][c % 16]` for rows of `width` channels. `b` holds panels of `inner`
/// rows. Every sum runs over `i` in order, so the result does not depend on the block or thread count.
fn product<'a>(a: impl Fn(usize) -> &'a [f32], b: &[[f32; PANEL]], inner: usize, out: &mut [f32], width: usize) {
    for (step, out) in out.chunks_mut(STEP * width).enumerate() {
        let rows = out.len() / width;
        // a short last step repeats its last row and drops the copies
        let a: [&[f32]; STEP] = std::array::from_fn(|r| a(step * STEP + r.min(rows - 1)));
        for (p, panel) in b.chunks_exact(inner).enumerate() {
            let sums = kernel(a, panel);
            let first = p * PANEL;
            let lanes = PANEL.min(width - first);
            for (row, sum) in out.chunks_exact_mut(width).zip(&sums) {
                row[first..first + lanes].copy_from_slice(&sum[..lanes]);
            }
        }
    }
}

/// Six rows of `a` against one panel. The sums are separate locals so that they stay in registers.
#[inline]
fn kernel(a: [&[f32]; STEP], panel: &[[f32; PANEL]]) -> [[f32; PANEL]; STEP] {
    #[inline(always)]
    fn add(sum: &mut [f32; PANEL], x: f32, lanes: &[f32; PANEL]) {
        for l in 0..PANEL {
            sum[l] = x.mul_add(lanes[l], sum[l]);
        }
    }
    let n = panel.len();
    let [a0, a1, a2, a3, a4, a5] = a.map(|row| &row[..n]);
    let zero = [0.0f32; PANEL];
    let (mut s0, mut s1, mut s2, mut s3, mut s4, mut s5) = (zero, zero, zero, zero, zero, zero);
    for i in 0..n {
        let lanes = &panel[i];
        add(&mut s0, a0[i], lanes);
        add(&mut s1, a1[i], lanes);
        add(&mut s2, a2[i], lanes);
        add(&mut s3, a3[i], lanes);
        add(&mut s4, a4[i], lanes);
        add(&mut s5, a5[i], lanes);
    }
    [s0, s1, s2, s3, s4, s5]
}
