// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{VisionTiming, measure, zeroed};
use crate::Result;
use crate::host_simd::{axpy4_f32, dot_f32_fast, dot4_f32_fast, rms_fast, rms_in_place_fast, softmax_fast_in_place};
use crate::kernels::axpy;
use crate::prefill::each_row;
use rayon::ThreadPool;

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

const QUERY_BLOCK: usize = 32;

#[derive(Debug)]
pub(super) struct Attention {
    patches: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    scores: Vec<f32>,
}

impl Attention {
    pub(super) fn new(patches: usize, heads: usize, dim: usize, kv_width: usize) -> Result<Self> {
        Ok(Self {
            patches,
            heads,
            kv_heads: kv_width / dim,
            dim,
            keys: zeroed(patches, kv_width)?,
            values: zeroed(patches, kv_width)?,
            scores: zeroed(patches.min(QUERY_BLOCK) * heads, patches)?,
        })
    }

    pub(super) fn run(
        &mut self,
        pool: Option<&ThreadPool>,
        [q, k, v]: [&[f32]; 3],
        out: &mut [f32],
        timing: &mut VisionTiming,
    ) -> Result<()> {
        let Self { patches, heads, kv_heads, dim, keys, values, scores } = self;
        let (patches, heads, kv_heads, dim) = (*patches, *heads, *kv_heads, *dim);
        let kv_plane = patches * dim;
        let groups = heads / kv_heads;
        let transpose = |src: &[f32], dst: &mut [f32]| {
            each_row(pool, dst, dim, patches * kv_heads, |i, row| {
                let start = (i % patches * kv_heads + i / patches) * dim;
                row.copy_from_slice(&src[start..start + dim]);
                Ok(())
            })
        };
        measure(&mut timing.qk, || transpose(k, keys))?;
        measure(&mut timing.pv, || transpose(v, values))?;

        // Each block finishes one phase before timing the next phase.
        let block_width = patches.min(QUERY_BLOCK) * heads * dim;
        for (block, out) in out.chunks_mut(block_width).enumerate() {
            let rows = out.len() / dim;
            let scores = &mut scores[..rows * patches];
            let q = &q[block * block_width..];
            measure(&mut timing.qk, || {
                each_row(pool, scores, patches, rows, |i, row| {
                    let head = i % heads / groups;
                    let k = &keys[head * kv_plane..(head + 1) * kv_plane];
                    query_key(&q[i * dim..(i + 1) * dim], k, row);
                    Ok(())
                })
            })?;
            measure(&mut timing.softmax, || {
                each_row(pool, scores, patches, rows, |_, row| {
                    softmax_fast_in_place(row);
                    Ok(())
                })
            })?;
            measure(&mut timing.pv, || {
                each_row(pool, out, dim, rows, |i, row| {
                    let head = i % heads / groups;
                    let v = &values[head * kv_plane..(head + 1) * kv_plane];
                    probs_value(&scores[i * patches..(i + 1) * patches], v, row);
                    Ok(())
                })
            })?;
        }
        Ok(())
    }
}

fn query_key(q: &[f32], keys: &[f32], scores: &mut [f32]) {
    let dim = q.len();
    let (groups, tail) = scores.as_chunks_mut::<4>();
    // Gemma 4 vision attention uses a scale of 1 and attends to every valid patch.
    let mut k = keys.chunks_exact(dim);
    for group in groups {
        let four = std::array::from_fn(|_| k.next().unwrap_or_default());
        *group = dot4_f32_fast(q, four);
    }
    for (score, k) in tail.iter_mut().zip(k) {
        *score = dot_f32_fast(q, k);
    }
}

fn probs_value(scores: &[f32], values: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    let (groups, tail) = scores.as_chunks::<4>();
    let mut v = values.chunks_exact(out.len());
    for &group in groups {
        let four = std::array::from_fn(|_| v.next().unwrap_or_default());
        axpy4_f32(group, four, out);
    }
    for (&prob, v) in tail.iter().zip(v) {
        axpy(prob, v, out);
    }
}
