// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::math::{Kv, Mask};
use super::pack::Heads;
use super::profile::{Measure, Phase};
use crate::kernels::{LANES, axpy};
use rayon::prelude::*;

const QUERIES: usize = 4;
const QUERY_BLOCK: usize = 16;
const KEY_BLOCK: usize = 64;
pub(super) const KEY_LANES: usize = 16;
pub(super) type KeyTile = [f32; KEY_LANES];

pub(super) fn pack_kv(
    keys: &[f32],
    values: &[f32],
    rows: usize,
    width: usize,
    heads: Heads,
) -> (Vec<KeyTile>, Vec<f32>) {
    let dim = heads.dim;
    let tiles = rows.div_ceil(KEY_LANES);
    let mut packed = vec![[0.0; KEY_LANES]; heads.kv * tiles * dim];
    let mut ordered_values = vec![0.0; heads.kv * rows * dim];
    packed.par_chunks_exact_mut(tiles * dim).zip(ordered_values.par_chunks_exact_mut(rows * dim)).enumerate().for_each(
        |(h, (head, out))| {
            for (i, tile) in head.chunks_exact_mut(dim).enumerate() {
                for j in 0..(rows - i * KEY_LANES).min(KEY_LANES) {
                    let at = (i * KEY_LANES + j) * width + h * dim;
                    for (channel, &key) in tile.iter_mut().zip(&keys[at..][..dim]) {
                        channel[j] = key;
                    }
                }
            }
            for (i, dest) in out.chunks_exact_mut(dim).enumerate() {
                dest.copy_from_slice(&values[i * width + h * dim..][..dim]);
            }
        },
    );
    (packed, ordered_values)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attend<const DIM: usize>(
    q: &[f32],
    query_stride: usize,
    heads: Heads,
    prefix: Option<&Kv>,
    kv: &Kv,
    mask: Mask,
    exact: bool,
    profile: &impl Measure,
) -> Vec<f32> {
    let width = heads.query();
    let rows = q.len() / query_stride;
    let blocks = rows.div_ceil(QUERY_BLOCK);
    let prefix_rows = prefix.map_or(0, |p| p.rows);
    // A cache-line pad shifts row starts across cache sets at power-of-two lengths.
    let stride = (prefix_rows + kv.rows).next_multiple_of(KEY_LANES) + KEY_LANES;
    let scale = (DIM as f32).sqrt().recip();
    let mut tiled = vec![[0.0; DIM]; heads.q * blocks * QUERY_BLOCK];
    tiled.par_chunks_exact_mut(QUERY_BLOCK).enumerate().for_each_init(
        || vec![0.0; QUERY_BLOCK * stride],
        |scores, (job, output)| {
            let h = job / blocks;
            let group = h / (heads.q / heads.kv);
            let first = job % blocks * QUERY_BLOCK;
            let count = (rows - first).min(QUERY_BLOCK);
            let visible = |r| mask.visible(first + r, kv.rows);
            let common = visible(0);
            let last = visible(count - 1);
            let queries: [&[f32; DIM]; QUERY_BLOCK] = std::array::from_fn(|r| {
                let at = (first + r.min(count - 1)) * query_stride + h * DIM;
                q[at..][..DIM].try_into().unwrap()
            });

            profile.measure(Phase::Qk, || {
                if let Some(prefix) = prefix {
                    let (keys, _) = prefix.packed_head(group, DIM);
                    score_span(keys, &queries[..count], scores, stride, 0, prefix_rows, scale, exact);
                }
                let (keys, _) = kv.packed_head(group, DIM);
                score_span(keys, &queries[..count], scores, stride, prefix_rows, last, scale, exact);
            });
            profile.measure(Phase::Softmax, || {
                for (r, scores) in scores.chunks_exact_mut(stride).take(count).enumerate() {
                    super::vector::softmax(&mut scores[..prefix_rows + visible(r)], exact);
                }
            });
            profile.measure(Phase::Av, || {
                let output = &mut output[..count];
                if let Some(prefix) = prefix {
                    let (_, values) = prefix.packed_head(group, DIM);
                    apply_span(values, output, scores, stride, 0, prefix_rows);
                }
                let (_, values) = kv.packed_head(group, DIM);
                apply_span(values, output, scores, stride, prefix_rows, common);
                for (r, out) in output.iter_mut().enumerate() {
                    for k in common..visible(r) {
                        axpy(scores[r * stride + prefix_rows + k], &values[k * DIM..][..DIM], out);
                    }
                }
            });
        },
    );
    let mut result = vec![0.0; rows * width];
    result.par_chunks_mut(QUERY_BLOCK * width).enumerate().for_each(|(block, result)| {
        for h in 0..heads.q {
            let at = (h * blocks + block) * QUERY_BLOCK;
            for (row, tile) in result.chunks_exact_mut(width).zip(&tiled[at..at + QUERY_BLOCK]) {
                row[h * DIM..][..DIM].copy_from_slice(tile);
            }
        }
    });
    result
}

#[allow(clippy::too_many_arguments)]
fn score_span<const DIM: usize>(
    keys: &[KeyTile],
    queries: &[&[f32; DIM]],
    scores: &mut [f32],
    stride: usize,
    offset: usize,
    rows: usize,
    scale: f32,
    exact: bool,
) {
    let tiles = rows.div_ceil(KEY_LANES);
    for block in (0..tiles).step_by(KEY_BLOCK / KEY_LANES) {
        let end = (block + KEY_BLOCK / KEY_LANES).min(tiles);
        for (qb, queries) in queries.chunks(QUERIES).enumerate() {
            let query = std::array::from_fn(|r| queries[r.min(queries.len() - 1)]);
            for t in block..end {
                let key = keys[t * DIM..][..DIM].try_into().unwrap();
                let tile = if exact { score_tile_exact(query, key, scale) } else { score_tile(query, key, scale) };
                let start = t * KEY_LANES;
                let live = (rows - start).min(KEY_LANES);
                for (r, logits) in tile.iter().take(queries.len()).enumerate() {
                    let at = (qb * QUERIES + r) * stride + offset + start;
                    scores[at..][..live].copy_from_slice(&logits[..live]);
                }
            }
        }
    }
}

#[inline]
fn score_tile<const DIM: usize>(q: [&[f32; DIM]; QUERIES], k: &[KeyTile; DIM], scale: f32) -> [KeyTile; QUERIES] {
    let mut sums = [[0.0; KEY_LANES]; QUERIES];
    for (i, k) in k.iter().enumerate() {
        for (sum, q) in sums.iter_mut().zip(q) {
            for (sum, &k) in sum.iter_mut().zip(k) {
                *sum = q[i].mul_add(k, *sum);
            }
        }
    }
    sums.map(|row| row.map(|x| x * scale))
}

/// Across keys, each vector lane is a different logit. Within a logit the
/// product, the 16 partial sums and their reduction follow kernels::dot.
#[inline]
fn score_tile_exact<const DIM: usize>(q: [&[f32; DIM]; QUERIES], k: &[KeyTile; DIM], scale: f32) -> [KeyTile; QUERIES] {
    let mut sums = [[0.0; KEY_LANES]; QUERIES];
    for lane in 0..LANES {
        let mut partial = [[0.0; KEY_LANES]; QUERIES];
        for i in (lane..DIM).step_by(LANES) {
            for (r, partial) in partial.iter_mut().enumerate() {
                for (p, &k) in partial.iter_mut().zip(&k[i]) {
                    *p += q[r][i] * k;
                }
            }
        }
        for (sum, partial) in sums.iter_mut().zip(partial) {
            for (v, p) in sum.iter_mut().zip(partial) {
                *v += p;
            }
        }
    }
    sums.map(|row| row.map(|x| x * scale))
}

fn apply_span<const DIM: usize>(
    values: &[f32],
    out: &mut [[f32; DIM]],
    scores: &[f32],
    stride: usize,
    offset: usize,
    rows: usize,
) {
    let values = values.as_chunks::<DIM>().0;
    let (tiles, tail) = out.as_chunks_mut::<QUERIES>();
    for block in (0..rows).step_by(KEY_BLOCK) {
        let end = (block + KEY_BLOCK).min(rows);
        for (q, out) in tiles.iter_mut().enumerate() {
            let from = q * QUERIES * stride + offset + block;
            let p = std::array::from_fn(|r| &scores[from + r * stride..][..end - block]);
            value_tile(&values[block..end], p, out);
        }
    }
    for (r, out) in tail.iter_mut().enumerate() {
        let at = (tiles.len() * QUERIES + r) * stride + offset;
        for (&p, v) in scores[at..][..rows].iter().zip(values) {
            axpy(p, v, out);
        }
    }
}

#[inline]
fn value_tile<const DIM: usize>(values: &[[f32; DIM]], p: [&[f32]; QUERIES], out: &mut [[f32; DIM]; QUERIES]) {
    const CHANNELS: usize = 16;
    for c in (0..DIM).step_by(CHANNELS) {
        let mut accum: [[f32; CHANNELS]; QUERIES] =
            std::array::from_fn(|r| out[r][c..][..CHANNELS].try_into().unwrap());
        for (k, value) in values.iter().enumerate() {
            let v: &[f32; CHANNELS] = value[c..][..CHANNELS].try_into().unwrap();
            for (row, p) in accum.iter_mut().zip(p) {
                for (a, &v) in row.iter_mut().zip(v) {
                    *a = p[k].mul_add(v, *a);
                }
            }
        }
        for (out, row) in out.iter_mut().zip(accum) {
            out[c..][..CHANNELS].copy_from_slice(&row);
        }
    }
}
