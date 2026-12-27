// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Bidirectional Whisper attention with a packed key and value tile per head.

use dx_uapi::whisper_simd::query_lanes::{KEYS, KeyPanel, QueryBlock, ValuePanel};
use dx_uapi::whisper_simd::{DIM, KEY_TILE, QUERY_BLOCK, WhisperSimd};
use rayon::ThreadPool;
use rayon::prelude::*;

struct Head {
    // Within one head, packed keys and values occupy less than 768 KiB.
    keys: Vec<KeyPanel>,
    values: Vec<[ValuePanel; DIM / KEYS]>,
}

impl Head {
    fn pack(&mut self, k: &[f32], v: &[f32], bias: [&[f32]; 2], width: usize, h: usize) {
        let offset = h * DIM;
        let scale = 1.0 / (DIM as f32).sqrt();
        let [bk, bv] = bias.map(|b| b.get(offset..offset + DIM));
        for (r, (k, v)) in k.chunks_exact(width).zip(v.chunks_exact(width)).enumerate() {
            let key = &mut self.keys[r / KEYS];
            let value = &mut self.values[r / KEY_TILE];
            let lane = r % KEY_TILE;
            for (i, (dst, &src)) in key.iter_mut().zip(&k[offset..offset + DIM]).enumerate() {
                dst[r % KEYS] = bk.map_or(src, |b| src + b[i]) * scale;
            }
            for (i, &src) in v[offset..offset + DIM].iter().enumerate() {
                value[i / KEYS][lane][i % KEYS] = bv.map_or(src, |b| src + b[i]);
            }
        }
    }
}

pub(super) struct TiledAttention {
    simd: WhisperSimd,
    heads: Vec<Head>,
    frames: usize,
    width: usize,
    stripe_rows: usize,
}

impl TiledAttention {
    pub(super) fn new(frames: usize, heads: usize, head_dim: usize, pool: Option<&ThreadPool>) -> Option<Self> {
        Self::new_with_simd(frames, heads, head_dim, pool, super::detect_whisper_simd()?)
    }

    pub(super) fn new_with_simd(
        frames: usize,
        heads: usize,
        head_dim: usize,
        pool: Option<&ThreadPool>,
        simd: WhisperSimd,
    ) -> Option<Self> {
        if frames != 1500 || head_dim != DIM || heads == 0 || !heads.is_multiple_of(2) {
            return None;
        }
        let workers = pool.map_or(1, ThreadPool::current_num_threads);
        let stripe_rows = frames.div_ceil(workers).next_multiple_of(16);
        let width = heads * DIM;
        let heads = (0..heads)
            .map(|_| Head {
                keys: vec![[[0.0; KEYS]; DIM]; frames.div_ceil(KEYS)],
                values: vec![[[[0.0; KEYS]; KEY_TILE]; DIM / KEYS]; frames.div_ceil(KEY_TILE)],
            })
            .collect();
        Some(Self { simd, heads, frames, width, stripe_rows })
    }

    pub(super) fn simd(&self) -> WhisperSimd {
        self.simd
    }

    pub(super) fn run(
        &mut self,
        pool: Option<&ThreadPool>,
        [q, k, v]: [&[f32]; 3],
        [bq, bk, bv]: [&[f32]; 3],
        out: &mut [f32],
        rotate: Option<&[f32]>,
    ) {
        let (simd, width, frames) = (self.simd, self.width, self.frames);
        let stride = self.stripe_rows * width;
        let stripe = |heads: &[Head], q: &[f32], out: &mut [f32]| {
            stripe(simd, heads, frames, q, bq, out, rotate);
        };
        if let Some(pool) = pool {
            pool.install(|| {
                self.heads.par_iter_mut().enumerate().for_each(|(h, head)| head.pack(k, v, [bk, bv], width, h));
                q.par_chunks(stride).zip(out.par_chunks_mut(stride)).for_each(|(q, out)| stripe(&self.heads, q, out));
            });
        } else {
            for (h, head) in self.heads.iter_mut().enumerate() {
                head.pack(k, v, [bk, bv], width, h);
            }
            for (q, out) in q.chunks(stride).zip(out.chunks_mut(stride)) {
                stripe(&self.heads, q, out);
            }
        }
    }
}

fn stripe(
    simd: WhisperSimd,
    heads: &[Head],
    frames: usize,
    q: &[f32],
    bias: &[f32],
    out: &mut [f32],
    rotate: Option<&[f32]>,
) {
    let width = heads.len() * DIM;
    let mut block = QueryBlock::default();
    for (i, head) in heads.iter().enumerate() {
        let offset = i * DIM;
        let rotation = rotate.filter(|_| i % 2 == 1).map(|scale| {
            (!scale.is_empty()).then(|| scale[offset - DIM..offset + DIM].try_into().expect("validated output scale"))
        });
        for (q, out) in q.chunks(QUERY_BLOCK * width).zip(out.chunks_mut(QUERY_BLOCK * width)) {
            block.reset(q, width, offset, bias);
            for (tile, (keys, values)) in head.keys.chunks(KEY_TILE / KEYS).zip(&head.values).enumerate() {
                let live = (frames - tile * KEY_TILE).min(KEY_TILE);
                block.visit(simd, keys, values, live);
            }
            block.scatter(out, width, offset, |row| {
                if let Some(scale) = rotation {
                    let pair = (&mut row[offset - DIM..offset + DIM]).try_into().expect("adjacent heads");
                    simd.rotate(pair, scale);
                }
            });
        }
    }
}

#[cfg(test)]
#[path = "tiled_check.rs"]
mod check;
