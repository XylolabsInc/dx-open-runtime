// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)

use super::Image;
use super::pack::{Config, Heads, Model};
use super::profile::{Measure, Off, Phase};
use crate::kernels::{axpy, dot};
use crate::sample::Mt19937_64;
use crate::vlm::math::Rope;
use crate::{Result, Timing, ms};
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::time::Instant;

/// Normal pairs from the high 53 bits of two MT19937-64 outputs via Box-Muller.
pub fn seeded_noise(seed: u64, count: usize) -> Vec<f32> {
    let mut rng = Mt19937_64::new(seed);
    let inv = 1.0 / (1u64 << 53) as f64;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count.div_ceil(2) {
        let u = ((rng.next_u64() >> 11) + 1) as f64 * inv;
        let v = (rng.next_u64() >> 11) as f64 * inv;
        let radius = (-2.0 * u.ln()).sqrt();
        let (sin, cos) = (TAU * v).sin_cos();
        out.push((radius * cos) as f32);
        if out.len() < count {
            out.push((radius * sin) as f32);
        }
    }
    out
}

pub(super) fn time_embedding(time: f32, width: usize, min_period: f64, max_period: f64) -> Vec<f32> {
    let half = width / 2;
    let mut result = vec![0.0; width];
    let (lo, hi) = result.split_at_mut(half);
    for (i, (s, c)) in lo.iter_mut().zip(hi).enumerate() {
        let fraction = i as f64 / (half.saturating_sub(1).max(1) as f64);
        let period = min_period * (max_period / min_period).powf(fraction);
        let (sin, cos) = (f64::from(time) * (TAU / period)).sin_cos();
        (*s, *c) = (sin as f32, cos as f32);
    }
    result
}

pub(super) fn euler(
    x: &mut [f32],
    steps: usize,
    mut velocity: impl FnMut(f32, &[f32], &mut Timing) -> Result<Vec<f32>>,
    mut on_step: impl FnMut(usize, Timing),
) -> Result<()> {
    let dt = -1.0 / steps as f64;
    for i in 0..steps {
        let time = (1.0 + i as f64 * dt) as f32;
        let start = Instant::now();
        let mut timing = Timing::default();
        let v = velocity(time, x, &mut timing)?;
        debug_assert_eq!(x.len(), v.len());
        for (x, v) in x.iter_mut().zip(v) {
            *x += (dt as f32) * v;
        }
        timing.wall = ms(start);
        on_step(i, timing);
    }
    Ok(())
}

pub(super) fn layer_norm(row: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
    let gain = (variance + eps).sqrt().recip();
    for ((x, w), b) in row.iter_mut().zip(weight).zip(bias) {
        *x = ((*x - mean) * gain) * w + b;
    }
}

fn bilinear_axis(output: usize, from: usize, to: usize) -> (usize, usize, f32) {
    let scale = from as f32 / to as f32;
    let index = (scale * (output as f32 + 0.5) - 0.5).max(0.0);
    let first = (index as usize).min(from - 1);
    (first, (first + 1).min(from - 1), index - first as f32)
}

/// Raw RGB to a sequence of flattened CHW patches for the convolution matrix.
pub(super) fn patches(image: &Image, c: &Config) -> Vec<f32> {
    let ratio = (image.height.max(image.width) as f64) / c.image as f64;
    let height = ((image.height as f64 / ratio) as usize).clamp(1, c.image);
    let width = ((image.width as f64 / ratio) as usize).clamp(1, c.image);
    let (top, left) = match c.model {
        Model::SmolVla => (c.image - height, c.image - width),
        Model::Pi05 => ((c.image - height) / 2, (c.image - width) / 2),
    };
    let grid = c.grid();
    let patch = c.patch;
    let patch_width = 3 * patch * patch;
    let mut result = vec![-1.0; grid * grid * patch_width];
    let ys: Vec<_> = (0..height).map(|r| bilinear_axis(r, image.height, height)).collect();
    let xs: Vec<_> = (0..width).map(|r| bilinear_axis(r, image.width, width)).collect();
    result.par_chunks_exact_mut(patch_width).enumerate().for_each(|(i, out)| {
        let (y, x) = (i / grid * patch, i % grid * patch);
        for (dy, py) in (y..y + patch).enumerate() {
            let Some(&(y0, y1, ly)) = py.checked_sub(top).and_then(|r| ys.get(r)) else { continue };
            for (dx, px) in (x..x + patch).enumerate() {
                let Some(&(x0, x1, lx)) = px.checked_sub(left).and_then(|r| xs.get(r)) else { continue };
                let pixel =
                    |y: usize, x: usize, ch: usize| f32::from(image.pixels[(y * image.width + x) * 3 + ch]) / 255.0;
                for ch in 0..3 {
                    let a = pixel(y0, x0, ch) * (1.0 - lx) + pixel(y0, x1, ch) * lx;
                    let b = pixel(y1, x0, ch) * (1.0 - lx) + pixel(y1, x1, ch) * lx;
                    out[(ch * patch + dy) * patch + dx] = (a * (1.0 - ly) + b * ly) * 2.0 - 1.0;
                }
            }
        }
    });
    result
}

pub(super) fn shuffle(x: Vec<f32>, grid: usize, width: usize, factor: usize) -> Vec<f32> {
    if factor == 1 {
        return x;
    }
    let mut y = Vec::with_capacity(x.len());
    for block_y in (0..grid).step_by(factor) {
        for block_x in (0..grid).step_by(factor) {
            for dy in 0..factor {
                let at = ((block_y + dy) * grid + block_x) * width;
                y.extend_from_slice(&x[at..at + factor * width]);
            }
        }
    }
    y
}

pub(super) fn rope_table(head: usize, theta: f32, positions: usize) -> Vec<Rope> {
    let inverse: Vec<_> = (0..head / 2).map(|i| 1.0 / theta.powf(2.0 * i as f32 / head as f32)).collect();
    (0..positions)
        .map(|i| {
            let mut rope = Rope::default();
            rope.set(&inverse, i);
            rope
        })
        .collect()
}

pub(super) fn rotate(x: &mut [f32], width: usize, dim: usize, table: &[Rope]) {
    for (row, rope) in x.chunks_exact_mut(width).zip(table) {
        for head in row.chunks_exact_mut(dim) {
            rope.apply(head);
        }
    }
}

pub(super) fn split_qkv(x: &[f32], heads: Heads) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (q, kv) = (heads.query(), heads.key_value());
    let rows = x.chunks_exact(q + 2 * kv);
    let mut queries = Vec::with_capacity(rows.len() * q);
    let mut keys = Vec::with_capacity(rows.len() * kv);
    let mut values = Vec::with_capacity(keys.capacity());
    for row in rows {
        queries.extend_from_slice(&row[..q]);
        keys.extend_from_slice(&row[q..q + kv]);
        values.extend_from_slice(&row[q + kv..]);
    }
    (queries, keys, values)
}

/// Read-only, head-major K/V. Prefix and suffix may be read as separate spans.
#[derive(Debug)]
pub(super) struct Kv {
    keys: Vec<f32>,
    values: Vec<f32>,
    rows: usize,
}

impl Kv {
    pub fn new(keys: &[f32], values: &[f32], heads: Heads) -> Self {
        let rows = keys.len() / heads.key_value();
        let transpose = |x: &[f32]| {
            let mut out = Vec::with_capacity(x.len());
            for h in 0..heads.kv {
                let at = h * heads.dim;
                for row in x.chunks_exact(heads.key_value()) {
                    out.extend_from_slice(&row[at..at + heads.dim]);
                }
            }
            out
        };
        Self { keys: transpose(keys), values: transpose(values), rows }
    }

    fn head(&self, group: usize, dim: usize, rows: usize) -> (&[f32], &[f32]) {
        let at = group * self.rows * dim;
        (&self.keys[at..at + rows * dim], &self.values[at..at + rows * dim])
    }
}

#[derive(Clone, Copy)]
pub(super) enum Mask {
    Full,
    StateLast,
    Causal,
}

pub(super) fn attend(q: &[f32], heads: Heads, prefix: Option<&Kv>, kv: &Kv, mask: Mask) -> Vec<f32> {
    attend_with(q, heads, prefix, kv, mask, &Off)
}

pub(super) fn attend_with(
    q: &[f32],
    heads: Heads,
    prefix: Option<&Kv>,
    kv: &Kv,
    mask: Mask,
    p: &impl Measure,
) -> Vec<f32> {
    let dim = heads.dim;
    let mut result = vec![0.0; q.len()];
    let prefix_rows = prefix.map_or(0, |p| p.rows);
    let scale = (dim as f32).sqrt().recip();
    result.par_chunks_exact_mut(heads.query()).zip(q.par_chunks_exact(heads.query())).enumerate().for_each_init(
        || vec![0.0f32; prefix_rows + kv.rows],
        |scratch, (row, (out, query))| {
            let (mut qk, mut softmax, mut av) = (0, 0, 0);
            let visible = match mask {
                Mask::Full => kv.rows,
                Mask::StateLast => kv.rows - usize::from(row + 1 < kv.rows),
                Mask::Causal => row + 1,
            };
            let probabilities = &mut scratch[..prefix_rows + visible];
            for (h, (out, q)) in out.chunks_exact_mut(dim).zip(query.chunks_exact(dim)).enumerate() {
                let group = h / (heads.q / heads.kv);
                let (pk, pv) = prefix.map_or((&[][..], &[][..]), |p| p.head(group, dim, prefix_rows));
                let (sk, sv) = kv.head(group, dim, visible);
                let start = p.start();
                for (score, k) in probabilities.iter_mut().zip(pk.chunks_exact(dim).chain(sk.chunks_exact(dim))) {
                    *score = dot(q, k) * scale;
                }
                qk += p.elapsed(start);
                let start = p.start();
                let peak = probabilities.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0f64;
                for p in &mut *probabilities {
                    *p = (*p - peak).exp();
                    total += f64::from(*p);
                }
                let gain = total.recip() as f32;
                softmax += p.elapsed(start);
                let start = p.start();
                for (&p, v) in probabilities.iter().zip(pv.chunks_exact(dim).chain(sv.chunks_exact(dim))) {
                    axpy(p * gain, v, out);
                }
                av += p.elapsed(start);
            }
            p.add(Phase::Qk, qk);
            p.add(Phase::Softmax, softmax);
            p.add(Phase::Av, av);
        },
    );
    result
}
