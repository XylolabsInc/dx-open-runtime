// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::Image;
use super::attention::{self, KEY_LANES, KeyTile};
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
    let (mean, gain) = layer_norm_stats(row, eps);
    for ((x, w), b) in row.iter_mut().zip(weight).zip(bias) {
        *x = ((*x - mean) * gain) * w + b;
    }
}

pub(super) fn layer_norm_into(row: &[f32], out: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let (mean, gain) = layer_norm_stats(row, eps);
    for (((y, x), w), b) in out.iter_mut().zip(row).zip(weight).zip(bias) {
        *y = ((*x - mean) * gain) * w + b;
    }
}

#[inline]
fn layer_norm_stats(row: &[f32], eps: f32) -> (f32, f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let (blocks, tail) = row.as_chunks::<8>();
    let mut squares = 0.0f32;
    for block in blocks {
        for square in block.map(|x| (x - mean) * (x - mean)) {
            squares += square;
        }
    }
    for &x in tail {
        squares += (x - mean) * (x - mean);
    }
    let variance = squares / n;
    let gain = (variance + eps).sqrt().recip();
    // A gain of zero means the FP32 sum overflowed. NaN keeps the row from turning into its bias.
    (mean, if gain > 0.0 { gain } else { f32::NAN })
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

/// Raw RGB resized and packed into flattened CHW patches without host normalization.
/// Interior pixels remain in `[0.0, 255.0]` and padded borders are `0.0`, so the NPU
/// `vision_patch` Step A graph computes `(p * (2.0 / 255.0)) - 1.0` on-device (mapping `0.0`
/// borders to `-1.0`).
pub(super) fn patches_raw(image: &Image, c: &Config) -> Vec<f32> {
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
    let mut result = vec![0.0; grid * grid * patch_width];
    let ys: Vec<_> = (0..height).map(|r| bilinear_axis(r, image.height, height)).collect();
    let xs: Vec<_> = (0..width).map(|r| bilinear_axis(r, image.width, width)).collect();
    result.par_chunks_exact_mut(patch_width).enumerate().for_each(|(i, out)| {
        let (y, x) = (i / grid * patch, i % grid * patch);
        for (dy, py) in (y..y + patch).enumerate() {
            let Some(&(y0, y1, ly)) = py.checked_sub(top).and_then(|r| ys.get(r)) else { continue };
            for (dx, px) in (x..x + patch).enumerate() {
                let Some(&(x0, x1, lx)) = px.checked_sub(left).and_then(|r| xs.get(r)) else { continue };
                let pixel = |y: usize, x: usize, ch: usize| f32::from(image.pixels[(y * image.width + x) * 3 + ch]);
                for ch in 0..3 {
                    let a = pixel(y0, x0, ch) * (1.0 - lx) + pixel(y0, x1, ch) * lx;
                    let b = pixel(y1, x0, ch) * (1.0 - lx) + pixel(y1, x1, ch) * lx;
                    out[(ch * patch + dy) * patch + dx] = a * (1.0 - ly) + b * ly;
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
    packed: Vec<KeyTile>,
    values: Vec<f32>,
    pub(super) rows: usize,
}

impl Kv {
    pub fn new(keys: &[f32], values: &[f32], heads: Heads) -> Self {
        let rows = keys.len() / heads.key_value();
        if rows != 0 && matches!(heads.dim, 64 | 256) {
            Self::pack(keys, values, rows, heads.key_value(), heads)
        } else {
            Self::rows(keys, values, heads)
        }
    }

    fn rows(keys: &[f32], values: &[f32], heads: Heads) -> Self {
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
        Self { keys: transpose(keys), packed: Vec::new(), values: transpose(values), rows }
    }

    fn pack(keys: &[f32], values: &[f32], rows: usize, width: usize, heads: Heads) -> Self {
        let (packed, values) = attention::pack_kv(keys, values, rows, width, heads);
        Self { keys: Vec::new(), packed, values, rows }
    }

    fn head(&self, group: usize, dim: usize, rows: usize) -> (&[f32], &[f32]) {
        let at = group * self.rows * dim;
        (&self.keys[at..at + rows * dim], &self.values[at..at + rows * dim])
    }

    pub(super) fn packed_head(&self, group: usize, dim: usize) -> (&[KeyTile], &[f32]) {
        let tiles = self.rows.div_ceil(KEY_LANES) * dim;
        let values = self.rows * dim;
        (&self.packed[group * tiles..][..tiles], &self.values[group * values..][..values])
    }
}

#[derive(Clone, Copy)]
pub(super) enum Mask {
    Full,
    StateLast,
    Causal,
}

impl Mask {
    pub(super) fn visible(self, row: usize, rows: usize) -> usize {
        match self {
            Self::Full => rows,
            Self::StateLast => rows - usize::from(row + 1 < rows),
            Self::Causal => row + 1,
        }
    }
}

pub(super) fn attend(q: &[f32], heads: Heads, prefix: Option<&Kv>, kv: &Kv, mask: Mask, exact: bool) -> Vec<f32> {
    if kv.packed.is_empty() {
        attend_reference(q, heads, prefix, kv, mask, &Off)
    } else {
        attend_packed(q, heads.query(), heads, prefix, kv, mask, exact, &Off)
    }
}

/// Rotate Q and K in the projection output. Packed attention reads Q at the
/// original row stride and packs K/V directly from the same rows.
pub(super) fn attend_qkv(
    qkv: &mut [f32],
    heads: Heads,
    rope: &[Rope],
    prefix: Option<&Kv>,
    mask: Mask,
    exact: bool,
) -> (Vec<f32>, Kv) {
    let q = heads.query();
    let v = q + heads.key_value();
    let stride = v + heads.key_value();
    for (row, rot) in qkv.chunks_exact_mut(stride).zip(rope) {
        for head in row[..v].chunks_exact_mut(heads.dim) {
            rot.apply(head);
        }
    }
    if !qkv.is_empty() && matches!(heads.dim, 64 | 256) {
        let kv = Kv::pack(&qkv[q..], &qkv[v..], qkv.len() / stride, stride, heads);
        let out = attend_packed(qkv, stride, heads, prefix, &kv, mask, exact, &Off);
        (out, kv)
    } else {
        let (q, k, v) = split_qkv(qkv, heads);
        let kv = Kv::new(&k, &v, heads);
        (attend(&q, heads, prefix, &kv, mask, exact), kv)
    }
}

pub(super) fn attend_vision(qkv: &[f32], heads: Heads, exact: bool, p: &impl Measure) -> Vec<f32> {
    if matches!(heads.dim, 64 | 256) {
        let query = heads.query();
        let values = query + heads.key_value();
        let stride = values + heads.key_value();
        let kv = p.measure(Phase::PackAttention, || {
            Kv::pack(&qkv[query..], &qkv[values..], qkv.len() / stride, stride, heads)
        });
        p.measure(Phase::Attention, || attend_packed(qkv, stride, heads, None, &kv, Mask::Full, exact, p))
    } else {
        let (q, kv) = p.measure(Phase::PackAttention, || {
            let (q, k, v) = split_qkv(qkv, heads);
            (q, Kv::rows(&k, &v, heads))
        });
        p.measure(Phase::Attention, || attend_reference(&q, heads, None, &kv, Mask::Full, p))
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_packed(
    q: &[f32],
    stride: usize,
    heads: Heads,
    prefix: Option<&Kv>,
    kv: &Kv,
    mask: Mask,
    exact: bool,
    p: &impl Measure,
) -> Vec<f32> {
    match heads.dim {
        64 => attention::attend::<64>(q, stride, heads, prefix, kv, mask, exact, p),
        256 => attention::attend::<256>(q, stride, heads, prefix, kv, mask, exact, p),
        _ => unreachable!(),
    }
}

fn attend_reference(q: &[f32], heads: Heads, prefix: Option<&Kv>, kv: &Kv, mask: Mask, p: &impl Measure) -> Vec<f32> {
    let dim = heads.dim;
    let mut result = vec![0.0; q.len()];
    let prefix_rows = prefix.map_or(0, |p| p.rows);
    let scale = (dim as f32).sqrt().recip();
    result.par_chunks_exact_mut(heads.query()).zip(q.par_chunks_exact(heads.query())).enumerate().for_each_init(
        || vec![0.0f32; prefix_rows + kv.rows],
        |scratch, (row, (out, query))| {
            let (mut qk, mut softmax, mut av) = (0, 0, 0);
            let visible = mask.visible(row, kv.rows);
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
                super::vector::softmax(probabilities, true);
                softmax += p.elapsed(start);
                let start = p.start();
                for (&w, v) in probabilities.iter().zip(pv.chunks_exact(dim).chain(sv.chunks_exact(dim))) {
                    axpy(w, v, out);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn bits_equal(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| a.to_bits() == b.to_bits())
    }

    fn check_attention(heads: Heads, rows: usize, cached: usize, keys: usize, mask: Mask) {
        let q = seeded_noise(1, rows * heads.query());
        let k = seeded_noise(2, keys * heads.key_value());
        let v = seeded_noise(3, keys * heads.key_value());
        let pk = seeded_noise(4, cached * heads.key_value());
        let pv = seeded_noise(5, cached * heads.key_value());
        let old = Kv::rows(&k, &v, heads);
        let old_prefix = (cached > 0).then(|| Kv::rows(&pk, &pv, heads));
        let packed = Kv::new(&k, &v, heads);
        let packed_prefix = (cached > 0).then(|| Kv::new(&pk, &pv, heads));
        let pool = |n| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        let compare = |exact| attend(&q, heads, packed_prefix.as_ref(), &packed, mask, exact);
        let eight = pool(8);
        let reference = eight.install(|| attend_reference(&q, heads, old_prefix.as_ref(), &old, mask, &Off));
        let exact = eight.install(|| compare(true));
        assert!(bits_equal(&exact, &reference), "exact blocked attention changed the result");
        let fast = eight.install(|| compare(false));
        assert!(fast.iter().chain(&reference).all(|x| x.is_finite()));
        for n in [1, 4] {
            assert!(bits_equal(&fast, &pool(n).install(|| compare(false))), "different output with {n} threads");
        }
        let max = fast.iter().zip(reference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("attention {}x{}+{}x{}x{} max_abs={max:.9e}", rows, keys, cached, heads.q, heads.dim);
        assert!(max <= 2.0e-6, "max |difference| {max}");
    }

    #[test]
    fn strided_rotary_attention_matches_split_rows_and_cached_suffix() {
        for dim in [8, 64, 256] {
            let h = Heads { q: 4, kv: 2, dim };
            let stride = h.query() + 2 * h.key_value();
            let rope = rope_table(dim, 10_000.0, 26);
            for exact in [false, true] {
                let mut cache = None;
                for (at, n, mask) in [(0, 19, Mask::StateLast), (19, 7, Mask::Causal)] {
                    let mut rows = seeded_noise(n as u64, n * stride);
                    let (mut q, mut k, v) = split_qkv(&rows, h);
                    rotate(&mut q, h.query(), dim, &rope[at..]);
                    rotate(&mut k, h.key_value(), dim, &rope[at..]);
                    let expected = attend(&q, h, cache.as_ref(), &Kv::new(&k, &v, h), mask, exact);
                    let (out, kv) = attend_qkv(&mut rows, h, &rope[at..], cache.as_ref(), mask, exact);
                    assert!(bits_equal(&out, &expected));
                    let (rq, rk, rv) = split_qkv(&rows, h);
                    assert!(bits_equal(&rq, &q) && bits_equal(&rk, &k) && bits_equal(&rv, &v));
                    cache = Some(kv);
                }
            }
        }
    }

    #[test]
    fn blocked_attention_preserves_masks_and_grouped_keys() {
        let h = Heads { q: 6, kv: 3, dim: 64 };
        check_attention(h, 29, 0, 29, Mask::StateLast);
        check_attention(h, 13, 0, 97, Mask::Full);
        check_attention(h, 13, 71, 13, Mask::Causal);
        check_attention(Heads { dim: 256, ..h }, 23, 65, 23, Mask::Full);
    }

    #[test]
    fn non_finite_scores_poison_vision_and_packed_attention_outputs() {
        // Test both reference (dim=8, e.g. Pi05 vision) and packed (dim=64, dim=256) paths.
        for dim in [8, 64, 256] {
            let heads = Heads { q: 2, kv: 2, dim };
            let width = heads.query();
            let stride = 3 * width;
            let rows = 19;
            // (query value, key value) pairs producing -inf (via finite overflow or direct), +inf, and NaN.
            let cases = [
                (1.0e30f32, -1.0e30f32),
                (1.0e30f32, 1.0e30f32),
                (1.0, f32::NEG_INFINITY),
                (1.0, f32::INFINITY),
                (1.0, f32::NAN),
                (f32::NEG_INFINITY, 1.0),
                (f32::INFINITY, 1.0),
                (f32::NAN, 1.0),
            ];
            for (qv, kv_val) in cases {
                for exact in [false, true] {
                    // Key 0 stays finite so peak is finite when key 3 produces -inf.
                    let mut qkv = seeded_noise(3, rows * stride);
                    let row = 5;
                    let key_row = 3;
                    qkv[row * stride + dim] = qv;
                    qkv[key_row * stride + width + dim] = kv_val;
                    // Zero the rest of head 1 in those two rows so the product is exact.
                    qkv[row * stride + dim + 1..row * stride + 2 * dim].fill(0.0);
                    qkv[key_row * stride + width + dim + 1..key_row * stride + width + 2 * dim].fill(0.0);
                    // Zero key 0 on head 1 so score(row, 0) = 0.0 (finite).
                    qkv[width + dim..width + 2 * dim].fill(0.0);

                    let vis = attend_vision(&qkv, heads, exact, &Off);
                    let vis_head = &vis[row * width + dim..row * width + 2 * dim];
                    assert!(
                        vis_head.iter().all(|v| v.is_nan()),
                        "vision dim={dim} q={qv} k={kv_val} exact={exact}: {vis_head:?}"
                    );

                    let (q, k, v) = split_qkv(&qkv, heads);
                    let kv = Kv::new(&k, &v, heads);
                    let packed = attend(&q, heads, None, &kv, Mask::Full, exact);
                    let packed_head = &packed[row * width + dim..row * width + 2 * dim];
                    assert!(
                        packed_head.iter().all(|v| v.is_nan()),
                        "packed dim={dim} q={qv} k={kv_val} exact={exact}: {packed_head:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn finite_vision_attention_matches_scalar_reference() {
        for dim in [8, 64] {
            let heads = Heads { q: 2, kv: 2, dim };
            let width = heads.query();
            let stride = 3 * width;
            let rows = 17;
            let qkv = seeded_noise(19, rows * stride);
            let (q, k, v) = split_qkv(&qkv, heads);
            let kv = Kv::rows(&k, &v, heads);
            let want = attend_reference(&q, heads, None, &kv, Mask::Full, &Off);
            let exact = attend_vision(&qkv, heads, true, &Off);
            assert!(bits_equal(&exact, &want), "vision dim={dim} exact changed");
            let fast = attend_vision(&qkv, heads, false, &Off);
            assert!(fast.iter().all(|x| x.is_finite()));
            let max = fast.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max <= 2.0e-6, "vision dim={dim} fast max_abs={max}");
        }
    }

    #[test]
    #[ignore = "real-shape scalar reference; run in release mode"]
    fn blocked_attention_real_shapes() {
        check_attention(Heads { q: 12, kv: 12, dim: 64 }, 1024, 0, 1024, Mask::Full);
        let h = Heads { q: 15, kv: 5, dim: 64 };
        check_attention(h, 177, 0, 177, Mask::StateLast);
        check_attention(h, 50, 177, 50, Mask::Causal);
        check_attention(h, 50, 0, 177, Mask::Full);
    }

    #[test]
    fn layer_norm_matches_original_fp32_reductions() {
        for n in [7, 73, 768] {
            let mut values = seeded_noise(11, n);
            let (w, b) = (seeded_noise(12, n), seeded_noise(13, n));
            let mean = values.iter().sum::<f32>() / n as f32;
            let var = values.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / n as f32;
            let gain = (var + 1e-6).sqrt().recip();
            let want: Vec<_> =
                values.iter().zip(&w).zip(&b).map(|((&x, &w), &b)| ((x - mean) * gain) * w + b).collect();
            let mut out = vec![0.0; n];
            layer_norm_into(&values, &mut out, &w, &b, 1e-6);
            assert!(bits_equal(&out, &want));
            layer_norm(&mut values, &w, &b, 1e-6);
            assert!(bits_equal(&values, &want));
        }
    }
}
