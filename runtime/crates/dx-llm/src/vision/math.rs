// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{VisionTiming, measure, zeroed};
use crate::host_simd::{
    rms_fast, rms_in_place_fast, softmax_fast_in_place, softmax_fast_in_place_simd, vision_gemm_6x16, vision_gemm_6x32,
};
use crate::kernels::axpy;
use crate::prefill::each_row;
use crate::{Error, Result};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::time::{Duration, Instant};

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
/// Opt-in switch for fused L2-tiled SIMD vision attention (off by default).
pub(super) const FAST_ATTN_ENV: &str = "DX_VISION_FAST_ATTN";

pub(super) fn attention_path(request: dx_rt::PathSwitch, simd: Option<&'static str>) -> crate::paths::PathReceipt {
    crate::paths::PathReceipt::fast("vision_attn", request, simd.ok_or("simd_unavailable"))
}

/// Bidirectional attention with a scale of 1 over all valid patches, one head after another.
#[derive(Debug)]
pub(super) struct Attention {
    patches: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    fast_attn: bool,
    /// Transposed keys, `[kv head][panel of 16 patches][dim][16]`.
    keys: Vec<[f32; PANEL]>,
    /// Values, `[kv head][panel of 16 channels][patches][16]`.
    values: Vec<[f32; PANEL]>,
    scores: Vec<f32>,
    context: Vec<f32>,
    /// Per-worker tiled score scratch used only when `fast_attn` is enabled.
    scratch: Vec<f32>,
}

#[derive(Clone, Copy)]
struct FastAttnCtx<'a> {
    patches: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    q_width: usize,
    key_panels: usize,
    value_panels: usize,
    worker_rows: usize,
    q: &'a [f32],
    keys: &'a [[f32; PANEL]],
    values: &'a [[f32; PANEL]],
}

impl FastAttnCtx<'_> {
    fn run_stripe(&self, worker: usize, out_stripe: &mut [f32], scores_buf: &mut [f32]) -> (u128, u128, u128) {
        let row_start = worker * self.worker_rows;
        let (mut qk_ns, mut sm_ns, mut pv_ns) = (0u128, 0u128, 0u128);
        for head in 0..self.heads {
            let kv = head / (self.heads / self.kv_heads);
            let head_keys = &self.keys[kv * self.key_panels * self.dim..][..self.key_panels * self.dim];
            let head_values = &self.values[kv * self.value_panels * self.patches..][..self.value_panels * self.patches];
            let head_off = head * self.dim;
            for (block_idx, out_block) in out_stripe.chunks_mut(QUERY_BLOCK * self.q_width).enumerate() {
                let block_row0 = row_start + block_idx * QUERY_BLOCK;
                let block_rows = out_block.len() / self.q_width;
                let q_block = &self.q[block_row0 * self.q_width..(block_row0 + block_rows) * self.q_width];
                let scores = &mut scores_buf[..block_rows * self.patches];

                let t0 = Instant::now();
                qk_block(q_block, self.q_width, head_off, self.dim, head_keys, scores, self.patches);
                let t1 = Instant::now();
                for row in scores.chunks_exact_mut(self.patches) {
                    softmax_fast_in_place_simd(row);
                }
                let t2 = Instant::now();
                pv_block_scatter(scores, self.patches, head_values, self.dim, out_block, self.q_width, head_off);
                let t3 = Instant::now();

                qk_ns += t1.saturating_duration_since(t0).as_nanos();
                sm_ns += t2.saturating_duration_since(t1).as_nanos();
                pv_ns += t3.saturating_duration_since(t2).as_nanos();
            }
        }
        (qk_ns, sm_ns, pv_ns)
    }
}

impl Attention {
    #[cfg(test)]
    pub(super) fn new(patches: usize, heads: usize, dim: usize, kv_width: usize) -> Result<Self> {
        let path = attention_path(dx_rt::PathSwitch::read(FAST_ATTN_ENV), crate::host_simd::simd_level(true));
        Self::with_fast(patches, heads, dim, kv_width, path.mode == "fast")
    }

    pub(super) fn with_fast(
        patches: usize,
        heads: usize,
        dim: usize,
        kv_width: usize,
        fast_attn: bool,
    ) -> Result<Self> {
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
        let (scores, context) =
            if fast_attn { (Vec::new(), Vec::new()) } else { (zeroed(patches, patches)?, zeroed(patches, dim)?) };
        Ok(Self {
            patches,
            heads,
            kv_heads,
            dim,
            fast_attn,
            keys: panels(patches, dim)?,
            values: panels(dim, patches)?,
            scores,
            context,
            scratch: Vec::new(),
        })
    }

    pub(super) fn run(
        &mut self,
        pool: Option<&ThreadPool>,
        inputs: [&[f32]; 3],
        out: &mut [f32],
        timing: &mut VisionTiming,
    ) -> Result<()> {
        if self.fast_attn {
            return self.run_fast(pool, inputs, out, timing);
        }
        let [q, k, v] = inputs;
        let Self { patches, heads, kv_heads, dim, keys, values, scores, context, .. } = self;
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

    /// Fused L2-tiled attention (`DX_VISION_FAST_ATTN=1`): packs K and V concurrently, then runs
    /// QK^T -> softmax -> PV directly into `out` in a single parallel pass per layer using
    /// per-worker `[QUERY_BLOCK][patches]` score tiles and runtime-dispatched AVX-512F/AVX2/NEON
    /// kernels. Preserves the exact evaluation order of [`Attention::run`] bit-for-bit.
    fn run_fast(
        &mut self,
        pool: Option<&ThreadPool>,
        [q, k, v]: [&[f32]; 3],
        out: &mut [f32],
        timing: &mut VisionTiming,
    ) -> Result<()> {
        let (patches, heads, kv_heads, dim) = (self.patches, self.heads, self.kv_heads, self.dim);
        if patches == 0 || heads == 0 || dim == 0 {
            return Ok(());
        }
        let q_width = heads * dim;
        let kv_width = kv_heads * dim;
        let (key_panels, value_panels) = (patches.div_ceil(PANEL), dim.div_ceil(PANEL));

        let pack_start = Instant::now();
        {
            let keys = &mut self.keys;
            let values = &mut self.values;
            match pool {
                Some(pool) => pool.install(|| {
                    rayon::join(
                        || {
                            keys.par_chunks_mut(dim)
                                .enumerate()
                                .for_each(|(i, panel)| pack_key_panel(k, kv_width, patches, dim, key_panels, i, panel))
                        },
                        || {
                            values
                                .par_chunks_mut(patches)
                                .enumerate()
                                .for_each(|(i, panel)| pack_value_panel(v, kv_width, dim, value_panels, i, panel))
                        },
                    );
                }),
                None => {
                    keys.chunks_mut(dim)
                        .enumerate()
                        .for_each(|(i, panel)| pack_key_panel(k, kv_width, patches, dim, key_panels, i, panel));
                    values
                        .chunks_mut(patches)
                        .enumerate()
                        .for_each(|(i, panel)| pack_value_panel(v, kv_width, dim, value_panels, i, panel));
                }
            }
        }
        let pack_elapsed = pack_start.elapsed();
        let pack_half = pack_elapsed / 2;
        timing.qk += pack_half;
        timing.pv += pack_elapsed - pack_half;

        let total_blocks = patches.div_ceil(QUERY_BLOCK);
        let workers = pool.map_or(1, ThreadPool::current_num_threads).min(total_blocks).max(1);
        let blocks_per_worker = total_blocks.div_ceil(workers);
        let worker_rows = blocks_per_worker * QUERY_BLOCK;
        let num_stripes = patches.div_ceil(worker_rows);
        let block_scores = QUERY_BLOCK
            .min(patches)
            .checked_mul(patches)
            .ok_or_else(|| Error::invalid("vision attention scratch overflow"))?;
        let needed =
            num_stripes.checked_mul(block_scores).ok_or_else(|| Error::invalid("vision attention scratch overflow"))?;
        if self.scratch.len() < needed {
            let extra = needed - self.scratch.len();
            self.scratch
                .try_reserve_exact(extra)
                .map_err(|_| Error::runtime(format!("cannot allocate vision attention scratch ({needed} floats)")))?;
            self.scratch.resize(needed, 0.0);
        }

        let ctx = FastAttnCtx {
            patches,
            heads,
            kv_heads,
            dim,
            q_width,
            key_panels,
            value_panels,
            worker_rows,
            q,
            keys: &self.keys,
            values: &self.values,
        };
        let out_active = &mut out[..patches * q_width];
        let scratch_active = &mut self.scratch[..needed];
        let stripe_floats = worker_rows * q_width;

        let fused_start = Instant::now();
        let (qk_ns, sm_ns, pv_ns) = match pool {
            Some(pool) => pool.install(|| {
                out_active
                    .par_chunks_mut(stripe_floats)
                    .zip(scratch_active.par_chunks_mut(block_scores))
                    .enumerate()
                    .map(|(worker, (out_stripe, scores_buf))| ctx.run_stripe(worker, out_stripe, scores_buf))
                    .reduce(|| (0u128, 0u128, 0u128), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
            }),
            None => out_active
                .chunks_mut(stripe_floats)
                .zip(scratch_active.chunks_mut(block_scores))
                .enumerate()
                .map(|(worker, (out_stripe, scores_buf))| ctx.run_stripe(worker, out_stripe, scores_buf))
                .fold((0u128, 0u128, 0u128), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2)),
        };
        let fused_elapsed = fused_start.elapsed();
        let (qk_wall, sm_wall, pv_wall) = split_duration(fused_elapsed, qk_ns, sm_ns, pv_ns);
        timing.qk += qk_wall;
        timing.softmax += sm_wall;
        timing.pv += pv_wall;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn uses_default_buffers(&self) -> bool {
        !self.scores.is_empty() && !self.context.is_empty() && self.scratch.is_empty()
    }

    #[cfg(test)]
    pub(super) fn uses_fast_buffers(&self) -> bool {
        self.scores.is_empty() && self.context.is_empty()
    }
}

/// Transpose one 16-patch key panel with sequential reads over `k` into the L1-resident panel.
fn pack_key_panel(
    k: &[f32],
    kv_width: usize,
    patches: usize,
    dim: usize,
    key_panels: usize,
    i: usize,
    panel: &mut [[f32; PANEL]],
) {
    let (head, first) = (i / key_panels, i % key_panels * PANEL);
    let width = PANEL.min(patches - first);
    for l in 0..width {
        let src = &k[(first + l) * kv_width + head * dim..][..dim];
        for (d, &val) in src.iter().enumerate() {
            panel[d][l] = val;
        }
    }
}

/// Copy one 16-channel value panel from `v`.
fn pack_value_panel(v: &[f32], kv_width: usize, dim: usize, value_panels: usize, i: usize, panel: &mut [[f32; PANEL]]) {
    let (head, first) = (i / value_panels, i % value_panels * PANEL);
    let width = PANEL.min(dim - first);
    for (lanes, row) in panel.iter_mut().zip(v.chunks_exact(kv_width)) {
        lanes[..width].copy_from_slice(&row[head * dim + first..][..width]);
    }
}

/// Split `wall` into three durations summing to `wall` in proportion to `(a, b, c)`.
pub(super) fn split_duration(wall: Duration, a: u128, b: u128, c: u128) -> (Duration, Duration, Duration) {
    let total = a + b + c;
    if total == 0 {
        return (wall, Duration::ZERO, Duration::ZERO);
    }
    let wall_ns = wall.as_nanos();
    let da = Duration::from_nanos(((wall_ns * a) / total).min(u64::MAX as u128) as u64);
    let db = Duration::from_nanos(((wall_ns * b) / total).min(u64::MAX as u128) as u64);
    let dc = wall.saturating_sub(da + db);
    (da, db, dc)
}

/// Panel-pair-outer `Q * K^T` for one query block (`<= QUERY_BLOCK` rows) into L2-hot `scores`.
/// Keeps each 2-panel key strip (`8 KiB` for Gemma-4) resident in L1d across all query steps.
fn qk_block(
    q_block: &[f32],
    q_width: usize,
    head_off: usize,
    dim: usize,
    head_keys: &[[f32; PANEL]],
    scores: &mut [f32],
    patches: usize,
) {
    let key_panels = patches.div_ceil(PANEL);
    let mut p = 0;
    while p + 2 <= key_panels {
        let panel0 = &head_keys[p * dim..(p + 1) * dim];
        let panel1 = &head_keys[(p + 1) * dim..(p + 2) * dim];
        let first0 = p * PANEL;
        let first1 = first0 + PANEL;
        let lanes1 = PANEL.min(patches - first1);
        for (step, out_step) in scores.chunks_mut(STEP * patches).enumerate() {
            let rows = out_step.len() / patches;
            let a: [&[f32]; STEP] = std::array::from_fn(|r| {
                let row = step * STEP + r.min(rows - 1);
                &q_block[row * q_width + head_off..][..dim]
            });
            let (sums0, sums1) = vision_gemm_6x32(a, panel0, panel1);
            for ((row, s0), s1) in out_step.chunks_exact_mut(patches).zip(&sums0).zip(&sums1) {
                row[first0..first0 + PANEL].copy_from_slice(s0);
                row[first1..first1 + lanes1].copy_from_slice(&s1[..lanes1]);
            }
        }
        p += 2;
    }
    if p < key_panels {
        let panel = &head_keys[p * dim..(p + 1) * dim];
        let first = p * PANEL;
        let lanes = PANEL.min(patches - first);
        for (step, out_step) in scores.chunks_mut(STEP * patches).enumerate() {
            let rows = out_step.len() / patches;
            let a: [&[f32]; STEP] = std::array::from_fn(|r| {
                let row = step * STEP + r.min(rows - 1);
                &q_block[row * q_width + head_off..][..dim]
            });
            let sums = vision_gemm_6x16(a, panel);
            for (row, sum) in out_step.chunks_exact_mut(patches).zip(&sums) {
                row[first..first + lanes].copy_from_slice(&sum[..lanes]);
            }
        }
    }
}

/// Panel-pair-outer `P * V` for one query block (`<= QUERY_BLOCK` rows), scattering directly
/// into `out_block[r][head_off .. head_off + dim]` without an intermediate context buffer.
fn pv_block_scatter(
    scores: &[f32],
    patches: usize,
    head_values: &[[f32; PANEL]],
    dim: usize,
    out_block: &mut [f32],
    q_width: usize,
    head_off: usize,
) {
    let value_panels = dim.div_ceil(PANEL);
    let mut p = 0;
    while p + 2 <= value_panels {
        let panel0 = &head_values[p * patches..(p + 1) * patches];
        let panel1 = &head_values[(p + 1) * patches..(p + 2) * patches];
        let first0 = p * PANEL;
        let first1 = first0 + PANEL;
        let lanes1 = PANEL.min(dim - first1);
        for (step, out_step) in out_block.chunks_mut(STEP * q_width).enumerate() {
            let rows = out_step.len() / q_width;
            let a: [&[f32]; STEP] = std::array::from_fn(|r| {
                let row = step * STEP + r.min(rows - 1);
                &scores[row * patches..(row + 1) * patches]
            });
            let (sums0, sums1) = vision_gemm_6x32(a, panel0, panel1);
            for ((row, s0), s1) in out_step.chunks_exact_mut(q_width).zip(&sums0).zip(&sums1) {
                let dst = &mut row[head_off..head_off + dim];
                dst[first0..first0 + PANEL].copy_from_slice(s0);
                dst[first1..first1 + lanes1].copy_from_slice(&s1[..lanes1]);
            }
        }
        p += 2;
    }
    if p < value_panels {
        let panel = &head_values[p * patches..(p + 1) * patches];
        let first = p * PANEL;
        let lanes = PANEL.min(dim - first);
        for (step, out_step) in out_block.chunks_mut(STEP * q_width).enumerate() {
            let rows = out_step.len() / q_width;
            let a: [&[f32]; STEP] = std::array::from_fn(|r| {
                let row = step * STEP + r.min(rows - 1);
                &scores[row * patches..(row + 1) * patches]
            });
            let sums = vision_gemm_6x16(a, panel);
            for (row, sum) in out_step.chunks_exact_mut(q_width).zip(&sums) {
                let dst = &mut row[head_off..head_off + dim];
                dst[first..first + lanes].copy_from_slice(&sum[..lanes]);
            }
        }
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
