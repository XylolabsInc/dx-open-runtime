// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Chunkwise and cache-blocked exact Gated DeltaNet mixers for Qwen3.5.

use super::{Layer, Shape, delta_gate, delta_gate_mode, linear_attn, normalize_qk, normalize_qk_mode};
use crate::kernels::{axpy, dot};
use crate::vlm::math::{sigmoid, silu, softplus};
use crate::vlm::prefill::prefault;
use rayon::ThreadPool;
use rayon::prelude::*;

/// Keep each head's lower-triangular solve and value updates in cache.
const TILE: usize = 16;

/// Stack-allocated decay/beta tile length for [`Scratch::run_exact`].
const STEP_TILE: usize = 64;

pub(super) struct Scratch {
    conv: Vec<f32>,
    heads: Vec<f32>,
    updates: Vec<f32>,
}

pub(super) fn transpose_taps(weights: &[f32], k: usize) -> Vec<f32> {
    (0..k).flat_map(|tap| weights.chunks_exact(k).map(move |w| w[tap])).collect()
}

#[inline]
fn silu_fast_range(slice: &mut [f32], global_start: usize, fast_limit: usize) {
    let fast_end = fast_limit.saturating_sub(global_start).min(slice.len());
    for v in &mut slice[..fast_end] {
        *v = *v / (1.0 + crate::kernels::exp_cephes(0.0 - *v));
    }
    for v in &mut slice[fast_end..] {
        *v = *v / (1.0 + (-*v).exp());
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_conv_activation(
    dst: &mut [f32],
    qa: usize,
    key_dim: usize,
    va: usize,
    dk: usize,
    fast: bool,
    aligned8: bool,
    fast_limit: usize,
) {
    if !fast {
        for v in dst.iter_mut() {
            *v = silu(*v);
        }
    } else if aligned8 {
        crate::host_simd::silu_in_place_fast(dst);
    } else {
        let (qk, v) = dst.split_at_mut(2 * dk);
        let (q, k) = qk.split_at_mut(dk);
        silu_fast_range(q, qa, fast_limit);
        silu_fast_range(k, key_dim + qa, fast_limit);
        silu_fast_range(v, va, fast_limit);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn convolve_group_row(
    s: Shape,
    hist: &[f32],
    input: &[f32],
    taps: &[f32],
    conv_w: &[f32],
    stride: usize,
    p0: usize,
    r: usize,
    qa: usize,
    va: usize,
    dst: &mut [f32],
) {
    let cd = s.conv_dim;
    let pos = p0 + r;
    dst.fill(0.0);
    let (qk, v) = dst.split_at_mut(2 * s.dk);
    let (q, k) = qk.split_at_mut(s.dk);
    for t in (pos + 1).saturating_sub(s.k)..=pos {
        let (src, at) = if t < p0 { (hist, t % s.k * cd) } else { (input, (t - p0) * stride) };
        let tap_idx = s.k - 1 - (pos - t);
        if !taps.is_empty() {
            let tap = tap_idx * cd;
            for (d, c) in [(&mut *q, qa), (&mut *k, s.key_dim + qa), (&mut *v, va)] {
                let w = d.len();
                for ((o, &x), &w) in d.iter_mut().zip(&src[at + c..at + c + w]).zip(&taps[tap + c..tap + c + w]) {
                    *o += x * w;
                }
            }
        } else {
            for (d, c) in [(&mut *q, qa), (&mut *k, s.key_dim + qa), (&mut *v, va)] {
                let w = d.len();
                for (j, (o, &x)) in d.iter_mut().zip(&src[at + c..at + c + w]).enumerate() {
                    *o += x * conv_w[(c + j) * s.k + tap_idx];
                }
            }
        }
    }
}

/// Single-token, single-barrier Gated DeltaNet step using unit-stride `conv_taps` and
/// [`crate::host_simd::deltanet_step_f32`]. Produces bit-for-bit identical output, recurrent
/// state, and convolution history to `linear_attn_mode`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_exact_step(
    s: Shape,
    y: &mut Layer,
    input: &[f32],
    conv: &mut [f32],
    core: &mut [f32],
    pos: usize,
    fast: bool,
    pool: Option<&ThreadPool>,
) {
    let (cd, k) = (s.conv_dim, s.k);
    y.hist[pos % k * cd..(pos % k + 1) * cd].copy_from_slice(&input[..cd]);
    let rep = s.hv / s.hk;
    let conv_width = 2 * s.dk + rep * s.dv;
    let state_width = s.dk * s.dv;
    let aligned8 = s.dk.is_multiple_of(8) && s.dv.is_multiple_of(8);
    let fast_limit = (cd / 8) * 8;
    let (hist, taps, conv_w, gnorm, neg_a, dt_bias) =
        (&y.hist, &y.conv_taps, &y.conv_w, &y.gnorm, &y.neg_a, &y.dt_bias);
    let z = &input[cd..cd + s.value_dim];
    let b = &input[cd + s.value_dim..cd + s.value_dim + s.hv];
    let a = &input[cd + s.value_dim + s.hv..cd + s.value_dim + 2 * s.hv];

    let group = |g: usize, dst: &mut [f32], state: &mut [f32], out: &mut [f32]| {
        let qa = g * s.dk;
        let va = 2 * s.key_dim + g * rep * s.dv;
        convolve_group_row(s, hist, input, taps, conv_w, 0, pos, 0, qa, va, dst);
        apply_conv_activation(dst, qa, s.key_dim, va, s.dk, fast, aligned8, fast_limit);
        let (qk, v) = dst.split_at_mut(2 * s.dk);
        let (q, kk) = qk.split_at_mut(s.dk);
        normalize_qk_mode(fast, q, kk, s.dk);
        let (q, kk, v) = (&*q, &*kk, &*v);
        for (h, (st, out_h)) in state.chunks_exact_mut(state_width).zip(out.chunks_exact_mut(s.dv)).enumerate() {
            let hv = g * rep + h;
            let beta = sigmoid(b[hv]);
            let decay = (neg_a[hv] * softplus(a[hv] + dt_bias[hv])).exp();
            let vi = &v[h * s.dv..(h + 1) * s.dv];
            crate::host_simd::deltanet_step_f32(st, q, kk, vi, decay, beta, out_h);
            delta_gate_mode(fast, out_h, gnorm, &z[hv * s.dv..(hv + 1) * s.dv], s.eps);
        }
    };

    let (group_state, group_out) = (rep * state_width, rep * s.dv);
    match pool {
        Some(pool) => pool.install(|| {
            conv[..cd]
                .par_chunks_exact_mut(conv_width)
                .zip(y.state.par_chunks_exact_mut(group_state))
                .zip(core[..s.value_dim].par_chunks_exact_mut(group_out))
                .enumerate()
                .for_each(|(g, ((c, st), o))| group(g, c, st, o));
        }),
        None => {
            for (g, ((c, st), o)) in conv[..cd]
                .chunks_exact_mut(conv_width)
                .zip(y.state.chunks_exact_mut(group_state))
                .zip(core[..s.value_dim].chunks_exact_mut(group_out))
                .enumerate()
            {
                group(g, c, st, o);
            }
        }
    }
}

impl Scratch {
    pub fn new(s: Shape, rows: usize) -> Self {
        Self {
            conv: prefault(rows * s.conv_dim, 0.0),
            heads: prefault(rows * s.value_dim, 0.0),
            updates: prefault(rows.min(TILE) * s.hk * s.dv, 0.0),
        }
    }

    /// Group-outer, L2/L1D-resident exact Gated DeltaNet prompt mixer.
    ///
    /// Runs one rayon dispatch per layer per chunk, keeps each value head's `dk * dv` state
    /// resident in private L2/L1D across all `n` chunk tokens via [`crate::host_simd::deltanet_chunk_f32`],
    /// and matches `linear_attn_mode` bit-for-bit on outputs, recurrent state, and conv history
    /// in both exact and `--fast-math` modes.
    #[allow(clippy::too_many_arguments)]
    pub fn run_exact(
        &mut self,
        s: Shape,
        y: &mut Layer,
        input: &[f32],
        mixed: &mut [f32],
        p0: usize,
        reset_state: bool,
        fast: bool,
        pool: Option<&ThreadPool>,
    ) {
        let cd = s.conv_dim;
        let stride = cd + s.value_dim + 2 * s.hv;
        let n = input.len() / stride;
        if n == 0 {
            return;
        }
        if reset_state {
            y.hist.fill(0.0);
        }
        if n == 1 {
            if reset_state {
                y.state.fill(0.0);
            }
            run_exact_step(s, y, input, &mut self.conv[..cd], mixed, p0, fast, pool);
            return;
        }
        let rep = s.hv / s.hk;
        let conv_width = 2 * s.dk + rep * s.dv;
        let aligned8 = s.dk.is_multiple_of(8) && s.dv.is_multiple_of(8);
        let fast_limit = (cd / 8) * 8;
        let (conv, heads) = (&mut self.conv[..n * cd], &mut self.heads[..n * s.value_dim]);
        let (state_width, head_width) = (s.dk * s.dv, n * s.dv);
        let (taps, conv_w, hist, gnorm, neg_a, dt_bias) =
            (&y.conv_taps, &y.conv_w, &y.hist, &y.gnorm, &y.neg_a, &y.dt_bias);

        let group = |g: usize, conv_g: &mut [f32], state_g: &mut [f32], out_g: &mut [f32]| {
            let qa = g * s.dk;
            let va = 2 * s.key_dim + g * rep * s.dv;
            for (r, dst) in conv_g.chunks_exact_mut(conv_width).enumerate() {
                convolve_group_row(s, hist, input, taps, conv_w, stride, p0, r, qa, va, dst);
                apply_conv_activation(dst, qa, s.key_dim, va, s.dk, fast, aligned8, fast_limit);
                let (qk, _) = dst.split_at_mut(2 * s.dk);
                let (q, kk) = qk.split_at_mut(s.dk);
                normalize_qk_mode(fast, q, kk, s.dk);
            }
            let conv_ro: &[f32] = conv_g;
            for (h, (state, out)) in
                state_g.chunks_exact_mut(state_width).zip(out_g.chunks_exact_mut(head_width)).enumerate()
            {
                if reset_state {
                    state.fill(0.0);
                }
                let hv = g * rep + h;
                let value_off = 2 * s.dk + h * s.dv;
                let mut decays = [0.0f32; STEP_TILE];
                let mut betas = [0.0f32; STEP_TILE];
                for first in (0..n).step_by(STEP_TILE) {
                    let count = (n - first).min(STEP_TILE);
                    for r in 0..count {
                        let at = (first + r) * stride + cd;
                        betas[r] = sigmoid(input[at + s.value_dim + hv]);
                        let a = input[at + s.value_dim + s.hv + hv];
                        decays[r] = (neg_a[hv] * softplus(a + dt_bias[hv])).exp();
                    }
                    let base = first * conv_width;
                    crate::host_simd::deltanet_chunk_f32(
                        state,
                        &conv_ro[base..],
                        &conv_ro[base + s.dk..],
                        &conv_ro[base + value_off..],
                        conv_width,
                        &decays[..count],
                        &betas[..count],
                        &mut out[first * s.dv..(first + count) * s.dv],
                        s.dk,
                        s.dv,
                    );
                }
                for (r, out_r) in out.chunks_exact_mut(s.dv).enumerate() {
                    let at = r * stride + cd;
                    let zv = &input[at + hv * s.dv..at + (hv + 1) * s.dv];
                    delta_gate_mode(fast, out_r, gnorm, zv, s.eps);
                }
            }
        };

        let (group_conv, group_state, group_out) = (n * conv_width, rep * state_width, rep * head_width);
        match pool {
            Some(pool) => pool.install(|| {
                conv.par_chunks_exact_mut(group_conv)
                    .zip(y.state.par_chunks_exact_mut(group_state))
                    .zip(heads.par_chunks_exact_mut(group_out))
                    .enumerate()
                    .for_each(|(g, ((c, st), o))| group(g, c, st, o));
            }),
            None => {
                for (g, ((c, st), o)) in conv
                    .chunks_exact_mut(group_conv)
                    .zip(y.state.chunks_exact_mut(group_state))
                    .zip(heads.chunks_exact_mut(group_out))
                    .enumerate()
                {
                    group(g, c, st, o);
                }
            }
        }
        for r in 0..n {
            for h in 0..s.hv {
                let at = (h * n + r) * s.dv;
                let out_at = (r * s.hv + h) * s.dv;
                mixed[out_at..out_at + s.dv].copy_from_slice(&heads[at..at + s.dv]);
            }
        }
        for r in n.saturating_sub(s.k)..n {
            let slot = (p0 + r) % s.k * cd;
            y.hist[slot..slot + cd].copy_from_slice(&input[r * stride..r * stride + cd]);
        }
    }

    pub fn run(
        &mut self,
        s: Shape,
        y: &mut Layer,
        input: &[f32],
        mixed: &mut [f32],
        p0: usize,
        pool: Option<&ThreadPool>,
    ) {
        let cd = s.conv_dim;
        let stride = cd + s.value_dim + 2 * s.hv;
        let n = input.len() / stride;
        if n == 1 {
            linear_attn(s, y, input, &mut self.conv, mixed, p0, None);
            return;
        }
        let rep = s.hv / s.hk;
        let conv_width = 2 * s.dk + rep * s.dv;
        let (conv, heads) = (&mut self.conv[..n * cd], &mut self.heads[..n * s.value_dim]);
        let deltas = &mut self.updates[..n.min(TILE) * s.hk * s.dv];
        let (state_width, head_width, delta_width) = (s.dk * s.dv, n * s.dv, n.min(TILE) * s.dv);
        let (taps, hist, gnorm, neg_a, dt_bias) = (&y.conv_taps, &y.hist, &y.gnorm, &y.neg_a, &y.dt_bias);

        // One job owns a key head and all its value heads. Convolve q/k once,
        // solve each value head, then leave the private state ready for decode.
        let group = |g: usize, conv: &mut [f32], state: &mut [f32], updates: &mut [f32], out: &mut [f32]| {
            let qa = g * s.dk;
            let va = 2 * s.key_dim + g * rep * s.dv;
            for (r, dst) in conv.chunks_exact_mut(conv_width).enumerate() {
                let pos = p0 + r;
                dst.fill(0.0);
                let (qk, v) = dst.split_at_mut(2 * s.dk);
                let (q, k) = qk.split_at_mut(s.dk);
                for t in (pos + 1).saturating_sub(s.k)..=pos {
                    let (src, at) = if t < p0 { (hist.as_slice(), t % s.k * cd) } else { (input, (t - p0) * stride) };
                    let tap = (s.k - 1 - (pos - t)) * cd;
                    for (d, c) in [(&mut *q, qa), (&mut *k, s.key_dim + qa), (&mut *v, va)] {
                        let w = d.len();
                        for ((o, &x), &w) in d.iter_mut().zip(&src[at + c..at + c + w]).zip(&taps[tap + c..tap + c + w])
                        {
                            *o += x * w;
                        }
                    }
                }
                for value in q.iter_mut().chain(&mut *k).chain(v) {
                    *value = silu(*value);
                }
                normalize_qk(q, k, s.dk);
            }
            for (h, (state, out)) in
                state.chunks_exact_mut(state_width).zip(out.chunks_exact_mut(head_width)).enumerate()
            {
                let hv = g * rep + h;
                let qkv = |r: usize| {
                    let c = &conv[r * conv_width..(r + 1) * conv_width];
                    let value_at = 2 * s.dk + h * s.dv;
                    (&c[..s.dk], &c[s.dk..2 * s.dk], &c[value_at..value_at + s.dv])
                };
                let gates = |r: usize| {
                    let at = r * stride + cd;
                    let z = &input[at + hv * s.dv..at + (hv + 1) * s.dv];
                    let beta = sigmoid(input[at + s.value_dim + hv]);
                    let a = input[at + s.value_dim + s.hv + hv];
                    let decay = (neg_a[hv] * softplus(a + dt_bias[hv])).exp();
                    (beta, decay, z)
                };
                for first in (0..n).step_by(TILE) {
                    let count = (n - first).min(TILE);
                    solve_tile(
                        state,
                        updates,
                        &mut out[first * s.dv..(first + count) * s.dv],
                        p0 + first == 0,
                        gnorm,
                        s.eps,
                        |r| qkv(first + r),
                        |r| gates(first + r),
                    );
                }
            }
        };
        let (conv_width, state_width, head_width) = (n * conv_width, rep * state_width, rep * head_width);
        match pool {
            Some(pool) => pool.install(|| {
                conv.par_chunks_exact_mut(conv_width)
                    .zip(y.state.par_chunks_exact_mut(state_width))
                    .zip(deltas.par_chunks_exact_mut(delta_width))
                    .zip(heads.par_chunks_exact_mut(head_width))
                    .enumerate()
                    .for_each(|(g, (((c, s), u), o))| group(g, c, s, u, o));
            }),
            None => {
                for (g, (((c, s), u), o)) in conv
                    .chunks_exact_mut(conv_width)
                    .zip(y.state.chunks_exact_mut(state_width))
                    .zip(deltas.chunks_exact_mut(delta_width))
                    .zip(heads.chunks_exact_mut(head_width))
                    .enumerate()
                {
                    group(g, c, s, u, o);
                }
            }
        }
        for r in 0..n {
            for h in 0..s.hv {
                let at = (h * n + r) * s.dv;
                let out_at = (r * s.hv + h) * s.dv;
                mixed[out_at..out_at + s.dv].copy_from_slice(&heads[at..at + s.dv]);
            }
        }
        // Preserve the convolution ring as though each active input arrived in turn.
        for r in n.saturating_sub(s.k)..n {
            let slot = (p0 + r) % s.k * cd;
            y.hist[slot..slot + cd].copy_from_slice(&input[r * stride..r * stride + cd]);
        }
    }
}

/// For this tile, S_r = prefix_r S_in + sum_j since_r[j] k_j u_j^T.
/// Substitute in u_r = beta_r (v_r - k_r^T decay_r S_(r-1)) to obtain a unit
/// lower-triangular solve. It keeps the order of earlier updates fixed.
#[allow(clippy::too_many_arguments)]
fn solve_tile<'a>(
    state: &mut [f32],
    deltas: &mut [f32],
    out: &mut [f32],
    empty: bool,
    gnorm: &[f32],
    eps: f32,
    qkv: impl Fn(usize) -> (&'a [f32], &'a [f32], &'a [f32]),
    gates: impl Fn(usize) -> (f32, f32, &'a [f32]),
) {
    let dv = gnorm.len();
    let count = out.len() / dv;
    let mut decays = [0.0; TILE];
    let mut since = [0.0; TILE];
    let mut prefix = 1.0;
    let mut prior_keys = [&[][..]; TILE];
    for (r, o) in out.chunks_exact_mut(dv).enumerate() {
        let (q, k, v) = qkv(r);
        prior_keys[r] = k;
        let (beta, decay, z) = gates(r);
        decays[r] = decay;
        prefix *= decay;
        // since[j] = product of decays j+1 ..= r. Direct products also
        // work when a decay rounds to zero.
        since[r] = 1.0;
        for j in (0..r).rev() {
            since[j] = since[j + 1] * decays[j + 1];
        }

        let (prior, next) = deltas.split_at_mut(r * dv);
        let u = &mut next[..dv];
        u.fill(0.0);
        o.fill(0.0);
        if !empty {
            for ((row, &kr), &qr) in state.chunks_exact(dv).zip(k).zip(q) {
                for ((u, o), &s) in u.iter_mut().zip(o.iter_mut()).zip(row) {
                    *u = kr.mul_add(s, *u);
                    *o = qr.mul_add(s, *o);
                }
            }
            for (u, o) in u.iter_mut().zip(o.iter_mut()) {
                *u *= prefix;
                *o *= prefix;
            }
        }
        for (j, update) in prior.chunks_exact(dv).enumerate() {
            let kj = prior_keys[j];
            axpy(since[j] * dot(k, kj), update, u);
            axpy(since[j] * dot(q, kj), update, o);
        }
        for (u, &v) in u.iter_mut().zip(v) {
            *u = (v - *u) * beta;
        }
        axpy(dot(q, k), u, o);
        delta_gate(o, gnorm, z, eps);
    }

    // Apply the whole tile to the carried state once, in update order.
    for (c, row) in state.chunks_exact_mut(dv).enumerate() {
        row.iter_mut().for_each(|v| *v *= prefix);
        for (j, update) in deltas[..count * dv].chunks_exact(dv).enumerate() {
            axpy(prior_keys[j][c] * since[j], update, row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::linear_attn_mode;
    use super::*;

    fn random(seed: u32, n: usize) -> Vec<f32> {
        let mut seed = seed;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn chunked_deltanet_matches_recurrent_outputs_and_state() {
        let pool = crate::pool(3).unwrap();
        for (hk, hv, dk, dv, k) in [(2, 4, 17, 13, 4), (3, 3, 64, 64, 3), (2, 2, 128, 128, 1)] {
            let (key_dim, value_dim) = (hk * dk, hv * dv);
            let conv_dim = 2 * key_dim + value_dim;
            let s =
                Shape { h: 0, kv: 0, hd: 0, hk, hv, dk, dv, k, conv_dim, key_dim, value_dim, eps: 1e-6, context: 256 };
            let stride = conv_dim + value_dim + 2 * hv;
            let conv_w = random(73, k * conv_dim);
            let layer = || Layer {
                full: false,
                in_norm: vec![],
                post_norm: vec![],
                conv_w: conv_w.clone(),
                conv_taps: transpose_taps(&conv_w, k),
                dt_bias: random(12, hv),
                neg_a: (0..hv).map(|i| [-0.005, -1.4, -190.0, 0.0][i % 4]).collect(),
                gnorm: random(17, dv),
                q_norm: vec![],
                k_norm: vec![],
                g_in: 0,
                g_out: 0,
                g_gu: 0,
                g_down: 0,
                g_ffn: None,
                state: vec![0.0; hv * dk * dv],
                hist: vec![0.0; k * conv_dim],
                k: vec![],
                v: vec![],
            };
            let (mut reference, mut serial, mut parallel) = (layer(), layer(), layer());
            let (mut a, mut b, mut conv) = (Scratch::new(s, 128), Scratch::new(s, 128), vec![0.0; conv_dim]);
            let mut p0 = 0;
            for n in [33, 1, 128, 16, 3, 1] {
                let input = random(37 + p0 as u32, n * stride);
                let (mut want, mut got, mut threaded) =
                    (vec![0.0; n * value_dim], vec![0.0; n * value_dim], vec![0.0; n * value_dim]);
                for (r, (input, out)) in input.chunks_exact(stride).zip(want.chunks_exact_mut(value_dim)).enumerate() {
                    linear_attn(s, &mut reference, input, &mut conv, out, p0 + r, None);
                }
                a.run(s, &mut serial, &input, &mut got, p0, None);
                b.run(s, &mut parallel, &input, &mut threaded, p0, pool.as_ref());
                let max_diff =
                    |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let same = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same(&got, &threaded) && same(&serial.state, &parallel.state));
                assert!(same(&serial.hist, &reference.hist) && same(&parallel.hist, &reference.hist));
                assert!(got.iter().chain(&serial.state).all(|v| v.is_finite()));
                let (out_err, state_err) = (max_diff(&got, &want), max_diff(&serial.state, &reference.state));
                assert!(
                    out_err < 2e-5 && state_err < 2e-5,
                    "position={p0} rows={n} out_err={out_err} state_err={state_err}"
                );
                p0 += n;
            }
        }
    }

    #[test]
    fn exact_deltanet_matches_recurrent_bit_for_bit_across_shapes_modes_and_threads() {
        let pool = crate::pool(4).unwrap();
        let same =
            |x: &[f32], y: &[f32]| x.len() == y.len() && x.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits());
        let shapes = [
            (1usize, 1usize, 5usize, 3usize, 4usize),
            (2, 4, 17, 13, 4),
            (3, 3, 64, 64, 3),
            (2, 4, 128, 128, 4),
            (2, 2, 128, 128, 1),
        ];
        for (hk, hv, dk, dv, k) in shapes {
            let (key_dim, value_dim) = (hk * dk, hv * dv);
            let conv_dim = 2 * key_dim + value_dim;
            let s =
                Shape { h: 0, kv: 0, hd: 0, hk, hv, dk, dv, k, conv_dim, key_dim, value_dim, eps: 1e-6, context: 256 };
            let stride = conv_dim + value_dim + 2 * hv;
            let conv_w = random(73 + dk as u32, k * conv_dim);
            let make_layer = |with_taps: bool, dirty: bool| Layer {
                full: false,
                in_norm: vec![],
                post_norm: vec![],
                conv_w: conv_w.clone(),
                conv_taps: if with_taps { transpose_taps(&conv_w, k) } else { Vec::new() },
                dt_bias: random(12 + hv as u32, hv),
                neg_a: (0..hv).map(|i| [-0.005, -1.4, -190.0, 0.0][i % 4]).collect(),
                gnorm: random(17 + dv as u32, dv),
                q_norm: vec![],
                k_norm: vec![],
                g_in: 0,
                g_out: 0,
                g_gu: 0,
                g_down: 0,
                g_ffn: None,
                state: vec![if dirty { 7.5 } else { 0.0 }; hv * dk * dv],
                hist: vec![if dirty { -3.25 } else { 0.0 }; k * conv_dim],
                k: vec![],
                v: vec![],
            };
            for fast in [false, true] {
                for with_taps in [true, false] {
                    let mut reference = make_layer(with_taps, false);
                    let mut serial = make_layer(with_taps, true);
                    let mut parallel = make_layer(with_taps, true);
                    let mut step_layer = make_layer(with_taps, false);
                    let (mut a, mut b) = (Scratch::new(s, 128), Scratch::new(s, 128));
                    let (mut ref_conv, mut step_conv) = (vec![0.0; conv_dim], vec![0.0; conv_dim]);
                    let mut p0 = 0usize;
                    for n in [16usize, 1, 33, 128, 15, 3, 1] {
                        let input = random(41 + p0 as u32, n * stride);
                        let mut want = vec![0.0; n * value_dim];
                        let mut got = vec![0.0; n * value_dim];
                        let mut threaded = vec![0.0; n * value_dim];
                        let mut step_out = vec![0.0; n * value_dim];
                        for (r, ((inp, out), sout)) in input
                            .chunks_exact(stride)
                            .zip(want.chunks_exact_mut(value_dim))
                            .zip(step_out.chunks_exact_mut(value_dim))
                            .enumerate()
                        {
                            linear_attn_mode(s, &mut reference, inp, &mut ref_conv, out, p0 + r, fast, None);
                            run_exact_step(s, &mut step_layer, inp, &mut step_conv, sout, p0 + r, fast, pool.as_ref());
                        }
                        a.run_exact(s, &mut serial, &input, &mut got, p0, p0 == 0, fast, None);
                        b.run_exact(s, &mut parallel, &input, &mut threaded, p0, p0 == 0, fast, pool.as_ref());
                        assert!(
                            same(&got, &want) && same(&threaded, &want) && same(&step_out, &want),
                            "output mismatch hk={hk} hv={hv} dk={dk} dv={dv} k={k} fast={fast} taps={with_taps} p0={p0} n={n}"
                        );
                        assert!(
                            same(&serial.state, &reference.state)
                                && same(&parallel.state, &reference.state)
                                && same(&step_layer.state, &reference.state),
                            "state mismatch hk={hk} hv={hv} dk={dk} dv={dv} k={k} fast={fast} taps={with_taps} p0={p0} n={n}"
                        );
                        assert!(
                            same(&serial.hist, &reference.hist)
                                && same(&parallel.hist, &reference.hist)
                                && same(&step_layer.hist, &reference.hist),
                            "hist mismatch hk={hk} hv={hv} dk={dk} dv={dv} k={k} fast={fast} taps={with_taps} p0={p0} n={n}"
                        );
                        p0 += n;
                    }
                }
            }
        }
    }
}
