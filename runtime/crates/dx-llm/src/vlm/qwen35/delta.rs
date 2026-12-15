// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Chunkwise Gated DeltaNet mixer for prompt prefill.

use super::{Layer, Shape, delta_gate, linear_attn, normalize_qk};
use crate::kernels::{axpy, dot};
use crate::vlm::math::{sigmoid, silu, softplus};
use crate::vlm::prefill::prefault;
use rayon::ThreadPool;
use rayon::prelude::*;

/// Keep each head's lower-triangular solve and value updates in cache.
const TILE: usize = 16;

pub(super) struct Scratch {
    conv: Vec<f32>,
    heads: Vec<f32>,
    updates: Vec<f32>,
}

pub(super) fn transpose_taps(weights: &[f32], k: usize) -> Vec<f32> {
    (0..k).flat_map(|tap| weights.chunks_exact(k).map(move |w| w[tap])).collect()
}

impl Scratch {
    pub fn new(s: Shape, rows: usize) -> Self {
        Self {
            conv: prefault(rows * s.conv_dim, 0.0),
            heads: prefault(rows * s.value_dim, 0.0),
            updates: prefault(rows.min(TILE) * s.hk * s.dv, 0.0),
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
}
