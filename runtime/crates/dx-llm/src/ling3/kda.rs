// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Kimi Delta Attention (KDA) on the host, one token at a time.
//!
//! The NPU returns one fused projection row per token, `q | k | v | f | g` (each `heads *
//! head_dim` wide) then `b` (`heads`). Per token the host runs, as the publisher's code:
//!
//! - a causal depthwise convolution of `taps` taps over q, k and v (tap `taps - 1` on the
//!   newest input), then SiLU;
//! - per head an L2 norm of q and k (`x / sqrt(sum x^2 + 1e-6)`), q times `head_dim^-0.5`;
//! - the log decay per channel `g = lower_bound * sigmoid(exp(A_log[h]) (f + dt_bias))` and
//!   the write strength `beta = sigmoid(b[h])`;
//! - per head, with the state `S` of `head_dim` key rows by `head_dim` value columns:
//!   `S = diag(exp(g)) S`, `S += k (beta (v - k^T S))^T`, `o = S^T q`;
//! - `rms_norm(o) * o_norm * sigmoid(g_proj)` per head, the `o_proj` input.

use crate::kernels::dot;
use crate::vlm::math::sigmoid;
use crate::{Error, Result};
use rayon::ThreadPool;
use rayon::prelude::*;

/// L2-norm epsilon of q and k (inside the square root).
pub const L2_EPS: f32 = 1e-6;

/// KDA layer dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub heads: usize,
    pub head_dim: usize,
    /// Short-convolution taps.
    pub taps: usize,
    /// `kda_lower_bound`: the most negative log decay.
    pub lower_bound: f32,
    /// RMSNorm epsilon of the output norm.
    pub eps: f32,
}

impl Shape {
    /// Width of q, k, v, f, g and of the output.
    pub fn width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// One token's fused projection row: `q | k | v | f | g | b`.
    pub fn row(&self) -> usize {
        5 * self.width() + self.heads
    }

    pub(super) fn check(&self) -> Result<()> {
        if self.heads == 0 || self.head_dim == 0 || self.taps == 0 {
            return Err(Error::invalid("KDA: heads, head_dim and taps must be positive"));
        }
        let width = self.heads.checked_mul(self.head_dim).ok_or_else(|| Error::invalid("KDA: width overflow"))?;
        width
            .checked_mul(5)
            .and_then(|n| n.checked_add(self.heads))
            .ok_or_else(|| Error::invalid("KDA: row width overflow"))?;
        width
            .checked_mul(3)
            .and_then(|n| n.checked_mul(self.taps))
            .ok_or_else(|| Error::invalid("KDA: conv size overflow"))?;
        width.checked_mul(self.head_dim).ok_or_else(|| Error::invalid("KDA: state size overflow"))?;
        Ok(())
    }
}

/// The host-side weights of one KDA layer.
#[derive(Clone, Debug)]
pub struct Weights {
    /// Convolution taps transposed to `[taps][3 * width]` over q, k, v channels.
    taps: Vec<f32>,
    /// `exp(A_log)` per head.
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

impl Weights {
    /// `q_conv`, `k_conv` and `v_conv` are the checkpoint's `[width, 1, taps]` conv1d weights
    /// (row-major), `a_log` has one value per head, `dt_bias` one per channel and `o_norm` one
    /// per head dimension.
    pub fn new(
        s: Shape,
        q_conv: &[f32],
        k_conv: &[f32],
        v_conv: &[f32],
        a_log: &[f32],
        dt_bias: &[f32],
        o_norm: &[f32],
    ) -> Result<Self> {
        s.check()?;
        let (n, k) = (s.width(), s.taps);
        for (name, len, want) in [
            ("q_conv1d", q_conv.len(), n * k),
            ("k_conv1d", k_conv.len(), n * k),
            ("v_conv1d", v_conv.len(), n * k),
            ("A_log", a_log.len(), s.heads),
            ("dt_bias", dt_bias.len(), n),
            ("o_norm", o_norm.len(), s.head_dim),
        ] {
            if len != want {
                return Err(Error::invalid(format!("KDA {name}: {len} values, want {want}")));
            }
        }
        let mut taps = vec![0.0; k * 3 * n];
        for (part, w) in [q_conv, k_conv, v_conv].into_iter().enumerate() {
            for (c, cw) in w.chunks_exact(k).enumerate() {
                for (t, &x) in cw.iter().enumerate() {
                    taps[t * 3 * n + part * n + c] = x;
                }
            }
        }
        Ok(Self {
            taps,
            a: a_log.iter().map(|&x| x.exp()).collect(),
            dt_bias: dt_bias.to_vec(),
            o_norm: o_norm.to_vec(),
        })
    }
}

/// One sequence's KDA state: the convolution history and the per-head delta-rule matrices.
#[derive(Clone, Debug)]
pub struct State {
    /// The last `taps - 1` raw q | k | v projections, oldest first.
    conv: Vec<f32>,
    /// `[heads][head_dim keys][head_dim values]`.
    s: Vec<f32>,
    /// Convolved, activated and normalized q | k | v of the current token.
    qkv: Vec<f32>,
    /// `exp(g)` of the current token.
    decay: Vec<f32>,
    /// Per-head `beta (v - k^T S)`.
    delta: Vec<f32>,
}

impl State {
    pub fn new(s: Shape) -> Self {
        let n = s.width();
        Self {
            conv: vec![0.0; (s.taps - 1) * 3 * n],
            s: vec![0.0; s.heads * s.head_dim * s.head_dim],
            qkv: vec![0.0; 3 * n],
            decay: vec![0.0; n],
            delta: vec![0.0; n],
        }
    }

    /// Back to the start of a sequence.
    pub fn reset(&mut self) {
        self.conv.fill(0.0);
        self.s.fill(0.0);
    }

    /// The convolution history, `[taps - 1][3 * width]` (q | k | v), oldest first.
    pub fn conv(&self) -> &[f32] {
        &self.conv
    }

    /// The recurrent state, `[heads][head_dim][head_dim]` with keys on the rows.
    pub fn matrix(&self) -> &[f32] {
        &self.s
    }
}

/// One token: `row` is the fused projection row ([`Shape::row`]), `out` receives the gated,
/// normalized head outputs (`width`), the `o_proj` input. `pool` splits the heads.
pub fn step(s: Shape, w: &Weights, st: &mut State, row: &[f32], out: &mut [f32], pool: Option<&ThreadPool>) {
    let (n, d, k) = (s.width(), s.head_dim, s.taps);
    assert_eq!(row.len(), s.row(), "KDA row width");
    assert_eq!(out.len(), n, "KDA output width");
    let (x, rest) = row.split_at(3 * n);
    let (f, rest) = rest.split_at(n);
    let (gate, b) = rest.split_at(n);

    // Causal depthwise convolution over the history and this input, then SiLU.
    let qkv = &mut st.qkv;
    qkv.fill(0.0);
    for (hist, taps) in st.conv.chunks_exact(3 * n).zip(w.taps.chunks_exact(3 * n)) {
        for ((o, &h), &wt) in qkv.iter_mut().zip(hist).zip(taps) {
            *o = h.mul_add(wt, *o);
        }
    }
    for ((o, &xi), &wt) in qkv.iter_mut().zip(x).zip(&w.taps[(k - 1) * 3 * n..]) {
        *o = xi.mul_add(wt, *o);
    }
    if k > 1 {
        st.conv.copy_within(3 * n.., 0);
        let last = st.conv.len() - 3 * n;
        st.conv[last..].copy_from_slice(x);
    }
    for v in qkv.iter_mut() {
        *v /= 1.0 + (-*v).exp();
    }
    let (q, kv) = qkv.split_at_mut(n);
    let (kk, _) = kv.split_at_mut(n);
    let scale = (d as f32).sqrt().recip();
    for (qh, kh) in q.chunks_exact_mut(d).zip(kk.chunks_exact_mut(d)) {
        let qn = scale / (dot(qh, qh) + L2_EPS).sqrt();
        let kn = 1.0 / (dot(kh, kh) + L2_EPS).sqrt();
        qh.iter_mut().for_each(|v| *v *= qn);
        kh.iter_mut().for_each(|v| *v *= kn);
    }
    for (h, ((dec, fh), bias)) in
        st.decay.chunks_exact_mut(d).zip(f.chunks_exact(d)).zip(w.dt_bias.chunks_exact(d)).enumerate()
    {
        let a = w.a[h];
        for ((o, &fv), &bv) in dec.iter_mut().zip(fh).zip(bias) {
            *o = (s.lower_bound * sigmoid(a * (fv + bv))).exp();
        }
    }

    let (qkv, decay) = (&st.qkv, &st.decay);
    let head = |h: usize, sh: &mut [f32], delta: &mut [f32], o: &mut [f32]| {
        let at = h * d;
        let (qh, kh, vh) = (&qkv[at..at + d], &qkv[n + at..n + at + d], &qkv[2 * n + at..2 * n + at + d]);
        let beta = sigmoid(b[h]);
        let dh = &decay[at..at + d];
        // k^T diag(exp(g)) S without writing S: the decay folds into the key.
        delta.fill(0.0);
        for ((srow, &ki), &di) in sh.chunks_exact(d).zip(kh).zip(dh) {
            let kd = ki * di;
            for (&sv, u) in srow.iter().zip(delta.iter_mut()) {
                *u = sv.mul_add(kd, *u);
            }
        }
        for (u, &v) in delta.iter_mut().zip(vh) {
            *u = (v - *u) * beta;
        }
        // Decay, write k delta^T and read S^T q in one pass.
        o.fill(0.0);
        for (((srow, &ki), &qi), &di) in sh.chunks_exact_mut(d).zip(kh).zip(qh).zip(dh) {
            for ((sv, &u), ov) in srow.iter_mut().zip(delta.iter()).zip(o.iter_mut()) {
                *sv = ki.mul_add(u, *sv * di);
                *ov = sv.mul_add(qi, *ov);
            }
        }
        let gain = 1.0 / (dot(o, o) / d as f32 + s.eps).sqrt();
        for ((ov, &nw), &gv) in o.iter_mut().zip(&w.o_norm).zip(&gate[at..at + d]) {
            *ov = *ov * gain * nw * sigmoid(gv);
        }
    };
    let dd = d * d;
    match pool {
        Some(pool) => pool.install(|| {
            st.s.par_chunks_exact_mut(dd)
                .zip(st.delta.par_chunks_exact_mut(d))
                .zip(out.par_chunks_exact_mut(d))
                .enumerate()
                .for_each(|(h, ((sh, delta), o))| head(h, sh, delta, o));
        }),
        None => {
            for (h, ((sh, delta), o)) in
                st.s.chunks_exact_mut(dd).zip(st.delta.chunks_exact_mut(d)).zip(out.chunks_exact_mut(d)).enumerate()
            {
                head(h, sh, delta, o);
            }
        }
    }
}

/// Several tokens in order: `rows` holds whole fused rows, `out` one output row each. Every
/// token runs the same [`step`], so any split of a sequence over calls gives the same bits.
pub fn run(s: Shape, w: &Weights, st: &mut State, rows: &[f32], out: &mut [f32], pool: Option<&ThreadPool>) {
    assert_eq!(rows.len() % s.row(), 0, "KDA rows");
    assert_eq!(rows.len() / s.row() * s.width(), out.len(), "KDA outputs");
    for (row, o) in rows.chunks_exact(s.row()).zip(out.chunks_exact_mut(s.width())) {
        step(s, w, st, row, o, pool);
    }
}
