// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Multi-head latent attention (MLA) on the host over an absorbed latent cache.
//!
//! The publisher's layer computes `q = q_b(rms(q_a(x)))` (per head `nope + rope` wide),
//! `[c, k_rope] = kv_a(x)`, `[k_nope, v] = kv_b(rms(c))` per head, interleaved RoPE on the
//! rope part of q and on the one shared `k_rope`, `softmax(q k^T / sqrt(nope + rope)) v` and a
//! per-head `sigmoid(g_proj(x))` gate before `dense`.
//!
//! Here the cache holds only `c = rms(c)` (`kv_rank`) and the rotated `k_rope` (`rope`) per
//! position. `kv_b` splits per head into `W_UK` (`nope x kv_rank`) and `W_UV` (`v_dim x
//! kv_rank`), so `q_nope . k_nope = (W_UK^T q_nope) . c` and `p v = W_UV (p c)`. The NPU
//! returns `q_a | kv_a | g` for a token and then `q_b` on [`q_input`]'s output.
//!
//! [`Fold`] moves either product onto the NPU: with `W_UK` folded into `q_b` (per head
//! `W_UK^T q_b_nope`, then the rope rows) the `q_b` graph returns `q_lat | q_rope` per head;
//! with `W_UV` folded into `dense` (per head `dense_h W_UV`) the host hands back the gated
//! latent context, `kv_rank` per head.

use crate::host_simd::{axpy4_f32, dot_f32_fast, dot4_f32_fast};
use crate::kernels::axpy;
use crate::vlm::math::{rms, sigmoid};
use crate::{Error, Result};
use rayon::ThreadPool;
use rayon::prelude::*;

/// MLA layer dimensions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub heads: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    pub nope: usize,
    pub rope: usize,
    pub v_dim: usize,
    pub theta: f64,
    pub eps: f32,
}

impl Shape {
    /// The fused `q_a | kv_a | g` row: `q_rank + kv_rank + rope + heads`.
    pub fn a_width(&self) -> usize {
        self.q_rank + self.kv_rank + self.rope + self.heads
    }

    /// The `q_b` output: `heads * (nope + rope)`.
    pub fn q_width(&self) -> usize {
        self.heads * (self.nope + self.rope)
    }

    /// The `dense` input: `heads * v_dim`.
    pub fn out_width(&self) -> usize {
        self.heads * self.v_dim
    }

    pub(super) fn check(&self) -> Result<()> {
        if [self.heads, self.q_rank, self.kv_rank, self.nope, self.rope, self.v_dim].contains(&0) {
            return Err(Error::invalid("MLA: every dimension must be positive"));
        }
        if !self.rope.is_multiple_of(2) {
            return Err(Error::invalid("MLA: the RoPE width must be even"));
        }
        let overflow = || Error::invalid("MLA: dimension overflow");
        self.q_rank
            .checked_add(self.kv_rank)
            .and_then(|n| n.checked_add(self.rope))
            .and_then(|n| n.checked_add(self.heads))
            .ok_or_else(overflow)?;
        self.nope.checked_add(self.rope).and_then(|n| self.heads.checked_mul(n)).ok_or_else(overflow)?;
        self.kv_rank.checked_add(self.rope).and_then(|n| self.heads.checked_mul(n)).ok_or_else(overflow)?;
        self.heads.checked_mul(self.v_dim).ok_or_else(overflow)?;
        self.heads.checked_mul(self.kv_rank).ok_or_else(overflow)?;
        self.nope
            .checked_add(self.v_dim)
            .and_then(|n| self.heads.checked_mul(n))
            .and_then(|n| n.checked_mul(self.kv_rank))
            .ok_or_else(overflow)?;
        Ok(())
    }
}

/// Which of `kv_b`'s per-head up-projections the NPU graphs already contain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fold {
    /// `W_UK` folded into `q_b`: its graph returns `q_lat | q_rope` (`kv_rank + rope`) per head.
    pub uk: bool,
    /// `W_UV` folded into `dense`: the host returns the gated latent context (`kv_rank`) per head.
    pub uv: bool,
}

impl Fold {
    pub const NONE: Self = Self { uk: false, uv: false };
    pub const BOTH: Self = Self { uk: true, uv: true };

    /// Width of the `q_b` graph's output.
    pub fn q_width(&self, s: &Shape) -> usize {
        if self.uk { s.heads * (s.kv_rank + s.rope) } else { s.q_width() }
    }

    /// Width of the host output, the `dense` graph's input.
    pub fn out_width(&self, s: &Shape) -> usize {
        if self.uv { s.heads * s.kv_rank } else { s.out_width() }
    }
}

/// The host-side weights of one MLA layer.
#[derive(Clone, Debug)]
pub struct Weights {
    fold: Fold,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    /// `[heads][nope][kv_rank]`, empty when folded.
    uk: Vec<f32>,
    /// `[heads][v_dim][kv_rank]`, empty when folded.
    uv: Vec<f32>,
    /// RoPE inverse frequencies, `rope / 2`.
    inv_freq: Vec<f32>,
}

impl Weights {
    /// Both up-projections on the host. `kv_b` is the checkpoint's `kv_b_proj.weight`,
    /// `[heads * (nope + v_dim)][kv_rank]` row-major, each head's `nope` key rows before its
    /// `v_dim` value rows.
    pub fn new(s: Shape, q_a_norm: &[f32], kv_a_norm: &[f32], kv_b: &[f32]) -> Result<Self> {
        Self::with_fold(s, Fold::NONE, q_a_norm, kv_a_norm, kv_b)
    }

    /// The host keeps only the up-projections `fold` leaves out; `kv_b` may be empty when both
    /// are folded.
    pub fn with_fold(s: Shape, fold: Fold, q_a_norm: &[f32], kv_a_norm: &[f32], kv_b: &[f32]) -> Result<Self> {
        s.check()?;
        let r = s.kv_rank;
        let full = s.heads * (s.nope + s.v_dim) * r;
        for (name, len, want) in [("q_a_layernorm", q_a_norm.len(), s.q_rank), ("kv_a_layernorm", kv_a_norm.len(), r)] {
            if len != want {
                return Err(Error::invalid(format!("MLA {name}: {len} values, want {want}")));
            }
        }
        if kv_b.len() != full && !(fold == Fold::BOTH && kv_b.is_empty()) {
            return Err(Error::invalid(format!("MLA kv_b_proj: {} values, want {full}", kv_b.len())));
        }
        let (mut uk, mut uv) = (Vec::new(), Vec::new());
        if fold != Fold::BOTH {
            for head in kv_b.chunks_exact((s.nope + s.v_dim) * r) {
                let (k, v) = head.split_at(s.nope * r);
                if !fold.uk {
                    uk.extend_from_slice(k);
                }
                if !fold.uv {
                    uv.extend_from_slice(v);
                }
            }
        }
        Ok(Self { fold, q_a_norm: q_a_norm.to_vec(), kv_a_norm: kv_a_norm.to_vec(), uk, uv, inv_freq: inv_freq(s) })
    }

    pub fn fold(&self) -> Fold {
        self.fold
    }
}

/// `1 / theta^(2i / rope)` rounded to f32, the publisher's default rotary frequencies.
pub fn inv_freq(s: Shape) -> Vec<f32> {
    (0..s.rope / 2).map(|i| s.theta.powf((2 * i) as f64 / s.rope as f64).recip() as f32).collect()
}

/// `cos` and `sin` of `pos * inv_freq` (the angle rounded to f32 as the publisher computes it).
pub fn rope_tables(inv_freq: &[f32], pos: usize, cos: &mut [f32], sin: &mut [f32]) {
    for ((c, s), &f) in cos.iter_mut().zip(sin.iter_mut()).zip(inv_freq) {
        let angle = f64::from(pos as f32 * f);
        (*c, *s) = (angle.cos() as f32, angle.sin() as f32);
    }
}

/// Interleaved RoPE: pairs `(x[2i], x[2i + 1])` rotate by angle `i`; the result holds the
/// rotated even elements in its first half and the odd ones in its second, as the publisher's
/// `apply_rotary_pos_emb_interleave` lays them out.
pub fn rope_interleaved(x: &[f32], cos: &[f32], sin: &[f32], out: &mut [f32]) {
    let half = x.len() / 2;
    let (lo, hi) = out.split_at_mut(half);
    for (i, (&[a, b], (l, h))) in x.as_chunks::<2>().0.iter().zip(lo.iter_mut().zip(hi)).enumerate() {
        *l = a * cos[i] - b * sin[i];
        *h = b * cos[i] + a * sin[i];
    }
}

/// One sequence's latent cache and per-token scratch.
#[derive(Clone, Debug)]
pub struct Cache {
    context: usize,
    len: usize,
    kv_rank: usize,
    rope: usize,
    /// `[context][kv_rank]`, the normalized latents.
    c: Vec<f32>,
    /// `[context][rope]`, the rotated shared RoPE keys.
    kr: Vec<f32>,
    q_lat: Vec<f32>,
    q_rot: Vec<f32>,
    probs: Vec<f32>,
    lat: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Cache {
    pub fn new(s: Shape, context: usize) -> Self {
        Self {
            context,
            len: 0,
            kv_rank: s.kv_rank,
            rope: s.rope,
            c: vec![0.0; context * s.kv_rank],
            kr: vec![0.0; context * s.rope],
            q_lat: vec![0.0; s.heads * s.kv_rank],
            q_rot: vec![0.0; s.heads * s.rope],
            probs: vec![0.0; s.heads * context],
            lat: vec![0.0; s.heads * s.kv_rank],
            cos: vec![0.0; s.rope / 2],
            sin: vec![0.0; s.rope / 2],
        }
    }

    /// Cached positions; the next token's position.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Drop the positions from `len` on (a rejected draft, a reused prompt prefix).
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// The cached latents, `[len][kv_rank]`.
    pub fn latents(&self) -> &[f32] {
        &self.c[..self.len * self.kv_rank]
    }

    /// The cached rotated RoPE keys, `[len][rope]`.
    pub fn rope_keys(&self) -> &[f32] {
        &self.kr[..self.len * self.rope]
    }
}

/// `rms(q_a)` for the NPU's `q_b` projection, from the fused `q_a | kv_a | g` row.
pub fn q_input(s: Shape, w: &Weights, a_row: &[f32], out: &mut [f32]) {
    assert_eq!(a_row.len(), s.a_width(), "MLA q_a | kv_a | g width");
    rms(&a_row[..s.q_rank], Some(&w.q_a_norm), &mut out[..s.q_rank], s.eps);
}

/// Rows `base .. base + 4` of a `width`-wide matrix.
fn four(x: &[f32], base: usize, width: usize) -> [&[f32]; 4] {
    std::array::from_fn(|t| &x[(base + t) * width..(base + t + 1) * width])
}

/// One token at position [`Cache::len`]: `a_row` is the fused `q_a | kv_a | g` row and `q_row`
/// the `q_b` graph's output ([`Fold::q_width`]); `out` receives the gated head outputs
/// ([`Fold::out_width`]), the `dense` graph's input. `pool` splits the heads.
pub fn step(
    s: Shape,
    w: &Weights,
    cache: &mut Cache,
    a_row: &[f32],
    q_row: &[f32],
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) -> Result<()> {
    assert_eq!(a_row.len(), s.a_width(), "MLA q_a | kv_a | g width");
    let fold = w.fold;
    assert_eq!(q_row.len(), fold.q_width(&s), "MLA q_b width");
    assert_eq!(out.len(), fold.out_width(&s), "MLA output width");
    let pos = cache.len;
    if pos >= cache.context {
        return Err(Error::invalid(format!("MLA cache full at {} positions", cache.context)));
    }
    let (r, rope, qk) = (s.kv_rank, s.rope, s.nope + s.rope);
    let ckv = &a_row[s.q_rank..s.q_rank + r + rope];
    let gate = &a_row[s.q_rank + r + rope..];
    rms(&ckv[..r], Some(&w.kv_a_norm), &mut cache.c[pos * r..(pos + 1) * r], s.eps);
    rope_tables(&w.inv_freq, pos, &mut cache.cos, &mut cache.sin);
    rope_interleaved(&ckv[r..], &cache.cos, &cache.sin, &mut cache.kr[pos * rope..(pos + 1) * rope]);
    cache.len = pos + 1;

    let live = pos + 1;
    let scale = (qk as f32).sqrt().recip();
    let (c, kr, cos, sin) = (&cache.c[..live * r], &cache.kr[..live * rope], &cache.cos, &cache.sin);
    let ctx = cache.context;
    let (q_stride, o_stride) = (fold.q_width(&s) / s.heads, fold.out_width(&s) / s.heads);
    // A block of heads walks the cache once: every 4 positions' latents stay in L1 while each
    // head of the block scores and accumulates them. A head's arithmetic does not depend on
    // the block it is in, so any pool size gives the same bits.
    let block = |h0: usize, q_lat: &mut [f32], q_rot: &mut [f32], probs: &mut [f32], lat: &mut [f32], o: &mut [f32]| {
        let heads = o.len() / o_stride;
        for b in 0..heads {
            let q = &q_row[(h0 + b) * q_stride..(h0 + b + 1) * q_stride];
            let ql = &mut q_lat[b * r..(b + 1) * r];
            if fold.uk {
                ql.copy_from_slice(&q[..r]);
                rope_interleaved(&q[r..], cos, sin, &mut q_rot[b * rope..(b + 1) * rope]);
                continue;
            }
            let (q_nope, q_pe) = q.split_at(s.nope);
            // Absorb W_UK into the query: q_lat = W_UK^T q_nope.
            ql.fill(0.0);
            let uk = &w.uk[(h0 + b) * s.nope * r..(h0 + b + 1) * s.nope * r];
            let (quads, tail) = q_nope.as_chunks::<4>();
            for (qd, rows) in quads.iter().zip(uk.chunks_exact(4 * r)) {
                let (r0, rest) = rows.split_at(r);
                let (r1, rest) = rest.split_at(r);
                let (r2, r3) = rest.split_at(r);
                axpy4_f32(*qd, [r0, r1, r2, r3], ql);
            }
            for (&qd, row) in tail.iter().zip(uk[quads.len() * 4 * r..].chunks_exact(r)) {
                axpy(qd, row, ql);
            }
            rope_interleaved(q_pe, cos, sin, &mut q_rot[b * rope..(b + 1) * rope]);
        }
        let quads = live / 4;
        for j in 0..quads {
            let (cs, ks) = (four(c, 4 * j, r), four(kr, 4 * j, rope));
            for b in 0..heads {
                let sc = dot4_f32_fast(&q_lat[b * r..(b + 1) * r], cs);
                let sr = dot4_f32_fast(&q_rot[b * rope..(b + 1) * rope], ks);
                for t in 0..4 {
                    probs[b * ctx + 4 * j + t] = (sc[t] + sr[t]) * scale;
                }
            }
        }
        for p in 4 * quads..live {
            let (ct, kt) = (&c[p * r..(p + 1) * r], &kr[p * rope..(p + 1) * rope]);
            for b in 0..heads {
                let score =
                    dot_f32_fast(&q_lat[b * r..(b + 1) * r], ct) + dot_f32_fast(&q_rot[b * rope..(b + 1) * rope], kt);
                probs[b * ctx + p] = score * scale;
            }
        }
        for b in 0..heads {
            let p = &mut probs[b * ctx..b * ctx + live];
            let high = p.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
            let mut total = 0.0f32;
            for v in p.iter_mut() {
                *v = (*v - high).exp();
                total += *v;
            }
            let inv = total.recip();
            p.iter_mut().for_each(|v| *v *= inv);
        }
        // Read the latent context, then expand it with W_UV unless dense holds it.
        lat.fill(0.0);
        for j in 0..quads {
            let cs = four(c, 4 * j, r);
            for b in 0..heads {
                let p = &probs[b * ctx + 4 * j..b * ctx + 4 * j + 4];
                axpy4_f32([p[0], p[1], p[2], p[3]], cs, &mut lat[b * r..(b + 1) * r]);
            }
        }
        for p in 4 * quads..live {
            for b in 0..heads {
                axpy(probs[b * ctx + p], &c[p * r..(p + 1) * r], &mut lat[b * r..(b + 1) * r]);
            }
        }
        for b in 0..heads {
            let g = sigmoid(gate[h0 + b]);
            if fold.uv {
                for (ov, &l) in o[b * r..(b + 1) * r].iter_mut().zip(&lat[b * r..(b + 1) * r]) {
                    *ov = l * g;
                }
                continue;
            }
            let uv = &w.uv[(h0 + b) * s.v_dim * r..(h0 + b + 1) * s.v_dim * r];
            let l = &lat[b * r..(b + 1) * r];
            for (ov, row) in o[b * s.v_dim..(b + 1) * s.v_dim].iter_mut().zip(uv.chunks_exact(r)) {
                *ov = dot_f32_fast(row, l) * g;
            }
        }
    };
    match pool {
        Some(pool) => {
            let per = s.heads.div_ceil(pool.current_num_threads().max(1));
            pool.install(|| {
                cache
                    .q_lat
                    .par_chunks_mut(per * r)
                    .zip(cache.q_rot.par_chunks_mut(per * rope))
                    .zip(cache.probs.par_chunks_mut(per * ctx))
                    .zip(cache.lat.par_chunks_mut(per * r))
                    .zip(out.par_chunks_mut(per * o_stride))
                    .enumerate()
                    .for_each(|(i, ((((ql, qr), p), l), o))| block(i * per, ql, qr, p, l, o));
            });
        }
        None => block(0, &mut cache.q_lat, &mut cache.q_rot, &mut cache.probs, &mut cache.lat, out),
    }
    Ok(())
}

/// Several tokens in order (causal): whole `a_rows` and `q_rows` (widths as in [`step`]), one
/// output row each.
pub fn run(
    s: Shape,
    w: &Weights,
    cache: &mut Cache,
    a_rows: &[f32],
    q_rows: &[f32],
    out: &mut [f32],
    pool: Option<&ThreadPool>,
) -> Result<()> {
    let (qw, ow) = (w.fold.q_width(&s), w.fold.out_width(&s));
    let t = a_rows.len() / s.a_width();
    assert_eq!(a_rows.len(), t * s.a_width(), "MLA a rows");
    assert_eq!(q_rows.len(), t * qw, "MLA q rows");
    assert_eq!(out.len(), t * ow, "MLA outputs");
    for ((a, q), o) in a_rows.chunks_exact(s.a_width()).zip(q_rows.chunks_exact(qw)).zip(out.chunks_exact_mut(ow)) {
        step(s, w, cache, a, q, o, pool)?;
    }
    Ok(())
}
