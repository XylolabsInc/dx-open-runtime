// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Qwen3.5 hybrid decoder: Gated DeltaNet (linear attention) layers and gated full
//! attention layers.

mod delta;

use super::math::{
    Rope, RopeTable, attend_mode, dot, rms_in_place, rms_in_place_mode, rms_mode, sigmoid, silu, softplus,
};
use super::prefill::{self, Attention, PrefillSets, prefault};
use super::{Common, Projector, for_heads};
use crate::multimodal::PromptPlan;
use crate::{Error, Result, Timing};
use rayon::ThreadPool;
use std::path::Path;

struct Layer {
    full: bool,
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    conv_w: Vec<f32>,
    conv_taps: Vec<f32>,
    dt_bias: Vec<f32>,
    neg_a: Vec<f32>,
    gnorm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    g_in: usize,
    g_out: usize,
    g_gu: usize,
    g_down: usize,
    /// Fused feed-forward graph replacing `gate_up` and `down` in decoding.
    g_ffn: Option<usize>,
    state: Vec<f32>,
    hist: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Shapes the per-layer kernels need.
#[derive(Clone, Copy)]
struct Shape {
    h: usize,
    kv: usize,
    hd: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    k: usize,
    conv_dim: usize,
    key_dim: usize,
    value_dim: usize,
    eps: f32,
    context: usize,
}

pub struct Qwen35 {
    c: Common,
    s: Shape,
    pub d: usize,
    f: usize,
    rot: usize,
    pub vocab: usize,
    pub eos: Vec<i64>,
    pub state_bytes: u64,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    inv: Vec<f32>,
    rope_table: RopeTable,
    hidden: Vec<f32>,
    x: Vec<f32>,
    input: Vec<f32>,
    conv: Vec<f32>,
    core: Vec<f32>,
    o: Vec<f32>,
    gu: Vec<f32>,
    prod: Vec<f32>,
    probs: Vec<f32>,
    rope: Rope,
    prefill: PrefillSets,
    delta: delta::Scratch,
}

impl Qwen35 {
    pub fn open(pack: &Path, proj: &Projector, context: usize, workers: usize) -> Result<Self> {
        let mut c = Common::open(pack)?;
        let d = &c.dims;
        let (l, dm, f, h, kv, hd) = (
            d.usize("layers")?,
            d.usize("width")?,
            d.usize("ffn")?,
            d.usize("heads")?,
            d.usize("kv_heads")?,
            d.usize("head_dim")?,
        );
        let (rot, hk, hv, dk, dv, k) = (
            d.usize("rotary_dim")?,
            d.usize("lin_k_heads")?,
            d.usize("lin_v_heads")?,
            d.usize("lin_k_dim")?,
            d.usize("lin_v_dim")?,
            d.usize("conv_kernel")?,
        );
        let (eps, vocab, eos, types) = (d.f32("eps")?, d.usize("vocab")?, d.list("eos")?, d.text("layer_types")?);
        if dv > 512 || hd > 512 {
            return Err(Error::runtime("qwen35 head dimension above 512"));
        }
        let linear = types.as_bytes().iter().take(l).any(|&t| t != b'F');
        if linear && (k == 0 || dk == 0 || dv == 0 || hv == 0 || hk == 0 || !hv.is_multiple_of(hk)) {
            return Err(Error::runtime("invalid qwen35 DeltaNet dimensions"));
        }
        let (key_dim, value_dim) = (hk * dk, hv * dv);
        let conv_dim = 2 * key_dim + value_dim;
        let s = Shape { h, kv, hd, hk, hv, dk, dv, k, conv_dim, key_dim, value_dim, eps, context };
        let mut layers = Vec::with_capacity(l);
        let (mut state_bytes, mut in_max) = (0u64, 0usize);
        for i in 0..l {
            let full = *types.as_bytes().get(i).ok_or_else(|| Error::runtime("layer_types too short"))? == b'F';
            let (in_norm, post_norm) = (c.take(dm)?, c.take(dm)?);
            let mut y = Layer {
                full,
                in_norm,
                post_norm,
                conv_w: Vec::new(),
                conv_taps: Vec::new(),
                dt_bias: Vec::new(),
                neg_a: Vec::new(),
                gnorm: Vec::new(),
                q_norm: Vec::new(),
                k_norm: Vec::new(),
                g_in: 0,
                g_out: 0,
                g_gu: 0,
                g_down: 0,
                g_ffn: proj.fused_ffn(i),
                state: Vec::new(),
                hist: Vec::new(),
                k: Vec::new(),
                v: Vec::new(),
            };
            if full {
                (y.q_norm, y.k_norm) = (c.take(hd)?, c.take(hd)?);
                y.k = prefault(context * kv * hd, 0.0);
                y.v = prefault(y.k.len(), 0.0);
                state_bytes += 2 * y.k.len() as u64 * 4;
            } else {
                (y.conv_w, y.dt_bias, y.neg_a, y.gnorm) =
                    (c.take(conv_dim * k)?, c.take(hv)?, c.take(hv)?, c.take(dv)?);
                y.state = prefault(hv * dk * dv, 0.0);
                y.hist = prefault(k * conv_dim, 0.0);
                if proj.prefill_seq > 0 {
                    y.conv_taps = delta::transpose_taps(&y.conv_w, k);
                }
                state_bytes += (y.state.len() + y.hist.len()) as u64 * 4;
            }
            let b = format!("l{i:02}");
            (y.g_in, y.g_out, y.g_gu, y.g_down) = (
                proj.id(&format!("{b}_in"))?,
                proj.id(&format!("{b}_out"))?,
                proj.id(&format!("{b}_gate_up"))?,
                proj.id(&format!("{b}_down"))?,
            );
            in_max = in_max.max(proj.graphs[y.g_in].output);
            let want = if full { h * 2 * hd + 2 * kv * hd } else { conv_dim + value_dim + 2 * hv };
            if proj.graphs[y.g_in].output != want {
                return Err(Error::runtime(format!("qwen35 in-proj rows mismatch at {b}")));
            }
            layers.push(y);
        }
        let (final_norm, inv) = (c.take(dm)?, c.take(rot / 2)?);
        c.finish()?;
        let rope_table = RopeTable::new(&inv, context);
        let prefill =
            PrefillSets::open(proj, layers.iter().map(|y| (y.g_in, y.g_out)), dm, f, inv.len(), context, workers)?;
        let rows = if linear { prefill.max_rows().min(context) } else { 0 };
        let delta = delta::Scratch::new(s, rows);
        Ok(Self {
            c,
            s,
            d: dm,
            f,
            rot,
            vocab,
            eos,
            state_bytes,
            layers,
            final_norm,
            inv,
            rope_table,
            hidden: vec![0.0; dm],
            x: vec![0.0; dm],
            input: vec![0.0; in_max],
            conv: vec![0.0; conv_dim],
            core: vec![0.0; value_dim.max(h * hd)],
            o: vec![0.0; dm],
            gu: vec![0.0; 2 * f],
            prod: vec![0.0; f],
            probs: prefault(h * context, 0.0),
            rope: Rope::default(),
            prefill,
            delta,
        })
    }

    fn reset(&mut self) {
        for y in &mut self.layers {
            y.state.fill(0.0);
            y.hist.fill(0.0);
        }
    }

    /// The token mixer of layer `y` at `pos`: reads `input`, writes `core`.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        s: Shape,
        y: &mut Layer,
        input: &[f32],
        conv: &mut [f32],
        core: &mut [f32],
        rope: &Rope,
        probs: &mut [f32],
        pos: usize,
        fast: bool,
        pool: Option<&ThreadPool>,
    ) {
        if y.full {
            full_attn(s, y, input, core, rope, probs, pos, fast, pool);
        } else {
            linear_attn_mode(s, y, input, conv, core, pos, fast, pool);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        pos: usize,
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        self.rope_table.fill(pos, &self.inv[..self.rot / 2], &mut self.rope);
        let s = self.s;
        for (l, y) in self.layers.iter_mut().enumerate() {
            rms_mode(fast, &self.hidden, Some(&y.in_norm), &mut self.x, s.eps);
            let rows = proj.graphs[y.g_in].output;
            proj.run(y.g_in, &self.x, &mut self.input[..rows], t)?;
            Self::mix(s, y, &self.input, &mut self.conv, &mut self.core, &self.rope, &mut self.probs, pos, fast, pool);
            let cols = proj.graphs[y.g_out].input;
            proj.run(y.g_out, &self.core[..cols], &mut self.o, t)?;
            for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                *h += o;
            }
            rms_mode(fast, &self.hidden, Some(&y.post_norm), &mut self.x, s.eps);
            if let Some(g) = y.g_ffn {
                proj.run_raw(g, &self.x, &mut self.o, t)?;
            } else {
                proj.run(y.g_gu, &self.x, &mut self.gu, t)?;
                let f = self.f;
                if fast {
                    crate::kernels::swiglu_lfm3(&self.gu[..f], &self.gu[f..], &mut self.prod[..f]);
                } else {
                    for i in 0..f {
                        self.prod[i] = silu(self.gu[i]) * self.gu[f + i];
                    }
                }
                proj.run(y.g_down, &self.prod, &mut self.o, t)?;
            }
            for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                *h += o;
            }
            if let Some(ds) = plan.and_then(|p| p.deepstack(pos, l)) {
                for (h, &v) in self.hidden.iter_mut().zip(ds) {
                    *h += v;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        logits: &mut [f32],
        token: usize,
        pos: usize,
        plan: Option<&PromptPlan>,
        predict: bool,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        if pos == 0 {
            self.reset();
        }
        if let Some(embed) = plan.and_then(|p| p.embed(pos)) {
            self.hidden.copy_from_slice(embed);
        } else {
            self.c.lookup(token, &mut self.hidden, 1.0)?;
        }
        self.forward_hidden(proj, pool, pos, plan, fast, t)?;
        if predict {
            rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.s.eps);
            proj.head(&self.x, logits, t)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_embed(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        logits: &mut [f32],
        embed: &[f32],
        pos: usize,
        predict: bool,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        if embed.len() != self.d {
            return Err(Error::invalid(format!("embed width {} != model width {}", embed.len(), self.d)));
        }
        if pos == 0 {
            self.reset();
        }
        self.hidden.copy_from_slice(embed);
        self.forward_hidden(proj, pool, pos, None, fast, t)?;
        if predict {
            rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.s.eps);
            proj.head(&self.x, logits, t)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_greedy(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        token: usize,
        pos: usize,
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<usize> {
        if pos == 0 {
            self.reset();
        }
        if let Some(embed) = plan.and_then(|p| p.embed(pos)) {
            self.hidden.copy_from_slice(embed);
        } else {
            self.c.lookup(token, &mut self.hidden, 1.0)?;
        }
        self.forward_hidden(proj, pool, pos, plan, fast, t)?;
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.s.eps);
        proj.head_argmax(&self.x, t)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_body(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        options: prefill::Options,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<bool> {
        if self.prefill.max_rows() == 0 {
            return Ok(false);
        }
        if options.start == 0 {
            self.reset();
        }
        let (d, f, s) = (self.d, self.f, self.s);
        self.prefill.for_chunks(tokens, options, |p, chunk, p0| {
            let n = chunk.len();
            p.embed_planned(&self.c, chunk, plan, d, &self.rope_table, &self.inv, p0)?;
            for (l, y) in self.layers.iter_mut().enumerate() {
                let graphs = p.layers[l];
                let (in_width, mix_width) = (proj.graphs[graphs.input].output, proj.graphs[graphs.output].input);
                p.normalize(n, &y.in_norm, s.eps, fast, pool);
                let input = &mut p.input[..n * in_width];
                let mixed = &mut p.mixed[..n * mix_width];
                proj.run_qwen_batch(graphs.input, &p.norm[..n * d], n, input, pool, t)?;
                if options.reference {
                    for (r, (x, m)) in input.chunks_exact(in_width).zip(mixed.chunks_exact_mut(mix_width)).enumerate() {
                        Self::mix(s, y, x, &mut self.conv, m, &p.ropes[r], &mut self.probs, p0 + r, fast, pool);
                    }
                } else if y.full {
                    Attention { heads: s.h, kv: s.kv, hd: s.hd, eps: s.eps, context: s.context, gated: true, fast }
                        .run(
                            input,
                            (&y.q_norm, &y.k_norm),
                            (&mut y.k, &mut y.v),
                            mixed,
                            &mut p.probs,
                            &p.ropes[..n],
                            p0,
                            pool,
                        );
                } else {
                    self.delta.run(s, y, input, mixed, p0, pool);
                }
                proj.run_qwen_batch(graphs.output, mixed, n, &mut p.out[..n * d], pool, t)?;
                p.residual(n * d);
                p.normalize(n, &y.post_norm, s.eps, fast, pool);
                p.ffn(proj, pool, graphs.ffn, d, f, n, fast, t)?;
                p.residual(n * d);
                p.add_deepstack(plan, l, d, n, p0);
            }
            self.hidden.copy_from_slice(&p.hidden[(n - 1) * d..n * d]);
            Ok(())
        })?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &mut self,
        proj: &mut Projector,
        logits: &mut [f32],
        pool: Option<&ThreadPool>,
        options: prefill::Options,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<bool> {
        if !self.prefill_body(proj, pool, options, tokens, plan, fast, t)? {
            return Ok(false);
        }
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.s.eps);
        proj.head(&self.x, logits, t)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_greedy(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        options: prefill::Options,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<Option<usize>> {
        if !self.prefill_body(proj, pool, options, tokens, plan, fast, t)? {
            return Ok(None);
        }
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.s.eps);
        Ok(Some(proj.head_argmax(&self.x, t)?))
    }
}

fn normalize_qk(q: &mut [f32], k: &mut [f32], dk: usize) {
    for (qi, ki) in q.chunks_exact_mut(dk).zip(k.chunks_exact_mut(dk)) {
        let qn = 1.0 / (dot(qi, qi) + 1e-6).sqrt();
        let kn = 1.0 / (dot(ki, ki) + 1e-6).sqrt();
        let qs = qn / (dk as f32).sqrt();
        for v in qi.iter_mut() {
            *v *= qs;
        }
        for v in ki.iter_mut() {
            *v *= kn;
        }
    }
}

fn delta_gate(out: &mut [f32], norm: &[f32], z: &[f32], eps: f32) {
    rms_in_place(out, Some(norm), eps);
    for (o, &z) in out.iter_mut().zip(z) {
        *o *= silu(z);
    }
}

/// Gated DeltaNet step: causal depthwise conv and SiLU over the last `k` inputs, L2-normed
/// q/k, then per value head the decayed state, the delta update, the read-out and a gated
/// RMSNorm with `z`.
fn linear_attn(
    s: Shape,
    y: &mut Layer,
    input: &[f32],
    conv: &mut [f32],
    core: &mut [f32],
    pos: usize,
    pool: Option<&ThreadPool>,
) {
    linear_attn_mode(s, y, input, conv, core, pos, false, pool);
}

#[allow(clippy::too_many_arguments)]
fn linear_attn_mode(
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
    let first = (pos + 1).saturating_sub(k);
    let (hist, conv_w) = (&y.hist, &y.conv_w);
    let channel = |ch: usize, out: &mut f32| {
        // GCC keeps this short loop-carried chain unfused (rounded products).
        let mut acc = 0.0f32;
        for t in first..=pos {
            acc += hist[t % k * cd + ch] * conv_w[ch * k + (k - 1 - (pos - t))];
        }
        *out = if fast { acc } else { silu(acc) };
    };
    match pool {
        Some(pool) => {
            use rayon::prelude::*;
            pool.install(|| conv[..cd].par_iter_mut().enumerate().for_each(|(ch, o)| channel(ch, o)));
        }
        None => conv[..cd].iter_mut().enumerate().for_each(|(ch, o)| channel(ch, o)),
    }
    if fast {
        crate::host_simd::silu_in_place_fast(&mut conv[..cd]);
    }
    let (q, rest) = conv[..cd].split_at_mut(s.key_dim);
    let (kk, v) = rest.split_at_mut(s.key_dim);
    let z = &input[cd..cd + s.value_dim];
    let b = &input[cd + s.value_dim..cd + s.value_dim + s.hv];
    let a = &input[cd + s.value_dim + s.hv..cd + s.value_dim + 2 * s.hv];
    if fast {
        for (qi, ki) in q.chunks_exact_mut(s.dk).zip(kk.chunks_exact_mut(s.dk)) {
            let qn = 1.0 / (crate::host_simd::sum_sq_f32(qi) + 1e-6).sqrt();
            let kn = 1.0 / (crate::host_simd::sum_sq_f32(ki) + 1e-6).sqrt();
            let qs = qn / (s.dk as f32).sqrt();
            for v in qi.iter_mut() {
                *v *= qs;
            }
            for v in ki.iter_mut() {
                *v *= kn;
            }
        }
    } else {
        normalize_qk(q, kk, s.dk);
    }
    let rep = s.hv / s.hk;
    let (q, kk, v) = (&*q, &*kk, &*v);
    let (neg_a, dt_bias, gnorm) = (&y.neg_a, &y.dt_bias, &y.gnorm);
    let head = |hv: usize, state: &mut [f32], out: &mut [f32]| {
        let (dk, dv) = (s.dk, s.dv);
        let qi = &q[hv / rep * dk..(hv / rep + 1) * dk];
        let ki = &kk[hv / rep * dk..(hv / rep + 1) * dk];
        let vi = &v[hv * dv..(hv + 1) * dv];
        let beta = sigmoid(b[hv]);
        let decay = (neg_a[hv] * softplus(a[hv] + dt_bias[hv])).exp();
        let mut kvmem = [0.0f32; 512];
        let kvmem = &mut kvmem[..dv];
        for (row, &kr) in state.chunks_exact_mut(dv).zip(ki) {
            for (r, m) in row.iter_mut().zip(kvmem.iter_mut()) {
                *r *= decay;
                *m = r.mul_add(kr, *m);
            }
        }
        for (m, &vj) in kvmem.iter_mut().zip(vi) {
            *m = (vj - *m) * beta;
        }
        out.fill(0.0);
        for ((row, &kr), &qr) in state.chunks_exact_mut(dv).zip(ki).zip(qi) {
            for ((r, &m), o) in row.iter_mut().zip(kvmem.iter()).zip(out.iter_mut()) {
                *r = kr.mul_add(m, *r);
                *o = r.mul_add(qr, *o);
            }
        }
        let zv = &z[hv * dv..(hv + 1) * dv];
        if fast {
            rms_in_place_mode(true, out, Some(gnorm), s.eps);
            crate::host_simd::silu_mul_in_place_fast(out, zv);
        } else {
            delta_gate(out, gnorm, zv, s.eps);
        }
    };
    let width = s.dk * s.dv;
    match pool {
        Some(pool) => {
            use rayon::prelude::*;
            pool.install(|| {
                y.state
                    .par_chunks_mut(width)
                    .zip(core[..s.value_dim].par_chunks_mut(s.dv))
                    .enumerate()
                    .for_each(|(hv, (st, out))| head(hv, st, out));
            });
        }
        None => {
            for (hv, (st, out)) in y.state.chunks_mut(width).zip(core[..s.value_dim].chunks_mut(s.dv)).enumerate() {
                head(hv, st, out);
            }
        }
    }
}

/// Gated full attention: k norm and RoPE into the cache, then per head a normed and rotated
/// query, causal attention and a sigmoid output gate.
#[allow(clippy::too_many_arguments)]
fn full_attn(
    s: Shape,
    y: &mut Layer,
    input: &[f32],
    core: &mut [f32],
    rope: &Rope,
    probs: &mut [f32],
    pos: usize,
    fast: bool,
    pool: Option<&ThreadPool>,
) {
    let (h, kv, hd) = (s.h, s.kv, s.hd);
    let row = kv * hd;
    let k_dst = &mut y.k[pos * row..(pos + 1) * row];
    k_dst.copy_from_slice(&input[h * 2 * hd..h * 2 * hd + row]);
    for ki in k_dst.chunks_exact_mut(hd) {
        rms_in_place_mode(fast, ki, Some(&y.k_norm), s.eps);
        rope.apply(ki);
    }
    y.v[pos * row..(pos + 1) * row].copy_from_slice(&input[h * 2 * hd + row..h * 2 * hd + 2 * row]);
    let scale = 1.0 / (hd as f32).sqrt();
    let (keys, values, q_norm) = (&y.k, &y.v, &y.q_norm);
    for_heads(pool, &mut core[..h * hd], hd, probs, s.context, |i, out, p| {
        let qr = &input[i * 2 * hd..i * 2 * hd + hd];
        let gate = &input[i * 2 * hd + hd..(i + 1) * 2 * hd];
        let mut qh = [0.0f32; 512];
        let qh = &mut qh[..hd];
        rms_mode(fast, qr, Some(q_norm), qh, s.eps);
        rope.apply(qh);
        let g = i / (h / kv) * hd;
        attend_mode(fast, qh, &keys[g..], &values[g..], row, s.context, pos, s.context, scale, p, out);
        if fast {
            crate::host_simd::sigmoid_mul_in_place_fast(out, gate);
        } else {
            for (o, &gt) in out.iter_mut().zip(gate) {
                *o *= sigmoid(gt);
            }
        }
    });
}
