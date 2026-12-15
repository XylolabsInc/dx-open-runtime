// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Qwen3 dense decoder (the Qwen3-VL-2B text model).

use super::math::{Rope, attend, rms, rms_in_place, silu};
use super::prefill::{self, Attention, PrefillSets, prefault};
use super::{Common, Projector, for_heads};
use crate::{Result, Timing};
use rayon::ThreadPool;
use std::path::Path;

struct Layer {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    g_qkv: usize,
    g_o: usize,
    g_gu: usize,
    g_down: usize,
    /// Fused feed-forward graph replacing `gate_up` and `down` in decoding.
    g_ffn: Option<usize>,
    k: Vec<f32>,
    v: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Shape {
    h: usize,
    kv: usize,
    hd: usize,
    eps: f32,
    context: usize,
}

/// q/k norms and RoPE for one `qkv` row at `pos`, k/v stored in the cache, then causal
/// attention of every head into `att`.
#[allow(clippy::too_many_arguments)]
fn attention(
    s: Shape,
    y: &mut Layer,
    qkv: &mut [f32],
    pos: usize,
    att: &mut [f32],
    rope: &Rope,
    probs: &mut [f32],
    pool: Option<&ThreadPool>,
) {
    let (h, kv, hd, ctx) = (s.h, s.kv, s.hd, s.context);
    let (q, rest) = qkv.split_at_mut(h * hd);
    let (k, v) = rest.split_at_mut(kv * hd);
    for qi in q.chunks_exact_mut(hd) {
        rms_in_place(qi, Some(&y.q_norm), s.eps);
        rope.apply(qi);
    }
    for ki in k.chunks_exact_mut(hd) {
        rms_in_place(ki, Some(&y.k_norm), s.eps);
        rope.apply(ki);
    }
    y.k[pos * kv * hd..(pos + 1) * kv * hd].copy_from_slice(k);
    y.v[pos * kv * hd..(pos + 1) * kv * hd].copy_from_slice(&v[..kv * hd]);
    let scale = 1.0 / (hd as f32).sqrt();
    let (keys, values, q) = (&y.k, &y.v, &*q);
    for_heads(pool, &mut att[..h * hd], hd, probs, ctx, |i, out, p| {
        let g = i / (h / kv) * hd;
        attend(&q[i * hd..(i + 1) * hd], &keys[g..], &values[g..], kv * hd, ctx, pos, ctx, scale, p, out);
    });
}

pub struct Qwen3 {
    c: Common,
    d: usize,
    f: usize,
    h: usize,
    kv: usize,
    hd: usize,
    eps: f32,
    context: usize,
    pub vocab: usize,
    pub eos: Vec<i64>,
    pub state_bytes: u64,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    inv: Vec<f32>,
    hidden: Vec<f32>,
    x: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    gu: Vec<f32>,
    prod: Vec<f32>,
    probs: Vec<f32>,
    rope: Rope,
    prefill: PrefillSets,
}

impl Qwen3 {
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
        let (eps, vocab, eos) = (d.f32("eps")?, d.usize("vocab")?, d.list("eos")?);
        let mut layers = Vec::with_capacity(l);
        let mut state_bytes = 0;
        for i in 0..l {
            let (in_norm, post_norm, q_norm, k_norm) = (c.take(dm)?, c.take(dm)?, c.take(hd)?, c.take(hd)?);
            let id = |s: &str| proj.id(&format!("l{i:02}_{s}"));
            let cache = context * kv * hd;
            state_bytes += 2 * cache as u64 * 4;
            layers.push(Layer {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                g_qkv: id("qkv")?,
                g_o: id("o")?,
                g_gu: id("gate_up")?,
                g_down: id("down")?,
                g_ffn: proj.fused_ffn(i),
                k: prefault(cache, 0.0),
                v: prefault(cache, 0.0),
            });
        }
        let (final_norm, inv) = (c.take(dm)?, c.take(hd / 2)?);
        c.finish()?;
        let prefill =
            PrefillSets::open(proj, layers.iter().map(|y| (y.g_qkv, y.g_o)), dm, f, inv.len(), context, workers)?;
        Ok(Self {
            c,
            d: dm,
            f,
            h,
            kv,
            hd,
            eps,
            context,
            vocab,
            eos,
            state_bytes,
            layers,
            final_norm,
            inv,
            hidden: vec![0.0; dm],
            x: vec![0.0; dm],
            qkv: vec![0.0; (h + 2 * kv) * hd],
            att: vec![0.0; h * hd],
            o: vec![0.0; dm],
            gu: vec![0.0; 2 * f],
            prod: vec![0.0; f],
            probs: prefault(h * context, 0.0),
            rope: Rope::default(),
            prefill,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        logits: &mut [f32],
        token: usize,
        pos: usize,
        predict: bool,
        t: &mut Timing,
    ) -> Result<()> {
        self.c.lookup(token, &mut self.hidden, 1.0)?;
        self.rope.set(&self.inv, pos);
        let s = self.shape();
        for y in &mut self.layers {
            rms(&self.hidden, Some(&y.in_norm), &mut self.x, s.eps);
            proj.run(y.g_qkv, &self.x, &mut self.qkv, t)?;
            attention(s, y, &mut self.qkv, pos, &mut self.att, &self.rope, &mut self.probs, pool);
            proj.run(y.g_o, &self.att, &mut self.o, t)?;
            for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                *h += o;
            }
            rms(&self.hidden, Some(&y.post_norm), &mut self.x, s.eps);
            if let Some(g) = y.g_ffn {
                proj.run_raw(g, &self.x, &mut self.o, t)?;
            } else {
                // A two-plane `gate_up` listed in raw.txt returns real gate and up values from the
                // raw normed state (Projector::run sends it through run_raw).
                proj.run(y.g_gu, &self.x, &mut self.gu, t)?;
                let f = self.f;
                for i in 0..f {
                    self.prod[i] = silu(self.gu[i]) * self.gu[f + i];
                }
                proj.run(y.g_down, &self.prod, &mut self.o, t)?;
            }
            for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                *h += o;
            }
        }
        if predict {
            rms(&self.hidden, Some(&self.final_norm), &mut self.x, s.eps);
            proj.head(&self.x, logits, t)?;
        }
        Ok(())
    }

    fn shape(&self) -> Shape {
        Shape { h: self.h, kv: self.kv, hd: self.hd, eps: self.eps, context: self.context }
    }

    pub fn prefill(
        &mut self,
        proj: &mut Projector,
        logits: &mut [f32],
        pool: Option<&ThreadPool>,
        options: prefill::Options,
        tokens: &[usize],
        t: &mut Timing,
    ) -> Result<bool> {
        let s = self.shape();
        if self.prefill.max_rows() == 0 {
            return Ok(false);
        }
        let (d, f, qkv_w, att_w) = (self.d, self.f, self.qkv.len(), self.att.len());
        self.prefill.for_chunks(tokens, options, |p, chunk, p0| {
            let n = chunk.len();
            p.embed(&self.c, chunk, d, &self.inv, p0)?;
            for (l, y) in self.layers.iter_mut().enumerate() {
                let graphs = p.layers[l];
                p.normalize(n, &y.in_norm, s.eps, pool);
                let qkv = &mut p.input[..n * qkv_w];
                let mixed = &mut p.mixed[..n * att_w];
                proj.run_qwen_batch(graphs.input, &p.norm[..n * d], n, qkv, pool, t)?;
                if options.reference {
                    for (r, (q, out)) in qkv.chunks_exact_mut(qkv_w).zip(mixed.chunks_exact_mut(att_w)).enumerate() {
                        attention(s, y, q, p0 + r, out, &p.ropes[r], &mut self.probs, pool);
                    }
                } else {
                    Attention { heads: s.h, kv: s.kv, hd: s.hd, eps: s.eps, context: s.context, gated: false }.run(
                        qkv,
                        (&y.q_norm, &y.k_norm),
                        (&mut y.k, &mut y.v),
                        mixed,
                        &mut p.probs,
                        &p.ropes[..n],
                        p0,
                        pool,
                    );
                }
                proj.run_qwen_batch(graphs.output, mixed, n, &mut p.out[..n * d], pool, t)?;
                p.residual(n * d);
                p.normalize(n, &y.post_norm, s.eps, pool);
                p.ffn(proj, pool, graphs.ffn, d, f, n, t)?;
                p.residual(n * d);
            }
            self.hidden.copy_from_slice(&p.hidden[(n - 1) * d..n * d]);
            Ok(())
        })?;
        rms(&self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
        proj.head(&self.x, logits, t)?;
        Ok(true)
    }
}
