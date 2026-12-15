// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Qwen3 dense decoder (the Qwen3-VL-2B text model).

use super::math::{Rope, attend, rms, rms_in_place, silu};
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
}

impl Qwen3 {
    pub fn open(pack: &Path, proj: &mut Projector, context: usize) -> Result<Self> {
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
                k: vec![0.0; cache],
                v: vec![0.0; cache],
            });
        }
        let (final_norm, inv) = (c.take(dm)?, c.take(hd / 2)?);
        c.finish()?;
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
            probs: vec![0.0; h * context],
            rope: Rope::default(),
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

    fn prefill_chunk(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        p0: usize,
        t: &mut Timing,
    ) -> Result<()> {
        let n = tokens.len();
        let sfx = format!("_p{}", proj.prefill_seq);
        let (d, f, h, hd) = (self.d, self.f, self.h, self.hd);
        let qkv_w = (h + 2 * self.kv) * hd;
        let mut hs = vec![0.0f32; n * d];
        let mut xs = vec![0.0f32; n * d];
        let mut q = vec![0.0f32; n * qkv_w];
        let mut a = vec![0.0f32; n * h * hd];
        let mut o = vec![0.0f32; n * d];
        let mut gu = vec![0.0f32; n * 2 * f];
        let mut p = vec![0.0f32; n * f];
        for (r, &tok) in tokens.iter().enumerate() {
            self.c.lookup(tok, &mut hs[r * d..(r + 1) * d], 1.0)?;
        }
        let s = self.shape();
        for (l, y) in self.layers.iter_mut().enumerate() {
            let b = format!("l{l:02}");
            for r in 0..n {
                rms(&hs[r * d..(r + 1) * d], Some(&y.in_norm), &mut xs[r * d..(r + 1) * d], s.eps);
            }
            proj.run_batch(proj.id(&format!("{b}_qkv{sfx}"))?, &xs, n, &mut q, t)?;
            for pos in 0..n {
                self.rope.set(&self.inv, p0 + pos);
                let row = &mut q[pos * qkv_w..(pos + 1) * qkv_w];
                let att = &mut a[pos * h * hd..(pos + 1) * h * hd];
                attention(s, y, row, p0 + pos, att, &self.rope, &mut self.probs, pool);
            }
            proj.run_batch(proj.id(&format!("{b}_o{sfx}"))?, &a, n, &mut o, t)?;
            for (h, &v) in hs.iter_mut().zip(&o) {
                *h += v;
            }
            for r in 0..n {
                rms(&hs[r * d..(r + 1) * d], Some(&y.post_norm), &mut xs[r * d..(r + 1) * d], s.eps);
            }
            proj.run_batch(proj.id(&format!("{b}_gate_up{sfx}"))?, &xs, n, &mut gu, t)?;
            for r in 0..n {
                for i in 0..f {
                    p[r * f + i] = silu(gu[r * 2 * f + i]) * gu[r * 2 * f + f + i];
                }
            }
            proj.run_batch(proj.id(&format!("{b}_down{sfx}"))?, &p, n, &mut o, t)?;
            for (h, &v) in hs.iter_mut().zip(&o) {
                *h += v;
            }
        }
        self.hidden.copy_from_slice(&hs[(n - 1) * d..n * d]);
        Ok(())
    }

    pub fn prefill(
        &mut self,
        proj: &mut Projector,
        logits: &mut [f32],
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        t: &mut Timing,
    ) -> Result<bool> {
        let s = proj.prefill_seq;
        if s == 0 || !proj.has(&format!("l00_qkv_p{s}")) {
            return Ok(false);
        }
        for (i, chunk) in tokens.chunks(s).enumerate() {
            self.prefill_chunk(proj, pool, chunk, i * s, t)?;
        }
        rms(&self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
        proj.head(&self.x, logits, t)?;
        Ok(true)
    }
}
