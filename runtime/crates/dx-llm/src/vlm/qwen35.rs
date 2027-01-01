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
use crate::step_a::NormSlot;
use crate::{Error, Result, Timing};
use rayon::ThreadPool;
use std::path::Path;

use crate::paths::PathReceipt;
use dx_rt::PathSwitch;

const FAST_HOST_ENV: &str = "DX_QWEN35_FAST_HOST";

fn host_path(request: PathSwitch, simd: Option<&'static str>, linear: bool, width: usize) -> PathReceipt {
    let level = simd.ok_or("simd_unavailable").and_then(|level| {
        if !linear {
            Err("no_deltanet_layers")
        } else if width < if level == "avx2" { 8 } else { 4 } {
            Err("deltanet_width")
        } else {
            Ok(level)
        }
    });
    PathReceipt::fast("qwen35_host", request, level)
}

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
    fast_host: bool,
    pub(super) host_path: PathReceipt,
}

impl Qwen35 {
    pub fn open(pack: &Path, proj: &Projector, context: usize, workers: usize) -> Result<Self> {
        let request = PathSwitch::read(FAST_HOST_ENV);
        Self::open_with_fast_host(pack, proj, context, workers, request, crate::host_simd::simd_level(false))
    }

    fn open_with_fast_host(
        pack: &Path,
        proj: &Projector,
        context: usize,
        workers: usize,
        request: PathSwitch,
        simd: Option<&'static str>,
    ) -> Result<Self> {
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
        let has_full = types.as_bytes().iter().take(l).any(|&t| t == b'F');
        if dm == 0 || f == 0 {
            return Err(Error::runtime("invalid qwen35 model dimensions"));
        }
        if has_full && (h == 0 || kv == 0 || hd == 0 || !h.is_multiple_of(kv) || rot > hd || !rot.is_multiple_of(2)) {
            return Err(Error::runtime("invalid qwen35 attention dimensions"));
        }
        if linear && (k == 0 || dk == 0 || dv == 0 || hv == 0 || hk == 0 || !hv.is_multiple_of(hk)) {
            return Err(Error::runtime("invalid qwen35 DeltaNet dimensions"));
        }
        let host_path = host_path(request, simd, linear, dv);
        let fast_host = host_path.mode == "fast";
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
                if proj.prefill_seq > 0 || fast_host {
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
            let want_out = if full { h * hd } else { value_dim };
            if proj.graphs[y.g_out].input != want_out {
                return Err(Error::runtime(format!("qwen35 out-proj cols mismatch at {b}")));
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
            fast_host,
            host_path,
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
        fast_host: bool,
        pool: Option<&ThreadPool>,
    ) {
        if y.full {
            full_attn(s, y, input, core, rope, probs, pos, fast, pool);
        } else if fast_host {
            delta::run_exact_step(s, y, input, conv, core, pos, fast, pool);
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
        let (s, fast_host) = (self.s, self.fast_host);
        let step_a = proj.has_step_a();
        for (l, y) in self.layers.iter_mut().enumerate() {
            if step_a {
                proj.step_a_rmsnorm(l, NormSlot::In, &self.hidden, &mut self.x, t)?;
            } else {
                rms_mode(fast, &self.hidden, Some(&y.in_norm), &mut self.x, s.eps);
            }
            let rows = proj.graphs[y.g_in].output;
            proj.run(y.g_in, &self.x, &mut self.input[..rows], t)?;
            Self::mix(
                s,
                y,
                &self.input,
                &mut self.conv,
                &mut self.core,
                &self.rope,
                &mut self.probs,
                pos,
                fast,
                fast_host,
                pool,
            );
            let cols = proj.graphs[y.g_out].input;
            proj.run(y.g_out, &self.core[..cols], &mut self.o, t)?;
            if step_a {
                proj.step_a_residual_rmsnorm(l, NormSlot::Post, &mut self.hidden, &self.o, &mut self.x, t)?;
            } else {
                for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                    *h += o;
                }
                rms_mode(fast, &self.hidden, Some(&y.post_norm), &mut self.x, s.eps);
            }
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
            if step_a {
                proj.step_a_residual_add_in_place(&mut self.hidden, &self.o, t)?;
            } else {
                for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                    *h += o;
                }
            }
            if let Some(ds) = plan.and_then(|p| p.deepstack(pos, l)) {
                if step_a {
                    proj.step_a_residual_add_in_place(&mut self.hidden, ds, t)?;
                } else {
                    for (h, &v) in self.hidden.iter_mut().zip(ds) {
                        *h += v;
                    }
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
            if proj.has_step_a() {
                proj.step_a_vision_splice(embed, &mut self.hidden, t)?;
            } else {
                self.hidden.copy_from_slice(embed);
            }
        } else if proj.has_step_a() {
            proj.step_a_embed(token, &mut self.hidden, t)?;
        } else {
            self.c.lookup(token, &mut self.hidden, 1.0)?;
        }
        self.forward_hidden(proj, pool, pos, plan, fast, t)?;
        if predict {
            if proj.has_step_a() {
                proj.step_a_final_norm(&self.hidden, &mut self.x, t)?;
            } else {
                rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.s.eps);
            }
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
        if proj.has_step_a() {
            proj.step_a_vision_splice(embed, &mut self.hidden, t)?;
        } else {
            self.hidden.copy_from_slice(embed);
        }
        self.forward_hidden(proj, pool, pos, None, fast, t)?;
        if predict {
            if proj.has_step_a() {
                proj.step_a_final_norm(&self.hidden, &mut self.x, t)?;
            } else {
                rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.s.eps);
            }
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
            if proj.has_step_a() {
                proj.step_a_vision_splice(embed, &mut self.hidden, t)?;
            } else {
                self.hidden.copy_from_slice(embed);
            }
        } else if proj.has_step_a() {
            proj.step_a_embed(token, &mut self.hidden, t)?;
        } else {
            self.c.lookup(token, &mut self.hidden, 1.0)?;
        }
        self.forward_hidden(proj, pool, pos, plan, fast, t)?;
        if proj.has_step_a() {
            return proj.step_a_head_argmax(&self.hidden, false, t);
        }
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
        let use_reference = options.reference || !options.chunked;
        let use_fast_exact = self.fast_host && !options.reference && !options.chunked;
        if options.start == 0 && !use_fast_exact {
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
                if use_fast_exact {
                    if y.full {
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
                        self.delta.run_exact(s, y, input, mixed, p0, p0 == 0, fast, pool);
                    }
                } else if use_reference {
                    for (r, (x, m)) in input.chunks_exact(in_width).zip(mixed.chunks_exact_mut(mix_width)).enumerate() {
                        Self::mix(s, y, x, &mut self.conv, m, &p.ropes[r], &mut self.probs, p0 + r, fast, false, pool);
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

fn normalize_qk_mode(fast: bool, q: &mut [f32], k: &mut [f32], dk: usize) {
    if fast {
        for (qi, ki) in q.chunks_exact_mut(dk).zip(k.chunks_exact_mut(dk)) {
            let qn = 1.0 / (crate::host_simd::sum_sq_f32(qi) + 1e-6).sqrt();
            let kn = 1.0 / (crate::host_simd::sum_sq_f32(ki) + 1e-6).sqrt();
            let qs = qn / (dk as f32).sqrt();
            for v in qi.iter_mut() {
                *v *= qs;
            }
            for v in ki.iter_mut() {
                *v *= kn;
            }
        }
    } else {
        normalize_qk(q, k, dk);
    }
}

fn delta_gate(out: &mut [f32], norm: &[f32], z: &[f32], eps: f32) {
    rms_in_place(out, Some(norm), eps);
    for (o, &z) in out.iter_mut().zip(z) {
        *o *= silu(z);
    }
}

fn delta_gate_mode(fast: bool, out: &mut [f32], norm: &[f32], z: &[f32], eps: f32) {
    if fast {
        rms_in_place_mode(true, out, Some(norm), eps);
        crate::host_simd::silu_mul_in_place_fast(out, z);
    } else {
        delta_gate(out, norm, z, eps);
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

#[cfg(test)]
mod tests {
    use super::super::{DEFAULT_PREFILL_SPLIT_ROWS, ProjectorOptions, math::argmax};
    use super::*;
    use crate::Submission;
    use std::fmt::Write as _;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempPack(PathBuf);

    impl Drop for TempPack {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn build_qwen35_fixture() -> (TempPack, usize, usize) {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qwen35-fast-host-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir(&dir).unwrap();
        let (width, ffn, layers, vocab) = (128usize, 160usize, 3usize, 32usize);
        let dims = format!(
            "kind qwen35\nwidth {width}\nffn {ffn}\nlayers {layers}\nheads 4\nkv_heads 2\nhead_dim 8\n\
             vocab {vocab}\neps 0.000001\neos 1 1\nrotary_dim 4\nlin_k_heads 2\nlin_v_heads 4\nlin_k_dim 8\n\
             lin_v_dim 8\nconv_kernel 4\nlayer_types LFL\n"
        );
        let mut body = String::new();
        let mut host = Vec::new();
        let (mut matrix_len, mut base_scales) = (0usize, width + vocab);
        for l in 0..layers {
            host.resize(host.len() + 2 * width, 1.0);
            let in_w = if l != 1 {
                host.extend((0..256).map(|j| ((j * 37 % 59) as f32 - 15.0) / 48.0));
                host.extend([0.2, -0.8, 0.38, 0.5, -0.31, -1.0, -0.49, -0.6]);
                host.extend([1.0f32; 8]);
                104
            } else {
                host.extend([1.0f32; 16]);
                96
            };
            for (name, inp, out) in
                [("in", width, in_w), ("out", 32, width), ("gate_up", width, 2 * ffn), ("down", ffn, width)]
            {
                writeln!(body, "l{l:02}_{name} {inp} {out}").unwrap();
                matrix_len += inp * out;
                base_scales += inp + out;
            }
        }
        host.resize(host.len() + width, 1.0);
        host.extend([0.93f32, 0.013]);
        writeln!(body, "head00 {width} {vocab}").unwrap();
        let write_f32 = |name: &str, values: &[f32]| {
            fs::write(dir.join(name), values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        };
        let write_bf16 = |name: &str, n: usize, mut seed: u32, scale: f32| {
            let bytes: Vec<u8> = (0..n)
                .flat_map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let v = ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * scale;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            fs::write(dir.join(name), bytes).unwrap();
        };
        fs::write(dir.join("dims.txt"), format!("{dims}host_floats {}\n", host.len())).unwrap();
        fs::write(dir.join("graphs.txt"), body).unwrap();
        write_f32("host.f32", &host);
        write_f32("scales.f32", &vec![2.0; base_scales]);
        write_bf16("embed.bf16", width * vocab, 13, 0.3);
        write_bf16("dense.bf16", matrix_len, 37, 0.09);
        (TempPack(dir), vocab, width)
    }

    #[test]
    fn fast_host_prefill_and_decode_are_bit_exact_with_reference_path() {
        let (pack, vocab, width) = build_qwen35_fixture();
        let open = |workers: usize, fast_host: bool| -> (Projector, Qwen35) {
            let opts = ProjectorOptions {
                graphs: None,
                dense: Some(pack.0.join("dense.bf16")),
                host_fp32: None,
                prefill_size: None,
                submission: Submission::Automatic,
                spin_us: 0,
                batch: false,
                prefill: true,
                outliers: false,
                fused_ffn: false,
                async_reap: false,
            };
            let proj = Projector::open(&pack.0, vocab, width, &opts).unwrap();
            let mut m = Qwen35::open(&pack.0, &proj, 128, workers).unwrap();
            if std::env::var_os("DX_QWEN35_FAST_HOST").is_none() {
                assert_eq!(m.fast_host, crate::host_simd::simd_level(false).is_some());
            }
            m.fast_host = fast_host;
            (proj, m)
        };
        let pool = crate::pool(4).unwrap();
        let same =
            |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let ids: [usize; 23] = [3, 15, 26, 5, 31, 11, 21, 8, 26, 2, 17, 2, 0, 16, 10, 5, 29, 3, 1, 27, 11, 7, 19];
        let cont: [usize; 3] = [9, 22, 3];
        let opts0 =
            prefill::Options { start: 0, split_rows: DEFAULT_PREFILL_SPLIT_ROWS, reference: false, chunked: false };

        for fast in [false, true] {
            let (mut p_ref, mut m_ref) = open(1, false);
            let (mut p_fast, mut m_fast) = open(4, true);
            p_ref.set_fast(fast);
            p_fast.set_fast(fast);

            for len in [1usize, 3, 15, 16, 17, 23] {
                // Poison state/hist before every start=0 prompt to prove lazy per-head reset matches eager reset().
                for y in &mut m_fast.layers {
                    y.state.fill(9.25);
                    y.hist.fill(-4.5);
                }
                let prompt = &ids[..len];
                let (mut l_ref, mut l_fast) = (vec![0.0; vocab], vec![0.0; vocab]);
                assert!(
                    m_ref
                        .prefill(&mut p_ref, &mut l_ref, None, opts0, prompt, None, fast, &mut Timing::default())
                        .unwrap()
                );
                assert!(
                    m_fast
                        .prefill(
                            &mut p_fast,
                            &mut l_fast,
                            pool.as_ref(),
                            opts0,
                            prompt,
                            None,
                            fast,
                            &mut Timing::default()
                        )
                        .unwrap()
                );
                assert!(same(&l_ref, &l_fast), "prefill logits mismatch fast={fast} len={len}");
                for (l, (yr, yf)) in m_ref.layers.iter().zip(&m_fast.layers).enumerate() {
                    assert!(same(&yr.state, &yf.state), "state mismatch layer={l} fast={fast} len={len}");
                    assert!(same(&yr.hist, &yf.hist), "hist mismatch layer={l} fast={fast} len={len}");
                    if yr.full {
                        assert!(
                            same(&yr.k[..len * 16], &yf.k[..len * 16]),
                            "k mismatch layer={l} fast={fast} len={len}"
                        );
                        assert!(
                            same(&yr.v[..len * 16], &yf.v[..len * 16]),
                            "v mismatch layer={l} fast={fast} len={len}"
                        );
                    }
                }
                for (r, &tok) in cont.iter().enumerate() {
                    let pos = len + r;
                    m_ref
                        .forward(&mut p_ref, None, &mut l_ref, tok, pos, None, true, fast, &mut Timing::default())
                        .unwrap();
                    m_fast
                        .forward(
                            &mut p_fast,
                            pool.as_ref(),
                            &mut l_fast,
                            tok,
                            pos,
                            None,
                            true,
                            fast,
                            &mut Timing::default(),
                        )
                        .unwrap();
                    assert!(same(&l_ref, &l_fast), "decode logits mismatch fast={fast} len={len} step={r}");
                }

                // Greedy entry points must return identical first and continuation token IDs.
                let g_ref = m_ref
                    .prefill_greedy(&mut p_ref, None, opts0, prompt, None, fast, &mut Timing::default())
                    .unwrap()
                    .unwrap();
                let g_fast = m_fast
                    .prefill_greedy(&mut p_fast, pool.as_ref(), opts0, prompt, None, fast, &mut Timing::default())
                    .unwrap()
                    .unwrap();
                assert_eq!(g_ref, g_fast, "prefill_greedy mismatch fast={fast} len={len}");
                let d_ref =
                    m_ref.forward_greedy(&mut p_ref, None, g_ref, len, None, fast, &mut Timing::default()).unwrap();
                let d_fast = m_fast
                    .forward_greedy(&mut p_fast, pool.as_ref(), g_fast, len, None, fast, &mut Timing::default())
                    .unwrap();
                assert_eq!(d_ref, d_fast, "forward_greedy mismatch fast={fast} len={len}");
                assert_eq!(
                    d_fast,
                    argmax(&{
                        let mut check = vec![0.0; vocab];
                        m_ref
                            .prefill(&mut p_ref, &mut check, None, opts0, prompt, None, fast, &mut Timing::default())
                            .unwrap();
                        m_ref
                            .forward(&mut p_ref, None, &mut check, g_ref, len, None, true, fast, &mut Timing::default())
                            .unwrap();
                        check
                    })
                );
            }

            // Staged continuation (start = 16) must preserve state carried from chunk 0.
            let opts16 = prefill::Options {
                start: 16,
                split_rows: DEFAULT_PREFILL_SPLIT_ROWS,
                reference: false,
                chunked: false,
            };
            let (mut l_ref, mut l_fast) = (vec![0.0; vocab], vec![0.0; vocab]);
            m_ref.prefill(&mut p_ref, &mut l_ref, None, opts0, &ids[..16], None, fast, &mut Timing::default()).unwrap();
            m_ref
                .prefill(&mut p_ref, &mut l_ref, None, opts16, &ids[16..], None, fast, &mut Timing::default())
                .unwrap();
            m_fast
                .prefill(&mut p_fast, &mut l_fast, pool.as_ref(), opts0, &ids[..16], None, fast, &mut Timing::default())
                .unwrap();
            m_fast
                .prefill(
                    &mut p_fast,
                    &mut l_fast,
                    pool.as_ref(),
                    opts16,
                    &ids[16..],
                    None,
                    fast,
                    &mut Timing::default(),
                )
                .unwrap();
            assert!(same(&l_ref, &l_fast), "staged prefill logits mismatch fast={fast}");

            // The explicit reference setting must bypass the fast mixer's scratch.
            m_fast.delta = delta::Scratch::new(m_fast.s, 0);
            let forced = prefill::Options { reference: true, ..opts0 };
            m_ref.prefill(&mut p_ref, &mut l_ref, None, forced, &ids, None, fast, &mut Timing::default()).unwrap();
            m_fast
                .prefill(&mut p_fast, &mut l_fast, pool.as_ref(), forced, &ids, None, fast, &mut Timing::default())
                .unwrap();
            assert!(same(&l_ref, &l_fast), "forced reference logits mismatch fast={fast}");
        }
    }

    #[test]
    fn host_receipt_names_fallbacks() {
        let baseline = host_path(PathSwitch::Unset, Some("avx2"), true, 8);
        assert_eq!(baseline.to_string(), "path=qwen35_host mode=fast level=avx2 source=default");
        let off = host_path(PathSwitch::Off, Some("avx2"), true, 8);
        assert_eq!(off.to_string(), "path=qwen35_host mode=default level=reference source=env");
        let invalid = host_path(PathSwitch::Invalid, Some("avx2"), true, 8);
        assert_eq!((invalid.mode, invalid.level, invalid.reason), ("fast", "avx2", Some("invalid_value")));
        let fast = host_path(PathSwitch::On, Some("avx2"), true, 8);
        assert_eq!(fast.to_string(), "path=qwen35_host mode=fast level=avx2 source=env");
        for (switch, simd, linear, width, reason) in [
            (PathSwitch::On, None, true, 8, "simd_unavailable"),
            (PathSwitch::On, Some("avx2"), false, 8, "no_deltanet_layers"),
            (PathSwitch::On, Some("avx2"), true, 7, "deltanet_width"),
            (PathSwitch::Unset, None, true, 8, "simd_unavailable"),
            (PathSwitch::Invalid, None, true, 8, "simd_unavailable"),
        ] {
            let path = host_path(switch, simd, linear, width);
            assert_eq!((path.mode, path.level, path.reason), ("default", "reference", Some(reason)));
        }
    }

    #[test]
    fn decode_only_pack_populates_conv_taps_only_when_fast_host_enabled() {
        let (pack, vocab, width) = build_qwen35_fixture();
        let opts = ProjectorOptions {
            graphs: None,
            dense: Some(pack.0.join("dense.bf16")),
            host_fp32: None,
            prefill_size: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: false,
            outliers: false,
            fused_ffn: false,
            async_reap: false,
        };
        let mut p_ref = Projector::open(&pack.0, vocab, width, &opts).unwrap();
        let mut p_fast = Projector::open(&pack.0, vocab, width, &opts).unwrap();
        assert_eq!(p_ref.prefill_seq, 0);
        assert_eq!(p_fast.prefill_seq, 0);

        let mut m_ref = Qwen35::open_with_fast_host(&pack.0, &p_ref, 64, 1, PathSwitch::Off, None).unwrap();
        let mut m_fast = Qwen35::open_with_fast_host(&pack.0, &p_fast, 64, 4, PathSwitch::On, Some("avx2")).unwrap();
        for y in &m_ref.layers {
            assert!(y.conv_taps.is_empty(), "decode-only pack must not allocate conv_taps when fast_host=false");
        }
        for y in &m_fast.layers {
            if y.full {
                assert!(y.conv_taps.is_empty());
            } else {
                assert_eq!(y.conv_taps.len(), y.conv_w.len());
                assert!(!y.conv_taps.is_empty());
            }
        }

        let pool = crate::pool(4).unwrap();
        let same =
            |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        let tokens = [3usize, 15, 26, 5, 31, 11];
        for fast in [false, true] {
            p_ref.set_fast(fast);
            p_fast.set_fast(fast);
            let (mut l_ref, mut l_fast) = (vec![0.0; vocab], vec![0.0; vocab]);
            for (pos, &tok) in tokens.iter().enumerate() {
                m_ref
                    .forward(&mut p_ref, None, &mut l_ref, tok, pos, None, true, fast, &mut Timing::default())
                    .unwrap();
                m_fast
                    .forward(
                        &mut p_fast,
                        pool.as_ref(),
                        &mut l_fast,
                        tok,
                        pos,
                        None,
                        true,
                        fast,
                        &mut Timing::default(),
                    )
                    .unwrap();
                assert!(same(&l_ref, &l_fast), "decode-only logits mismatch fast={fast} pos={pos}");
            }
        }
    }

    #[test]
    fn qwen35_rejects_invalid_attention_dims_and_out_proj_width() {
        let open = |pack: &TempPack, vocab: usize, width: usize| -> Result<Qwen35> {
            let opts = ProjectorOptions {
                graphs: None,
                dense: Some(pack.0.join("dense.bf16")),
                host_fp32: None,
                prefill_size: None,
                submission: Submission::Automatic,
                spin_us: 0,
                batch: false,
                prefill: false,
                outliers: false,
                fused_ffn: false,
                async_reap: false,
            };
            let proj = Projector::open(&pack.0, vocab, width, &opts)?;
            Qwen35::open(&pack.0, &proj, 64, 1)
        };

        // Self-consistent packs whose invalid attention geometry must be rejected at open time.
        {
            let (pack, vocab, width) = build_qwen35_fixture();
            let dims = fs::read_to_string(pack.0.join("dims.txt")).unwrap().replace("kv_heads 2\n", "kv_heads 0\n");
            fs::write(pack.0.join("dims.txt"), dims).unwrap();
            let graphs =
                fs::read_to_string(pack.0.join("graphs.txt")).unwrap().replace("l01_in 128 96\n", "l01_in 128 64\n");
            fs::write(pack.0.join("graphs.txt"), graphs).unwrap();
            let mut dense = fs::read(pack.0.join("dense.bf16")).unwrap();
            dense.truncate(dense.len() - 32 * width * 2);
            fs::write(pack.0.join("dense.bf16"), dense).unwrap();
            let err = open(&pack, vocab, width).err().expect("expected kv_heads 0 to fail");
            assert!(err.to_string().contains("invalid qwen35 attention dimensions"), "{err}");
        }
        {
            let (pack, vocab, width) = build_qwen35_fixture();
            let dims = fs::read_to_string(pack.0.join("dims.txt")).unwrap().replace("heads 4\n", "heads 5\n");
            fs::write(pack.0.join("dims.txt"), dims).unwrap();
            let graphs = fs::read_to_string(pack.0.join("graphs.txt"))
                .unwrap()
                .replace("l01_in 128 96\n", "l01_in 128 112\n")
                .replace("l01_out 32 128\n", "l01_out 40 128\n");
            fs::write(pack.0.join("graphs.txt"), graphs).unwrap();
            let mut dense = fs::read(pack.0.join("dense.bf16")).unwrap();
            dense.resize(dense.len() + 24 * width * 2, 0);
            fs::write(pack.0.join("dense.bf16"), dense).unwrap();
            let err = open(&pack, vocab, width).err().expect("expected heads 5 to fail");
            assert!(err.to_string().contains("invalid qwen35 attention dimensions"), "{err}");
        }
        {
            let (pack, vocab, width) = build_qwen35_fixture();
            let mut host = fs::read(pack.0.join("host.f32")).unwrap();
            let old_n = host.len() / 4;
            for _ in 0..6 {
                host.extend_from_slice(&1.0f32.to_le_bytes());
            }
            fs::write(pack.0.join("host.f32"), host).unwrap();
            let dims = fs::read_to_string(pack.0.join("dims.txt"))
                .unwrap()
                .replace("rotary_dim 4\n", "rotary_dim 16\n")
                .replace(&format!("host_floats {old_n}\n"), &format!("host_floats {}\n", old_n + 6));
            fs::write(pack.0.join("dims.txt"), dims).unwrap();
            let err = open(&pack, vocab, width).err().expect("expected rotary_dim 16 to fail");
            assert!(err.to_string().contains("invalid qwen35 attention dimensions"), "{err}");
        }

        // Oversized l00_out input width must be rejected at open time.
        let (pack, vocab, width) = build_qwen35_fixture();
        let graphs = fs::read_to_string(pack.0.join("graphs.txt")).unwrap().replace("l00_out 32 ", "l00_out 64 ");
        fs::write(pack.0.join("graphs.txt"), graphs).unwrap();
        let extra = vec![0u8; 32 * width * 2];
        let mut dense = fs::read(pack.0.join("dense.bf16")).unwrap();
        dense.extend_from_slice(&extra);
        fs::write(pack.0.join("dense.bf16"), dense).unwrap();
        let err = open(&pack, vocab, width).err().expect("expected oversized l00_out to fail");
        assert!(err.to_string().contains("qwen35 out-proj cols mismatch"), "{err}");
    }
}
