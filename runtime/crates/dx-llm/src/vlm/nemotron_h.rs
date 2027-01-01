// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Nemotron-H: separate Mamba2, grouped-query attention and squared-ReLU blocks.
//!
//! The Mamba state is `[head, head_dim, state_dim]`.  The prompt kernel uses
//! the lower-triangular state-space-duality factorization within each chunk;
//! each head owns its state and output, including when scheduled on a pool.

use super::math::{KvValue, attend_cached, rms, silu, softplus};
use super::{Common, Dims, Projector, for_heads};
use crate::step_a::NormSlot;
use crate::{Error, Result, RowSink, Timing};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::path::Path;

#[derive(Clone, Copy, Debug)]
struct Shape {
    d: usize,
    f: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    mh: usize,
    md: usize,
    state: usize,
    groups: usize,
    kernel: usize,
    chunk_size: usize,
    inner: usize,
    conv: usize,
    eps: f32,
    context: usize,
}

impl Shape {
    fn from_dims(d: &Dims, context: usize) -> Result<Self> {
        let (width, f, heads, kv, hd) =
            (d.usize("width")?, d.usize("ffn")?, d.usize("heads")?, d.usize("kv_heads")?, d.usize("head_dim")?);
        let (mh, md, state, groups, kernel) = (
            d.usize("mamba_heads")?,
            d.usize("mamba_head_dim")?,
            d.usize("state_dim")?,
            d.usize("mamba_groups")?,
            d.usize("conv_kernel")?,
        );
        let chunk_size = if d.has("chunk_size") { d.usize("chunk_size")? } else { 128 };
        let eps = d.f32("eps")?;
        if [width, f, heads, kv, hd, mh, md, state, groups, kernel, chunk_size, context].contains(&0)
            || [width, f, heads, kv, hd, mh, md, state, groups, kernel, context].iter().any(|&v| v > (1 << 24))
            || heads % kv != 0
            || mh % groups != 0
            || !eps.is_finite()
            || eps <= 0.0
        {
            return Err(Error::runtime("invalid nemotron_h dimensions"));
        }
        if d.has("position_encoding") && d.text("position_encoding")? != "none" {
            return Err(Error::runtime("nemotron_h requires position_encoding none"));
        }
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or_else(|| Error::runtime("nemotron_h dimension overflow"));
        let inner = mul(mh, md)?;
        let conv = mul(mul(groups, state)?, 2)?
            .checked_add(inner)
            .ok_or_else(|| Error::runtime("nemotron_h dimension overflow"))?;
        // Check every allocation and projection width before using the shape.
        let _ = (
            mul(mul(mh, md)?, state)?,
            mul(mul(context, kv)?, hd)?,
            mul(heads, hd)?,
            mul(heads, context)?,
            mul(heads.checked_add(mul(kv, 2)?).ok_or_else(|| Error::runtime("nemotron_h dimension overflow"))?, hd)?,
            mul(conv, kernel)?,
            inner
                .checked_add(conv)
                .and_then(|v| v.checked_add(mh))
                .ok_or_else(|| Error::runtime("nemotron_h dimension overflow"))?,
        );
        Ok(Self { d: width, f, heads, kv, hd, mh, md, state, groups, kernel, chunk_size, inner, conv, eps, context })
    }
}

struct Mamba {
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    neg_a: Vec<f32>,
    skip: Vec<f32>,
    dt_bias: Vec<f32>,
    gate_norm: Vec<f32>,
    history: Vec<f32>,
    state: Vec<f32>,
}

struct Kv<T> {
    keys: Vec<T>,
    values: Vec<T>,
}

impl<T: KvValue> Kv<T> {
    fn new(elements: usize) -> Self {
        Self { keys: vec![T::default(); elements], values: vec![T::default(); elements] }
    }

    fn bytes(&self) -> u64 {
        (2 * self.keys.len() * size_of::<T>()) as u64
    }

    fn clear(&mut self) {
        self.keys.fill(T::default());
        self.values.fill(T::default());
    }
}

enum KvCache {
    Fp32(Kv<f32>),
    Bf16(Kv<u16>),
}

enum Block {
    Mamba(Mamba),
    Attention(KvCache),
    Mlp,
}

struct Layer {
    norm: Vec<f32>,
    first: usize,
    second: usize,
    fused: Option<usize>,
    block: Block,
}

pub struct NemotronH {
    common: Common,
    s: Shape,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    hidden: Vec<f32>,
    pub vocab: usize,
    pub eos: Vec<i64>,
    pub kv_bytes: u64,
    pub mamba_state_bytes: u64,
    pub embedding_bytes: u64,
    pub host_bytes: u64,
    pub naive: bool,
}

fn graph(proj: &Projector, name: &str, input: usize, output: usize) -> Result<usize> {
    let id = proj.id(name)?;
    let g = &proj.graphs[id];
    if g.head || g.input != input || g.output != output {
        return Err(Error::runtime(format!("graph {name} shape mismatch")));
    }
    Ok(id)
}

fn layer_types(d: &Dims) -> Result<Vec<u8>> {
    if d.at("layer_types")?.len() != 1 {
        return Err(Error::runtime("nemotron_h layer_types must be a single string"));
    }
    let types = d.text("layer_types")?.into_bytes();
    if types.len() != d.usize("layers")? || types.is_empty() || types.iter().any(|c| !matches!(c, b'M' | b'*' | b'-')) {
        return Err(Error::runtime("nemotron_h layer_types must contain one of M, *, - for every layer"));
    }
    Ok(types)
}

impl NemotronH {
    pub fn open(pack: &Path, proj: &mut Projector, context: usize) -> Result<Self> {
        let mut common = Common::open_with_embedding(pack, proj.fp32.is_some())?;
        let s = Shape::from_dims(&common.dims, context)?;
        let types = layer_types(&common.dims)?;
        let vocab = common.dims.usize("vocab")?;
        let eos = common.dims.list("eos")?;
        let eos_count = common.dims.usize("eos")?;
        if vocab == 0 || eos.is_empty() || eos.len() != eos_count || eos.iter().any(|&v| v < 0 || v as usize >= vocab) {
            return Err(Error::runtime("invalid nemotron_h vocabulary or eos"));
        }
        let mut layers = Vec::with_capacity(types.len());
        let (mut kv_bytes, mut mamba_state_bytes) = (0, 0);
        for (i, kind) in types.into_iter().enumerate() {
            let norm = common.take(s.d)?;
            let prefix = format!("l{i:02}");
            let (first, second, block) = match kind {
                b'M' => {
                    let first = graph(proj, &format!("{prefix}_in"), s.d, s.inner + s.conv + s.mh)?;
                    let second = graph(proj, &format!("{prefix}_out"), s.inner, s.d)?;
                    let conv_w = common.take(s.conv * s.kernel)?;
                    let conv_b = common.take(s.conv)?;
                    let neg_a: Vec<f32> = common.take(s.mh)?.into_iter().map(|v| -v.exp()).collect();
                    if neg_a.iter().any(|v| !v.is_finite()) {
                        return Err(Error::runtime("non-finite exp(A_log)"));
                    }
                    let skip = common.take(s.mh)?;
                    let dt_bias = common.take(s.mh)?;
                    let gate_norm = common.take(s.inner)?;
                    let history = vec![0.0; s.conv * (s.kernel - 1)];
                    let state = vec![0.0; s.inner * s.state];
                    mamba_state_bytes += (size_of_val(history.as_slice()) + size_of_val(state.as_slice())) as u64;
                    (
                        first,
                        second,
                        Block::Mamba(Mamba { conv_w, conv_b, neg_a, skip, dt_bias, gate_norm, history, state }),
                    )
                }
                b'*' => {
                    let first = graph(proj, &format!("{prefix}_qkv"), s.d, (s.heads + 2 * s.kv) * s.hd)?;
                    let second = graph(proj, &format!("{prefix}_o"), s.heads * s.hd, s.d)?;
                    let elements = s.context * s.kv * s.hd;
                    let cache = if proj.fp32.is_some() {
                        let cache = Kv::new(elements);
                        kv_bytes += cache.bytes();
                        KvCache::Fp32(cache)
                    } else {
                        let cache = Kv::new(elements);
                        kv_bytes += cache.bytes();
                        KvCache::Bf16(cache)
                    };
                    (first, second, Block::Attention(cache))
                }
                b'-' => (
                    graph(proj, &format!("{prefix}_up"), s.d, s.f)?,
                    graph(proj, &format!("{prefix}_down"), s.f, s.d)?,
                    Block::Mlp,
                ),
                _ => unreachable!(),
            };
            let fused = proj.fused_ffn(i);
            if fused.is_some() && !matches!(block, Block::Mlp) {
                return Err(Error::runtime(format!("fused FFN on non-MLP block {prefix}")));
            }
            if let Some(g) = fused
                && (proj.graphs[g].input != s.d || proj.graphs[g].output != s.d)
            {
                return Err(Error::runtime(format!("fused FFN shape mismatch {prefix}")));
            }
            layers.push(Layer { norm, first, second, fused, block });
        }
        let mut expected_head = 0;
        let mut saw_head = false;
        let mut rows = 0usize;
        for g in proj.graphs.iter().filter(|g| g.seq == 1 && !g.fused) {
            if g.head {
                saw_head = true;
                if g.name != format!("head{expected_head:02}") || g.input != s.d {
                    return Err(Error::runtime("head shards must be consecutive and have width inputs"));
                }
                rows = rows.checked_add(g.output).ok_or_else(|| Error::runtime("head size overflow"))?;
                expected_head += 1;
            } else if saw_head {
                return Err(Error::runtime("head shards must be last in graphs.txt"));
            } else if !layers
                .iter()
                .any(|l| proj.graphs[l.first].name == g.name || proj.graphs[l.second].name == g.name)
            {
                return Err(Error::runtime(format!("unexpected body graph {}", g.name)));
            }
        }
        if !saw_head || rows != vocab {
            return Err(Error::runtime("head shards do not cover vocabulary"));
        }
        // A size listed for any block must list matching copies of both projections of every block.
        if proj.prefill_seq > 0 {
            for seq in [16, 128] {
                let any = layers.iter().any(|l| proj.has(&format!("{}_p{seq}", proj.graphs[l.first].name)));
                if any {
                    for layer in &layers {
                        for &g in &[layer.first, layer.second] {
                            let base = &proj.graphs[g];
                            let id = proj.id(&format!("{}_p{seq}", base.name))?;
                            let pg = &proj.graphs[id];
                            if pg.input != base.input || pg.output != base.output || pg.seq != seq {
                                return Err(Error::runtime(format!("prefill graph shape mismatch {}", pg.name)));
                            }
                        }
                    }
                }
            }
        }
        let final_norm = common.take(s.d)?;
        common.finish()?;
        let host_bytes = size_of_val(common.host.as_slice()) as u64;
        common.host = Vec::new();
        let embedding_bytes = common.embedding_bytes();
        Ok(Self {
            common,
            s,
            layers,
            final_norm,
            hidden: vec![0.0; s.d],
            vocab,
            eos,
            kv_bytes,
            mamba_state_bytes,
            embedding_bytes,
            host_bytes,
            naive: false,
        })
    }

    fn reset(&mut self) {
        for layer in &mut self.layers {
            match &mut layer.block {
                Block::Mamba(m) => {
                    m.state.fill(0.0);
                    m.history.fill(0.0);
                }
                Block::Attention(KvCache::Fp32(cache)) => cache.clear(),
                Block::Attention(KvCache::Bf16(cache)) => cache.clear(),
                Block::Mlp => {}
            }
        }
    }

    fn forward_body(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        token: usize,
        pos: usize,
        timing: &mut Timing,
    ) -> Result<()> {
        if pos == 0 {
            self.reset();
        }
        let step_a = proj.has_step_a();
        if step_a {
            proj.step_a_embed(token, &mut self.hidden, timing)?;
        } else {
            self.common.lookup(token, &mut self.hidden, 1.0)?;
        }
        let s = self.s;
        let mut x = vec![0.0; s.d];
        let mut o = vec![0.0; s.d];
        for (l, layer) in self.layers.iter_mut().enumerate() {
            if step_a {
                proj.step_a_rmsnorm(l, NormSlot::In, &self.hidden, &mut x, timing)?;
            } else {
                rms(&self.hidden, Some(&layer.norm), &mut x, s.eps);
            }
            if let Some(g) = layer.fused {
                proj.run_raw(g, &x, &mut o, timing)?;
            } else {
                let mut first = vec![0.0; proj.graphs[layer.first].output];
                proj.run_on(layer.first, &x, &mut first, pool, timing)?;
                let core = mix(s, &mut layer.block, &first, 1, pos, false, pool);
                proj.run_on(layer.second, &core, &mut o, pool, timing)?;
            }
            if step_a {
                proj.step_a_residual_add_in_place(&mut self.hidden, &o, timing)?;
            } else {
                for (h, &v) in self.hidden.iter_mut().zip(&o) {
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
        logits: &mut [f32],
        pool: Option<&ThreadPool>,
        token: usize,
        pos: usize,
        predict: bool,
        timing: &mut Timing,
    ) -> Result<()> {
        self.forward_body(proj, pool, token, pos, timing)?;
        if predict {
            self.predict(proj, pool, &self.hidden, logits, timing)?;
        }
        Ok(())
    }

    pub fn forward_greedy(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        token: usize,
        pos: usize,
        timing: &mut Timing,
    ) -> Result<usize> {
        self.forward_body(proj, pool, token, pos, timing)?;
        if proj.has_step_a() {
            return proj.step_a_head_argmax(&self.hidden, false, timing);
        }
        let mut x = vec![0.0; self.s.d];
        rms(&self.hidden, Some(&self.final_norm), &mut x, self.s.eps);
        proj.head_argmax(&x, timing)
    }

    fn predict(
        &self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        hidden: &[f32],
        logits: &mut [f32],
        timing: &mut Timing,
    ) -> Result<()> {
        let mut x = vec![0.0; self.s.d];
        if proj.has_step_a() {
            proj.step_a_final_norm(hidden, &mut x, timing)?;
        } else {
            rms(hidden, Some(&self.final_norm), &mut x, self.s.eps);
        }
        proj.head_on(&x, logits, pool, timing)
    }

    fn prefill_chunk(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        pos: usize,
        seq: usize,
        timing: &mut Timing,
    ) -> Result<Vec<f32>> {
        let (s, n) = (self.s, tokens.len());
        let mut hidden = vec![0.0; n * s.d];
        for (row, &token) in hidden.chunks_exact_mut(s.d).zip(tokens) {
            self.common.lookup(token, row, 1.0)?;
        }
        for layer in &mut self.layers {
            let mut x = vec![0.0; n * s.d];
            for (src, dst) in hidden.chunks_exact(s.d).zip(x.chunks_exact_mut(s.d)) {
                rms(src, Some(&layer.norm), dst, s.eps);
            }
            let first = proj.id(&format!("{}_p{seq}", proj.graphs[layer.first].name))?;
            let second = proj.id(&format!("{}_p{seq}", proj.graphs[layer.second].name))?;
            let mut input = vec![0.0; n * proj.graphs[first].output];
            proj.run_batch_on(first, &x, n, &mut input, pool, timing)?;
            let core = mix(s, &mut layer.block, &input, n, pos, !self.naive, pool);
            let mut o = vec![0.0; n * s.d];
            proj.run_batch_on(second, &core, n, &mut o, pool, timing)?;
            for (h, v) in hidden.iter_mut().zip(o) {
                *h += v;
            }
        }
        Ok(hidden)
    }

    pub fn prefill(
        &mut self,
        proj: &mut Projector,
        logits: &mut [f32],
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        mut sink: Option<RowSink<'_>>,
        timing: &mut Timing,
    ) -> Result<bool> {
        if tokens.is_empty() || tokens.len() > self.s.context {
            return Err(Error::invalid("invalid prompt length"));
        }
        let prefix = &proj.graphs[self.layers[0].first].name;
        let available: Vec<usize> = [128, 16].into_iter().filter(|s| proj.has(&format!("{prefix}_p{s}"))).collect();
        if available.is_empty() {
            return Ok(false);
        }
        self.reset();
        let mut pos = 0;
        while pos < tokens.len() {
            let remaining = tokens.len() - pos;
            let seq = available.iter().copied().find(|&s| s <= remaining).unwrap_or(*available.last().unwrap());
            let n = remaining.min(seq);
            let hidden = self.prefill_chunk(proj, pool, &tokens[pos..pos + n], pos, seq, timing)?;
            if let Some(sink) = &mut sink {
                for (row, hidden) in hidden.chunks_exact(self.s.d).enumerate() {
                    self.predict(proj, pool, hidden, logits, timing)?;
                    sink(pos + row, logits)?;
                }
            } else if pos + n == tokens.len() {
                self.predict(proj, pool, &hidden[(n - 1) * self.s.d..], logits, timing)?;
            }
            pos += n;
        }
        Ok(true)
    }
}

/// Causal depthwise convolution, weight taps ordered oldest to newest as in Conv1d.
fn convolution(s: Shape, m: &mut Mamba, input: &[f32], n: usize, pos: usize) -> Vec<f32> {
    let stride = s.inner + s.conv + s.mh;
    let history = s.kernel - 1;
    let mut out = vec![0.0; n * s.conv];
    for t in 0..n {
        let p = pos + t;
        let row = &input[t * stride + s.inner..t * stride + s.inner + s.conv];
        let first = p.saturating_sub(history);
        for ch in 0..s.conv {
            let mut acc = 0.0;
            for j in first..p {
                acc += m.history[j % history * s.conv + ch] * m.conv_w[ch * s.kernel + history - (p - j)];
            }
            acc += row[ch] * m.conv_w[ch * s.kernel + history];
            out[t * s.conv + ch] = silu(acc + m.conv_b[ch]);
        }
        if history > 0 {
            let offset = p % history * s.conv;
            m.history[offset..offset + s.conv].copy_from_slice(row);
        }
    }
    out
}

fn gated_norm(core: &mut [f32], z: &[f32], weights: &[f32], group_size: usize, eps: f32) {
    for (v, &gate) in core.iter_mut().zip(z) {
        *v *= silu(gate);
    }
    for (group, w) in core.chunks_exact_mut(group_size).zip(weights.chunks_exact(group_size)) {
        super::math::rms_in_place(group, Some(w), eps);
    }
}

fn relu2(x: f32) -> f32 {
    let x = x.max(0.0);
    x * x
}

fn mix(
    s: Shape,
    block: &mut Block,
    input: &[f32],
    n: usize,
    pos: usize,
    ssd: bool,
    pool: Option<&ThreadPool>,
) -> Vec<f32> {
    match block {
        Block::Mamba(m) => {
            let conv = convolution(s, m, input, n, pos);
            let mut by_head = vec![0.0; s.mh * n * s.md];
            // Borrow the immutable parameters separately from the mutable state.
            let params = MambaParams { neg_a: &m.neg_a, skip: &m.skip, dt_bias: &m.dt_bias };
            let stride = s.inner + s.conv + s.mh;
            let run = |h: usize, state: &mut [f32], out: &mut [f32]| {
                if ssd {
                    let mut first = 0;
                    while first < n {
                        let start = pos + first;
                        let rows = (n - first).min(s.chunk_size - start % s.chunk_size);
                        let end = first + rows;
                        ssd_head_params(
                            s,
                            params,
                            &conv[first * s.conv..end * s.conv],
                            &input[first * stride..end * stride],
                            rows,
                            h,
                            state,
                            &mut out[first * s.md..end * s.md],
                            start == 0,
                        );
                        first = end;
                    }
                } else {
                    recurrent_head_params(s, params, &conv, input, n, h, state, out);
                }
            };
            let state_width = s.md * s.state;
            if let Some(pool) = pool {
                pool.install(|| {
                    m.state
                        .par_chunks_mut(state_width)
                        .zip(by_head.par_chunks_mut(n * s.md))
                        .enumerate()
                        .for_each(|(h, (state, out))| run(h, state, out))
                });
            } else {
                for (h, (state, out)) in m.state.chunks_mut(state_width).zip(by_head.chunks_mut(n * s.md)).enumerate() {
                    run(h, state, out);
                }
            }
            let mut core = vec![0.0; n * s.inner];
            for t in 0..n {
                for h in 0..s.mh {
                    core[t * s.inner + h * s.md..t * s.inner + (h + 1) * s.md]
                        .copy_from_slice(&by_head[h * n * s.md + t * s.md..h * n * s.md + (t + 1) * s.md]);
                }
                gated_norm(
                    &mut core[t * s.inner..(t + 1) * s.inner],
                    &input[t * stride..t * stride + s.inner],
                    &m.gate_norm,
                    s.inner / s.groups,
                    s.eps,
                );
            }
            core
        }
        Block::Attention(KvCache::Fp32(cache)) => attention(s, cache, input, n, pos, pool),
        Block::Attention(KvCache::Bf16(cache)) => attention(s, cache, input, n, pos, pool),
        Block::Mlp => input.iter().map(|&v| relu2(v)).collect(),
    }
}

fn attention<T: KvValue>(
    s: Shape,
    cache: &mut Kv<T>,
    input: &[f32],
    n: usize,
    pos: usize,
    pool: Option<&ThreadPool>,
) -> Vec<f32> {
    let (qw, kw) = (s.heads * s.hd, s.kv * s.hd);
    let stride = qw + 2 * kw;
    let mut by_head = vec![0.0; n * qw];
    let mut probs = vec![0.0; s.heads * (pos + n)];
    for (t, row) in input.chunks_exact(stride).enumerate() {
        let p = pos + t;
        let (k, v) = row[qw..].split_at(kw);
        for (dst, &x) in cache.keys[p * kw..(p + 1) * kw].iter_mut().zip(k) {
            *dst = T::encode(x);
        }
        for (dst, &x) in cache.values[p * kw..(p + 1) * kw].iter_mut().zip(v) {
            *dst = T::encode(x);
        }
    }
    // Each head has private scratch and reads cache positions up to its query.
    let scale = 1.0 / (s.hd as f32).sqrt();
    for_heads(pool, &mut by_head, n * s.hd, &mut probs, pos + n, |h, out, pbuf| {
        let g = h / (s.heads / s.kv) * s.hd;
        for (t, (row, dst)) in input.chunks_exact(stride).zip(out.chunks_exact_mut(s.hd)).enumerate() {
            attend_cached(
                &row[h * s.hd..(h + 1) * s.hd],
                &cache.keys[g..],
                &cache.values[g..],
                kw,
                s.context,
                pos + t,
                s.context,
                scale,
                pbuf,
                dst,
            );
        }
    });
    let mut core = vec![0.0; n * qw];
    for (h, rows) in by_head.chunks_exact(n * s.hd).enumerate() {
        for (row, dst) in rows.chunks_exact(s.hd).zip(core.chunks_exact_mut(qw)) {
            dst[h * s.hd..(h + 1) * s.hd].copy_from_slice(row);
        }
    }
    core
}

#[derive(Clone, Copy)]
struct MambaParams<'a> {
    neg_a: &'a [f32],
    skip: &'a [f32],
    dt_bias: &'a [f32],
}

#[allow(clippy::too_many_arguments)]
fn recurrent_head_params(
    s: Shape,
    m: MambaParams<'_>,
    conv: &[f32],
    input: &[f32],
    n: usize,
    h: usize,
    state: &mut [f32],
    out: &mut [f32],
) {
    let stride = s.inner + s.conv + s.mh;
    let group = h / (s.mh / s.groups);
    for t in 0..n {
        let row = &conv[t * s.conv..(t + 1) * s.conv];
        let b = &row[s.inner + group * s.state..s.inner + (group + 1) * s.state];
        let c0 = s.inner + s.groups * s.state + group * s.state;
        let c = &row[c0..c0 + s.state];
        let dt = softplus(input[t * stride + s.inner + s.conv + h] + m.dt_bias[h]);
        let a = (m.neg_a[h] * dt).exp();
        for d in 0..s.md {
            let x = row[h * s.md + d];
            let dx = dt * x;
            let mut y = 0.0;
            for j in 0..s.state {
                let v = &mut state[d * s.state + j];
                *v = a * *v + dx * b[j];
                y += *v * c[j];
            }
            out[t * s.md + d] = y + m.skip[h] * x;
        }
    }
}

/// Intra-chunk lower-triangular C·B and decay, plus the incoming and final states.
#[allow(clippy::too_many_arguments)]
fn ssd_head_params(
    s: Shape,
    m: MambaParams<'_>,
    conv: &[f32],
    input: &[f32],
    n: usize,
    h: usize,
    state: &mut [f32],
    out: &mut [f32],
    zero_initial: bool,
) {
    let stride = s.inner + s.conv + s.mh;
    let group = h / (s.mh / s.groups);
    let (bo, co) = (s.inner + group * s.state, s.inner + s.groups * s.state + group * s.state);
    let mut dt = vec![0.0; n];
    let mut a = vec![0.0; n];
    for t in 0..n {
        dt[t] = softplus(input[t * stride + s.inner + s.conv + h] + m.dt_bias[h]);
        a[t] = (m.neg_a[h] * dt[t]).exp();
    }
    let mut weights = vec![0.0; n * n];
    let mut incoming = 1.0;
    for t in 0..n {
        incoming *= a[t];
        let c = &conv[t * s.conv + co..t * s.conv + co + s.state];
        for d in 0..s.md {
            let mut initial = 0.0;
            if !zero_initial {
                for j in 0..s.state {
                    initial += state[d * s.state + j] * c[j];
                }
            }
            out[t * s.md + d] = initial * incoming + m.skip[h] * conv[t * s.conv + h * s.md + d];
        }
        let mut decay = 1.0;
        for u in (0..=t).rev() {
            let b = &conv[u * s.conv + bo..u * s.conv + bo + s.state];
            let mut cb = 0.0;
            for j in 0..s.state {
                cb += c[j] * b[j];
            }
            weights[t * n + u] = (cb * decay) * dt[u];
            decay *= a[u];
        }
        for u in 0..=t {
            let w = weights[t * n + u];
            for d in 0..s.md {
                out[t * s.md + d] += w * conv[u * s.conv + h * s.md + d];
            }
        }
    }
    let mut tail = vec![0.0; n];
    let mut decay = 1.0;
    for t in (0..n).rev() {
        tail[t] = decay * dt[t];
        decay *= a[t];
    }
    for d in 0..s.md {
        for j in 0..s.state {
            let mut v = state[d * s.state + j] * decay;
            for t in 0..n {
                v += (tail[t] * conv[t * s.conv + h * s.md + d]) * conv[t * s.conv + bo + j];
            }
            state[d * s.state + j] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Submission;
    use crate::test_dxnn::write_dxnn;
    use crate::vlm::{PAGE, ProjectorOptions, RESIDENT_LIMIT, Vlm};
    use std::io::Write as _;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct Fixture {
        path: PathBuf,
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.path).unwrap();
        }
    }
    fn floats(path: &Path, values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }

    fn random(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((*seed >> 8) as f32 / 16_777_216.0 - 0.5) * 2.0
    }
    fn shape() -> Shape {
        Shape {
            d: 8,
            f: 12,
            heads: 4,
            kv: 2,
            hd: 2,
            mh: 4,
            md: 2,
            state: 3,
            groups: 2,
            kernel: 3,
            chunk_size: 128,
            inner: 8,
            conv: 20,
            eps: 1e-5,
            context: 160,
        }
    }
    fn fixture() -> Fixture {
        let path = std::env::temp_dir().join(format!(
            "dx-nemotron-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        let dims = "kind nemotron_h\nlayers 5\nwidth 8\nffn 12\nheads 4\nkv_heads 2\nhead_dim 2\nmamba_heads 4\nmamba_head_dim 2\nstate_dim 3\nmamba_groups 2\nconv_kernel 3\neps 0.00001\nposition_encoding none\nvocab 11\neos 1 2\nlayer_types M*-M-\nhost_floats 248\n";
        std::fs::write(path.join("dims.txt"), dims).unwrap();
        let graphs = "l00_in 8 32\nl00_out 8 8\nl01_qkv 8 16\nl01_o 8 8\nl02_up 8 12\nl02_down 12 8\nl03_in 8 32\nl03_out 8 8\nl04_up 8 12\nl04_down 12 8\nhead00 8 5\nhead01 8 6\n";
        std::fs::write(path.join("graphs.txt"), graphs).unwrap();
        let mut seed = 0x1234_5678;
        let mut host = Vec::new();
        for (l, kind) in "M*-M-".bytes().enumerate() {
            host.extend((0..8).map(|_| 0.9 + 0.1 * random(&mut seed)));
            if kind == b'M' {
                host.extend((0..60).map(|_| 0.35 * random(&mut seed)));
                host.extend((0..20).map(|_| 0.1 * random(&mut seed)));
                host.extend((0..4).map(|_| -1.5 + 0.1 * random(&mut seed)));
                host.extend((0..4).map(|_| 0.7 + 0.1 * random(&mut seed)));
                host.extend((0..4).map(|_| -1.0 + 0.1 * random(&mut seed)));
                host.extend((0..8).map(|i| 0.5 + l as f32 * 0.1 + i as f32 * 0.01));
            }
        }
        host.extend((0..8).map(|_| 0.9 + 0.1 * random(&mut seed)));
        assert_eq!(host.len(), 248);
        floats(&path.join("host.f32"), &host);
        let mut embed = Vec::new();
        for _ in 0..11 * 8 {
            let value = 0.5 * random(&mut seed);
            embed.extend_from_slice(&((value.to_bits() >> 16) as u16).to_le_bytes());
        }
        std::fs::write(path.join("embed.bf16"), embed).unwrap();
        let count: usize = graphs
            .lines()
            .map(|line| {
                let v: Vec<&str> = line.split_whitespace().collect();
                v[1].parse::<usize>().unwrap() * v[2].parse::<usize>().unwrap()
            })
            .sum();
        let weights: Vec<f32> = (0..count).map(|_| 0.12 * random(&mut seed)).collect();
        floats(&path.join("weights.f32"), &weights);
        Fixture { path }
    }
    fn options(f: &Fixture) -> ProjectorOptions {
        ProjectorOptions {
            graphs: None,
            dense: None,
            host_fp32: Some(f.path.join("weights.f32")),
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: true,
            prefill_size: None,
            outliers: false,
            fused_ffn: false,
            async_reap: false,
        }
    }
    fn open(f: &Fixture, threads: usize) -> Result<Vlm> {
        let proj = Projector::open(&f.path, 11, 8, &options(f))?;
        Vlm::open(&f.path, proj, 160, threads)
    }

    fn mock_projector(f: &Fixture) -> Projector {
        let mut p = Projector::open(&f.path, 11, 8, &options(f)).unwrap();
        let weights = p.fp32.take().unwrap().values().to_vec();
        let up = p.id("l02_up").unwrap();
        let down = p.id("l02_down").unwrap();
        let fused = p.graphs.len();
        let mut graph = p.graphs[up].clone();
        graph.name = "l02_ffn".to_owned();
        graph.output = graph.input;
        graph.fused = true;
        p.index.insert(graph.name.clone(), fused);
        p.graphs.push(graph);
        p.fp32_off.push(0);
        p.scales.clear();
        p.scale_off.clear();
        for g in &p.graphs {
            p.scale_off.push(p.scales.len());
            p.scales.extend((0..g.input).map(|i| 0.6 + 0.1 * (i % 5) as f32));
            p.scales.extend((0..g.output).map(|i| 0.8 + 0.05 * (i % 7) as f32));
        }
        p.outlier_k = vec![0; p.graphs.len()];
        p.outlier_wt = vec![None; p.graphs.len()];
        p.sid = (0..p.graphs.len()).map(Some).collect();
        let max_input = p.graphs.iter().map(|g| g.input * g.seq).max().unwrap();
        let max_output = p.graphs.iter().map(|g| g.padded * g.seq).max().unwrap();
        p.batch_in.resize(max_input, 0.0);
        p.batch_out.resize(max_output, 0.0);
        p.nemotron_mock = Some(super::super::MockDevice {
            weights,
            offsets: p.fp32_off.clone(),
            fused: [(fused, (up, down))].into_iter().collect(),
        });
        p
    }
    fn maximum(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn ssd_matches_recurrence_with_nonzero_incoming_state() {
        let s = shape();
        let mut seed = 91;
        for n in [1, 2, 7, 16, 128] {
            let conv: Vec<f32> = (0..n * s.conv).map(|_| 0.5 * random(&mut seed)).collect();
            let input: Vec<f32> = (0..n * (s.inner + s.conv + s.mh)).map(|_| 0.5 * random(&mut seed)).collect();
            let neg_a = [-0.01, -0.2, -0.8, -1.3];
            let skip = [0.3, 0.5, 0.9, 1.1];
            let bias = [-1.0, -0.5, 0.0, 0.5];
            let p = MambaParams { neg_a: &neg_a, skip: &skip, dt_bias: &bias };
            for h in 0..s.mh {
                let mut a: Vec<f32> = (0..s.md * s.state).map(|_| random(&mut seed)).collect();
                let mut b = a.clone();
                let mut x = vec![0.0; n * s.md];
                let mut y = x.clone();
                recurrent_head_params(s, p, &conv, &input, n, h, &mut a, &mut x);
                ssd_head_params(s, p, &conv, &input, n, h, &mut b, &mut y, false);
                let err = maximum(&x, &y).max(maximum(&a, &b));
                assert!(err < 2e-5, "n={n} h={h} error={err}");
            }
        }
    }

    #[test]
    fn convolution_ring_matches_scalar_causal_convolution() {
        for kernel in [1, shape().kernel] {
            let s = Shape { kernel, ..shape() };
            let mut seed = 512;
            let mut m = Mamba {
                conv_w: (0..s.conv * s.kernel).map(|_| random(&mut seed)).collect(),
                conv_b: (0..s.conv).map(|_| random(&mut seed)).collect(),
                neg_a: vec![0.0; s.mh],
                skip: vec![0.0; s.mh],
                dt_bias: vec![0.0; s.mh],
                gate_norm: vec![0.0; s.inner],
                history: vec![0.0; s.conv * (s.kernel - 1)],
                state: vec![0.0; s.inner * s.state],
            };
            let stride = s.inner + s.conv + s.mh;
            let input: Vec<f32> = (0..11 * stride).map(|_| random(&mut seed)).collect();
            let mut got = Vec::new();
            for (start, end) in [(0, 2), (2, 7), (7, 10), (10, 11)] {
                got.extend(convolution(s, &mut m, &input[start * stride..end * stride], end - start, start));
            }
            for t in 0..11 {
                for ch in 0..s.conv {
                    let mut sum = 0.0;
                    for tap in 0..s.kernel {
                        if t + tap + 1 >= s.kernel {
                            sum +=
                                input[(t + tap + 1 - s.kernel) * stride + s.inner + ch] * m.conv_w[ch * s.kernel + tap];
                        }
                    }
                    assert!((got[t * s.conv + ch] - silu(sum + m.conv_b[ch])).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn gated_norm_and_relu2_match_scalar_references() {
        let mut x = [0.5, -1.0, 2.0, 0.3, -0.7, 0.2];
        let z: [f32; 6] = [0.2, -0.5, 1.5, 0.8, -1.0, 0.7];
        let w = [1.0, 1.2, 0.5, 0.8, 0.3, 1.1];
        let mut expected = [0.0; 6];
        for g in 0..2 {
            let mut sum = 0.0;
            for i in g * 3..g * 3 + 3 {
                expected[i] = x[i] * (z[i] / (1.0 + (-z[i]).exp()));
                sum += expected[i] * expected[i];
            }
            let gain = (sum / 3.0 + 1e-5_f32).sqrt().recip();
            for i in g * 3..g * 3 + 3 {
                expected[i] *= gain * w[i];
            }
        }
        gated_norm(&mut x, &z, &w, 3, 1e-5);
        assert!(maximum(&x, &expected) < 2e-6);
        for v in [-2.0_f32, -0.0, 0.0, 0.2, 2.0] {
            assert_eq!(relu2(v), if v > 0.0 { v * v } else { 0.0 });
        }
    }

    #[test]
    fn fixture_logits_and_state_carry_across_chunks() {
        let f = fixture();
        // Fixed, recorded input: two prompt chunks plus a decode step.
        let ids: Vec<i64> = vec![
            1, 4, 7, 3, 9, 5, 2, 8, 1, 10, 6, 4, 3, 2, 5, 9, 7, 0, 8, 1, 6, 3, 4, 10, 2, 1, 9, 4, 6, 7, 3, 8, 1, 5, 2,
        ];
        let mut sequential = open(&f, 1).unwrap();
        let mut naive = open(&f, 1).unwrap();
        let mut chunked = open(&f, 4).unwrap();
        let mut t = Timing::default();
        for (pos, &id) in ids.iter().enumerate() {
            sequential.forward(id, pos, pos + 1 == ids.len(), &mut t).unwrap();
        }
        naive.set_mamba_naive(true);
        assert!(naive.prefill(&ids, &mut t).unwrap());
        assert!(chunked.prefill(&ids, &mut t).unwrap());
        assert_eq!(naive.logits, sequential.logits);
        let diff = maximum(&chunked.logits, &sequential.logits);
        eprintln!("recorded 35-token fixture max logit difference = {diff:.9e}");
        assert!(diff < 1e-5, "prefill logits diff={diff}");
        for model in [&mut sequential, &mut naive, &mut chunked] {
            model.forward(7, ids.len(), true, &mut t).unwrap();
        }
        assert_eq!(naive.logits, sequential.logits);
        let diff = maximum(&chunked.logits, &sequential.logits);
        eprintln!("recorded fixture next decode max logit difference = {diff:.9e}");
        assert!(diff < 1e-5, "decode logits diff={diff}");
        let mut serial = open(&f, 1).unwrap();
        assert!(serial.prefill(&ids, &mut t).unwrap());
        serial.forward(7, ids.len(), true, &mut t).unwrap();
        assert_eq!(serial.logits, chunked.logits, "thread count changed results");
    }

    #[test]
    fn mock_device_runs_scaled_batch_decode_and_fused_ffn() {
        let f = fixture();
        let mut fp32 = open(&f, 1).unwrap();
        let mut device = Vlm::open(&f.path, mock_projector(&f), 160, 3).unwrap();
        assert_eq!(fp32.nemotron_budget().unwrap().host_kv, 2 * device.nemotron_budget().unwrap().host_kv);
        // Match cache precision to isolate differences in projection dispatch.
        let super::super::Kind::NemotronH(model) = &mut fp32.model else { unreachable!() };
        for layer in &mut model.layers {
            if let Block::Attention(KvCache::Fp32(cache)) = &layer.block {
                layer.block = Block::Attention(KvCache::Bf16(Kv::new(cache.keys.len())));
            }
        }
        let ids: Vec<i64> = (0..35).map(|i| (i * 7 % 11) as i64).collect();
        let mut t = Timing::default();
        fp32.prefill(&ids, &mut t).unwrap();
        device.prefill(&ids, &mut t).unwrap();
        assert!(maximum(&fp32.logits, &device.logits) < 1e-5);
        fp32.forward(3, ids.len(), true, &mut t).unwrap();
        device.forward(3, ids.len(), true, &mut t).unwrap();
        assert!(maximum(&fp32.logits, &device.logits) < 1e-5);
    }

    #[test]
    fn bf16_attention_cache_preserves_causal_grouped_attention() {
        let s = shape();
        let n = 11;
        let stride = (s.heads + 2 * s.kv) * s.hd;
        let input: Vec<f32> = (0..n * stride).map(|i| ((i * 31 % 129) as f32 - 64.0) / 32.0).collect();
        let mut full = Kv::<f32>::new(s.context * s.kv * s.hd);
        let mut compact = Kv::<u16>::new(s.context * s.kv * s.hd);
        let expected = attention(s, &mut full, &input, n, 0, None);
        let mut actual = attention(s, &mut compact, &input[..7 * stride], 7, 0, None);
        for pos in 7..n {
            actual.extend(attention(s, &mut compact, &input[pos * stride..(pos + 1) * stride], 1, pos, None));
        }
        assert!(maximum(&actual, &expected) < 1e-6);
        assert_eq!(u16::encode(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(u16::encode(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(u16::encode(f32::from_bits(0xbf81_8000)), 0xbf82);
    }

    #[test]
    fn fp32_head_is_untied_from_embedding() {
        let f = fixture();
        let path = f.path.join("weights.f32");
        let mut weights = std::fs::read(&path).unwrap();
        let head_bytes = 11 * 8 * 4;
        let start = weights.len() - head_bytes;
        weights[start..].fill(0);
        std::fs::write(path, weights).unwrap();
        let mut model = open(&f, 1).unwrap();
        model.forward(1, 0, true, &mut Timing::default()).unwrap();
        assert!(model.logits.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn fp32_outliers_use_each_rows_scaled_top_k_and_bf16_columns() {
        use std::fmt::Write as _;

        let f = fixture();
        let mut opts = options(&f);
        opts.prefill = false;
        let baseline = Projector::open(&f.path, 11, 8, &opts).unwrap();
        let weights = baseline.fp32.as_ref().unwrap().values();
        let leading_scales = |seq| match seq {
            1 => [1.0, 3.0, 10.0],
            16 => [3.0, 1.0, 0.5],
            128 => [1.0, 4.0, 0.5],
            _ => unreachable!(),
        };
        let mut base_scales = Vec::new();
        let mut row_scales = Vec::new();
        let mut manifests = String::new();
        for g in &baseline.graphs {
            let mut scales = vec![1.0; g.input + g.output];
            scales[..3].copy_from_slice(&leading_scales(1));
            base_scales.extend_from_slice(&scales);
            if !g.head {
                for seq in [16, 128] {
                    writeln!(manifests, "{}_p{seq} {} {} {seq}", g.name, g.input, g.output).unwrap();
                    scales[..3].copy_from_slice(&leading_scales(seq));
                    row_scales.extend_from_slice(&scales);
                }
            }
        }
        floats(&f.path.join("scales.f32"), &base_scales);
        floats(&f.path.join("scales_prefill.f32"), &row_scales);
        std::fs::write(f.path.join("prefill.txt"), manifests).unwrap();
        std::fs::write(f.path.join("outliers.txt"), "l00_out 1\nl02_down 2\n").unwrap();

        let split = [("l00_out", 1), ("l02_down", 2)];
        let bf16 = |x: f32| (x.to_bits() >> 16) as u16;
        let mut columns = Vec::new();
        for (name, _) in split {
            let id = baseline.id(name).unwrap();
            let g = &baseline.graphs[id];
            let at = baseline.fp32_off[id];
            for i in 0..g.input {
                for o in 0..g.output {
                    columns.extend(bf16(weights[at + o * g.input + i]).to_le_bytes());
                }
            }
        }
        std::fs::write(f.path.join("outliers_wt.bf16"), columns).unwrap();
        opts.prefill = true;
        opts.outliers = true;
        let mut projector = Projector::open(&f.path, 11, 8, &opts).unwrap();
        assert_eq!(projector.outlier_graphs, 2);

        for (name, k) in split {
            let id = baseline.id(name).unwrap();
            let g = &baseline.graphs[id];
            let mut x = vec![0.125; 2 * g.input];
            x[..3].copy_from_slice(&[8.0, -5.0, 2.0]);
            x[g.input..g.input + 4].copy_from_slice(&[-1.0, 0.5, -12.0, 10.0]);
            let matrices = &weights[baseline.fp32_off[id]..][..g.input * g.output];
            for seq in [1, 16, 128] {
                let mut actual = vec![0.0; 2 * g.output];
                let mut t = Timing::default();
                if seq == 1 {
                    for (input, output) in x.chunks_exact(g.input).zip(actual.chunks_exact_mut(g.output)) {
                        projector.run(id, input, output, &mut t).unwrap();
                    }
                } else {
                    let copy = projector.id(&format!("{name}_p{seq}")).unwrap();
                    projector.run_batch(copy, &x, 2, &mut actual, &mut t).unwrap();
                }
                for (row, output) in x.chunks_exact(g.input).zip(actual.chunks_exact(g.output)) {
                    let scales = leading_scales(seq);
                    let rank = |i: usize| (row[i] * scales.get(i).copied().unwrap_or(1.0)).abs();
                    let mut order: Vec<_> = (0..g.input).collect();
                    order.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)));
                    let expected: Vec<f32> = matrices
                        .chunks_exact(g.input)
                        .map(|matrix| {
                            matrix
                                .iter()
                                .zip(row)
                                .enumerate()
                                .map(|(i, (&w, &v))| {
                                    let w = if order[..k].contains(&i) { crate::kernels::bf16(bf16(w)) } else { w };
                                    v * w
                                })
                                .sum()
                        })
                        .collect();
                    let unsplit: Vec<_> =
                        matrices.chunks_exact(g.input).map(|w| super::super::math::dot(row, w)).collect();
                    assert!(maximum(output, &expected) < 2e-6, "{name} seq={seq}");
                    assert!(maximum(output, &unsplit) > 1e-4, "{name} seq={seq}");
                }
            }
        }

        // Verify the same manifests using DXNN metadata, without opening a session.
        std::fs::write(f.path.join("ffn.txt"), "l02_ffn 8 12\nl04_ffn 8 12\n").unwrap();
        std::fs::write(f.path.join("graph_map.txt"), "l04_ffn weights/fused.dxnn\n").unwrap();
        opts.host_fp32 = None;
        opts.graphs = Some(f.path.clone());
        opts.fused_ffn = true;
        let mut id = 0;
        let (mut device, paths) = Projector::plan(&f.path, 11, 8, &opts, true, |path, g| {
            write_dxnn(path, g.seq, g.input, g.output, &[id; 4097], 960);
            id += 1;
            dx_rt::inspect(path)
        })
        .unwrap();
        assert_eq!(device.fused_ffn(2), None);
        assert!(paths.contains(&f.path.join("l02_down.dxnn")));
        assert!(paths.contains(&f.path.join("weights/fused.dxnn")));
        assert!(!paths.contains(&f.path.join("l04_down.dxnn")));
        assert!(paths.contains(&f.path.join("l04_down_p128.dxnn")));
        let plan = device.plan_device(&paths, true, opts.submission).unwrap();
        let memory = plan.memory_for(opts.submission, &[], device.pinned_graphs().as_ref()).unwrap();
        let budget = Vlm::open(&f.path, device, 160, 1).unwrap().nemotron_budget().unwrap();
        assert_eq!(paths.len(), 31);
        assert_eq!(budget.device_graphs, 31 * 12288);
        assert_eq!(budget.device_shared_weight_bytes, 0);
        assert_eq!(budget.device_io, memory.io_bytes);
        assert_eq!(budget.device_total, memory.device_bytes());
        assert_eq!(budget.device_total + budget.device_margin, budget.device_limit);
        assert_eq!(budget.host_kv, 2 * 160 * 2 * 2 * 2);

        let error = Projector::plan(&f.path, 11, 8, &opts, true, |path, g| {
            let mut m = dx_rt::inspect(path)?;
            if g.name == "l02_down" {
                m.inputs[0].dtype = dx_rt::DType::I8;
                m.inputs[0].blocked = true;
            }
            Ok(m)
        })
        .unwrap_err();
        assert!(error.to_string().contains("unexpected DXNN I/O"));
    }

    #[test]
    fn residency_rejects_a_pack_that_only_fits_without_the_batch_window() {
        let f = fixture();
        let mut projector = Projector::open(&f.path, 11, 8, &options(&f)).unwrap();
        let paths = [f.path.join("large.dxnn"), f.path.join("small.dxnn")];
        // Two 4,096x16->32 graphs fit Combined (3,757,830,144 B) and even the legacy 1 MiB
        // cap (3,758,088,192 B), while the ABI 4 batch window (1,310,720 B) pushes the total
        // to 3,758,354,432 B >= 3,758,096,384 B (3.5 GiB).
        let large_command = ((RESIDENT_LIMIT - u64::from(dx_uapi::FAST_MAX_MAPPING) - 5 * PAGE) / 960 * 960) as u32;
        write_dxnn(&paths[0], 4096, 16, 32, b"a", large_command);
        write_dxnn(&paths[1], 4096, 16, 32, b"b", 960);
        let plan = projector.plan_device(&paths, true, Submission::Combined).unwrap();
        assert_eq!(plan.memory().device_bytes(), 3_757_830_144);
        assert!(plan.memory().device_bytes() < RESIDENT_LIMIT);
        for submission in [Submission::Automatic, Submission::Fast] {
            let error = projector.plan_device(&paths, true, submission).unwrap_err();
            assert!(error.to_string().contains("3.5 GiB residency limit"), "{error}");
            assert!(error.to_string().contains("3758354432"), "{error}");
        }
    }

    #[test]
    fn live_residency_and_budget_reject_overflow_without_underflow() {
        let f = fixture();
        let mut projector = Projector::open(&f.path, 11, 8, &options(&f)).unwrap();
        let paths = [f.path.join("large.dxnn"), f.path.join("small.dxnn")];
        let large_command = ((RESIDENT_LIMIT - u64::from(dx_uapi::FAST_MAX_MAPPING) - 5 * PAGE) / 960 * 960) as u32;
        write_dxnn(&paths[0], 4096, 16, 32, b"a", large_command);
        write_dxnn(&paths[1], 4096, 16, 32, b"b", 960);
        projector.plan_device(&paths, true, Submission::Combined).unwrap();
        let planned = projector.device_storage.unwrap();

        // Live arena expansion past 3.5 GiB must fail without mutating stored budget.
        let err = projector
            .apply_live_residency(dx_rt::Residency {
                device_bytes: 3_758_354_432,
                graph_bytes: planned.graph_bytes,
                io_bytes: 3_758_354_432 - PAGE - planned.graph_bytes,
                ..Default::default()
            })
            .unwrap_err();
        assert!(err.to_string().contains("3.5 GiB residency limit"), "{err}");
        assert_eq!(projector.device_storage, Some(planned));

        // Live bytes below PAGE + graph_bytes must return an error instead of underflowing.
        let err = projector.apply_live_residency(dx_rt::Residency::default()).unwrap_err();
        assert!(err.to_string().contains("live residency mismatch"), "{err}");

        // Valid live residency inside the limit updates io_bytes and reports exact margin.
        projector
            .apply_live_residency(dx_rt::Residency {
                device_bytes: 3_758_088_192,
                graph_bytes: planned.graph_bytes,
                io_bytes: 3_758_088_192 - PAGE - planned.graph_bytes,
                ..Default::default()
            })
            .unwrap();
        let mut vlm = Vlm::open(&f.path, projector, 160, 1).unwrap();
        let budget = vlm.nemotron_budget().unwrap();
        assert_eq!((budget.device_total, budget.device_margin), (3_758_088_192, 8192));

        // Checked subtraction in nemotron_budget returns None at or above RESIDENT_LIMIT
        // instead of underflowing.
        for over in [RESIDENT_LIMIT, 3_758_354_432] {
            let mut mem = vlm.proj.device_storage.unwrap();
            mem.io_bytes = over - PAGE - mem.graph_bytes;
            vlm.proj.device_storage = Some(mem);
            assert!(vlm.nemotron_budget().is_none());
        }

        // A u8-like pinned prefill (> 4 MiB single-graph I/O) keeps its exact I/O arena unchanged.
        let u8_paths = [f.path.join("dec0.dxnn"), f.path.join("dec1.dxnn"), f.path.join("p128.dxnn")];
        write_dxnn(&u8_paths[0], 1, 16, 32, b"x", 960);
        write_dxnn(&u8_paths[1], 1, 16, 32, b"y", 960);
        write_dxnn(&u8_paths[2], 128, 8192, 13264, b"z", 960);
        let u8_plan = dx_rt::SessionPlan::open(&u8_paths).unwrap();
        let pinned_io = u8_plan.memory().io_bytes;
        assert!(pinned_io > u64::from(dx_uapi::FAST_V2_MAX_MAPPING));
        assert_eq!(u8_plan.memory_for(Submission::Automatic, &[], Some(&(2..3))).unwrap().io_bytes, pinned_io);
    }

    #[test]
    fn sharing_fits_decode_and_both_prompt_graph_sets() {
        let marker = "DX_TEST_NEMOTRON_RESIDENCY";
        if std::env::var_os(marker).is_none() {
            let name =
                concat!(module_path!(), "::sharing_fits_decode_and_both_prompt_graph_sets").split_once("::").unwrap().1;
            for disabled in ["0", "1"] {
                let output = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", name])
                    .env(marker, "1")
                    .env("DX_NO_WEIGHT_SHARE", disabled)
                    .output()
                    .unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success() && stdout.contains("1 passed"),
                    "sharing disabled={disabled}: {stdout}"
                );
            }
            return;
        }

        let f = fixture();
        let mut opts = options(&f);
        opts.graphs = Some(f.path.clone());
        opts.host_fp32 = None;
        let manifest = std::fs::read_to_string(f.path.join("graphs.txt")).unwrap();
        let mut ids = std::collections::HashMap::new();
        let mut prompt = Vec::new();
        let (mut decode_scales, mut prompt_scales) = (0, 0);
        for (id, line) in manifest.lines().enumerate() {
            let mut fields = line.split_ascii_whitespace();
            let name = fields.next().unwrap();
            let input = fields.next().unwrap().parse::<usize>().unwrap();
            let output = fields.next().unwrap().parse::<usize>().unwrap();
            ids.insert(name, id as u8);
            decode_scales += input + output;
            if !name.starts_with("head") {
                for rows in [16, 128] {
                    writeln!(prompt, "{name}_p{rows} {input} {output} {rows}").unwrap();
                    prompt_scales += input + output;
                }
            }
        }
        std::fs::write(f.path.join("prefill.txt"), prompt).unwrap();
        floats(&f.path.join("scales.f32"), &vec![1.0; decode_scales]);
        floats(&f.path.join("scales_prefill.f32"), &vec![1.0; prompt_scales]);

        // Bring the pack to the device limit with a sparse command blob. The test only reads
        // metadata and small weights, and exercises the real on-disk equality check.
        let large_command = ((RESIDENT_LIMIT - 160 * PAGE) / 960 * 960) as u32;
        let (mut proj, paths) = Projector::plan(&f.path, 11, 8, &opts, true, |path, g| {
            let name = if g.seq == 1 { &g.name } else { g.name.rsplit_once("_p").unwrap().0 };
            let commands = if g.name == "l00_in" { large_command } else { 960 };
            write_dxnn(path, g.seq, g.input, g.output, &[ids[name]; 16385], commands);
            dx_rt::inspect(path)
        })
        .unwrap();
        assert_eq!(proj.prefill_rows(), "16+128");
        let plan = proj.plan_device(&paths, true, opts.submission);
        if std::env::var("DX_NO_WEIGHT_SHARE").as_deref() == Ok("1") {
            assert!(plan.unwrap_err().to_string().contains("3.5 GiB residency limit"));
        } else {
            let memory = plan.unwrap().memory_for(opts.submission, &[], proj.pinned_graphs().as_ref()).unwrap();
            let budget = Vlm::open(&f.path, proj, 160, 1).unwrap().nemotron_budget().unwrap();
            assert_eq!(budget.device_shared_weight_bytes, 20 * 5 * PAGE);
            assert_eq!(budget.device_graphs, u64::from(large_command).next_multiple_of(PAGE) + (31 + 12 * 5) * PAGE);
            assert_eq!(budget.device_total, memory.device_bytes());
            assert_eq!(budget.device_total + budget.device_margin, RESIDENT_LIMIT);
            assert!(budget.device_total < RESIDENT_LIMIT);
            assert!(budget.device_total + budget.device_shared_weight_bytes >= RESIDENT_LIMIT);
        }
    }

    #[test]
    fn prompt_128_then_16_then_decode_matches_token_steps() {
        let f = fixture();
        let ids: Vec<i64> = (0..145).map(|i| (i * 7 % 11) as i64).collect();
        let mut token_steps = open(&f, 1).unwrap();
        let mut batch = open(&f, 4).unwrap();
        let mut t = Timing::default();
        for (pos, &id) in ids.iter().enumerate() {
            token_steps.forward(id, pos, pos + 1 == ids.len(), &mut t).unwrap();
        }
        batch.prefill(&ids, &mut t).unwrap();
        assert!(maximum(&batch.logits, &token_steps.logits) < 1e-5);
        batch.forward(4, ids.len(), true, &mut t).unwrap();
        token_steps.forward(4, ids.len(), true, &mut t).unwrap();
        assert!(maximum(&batch.logits, &token_steps.logits) < 1e-5);
    }

    #[test]
    fn pack_rejects_bad_types_offsets_and_graphs() {
        let f = fixture();
        let mut proj = Projector::open(&f.path, 11, 8, &options(&f)).unwrap();
        let model = NemotronH::open(&f.path, &mut proj, 160).unwrap();
        assert_eq!(model.layers.len(), 5);
        if let Block::Mamba(m) = &model.layers[0].block {
            assert!((m.gate_norm[0] - 0.5).abs() < 1e-6);
        } else {
            panic!("first layer should be Mamba");
        }
        let original = std::fs::read_to_string(f.path.join("dims.txt")).unwrap();
        for bad in [
            original.replace("M*-M-", "M*xM-"),
            original.replace("M*-M-", "M*-"),
            original.replace("host_floats 248", "host_floats 247"),
        ] {
            std::fs::write(f.path.join("dims.txt"), bad).unwrap();
            assert!(open(&f, 1).is_err());
        }
        std::fs::write(f.path.join("dims.txt"), original).unwrap();
        let graphs = std::fs::read_to_string(f.path.join("graphs.txt")).unwrap();
        for bad in [
            graphs.replace("l01_qkv", "l01_bad"),
            graphs.replace("l00_in 8 32", "l00_in 8 31"),
            graphs.replace("head01 8 6", "head03 8 6"),
            format!("{graphs}l00_in 8 32\n"),
            format!("{graphs}broken\n"),
        ] {
            std::fs::write(f.path.join("graphs.txt"), bad).unwrap();
            assert!(open(&f, 1).is_err());
        }
        std::fs::write(f.path.join("graphs.txt"), graphs).unwrap();
        let mut host = std::fs::read(f.path.join("host.f32")).unwrap();
        host.push(0);
        std::fs::write(f.path.join("host.f32"), host).unwrap();
        assert!(open(&f, 1).is_err());
    }

    #[test]
    fn device_manifests_reject_bad_row_graphs_and_fused_shapes_before_opening_device() {
        let f = fixture();
        let graphs = std::fs::read_to_string(f.path.join("graphs.txt")).unwrap();
        let scale_count: usize = graphs
            .lines()
            .map(|line| {
                let v: Vec<&str> = line.split_whitespace().collect();
                v[1].parse::<usize>().unwrap() + v[2].parse::<usize>().unwrap()
            })
            .sum();
        floats(&f.path.join("scales.f32"), &vec![1.0; scale_count]);
        let mut opts = options(&f);
        opts.host_fp32 = None;
        opts.graphs = Some(f.path.clone());
        for row in [
            "",
            "l00_in_p16 8 32 128\n",
            "l00_in_p16 8 31 16\n",
            "missing_p16 8 32 16\n",
            "l00_in_p16 8 32 16\nl00_in_p16 8 32 16\n",
        ] {
            std::fs::write(f.path.join("prefill.txt"), row).unwrap();
            let error = Projector::open(&f.path, 11, 8, &opts).unwrap_err().to_string();
            assert!(error.contains("graph"), "{error}");
        }
        std::fs::remove_file(f.path.join("prefill.txt")).unwrap();
        opts.fused_ffn = true;
        for row in ["l02_ffn 8 11\n", "l02_ffn 8 wrong\n", "l01_ffn 8 12\n", "l02_ffn 8 12\nl02_ffn 8 12\n"] {
            std::fs::write(f.path.join("ffn.txt"), row).unwrap();
            assert!(Projector::open(&f.path, 11, 8, &opts).is_err());
        }
    }

    #[test]
    fn prefill_size_selection_preserves_scale_offsets() {
        let f = fixture();
        let mut opts = options(&f);
        opts.prefill = false;
        let mut p = Projector::open(&f.path, 11, 8, &opts).unwrap();
        let mut rows = String::new();
        let mut scales = Vec::new();
        for graph in &p.graphs {
            p.scale_off.push(p.scales.len());
            p.scales.extend(vec![1.0; graph.input + graph.output]);
            if !graph.head {
                for seq in [16, 128] {
                    rows.push_str(&format!("{}_p{seq} {} {} {seq}\n", graph.name, graph.input, graph.output));
                    scales.extend(vec![seq as f32; graph.input + graph.output]);
                }
            }
        }
        std::fs::write(f.path.join("prefill.txt"), rows).unwrap();
        floats(&f.path.join("scales_prefill.f32"), &scales);
        p.load_prefill(&f.path, true, Some(128), false).unwrap();
        assert!(!p.has("l00_in_p16"));
        let selected = p.id("l00_in_p128").unwrap();
        assert_eq!(p.graphs[selected].seq, 128);
        assert_eq!(p.scales[p.scale_off[selected]], 128.0);
        assert_eq!(p.graphs.iter().filter(|g| g.seq == 128).count(), 10);
        opts.prefill = true;
        opts.prefill_size = Some(16);
        let p = Projector::open(&f.path, 11, 8, &opts).unwrap();
        assert!(p.has("l00_in_p16") && !p.has("l00_in_p128"));
    }

    #[test]
    #[ignore = "manual full-shape host timing"]
    fn benchmark_mamba_host() {
        let s = Shape {
            d: 3136,
            f: 12544,
            heads: 40,
            kv: 8,
            hd: 128,
            mh: 96,
            md: 80,
            state: 128,
            groups: 8,
            kernel: 4,
            chunk_size: 128,
            inner: 7680,
            conv: 9728,
            eps: 1e-5,
            context: 256,
        };
        let m = Mamba {
            conv_w: vec![0.1; s.conv * s.kernel],
            conv_b: vec![0.01; s.conv],
            neg_a: vec![-0.1; s.mh],
            skip: vec![0.5; s.mh],
            dt_bias: vec![-1.0; s.mh],
            gate_norm: vec![1.0; s.inner],
            history: vec![0.0; s.conv * (s.kernel - 1)],
            state: vec![0.0; s.inner * s.state],
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap();
        let stride = s.inner + s.conv + s.mh;
        let input = vec![0.2; stride * 128];
        let mut block = Block::Mamba(m);
        let start = std::time::Instant::now();
        for pos in 0..8 {
            std::hint::black_box(mix(s, &mut block, &input[..stride], 1, pos, false, Some(&pool)));
        }
        let decode = start.elapsed().as_secs_f64() * 1000.0 / 8.0;
        if let Block::Mamba(m) = &mut block {
            m.state.fill(0.0);
            m.history.fill(0.0);
        }
        let start = std::time::Instant::now();
        std::hint::black_box(mix(s, &mut block, &input, 128, 0, true, Some(&pool)));
        let prompt = start.elapsed().as_secs_f64() * 1000.0;
        eprintln!("full-shape Mamba layer, six threads: decode={decode:.3} ms, prompt128={prompt:.3} ms");
    }
}
