// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The Ling-3.0 decode schedule: one token through every layer, the projections, experts and
//! head on a [`Ling3Npu`], everything else on the host.
//!
//! Per token: the embedding row (BF16 on the host); per layer the input RMSNorm, the mixer, the
//! residual add, the post-attention RMSNorm, the FFN and the second residual add; then the final
//! RMSNorm, the head and the argmax. A KDA layer calls [`Proj::KdaIn`] (`q | k | v | f | g | b`),
//! runs [`kda::step`] and calls [`Proj::Out`] (`o_proj`). An MLA layer calls [`Proj::MlaA`]
//! (`q_a | kv_a | g`), [`Proj::MlaQ`] on `rms(q_a)` (`q_b` with `W_UK` folded in, so it returns
//! `q_lat | q_rope` per head), runs [`mla::step`] with `W_UV` on the host and calls [`Proj::Out`]
//! (`dense`). Layers below `first_k_dense_replace` call [`Proj::Dense`] (the SwiGLU); the others
//! either delegate the whole MoE block to [`Ling3Npu::moe`] (NPU router, experts, shared expert
//! and combine) or route on the host in FP32, call the routed experts and [`Proj::Shared`], and
//! combine.

use super::{Config, Mixer, kda, mla, route};
use crate::kernels::{argmax, bf16};
use crate::vlm::math::rms;
use crate::{Error, Result};
use rayon::ThreadPool;
use std::time::Instant;

/// The per-layer projections a [`Ling3Npu`] runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Proj {
    /// KDA `q | k | v | f | g | b`: hidden -> `5 * heads * head_dim + heads`.
    KdaIn,
    /// MLA `q_a | kv_a | g`: hidden -> `q_rank + kv_rank + rope + heads`.
    MlaA,
    /// MLA `q_b` with `W_UK` folded in: `q_rank -> heads * (kv_rank + rope)`.
    MlaQ,
    /// The mixer's output projection (KDA `o_proj`, MLA `dense`): `heads * v_dim` -> hidden.
    Out,
    /// The dense SwiGLU of the first layers: hidden -> hidden.
    Dense,
    /// The shared expert (a SwiGLU): hidden -> hidden.
    Shared,
}

impl Proj {
    /// `(input, output)` widths for `cfg`.
    pub fn widths(self, cfg: &Config) -> (usize, usize) {
        self.widths_for(cfg, Mixer::Kda)
    }

    /// `(input, output)` widths for `cfg` on a layer with `mixer`.
    pub fn widths_for(self, cfg: &Config, mixer: Mixer) -> (usize, usize) {
        let (h, k, m) = (cfg.hidden_size, cfg.kda_shape(), cfg.mla_shape());
        let fold = mla::Fold { uk: true, uv: false };
        match self {
            Self::KdaIn => (h, k.row()),
            Self::MlaA => (h, m.a_width()),
            Self::MlaQ => (m.q_rank, fold.q_width(&m)),
            Self::Out => match mixer {
                Mixer::Kda => (k.width(), h),
                Mixer::Mla => (fold.out_width(&m), h),
            },
            Self::Dense | Self::Shared => (h, h),
        }
    }
}

/// Whatever runs the heavy ops: the NPU, or a host stand-in.
pub trait Ling3Npu {
    /// One projection of `layer` on one token.
    fn proj(&mut self, layer: usize, p: Proj, x: &[f32], out: &mut [f32]) -> Result<()>;
    /// The routed experts `ids` of `layer` on `x`: `out` receives one hidden row per id, in order.
    fn experts(&mut self, layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()>;
    /// The LM head on the final-normed hidden state.
    fn head(&mut self, x: &[f32], logits: &mut [f32]) -> Result<()>;
    /// Whether this backend runs each MoE layer's router, experts, shared expert and combine
    /// itself (no MoE arithmetic on the host). Defaults to `false`, using the host-routed path.
    fn npu_moe(&self) -> bool {
        false
    }
    /// Run one MoE layer on the post-attention normed hidden state `x` into `out`. Only called
    /// when [`Ling3Npu::npu_moe`] is `true`.
    fn moe(&mut self, _layer: usize, _x: &[f32], _out: &mut [f32]) -> Result<()> {
        Err(Error::invalid("backend does not implement NPU MoE"))
    }
    /// Whether this backend runs fused Cut (1) (`out_router`) and Cut (2) (`moe_combine_next`)
    /// graphs for MoE layers, removing standalone router/combine launches and host residuals/RMSNorms.
    fn fused_moe(&self) -> bool {
        false
    }
    /// Cut (1): fused `Proj::Out` + residual add + post-attention RMSNorm + MoE router.
    /// Reads `[o | hidden]`, updates `hidden` in place to `h1 = hidden + o_proj(o)`, writes
    /// `normed = rmsnorm(h1)`, and retains the routed `(ids, weights)` for [`Self::moe_combine_next`].
    fn out_router(&mut self, _layer: usize, _o: &[f32], _hidden: &mut [f32], _normed: &mut [f32]) -> Result<()> {
        Err(Error::invalid("backend does not implement fused out_router"))
    }
    /// Cut (2): runs the active experts + shared expert for MoE `layer` followed by fused
    /// `combine` + residual add + RMSNorm + next projection (`kda_in`, `mla_a`, or `head00`).
    ///
    /// On layers `1..num_hidden_layers - 1`, updates `hidden` in place to `h2 = h1 + moe_out` and
    /// writes the next layer's projection row into `next_out`. On the final layer, writes
    /// `final_norm(h2)` into `hidden` and writes shard 0's logits into `next_out` (of length
    /// [`Self::fused_head_rows`]).
    fn moe_combine_next(
        &mut self,
        _layer: usize,
        _normed: &[f32],
        _hidden: &mut [f32],
        _next_out: &mut [f32],
    ) -> Result<()> {
        Err(Error::invalid("backend does not implement fused moe_combine_next"))
    }
    /// Leading vocabulary rows already produced by the final layer's fused [`Self::moe_combine_next`]
    /// (`0` when the final layer fuses `final_norm` only).
    fn fused_head_rows(&self) -> usize {
        0
    }
    /// Run the remaining LM head shards starting at vocabulary row `skip_rows`.
    fn head_tail(&mut self, x: &[f32], skip_rows: usize, logits: &mut [f32]) -> Result<()> {
        if skip_rows == 0 {
            return self.head(x, logits);
        }
        Err(Error::invalid("backend does not implement head_tail"))
    }
    /// Whether this backend runs token embedding lookup on the NPU (rebound FP32 table row).
    fn npu_embed(&self) -> bool {
        false
    }
    /// Look up token `id`'s embedding row on the NPU into `out`.
    fn embed(&mut self, _id: usize, _out: &mut [f32]) -> Result<()> {
        Err(Error::invalid("backend does not implement NPU embedding lookup"))
    }
    /// Whether this backend runs standalone RMSNorm on the NPU.
    fn npu_norm(&self) -> bool {
        false
    }
    /// Run RMSNorm `rmsnorm(x, gamma, eps)` on the NPU into `out`.
    fn rmsnorm(&mut self, _x: &[f32], _gamma: &[f32], _out: &mut [f32]) -> Result<()> {
        Err(Error::invalid("backend does not implement NPU RMSNorm"))
    }
    /// Whether this backend runs standalone residual addition (`a + b`) on the NPU.
    fn npu_residual(&self) -> bool {
        false
    }
    /// Compute `out = a + b` on the NPU.
    fn residual_add(&mut self, _a: &[f32], _b: &[f32], _out: &mut [f32]) -> Result<()> {
        Err(Error::invalid("backend does not implement NPU residual add"))
    }
    /// Whether this backend runs greedy `argmax` on the NPU.
    fn npu_argmax(&self) -> bool {
        false
    }
    /// Return the lowest-index `argmax` of `logits` computed on the NPU.
    fn argmax(&mut self, _logits: &[f32]) -> Result<u32> {
        Err(Error::invalid("backend does not implement NPU argmax"))
    }
}

/// A layer's token mixer weights on the host.
#[derive(Clone, Debug)]
pub enum HostMixer {
    Kda(kda::Weights),
    Mla(mla::Weights),
}

/// The router of an MoE layer: FP32 gate weight (`[experts][hidden]`) and the selection bias.
#[derive(Clone, Debug)]
pub struct HostRouter {
    pub gate: Vec<f32>,
    pub router: route::Router,
}

/// One layer's host weights.
#[derive(Clone, Debug)]
pub struct HostLayer {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub mixer: HostMixer,
    /// `None` for the dense layers.
    pub router: Option<HostRouter>,
}

/// Everything the host keeps: the BF16 embedding, the final norm and each layer's small weights.
#[derive(Clone, Debug)]
pub struct HostWeights {
    /// `[vocab][hidden]` BF16 bits.
    pub embed: Vec<u16>,
    pub final_norm: Vec<f32>,
    pub layers: Vec<HostLayer>,
}

impl HostWeights {
    /// Check every size against `cfg` and the mixer schedule.
    pub fn check(&self, cfg: &Config) -> Result<()> {
        let h = cfg.hidden_size;
        let bad = |what: String| Err(Error::invalid(format!("ling3 host weights: {what}")));
        if self.embed.len() != cfg.vocab_size * h || self.final_norm.len() != h {
            return bad("embedding or final norm size".into());
        }
        if self.layers.len() != cfg.num_hidden_layers {
            return bad(format!("{} layers, want {}", self.layers.len(), cfg.num_hidden_layers));
        }
        for (i, l) in self.layers.iter().enumerate() {
            if l.input_norm.len() != h || l.post_norm.len() != h {
                return bad(format!("layer {i} norm size"));
            }
            match (&l.mixer, cfg.mixer(i)) {
                (HostMixer::Kda(_), Mixer::Kda) => {}
                (HostMixer::Mla(w), Mixer::Mla) if w.fold() == (mla::Fold { uk: true, uv: false }) => {}
                _ => return bad(format!("layer {i} mixer (MLA wants W_UK folded and W_UV on the host)")),
            }
            match (&l.router, cfg.is_moe(i)) {
                (Some(r), true) if r.gate.len() == cfg.num_experts * h => {}
                (None, false) => {}
                _ => return bad(format!("layer {i} router")),
            }
        }
        Ok(())
    }
}

/// Wall milliseconds of the last token, split by where they went.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StepTiming {
    pub total: f64,
    /// Inside [`Ling3Npu`] calls.
    pub npu: f64,
}

enum State {
    Kda(kda::State),
    Mla(mla::Cache),
}

/// One sequence's decoder: host weights, per-layer state and scratch.
pub struct Runner {
    cfg: Config,
    w: HostWeights,
    state: Vec<State>,
    pool: Option<ThreadPool>,
    pos: usize,
    corrupted: bool,
    hidden: Vec<f32>,
    normed: Vec<f32>,
    row: Vec<f32>,
    q_in: Vec<f32>,
    q: Vec<f32>,
    mixed: Vec<f32>,
    delta: Vec<f32>,
    router_logits: Vec<f32>,
    ids: Vec<usize>,
    weights: Vec<f32>,
    experts: Vec<f32>,
    shared: Vec<f32>,
    logits: Vec<f32>,
    timing: StepTiming,
}

impl std::fmt::Debug for Runner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Runner").field("pos", &self.pos).field("layers", &self.state.len()).finish_non_exhaustive()
    }
}

impl Runner {
    /// A decoder for up to `context` positions; `threads > 1` splits the host attention heads.
    pub fn new(cfg: Config, w: HostWeights, context: usize, threads: usize) -> Result<Self> {
        w.check(&cfg)?;
        let (k, m) = (cfg.kda_shape(), cfg.mla_shape());
        let state = (0..cfg.num_hidden_layers)
            .map(|i| match cfg.mixer(i) {
                Mixer::Kda => State::Kda(kda::State::new(k)),
                Mixer::Mla => State::Mla(mla::Cache::new(m, context)),
            })
            .collect();
        let h = cfg.hidden_size;
        let widest = [Proj::KdaIn, Proj::MlaA, Proj::MlaQ].iter().map(|p| p.widths(&cfg).1).max().unwrap_or(0);
        Ok(Self {
            state,
            pool: crate::pool(threads)?,
            pos: 0,
            corrupted: false,
            hidden: vec![0.0; h],
            normed: vec![0.0; h],
            row: vec![0.0; widest],
            q_in: vec![0.0; m.q_rank],
            q: vec![0.0; widest],
            mixed: vec![0.0; k.width().max(m.out_width())],
            delta: vec![0.0; h],
            router_logits: vec![0.0; cfg.num_experts],
            ids: vec![0; cfg.num_experts_per_tok],
            weights: vec![0.0; cfg.num_experts_per_tok],
            experts: vec![0.0; cfg.num_experts_per_tok * h],
            shared: vec![0.0; h],
            logits: vec![0.0; cfg.vocab_size],
            timing: StepTiming::default(),
            cfg,
            w,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// The next token's position.
    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn timing(&self) -> StepTiming {
        self.timing
    }

    /// Back to an empty sequence.
    pub fn reset(&mut self) {
        for s in &mut self.state {
            match s {
                State::Kda(k) => k.reset(),
                State::Mla(m) => m.reset(),
            }
        }
        self.pos = 0;
        self.corrupted = false;
    }

    /// Run one token through the model and return its logits. Call `reset` after
    /// a step fails while updating the layer state.
    pub fn step(&mut self, npu: &mut dyn Ling3Npu, id: u32) -> Result<&[f32]> {
        if self.corrupted {
            return Err(Error::runtime("previous step failed; call reset before continuing"));
        }
        let start = Instant::now();
        let mut npu_ms = 0.0;
        let mut call = |f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            let t = Instant::now();
            let r = f();
            npu_ms += crate::ms(t);
            r
        };
        let (cfg, h) = (&self.cfg, self.cfg.hidden_size);
        let id = id as usize;
        if id >= cfg.vocab_size {
            return Err(Error::invalid(format!("token {id} is outside the vocabulary")));
        }
        if npu.npu_embed() {
            call(&mut || npu.embed(id, &mut self.hidden))?;
        } else {
            for (d, &b) in self.hidden.iter_mut().zip(&self.w.embed[id * h..(id + 1) * h]) {
                *d = bf16(b);
            }
        }
        let eps = cfg.rms_norm_eps;
        let (kshape, mshape) = (cfg.kda_shape(), cfg.mla_shape());
        let pool = self.pool.as_ref();
        let fused = npu.fused_moe();
        let use_norm = npu.npu_norm();
        let use_residual = npu.npu_residual();
        let mut prefetched_next = false;
        for (i, (layer, state)) in self.w.layers.iter().zip(&mut self.state).enumerate() {
            if !prefetched_next {
                if use_norm {
                    call(&mut || npu.rmsnorm(&self.hidden, &layer.input_norm, &mut self.normed))?;
                } else {
                    rms(&self.hidden, Some(&layer.input_norm), &mut self.normed, eps);
                }
            }
            let use_fused = fused && layer.router.is_some();
            match (&layer.mixer, state) {
                (HostMixer::Kda(w), State::Kda(st)) => {
                    let row = &mut self.row[..kshape.row()];
                    if !prefetched_next {
                        call(&mut || npu.proj(i, Proj::KdaIn, &self.normed, row))?;
                    }
                    self.corrupted = true;
                    kda::step(kshape, w, st, row, &mut self.mixed[..kshape.width()], pool);
                    let o = &self.mixed[..kshape.width()];
                    if use_fused {
                        call(&mut || npu.out_router(i, o, &mut self.hidden, &mut self.normed))?;
                    } else {
                        call(&mut || npu.proj(i, Proj::Out, o, &mut self.delta))?;
                    }
                }
                (HostMixer::Mla(w), State::Mla(cache)) => {
                    let fold = w.fold();
                    let a = &mut self.row[..mshape.a_width()];
                    if !prefetched_next {
                        call(&mut || npu.proj(i, Proj::MlaA, &self.normed, a))?;
                    }
                    mla::q_input(mshape, w, a, &mut self.q_in);
                    let q = &mut self.q[..fold.q_width(&mshape)];
                    call(&mut || npu.proj(i, Proj::MlaQ, &self.q_in, q))?;
                    let o = &mut self.mixed[..fold.out_width(&mshape)];
                    mla::step(mshape, w, cache, a, q, o, pool)?;
                    self.corrupted = true;
                    let o = &self.mixed[..fold.out_width(&mshape)];
                    if use_fused {
                        call(&mut || npu.out_router(i, o, &mut self.hidden, &mut self.normed))?;
                    } else {
                        call(&mut || npu.proj(i, Proj::Out, o, &mut self.delta))?;
                    }
                }
                _ => unreachable!("checked in HostWeights::check"),
            }
            prefetched_next = false;
            if use_fused {
                if i + 1 < cfg.num_hidden_layers {
                    let next_w = match cfg.mixer(i + 1) {
                        Mixer::Kda => kshape.row(),
                        Mixer::Mla => mshape.a_width(),
                    };
                    let next_row = &mut self.row[..next_w];
                    call(&mut || npu.moe_combine_next(i, &self.normed, &mut self.hidden, next_row))?;
                } else {
                    let head0 = npu.fused_head_rows();
                    self.logits.fill(0.0);
                    let head0_out = &mut self.logits[..head0];
                    call(&mut || npu.moe_combine_next(i, &self.normed, &mut self.hidden, head0_out))?;
                    self.normed.copy_from_slice(&self.hidden);
                }
                prefetched_next = true;
                continue;
            }
            if use_residual {
                call(&mut || npu.residual_add(&self.hidden, &self.delta, &mut self.normed))?;
                self.hidden.copy_from_slice(&self.normed);
            } else {
                crate::add_residual(&mut self.hidden, &self.delta);
            }
            if use_norm {
                call(&mut || npu.rmsnorm(&self.hidden, &layer.post_norm, &mut self.normed))?;
            } else {
                rms(&self.hidden, Some(&layer.post_norm), &mut self.normed, eps);
            }
            match &layer.router {
                None => call(&mut || npu.proj(i, Proj::Dense, &self.normed, &mut self.delta))?,
                Some(_) if npu.npu_moe() => call(&mut || npu.moe(i, &self.normed, &mut self.delta))?,
                Some(r) => {
                    route::logits(&r.gate, &self.normed, &mut self.router_logits);
                    r.router.route(&self.router_logits, &mut self.ids, &mut self.weights);
                    call(&mut || npu.experts(i, &self.ids, &self.normed, &mut self.experts))?;
                    call(&mut || npu.proj(i, Proj::Shared, &self.normed, &mut self.shared))?;
                    let ys: Vec<&[f32]> = self.experts.chunks_exact(h).collect();
                    route::combine(&mut self.delta, &ys, &self.weights, &self.shared);
                }
            }
            if use_residual {
                call(&mut || npu.residual_add(&self.hidden, &self.delta, &mut self.normed))?;
                self.hidden.copy_from_slice(&self.normed);
            } else {
                crate::add_residual(&mut self.hidden, &self.delta);
            }
        }
        if !prefetched_next {
            if use_norm {
                call(&mut || npu.rmsnorm(&self.hidden, &self.w.final_norm, &mut self.normed))?;
            } else {
                rms(&self.hidden, Some(&self.w.final_norm), &mut self.normed, eps);
            }
            call(&mut || npu.head(&self.normed, &mut self.logits))?;
        } else {
            let head0 = npu.fused_head_rows();
            call(&mut || npu.head_tail(&self.normed, head0, &mut self.logits))?;
        }
        self.corrupted = false;
        self.pos += 1;
        self.timing = StepTiming { total: crate::ms(start), npu: npu_ms };
        Ok(&self.logits)
    }

    /// Greedy decoding: feed `prompt` token by token, then append up to `max_new` argmax tokens,
    /// stopping after `eos`. `each` sees every generated token and its step timing.
    pub fn generate(
        &mut self,
        npu: &mut dyn Ling3Npu,
        prompt: &[u32],
        max_new: usize,
        eos: Option<u32>,
        mut each: impl FnMut(u32, StepTiming),
    ) -> Result<Vec<u32>> {
        let (&last, head) = prompt.split_last().ok_or_else(|| Error::invalid("empty prompt"))?;
        for &t in head {
            self.step(npu, t)?;
        }
        let mut out = Vec::new();
        let mut next = last;
        for _ in 0..max_new {
            let tok = if npu.npu_argmax() {
                self.step(npu, next)?;
                let t = Instant::now();
                let id = npu.argmax(&self.logits)?;
                let argmax_ms = crate::ms(t);
                self.timing.npu += argmax_ms;
                self.timing.total += argmax_ms;
                id
            } else {
                argmax(self.step(npu, next)?) as u32
            };
            each(tok, self.timing);
            out.push(tok);
            if Some(tok) == eos {
                break;
            }
            next = tok;
        }
        Ok(out)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const TINY: &str = r#"{"model_type": "bailing_hybrid", "hidden_size": 32, "num_hidden_layers": 4, "vocab_size": 50,
            "num_attention_heads": 2, "head_dim": 8, "short_conv_kernel_size": 4, "kda_lower_bound": -5,
            "kda_safe_gate": true, "no_kda_lora": true, "layer_group_size": 4, "q_lora_rank": 8,
            "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 4, "v_head_dim": 8,
            "rope_theta": 10000, "rope_interleave": true, "rope_scaling": null, "num_experts": 16,
            "num_experts_per_tok": 4, "n_group": 4, "topk_group": 2, "routed_scaling_factor": 2.5,
            "first_k_dense_replace": 1, "intermediate_size": 64, "moe_intermediate_size": 16,
            "moe_shared_expert_intermediate_size": 16, "rms_norm_eps": 1e-06, "score_function": "sigmoid",
            "gated_attention_proj_granularity_type": "head_wise", "num_nextn_predict_layers": 0,
            "use_qkv_bias": false}"#;

    pub(crate) fn tiny_config() -> Config {
        Config::parse(TINY).unwrap()
    }

    fn values(seed: u32, n: usize, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale
            })
            .collect()
    }

    pub(crate) fn tiny_weights(cfg: &Config) -> HostWeights {
        let (h, k, m) = (cfg.hidden_size, cfg.kda_shape(), cfg.mla_shape());
        let ones = |n| vec![1.0f32; n];
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let seed = 100 * i as u32;
                let mixer = match cfg.mixer(i) {
                    Mixer::Kda => {
                        let (n, t) = (k.width(), k.taps);
                        let conv = values(seed + 1, 3 * n * t, 0.5);
                        HostMixer::Kda(
                            kda::Weights::new(
                                k,
                                &conv[..n * t],
                                &conv[n * t..2 * n * t],
                                &conv[2 * n * t..],
                                &values(seed + 2, k.heads, 1.0),
                                &values(seed + 3, n, 1.0),
                                &ones(k.head_dim),
                            )
                            .unwrap(),
                        )
                    }
                    Mixer::Mla => {
                        let kv_b = values(seed + 4, m.heads * (m.nope + m.v_dim) * m.kv_rank, 0.3);
                        let fold = mla::Fold { uk: true, uv: false };
                        HostMixer::Mla(
                            mla::Weights::with_fold(m, fold, &ones(m.q_rank), &ones(m.kv_rank), &kv_b).unwrap(),
                        )
                    }
                };
                let router = cfg.is_moe(i).then(|| HostRouter {
                    gate: values(seed + 5, cfg.num_experts * h, 0.3),
                    router: route::Router::new(cfg.route_shape(), &values(seed + 6, cfg.num_experts, 0.05)).unwrap(),
                });
                HostLayer { input_norm: ones(h), post_norm: ones(h), mixer, router }
            })
            .collect();
        let embed = values(7, cfg.vocab_size * h, 1.0).iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        HostWeights { embed, final_norm: ones(h), layers }
    }

    /// Records each call; outputs are a fixed function of the input so decoding is deterministic.
    #[derive(Default)]
    struct Recorder {
        calls: Vec<String>,
    }

    fn fill(x: &[f32], out: &mut [f32], salt: f32) {
        let s: f32 = x.iter().sum::<f32>() * 0.01 + salt;
        for (j, o) in out.iter_mut().enumerate() {
            *o = ((j as f32 + 1.0) * 0.37 + s).sin() * 0.5;
        }
    }

    impl Ling3Npu for Recorder {
        fn proj(&mut self, layer: usize, p: Proj, x: &[f32], out: &mut [f32]) -> Result<()> {
            self.calls.push(format!("{layer}:{p:?}:{}->{}", x.len(), out.len()));
            fill(x, out, layer as f32);
            Ok(())
        }
        fn experts(&mut self, layer: usize, ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
            self.calls.push(format!("{layer}:experts{}:{}->{}", ids.len(), x.len(), out.len()));
            for (e, o) in ids.iter().zip(out.chunks_exact_mut(x.len())) {
                fill(x, o, *e as f32);
            }
            Ok(())
        }
        fn head(&mut self, x: &[f32], logits: &mut [f32]) -> Result<()> {
            self.calls.push(format!("head:{}->{}", x.len(), logits.len()));
            fill(x, logits, 0.5);
            Ok(())
        }
    }

    #[test]
    fn schedule_calls_each_layer_in_order_with_the_right_widths() {
        let cfg = tiny_config();
        let mut r = Runner::new(cfg.clone(), tiny_weights(&cfg), 16, 1).unwrap();
        let mut npu = Recorder::default();
        r.step(&mut npu, 3).unwrap();
        let want = [
            "0:KdaIn:32->82",
            "0:Out:16->32",
            "0:Dense:32->32",
            "1:KdaIn:32->82",
            "1:Out:16->32",
            "1:experts4:32->128",
            "1:Shared:32->32",
            "2:KdaIn:32->82",
            "2:Out:16->32",
            "2:experts4:32->128",
            "2:Shared:32->32",
            "3:MlaA:32->30",
            "3:MlaQ:8->40",
            "3:Out:16->32",
            "3:experts4:32->128",
            "3:Shared:32->32",
            "head:32->50",
        ];
        assert_eq!(npu.calls, want);
        assert_eq!(r.position(), 1);
        assert!(r.step(&mut npu, 50).is_err(), "a token outside the vocabulary");
    }

    #[test]
    fn greedy_decoding_is_deterministic_and_reset_starts_over() {
        let cfg = tiny_config();
        let mut r = Runner::new(cfg.clone(), tiny_weights(&cfg), 32, 2).unwrap();
        let mut npu = Recorder::default();
        let mut seen = 0;
        let a = r.generate(&mut npu, &[1, 2, 3], 6, None, |_, t| seen += usize::from(t.total >= t.npu)).unwrap();
        assert_eq!((a.len(), seen, r.position()), (6, 6, 8));
        r.reset();
        let b = r.generate(&mut npu, &[1, 2, 3], 6, None, |_, _| {}).unwrap();
        assert_eq!(a, b);
        r.reset();
        let c = r.generate(&mut npu, &[1, 2, 3], 6, Some(a[1]), |_, _| {}).unwrap();
        let first = a.iter().position(|&t| t == a[1]).unwrap();
        assert_eq!(c, a[..=first], "decoding stops after the first eos");
        let mut bad = tiny_weights(&cfg);
        bad.layers.swap(2, 3);
        assert!(Runner::new(cfg, bad, 8, 1).is_err(), "an MLA layer where the schedule wants KDA");
    }
}
