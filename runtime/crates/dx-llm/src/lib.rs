// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! LLM decoders for DX-M1. Projections and LM heads run as resident INT8 graphs on the
//! NPU; embeddings, norms, RoPE, attention, ShortConv, SwiGLU and sampling run on the
//! host in a fixed evaluation order (see [`kernels`]).

pub mod build_info;
pub mod dense;
pub mod driver;
pub mod host_simd;
pub mod kernels;
pub mod lfm3;
pub mod multimodal;
mod pack;
mod prefill;
mod quant;
pub mod sample;
pub mod vla;
pub mod vlm;

pub use dx_rt::{Error, ErrorKind, Residency, Result, Submission};

use std::time::Instant;

/// Milliseconds of one forward step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timing {
    pub wall: f64,
    /// Summed firmware time of all graphs.
    pub device: f64,
    /// Wall time inside runtime calls (packing, transfers, waiting).
    pub runtime: f64,
    pub head_wall: f64,
    pub head_device: f64,
}

pub(crate) fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

/// Live positions from which attention is worth splitting over threads.
pub(crate) const PARALLEL_POSITIONS: usize = 64;

/// A worker pool for [`Engine::set_threads`], or none for one thread.
pub(crate) fn pool(threads: usize) -> Result<Option<rayon::ThreadPool>> {
    if threads <= 1 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("dx-attn-{i}"))
        .build()
        .map(Some)
        .map_err(|e| Error::runtime(format!("cannot start {threads} attention threads: {e}")))
}

/// Receives each prefill row's index and logits.
pub type RowSink<'a> = &'a mut dyn FnMut(usize, &[f32]) -> Result<()>;

/// A decoder the prompt driver can run.
/// Host arithmetic of a decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Numerics {
    /// Dense decoders: the evaluation order of the 3.0 C++ runtime. LFM3: the deployed S2
    /// runtime (f32 attention with fused lanes, Cephes-style `exp` in softmax and SwiGLU).
    #[default]
    Default,
    /// LFM3 as in the 3.0 C++ runtime: f64 attention and the C library `exp` in SwiGLU.
    /// Dense decoders compute the same as [`Numerics::Default`].
    Compat30,
    /// Reordered sums and a polynomial `exp`. Logits differ from the default by rounding.
    Fast,
}

impl Numerics {
    /// Parse `default`, `compat-3.0` or `fast`.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "default" => Ok(Self::Default),
            "compat-3.0" => Ok(Self::Compat30),
            "fast" => Ok(Self::Fast),
            _ => Err(Error::invalid("numerics must be default, compat-3.0 or fast")),
        }
    }
}

pub trait Engine {
    fn context(&self) -> usize;
    fn vocab(&self) -> usize;
    /// Hidden embedding width (0 if unspecified by a custom engine).
    fn width(&self) -> usize {
        0
    }
    fn stop(&self, token: u32) -> bool;
    /// Logits of the last predicting step.
    fn output(&self) -> &[f32];
    fn residency(&self) -> Residency;
    fn kv_bytes(&self) -> u64;
    fn head_shards(&self) -> usize;
    fn head_batched(&self) -> bool;
    /// Run one token at `position`; with `predict`, also produce logits.
    fn forward(&mut self, token: i64, position: i64, predict: bool, timing: &mut Timing) -> Result<()>;
    /// Run one precomputed embedding vector (`len == width()`) at `position`.
    fn forward_embed(&mut self, _embed: &[f32], _position: i64, _predict: bool, _timing: &mut Timing) -> Result<()> {
        Err(Error::runtime("embedding injection unavailable"))
    }
    /// Run one predicting token step and return its greedy argmax token ID, avoiding
    /// logit materialization when the decoder supports fused head argmax.
    fn forward_greedy(&mut self, token: i64, position: i64, timing: &mut Timing) -> Result<usize> {
        self.forward(token, position, true, timing)?;
        Ok(crate::kernels::argmax(self.output()))
    }
    /// Host arithmetic; see [`Numerics`].
    fn set_numerics(&mut self, _numerics: Numerics) {}
    /// Spread attention heads over `threads` worker threads (1 keeps it on the caller).
    /// Results do not change.
    fn set_threads(&mut self, _threads: usize) -> Result<()> {
        Ok(())
    }
    /// Token rows per batched prefill call, or 0 without batched prefill.
    fn prefill_rows(&self) -> usize {
        0
    }
    /// Run `tokens` at positions `start..` in batches of [`Engine::prefill_rows`]. With
    /// `on_row`, every row's logits are produced and passed to it with the row index; with
    /// `predict_last`, the last row's logits are left in [`Engine::output`].
    fn prefill(
        &mut self,
        _tokens: &[i64],
        _start: usize,
        _predict_last: bool,
        _timing: &mut Timing,
        _on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        Err(Error::runtime("batched prefill unavailable"))
    }
    /// Like [`Engine::prefill`], splicing soft-token embeddings from `plan` at placeholder
    /// positions.
    fn prefill_with_plan(
        &mut self,
        tokens: &[i64],
        plan: &multimodal::PromptPlan,
        start: usize,
        predict_last: bool,
        timing: &mut Timing,
        on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        if plan.is_empty() {
            self.prefill(tokens, start, predict_last, timing, on_row)
        } else {
            Err(Error::runtime("multimodal prefill unavailable"))
        }
    }
    /// Called between a batched prefill and the decode steps that follow it, so a decoder that
    /// keeps its prefill and decode graphs in separate device banks swaps outside both timings.
    fn after_prefill(&mut self) -> Result<()> {
        Ok(())
    }
}
