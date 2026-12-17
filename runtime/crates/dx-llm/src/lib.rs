// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! LLM decoders for DX-M1. Projections and LM heads run as resident INT8 graphs on the
//! NPU. The host handles embeddings, RoPE, attention, sampling and any unfused stages
//! in a fixed evaluation order (see [`kernels`]).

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
mod shortconv;
mod spinkv;
#[cfg(test)]
mod test_dxnn;
pub mod vla;
pub mod vlm;

pub use dx_rt::{Error, ErrorKind, Residency, Result, SharedWeightReport, Submission};

use std::time::Instant;

fn flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

fn add_residual(hidden: &mut [f32], projection: &[f32]) {
    debug_assert_eq!(hidden.len(), projection.len());
    for (h, &x) in hidden.iter_mut().zip(projection) {
        *h += x;
    }
}

/// Fused graphs quantize on device and consume activations at their original gain.
fn scaled_input(dst: &mut [f32], x: &[f32], scale: &[f32]) {
    if scale.is_empty() {
        dst.copy_from_slice(x);
    } else {
        debug_assert_eq!(dst.len(), x.len());
        debug_assert_eq!(x.len(), scale.len());
        for ((d, &v), &s) in dst.iter_mut().zip(x).zip(scale) {
            *d = v * s;
        }
    }
}

/// Device-split and one-plane FFNs both take one scaled row and return FP32 values.
fn fused_ffn(
    session: &mut dx_rt::Session,
    graph: usize,
    normalized: &[f32],
    scale: &[f32],
    out: &mut [f32],
    time: &mut Timing,
) -> Result<()> {
    let start = Instant::now();
    let (r, ()) = session.run_f32_with(
        graph,
        |dst| scaled_input(dst, normalized, scale),
        |y| out.copy_from_slice(&y[..out.len()]),
    )?;
    time.runtime += ms(start);
    time.device += f64::from(r.inf_time) / 1000.0;
    Ok(())
}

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

/// KV-cache storage precision for host attention.
///
/// [`KvDtype::Fp32`] is the verified default (including under `--fast-math`).
/// [`KvDtype::Bf16`] and [`KvDtype::Int8`] are experimental opt-in modes pending
/// full-vocab KL verification versus FP32 on DX-M1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvDtype {
    /// Full-precision FP32 KV cache (verified default).
    #[default]
    Fp32,
    /// BF16 KV cache (experimental opt-in; pending full-vocab KL verification vs FP32).
    Bf16,
    /// Per-row symmetric INT8 KV cache via `SpinKvPool` (experimental opt-in; pending full-vocab KL verification vs FP32).
    Int8,
}

impl KvDtype {
    /// Parse `fp32`, `bf16`, or `int8`.
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "fp32" => Ok(Self::Fp32),
            "bf16" => Ok(Self::Bf16),
            "int8" => Ok(Self::Int8),
            _ => Err(Error::invalid("kv-dtype must be fp32, bf16 or int8")),
        }
    }
}

/// Device session settings for an LLM decoder.
#[derive(Clone, Copy, Debug)]
pub struct DeviceOptions {
    pub submission: Submission,
    pub spin_us: u32,
    pub verify_shared_weights: bool,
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
    /// Report the read-back performed before the execution window was mapped.
    fn post_load_weight_report(&self) -> Result<SharedWeightReport> {
        Ok(SharedWeightReport::default())
    }
    /// Read back the shared weights of the currently resident graphs on a legacy session.
    fn verify_shared_weights(&mut self) -> Result<SharedWeightReport> {
        Ok(SharedWeightReport::default())
    }
    /// Close the session and read back the shared weights through a fresh legacy file.
    fn close_and_verify_shared_weights(&mut self) -> Result<SharedWeightReport> {
        Ok(SharedWeightReport::default())
    }
    fn kv_bytes(&self) -> u64;
    fn head_shards(&self) -> usize;
    fn head_batched(&self) -> bool;
    /// Run one token at `position`; with `predict`, also produce logits.
    fn forward(&mut self, token: i64, position: i64, predict: bool, timing: &mut Timing) -> Result<()>;
    /// Run one precomputed embedding vector (`len == width()`) at `position`.
    fn forward_embed(&mut self, _embed: &[f32], _position: i64, _predict: bool, _timing: &mut Timing) -> Result<()> {
        Err(Error::runtime("embedding injection unavailable"))
    }
    /// Run one precomputed embedding vector at `position`, carrying any per-layer DeepStack
    /// residuals from `plan`. Engines that cannot inject layer residuals serially fail explicitly
    /// instead of silently dropping them.
    fn forward_embed_with_plan(
        &mut self,
        embed: &[f32],
        plan: &multimodal::PromptPlan,
        position: i64,
        predict: bool,
        timing: &mut Timing,
    ) -> Result<()> {
        if position >= 0 && plan.has_deepstack_at(position as usize) {
            return Err(Error::invalid("deepstack residuals require an active --prefill path on this engine"));
        }
        self.forward_embed(embed, position, predict, timing)
    }
    /// Run one predicting token step and return its greedy argmax token ID, avoiding
    /// logit materialization when the decoder supports fused head argmax.
    fn forward_greedy(&mut self, token: i64, position: i64, timing: &mut Timing) -> Result<usize> {
        self.forward(token, position, true, timing)?;
        Ok(crate::kernels::argmax(self.output()))
    }
    /// Host arithmetic; see [`Numerics`].
    fn set_numerics(&mut self, _numerics: Numerics) {}
    /// Run one token at `position` and return the greedy argmax token ID directly.
    fn forward_argmax(&mut self, token: i64, position: i64, timing: &mut Timing) -> Result<usize> {
        self.forward(token, position, true, timing)?;
        Ok(crate::kernels::argmax(self.output()))
    }
    /// Fast math: reordered sums and a polynomial `exp` on the host. Logits then differ from
    /// the exact build by rounding (about 1e-5 relative); off by default. Does not alter KV dtype.
    fn set_fast_math(&mut self, on: bool) {
        self.set_numerics(if on { Numerics::Fast } else { Numerics::Default });
    }
    /// KV-cache precision; defaults to [`KvDtype::Fp32`] regardless of [`Numerics`].
    fn set_kv_dtype(&mut self, dtype: KvDtype) -> Result<()> {
        if dtype != KvDtype::Fp32 {
            return Err(Error::invalid("this engine supports only --kv-dtype fp32"));
        }
        Ok(())
    }
    /// Current KV-cache precision.
    fn kv_dtype(&self) -> KvDtype {
        KvDtype::Fp32
    }
    /// Enable or disable opt-in async submit+reap on dxm1-open 3.2+ (defaults to `false`).
    fn set_async_reap(&mut self, _on: bool) {}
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
    /// Attach external FP32 multimodal embeddings (`[n_tokens, width]`) that replace
    /// occurrences of `token_id` in order during prompt prefill and single-token forward.
    fn set_vision_embeds(&mut self, _token_id: i64, _embeds: Vec<f32>) -> Result<()> {
        Err(Error::invalid("multimodal embeddings are not supported by this engine"))
    }
    /// Reset the multimodal embedding cursor at the start of a new prompt.
    fn reset_vision_cursor(&mut self) {}
    /// Attach DeepStack visual residual tensors (one `[n_vision_tokens, width]` per early layer).
    fn set_deepstack(&mut self, _layers: Vec<Vec<f32>>) -> Result<()> {
        Err(Error::invalid("deepstack embeddings are not supported by this engine"))
    }
    /// Configure interleaved 3D MRoPE (`grid_thw = [T, H_merged, W_merged]`, `section = [s0, s1, s2]`).
    fn set_mrope(&mut self, _grid_thw: [usize; 3], _section: [usize; 3]) -> Result<()> {
        Err(Error::invalid("3D MRoPE is not supported by this engine"))
    }
    /// Prepare multimodal state (vision cursor and optional 3D MRoPE table) for a prompt.
    fn prepare_prompt(&mut self, _prompt: &[i64]) -> Result<()> {
        self.reset_vision_cursor();
        Ok(())
    }
}

#[cfg(test)]
struct TestPack(std::path::PathBuf);

#[cfg(test)]
impl TestPack {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dx-llm-{name}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, file: &str, data: impl AsRef<[u8]>) {
        std::fs::write(self.0.join(file), data).unwrap();
    }
}

#[cfg(test)]
impl Drop for TestPack {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.0).unwrap();
    }
}

#[cfg(test)]
mod kv_tests {
    use super::*;

    #[test]
    fn kv_dtype_defaults_to_fp32_and_parses_explicit_variants() {
        assert_eq!(KvDtype::default(), KvDtype::Fp32);
        assert_eq!(KvDtype::parse("fp32").unwrap(), KvDtype::Fp32);
        assert_eq!(KvDtype::parse("bf16").unwrap(), KvDtype::Bf16);
        assert_eq!(KvDtype::parse("int8").unwrap(), KvDtype::Int8);
        assert!(KvDtype::parse("fp16").is_err());
    }

    #[test]
    fn parallel_positions_enables_short_context_multithreading() {
        assert_eq!(PARALLEL_POSITIONS, 64);
    }
}
