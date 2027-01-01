// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! LLM decoders for DX-M1. The resident Qwen3 path keeps activations,
//! attention, KV and token selection on device. Hybrid engines use
//! host kernels around the packed NPU projections.

// Drive the same session loading and bank swaps in unit tests with the mock device.
#[cfg(test)]
extern crate dx_rt_test as dx_rt;

pub mod build_info;
pub mod ctc;
pub mod dense;
mod down_rotation;
pub mod driver;
pub mod host_simd;
pub mod kernels;
pub mod lfm3;
pub mod ling3;
pub mod moe;
pub mod multimodal;
pub mod npu_attn;
mod pack;
pub mod paths;
mod prefill;
mod quant;
pub mod resident;
pub mod rnnt;
pub mod sample;
mod shortconv;
mod spinkv;
pub mod step_a;
#[cfg(test)]
mod test_dxnn;
pub mod tts;
pub mod vision;
pub mod vla;
pub mod vlm;
pub mod whisper;

pub use dx_profiler::Profiler;
pub use dx_rt::{Error, ErrorKind, Residency, Result, SharedWeightReport, Submission};

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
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

    /// The name [`Numerics::parse`] reads.
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Compat30 => "compat-3.0",
            Self::Fast => "fast",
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

    /// The name [`KvDtype::parse`] reads.
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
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

/// Refuse to load graphs whose weight widths disagree with their `xylo_ext` quantization section
/// or with the pack's `quant.json` (group names resolve in `graph_dirs`, in order). Runs before the
/// device opens and prints the `quant.json` summary to stderr; packs with neither load as before.
pub(crate) fn check_quant<I>(pack: &Path, graph_dirs: &[&Path], graphs: I) -> Result<()>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
{
    match dx_pack::verify_load(pack, graph_dirs, graphs) {
        Ok(Some(summary)) => {
            eprintln!("{summary}");
            Ok(())
        }
        Ok(None) => Ok(()),
        Err(e) => Err(Error::new(ErrorKind::Model, e.message)),
    }
}

/// Like [`check_quant`], resolving any logical `quant.json` group name in `overrides` to the
/// exact shard paths being loaded instead of falling back to `<name>.dxnn`.
pub(crate) fn check_quant_with_overrides<I>(
    pack: &Path,
    graph_dirs: &[&Path],
    graphs: I,
    overrides: &BTreeMap<String, Vec<PathBuf>>,
) -> Result<()>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
{
    if overrides.is_empty() {
        return check_quant(pack, graph_dirs, graphs);
    }
    check_graphs(graphs)?;
    let file = pack.join(dx_pack::QUANT_FILE);
    if !file.is_file() {
        return Ok(());
    }
    let model_error = |e: dx_pack::Error| Error::new(ErrorKind::Model, e.message);
    let quant = dx_pack::QuantFile::read(&file).map_err(model_error)?;
    if quant.down_rotation.is_some() {
        return Err(Error::new(
            ErrorKind::Model,
            format!(
                "{} version {}: the pack rotates the down input on the NPU, which this loader does not run",
                dx_pack::QUANT_FILE,
                dx_pack::quant::QUANT_FILE_VERSION_DOWN_ROTATION
            ),
        ));
    }
    let summary = quant
        .verify_with(|name| match overrides.get(name) {
            Some(paths) => Ok(paths.clone()),
            None => dx_pack::group_graphs(graph_dirs, name),
        })
        .map_err(model_error)?;
    eprintln!("{summary}");
    Ok(())
}

/// [`check_quant`] for the dense decoder, which runs a version-3 pack's on-NPU `down` rotation:
/// returns the parsed `quant.json` when the pack has one.
pub(crate) fn check_quant_file<I>(
    pack: &Path,
    graph_dirs: &[&Path],
    graphs: I,
    check_groups: Option<impl FnOnce(&dx_pack::QuantFile) -> Result<()>>,
) -> Result<Option<dx_pack::QuantFile>>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
{
    let model_error = |e: dx_pack::Error| Error::new(ErrorKind::Model, e.message);
    let loaded = if let Some(check_groups) = check_groups {
        check_graphs(graphs)?;
        let file = pack.join(dx_pack::QUANT_FILE);
        if !file.is_file() {
            return Ok(None);
        }
        let quant = dx_pack::QuantFile::read(&file).map_err(model_error)?;
        check_groups(&quant)?;
        Some((quant.verify(graph_dirs).map_err(model_error)?, quant))
    } else {
        dx_pack::verify_load_file(pack, graph_dirs, graphs).map_err(model_error)?
    };
    if let Some((summary, quant)) = loaded {
        eprintln!("{summary}");
        Ok(Some(quant))
    } else {
        Ok(None)
    }
}

/// Refuse graphs whose weight widths disagree with their `xylo_ext` quantization section: the check
/// that sessions without a pack (and so without `quant.json`) run before the device opens. Graphs
/// without `xylo_ext` quant cost one header read; files that do not open are left to the session,
/// which reports them as before.
pub fn check_graphs<I>(graphs: I) -> Result<()>
where
    I: IntoIterator,
    I::Item: AsRef<Path>,
{
    dx_pack::verify_graphs(graphs).map(drop).map_err(|e| Error::new(ErrorKind::Model, e.message))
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
    fn packed_group_path(&self) -> Option<paths::PathReceipt> {
        None
    }
    fn prefill_pipeline_path(&self) -> Option<paths::PathReceipt> {
        None
    }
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
    /// Run one predicting spliced-embedding step and return its greedy argmax token ID.
    fn forward_embed_with_plan_greedy(
        &mut self,
        embed: &[f32],
        plan: &multimodal::PromptPlan,
        position: i64,
        timing: &mut Timing,
    ) -> Result<usize> {
        self.forward_embed_with_plan(embed, plan, position, true, timing)?;
        Ok(crate::kernels::argmax(self.output()))
    }
    /// Device temperature sampling. Engines that produce host logits leave
    /// this unimplemented and use the driver's existing sampler.
    fn forward_sampled(&mut self, _id: i64, _pos: i64, _temperature: f32, _t: &mut Timing) -> Option<Result<usize>> {
        None
    }
    /// Host arithmetic; see [`Numerics`].
    fn set_numerics(&mut self, _numerics: Numerics) {}
    /// The engine returns predicted token IDs only; no logits reach the host. A teacher-forced
    /// trace then records the device argmax per position instead of logits.
    fn ids_only(&self) -> bool {
        false
    }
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
    /// Attach or detach an optional profiler. Passing `None` keeps hot paths zero-cost.
    fn set_profiler(&mut self, _profiler: Option<std::sync::Arc<dx_profiler::Profiler>>) {}
}

/// Record a single-graph NPU dispatch using the exact ioctl-boundary timestamp and duration
/// captured by [`dx_rt::Session::last_exec`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_single_exec(
    profiler: &dx_profiler::Profiler,
    timing: Option<&dx_rt::ExecTiming>,
    name: &str,
    bytes: Option<(u64, u64, u64)>,
    fallback_wall_us: f64,
    fallback_fw_us: f64,
    token_pos: Option<u32>,
) {
    match timing {
        Some(dx_rt::ExecTiming::AsyncIoctls { submit, wait }) => {
            let submit_start_us = profiler.us_since_origin(submit.start);
            let wait_start_us = profiler.us_since_origin(wait.start);
            if let Some((wb, rb, ib)) = bytes {
                profiler.record_npu_call_async_with_bytes(
                    name,
                    submit_start_us,
                    submit.dur_us,
                    wait_start_us,
                    wait.dur_us,
                    wait.fw_us as f64,
                    wb,
                    rb,
                    ib,
                    token_pos,
                );
            } else {
                profiler.record_npu_call_async(
                    name,
                    submit_start_us,
                    submit.dur_us,
                    wait_start_us,
                    wait.dur_us,
                    wait.fw_us as f64,
                    token_pos,
                );
            }
        }
        Some(dx_rt::ExecTiming::Single(span)) | Some(dx_rt::ExecTiming::ConcurrentBatch { span, .. }) => {
            let start_us = profiler.us_since_origin(span.start);
            let count = match timing {
                Some(dx_rt::ExecTiming::ConcurrentBatch { count, .. }) => *count,
                _ => 1,
            };
            if let Some((wb, rb, ib)) = bytes {
                profiler.record_npu_call_with_bytes(
                    name,
                    start_us,
                    span.dur_us,
                    span.fw_us as f64,
                    wb,
                    rb,
                    ib,
                    count > 1,
                    count,
                    token_pos,
                );
            } else {
                profiler.record_npu_call(name, start_us, span.dur_us, span.fw_us as f64, count > 1, count, token_pos);
            }
        }
        _ => {
            let start_us = (profiler.now_us() - fallback_wall_us).max(0.0);
            if let Some((wb, rb, ib)) = bytes {
                profiler.record_npu_call_with_bytes(
                    name,
                    start_us,
                    fallback_wall_us,
                    fallback_fw_us,
                    wb,
                    rb,
                    ib,
                    false,
                    1,
                    token_pos,
                );
            } else {
                profiler.record_npu_call(name, start_us, fallback_wall_us, fallback_fw_us, false, 1, token_pos);
            }
        }
    }
}

/// Record a single or multi-graph NPU dispatch according to the actual execution mode reported
/// by [`dx_rt::Session::last_exec`]:
/// - [`dx_rt::ExecTiming::ConcurrentBatch`]: one concurrent `EXEC_BATCH` span starting at the
///   exact `device.execute` boundary (after host fill, before host output processing).
/// - [`dx_rt::ExecTiming::SerialBatch`]: one individual single-op span per shard with its own
///   post-fill dispatch timestamp, ioctl duration, and firmware time (never mislabeled as `EXEC_BATCH`).
/// - [`dx_rt::ExecTiming::Single`]: one single-op span from the exact dispatch boundary.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_exec_timing(
    profiler: &dx_profiler::Profiler,
    timing: Option<&dx_rt::ExecTiming>,
    batch_name: &str,
    batch_bytes: Option<(u64, u64, u64)>,
    graph_names: &[String],
    fallback_name: &str,
    fallback_wall_us: f64,
    fallback_fw_us: f64,
    token_pos: Option<u32>,
) {
    match timing {
        Some(dx_rt::ExecTiming::ConcurrentBatch { span, count }) => {
            let start_us = profiler.us_since_origin(span.start);
            if let Some((wb, rb, ib)) = batch_bytes {
                profiler.record_npu_call_with_bytes(
                    batch_name,
                    start_us,
                    span.dur_us,
                    span.fw_us as f64,
                    wb,
                    rb,
                    ib,
                    true,
                    *count,
                    token_pos,
                );
            } else {
                profiler.record_npu_call(batch_name, start_us, span.dur_us, span.fw_us as f64, true, *count, token_pos);
            }
        }
        Some(dx_rt::ExecTiming::SerialBatch(items)) => {
            for &(graph_idx, exec) in items {
                let name = graph_names.get(graph_idx).map_or(fallback_name, String::as_str);
                match exec {
                    dx_rt::SingleExec::Sync(span) => {
                        profiler.record_npu_call(
                            name,
                            profiler.us_since_origin(span.start),
                            span.dur_us,
                            span.fw_us as f64,
                            false,
                            1,
                            token_pos,
                        );
                    }
                    dx_rt::SingleExec::AsyncIoctls { submit, wait } => {
                        profiler.record_npu_call_async(
                            name,
                            profiler.us_since_origin(submit.start),
                            submit.dur_us,
                            profiler.us_since_origin(wait.start),
                            wait.dur_us,
                            wait.fw_us as f64,
                            token_pos,
                        );
                    }
                }
            }
        }
        Some(dx_rt::ExecTiming::AsyncIoctls { submit, wait }) => {
            let submit_start_us = profiler.us_since_origin(submit.start);
            let wait_start_us = profiler.us_since_origin(wait.start);
            if let Some((wb, rb, ib)) = batch_bytes {
                profiler.record_npu_call_async_with_bytes(
                    fallback_name,
                    submit_start_us,
                    submit.dur_us,
                    wait_start_us,
                    wait.dur_us,
                    wait.fw_us as f64,
                    wb,
                    rb,
                    ib,
                    token_pos,
                );
            } else {
                profiler.record_npu_call_async(
                    fallback_name,
                    submit_start_us,
                    submit.dur_us,
                    wait_start_us,
                    wait.dur_us,
                    wait.fw_us as f64,
                    token_pos,
                );
            }
        }
        Some(dx_rt::ExecTiming::Single(span)) => {
            let start_us = profiler.us_since_origin(span.start);
            if let Some((wb, rb, ib)) = batch_bytes {
                profiler.record_npu_call_with_bytes(
                    fallback_name,
                    start_us,
                    span.dur_us,
                    span.fw_us as f64,
                    wb,
                    rb,
                    ib,
                    false,
                    1,
                    token_pos,
                );
            } else {
                profiler.record_npu_call(fallback_name, start_us, span.dur_us, span.fw_us as f64, false, 1, token_pos);
            }
        }
        None => {
            let start_us = (profiler.now_us() - fallback_wall_us).max(0.0);
            profiler.record_npu_call(fallback_name, start_us, fallback_wall_us, fallback_fw_us, false, 1, token_pos);
        }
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
mod quant_tests {
    use super::*;

    #[test]
    fn check_quant_refuses_widths_quant_json_does_not_declare() {
        let pack = TestPack::new("quant-pack");
        let graphs = TestPack::new("quant-graphs");
        let graph = graphs.0.join("l00_qkv.dxnn");
        // One command without weight fetches.
        test_dxnn::write_dxnn(&graph, 1, 16, 16, &[0; 64], 960);
        assert_eq!(check_quant(&pack.0, &[&graphs.0], [&graph]), Ok(()));
        assert_eq!(check_graphs([&graph]), Ok(()));
        pack.write("quant.json", r#"{"version": 1, "method": "plus", "bits": {"l00_qkv": 8}}"#);
        let err = check_quant(&pack.0, &[&graphs.0], [&graph]).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Model);
        assert!(err.message.ends_with("l00_qkv.dxnn: has no weight tiles; quant.json declares W8"), "{}", err.message);
        pack.write("quant.json", r#"{"version": 1, "bits": {"l00_o": 8}}"#);
        let err = check_quant(&pack.0, &[&graphs.0], [&graph]).unwrap_err();
        assert!(err.message.contains("neither l00_o.dxnn nor l00_o00.dxnn"), "{}", err.message);
    }

    #[test]
    fn check_quant_with_overrides_resolves_sharded_groups() {
        let pack = TestPack::new("quant-override-pack");
        let graphs = TestPack::new("quant-override-graphs");
        let shards: Vec<PathBuf> = (0..3).map(|s| graphs.0.join(format!("l00_ffn_s{s}.dxnn"))).collect();
        for p in &shards {
            test_dxnn::write_dxnn(p, 1, 16, 16, &[0; 64], 960);
        }
        pack.write("quant.json", r#"{"version": 1, "bits": {"l00_ffn": 6}}"#);
        let overrides = BTreeMap::from([("l00_ffn".to_owned(), shards.clone())]);
        let err = check_quant_with_overrides(&pack.0, &[&graphs.0], &shards, &overrides).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Model);
        // Should inspect l00_ffn_s0.dxnn (failing on no weight tiles) rather than "neither l00_ffn.dxnn...".
        assert!(
            err.message.contains("l00_ffn_s0.dxnn: has no weight tiles; quant.json declares W6"),
            "{}",
            err.message
        );
    }
}

#[cfg(test)]
mod quant_fixture_tests {
    use super::*;

    /// dx-pack's vendored copy of dx-open-compiler's mixed-width pack fixture.
    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../dx-pack/tests/data/quant-pack")
    }

    #[test]
    fn loaders_accept_the_compiler_fixture_and_refuse_a_mismatched_group() {
        let (pack, graphs) = (fixture().join("pack"), fixture().join("graphs"));
        let mut files: Vec<_> = std::fs::read_dir(&graphs).unwrap().map(|e| e.unwrap().path()).collect();
        files.sort();
        // Includes the fused ShortConv graph declared W6 with its INT8 gamma loads.
        assert!(files.iter().any(|f| f.ends_with("l00_sconv.dxnn")));
        assert_eq!(check_quant(&pack, &[&graphs], &files), Ok(()));
        assert_eq!(check_graphs(&files), Ok(()));
        // The same graphs under a quant.json that gives l00_o W4: its W6 tiles are refused.
        let other = TestPack::new("quant-fixture-w4");
        let text = std::fs::read_to_string(pack.join("quant.json")).unwrap().replace(r#""l00_o": 6"#, r#""l00_o": 4"#);
        other.write("quant.json", text);
        let err = check_quant(&other.0, &[&graphs], &files).unwrap_err();
        assert_eq!(err.kind, ErrorKind::Model);
        assert!(
            err.message.contains("l00_o.dxnn: command") && err.message.ends_with("quant.json declares W4"),
            "{err}"
        );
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

    #[test]
    fn profiler_event_timestamp_starts_at_execute_boundary_after_host_fill() {
        let prof = dx_profiler::Profiler::new("dense");
        prof.set_poll_temperature(false);
        let pre_fill = std::time::Instant::now();
        // Simulate an 8 ms host fill phase occurring BEFORE device.execute.
        std::thread::sleep(std::time::Duration::from_millis(8));
        let fill_done_us = prof.now_us();
        let exec_start = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(1));
        let exec_dur_us = exec_start.elapsed().as_secs_f64() * 1e6;
        // Simulate an 8 ms host output unpack/argmax phase AFTER device.execute.
        std::thread::sleep(std::time::Duration::from_millis(8));
        let total_wall_us = pre_fill.elapsed().as_secs_f64() * 1e6;

        let timing = dx_rt::ExecTiming::ConcurrentBatch {
            span: dx_rt::ExecSpan { start: exec_start, dur_us: exec_dur_us, fw_us: 2200 },
            count: 4,
        };
        record_exec_timing(
            &prof,
            Some(&timing),
            "head_batch",
            Some((30_000_000, 0, 0)),
            &[],
            "head",
            total_wall_us,
            2200.0,
            Some(0),
        );

        let doc = prof.to_trace_document();
        let ev = doc
            .trace_events
            .iter()
            .find(|e| e.cat.as_deref() == Some("driver_ioctl"))
            .expect("EXEC_BATCH event exported");
        let ts = ev.ts.expect("ts present");
        let dur = ev.dur.expect("dur present");
        assert!(
            ts >= fill_done_us - 50.0,
            "driver event must not start before host fill finished: ts={ts}, fill_done={fill_done_us}"
        );
        assert!(
            (dur - exec_dur_us).abs() < 1e-3 && dur < total_wall_us - 8000.0,
            "driver event duration must cover execute only (excluding fill/read): dur={dur}, exec={exec_dur_us}, total={total_wall_us}"
        );
    }

    #[test]
    fn serial_fallback_batch_emits_individual_single_op_spans_not_exec_batch() {
        let prof = dx_profiler::Profiler::new("dense");
        prof.set_poll_temperature(false);
        for name in ["head_00", "head_01", "head_02"] {
            prof.register_graph(dx_profiler::GraphMeta {
                name: name.into(),
                weight_bytes: 10_000_000,
                rmap_bytes: 0,
                input_bytes: 0,
                output_bytes: 0,
                commands: 10,
                is_batch: false,
                batch_graphs: 1,
            });
        }
        let graph_names: Vec<String> = vec!["head_00".into(), "head_01".into(), "head_02".into()];
        let t0 = std::time::Instant::now();
        let items = vec![
            (0usize, dx_rt::SingleExec::Sync(dx_rt::ExecSpan { start: t0, dur_us: 550.0, fw_us: 500 })),
            (1usize, dx_rt::SingleExec::Sync(dx_rt::ExecSpan { start: t0, dur_us: 600.0, fw_us: 520 })),
            (2usize, dx_rt::SingleExec::Sync(dx_rt::ExecSpan { start: t0, dur_us: 580.0, fw_us: 510 })),
        ];
        let timing = dx_rt::ExecTiming::SerialBatch(items);
        record_exec_timing(&prof, Some(&timing), "head_batch", None, &graph_names, "head", 2000.0, 1530.0, Some(0));

        let doc = prof.to_trace_document();
        assert!(
            doc.trace_events.iter().all(|e| !e.name.starts_with("EXEC_BATCH")),
            "serial fallback must never emit EXEC_BATCH"
        );
        let fw_events: Vec<_> = doc.trace_events.iter().filter(|e| e.cat.as_deref() == Some("npu_fw")).collect();
        assert_eq!(fw_events.len(), 3, "serial fallback must emit one single-op span per shard");
        for (ev, expected_name) in fw_events.iter().zip(["head_00", "head_01", "head_02"]) {
            assert_eq!(ev.name, expected_name);
            let args = ev.args.as_ref().unwrap();
            assert_eq!(args["is_batch"].as_bool(), Some(false));
            assert_eq!(args["batch_count"].as_u64(), Some(1));
        }
        let summary = prof.analyze();
        assert!((summary.batch_wall_ms).abs() < 1e-9, "serial fallback must not enter concurrent batch_wall_ms");
        assert!((summary.npu_fw_ms - 1.53).abs() < 1e-6);
        assert!((summary.ioctl_gap_ms - 0.20).abs() < 1e-6);
    }

    #[test]
    fn async_split_ioctls_export_separate_submit_and_wait_spans_with_unspecified_gap() {
        let prof = dx_profiler::Profiler::new("dense");
        prof.set_poll_temperature(false);
        prof.register_graph(dx_profiler::GraphMeta {
            name: "l00_ffn".into(),
            weight_bytes: 20_000_000,
            rmap_bytes: 0,
            input_bytes: 4096,
            output_bytes: 4096,
            commands: 40,
            is_batch: false,
            batch_graphs: 1,
        });

        // Reproduce the adaptive reap path: EXEC_SUBMIT (~1.5 ms), userspace reap wait (~6 ms),
        // then EXEC_WAIT (~1.5 ms) returning synthetic 6.4 ms hardware firmware time.
        let submit_start = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(1));
        let submit_dur_us = submit_start.elapsed().as_secs_f64() * 1e6;
        let submit_end_us = prof.now_us();
        std::thread::sleep(std::time::Duration::from_millis(6));
        let wait_start = std::time::Instant::now();
        let wait_start_expected_us = prof.us_since_origin(wait_start);
        std::thread::sleep(std::time::Duration::from_millis(1));
        let wait_dur_us = wait_start.elapsed().as_secs_f64() * 1e6;

        let timing = dx_rt::ExecTiming::AsyncIoctls {
            submit: dx_rt::ExecSpan { start: submit_start, dur_us: submit_dur_us, fw_us: 0 },
            wait: dx_rt::ExecSpan { start: wait_start, dur_us: wait_dur_us, fw_us: 6400 },
        };
        record_single_exec(&prof, Some(&timing), "l00_ffn", None, 9000.0, 6400.0, Some(0));

        let doc = prof.to_trace_document();
        let driver_events: Vec<_> =
            doc.trace_events.iter().filter(|e| e.cat.as_deref() == Some("driver_ioctl")).collect();
        assert_eq!(driver_events.len(), 2, "async split ioctl must export separate EXEC_SUBMIT and EXEC_WAIT events");
        let sub_ev = driver_events.iter().find(|e| e.name == "EXEC_SUBMIT l00_ffn").expect("EXEC_SUBMIT exported");
        let wait_ev = driver_events.iter().find(|e| e.name == "EXEC_WAIT l00_ffn").expect("EXEC_WAIT exported");
        let sub_ts = sub_ev.ts.unwrap();
        let sub_dur = sub_ev.dur.unwrap();
        let wait_ts = wait_ev.ts.unwrap();
        let wait_dur = wait_ev.dur.unwrap();
        assert!((sub_dur - submit_dur_us).abs() < 1e-3);
        assert!((wait_dur - wait_dur_us).abs() < 1e-3);
        assert!((wait_ts - wait_start_expected_us).abs() < 1e-3);
        assert!(
            wait_ts >= sub_ts + sub_dur + 4000.0 && wait_ts >= submit_end_us + 4000.0,
            "EXEC_WAIT must sit after the userspace reap gap: sub={sub_ts}+{sub_dur}, wait={wait_ts}"
        );
        assert!(sub_ev.args.as_ref().unwrap().get("ioctl_us").is_none());
        assert!(wait_ev.args.as_ref().unwrap().get("ioctl_us").is_none());
        assert!(
            doc.trace_events.iter().all(|e| e.cat.as_deref() != Some("ioctl_gap")),
            "async split ioctl must not fabricate an ioctl_gap event"
        );
        assert!(
            doc.trace_events.iter().all(|e| e.cat.as_deref() != Some("npu_fw")),
            "async split ioctl must not fabricate an npu_fw interval without a measured firmware start"
        );

        let wait_args = wait_ev.args.as_ref().unwrap();
        assert_eq!(wait_args["timing_mode"].as_str(), Some("async_split_ioctls"));
        assert_eq!(wait_args["phase"].as_str(), Some("wait"));
        assert!(wait_args.get("ioctl_us").is_none(), "async split ioctl must leave ioctl_us unspecified");
        assert!((wait_args["wall_us"].as_f64().unwrap() - (submit_dur_us + wait_dur_us)).abs() < 1e-3);
        let expected_elapsed_us = (wait_ts + wait_dur) - sub_ts;
        assert!((wait_args["call_elapsed_us"].as_f64().unwrap() - expected_elapsed_us).abs() < 1e-3);
        let expected_wall_bw = (20_008_192.0) / (expected_elapsed_us * 1e-6) / 1e9;
        assert!((wait_args["wall_bw_gbs"].as_f64().unwrap() - expected_wall_bw).abs() < 1e-4);

        // Live summary and JSON round-trip summary must agree, keeping fw_us measured, gap None,
        // and wall_bw_gbs computed over the full elapsed submit->wait call interval.
        let live = prof.analyze();
        let json = prof.export_perfetto_json().unwrap();
        let roundtrip = dx_profiler::analyze_trace_json(&json).unwrap();
        for summary in [&live, &roundtrip] {
            assert!((summary.npu_fw_ms - 6.4).abs() < 1e-6);
            assert!((summary.ioctl_gap_ms).abs() < 1e-9);
            assert_eq!(summary.ioctl_gap_measured_calls, 0);
            assert_eq!(summary.ioctl_gap_unmeasured_calls, 1);
            assert!((summary.batch_wall_ms).abs() < 1e-9);
            assert!(summary.top_host_gaps.is_empty());
            assert_eq!(summary.top_graphs.len(), 1);
            let row = &summary.top_graphs[0];
            assert!((row.total_wall_us - (submit_dur_us + wait_dur_us)).abs() < 1e-3);
            assert_eq!(row.total_fw_us, Some(6400.0));
            assert_eq!(row.total_ioctl_us, None);
            assert_eq!(row.mean_ioctl_us, None);
            assert_eq!(row.ioctl_measured_calls, 0);
            assert!((row.wall_bw_gbs - expected_wall_bw).abs() < 1e-4);
            assert!(row.achieved_bw_gbs.is_some());
            assert!(summary.format_table().contains("Driver/IRQ Gap=n/a (0/1 measured)"));
        }
    }
}
