// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `.n40pack` multi-core runner for `Inkling-2-Mini` (`ArchFamily::Inkling2Loop`) on Vendor
//! PCIe NPU card (PCIe NPU card) across `Device`, `Mock`, and `CpuSim` backends.
//!
//! Architecture summary (`Inkling-2-Mini`):
//! - 24 physical layers (`H = 2304`, `n_heads = 24`, `n_kv = 8`, `head_dim = 128`,
//!   `vocab_size = 201024`, `unpadded_vocab_size = 200058`, `final_logit_softcapping = 30.0`),
//!   loaded once into NPU DDR and executed across 48 logical layer applications via middle-loop
//!   unrolling (`0..6`, `6..18` x 3 passes with low-rank `gate_rank = 64` cross-pass messages,
//!   `18..24`), each application keeping its own KV cache and short-conv states.
//! - Hybrid sliding/global attention with L2-clipped Q/K/rel, parameter-free RMS-normed V,
//!   relative-position bias table (`d_rel = 16`, `rel_extent = 1024`), per-head attention sink,
//!   global log scaling (`n_floor = 8192`, `alpha = 0.1`), output sigmoid gate, static 4-tap
//!   `Conv4` on sliding K/V + post-attn + post-MLP, and dynamic `DynConv4` on global K/V.
//! - Block Attention Residuals (`n_layers_per_attn_res_block = 6`, divisor `sqrt(H)`).
//! - Softcapped SwiGLU MoE (`128` routed experts, `top_k = 8`, `I = 1152`, `route_scale = 8.0`)
//!   dispatched via [`crate::moe_dispatch::MoeLayerDispatch`] with optional `--expert-budget-mib`
//!   streaming and unpadded (optionally sharded) `lm_head`. Prompts run one token at a time.

use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use npu40_ioctl::{Npu40Device, CoreSelection, LockCoreMode};
use npu40_rt::{Npu40Runtime, SimpleTokenizer};
use serde_json::Value;

use crate::archive::{
    BundleEntryMeta, EntryKind, FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1, HostTensorDtype,
    N40PackArchive,
};
use crate::error::{ExtRuntimeError, Result};
use crate::expert_cache::{ExpertStreamPool, ExpertStreamReport};
use crate::moe_dispatch::{
    ExpertBudgetPlan, MoeDims, MoeLayerDispatch, MoeLayerPlan, MoeScratch,
    pack_moe_chain_arena_requirements, unused_entry,
};
use crate::pack_chat::{ChatTemplate, PackChatTemplate, extend_generation_eos};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTotals, DispatchTraceFile, HostTable,
    PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, TokenSink,
    apply_prep_inplace, check_lm_head_bank_spans, check_pack_relocs, checked_arena_bytes,
    checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace, has_proj_entry,
    load_sharded_proj, open_mock_device, pack_batched_arena_requirements, parse_hadamard_max_block,
    prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_into, run_sharded_argmax,
    run_sharded_proj, run_with_dispatch_trace, runtime_build_info, softcap_inplace, top5_logits,
    v_norm_heads_inplace, validate_length, validate_proj_entry, zeroed_f32,
};
use crate::portable_math::{portable_exp_f64, portable_ln_f32, portable_tanh_f32};
use crate::schema::{ArchFamily, XyloArch};

const CTRL_NAMES: [&str; 4] = ["attn", "k", "v", "mlp"];
/// Upper bound on `num_hidden_layers` before a full pack's entry count is checked (so reduced
/// `pack-probe --m1-stages` packs can still size their I/O arena without allowing unbounded allocs).
const MAX_INKLING2_LAYERS: usize = 4096;
const MAX_INKLING2_PASSES: usize = 64;

// ============================================================================
// Host Math Helpers
// ============================================================================

#[inline]
fn rms_no_gamma_into(src: &[f32], eps: f32, dst: &mut [f32]) {
    let n = src.len();
    dst[..n].copy_from_slice(src);
    if n > 0 {
        v_norm_heads_inplace(&mut dst[..n], n, eps);
    }
}

fn l2clip_heads_inplace(x: &mut [f32], head_dim: usize, threshold: f32) {
    if head_dim == 0 || threshold <= 0.0 {
        return;
    }
    for head in x.chunks_exact_mut(head_dim) {
        let (_, sq) = crate::host_simd::amax_and_sum_sq_f64(head);
        let norm = sq.sqrt() as f32;
        let scale = (threshold / (norm + 1e-6)).min(1.0);
        if scale < 1.0 {
            crate::host_simd::scale_inplace(head, scale);
        }
    }
}

fn fold_conv4_weights(raw_w: &[f32], channels: usize, kernel_size: usize) -> Vec<f32> {
    let inv = ((kernel_size + 1) as f64).sqrt().recip() as f32;
    let mut folded = vec![0.0f32; channels * kernel_size];
    for c in 0..channels {
        let base = c * kernel_size;
        for j in 0..kernel_size {
            let res = if j + 1 == kernel_size { 1.0 } else { 0.0 };
            folded[base + j] = (raw_w[base + j] + res) * inv;
        }
    }
    folded
}

fn step_conv4_into(
    w_folded: &[f32],
    state: &mut [f32],
    x: &[f32],
    channels: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    let hist = kernel_size.saturating_sub(1);
    for (c, out_c) in out[..channels].iter_mut().enumerate() {
        let base = c * kernel_size;
        let mut acc = 0.0f32;
        for j in 0..hist {
            acc += state[j * channels + c] * w_folded[base + j];
        }
        acc += x[c] * w_folded[base + kernel_size - 1];
        *out_c = acc;
    }
    if hist > 0 {
        if hist > 1 {
            state.copy_within(channels..hist * channels, 0);
        }
        state[(hist - 1) * channels..hist * channels].copy_from_slice(&x[..channels]);
    }
}

#[allow(clippy::too_many_arguments)]
fn step_dyn_conv4_into(
    static_w: &[f32],
    weight_proj: &[f32],
    state: &mut [f32],
    x: &[f32],
    h_in: &[f32],
    channels: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kernel_size: usize,
    dyn_taps: &mut [f32],
    out: &mut [f32],
) {
    let hist = kernel_size.saturating_sub(1);
    let taps_len = n_kv_heads * kernel_size;
    crate::host_simd::matvec_f32_into(weight_proj, h_in.len(), h_in, &mut dyn_taps[..taps_len]);
    for kv_h in 0..n_kv_heads {
        let tap_base = kv_h * kernel_size;
        let ch_base = kv_h * head_dim;
        for d in 0..head_dim {
            let ch = ch_base + d;
            let mut acc = 0.0f32;
            for lag in 0..kernel_size {
                let s_w = static_w[lag * channels + ch];
                let d_w = dyn_taps[tap_base + lag];
                let res = if lag == 0 { 1.0 } else { 0.0 };
                let tap = (s_w + d_w + res) / 3.0;
                let src = if lag == 0 {
                    x[ch]
                } else {
                    state[(hist - lag) * channels + ch]
                };
                acc += tap * src;
            }
            out[ch] = acc;
        }
    }
    if hist > 0 {
        if hist > 1 {
            state.copy_within(channels..hist * channels, 0);
        }
        state[(hist - 1) * channels..hist * channels].copy_from_slice(&x[..channels]);
    }
}

#[allow(clippy::too_many_arguments)]
fn attn_res_into(
    qs: &[f32],
    n_q: usize,
    h: usize,
    blocks: &[Vec<f32>],
    partial: &[f32],
    eps: f32,
    p_norm: &mut [f32],
    scores: &mut Vec<f64>,
    outs: &mut [Vec<f32>],
) {
    rms_no_gamma_into(partial, eps, &mut p_norm[..h]);
    let n_src = blocks.len() + 1;
    let inv_sqrt_h = (h as f64).sqrt().recip();
    scores.resize(n_src, 0.0);

    for (qi, out) in outs[..n_q].iter_mut().enumerate() {
        let q = &qs[qi * h..(qi + 1) * h];
        let mut max_s = f64::NEG_INFINITY;
        for (si, b) in blocks.iter().enumerate() {
            let dot: f64 = q
                .iter()
                .zip(b.iter())
                .map(|(&a, &c)| f64::from(a) * f64::from(c))
                .sum();
            let s = dot * inv_sqrt_h;
            scores[si] = s;
            max_s = max_s.max(s);
        }
        let last_dot: f64 = q
            .iter()
            .zip(p_norm[..h].iter())
            .map(|(&a, &c)| f64::from(a) * f64::from(c))
            .sum();
        let last_s = last_dot * inv_sqrt_h;
        scores[blocks.len()] = last_s;
        max_s = max_s.max(last_s);

        let mut sum_e = 0.0f64;
        for sc in scores.iter_mut() {
            *sc = portable_exp_f64(*sc - max_s);
            sum_e += *sc;
        }
        let inv = 1.0 / sum_e.max(1e-30);
        out[..h].fill(0.0);
        for (si, b) in blocks.iter().enumerate() {
            let p = (scores[si] * inv) as f32;
            crate::host_simd::axpy_inplace(&mut out[..h], b, p);
        }
        let p_last = (scores[blocks.len()] * inv) as f32;
        crate::host_simd::axpy_inplace(&mut out[..h], &p_norm[..h], p_last);
    }
}

#[allow(clippy::too_many_arguments)]
fn loop_gate_inplace(
    h_vec: &mut [f32],
    m_vec: &[f32],
    ctrl: &LoopController,
    gate_rank: usize,
    eps: f32,
    cat: &mut [f32],
    z: &mut [f32],
    fg: &mut [f32],
    gn: &mut [f32],
) {
    let h = h_vec.len();
    rms_no_gamma_into(h_vec, eps, &mut cat[..h]);
    rms_no_gamma_into(m_vec, eps, &mut cat[h..2 * h]);
    crate::host_simd::matvec_f32_into(&ctrl.down, 2 * h, &cat[..2 * h], &mut z[..gate_rank]);
    crate::host_simd::matvec_f32_into(&ctrl.forget, gate_rank, &z[..gate_rank], &mut fg[..h]);
    crate::host_simd::matvec_f32_into(&ctrl.gain, gate_rank, &z[..gate_rank], &mut gn[..h]);
    for (((hv, &mv), &f), &g) in h_vec
        .iter_mut()
        .zip(m_vec.iter())
        .zip(&fg[..h])
        .zip(&gn[..h])
    {
        *hv = (1.0 - portable_tanh_f32(f)) * *hv + portable_tanh_f32(g) * mv;
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_cross_pass_msgs_into(
    msg_q: &[f32],
    core_len: usize,
    h: usize,
    prev_block: &[f32],
    prev_x: &[f32],
    eps: f32,
    prev_x_norm: &mut [f32],
    out: &mut [[Vec<f32>; 4]],
) {
    rms_no_gamma_into(prev_x, eps, &mut prev_x_norm[..h]);
    let inv_sqrt_h = (h as f64).sqrt().recip();
    for (j, slot_msgs) in out[..core_len].iter_mut().enumerate() {
        for (k, slot) in slot_msgs.iter_mut().enumerate() {
            let q = &msg_q[(j * 4 + k) * h..(j * 4 + k + 1) * h];
            let s0: f64 = q
                .iter()
                .zip(prev_block.iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let s1: f64 = q
                .iter()
                .zip(prev_x_norm[..h].iter())
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>()
                * inv_sqrt_h;
            let m = s0.max(s1);
            let e0 = portable_exp_f64(s0 - m);
            let e1 = portable_exp_f64(s1 - m);
            let inv = 1.0 / (e0 + e1).max(1e-30);
            let p0 = (e0 * inv) as f32;
            let p1 = (e1 * inv) as f32;
            for ((d, &pb), &px) in slot[..h]
                .iter_mut()
                .zip(prev_block.iter())
                .zip(prev_x_norm[..h].iter())
            {
                *d = p0 * pb + p1 * px;
            }
        }
    }
}

// ============================================================================
// Strict Config Parsing
// ============================================================================

fn opt_usize(v: &Value, key: &str) -> Result<Option<usize>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "config field '{key}' must be an unsigned integer"
                ))
            }),
    }
}

fn opt_f64(v: &Value, key: &str) -> Result<Option<f64>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val
            .as_f64()
            .filter(|x| x.is_finite())
            .map(Some)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!("config field '{key}' must be a finite number"))
            }),
    }
}

fn opt_bool(v: &Value, key: &str) -> Result<Option<bool>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val.as_bool().map(Some).ok_or_else(|| {
            ExtRuntimeError::Validation(format!("config field '{key}' must be a boolean"))
        }),
    }
}

fn opt_u32(v: &Value, key: &str) -> Result<Option<u32>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "config field '{key}' must be a 32-bit unsigned integer"
                ))
            }),
    }
}

fn opt_u32_list(v: &Value, key: &str) -> Result<Vec<u32>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Number(n)) => {
            let id = n
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "config field '{key}' must be a 32-bit unsigned integer"
                    ))
                })?;
            Ok(vec![id])
        }
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for val in arr {
                let id = val
                    .as_u64()
                    .and_then(|u| u32::try_from(u).ok())
                    .ok_or_else(|| {
                        ExtRuntimeError::Validation(format!(
                            "config field '{key}' must contain 32-bit unsigned integers"
                        ))
                    })?;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            Ok(out)
        }
        Some(_) => Err(ExtRuntimeError::Validation(format!(
            "config field '{key}' must be an unsigned integer or array of unsigned integers"
        ))),
    }
}

/// Parsed configuration for an `Inkling-2-Mini` (`ArchFamily::Inkling2Loop`) `.n40pack` bundle.
#[derive(Debug, Clone)]
pub struct Inkling2LoopPackConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub qkv_proj_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub local_layer_ids: Vec<usize>,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub use_value_norm_no_gamma: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub n_layers_per_attn_res_block: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `Inkling2LoopPackRunner::load`.
pub(crate) fn inkling2_loop_arena_requirements(
    reader: &N40PackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    let (cfg, _) = Inkling2LoopPackConfig::from_pack(reader, arch)?;
    cfg.arena_requirements(reader)
}

impl Inkling2LoopPackConfig {
    pub fn is_local(&self, l: usize) -> bool {
        self.local_layer_ids.contains(&l)
    }

    pub fn is_global(&self, l: usize) -> bool {
        !self.is_local(l)
    }

    pub fn is_in_loop(&self, l: usize) -> bool {
        l >= self.core_start && l < self.core_end
    }

    pub fn core_len(&self) -> usize {
        self.core_end.saturating_sub(self.core_start)
    }

    pub fn logical_layer_schedule(&self) -> Vec<(usize, usize)> {
        let mut sched = Vec::new();
        if self.core_start < self.core_end {
            for l in 0..self.core_start {
                sched.push((l, 0));
            }
            for p in 0..self.num_passes {
                for l in self.core_start..self.core_end {
                    sched.push((l, p));
                }
            }
            for l in self.core_end..self.num_hidden_layers {
                sched.push((l, 0));
            }
        } else {
            for l in 0..self.num_hidden_layers {
                sched.push((l, 0));
            }
        }
        sched
    }

    fn from_pack(reader: &N40PackArchive, arch: &XyloArch) -> Result<(Self, usize)> {
        let cfg_entry = reader
            .manifest()
            .find_entry("config.json")
            .ok_or_else(|| ExtRuntimeError::EntryNotFound("config.json".into()))?;
        if cfg_entry.kind != EntryKind::Config {
            return Err(ExtRuntimeError::Validation(format!(
                "config.json: expected a Config entry, got {:?}",
                cfg_entry.kind
            )));
        }
        let raw = reader.read_entry("config.json")?;
        let top: Value = serde_json::from_slice(&raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("parsing config.json: {e}")))?;
        if !top.is_object() {
            return Err(ExtRuntimeError::Validation(
                "config.json must be a JSON object".into(),
            ));
        }
        let v = match top.get("text_config") {
            None | Some(Value::Null) => &top,
            Some(tc) if tc.is_object() => tc,
            Some(_) => {
                return Err(ExtRuntimeError::Validation(
                    "config field 'text_config' must be a JSON object".into(),
                ));
            }
        };

        for (scope, obj) in [("text_config", v), ("top-level", &top)] {
            if let Some(mt_val) = obj.get("model_type").filter(|m| !m.is_null()) {
                let mt = mt_val.as_str().ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{scope} config field 'model_type' must be a string"
                    ))
                })?;
                if !matches!(mt, "inkling2_loop" | "inkling2_loop_text") {
                    return Err(ExtRuntimeError::Validation(format!(
                        "Inkling2Loop does not support model_type '{mt}'"
                    )));
                }
            }
        }

        if opt_bool(v, "tie_word_embeddings")?
            .or(opt_bool(&top, "tie_word_embeddings")?)
            .unwrap_or(arch.tie_word_embeddings)
        {
            return Err(ExtRuntimeError::Validation(
                "Inkling2Loop does not support tie_word_embeddings=true".into(),
            ));
        }
        if !opt_bool(v, "attn_res_normalize_values")?.unwrap_or(true) {
            return Err(ExtRuntimeError::Validation(
                "Inkling2Loop requires attn_res_normalize_values=true".into(),
            ));
        }
        let n_shared_experts = opt_usize(v, "n_shared_experts")?.unwrap_or(0);
        if n_shared_experts != 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "Inkling2Loop does not support shared experts (n_shared_experts={n_shared_experts})"
            )));
        }
        if !opt_bool(v, "use_gate_bias")?.unwrap_or(true) {
            return Err(ExtRuntimeError::Validation(
                "Inkling2Loop requires use_gate_bias=true".into(),
            ));
        }
        for key in ["q_bias", "o_bias"] {
            if opt_bool(v, key)?.unwrap_or(false) {
                return Err(ExtRuntimeError::Validation(format!(
                    "Inkling2Loop does not support {key}=true"
                )));
            }
        }

        let hidden_size = opt_usize(v, "hidden_size")?
            .or_else(|| arch.hidden_size.map(|n| n as usize))
            .ok_or_else(|| ExtRuntimeError::Validation("missing hidden_size".into()))?;
        let config_layers = opt_usize(v, "num_hidden_layers")?;
        let num_hidden_layers = arch
            .num_hidden_layers
            .map(|n| n as usize)
            .or(config_layers)
            .ok_or_else(|| ExtRuntimeError::Validation("missing num_hidden_layers".into()))?;
        let full_layers = config_layers.unwrap_or(num_hidden_layers);
        if num_hidden_layers == 0 || num_hidden_layers > MAX_INKLING2_LAYERS {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid Inkling2Loop num_hidden_layers={num_hidden_layers} (expected 1..={MAX_INKLING2_LAYERS})"
            )));
        }
        if num_hidden_layers > full_layers {
            return Err(ExtRuntimeError::Validation(format!(
                "manifest num_hidden_layers={num_hidden_layers} exceeds config num_hidden_layers={full_layers}"
            )));
        }

        let vocab_size = opt_usize(v, "vocab_size")?
            .or_else(|| arch.vocab_size.map(|n| n as usize))
            .ok_or_else(|| ExtRuntimeError::Validation("missing vocab_size".into()))?;
        let unpadded_vocab_size = opt_usize(v, "unpadded_vocab_size")?.unwrap_or(vocab_size);
        if hidden_size == 0 || vocab_size == 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid Inkling2Loop dims: hidden_size={hidden_size}, vocab_size={vocab_size}"
            )));
        }
        if unpadded_vocab_size == 0 || unpadded_vocab_size > vocab_size {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid unpadded_vocab_size={unpadded_vocab_size} for vocab_size={vocab_size}"
            )));
        }

        let num_attention_heads = opt_usize(v, "num_attention_heads")?
            .or_else(|| arch.num_attention_heads.map(|n| n as usize))
            .ok_or_else(|| ExtRuntimeError::Validation("missing num_attention_heads".into()))?;
        let num_key_value_heads = opt_usize(v, "num_key_value_heads")?
            .or_else(|| arch.num_key_value_heads.map(|n| n as usize))
            .unwrap_or(num_attention_heads);
        if num_attention_heads == 0
            || num_key_value_heads == 0
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid Inkling2Loop heads: num_attention_heads={num_attention_heads}, num_key_value_heads={num_key_value_heads}"
            )));
        }
        let head_dim = match opt_usize(v, "head_dim")?.or_else(|| arch.head_dim.map(|n| n as usize))
        {
            Some(hd) => hd,
            None if hidden_size.is_multiple_of(num_attention_heads) => {
                hidden_size / num_attention_heads
            }
            None => {
                return Err(ExtRuntimeError::Validation(
                    "missing head_dim and hidden_size is not divisible by num_attention_heads"
                        .into(),
                ));
            }
        };
        if head_dim == 0 {
            return Err(ExtRuntimeError::Validation(
                "invalid Inkling2Loop head_dim=0".into(),
            ));
        }
        for (key, expected) in [
            ("swa_head_dim", head_dim),
            ("swa_num_attention_heads", num_attention_heads),
            ("swa_num_key_value_heads", num_key_value_heads),
        ] {
            if let Some(value) = opt_usize(v, key)?
                && value != expected
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "Inkling2Loop requires {key}={expected}, got {value}"
                )));
            }
        }

        let q_dim = checked_dimension(
            num_attention_heads.checked_mul(head_dim),
            "Inkling2Loop q_dim",
        )?;
        let kv_dim = checked_dimension(
            num_key_value_heads.checked_mul(head_dim),
            "Inkling2Loop kv_dim",
        )?;
        let qkv_proj_dim = checked_dimension(
            kv_dim.checked_mul(2).and_then(|d| q_dim.checked_add(d)),
            "Inkling2Loop qkv_proj_dim",
        )?;

        let rms_norm_eps = opt_f64(v, "rms_norm_eps")?
            .or(arch.rms_norm_eps)
            .unwrap_or(1e-6) as f32;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid rms_norm_eps={rms_norm_eps} (must be finite and > 0)"
            )));
        }
        let final_logit_softcapping = opt_f64(v, "final_logit_softcapping")?.unwrap_or(30.0) as f32;
        if !final_logit_softcapping.is_finite() || final_logit_softcapping < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid final_logit_softcapping={final_logit_softcapping} (must be finite and >= 0)"
            )));
        }

        let d_rel = opt_usize(v, "d_rel")?.unwrap_or(16);
        let rel_extent = opt_usize(v, "rel_extent")?.unwrap_or(1024);
        let sliding_window_size = opt_usize(v, "sliding_window_size")?.unwrap_or(1024);
        let sconv_kernel_size = opt_usize(v, "sconv_kernel_size")?.unwrap_or(4);
        if d_rel == 0 || rel_extent == 0 || sliding_window_size == 0 || sconv_kernel_size == 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid Inkling2Loop attention params: d_rel={d_rel}, rel_extent={rel_extent}, sliding_window_size={sliding_window_size}, sconv_kernel_size={sconv_kernel_size}"
            )));
        }

        // Static Conv4 divides by sqrt(5), and dynamic DynConv4 divides by 3.
        if sconv_kernel_size != 4 {
            return Err(ExtRuntimeError::Validation(format!(
                "Inkling2Loop requires sconv_kernel_size=4, got {sconv_kernel_size}"
            )));
        }

        let local_layer_ids = match v.get("local_layer_ids") {
            None | Some(Value::Null) => (0..num_hidden_layers).filter(|&i| i % 6 != 5).collect(),
            Some(Value::Array(arr)) => {
                let mut seen = BTreeSet::new();
                let mut ids = Vec::with_capacity(arr.len());
                for val in arr {
                    let id = val
                        .as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            ExtRuntimeError::Validation(
                                "config field 'local_layer_ids' must contain unsigned integers"
                                    .into(),
                            )
                        })?;
                    if id >= full_layers {
                        return Err(ExtRuntimeError::Validation(format!(
                            "local_layer_ids contains layer {id} >= num_hidden_layers {full_layers}"
                        )));
                    }
                    if !seen.insert(id) {
                        return Err(ExtRuntimeError::Validation(format!(
                            "local_layer_ids contains duplicate layer {id}"
                        )));
                    }
                    if id < num_hidden_layers {
                        ids.push(id);
                    }
                }
                ids
            }
            Some(_) => {
                return Err(ExtRuntimeError::Validation(
                    "config field 'local_layer_ids' must be an array of unsigned integers".into(),
                ));
            }
        };

        let qk_l2_clip_threshold = opt_f64(v, "qk_l2_clip_threshold")?.unwrap_or(22.627_417) as f32;
        if !qk_l2_clip_threshold.is_finite() || qk_l2_clip_threshold < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid qk_l2_clip_threshold={qk_l2_clip_threshold}"
            )));
        }
        let rel_l2_clip_threshold = opt_f64(v, "rel_l2_clip_threshold")?.unwrap_or(8.0) as f32;
        if !rel_l2_clip_threshold.is_finite() || rel_l2_clip_threshold < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid rel_l2_clip_threshold={rel_l2_clip_threshold}"
            )));
        }
        let use_value_norm_no_gamma = opt_bool(v, "use_value_norm_no_gamma")?.unwrap_or(true);
        let log_scaling_n_floor = opt_usize(v, "log_scaling_n_floor")?.unwrap_or(8192);
        if log_scaling_n_floor == 0 {
            return Err(ExtRuntimeError::Validation(
                "log_scaling_n_floor must be > 0".into(),
            ));
        }
        let log_scaling_alpha = opt_f64(v, "log_scaling_alpha")?.unwrap_or(0.1);
        if log_scaling_alpha < 0.0 || !(log_scaling_alpha as f32).is_finite() {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid log_scaling_alpha={log_scaling_alpha}"
            )));
        }
        let n_layers_per_attn_res_block = opt_usize(v, "n_layers_per_attn_res_block")?.unwrap_or(6);
        if n_layers_per_attn_res_block == 0 {
            return Err(ExtRuntimeError::Validation(
                "n_layers_per_attn_res_block must be > 0".into(),
            ));
        }

        let n_routed_experts = opt_usize(v, "n_routed_experts")?
            .or(opt_usize(v, "num_experts")?)
            .or_else(|| arch.num_experts.map(|n| n as usize))
            .unwrap_or(128);
        let num_experts_per_tok = opt_usize(v, "num_experts_per_tok")?
            .or_else(|| arch.num_experts_per_tok.map(|n| n as usize))
            .unwrap_or(8);
        let intermediate_size = opt_usize(v, "intermediate_size")?
            .or_else(|| arch.intermediate_size.map(|n| n as usize))
            .ok_or_else(|| ExtRuntimeError::Validation("missing intermediate_size".into()))?;
        if n_routed_experts == 0
            || num_experts_per_tok == 0
            || num_experts_per_tok > n_routed_experts
            || intermediate_size == 0
        {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid Inkling2Loop MoE dims: experts={n_routed_experts}, top_k={num_experts_per_tok}, inter={intermediate_size}"
            )));
        }
        let mlp_gate_softcap = opt_f64(v, "mlp_gate_softcap")?.unwrap_or(4.0) as f32;
        if !mlp_gate_softcap.is_finite() || mlp_gate_softcap < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid mlp_gate_softcap={mlp_gate_softcap}"
            )));
        }
        let mlp_up_softcap = opt_f64(v, "mlp_up_softcap")?.unwrap_or(25.0) as f32;
        if !mlp_up_softcap.is_finite() || mlp_up_softcap < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid mlp_up_softcap={mlp_up_softcap}"
            )));
        }
        let route_scale = opt_f64(v, "route_scale")?.unwrap_or(8.0) as f32;
        if !route_scale.is_finite() || route_scale <= 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid route_scale={route_scale} (must be finite and > 0)"
            )));
        }

        let loop_obj = match v.get("loop_config") {
            None | Some(Value::Null) => None,
            Some(lo) if lo.is_object() => Some(lo),
            Some(_) => {
                return Err(ExtRuntimeError::Validation(
                    "config field 'loop_config' must be a JSON object".into(),
                ));
            }
        };
        let is_varloop = loop_obj
            .map(|lo| opt_bool(lo, "is_varloop"))
            .transpose()?
            .flatten()
            .or(opt_bool(v, "is_varloop")?)
            .unwrap_or(false);
        if is_varloop {
            return Err(ExtRuntimeError::Validation(
                "Inkling2Loop does not support is_varloop=true".into(),
            ));
        }

        let raw_core_start = loop_obj
            .map(|lo| opt_usize(lo, "core_start"))
            .transpose()?
            .flatten()
            .or(opt_usize(v, "core_start")?)
            .unwrap_or(0);
        let raw_core_end = loop_obj
            .map(|lo| opt_usize(lo, "core_end"))
            .transpose()?
            .flatten()
            .or(opt_usize(v, "core_end")?)
            .unwrap_or(0);
        let num_passes = loop_obj
            .map(|lo| opt_usize(lo, "num_passes"))
            .transpose()?
            .flatten()
            .or(opt_usize(v, "num_passes")?)
            .unwrap_or(1);
        let gate_rank = loop_obj
            .map(|lo| opt_usize(lo, "gate_rank"))
            .transpose()?
            .flatten()
            .or(opt_usize(v, "gate_rank")?)
            .unwrap_or(64);

        if num_passes == 0 || num_passes > MAX_INKLING2_PASSES {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid loop_config.num_passes={num_passes} (expected 1..={MAX_INKLING2_PASSES})"
            )));
        }
        if raw_core_start > raw_core_end || raw_core_end > full_layers {
            return Err(ExtRuntimeError::Validation(format!(
                "invalid loop_config range core_start={raw_core_start}, core_end={raw_core_end} for num_hidden_layers={full_layers}"
            )));
        }
        let full_core_len = raw_core_end - raw_core_start;
        let (core_start, core_end) = if num_hidden_layers == full_layers {
            (raw_core_start, raw_core_end)
        } else {
            let lo = raw_core_start.min(num_hidden_layers);
            let hi = raw_core_end.min(num_hidden_layers);
            if lo < hi { (lo, hi) } else { (0, 0) }
        };
        if core_start == core_end && num_passes > 1 && num_hidden_layers == full_layers {
            return Err(ExtRuntimeError::Validation(format!(
                "loop_config.num_passes={num_passes} requires non-empty loop range core_start < core_end"
            )));
        }
        if core_start < core_end && gate_rank == 0 {
            return Err(ExtRuntimeError::Validation(
                "loop_config.gate_rank must be > 0 when core_start < core_end".into(),
            ));
        }

        let bos_token_id = opt_u32(v, "bos_token_id")?
            .or(opt_u32(&top, "bos_token_id")?)
            .or(arch.bos_token_id);
        let mut eos_token_ids = opt_u32_list(v, "eos_token_id")?;
        for id in opt_u32_list(&top, "eos_token_id")?
            .into_iter()
            .chain(opt_u32_list(v, "eos_token_ids")?)
            .chain(arch.eos_token_ids.iter().copied())
        {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        }

        let model_name = arch
            .model_name
            .clone()
            .or_else(|| {
                top.get("_name_or_path")
                    .or_else(|| top.get("model_name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "inkling2-loop".to_string());

        let cfg = Self {
            model_name,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            unpadded_vocab_size,
            rms_norm_eps,
            final_logit_softcapping,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            q_dim,
            kv_dim,
            qkv_proj_dim,
            d_rel,
            rel_extent,
            sliding_window_size,
            sconv_kernel_size,
            local_layer_ids,
            qk_l2_clip_threshold,
            rel_l2_clip_threshold,
            use_value_norm_no_gamma,
            log_scaling_n_floor,
            log_scaling_alpha: log_scaling_alpha as f32,
            n_layers_per_attn_res_block,
            n_routed_experts,
            num_experts_per_tok,
            intermediate_size,
            mlp_gate_softcap,
            mlp_up_softcap,
            route_scale,
            core_start,
            core_end,
            num_passes,
            gate_rank,
            bos_token_id,
            eos_token_ids,
        };
        Ok((cfg, full_core_len))
    }

    fn arena_requirements(&self, reader: &N40PackArchive) -> Result<(usize, usize)> {
        let a16_scale = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
            2
        } else {
            1
        };
        let in_scale = a16_scale
            * if reader.has_required_feature(FEATURE_W6_PLANES_V1) {
                2
            } else {
                1
            };
        let moe_up_dim = checked_dimension(
            self.intermediate_size.checked_mul(2),
            "Inkling2Loop MoE gate_up",
        )?;
        let max_in_elems = self.hidden_size.max(self.q_dim).max(self.intermediate_size);
        let max_out_elems = self
            .unpadded_vocab_size
            .max(self.qkv_proj_dim)
            .max(moe_up_dim)
            .max(self.hidden_size);
        let base_max_in = checked_arena_bytes(max_in_elems, in_scale, "Inkling2Loop input arena")?;
        let base_max_out =
            checked_arena_bytes(max_out_elems, a16_scale, "Inkling2Loop output arena")?;
        let (max_in, max_out) = pack_batched_arena_requirements(reader, base_max_in, base_max_out)?;
        pack_moe_chain_arena_requirements(reader, max_in, max_out)
    }
}

// ============================================================================
// Host-Side Entry Tracking & Pre-Load Validation
// ============================================================================

struct PackEntries<'a> {
    reader: &'a N40PackArchive,
    used: BTreeSet<&'a str>,
}

impl<'a> PackEntries<'a> {
    fn mark(&mut self, name: &str) -> Result<&'a BundleEntryMeta> {
        let entry = self
            .reader
            .manifest()
            .find_entry(name)
            .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_owned()))?;
        self.used.insert(entry.name.as_str());
        Ok(entry)
    }

    fn projection(&mut self, name: &str, k: usize, n: usize) -> Result<()> {
        self.used
            .extend(validate_proj_entry(self.reader, name, k, n)?);
        Ok(())
    }

    fn tensor_meta(&mut self, name: &str, expected_shape: &[usize]) -> Result<&'a BundleEntryMeta> {
        let entry = self.mark(name)?;
        if entry.kind != EntryKind::HostTensor {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: expected a host tensor, got {:?}",
                entry.kind
            )));
        }
        if !entry.shape.is_empty()
            && !entry
                .shape
                .iter()
                .copied()
                .eq(expected_shape.iter().map(|&d| d as u64))
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: tensor shape {:?}, expected {expected_shape:?}",
                entry.shape
            )));
        }
        Ok(entry)
    }

    fn read_tensor(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let expected_len = expected_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let expected_len = checked_dimension(expected_len, name)?;
        self.tensor_meta(name, expected_shape)?;
        let data = read_host_f32(self.reader, name)?;
        validate_length(name, "element", data.len(), expected_len)?;
        Ok(data)
    }

    fn read_optional_tensor(
        &mut self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Option<Vec<f32>>> {
        if self.reader.manifest().find_entry(name).is_some() {
            self.read_tensor(name, expected_shape).map(Some)
        } else {
            Ok(None)
        }
    }

    fn reject_unused(&self) -> Result<()> {
        for entry in &self.reader.manifest().entries {
            let auxiliary = matches!(
                (entry.kind, entry.name.as_str()),
                (EntryKind::Tokenizer, "tokenizer.json")
                    | (EntryKind::ChatTemplate, "chat_template.jinja")
                    | (
                        EntryKind::Config,
                        "config.json"
                            | "generation_config.json"
                            | "tokenizer_config.json"
                            | "special_tokens_map.json"
                    )
            );
            if !auxiliary && !self.used.contains(entry.name.as_str()) {
                return Err(unused_entry(&entry.name));
            }
        }
        Ok(())
    }
}

// ============================================================================
// Layer & Runtime State Structures
// ============================================================================

struct LoopController {
    down: Vec<f32>,   // [gate_rank, 2 * H]
    forget: Vec<f32>, // [H, gate_rank]
    gain: Vec<f32>,   // [H, gate_rank]
}

enum PreAttnNorm {
    Local(Vec<f32>),
    Global([Vec<f32>; 3]),
}

enum QkvProj {
    Fused(ShardedProj),
    Separate {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

enum KvSconvWeights {
    Local {
        k_folded: Vec<f32>, // [kv_dim, taps]
        v_folded: Vec<f32>, // [kv_dim, taps]
    },
    Global {
        k_static: Vec<f32>, // [taps, kv_dim]
        k_proj: Vec<f32>,   // [n_kv * taps, H]
        v_static: Vec<f32>, // [taps, kv_dim]
        v_proj: Vec<f32>,   // [n_kv * taps, H]
    },
}

struct Inkling2PhysicalLayer {
    is_global: bool,
    attn_res_attn_q: Option<Vec<f32>>, // [3 * H] (global) or [H] (local), None on l == 0
    attn_res_mlp_q: Vec<f32>,          // [H]
    controllers: Option<[LoopController; 4]>,
    pre_attn_norm: PreAttnNorm,
    qkv: QkvProj,
    q_l2_clip_scale: Vec<f32>,   // [n_heads * head_dim]
    rel_l2_clip_scale: Vec<f32>, // [n_heads * d_rel]
    wr_du: Vec<f32>,             // [n_heads * d_rel, H]
    rel_logits_proj: Vec<f32>,   // [d_rel, rel_extent]
    attn_sink_proj: Vec<f32>,    // [n_heads, H]
    gate_attn: Vec<f32>,         // [q_dim, H]
    kv_sconv: KvSconvWeights,
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    attn_sconv_folded: Vec<f32>, // [H, taps]
    mlp_norm: Vec<f32>,          // [H]
    mlp_sconv_folded: Vec<f32>,  // [H, taps]
    moe: Box<MoeLayerDispatch>,
}

struct PhysicalLayerPlan {
    is_global: bool,
    fused_qkv: bool,
    attn_res_attn_q: Option<Vec<f32>>,
    attn_res_mlp_q: Vec<f32>,
    controllers: Option<[LoopController; 4]>,
    pre_attn_norm: PreAttnNorm,
    q_l2_clip_scale: Vec<f32>,
    rel_l2_clip_scale: Vec<f32>,
    wr_du: Vec<f32>,
    rel_logits_proj: Vec<f32>,
    attn_sink_proj: Vec<f32>,
    gate_attn: Vec<f32>,
    kv_sconv: KvSconvWeights,
    o_smooth_inv: Option<Vec<f32>>,
    attn_sconv_folded: Vec<f32>,
    mlp_norm: Vec<f32>,
    mlp_sconv_folded: Vec<f32>,
    moe: Box<MoeLayerPlan>,
}

struct InklingAttnCache {
    is_global: bool,
    window: usize,
    cap: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    rel_extent: usize,
    k_buf: Vec<f32>, // [cap * kv_dim]
    v_buf: Vec<f32>, // [cap * kv_dim]
}

impl InklingAttnCache {
    fn new(
        is_global: bool,
        window: usize,
        max_seq_len: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        rel_extent: usize,
    ) -> Result<Self> {
        let kv_dim = checked_dimension(n_kv_heads.checked_mul(head_dim), "Inkling2Loop kv_dim")?;
        let cap = if is_global {
            max_seq_len
        } else {
            window.min(max_seq_len)
        };
        let buf_len = checked_dimension(cap.checked_mul(kv_dim), "Inkling2Loop KV cache")?;
        Ok(Self {
            is_global,
            window,
            cap,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            rel_extent,
            k_buf: zeroed_f32(buf_len, "Inkling2Loop K cache")?,
            v_buf: zeroed_f32(buf_len, "Inkling2Loop V cache")?,
        })
    }

    fn reset(&mut self) {
        self.k_buf.fill(0.0);
        self.v_buf.fill(0.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn step_into(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        rel: &[f32],
        sink: &[f32],
        pos: usize,
        scores: &mut Vec<f64>,
        out: &mut [f32],
    ) {
        let slot = if self.is_global {
            pos
        } else {
            pos % self.window
        };
        debug_assert!(slot < self.cap);
        let dst_off = slot * self.kv_dim;
        self.k_buf[dst_off..dst_off + self.kv_dim].copy_from_slice(&k[..self.kv_dim]);
        self.v_buf[dst_off..dst_off + self.kv_dim].copy_from_slice(&v[..self.kv_dim]);

        let active = if self.is_global {
            pos + 1
        } else {
            (pos + 1).min(self.window)
        };
        let scale = (self.head_dim as f64).sqrt().recip();
        let gqa = (self.n_heads / self.n_kv_heads).max(1);
        let hd = self.head_dim;
        out[..self.n_heads * hd].fill(0.0);

        for h in 0..self.n_heads {
            let kv_h = h / gqa;
            let qh = &q[h * hd..(h + 1) * hd];
            let rel_h = &rel[h * self.rel_extent..(h + 1) * self.rel_extent];
            scores.clear();
            let mut max_s = f64::from(sink[h]);

            for s in 0..active {
                let d = if self.is_global {
                    pos - s
                } else {
                    ((pos % self.window) + self.window - s) % self.window
                };
                let k_off = s * self.kv_dim + kv_h * hd;
                let kh = &self.k_buf[k_off..k_off + hd];
                let dot: f64 = qh
                    .iter()
                    .zip(kh.iter())
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let bias = if d < self.rel_extent {
                    f64::from(rel_h[d])
                } else {
                    0.0
                };
                let sc = dot * scale + bias;
                max_s = max_s.max(sc);
                scores.push(sc);
            }
            scores.push(f64::from(sink[h]));

            let mut sum_e = 0.0f64;
            for sc in scores.iter_mut() {
                *sc = portable_exp_f64(*sc - max_s);
                sum_e += *sc;
            }
            let inv = 1.0 / sum_e.max(1e-30);
            let oh = &mut out[h * hd..(h + 1) * hd];
            for (s, &w) in scores[..active].iter().enumerate() {
                let p = (w * inv) as f32;
                let v_off = s * self.kv_dim + kv_h * hd;
                let vh = &self.v_buf[v_off..v_off + hd];
                crate::host_simd::axpy_inplace(oh, vh, p);
            }
        }
    }
}

struct LogicalAppState {
    attn: InklingAttnCache,
    k_sconv_state: Vec<f32>,    // [(taps - 1) * kv_dim]
    v_sconv_state: Vec<f32>,    // [(taps - 1) * kv_dim]
    attn_sconv_state: Vec<f32>, // [(taps - 1) * H]
    mlp_sconv_state: Vec<f32>,  // [(taps - 1) * H]
}

impl LogicalAppState {
    fn new(is_global: bool, cfg: &Inkling2LoopPackConfig, max_seq_len: usize) -> Result<Self> {
        let hist = cfg.sconv_kernel_size.saturating_sub(1);
        let kv_hist = checked_dimension(hist.checked_mul(cfg.kv_dim), "Inkling2Loop KV sconv")?;
        let h_hist = checked_dimension(hist.checked_mul(cfg.hidden_size), "Inkling2Loop H sconv")?;
        Ok(Self {
            attn: InklingAttnCache::new(
                is_global,
                cfg.sliding_window_size,
                max_seq_len,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rel_extent,
            )?,
            k_sconv_state: zeroed_f32(kv_hist, "Inkling2Loop k_sconv_state")?,
            v_sconv_state: zeroed_f32(kv_hist, "Inkling2Loop v_sconv_state")?,
            attn_sconv_state: zeroed_f32(h_hist, "Inkling2Loop attn_sconv_state")?,
            mlp_sconv_state: zeroed_f32(h_hist, "Inkling2Loop mlp_sconv_state")?,
        })
    }

    fn reset(&mut self) {
        self.attn.reset();
        self.k_sconv_state.fill(0.0);
        self.v_sconv_state.fill(0.0);
        self.attn_sconv_state.fill(0.0);
        self.mlp_sconv_state.fill(0.0);
    }
}

struct Inkling2Scratch {
    embed_row: Vec<f32>,           // [H]
    x: Vec<f32>,                   // [H]
    pre_x: Vec<f32>,               // [H]
    ins: [Vec<f32>; 3],            // 3 x [H]
    hq_raw: Vec<f32>,              // [H]
    hk_raw: Vec<f32>,              // [H]
    hv_raw: Vec<f32>,              // [H]
    hq_rot: Vec<f32>,              // [H]
    hk_rot: Vec<f32>,              // [H]
    hv_rot: Vec<f32>,              // [H]
    qkv_buf: Vec<f32>,             // [qkv_proj_dim]
    q: Vec<f32>,                   // [q_dim]
    k_raw: Vec<f32>,               // [kv_dim]
    v_raw: Vec<f32>,               // [kv_dim]
    k: Vec<f32>,                   // [kv_dim]
    v: Vec<f32>,                   // [kv_dim]
    dyn_taps: Vec<f32>,            // [n_kv * taps]
    rs: Vec<f32>,                  // [n_heads * d_rel]
    rel: Vec<f32>,                 // [n_heads * rel_extent]
    sink: Vec<f32>,                // [n_heads]
    attn_out: Vec<f32>,            // [q_dim]
    gate_logits: Vec<f32>,         // [q_dim]
    o_buf: Vec<f32>,               // [H]
    c_out: Vec<f32>,               // [H]
    res: Vec<f32>,                 // [H]
    mi_in: [Vec<f32>; 1],          // 1 x [H]
    mlp_in_raw: Vec<f32>,          // [H]
    mlp_in_rot: Vec<f32>,          // [H]
    moe_out: Vec<f32>,             // [H]
    mc_out: Vec<f32>,              // [H]
    p_norm: Vec<f32>,              // [H]
    ar_scores: Vec<f64>,           // [max_blocks + 1]
    attn_scores: Vec<f64>,         // [max_seq_len + 1]
    ctrl_cat: Vec<f32>,            // [2 * H]
    ctrl_z: Vec<f32>,              // [gate_rank]
    ctrl_fg: Vec<f32>,             // [H]
    ctrl_gn: Vec<f32>,             // [H]
    prev_block: Vec<f32>,          // [H]
    prev_x: Vec<f32>,              // [H]
    pass_msgs: Vec<[Vec<f32>; 4]>, // [core_len][4][H]
    xn_rot: Vec<f32>,              // [H]
    moe: MoeScratch,
    logits: Vec<f32>, // [unpadded_vocab_size]
}

// ============================================================================
// Inkling2LoopPackRunner
// ============================================================================

/// Multi-core `.n40pack` runner for `Inkling-2-Mini` (`ArchFamily::Inkling2Loop`).
pub struct Inkling2LoopPackRunner {
    pub(crate) chat_template: PackChatTemplate,
    cfg: Inkling2LoopPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn Npu40Device>>,
    io: Option<SharedIoArena>,
    expert_pool: Option<ExpertStreamPool>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    embed_norm: Vec<f32>,
    attn_res_output_query: Vec<f32>,
    middle_cycle_msg_q: Option<Vec<f32>>,
    hadamard_blk: usize,
    layers: Vec<Inkling2PhysicalLayer>,
    app_states: Vec<LogicalAppState>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    scratch: Inkling2Scratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Inkling2LoopPackRunner {
    fn drop(&mut self) {
        if let Some(dev) = &self.dev
            && self
                .io
                .as_mut()
                .is_none_or(|io| io.confirm_idle(dev.as_ref(), self.opts.timeout_ms))
        {
            let _ = dev.unlock_cores(CoreSelection::all());
        }
    }
}

impl Inkling2LoopPackRunner {
    #[cfg(test)]
    pub(crate) fn io_mut(&mut self) -> Option<&mut SharedIoArena> {
        self.io.as_mut()
    }

    #[cfg(test)]
    pub(crate) fn io_phys(&self) -> Option<(u64, u64)> {
        self.io.as_ref().map(SharedIoArena::phys)
    }

    pub fn load(pack_path: &Path, opts: PackLlmOptions) -> Result<Self> {
        let trace_file = opts.create_dispatch_trace_file()?;
        let reader = Arc::new(N40PackArchive::open(pack_path)?);
        check_lm_head_bank_spans(&reader, &opts.backend)?;
        check_pack_relocs(&reader, &opts.backend)?;
        Self::load_checked(pack_path, &reader, opts, trace_file, |_| Ok(()))
    }

    pub(crate) fn load_with_trace_file(
        pack_path: &Path,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
    ) -> Result<Self> {
        let reader = Arc::new(N40PackArchive::open(pack_path)?);
        Self::load_checked(pack_path, &reader, opts, trace_file, |_| Ok(()))
    }

    pub(crate) fn load_checked(
        pack_path: &Path,
        reader: &Arc<N40PackArchive>,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
        prepare: impl FnOnce(&PackLlmOptions) -> Result<()>,
    ) -> Result<Self> {
        if opts.max_seq_len == 0 {
            return Err(ExtRuntimeError::Validation(
                "max_seq_len must be > 0".into(),
            ));
        }
        let t_load = Instant::now();
        reader.require_npu40_target()?;
        let arch = reader
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("n40pack missing xylo_arch".into()))?;
        if arch.family != ArchFamily::Inkling2Loop {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Inkling2Loop in {}, got {:?}",
                pack_path.display(),
                arch.family
            )));
        }

        let chat_template = ChatTemplate::for_pack(reader);
        let (mut cfg, full_core_len) = Inkling2LoopPackConfig::from_pack(reader, arch)?;
        if opts.kv_compact {
            eprintln!("  [pack-llm] --kv-compact has no effect on Inkling-2 packs");
        }
        extend_generation_eos(reader, &mut cfg.eos_token_ids)?;
        if cfg.num_hidden_layers > reader.manifest().entries.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "num_hidden_layers {} exceeds the pack's {} entries",
                cfg.num_hidden_layers,
                reader.manifest().entries.len()
            )));
        }
        let (max_in, max_out) = cfg.arena_requirements(reader)?;
        let hadamard_blk = parse_hadamard_max_block(reader)?;

        let tokenizer = if reader.manifest().find_entry("tokenizer.json").is_some() {
            let tok_raw = reader.read_entry("tokenizer.json")?;
            Some(
                SimpleTokenizer::from_hf_bytes(&tok_raw)
                    .map_err(|e| ExtRuntimeError::Validation(format!("tokenizer.json: {e}")))?,
            )
        } else {
            None
        };

        // Phase 1: validate every host tensor, projection, MoE plan, unused entry, and budget
        // on the host before opening any device or allocating NPU DDR.
        let mut entries = PackEntries {
            reader: reader.as_ref(),
            used: BTreeSet::new(),
        };
        if reader.manifest().find_entry("hadamard_max_block").is_some() {
            entries.tensor_meta("hadamard_max_block", &[1])?;
        }

        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim;
        let kv_dim = cfg.kv_dim;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let d_rel = cfg.d_rel;
        let rel_ext = cfg.rel_extent;
        let taps = cfg.sconv_kernel_size;
        let rank = cfg.gate_rank;
        let two_h = checked_dimension(h.checked_mul(2), "Inkling2Loop 2*H")?;
        let n_heads_d_rel = checked_dimension(n_heads.checked_mul(d_rel), "Inkling2Loop wr_du")?;
        let n_kv_taps = checked_dimension(n_kv.checked_mul(taps), "Inkling2Loop sconv_proj")?;

        let emb_dtype = entries
            .tensor_meta("embed_tokens", &[cfg.vocab_size, h])?
            .dtype
            .unwrap_or(HostTensorDtype::Fp32);
        if matches!(emb_dtype, HostTensorDtype::Q8 | HostTensorDtype::Q4) {
            entries.tensor_meta("embed_tokens_scales", &[cfg.vocab_size])?;
        }
        let embed_tokens = read_host_table(
            reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            cfg.vocab_size,
        )?;
        let embed_norm = entries.read_tensor("embed_norm", &[h])?;
        let attn_res_output_query = entries.read_tensor("attn_res_output_query", &[h])?;
        let core_len = cfg.core_len();
        let middle_cycle_msg_q = if full_core_len > 0 {
            // The pack stores all core slots even when it contains fewer layers.
            let mut queries = entries.read_tensor("middle_cycle_msg_q", &[full_core_len, 4, h])?;
            queries.truncate(core_len * 4 * h);
            (core_len > 0).then_some(queries)
        } else {
            None
        };
        let final_norm = entries.read_tensor("final_norm", &[h])?;
        entries.projection("lm_head", h, cfg.unpadded_vocab_size)?;

        let moe_dims = MoeDims {
            hidden: h,
            num_experts: cfg.n_routed_experts,
            top_k: cfg.num_experts_per_tok,
            inter: cfg.intermediate_size,
            shared_inter: 0,
        };

        let mut plans = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");
            let is_glob = cfg.is_global(l);
            let in_loop = cfg.is_in_loop(l);

            let attn_res_attn_q = if l > 0 {
                let shape: &[usize] = if is_glob { &[3, h] } else { &[h] };
                Some(entries.read_tensor(&name("attn_res_attn_q"), shape)?)
            } else {
                None
            };
            let attn_res_mlp_q = entries.read_tensor(&name("attn_res_mlp_q"), &[h])?;

            let controllers = if in_loop {
                let mut arr = Vec::with_capacity(4);
                for cname in CTRL_NAMES {
                    let down = entries
                        .read_tensor(&name(&format!("ctrl_{cname}_down")), &[rank, two_h])?;
                    let forget =
                        entries.read_tensor(&name(&format!("ctrl_{cname}_forget")), &[h, rank])?;
                    let gain =
                        entries.read_tensor(&name(&format!("ctrl_{cname}_gain")), &[h, rank])?;
                    arr.push(LoopController { down, forget, gain });
                }
                let arr: [LoopController; 4] = arr.try_into().map_err(|_| {
                    ExtRuntimeError::Validation(format!("{prefix}: expected 4 loop controllers"))
                })?;
                Some(arr)
            } else {
                None
            };

            let pre_attn_norm = if is_glob {
                PreAttnNorm::Global([
                    entries.read_tensor(&name("q_input_norm"), &[h])?,
                    entries.read_tensor(&name("k_input_norm"), &[h])?,
                    entries.read_tensor(&name("v_input_norm"), &[h])?,
                ])
            } else {
                PreAttnNorm::Local(entries.read_tensor(&name("attn_norm"), &[h])?)
            };

            let fused_qkv = has_proj_entry(reader, &name("qkv_proj"));
            if fused_qkv {
                if is_glob || in_loop {
                    return Err(ExtRuntimeError::Validation(format!(
                        "{prefix}_qkv_proj: fused QKV is only valid on non-looped local layers"
                    )));
                }
                entries.projection(&name("qkv_proj"), h, cfg.qkv_proj_dim)?;
            } else {
                entries.projection(&name("q_proj"), h, q_dim)?;
                entries.projection(&name("k_proj"), h, kv_dim)?;
                entries.projection(&name("v_proj"), h, kv_dim)?;
            }

            let q_l2_clip_scale =
                entries.read_tensor(&name("q_l2_clip_scale"), &[n_heads, cfg.head_dim])?;
            let rel_l2_clip_scale =
                entries.read_tensor(&name("rel_l2_clip_scale"), &[n_heads, d_rel])?;
            let wr_du = entries.read_tensor(&name("wr_du"), &[n_heads_d_rel, h])?;
            let rel_logits_proj =
                entries.read_tensor(&name("rel_logits_proj"), &[d_rel, rel_ext])?;
            let attn_sink_proj = entries.read_tensor(&name("attn_sink_proj"), &[n_heads, h])?;
            let gate_attn = entries.read_tensor(&name("gate_attn"), &[q_dim, h])?;

            let kv_sconv = if is_glob {
                KvSconvWeights::Global {
                    k_static: entries.read_tensor(&name("k_sconv_static"), &[taps, kv_dim])?,
                    k_proj: entries.read_tensor(&name("k_sconv_proj"), &[n_kv_taps, h])?,
                    v_static: entries.read_tensor(&name("v_sconv_static"), &[taps, kv_dim])?,
                    v_proj: entries.read_tensor(&name("v_sconv_proj"), &[n_kv_taps, h])?,
                }
            } else {
                let k_raw = entries.read_tensor(&name("k_sconv"), &[kv_dim, taps])?;
                let v_raw = entries.read_tensor(&name("v_sconv"), &[kv_dim, taps])?;
                KvSconvWeights::Local {
                    k_folded: fold_conv4_weights(&k_raw, kv_dim, taps),
                    v_folded: fold_conv4_weights(&v_raw, kv_dim, taps),
                }
            };

            entries.projection(&name("o_proj"), q_dim, h)?;
            let o_smooth_inv = entries.read_optional_tensor(&name("o_in_smooth_inv"), &[q_dim])?;
            let attn_sconv_raw = entries.read_tensor(&name("attn_sconv"), &[h, taps])?;
            let attn_sconv_folded = fold_conv4_weights(&attn_sconv_raw, h, taps);
            let mlp_norm = entries.read_tensor(&name("mlp_norm"), &[h])?;
            let mlp_sconv_raw = entries.read_tensor(&name("mlp_sconv"), &[h, taps])?;
            let mlp_sconv_folded = fold_conv4_weights(&mlp_sconv_raw, h, taps);

            let moe_plan = MoeLayerPlan::read_swiglu_softcap(
                reader,
                l,
                moe_dims,
                cfg.mlp_gate_softcap,
                cfg.mlp_up_softcap,
                &mut entries.used,
            )?;
            let (scale, normalize) = moe_plan.routing();
            if scale != cfg.route_scale || !normalize {
                return Err(ExtRuntimeError::Validation(format!(
                    "{prefix}_moe_meta.json: routed_scaling_factor {scale} or norm_topk_prob {normalize} does not match config (route_scale={}, norm_topk_prob=true)",
                    cfg.route_scale
                )));
            }
            let (plan_in, plan_out) = moe_plan.max_io_bytes();
            if plan_in > max_in || plan_out > max_out {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer {l}: expert transfers of {plan_in} and {plan_out} B exceed the I/O buffers ({max_in} and {max_out} B)"
                )));
            }

            plans.push(PhysicalLayerPlan {
                is_global: is_glob,
                fused_qkv,
                attn_res_attn_q,
                attn_res_mlp_q,
                controllers,
                pre_attn_norm,
                q_l2_clip_scale,
                rel_l2_clip_scale,
                wr_du,
                rel_logits_proj,
                attn_sink_proj,
                gate_attn,
                kv_sconv,
                o_smooth_inv,
                attn_sconv_folded,
                mlp_norm,
                mlp_sconv_folded,
                moe: Box::new(moe_plan),
            });
        }

        entries.reject_unused()?;
        let moe_plan_refs: Vec<&MoeLayerPlan> = plans.iter().map(|p| p.moe.as_ref()).collect();
        let budget_plan = opts
            .expert_budget_mib
            .map(|mib| ExpertBudgetPlan::plan(&moe_plan_refs, mib))
            .transpose()?;
        prepare(&opts)?;

        // Phase 2: open device, build I/O arena, and upload projections & expert slabs.
        let dev: Option<Arc<dyn Npu40Device>> = match &opts.backend {
            PackBackend::Device(path) => {
                let rt = Npu40Runtime::open_device(path)?;
                let d = rt.device().clone();
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::Mock => {
                let d = open_mock_device(&opts);
                d.lock_cores(CoreSelection::all(), LockCoreMode::All)?;
                Some(d)
            }
            PackBackend::CpuSim => None,
        };

        let mut alloc = BankAllocator::new(opts.num_banks);
        let io = if let Some(ref d) = dev {
            Some(
                SharedIoArena::new(
                    d,
                    &mut alloc,
                    max_in,
                    max_out,
                    opts.use_mmap_imem,
                    opts.shared_io,
                )?
                .with_dispatch_trace(trace_file, t_load),
            )
        } else {
            None
        };
        let active_budget = budget_plan.filter(|bp| bp.pool_slots() > 0);
        let mut expert_pool = if let Some(ref bp) = active_budget {
            Some(if let Some(ref d) = dev {
                ExpertStreamPool::new(d.clone(), &mut alloc, bp.pool_slots(), bp.slot_geom())?
            } else {
                ExpertStreamPool::new_cpu_sim(bp.pool_slots(), bp.slot_geom())
            })
        } else {
            None
        };

        let load_proj = |alloc: &mut BankAllocator, name: &str, k, n| -> Result<ShardedProj> {
            let p = load_sharded_proj(
                reader,
                name,
                &opts.backend,
                dev.as_ref(),
                alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            p.validate_dims(k, n, name)?;
            Ok(p)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, plan) in plans.into_iter().enumerate() {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");
            let qkv = if plan.fused_qkv {
                QkvProj::Fused(load_proj(
                    &mut alloc,
                    &name("qkv_proj"),
                    h,
                    cfg.qkv_proj_dim,
                )?)
            } else {
                QkvProj::Separate {
                    q: load_proj(&mut alloc, &name("q_proj"), h, q_dim)?,
                    k: load_proj(&mut alloc, &name("k_proj"), h, kv_dim)?,
                    v: load_proj(&mut alloc, &name("v_proj"), h, kv_dim)?,
                }
            };
            let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
            let moe = MoeLayerDispatch::load_with_placement(
                reader,
                active_budget.as_ref().map(|_| reader),
                *plan.moe,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
                l,
                active_budget.as_ref().map(|bp| bp.layer(l)),
            )?;
            layers.push(Inkling2PhysicalLayer {
                is_global: plan.is_global,
                attn_res_attn_q: plan.attn_res_attn_q,
                attn_res_mlp_q: plan.attn_res_mlp_q,
                controllers: plan.controllers,
                pre_attn_norm: plan.pre_attn_norm,
                qkv,
                q_l2_clip_scale: plan.q_l2_clip_scale,
                rel_l2_clip_scale: plan.rel_l2_clip_scale,
                wr_du: plan.wr_du,
                rel_logits_proj: plan.rel_logits_proj,
                attn_sink_proj: plan.attn_sink_proj,
                gate_attn: plan.gate_attn,
                kv_sconv: plan.kv_sconv,
                o_proj,
                o_smooth_inv: plan.o_smooth_inv,
                attn_sconv_folded: plan.attn_sconv_folded,
                mlp_norm: plan.mlp_norm,
                mlp_sconv_folded: plan.mlp_sconv_folded,
                moe: Box::new(moe),
            });
        }

        if let (Some(bp), Some(pool)) = (active_budget.as_ref(), expert_pool.as_mut()) {
            let order = bp.prefill_order();
            pool.prefill_experts(&order, |layer_idx, eid| {
                layers[layer_idx].moe.host_expert_payload(eid)
            })?;
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.unpadded_vocab_size)?;
        MoeLayerDispatch::place_programs(
            layers.iter_mut().map(|layer| layer.moe.as_mut()),
            dev.as_ref(),
            &mut alloc,
            opts.verbose,
        )?;

        let schedule = cfg.logical_layer_schedule();
        let mut app_states = Vec::with_capacity(schedule.len());
        for &(l, _) in &schedule {
            app_states.push(LogicalAppState::new(
                cfg.is_global(l),
                &cfg,
                opts.max_seq_len,
            )?);
        }

        let rel_len = checked_dimension(n_heads.checked_mul(rel_ext), "Inkling2Loop rel")?;
        let mut pass_msgs = Vec::with_capacity(core_len);
        for _ in 0..core_len {
            pass_msgs.push([
                zeroed_f32(h, "Inkling2Loop pass_msg")?,
                zeroed_f32(h, "Inkling2Loop pass_msg")?,
                zeroed_f32(h, "Inkling2Loop pass_msg")?,
                zeroed_f32(h, "Inkling2Loop pass_msg")?,
            ]);
        }

        let scratch = Inkling2Scratch {
            embed_row: zeroed_f32(h, "Inkling2Loop embed_row")?,
            x: zeroed_f32(h, "Inkling2Loop x")?,
            pre_x: zeroed_f32(h, "Inkling2Loop pre_x")?,
            ins: [
                zeroed_f32(h, "Inkling2Loop ins")?,
                zeroed_f32(h, "Inkling2Loop ins")?,
                zeroed_f32(h, "Inkling2Loop ins")?,
            ],
            hq_raw: zeroed_f32(h, "Inkling2Loop hq_raw")?,
            hk_raw: zeroed_f32(h, "Inkling2Loop hk_raw")?,
            hv_raw: zeroed_f32(h, "Inkling2Loop hv_raw")?,
            hq_rot: zeroed_f32(h, "Inkling2Loop hq_rot")?,
            hk_rot: zeroed_f32(h, "Inkling2Loop hk_rot")?,
            hv_rot: zeroed_f32(h, "Inkling2Loop hv_rot")?,
            qkv_buf: zeroed_f32(cfg.qkv_proj_dim, "Inkling2Loop qkv_buf")?,
            q: zeroed_f32(q_dim, "Inkling2Loop q")?,
            k_raw: zeroed_f32(kv_dim, "Inkling2Loop k_raw")?,
            v_raw: zeroed_f32(kv_dim, "Inkling2Loop v_raw")?,
            k: zeroed_f32(kv_dim, "Inkling2Loop k")?,
            v: zeroed_f32(kv_dim, "Inkling2Loop v")?,
            dyn_taps: zeroed_f32(n_kv_taps, "Inkling2Loop dyn_taps")?,
            rs: zeroed_f32(n_heads_d_rel, "Inkling2Loop rs")?,
            rel: zeroed_f32(rel_len, "Inkling2Loop rel")?,
            sink: zeroed_f32(n_heads, "Inkling2Loop sink")?,
            attn_out: zeroed_f32(q_dim, "Inkling2Loop attn_out")?,
            gate_logits: zeroed_f32(q_dim, "Inkling2Loop gate_logits")?,
            o_buf: zeroed_f32(h, "Inkling2Loop o_buf")?,
            c_out: zeroed_f32(h, "Inkling2Loop c_out")?,
            res: zeroed_f32(h, "Inkling2Loop res")?,
            mi_in: [zeroed_f32(h, "Inkling2Loop mi_in")?],
            mlp_in_raw: zeroed_f32(h, "Inkling2Loop mlp_in_raw")?,
            mlp_in_rot: zeroed_f32(h, "Inkling2Loop mlp_in_rot")?,
            moe_out: zeroed_f32(h, "Inkling2Loop moe_out")?,
            mc_out: zeroed_f32(h, "Inkling2Loop mc_out")?,
            p_norm: zeroed_f32(h, "Inkling2Loop p_norm")?,
            ar_scores: Vec::with_capacity(
                cfg.num_hidden_layers
                    .div_ceil(cfg.n_layers_per_attn_res_block)
                    + 2,
            ),
            attn_scores: Vec::with_capacity(opts.max_seq_len.saturating_add(1)),
            ctrl_cat: zeroed_f32(
                if core_len > 0 { two_h } else { 0 },
                "Inkling2Loop ctrl_cat",
            )?,
            ctrl_z: zeroed_f32(if core_len > 0 { rank } else { 0 }, "Inkling2Loop ctrl_z")?,
            ctrl_fg: zeroed_f32(if core_len > 0 { h } else { 0 }, "Inkling2Loop ctrl_fg")?,
            ctrl_gn: zeroed_f32(if core_len > 0 { h } else { 0 }, "Inkling2Loop ctrl_gn")?,
            prev_block: zeroed_f32(if core_len > 0 { h } else { 0 }, "Inkling2Loop prev_block")?,
            prev_x: zeroed_f32(if core_len > 0 { h } else { 0 }, "Inkling2Loop prev_x")?,
            pass_msgs,
            xn_rot: zeroed_f32(h, "Inkling2Loop xn_rot")?,
            moe: MoeScratch::new(moe_dims),
            logits: zeroed_f32(cfg.unpadded_vocab_size, "Inkling2Loop logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (Inkling2Loop, {} phys -> {} logical, runtime=npu40-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                cfg.num_hidden_layers,
                app_states.len(),
                alloc.total_allocated as f64 / (1024.0 * 1024.0),
            );
            MoeLayerDispatch::report_input_reuse(layers.iter().map(|layer| layer.moe.as_ref()));
        }

        Ok(Self {
            chat_template,
            cfg,
            opts,
            dev,
            io,
            expert_pool,
            tokenizer,
            embed_tokens,
            embed_norm,
            attn_res_output_query,
            middle_cycle_msg_q,
            hadamard_blk,
            layers,
            app_states,
            final_norm,
            lm_head,
            scratch,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn config(&self) -> &Inkling2LoopPackConfig {
        &self.cfg
    }

    pub fn pack_compiler(&self) -> &str {
        &self.pack_compiler
    }

    pub fn tokenizer(&self) -> Option<&SimpleTokenizer> {
        self.tokenizer.as_ref()
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.cfg.bos_token_id
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.cfg.eos_token_ids
    }

    pub fn load_ms(&self) -> f64 {
        self.load_ms
    }

    pub fn ddr_allocated_bytes(&self) -> u64 {
        self.ddr_allocated_bytes
    }

    pub fn shutdown(&mut self) -> Result<()> {
        let mut result = self.io.as_mut().map_or(Ok(()), SharedIoArena::shutdown);
        if let Some(pool) = self.expert_pool.as_mut() {
            result = result.and(pool.shutdown());
        }
        for layer in &mut self.layers {
            result = result.and(layer.moe.shutdown());
        }
        if let Err(err) = &result
            && let Some(io) = &mut self.io
        {
            io.mark_aborted(err.to_string());
        }
        result
    }

    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        ChatTemplate::or_general(&self.chat_template, ArchFamily::Inkling2Loop).render(
            user_prompt,
            thought_stub,
            None,
        )
    }

    pub fn reset(&mut self) {
        for st in &mut self.app_states {
            st.reset();
        }
    }

    pub fn reset_state(&mut self) {
        self.reset();
    }

    fn check_token_id(&self, token_id: usize) -> Result<()> {
        if token_id >= self.cfg.unpadded_vocab_size {
            return Err(ExtRuntimeError::Validation(format!(
                "token_id {token_id} >= unpadded_vocab_size {}",
                self.cfg.unpadded_vocab_size
            )));
        }
        Ok(())
    }

    fn check_prompt(&self, token_ids: &[u32]) -> Result<()> {
        let len = token_ids.len();
        if len > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "prompt length {len} exceeds max_seq_len {}",
                self.opts.max_seq_len
            )));
        }
        for &token_id in token_ids {
            self.check_token_id(token_id as usize)?;
        }
        Ok(())
    }

    fn dispatch_totals(&self) -> DispatchTotals {
        self.io
            .as_ref()
            .map(|io| io.counters().totals())
            .unwrap_or_default()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_physical_layer<const TRACE: bool>(
        &mut self,
        l: usize,
        app_idx: usize,
        pos: usize,
        blocks: &mut Vec<Vec<f32>>,
        msg_slot: Option<usize>,
        npu_ns: &mut u64,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim;
        let kv_dim = self.cfg.kv_dim;
        let n_heads = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let head_dim = self.cfg.head_dim;
        let d_rel = self.cfg.d_rel;
        let rel_ext = self.cfg.rel_extent;
        let taps = self.cfg.sconv_kernel_size;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let rank = self.cfg.gate_rank;
        let boundary = l.is_multiple_of(self.cfg.n_layers_per_attn_res_block);

        let layer = &mut self.layers[l];
        let app = &mut self.app_states[app_idx];
        let sc = &mut self.scratch;

        // 1. Pre-attention Block Attention Residuals.
        match &layer.attn_res_attn_q {
            None => {
                sc.ins[0].copy_from_slice(&sc.x);
                sc.ins[1].copy_from_slice(&sc.x);
                sc.ins[2].copy_from_slice(&sc.x);
            }
            Some(aq) if layer.is_global => {
                attn_res_into(
                    aq,
                    3,
                    h,
                    blocks,
                    &sc.x,
                    eps,
                    &mut sc.p_norm,
                    &mut sc.ar_scores,
                    &mut sc.ins,
                );
            }
            Some(aq) => {
                attn_res_into(
                    aq,
                    1,
                    h,
                    blocks,
                    &sc.x,
                    eps,
                    &mut sc.p_norm,
                    &mut sc.ar_scores,
                    &mut sc.ins[..1],
                );
                let (first, rest) = sc.ins.split_at_mut(1);
                rest[0].copy_from_slice(&first[0]);
                rest[1].copy_from_slice(&first[0]);
            }
        }

        // 2. Cross-pass loop controllers (attn, k, v) on passes > 0.
        if let Some(slot) = msg_slot {
            let ctrls = layer.controllers.as_ref().ok_or_else(|| {
                ExtRuntimeError::Validation(format!("layer {l}: missing loop controllers"))
            })?;
            let msgs = &sc.pass_msgs[slot];
            for (idx, ins_slot) in sc.ins.iter_mut().enumerate() {
                loop_gate_inplace(
                    ins_slot,
                    &msgs[idx],
                    &ctrls[idx],
                    rank,
                    eps,
                    &mut sc.ctrl_cat,
                    &mut sc.ctrl_z,
                    &mut sc.ctrl_fg,
                    &mut sc.ctrl_gn,
                );
            }
        }

        // 3. Pre-attention RMSNorm + Hadamard prep.
        match &layer.pre_attn_norm {
            PreAttnNorm::Global([qn, kn, vn]) => {
                rms_norm_into(&sc.ins[0], qn, eps, &mut sc.hq_raw);
                rms_norm_into(&sc.ins[1], kn, eps, &mut sc.hk_raw);
                rms_norm_into(&sc.ins[2], vn, eps, &mut sc.hv_raw);
            }
            PreAttnNorm::Local(an) => {
                rms_norm_into(&sc.ins[0], an, eps, &mut sc.hq_raw);
                if msg_slot.is_some() {
                    rms_norm_into(&sc.ins[1], an, eps, &mut sc.hk_raw);
                    rms_norm_into(&sc.ins[2], an, eps, &mut sc.hv_raw);
                } else {
                    sc.hk_raw.copy_from_slice(&sc.hq_raw);
                    sc.hv_raw.copy_from_slice(&sc.hq_raw);
                }
            }
        }
        sc.hq_rot.copy_from_slice(&sc.hq_raw);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.hq_rot, hblk);
        }

        // 4. QKV projections on NPU.
        match &layer.qkv {
            QkvProj::Fused(qkvp) => {
                run_sharded_proj::<TRACE>(
                    qkvp,
                    &sc.hq_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.qkv_buf,
                    npu_ns,
                )?;
                sc.q.copy_from_slice(&sc.qkv_buf[..q_dim]);
                sc.k_raw.copy_from_slice(&sc.qkv_buf[q_dim..q_dim + kv_dim]);
                sc.v_raw
                    .copy_from_slice(&sc.qkv_buf[q_dim + kv_dim..q_dim + 2 * kv_dim]);
            }
            QkvProj::Separate { q, k, v } => {
                sc.hk_rot.copy_from_slice(&sc.hk_raw);
                sc.hv_rot.copy_from_slice(&sc.hv_raw);
                if hblk > 1 {
                    fwht_blocks_inplace(&mut sc.hk_rot, hblk);
                    fwht_blocks_inplace(&mut sc.hv_rot, hblk);
                }
                run_sharded_proj::<TRACE>(
                    q,
                    &sc.hq_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.q,
                    npu_ns,
                )?;
                run_sharded_proj::<TRACE>(
                    k,
                    &sc.hk_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.k_raw,
                    npu_ns,
                )?;
                run_sharded_proj::<TRACE>(
                    v,
                    &sc.hv_rot,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.v_raw,
                    npu_ns,
                )?;
            }
        }

        // 5. L2-clipped Q/K/rel, Conv4/DynConv4 K/V, V-norm, relative bias, sink, log scaling.
        let tau = if layer.is_global {
            let ratio = ((pos + 1) as f64 / (self.cfg.log_scaling_n_floor as f64)).max(1.0) as f32;
            1.0 + self.cfg.log_scaling_alpha * portable_ln_f32(ratio)
        } else {
            1.0
        };

        crate::host_simd::mul_inplace(&mut sc.q, &layer.q_l2_clip_scale);
        l2clip_heads_inplace(&mut sc.q, head_dim, self.cfg.qk_l2_clip_threshold);
        if tau != 1.0 {
            crate::host_simd::scale_inplace(&mut sc.q, tau);
        }

        match &layer.kv_sconv {
            KvSconvWeights::Global {
                k_static,
                k_proj,
                v_static,
                v_proj,
            } => {
                step_dyn_conv4_into(
                    k_static,
                    k_proj,
                    &mut app.k_sconv_state,
                    &sc.k_raw,
                    &sc.hk_raw,
                    kv_dim,
                    n_kv,
                    head_dim,
                    taps,
                    &mut sc.dyn_taps,
                    &mut sc.k,
                );
                step_dyn_conv4_into(
                    v_static,
                    v_proj,
                    &mut app.v_sconv_state,
                    &sc.v_raw,
                    &sc.hv_raw,
                    kv_dim,
                    n_kv,
                    head_dim,
                    taps,
                    &mut sc.dyn_taps,
                    &mut sc.v,
                );
            }
            KvSconvWeights::Local { k_folded, v_folded } => {
                step_conv4_into(
                    k_folded,
                    &mut app.k_sconv_state,
                    &sc.k_raw,
                    kv_dim,
                    taps,
                    &mut sc.k,
                );
                step_conv4_into(
                    v_folded,
                    &mut app.v_sconv_state,
                    &sc.v_raw,
                    kv_dim,
                    taps,
                    &mut sc.v,
                );
            }
        }
        l2clip_heads_inplace(&mut sc.k, head_dim, self.cfg.qk_l2_clip_threshold);
        if self.cfg.use_value_norm_no_gamma {
            v_norm_heads_inplace(&mut sc.v, head_dim, eps);
        }

        crate::host_simd::matvec_f32_into(&layer.wr_du, h, &sc.hq_raw, &mut sc.rs);
        crate::host_simd::mul_inplace(&mut sc.rs, &layer.rel_l2_clip_scale);
        l2clip_heads_inplace(&mut sc.rs, d_rel, self.cfg.rel_l2_clip_threshold);
        if tau != 1.0 {
            crate::host_simd::scale_inplace(&mut sc.rs, tau);
        }
        sc.rel.fill(0.0);
        for hi in 0..n_heads {
            let rsh = &sc.rs[hi * d_rel..(hi + 1) * d_rel];
            let dst = &mut sc.rel[hi * rel_ext..(hi + 1) * rel_ext];
            for (di, &rv) in rsh.iter().enumerate() {
                let row = &layer.rel_logits_proj[di * rel_ext..(di + 1) * rel_ext];
                crate::host_simd::axpy_inplace(dst, row, rv);
            }
        }
        crate::host_simd::matvec_f32_into(&layer.attn_sink_proj, h, &sc.hq_raw, &mut sc.sink);

        app.attn.step_into(
            &sc.q,
            &sc.k,
            &sc.v,
            &sc.rel,
            &sc.sink,
            pos,
            &mut sc.attn_scores,
            &mut sc.attn_out,
        );

        crate::host_simd::matvec_f32_into(&layer.gate_attn, h, &sc.hq_raw, &mut sc.gate_logits);
        crate::host_simd::mul_sigmoid_inplace(&mut sc.attn_out, &sc.gate_logits);
        apply_prep_inplace(&mut sc.attn_out, hblk, layer.o_smooth_inv.as_deref());

        // 6. Attention output projection on NPU + post-attn Conv4 + Block AttnRes boundary.
        run_sharded_proj::<TRACE>(
            &layer.o_proj,
            &sc.attn_out,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut sc.o_buf,
            npu_ns,
        )?;
        step_conv4_into(
            &layer.attn_sconv_folded,
            &mut app.attn_sconv_state,
            &sc.o_buf,
            h,
            taps,
            &mut sc.c_out,
        );
        if boundary {
            rms_no_gamma_into(&sc.x, eps, &mut sc.p_norm);
            blocks.push(sc.p_norm.clone());
            sc.res.copy_from_slice(&sc.c_out);
        } else {
            sc.res.copy_from_slice(&sc.x);
            crate::host_simd::add_inplace(&mut sc.res, &sc.c_out);
        }

        // 7. Pre-MLP Block Attention Residuals + MLP loop controller (index 3).
        attn_res_into(
            &layer.attn_res_mlp_q,
            1,
            h,
            blocks,
            &sc.res,
            eps,
            &mut sc.p_norm,
            &mut sc.ar_scores,
            &mut sc.mi_in,
        );
        if let Some(slot) = msg_slot {
            let ctrls = layer.controllers.as_ref().ok_or_else(|| {
                ExtRuntimeError::Validation(format!("layer {l}: missing loop controllers"))
            })?;
            let msg3 = &sc.pass_msgs[slot][3];
            loop_gate_inplace(
                &mut sc.mi_in[0],
                msg3,
                &ctrls[3],
                rank,
                eps,
                &mut sc.ctrl_cat,
                &mut sc.ctrl_z,
                &mut sc.ctrl_fg,
                &mut sc.ctrl_gn,
            );
        }

        // 8. Softcapped SwiGLU MoE on NPU + post-MLP Conv4 + residual add.
        rms_norm_into(&sc.mi_in[0], &layer.mlp_norm, eps, &mut sc.mlp_in_raw);
        sc.mlp_in_rot.copy_from_slice(&sc.mlp_in_raw);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.mlp_in_rot, hblk);
        }
        layer.moe.forward_token_with_pool::<TRACE>(
            &sc.mlp_in_raw,
            &sc.mlp_in_rot,
            hblk,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut sc.moe,
            &mut sc.moe_out,
            npu_ns,
            None,
            self.expert_pool.as_mut(),
        )?;
        step_conv4_into(
            &layer.mlp_sconv_folded,
            &mut app.mlp_sconv_state,
            &sc.moe_out,
            h,
            taps,
            &mut sc.mc_out,
        );
        sc.x.copy_from_slice(&sc.res);
        crate::host_simd::add_inplace(&mut sc.x, &sc.mc_out);
        Ok(())
    }

    fn forward_to_final_xn<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
    ) -> Result<()> {
        if pos >= self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "position {pos} exceeds max_seq_len {}",
                self.opts.max_seq_len
            )));
        }
        self.check_token_id(token_id)?;
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let lo = self.cfg.core_start;
        let hi = self.cfg.core_end;
        let n_layers = self.cfg.num_hidden_layers;

        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut self.scratch.embed_row);
        rms_norm_into(
            &self.scratch.embed_row,
            &self.embed_norm,
            eps,
            &mut self.scratch.x,
        );

        let mut blocks: Vec<Vec<f32>> =
            Vec::with_capacity(n_layers.div_ceil(self.cfg.n_layers_per_attn_res_block) + 2);
        let mut app_idx = 0usize;

        if lo < hi {
            for l in 0..lo {
                self.run_physical_layer::<TRACE>(l, app_idx, pos, &mut blocks, None, npu_ns)?;
                app_idx += 1;
            }
            let core_len = hi - lo;
            self.scratch.pre_x.copy_from_slice(&self.scratch.x);
            let pre_blocks = blocks.clone();
            let mut has_prev = false;

            for p in 0..self.cfg.num_passes {
                self.scratch.x.copy_from_slice(&self.scratch.pre_x);
                blocks.clone_from(&pre_blocks);
                if p > 0 {
                    if !has_prev {
                        return Err(ExtRuntimeError::Validation(
                            "missing previous pass state".into(),
                        ));
                    }
                    let msg_q = self.middle_cycle_msg_q.as_deref().ok_or_else(|| {
                        ExtRuntimeError::Validation("missing middle_cycle_msg_q".into())
                    })?;
                    let sc = &mut self.scratch;
                    compute_cross_pass_msgs_into(
                        msg_q,
                        core_len,
                        h,
                        &sc.prev_block,
                        &sc.prev_x,
                        eps,
                        &mut sc.p_norm,
                        &mut sc.pass_msgs,
                    );
                }
                for (slot, l) in (lo..hi).enumerate() {
                    let msg_slot = (p > 0).then_some(slot);
                    self.run_physical_layer::<TRACE>(
                        l,
                        app_idx,
                        pos,
                        &mut blocks,
                        msg_slot,
                        npu_ns,
                    )?;
                    app_idx += 1;
                }
                let mid_b = blocks.get(pre_blocks.len() + 1).or_else(|| blocks.last());
                if let Some(mb) = mid_b {
                    self.scratch.prev_block.copy_from_slice(mb);
                } else {
                    let sc = &mut self.scratch;
                    rms_no_gamma_into(&sc.pre_x, eps, &mut sc.prev_block);
                }
                self.scratch.prev_x.copy_from_slice(&self.scratch.x);
                has_prev = true;
            }
            for l in hi..n_layers {
                self.run_physical_layer::<TRACE>(l, app_idx, pos, &mut blocks, None, npu_ns)?;
                app_idx += 1;
            }
        } else {
            for l in 0..n_layers {
                self.run_physical_layer::<TRACE>(l, app_idx, pos, &mut blocks, None, npu_ns)?;
                app_idx += 1;
            }
        }

        let sc = &mut self.scratch;
        attn_res_into(
            &self.attn_res_output_query,
            1,
            h,
            &blocks,
            &sc.x,
            eps,
            &mut sc.p_norm,
            &mut sc.ar_scores,
            &mut sc.mi_in,
        );
        rms_norm_into(&sc.mi_in[0], &self.final_norm, eps, &mut sc.xn_rot);
        if self.hadamard_blk > 1 {
            fwht_blocks_inplace(&mut sc.xn_rot, self.hadamard_blk);
        }
        Ok(())
    }

    fn compute_logits<const TRACE: bool>(&mut self, npu_ns: &mut u64) -> Result<()> {
        run_sharded_proj::<TRACE>(
            &self.lm_head,
            &self.scratch.xn_rot,
            &self.opts.backend,
            self.dev.as_ref(),
            self.io.as_mut(),
            self.opts.timeout_ms,
            &mut self.scratch.logits,
            npu_ns,
        )?;
        // Soft capping preserves logit order below saturation.
        softcap_inplace(&mut self.scratch.logits, self.cfg.final_logit_softcapping);
        Ok(())
    }

    pub fn step_token(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        run_with_dispatch_trace!(self, step_token_impl(token_id, pos, compute_logits, npu_ns))
    }

    fn step_token_impl<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        compute_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Decode, pos);
        }
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    pub fn prefill_tokens(
        &mut self,
        token_ids: &[u32],
        compute_last_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        run_with_dispatch_trace!(
            self,
            prefill_tokens_impl(token_ids, compute_last_logits, npu_ns)
        )
    }

    fn prefill_tokens_impl<const TRACE: bool>(
        &mut self,
        token_ids: &[u32],
        compute_last_logits: bool,
        npu_ns: &mut u64,
    ) -> Result<Option<Vec<f32>>> {
        if token_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty token_ids".into()));
        }
        self.check_prompt(token_ids)?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        for (pos, &tid) in token_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, npu_ns)?;
        }
        if !compute_last_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    pub fn eval_prompt(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        self.eval_prompt_logits(prompt_ids)
    }

    pub fn eval_prompt_logits(&mut self, prompt_ids: &[u32]) -> Result<Vec<f32>> {
        run_with_dispatch_trace!(self, eval_prompt_logits_impl(prompt_ids))
    }

    fn eval_prompt_logits_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.check_prompt(prompt_ids)?;
        let mut logits = prompt_logits_buffer(
            prompt_ids.len(),
            self.cfg.unpadded_vocab_size,
            self.opts.max_seq_len,
        )?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns)?;
            self.compute_logits::<TRACE>(&mut npu_ns)?;
            logits.extend_from_slice(&self.scratch.logits);
        }
        Ok(logits)
    }

    pub fn eval_last_logits(&mut self, prompt_ids: &[u32]) -> Result<(Vec<f32>, f64, f64)> {
        run_with_dispatch_trace!(self, eval_last_logits_impl(prompt_ids))
    }

    fn eval_last_logits_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
    ) -> Result<(Vec<f32>, f64, f64)> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        self.check_prompt(prompt_ids)?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        let t0 = Instant::now();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut npu_ns)?;
        }
        self.compute_logits::<TRACE>(&mut npu_ns)?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = npu_ns as f64 / 1e6;
        Ok((self.scratch.logits.clone(), prefill_ms, prefill_npu_ms))
    }

    pub fn generate_ids(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<PackGenReport> {
        self.generate_ids_with(prompt_ids, max_new_tokens, stop_on_eos, &mut |_| {
            ControlFlow::Continue(())
        })
    }

    /// [`Self::generate_ids`], calling `on_token` with each selected ID (a stop ID included) before
    /// the next decode step. `Break` ends the generation after that ID; the report covers the IDs
    /// so far, and its decode times leave out the time spent in `on_token`.
    pub fn generate_ids_with(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        on_token: TokenSink<'_>,
    ) -> Result<PackGenReport> {
        run_with_dispatch_trace!(
            self,
            generate_ids_impl(prompt_ids, max_new_tokens, stop_on_eos, on_token)
        )
    }

    fn generate_ids_impl<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        on_token: TokenSink<'_>,
    ) -> Result<PackGenReport> {
        if prompt_ids.is_empty() {
            return Err(ExtRuntimeError::Validation("empty prompt_ids".into()));
        }
        self.check_prompt(prompt_ids)?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        let stats = self.opts.dispatch_stats;
        let dispatch_start = if stats {
            self.dispatch_totals()
        } else {
            DispatchTotals::default()
        };
        let stream_start = self
            .expert_pool
            .as_ref()
            .map(ExpertStreamPool::snapshot)
            .unwrap_or_default();
        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        for (pos, &tid) in prompt_ids.iter().enumerate() {
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, &mut prefill_npu_ns)?;
        }
        self.compute_logits::<TRACE>(&mut prefill_npu_ns)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prefill_npu_ms = prefill_npu_ns as f64 / 1e6;
        let prefill_host_ms = (prefill_ms - prefill_npu_ms).max(0.0);

        let last_logits_top5 = top5_logits(&self.scratch.logits);
        let mut next_tok = last_logits_top5.first().map(|x| x.0 as u32).unwrap_or(0);
        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let dispatch_prefill = if stats {
            self.dispatch_totals()
        } else {
            DispatchTotals::default()
        };
        let stream_prefill = self
            .expert_pool
            .as_ref()
            .map(ExpertStreamPool::snapshot)
            .unwrap_or_default();
        let mut decode_npu_ns = 0u64;
        let t_decode = Instant::now();
        let mut callback = Duration::ZERO;

        for (step, pos) in (0..max_new_tokens).zip(prompt_ids.len()..) {
            gen_ids.push(next_tok);
            let t_callback = Instant::now();
            let ended = on_token(next_tok).is_break();
            callback += t_callback.elapsed();
            if ended {
                break;
            }
            if stop_on_eos && self.cfg.eos_token_ids.contains(&next_tok) {
                break;
            }
            if step + 1 == max_new_tokens || pos >= self.opts.max_seq_len {
                break;
            }
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_context(DispatchPhase::Decode, pos);
            }
            self.forward_to_final_xn::<TRACE>(next_tok as usize, pos, &mut decode_npu_ns)?;
            next_tok = run_sharded_argmax::<TRACE>(
                &self.lm_head,
                &self.scratch.xn_rot,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut self.scratch.logits,
                &mut decode_npu_ns,
            )?;
        }
        let decode_ms = t_decode.elapsed().saturating_sub(callback).as_secs_f64() * 1000.0;
        let decode_steps = gen_ids.len().saturating_sub(1);
        let decode_tok_s = if decode_steps > 0 && decode_ms > 0.0 {
            (decode_steps as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let npu_ms_per_tok = if decode_steps > 0 {
            (decode_npu_ns as f64 / 1e6) / (decode_steps as f64)
        } else {
            0.0
        };
        let host_ms_per_tok = if decode_steps > 0 {
            (decode_ms / (decode_steps as f64) - npu_ms_per_tok).max(0.0)
        } else {
            0.0
        };

        let generated_text = if let Some(ref tok) = self.tokenizer {
            tok.decode(&gen_ids).unwrap_or_default()
        } else {
            String::new()
        };
        let backend = match &self.opts.backend {
            PackBackend::Device(p) => format!("device:{}", p.display()),
            PackBackend::Mock => "mock".to_string(),
            PackBackend::CpuSim => "cpu-sim".to_string(),
        };
        let (runtime_version, runtime_commit) = runtime_build_info();
        let expert_stream = self.expert_pool.as_ref().map(|pool| ExpertStreamReport {
            prefill: stream_prefill.since(stream_start, prompt_ids.len()),
            decode: pool.snapshot().since(stream_prefill, decode_steps),
        });
        Ok(PackGenReport {
            model_name: self.cfg.model_name.clone(),
            arch_family: format!("{:?}", ArchFamily::Inkling2Loop),
            backend,
            runtime_version: runtime_version.to_string(),
            runtime_commit: runtime_commit.to_string(),
            pack_compiler: self.pack_compiler.clone(),
            prompt_tokens: prompt_ids.len(),
            generated_tokens: gen_ids.len(),
            generated_ids: gen_ids,
            generated_text,
            load_ms: self.load_ms,
            prefill_ms,
            prefill_npu_ms,
            prefill_host_ms,
            decode_ms,
            decode_tok_s,
            host_ms_per_tok,
            npu_ms_per_tok,
            ddr_allocated_mib: self.ddr_allocated_bytes as f64 / (1024.0 * 1024.0),
            moe_prefill: None,
            last_logits_top5,
            dispatch: self.opts.dispatch_stats.then(|| DispatchReport {
                prefill: dispatch_prefill.since(dispatch_start),
                decode: self.dispatch_totals().since(dispatch_prefill),
            }),
            phase_timings: None,
            expert_stream,
        })
    }
}

#[cfg(test)]
mod tests {
    use npu40_ioctl::MockDevice;
    use serde_json::json;

    use super::*;
    use crate::archive::{
        FEATURE_BATCHED_GEMM_V1, FLAG_HAS_A16_ACTIVATIONS, FLAG_HAS_BATCHED_PREFILL,
    };
    use crate::pack_llm::tests::{
        synthetic_gemm_params, synthetic_global8_gemm, weight_reading_gemm_hook,
    };
    use crate::pack_llm::{
        PackLlmRunner, TEST_MOCK_DEVICE, TEST_MOCK_OPEN_COUNT, text_arena_requirements,
        trace_pack_placement,
    };
    use crate::pack_qwen::tests::{SynthEntry, TempPack, write_synthetic_pack_full};

    const H: usize = 512;
    const INTER: usize = 256;
    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const HADAMARD: usize = 64;
    const OUT_SCALE: f32 = 0.16;
    const SHIFT: u8 = 15 + 13;
    const PROMPT: [u32; 5] = [2, 77, 130, 401, 9];

    const LAYERS: usize = 4;
    const VOCAB: usize = 1032;
    const UNPADDED_VOCAB: usize = 1024;
    const HEADS: usize = 8;
    const KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 128;
    const Q_DIM: usize = HEADS * HEAD_DIM; // 1024
    const KV_DIM: usize = KV_HEADS * HEAD_DIM; // 512
    const QKV_DIM: usize = Q_DIM + 2 * KV_DIM; // 2048
    const D_REL: usize = 8;
    const REL_EXT: usize = 16;
    const WINDOW: usize = 8;
    const TAPS: usize = 4;
    const CORE_START: usize = 1;
    const CORE_END: usize = 3;
    const NUM_PASSES: usize = 3;
    const GATE_RANK: usize = 32;
    const GATE_SOFTCAP: f32 = 4.0;
    const UP_SOFTCAP: f32 = 25.0;
    const ROUTE_SCALE: f32 = 8.0;

    fn weights(k: usize, n: usize, seed: usize) -> Vec<u8> {
        let mut s = seed as u64 * 0x9e37_79b9 + 1;
        (0..k * n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((s >> 40) % 61) as i8 - 30) as u8
            })
            .collect()
    }

    fn gemm(name: &str, k: usize, n: usize, seed: usize) -> SynthEntry {
        let n40 = synthetic_global8_gemm(
            k,
            n,
            &weights(k, n, seed),
            &synthetic_gemm_params(n, SHIFT),
            OUT_SCALE,
        );
        SynthEntry::n40(name, n40)
    }

    fn expert_bank(
        layer: usize,
        role: &str,
        k: usize,
        n: usize,
        seed: usize,
    ) -> (Value, Vec<SynthEntry>) {
        let name = |s: &str| format!("layer_{layer:02}_moe_{role}_g0_{s}");
        let per = k * n / 4;
        let all: Vec<Vec<u8>> = (0..EXPERTS).map(|e| weights(k, n, seed + e)).collect();
        let mut entries = vec![gemm(&name("tmpl.n40"), k, n, seed)];
        for b in 0..4 {
            let slab = all
                .iter()
                .flat_map(|w| w[b * per..(b + 1) * per].to_vec())
                .collect();
            entries.push(SynthEntry::raw_bytes(name(&format!("weg_b{b}")), slab));
        }
        entries.push(SynthEntry::raw_bytes(
            name("prm"),
            synthetic_gemm_params(n, SHIFT).repeat(EXPERTS),
        ));
        let e = EXPERTS as u64;
        entries.push(SynthEntry::tensor(
            name("out_scales"),
            vec![e],
            &[OUT_SCALE; EXPERTS],
        ));
        entries.push(SynthEntry::tensor(
            name("max_w_l2"),
            vec![e],
            &[700.0; EXPERTS],
        ));
        let meta = json!({
            "k": k,
            "n": n,
            "groups": [{
                "bits": 8,
                "template_n40": name("tmpl.n40"),
                "expert_ids": (0..EXPERTS).collect::<Vec<_>>(),
                "weg_entries": (0..4).map(|b| name(&format!("weg_b{b}"))).collect::<Vec<_>>(),
                "weg_per_expert_bytes": vec![per; 4],
                "prm_entry": name("prm"),
                "prm_per_expert_bytes": n / 64 * 512,
                "out_scales_entry": name("out_scales"),
                "out_scales_per_expert": 1,
                "max_w_l2_entry": name("max_w_l2"),
            }]
        });
        (meta, entries)
    }

    struct Parts {
        config: Value,
        moe_metas: Vec<Value>,
        entries: Vec<SynthEntry>,
    }

    fn wave(len: usize, f: f32, scale: f32) -> Vec<f32> {
        (0..len).map(|i| (i as f32 * f).sin() * scale).collect()
    }

    /// Four physical layers unrolled into 8 logical applications (`0, 1, 2, 1, 2, 1, 2, 3`):
    /// - L0: local, non-looped, fused `qkv_proj`
    /// - L1: global, looped, separate Q/K/V, `DynConv4`
    /// - L2: local, looped, separate Q/K/V, static `Conv4`
    /// - L3: global, non-looped, separate Q/K/V, `DynConv4`
    ///
    /// Two-shard `lm_head` (`512 -> 512` each) with `unpadded_vocab_size = 1024 < vocab_size = 1032`.
    fn parts() -> Parts {
        let config = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": [1021u32, 1022u32],
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": H,
                "num_hidden_layers": LAYERS,
                "vocab_size": VOCAB,
                "unpadded_vocab_size": UNPADDED_VOCAB,
                "rms_norm_eps": 1e-6f64,
                "final_logit_softcapping": 30.0f64,
                "num_attention_heads": HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "d_rel": D_REL,
                "rel_extent": REL_EXT,
                "sliding_window_size": WINDOW,
                "sconv_kernel_size": TAPS,
                "local_layer_ids": [0usize, 2usize],
                "qk_l2_clip_threshold": 22.627_416_997_969_522f64,
                "rel_l2_clip_threshold": 8.0f64,
                "use_value_norm_no_gamma": true,
                "log_scaling_n_floor": 4usize,
                "log_scaling_alpha": 0.1f64,
                "n_layers_per_attn_res_block": 2usize,
                "attn_res_normalize_values": true,
                "n_routed_experts": EXPERTS,
                "num_experts_per_tok": TOP_K,
                "n_shared_experts": 0usize,
                "intermediate_size": INTER,
                "mlp_gate_softcap": f64::from(GATE_SOFTCAP),
                "mlp_up_softcap": f64::from(UP_SOFTCAP),
                "route_scale": f64::from(ROUTE_SCALE),
                "use_gate_bias": true,
                "tie_word_embeddings": false,
                "loop_config": {
                    "core_start": CORE_START,
                    "core_end": CORE_END,
                    "num_passes": NUM_PASSES,
                    "gate_rank": GATE_RANK,
                    "is_varloop": false
                }
            }
        });

        let h = H as u64;
        let core_len = CORE_END - CORE_START;
        let mut entries = vec![
            SynthEntry::tensor(
                "embed_tokens",
                vec![VOCAB as u64, h],
                &wave(VOCAB * H, 0.013, 0.5),
            ),
            SynthEntry::tensor("embed_norm", vec![h], &[1.0; H]),
            SynthEntry::tensor("attn_res_output_query", vec![h], &wave(H, 0.11, 0.2)),
            SynthEntry::tensor(
                "middle_cycle_msg_q",
                vec![core_len as u64, 4, h],
                &wave(core_len * 4 * H, 0.17, 0.2),
            ),
            SynthEntry::tensor("final_norm", vec![h], &[1.0; H]),
            gemm("lm_head_s0.n40", H, UNPADDED_VOCAB / 2, 1),
            gemm("lm_head_s1.n40", H, UNPADDED_VOCAB / 2, 2),
        ];

        let mut moe_metas = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let is_glob = l == 1 || l == 3;
            let in_loop = (CORE_START..CORE_END).contains(&l);
            let name = |s: &str| format!("layer_{l:02}_{s}");

            if l > 0 {
                if is_glob {
                    entries.push(SynthEntry::tensor(
                        name("attn_res_attn_q"),
                        vec![3, h],
                        &wave(3 * H, 0.19 + l as f32 * 0.03, 0.2),
                    ));
                } else {
                    entries.push(SynthEntry::tensor(
                        name("attn_res_attn_q"),
                        vec![h],
                        &wave(H, 0.19 + l as f32 * 0.03, 0.2),
                    ));
                }
            }
            entries.push(SynthEntry::tensor(
                name("attn_res_mlp_q"),
                vec![h],
                &wave(H, 0.23 + l as f32 * 0.03, 0.2),
            ));

            if in_loop {
                for (ci, cname) in CTRL_NAMES.iter().enumerate() {
                    let f = 0.07 + (l * 4 + ci) as f32 * 0.02;
                    entries.push(SynthEntry::tensor(
                        name(&format!("ctrl_{cname}_down")),
                        vec![GATE_RANK as u64, (2 * H) as u64],
                        &wave(GATE_RANK * 2 * H, f, 0.04),
                    ));
                    entries.push(SynthEntry::tensor(
                        name(&format!("ctrl_{cname}_forget")),
                        vec![h, GATE_RANK as u64],
                        &wave(H * GATE_RANK, f + 0.01, 0.05),
                    ));
                    entries.push(SynthEntry::tensor(
                        name(&format!("ctrl_{cname}_gain")),
                        vec![h, GATE_RANK as u64],
                        &wave(H * GATE_RANK, f + 0.02, 0.05),
                    ));
                }
            }

            if is_glob {
                for ch in ["q", "k", "v"] {
                    entries.push(SynthEntry::tensor(
                        name(&format!("{ch}_input_norm")),
                        vec![h],
                        &[1.0; H],
                    ));
                }
            } else {
                entries.push(SynthEntry::tensor(name("attn_norm"), vec![h], &[1.0; H]));
            }

            if !is_glob && !in_loop {
                entries.push(gemm(&name("qkv_proj.n40"), H, QKV_DIM, 10 + l));
            } else {
                entries.push(gemm(&name("q_proj.n40"), H, Q_DIM, 10 + l * 3));
                entries.push(gemm(&name("k_proj.n40"), H, KV_DIM, 11 + l * 3));
                entries.push(gemm(&name("v_proj.n40"), H, KV_DIM, 12 + l * 3));
            }

            entries.extend([
                SynthEntry::tensor(
                    name("q_l2_clip_scale"),
                    vec![HEADS as u64, HEAD_DIM as u64],
                    &[1.0; Q_DIM],
                ),
                SynthEntry::tensor(
                    name("rel_l2_clip_scale"),
                    vec![HEADS as u64, D_REL as u64],
                    &[1.0; HEADS * D_REL],
                ),
                SynthEntry::tensor(
                    name("wr_du"),
                    vec![(HEADS * D_REL) as u64, h],
                    &wave(HEADS * D_REL * H, 0.29 + l as f32 * 0.02, 0.04),
                ),
                SynthEntry::tensor(
                    name("rel_logits_proj"),
                    vec![D_REL as u64, REL_EXT as u64],
                    &wave(D_REL * REL_EXT, 0.31 + l as f32 * 0.02, 0.15),
                ),
                SynthEntry::tensor(
                    name("attn_sink_proj"),
                    vec![HEADS as u64, h],
                    &wave(HEADS * H, 0.37 + l as f32 * 0.02, 0.03),
                ),
                SynthEntry::tensor(
                    name("gate_attn"),
                    vec![Q_DIM as u64, h],
                    &wave(Q_DIM * H, 0.41 + l as f32 * 0.02, 0.03),
                ),
            ]);

            if is_glob {
                for ch in ["k", "v"] {
                    entries.push(SynthEntry::tensor(
                        name(&format!("{ch}_sconv_static")),
                        vec![TAPS as u64, KV_DIM as u64],
                        &wave(TAPS * KV_DIM, 0.43, 0.1),
                    ));
                    entries.push(SynthEntry::tensor(
                        name(&format!("{ch}_sconv_proj")),
                        vec![(KV_HEADS * TAPS) as u64, h],
                        &wave(KV_HEADS * TAPS * H, 0.47, 0.03),
                    ));
                }
            } else {
                for ch in ["k", "v"] {
                    entries.push(SynthEntry::tensor(
                        name(&format!("{ch}_sconv")),
                        vec![KV_DIM as u64, TAPS as u64],
                        &wave(KV_DIM * TAPS, 0.53, 0.1),
                    ));
                }
            }

            entries.extend([
                gemm(&name("o_proj.n40"), Q_DIM, H, 40 + l),
                SynthEntry::tensor(
                    name("attn_sconv"),
                    vec![h, TAPS as u64],
                    &wave(H * TAPS, 0.59, 0.1),
                ),
                SynthEntry::tensor(name("mlp_norm"), vec![h], &[1.0; H]),
                SynthEntry::tensor(
                    name("mlp_sconv"),
                    vec![h, TAPS as u64],
                    &wave(H * TAPS, 0.61, 0.1),
                ),
                SynthEntry::tensor(
                    name("moe_router_w"),
                    vec![EXPERTS as u64, h],
                    &wave(EXPERTS * H, 0.71 + l as f32 * 0.05, 0.1),
                ),
                SynthEntry::tensor(
                    name("moe_router_bias"),
                    vec![EXPERTS as u64],
                    &[0.02, -0.03, 0.01, -0.01],
                ),
            ]);

            let (up_bank, up) = expert_bank(l, "gate_up", H, 2 * INTER, 100 + l * 20);
            let (down_bank, down) = expert_bank(l, "down", INTER, H, 200 + l * 20);
            entries.extend(up);
            entries.extend(down);
            moe_metas.push(json!({
                "version": 1u32,
                "num_experts": EXPERTS,
                "top_k": TOP_K,
                "moe_intermediate_size": INTER,
                "shared_intermediate_size": 0usize,
                "routed_scaling_factor": f64::from(ROUTE_SCALE),
                "norm_topk_prob": true,
                "scoring": "sigmoid_with_bias_top_k",
                "activation": {
                    "kind": "swiglu_softcap",
                    "gate_softcap": f64::from(GATE_SOFTCAP),
                    "up_softcap": f64::from(UP_SOFTCAP),
                },
                "up_bank": up_bank,
                "down_bank": down_bank,
            }));
        }

        Parts {
            config,
            moe_metas,
            entries,
        }
    }

    fn write(mut p: Parts) -> TempPack {
        for (l, meta) in p.moe_metas.iter().enumerate() {
            p.entries.push(SynthEntry::config_json(
                format!("layer_{l:02}_moe_meta.json"),
                meta,
            ));
        }
        write_synthetic_pack_full(
            ArchFamily::Inkling2Loop,
            p.config,
            true,
            Some(&SynthEntry::tensor(
                "hadamard_max_block",
                vec![1],
                &[HADAMARD as f32],
            )),
            &p.entries,
            &[FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1],
            FLAG_HAS_A16_ACTIVATIONS | FLAG_HAS_BATCHED_PREFILL,
        )
    }

    fn load(pack: &TempPack, opts: PackLlmOptions) -> Result<PackLlmRunner> {
        PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                max_seq_len: 16,
                dispatch_stats: true,
                ..opts
            },
        )
    }

    fn load_on(
        mock: &Arc<MockDevice>,
        pack: &TempPack,
        opts: PackLlmOptions,
    ) -> Result<PackLlmRunner> {
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let runner = load(
            pack,
            PackLlmOptions {
                backend: PackBackend::Mock,
                ..opts
            },
        );
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        runner
    }

    fn bits(xs: &[f32]) -> Vec<u32> {
        xs.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn device_path_matches_cpu_sim_step_by_step_and_resets_state() {
        let pack = write(parts());
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let (arena_in, arena_out) = text_arena_requirements(&reader).unwrap();
        assert_eq!(arena_in, Q_DIM * 2);
        assert_eq!(arena_out, QKV_DIM * 2);

        let mut direct = Inkling2LoopPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(direct.config().logical_layer_schedule().len(), 8);
        assert_eq!(direct.app_states.len(), 8);

        let eval_first = direct.eval_prompt_logits(&PROMPT).unwrap();
        assert_eq!(eval_first.len(), PROMPT.len() * UNPADDED_VOCAB);
        assert!(eval_first.iter().all(|v| v.is_finite() && v.abs() <= 30.0));

        // Two runs give identical bits after state reset.
        let eval_second = direct.eval_prompt_logits(&PROMPT).unwrap();
        assert_eq!(bits(&eval_first), bits(&eval_second));

        // Prompt in one call matches token-by-token stepping bit-for-bit.
        direct.reset();
        let mut step_logits = Vec::with_capacity(eval_first.len());
        let mut ns = 0u64;
        for (pos, &tid) in PROMPT.iter().enumerate() {
            let row = direct
                .step_token(tid as usize, pos, true, &mut ns)
                .unwrap()
                .unwrap();
            step_logits.extend_from_slice(&row);
        }
        assert_eq!(bits(&eval_first), bits(&step_logits));

        // prefill_tokens and eval_last_logits match the last prompt row bit-for-bit.
        let prefill_last = direct
            .prefill_tokens(&PROMPT, true, &mut ns)
            .unwrap()
            .unwrap();
        let (eval_last, _, _) = direct.eval_last_logits(&PROMPT).unwrap();
        let want_last = &eval_first[(PROMPT.len() - 1) * UNPADDED_VOCAB..];
        assert_eq!(bits(&prefill_last), bits(want_last));
        assert_eq!(bits(&eval_last), bits(want_last));

        // Repeated identical tokens evolve KV + Conv4 + DynConv4 state.
        let rep = direct.eval_prompt_logits(&[5u32, 5, 5]).unwrap();
        assert_ne!(
            &rep[..UNPADDED_VOCAB],
            &rep[UNPADDED_VOCAB..2 * UNPADDED_VOCAB]
        );
        assert_ne!(
            &rep[UNPADDED_VOCAB..2 * UNPADDED_VOCAB],
            &rep[2 * UNPADDED_VOCAB..3 * UNPADDED_VOCAB]
        );

        // State resets cleanly between prompts even after a different prompt ran.
        let eval_after_other = direct.eval_prompt_logits(&PROMPT).unwrap();
        assert_eq!(bits(&eval_first), bits(&eval_after_other));

        // Unified PackLlmRunner on CpuSim vs MockDevice (blocking submit and done-poll).
        let mut sim = load(
            &pack,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(sim.arch_family(), ArchFamily::Inkling2Loop);
        let want_gen = sim.generate_ids(&PROMPT, 4, false).unwrap();
        assert_eq!(want_gen.arch_family, "Inkling2Loop");
        assert_eq!(want_gen.generated_tokens, 4);

        // TokenSink early break stops after 2 tokens and leaves runner reusable.
        let mut streamed = Vec::new();
        let partial = sim
            .generate_ids_with(&PROMPT, 4, false, &mut |id| {
                streamed.push(id);
                if streamed.len() == 2 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            })
            .unwrap();
        assert_eq!(streamed, want_gen.generated_ids[..2]);
        assert_eq!(partial.generated_ids, want_gen.generated_ids[..2]);
        let after_break = sim.generate_ids(&PROMPT, 4, false).unwrap();
        assert_eq!(after_break.generated_ids, want_gen.generated_ids);

        for done_poll in [false, true] {
            let mock = Arc::new(MockDevice::new());
            mock.set_exec_model(Duration::from_micros(200), true);
            let mut runner = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
            assert_eq!(runner.arch_family(), ArchFamily::Inkling2Loop);
            assert!(runner.ddr_allocated_bytes() > 0);
            runner.arena_mut().unwrap().set_done_poll(done_poll);
            mock.set_compute_hook(weight_reading_gemm_hook());

            let got_logits = runner.eval_prompt_logits(&PROMPT).unwrap();
            assert_eq!(bits(&got_logits), bits(&eval_first));
            let got_gen = runner.generate_ids(&PROMPT, 4, false).unwrap();
            assert_eq!(got_gen.generated_ids, want_gen.generated_ids);
            assert!(got_gen.expert_stream.is_none());
            assert!(got_gen.dispatch.is_some());

            runner.shutdown().unwrap();
            drop(runner);
            assert_eq!(mock.active_ddr_allocations(), 0);
        }

        let trace = trace_pack_placement(&pack.0, 4).unwrap();
        assert!(trace.arena.is_some());
        assert!(!trace.loads.is_empty());
    }

    #[test]
    fn prefill_and_decode_match_token_steps_past_sliding_window() {
        let pack = write(parts());
        let mut runner = Inkling2LoopPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let prompt = [PROMPT, [23, 19, 45, 66, 31]].concat();
        assert!(prompt.len() > WINDOW);
        let prompt_logits = runner.eval_prompt_logits(&prompt).unwrap();
        let (prompt_rows, remainder) = prompt_logits.as_chunks::<UNPADDED_VOCAB>();
        assert!(remainder.is_empty());
        assert_eq!(prompt_rows.len(), prompt.len());
        let generated = runner.generate_ids(&prompt, 3, false).unwrap();
        assert_eq!(generated.generated_ids.len(), 3);

        runner.reset();
        let mut ns = 0;
        let mut logits = Vec::new();
        for (pos, (&id, want)) in prompt.iter().zip(prompt_rows).enumerate() {
            logits = runner
                .step_token(id as usize, pos, true, &mut ns)
                .unwrap()
                .unwrap();
            assert_eq!(bits(&logits), bits(want), "prompt position {pos}");
        }
        for (pos, &id) in (prompt.len()..).zip(&generated.generated_ids) {
            assert_eq!(
                top5_logits(&logits)[0].0,
                id as usize,
                "decode position {pos}"
            );
            logits = runner
                .step_token(id as usize, pos, true, &mut ns)
                .unwrap()
                .unwrap();
        }
    }

    #[test]
    fn step_token_continues_generation_after_rejected_prompts() {
        let pack = write(parts());
        let mut runner = Inkling2LoopPackRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 16,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let generated = runner.generate_ids(&PROMPT, 4, false).unwrap();
        let (&last, decoded) = generated.generated_ids.split_last().unwrap();
        let pos = PROMPT.len() + decoded.len();
        let invalid = [PROMPT[0], UNPADDED_VOCAB as u32];
        let mut ns = 0;
        for err in [
            runner.prefill_tokens(&invalid, false, &mut ns).unwrap_err(),
            runner.eval_prompt(&invalid).unwrap_err(),
            runner.eval_last_logits(&invalid).unwrap_err(),
            runner.generate_ids(&invalid, 1, false).unwrap_err(),
            runner
                .step_token(UNPADDED_VOCAB, pos, false, &mut ns)
                .unwrap_err(),
        ] {
            assert!(err.to_string().contains("unpadded_vocab_size"), "{err}");
        }

        let continued = runner
            .step_token(last as usize, pos, true, &mut ns)
            .unwrap()
            .unwrap();
        runner.reset();
        for (pos, &id) in PROMPT.iter().chain(decoded).enumerate() {
            runner.step_token(id as usize, pos, false, &mut ns).unwrap();
        }
        let replayed = runner
            .step_token(last as usize, pos, true, &mut ns)
            .unwrap()
            .unwrap();
        assert_eq!(bits(&continued), bits(&replayed));
    }

    #[test]
    fn failed_dispatch_refuses_another_call_and_releases_idle_device_on_drop() {
        let pack = write(parts());
        let mock = Arc::new(MockDevice::new());
        let mut runner = load_on(&mock, &pack, PackLlmOptions::default()).unwrap();
        assert!(mock.active_ddr_allocations() > 0);
        let before = mock.stats();
        let invalid = [PROMPT[0], UNPADDED_VOCAB as u32];
        let err = runner.eval_last_logits(&invalid).unwrap_err();
        assert!(err.to_string().contains("unpadded_vocab_size"), "{err}");
        assert_eq!(mock.stats().dma_writes, before.dma_writes);
        assert_eq!(mock.stats().batch_submits, before.batch_submits);

        mock.unlock_cores(CoreSelection::all()).unwrap();
        let err = runner.eval_last_logits(&PROMPT).unwrap_err();
        assert!(err.to_string().contains("not owned"), "{err}");
        mock.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();

        let before_retry = mock.stats();
        let err = runner.eval_last_logits(&PROMPT).unwrap_err();
        assert!(err.to_string().contains("runner poisoned"), "{err}");
        assert_eq!(mock.stats().dma_writes, before_retry.dma_writes);
        assert_eq!(mock.stats().batch_submits, before_retry.batch_submits);

        drop(runner);
        assert_eq!(mock.active_ddr_allocations(), 0);
        mock.lock_cores(CoreSelection::all(), LockCoreMode::All)
            .unwrap();
        mock.unlock_cores(CoreSelection::all()).unwrap();
    }

    #[test]
    fn expert_budget_streams_identically_and_refuses_zero_before_device_open() {
        let pack = write(parts());
        let mut sim = load(
            &pack,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        let want_logits = sim.eval_prompt_logits(&PROMPT).unwrap();
        let want_gen = sim.generate_ids(&PROMPT, 3, false).unwrap();

        // Zero budget is refused before opening any device.
        let zero_mock = Arc::new(MockDevice::new());
        let opens = TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get);
        let err = match load_on(
            &zero_mock,
            &pack,
            PackLlmOptions {
                expert_budget_mib: Some(0),
                ..PackLlmOptions::default()
            },
        ) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("zero expert budget must be refused"),
        };
        assert!(err.contains("expert-budget-mib"), "got {err:?}");
        assert_eq!(TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get), opens);

        // Tight 1 MiB budget uses less DDR than unbudgeted, streams experts, and matches bit-for-bit.
        let unbudgeted_mock = Arc::new(MockDevice::new());
        let mut unbudgeted = load_on(&unbudgeted_mock, &pack, PackLlmOptions::default()).unwrap();
        let unbudgeted_ddr = unbudgeted.ddr_allocated_bytes();
        unbudgeted.shutdown().unwrap();
        drop(unbudgeted);

        let tight_mock = Arc::new(MockDevice::new());
        let mut tight = load_on(
            &tight_mock,
            &pack,
            PackLlmOptions {
                expert_budget_mib: Some(1),
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert!(tight.ddr_allocated_bytes() < unbudgeted_ddr);
        tight_mock.set_compute_hook(weight_reading_gemm_hook());

        let got_logits = tight.eval_prompt_logits(&PROMPT).unwrap();
        assert_eq!(bits(&got_logits), bits(&want_logits));
        let got_gen = tight.generate_ids(&PROMPT, 3, false).unwrap();
        assert_eq!(got_gen.generated_ids, want_gen.generated_ids);
        let stream = got_gen
            .expert_stream
            .expect("tight budget must report expert_stream");
        assert!(stream.prefill.misses > 0 || stream.prefill.hits > 0);
        assert!(stream.prefill.bytes_streamed > 0);
        tight.shutdown().unwrap();
        drop(tight);
        assert_eq!(tight_mock.active_ddr_allocations(), 0);

        // Generous budget fits all experts fixed (no pool).
        let big_mock = Arc::new(MockDevice::new());
        let mut big = load_on(
            &big_mock,
            &pack,
            PackLlmOptions {
                expert_budget_mib: Some(64),
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        big_mock.set_compute_hook(weight_reading_gemm_hook());
        let big_gen = big.generate_ids(&PROMPT, 2, false).unwrap();
        assert!(big_gen.expert_stream.is_none());
        big.shutdown().unwrap();
    }

    #[test]
    fn refuses_malformed_packs_and_bad_configs_before_device_open() {
        fn remove(p: &mut Parts, name: &str) {
            let before = p.entries.len();
            p.entries.retain(|e| e.name != name);
            assert_eq!(p.entries.len(), before - 1, "{name}");
        }

        type Edit = fn(&mut Parts);
        let cases: &[(&str, Edit)] = &[
            ("model_type", |p| {
                p.config["text_config"]["model_type"] = json!("other_arch");
            }),
            ("is_varloop", |p| {
                p.config["text_config"]["loop_config"]["is_varloop"] = json!(true);
            }),
            ("n_shared_experts", |p| {
                p.config["text_config"]["n_shared_experts"] = json!(1usize);
            }),
            ("tie_word_embeddings", |p| {
                p.config["text_config"]["tie_word_embeddings"] = json!(true);
            }),
            ("attn_res_normalize_values", |p| {
                p.config["text_config"]["attn_res_normalize_values"] = json!(false);
            }),
            ("use_gate_bias", |p| {
                p.config["text_config"]["use_gate_bias"] = json!(false);
            }),
            ("q_bias", |p| {
                p.config["text_config"]["q_bias"] = json!(true);
            }),
            ("o_bias", |p| {
                p.config["text_config"]["o_bias"] = json!(true);
            }),
            ("swa_head_dim", |p| {
                p.config["text_config"]["swa_head_dim"] = json!(HEAD_DIM * 2);
            }),
            ("swa_num_attention_heads", |p| {
                p.config["text_config"]["swa_num_attention_heads"] = json!(HEADS / 2);
            }),
            ("swa_num_key_value_heads", |p| {
                p.config["text_config"]["swa_num_key_value_heads"] = json!(KV_HEADS / 2);
            }),
            ("log_scaling_alpha", |p| {
                p.config["text_config"]["log_scaling_alpha"] = json!(-0.1);
            }),
            ("unpadded_vocab_size", |p| {
                p.config["text_config"]["unpadded_vocab_size"] = json!(VOCAB + 1);
            }),
            ("local_layer_ids", |p| {
                p.config["text_config"]["local_layer_ids"] = json!([0usize, 99usize]);
            }),
            ("loop_config", |p| {
                p.config["text_config"]["loop_config"]["core_start"] = json!(3usize);
                p.config["text_config"]["loop_config"]["core_end"] = json!(1usize);
            }),
            ("num_passes", |p| {
                p.config["text_config"]["loop_config"]["num_passes"] = json!(0usize);
            }),
            ("gate_rank", |p| {
                p.config["text_config"]["loop_config"]["gate_rank"] = json!(0usize);
            }),
            ("n_layers_per_attn_res_block", |p| {
                p.config["text_config"]["n_layers_per_attn_res_block"] = json!(0usize);
            }),
            ("route_scale", |p| {
                p.moe_metas[0]["routed_scaling_factor"] = json!(1.0f64);
            }),
            ("norm_topk_prob", |p| {
                p.moe_metas[0]["norm_topk_prob"] = json!(false);
            }),
            ("activation", |p| {
                p.moe_metas[0]["activation"]["gate_softcap"] = json!(9.0f64);
            }),
            ("embed_norm", |p| {
                remove(p, "embed_norm");
            }),
            ("middle_cycle_msg_q", |p| {
                remove(p, "middle_cycle_msg_q");
            }),
            ("layer_01_ctrl_attn_down", |p| {
                remove(p, "layer_01_ctrl_attn_down");
            }),
            ("layer_01_k_sconv_proj", |p| {
                remove(p, "layer_01_k_sconv_proj");
            }),
            ("layer_00_k_sconv", |p| {
                remove(p, "layer_00_k_sconv");
            }),
            ("layer_00_moe_router_bias", |p| {
                remove(p, "layer_00_moe_router_bias");
            }),
            ("shape", |p| {
                let e = p
                    .entries
                    .iter_mut()
                    .find(|e| e.name == "embed_norm")
                    .unwrap();
                *e = SynthEntry::tensor("embed_norm", vec![H as u64 + 1], &[1.0; H + 1]);
            }),
            ("does not use this entry", |p| {
                p.entries
                    .push(SynthEntry::tensor("unexpected_extra", vec![1], &[0.0]));
            }),
            ("fused QKV", |p| {
                remove(p, "layer_01_q_proj.n40");
                remove(p, "layer_01_k_proj.n40");
                remove(p, "layer_01_v_proj.n40");
                p.entries
                    .push(gemm("layer_01_qkv_proj.n40", H, QKV_DIM, 99));
            }),
            ("lm_head", |p| {
                remove(p, "lm_head_s1.n40");
            }),
        ];

        for (want, edit) in cases {
            let mut p = parts();
            edit(&mut p);
            let pack = write(p);
            let mock = Arc::new(MockDevice::new());
            let opens = TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get);
            let msg = match load_on(&mock, &pack, PackLlmOptions::default()) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("{want}: unexpectedly accepted"),
            };
            assert!(
                msg.contains(want),
                "expected {want:?} in error, got {msg:?}"
            );
            assert_eq!(
                TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get),
                opens,
                "{want}: opened device before rejecting"
            );
        }

        // max_seq_len == 0 is refused before opening device.
        let valid = write(parts());
        let mock = Arc::new(MockDevice::new());
        let opens = TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get);
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = Some(mock.clone()));
        let err = match PackLlmRunner::load(
            &valid.0,
            PackLlmOptions {
                backend: PackBackend::Mock,
                max_seq_len: 0,
                ..PackLlmOptions::default()
            },
        ) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("max_seq_len=0 must fail"),
        };
        TEST_MOCK_DEVICE.with(|d| *d.borrow_mut() = None);
        assert!(err.contains("max_seq_len"), "got {err:?}");
        assert_eq!(TEST_MOCK_OPEN_COUNT.with(std::cell::Cell::get), opens);
    }

    #[test]
    fn refuses_runtime_bounds_and_handles_chat_and_generation_eos() {
        let mut p = parts();
        p.entries.push(SynthEntry::config_json(
            "generation_config.json",
            &json!({"eos_token_id": [1022u32, 1023u32]}),
        ));
        let pack = write(p);

        assert_eq!(
            PackLlmRunner::validate_chat_template(&pack.0).unwrap(),
            None
        );

        let mut runner = PackLlmRunner::load(
            &pack.0,
            PackLlmOptions {
                backend: PackBackend::CpuSim,
                max_seq_len: 4,
                ..PackLlmOptions::default()
            },
        )
        .unwrap();
        assert_eq!(runner.eos_token_ids(), &[1021u32, 1022u32, 1023u32]);
        assert_eq!(
            runner.format_chat_prompt("hi", None),
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>hi<|end_message|>"
        );

        // Empty prompt refused.
        assert!(runner.eval_prompt_logits(&[]).is_err());
        assert!(runner.eval_last_logits(&[]).is_err());
        assert!(runner.generate_ids(&[], 1, false).is_err());

        // Prompt longer than max_seq_len (4) refused across all entrypoints.
        let too_long = [1u32, 2, 3, 4, 5];
        let eval_err = runner
            .eval_prompt_logits(&too_long)
            .unwrap_err()
            .to_string();
        assert!(
            eval_err.contains("max_seq_len") || eval_err.contains("outside 1..=4"),
            "got {eval_err:?}"
        );
        assert!(
            runner
                .eval_last_logits(&too_long)
                .unwrap_err()
                .to_string()
                .contains("max_seq_len")
        );
        assert!(
            runner
                .generate_ids(&too_long, 1, false)
                .unwrap_err()
                .to_string()
                .contains("max_seq_len")
        );

        // Out-of-range token ID refused.
        assert!(
            runner
                .eval_last_logits(&[VOCAB as u32])
                .unwrap_err()
                .to_string()
                .contains("vocab_size")
        );
    }

    #[test]
    fn parses_real_inkling2_mini_config_and_arena_size() {
        let mut real_cfg = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 200_006u32,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "hidden_size": 2304usize,
                "num_hidden_layers": 24usize,
                "vocab_size": 201_024usize,
                "unpadded_vocab_size": 200_058usize,
                "rms_norm_eps": 1e-6f64,
                "final_logit_softcapping": 30.0f64,
                "num_attention_heads": 24usize,
                "num_key_value_heads": 8usize,
                "head_dim": 128usize,
                "d_rel": 16usize,
                "rel_extent": 1024usize,
                "sliding_window_size": 1024usize,
                "sconv_kernel_size": 4usize,
                "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
                "qk_l2_clip_threshold": 22.627_416_997_969_522f64,
                "rel_l2_clip_threshold": 8.0f64,
                "use_value_norm_no_gamma": true,
                "log_scaling_n_floor": 8192usize,
                "log_scaling_alpha": 0.1f64,
                "n_layers_per_attn_res_block": 6usize,
                "attn_res_normalize_values": true,
                "n_routed_experts": 128usize,
                "num_experts_per_tok": 8usize,
                "n_shared_experts": 0usize,
                "intermediate_size": 1152usize,
                "mlp_gate_softcap": 4.0f64,
                "mlp_up_softcap": 25.0f64,
                "route_scale": 8.0f64,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 6usize,
                    "core_end": 18usize,
                    "num_passes": 3usize,
                    "gate_rank": 64usize,
                    "is_varloop": false
                }
            }
        });
        let text_config = &mut real_cfg["text_config"];
        text_config["swa_head_dim"] = json!(128);
        text_config["swa_num_attention_heads"] = json!(24);
        text_config["swa_num_key_value_heads"] = json!(8);
        text_config["q_bias"] = json!(false);
        text_config["o_bias"] = json!(false);
        let pack = write_synthetic_pack_full(
            ArchFamily::Inkling2Loop,
            real_cfg,
            false,
            None,
            &[],
            &[FEATURE_A16_S8S8_V1, FEATURE_W6_PLANES_V1],
            FLAG_HAS_A16_ACTIVATIONS,
        );
        let reader = N40PackArchive::open(&pack.0).unwrap();
        let arch = reader.xylo_ext().xylo_arch.as_ref().unwrap();
        let (cfg, full_core_len) = Inkling2LoopPackConfig::from_pack(&reader, arch).unwrap();
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.logical_layer_schedule().len(), 48);
        assert_eq!(full_core_len, 12);
        assert_eq!(cfg.q_dim, 3072);
        assert_eq!(cfg.kv_dim, 1024);
        assert_eq!(cfg.qkv_proj_dim, 5120);
        assert_eq!(cfg.unpadded_vocab_size, 200_058);
        assert_eq!(cfg.eos_token_ids, vec![200_006]);
        let mut reduced_arch = arch.clone();
        for (layers, want_core_len) in [(4, 0), (10, 4)] {
            reduced_arch.num_hidden_layers = Some(layers);
            let (cfg, full_core_len) =
                Inkling2LoopPackConfig::from_pack(&reader, &reduced_arch).unwrap();
            assert_eq!(cfg.core_len(), want_core_len);
            assert_eq!(full_core_len, 12);
        }
        let (max_in, max_out) = text_arena_requirements(&reader).unwrap();
        assert_eq!(max_in, 3072 * 4);
        assert_eq!(max_out, 200_058usize.div_ceil(64) * 64 * 2);
    }
}
