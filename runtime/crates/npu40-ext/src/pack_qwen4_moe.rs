// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `.n40pack` multi-core runner for `Qwen/Qwen4-35B-A3B` (`ArchFamily::Qwen4MoE`) and
//! `Qwen/Qwen3.6-35B-A3B` / `Ornith-1.5-35B-A3B` (`ArchFamily::Qwen35MoE`) on PCIe NPU card
//! (PCIe NPU card) across `Device`, `Mock`, and `CpuSim` backends.
//!
//! Architecture summary (`Qwen4MoeForConditionalGeneration` / `Qwen3_5MoeForConditionalGeneration`):
//! - 40 layers in an `LLLF * 10` hybrid schedule: 30 `"linear_attention"` (Gated DeltaNet,
//!   sigmoid-gated on Qwen4 and SiLU-gated on Qwen3.5/3.6) + 10 `"full_attention"` (layers 3, 7,
//!   ..., 39: gated GQA with fused `[Q, Gate]` interleaved per head, zero-centered
//!   `q_norm`/`k_norm`, partial RoPE `0.25`, `theta=1e7`).
//! - `Qwen4MoE`: 4-stream `Qwen4GatedResidual` (mHC, `hc_count=4`, `hc_lowrank=256`) and optional
//!   layer-1 Host PLE (`ple_layer_ids = [2]`, `--ple-file`).
//! - `Qwen35MoE`: plain `[H]` residual stream with pre-layer `input_layernorm`,
//!   `post_attention_layernorm`, plain residual additions, and `final_norm` (no mHC or Host PLE).
//! - All 40 layers carry a 256-expert SwiGLU MoE (`SoftmaxTopK`, `norm_topk_prob=true`) with
//!   heterogeneous expert bitwidth groups (`W4` hot + `W2` cold) and a scalar-gated shared expert
//!   (`sigmoid(x @ shared_expert_gate.T) * shared_swiglu(x)`), executed via
//!   [`crate::moe_dispatch::MoeLayerDispatch`].

use std::collections::BTreeSet;
use std::fs::File;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use npu40_ioctl::{Npu40Device, CoreSelection, LockCoreMode};
use npu40_rt::{Npu40Runtime, SimpleTokenizer};
use memmap2::Mmap;
use serde::Deserialize;
use serde_json::Value;

use crate::archive::{
    BundleEntryMeta, EntryKind, FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1,
    FEATURE_VARIANT_IO_V1, FEATURE_W6_PLANES_V1, HostTensorDtype, N40PackArchive,
};
use crate::error::{ExtRuntimeError, Result};
use crate::expert_cache::{ExpertStreamPool, ExpertStreamReport};
use crate::kv_touch::ReadRange;
use crate::moe_dispatch::{
    ExpertBudgetPlan, MOE_PREFILL_BLOCK_ROWS, MoeDims, MoeLayerDispatch, MoeLayerPlan, MoeScratch,
    sigmoid_f32, unused_entry,
};
use crate::pack_chat::{ChatTemplate, PackChatTemplate, extend_generation_eos};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTraceFile, FlatKvCache, HostTable,
    MoeMetric, PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, TokenSink,
    apply_prep_inplace, check_lm_head_bank_spans, check_pack_relocs, checked_arena_bytes,
    checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace, has_proj_entry,
    load_sharded_proj, open_mock_device, pack_batched_arena_requirements, parse_hadamard_max_block,
    project_parts_rows, prompt_logits_buffer, read_host_f32, read_host_table,
    rms_norm_heads_inplace, rms_norm_into, run_proj_rows, run_sharded_argmax, run_sharded_proj,
    run_sharded_proj_with_host, run_with_dispatch_trace, runtime_build_info, top5_logits,
    validate_length, validate_proj_entry, zeroed_f32,
};
use crate::portable_math::{portable_exp_f32, portable_ln_f32};
use crate::schema::{ArchFamily, XyloArch};

/// 8-byte magic header for external or embedded block-32 symmetric INT2 Host PLE tables.
pub const PLE_INT2_SIDECAR_MAGIC: [u8; 8] = *b"Q4PLE2B0";
/// Header size in bytes for `Q4PLE2B0` (INT2) and `Q4PLE4B0` (INT4) Host PLE sidecar files.
pub const PLE_INT2_SIDECAR_HEADER_BYTES: usize = 64;
/// 8-byte magic header for external or embedded block-32 INT4 Host PLE tables: signed nibbles,
/// low one first, then one BF16 scale per block. The header has the same size and fields as
/// `Q4PLE2B0`.
pub const PLE_INT4_SIDECAR_MAGIC: [u8; 8] = *b"Q4PLE4B0";
const PLE_INT2_BLOCK: usize = 32;
const PLE_INT2_LUT: [f32; 4] = [-1.5, -0.5, 0.5, 1.5];
/// Upper bound on `num_hidden_layers` before a full pack's entry count is checked (so reduced
/// `pack-probe --m1-stages` packs can still size their I/O arena without allowing unbounded allocs).
const MAX_QWEN4_LAYERS: usize = 4096;

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        portable_exp_f32(x)
    } else {
        portable_ln_f32(1.0 + portable_exp_f32(x))
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn ple_int4_row_bytes(row_dim: usize) -> usize {
    row_dim / 2 + 2 * (row_dim / PLE_INT2_BLOCK)
}

fn dequant_ple_int4_b32_row(row: &[u8], row_dim: usize, dst: &mut [f32]) -> Result<()> {
    if !row_dim.is_multiple_of(PLE_INT2_BLOCK)
        || row.len() != ple_int4_row_bytes(row_dim)
        || dst.len() != row_dim
    {
        return Err(ExtRuntimeError::Validation(format!(
            "PLE INT4 row of {} B does not hold {row_dim} values",
            row.len()
        )));
    }
    let (codes, scales) = row.split_at(row_dim / 2);
    let values = dst.as_chunks_mut::<PLE_INT2_BLOCK>().0;
    let codes = codes.as_chunks::<{ PLE_INT2_BLOCK / 2 }>().0;
    let scales = scales.as_chunks::<2>().0;
    for ((values, codes), &scale) in values.iter_mut().zip(codes).zip(scales) {
        let scale = bf16_to_f32(u16::from_le_bytes(scale));
        if !scale.is_finite() || scale < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "PLE INT4 block scale {scale} must be finite and non-negative"
            )));
        }
        for (pair, &byte) in values.as_chunks_mut::<2>().0.iter_mut().zip(codes) {
            pair[0] = f32::from(((byte << 4) as i8) >> 4) * scale;
            pair[1] = f32::from((byte as i8) >> 4) * scale;
        }
    }
    Ok(())
}

#[inline]
fn ple_int2_row_bytes(row_dim: usize) -> usize {
    let n_blocks = row_dim / PLE_INT2_BLOCK;
    (row_dim / 4) + n_blocks * 2
}

fn dequant_ple_int2_b32_sym_row(row_bytes: &[u8], row_dim: usize, dst: &mut [f32]) -> Result<()> {
    if !row_dim.is_multiple_of(PLE_INT2_BLOCK) {
        return Err(ExtRuntimeError::Validation(format!(
            "PLE INT2 row_dim {row_dim} must be a multiple of {PLE_INT2_BLOCK}"
        )));
    }
    let q_bytes = row_dim / 4;
    let n_blocks = row_dim / PLE_INT2_BLOCK;
    let expected = q_bytes + n_blocks * 2;
    if row_bytes.len() < expected || dst.len() < row_dim {
        return Err(ExtRuntimeError::Validation(format!(
            "PLE INT2 row buffer too small (got {}, need {expected})",
            row_bytes.len()
        )));
    }
    let packed = &row_bytes[..q_bytes];
    let scales = &row_bytes[q_bytes..expected];
    for blk in 0..n_blocks {
        let sc = bf16_to_f32(u16::from_le_bytes([scales[2 * blk], scales[2 * blk + 1]]));
        if !sc.is_finite() || sc < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "PLE INT2 block scale {sc} must be finite and non-negative"
            )));
        }
        let q_off = blk * (PLE_INT2_BLOCK / 4);
        let d_off = blk * PLE_INT2_BLOCK;
        for b in 0..(PLE_INT2_BLOCK / 4) {
            let byte = packed[q_off + b];
            dst[d_off + 4 * b] = PLE_INT2_LUT[(byte & 0x03) as usize] * sc;
            dst[d_off + 4 * b + 1] = PLE_INT2_LUT[((byte >> 2) & 0x03) as usize] * sc;
            dst[d_off + 4 * b + 2] = PLE_INT2_LUT[((byte >> 4) & 0x03) as usize] * sc;
            dst[d_off + 4 * b + 3] = PLE_INT2_LUT[((byte >> 6) & 0x03) as usize] * sc;
        }
    }
    Ok(())
}

/// Exact single-token 64-bit integer n-gram hash matching `Qwen4MoeTextNGramEmbedding`
/// (uses `i64::rem_euclid` matching `torch.remainder`, and resets context across `eos_token_id`).
/// Reads `prev_context` without mutating it so lookup and `key_proj`/`value_proj` can overlap an
/// earlier layer's NPU dispatch; call [`qwen4_ngram_advance_context`] when committing the PLE step.
#[allow(clippy::too_many_arguments)]
fn qwen4_ngram_row_ids_peek(
    token_id: usize,
    prev_context: &[i64],
    layer_multipliers: &[i64],
    ngram_heads_vocab_sizes: &[i64],
    ngram_heads_offsets: &[i64],
    eos_token_id: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    out_ids: &mut [usize],
) {
    let p = ngram_size - 1;
    let eos = eos_token_id as i64;
    let cur = token_id as i64;

    for k_idx in 0..p {
        let k = k_idx + 2;
        let mut h_val = cur.wrapping_mul(layer_multipliers[0]);
        let mut seen_eos = false;
        for m in 1..k {
            let raw_tok = prev_context[p - m];
            if raw_tok == eos {
                seen_eos = true;
            }
            let tok_m = if seen_eos { eos } else { raw_tok };
            h_val ^= tok_m.wrapping_mul(layer_multipliers[m]);
        }
        let base_head = k_idx * heads_per_ngram;
        for hi in 0..heads_per_ngram {
            let head_idx = base_head + hi;
            let vs = ngram_heads_vocab_sizes[head_idx];
            let off = ngram_heads_offsets[head_idx];
            let rem = h_val.rem_euclid(vs);
            out_ids[head_idx] = (off + rem) as usize;
        }
    }
}

#[inline]
fn qwen4_ngram_advance_context(token_id: usize, prev_context: &mut [i64], ngram_size: usize) {
    let p = ngram_size - 1;
    if p > 1 {
        prev_context.copy_within(1..p, 0);
    }
    if p > 0 {
        prev_context[p - 1] = token_id as i64;
    }
}

fn config_usize(v: &Value, key: &str) -> Result<Option<usize>> {
    v.get(key)
        .filter(|val| !val.is_null())
        .map(|val| {
            val.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "config field '{key}' must be an unsigned integer"
                    ))
                })
        })
        .transpose()
}

fn config_f64(v: &Value, key: &str) -> Result<Option<f64>> {
    v.get(key)
        .filter(|val| !val.is_null())
        .map(|val| {
            val.as_f64().ok_or_else(|| {
                ExtRuntimeError::Validation(format!("config field '{key}' must be a number"))
            })
        })
        .transpose()
}

// ============================================================================
// Configuration & Arena Sizing
// ============================================================================

/// Parsed configuration for a `Qwen4MoE` or `Qwen35MoE` `.n40pack`.
#[derive(Debug, Clone)]
pub struct Qwen4MoEPackConfig {
    pub arch_family: ArchFamily,
    pub model_name: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<String>,
    // mHC (4-stream GatedResidual)
    pub hc_count: usize,
    pub hc_lowrank: usize,
    // Gated DeltaNet
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub output_gate_type: String,
    pub gdn_key_dim: usize,
    pub gdn_val_dim: usize,
    pub gdn_conv_dim: usize,
    pub gdn_in_proj_dim: usize,
    // Full Attention (gated GQA + partial RoPE)
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub attn_output_gate: bool,
    pub partial_rotary_factor: f64,
    pub rope_theta: f64,
    pub q_dim: usize,
    pub q_proj_out_dim: usize,
    pub kv_dim: usize,
    pub qkv_proj_dim: usize,
    pub rotary_dim: usize,
    // MoE + Gated Shared Expert
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    /// `routed_scaling_factor` and `norm_topk_prob` when the config declares them. Each layer's
    /// `moe_meta.json` must agree.
    routing: (Option<f32>, Option<bool>),
    // Host PLE
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_conv_dilation: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    // Tokens
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `Qwen4MoEPackRunner::load`.
pub(crate) fn qwen4_moe_arena_requirements(
    reader: &N40PackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    Qwen4MoEPackConfig::from_pack(reader, arch, None)?.arena_requirements(reader)
}

impl Qwen4MoEPackConfig {
    #[inline]
    pub fn uses_hyper_connections(&self) -> bool {
        self.arch_family == ArchFamily::Qwen4MoE
    }

    #[inline]
    pub fn is_linear_attn_layer(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|s| s == "linear_attention")
    }

    #[inline]
    pub fn uses_sigmoid_gdn_gate(&self) -> bool {
        self.output_gate_type.eq_ignore_ascii_case("sigmoid")
    }

    #[inline]
    pub fn eos_token_id_for_ple(&self) -> usize {
        self.eos_token_ids.first().copied().unwrap_or(248_044) as usize
    }

    fn moe_dims(&self) -> MoeDims {
        MoeDims {
            hidden: self.hidden_size,
            num_experts: self.num_experts,
            top_k: self.num_experts_per_tok,
            inter: self.moe_intermediate_size,
            shared_inter: self.shared_expert_intermediate_size,
        }
    }

    fn arena_requirements(&self, reader: &N40PackArchive) -> Result<(usize, usize)> {
        let a16_scale = if reader.has_required_feature(FEATURE_A16_S8S8_V1) {
            2
        } else {
            1
        };
        let w6_scale = if reader.has_required_feature(FEATURE_W6_PLANES_V1) {
            2
        } else {
            1
        };
        let max_in_elems = self
            .hidden_size
            .max(self.gdn_val_dim)
            .max(self.q_dim)
            .max(self.moe_intermediate_size)
            .max(self.shared_expert_intermediate_size);
        let max_out_elems = self
            .vocab_size
            .max(self.hidden_size)
            .max(self.gdn_in_proj_dim)
            .max(self.qkv_proj_dim)
            .max(self.moe_intermediate_size.saturating_mul(2))
            .max(self.shared_expert_intermediate_size.saturating_mul(2));
        let base_max_in =
            checked_arena_bytes(max_in_elems, a16_scale * w6_scale, "Qwen4-MoE input arena")?;
        let base_max_out = checked_arena_bytes(max_out_elems, a16_scale, "Qwen4-MoE output arena")?;
        pack_batched_arena_requirements(reader, base_max_in, base_max_out)
    }

    fn from_pack(
        reader: &N40PackArchive,
        arch: &XyloArch,
        tokenizer: Option<&SimpleTokenizer>,
    ) -> Result<Self> {
        let top: Value = if reader.manifest().find_entry("config.json").is_some() {
            let raw = reader.read_entry("config.json")?;
            serde_json::from_slice(&raw)
                .map_err(|e| ExtRuntimeError::Validation(format!("config.json: {e}")))?
        } else {
            serde_json::json!({})
        };
        let v = top
            .get("text_config")
            .filter(|x| x.is_object())
            .unwrap_or(&top);

        let get_usize = |key: &str, fallback: Option<u32>| -> Result<usize> {
            config_usize(v, key)?
                .or_else(|| fallback.map(|x| x as usize))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!("missing required config field '{key}'"))
                })
        };

        let hidden_size = get_usize("hidden_size", arch.hidden_size)?;
        let cfg_layers = get_usize("num_hidden_layers", arch.num_hidden_layers)?;
        let num_hidden_layers = match arch.num_hidden_layers.map(|x| x as usize) {
            Some(al) if al > 0 && al <= cfg_layers => al,
            _ => cfg_layers,
        };
        if num_hidden_layers == 0 {
            return Err(ExtRuntimeError::Validation(
                "num_hidden_layers must be positive".into(),
            ));
        }
        if num_hidden_layers > MAX_QWEN4_LAYERS {
            return Err(ExtRuntimeError::Validation(format!(
                "num_hidden_layers {num_hidden_layers} exceeds limit {MAX_QWEN4_LAYERS}"
            )));
        }
        let vocab_size = get_usize("vocab_size", arch.vocab_size)?;
        let rms_norm_eps = config_f64(v, "rms_norm_eps")?
            .or(arch.rms_norm_eps)
            .unwrap_or(1e-6) as f32;
        if !(rms_norm_eps.is_finite() && rms_norm_eps > 0.0) {
            return Err(ExtRuntimeError::Validation(format!(
                "Qwen4-MoE: rms_norm_eps {rms_norm_eps} must be finite and positive"
            )));
        }

        // Settings the runner does not implement: running such a pack would give wrong text.
        let set = |obj: &Value, key: &str| obj.get(key).filter(|x| !x.is_null()).cloned();
        for (key, supported) in [
            ("hidden_act", serde_json::json!("silu")),
            ("attention_bias", serde_json::json!(false)),
            ("mlp_bias", serde_json::json!(false)),
        ] {
            if let Some(got) = set(v, key)
                && got != supported
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "Qwen4-MoE: {key} {got} is not supported, only {supported}"
                )));
            }
        }
        const ALLOWED_ROPE_KEYS: &[&str] = &[
            "rope_type",
            "type",
            "rope_theta",
            "partial_rotary_factor",
            "mrope_interleaved",
            "mrope_section",
        ];
        let check_rope_obj = |field: &str, require_type: bool| -> Result<Option<Value>> {
            let Some(val) = set(v, field) else {
                return Ok(None);
            };
            let obj = val.as_object().ok_or_else(|| {
                ExtRuntimeError::Validation(format!("Qwen4-MoE: {field} must be an object"))
            })?;
            let mut saw_type = false;
            for key in ["rope_type", "type"] {
                if let Some(kind) = set(&val, key) {
                    if kind != "default" {
                        return Err(ExtRuntimeError::Validation(format!(
                            "Qwen4-MoE: {field}.{key} {kind} is not supported, only \"default\""
                        )));
                    }
                    saw_type = true;
                }
            }
            if require_type && !saw_type {
                return Err(ExtRuntimeError::Validation(format!(
                    "Qwen4-MoE: {field} must specify rope_type or type"
                )));
            }
            for key in obj.keys() {
                if !ALLOWED_ROPE_KEYS.contains(&key.as_str()) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "Qwen4-MoE: {field} contains unsupported key '{key}'"
                    )));
                }
            }
            Ok(Some(val))
        };
        let rope_scaling = check_rope_obj("rope_scaling", true)?.unwrap_or_default();
        let rope_parameters = check_rope_obj("rope_parameters", false)?.unwrap_or_default();

        let layer_types: Vec<String> = if let Some(val) =
            v.get("layer_types").filter(|x| !x.is_null())
        {
            let arr = val.as_array().ok_or_else(|| {
                ExtRuntimeError::Validation("Qwen4-MoE: layer_types must be an array".into())
            })?;
            let mut out = Vec::with_capacity(arr.len().min(num_hidden_layers));
            for (idx, item) in arr.iter().take(num_hidden_layers).enumerate() {
                let kind = item.as_str().ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "Qwen4-MoE: layer_types[{idx}] must be a string"
                    ))
                })?;
                if !matches!(kind, "linear_attention" | "full_attention") {
                    return Err(ExtRuntimeError::Validation(format!(
                        "Qwen4-MoE: unsupported layer_types[{idx}] {kind:?} (expected \"linear_attention\" or \"full_attention\")"
                    )));
                }
                out.push(kind.to_string());
            }
            if out.len() != num_hidden_layers {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer_types len {} != num_hidden_layers {num_hidden_layers}",
                    out.len()
                )));
            }
            out
        } else {
            let interval = config_usize(v, "full_attention_interval")?.unwrap_or(4);
            if interval == 0 {
                return Err(ExtRuntimeError::Validation(
                    "full_attention_interval must be positive".into(),
                ));
            }
            (0..num_hidden_layers)
                .map(|l| {
                    if (l + 1).is_multiple_of(interval) {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect()
        };

        let uses_hc = arch.family == ArchFamily::Qwen4MoE;
        let (hc_count, hc_lowrank) = if uses_hc {
            (
                config_usize(v, "hc_count")?.unwrap_or(4),
                config_usize(v, "hc_lowrank")?.unwrap_or(256),
            )
        } else {
            if set(v, "hc_count").is_some() || set(v, "hc_lowrank").is_some() {
                return Err(ExtRuntimeError::Validation(
                    "Qwen3.5-MoE: hyper-connections (hc_count/hc_lowrank) are not supported".into(),
                ));
            }
            (1, 0)
        };

        let linear_num_key_heads = config_usize(v, "linear_num_key_heads")?.unwrap_or(16);
        let linear_num_value_heads = config_usize(v, "linear_num_value_heads")?.unwrap_or(32);
        let linear_key_head_dim = config_usize(v, "linear_key_head_dim")?.unwrap_or(128);
        let linear_value_head_dim = config_usize(v, "linear_value_head_dim")?.unwrap_or(128);
        let linear_conv_kernel_dim = config_usize(v, "linear_conv_kernel_dim")?.unwrap_or(4);
        let default_output_gate = if uses_hc { "sigmoid" } else { "silu" };
        let output_gate_type = match v.get("output_gate_type") {
            None | Some(Value::Null) => default_output_gate.to_string(),
            Some(val) => {
                let s = val.as_str().ok_or_else(|| {
                    ExtRuntimeError::Validation(
                        "Qwen4-MoE: output_gate_type must be a string".into(),
                    )
                })?;
                if !s.eq_ignore_ascii_case("sigmoid") && !s.eq_ignore_ascii_case("silu") {
                    return Err(ExtRuntimeError::Validation(format!(
                        "Qwen4-MoE: unsupported output_gate_type {s:?} (expected \"sigmoid\" or \"silu\")"
                    )));
                }
                s.to_string()
            }
        };

        let num_attention_heads = config_usize(v, "num_attention_heads")?
            .or_else(|| arch.num_attention_heads.map(|x| x as usize))
            .unwrap_or(16);
        let num_key_value_heads = config_usize(v, "num_key_value_heads")?
            .or_else(|| arch.num_key_value_heads.map(|x| x as usize))
            .unwrap_or(2);
        let head_dim = config_usize(v, "head_dim")?
            .or_else(|| arch.head_dim.map(|x| x as usize))
            .unwrap_or(256);
        let attn_output_gate = match set(v, "attn_output_gate") {
            Some(val) => val.as_bool().ok_or_else(|| {
                ExtRuntimeError::Validation("Qwen4-MoE: attn_output_gate must be a boolean".into())
            })?,
            None => true,
        };

        let partial_rotary_factor = config_f64(&rope_parameters, "partial_rotary_factor")?
            .or(config_f64(&rope_scaling, "partial_rotary_factor")?)
            .or(config_f64(v, "partial_rotary_factor")?)
            .unwrap_or(0.25);
        if !(partial_rotary_factor.is_finite()
            && partial_rotary_factor > 0.0
            && partial_rotary_factor <= 1.0)
        {
            return Err(ExtRuntimeError::Validation(format!(
                "Qwen4-MoE: partial_rotary_factor {partial_rotary_factor} must be in (0, 1]"
            )));
        }
        let rope_theta = config_f64(&rope_parameters, "rope_theta")?
            .or(config_f64(&rope_scaling, "rope_theta")?)
            .or(config_f64(v, "rope_theta")?)
            .or(arch.rope_theta)
            .unwrap_or(10_000_000.0);
        if !(rope_theta.is_finite() && rope_theta > 0.0) {
            return Err(ExtRuntimeError::Validation(format!(
                "Qwen4-MoE: rope_theta {rope_theta} must be finite and positive"
            )));
        }

        let num_experts = get_usize("num_experts", arch.num_experts)?;
        let num_experts_per_tok = get_usize("num_experts_per_tok", arch.num_experts_per_tok)?;
        let moe_intermediate_size = get_usize("moe_intermediate_size", None)?;
        let shared_expert_intermediate_size = get_usize("shared_expert_intermediate_size", None)?;
        let norm_topk_prob_opt = match set(v, "norm_topk_prob") {
            Some(val) => Some(val.as_bool().ok_or_else(|| {
                ExtRuntimeError::Validation("Qwen4-MoE: norm_topk_prob must be a boolean".into())
            })?),
            None => None,
        };
        let norm_topk_prob = norm_topk_prob_opt.unwrap_or(true);
        let routing = (
            config_f64(v, "routed_scaling_factor")?.map(|x| x as f32),
            norm_topk_prob_opt,
        );

        let ple_layer_ids: Vec<usize> = match v.get("ple_layer_ids") {
            None | Some(Value::Null) => Vec::new(),
            Some(val) => {
                let arr = val.as_array().ok_or_else(|| {
                    ExtRuntimeError::Validation("Qwen4-MoE: ple_layer_ids must be an array".into())
                })?;
                let mut ids = Vec::with_capacity(arr.len());
                for (idx, item) in arr.iter().enumerate() {
                    let lid = item
                        .as_u64()
                        .and_then(|u| usize::try_from(u).ok())
                        .ok_or_else(|| {
                            ExtRuntimeError::Validation(format!(
                                "Qwen4-MoE: ple_layer_ids[{idx}] must be an unsigned integer"
                            ))
                        })?;
                    if lid == 0 || lid > cfg_layers {
                        return Err(ExtRuntimeError::Validation(format!(
                            "Qwen4-MoE: ple_layer_ids[{idx}]={lid} out of 1..={cfg_layers}"
                        )));
                    }
                    ids.push(lid);
                }
                ids
            }
        };
        if !uses_hc && !ple_layer_ids.is_empty() {
            return Err(ExtRuntimeError::Validation(
                "Qwen3.5-MoE: Host PLE (ple_layer_ids) is not supported".into(),
            ));
        }
        let ple_embed_dim = config_usize(v, "ple_embed_dim")?.unwrap_or(hidden_size);
        let ple_conv_kernel_size = config_usize(v, "ple_conv_kernel_size")?.unwrap_or(4);
        let ple_conv_dilation = config_usize(v, "ple_conv_dilation")?.unwrap_or(3);
        let ngram_size = config_usize(v, "ngram_size")?.unwrap_or(3);
        let heads_per_ngram = config_usize(v, "heads_per_ngram")?.unwrap_or(8);

        for (name, dim) in [
            ("hidden_size", hidden_size),
            ("num_hidden_layers", num_hidden_layers),
            ("vocab_size", vocab_size),
            ("hc_count", hc_count),
            ("linear_num_key_heads", linear_num_key_heads),
            ("linear_num_value_heads", linear_num_value_heads),
            ("linear_key_head_dim", linear_key_head_dim),
            ("linear_value_head_dim", linear_value_head_dim),
            ("linear_conv_kernel_dim", linear_conv_kernel_dim),
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("num_experts", num_experts),
            ("num_experts_per_tok", num_experts_per_tok),
            ("moe_intermediate_size", moe_intermediate_size),
        ] {
            if dim == 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name} must be positive"
                )));
            }
        }
        if uses_hc && hc_lowrank == 0 {
            return Err(ExtRuntimeError::Validation(
                "hc_lowrank must be positive".into(),
            ));
        }
        if !head_dim.is_multiple_of(2) {
            return Err(ExtRuntimeError::Validation("head_dim must be even".into()));
        }
        if !linear_num_value_heads.is_multiple_of(linear_num_key_heads) {
            return Err(ExtRuntimeError::Validation(
                "linear_num_value_heads must be divisible by linear_num_key_heads".into(),
            ));
        }
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(ExtRuntimeError::Validation(
                "num_attention_heads must be divisible by num_key_value_heads".into(),
            ));
        }
        if num_experts_per_tok > num_experts {
            return Err(ExtRuntimeError::Validation(format!(
                "num_experts_per_tok {num_experts_per_tok} exceeds num_experts {num_experts}"
            )));
        }
        if !ple_layer_ids.is_empty()
            && (ple_embed_dim == 0
                || ple_conv_kernel_size == 0
                || ple_conv_dilation == 0
                || ngram_size < 2
                || heads_per_ngram == 0)
        {
            return Err(ExtRuntimeError::Validation(
                "Qwen4-MoE: invalid PLE configuration (requires ngram_size >= 2 and positive dims)"
                    .into(),
            ));
        }

        let gdn_key_dim = checked_dimension(
            linear_num_key_heads.checked_mul(linear_key_head_dim),
            "GDN key dimension",
        )?;
        let gdn_val_dim = checked_dimension(
            linear_num_value_heads.checked_mul(linear_value_head_dim),
            "GDN value dimension",
        )?;
        let gdn_conv_dim = checked_dimension(
            gdn_key_dim
                .checked_mul(2)
                .and_then(|n| n.checked_add(gdn_val_dim)),
            "GDN conv dimension",
        )?;
        let gdn_in_proj_dim = checked_dimension(
            gdn_conv_dim.checked_add(gdn_val_dim),
            "GDN fused in_proj dimension",
        )?;

        let q_dim = checked_dimension(num_attention_heads.checked_mul(head_dim), "Q dimension")?;
        let q_proj_out_dim = checked_dimension(
            q_dim.checked_mul(if attn_output_gate { 2 } else { 1 }),
            "Q projection dimension",
        )?;
        let kv_dim = checked_dimension(num_key_value_heads.checked_mul(head_dim), "KV dimension")?;
        let qkv_proj_dim = checked_dimension(
            kv_dim
                .checked_mul(2)
                .and_then(|n| q_proj_out_dim.checked_add(n)),
            "QKV projection dimension",
        )?;
        let rotary_dim =
            ((head_dim as f64 * partial_rotary_factor).round() as usize & !1).min(head_dim);

        let bos_token_id = v
            .get("bos_token_id")
            .or_else(|| top.get("bos_token_id"))
            .and_then(Value::as_u64)
            .map(|x| x as u32)
            .or(arch.bos_token_id);

        let mut eos_token_ids = Vec::new();
        let mut push_eos = |id: u32| {
            if !eos_token_ids.contains(&id) {
                eos_token_ids.push(id);
            }
        };
        for &id in &arch.eos_token_ids {
            push_eos(id);
        }
        if let Some(eos) = v
            .get("eos_token_id")
            .or_else(|| top.get("eos_token_id"))
            .or_else(|| v.get("eos_token_ids"))
        {
            match eos {
                Value::Number(n) => {
                    if let Some(u) = n.as_u64() {
                        push_eos(u as u32);
                    }
                }
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(u) = item.as_u64() {
                            push_eos(u as u32);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(tok) = tokenizer {
            for stop in ["<|im_end|>", "<|endoftext|>"] {
                if let Some(id) = tok.token_id(stop) {
                    push_eos(id);
                }
            }
        }

        let model_name = arch
            .model_name
            .clone()
            .or_else(|| {
                top.get("_name_or_path")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| {
                if uses_hc {
                    "qwen4-moe".to_string()
                } else {
                    "qwen35-moe".to_string()
                }
            });

        Ok(Self {
            arch_family: arch.family,
            model_name,
            hidden_size,
            num_hidden_layers,
            vocab_size,
            rms_norm_eps,
            layer_types,
            hc_count,
            hc_lowrank,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            output_gate_type,
            gdn_key_dim,
            gdn_val_dim,
            gdn_conv_dim,
            gdn_in_proj_dim,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            attn_output_gate,
            partial_rotary_factor,
            rope_theta,
            q_dim,
            q_proj_out_dim,
            kv_dim,
            qkv_proj_dim,
            rotary_dim,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            routing,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ple_conv_dilation,
            ngram_size,
            heads_per_ngram,
            bos_token_id,
            eos_token_ids,
        })
    }
}

// ============================================================================
// Host-Side Entry Tracking & Pre-Load Validation
// ============================================================================

/// Pack entries consumed by the host-side load plan; rejects any unexpected entries before any
/// device memory is allocated.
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

    fn tensor_meta(&mut self, name: &str, expected_len: usize) -> Result<&'a BundleEntryMeta> {
        let entry = self.mark(name)?;
        if entry.kind != EntryKind::HostTensor {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: expected a host tensor, got {:?}",
                entry.kind
            )));
        }
        if !entry.shape.is_empty() {
            let elems = entry
                .shape
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d));
            if elems != Some(expected_len as u64) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{name}: tensor shape {:?} ({elems:?} elements), expected {expected_len}",
                    entry.shape
                )));
            }
        }
        Ok(entry)
    }

    fn read_tensor(&mut self, name: &str, expected_len: usize) -> Result<Vec<f32>> {
        self.tensor_meta(name, expected_len)?;
        let data = read_host_f32(self.reader, name)?;
        validate_length(name, "element", data.len(), expected_len)?;
        Ok(data)
    }

    fn read_optional_tensor(
        &mut self,
        name: &str,
        expected_len: usize,
    ) -> Result<Option<Vec<f32>>> {
        if self.reader.manifest().find_entry(name).is_some() {
            self.read_tensor(name, expected_len).map(Some)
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
// Host Matrix (Q8 per-row or FP32) + mHC + Host PLE + Partial RoPE
// ============================================================================

enum HostMatrix {
    Q8 {
        data: Vec<i8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    Fp32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl HostMatrix {
    fn read_range(&self) -> ReadRange<'_> {
        match self {
            Self::Q8 { data, .. } => ReadRange::Q8(data),
            Self::Fp32 { data, .. } => ReadRange::F32(data),
        }
    }

    fn load(entries: &mut PackEntries<'_>, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let expected = checked_dimension(rows.checked_mul(cols), name)?;
        let entry = entries.tensor_meta(name, expected)?;
        if entry.shape.len() == 2 && entry.shape != [rows as u64, cols as u64] {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: tensor shape {:?}, expected [{rows}, {cols}]",
                entry.shape
            )));
        }
        if entry.dtype == Some(HostTensorDtype::Q8) {
            let raw = entries.reader.read_entry(name)?;
            validate_length(name, "Q8 byte", raw.len(), expected)?;
            let data: Vec<i8> = raw.into_iter().map(|b| b as i8).collect();
            let scales_name = format!("{name}_scales");
            let scales = entries.read_tensor(&scales_name, rows)?;
            Ok(Self::Q8 {
                data,
                scales,
                rows,
                cols,
            })
        } else {
            let data = read_host_f32(entries.reader, name)?;
            validate_length(name, "element", data.len(), expected)?;
            Ok(Self::Fp32 { data, rows, cols })
        }
    }

    fn matvec_into(&self, x: &[f32], dst: &mut [f32]) {
        match self {
            Self::Q8 {
                data,
                scales,
                rows,
                cols,
            } => crate::host_simd::matvec_q8_f32_into(data, scales, *cols, x, &mut dst[..*rows]),
            Self::Fp32 { data, rows, cols } => {
                crate::host_simd::matvec_f32_into(data, *cols, x, &mut dst[..*rows]);
            }
        }
    }

    #[cfg(test)]
    fn matvec_into_with_threads(&self, x: &[f32], dst: &mut [f32], max_threads: usize) {
        match self {
            Self::Q8 {
                data,
                scales,
                rows,
                cols,
            } => crate::host_simd::matvec_q8_f32_into_with_threads(
                data,
                scales,
                *cols,
                x,
                &mut dst[..*rows],
                max_threads,
            ),
            Self::Fp32 { data, rows, cols } => {
                crate::host_simd::matvec_f32_into_with_threads(
                    data,
                    *cols,
                    x,
                    &mut dst[..*rows],
                    max_threads,
                );
            }
        }
    }
}

struct Qwen4HcBlock {
    norm_gamma: Vec<f32>,           // [hc * H], pre-baked (1 + w)
    w_down: HostMatrix,             // [lowrank, hc * H]
    w_up: HostMatrix,               // [hc * H, lowrank]
    block_inject: Option<Vec<f32>>, // [hc, hc * H]
}

impl Qwen4HcBlock {
    fn read_ranges(&self) -> [ReadRange<'_>; 2] {
        [self.w_down.read_range(), self.w_up.read_range()]
    }

    fn load(
        entries: &mut PackEntries<'_>,
        prefix: &str,
        hc: usize,
        h: usize,
        lowrank: usize,
        with_inject: bool,
    ) -> Result<Self> {
        let hc_h = checked_dimension(hc.checked_mul(h), "mHC hc*H")?;
        let norm_gamma = entries.read_tensor(&format!("{prefix}_norm"), hc_h)?;
        let w_down = HostMatrix::load(entries, &format!("{prefix}_w_down"), lowrank, hc_h)?;
        let w_up = HostMatrix::load(entries, &format!("{prefix}_w_up"), hc_h, lowrank)?;
        let block_inject = if with_inject {
            let inj_len = checked_dimension(hc.checked_mul(hc_h), "mHC block_inject")?;
            Some(entries.read_tensor(&format!("{prefix}_block_inject"), inj_len)?)
        } else {
            None
        };
        Ok(Self {
            norm_gamma,
            w_down,
            w_up,
            block_inject,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn route_into(
        &self,
        hyper: &[f32],
        hc: usize,
        h: usize,
        lowrank: usize,
        eps: f32,
        normed_buf: &mut [f32],
        lr_buf: &mut [f32],
        up_buf: &mut [f32],
        tmp_buf: &mut [f32],
        mixed_out: &mut [f32],
        inject_out: Option<&mut [f32]>,
    ) {
        let hc_h = hc * h;
        for c in 0..hc {
            let lo = c * h;
            let hi = lo + h;
            rms_norm_into(
                &hyper[lo..hi],
                &self.norm_gamma[lo..hi],
                eps,
                &mut normed_buf[lo..hi],
            );
        }
        self.w_down
            .matvec_into(&normed_buf[..hc_h], &mut lr_buf[..lowrank]);
        let inv_hc = (hc as f32).recip();
        crate::host_simd::scale_inplace(&mut lr_buf[..lowrank], inv_hc);
        crate::host_simd::silu_inplace(&mut lr_buf[..lowrank]);
        self.w_up
            .matvec_into(&lr_buf[..lowrank], &mut up_buf[..hc_h]);

        mixed_out[..h].fill(0.0);
        for c in 0..hc {
            let base = c * h;
            tmp_buf[..h].copy_from_slice(&normed_buf[base..base + h]);
            crate::host_simd::mul_sigmoid_inplace(&mut tmp_buf[..h], &up_buf[base..base + h]);
            crate::host_simd::add_inplace(&mut mixed_out[..h], &tmp_buf[..h]);
        }
        crate::host_simd::scale_inplace(&mut mixed_out[..h], inv_hc);

        if let Some(inj_dst) = inject_out {
            self.compute_inject_into(&normed_buf[..hc_h], hc, inj_dst);
        }
    }

    /// Compute the per-stream `block_inject` gates from `normed_buf[..hc * H]`. Can be run while
    /// the branch's first NPU projection is in flight because `normed_buf` is already populated.
    fn compute_inject_into(&self, normed_buf: &[f32], hc: usize, inj_dst: &mut [f32]) {
        let Some(w_inj) = &self.block_inject else {
            return;
        };
        let hc_h = normed_buf.len();
        let inv_hc = (hc as f32).recip();
        let mut c = 0usize;
        while c + 4 <= hc {
            let base = c * hc_h;
            let dots = crate::host_simd::dot4_f32(
                normed_buf,
                &w_inj[base..base + hc_h],
                &w_inj[base + hc_h..base + 2 * hc_h],
                &w_inj[base + 2 * hc_h..base + 3 * hc_h],
                &w_inj[base + 3 * hc_h..base + 4 * hc_h],
            );
            for (dst_c, d) in inj_dst[c..c + 4].iter_mut().zip(dots) {
                *dst_c = 2.0 * sigmoid_f32(d * inv_hc);
            }
            c += 4;
        }
        while c < hc {
            let row = &w_inj[c * hc_h..(c + 1) * hc_h];
            let dot = crate::host_simd::dot_f32(normed_buf, row);
            inj_dst[c] = 2.0 * sigmoid_f32(dot * inv_hc);
            c += 1;
        }
    }

    #[inline]
    fn inject_inplace(hyper: &mut [f32], branch_out: &[f32], inject: &[f32], hc: usize, h: usize) {
        for (c, &g) in inject.iter().take(hc).enumerate() {
            let base = c * h;
            for (dst, &b) in hyper[base..base + h].iter_mut().zip(&branch_out[..h]) {
                *dst += g * b;
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Qwen4PleMeta {
    #[serde(default = "ple_meta_version")]
    version: u32,
    layer_multipliers: Vec<i64>,
    ngram_heads_vocab_sizes: Vec<i64>,
    ngram_heads_offsets: Vec<i64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    ple_embed_dim: usize,
    row_dim: usize,
    conv_kernel_size: usize,
    conv_dilation: usize,
    total_rows: u64,
    embedded_table: bool,
    /// Bits per table value; packs from before the INT4 table leave it out and use INT2.
    #[serde(default = "ple_table_bits")]
    table_bits: u8,
}

fn ple_meta_version() -> u32 {
    1
}

fn ple_table_bits() -> u8 {
    2
}

enum PleTableBacking {
    Embedded(Vec<u8>),
    Mmap(Mmap),
}

impl PleTableBacking {
    fn open_file(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: The PLE sidecar file is opened read-only and the Mmap lives for the lifetime of Self.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self::Mmap(mmap))
    }

    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Embedded(v) => v,
            Self::Mmap(m) => m,
        }
    }
}

struct Qwen4PleBlock {
    state_idx: usize,
    meta: Qwen4PleMeta,
    table: PleTableBacking,
    table_data_offset: usize,
    row_bytes: usize,
    key_proj: HostMatrix,   // [hc*H, ple_embed_dim]
    value_proj: HostMatrix, // [H, ple_embed_dim]
    gamma_key: Vec<f32>,    // [hc*H], pre-baked 1+w
    gamma_query: Vec<f32>,  // [hc*H], pre-baked 1+w
    gamma_conv: Vec<f32>,   // [hc*H], pre-baked 1+w
    conv1d_w: Vec<f32>,     // [hc*H, conv_k]
}

struct Qwen4PleState {
    eos_token_id: usize,
    prev_context: Vec<i64>, // [ngram_size - 1]
    conv_ring: Vec<f32>,    // [state_len * hc * H], oldest first
}

impl Qwen4PleState {
    fn new(
        ngram_size: usize,
        conv_kernel_size: usize,
        conv_dilation: usize,
        hc_h: usize,
        eos_token_id: usize,
    ) -> Result<Self> {
        let state_len = conv_kernel_size
            .saturating_sub(1)
            .checked_mul(conv_dilation)
            .ok_or_else(|| ExtRuntimeError::Validation("PLE conv_ring length overflows".into()))?;
        let ring_len = checked_dimension(state_len.checked_mul(hc_h), "PLE conv_ring")?;
        Ok(Self {
            eos_token_id,
            prev_context: vec![eos_token_id as i64; ngram_size.saturating_sub(1)],
            conv_ring: zeroed_f32(ring_len, "PLE conv_ring")?,
        })
    }

    fn reset(&mut self) {
        self.prev_context.fill(self.eos_token_id as i64);
        self.conv_ring.fill(0.0);
    }
}

impl Qwen4PleBlock {
    fn load(
        entries: &mut PackEntries<'_>,
        cfg: &Qwen4MoEPackConfig,
        l: usize,
        state_idx: usize,
        hc_h: usize,
        ple_file: Option<&Path>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let prefix = format!("layer_{l:02}_ple");
        let meta_name = format!("{prefix}_meta.json");
        entries.mark(&meta_name)?;
        let meta_raw = entries.reader.read_entry(&meta_name)?;
        let meta: Qwen4PleMeta = serde_json::from_slice(&meta_raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("parsing {meta_name}: {e}")))?;

        if meta.version != 1 || !matches!(meta.table_bits, 2 | 4) {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: unsupported version {} or table_bits {}",
                meta.version, meta.table_bits
            )));
        }
        if meta.ngram_size < 2 || meta.heads_per_ngram == 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: ngram_size {} must be >= 2 and heads_per_ngram {} must be positive",
                meta.ngram_size, meta.heads_per_ngram
            )));
        }
        if meta.conv_kernel_size == 0 || meta.conv_dilation == 0 {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: conv_kernel_size {} and conv_dilation {} must be positive",
                meta.conv_kernel_size, meta.conv_dilation
            )));
        }
        if meta.ngram_size != cfg.ngram_size
            || meta.heads_per_ngram != cfg.heads_per_ngram
            || meta.ple_embed_dim != cfg.ple_embed_dim
            || meta.conv_kernel_size != cfg.ple_conv_kernel_size
            || meta.conv_dilation != cfg.ple_conv_dilation
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: PLE parameters (ngram_size={}, heads_per_ngram={}, ple_embed_dim={}, conv_kernel_size={}, conv_dilation={}) do not match the model config",
                meta.ngram_size,
                meta.heads_per_ngram,
                meta.ple_embed_dim,
                meta.conv_kernel_size,
                meta.conv_dilation
            )));
        }
        let n_heads = checked_dimension(
            (meta.ngram_size - 1).checked_mul(meta.heads_per_ngram),
            "PLE n_heads",
        )?;
        if meta.row_dim == 0 || !meta.row_dim.is_multiple_of(PLE_INT2_BLOCK) {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: invalid PLE row_dim {}",
                meta.row_dim
            )));
        }
        let expected_embed = checked_dimension(n_heads.checked_mul(meta.row_dim), "PLE embed_dim")?;
        if meta.ple_embed_dim != expected_embed {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: ple_embed_dim {} != n_heads({n_heads}) * row_dim({})",
                meta.ple_embed_dim, meta.row_dim
            )));
        }
        validate_length(
            "ple.layer_multipliers",
            "entry",
            meta.layer_multipliers.len(),
            meta.ngram_size,
        )?;
        validate_length(
            "ple.ngram_heads_vocab_sizes",
            "entry",
            meta.ngram_heads_vocab_sizes.len(),
            n_heads,
        )?;
        validate_length(
            "ple.ngram_heads_offsets",
            "entry",
            meta.ngram_heads_offsets.len(),
            n_heads,
        )?;
        for (hi, (&vs, &off)) in meta
            .ngram_heads_vocab_sizes
            .iter()
            .zip(&meta.ngram_heads_offsets)
            .enumerate()
        {
            if vs <= 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{meta_name}: ngram_heads_vocab_sizes[{hi}]={vs} must be positive"
                )));
            }
            if off < 0 {
                return Err(ExtRuntimeError::Validation(format!(
                    "{meta_name}: ngram_heads_offsets[{hi}]={off} must be non-negative"
                )));
            }
            let end = (off as u64).checked_add(vs as u64);
            if end.is_none_or(|e| e > meta.total_rows) {
                return Err(ExtRuntimeError::Validation(format!(
                    "{meta_name}: head {hi} range [{off}, {off}+{vs}) exceeds total_rows {}",
                    meta.total_rows
                )));
            }
        }

        let bits = meta.table_bits;
        let embedded_name = format!("{prefix}_ngram_int{bits}");
        let has_embedded = entries
            .reader
            .manifest()
            .find_entry(&embedded_name)
            .is_some();
        if meta.embedded_table != has_embedded {
            return Err(ExtRuntimeError::Validation(format!(
                "{meta_name}: embedded_table is {}, but entry '{embedded_name}' is {}",
                meta.embedded_table,
                if has_embedded { "present" } else { "missing" }
            )));
        }
        if has_embedded {
            entries.mark(&embedded_name)?;
        }
        let table = if let Some(path) = ple_file {
            PleTableBacking::open_file(path)?
        } else if has_embedded {
            PleTableBacking::Embedded(entries.reader.read_entry(&embedded_name)?)
        } else {
            return Err(ExtRuntimeError::Validation(format!(
                "layer {l} PLE table is external (not embedded in pack); pass `--ple-file <path>`"
            )));
        };

        let row_bytes = if bits == 4 {
            ple_int4_row_bytes(meta.row_dim)
        } else {
            ple_int2_row_bytes(meta.row_dim)
        };
        let total_rows = usize::try_from(meta.total_rows)
            .map_err(|_| ExtRuntimeError::Validation("PLE total_rows overflows usize".into()))?;
        let data_bytes = total_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| ExtRuntimeError::Validation("PLE table size overflow".into()))?;
        let raw = table.as_slice();
        let expected_magic = if bits == 4 {
            PLE_INT4_SIDECAR_MAGIC
        } else {
            PLE_INT2_SIDECAR_MAGIC
        };
        let is_headerless_int2 = bits == 2 && raw.len() == data_bytes && !raw.starts_with(b"Q4PLE");
        let table_data_offset = if is_headerless_int2 {
            0
        } else {
            if raw.len() < PLE_INT2_SIDECAR_HEADER_BYTES {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE INT{bits} table too short: got {} B, shorter than {PLE_INT2_SIDECAR_HEADER_BYTES}-byte header",
                    raw.len()
                )));
            }
            if !raw.starts_with(&expected_magic) {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE table has wrong magic (not the INT{bits} table this pack needs; expected {:?})",
                    std::str::from_utf8(&expected_magic).unwrap_or("?")
                )));
            }
            let hdr_version = u32::from_le_bytes(raw[8..12].try_into().expect("4B"));
            if hdr_version != 1 {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE sidecar version {hdr_version} is not supported (expected 1)"
                )));
            }
            let hdr_dim = u32::from_le_bytes(raw[12..16].try_into().expect("4B")) as usize;
            let hdr_rows = u64::from_le_bytes(raw[16..24].try_into().expect("8B"));
            let hdr_row_bytes = u32::from_le_bytes(raw[24..28].try_into().expect("4B")) as usize;
            if hdr_dim != meta.row_dim {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE sidecar row_dim {hdr_dim} != pack meta row_dim {}",
                    meta.row_dim
                )));
            }
            if hdr_row_bytes != row_bytes {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE sidecar row_bytes {hdr_row_bytes} != expected {row_bytes}"
                )));
            }
            if hdr_rows != meta.total_rows {
                return Err(ExtRuntimeError::Validation(format!(
                    "PLE sidecar total_rows {hdr_rows} != pack meta total_rows {}",
                    meta.total_rows
                )));
            }
            PLE_INT2_SIDECAR_HEADER_BYTES
        };
        let min_bytes = data_bytes
            .checked_add(table_data_offset)
            .ok_or_else(|| ExtRuntimeError::Validation("PLE table size overflow".into()))?;
        if raw.len() < min_bytes {
            return Err(ExtRuntimeError::Validation(format!(
                "PLE INT{bits} table too short: got {} B, need at least {min_bytes} B",
                raw.len()
            )));
        }

        let key_proj = HostMatrix::load(
            entries,
            &format!("{prefix}_key_proj"),
            hc_h,
            meta.ple_embed_dim,
        )?;
        let value_proj = HostMatrix::load(
            entries,
            &format!("{prefix}_value_proj"),
            h,
            meta.ple_embed_dim,
        )?;
        let gamma_key = entries.read_tensor(&format!("{prefix}_norm_key"), hc_h)?;
        let gamma_query = entries.read_tensor(&format!("{prefix}_norm_query"), hc_h)?;
        let gamma_conv = entries.read_tensor(&format!("{prefix}_norm_conv"), hc_h)?;
        let conv_len =
            checked_dimension(hc_h.checked_mul(meta.conv_kernel_size), "PLE conv1d weight")?;
        let conv1d_w = entries.read_tensor(&format!("{prefix}_conv1d"), conv_len)?;

        Ok(Self {
            state_idx,
            meta,
            table,
            table_data_offset,
            row_bytes,
            key_proj,
            value_proj,
            gamma_key,
            gamma_query,
            gamma_conv,
            conv1d_w,
        })
    }

    /// Stage 1 (independent of `hyper`): peek n-gram rows, dequantize embeddings, and compute
    /// `key_proj`. Leaves `state.prev_context` untouched so an error in an earlier layer stays pure.
    fn prepare_key(
        &self,
        token_id: usize,
        state: &Qwen4PleState,
        row_ids_buf: &mut [usize],
        emb_buf: &mut [f32],
        key_buf: &mut [f32],
    ) -> Result<()> {
        let n_heads = self.meta.ngram_heads_vocab_sizes.len();
        let row_dim = self.meta.row_dim;
        let ped = self.meta.ple_embed_dim;

        qwen4_ngram_row_ids_peek(
            token_id,
            &state.prev_context,
            &self.meta.layer_multipliers,
            &self.meta.ngram_heads_vocab_sizes,
            &self.meta.ngram_heads_offsets,
            state.eos_token_id,
            self.meta.ngram_size,
            self.meta.heads_per_ngram,
            &mut row_ids_buf[..n_heads],
        );

        let tbl_bytes = &self.table.as_slice()[self.table_data_offset..];
        for (hi, &rid) in row_ids_buf[..n_heads].iter().enumerate() {
            let off = rid * self.row_bytes;
            let row = &tbl_bytes[off..off + self.row_bytes];
            let out = &mut emb_buf[hi * row_dim..(hi + 1) * row_dim];
            if self.meta.table_bits == 4 {
                dequant_ple_int4_b32_row(row, row_dim, out)?;
            } else {
                dequant_ple_int2_b32_sym_row(row, row_dim, out)?;
            }
        }

        self.key_proj.matvec_into(&emb_buf[..ped], key_buf);
        Ok(())
    }

    /// Stage 2 (independent of `hyper`): compute `value_proj` from the dequantized `emb_buf`.
    fn prepare_value(&self, emb_buf: &[f32], val_buf: &mut [f32]) {
        let ped = self.meta.ple_embed_dim;
        self.value_proj.matvec_into(&emb_buf[..ped], val_buf);
    }

    /// Stage 3 (depends on `hyper`): commit `prev_context`, apply signed-sqrt gate, dilated
    /// depthwise conv1d + SiLU, and add into `hyper`.
    #[allow(clippy::too_many_arguments)]
    fn apply_prepared_inplace(
        &self,
        token_id: usize,
        state: &mut Qwen4PleState,
        hyper: &mut [f32],
        hc: usize,
        h: usize,
        eps: f32,
        key_buf: &mut [f32],
        val_buf: &[f32],
        gated_buf: &mut [f32],
        gated_normed_buf: &mut [f32],
        kn_buf: &mut [f32],
        qn_buf: &mut [f32],
    ) {
        let hc_h = hc * h;
        qwen4_ngram_advance_context(token_id, &mut state.prev_context, self.meta.ngram_size);

        let inv_sqrt_h = (h as f32).sqrt().recip();
        for c in 0..hc {
            let lo = c * h;
            let hi = lo + h;
            rms_norm_into(
                &key_buf[lo..hi],
                &self.gamma_key[lo..hi],
                eps,
                &mut kn_buf[..h],
            );
            rms_norm_into(
                &hyper[lo..hi],
                &self.gamma_query[lo..hi],
                eps,
                &mut qn_buf[..h],
            );
            let dot = crate::host_simd::dot_f32(&kn_buf[..h], &qn_buf[..h]) * inv_sqrt_h;
            let sign = if dot > 0.0 {
                1.0f32
            } else if dot < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let sig_g = sigmoid_f32(sign * dot.abs().max(1e-6).sqrt());
            for (dst, &v) in gated_buf[lo..hi].iter_mut().zip(&val_buf[..h]) {
                *dst = sig_g * v;
            }
            rms_norm_into(
                &gated_buf[lo..hi],
                &self.gamma_conv[lo..hi],
                eps,
                &mut gated_normed_buf[lo..hi],
            );
        }

        let ck = self.meta.conv_kernel_size;
        let cd = self.meta.conv_dilation;
        let state_len = (ck - 1) * cd;
        // Reuse `key_buf[..hc_h]` for conv outputs so SiLU runs vectorized in place.
        for idx in 0..hc_h {
            let w_base = idx * ck;
            let mut acc = gated_normed_buf[idx] * self.conv1d_w[w_base + (ck - 1)];
            for tap in 0..(ck - 1) {
                let slot = tap * cd;
                acc += state.conv_ring[slot * hc_h + idx] * self.conv1d_w[w_base + tap];
            }
            key_buf[idx] = acc;
        }
        crate::host_simd::silu_inplace(&mut key_buf[..hc_h]);
        for ((dst, &g), &c) in hyper[..hc_h]
            .iter_mut()
            .zip(&gated_buf[..hc_h])
            .zip(&key_buf[..hc_h])
        {
            *dst += g + c;
        }
        if state_len > 1 {
            state.conv_ring.copy_within(hc_h.., 0);
        }
        if state_len > 0 {
            let last_off = (state_len - 1) * hc_h;
            state.conv_ring[last_off..last_off + hc_h].copy_from_slice(&gated_normed_buf[..hc_h]);
        }
    }
}

struct PartialRopeSimple {
    head_dim: usize,
    rot_half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl PartialRopeSimple {
    fn new(max_seq: usize, head_dim: usize, rotary_dim: usize, theta: f64) -> Result<Self> {
        let rot_half = rotary_dim / 2;
        let len = checked_dimension(max_seq.checked_mul(rot_half), "Qwen4 RoPE table")?;
        let mut cos = zeroed_f32(len, "Qwen4 RoPE cos")?;
        let mut sin = zeroed_f32(len, "Qwen4 RoPE sin")?;
        for i in 0..rot_half {
            let inv_freq = theta.powf(2.0 * (i as f64) / (rotary_dim as f64)).recip();
            for pos in 0..max_seq {
                let angle = (pos as f64) * inv_freq;
                cos[pos * rot_half + i] = angle.cos() as f32;
                sin[pos * rot_half + i] = angle.sin() as f32;
            }
        }
        Ok(Self {
            head_dim,
            rot_half,
            cos,
            sin,
        })
    }

    #[inline]
    fn apply_inplace(&self, x: &mut [f32], pos: usize) {
        if self.rot_half == 0 {
            return;
        }
        let half = self.rot_half;
        let cs = &self.cos[pos * half..(pos + 1) * half];
        let sn = &self.sin[pos * half..(pos + 1) * half];
        crate::host_simd::rope_apply_inplace(x, self.head_dim, half, half, cs, sn);
    }
}

// ============================================================================
// Host-Side Layer Plans (Checked Before Device Open)
// ============================================================================

enum AttnMixerPlan {
    Gdn {
        fused_in: bool,
        in_proj_a: Vec<f32>,
        in_proj_b: Vec<f32>,
        conv1d_w: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        gdn_norm: Vec<f32>,
        o_smooth_inv: Option<Vec<f32>>,
    },
    FullAttn {
        fused_qkv: bool,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        o_smooth_inv: Option<Vec<f32>>,
    },
}

enum ResidualPreNorm {
    Hc(Qwen4HcBlock),
    Plain(Vec<f32>),
}

enum FinalOutputNorm {
    Hc(Qwen4HcBlock),
    Plain(Vec<f32>),
}

struct LayerPlan {
    ple: Option<Qwen4PleBlock>,
    attn_norm: ResidualPreNorm,
    attn_mixer: AttnMixerPlan,
    mlp_norm: ResidualPreNorm,
    moe: Box<MoeLayerPlan>,
}

// ============================================================================
// Resident Layer Structures (GDN + FullAttn + MoE + mHC + Optional Host PLE)
// ============================================================================

enum GdnInProj {
    Fused(ShardedProj),
    Separate { qkv: ShardedProj, z: ShardedProj },
}

enum QkvProj {
    Fused(ShardedProj),
    Separate {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

impl Qwen4AttnMixer {
    fn has_batched_projections(&self) -> bool {
        let batched = |proj: &ShardedProj| proj.has_batched_variant_for(MOE_PREFILL_BLOCK_ROWS);
        match self {
            Self::Gdn {
                in_proj, out_proj, ..
            } => {
                batched(out_proj)
                    && match in_proj {
                        GdnInProj::Fused(p) => batched(p),
                        GdnInProj::Separate { qkv, z } => batched(qkv) && batched(z),
                    }
            }
            Self::FullAttn { qkv, o_proj, .. } => {
                batched(o_proj)
                    && match qkv {
                        QkvProj::Fused(p) => batched(p),
                        QkvProj::Separate { q, k, v } => batched(q) && batched(k) && batched(v),
                    }
            }
        }
    }
}

struct GdnRecurrent {
    conv_hist: Vec<f32>, // [(conv_k - 1) * conv_dim], oldest first
    state: Vec<f32>,     // [hv * dk * dv]
}

impl GdnRecurrent {
    fn new(cfg: &Qwen4MoEPackConfig) -> Result<Self> {
        let hist_len = checked_dimension(
            cfg.gdn_conv_dim
                .checked_mul(cfg.linear_conv_kernel_dim.saturating_sub(1)),
            "Qwen4 GDN conv_hist",
        )?;
        let state_len = checked_dimension(
            cfg.gdn_val_dim.checked_mul(cfg.linear_key_head_dim),
            "Qwen4 GDN state",
        )?;
        Ok(Self {
            conv_hist: zeroed_f32(hist_len, "Qwen4 GDN conv_hist")?,
            state: zeroed_f32(state_len, "Qwen4 GDN state")?,
        })
    }

    fn reset(&mut self) {
        self.conv_hist.fill(0.0);
        self.state.fill(0.0);
    }
}

enum Qwen4AttnMixer {
    Gdn {
        state_idx: usize,
        in_proj: GdnInProj,
        in_proj_a: Vec<f32>,
        in_proj_b: Vec<f32>,
        conv1d_w: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        gdn_norm: Vec<f32>,
        out_proj: ShardedProj,
        o_smooth_inv: Option<Vec<f32>>,
    },
    FullAttn {
        kv_idx: usize,
        qkv: QkvProj,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
        o_proj: ShardedProj,
        o_smooth_inv: Option<Vec<f32>>,
    },
}

struct Qwen4MoELayer {
    ple: Option<Qwen4PleBlock>,
    attn_norm: ResidualPreNorm,
    attn_mixer: Qwen4AttnMixer,
    mlp_norm: ResidualPreNorm,
    moe: Box<MoeLayerDispatch>,
}

struct Qwen4MoEScratch {
    hyper: Vec<f32>,     // [hc * H]
    hc_normed: Vec<f32>, // [hc * H]
    hc_lr: Vec<f32>,     // [hc_lowrank]
    hc_up: Vec<f32>,     // [hc * H]
    hc_inject: Vec<f32>, // [hc]
    xn_raw: Vec<f32>,    // [H]
    xn_rot: Vec<f32>,    // [H]
    // PLE scratch
    ple_row_ids: Vec<usize>,
    ple_emb: Vec<f32>,
    ple_key: Vec<f32>,
    ple_val: Vec<f32>,
    ple_gated: Vec<f32>,
    ple_gated_normed: Vec<f32>,
    ple_kn: Vec<f32>,
    ple_qn: Vec<f32>,
    // GDN scratch
    gdn_in_buf: Vec<f32>,
    gdn_mixed_buf: Vec<f32>,
    gdn_core_buf: Vec<f32>,
    gdn_a_buf: Vec<f32>,
    gdn_b_buf: Vec<f32>,
    // Full Attn scratch
    qkv_buf: Vec<f32>,
    q_split: Vec<f32>,
    q_gate: Vec<f32>,
    attn_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    // Branch outputs + MoE + logits
    branch_out: Vec<f32>,
    moe: MoeScratch,
    logits: Vec<f32>,
}

/// Multi-core `.n40pack` runner for `Qwen4MoE` and `Qwen35MoE`.
pub struct Qwen4MoEPackRunner {
    pub(crate) chat_template: PackChatTemplate,
    cfg: Qwen4MoEPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn Npu40Device>>,
    io: Option<SharedIoArena>,
    expert_pool: Option<ExpertStreamPool>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<Qwen4MoELayer>,
    ple_states: Vec<Qwen4PleState>,
    gdn_states: Vec<GdnRecurrent>,
    read_ahead: bool,
    kv_caches: Vec<FlatKvCache>,
    rope: PartialRopeSimple,
    final_norm: FinalOutputNorm,
    lm_head: ShardedProj,
    scratch: Qwen4MoEScratch,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
    prefill_rows: usize,
}

impl Drop for Qwen4MoEPackRunner {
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

impl Qwen4MoEPackRunner {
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
                "max_seq_len must be positive".into(),
            ));
        }
        let t_load = Instant::now();
        reader.require_npu40_target()?;
        let arch = reader
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("n40pack missing xylo_arch".into()))?;
        if !matches!(arch.family, ArchFamily::Qwen4MoE | ArchFamily::Qwen35MoE) {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Qwen4MoE or ArchFamily::Qwen35MoE in {}, got {:?}",
                pack_path.display(),
                arch.family
            )));
        }
        if arch.family == ArchFamily::Qwen35MoE && opts.ple_file.is_some() {
            return Err(ExtRuntimeError::Validation(
                "Qwen35MoE does not use Host PLE; remove --ple-file".into(),
            ));
        }

        let tokenizer = if reader.manifest().find_entry("tokenizer.json").is_some() {
            let tok_raw = reader.read_entry("tokenizer.json")?;
            Some(
                SimpleTokenizer::from_hf_bytes(&tok_raw)
                    .map_err(|e| ExtRuntimeError::Validation(format!("tokenizer.json: {e}")))?,
            )
        } else {
            None
        };

        let mut cfg = Qwen4MoEPackConfig::from_pack(reader, arch, tokenizer.as_ref())?;
        if cfg.num_hidden_layers > reader.manifest().entries.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "num_hidden_layers {} exceeds the pack's {} entries",
                cfg.num_hidden_layers,
                reader.manifest().entries.len()
            )));
        }
        extend_generation_eos(reader, &mut cfg.eos_token_ids)?;
        let chat_template = ChatTemplate::for_pack(reader);
        let (max_in, max_out) = cfg.arena_requirements(reader)?;

        let h = cfg.hidden_size;
        let hc = cfg.hc_count;
        let lr = cfg.hc_lowrank;
        let hc_h = checked_dimension(hc.checked_mul(h), "Qwen4 hc*H")?;
        let hv = cfg.linear_num_value_heads;
        let dv = cfg.linear_value_head_dim;
        let ck = cfg.linear_conv_kernel_dim;
        let gdn_conv = cfg.gdn_conv_dim;
        let gdn_val = cfg.gdn_val_dim;
        let q_dim = cfg.q_dim;
        let q_out = cfg.q_proj_out_dim;
        let kv_dim = cfg.kv_dim;
        let moe_dims = cfg.moe_dims();

        // Phase 1: complete host-side validation before calling `prepare` or opening any device.
        let mut entries = PackEntries {
            reader,
            used: BTreeSet::new(),
        };
        if reader.manifest().find_entry("hadamard_max_block").is_some() {
            entries.tensor_meta("hadamard_max_block", 1)?;
        }
        let hadamard_blk = parse_hadamard_max_block(reader)?;
        let embed_len = checked_dimension(cfg.vocab_size.checked_mul(h), "embed_tokens")?;
        let embed_meta = entries.tensor_meta("embed_tokens", embed_len)?;
        if matches!(
            embed_meta.dtype,
            Some(HostTensorDtype::Q8 | HostTensorDtype::Q4)
        ) {
            entries.tensor_meta("embed_tokens_scales", cfg.vocab_size)?;
        }
        let embed_tokens = read_host_table(
            reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            cfg.vocab_size,
        )?;
        let uses_hc = cfg.uses_hyper_connections();
        let final_norm = if uses_hc {
            FinalOutputNorm::Hc(Qwen4HcBlock::load(
                &mut entries,
                "final_hc_mixer",
                hc,
                h,
                lr,
                false,
            )?)
        } else {
            FinalOutputNorm::Plain(entries.read_tensor("final_norm", h)?)
        };
        entries.projection("lm_head", h, cfg.vocab_size)?;

        let mut plans = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ple_states = Vec::new();
        let mut max_ple_heads = 0usize;
        let mut max_ple_embed = 0usize;

        for l in 0..cfg.num_hidden_layers {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");

            // Optional Host PLE at start of layer (e.g., layer 1 for ple_layer_ids = [2]).
            let ple_meta_name = name("ple_meta.json");
            let has_ple_meta = reader.manifest().find_entry(&ple_meta_name).is_some();
            let expect_ple = cfg.ple_layer_ids.contains(&(l + 1));
            if expect_ple && !has_ple_meta {
                return Err(ExtRuntimeError::EntryNotFound(ple_meta_name));
            }
            if !expect_ple && has_ple_meta {
                return Err(unused_entry(&ple_meta_name));
            }
            let ple = if has_ple_meta {
                let state_idx = ple_states.len();
                let block = Qwen4PleBlock::load(
                    &mut entries,
                    &cfg,
                    l,
                    state_idx,
                    hc_h,
                    opts.ple_file.as_deref(),
                )?;
                max_ple_heads = max_ple_heads.max(block.meta.ngram_heads_vocab_sizes.len());
                max_ple_embed = max_ple_embed.max(block.meta.ple_embed_dim);
                ple_states.push(Qwen4PleState::new(
                    block.meta.ngram_size,
                    block.meta.conv_kernel_size,
                    block.meta.conv_dilation,
                    hc_h,
                    cfg.eos_token_id_for_ple(),
                )?);
                Some(block)
            } else {
                None
            };

            let attn_norm = if uses_hc {
                ResidualPreNorm::Hc(Qwen4HcBlock::load(
                    &mut entries,
                    &name("attn_hc"),
                    hc,
                    h,
                    lr,
                    true,
                )?)
            } else {
                ResidualPreNorm::Plain(entries.read_tensor(&name("input_layernorm"), h)?)
            };
            let attn_mixer = if cfg.is_linear_attn_layer(l) {
                let fused_in = has_proj_entry(reader, &name("gdn_in_proj"));
                if fused_in {
                    entries.projection(&name("gdn_in_proj"), h, cfg.gdn_in_proj_dim)?;
                } else {
                    entries.projection(&name("gdn_qkv_proj"), h, gdn_conv)?;
                    entries.projection(&name("gdn_z_proj"), h, gdn_val)?;
                }
                let ab_len = checked_dimension(hv.checked_mul(h), "GDN in_proj_a/b")?;
                let conv_w_len = checked_dimension(gdn_conv.checked_mul(ck), "GDN conv1d")?;
                let in_proj_a = entries.read_tensor(&name("gdn_in_proj_a"), ab_len)?;
                let in_proj_b = entries.read_tensor(&name("gdn_in_proj_b"), ab_len)?;
                let conv1d_w = entries.read_tensor(&name("gdn_conv1d"), conv_w_len)?;
                let a_log = entries.read_tensor(&name("gdn_a_log"), hv)?;
                let dt_bias = entries.read_tensor(&name("gdn_dt_bias"), hv)?;
                let gdn_norm = entries.read_tensor(&name("gdn_norm"), dv)?;
                entries.projection(&name("gdn_out_proj"), gdn_val, h)?;
                let o_smooth_inv =
                    entries.read_optional_tensor(&name("gdn_out_in_smooth_inv"), gdn_val)?;
                AttnMixerPlan::Gdn {
                    fused_in,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    gdn_norm,
                    o_smooth_inv,
                }
            } else {
                let fused_qkv = has_proj_entry(reader, &name("qkv_proj"));
                if fused_qkv {
                    entries.projection(&name("qkv_proj"), h, cfg.qkv_proj_dim)?;
                } else {
                    entries.projection(&name("q_proj"), h, q_out)?;
                    entries.projection(&name("k_proj"), h, kv_dim)?;
                    entries.projection(&name("v_proj"), h, kv_dim)?;
                }
                let q_norm = entries.read_optional_tensor(&name("q_norm"), cfg.head_dim)?;
                let k_norm = entries.read_optional_tensor(&name("k_norm"), cfg.head_dim)?;
                entries.projection(&name("o_proj"), q_dim, h)?;
                let o_smooth_inv = entries.read_optional_tensor(&name("o_in_smooth_inv"), q_dim)?;
                AttnMixerPlan::FullAttn {
                    fused_qkv,
                    q_norm,
                    k_norm,
                    o_smooth_inv,
                }
            };

            let mlp_norm = if uses_hc {
                ResidualPreNorm::Hc(Qwen4HcBlock::load(
                    &mut entries,
                    &name("mlp_hc"),
                    hc,
                    h,
                    lr,
                    true,
                )?)
            } else {
                ResidualPreNorm::Plain(entries.read_tensor(&name("post_attention_layernorm"), h)?)
            };
            let moe_plan =
                MoeLayerPlan::read_softmax_gated(reader, l, moe_dims, &mut entries.used)?;
            let (scale, normalize) = moe_plan.routing();
            if cfg.routing.0.is_some_and(|s| s != scale)
                || cfg.routing.1.is_some_and(|n| n != normalize)
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "{prefix}_moe_meta.json: routed_scaling_factor {scale} or norm_topk_prob {normalize} does not match the model config"
                )));
            }
            let (plan_in, plan_out) = moe_plan.max_io_bytes();
            if plan_in > max_in || plan_out > max_out {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer {l}: expert transfers of {plan_in} and {plan_out} B exceed the I/O buffers ({max_in} and {max_out} B)"
                )));
            }

            plans.push(LayerPlan {
                ple,
                attn_norm,
                attn_mixer,
                mlp_norm,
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
        let mut gdn_states = Vec::new();
        let mut kv_caches = Vec::new();

        for (l, plan) in plans.into_iter().enumerate() {
            let prefix = format!("layer_{l:02}");
            let name = |suffix: &str| format!("{prefix}_{suffix}");

            let attn_mixer = match plan.attn_mixer {
                AttnMixerPlan::Gdn {
                    fused_in,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    gdn_norm,
                    o_smooth_inv,
                } => {
                    let state_idx = gdn_states.len();
                    gdn_states.push(GdnRecurrent::new(&cfg)?);
                    let in_proj = if fused_in {
                        GdnInProj::Fused(load_proj(
                            &mut alloc,
                            &name("gdn_in_proj"),
                            h,
                            cfg.gdn_in_proj_dim,
                        )?)
                    } else {
                        GdnInProj::Separate {
                            qkv: load_proj(&mut alloc, &name("gdn_qkv_proj"), h, gdn_conv)?,
                            z: load_proj(&mut alloc, &name("gdn_z_proj"), h, gdn_val)?,
                        }
                    };
                    let out_proj = load_proj(&mut alloc, &name("gdn_out_proj"), gdn_val, h)?;
                    Qwen4AttnMixer::Gdn {
                        state_idx,
                        in_proj,
                        in_proj_a,
                        in_proj_b,
                        conv1d_w,
                        a_log,
                        dt_bias,
                        gdn_norm,
                        out_proj,
                        o_smooth_inv,
                    }
                }
                AttnMixerPlan::FullAttn {
                    fused_qkv,
                    q_norm,
                    k_norm,
                    o_smooth_inv,
                } => {
                    let kv_idx = kv_caches.len();
                    kv_caches.push(if opts.kv_compact {
                        FlatKvCache::new_compact(
                            opts.max_seq_len,
                            cfg.num_key_value_heads,
                            cfg.head_dim,
                        )?
                    } else {
                        FlatKvCache::new(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim)?
                    });
                    let qkv = if fused_qkv {
                        QkvProj::Fused(load_proj(
                            &mut alloc,
                            &name("qkv_proj"),
                            h,
                            cfg.qkv_proj_dim,
                        )?)
                    } else {
                        QkvProj::Separate {
                            q: load_proj(&mut alloc, &name("q_proj"), h, q_out)?,
                            k: load_proj(&mut alloc, &name("k_proj"), h, kv_dim)?,
                            v: load_proj(&mut alloc, &name("v_proj"), h, kv_dim)?,
                        }
                    };
                    let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
                    Qwen4AttnMixer::FullAttn {
                        kv_idx,
                        qkv,
                        q_norm,
                        k_norm,
                        o_proj,
                        o_smooth_inv,
                    }
                }
            };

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

            layers.push(Qwen4MoELayer {
                ple: plan.ple,
                attn_norm: plan.attn_norm,
                attn_mixer,
                mlp_norm: plan.mlp_norm,
                moe: Box::new(moe),
            });
        }

        if let (Some(bp), Some(pool)) = (active_budget.as_ref(), expert_pool.as_mut()) {
            let order = bp.prefill_order();
            pool.prefill_experts(&order, |layer_idx, eid| {
                layers[layer_idx].moe.host_expert_payload(eid)
            })?;
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.vocab_size)?;
        let mut prefill_rows = 1;
        if reader.has_required_feature(FEATURE_BATCHED_GEMM_V1)
            && reader.has_required_feature(FEATURE_VARIANT_IO_V1)
            && expert_pool.is_none()
            && layers.iter().all(|layer| {
                layer.attn_mixer.has_batched_projections()
                    && layer.moe.has_row_batches()
                    && layer.moe.has_shared_row_batch(MOE_PREFILL_BLOCK_ROWS)
            })
            && MoeLayerDispatch::place_row_batches(
                layers.iter_mut().map(|layer| layer.moe.as_mut()),
                dev.as_ref(),
                io.as_ref(),
                &mut alloc,
            )?
        {
            prefill_rows = MOE_PREFILL_BLOCK_ROWS;
            for layer in &mut layers {
                layer.moe.use_row_batches(true);
            }
        }
        MoeLayerDispatch::place_programs(
            layers.iter_mut().map(|layer| layer.moe.as_mut()),
            dev.as_ref(),
            &mut alloc,
            opts.verbose,
        )?;
        let rope = PartialRopeSimple::new(
            opts.max_seq_len,
            cfg.head_dim,
            cfg.rotary_dim,
            cfg.rope_theta,
        )?;

        let has_gdn = !gdn_states.is_empty();
        let has_attn = !kv_caches.is_empty();
        let has_ple = !ple_states.is_empty();

        let scratch = Qwen4MoEScratch {
            hyper: zeroed_f32(hc_h, "Qwen4 hyper")?,
            hc_normed: zeroed_f32(if uses_hc { hc_h } else { 0 }, "Qwen4 hc_normed")?,
            hc_lr: zeroed_f32(if uses_hc { lr } else { 0 }, "Qwen4 hc_lr")?,
            hc_up: zeroed_f32(if uses_hc { hc_h } else { 0 }, "Qwen4 hc_up")?,
            hc_inject: zeroed_f32(if uses_hc { hc } else { 0 }, "Qwen4 hc_inject")?,
            xn_raw: zeroed_f32(h, "Qwen4 xn_raw")?,
            xn_rot: zeroed_f32(h, "Qwen4 xn_rot")?,
            ple_row_ids: vec![0usize; max_ple_heads],
            ple_emb: zeroed_f32(max_ple_embed, "Qwen4 ple_emb")?,
            ple_key: zeroed_f32(if has_ple { hc_h } else { 0 }, "Qwen4 ple_key")?,
            ple_val: zeroed_f32(if has_ple { h } else { 0 }, "Qwen4 ple_val")?,
            ple_gated: zeroed_f32(if has_ple { hc_h } else { 0 }, "Qwen4 ple_gated")?,
            ple_gated_normed: zeroed_f32(if has_ple { hc_h } else { 0 }, "Qwen4 ple_gated_normed")?,
            ple_kn: zeroed_f32(if has_ple { h } else { 0 }, "Qwen4 ple_kn")?,
            ple_qn: zeroed_f32(if has_ple { h } else { 0 }, "Qwen4 ple_qn")?,
            gdn_in_buf: zeroed_f32(
                if has_gdn { cfg.gdn_in_proj_dim } else { 0 },
                "Qwen4 gdn_in_buf",
            )?,
            gdn_mixed_buf: zeroed_f32(if has_gdn { gdn_conv } else { 0 }, "Qwen4 gdn_mixed")?,
            gdn_core_buf: zeroed_f32(if has_gdn { gdn_val } else { 0 }, "Qwen4 gdn_core")?,
            gdn_a_buf: zeroed_f32(if has_gdn { hv } else { 0 }, "Qwen4 gdn_a")?,
            gdn_b_buf: zeroed_f32(if has_gdn { hv } else { 0 }, "Qwen4 gdn_b")?,
            qkv_buf: zeroed_f32(if has_attn { cfg.qkv_proj_dim } else { 0 }, "Qwen4 qkv_buf")?,
            q_split: zeroed_f32(if has_attn { q_dim } else { 0 }, "Qwen4 q_split")?,
            q_gate: zeroed_f32(
                if has_attn && cfg.attn_output_gate {
                    q_dim
                } else {
                    0
                },
                "Qwen4 q_gate",
            )?,
            attn_buf: zeroed_f32(if has_attn { q_dim } else { 0 }, "Qwen4 attn_buf")?,
            scores_buf: zeroed_f32(
                if has_attn { opts.max_seq_len } else { 0 },
                "Qwen4 scores_buf",
            )?,
            branch_out: zeroed_f32(h, "Qwen4 branch_out")?,
            moe: MoeScratch::new(moe_dims),
            logits: zeroed_f32(cfg.vocab_size, "Qwen4 logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} ({:?}, runtime=npu40-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                cfg.arch_family,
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
            hadamard_blk,
            layers,
            ple_states,
            gdn_states,
            read_ahead: std::env::var("NPU40_MOE_READ_AHEAD").as_deref() != Ok("0"),
            kv_caches,
            rope,
            final_norm,
            lm_head,
            scratch,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
            prefill_rows,
        })
    }

    pub fn arch_family(&self) -> ArchFamily {
        self.cfg.arch_family
    }

    pub fn config(&self) -> &Qwen4MoEPackConfig {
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

    /// The model's chat template for one user message.
    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        ChatTemplate::or_general(&self.chat_template, self.cfg.arch_family).render(
            user_prompt,
            thought_stub,
            None,
        )
    }

    /// Reset all recurrent Host PLE (n-gram context + 9-slot dilated conv ring) and GDN states.
    /// Full-attention `FlatKvCache` overwrites positions `0..seq_len` sequentially.
    pub fn reset(&mut self) {
        for st in &mut self.ple_states {
            st.reset();
        }
        for st in &mut self.gdn_states {
            st.reset();
        }
    }

    /// Alias for [`Self::reset`] matching sibling runners.
    pub fn reset_state(&mut self) {
        self.reset();
    }

    fn check_prompt_len(&self, len: usize) -> Result<()> {
        if len > self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "prompt length {len} exceeds max_seq_len {}",
                self.opts.max_seq_len
            )));
        }
        Ok(())
    }

    fn dispatch_totals(&self) -> crate::pack_llm::DispatchTotals {
        self.io
            .as_ref()
            .map(|io| io.counters().totals())
            .unwrap_or_default()
    }

    fn forward_to_final_xn<const TRACE: bool>(
        &mut self,
        token_id: usize,
        pos: usize,
        npu_ns: &mut u64,
        kv_compact: bool,
    ) -> Result<()> {
        if pos >= self.opts.max_seq_len {
            return Err(ExtRuntimeError::Validation(format!(
                "position {pos} exceeds max_seq_len {}",
                self.opts.max_seq_len
            )));
        }
        if token_id >= self.cfg.vocab_size {
            return Err(ExtRuntimeError::Validation(format!(
                "token_id {token_id} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let lr = self.cfg.hc_lowrank;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let hk = self.cfg.linear_num_key_heads;
        let hv = self.cfg.linear_num_value_heads;
        let dk = self.cfg.linear_key_head_dim;
        let dv = self.cfg.linear_value_head_dim;
        let conv_k = self.cfg.linear_conv_kernel_dim;
        let rep = hv / hk;
        let gdn_key_dim = self.cfg.gdn_key_dim;
        let gdn_conv = self.cfg.gdn_conv_dim;
        let gdn_val = self.cfg.gdn_val_dim;
        let gdn_in_dim = self.cfg.gdn_in_proj_dim;
        let use_sigmoid_gdn = self.cfg.uses_sigmoid_gdn_gate();
        let q_dim = self.cfg.q_dim;
        let q_out = self.cfg.q_proj_out_dim;
        let kv_dim = self.cfg.kv_dim;
        let qkv_proj_dim = self.cfg.qkv_proj_dim;
        let n_heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let attn_scale = (hd as f32).sqrt().recip();
        let attn_output_gate = self.cfg.attn_output_gate;

        let sc = &mut self.scratch;
        // Initialize 4-stream hyper state by replicating token embedding across all `hc` streams.
        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut sc.xn_raw[..h]);
        for c in 0..hc {
            sc.hyper[c * h..(c + 1) * h].copy_from_slice(&sc.xn_raw[..h]);
        }

        let read_ahead =
            self.read_ahead && self.io.as_ref().is_some_and(SharedIoArena::done_poll_on);
        let counters = self.io.as_ref().map(SharedIoArena::counters);
        let start = || counters.as_ref().and_then(|c| c.moe_start());
        let finish = |metric, t| {
            if let Some(c) = &counters {
                c.moe_since(metric, t);
            }
        };
        let mut ple_prepared: Option<usize> = None;
        let num_layers = self.layers.len();
        for l in 0..num_layers {
            let (head, tail) = self.layers.split_at_mut(l + 1);
            let layer = &mut head[l];
            let next_ple = tail.first().and_then(|next| next.ple.as_ref());

            // 1. Optional Host PLE at start of layer before attn_hc.
            if let Some(ref ple) = layer.ple {
                let state = &mut self.ple_states[ple.state_idx];
                if ple_prepared.take() != Some(l) {
                    ple.prepare_key(
                        token_id,
                        state,
                        &mut sc.ple_row_ids,
                        &mut sc.ple_emb,
                        &mut sc.ple_key,
                    )?;
                    ple.prepare_value(&sc.ple_emb, &mut sc.ple_val);
                }
                ple.apply_prepared_inplace(
                    token_id,
                    state,
                    &mut sc.hyper,
                    hc,
                    h,
                    eps,
                    &mut sc.ple_key,
                    &sc.ple_val,
                    &mut sc.ple_gated,
                    &mut sc.ple_gated_normed,
                    &mut sc.ple_kn,
                    &mut sc.ple_qn,
                );
            }

            // 2. Attention/GDN pre-norm (mHC route on Qwen4, plain RMSNorm on Qwen3.5-MoE).
            let t_norm = start();
            match &layer.attn_norm {
                ResidualPreNorm::Hc(attn_hc) => {
                    attn_hc.route_into(
                        &sc.hyper,
                        hc,
                        h,
                        lr,
                        eps,
                        &mut sc.hc_normed,
                        &mut sc.hc_lr,
                        &mut sc.hc_up,
                        &mut sc.branch_out,
                        &mut sc.xn_raw,
                        None,
                    );
                }
                ResidualPreNorm::Plain(in_ln) => {
                    rms_norm_into(&sc.hyper[..h], in_ln, eps, &mut sc.xn_raw[..h]);
                }
            }
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            finish(MoeMetric::Mixing, t_norm);
            let attn_hc = match &layer.attn_norm {
                ResidualPreNorm::Hc(blk) => Some(blk),
                ResidualPreNorm::Plain(_) => None,
            };
            let ple_states = &self.ple_states;
            match &layer.attn_mixer {
                Qwen4AttnMixer::Gdn {
                    state_idx,
                    in_proj,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    gdn_norm,
                    out_proj,
                    o_smooth_inv,
                } => {
                    let hc_normed = &sc.hc_normed;
                    let xn_raw = &sc.xn_raw[..h];
                    let hc_inject = &mut sc.hc_inject;
                    let gdn_a_buf = &mut sc.gdn_a_buf[..hv];
                    let gdn_b_buf = &mut sc.gdn_b_buf[..hv];
                    let ple_row_ids = &mut sc.ple_row_ids;
                    let ple_emb = &mut sc.ple_emb;
                    let ple_key = &mut sc.ple_key;
                    let mut in_overlap = || -> Result<()> {
                        if let Some(hc_blk) = attn_hc {
                            hc_blk.compute_inject_into(&hc_normed[..hc * h], hc, hc_inject);
                        }
                        crate::host_simd::matvec_f32_into(in_proj_a, h, xn_raw, gdn_a_buf);
                        crate::host_simd::matvec_f32_into(in_proj_b, h, xn_raw, gdn_b_buf);
                        if let Some(ple) = next_ple {
                            ple.prepare_key(
                                token_id,
                                &ple_states[ple.state_idx],
                                ple_row_ids,
                                ple_emb,
                                ple_key,
                            )?;
                        }
                        Ok(())
                    };
                    match in_proj {
                        GdnInProj::Fused(p) => {
                            run_sharded_proj_with_host::<TRACE>(
                                p,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gdn_in_buf[..gdn_in_dim],
                                npu_ns,
                                Some(&mut in_overlap),
                            )?;
                        }
                        GdnInProj::Separate { qkv, z } => {
                            run_sharded_proj_with_host::<TRACE>(
                                qkv,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gdn_in_buf[..gdn_conv],
                                npu_ns,
                                Some(&mut in_overlap),
                            )?;
                            run_sharded_proj::<TRACE>(
                                z,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.gdn_in_buf[gdn_conv..gdn_in_dim],
                                npu_ns,
                            )?;
                        }
                    }

                    let t_gdn = start();
                    let raw_qkv = &sc.gdn_in_buf[..gdn_conv];
                    let z_vec = &sc.gdn_in_buf[gdn_conv..gdn_in_dim];
                    let rec = &mut self.gdn_states[*state_idx];
                    let hist_slots = conv_k - 1;
                    let q_scale = (dk as f32).sqrt().recip();

                    // Causal depthwise conv1d + vectorized SiLU, then shift history.
                    for c in 0..gdn_conv {
                        let cw = &conv1d_w[c * conv_k..(c + 1) * conv_k];
                        let mut acc = 0.0f32;
                        for (j, &wj) in cw.iter().take(hist_slots).enumerate() {
                            acc += rec.conv_hist[j * gdn_conv + c] * wj;
                        }
                        acc += raw_qkv[c] * cw[conv_k - 1];
                        sc.gdn_mixed_buf[c] = acc;
                    }
                    crate::host_simd::silu_inplace(&mut sc.gdn_mixed_buf[..gdn_conv]);
                    if hist_slots > 0 {
                        if hist_slots > 1 {
                            rec.conv_hist.copy_within(gdn_conv.., 0);
                        }
                        let last_off = (hist_slots - 1) * gdn_conv;
                        rec.conv_hist[last_off..last_off + gdn_conv].copy_from_slice(raw_qkv);
                    }

                    let (q_all, kv_rest) = sc.gdn_mixed_buf.split_at_mut(gdn_key_dim);
                    let (k_all, values) = kv_rest.split_at_mut(gdn_key_dim);
                    for (q, k) in q_all.chunks_exact_mut(dk).zip(k_all.chunks_exact_mut(dk)) {
                        let q_ss: f64 = q.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                        let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
                        crate::host_simd::scale_inplace(q, q_inv);
                        let k_ss: f64 = k.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                        let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
                        crate::host_simd::scale_inplace(k, k_inv);
                    }

                    let state_lens = vec![dk * dv; hv];
                    let out_lens = vec![dv; hv];
                    let gdn_a_ref = &sc.gdn_a_buf[..hv];
                    let gdn_b_ref = &sc.gdn_b_buf[..hv];
                    crate::host_simd::parallel_for_chunks_mut2(
                        &mut rec.state[..hv * dk * dv],
                        &state_lens,
                        &mut sc.gdn_core_buf[..hv * dv],
                        &out_lens,
                        crate::host_simd::attn_thread_cap(),
                        |head, state, dst_h| {
                            let a_val = gdn_a_ref[head];
                            let b_val = gdn_b_ref[head];
                            let kh = head / rep;
                            let qn = &q_all[kh * dk..(kh + 1) * dk];
                            let kn = &k_all[kh * dk..(kh + 1) * dk];
                            let v_raw = &values[head * dv..(head + 1) * dv];
                            let z_h = &z_vec[head * dv..(head + 1) * dv];

                            let beta = sigmoid_f32(b_val);
                            let g = -portable_exp_f32(a_log[head])
                                * softplus_f32(a_val + dt_bias[head]);
                            let decay = portable_exp_f32(g);

                            let mut kv_m = [0.0f32; 256];
                            let mut y_h = [0.0f32; 256];
                            let mut kv_heap;
                            let mut y_heap;
                            let kv_slice: &mut [f32] = if dv <= 256 {
                                &mut kv_m[..dv]
                            } else {
                                kv_heap = vec![0.0f32; dv];
                                &mut kv_heap[..]
                            };
                            let y_slice: &mut [f32] = if dv <= 256 {
                                &mut y_h[..dv]
                            } else {
                                y_heap = vec![0.0f32; dv];
                                &mut y_heap[..]
                            };

                            for (i, &ki) in kn.iter().enumerate() {
                                let row = &mut state[i * dv..(i + 1) * dv];
                                crate::host_simd::gdn_decay_read_row(row, decay, ki, kv_slice);
                            }
                            for (dst, &v) in kv_slice.iter_mut().zip(v_raw) {
                                *dst = (v - *dst) * beta;
                            }
                            for (i, (&ki, &qi)) in kn.iter().zip(qn.iter()).enumerate() {
                                let row = &mut state[i * dv..(i + 1) * dv];
                                crate::host_simd::gdn_delta_read_row(
                                    row, ki, qi, kv_slice, y_slice,
                                );
                            }

                            let y_ms: f64 = y_slice
                                .iter()
                                .map(|&v| f64::from(v) * f64::from(v))
                                .sum::<f64>()
                                / (dv as f64);
                            let y_inv = (y_ms + f64::from(eps)).sqrt().recip() as f32;
                            // Qwen4 uses SIGMOID gate on z (vs SiLU on Qwen3.5).
                            if use_sigmoid_gdn {
                                for ((dst, &y), &gn) in
                                    dst_h.iter_mut().zip(y_slice.iter()).zip(gdn_norm.iter())
                                {
                                    *dst = (y * y_inv) * gn;
                                }
                                crate::host_simd::mul_sigmoid_inplace(dst_h, z_h);
                            } else {
                                dst_h.copy_from_slice(z_h);
                                crate::host_simd::silu_inplace(dst_h);
                                for ((dst, &y), &gn) in
                                    dst_h.iter_mut().zip(y_slice.iter()).zip(gdn_norm.iter())
                                {
                                    *dst *= (y * y_inv) * gn;
                                }
                            }
                        },
                    );

                    apply_prep_inplace(
                        &mut sc.gdn_core_buf[..gdn_val],
                        hblk,
                        o_smooth_inv.as_deref(),
                    );
                    finish(MoeMetric::Gdn, t_gdn);
                    if let Some(ple) = next_ple {
                        let ple_emb = &sc.ple_emb;
                        let ple_val = &mut sc.ple_val;
                        let mut prep_val = || -> Result<()> {
                            ple.prepare_value(ple_emb, ple_val);
                            Ok(())
                        };
                        run_sharded_proj_with_host::<TRACE>(
                            out_proj,
                            &sc.gdn_core_buf[..gdn_val],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.branch_out[..h],
                            npu_ns,
                            Some(&mut prep_val),
                        )?;
                        ple_prepared = Some(l + 1);
                    } else {
                        run_sharded_proj::<TRACE>(
                            out_proj,
                            &sc.gdn_core_buf[..gdn_val],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.branch_out[..h],
                            npu_ns,
                        )?;
                    }
                }
                Qwen4AttnMixer::FullAttn {
                    kv_idx,
                    qkv,
                    q_norm,
                    k_norm,
                    o_proj,
                    o_smooth_inv,
                } => {
                    let has_overlap = attn_hc.is_some() || next_ple.is_some();
                    let hc_normed = &sc.hc_normed;
                    let hc_inject = &mut sc.hc_inject;
                    let ple_row_ids = &mut sc.ple_row_ids;
                    let ple_emb = &mut sc.ple_emb;
                    let ple_key = &mut sc.ple_key;
                    let mut in_overlap = || -> Result<()> {
                        if let Some(hc_blk) = attn_hc {
                            hc_blk.compute_inject_into(&hc_normed[..hc * h], hc, hc_inject);
                        }
                        if let Some(ple) = next_ple {
                            ple.prepare_key(
                                token_id,
                                &ple_states[ple.state_idx],
                                ple_row_ids,
                                ple_emb,
                                ple_key,
                            )?;
                        }
                        Ok(())
                    };
                    match qkv {
                        QkvProj::Fused(proj) => {
                            if has_overlap {
                                run_sharded_proj_with_host::<TRACE>(
                                    proj,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[..qkv_proj_dim],
                                    npu_ns,
                                    Some(&mut in_overlap),
                                )?;
                            } else {
                                run_sharded_proj::<TRACE>(
                                    proj,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[..qkv_proj_dim],
                                    npu_ns,
                                )?;
                            }
                        }
                        QkvProj::Separate { q, k, v } => {
                            if has_overlap {
                                run_sharded_proj_with_host::<TRACE>(
                                    q,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[..q_out],
                                    npu_ns,
                                    Some(&mut in_overlap),
                                )?;
                            } else {
                                run_sharded_proj::<TRACE>(
                                    q,
                                    &sc.xn_rot,
                                    &self.opts.backend,
                                    self.dev.as_ref(),
                                    self.io.as_mut(),
                                    self.opts.timeout_ms,
                                    &mut sc.qkv_buf[..q_out],
                                    npu_ns,
                                )?;
                            }
                            run_sharded_proj::<TRACE>(
                                k,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_out..q_out + kv_dim],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                v,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.qkv_buf[q_out + kv_dim..qkv_proj_dim],
                                npu_ns,
                            )?;
                        }
                    }

                    let t_attention = start();
                    let (q_raw, kv_rest) = sc.qkv_buf.split_at_mut(q_out);
                    let (k_part, v_rest) = kv_rest.split_at_mut(kv_dim);
                    let v_part = &v_rest[..kv_dim];

                    let q_slice: &mut [f32] = if attn_output_gate {
                        for h_idx in 0..n_heads {
                            let src_base = h_idx * 2 * hd;
                            let dst_base = h_idx * hd;
                            sc.q_split[dst_base..dst_base + hd]
                                .copy_from_slice(&q_raw[src_base..src_base + hd]);
                            sc.q_gate[dst_base..dst_base + hd]
                                .copy_from_slice(&q_raw[src_base + hd..src_base + 2 * hd]);
                        }
                        &mut sc.q_split[..q_dim]
                    } else {
                        q_raw
                    };

                    if let Some(qn) = q_norm {
                        rms_norm_heads_inplace(q_slice, qn, eps);
                    }
                    if let Some(kn) = k_norm {
                        rms_norm_heads_inplace(k_part, kn, eps);
                    }
                    self.rope.apply_inplace(q_slice, pos);
                    self.rope.apply_inplace(k_part, pos);

                    let kv = &mut self.kv_caches[*kv_idx];
                    kv.write_pos(pos, k_part, v_part);
                    kv.attend_into(
                        q_slice,
                        pos + 1,
                        n_heads,
                        attn_scale,
                        None,
                        &mut sc.scores_buf,
                        &mut sc.attn_buf[..q_dim],
                        kv_compact,
                    );
                    if attn_output_gate {
                        crate::host_simd::mul_sigmoid_inplace(
                            &mut sc.attn_buf[..q_dim],
                            &sc.q_gate[..q_dim],
                        );
                    }
                    apply_prep_inplace(&mut sc.attn_buf[..q_dim], hblk, o_smooth_inv.as_deref());
                    finish(MoeMetric::Attention, t_attention);
                    if let Some(ple) = next_ple {
                        let ple_emb = &sc.ple_emb;
                        let ple_val = &mut sc.ple_val;
                        let mut prep_val = || -> Result<()> {
                            ple.prepare_value(ple_emb, ple_val);
                            Ok(())
                        };
                        run_sharded_proj_with_host::<TRACE>(
                            o_proj,
                            &sc.attn_buf[..q_dim],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.branch_out[..h],
                            npu_ns,
                            Some(&mut prep_val),
                        )?;
                        ple_prepared = Some(l + 1);
                    } else {
                        run_sharded_proj::<TRACE>(
                            o_proj,
                            &sc.attn_buf[..q_dim],
                            &self.opts.backend,
                            self.dev.as_ref(),
                            self.io.as_mut(),
                            self.opts.timeout_ms,
                            &mut sc.branch_out[..h],
                            npu_ns,
                        )?;
                    }
                }
            }

            match &layer.attn_norm {
                ResidualPreNorm::Hc(_) => {
                    Qwen4HcBlock::inject_inplace(
                        &mut sc.hyper,
                        &sc.branch_out,
                        &sc.hc_inject,
                        hc,
                        h,
                    );
                }
                ResidualPreNorm::Plain(_) => {
                    crate::host_simd::add_inplace(&mut sc.hyper[..h], &sc.branch_out[..h]);
                }
            }

            // 3. MLP pre-norm -> MoE (+ gated shared expert) -> residual update.
            let t_norm = start();
            match &layer.mlp_norm {
                ResidualPreNorm::Hc(mlp_hc) => {
                    mlp_hc.route_into(
                        &sc.hyper,
                        hc,
                        h,
                        lr,
                        eps,
                        &mut sc.hc_normed,
                        &mut sc.hc_lr,
                        &mut sc.hc_up,
                        &mut sc.branch_out,
                        &mut sc.xn_raw,
                        Some(&mut sc.hc_inject),
                    );
                }
                ResidualPreNorm::Plain(post_ln) => {
                    rms_norm_into(&sc.hyper[..h], post_ln, eps, &mut sc.xn_raw[..h]);
                }
            }
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }
            finish(MoeMetric::Mixing, t_norm);
            // The next residual needs this layer's result. Its matrices and the old
            // recurrent state are ready to read during the current expert dispatches.
            let mut ranges = Vec::new();
            if read_ahead {
                if let Some(next) = tail.first() {
                    if let ResidualPreNorm::Hc(block) = &next.attn_norm {
                        ranges.extend(block.read_ranges());
                    }
                    match &next.attn_mixer {
                        Qwen4AttnMixer::Gdn { state_idx, .. } => {
                            ranges.push(ReadRange::F32(&self.gdn_states[*state_idx].state));
                        }
                        Qwen4AttnMixer::FullAttn { kv_idx, .. } if crate::kv_touch::enabled() => {
                            let kv = &self.kv_caches[*kv_idx];
                            ranges.extend(
                                kv.touch_ranges(pos + 1, None, crate::kv_touch::CAP_BYTES)
                                    .into_iter()
                                    .map(ReadRange::F32),
                            );
                        }
                        _ => {}
                    }
                    if let ResidualPreNorm::Hc(block) = &next.mlp_norm {
                        ranges.extend(block.read_ranges());
                    }
                    ranges.push(ReadRange::F32(next.moe.router_weights()));
                } else if let FinalOutputNorm::Hc(block) = &self.final_norm {
                    ranges.extend(block.read_ranges());
                }
            }
            crate::kv_touch::with_moe_ranges(&ranges, || {
                layer.moe.forward_token_with_pool::<TRACE>(
                    &sc.xn_raw,
                    &sc.xn_rot,
                    hblk,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.moe,
                    &mut sc.branch_out[..h],
                    npu_ns,
                    None,
                    self.expert_pool.as_mut(),
                )
            })?;
            match &layer.mlp_norm {
                ResidualPreNorm::Hc(_) => {
                    Qwen4HcBlock::inject_inplace(
                        &mut sc.hyper,
                        &sc.branch_out,
                        &sc.hc_inject,
                        hc,
                        h,
                    );
                }
                ResidualPreNorm::Plain(_) => {
                    crate::host_simd::add_inplace(&mut sc.hyper[..h], &sc.branch_out[..h]);
                }
            }
        }

        // 4. Final norm / hyper_connection_mixer -> lm_head input.
        let t_norm = start();
        match &self.final_norm {
            FinalOutputNorm::Hc(final_hc) => {
                final_hc.route_into(
                    &sc.hyper,
                    hc,
                    h,
                    lr,
                    eps,
                    &mut sc.hc_normed,
                    &mut sc.hc_lr,
                    &mut sc.hc_up,
                    &mut sc.branch_out,
                    &mut sc.xn_rot,
                    None,
                );
            }
            FinalOutputNorm::Plain(final_ln) => {
                rms_norm_into(&sc.hyper[..h], final_ln, eps, &mut sc.xn_rot[..h]);
            }
        }
        finish(MoeMetric::Mixing, t_norm);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.xn_rot, hblk);
        }
        Ok(())
    }

    /// Process a prompt in blocks of up to [`MOE_PREFILL_BLOCK_ROWS`] (64) rows so each MoE layer
    /// can group the prompt rows for each expert.
    fn forward_prompt_blocks<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        mut logits: Option<&mut Vec<f32>>,
        npu_ns: &mut u64,
    ) -> Result<()> {
        let wide = self.prefill_rows > 1;
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let lr = self.cfg.hc_lowrank;
        let hc_h = hc * h;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let hk = self.cfg.linear_num_key_heads;
        let hv = self.cfg.linear_num_value_heads;
        let dk = self.cfg.linear_key_head_dim;
        let dv = self.cfg.linear_value_head_dim;
        let conv_k = self.cfg.linear_conv_kernel_dim;
        let rep = hv / hk;
        let gdn_key_dim = self.cfg.gdn_key_dim;
        let gdn_conv = self.cfg.gdn_conv_dim;
        let gdn_val = self.cfg.gdn_val_dim;
        let gdn_in_dim = self.cfg.gdn_in_proj_dim;
        let use_sigmoid_gdn = self.cfg.uses_sigmoid_gdn_gate();
        let q_dim = self.cfg.q_dim;
        let q_out = self.cfg.q_proj_out_dim;
        let kv_dim = self.cfg.kv_dim;
        let qkv_proj_dim = self.cfg.qkv_proj_dim;
        let n_heads = self.cfg.num_attention_heads;
        let hd = self.cfg.head_dim;
        let attn_scale = (hd as f32).sqrt().recip();
        let attn_output_gate = self.cfg.attn_output_gate;

        // Preserve the dispatch order for packs that already grouped streamed experts.
        let mut streamed_xns = Vec::new();
        let mut hyper_rows = Vec::new();
        let mut xn_raw_rows = Vec::new();
        let mut xn_rot_rows = Vec::new();
        let mut mlp_inject_rows = Vec::new();
        let mut moe_out_rows = Vec::new();
        let mut attn_inject_rows = Vec::new();
        let mut projected_rows = Vec::new();
        let mut attn_rows = Vec::new();
        let mut temporary = Vec::new();

        for chunk_start in (0..prompt_ids.len()).step_by(MOE_PREFILL_BLOCK_ROWS) {
            let chunk_end = (chunk_start + MOE_PREFILL_BLOCK_ROWS).min(prompt_ids.len());
            let c = chunk_end - chunk_start;
            hyper_rows.resize(c * hc_h, 0.0);
            xn_raw_rows.resize(c * h, 0.0);
            xn_rot_rows.resize(c * h, 0.0);
            mlp_inject_rows.resize(c * hc, 0.0);
            moe_out_rows.resize(c * h, 0.0);
            if wide && self.cfg.uses_hyper_connections() {
                attn_inject_rows.resize(c * hc, 0.0);
            }

            let sc = &mut self.scratch;
            for r in 0..c {
                let tid = prompt_ids[chunk_start + r] as usize;
                self.embed_tokens
                    .decode_row_scaled(tid, 1.0, &mut sc.xn_raw[..h]);
                let hyper_r = &mut hyper_rows[r * hc_h..(r + 1) * hc_h];
                for s in 0..hc {
                    hyper_r[s * h..(s + 1) * h].copy_from_slice(&sc.xn_raw[..h]);
                }
            }

            for layer in &mut self.layers {
                // Streaming packs keep the original per-token projection order.
                let step = if wide { c } else { 1 };
                for first in (0..c).step_by(step) {
                    let end = first + step;
                    if TRACE && let Some(io) = &mut self.io {
                        io.set_dispatch_token(chunk_start + first);
                    }
                    for r in first..end {
                        let pos = chunk_start + r;
                        let token_id = prompt_ids[pos] as usize;
                        let hyper_r = &mut hyper_rows[r * hc_h..(r + 1) * hc_h];

                        if let Some(ref ple) = layer.ple {
                            let state = &mut self.ple_states[ple.state_idx];
                            ple.prepare_key(
                                token_id,
                                state,
                                &mut sc.ple_row_ids,
                                &mut sc.ple_emb,
                                &mut sc.ple_key,
                            )?;
                            ple.prepare_value(&sc.ple_emb, &mut sc.ple_val);
                            ple.apply_prepared_inplace(
                                token_id,
                                state,
                                hyper_r,
                                hc,
                                h,
                                eps,
                                &mut sc.ple_key,
                                &sc.ple_val,
                                &mut sc.ple_gated,
                                &mut sc.ple_gated_normed,
                                &mut sc.ple_kn,
                                &mut sc.ple_qn,
                            );
                        }

                        match &layer.attn_norm {
                            ResidualPreNorm::Hc(attn_hc) => {
                                attn_hc.route_into(
                                    hyper_r,
                                    hc,
                                    h,
                                    lr,
                                    eps,
                                    &mut sc.hc_normed,
                                    &mut sc.hc_lr,
                                    &mut sc.hc_up,
                                    &mut sc.branch_out,
                                    &mut sc.xn_raw,
                                    Some(&mut sc.hc_inject),
                                );
                            }
                            ResidualPreNorm::Plain(in_ln) => {
                                rms_norm_into(&hyper_r[..h], in_ln, eps, &mut sc.xn_raw[..h]);
                            }
                        }
                        sc.xn_rot.copy_from_slice(&sc.xn_raw);
                        if hblk > 1 {
                            fwht_blocks_inplace(&mut sc.xn_rot, hblk);
                        }

                        xn_raw_rows[r * h..(r + 1) * h].copy_from_slice(&sc.xn_raw);
                        xn_rot_rows[r * h..(r + 1) * h].copy_from_slice(&sc.xn_rot);
                        if !attn_inject_rows.is_empty() {
                            attn_inject_rows[r * hc..(r + 1) * hc].copy_from_slice(&sc.hc_inject);
                        }
                    }

                    let (out_proj, attn_dim) = match &layer.attn_mixer {
                        Qwen4AttnMixer::Gdn { out_proj, .. } => (out_proj, gdn_val),
                        Qwen4AttnMixer::FullAttn { o_proj, .. } => (o_proj, q_dim),
                    };
                    attn_rows.resize((end - first) * attn_dim, 0.0);
                    if wide {
                        let xn = &xn_rot_rows[..c * h];
                        let mut project = |proj: &ShardedProj, x: &[f32], dst: &mut [f32]| {
                            run_proj_rows::<TRACE>(
                                proj,
                                c,
                                x,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                dst,
                                npu_ns,
                                None,
                            )
                        };
                        match &layer.attn_mixer {
                            Qwen4AttnMixer::Gdn { in_proj, .. } => {
                                projected_rows.resize(c * gdn_in_dim, 0.0);
                                match in_proj {
                                    GdnInProj::Fused(p) => {
                                        project(p, xn, &mut projected_rows)?;
                                    }
                                    GdnInProj::Separate { qkv, z } => project_parts_rows(
                                        &[(qkv, gdn_conv), (z, gdn_val)],
                                        c,
                                        xn,
                                        &mut projected_rows,
                                        &mut temporary,
                                        project,
                                    )?,
                                }
                            }
                            Qwen4AttnMixer::FullAttn { qkv, .. } => {
                                projected_rows.resize(c * qkv_proj_dim, 0.0);
                                match qkv {
                                    QkvProj::Fused(p) => {
                                        project(p, xn, &mut projected_rows)?;
                                    }
                                    QkvProj::Separate { q, k, v } => project_parts_rows(
                                        &[(q, q_out), (k, kv_dim), (v, kv_dim)],
                                        c,
                                        xn,
                                        &mut projected_rows,
                                        &mut temporary,
                                        project,
                                    )?,
                                }
                            }
                        }
                    }

                    // Both GDN and full attention consume state in prompt order.
                    for r in first..end {
                        let pos = chunk_start + r;
                        let xn_rot = &xn_rot_rows[r * h..(r + 1) * h];
                        let attn = match &layer.attn_mixer {
                            Qwen4AttnMixer::Gdn {
                                state_idx,
                                in_proj,
                                in_proj_a,
                                in_proj_b,
                                conv1d_w,
                                a_log,
                                dt_bias,
                                gdn_norm,
                                o_smooth_inv,
                                ..
                            } => {
                                if wide {
                                    let xn_raw = &xn_raw_rows[r * h..(r + 1) * h];
                                    crate::host_simd::matvec_f32_into(
                                        in_proj_a,
                                        h,
                                        xn_raw,
                                        &mut sc.gdn_a_buf[..hv],
                                    );
                                    crate::host_simd::matvec_f32_into(
                                        in_proj_b,
                                        h,
                                        xn_raw,
                                        &mut sc.gdn_b_buf[..hv],
                                    );
                                    sc.gdn_in_buf.copy_from_slice(
                                        &projected_rows[r * gdn_in_dim..(r + 1) * gdn_in_dim],
                                    );
                                } else {
                                    let xn_raw = &xn_raw_rows[r * h..(r + 1) * h];
                                    let gdn_a_buf = &mut sc.gdn_a_buf[..hv];
                                    let gdn_b_buf = &mut sc.gdn_b_buf[..hv];
                                    let mut ab_overlap = || -> Result<()> {
                                        crate::host_simd::matvec_f32_into(
                                            in_proj_a, h, xn_raw, gdn_a_buf,
                                        );
                                        crate::host_simd::matvec_f32_into(
                                            in_proj_b, h, xn_raw, gdn_b_buf,
                                        );
                                        Ok(())
                                    };
                                    match in_proj {
                                        GdnInProj::Fused(p) => {
                                            run_sharded_proj_with_host::<TRACE>(
                                                p,
                                                xn_rot,
                                                &self.opts.backend,
                                                self.dev.as_ref(),
                                                self.io.as_mut(),
                                                self.opts.timeout_ms,
                                                &mut sc.gdn_in_buf[..gdn_in_dim],
                                                npu_ns,
                                                Some(&mut ab_overlap),
                                            )?;
                                        }
                                        GdnInProj::Separate { qkv, z } => {
                                            run_sharded_proj_with_host::<TRACE>(
                                                qkv,
                                                xn_rot,
                                                &self.opts.backend,
                                                self.dev.as_ref(),
                                                self.io.as_mut(),
                                                self.opts.timeout_ms,
                                                &mut sc.gdn_in_buf[..gdn_conv],
                                                npu_ns,
                                                Some(&mut ab_overlap),
                                            )?;
                                            run_sharded_proj::<TRACE>(
                                                z,
                                                xn_rot,
                                                &self.opts.backend,
                                                self.dev.as_ref(),
                                                self.io.as_mut(),
                                                self.opts.timeout_ms,
                                                &mut sc.gdn_in_buf[gdn_conv..gdn_in_dim],
                                                npu_ns,
                                            )?;
                                        }
                                    }
                                }

                                let raw_qkv = &sc.gdn_in_buf[..gdn_conv];
                                let z_vec = &sc.gdn_in_buf[gdn_conv..gdn_in_dim];
                                let rec = &mut self.gdn_states[*state_idx];
                                let hist_slots = conv_k - 1;
                                let q_scale = (dk as f32).sqrt().recip();

                                for ch in 0..gdn_conv {
                                    let cw = &conv1d_w[ch * conv_k..(ch + 1) * conv_k];
                                    let mut acc = 0.0f32;
                                    for (j, &wj) in cw.iter().take(hist_slots).enumerate() {
                                        acc += rec.conv_hist[j * gdn_conv + ch] * wj;
                                    }
                                    acc += raw_qkv[ch] * cw[conv_k - 1];
                                    sc.gdn_mixed_buf[ch] = acc;
                                }
                                crate::host_simd::silu_inplace(&mut sc.gdn_mixed_buf[..gdn_conv]);
                                if hist_slots > 0 {
                                    if hist_slots > 1 {
                                        rec.conv_hist.copy_within(gdn_conv.., 0);
                                    }
                                    let last_off = (hist_slots - 1) * gdn_conv;
                                    rec.conv_hist[last_off..last_off + gdn_conv]
                                        .copy_from_slice(raw_qkv);
                                }

                                let (q_all, kv_rest) = sc.gdn_mixed_buf.split_at_mut(gdn_key_dim);
                                let (k_all, values) = kv_rest.split_at_mut(gdn_key_dim);
                                for (q, k) in
                                    q_all.chunks_exact_mut(dk).zip(k_all.chunks_exact_mut(dk))
                                {
                                    let q_ss: f64 =
                                        q.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                                    let q_inv = ((q_ss + 1e-6).sqrt().recip() as f32) * q_scale;
                                    crate::host_simd::scale_inplace(q, q_inv);
                                    let k_ss: f64 =
                                        k.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                                    let k_inv = (k_ss + 1e-6).sqrt().recip() as f32;
                                    crate::host_simd::scale_inplace(k, k_inv);
                                }

                                let state_lens = vec![dk * dv; hv];
                                let out_lens = vec![dv; hv];
                                let gdn_a_ref = &sc.gdn_a_buf[..hv];
                                let gdn_b_ref = &sc.gdn_b_buf[..hv];
                                crate::host_simd::parallel_for_chunks_mut2(
                                    &mut rec.state[..hv * dk * dv],
                                    &state_lens,
                                    &mut sc.gdn_core_buf[..hv * dv],
                                    &out_lens,
                                    crate::host_simd::attn_thread_cap(),
                                    |head, state, dst_h| {
                                        let a_val = gdn_a_ref[head];
                                        let b_val = gdn_b_ref[head];
                                        let kh = head / rep;
                                        let qn = &q_all[kh * dk..(kh + 1) * dk];
                                        let kn = &k_all[kh * dk..(kh + 1) * dk];
                                        let v_raw = &values[head * dv..(head + 1) * dv];
                                        let z_h = &z_vec[head * dv..(head + 1) * dv];

                                        let beta = sigmoid_f32(b_val);
                                        let g = -portable_exp_f32(a_log[head])
                                            * softplus_f32(a_val + dt_bias[head]);
                                        let decay = portable_exp_f32(g);

                                        let mut kv_m = [0.0f32; 256];
                                        let mut y_h = [0.0f32; 256];
                                        let mut kv_heap;
                                        let mut y_heap;
                                        let kv_slice: &mut [f32] = if dv <= 256 {
                                            &mut kv_m[..dv]
                                        } else {
                                            kv_heap = vec![0.0f32; dv];
                                            &mut kv_heap[..]
                                        };
                                        let y_slice: &mut [f32] = if dv <= 256 {
                                            &mut y_h[..dv]
                                        } else {
                                            y_heap = vec![0.0f32; dv];
                                            &mut y_heap[..]
                                        };

                                        for (i, &ki) in kn.iter().enumerate() {
                                            let row = &mut state[i * dv..(i + 1) * dv];
                                            crate::host_simd::gdn_decay_read_row(
                                                row, decay, ki, kv_slice,
                                            );
                                        }
                                        for (dst, &v) in kv_slice.iter_mut().zip(v_raw) {
                                            *dst = (v - *dst) * beta;
                                        }
                                        for (i, (&ki, &qi)) in kn.iter().zip(qn.iter()).enumerate()
                                        {
                                            let row = &mut state[i * dv..(i + 1) * dv];
                                            crate::host_simd::gdn_delta_read_row(
                                                row, ki, qi, kv_slice, y_slice,
                                            );
                                        }

                                        let y_ms: f64 = y_slice
                                            .iter()
                                            .map(|&v| f64::from(v) * f64::from(v))
                                            .sum::<f64>()
                                            / (dv as f64);
                                        let y_inv = (y_ms + f64::from(eps)).sqrt().recip() as f32;
                                        if use_sigmoid_gdn {
                                            for ((dst, &y), &gn) in dst_h
                                                .iter_mut()
                                                .zip(y_slice.iter())
                                                .zip(gdn_norm.iter())
                                            {
                                                *dst = (y * y_inv) * gn;
                                            }
                                            crate::host_simd::mul_sigmoid_inplace(dst_h, z_h);
                                        } else {
                                            dst_h.copy_from_slice(z_h);
                                            crate::host_simd::silu_inplace(dst_h);
                                            for ((dst, &y), &gn) in dst_h
                                                .iter_mut()
                                                .zip(y_slice.iter())
                                                .zip(gdn_norm.iter())
                                            {
                                                *dst *= (y * y_inv) * gn;
                                            }
                                        }
                                    },
                                );

                                apply_prep_inplace(
                                    &mut sc.gdn_core_buf[..gdn_val],
                                    hblk,
                                    o_smooth_inv.as_deref(),
                                );
                                &sc.gdn_core_buf[..gdn_val]
                            }
                            Qwen4AttnMixer::FullAttn {
                                kv_idx,
                                qkv,
                                q_norm,
                                k_norm,
                                o_smooth_inv,
                                ..
                            } => {
                                if wide {
                                    sc.qkv_buf.copy_from_slice(
                                        &projected_rows[r * qkv_proj_dim..(r + 1) * qkv_proj_dim],
                                    );
                                } else {
                                    match qkv {
                                        QkvProj::Fused(proj) => {
                                            run_sharded_proj::<TRACE>(
                                                proj,
                                                xn_rot,
                                                &self.opts.backend,
                                                self.dev.as_ref(),
                                                self.io.as_mut(),
                                                self.opts.timeout_ms,
                                                &mut sc.qkv_buf[..qkv_proj_dim],
                                                npu_ns,
                                            )?;
                                        }
                                        QkvProj::Separate { q, k, v } => {
                                            run_sharded_proj::<TRACE>(
                                                q,
                                                xn_rot,
                                                &self.opts.backend,
                                                self.dev.as_ref(),
                                                self.io.as_mut(),
                                                self.opts.timeout_ms,
                                                &mut sc.qkv_buf[..q_out],
                                                npu_ns,
                                            )?;
                                            run_sharded_proj::<TRACE>(
                                                k,
                                                xn_rot,
                                                &self.opts.backend,
                                                self.dev.as_ref(),
                                                self.io.as_mut(),
                                                self.opts.timeout_ms,
                                                &mut sc.qkv_buf[q_out..q_out + kv_dim],
                                                npu_ns,
                                            )?;
                                            run_sharded_proj::<TRACE>(
                                                v,
                                                xn_rot,
                                                &self.opts.backend,
                                                self.dev.as_ref(),
                                                self.io.as_mut(),
                                                self.opts.timeout_ms,
                                                &mut sc.qkv_buf[q_out + kv_dim..qkv_proj_dim],
                                                npu_ns,
                                            )?;
                                        }
                                    }
                                }

                                let (q_raw, kv_rest) = sc.qkv_buf.split_at_mut(q_out);
                                let (k_part, v_rest) = kv_rest.split_at_mut(kv_dim);
                                let v_part = &v_rest[..kv_dim];

                                let q_slice: &mut [f32] = if attn_output_gate {
                                    for h_idx in 0..n_heads {
                                        let src_base = h_idx * 2 * hd;
                                        let dst_base = h_idx * hd;
                                        sc.q_split[dst_base..dst_base + hd]
                                            .copy_from_slice(&q_raw[src_base..src_base + hd]);
                                        sc.q_gate[dst_base..dst_base + hd].copy_from_slice(
                                            &q_raw[src_base + hd..src_base + 2 * hd],
                                        );
                                    }
                                    &mut sc.q_split[..q_dim]
                                } else {
                                    q_raw
                                };

                                if let Some(qn) = q_norm {
                                    rms_norm_heads_inplace(q_slice, qn, eps);
                                }
                                if let Some(kn) = k_norm {
                                    rms_norm_heads_inplace(k_part, kn, eps);
                                }
                                self.rope.apply_inplace(q_slice, pos);
                                self.rope.apply_inplace(k_part, pos);

                                let kv = &mut self.kv_caches[*kv_idx];
                                kv.write_pos(pos, k_part, v_part);
                                kv.attend_into(
                                    q_slice,
                                    pos + 1,
                                    n_heads,
                                    attn_scale,
                                    None,
                                    &mut sc.scores_buf,
                                    &mut sc.attn_buf[..q_dim],
                                    false,
                                );
                                if attn_output_gate {
                                    crate::host_simd::mul_sigmoid_inplace(
                                        &mut sc.attn_buf[..q_dim],
                                        &sc.q_gate[..q_dim],
                                    );
                                }
                                apply_prep_inplace(
                                    &mut sc.attn_buf[..q_dim],
                                    hblk,
                                    o_smooth_inv.as_deref(),
                                );
                                &sc.attn_buf[..q_dim]
                            }
                        };
                        let off = (r - first) * attn_dim;
                        attn_rows[off..off + attn_dim].copy_from_slice(attn);
                    }
                    run_proj_rows::<TRACE>(
                        out_proj,
                        step,
                        &attn_rows,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut moe_out_rows[first * h..end * h],
                        npu_ns,
                        None,
                    )?;

                    for r in first..end {
                        let hyper_r = &mut hyper_rows[r * hc_h..(r + 1) * hc_h];
                        let attn_inject = if wide && !attn_inject_rows.is_empty() {
                            &attn_inject_rows[r * hc..(r + 1) * hc]
                        } else {
                            sc.hc_inject.as_slice()
                        };
                        let branch = &moe_out_rows[r * h..(r + 1) * h];
                        match &layer.attn_norm {
                            ResidualPreNorm::Hc(_) => {
                                Qwen4HcBlock::inject_inplace(hyper_r, branch, attn_inject, hc, h);
                            }
                            ResidualPreNorm::Plain(_) => {
                                crate::host_simd::add_inplace(&mut hyper_r[..h], branch);
                            }
                        }

                        let xn_raw_r = &mut xn_raw_rows[r * h..(r + 1) * h];
                        match &layer.mlp_norm {
                            ResidualPreNorm::Hc(mlp_hc) => {
                                let mlp_inj_r = &mut mlp_inject_rows[r * hc..(r + 1) * hc];
                                mlp_hc.route_into(
                                    hyper_r,
                                    hc,
                                    h,
                                    lr,
                                    eps,
                                    &mut sc.hc_normed,
                                    &mut sc.hc_lr,
                                    &mut sc.hc_up,
                                    &mut sc.branch_out,
                                    xn_raw_r,
                                    Some(mlp_inj_r),
                                );
                            }
                            ResidualPreNorm::Plain(post_ln) => {
                                rms_norm_into(&hyper_r[..h], post_ln, eps, xn_raw_r);
                            }
                        }
                        let xn_rot_r = &mut xn_rot_rows[r * h..(r + 1) * h];
                        xn_rot_r.copy_from_slice(xn_raw_r);
                        if hblk > 1 {
                            fwht_blocks_inplace(xn_rot_r, hblk);
                        }
                    }
                }

                layer.moe.forward_block::<TRACE>(
                    c,
                    chunk_start,
                    &xn_raw_rows[..c * h],
                    &xn_rot_rows[..c * h],
                    hblk,
                    &self.opts.backend,
                    self.dev.as_ref(),
                    self.io.as_mut(),
                    self.opts.timeout_ms,
                    &mut sc.moe,
                    &mut moe_out_rows[..c * h],
                    npu_ns,
                    None,
                    self.expert_pool.as_mut(),
                )?;

                for r in 0..c {
                    match &layer.mlp_norm {
                        ResidualPreNorm::Hc(_) => {
                            Qwen4HcBlock::inject_inplace(
                                &mut hyper_rows[r * hc_h..(r + 1) * hc_h],
                                &moe_out_rows[r * h..(r + 1) * h],
                                &mlp_inject_rows[r * hc..(r + 1) * hc],
                                hc,
                                h,
                            );
                        }
                        ResidualPreNorm::Plain(_) => {
                            crate::host_simd::add_inplace(
                                &mut hyper_rows[r * hc_h..r * hc_h + h],
                                &moe_out_rows[r * h..(r + 1) * h],
                            );
                        }
                    }
                }
            }

            if let Some(logits) = logits.as_deref_mut() {
                for (r, hyper) in hyper_rows.chunks_exact(hc_h).enumerate() {
                    self.normalize_prefill_row(hyper);
                    if wide {
                        if TRACE && let Some(io) = &mut self.io {
                            io.set_dispatch_token(chunk_start + r);
                        }
                        self.compute_logits::<TRACE>(npu_ns)?;
                        logits.extend_from_slice(&self.scratch.logits);
                    } else {
                        streamed_xns.push(self.scratch.xn_rot.clone());
                    }
                }
            } else if chunk_end == prompt_ids.len() {
                self.normalize_prefill_row(&hyper_rows[(c - 1) * hc_h..c * hc_h]);
            }
        }
        if let Some(logits) = logits {
            for (pos, xn) in streamed_xns.iter().enumerate() {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(pos);
                }
                self.scratch.xn_rot.copy_from_slice(xn);
                self.compute_logits::<TRACE>(npu_ns)?;
                logits.extend_from_slice(&self.scratch.logits);
            }
        }
        Ok(())
    }

    fn normalize_prefill_row(&mut self, hyper: &[f32]) {
        let sc = &mut self.scratch;
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        match &self.final_norm {
            FinalOutputNorm::Hc(final_hc) => {
                final_hc.route_into(
                    hyper,
                    self.cfg.hc_count,
                    h,
                    self.cfg.hc_lowrank,
                    eps,
                    &mut sc.hc_normed,
                    &mut sc.hc_lr,
                    &mut sc.hc_up,
                    &mut sc.branch_out,
                    &mut sc.xn_rot,
                    None,
                );
            }
            FinalOutputNorm::Plain(final_ln) => {
                rms_norm_into(&hyper[..h], final_ln, eps, &mut sc.xn_rot);
            }
        }
        apply_prep_inplace(&mut sc.xn_rot, self.hadamard_blk, None);
    }

    fn prefill_body<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        mut logits: Option<&mut Vec<f32>>,
        npu_ns: &mut u64,
    ) -> Result<()> {
        self.scratch.moe.prefill_stats = Default::default();
        let wide = self.prefill_rows > 1;
        let block_len = if prompt_ids.len() > 1 && wide {
            prompt_ids.len() - usize::from(prompt_ids.len() % self.prefill_rows == 1)
        } else if prompt_ids.len() > 1 && self.expert_pool.is_some() {
            prompt_ids.len()
        } else {
            0
        };
        if block_len > 0 {
            if let Some(&tid) = prompt_ids
                .iter()
                .find(|&&tid| tid as usize >= self.cfg.vocab_size)
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "token_id {tid} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
            self.forward_prompt_blocks::<TRACE>(
                &prompt_ids[..block_len],
                logits.as_deref_mut(),
                npu_ns,
            )?;
            if wide {
                if TRACE && let Some(io) = &mut self.io {
                    io.set_dispatch_token(block_len - 1);
                }
                if let (Some(dev), Some(io)) = (&self.dev, &mut self.io) {
                    for layer in &mut self.layers {
                        layer.moe.restore_decode_programs(dev.as_ref(), io, None)?;
                    }
                }
            }
        }
        for (i, &tid) in prompt_ids[block_len..].iter().enumerate() {
            let pos = block_len + i;
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(pos);
            }
            self.forward_to_final_xn::<TRACE>(tid as usize, pos, npu_ns, false)?;
            if let Some(logits) = logits.as_deref_mut() {
                self.compute_logits::<TRACE>(npu_ns)?;
                logits.extend_from_slice(&self.scratch.logits);
            }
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
        )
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
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, false)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    /// Reset state and prefill `token_ids`, optionally returning the final token's
    /// logits.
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
        self.check_prompt_len(token_ids.len())?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        self.prefill_body::<TRACE>(token_ids, None, npu_ns)?;
        if !compute_last_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
    }

    /// Evaluate one logit row per prompt token in sequence order.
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
        let mut logits =
            prompt_logits_buffer(prompt_ids.len(), self.cfg.vocab_size, self.opts.max_seq_len)?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        self.prefill_body::<TRACE>(prompt_ids, Some(&mut logits), &mut npu_ns)?;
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
        self.check_prompt_len(prompt_ids.len())?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Eval, 0);
        }
        let mut npu_ns = 0u64;
        let t0 = Instant::now();
        self.prefill_body::<TRACE>(prompt_ids, None, &mut npu_ns)?;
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
    ///
    /// `on_token` runs between two steps with no NPU work in flight, so it may take its time. The
    /// runner is ready for the next prompt after `Break`, or after a panic in `on_token`.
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
        self.check_prompt_len(prompt_ids.len())?;
        self.reset();
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        let stats = self.opts.dispatch_stats;
        let dispatch_start = if stats {
            self.dispatch_totals()
        } else {
            crate::pack_llm::DispatchTotals::default()
        };
        let stream_start = self
            .expert_pool
            .as_ref()
            .map(ExpertStreamPool::snapshot)
            .unwrap_or_default();
        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        self.prefill_body::<TRACE>(prompt_ids, None, &mut prefill_npu_ns)?;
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
            crate::pack_llm::DispatchTotals::default()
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
            self.forward_to_final_xn::<TRACE>(next_tok as usize, pos, &mut decode_npu_ns, true)?;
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
            arch_family: format!("{:?}", self.cfg.arch_family),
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
            last_logits_top5,
            dispatch: self.opts.dispatch_stats.then(|| DispatchReport {
                prefill: dispatch_prefill.since(dispatch_start),
                decode: self.dispatch_totals().since(dispatch_prefill),
            }),
            moe_prefill: Some(self.scratch.moe.prefill_stats)
                .filter(|s| self.prefill_rows > 1 && s.chunks > 0),
            phase_timings: None,
            expert_stream,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests;
