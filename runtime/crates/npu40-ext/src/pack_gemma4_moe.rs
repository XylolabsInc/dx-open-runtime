// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `.n40pack` runner for Gemma 4 MoE (`ArchFamily::Gemma4MoE`, e.g. `gemma-4-26B-A4B-it` and
//! `medgemma-2-26B-A4B-it`).
//!
//! Each layer combines dense Gemma 4's sliding/full attention (including `attention_k_eq_v` on
//! full-attention layers, Q/K/V norms, proportional full-layer RoPE, and `scale = 1.0`) with a
//! parallel dense GELU-tanh MLP and a routed MoE block (`layer_{l:02}_moe_*`, 128 experts, top-8,
//! GELU-tanh activation, `gemma4_softmax_topk` router). Both branches apply their own post-FFN
//! RMSNorm (`post_feedforward_layernorm_1`, `post_feedforward_layernorm_2`), are summed, pass
//! through `post_feedforward_layernorm`, add to the post-attention residual, and scale by
//! `layer_scalar`. Final logits apply `final_logit_softcapping`.
//!
//! The NPU runs every linear projection, the routed experts, and `lm_head`. The host runs the
//! norms, RoPE, KV cache and attention, activations, and expert router ([`crate::moe_dispatch`]).
//! Packs with row variants can prefill in blocks of up to 64 tokens.

use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use npu40_ioctl::{Npu40Device, CoreSelection, LockCoreMode};
use npu40_rt::{Npu40Runtime, SimpleTokenizer};
use serde_json::Value;

use crate::archive::{
    BundleEntryMeta, EntryKind, FEATURE_A16_S8S8_V1, FEATURE_BATCHED_GEMM_V1,
    FEATURE_VARIANT_IO_V1, FEATURE_W6_PLANES_V1, HostTensorDtype, N40PackArchive,
};
use crate::error::{ExtRuntimeError, Result};
use crate::moe_dispatch::{
    MOE_PREFILL_BLOCK_ROWS, MoeDims, MoeLayerDispatch, MoeLayerPlan, MoeScratch,
    pack_moe_chain_arena_requirements, unused_entry,
};
use crate::pack_chat::{ChatPrompt, ChatTemplate, PackChatTemplate, extend_generation_eos};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTraceFile, FlatKvCache, Gemma4Thinking,
    HostTable, MlpGateUp, PackBackend, PackGenReport, PackLlmOptions, RopeTable, ShardedProj,
    SharedIoArena, TokenSink, apply_prep_inplace, check_lm_head_bank_spans, check_pack_relocs,
    checked_arena_bytes, checked_dimension, encode_gemma4_chat, extract_pack_compiler_info,
    format_gemma4_chat, fwht_blocks_inplace, has_proj_entry, load_sharded_proj, open_mock_device,
    pack_batched_arena_requirements, parse_hadamard_max_block, prompt_logits_buffer, read_host_f32,
    read_host_table, rms_norm_add_into, rms_norm_heads_inplace, rms_norm_into, run_proj_rows,
    run_sharded_argmax, run_sharded_proj, run_with_dispatch_trace, runtime_build_info,
    softcap_inplace, top5_logits, v_norm_heads_inplace, validate_length, validate_proj_entry,
    zeroed_f32,
};
use crate::schema::{ArchFamily, XyloArch};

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
                ExtRuntimeError::Validation(format!("config field '{key}' must be a u32"))
            }),
    }
}

fn push_eos_value(val: &Value, key: &str, out: &mut Vec<u32>) -> Result<()> {
    if val.is_null() {
        return Ok(());
    }
    let mut push_one = |item: &Value| -> Result<()> {
        let id = item
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                ExtRuntimeError::Validation(format!(
                    "config field '{key}' must be a u32 or list of u32"
                ))
            })?;
        if !out.contains(&id) {
            out.push(id);
        }
        Ok(())
    };
    match val {
        Value::Number(_) => push_one(val),
        Value::Array(arr) => {
            for item in arr {
                push_one(item)?;
            }
            Ok(())
        }
        _ => Err(ExtRuntimeError::Validation(format!(
            "config field '{key}' must be a u32 or list of u32"
        ))),
    }
}

fn read_optional_json(reader: &N40PackArchive, name: &str) -> Result<Option<Value>> {
    let Some(entry) = reader.manifest().find_entry(name) else {
        return Ok(None);
    };
    if entry.kind != EntryKind::Config {
        return Err(ExtRuntimeError::Validation(format!(
            "{name}: expected EntryKind::Config, got {:?}",
            entry.kind
        )));
    }
    let raw = reader.read_entry(name)?;
    let val: Value = serde_json::from_slice(&raw)
        .map_err(|e| ExtRuntimeError::Validation(format!("{name}: {e}")))?;
    if !val.is_object() {
        return Err(ExtRuntimeError::Validation(format!(
            "{name} must be a JSON object"
        )));
    }
    Ok(Some(val))
}

fn check_gemma4_text_model_type(v: &Value, source: &str, require_present: bool) -> Result<()> {
    match v.get("model_type") {
        Some(Value::String(mt)) if matches!(mt.as_str(), "gemma4" | "gemma4_text") => Ok(()),
        Some(other) => Err(ExtRuntimeError::Validation(format!(
            "gemma4-moe: {source}.model_type {other} is not supported, expected \"gemma4\" or \"gemma4_text\""
        ))),
        None if require_present => Err(ExtRuntimeError::Validation(format!(
            "gemma4-moe: {source} missing model_type"
        ))),
        None => Ok(()),
    }
}

/// Parsed configuration for a Gemma 4 MoE `.n40pack` bundle (`ArchFamily::Gemma4MoE`).
#[derive(Debug, Clone)]
pub struct Gemma4MoEPackConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_experts: usize,
    pub top_k_experts: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<String>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: usize,
    pub head_dim: usize,
    pub global_head_dim: usize,
    pub attention_k_eq_v: bool,
    pub sliding_window: usize,
    pub vocab_size: usize,
    pub sliding_rope_theta: f64,
    pub full_rope_theta: f64,
    pub full_partial_rotary_factor: f64,
    pub rms_norm_eps: f32,
    pub final_logit_softcapping: f32,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `Gemma4MoEPackRunner::load`.
pub(crate) fn gemma4_moe_arena_requirements(
    reader: &N40PackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    Gemma4MoEPackConfig::from_pack(reader, arch)?.arena_requirements(reader)
}

impl Gemma4MoEPackConfig {
    pub fn is_full(&self, l: usize) -> bool {
        self.layer_types
            .get(l)
            .is_some_and(|s| s == "full_attention")
    }

    pub fn head_dim(&self, l: usize) -> usize {
        if self.is_full(l) {
            self.global_head_dim
        } else {
            self.head_dim
        }
    }

    pub fn kv_heads(&self, l: usize) -> usize {
        if self.is_full(l) {
            self.num_global_key_value_heads
        } else {
            self.num_key_value_heads
        }
    }

    pub fn q_dim(&self, l: usize) -> Result<usize> {
        checked_dimension(
            self.num_attention_heads.checked_mul(self.head_dim(l)),
            "Gemma 4 MoE query dimension",
        )
    }

    pub fn kv_dim(&self, l: usize) -> Result<usize> {
        checked_dimension(
            self.kv_heads(l).checked_mul(self.head_dim(l)),
            "Gemma 4 MoE key/value dimension",
        )
    }

    pub fn k_eq_v(&self, l: usize) -> bool {
        self.attention_k_eq_v && self.is_full(l)
    }

    fn attn_proj_out_dim(&self, l: usize) -> Result<usize> {
        let q_dim = self.q_dim(l)?;
        let kv_dim = self.kv_dim(l)?;
        if self.k_eq_v(l) {
            checked_dimension(q_dim.checked_add(kv_dim), "Gemma 4 MoE QK dimension")
        } else {
            checked_dimension(
                kv_dim.checked_mul(2).and_then(|n| q_dim.checked_add(n)),
                "Gemma 4 MoE QKV dimension",
            )
        }
    }

    fn moe_dims(&self) -> MoeDims {
        MoeDims {
            hidden: self.hidden_size,
            num_experts: self.num_experts,
            top_k: self.top_k_experts,
            inter: self.moe_intermediate_size,
            shared_inter: 0,
        }
    }

    fn arena_requirements(&self, reader: &N40PackArchive) -> Result<(usize, usize)> {
        let mut max_q = 0usize;
        let mut max_attn_out = 0usize;
        for l in 0..self.num_hidden_layers {
            max_q = max_q.max(self.q_dim(l)?);
            max_attn_out = max_attn_out.max(self.attn_proj_out_dim(l)?);
        }
        let dense_gu = checked_dimension(
            self.intermediate_size.checked_mul(2),
            "Gemma 4 MoE dense gate/up",
        )?;
        let moe_gu = checked_dimension(
            self.moe_intermediate_size.checked_mul(2),
            "Gemma 4 MoE expert gate/up",
        )?;
        let scale = |feature| {
            if reader.has_required_feature(feature) {
                2
            } else {
                1
            }
        };
        let a16 = scale(FEATURE_A16_S8S8_V1);
        let max_in = self
            .hidden_size
            .max(self.moe_intermediate_size)
            .next_multiple_of(128)
            .max(self.intermediate_size)
            .max(max_q);
        let max_out = self.vocab_size.max(dense_gu).max(moe_gu).max(max_attn_out);
        let max_in = checked_arena_bytes(
            max_in,
            a16 * scale(FEATURE_W6_PLANES_V1),
            "Gemma 4 MoE input arena",
        )?;
        let max_out = checked_arena_bytes(max_out, a16, "Gemma 4 MoE output arena")?;
        let (max_in, max_out) = pack_batched_arena_requirements(reader, max_in, max_out)?;
        pack_moe_chain_arena_requirements(reader, max_in, max_out)
    }

    fn from_pack(reader: &N40PackArchive, arch: &XyloArch) -> Result<Self> {
        let g4_cfg = read_optional_json(reader, "gemma4_config.json")?;
        let hf_cfg = read_optional_json(reader, "config.json")?;
        if g4_cfg.is_none() && hf_cfg.is_none() {
            return Err(ExtRuntimeError::EntryNotFound("gemma4_config.json".into()));
        }

        let hf_text = if let Some(ref hf) = hf_cfg {
            if let Some(tc) = hf.get("text_config") {
                if !tc.is_object() {
                    return Err(ExtRuntimeError::Validation(
                        "config.json: text_config must be an object".into(),
                    ));
                }
                check_gemma4_text_model_type(hf, "config.json", false)?;
                check_gemma4_text_model_type(tc, "config.json.text_config", true)?;
                Some(tc)
            } else {
                check_gemma4_text_model_type(hf, "config.json", true)?;
                Some(hf)
            }
        } else {
            None
        };
        if let Some(ref g4) = g4_cfg {
            check_gemma4_text_model_type(g4, "gemma4_config.json", false)?;
        }

        // Primary config lookup prefers `gemma4_config.json` (dense Gemma 4 pack convention)
        // and falls back to `config.json` (`text_config` or flat `gemma4_text`).
        let sources: Vec<&Value> = g4_cfg.iter().chain(hf_text).collect();

        // Require `enable_moe_block: true` in whichever config carries it, and never accept
        // `enable_moe_block: false` or a config.json without `enable_moe_block: true`.
        let mut saw_enable_moe = false;
        for src in &sources {
            if let Some(flag) = opt_bool(src, "enable_moe_block")? {
                if !flag {
                    return Err(ExtRuntimeError::Validation(
                        "gemma4-moe: enable_moe_block must be true".into(),
                    ));
                }
                saw_enable_moe = true;
            }
        }
        // "vision" only opens the mask of the vision tower; "all" would change the text model.
        for src in &sources {
            if src
                .get("use_bidirectional_attention")
                .is_some_and(|v| v == "all" || v == true)
            {
                return Err(ExtRuntimeError::Validation(
                    "gemma4-moe: use_bidirectional_attention \"all\" is not supported".into(),
                ));
            }
        }
        if hf_text.is_some() && !saw_enable_moe {
            return Err(ExtRuntimeError::Validation(
                "gemma4-moe: config.json must set enable_moe_block to true".into(),
            ));
        }

        let get_usize = |key: &str| -> Result<Option<usize>> {
            let mut found: Option<usize> = None;
            for src in &sources {
                if let Some(val) = opt_usize(src, key)? {
                    if let Some(prev) = found
                        && prev != val
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "gemma4-moe: config mismatch for '{key}': {prev} vs {val}"
                        )));
                    }
                    found = Some(val);
                }
            }
            Ok(found)
        };
        let req_pos_usize = |key: &str| -> Result<usize> {
            get_usize(key)?.filter(|&n| n > 0).ok_or_else(|| {
                ExtRuntimeError::Validation(format!("config field '{key}' must be positive"))
            })
        };
        let get_f64 = |key: &str| -> Result<Option<f64>> {
            let mut found: Option<f64> = None;
            for src in &sources {
                if let Some(val) = opt_f64(src, key)? {
                    if let Some(prev) = found
                        && prev != val
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "gemma4-moe: config mismatch for '{key}': {prev} vs {val}"
                        )));
                    }
                    found = Some(val);
                }
            }
            Ok(found)
        };
        let get_bool = |key: &str| -> Result<Option<bool>> {
            let mut found: Option<bool> = None;
            for src in &sources {
                if let Some(val) = opt_bool(src, key)? {
                    if let Some(prev) = found
                        && prev != val
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "gemma4-moe: config mismatch for '{key}': {prev} vs {val}"
                        )));
                    }
                    found = Some(val);
                }
            }
            Ok(found)
        };

        // Settings this runner does not implement: refuse them up front.
        for src in &sources {
            for key in ["hidden_activation", "hidden_act"] {
                if let Some(val) = src.get(key)
                    && !val.is_null()
                    && val.as_str() != Some("gelu_pytorch_tanh")
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "gemma4-moe: {key} {val} is not supported, only \"gelu_pytorch_tanh\""
                    )));
                }
            }
            if opt_bool(src, "attention_bias")?.unwrap_or(false) {
                return Err(ExtRuntimeError::Validation(
                    "gemma4-moe: attention_bias true is not supported".into(),
                ));
            }
            if opt_bool(src, "use_double_wide_mlp")?.unwrap_or(false) {
                return Err(ExtRuntimeError::Validation(
                    "gemma4-moe: use_double_wide_mlp true is not supported".into(),
                ));
            }
            if opt_usize(src, "num_kv_shared_layers")?.unwrap_or(0) != 0 {
                return Err(ExtRuntimeError::Validation(
                    "gemma4-moe: num_kv_shared_layers != 0 is not supported".into(),
                ));
            }
            if opt_usize(src, "hidden_size_per_layer_input")?.unwrap_or(0) != 0 {
                return Err(ExtRuntimeError::Validation(
                    "gemma4-moe: hidden_size_per_layer_input != 0 is not supported".into(),
                ));
            }
        }

        let hidden_size = req_pos_usize("hidden_size")?;
        let intermediate_size = req_pos_usize("intermediate_size")?;
        let moe_intermediate_size = req_pos_usize("moe_intermediate_size")?;
        let num_experts = req_pos_usize("num_experts")?;
        let top_k_experts = match get_usize("top_k_experts")? {
            Some(k) => k,
            None => get_usize("num_experts_per_tok")?.unwrap_or(0),
        };
        if top_k_experts == 0 || top_k_experts > num_experts {
            return Err(ExtRuntimeError::Validation(format!(
                "gemma4-moe: top_k_experts {top_k_experts} must be in 1..={num_experts}"
            )));
        }
        // A reduced pack's gemma4_config.json counts its own layers, config.json the original's.
        let mut counts = Vec::new();
        for src in &sources {
            counts.extend(opt_usize(src, "num_hidden_layers")?);
        }
        let cfg_layers = match counts.first() {
            Some(&n) if n > 0 && counts.iter().all(|&all| n <= all) => n,
            _ => {
                return Err(ExtRuntimeError::Validation(format!(
                    "gemma4-moe: num_hidden_layers {counts:?} must be positive, and the pack's own count at most the original's"
                )));
            }
        };
        // A reduced test pack may hold only the first layers.
        let num_hidden_layers = match arch.num_hidden_layers {
            Some(n) if n > 0 && (n as usize) <= cfg_layers => n as usize,
            _ => cfg_layers,
        };
        if num_hidden_layers > reader.manifest().entries.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "num_hidden_layers {num_hidden_layers} exceeds the pack's {} entries",
                reader.manifest().entries.len()
            )));
        }

        let raw_layer_types = sources
            .iter()
            .find_map(|s| s.get("layer_types").and_then(Value::as_array))
            .ok_or_else(|| {
                ExtRuntimeError::Validation("gemma4-moe: missing layer_types array".into())
            })?;
        if raw_layer_types.len() < num_hidden_layers {
            return Err(ExtRuntimeError::Validation(
                "gemma4-moe: layer_types does not cover every layer".into(),
            ));
        }
        let mut layer_types = Vec::with_capacity(num_hidden_layers);
        for item in &raw_layer_types[..num_hidden_layers] {
            match item.as_str() {
                Some("sliding_attention") => layer_types.push("sliding_attention".to_owned()),
                Some("full_attention") => layer_types.push("full_attention".to_owned()),
                _ => {
                    return Err(ExtRuntimeError::Validation(format!(
                        "gemma4-moe: layer type {item} is not supported"
                    )));
                }
            }
        }
        let has_sliding = layer_types.iter().any(|t| t == "sliding_attention");
        let has_full = layer_types.iter().any(|t| t == "full_attention");

        let num_attention_heads = req_pos_usize("num_attention_heads")?;
        let num_key_value_heads = req_pos_usize("num_key_value_heads")?;
        let num_global_key_value_heads =
            get_usize("num_global_key_value_heads")?.unwrap_or(num_key_value_heads);
        let head_dim = req_pos_usize("head_dim")?;
        let global_head_dim = get_usize("global_head_dim")?.unwrap_or(head_dim);
        if num_global_key_value_heads == 0
            || global_head_dim == 0
            || !head_dim.is_multiple_of(2)
            || !global_head_dim.is_multiple_of(2)
            || !num_attention_heads.is_multiple_of(num_key_value_heads)
            || !num_attention_heads.is_multiple_of(num_global_key_value_heads)
        {
            return Err(ExtRuntimeError::Validation(
                "gemma4-moe: head dims must be positive and even, and num_attention_heads a multiple of KV heads".into(),
            ));
        }
        let attention_k_eq_v = get_bool("attention_k_eq_v")?.unwrap_or(false);
        let sliding_window = get_usize("sliding_window")?.unwrap_or(0);
        if has_sliding && sliding_window == 0 {
            return Err(ExtRuntimeError::Validation(
                "gemma4-moe: sliding_window must be positive when sliding_attention layers exist"
                    .into(),
            ));
        }
        let vocab_size = req_pos_usize("vocab_size")?;

        // RoPE parameters: accept flat `gemma4_config.json` fields or HF `rope_parameters`.
        let rope_params = sources
            .iter()
            .find_map(|s| s.get("rope_parameters").filter(|v| !v.is_null()));
        let mut sliding_rope_theta = get_f64("sliding_rope_theta")?;
        let mut full_rope_theta = get_f64("full_rope_theta")?;
        let mut full_partial_rotary_factor = get_f64("full_partial_rotary_factor")?;
        if let Some(rp) = rope_params {
            let obj = rp.as_object().ok_or_else(|| {
                ExtRuntimeError::Validation("gemma4-moe: rope_parameters must be an object".into())
            })?;
            for key in obj.keys() {
                if !matches!(key.as_str(), "sliding_attention" | "full_attention") {
                    return Err(ExtRuntimeError::Validation(format!(
                        "gemma4-moe: unsupported rope_parameters key '{key}'"
                    )));
                }
            }
            if let Some(sl) = obj.get("sliding_attention") {
                if !sl.is_object() {
                    return Err(ExtRuntimeError::Validation(
                        "gemma4-moe: rope_parameters.sliding_attention must be an object".into(),
                    ));
                }
                if let Some(rt) = sl.get("rope_type").and_then(Value::as_str)
                    && rt != "default"
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "gemma4-moe: unsupported sliding rope_type '{rt}'"
                    )));
                }
                if let Some(prf) = opt_f64(sl, "partial_rotary_factor")?
                    && prf != 1.0
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "gemma4-moe: sliding partial_rotary_factor {prf} is not supported"
                    )));
                }
                if let Some(theta) = opt_f64(sl, "rope_theta")? {
                    if let Some(prev) = sliding_rope_theta
                        && prev != theta
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "gemma4-moe: sliding_rope_theta {prev} != rope_parameters {theta}"
                        )));
                    }
                    sliding_rope_theta = Some(theta);
                }
            }
            if let Some(fl) = obj.get("full_attention") {
                if !fl.is_object() {
                    return Err(ExtRuntimeError::Validation(
                        "gemma4-moe: rope_parameters.full_attention must be an object".into(),
                    ));
                }
                if let Some(rt) = fl.get("rope_type").and_then(Value::as_str)
                    && !matches!(rt, "proportional" | "default")
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "gemma4-moe: unsupported full rope_type '{rt}'"
                    )));
                }
                if let Some(theta) = opt_f64(fl, "rope_theta")? {
                    if let Some(prev) = full_rope_theta
                        && prev != theta
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "gemma4-moe: full_rope_theta {prev} != rope_parameters {theta}"
                        )));
                    }
                    full_rope_theta = Some(theta);
                }
                if let Some(prf) = opt_f64(fl, "partial_rotary_factor")? {
                    if let Some(prev) = full_partial_rotary_factor
                        && prev != prf
                    {
                        return Err(ExtRuntimeError::Validation(format!(
                            "gemma4-moe: full_partial_rotary_factor {prev} != rope_parameters {prf}"
                        )));
                    }
                    full_partial_rotary_factor = Some(prf);
                }
            }
        }
        let sliding_rope_theta = match sliding_rope_theta {
            Some(t) if t > 0.0 => t,
            Some(t) => {
                return Err(ExtRuntimeError::Validation(format!(
                    "gemma4-moe: sliding_rope_theta {t} must be positive"
                )));
            }
            None if !has_sliding => 10_000.0,
            None => {
                return Err(ExtRuntimeError::Validation(
                    "gemma4-moe: missing sliding_rope_theta".into(),
                ));
            }
        };
        let full_rope_theta = match full_rope_theta {
            Some(t) if t > 0.0 => t,
            Some(t) => {
                return Err(ExtRuntimeError::Validation(format!(
                    "gemma4-moe: full_rope_theta {t} must be positive"
                )));
            }
            None if !has_full => 1_000_000.0,
            None => {
                return Err(ExtRuntimeError::Validation(
                    "gemma4-moe: missing full_rope_theta".into(),
                ));
            }
        };
        let full_partial_rotary_factor = full_partial_rotary_factor.unwrap_or(1.0);
        if !(full_partial_rotary_factor > 0.0 && full_partial_rotary_factor <= 1.0) {
            return Err(ExtRuntimeError::Validation(format!(
                "gemma4-moe: full_partial_rotary_factor {full_partial_rotary_factor} must be in (0, 1]"
            )));
        }

        let rms_norm_eps = get_f64("rms_norm_eps")?
            .filter(|&x| x > 0.0)
            .ok_or_else(|| {
                ExtRuntimeError::Validation("config field 'rms_norm_eps' must be positive".into())
            })? as f32;
        let final_logit_softcapping = get_f64("final_logit_softcapping")?.unwrap_or(0.0);
        if final_logit_softcapping < 0.0 {
            return Err(ExtRuntimeError::Validation(format!(
                "gemma4-moe: final_logit_softcapping {final_logit_softcapping} must be non-negative"
            )));
        }
        let final_logit_softcapping = final_logit_softcapping as f32;

        let bos_token_id = sources
            .iter()
            .filter_map(|s| opt_u32(s, "bos_token_id").transpose())
            .next()
            .transpose()?
            .or(arch.bos_token_id);

        let mut eos_token_ids = arch.eos_token_ids.clone();
        if let Some(ref g4) = g4_cfg {
            if let Some(val) = g4.get("eos_token_ids") {
                push_eos_value(val, "eos_token_ids", &mut eos_token_ids)?;
            }
            if let Some(val) = g4.get("eos_token_id") {
                push_eos_value(val, "eos_token_id", &mut eos_token_ids)?;
            }
        }
        if let Some(ref hf) = hf_cfg {
            if let Some(val) = hf.get("eos_token_id") {
                push_eos_value(val, "eos_token_id", &mut eos_token_ids)?;
            }
            if let Some(tc) = hf.get("text_config")
                && let Some(val) = tc.get("eos_token_id")
            {
                push_eos_value(val, "text_config.eos_token_id", &mut eos_token_ids)?;
            }
        }

        let model_name = g4_cfg
            .as_ref()
            .and_then(|v| v.get("model_name"))
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| arch.model_name.clone())
            .unwrap_or_else(|| "gemma4-moe".to_owned());

        Ok(Self {
            model_name,
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_experts,
            top_k_experts,
            num_hidden_layers,
            layer_types,
            num_attention_heads,
            num_key_value_heads,
            num_global_key_value_heads,
            head_dim,
            global_head_dim,
            attention_k_eq_v,
            sliding_window,
            vocab_size,
            sliding_rope_theta,
            full_rope_theta,
            full_partial_rotary_factor,
            rms_norm_eps,
            final_logit_softcapping,
            bos_token_id,
            eos_token_ids,
        })
    }

    fn plan_layer(&self, entries: &mut PackEntries<'_>, l: usize) -> Result<LayerPlan> {
        let prefix = format!("layer_{l:02}_");
        let h = self.hidden_size;
        let is_full = self.is_full(l);
        let k_eq_v = self.k_eq_v(l);
        let q_dim = self.q_dim(l)?;
        let kv_dim = self.kv_dim(l)?;
        let head_dim = self.head_dim(l);
        let inter = self.intermediate_size;

        let in_ln = entries.read_tensor(&format!("{prefix}input_layernorm"), &[h])?;
        let q_norm = entries.read_tensor(&format!("{prefix}q_norm"), &[head_dim])?;
        let k_norm = entries.read_tensor(&format!("{prefix}k_norm"), &[head_dim])?;

        let attn_kind = if k_eq_v {
            let qk_name = format!("{prefix}qk_proj");
            if has_proj_entry(entries.reader, &qk_name) {
                entries.projection(&qk_name, h, q_dim + kv_dim)?;
                AttnProjKind::FusedQk
            } else {
                entries.projection(&format!("{prefix}q_proj"), h, q_dim)?;
                entries.projection(&format!("{prefix}k_proj"), h, kv_dim)?;
                AttnProjKind::SeparateQk
            }
        } else {
            let qkv_name = format!("{prefix}qkv_proj");
            if has_proj_entry(entries.reader, &qkv_name) {
                entries.projection(&qkv_name, h, q_dim + 2 * kv_dim)?;
                AttnProjKind::FusedQkv
            } else {
                entries.projection(&format!("{prefix}q_proj"), h, q_dim)?;
                entries.projection(&format!("{prefix}k_proj"), h, kv_dim)?;
                entries.projection(&format!("{prefix}v_proj"), h, kv_dim)?;
                AttnProjKind::SeparateQkv
            }
        };

        entries.projection(&format!("{prefix}o_proj"), q_dim, h)?;
        let o_smooth_inv = entries.read_tensor_opt(&format!("{prefix}o_smooth_inv"), &[q_dim])?;
        let post_attn_ln =
            entries.read_tensor(&format!("{prefix}post_attention_layernorm"), &[h])?;
        let pre_ff_ln = entries.read_tensor(&format!("{prefix}pre_feedforward_layernorm"), &[h])?;

        let gate_up_name = format!("{prefix}gate_up_proj");
        let fused_gate_up = if has_proj_entry(entries.reader, &gate_up_name) {
            entries.projection(&gate_up_name, h, 2 * inter)?;
            true
        } else {
            entries.projection(&format!("{prefix}gate_proj"), h, inter)?;
            entries.projection(&format!("{prefix}up_proj"), h, inter)?;
            false
        };
        entries
            .projection(&format!("{prefix}down_proj"), inter, h)
            .map_err(|e| match inter % 128 {
                0 => e,
                _ => ExtRuntimeError::Validation(format!(
                    "{e}; the dense down_proj with {inter} inputs needs 8-bit weights, because 6 bits \
                     take a multiple of 128"
                )),
            })?;
        let down_smooth_inv =
            entries.read_tensor_opt(&format!("{prefix}down_smooth_inv"), &[inter])?;

        let post_ff_ln_1 =
            entries.read_tensor(&format!("{prefix}post_feedforward_layernorm_1"), &[h])?;
        let pre_ff_ln_2 =
            entries.read_tensor(&format!("{prefix}pre_feedforward_layernorm_2"), &[h])?;
        let post_ff_ln_2 =
            entries.read_tensor(&format!("{prefix}post_feedforward_layernorm_2"), &[h])?;
        let post_ff_ln =
            entries.read_tensor(&format!("{prefix}post_feedforward_layernorm"), &[h])?;
        let layer_scalar_vec = entries.read_tensor(&format!("{prefix}layer_scalar"), &[1])?;
        let layer_scalar = layer_scalar_vec[0];
        if !layer_scalar.is_finite() {
            return Err(ExtRuntimeError::Validation(format!(
                "{prefix}layer_scalar must be finite, got {layer_scalar}"
            )));
        }

        let moe = MoeLayerPlan::read_gemma4(
            entries.reader,
            l,
            self.moe_dims(),
            self.rms_norm_eps,
            &mut entries.used,
        )?;

        Ok(LayerPlan {
            is_full,
            q_dim,
            kv_dim,
            head_dim,
            attn_kind,
            fused_gate_up,
            in_ln,
            q_norm,
            k_norm,
            o_smooth_inv,
            post_attn_ln,
            pre_ff_ln,
            down_smooth_inv,
            post_ff_ln_1,
            pre_ff_ln_2,
            post_ff_ln_2,
            post_ff_ln,
            layer_scalar,
            moe,
        })
    }
}

/// Projection names and host tensors consumed by the load plan.
struct PackEntries<'a> {
    reader: &'a N40PackArchive,
    used: BTreeSet<&'a str>,
}

impl<'a> PackEntries<'a> {
    fn projection(&mut self, name: &str, k: usize, n: usize) -> Result<()> {
        self.used
            .extend(validate_proj_entry(self.reader, name, k, n)?);
        Ok(())
    }

    fn tensor_meta(&mut self, name: &str, shape: &[usize]) -> Result<&'a BundleEntryMeta> {
        let entry = self
            .reader
            .manifest()
            .find_entry(name)
            .ok_or_else(|| ExtRuntimeError::EntryNotFound(name.to_owned()))?;
        if entry.kind != EntryKind::HostTensor {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: expected a host tensor, got {:?}",
                entry.kind
            )));
        }
        if !entry
            .shape
            .iter()
            .copied()
            .eq(shape.iter().map(|&d| d as u64))
        {
            return Err(ExtRuntimeError::Validation(format!(
                "{name}: tensor shape {:?}, expected {shape:?}",
                entry.shape
            )));
        }
        self.used.insert(entry.name.as_str());
        Ok(entry)
    }

    fn read_tensor(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        self.tensor_meta(name, shape)?;
        let len = checked_dimension(
            shape
                .iter()
                .try_fold(1usize, |len, dim| len.checked_mul(*dim)),
            name,
        )?;
        let data = read_host_f32(self.reader, name)?;
        validate_length(name, "element", data.len(), len)?;
        Ok(data)
    }

    fn read_tensor_opt(&mut self, name: &str, shape: &[usize]) -> Result<Option<Vec<f32>>> {
        if self.reader.manifest().find_entry(name).is_none() {
            return Ok(None);
        }
        self.read_tensor(name, shape).map(Some)
    }

    fn reject_unused(&self) -> Result<()> {
        for entry in &self.reader.manifest().entries {
            let auxiliary = matches!(
                (entry.kind, entry.name.as_str()),
                (EntryKind::Tokenizer, "tokenizer.json")
                    | (EntryKind::ChatTemplate, "chat_template.jinja")
                    | (
                        EntryKind::Config,
                        "gemma4_config.json"
                            | "config.json"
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

#[derive(Clone, Copy)]
enum AttnProjKind {
    FusedQk,
    SeparateQk,
    FusedQkv,
    SeparateQkv,
}

enum Gemma4MoEAttnProj {
    FusedQk(ShardedProj),
    SeparateQk {
        q: ShardedProj,
        k: ShardedProj,
    },
    FusedQkv(ShardedProj),
    SeparateQkv {
        q: ShardedProj,
        k: ShardedProj,
        v: ShardedProj,
    },
}

struct LayerPlan {
    is_full: bool,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    attn_kind: AttnProjKind,
    fused_gate_up: bool,
    in_ln: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o_smooth_inv: Option<Vec<f32>>,
    post_attn_ln: Vec<f32>,
    pre_ff_ln: Vec<f32>,
    down_smooth_inv: Option<Vec<f32>>,
    post_ff_ln_1: Vec<f32>,
    pre_ff_ln_2: Vec<f32>,
    post_ff_ln_2: Vec<f32>,
    post_ff_ln: Vec<f32>,
    layer_scalar: f32,
    moe: MoeLayerPlan,
}

struct Gemma4MoELayer {
    is_full: bool,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    in_ln: Vec<f32>,
    attn_proj: Gemma4MoEAttnProj,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    post_attn_ln: Vec<f32>,
    pre_ff_ln: Vec<f32>,
    gate_up: MlpGateUp,
    down_proj: ShardedProj,
    down_smooth_inv: Option<Vec<f32>>,
    post_ff_ln_1: Vec<f32>,
    pre_ff_ln_2: Vec<f32>,
    moe: MoeLayerDispatch,
    post_ff_ln_2: Vec<f32>,
    post_ff_ln: Vec<f32>,
    layer_scalar: f32,
}

impl Gemma4MoELayer {
    fn has_prefill_programs(&self) -> bool {
        let wide = |p: &ShardedProj| p.has_batched_variant_for(MOE_PREFILL_BLOCK_ROWS);
        let attention = match &self.attn_proj {
            Gemma4MoEAttnProj::FusedQk(p) | Gemma4MoEAttnProj::FusedQkv(p) => wide(p),
            Gemma4MoEAttnProj::SeparateQk { q, k } => wide(q) && wide(k),
            Gemma4MoEAttnProj::SeparateQkv { q, k, v } => wide(q) && wide(k) && wide(v),
        };
        let gate_up = match &self.gate_up {
            MlpGateUp::Fused(p) => wide(p),
            MlpGateUp::Separate { gate, up } => wide(gate) && wide(up),
        };
        attention
            && gate_up
            && wide(&self.o_proj)
            && wide(&self.down_proj)
            && self.moe.has_row_batches()
    }
}

struct PrefillChunk {
    hidden: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv: Vec<f32>,
    projection_part: Vec<f32>,
    attn: Vec<f32>,
    gate_up: Vec<f32>,
    act: Vec<f32>,
    output: Vec<f32>,
    mlp: Vec<f32>,
}

impl PrefillChunk {
    fn new(runner: &Gemma4MoEPackRunner, rows: usize) -> Result<Self> {
        let h = runner.cfg.hidden_size;
        let inter = runner.cfg.intermediate_size;
        let sc = &runner.scratch;
        let buffer = |width: usize, name| {
            zeroed_f32(checked_dimension(rows.checked_mul(width), name)?, name)
        };
        Ok(Self {
            hidden: buffer(h, "gemma4-moe prefill hidden")?,
            xn_rot: buffer(h, "gemma4-moe prefill xn_rot")?,
            qkv: buffer(sc.qkv_buf.len(), "gemma4-moe prefill qkv")?,
            projection_part: buffer(sc.qkv_buf.len(), "gemma4-moe prefill projection part")?,
            attn: buffer(sc.attn_buf.len(), "gemma4-moe prefill attention")?,
            gate_up: buffer(2 * inter, "gemma4-moe prefill gate/up")?,
            act: buffer(inter, "gemma4-moe prefill activation")?,
            output: buffer(h, "gemma4-moe prefill output")?,
            mlp: buffer(h, "gemma4-moe prefill dense MLP")?,
        })
    }
}

struct Gemma4MoEScratch {
    hidden: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    o_buf: Vec<f32>,
    gu_buf: Vec<f32>,
    act_buf: Vec<f32>,
    down_buf: Vec<f32>,
    mlp_out: Vec<f32>,
    moe_raw: Vec<f32>,
    moe_out: Vec<f32>,
    scores_buf: Vec<f32>,
    moe: MoeScratch,
    logits: Vec<f32>,
}

/// Multi-core `.n40pack` runner for Gemma 4 MoE (`ArchFamily::Gemma4MoE`).
pub struct Gemma4MoEPackRunner {
    pub(crate) chat_template: PackChatTemplate,
    cfg: Gemma4MoEPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn Npu40Device>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<Gemma4MoELayer>,
    kv_caches: Vec<FlatKvCache>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    rope_sliding: RopeTable,
    rope_full: RopeTable,
    scratch: Gemma4MoEScratch,
    prefill_rows: usize,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Gemma4MoEPackRunner {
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

impl Gemma4MoEPackRunner {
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
        let reader = N40PackArchive::open(pack_path)?;
        check_lm_head_bank_spans(&reader, &opts.backend)?;
        check_pack_relocs(&reader, &opts.backend)?;
        drop(reader);
        Self::load_with_trace_file(pack_path, opts, trace_file)
    }

    pub(crate) fn load_with_trace_file(
        pack_path: &Path,
        opts: PackLlmOptions,
        trace_file: Option<DispatchTraceFile>,
    ) -> Result<Self> {
        if opts.max_seq_len == 0 {
            return Err(ExtRuntimeError::Validation(
                "max_seq_len must be positive".into(),
            ));
        }
        if opts.expert_budget_mib.is_some() {
            return Err(ExtRuntimeError::Validation(
                "--expert-budget-mib is not supported for Gemma4MoE packs yet".into(),
            ));
        }
        let t_load = Instant::now();
        let reader = N40PackArchive::open(pack_path)?;
        reader.require_npu40_target()?;
        let arch = reader
            .xylo_ext()
            .xylo_arch
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("n40pack missing xylo_arch".into()))?;
        if arch.family != ArchFamily::Gemma4MoE {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Gemma4MoE in {}, got {:?}",
                pack_path.display(),
                arch.family
            )));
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

        let mut cfg = Gemma4MoEPackConfig::from_pack(&reader, arch)?;
        extend_generation_eos(&reader, &mut cfg.eos_token_ids)?;
        let chat_template = ChatTemplate::for_pack(&reader);
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;

        let mut entries = PackEntries {
            reader: &reader,
            used: BTreeSet::new(),
        };
        if reader.manifest().find_entry("hadamard_max_block").is_some() {
            entries.tensor_meta("hadamard_max_block", &[1])?;
        }
        let hadamard_blk = parse_hadamard_max_block(&reader)?;
        let embed_meta = entries.tensor_meta("embed_tokens", &[cfg.vocab_size, h])?;
        if matches!(
            embed_meta.dtype,
            Some(HostTensorDtype::Q8 | HostTensorDtype::Q4)
        ) {
            entries.tensor_meta("embed_tokens_scales", &[cfg.vocab_size])?;
        }
        let embed_tokens = read_host_table(
            &reader,
            "embed_tokens",
            "embed_tokens_scales",
            h,
            cfg.vocab_size,
        )?;
        let final_norm = entries.read_tensor("final_norm", &[h])?;

        // Validate every projection, host tensor, and expert bank before opening any device.
        entries.projection("lm_head", h, cfg.vocab_size)?;
        let mut plans = Vec::with_capacity(cfg.num_hidden_layers);
        let mut max_q = 0usize;
        let mut max_kv = 0usize;
        for l in 0..cfg.num_hidden_layers {
            let plan = cfg.plan_layer(&mut entries, l)?;
            let (plan_in, plan_out) = plan.moe.max_io_bytes();
            if plan_in > max_in || plan_out > max_out {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer {l}: expert transfers of {plan_in} and {plan_out} B exceed the I/O buffers ({max_in} and {max_out} B)"
                )));
            }
            max_q = max_q.max(plan.q_dim);
            max_kv = max_kv.max(plan.kv_dim);
            plans.push(plan);
        }
        entries.reject_unused()?;

        let qkv_buf_len = checked_dimension(
            max_kv.checked_mul(2).and_then(|n| max_q.checked_add(n)),
            "Gemma 4 MoE QKV buffer",
        )?;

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

        let load_proj = |alloc: &mut BankAllocator, name: &str, k, n| -> Result<ShardedProj> {
            let p = load_sharded_proj(
                &reader,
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
        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);

        for (l, plan) in plans.into_iter().enumerate() {
            let name = |suffix: &str| format!("layer_{l:02}_{suffix}");
            let attn_proj = match plan.attn_kind {
                AttnProjKind::FusedQk => Gemma4MoEAttnProj::FusedQk(load_proj(
                    &mut alloc,
                    &name("qk_proj"),
                    h,
                    plan.q_dim + plan.kv_dim,
                )?),
                AttnProjKind::SeparateQk => Gemma4MoEAttnProj::SeparateQk {
                    q: load_proj(&mut alloc, &name("q_proj"), h, plan.q_dim)?,
                    k: load_proj(&mut alloc, &name("k_proj"), h, plan.kv_dim)?,
                },
                AttnProjKind::FusedQkv => Gemma4MoEAttnProj::FusedQkv(load_proj(
                    &mut alloc,
                    &name("qkv_proj"),
                    h,
                    plan.q_dim + 2 * plan.kv_dim,
                )?),
                AttnProjKind::SeparateQkv => Gemma4MoEAttnProj::SeparateQkv {
                    q: load_proj(&mut alloc, &name("q_proj"), h, plan.q_dim)?,
                    k: load_proj(&mut alloc, &name("k_proj"), h, plan.kv_dim)?,
                    v: load_proj(&mut alloc, &name("v_proj"), h, plan.kv_dim)?,
                },
            };
            let o_proj = load_proj(&mut alloc, &name("o_proj"), plan.q_dim, h)?;
            let gate_up = if plan.fused_gate_up {
                MlpGateUp::Fused(load_proj(&mut alloc, &name("gate_up_proj"), h, 2 * inter)?)
            } else {
                MlpGateUp::Separate {
                    gate: load_proj(&mut alloc, &name("gate_proj"), h, inter)?,
                    up: load_proj(&mut alloc, &name("up_proj"), h, inter)?,
                }
            };
            let down_proj = load_proj(&mut alloc, &name("down_proj"), inter, h)?;
            let moe = MoeLayerDispatch::load(
                &reader,
                plan.moe,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;

            let kv = if opts.kv_compact {
                FlatKvCache::new_compact(opts.max_seq_len, cfg.kv_heads(l), plan.head_dim)?
            } else {
                FlatKvCache::new(opts.max_seq_len, cfg.kv_heads(l), plan.head_dim)?
            };
            kv_caches.push(kv);

            layers.push(Gemma4MoELayer {
                is_full: plan.is_full,
                q_dim: plan.q_dim,
                kv_dim: plan.kv_dim,
                head_dim: plan.head_dim,
                in_ln: plan.in_ln,
                attn_proj,
                q_norm: plan.q_norm,
                k_norm: plan.k_norm,
                o_proj,
                o_smooth_inv: plan.o_smooth_inv,
                post_attn_ln: plan.post_attn_ln,
                pre_ff_ln: plan.pre_ff_ln,
                gate_up,
                down_proj,
                down_smooth_inv: plan.down_smooth_inv,
                post_ff_ln_1: plan.post_ff_ln_1,
                pre_ff_ln_2: plan.pre_ff_ln_2,
                moe,
                post_ff_ln_2: plan.post_ff_ln_2,
                post_ff_ln: plan.post_ff_ln,
                layer_scalar: plan.layer_scalar,
            });
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.vocab_size)?;
        let mut prefill_rows = 1;
        if reader.has_required_feature(FEATURE_BATCHED_GEMM_V1)
            && reader.has_required_feature(FEATURE_VARIANT_IO_V1)
            && layers.iter().all(Gemma4MoELayer::has_prefill_programs)
            && MoeLayerDispatch::place_row_batches(
                layers.iter_mut().map(|layer| &mut layer.moe),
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
            layers.iter_mut().map(|layer| &mut layer.moe),
            dev.as_ref(),
            &mut alloc,
            opts.verbose,
        )?;
        let rope_sliding =
            RopeTable::new(opts.max_seq_len, cfg.head_dim, cfg.sliding_rope_theta, None)?;
        let rope_full = RopeTable::new(
            opts.max_seq_len,
            cfg.global_head_dim,
            cfg.full_rope_theta,
            Some(cfg.full_partial_rotary_factor),
        )?;

        let scratch = Gemma4MoEScratch {
            hidden: zeroed_f32(h, "gemma4-moe hidden")?,
            xn_rot: zeroed_f32(h, "gemma4-moe xn_rot")?,
            qkv_buf: zeroed_f32(qkv_buf_len, "gemma4-moe qkv_buf")?,
            attn_buf: zeroed_f32(max_q, "gemma4-moe attn_buf")?,
            o_buf: zeroed_f32(h, "gemma4-moe o_buf")?,
            gu_buf: zeroed_f32(
                checked_dimension(inter.checked_mul(2), "gemma4-moe gu_buf")?,
                "gemma4-moe gu_buf",
            )?,
            act_buf: zeroed_f32(inter, "gemma4-moe act_buf")?,
            down_buf: zeroed_f32(h, "gemma4-moe down_buf")?,
            mlp_out: zeroed_f32(h, "gemma4-moe mlp_out")?,
            moe_raw: zeroed_f32(h, "gemma4-moe moe_raw")?,
            moe_out: zeroed_f32(h, "gemma4-moe moe_out")?,
            scores_buf: zeroed_f32(opts.max_seq_len, "gemma4-moe scores")?,
            moe: MoeScratch::new_gemma4(cfg.moe_dims()),
            logits: zeroed_f32(cfg.vocab_size, "gemma4-moe logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (Gemma4MoE, runtime=npu40-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                alloc.total_allocated as f64 / (1024.0 * 1024.0),
            );
            MoeLayerDispatch::report_input_reuse(layers.iter().map(|layer| &layer.moe));
        }

        Ok(Self {
            chat_template,
            cfg,
            opts,
            dev,
            io,
            tokenizer,
            embed_tokens,
            hadamard_blk,
            layers,
            kv_caches,
            final_norm,
            lm_head,
            rope_sliding,
            rope_full,
            scratch,
            prefill_rows,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn config(&self) -> &Gemma4MoEPackConfig {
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

    /// Format one user turn using the Gemma 4 IT template.
    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        let default_stub = match &self.chat_template {
            Ok(ChatPrompt {
                template: ChatTemplate::Gemma4 { default_stub },
                ..
            }) => *default_stub,
            _ => true,
        };
        format_gemma4_chat(
            user_prompt,
            Gemma4Thinking::resolve(default_stub, thought_stub),
        )
    }

    /// Format and tokenize a Gemma 4 IT user turn, keeping user text from injecting special
    /// tokens such as a second `<bos>`.
    pub fn build_chat_prompt_ids(
        &self,
        user_prompt: &str,
        thought_stub: Option<bool>,
    ) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| ExtRuntimeError::Validation("pack missing tokenizer.json".into()))?;
        let prompt = ChatTemplate::require(&self.chat_template)?;
        prompt.check_thinking(thought_stub)?;
        let default_stub = match prompt.template {
            ChatTemplate::Gemma4 { default_stub } => default_stub,
            _ => {
                return Err(ExtRuntimeError::Validation(
                    "expected a Gemma 4 chat template for prompt assembly".into(),
                ));
            }
        };
        encode_gemma4_chat(
            tok,
            user_prompt,
            0,
            0,
            Gemma4Thinking::resolve(default_stub, thought_stub),
            self.bos_token_id(),
        )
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
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.rms_norm_eps;
        let emb_scale = (h as f32).sqrt();
        let hblk = self.hadamard_blk;
        let n_heads = self.cfg.num_attention_heads;

        let sc = &mut self.scratch;
        self.embed_tokens
            .decode_row_scaled(token_id, emb_scale, &mut sc.hidden);

        for (l, layer) in self.layers.iter_mut().enumerate() {
            let q_dim = layer.q_dim;
            let kv_dim = layer.kv_dim;
            let hd = layer.head_dim;

            // 1. Attention block (same order and math as dense Gemma 4).
            rms_norm_into(&sc.hidden, &layer.in_ln, eps, &mut sc.xn_rot);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }
            let rope = if layer.is_full {
                &self.rope_full
            } else {
                &self.rope_sliding
            };
            let sw = if layer.is_full {
                None
            } else {
                Some(self.cfg.sliding_window)
            };

            let copy_k_to_v = match &layer.attn_proj {
                Gemma4MoEAttnProj::FusedQk(qkp) => {
                    run_sharded_proj::<TRACE>(
                        qkp,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim + kv_dim],
                        npu_ns,
                    )?;
                    true
                }
                Gemma4MoEAttnProj::SeparateQk { q, k } => {
                    run_sharded_proj::<TRACE>(
                        q,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        k,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                        npu_ns,
                    )?;
                    true
                }
                Gemma4MoEAttnProj::FusedQkv(qkvp) => {
                    run_sharded_proj::<TRACE>(
                        qkvp,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim + 2 * kv_dim],
                        npu_ns,
                    )?;
                    false
                }
                Gemma4MoEAttnProj::SeparateQkv { q, k, v } => {
                    run_sharded_proj::<TRACE>(
                        q,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[..q_dim],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        k,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[q_dim..q_dim + kv_dim],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        v,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.qkv_buf[q_dim + kv_dim..q_dim + 2 * kv_dim],
                        npu_ns,
                    )?;
                    false
                }
            };

            let (q_part, rest) = sc.qkv_buf.split_at_mut(q_dim);
            let (k_part, v_part) = rest.split_at_mut(kv_dim);
            if copy_k_to_v {
                v_part[..kv_dim].copy_from_slice(k_part);
            }
            rms_norm_heads_inplace(q_part, &layer.q_norm, eps);
            rms_norm_heads_inplace(k_part, &layer.k_norm, eps);
            rope.apply_inplace(q_part, pos);
            rope.apply_inplace(k_part, pos);
            v_norm_heads_inplace(&mut v_part[..kv_dim], hd, eps);
            let kv = &mut self.kv_caches[l];
            kv.write_pos(pos, k_part, &v_part[..kv_dim]);
            kv.attend_into(
                q_part,
                pos + 1,
                n_heads,
                1.0,
                sw,
                &mut sc.scores_buf,
                &mut sc.attn_buf[..q_dim],
                kv_compact,
            );

            apply_prep_inplace(
                &mut sc.attn_buf[..q_dim],
                hblk,
                layer.o_smooth_inv.as_deref(),
            );
            run_sharded_proj::<TRACE>(
                &layer.o_proj,
                &sc.attn_buf[..q_dim],
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.o_buf,
                npu_ns,
            )?;
            rms_norm_add_into(&sc.o_buf, &layer.post_attn_ln, eps, &mut sc.hidden);

            // 2. Parallel dense MLP + routed MoE branches (`sc.hidden` holds `residual`).
            // Branch 1: pre_feedforward_layernorm -> dense MLP -> post_feedforward_layernorm_1.
            rms_norm_into(&sc.hidden, &layer.pre_ff_ln, eps, &mut sc.xn_rot);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }
            match &layer.gate_up {
                MlpGateUp::Fused(gu) => {
                    run_sharded_proj::<TRACE>(
                        gu,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[..2 * inter],
                        npu_ns,
                    )?;
                }
                MlpGateUp::Separate { gate, up } => {
                    run_sharded_proj::<TRACE>(
                        gate,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[..inter],
                        npu_ns,
                    )?;
                    run_sharded_proj::<TRACE>(
                        up,
                        &sc.xn_rot,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.gu_buf[inter..2 * inter],
                        npu_ns,
                    )?;
                }
            }
            crate::host_simd::gelu_mul_into(
                &sc.gu_buf[..inter],
                &sc.gu_buf[inter..2 * inter],
                &mut sc.act_buf[..inter],
            );
            apply_prep_inplace(
                &mut sc.act_buf[..inter],
                hblk,
                layer.down_smooth_inv.as_deref(),
            );
            run_sharded_proj::<TRACE>(
                &layer.down_proj,
                &sc.act_buf[..inter],
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.down_buf,
                npu_ns,
            )?;
            rms_norm_into(&sc.down_buf, &layer.post_ff_ln_1, eps, &mut sc.mlp_out);

            // Branch 2: router reads un-normed `residual` (`sc.hidden`); experts read
            // `pre_feedforward_layernorm_2(residual)` (+ FWHT); output gets
            // `post_feedforward_layernorm_2`.
            rms_norm_into(&sc.hidden, &layer.pre_ff_ln_2, eps, &mut sc.xn_rot);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }
            layer.moe.forward_token::<TRACE>(
                &sc.hidden,
                &sc.xn_rot,
                hblk,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.moe,
                &mut sc.moe_raw,
                npu_ns,
                None,
            )?;
            rms_norm_into(&sc.moe_raw, &layer.post_ff_ln_2, eps, &mut sc.moe_out);

            // Combine branches, apply `post_feedforward_layernorm`, add residual, scale.
            crate::host_simd::add_inplace(&mut sc.mlp_out, &sc.moe_out);
            rms_norm_add_into(&sc.mlp_out, &layer.post_ff_ln, eps, &mut sc.hidden);
            crate::host_simd::scale_inplace(&mut sc.hidden, layer.layer_scalar);
        }

        rms_norm_into(&sc.hidden, &self.final_norm, eps, &mut sc.xn_rot);
        if hblk > 1 {
            fwht_blocks_inplace(&mut sc.xn_rot, hblk);
        }
        Ok(())
    }

    fn forward_prefill_chunk<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        start: usize,
        chunk: &mut PrefillChunk,
        npu_ns: &mut u64,
    ) -> Result<()> {
        let rows = prompt_ids.len();
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let hidden = &mut chunk.hidden[..rows * h];
        let xn_rot = &mut chunk.xn_rot[..rows * h];
        let output = &mut chunk.output[..rows * h];
        let mlp = &mut chunk.mlp[..rows * h];
        let act = &mut chunk.act[..rows * inter];
        let gate_up = &mut chunk.gate_up[..rows * 2 * inter];
        let sc = &mut self.scratch;

        for (&tid, x) in prompt_ids.iter().zip(hidden.chunks_exact_mut(h)) {
            self.embed_tokens
                .decode_row_scaled(tid as usize, (h as f32).sqrt(), x);
        }

        for (l, layer) in self.layers.iter_mut().enumerate() {
            let q_dim = layer.q_dim;
            let kv_dim = layer.kv_dim;
            let kv = &mut self.kv_caches[l];
            let (rope, window) = if layer.is_full {
                (&self.rope_full, None)
            } else {
                (&self.rope_sliding, Some(self.cfg.sliding_window))
            };
            let attn = &mut chunk.attn[..rows * q_dim];
            for (x, xn) in hidden.chunks_exact(h).zip(xn_rot.chunks_exact_mut(h)) {
                rms_norm_into(x, &layer.in_ln, eps, xn);
                apply_prep_inplace(xn, hblk, None);
            }
            if TRACE && let Some(io) = &mut self.io {
                io.set_dispatch_token(start);
            }
            let mut project = |proj: &ShardedProj, x: &[f32], dst: &mut [f32]| {
                run_proj_rows::<TRACE>(
                    proj,
                    rows,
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

            let copy_k_to_v = matches!(
                layer.attn_proj,
                Gemma4MoEAttnProj::FusedQk(_) | Gemma4MoEAttnProj::SeparateQk { .. }
            );
            let qkv_width = q_dim + if copy_k_to_v { kv_dim } else { 2 * kv_dim };
            let qkv = &mut chunk.qkv[..rows * qkv_width];
            match &layer.attn_proj {
                Gemma4MoEAttnProj::FusedQk(p) | Gemma4MoEAttnProj::FusedQkv(p) => {
                    project(p, xn_rot, qkv)?;
                }
                Gemma4MoEAttnProj::SeparateQk { q, k }
                | Gemma4MoEAttnProj::SeparateQkv { q, k, .. } => {
                    let v = match &layer.attn_proj {
                        Gemma4MoEAttnProj::SeparateQkv { v, .. } => Some(v),
                        _ => None,
                    };
                    for (p, offset, width) in [
                        (Some(q), 0, q_dim),
                        (Some(k), q_dim, kv_dim),
                        (v, q_dim + kv_dim, kv_dim),
                    ] {
                        if let Some(p) = p {
                            let part = &mut chunk.projection_part[..rows * width];
                            project(p, xn_rot, part)?;
                            for (row, part) in qkv
                                .chunks_exact_mut(qkv_width)
                                .zip(part.chunks_exact(width))
                            {
                                row[offset..offset + width].copy_from_slice(part);
                            }
                        }
                    }
                }
            }
            for (r, (qkv, attn)) in qkv
                .chunks_exact(qkv_width)
                .zip(attn.chunks_exact_mut(q_dim))
                .enumerate()
            {
                sc.qkv_buf[..qkv_width].copy_from_slice(qkv);
                let (q, rest) = sc.qkv_buf.split_at_mut(q_dim);
                let (k, v) = rest.split_at_mut(kv_dim);
                let v = &mut v[..kv_dim];
                if copy_k_to_v {
                    v.copy_from_slice(k);
                }
                let pos = start + r;
                rms_norm_heads_inplace(q, &layer.q_norm, eps);
                rms_norm_heads_inplace(k, &layer.k_norm, eps);
                rope.apply_inplace(q, pos);
                rope.apply_inplace(k, pos);
                v_norm_heads_inplace(v, layer.head_dim, eps);
                kv.write_pos(pos, k, v);
                kv.attend_into(
                    q,
                    pos + 1,
                    self.cfg.num_attention_heads,
                    1.0,
                    window,
                    &mut sc.scores_buf,
                    attn,
                    false,
                );
                apply_prep_inplace(attn, hblk, layer.o_smooth_inv.as_deref());
            }
            project(&layer.o_proj, attn, output)?;

            for ((x, o), xn) in hidden
                .chunks_exact_mut(h)
                .zip(output.chunks_exact(h))
                .zip(xn_rot.chunks_exact_mut(h))
            {
                rms_norm_add_into(o, &layer.post_attn_ln, eps, x);
                rms_norm_into(x, &layer.pre_ff_ln, eps, xn);
                apply_prep_inplace(xn, hblk, None);
            }
            match &layer.gate_up {
                MlpGateUp::Fused(p) => project(p, xn_rot, gate_up)?,
                MlpGateUp::Separate { gate, up } => {
                    let (g, u) = gate_up.split_at_mut(rows * inter);
                    project(gate, xn_rot, g)?;
                    project(up, xn_rot, u)?;
                }
            }
            for (r, act) in act.chunks_exact_mut(inter).enumerate() {
                let (g, u) = match &layer.gate_up {
                    MlpGateUp::Fused(_) => (2 * r, 2 * r + 1),
                    MlpGateUp::Separate { .. } => (r, rows + r),
                };
                crate::host_simd::gelu_mul_into(
                    &gate_up[g * inter..(g + 1) * inter],
                    &gate_up[u * inter..(u + 1) * inter],
                    act,
                );
                apply_prep_inplace(act, hblk, layer.down_smooth_inv.as_deref());
            }
            project(&layer.down_proj, act, output)?;
            for (((x, down), dense), xn) in hidden
                .chunks_exact(h)
                .zip(output.chunks_exact(h))
                .zip(mlp.chunks_exact_mut(h))
                .zip(xn_rot.chunks_exact_mut(h))
            {
                rms_norm_into(down, &layer.post_ff_ln_1, eps, dense);
                rms_norm_into(x, &layer.pre_ff_ln_2, eps, xn);
                apply_prep_inplace(xn, hblk, None);
            }
            layer.moe.forward_block::<TRACE>(
                rows,
                start,
                hidden,
                xn_rot,
                hblk,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.moe,
                output,
                npu_ns,
                None,
                None,
            )?;
            for ((x, dense), routed) in hidden
                .chunks_exact_mut(h)
                .zip(mlp.chunks_exact_mut(h))
                .zip(output.chunks_exact(h))
            {
                rms_norm_into(routed, &layer.post_ff_ln_2, eps, &mut sc.moe_out);
                crate::host_simd::add_inplace(dense, &sc.moe_out);
                rms_norm_add_into(dense, &layer.post_ff_ln, eps, x);
                crate::host_simd::scale_inplace(x, layer.layer_scalar);
            }
        }
        Ok(())
    }

    fn prefill_body<const TRACE: bool>(
        &mut self,
        prompt_ids: &[u32],
        mut logits: Option<&mut Vec<f32>>,
        npu_ns: &mut u64,
    ) -> Result<()> {
        self.scratch.moe.prefill_stats = Default::default();
        let mut batched_len = 0;
        if self.prefill_rows > 1 && prompt_ids.len() > 1 {
            if let Some(&tid) = prompt_ids
                .iter()
                .find(|&&tid| tid as usize >= self.cfg.vocab_size)
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "token_id {tid} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
            let h = self.cfg.hidden_size;
            let rows = self.prefill_rows;
            // Restore the programs before a one-token tail runs through the decode path.
            batched_len = prompt_ids.len() - usize::from(prompt_ids.len() % rows == 1);
            let mut chunk = PrefillChunk::new(self, rows.min(batched_len))?;
            for (i, ids) in prompt_ids[..batched_len].chunks(rows).enumerate() {
                let start = i * rows;
                self.forward_prefill_chunk::<TRACE>(ids, start, &mut chunk, npu_ns)?;
                let row = |r| &chunk.hidden[r * h..(r + 1) * h];
                if let Some(logits) = logits.as_deref_mut() {
                    for r in 0..ids.len() {
                        if TRACE && let Some(io) = &mut self.io {
                            io.set_dispatch_token(start + r);
                        }
                        self.normalize_prefill_row(row(r));
                        self.compute_logits::<TRACE>(npu_ns)?;
                        logits.extend_from_slice(&self.scratch.logits);
                    }
                } else if start + ids.len() == prompt_ids.len() {
                    if TRACE && let Some(io) = &mut self.io {
                        io.set_dispatch_token(prompt_ids.len() - 1);
                    }
                    self.normalize_prefill_row(row(ids.len() - 1));
                }
            }
            if let (Some(dev), Some(io)) = (&self.dev, &mut self.io) {
                for layer in &mut self.layers {
                    layer.moe.restore_decode_programs(dev.as_ref(), io, None)?;
                }
            }
        }

        for (i, &tid) in prompt_ids[batched_len..].iter().enumerate() {
            let pos = batched_len + i;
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

    fn normalize_prefill_row(&mut self, hidden: &[f32]) {
        let xn = &mut self.scratch.xn_rot;
        rms_norm_into(hidden, &self.final_norm, self.cfg.rms_norm_eps, xn);
        apply_prep_inplace(xn, self.hadamard_blk, None);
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
        self.forward_to_final_xn::<TRACE>(token_id, pos, npu_ns, false)?;
        if !compute_logits {
            return Ok(None);
        }
        self.compute_logits::<TRACE>(npu_ns)?;
        Ok(Some(self.scratch.logits.clone()))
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
        if TRACE && let Some(io) = &mut self.io {
            io.set_dispatch_context(DispatchPhase::Prefill, 0);
        }
        let stats = self.opts.dispatch_stats;
        let dispatch_start = if stats {
            self.dispatch_totals()
        } else {
            crate::pack_llm::DispatchTotals::default()
        };
        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        self.prefill_body::<TRACE>(prompt_ids, None, &mut prefill_npu_ns)?;
        let moe_prefill = self.scratch.moe.prefill_stats;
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
            // Softcap (`cap * tanh(x / cap)`) is strictly monotone, so raw argmax matches.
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
        Ok(PackGenReport {
            model_name: self.cfg.model_name.clone(),
            arch_family: format!("{:?}", ArchFamily::Gemma4MoE),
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
            moe_prefill: Some(moe_prefill).filter(|s| self.prefill_rows > 1 && s.chunks > 0),
            phase_timings: None,
            expert_stream: None,
        })
    }
}

#[cfg(test)]
mod tests;
