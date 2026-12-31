// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `.n40pack` runner for GLM-4.7-Flash (`ArchFamily::Glm4MoELite`, `model_type = "glm4_moe_lite"`).
//!
//! 47 layers (`0..=46`; multi-token-prediction layer 47 is omitted): layer 0 has a dense SwiGLU
//! MLP (`H=2048, I=10240`) and layers 1..=46 have 64 routed experts (`I=1536`, top-4, sigmoid
//! with bias scoring, `routed_scaling_factor=1.8`, `norm_topk_prob=true`) plus one shared expert
//! (`I=1536`). Attention is Multi-Head Latent Attention (MLA): fused `qkv_a_proj`
//! (`H -> q_lora_rank + kv_lora_rank + qk_rope_head_dim`), RMSNorm (`eps = 1e-6`) on `q_a` and
//! `kv_a_nope`, `q_b_proj` (`q_lora_rank -> n_heads * (qk_nope + qk_rope)`), `kv_b_proj`
//! (`kv_lora_rank -> n_heads * (qk_nope + v_head_dim)`), interleaved RoPE on the 64-wide rotary
//! slice, host KV cache after `kv_b_proj`, and `o_proj` (`n_heads * v_head_dim -> H`).
//!
//! The NPU runs every projection, the experts, and `lm_head`. The host runs the norms, RoPE,
//! KV cache and attention, activations, and the expert router ([`crate::moe_dispatch`]).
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
use crate::pack_chat::{ChatTemplate, PackChatTemplate, extend_generation_eos};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTotals, DispatchTraceFile, HostTable,
    MlpGateUp, PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, TokenSink,
    apply_prep_inplace, check_lm_head_bank_spans, check_pack_relocs, checked_arena_bytes,
    checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace, has_proj_entry,
    load_sharded_proj, open_mock_device, pack_batched_arena_requirements, parse_hadamard_max_block,
    prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_into, run_proj_rows,
    run_sharded_argmax, run_sharded_proj, run_with_dispatch_trace, runtime_build_info, top5_logits,
    validate_length, validate_proj_entry, zeroed_f32,
};
use crate::schema::{ArchFamily, XyloArch};

/// `Glm4MoeLiteRMSNorm`'s default epsilon, used by `q_a_layernorm` and `kv_a_layernorm` in
/// Hugging Face's `Glm4MoeLiteAttention` (unlike layer and final norms, which use `rms_norm_eps`).
const MLA_LORA_RMS_NORM_EPS: f32 = 1e-6;

/// Keys per V tile of the PV pass in [`MlaKvCache`].
const ATTN_KEY_TILE: usize = 64;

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

/// `x` rounded to bf16 (nearest, ties to even; NaN stays NaN).
#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// bf16 values `src` widened (exactly) to `f32`, replacing the contents of `dst`.
#[inline]
fn widen_bf16(src: &[u16], dst: &mut Vec<f32>) {
    dst.clear();
    dst.extend(src.iter().map(|&b| f32::from_bits(u32::from(b) << 16)));
}

fn zeroed_u16(len: usize, name: &str) -> Result<Vec<u16>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| ExtRuntimeError::Validation(format!("{name}: {e}")))?;
    data.resize(len, 0);
    Ok(data)
}

/// Parsed configuration for a `Glm4MoeLiteForCausalLM` `.n40pack` bundle (`ArchFamily::Glm4MoELite`).
#[derive(Debug, Clone)]
pub struct Glm4MoELitePackConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    /// `routed_scaling_factor` and `norm_topk_prob` when the config has them; every MoE layer's
    /// metadata must agree.
    routing: (Option<f32>, Option<bool>),
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f64,
    pub rope_interleave: bool,
    pub rms_norm_eps: f32,
    pub qkv_a_dim: usize,
    pub q_b_dim: usize,
    pub kv_b_dim: usize,
    pub attn_out_dim: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `Glm4MoELitePackRunner::load`.
pub(crate) fn glm4_moe_lite_arena_requirements(
    reader: &N40PackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    Glm4MoELitePackConfig::from_pack(reader, arch)?.arena_requirements(reader)
}

impl Glm4MoELitePackConfig {
    fn arena_requirements(&self, reader: &N40PackArchive) -> Result<(usize, usize)> {
        let scale = |feature| {
            if reader.has_required_feature(feature) {
                2
            } else {
                1
            }
        };
        let a16 = scale(FEATURE_A16_S8S8_V1);
        let w6 = scale(FEATURE_W6_PLANES_V1);
        let has_dense = self.first_k_dense_replace > 0;
        let has_moe = self.first_k_dense_replace < self.num_hidden_layers;
        let shared_inter = if has_moe {
            self.moe_dims()?.shared_inter
        } else {
            0
        };
        let mut max_in_elems = self
            .hidden_size
            .max(self.q_lora_rank)
            .max(self.kv_lora_rank)
            .max(self.attn_out_dim);
        let mut max_out_elems = self
            .vocab_size
            .max(self.hidden_size)
            .max(self.qkv_a_dim)
            .max(self.q_b_dim)
            .max(self.kv_b_dim);
        if has_dense {
            max_in_elems = max_in_elems.max(self.intermediate_size);
            max_out_elems = max_out_elems.max(checked_dimension(
                self.intermediate_size.checked_mul(2),
                "GLM-4-MoE-Lite dense gate/up",
            )?);
        }
        if has_moe {
            max_in_elems = max_in_elems
                .max(self.moe_intermediate_size)
                .max(shared_inter);
            max_out_elems = max_out_elems
                .max(checked_dimension(
                    self.moe_intermediate_size.checked_mul(2),
                    "GLM-4-MoE-Lite MoE gate/up",
                )?)
                .max(checked_dimension(
                    shared_inter.checked_mul(2),
                    "GLM-4-MoE-Lite shared gate/up",
                )?);
        }
        let base_max_in =
            checked_arena_bytes(max_in_elems, a16 * w6, "GLM-4-MoE-Lite input arena")?;
        let base_max_out = checked_arena_bytes(max_out_elems, a16, "GLM-4-MoE-Lite output arena")?;
        let (max_in, max_out) = pack_batched_arena_requirements(reader, base_max_in, base_max_out)?;
        pack_moe_chain_arena_requirements(reader, max_in, max_out)
    }

    fn from_pack(reader: &N40PackArchive, arch: &XyloArch) -> Result<Self> {
        let cfg_entry = reader
            .manifest()
            .find_entry("config.json")
            .ok_or_else(|| ExtRuntimeError::EntryNotFound("config.json".into()))?;
        if cfg_entry.kind != EntryKind::Config {
            return Err(ExtRuntimeError::Validation(format!(
                "config.json: expected EntryKind::Config, got {:?}",
                cfg_entry.kind
            )));
        }
        let raw = reader.read_entry("config.json")?;
        let v: Value = serde_json::from_slice(&raw)
            .map_err(|e| ExtRuntimeError::Validation(format!("config.json: {e}")))?;
        let Some(top_obj) = v.as_object() else {
            return Err(ExtRuntimeError::Validation(
                "config.json must be an object".into(),
            ));
        };
        match v.get("model_type") {
            Some(Value::String(mt)) if mt == "glm4_moe_lite" => {}
            Some(other) => {
                return Err(ExtRuntimeError::Validation(format!(
                    "glm4-moe-lite: config.json model_type {other} is not supported, expected \"glm4_moe_lite\""
                )));
            }
            None => {
                return Err(ExtRuntimeError::Validation(
                    "glm4-moe-lite: config.json missing model_type".into(),
                ));
            }
        }

        let pos_usize = |key: &str| -> Result<usize> {
            opt_usize(&v, key)?.filter(|&n| n > 0).ok_or_else(|| {
                ExtRuntimeError::Validation(format!("config field '{key}' must be positive"))
            })
        };
        let pos_f64 = |key: &str| -> Result<f64> {
            opt_f64(&v, key)?.filter(|&x| x > 0.0).ok_or_else(|| {
                ExtRuntimeError::Validation(format!("config field '{key}' must be positive"))
            })
        };

        fn set<'a>(obj: &'a Value, key: &str) -> Option<&'a Value> {
            obj.get(key).filter(|x| !x.is_null())
        }
        for (key, supported) in [
            ("hidden_act", serde_json::json!("silu")),
            ("attention_bias", serde_json::json!(false)),
            ("tie_word_embeddings", serde_json::json!(false)),
            ("n_group", serde_json::json!(1)),
            ("topk_group", serde_json::json!(1)),
            ("topk_method", serde_json::json!("noaux_tc")),
            ("scoring_func", serde_json::json!("sigmoid")),
        ] {
            if let Some(got) = set(&v, key)
                && *got != supported
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "glm4-moe-lite: {key} {got} is not supported, only {supported}"
                )));
            }
        }
        for key in top_obj.keys() {
            if key.starts_with("mrope_") {
                return Err(ExtRuntimeError::Validation(format!(
                    "glm4-moe-lite: {key} is not supported"
                )));
            }
        }
        if let Some(factor) = opt_f64(&v, "partial_rotary_factor")?
            && factor != 1.0
        {
            return Err(ExtRuntimeError::Validation(format!(
                "glm4-moe-lite: partial_rotary_factor {factor} is not supported, only 1.0"
            )));
        }
        if set(&v, "rope_scaling").is_some() {
            return Err(ExtRuntimeError::Validation(
                "glm4-moe-lite: rope_scaling is not supported".into(),
            ));
        }

        let top_rope_theta = opt_f64(&v, "rope_theta")?;
        let mut param_rope_theta = None;
        if let Some(rp) = set(&v, "rope_parameters") {
            let Some(rp_obj) = rp.as_object() else {
                return Err(ExtRuntimeError::Validation(
                    "glm4-moe-lite: rope_parameters must be an object".into(),
                ));
            };
            for key in rp_obj.keys() {
                if key.starts_with("mrope_") {
                    return Err(ExtRuntimeError::Validation(format!(
                        "glm4-moe-lite: rope_parameters.{key} is not supported"
                    )));
                }
            }
            if let Some(kind) = set(rp, "rope_type")
                && *kind != "default"
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "glm4-moe-lite: rope_parameters.rope_type {kind} is not supported"
                )));
            }
            if let Some(factor) = opt_f64(rp, "partial_rotary_factor")?
                && factor != 1.0
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "glm4-moe-lite: rope_parameters.partial_rotary_factor {factor} is not supported, only 1.0"
                )));
            }
            if let Some(theta) = opt_f64(rp, "rope_theta")? {
                if theta <= 0.0 {
                    return Err(ExtRuntimeError::Validation(
                        "config field 'rope_parameters.rope_theta' must be positive".into(),
                    ));
                }
                if let Some(top) = top_rope_theta
                    && top != theta
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "glm4-moe-lite: rope_parameters.rope_theta {theta} does not match rope_theta {top}"
                    )));
                }
                param_rope_theta = Some(theta);
            }
        }
        let rope_theta = top_rope_theta
            .or(param_rope_theta)
            .or(arch.rope_theta)
            .filter(|&x| x.is_finite() && x > 0.0)
            .ok_or_else(|| {
                ExtRuntimeError::Validation("config field 'rope_theta' must be positive".into())
            })?;
        let rope_interleave = opt_bool(&v, "rope_interleave")?.unwrap_or(true);

        let hidden_size = pos_usize("hidden_size")?;
        let cfg_layers = pos_usize("num_hidden_layers")?;
        // A test pack may hold only the first layers.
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
        let first_k_dense_replace = opt_usize(&v, "first_k_dense_replace")?.unwrap_or(0);
        if first_k_dense_replace > num_hidden_layers {
            return Err(ExtRuntimeError::Validation(format!(
                "glm4-moe-lite: first_k_dense_replace {first_k_dense_replace} exceeds num_hidden_layers {num_hidden_layers}"
            )));
        }
        let intermediate_size = if first_k_dense_replace > 0 {
            pos_usize("intermediate_size")?
        } else {
            opt_usize(&v, "intermediate_size")?.unwrap_or(0)
        };
        let has_moe = first_k_dense_replace < num_hidden_layers;
        let (moe_intermediate_size, n_routed_experts, num_experts_per_tok, n_shared_experts) =
            if has_moe {
                let mi = pos_usize("moe_intermediate_size")?;
                let ne = pos_usize("n_routed_experts")?;
                let top_k = pos_usize("num_experts_per_tok")?;
                if top_k > ne {
                    return Err(ExtRuntimeError::Validation(format!(
                        "glm4-moe-lite: num_experts_per_tok {top_k} exceeds n_routed_experts {ne}"
                    )));
                }
                let ns = opt_usize(&v, "n_shared_experts")?.unwrap_or(0);
                (mi, ne, top_k, ns)
            } else {
                (
                    opt_usize(&v, "moe_intermediate_size")?.unwrap_or(0),
                    opt_usize(&v, "n_routed_experts")?.unwrap_or(0),
                    opt_usize(&v, "num_experts_per_tok")?.unwrap_or(0),
                    opt_usize(&v, "n_shared_experts")?.unwrap_or(0),
                )
            };

        let routed_scaling_factor = opt_f64(&v, "routed_scaling_factor")?;
        if let Some(scale) = routed_scaling_factor
            && scale <= 0.0
        {
            return Err(ExtRuntimeError::Validation(
                "config field 'routed_scaling_factor' must be positive".into(),
            ));
        }
        let routing = (
            routed_scaling_factor.map(|x| x as f32),
            opt_bool(&v, "norm_topk_prob")?,
        );

        let num_attention_heads = pos_usize("num_attention_heads")?;
        if let Some(kv_heads) = opt_usize(&v, "num_key_value_heads")?
            && kv_heads != num_attention_heads
        {
            return Err(ExtRuntimeError::Validation(format!(
                "glm4-moe-lite: num_key_value_heads {kv_heads} must equal num_attention_heads {num_attention_heads}"
            )));
        }
        let q_lora_rank = pos_usize("q_lora_rank")?;
        let kv_lora_rank = pos_usize("kv_lora_rank")?;
        let qk_nope_head_dim = pos_usize("qk_nope_head_dim")?;
        let qk_rope_head_dim = pos_usize("qk_rope_head_dim")?;
        if !qk_rope_head_dim.is_multiple_of(2) {
            return Err(ExtRuntimeError::Validation(
                "glm4-moe-lite: qk_rope_head_dim must be even".into(),
            ));
        }
        let v_head_dim = pos_usize("v_head_dim")?;
        let qk_head_dim = checked_dimension(
            qk_nope_head_dim.checked_add(qk_rope_head_dim),
            "MLA qk_head_dim",
        )?;
        let qkv_a_dim = checked_dimension(
            q_lora_rank
                .checked_add(kv_lora_rank)
                .and_then(|n| n.checked_add(qk_rope_head_dim)),
            "MLA qkv_a_proj output dimension",
        )?;
        let q_b_dim = checked_dimension(
            num_attention_heads.checked_mul(qk_head_dim),
            "MLA q_b_proj output dimension",
        )?;
        let kv_b_head = checked_dimension(
            qk_nope_head_dim.checked_add(v_head_dim),
            "MLA kv_b head dimension",
        )?;
        let kv_b_dim = checked_dimension(
            num_attention_heads.checked_mul(kv_b_head),
            "MLA kv_b_proj output dimension",
        )?;
        let attn_out_dim = checked_dimension(
            num_attention_heads.checked_mul(v_head_dim),
            "MLA attention output dimension",
        )?;
        let vocab_size = pos_usize("vocab_size")?;
        let rms_norm_eps = pos_f64("rms_norm_eps")? as f32;

        let bos_token_id = opt_u32(&v, "bos_token_id")?.or(arch.bos_token_id);
        let mut eos_token_ids = arch.eos_token_ids.clone();
        if let Some(val) = v.get("eos_token_id") {
            push_eos_value(val, "eos_token_id", &mut eos_token_ids)?;
        }

        let model_name = arch
            .model_name
            .clone()
            .or_else(|| {
                v.get("_name_or_path")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "GLM-4.7-Flash".to_string());

        Ok(Self {
            model_name,
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            first_k_dense_replace,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            routing,
            num_attention_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            qk_head_dim,
            v_head_dim,
            vocab_size,
            rope_theta,
            rope_interleave,
            rms_norm_eps,
            qkv_a_dim,
            q_b_dim,
            kv_b_dim,
            attn_out_dim,
            bos_token_id,
            eos_token_ids,
        })
    }

    pub fn is_dense_layer(&self, l: usize) -> bool {
        l < self.first_k_dense_replace
    }

    fn moe_dims(&self) -> Result<MoeDims> {
        let shared_inter = checked_dimension(
            self.moe_intermediate_size
                .checked_mul(self.n_shared_experts),
            "shared expert intermediate size",
        )?;
        Ok(MoeDims {
            hidden: self.hidden_size,
            num_experts: self.n_routed_experts,
            top_k: self.num_experts_per_tok,
            inter: self.moe_intermediate_size,
            shared_inter,
        })
    }

    /// Check layer `l` on the host: every projection, host tensor, and expert is present with
    /// the expected kind and shape, and every read entry is recorded in `entries`.
    fn plan_layer(&self, entries: &mut PackEntries<'_>, l: usize) -> Result<LayerPlan> {
        let prefix = format!("layer_{l:02}_");
        let h = self.hidden_size;
        entries.projection(&format!("{prefix}qkv_a_proj"), h, self.qkv_a_dim)?;
        entries.projection(&format!("{prefix}q_b_proj"), self.q_lora_rank, self.q_b_dim)?;
        entries.projection(
            &format!("{prefix}kv_b_proj"),
            self.kv_lora_rank,
            self.kv_b_dim,
        )?;
        entries.projection(&format!("{prefix}o_proj"), self.attn_out_dim, h)?;

        let in_ln = entries.read_tensor(&format!("{prefix}input_layernorm"), &[h])?;
        let post_ln = entries.read_tensor(&format!("{prefix}post_attention_layernorm"), &[h])?;
        let q_a_ln = entries.read_tensor(&format!("{prefix}q_a_layernorm"), &[self.q_lora_rank])?;
        let kv_a_ln =
            entries.read_tensor(&format!("{prefix}kv_a_layernorm"), &[self.kv_lora_rank])?;
        let o_smooth_inv = entries
            .read_optional_tensor(&format!("{prefix}o_in_smooth_inv"), &[self.attn_out_dim])?;

        let ffn = if self.is_dense_layer(l) {
            let inter = self.intermediate_size;
            let fused = format!("{prefix}gate_up_proj");
            let fused_gate_up = has_proj_entry(entries.reader, &fused);
            if fused_gate_up {
                entries.projection(&fused, h, 2 * inter)?;
            } else {
                entries.projection(&format!("{prefix}gate_proj"), h, inter)?;
                entries.projection(&format!("{prefix}up_proj"), h, inter)?;
            }
            entries.projection(&format!("{prefix}down_proj"), inter, h)?;
            let down_smooth_inv =
                entries.read_optional_tensor(&format!("{prefix}down_in_smooth_inv"), &[inter])?;
            FfnPlan::Dense {
                fused_gate_up,
                down_smooth_inv,
            }
        } else {
            let plan = MoeLayerPlan::read_sigmoid_strict(
                entries.reader,
                l,
                self.moe_dims()?,
                &mut entries.used,
            )?;
            let (scale, normalize) = plan.routing();
            if self.routing.0.is_some_and(|s| s != scale)
                || self.routing.1.is_some_and(|n| n != normalize)
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "{prefix}moe_meta.json: routed_scaling_factor {scale} or norm_topk_prob {normalize} does not match the model config"
                )));
            }
            FfnPlan::Moe(Box::new(plan))
        };

        Ok(LayerPlan {
            in_ln,
            post_ln,
            q_a_ln,
            kv_a_ln,
            o_smooth_inv,
            ffn,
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

    fn read_optional_tensor(&mut self, name: &str, shape: &[usize]) -> Result<Option<Vec<f32>>> {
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

/// RoPE table over the `qk_rope_head_dim` rotary slice.
///
/// When `interleave` is true (the default in `Glm4MoeLiteConfig`), pairs `(x[2*i], x[2*i+1])` are
/// rotated and written to `[first_half, second_half]`, matching Hugging Face's
/// `apply_rotary_pos_emb_interleave` element-for-element. When false, split halves
/// `(x[i], x[half + i])` are rotated in place via `rope_apply_inplace`.
struct MlaRopeTable {
    rot_dim: usize,
    half: usize,
    interleave: bool,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl MlaRopeTable {
    fn new(max_seq: usize, rot_dim: usize, theta: f64, interleave: bool) -> Result<Self> {
        let half = rot_dim / 2;
        let len = checked_dimension(max_seq.checked_mul(half), "MLA RoPE table")?;
        let mut cos = zeroed_f32(len, "MLA RoPE cosine")?;
        let mut sin = zeroed_f32(len, "MLA RoPE sine")?;
        for d in 0..half {
            let freq = 1.0 / theta.powf((2 * d) as f64 / (rot_dim as f64));
            for pos in 0..max_seq {
                let angle = (pos as f64) * freq;
                cos[pos * half + d] = angle.cos() as f32;
                sin[pos * half + d] = angle.sin() as f32;
            }
        }
        Ok(Self {
            rot_dim,
            half,
            interleave,
            cos,
            sin,
        })
    }

    #[inline]
    fn apply_vec_inplace(&self, x: &mut [f32], pos: usize, tmp: &mut [f32]) {
        let half = self.half;
        let cs = &self.cos[pos * half..(pos + 1) * half];
        let sn = &self.sin[pos * half..(pos + 1) * half];
        if self.interleave {
            for (i, pair) in x.as_chunks::<2>().0.iter().enumerate() {
                let x1 = pair[0];
                let x2 = pair[1];
                let c = cs[i];
                let s = sn[i];
                tmp[i] = x1 * c - x2 * s;
                tmp[half + i] = x2 * c + x1 * s;
            }
            x.copy_from_slice(tmp);
        } else {
            crate::host_simd::rope_apply_inplace(x, self.rot_dim, half, half, cs, sn);
        }
    }

    #[inline]
    fn apply_q_heads_inplace(
        &self,
        q: &mut [f32],
        pos: usize,
        qk_nope: usize,
        qk_head: usize,
        tmp: &mut [f32],
    ) {
        for head in q.chunks_exact_mut(qk_head) {
            self.apply_vec_inplace(&mut head[qk_nope..], pos, tmp);
        }
    }
}

/// Host KV cache storing expanded keys (`[n_heads][max_seq][k_dim]`) and values
/// (`[n_heads][max_seq][v_dim]`) after `kv_b_proj`, with an optional bf16 compact copy for
/// generated-token decode (`--kv-compact`).
struct MlaKvCache {
    max_seq: usize,
    n_heads: usize,
    k_dim: usize,
    v_dim: usize,
    k: Vec<f32>,
    v: Vec<f32>,
    compact: Option<MlaCompactCache>,
}

struct MlaCompactCache {
    kb: Vec<u16>,
    vb: Vec<u16>,
}

struct MlaCompactTiles {
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
}

impl MlaCompactTiles {
    fn new(k_dim: usize, v_dim: usize, seq_len: usize) -> Self {
        Self {
            k: Vec::with_capacity(4 * k_dim),
            v: Vec::with_capacity(ATTN_KEY_TILE.min(seq_len) * v_dim),
            scores: Vec::with_capacity(seq_len),
        }
    }
}

impl MlaKvCache {
    fn new(max_seq: usize, n_heads: usize, k_dim: usize, v_dim: usize) -> Result<Self> {
        let k_len = checked_dimension(
            max_seq
                .checked_mul(n_heads)
                .and_then(|n| n.checked_mul(k_dim)),
            "MLA key cache",
        )?;
        let v_len = checked_dimension(
            max_seq
                .checked_mul(n_heads)
                .and_then(|n| n.checked_mul(v_dim)),
            "MLA value cache",
        )?;
        Ok(Self {
            max_seq,
            n_heads,
            k_dim,
            v_dim,
            k: zeroed_f32(k_len, "MLA key cache")?,
            v: zeroed_f32(v_len, "MLA value cache")?,
            compact: None,
        })
    }

    fn new_compact(max_seq: usize, n_heads: usize, k_dim: usize, v_dim: usize) -> Result<Self> {
        let mut cache = Self::new(max_seq, n_heads, k_dim, v_dim)?;
        let k_len = cache.k.len();
        let v_len = cache.v.len();
        cache.compact = Some(MlaCompactCache {
            kb: zeroed_u16(k_len, "MLA compact key cache")?,
            vb: zeroed_u16(v_len, "MLA compact value cache")?,
        });
        Ok(cache)
    }

    #[inline]
    fn write_pos(&mut self, pos: usize, kv_b_out: &[f32], k_rot: &[f32], k_nope_dim: usize) {
        let k_dim = self.k_dim;
        let v_dim = self.v_dim;
        let kv_b_head = k_nope_dim + v_dim;
        assert!(pos < self.max_seq, "KV position {pos} >= {}", self.max_seq);
        for h in 0..self.n_heads {
            let src_h = h * kv_b_head;
            let k_nope = &kv_b_out[src_h..src_h + k_nope_dim];
            let v_src = &kv_b_out[src_h + k_nope_dim..src_h + kv_b_head];

            let k_dst = (h * self.max_seq + pos) * k_dim;
            self.k[k_dst..k_dst + k_nope_dim].copy_from_slice(k_nope);
            self.k[k_dst + k_nope_dim..k_dst + k_dim].copy_from_slice(k_rot);

            let v_dst = (h * self.max_seq + pos) * v_dim;
            self.v[v_dst..v_dst + v_dim].copy_from_slice(v_src);

            if let Some(c) = self.compact.as_mut() {
                for (d, &x) in c.kb[k_dst..k_dst + k_dim]
                    .iter_mut()
                    .zip(&self.k[k_dst..k_dst + k_dim])
                {
                    *d = f32_to_bf16(x);
                }
                for (d, &x) in c.vb[v_dst..v_dst + v_dim].iter_mut().zip(v_src) {
                    *d = f32_to_bf16(x);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_heads_into(
        &self,
        h0: usize,
        h1: usize,
        seq_len: usize,
        scale: f32,
        q: &[f32],
        scores: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        use crate::host_simd::{
            axpy_pv_accumulate, dot_f32, dot4_f32, scale_inplace, softmax_exp_sum_inplace,
        };
        let k_dim = self.k_dim;
        let v_dim = self.v_dim;
        scores.resize(seq_len, 0.0);
        for h in h0..h1 {
            let qh = &q[h * k_dim..(h + 1) * k_dim];
            let k_base = h * self.max_seq * k_dim;
            let v_base = h * self.max_seq * v_dim;
            let k = &self.k[k_base..k_base + seq_len * k_dim];
            let v = &self.v[v_base..v_base + seq_len * v_dim];

            let mut max_s = f32::NEG_INFINITY;
            let mut wi = 0usize;
            while wi + 4 <= seq_len {
                let ks = &k[wi * k_dim..(wi + 4) * k_dim];
                let (k01, k23) = ks.split_at(2 * k_dim);
                let (k0, k1) = k01.split_at(k_dim);
                let (k2, k3) = k23.split_at(k_dim);
                let dots = dot4_f32(qh, k0, k1, k2, k3);
                for (j, &d) in dots.iter().enumerate() {
                    let s = d * scale;
                    scores[wi + j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                wi += 4;
            }
            while wi < seq_len {
                let s = dot_f32(qh, &k[wi * k_dim..(wi + 1) * k_dim]) * scale;
                scores[wi] = s;
                if s > max_s {
                    max_s = s;
                }
                wi += 1;
            }
            if seq_len > 0 {
                let sum = softmax_exp_sum_inplace(scores, max_s);
                let inv = (1.0f64 / sum.max(1e-30)) as f32;
                scale_inplace(scores, inv);
            }
            let dst = &mut out[(h - h0) * v_dim..(h - h0 + 1) * v_dim];
            dst.fill(0.0);
            let mut t0 = 0usize;
            while t0 < seq_len {
                let t1 = (t0 + ATTN_KEY_TILE).min(seq_len);
                axpy_pv_accumulate(&scores[t0..t1], &v[t0 * v_dim..t1 * v_dim], v_dim, dst);
                t0 = t1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_heads_compact_into(
        &self,
        c: &MlaCompactCache,
        h0: usize,
        h1: usize,
        seq_len: usize,
        scale: f32,
        q: &[f32],
        tiles: &mut MlaCompactTiles,
        out: &mut [f32],
    ) {
        use crate::host_simd::{
            axpy_pv_accumulate, dot_f32, dot4_f32, scale_inplace, softmax_exp_sum_inplace,
        };
        let k_dim = self.k_dim;
        let v_dim = self.v_dim;
        tiles.scores.resize(seq_len, 0.0);
        for h in h0..h1 {
            let qh = &q[h * k_dim..(h + 1) * k_dim];
            let k_base = h * self.max_seq * k_dim;
            let v_base = h * self.max_seq * v_dim;

            let mut max_s = f32::NEG_INFINITY;
            let mut wi = 0usize;
            while wi + 4 <= seq_len {
                let off = k_base + wi * k_dim;
                widen_bf16(&c.kb[off..off + 4 * k_dim], &mut tiles.k);
                let (k01, k23) = tiles.k.split_at(2 * k_dim);
                let (k0, k1) = k01.split_at(k_dim);
                let (k2, k3) = k23.split_at(k_dim);
                let dots = dot4_f32(qh, k0, k1, k2, k3);
                for (j, &d) in dots.iter().enumerate() {
                    let s = d * scale;
                    tiles.scores[wi + j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                wi += 4;
            }
            while wi < seq_len {
                let off = k_base + wi * k_dim;
                widen_bf16(&c.kb[off..off + k_dim], &mut tiles.k);
                let s = dot_f32(qh, &tiles.k) * scale;
                tiles.scores[wi] = s;
                if s > max_s {
                    max_s = s;
                }
                wi += 1;
            }
            if seq_len > 0 {
                let sum = softmax_exp_sum_inplace(&mut tiles.scores, max_s);
                let inv = (1.0f64 / sum.max(1e-30)) as f32;
                scale_inplace(&mut tiles.scores, inv);
            }
            let dst = &mut out[(h - h0) * v_dim..(h - h0 + 1) * v_dim];
            dst.fill(0.0);
            let mut t0 = 0usize;
            while t0 < seq_len {
                let t1 = (t0 + ATTN_KEY_TILE).min(seq_len);
                let off = v_base + t0 * v_dim;
                widen_bf16(&c.vb[off..off + (t1 - t0) * v_dim], &mut tiles.v);
                axpy_pv_accumulate(&tiles.scores[t0..t1], &tiles.v, v_dim, dst);
                t0 = t1;
            }
        }
    }

    fn attend_into(&self, q: &[f32], seq_len: usize, scale: f32, out: &mut [f32], compact: bool) {
        let n_heads = self.n_heads;
        let k_dim = self.k_dim;
        let v_dim = self.v_dim;
        assert!(
            seq_len <= self.max_seq,
            "MLA attention over {seq_len} positions exceeds max_seq {}",
            self.max_seq
        );
        let compact = if compact { self.compact.as_ref() } else { None };
        let total_macs = seq_len.saturating_mul(n_heads).saturating_mul(k_dim);
        let n_threads = crate::host_simd::host_thread_cap().min(n_heads);

        if n_heads > 1 && n_threads > 1 && total_macs >= 262_144 {
            let heads_per = n_heads.div_ceil(n_threads);
            let mut chunk_lens = Vec::with_capacity(n_threads);
            let mut h_starts = Vec::with_capacity(n_threads);
            let mut h = 0usize;
            while h < n_heads {
                let take = heads_per.min(n_heads - h);
                h_starts.push(h);
                chunk_lens.push(take * v_dim);
                h += take;
            }
            crate::host_simd::parallel_for_chunks_mut(
                &mut out[..n_heads * v_dim],
                &chunk_lens,
                n_threads,
                |ci, out_chunk| {
                    let h0 = h_starts[ci];
                    let count = out_chunk.len() / v_dim;
                    if let Some(c) = compact {
                        let mut tiles = MlaCompactTiles::new(k_dim, v_dim, seq_len);
                        self.attend_heads_compact_into(
                            c,
                            h0,
                            h0 + count,
                            seq_len,
                            scale,
                            q,
                            &mut tiles,
                            out_chunk,
                        );
                    } else {
                        let mut scores = Vec::with_capacity(seq_len);
                        self.attend_heads_into(
                            h0,
                            h0 + count,
                            seq_len,
                            scale,
                            q,
                            &mut scores,
                            out_chunk,
                        );
                    }
                },
            );
            return;
        }
        if let Some(c) = compact {
            let mut tiles = MlaCompactTiles::new(k_dim, v_dim, seq_len);
            self.attend_heads_compact_into(
                c,
                0,
                n_heads,
                seq_len,
                scale,
                q,
                &mut tiles,
                &mut out[..n_heads * v_dim],
            );
        } else {
            let mut scores = Vec::with_capacity(seq_len);
            self.attend_heads_into(
                0,
                n_heads,
                seq_len,
                scale,
                q,
                &mut scores,
                &mut out[..n_heads * v_dim],
            );
        }
    }
}

enum FfnPlan {
    Dense {
        fused_gate_up: bool,
        down_smooth_inv: Option<Vec<f32>>,
    },
    Moe(Box<MoeLayerPlan>),
}

/// Host tensors and checked FFN/experts of one layer.
struct LayerPlan {
    in_ln: Vec<f32>,
    post_ln: Vec<f32>,
    q_a_ln: Vec<f32>,
    kv_a_ln: Vec<f32>,
    o_smooth_inv: Option<Vec<f32>>,
    ffn: FfnPlan,
}

enum Glm4Ffn {
    Dense {
        gate_up: MlpGateUp,
        down_proj: ShardedProj,
        down_smooth_inv: Option<Vec<f32>>,
    },
    Moe(Box<MoeLayerDispatch>),
}

struct Glm4Layer {
    in_ln: Vec<f32>,
    qkv_a_proj: ShardedProj,
    q_a_ln: Vec<f32>,
    kv_a_ln: Vec<f32>,
    q_b_proj: ShardedProj,
    kv_b_proj: ShardedProj,
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    post_ln: Vec<f32>,
    ffn: Glm4Ffn,
}

impl Glm4Layer {
    fn moe_mut(&mut self) -> Option<&mut MoeLayerDispatch> {
        match &mut self.ffn {
            Glm4Ffn::Moe(moe) => Some(moe.as_mut()),
            Glm4Ffn::Dense { .. } => None,
        }
    }

    fn has_prefill_programs(&self) -> bool {
        let rows = MOE_PREFILL_BLOCK_ROWS;
        let wide = |p: &ShardedProj| p.has_batched_variant_for(rows);
        let ffn = match &self.ffn {
            Glm4Ffn::Dense {
                gate_up, down_proj, ..
            } => {
                let up = match gate_up {
                    MlpGateUp::Fused(p) => wide(p),
                    MlpGateUp::Separate { gate, up } => wide(gate) && wide(up),
                };
                up && wide(down_proj)
            }
            Glm4Ffn::Moe(moe) => moe.has_row_batches() && moe.has_shared_row_batch(rows),
        };
        ffn && [
            &self.qkv_a_proj,
            &self.q_b_proj,
            &self.kv_b_proj,
            &self.o_proj,
        ]
        .into_iter()
        .all(wide)
    }
}

struct PrefillChunk {
    hidden: Vec<f32>,
    xn_raw: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv_a: Vec<f32>,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    q_b: Vec<f32>,
    kv_b: Vec<f32>,
    attn: Vec<f32>,
    output: Vec<f32>,
    dense_gate_up: Vec<f32>,
    dense_act: Vec<f32>,
}

impl PrefillChunk {
    fn new(runner: &Glm4MoELitePackRunner, rows: usize) -> Result<Self> {
        let cfg = &runner.cfg;
        let h = cfg.hidden_size;
        let buffer = |width: usize, name| {
            zeroed_f32(checked_dimension(rows.checked_mul(width), name)?, name)
        };
        Ok(Self {
            hidden: buffer(h, "glm4-moe-lite prefill hidden")?,
            xn_raw: buffer(h, "glm4-moe-lite prefill xn_raw")?,
            xn_rot: buffer(h, "glm4-moe-lite prefill xn_rot")?,
            qkv_a: buffer(cfg.qkv_a_dim, "glm4-moe-lite prefill qkv_a")?,
            q_a_norm: buffer(cfg.q_lora_rank, "glm4-moe-lite prefill q_a_norm")?,
            kv_a_norm: buffer(cfg.kv_lora_rank, "glm4-moe-lite prefill kv_a_norm")?,
            q_b: buffer(cfg.q_b_dim, "glm4-moe-lite prefill q_b")?,
            kv_b: buffer(cfg.kv_b_dim, "glm4-moe-lite prefill kv_b")?,
            attn: buffer(cfg.attn_out_dim, "glm4-moe-lite prefill attention")?,
            output: buffer(h, "glm4-moe-lite prefill output")?,
            dense_gate_up: buffer(
                runner.scratch.dense_gu_buf.len(),
                "glm4-moe-lite prefill dense gate/up",
            )?,
            dense_act: buffer(
                runner.scratch.dense_act_buf.len(),
                "glm4-moe-lite prefill dense activation",
            )?,
        })
    }
}

struct Glm4Scratch {
    hidden: Vec<f32>,
    xn_raw: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv_a_buf: Vec<f32>,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    k_rot_buf: Vec<f32>,
    rope_tmp: Vec<f32>,
    q_b_buf: Vec<f32>,
    kv_b_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    o_buf: Vec<f32>,
    dense_gu_buf: Vec<f32>,
    dense_act_buf: Vec<f32>,
    ffn_out: Vec<f32>,
    moe: Option<MoeScratch>,
    logits: Vec<f32>,
}

/// Multi-core `.n40pack` runner for GLM-4.7-Flash (`ArchFamily::Glm4MoELite`).
pub struct Glm4MoELitePackRunner {
    pub(crate) chat_template: PackChatTemplate,
    cfg: Glm4MoELitePackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn Npu40Device>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<Glm4Layer>,
    kv_caches: Vec<MlaKvCache>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    rope: MlaRopeTable,
    scratch: Glm4Scratch,
    prefill_rows: usize,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Glm4MoELitePackRunner {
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

impl Glm4MoELitePackRunner {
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
                "--expert-budget-mib is not supported for Glm4MoELite packs yet".into(),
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
        if arch.family != ArchFamily::Glm4MoELite {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Glm4MoELite in {}, got {:?}",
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

        let mut cfg = Glm4MoELitePackConfig::from_pack(&reader, arch)?;
        extend_generation_eos(&reader, &mut cfg.eos_token_ids)?;
        let chat_template = ChatTemplate::for_pack(&reader);
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;
        let h = cfg.hidden_size;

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

        // Check every layer and entry before opening the device or allocating DDR.
        entries.projection("lm_head", h, cfg.vocab_size)?;
        let mut plans = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let plan = cfg.plan_layer(&mut entries, l)?;
            if let FfnPlan::Moe(ref moe_plan) = plan.ffn {
                let (plan_in, plan_out) = moe_plan.max_io_bytes();
                if plan_in > max_in || plan_out > max_out {
                    return Err(ExtRuntimeError::Validation(format!(
                        "layer {l}: expert transfers of {plan_in} and {plan_out} B exceed the I/O buffers ({max_in} and {max_out} B)"
                    )));
                }
            }
            plans.push(plan);
        }
        entries.reject_unused()?;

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
            let qkv_a_proj = load_proj(&mut alloc, &name("qkv_a_proj"), h, cfg.qkv_a_dim)?;
            let q_b_proj = load_proj(&mut alloc, &name("q_b_proj"), cfg.q_lora_rank, cfg.q_b_dim)?;
            let kv_b_proj = load_proj(
                &mut alloc,
                &name("kv_b_proj"),
                cfg.kv_lora_rank,
                cfg.kv_b_dim,
            )?;
            let o_proj = load_proj(&mut alloc, &name("o_proj"), cfg.attn_out_dim, h)?;

            let ffn = match plan.ffn {
                FfnPlan::Dense {
                    fused_gate_up,
                    down_smooth_inv,
                } => {
                    let inter = cfg.intermediate_size;
                    let gate_up = if fused_gate_up {
                        MlpGateUp::Fused(load_proj(
                            &mut alloc,
                            &name("gate_up_proj"),
                            h,
                            2 * inter,
                        )?)
                    } else {
                        MlpGateUp::Separate {
                            gate: load_proj(&mut alloc, &name("gate_proj"), h, inter)?,
                            up: load_proj(&mut alloc, &name("up_proj"), h, inter)?,
                        }
                    };
                    let down_proj = load_proj(&mut alloc, &name("down_proj"), inter, h)?;
                    Glm4Ffn::Dense {
                        gate_up,
                        down_proj,
                        down_smooth_inv,
                    }
                }
                FfnPlan::Moe(moe_plan) => Glm4Ffn::Moe(Box::new(MoeLayerDispatch::load(
                    &reader,
                    *moe_plan,
                    &opts.backend,
                    dev.as_ref(),
                    &mut alloc,
                    io.as_ref(),
                    opts.shared_io,
                )?)),
            };

            layers.push(Glm4Layer {
                in_ln: plan.in_ln,
                qkv_a_proj,
                q_a_ln: plan.q_a_ln,
                kv_a_ln: plan.kv_a_ln,
                q_b_proj,
                kv_b_proj,
                o_proj,
                o_smooth_inv: plan.o_smooth_inv,
                post_ln: plan.post_ln,
                ffn,
            });
            let kv = if opts.kv_compact {
                MlaKvCache::new_compact(
                    opts.max_seq_len,
                    cfg.num_attention_heads,
                    cfg.qk_head_dim,
                    cfg.v_head_dim,
                )?
            } else {
                MlaKvCache::new(
                    opts.max_seq_len,
                    cfg.num_attention_heads,
                    cfg.qk_head_dim,
                    cfg.v_head_dim,
                )?
            };
            kv_caches.push(kv);
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.vocab_size)?;
        let mut prefill_rows = 1;
        if reader.has_required_feature(FEATURE_BATCHED_GEMM_V1)
            && reader.has_required_feature(FEATURE_VARIANT_IO_V1)
            && layers.iter().all(Glm4Layer::has_prefill_programs)
            && MoeLayerDispatch::place_row_batches(
                layers.iter_mut().filter_map(Glm4Layer::moe_mut),
                dev.as_ref(),
                io.as_ref(),
                &mut alloc,
            )?
        {
            prefill_rows = MOE_PREFILL_BLOCK_ROWS;
            for moe in layers.iter_mut().filter_map(Glm4Layer::moe_mut) {
                moe.use_row_batches(true);
            }
        }
        MoeLayerDispatch::place_programs(
            layers.iter_mut().filter_map(Glm4Layer::moe_mut),
            dev.as_ref(),
            &mut alloc,
            opts.verbose,
        )?;
        let rope = MlaRopeTable::new(
            opts.max_seq_len,
            cfg.qk_rope_head_dim,
            cfg.rope_theta,
            cfg.rope_interleave,
        )?;
        let has_dense = cfg.first_k_dense_replace > 0;
        let has_moe = cfg.first_k_dense_replace < cfg.num_hidden_layers;
        let dense_gu_len = if has_dense {
            checked_dimension(
                cfg.intermediate_size.checked_mul(2),
                "glm4-moe-lite dense_gu_buf",
            )?
        } else {
            0
        };
        let scratch = Glm4Scratch {
            hidden: zeroed_f32(h, "glm4-moe-lite hidden")?,
            xn_raw: zeroed_f32(h, "glm4-moe-lite xn_raw")?,
            xn_rot: zeroed_f32(h, "glm4-moe-lite xn_rot")?,
            qkv_a_buf: zeroed_f32(cfg.qkv_a_dim, "glm4-moe-lite qkv_a_buf")?,
            q_a_norm: zeroed_f32(cfg.q_lora_rank, "glm4-moe-lite q_a_norm")?,
            kv_a_norm: zeroed_f32(cfg.kv_lora_rank, "glm4-moe-lite kv_a_norm")?,
            k_rot_buf: zeroed_f32(cfg.qk_rope_head_dim, "glm4-moe-lite k_rot_buf")?,
            rope_tmp: zeroed_f32(cfg.qk_rope_head_dim, "glm4-moe-lite rope_tmp")?,
            q_b_buf: zeroed_f32(cfg.q_b_dim, "glm4-moe-lite q_b_buf")?,
            kv_b_buf: zeroed_f32(cfg.kv_b_dim, "glm4-moe-lite kv_b_buf")?,
            attn_buf: zeroed_f32(cfg.attn_out_dim, "glm4-moe-lite attn_buf")?,
            o_buf: zeroed_f32(h, "glm4-moe-lite o_buf")?,
            dense_gu_buf: zeroed_f32(dense_gu_len, "glm4-moe-lite dense_gu_buf")?,
            dense_act_buf: zeroed_f32(
                if has_dense { cfg.intermediate_size } else { 0 },
                "glm4-moe-lite dense_act_buf",
            )?,
            ffn_out: zeroed_f32(h, "glm4-moe-lite ffn_out")?,
            moe: if has_moe {
                Some(MoeScratch::new(cfg.moe_dims()?))
            } else {
                None
            },
            logits: zeroed_f32(cfg.vocab_size, "glm4-moe-lite logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (Glm4MoELite, runtime=npu40-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
                cfg.model_name,
                alloc.total_allocated as f64 / (1024.0 * 1024.0),
            );
            MoeLayerDispatch::report_input_reuse(layers.iter().filter_map(
                |layer| match &layer.ffn {
                    Glm4Ffn::Moe(moe) => Some(moe.as_ref()),
                    Glm4Ffn::Dense { .. } => None,
                },
            ));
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
            rope,
            scratch,
            prefill_rows,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn config(&self) -> &Glm4MoELitePackConfig {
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
            if let Glm4Ffn::Moe(moe) = &mut layer.ffn {
                result = result.and(moe.shutdown());
            }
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
        ChatTemplate::or_general(&self.chat_template, ArchFamily::Glm4MoELite).render(
            user_prompt,
            thought_stub,
            None,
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

    fn dispatch_totals(&self) -> DispatchTotals {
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
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let q_rank = self.cfg.q_lora_rank;
        let kv_rank = self.cfg.kv_lora_rank;
        let qk_nope = self.cfg.qk_nope_head_dim;
        let qk_head = self.cfg.qk_head_dim;
        let inter = self.cfg.intermediate_size;
        let attn_scale = (qk_head as f32).sqrt().recip();

        let sc = &mut self.scratch;
        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut sc.hidden);

        for (l, layer) in self.layers.iter_mut().enumerate() {
            rms_norm_into(&sc.hidden, &layer.in_ln, eps, &mut sc.xn_rot);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            run_sharded_proj::<TRACE>(
                &layer.qkv_a_proj,
                &sc.xn_rot,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.qkv_a_buf,
                npu_ns,
            )?;
            let q_a = &sc.qkv_a_buf[..q_rank];
            let kv_a_nope = &sc.qkv_a_buf[q_rank..q_rank + kv_rank];
            sc.k_rot_buf
                .copy_from_slice(&sc.qkv_a_buf[q_rank + kv_rank..]);

            rms_norm_into(q_a, &layer.q_a_ln, MLA_LORA_RMS_NORM_EPS, &mut sc.q_a_norm);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.q_a_norm, hblk);
            }
            run_sharded_proj::<TRACE>(
                &layer.q_b_proj,
                &sc.q_a_norm,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.q_b_buf,
                npu_ns,
            )?;

            rms_norm_into(
                kv_a_nope,
                &layer.kv_a_ln,
                MLA_LORA_RMS_NORM_EPS,
                &mut sc.kv_a_norm,
            );
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.kv_a_norm, hblk);
            }
            run_sharded_proj::<TRACE>(
                &layer.kv_b_proj,
                &sc.kv_a_norm,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.kv_b_buf,
                npu_ns,
            )?;

            self.rope.apply_q_heads_inplace(
                &mut sc.q_b_buf,
                pos,
                qk_nope,
                qk_head,
                &mut sc.rope_tmp,
            );
            self.rope
                .apply_vec_inplace(&mut sc.k_rot_buf, pos, &mut sc.rope_tmp);

            let kv = &mut self.kv_caches[l];
            kv.write_pos(pos, &sc.kv_b_buf, &sc.k_rot_buf, qk_nope);
            kv.attend_into(
                &sc.q_b_buf,
                pos + 1,
                attn_scale,
                &mut sc.attn_buf,
                kv_compact,
            );

            apply_prep_inplace(&mut sc.attn_buf, hblk, layer.o_smooth_inv.as_deref());
            run_sharded_proj::<TRACE>(
                &layer.o_proj,
                &sc.attn_buf,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.o_buf,
                npu_ns,
            )?;
            crate::host_simd::add_inplace(&mut sc.hidden, &sc.o_buf);

            // The router reads the normalized hidden state before the pack's rotation.
            rms_norm_into(&sc.hidden, &layer.post_ln, eps, &mut sc.xn_raw);
            sc.xn_rot.copy_from_slice(&sc.xn_raw);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }
            match &mut layer.ffn {
                Glm4Ffn::Dense {
                    gate_up,
                    down_proj,
                    down_smooth_inv,
                } => {
                    match gate_up {
                        MlpGateUp::Fused(gu) => {
                            run_sharded_proj::<TRACE>(
                                gu,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.dense_gu_buf[..2 * inter],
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
                                &mut sc.dense_gu_buf[..inter],
                                npu_ns,
                            )?;
                            run_sharded_proj::<TRACE>(
                                up,
                                &sc.xn_rot,
                                &self.opts.backend,
                                self.dev.as_ref(),
                                self.io.as_mut(),
                                self.opts.timeout_ms,
                                &mut sc.dense_gu_buf[inter..2 * inter],
                                npu_ns,
                            )?;
                        }
                    }
                    crate::host_simd::silu_mul_into(
                        &sc.dense_gu_buf[..inter],
                        &sc.dense_gu_buf[inter..2 * inter],
                        &mut sc.dense_act_buf[..inter],
                    );
                    apply_prep_inplace(
                        &mut sc.dense_act_buf[..inter],
                        hblk,
                        down_smooth_inv.as_deref(),
                    );
                    run_sharded_proj::<TRACE>(
                        down_proj,
                        &sc.dense_act_buf[..inter],
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        &mut sc.ffn_out,
                        npu_ns,
                    )?;
                }
                Glm4Ffn::Moe(moe) => {
                    moe.forward_token::<TRACE>(
                        &sc.xn_raw,
                        &sc.xn_rot,
                        hblk,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        sc.moe.as_mut().expect("MoE scratch"),
                        &mut sc.ffn_out,
                        npu_ns,
                        None,
                    )?;
                }
            }
            crate::host_simd::add_inplace(&mut sc.hidden, &sc.ffn_out);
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
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let q_rank = cfg.q_lora_rank;
        let kv_rank = cfg.kv_lora_rank;
        let qk_nope = cfg.qk_nope_head_dim;
        let qk_head = cfg.qk_head_dim;
        let inter = cfg.intermediate_size;
        let attn_scale = (qk_head as f32).sqrt().recip();

        let hidden = &mut chunk.hidden[..rows * h];
        let xn_raw = &mut chunk.xn_raw[..rows * h];
        let xn_rot = &mut chunk.xn_rot[..rows * h];
        let qkv_a = &mut chunk.qkv_a[..rows * cfg.qkv_a_dim];
        let q_a_norm = &mut chunk.q_a_norm[..rows * q_rank];
        let kv_a_norm = &mut chunk.kv_a_norm[..rows * kv_rank];
        let q_b = &mut chunk.q_b[..rows * cfg.q_b_dim];
        let kv_b = &mut chunk.kv_b[..rows * cfg.kv_b_dim];
        let attn = &mut chunk.attn[..rows * cfg.attn_out_dim];
        let output = &mut chunk.output[..rows * h];
        let sc = &mut self.scratch;

        for (&tid, x) in prompt_ids.iter().zip(hidden.chunks_exact_mut(h)) {
            self.embed_tokens.decode_row_scaled(tid as usize, 1.0, x);
        }

        for (l, layer) in self.layers.iter_mut().enumerate() {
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
            project(&layer.qkv_a_proj, xn_rot, qkv_a)?;
            for ((compressed, q), kv) in qkv_a
                .chunks_exact(cfg.qkv_a_dim)
                .zip(q_a_norm.chunks_exact_mut(q_rank))
                .zip(kv_a_norm.chunks_exact_mut(kv_rank))
            {
                rms_norm_into(
                    &compressed[..q_rank],
                    &layer.q_a_ln,
                    MLA_LORA_RMS_NORM_EPS,
                    q,
                );
                apply_prep_inplace(q, hblk, None);
                rms_norm_into(
                    &compressed[q_rank..q_rank + kv_rank],
                    &layer.kv_a_ln,
                    MLA_LORA_RMS_NORM_EPS,
                    kv,
                );
                apply_prep_inplace(kv, hblk, None);
            }
            project(&layer.q_b_proj, q_a_norm, q_b)?;
            project(&layer.kv_b_proj, kv_a_norm, kv_b)?;

            let cache = &mut self.kv_caches[l];
            for (r, (((compressed, q), kv), attn)) in qkv_a
                .chunks_exact_mut(cfg.qkv_a_dim)
                .zip(q_b.chunks_exact_mut(cfg.q_b_dim))
                .zip(kv_b.chunks_exact(cfg.kv_b_dim))
                .zip(attn.chunks_exact_mut(cfg.attn_out_dim))
                .enumerate()
            {
                let pos = start + r;
                let k_rot = &mut compressed[q_rank + kv_rank..];
                self.rope
                    .apply_q_heads_inplace(q, pos, qk_nope, qk_head, &mut sc.rope_tmp);
                self.rope.apply_vec_inplace(k_rot, pos, &mut sc.rope_tmp);
                cache.write_pos(pos, kv, k_rot, qk_nope);
                cache.attend_into(q, pos + 1, attn_scale, attn, false);
                apply_prep_inplace(attn, hblk, layer.o_smooth_inv.as_deref());
            }
            project(&layer.o_proj, attn, output)?;
            for (((x, o), raw), rot) in hidden
                .chunks_exact_mut(h)
                .zip(output.chunks_exact(h))
                .zip(xn_raw.chunks_exact_mut(h))
                .zip(xn_rot.chunks_exact_mut(h))
            {
                crate::host_simd::add_inplace(x, o);
                rms_norm_into(x, &layer.post_ln, eps, raw);
                rot.copy_from_slice(raw);
                apply_prep_inplace(rot, hblk, None);
            }
            match &mut layer.ffn {
                Glm4Ffn::Dense {
                    gate_up,
                    down_proj,
                    down_smooth_inv,
                } => {
                    let gate_up_rows = &mut chunk.dense_gate_up[..rows * 2 * inter];
                    let act_rows = &mut chunk.dense_act[..rows * inter];
                    match gate_up {
                        MlpGateUp::Fused(p) => project(p, xn_rot, gate_up_rows)?,
                        MlpGateUp::Separate { gate, up } => {
                            let (g, u) = gate_up_rows.split_at_mut(rows * inter);
                            project(gate, xn_rot, g)?;
                            project(up, xn_rot, u)?;
                        }
                    }
                    for (r, act) in act_rows.chunks_exact_mut(inter).enumerate() {
                        let (g, u) = match gate_up {
                            MlpGateUp::Fused(_) => (2 * r, 2 * r + 1),
                            MlpGateUp::Separate { .. } => (r, rows + r),
                        };
                        crate::host_simd::silu_mul_into(
                            &gate_up_rows[g * inter..(g + 1) * inter],
                            &gate_up_rows[u * inter..(u + 1) * inter],
                            act,
                        );
                        apply_prep_inplace(act, hblk, down_smooth_inv.as_deref());
                    }
                    project(down_proj, act_rows, output)?;
                }
                Glm4Ffn::Moe(moe) => {
                    moe.forward_block::<TRACE>(
                        rows,
                        start,
                        xn_raw,
                        xn_rot,
                        hblk,
                        &self.opts.backend,
                        self.dev.as_ref(),
                        self.io.as_mut(),
                        self.opts.timeout_ms,
                        sc.moe.as_mut().expect("MoE scratch"),
                        output,
                        npu_ns,
                        None,
                        None,
                    )?;
                }
            }
            for (x, ffn) in hidden.chunks_exact_mut(h).zip(output.chunks_exact(h)) {
                crate::host_simd::add_inplace(x, ffn);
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
        if let Some(moe) = &mut self.scratch.moe {
            moe.prefill_stats = Default::default();
        }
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
                for moe in self.layers.iter_mut().filter_map(Glm4Layer::moe_mut) {
                    moe.restore_decode_programs(dev.as_ref(), io, None)?;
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
            DispatchTotals::default()
        };
        let mut prefill_npu_ns = 0u64;
        let t_prefill = Instant::now();
        self.prefill_body::<TRACE>(prompt_ids, None, &mut prefill_npu_ns)?;
        let moe_prefill = self.scratch.moe.as_ref().map(|moe| moe.prefill_stats);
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
        Ok(PackGenReport {
            model_name: self.cfg.model_name.clone(),
            arch_family: format!("{:?}", ArchFamily::Glm4MoELite),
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
            moe_prefill: moe_prefill.filter(|s| self.prefill_rows > 1 && s.chunks > 0),
            phase_timings: None,
            expert_stream: None,
        })
    }
}

#[cfg(test)]
mod tests;
