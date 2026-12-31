// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `.n40pack` runner for Qwen3-30B-A3B and its sisters (`ArchFamily::Qwen3MoE`,
//! `model_type = "qwen3_moe"`): Qwen3-30B-A3B, Qwen3-30B-A3B-Instruct-2507, and
//! Qwen3-Coder-30B-A3B-Instruct.
//!
//! All 48 layers are full-attention GQA (32 query heads, 4 KV heads, `head_dim = 128`, per-head
//! `q_norm`/`k_norm`, full-head split-half RoPE, no biases, no sliding window) followed by a
//! 128-expert SwiGLU MoE (`I = 768`, top-8, softmax over all experts with `norm_topk_prob = true`,
//! no shared expert, no biases).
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
use crate::pack_chat::{ChatTemplate, PackChatTemplate, extend_generation_eos, extend_text_eos};
use crate::pack_llm::{
    BankAllocator, DispatchPhase, DispatchReport, DispatchTotals, DispatchTraceFile, FlatKvCache,
    HostTable, PackBackend, PackGenReport, PackLlmOptions, ShardedProj, SharedIoArena, TokenSink,
    apply_prep_inplace, check_lm_head_bank_spans, check_pack_relocs, checked_arena_bytes,
    checked_dimension, extract_pack_compiler_info, fwht_blocks_inplace, load_sharded_proj,
    open_mock_device, pack_batched_arena_requirements, parse_hadamard_max_block,
    prompt_logits_buffer, read_host_f32, read_host_table, rms_norm_heads_inplace, rms_norm_into,
    run_proj_rows, run_sharded_argmax, run_sharded_proj, run_with_dispatch_trace,
    runtime_build_info, top5_logits, validate_length, validate_proj_entry, zeroed_f32,
};
use crate::pack_qwen::{PartialRopeTable, RopeScaling};
use crate::schema::{ArchFamily, XyloArch};

/// Upper bound on `num_hidden_layers` before a full pack's entry count is checked (so reduced
/// `pack-probe --m1-stages` packs can still size their I/O arena).
const MAX_QWEN3_MOE_LAYERS: usize = 4096;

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

/// Parsed configuration for a `Qwen3MoeForCausalLM` `.n40pack` bundle (`ArchFamily::Qwen3MoE`).
#[derive(Debug, Clone)]
pub struct Qwen3MoEPackConfig {
    pub model_name: String,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub qkv_proj_dim: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
}

/// Arena sizing helper for `pack-probe --m1-stages` and `Qwen3MoEPackRunner::load`.
pub(crate) fn qwen3_moe_arena_requirements(
    reader: &N40PackArchive,
    arch: &XyloArch,
) -> Result<(usize, usize)> {
    Qwen3MoEPackConfig::from_pack(reader, arch)?.arena_requirements(reader)
}

impl Qwen3MoEPackConfig {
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
        let gate_up_dim = checked_dimension(
            self.moe_intermediate_size.checked_mul(2),
            "Qwen3-MoE gate/up",
        )?;
        let max_in_elems = self
            .hidden_size
            .max(self.q_dim)
            .max(self.moe_intermediate_size);
        let max_out_elems = self
            .vocab_size
            .max(self.hidden_size)
            .max(self.qkv_proj_dim)
            .max(gate_up_dim);
        let base_max_in = checked_arena_bytes(max_in_elems, a16 * w6, "Qwen3-MoE input arena")?;
        let base_max_out = checked_arena_bytes(max_out_elems, a16, "Qwen3-MoE output arena")?;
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
            Some(Value::String(mt)) if mt == "qwen3_moe" => {}
            Some(other) => {
                return Err(ExtRuntimeError::Validation(format!(
                    "qwen3-moe: config.json model_type {other} is not supported, expected \"qwen3_moe\""
                )));
            }
            None => {
                return Err(ExtRuntimeError::Validation(
                    "qwen3-moe: config.json missing model_type".into(),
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
            ("norm_topk_prob", serde_json::json!(true)),
            ("use_sliding_window", serde_json::json!(false)),
            ("decoder_sparse_step", serde_json::json!(1)),
            ("attn_output_gate", serde_json::json!(false)),
            ("mlp_bias", serde_json::json!(false)),
            ("n_shared_experts", serde_json::json!(0)),
            ("shared_expert_intermediate_size", serde_json::json!(0)),
        ] {
            if let Some(got) = set(&v, key)
                && *got != supported
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "qwen3-moe: {key} {got} is not supported, only {supported}"
                )));
            }
        }
        if let Some(layers) = set(&v, "mlp_only_layers") {
            match layers.as_array() {
                Some(arr) if arr.is_empty() => {}
                _ => {
                    return Err(ExtRuntimeError::Validation(format!(
                        "qwen3-moe: mlp_only_layers {layers} is not supported, only []"
                    )));
                }
            }
        }
        if set(&v, "sliding_window").is_some() {
            return Err(ExtRuntimeError::Validation(
                "qwen3-moe: sliding_window is not supported".into(),
            ));
        }
        if set(&v, "rope_scaling").is_some() {
            return Err(ExtRuntimeError::Validation(
                "qwen3-moe: rope_scaling is not supported".into(),
            ));
        }
        if let Some(scale) = opt_f64(&v, "routed_scaling_factor")?
            && scale != 1.0
        {
            return Err(ExtRuntimeError::Validation(format!(
                "qwen3-moe: routed_scaling_factor {scale} is not supported, only 1.0"
            )));
        }
        for key in top_obj.keys() {
            if key.starts_with("mrope_") {
                return Err(ExtRuntimeError::Validation(format!(
                    "qwen3-moe: {key} is not supported"
                )));
            }
        }
        if let Some(factor) = opt_f64(&v, "partial_rotary_factor")?
            && factor != 1.0
        {
            return Err(ExtRuntimeError::Validation(format!(
                "qwen3-moe: partial_rotary_factor {factor} is not supported, only 1.0"
            )));
        }

        let top_rope_theta = opt_f64(&v, "rope_theta")?;
        let mut param_rope_theta = None;
        if let Some(rp) = set(&v, "rope_parameters") {
            let Some(rp_obj) = rp.as_object() else {
                return Err(ExtRuntimeError::Validation(
                    "qwen3-moe: rope_parameters must be an object".into(),
                ));
            };
            for key in rp_obj.keys() {
                if !matches!(
                    key.as_str(),
                    "rope_type" | "type" | "rope_theta" | "partial_rotary_factor"
                ) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "qwen3-moe: rope_parameters.{key} is not supported"
                    )));
                }
            }
            for key in ["rope_type", "type"] {
                if let Some(kind) = set(rp, key)
                    && *kind != "default"
                {
                    return Err(ExtRuntimeError::Validation(format!(
                        "qwen3-moe: rope_parameters.{key} {kind} is not supported, only \"default\""
                    )));
                }
            }
            if let Some(factor) = opt_f64(rp, "partial_rotary_factor")?
                && factor != 1.0
            {
                return Err(ExtRuntimeError::Validation(format!(
                    "qwen3-moe: rope_parameters.partial_rotary_factor {factor} is not supported, only 1.0"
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
                        "qwen3-moe: rope_parameters.rope_theta {theta} does not match rope_theta {top}"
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

        let hidden_size = pos_usize("hidden_size")?;
        let cfg_layers = pos_usize("num_hidden_layers")?;
        if let Some(lt) = set(&v, "layer_types") {
            let Some(arr) = lt.as_array() else {
                return Err(ExtRuntimeError::Validation(
                    "qwen3-moe: layer_types must be an array".into(),
                ));
            };
            if arr.len() != cfg_layers
                || arr
                    .iter()
                    .any(|item| item.as_str() != Some("full_attention"))
            {
                return Err(ExtRuntimeError::Validation(
                    "qwen3-moe: only \"full_attention\" layers are supported".into(),
                ));
            }
        }
        // A test pack may hold only the first layers.
        let num_hidden_layers = match arch.num_hidden_layers {
            Some(n) if n > 0 && (n as usize) <= cfg_layers => n as usize,
            _ => cfg_layers,
        };
        if num_hidden_layers > MAX_QWEN3_MOE_LAYERS {
            return Err(ExtRuntimeError::Validation(format!(
                "qwen3-moe: num_hidden_layers {num_hidden_layers} exceeds limit {MAX_QWEN3_MOE_LAYERS}"
            )));
        }

        let moe_intermediate_size = pos_usize("moe_intermediate_size")?;
        let num_experts = pos_usize("num_experts")?;
        let num_experts_per_tok = pos_usize("num_experts_per_tok")?;
        if num_experts_per_tok > num_experts {
            return Err(ExtRuntimeError::Validation(format!(
                "qwen3-moe: num_experts_per_tok {num_experts_per_tok} exceeds num_experts {num_experts}"
            )));
        }

        let num_attention_heads = pos_usize("num_attention_heads")?;
        let num_key_value_heads = pos_usize("num_key_value_heads")?;
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(ExtRuntimeError::Validation(format!(
                "qwen3-moe: num_attention_heads {num_attention_heads} is not a multiple of num_key_value_heads {num_key_value_heads}"
            )));
        }
        let head_dim = match opt_usize(&v, "head_dim")? {
            Some(0) => {
                return Err(ExtRuntimeError::Validation(
                    "config field 'head_dim' must be positive".into(),
                ));
            }
            Some(d) => d,
            None => {
                if !hidden_size.is_multiple_of(num_attention_heads) {
                    return Err(ExtRuntimeError::Validation(format!(
                        "qwen3-moe: hidden_size {hidden_size} is not a multiple of num_attention_heads {num_attention_heads}"
                    )));
                }
                hidden_size / num_attention_heads
            }
        };
        if !head_dim.is_multiple_of(2) {
            return Err(ExtRuntimeError::Validation(
                "qwen3-moe: head_dim must be even".into(),
            ));
        }

        let q_dim = checked_dimension(
            num_attention_heads.checked_mul(head_dim),
            "Qwen3-MoE query dimension",
        )?;
        let kv_dim = checked_dimension(
            num_key_value_heads.checked_mul(head_dim),
            "Qwen3-MoE key/value dimension",
        )?;
        let qkv_proj_dim = checked_dimension(
            kv_dim.checked_mul(2).and_then(|n| q_dim.checked_add(n)),
            "Qwen3-MoE qkv_proj output dimension",
        )?;
        let vocab_size = pos_usize("vocab_size")?;
        let rms_norm_eps = pos_f64("rms_norm_eps")? as f32;
        if !(rms_norm_eps.is_finite() && rms_norm_eps > 0.0) {
            return Err(ExtRuntimeError::Validation(
                "config field 'rms_norm_eps' must be positive".into(),
            ));
        }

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
            .unwrap_or_else(|| "Qwen3-30B-A3B".to_string());

        Ok(Self {
            model_name,
            hidden_size,
            moe_intermediate_size,
            num_hidden_layers,
            num_experts,
            num_experts_per_tok,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rope_theta,
            rms_norm_eps,
            q_dim,
            kv_dim,
            qkv_proj_dim,
            bos_token_id,
            eos_token_ids,
        })
    }

    fn moe_dims(&self) -> MoeDims {
        MoeDims {
            hidden: self.hidden_size,
            num_experts: self.num_experts,
            top_k: self.num_experts_per_tok,
            inter: self.moe_intermediate_size,
            shared_inter: 0,
        }
    }

    /// Check layer `l` on the host: every projection, host tensor, and expert is present with
    /// the expected kind and shape, and every read entry is recorded in `entries`.
    fn plan_layer(&self, entries: &mut PackEntries<'_>, l: usize) -> Result<LayerPlan> {
        let prefix = format!("layer_{l:02}_");
        let h = self.hidden_size;
        entries.projection(&format!("{prefix}qkv_proj"), h, self.qkv_proj_dim)?;
        entries.projection(&format!("{prefix}o_proj"), self.q_dim, h)?;

        let in_ln = entries.read_tensor(&format!("{prefix}input_layernorm"), &[h])?;
        let post_ln = entries.read_tensor(&format!("{prefix}post_attention_layernorm"), &[h])?;
        let q_norm = entries.read_tensor(&format!("{prefix}q_norm"), &[self.head_dim])?;
        let k_norm = entries.read_tensor(&format!("{prefix}k_norm"), &[self.head_dim])?;
        let o_smooth_inv =
            entries.read_optional_tensor(&format!("{prefix}o_in_smooth_inv"), &[self.q_dim])?;

        let moe = MoeLayerPlan::read_softmax_strict(
            entries.reader,
            l,
            self.moe_dims(),
            &mut entries.used,
        )?;
        let (scale, normalize) = moe.routing();
        if scale != 1.0 || !normalize {
            return Err(ExtRuntimeError::Validation(format!(
                "{prefix}moe_meta.json: routed_scaling_factor {scale} or norm_topk_prob {normalize} is not supported, expected 1.0 and true"
            )));
        }

        Ok(LayerPlan {
            in_ln,
            post_ln,
            q_norm,
            k_norm,
            o_smooth_inv,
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
                            | "chat_template.jinja"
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

/// Host tensors and checked experts of one layer.
struct LayerPlan {
    in_ln: Vec<f32>,
    post_ln: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o_smooth_inv: Option<Vec<f32>>,
    moe: MoeLayerPlan,
}

struct Qwen3MoELayer {
    in_ln: Vec<f32>,
    qkv_proj: ShardedProj,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    o_proj: ShardedProj,
    o_smooth_inv: Option<Vec<f32>>,
    post_ln: Vec<f32>,
    moe: MoeLayerDispatch,
}

struct PrefillChunk {
    hidden: Vec<f32>,
    xn_raw: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv: Vec<f32>,
    attn: Vec<f32>,
    output: Vec<f32>,
}

impl PrefillChunk {
    fn new(cfg: &Qwen3MoEPackConfig, rows: usize) -> Result<Self> {
        let buffer = |width, name| {
            let len = checked_dimension(rows.checked_mul(width), name)?;
            zeroed_f32(len, name)
        };
        let h = cfg.hidden_size;
        Ok(Self {
            hidden: buffer(h, "qwen3-moe prefill hidden")?,
            xn_raw: buffer(h, "qwen3-moe prefill xn_raw")?,
            xn_rot: buffer(h, "qwen3-moe prefill xn_rot")?,
            qkv: buffer(cfg.qkv_proj_dim, "qwen3-moe prefill qkv")?,
            attn: buffer(cfg.q_dim, "qwen3-moe prefill attention")?,
            output: buffer(h, "qwen3-moe prefill output")?,
        })
    }
}

struct Qwen3MoEScratch {
    hidden: Vec<f32>,
    xn_raw: Vec<f32>,
    xn_rot: Vec<f32>,
    qkv_buf: Vec<f32>,
    attn_buf: Vec<f32>,
    o_buf: Vec<f32>,
    ffn_out: Vec<f32>,
    scores_buf: Vec<f32>,
    moe: MoeScratch,
    logits: Vec<f32>,
}

/// Multi-core `.n40pack` runner for Qwen3-MoE (`ArchFamily::Qwen3MoE`).
pub struct Qwen3MoEPackRunner {
    pub(crate) chat_template: PackChatTemplate,
    cfg: Qwen3MoEPackConfig,
    opts: PackLlmOptions,
    dev: Option<Arc<dyn Npu40Device>>,
    io: Option<SharedIoArena>,
    tokenizer: Option<SimpleTokenizer>,
    embed_tokens: HostTable,
    hadamard_blk: usize,
    layers: Vec<Qwen3MoELayer>,
    kv_caches: Vec<FlatKvCache>,
    final_norm: Vec<f32>,
    lm_head: ShardedProj,
    rope: PartialRopeTable,
    scratch: Qwen3MoEScratch,
    prefill_rows: usize,
    ddr_allocated_bytes: u64,
    load_ms: f64,
    pack_compiler: String,
}

impl Drop for Qwen3MoEPackRunner {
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

impl Qwen3MoEPackRunner {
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
                "--expert-budget-mib is not supported for Qwen3MoE packs yet".into(),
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
        if arch.family != ArchFamily::Qwen3MoE {
            return Err(ExtRuntimeError::Validation(format!(
                "expected ArchFamily::Qwen3MoE in {}, got {:?}",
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

        let mut cfg = Qwen3MoEPackConfig::from_pack(&reader, arch)?;
        if cfg.num_hidden_layers > reader.manifest().entries.len() {
            return Err(ExtRuntimeError::Validation(format!(
                "num_hidden_layers {} exceeds the pack's {} entries",
                cfg.num_hidden_layers,
                reader.manifest().entries.len()
            )));
        }
        extend_generation_eos(&reader, &mut cfg.eos_token_ids)?;
        if let Some(tok) = &tokenizer {
            extend_text_eos(tok, &mut cfg.eos_token_ids);
        }
        let chat_template = ChatTemplate::for_pack(&reader);
        let (max_in, max_out) = cfg.arena_requirements(&reader)?;
        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim;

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
            let (plan_in, plan_out) = plan.moe.max_io_bytes();
            if plan_in > max_in || plan_out > max_out {
                return Err(ExtRuntimeError::Validation(format!(
                    "layer {l}: expert transfers of {plan_in} and {plan_out} B exceed the I/O buffers ({max_in} and {max_out} B)"
                )));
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
            let qkv_proj = load_proj(&mut alloc, &name("qkv_proj"), h, cfg.qkv_proj_dim)?;
            let o_proj = load_proj(&mut alloc, &name("o_proj"), q_dim, h)?;
            let moe = MoeLayerDispatch::load(
                &reader,
                plan.moe,
                &opts.backend,
                dev.as_ref(),
                &mut alloc,
                io.as_ref(),
                opts.shared_io,
            )?;
            layers.push(Qwen3MoELayer {
                in_ln: plan.in_ln,
                qkv_proj,
                q_norm: plan.q_norm,
                k_norm: plan.k_norm,
                o_proj,
                o_smooth_inv: plan.o_smooth_inv,
                post_ln: plan.post_ln,
                moe,
            });
            let kv = if opts.kv_compact {
                FlatKvCache::new_compact(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim)?
            } else {
                FlatKvCache::new(opts.max_seq_len, cfg.num_key_value_heads, cfg.head_dim)?
            };
            kv_caches.push(kv);
        }

        let lm_head = load_proj(&mut alloc, "lm_head", h, cfg.vocab_size)?;
        let mut prefill_rows = 1;
        if reader.has_required_feature(FEATURE_BATCHED_GEMM_V1)
            && reader.has_required_feature(FEATURE_VARIANT_IO_V1)
            && layers.iter().all(|layer| {
                layer
                    .qkv_proj
                    .has_batched_variant_for(MOE_PREFILL_BLOCK_ROWS)
                    && layer.o_proj.has_batched_variant_for(MOE_PREFILL_BLOCK_ROWS)
                    && layer.moe.has_row_batches()
            })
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
        let rope = PartialRopeTable::new(
            opts.max_seq_len,
            cfg.head_dim,
            cfg.head_dim,
            cfg.rope_theta,
            RopeScaling::None,
        )?;
        let scratch = Qwen3MoEScratch {
            hidden: zeroed_f32(h, "qwen3-moe hidden")?,
            xn_raw: zeroed_f32(h, "qwen3-moe xn_raw")?,
            xn_rot: zeroed_f32(h, "qwen3-moe xn_rot")?,
            qkv_buf: zeroed_f32(cfg.qkv_proj_dim, "qwen3-moe qkv_buf")?,
            attn_buf: zeroed_f32(q_dim, "qwen3-moe attn_buf")?,
            o_buf: zeroed_f32(h, "qwen3-moe o_buf")?,
            ffn_out: zeroed_f32(h, "qwen3-moe ffn_out")?,
            scores_buf: zeroed_f32(opts.max_seq_len, "qwen3-moe scores")?,
            moe: MoeScratch::new(cfg.moe_dims()),
            logits: zeroed_f32(cfg.vocab_size, "qwen3-moe logits")?,
        };

        let pack_compiler = extract_pack_compiler_info(&reader, lm_head.first_header());
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        if let Some(io) = &io {
            io.write_dispatch_trace_header(pack_path);
        }
        if opts.verbose {
            let (rt_ver, rt_sha) = runtime_build_info();
            eprintln!(
                "  [pack-llm] loaded {} (Qwen3MoE, runtime=npu40-ext {rt_ver}@{rt_sha}, compiler={pack_compiler}, ddr={:.2} MiB, load={load_ms:.1} ms)",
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
            rope,
            scratch,
            prefill_rows,
            ddr_allocated_bytes: alloc.total_allocated,
            load_ms,
            pack_compiler,
        })
    }

    pub fn config(&self) -> &Qwen3MoEPackConfig {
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

    /// The model's chat template for one user message.
    pub fn format_chat_prompt(&self, user_prompt: &str, thought_stub: Option<bool>) -> String {
        ChatTemplate::or_general(&self.chat_template, ArchFamily::Qwen3MoE).render(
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
        let q_dim = self.cfg.q_dim;
        let kv_dim = self.cfg.kv_dim;
        let n_heads = self.cfg.num_attention_heads;
        let attn_scale = (self.cfg.head_dim as f32).sqrt().recip();

        let sc = &mut self.scratch;
        self.embed_tokens
            .decode_row_scaled(token_id, 1.0, &mut sc.hidden);

        for (l, layer) in self.layers.iter_mut().enumerate() {
            rms_norm_into(&sc.hidden, &layer.in_ln, eps, &mut sc.xn_rot);
            if hblk > 1 {
                fwht_blocks_inplace(&mut sc.xn_rot, hblk);
            }

            run_sharded_proj::<TRACE>(
                &layer.qkv_proj,
                &sc.xn_rot,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.qkv_buf,
                npu_ns,
            )?;
            let (q, kv_part) = sc.qkv_buf.split_at_mut(q_dim);
            let (k, v) = kv_part.split_at_mut(kv_dim);
            rms_norm_heads_inplace(q, &layer.q_norm, eps);
            rms_norm_heads_inplace(k, &layer.k_norm, eps);
            self.rope.apply_inplace(q, pos);
            self.rope.apply_inplace(k, pos);

            let kv = &mut self.kv_caches[l];
            kv.write_pos(pos, k, v);
            kv.attend_into(
                q,
                pos + 1,
                n_heads,
                attn_scale,
                None,
                &mut sc.scores_buf,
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
            layer.moe.forward_token::<TRACE>(
                &sc.xn_raw,
                &sc.xn_rot,
                hblk,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut sc.moe,
                &mut sc.ffn_out,
                npu_ns,
                None,
            )?;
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
        let h = self.cfg.hidden_size;
        let q_dim = self.cfg.q_dim;
        let qkv_dim = self.cfg.qkv_proj_dim;
        let eps = self.cfg.rms_norm_eps;
        let hblk = self.hadamard_blk;
        let attn_scale = (self.cfg.head_dim as f32).sqrt().recip();
        let hidden = &mut chunk.hidden[..rows * h];
        let xn_raw = &mut chunk.xn_raw[..rows * h];
        let xn_rot = &mut chunk.xn_rot[..rows * h];
        let qkv = &mut chunk.qkv[..rows * qkv_dim];
        let attn = &mut chunk.attn[..rows * q_dim];
        let output = &mut chunk.output[..rows * h];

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
            let mut project = |proj, x: &[f32], dst: &mut [f32]| {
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
            project(&layer.qkv_proj, xn_rot, qkv)?;
            let kv = &mut self.kv_caches[l];
            for (r, (qkv, attn)) in qkv
                .chunks_exact_mut(qkv_dim)
                .zip(attn.chunks_exact_mut(q_dim))
                .enumerate()
            {
                let pos = start + r;
                let (q, kv_part) = qkv.split_at_mut(q_dim);
                let (k, v) = kv_part.split_at_mut(self.cfg.kv_dim);
                rms_norm_heads_inplace(q, &layer.q_norm, eps);
                rms_norm_heads_inplace(k, &layer.k_norm, eps);
                self.rope.apply_inplace(q, pos);
                self.rope.apply_inplace(k, pos);
                kv.write_pos(pos, k, v);
                kv.attend_into(
                    q,
                    pos + 1,
                    self.cfg.num_attention_heads,
                    attn_scale,
                    None,
                    &mut self.scratch.scores_buf,
                    attn,
                    false,
                );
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
            layer.moe.forward_block::<TRACE>(
                rows,
                start,
                xn_raw,
                xn_rot,
                hblk,
                &self.opts.backend,
                self.dev.as_ref(),
                self.io.as_mut(),
                self.opts.timeout_ms,
                &mut self.scratch.moe,
                output,
                npu_ns,
                None,
                None,
            )?;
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
            let mut chunk = PrefillChunk::new(&self.cfg, rows.min(batched_len))?;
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
            arch_family: format!("{:?}", ArchFamily::Qwen3MoE),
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
