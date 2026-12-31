// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Translates `.dxpack`'s declarative [`ArchSpec`] into runtime execution parameters for all
//! supported LLM, VLM, ASR, and Vision architectures without hardcoded family CLI flags.

use crate::schema::{ActivationKind, ArchFamily, ArchSpec, DxPackManifest, GraphRole, LayerKind, NormKind};

/// High-level execution workload class derived from [`ArchFamily`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadClass {
    AutoregressiveLlm,
    MultimodalVlm,
    SpeechRecognition,
    DrivingPolicy,
    Vision,
}

/// Runtime execution parameters synthesized from a `.dxpack` manifest's [`ArchSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct DeclarativeModelConfig {
    pub model_name: String,
    pub family: ArchFamily,
    pub workload: WorkloadClass,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub gqa_group_size: usize,
    pub vocab_size: usize,
    pub max_context: usize,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub norm_type: NormKind,
    pub activation: ActivationKind,
    pub qk_norm: bool,
    pub tie_embeddings: bool,
    pub sliding_window: Option<usize>,
    pub short_conv_kernel: Option<usize>,
    pub attention_layers: usize,
    pub short_conv_layers: usize,
    pub linear_or_ssm_layers: usize,
    pub is_hybrid_mixer: bool,
    pub kv_cache_bytes_per_token_fp32: u64,
    pub prefill_seq_buckets: Vec<u32>,
    pub decode_graph_count: usize,
    pub lm_head_shards: usize,
    pub has_vision_encoder: bool,
    pub has_audio_encoder: bool,
    pub recommended_spin_us: u32,
}

impl DeclarativeModelConfig {
    /// Translate an [`ArchSpec`] and optional [`DxPackManifest`] graph inventory into runtime config.
    pub fn from_manifest(manifest: &DxPackManifest) -> Self {
        let mut cfg = Self::from_arch(&manifest.arch);
        let mut prefill_buckets = Vec::new();
        let mut decode_count = 0usize;
        let mut lm_head_shards = 0usize;
        for g in &manifest.graphs {
            match g.role {
                GraphRole::Prefill { seq_len } => {
                    if !prefill_buckets.contains(&seq_len) {
                        prefill_buckets.push(seq_len);
                    }
                }
                GraphRole::Decode => decode_count += 1,
                GraphRole::LmHead { .. } => lm_head_shards += 1,
                GraphRole::VisionEncoder => cfg.has_vision_encoder = true,
                GraphRole::AudioEncoder => cfg.has_audio_encoder = true,
                GraphRole::Projector | GraphRole::Generic => {}
            }
        }
        prefill_buckets.sort_unstable();
        prefill_buckets.reverse();
        cfg.prefill_seq_buckets = prefill_buckets;
        cfg.decode_graph_count = decode_count;
        cfg.lm_head_shards = lm_head_shards;
        cfg
    }

    pub fn from_arch(arch: &ArchSpec) -> Self {
        let workload = match arch.family {
            ArchFamily::Llama
            | ArchFamily::Qwen2
            | ArchFamily::Qwen3
            | ArchFamily::Qwen3_5
            | ArchFamily::Qwen4
            | ArchFamily::Lfm2_5
            | ArchFamily::Lfm3
            | ArchFamily::Gemma4
            | ArchFamily::MiniCpm5
            | ArchFamily::Mistral => {
                if arch.vision_encoder.is_some() || arch.audio_encoder.is_some() {
                    WorkloadClass::MultimodalVlm
                } else {
                    WorkloadClass::AutoregressiveLlm
                }
            }
            ArchFamily::Vlm => WorkloadClass::MultimodalVlm,
            ArchFamily::Whisper | ArchFamily::SenseVoice => WorkloadClass::SpeechRecognition,
            ArchFamily::OpenPilot => WorkloadClass::DrivingPolicy,
            ArchFamily::Vision => WorkloadClass::Vision,
        };

        let num_layers = arch.num_layers as usize;
        let heads = arch.num_attention_heads as usize;
        let kv_heads = if arch.num_kv_heads > 0 { arch.num_kv_heads as usize } else { heads };
        let head_dim = if arch.head_dim > 0 {
            arch.head_dim as usize
        } else {
            (arch.hidden_size as usize).checked_div(heads).unwrap_or(0)
        };
        let gqa_group_size = heads.checked_div(kv_heads).unwrap_or(1);

        let (attention_layers, short_conv_layers, linear_or_ssm_layers) = if arch.layer_kinds.is_empty() {
            let attn = if matches!(workload, WorkloadClass::AutoregressiveLlm | WorkloadClass::MultimodalVlm) {
                num_layers
            } else {
                0
            };
            (attn, 0, 0)
        } else {
            let mut a = 0usize;
            let mut s = 0usize;
            let mut l = 0usize;
            for k in &arch.layer_kinds {
                match k {
                    LayerKind::Attention | LayerKind::SlidingAttention => a += 1,
                    LayerKind::ShortConv => s += 1,
                    LayerKind::LinearAttention | LayerKind::GatedDeltaNet | LayerKind::Ssm => l += 1,
                    LayerKind::Moe | LayerKind::VisionBlock | LayerKind::AudioBlock | LayerKind::Conv2d => {}
                }
            }
            (a, s, l)
        };
        let is_hybrid_mixer = (attention_layers > 0 && (short_conv_layers > 0 || linear_or_ssm_layers > 0))
            || matches!(arch.family, ArchFamily::Lfm2_5 | ArchFamily::Lfm3 | ArchFamily::Qwen3_5 | ArchFamily::Qwen4);

        // 2 tensors (K + V) * attention_layers * kv_heads * head_dim * 4 bytes (FP32 KV cache).
        let kv_cache_bytes_per_token_fp32 = 2u64
            .saturating_mul(attention_layers as u64)
            .saturating_mul(kv_heads as u64)
            .saturating_mul(head_dim as u64)
            .saturating_mul(4);

        let recommended_spin_us = match workload {
            WorkloadClass::AutoregressiveLlm | WorkloadClass::MultimodalVlm => 2000,
            WorkloadClass::SpeechRecognition => 1000,
            WorkloadClass::DrivingPolicy | WorkloadClass::Vision => 250,
        };

        Self {
            model_name: arch.model_name.clone(),
            family: arch.family,
            workload,
            num_layers,
            hidden_size: arch.hidden_size as usize,
            intermediate_size: arch.intermediate_size as usize,
            num_attention_heads: heads,
            num_kv_heads: kv_heads,
            head_dim,
            gqa_group_size,
            vocab_size: arch.vocab_size as usize,
            max_context: arch.max_position_embeddings as usize,
            rope_theta: arch.rope_theta,
            norm_eps: arch.norm_eps,
            norm_type: arch.norm_type,
            activation: arch.activation,
            qk_norm: arch.qk_norm,
            tie_embeddings: arch.tie_embeddings,
            sliding_window: arch.sliding_window.map(|w| w as usize),
            short_conv_kernel: arch.short_conv_kernel.map(|k| k as usize),
            attention_layers,
            short_conv_layers,
            linear_or_ssm_layers,
            is_hybrid_mixer,
            kv_cache_bytes_per_token_fp32,
            prefill_seq_buckets: Vec::new(),
            decode_graph_count: 0,
            lm_head_shards: 0,
            has_vision_encoder: arch.vision_encoder.is_some(),
            has_audio_encoder: arch.audio_encoder.is_some(),
            recommended_spin_us,
        }
    }

    /// Estimate FP32 KV cache footprint in bytes for `context_len` tokens.
    pub fn kv_cache_bytes(&self, context_len: usize) -> u64 {
        let effective = match self.sliding_window {
            Some(win) if self.family == ArchFamily::Mistral => context_len.min(win),
            _ => context_len,
        };
        self.kv_cache_bytes_per_token_fp32.saturating_mul(effective as u64)
    }
}
