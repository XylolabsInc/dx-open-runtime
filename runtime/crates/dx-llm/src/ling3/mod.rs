// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host side of Ling-3.0 decoding (`BailingMoeV3ForCausalLM`, `model_type` `bailing_hybrid`).
//! The projections, experts and LM head run on the NPU. The host keeps the token mixers'
//! state and the light ops in FP32: KDA's short convolutions and delta-rule state
//! ([`kda`]), MLA's latent attention over an absorbed cache ([`mla`]) and the expert router
//! ([`route`]).
//!
//! Layer `i` mixes tokens with MLA when `(i + 1) % layer_group_size == 0` (and in a trailing
//! partial group), otherwise with KDA. Layers below `first_k_dense_replace` use a dense
//! SwiGLU; the rest use the routed MoE with one shared expert.

pub mod device;
pub mod host;
pub mod kda;
pub mod mla;
pub mod route;
pub mod runner;
pub mod sim;

use crate::{Error, Result};
use serde_json::Value;
use std::path::Path;

/// The token mixer of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// Kimi Delta Attention: a gated delta-rule recurrence per head.
    Kda,
    /// Multi-head latent attention with a shared 512-wide latent and one RoPE key.
    Mla,
}

/// The `config.json` fields the host side reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden_size: usize,
    /// Layers to run: the model's, or fewer for a truncated pack ([`Config::truncated`]).
    pub num_hidden_layers: usize,
    /// The model's layer count, which the mixer schedule follows.
    pub schedule_layers: usize,
    pub vocab_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub kda_lower_bound: f32,
    pub layer_group_size: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f64,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub first_k_dense_replace: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub rms_norm_eps: f32,
    pub eos_token_id: Option<u32>,
}

fn field<'a>(v: &'a Value, key: &str) -> Result<&'a Value> {
    v.get(key).ok_or_else(|| Error::invalid(format!("config.json: missing {key}")))
}

fn uint(v: &Value, key: &str) -> Result<usize> {
    field(v, key)?
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::invalid(format!("config.json: {key} must be a non-negative integer")))
}

fn float(v: &Value, key: &str) -> Result<f64> {
    field(v, key)?.as_f64().ok_or_else(|| Error::invalid(format!("config.json: {key} must be a number")))
}

fn flag(v: &Value, key: &str) -> Result<bool> {
    field(v, key)?.as_bool().ok_or_else(|| Error::invalid(format!("config.json: {key} must be true or false")))
}

fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    field(v, key)?.as_str().ok_or_else(|| Error::invalid(format!("config.json: {key} must be a string")))
}

fn require(ok: bool, what: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::invalid(format!("config.json: unsupported {what}"))) }
}

impl Config {
    /// Read `config.json` from a checkpoint folder or file.
    pub fn load(path: &Path) -> Result<Self> {
        let file = if path.is_dir() { path.join("config.json") } else { path.to_path_buf() };
        let text = std::fs::read_to_string(&file)
            .map_err(|e| Error::invalid(format!("cannot read {}: {e}", file.display())))?;
        Self::parse(&text)
    }

    /// Parse the publisher's `config.json` text and refuse variants this host code does not
    /// implement (another model type, q/k/v LoRA in KDA, a softmax router, non-interleaved
    /// or scaled RoPE, per-channel MLA gates, an MTP layer).
    pub fn parse(json: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(json).map_err(|e| Error::invalid(format!("config.json: {e}")))?;
        require(text(&v, "model_type")? == "bailing_hybrid", "model_type (want bailing_hybrid)")?;
        require(flag(&v, "no_kda_lora")?, "KDA LoRA")?;
        require(flag(&v, "kda_safe_gate")?, "KDA gate without the lower bound")?;
        require(text(&v, "score_function")? == "sigmoid", "router score function (want sigmoid)")?;
        require(flag(&v, "rope_interleave")?, "rotate-half RoPE (want interleaved)")?;
        require(v.get("rope_scaling").is_none_or(Value::is_null), "rope_scaling")?;
        require(text(&v, "gated_attention_proj_granularity_type")? == "head_wise", "MLA gate granularity")?;
        require(uint(&v, "num_nextn_predict_layers")? == 0, "MTP layers")?;
        require(!flag(&v, "use_qkv_bias")?, "q/k/v biases")?;
        let c = Self {
            hidden_size: uint(&v, "hidden_size")?,
            num_hidden_layers: uint(&v, "num_hidden_layers")?,
            schedule_layers: uint(&v, "num_hidden_layers")?,
            vocab_size: uint(&v, "vocab_size")?,
            num_attention_heads: uint(&v, "num_attention_heads")?,
            head_dim: uint(&v, "head_dim")?,
            short_conv_kernel_size: uint(&v, "short_conv_kernel_size")?,
            kda_lower_bound: float(&v, "kda_lower_bound")? as f32,
            layer_group_size: uint(&v, "layer_group_size")?,
            q_lora_rank: uint(&v, "q_lora_rank")?,
            kv_lora_rank: uint(&v, "kv_lora_rank")?,
            qk_nope_head_dim: uint(&v, "qk_nope_head_dim")?,
            qk_rope_head_dim: uint(&v, "qk_rope_head_dim")?,
            v_head_dim: uint(&v, "v_head_dim")?,
            rope_theta: float(&v, "rope_theta")?,
            num_experts: uint(&v, "num_experts")?,
            num_experts_per_tok: uint(&v, "num_experts_per_tok")?,
            n_group: uint(&v, "n_group")?,
            topk_group: uint(&v, "topk_group")?,
            routed_scaling_factor: float(&v, "routed_scaling_factor")? as f32,
            first_k_dense_replace: uint(&v, "first_k_dense_replace")?,
            intermediate_size: uint(&v, "intermediate_size")?,
            moe_intermediate_size: uint(&v, "moe_intermediate_size")?,
            moe_shared_expert_intermediate_size: uint(&v, "moe_shared_expert_intermediate_size")?,
            rms_norm_eps: float(&v, "rms_norm_eps")? as f32,
            eos_token_id: match v.get("eos_token_id") {
                None | Some(Value::Null) => None,
                Some(_) => Some(u32::try_from(uint(&v, "eos_token_id")?).map_err(|_| Error::invalid("eos_token_id"))?),
            },
        };
        require(c.hidden_size > 0, "hidden_size 0")?;
        require(c.vocab_size > 0, "vocab_size 0")?;
        require(c.num_hidden_layers > 0, "num_hidden_layers 0")?;
        require(c.vocab_size.checked_mul(c.hidden_size).is_some(), "embedding size overflow")?;
        require(c.num_experts.checked_mul(c.hidden_size).is_some(), "router gate size overflow")?;
        require(c.num_experts_per_tok.checked_mul(c.hidden_size).is_some(), "expert buffer size overflow")?;
        require(c.layer_group_size > 0, "layer_group_size 0")?;
        require(c.short_conv_kernel_size > 0, "short_conv_kernel_size 0")?;
        require(c.head_dim > 0 && c.num_attention_heads > 0, "empty heads")?;
        require(c.qk_rope_head_dim.is_multiple_of(2), "odd RoPE width")?;
        c.kda_shape().check()?;
        c.mla_shape().check()?;
        route::Shape::from(&c).check()?;
        Ok(c)
    }

    /// The mixer of layer `i`, as the publisher's layer schedule for the whole model.
    pub fn mixer(&self, i: usize) -> Mixer {
        let g = self.layer_group_size;
        if (i + 1).is_multiple_of(g) || i >= self.schedule_layers / g * g { Mixer::Mla } else { Mixer::Kda }
    }

    /// The first `layers` layers of the model (a truncated pack), on the model's own schedule.
    pub fn truncated(&self, layers: usize) -> Result<Self> {
        if layers == 0 || layers > self.schedule_layers {
            return Err(Error::invalid(format!("cannot run {layers} of {} layers", self.schedule_layers)));
        }
        Ok(Self { num_hidden_layers: layers, ..self.clone() })
    }

    /// Whether layer `i` has the routed MoE (otherwise a dense SwiGLU).
    pub fn is_moe(&self, i: usize) -> bool {
        i >= self.first_k_dense_replace
    }

    pub fn kda_shape(&self) -> kda::Shape {
        kda::Shape {
            heads: self.num_attention_heads,
            head_dim: self.head_dim,
            taps: self.short_conv_kernel_size,
            lower_bound: self.kda_lower_bound,
            eps: self.rms_norm_eps,
        }
    }

    pub fn mla_shape(&self) -> mla::Shape {
        mla::Shape {
            heads: self.num_attention_heads,
            q_rank: self.q_lora_rank,
            kv_rank: self.kv_lora_rank,
            nope: self.qk_nope_head_dim,
            rope: self.qk_rope_head_dim,
            v_dim: self.v_head_dim,
            theta: self.rope_theta,
            eps: self.rms_norm_eps,
        }
    }

    pub fn route_shape(&self) -> route::Shape {
        route::Shape::from(self)
    }
}

impl From<&Config> for route::Shape {
    fn from(c: &Config) -> Self {
        Self {
            experts: c.num_experts,
            top_k: c.num_experts_per_tok,
            groups: c.n_group,
            keep_groups: c.topk_group,
            scale: c.routed_scaling_factor,
        }
    }
}

/// `max |a - b| / max |b|`, the normwise error the host tests report.
pub fn rel_error(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut diff, mut scale) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        if x.is_nan() || y.is_nan() {
            return f64::NAN;
        }
        diff = diff.max((f64::from(x) - f64::from(y)).abs());
        scale = scale.max(f64::from(y).abs());
    }
    if scale == 0.0 { diff } else { diff / scale }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fields of the published Ling-3.0-tiny `config.json` this module reads, plus the
    /// switches it checks.
    pub(crate) const TINY: &str = r#"{"model_type": "bailing_hybrid", "hidden_size": 1536,
        "num_hidden_layers": 24, "vocab_size": 157184, "num_attention_heads": 16, "head_dim": 128,
        "short_conv_kernel_size": 4, "kda_lower_bound": -5, "kda_safe_gate": true,
        "no_kda_lora": true, "layer_group_size": 4, "q_lora_rank": 256, "kv_lora_rank": 512,
        "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128, "rope_theta": 6000000,
        "rope_interleave": true, "rope_scaling": null, "num_experts": 128, "num_experts_per_tok": 8,
        "n_group": 8, "topk_group": 4, "routed_scaling_factor": 2.5, "first_k_dense_replace": 1,
        "intermediate_size": 4608, "moe_intermediate_size": 512,
        "moe_shared_expert_intermediate_size": 512, "rms_norm_eps": 1e-06,
        "score_function": "sigmoid", "gated_attention_proj_granularity_type": "head_wise",
        "num_nextn_predict_layers": 0, "use_qkv_bias": false}"#;

    #[test]
    fn parses_the_tiny_config_and_layer_schedule() {
        let c = Config::parse(TINY).unwrap();
        assert_eq!((c.hidden_size, c.num_attention_heads, c.head_dim, c.kv_lora_rank), (1536, 16, 128, 512));
        assert_eq!((c.kda_lower_bound, c.rope_theta, c.routed_scaling_factor), (-5.0, 6.0e6, 2.5));
        let mla: Vec<usize> = (0..c.num_hidden_layers).filter(|&i| c.mixer(i) == Mixer::Mla).collect();
        assert_eq!(mla, [3, 7, 11, 15, 19, 23]);
        assert!(!c.is_moe(0) && c.is_moe(1) && c.is_moe(23));
        let k = c.kda_shape();
        assert_eq!((k.width(), k.row()), (2048, 5 * 2048 + 16));
        let m = c.mla_shape();
        assert_eq!((m.a_width(), m.q_width(), m.out_width()), (256 + 576 + 16, 16 * 192, 2048));
        // A trailing partial group is all MLA.
        let c = Config::parse(&TINY.replace(r#""num_hidden_layers": 24"#, r#""num_hidden_layers": 26"#)).unwrap();
        assert_eq!(c.mixer(24), Mixer::Mla);
        assert_eq!(c.mixer(25), Mixer::Mla);
        // A truncated pack keeps the whole model's schedule: layers 0-2 stay KDA.
        let t = Config::parse(TINY).unwrap().truncated(3).unwrap();
        assert_eq!(t.num_hidden_layers, 3);
        assert_eq!((t.mixer(1), t.mixer(2)), (Mixer::Kda, Mixer::Kda));
        assert!(t.truncated(25).is_err() && t.truncated(0).is_err());
    }

    #[test]
    fn refuses_variants_it_does_not_implement() {
        for (from, to) in [
            (r#""model_type": "bailing_hybrid""#, r#""model_type": "bailing_moe""#),
            (r#""rope_interleave": true"#, r#""rope_interleave": false"#),
            (r#""rope_scaling": null"#, r#""rope_scaling": {"type": "yarn"}"#),
            (r#""score_function": "sigmoid""#, r#""score_function": "softmax""#),
            (r#""no_kda_lora": true"#, r#""no_kda_lora": false"#),
            (r#""n_group": 8"#, r#""n_group": 6"#),
            (r#""topk_group": 4"#, r#""topk_group": 9"#),
            (r#""num_experts_per_tok": 8"#, r#""num_experts_per_tok": 65"#),
            (r#""head_dim": 128"#, r#""head_dim": "128""#),
        ] {
            let text = TINY.replace(from, to);
            assert_ne!(text, TINY, "{from}");
            assert!(Config::parse(&text).is_err(), "accepted {to}");
        }
    }

    #[test]
    fn rel_error_propagates_nan() {
        assert!(rel_error(&[f32::NAN, 1.0], &[1.0, 1.0]).is_nan());
        assert!(rel_error(&[1.0], &[f32::NAN]).is_nan());
    }

    #[test]
    fn config_rejects_zero_and_overflowing_dimensions() {
        let huge_heads = 1usize << (usize::BITS - 2);
        for (from, to) in [
            (r#""hidden_size": 1536"#, r#""hidden_size": 0"#),
            (r#""vocab_size": 157184"#, r#""vocab_size": 0"#),
            (r#""num_hidden_layers": 24"#, r#""num_hidden_layers": 0"#),
        ] {
            let text = TINY.replace(from, to);
            assert!(Config::parse(&text).is_err(), "accepted {to}");
        }
        let ovf = TINY
            .replace(r#""num_attention_heads": 16"#, &format!(r#""num_attention_heads": {huge_heads}"#))
            .replace(r#""head_dim": 128"#, r#""head_dim": 4"#);
        assert!(Config::parse(&ovf).is_err(), "accepted overflowing head dimensions");
    }
}
