// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Complete device-only Qwen3-VL text decoder over one shared resident arena.
//!
//! Zero host floating-point arithmetic runs during prefill or decode:
//! - One compiled graph per operation shape is loaded once and reused across
//!   every transformer layer and LM-head shard by rebinding `WEIGHT` in the
//!   shared arena (`norm_qkv`, `qk_norm_rotary`, `post_mlp`, `head_shard`).
//! - All `num_layers` KV caches live in disjoint guarded `SharedAttention` slabs
//!   inside the same arena.
//! - Multi-head Q/K RMSNorm + half-pair RoPE runs in one fused `qk_norm_rotary`
//!   graph per layer instead of per-head loops.
//! - Final RMSNorm + input balancing + absmax, sharded LM head argmax, and
//!   cross-shard winner selection run on the NPU; the host receives only
//!   `(best_shard, best_local_idx)` as exact integers and schedules the next
//!   token's embedding row lookup on the NPU.
//! - An explicit on-device DeepStack residual injection hook (`residual_add`)
//!   sits after every layer listed in `config.deepstack_layers` so the vision
//!   tower step can inject visual features without refactoring the layer loop.

mod sampling;

use super::{GUARD, LIMIT, bytes, check};
use crate::npu_attn::shared::{
    Graphs as AttentionGraphs, QWEN3_VL_MAX_CAPACITY, Row as AttentionRow, SharedAttention, Slab, Storage,
};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, DType, Model, Session, SessionPlan, Submission};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Size of every guard buffer in bytes (matches the 64-word unused move input).
pub const GUARD_BYTES: u64 = 4 * GUARD as u64;
const PAGE: u64 = 4096;
const ARGMAX_CHANNELS: usize = 64;
const ARGMAX_SHARD_LANE: usize = 16;
const ARGMAX_LOCAL_LANE: usize = 32;

/// Full Qwen3-VL text decoder geometry and config parameters read from `config.json` / `manifest.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub num_layers: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub capacity: usize,
    pub limit: usize,
    pub packed_kv: bool,
    pub eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub mrope_section: Vec<usize>,
    pub mrope_interleaved: bool,
    /// Full shard width (64-aligned) for `head_shard.dxnn`.
    pub head_shard_size: usize,
    /// 0-based text decoder layer indices after which DeepStack visual features may be added.
    pub deepstack_layers: Vec<usize>,
}

impl ModelConfig {
    pub fn q_words(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_words(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn qk_words(&self) -> usize {
        self.q_words() + self.kv_words()
    }

    pub fn qkv_words(&self) -> usize {
        self.q_words() + 2 * self.kv_words()
    }

    pub fn cache_move_words(&self) -> usize {
        if self.packed_kv { self.kv_words() } else { self.head_dim }
    }

    pub fn slab(&self) -> Slab {
        Slab {
            width: self.head_dim,
            capacity: self.capacity,
            heads: self.heads,
            kv_heads: self.kv_heads,
            residual: self.width,
            packed: self.packed_kv,
        }
    }

    /// Number of full-sized LM head shards (`>= 1` when `vocab >= head_shard_size`, else `1` single shard).
    pub fn full_head_shards(&self) -> usize {
        if self.vocab <= self.head_shard_size { 1 } else { self.vocab / self.head_shard_size }
    }

    /// Live rows in the trailing smaller shard (`0` if `vocab <= head_shard_size` or divisible).
    pub fn tail_head_rows(&self) -> usize {
        if self.vocab <= self.head_shard_size { 0 } else { self.vocab % self.head_shard_size }
    }

    /// Total number of LM head shards (`full_head_shards + usize::from(tail_head_rows > 0)`).
    pub fn num_head_shards(&self) -> usize {
        self.full_head_shards() + usize::from(self.tail_head_rows() > 0)
    }

    /// Live vocabulary rows owned by LM head shard `shard`.
    pub fn shard_live_rows(&self, shard: usize) -> usize {
        let off = shard * self.head_shard_size;
        self.head_shard_size.min(self.vocab.saturating_sub(off))
    }

    fn check(&self) -> Result<()> {
        let shard_ok =
            self.head_shard_size >= 64 && self.head_shard_size <= 65472 && self.head_shard_size.is_multiple_of(64);
        let ds_ok = self.deepstack_layers.iter().all(|&l| l < self.num_layers);
        let mut ds_sorted = self.deepstack_layers.clone();
        ds_sorted.sort_unstable();
        let ds_unique = ds_sorted.windows(2).all(|w| w[0] < w[1]);
        check(
            self.num_layers > 0
                && self.width > 0
                && self.width <= 4096
                && self.width.is_multiple_of(64)
                && matches!(self.head_dim, 64 | 128)
                && (1..=32).contains(&self.heads)
                && self.kv_heads > 0
                && self.heads.is_multiple_of(self.kv_heads)
                && self.ffn >= 64
                && self.ffn.is_multiple_of(64)
                && self.vocab > 0
                && (64..=QWEN3_VL_MAX_CAPACITY).contains(&self.capacity)
                && self.capacity.is_multiple_of(64)
                && (1..=self.capacity).contains(&self.limit)
                && self.eps.is_finite()
                && self.eps > 0.0
                && self.rope_theta.is_finite()
                && self.rope_theta > 0.0
                && shard_ok
                && self.num_head_shards() <= 512
                && ds_ok
                && ds_unique,
            "invalid Qwen3-VL full model configuration",
        )
    }
}

/// Session graph indices used by [`Qwen3VlModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelGraphs {
    pub embed: usize,
    pub norm_qkv: usize,
    pub qk_norm_rotary: usize,
    pub attention: usize,
    pub post_mlp: usize,
    pub residual_add: usize,
    pub final_norm_head: usize,
    pub head_shard: usize,
    pub head_tail: Option<usize>,
    pub shard_winner: usize,
    pub move_64: usize,
    pub move_width: usize,
    pub move_head: usize,
    pub move_kv: usize,
    pub move_qk: usize,
    pub move_header: usize,
    pub move_mask: usize,
    pub move_cache: usize,
    pub move_attn_out: usize,
}

impl ModelGraphs {
    fn attention_graphs(self) -> AttentionGraphs {
        AttentionGraphs {
            attention: self.attention,
            header: self.move_header,
            mask: self.move_mask,
            cache: self.move_cache,
            output: self.move_attn_out,
        }
    }
}

/// Arena payload source for one immutable table or weight bank.
#[derive(Clone, Debug)]
pub enum TableSource<'a> {
    Bytes(&'a [u8]),
    File(PathBuf),
}

impl TableSource<'_> {
    fn byte_len(&self) -> Result<u64> {
        match self {
            Self::Bytes(b) => Ok(b.len() as u64),
            Self::File(p) => Ok(std::fs::metadata(p).map_err(|e| Error::system(&p.display().to_string(), &e))?.len()),
        }
    }

    fn push_to(&self, at: u64, tables: &mut Vec<(u64, Vec<u8>)>, files: &mut Vec<(u64, PathBuf)>) {
        match self {
            Self::Bytes(b) => tables.push((at, b.to_vec())),
            Self::File(p) => files.push((at, p.clone())),
        }
    }
}

/// Immutable tables and per-layer/per-shard rebound weight banks loaded once into the arena.
#[derive(Clone, Debug)]
pub struct ModelTables<'a> {
    pub embed_table: TableSource<'a>,
    /// Rebound `WEIGHT` blobs for `norm_qkv` layers `1..num_layers` (`None` when `num_layers == 1`).
    pub norm_qkv_weights: Option<TableSource<'a>>,
    /// Rebound `WEIGHT` blobs for `post_mlp` layers `1..num_layers` (`None` when `num_layers == 1`).
    pub post_mlp_weights: Option<TableSource<'a>>,
    /// Rebound `WEIGHT` blobs for `head_shard` shards `1..full_head_shards` (`None` when `full_head_shards <= 1`).
    pub head_shard_weights: Option<TableSource<'a>>,
    /// Contiguous `[num_layers, 2 * head_dim]` FP32 `[q_norm | k_norm]` rows.
    pub qk_norms: TableSource<'a>,
    /// Contiguous `[limit, head_dim]` FP32 `[cos(head_dim/2) | sin(head_dim/2)]` rows.
    pub rotary_table: TableSource<'a>,
    /// Contiguous `[limit, capacity]` FP32 causal visibility masks.
    pub causal_masks: TableSource<'a>,
}

/// Arena offset of one `[width]` FP32 DeepStack visual feature row to inject
/// on-device after transformer layer `layer` (for image-placeholder tokens).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepStackFeature {
    pub layer: usize,
    /// Arena byte offset of the `4 * width`-byte FP32 visual feature row.
    pub row_offset: u64,
}

/// Guarded single-arena layout for the full multi-layer [`Qwen3VlModel`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelLayout {
    pub config_layers: usize,
    pub width: usize,
    pub head_dim: usize,
    pub capacity: usize,
    pub limit: usize,
    pub vocab: usize,
    pub full_head_shards: usize,
    pub num_head_shards: usize,
    pub cache_move_words: usize,
    pub embed_stride: u64,
    pub norm_qkv_weight_stride: u64,
    pub post_mlp_weight_stride: u64,
    pub head_shard_weight_stride: u64,
    pub embed_table: u64,
    pub norm_qkv_weights: Option<u64>,
    pub post_mlp_weights: Option<u64>,
    pub head_shard_weights: Option<u64>,
    pub qk_norms: u64,
    pub rotary_table: u64,
    pub causal_masks: u64,
    pub zero_row: u64,
    pub embed_stage: u64,
    pub embed_out: u64,
    pub hidden: u64,
    pub qkv_stage: u64,
    pub qkv_out: u64,
    pub qk_rot_stage: u64,
    pub qk_rot_rope: u64,
    pub qk_rot_out: u64,
    pub attn_header: u64,
    pub attn_slabs: Vec<u64>,
    pub attn_slab_stride: u64,
    pub attn_input_bytes: u64,
    pub attn_output_arena: u64,
    pub post_stage: u64,
    pub post_out: u64,
    pub deepstack_stage: u64,
    pub deepstack_rhs: u64,
    pub deepstack_out: u64,
    pub final_norm_stage: u64,
    pub final_norm_out: u64,
    pub head_stage: u64,
    pub head_out: u64,
    pub winner_stage: u64,
    pub winner_out: u64,
    pub tail: u64,
    pub tail_bytes: u64,
    pub arena_bytes: u64,
    guards: Vec<u64>,
}

fn model_at(plan: &SessionPlan, graph: usize) -> Result<&Model> {
    plan.models().get(graph).ok_or_else(|| Error::invalid("missing Qwen3-VL model graph"))
}

fn is_flat_f32_row(t: &dx_rt::Tensor, len: usize) -> bool {
    t.dtype == DType::F32
        && t.shape == [1, len as u32]
        && t.offset == 0
        && u64::from(t.bytes) == bytes(len)
        && !t.transpose
}

pub(super) fn check_flat_graph(model: &Model, input_words: usize, output_words: usize, label: &str) -> Result<()> {
    let ok = model.inputs.len() == 1
        && is_flat_f32_row(&model.inputs[0], input_words)
        && u64::from(model.input_bytes) == bytes(input_words)
        && model.outputs.len() == 1
        && is_flat_f32_row(&model.outputs[0], output_words)
        && u64::from(model.output_bytes) == bytes(output_words)
        && model.output_arena >= model.output_bytes
        && model.output_arena.is_multiple_of(64);
    if !ok {
        return Err(Error::invalid(format!(
            "Qwen3-VL graph {label} does not match contiguous FP32 {input_words} -> {output_words}"
        )));
    }
    Ok(())
}

pub(super) fn check_move_graph(model: &Model, width: usize, label: &str) -> Result<()> {
    check_flat_graph(model, GUARD, width, label)?;
    let row_bytes = bytes(width);
    check(
        u64::from(model.weight.size) == row_bytes
            && u64::from(model.output_arena) == row_bytes
            && u64::from(model.commands) == 2 * row_bytes.div_ceil(128 * 1024),
        "Qwen3-VL move graph has an incorrect extent",
    )
}

fn stage_bytes(model: &Model) -> Result<u64> {
    u64::from(model.input_bytes)
        .checked_add(u64::from(model.output_arena))
        .ok_or_else(|| Error::invalid("stage extent overflow"))
}

impl ModelLayout {
    pub fn plan(plan: &SessionPlan, cfg: &ModelConfig, graphs: ModelGraphs) -> Result<Self> {
        Self::plan_with_tail(plan, cfg, graphs, 0)
    }

    pub fn plan_with_tail(plan: &SessionPlan, cfg: &ModelConfig, graphs: ModelGraphs, tail_bytes: u64) -> Result<Self> {
        cfg.check()?;
        let embed = model_at(plan, graphs.embed)?;
        let norm_qkv = model_at(plan, graphs.norm_qkv)?;
        let qk_norm_rotary = model_at(plan, graphs.qk_norm_rotary)?;
        let attention = model_at(plan, graphs.attention)?;
        let post_mlp = model_at(plan, graphs.post_mlp)?;
        let residual_add = model_at(plan, graphs.residual_add)?;
        let final_norm_head = model_at(plan, graphs.final_norm_head)?;
        let head_shard = model_at(plan, graphs.head_shard)?;
        let head_tail = match graphs.head_tail {
            Some(idx) => {
                check(cfg.tail_head_rows() > 0, "head_tail graph supplied when vocab is evenly sharded")?;
                Some(model_at(plan, idx)?)
            }
            None => {
                check(cfg.tail_head_rows() == 0, "missing head_tail graph for trailing vocab shard")?;
                None
            }
        };
        let shard_winner = model_at(plan, graphs.shard_winner)?;

        check_flat_graph(embed, GUARD, cfg.width, "embed")?;
        let embed_stride = u64::from(embed.weight.size);
        let two_plane_stride = 2 * cfg.width as u64 + 64;
        let fp32_stride = bytes(cfg.width);
        check(
            embed_stride.is_multiple_of(64) && (embed_stride == two_plane_stride || embed_stride == fp32_stride),
            "embed graph weight size must be 2*width+64 (2-plane INT8) or 4*width (FP32 move)",
        )?;

        check_flat_graph(norm_qkv, cfg.width, cfg.qkv_words(), "norm_qkv")?;
        let norm_qkv_weight_stride = u64::from(norm_qkv.weight.size);
        check(
            norm_qkv_weight_stride > 0 && norm_qkv_weight_stride.is_multiple_of(64),
            "norm_qkv weight stride invalid",
        )?;

        check_flat_graph(qk_norm_rotary, cfg.qk_words() + cfg.head_dim, cfg.qk_words(), "qk_norm_rotary")?;
        check(
            u64::from(qk_norm_rotary.weight.size) == bytes(2 * cfg.head_dim),
            "qk_norm_rotary WEIGHT must hold exactly [q_norm | k_norm] (8 * head_dim bytes)",
        )?;

        check_flat_graph(post_mlp, cfg.q_words() + cfg.width, cfg.width, "post_mlp")?;
        let post_mlp_weight_stride = u64::from(post_mlp.weight.size);
        check(
            post_mlp_weight_stride > 0 && post_mlp_weight_stride.is_multiple_of(64),
            "post_mlp weight stride invalid",
        )?;

        check_flat_graph(residual_add, 2 * cfg.width, cfg.width, "residual_add")?;
        check_flat_graph(final_norm_head, cfg.width, cfg.width, "final_norm_head")?;
        check_flat_graph(head_shard, cfg.width, ARGMAX_CHANNELS, "head_shard")?;
        let head_shard_weight_stride = u64::from(head_shard.weight.size);
        check(
            head_shard_weight_stride > 0 && head_shard_weight_stride.is_multiple_of(64),
            "head_shard weight stride invalid",
        )?;
        if let Some(tail_m) = head_tail {
            check_flat_graph(tail_m, cfg.width, ARGMAX_CHANNELS, "head_tail")?;
        }
        check_flat_graph(shard_winner, cfg.num_head_shards() * ARGMAX_CHANNELS, ARGMAX_CHANNELS, "shard_winner")?;

        check_move_graph(model_at(plan, graphs.move_64)?, GUARD, "move_64")?;
        check_move_graph(model_at(plan, graphs.move_width)?, cfg.width, "move_width")?;
        check_move_graph(model_at(plan, graphs.move_head)?, cfg.head_dim, "move_head")?;
        check_move_graph(model_at(plan, graphs.move_kv)?, cfg.kv_words(), "move_kv")?;
        check_move_graph(model_at(plan, graphs.move_qk)?, cfg.qk_words(), "move_qk")?;

        let mut cursor = 0u64;
        let mut guards = Vec::with_capacity(24 + cfg.num_layers);
        let push_guard = |cursor: &mut u64, guards: &mut Vec<u64>| -> Result<()> {
            guards.push(*cursor);
            *cursor = cursor.checked_add(GUARD_BYTES).ok_or_else(|| Error::invalid("arena offset overflow"))?;
            Ok(())
        };
        let alloc = |cursor: &mut u64, len: u64| -> Result<u64> {
            let at = *cursor;
            let aligned = len.checked_next_multiple_of(64).ok_or_else(|| Error::invalid("arena alignment overflow"))?;
            *cursor = cursor.checked_add(aligned).ok_or_else(|| Error::invalid("arena offset overflow"))?;
            Ok(at)
        };

        let embed_table_bytes =
            (cfg.vocab as u64).checked_mul(embed_stride).ok_or_else(|| Error::invalid("embed table size overflow"))?;
        let full_head_shards = cfg.full_head_shards();
        let num_head_shards = cfg.num_head_shards();

        push_guard(&mut cursor, &mut guards)?;
        let embed_table = alloc(&mut cursor, embed_table_bytes)?;

        let norm_qkv_weights = if cfg.num_layers > 1 {
            let len = ((cfg.num_layers - 1) as u64)
                .checked_mul(norm_qkv_weight_stride)
                .ok_or_else(|| Error::invalid("norm_qkv weight bank overflow"))?;
            push_guard(&mut cursor, &mut guards)?;
            Some(alloc(&mut cursor, len)?)
        } else {
            None
        };

        let post_mlp_weights = if cfg.num_layers > 1 {
            let len = ((cfg.num_layers - 1) as u64)
                .checked_mul(post_mlp_weight_stride)
                .ok_or_else(|| Error::invalid("post_mlp weight bank overflow"))?;
            push_guard(&mut cursor, &mut guards)?;
            Some(alloc(&mut cursor, len)?)
        } else {
            None
        };

        let head_shard_weights = if full_head_shards > 1 {
            let len = ((full_head_shards - 1) as u64)
                .checked_mul(head_shard_weight_stride)
                .ok_or_else(|| Error::invalid("head_shard weight bank overflow"))?;
            push_guard(&mut cursor, &mut guards)?;
            Some(alloc(&mut cursor, len)?)
        } else {
            None
        };

        push_guard(&mut cursor, &mut guards)?;
        let qk_norms = alloc(&mut cursor, bytes(cfg.num_layers * 2 * cfg.head_dim))?;
        push_guard(&mut cursor, &mut guards)?;
        let rotary_table = alloc(&mut cursor, bytes(cfg.limit * cfg.head_dim))?;
        push_guard(&mut cursor, &mut guards)?;
        let causal_masks = alloc(&mut cursor, bytes(cfg.limit * cfg.capacity))?;
        push_guard(&mut cursor, &mut guards)?;
        let zero_row = alloc(&mut cursor, bytes(cfg.cache_move_words()))?;

        // Working stages (all outside every KV slab).
        push_guard(&mut cursor, &mut guards)?;
        let embed_stage = alloc(&mut cursor, stage_bytes(embed)?)?;
        push_guard(&mut cursor, &mut guards)?;
        let hidden = alloc(&mut cursor, bytes(cfg.width))?;
        push_guard(&mut cursor, &mut guards)?;
        let qkv_stage = alloc(&mut cursor, stage_bytes(norm_qkv)?)?;
        push_guard(&mut cursor, &mut guards)?;
        let qk_rot_stage = alloc(&mut cursor, stage_bytes(qk_norm_rotary)?)?;
        push_guard(&mut cursor, &mut guards)?;
        let attn_header = alloc(&mut cursor, bytes(cfg.slab().header_words()))?;

        // Per-layer guarded KV slabs.
        let attn_input_bytes = u64::from(attention.input_bytes);
        let attn_output_arena = u64::from(attention.output_arena);
        let attn_slab_stride =
            attn_input_bytes.checked_add(attn_output_arena).ok_or_else(|| Error::invalid("slab extent overflow"))?;
        let mut attn_slabs = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            push_guard(&mut cursor, &mut guards)?;
            attn_slabs.push(alloc(&mut cursor, attn_slab_stride)?);
        }
        // Trailing guard of last slab + dedicated leading guard of post_stage (SharedAttention requires guard >= slab_end).
        push_guard(&mut cursor, &mut guards)?;
        push_guard(&mut cursor, &mut guards)?;
        let post_stage = alloc(&mut cursor, stage_bytes(post_mlp)?)?;
        push_guard(&mut cursor, &mut guards)?;
        let deepstack_stage = alloc(&mut cursor, stage_bytes(residual_add)?)?;
        push_guard(&mut cursor, &mut guards)?;
        let final_norm_stage = alloc(&mut cursor, stage_bytes(final_norm_head)?)?;

        let head_out_arena = head_tail
            .map_or(u64::from(head_shard.output_arena), |t| u64::from(head_shard.output_arena.max(t.output_arena)));
        let head_stage_bytes = u64::from(head_shard.input_bytes)
            .checked_add(head_out_arena)
            .ok_or_else(|| Error::invalid("head stage overflow"))?;
        push_guard(&mut cursor, &mut guards)?;
        let head_stage = alloc(&mut cursor, head_stage_bytes)?;
        push_guard(&mut cursor, &mut guards)?;
        let winner_stage = alloc(&mut cursor, stage_bytes(shard_winner)?)?;
        push_guard(&mut cursor, &mut guards)?;

        let tail = cursor;
        let tail_aligned =
            tail_bytes.checked_next_multiple_of(64).ok_or_else(|| Error::invalid("arena tail overflow"))?;
        let end = tail.checked_add(tail_aligned).ok_or_else(|| Error::invalid("arena end overflow"))?;
        let arena_bytes =
            end.checked_next_multiple_of(PAGE).ok_or_else(|| Error::invalid("arena page alignment overflow"))?;
        check(arena_bytes <= u64::from(u32::MAX), "Qwen3-VL full model arena exceeds 32-bit device addressing")?;

        Ok(Self {
            config_layers: cfg.num_layers,
            width: cfg.width,
            head_dim: cfg.head_dim,
            capacity: cfg.capacity,
            limit: cfg.limit,
            vocab: cfg.vocab,
            full_head_shards,
            num_head_shards,
            cache_move_words: cfg.cache_move_words(),
            embed_stride,
            norm_qkv_weight_stride,
            post_mlp_weight_stride,
            head_shard_weight_stride,
            embed_table,
            norm_qkv_weights,
            post_mlp_weights,
            head_shard_weights,
            qk_norms,
            rotary_table,
            causal_masks,
            zero_row,
            embed_stage,
            embed_out: embed_stage + u64::from(embed.input_bytes),
            hidden,
            qkv_stage,
            qkv_out: qkv_stage + u64::from(norm_qkv.input_bytes),
            qk_rot_stage,
            qk_rot_rope: qk_rot_stage + bytes(cfg.qk_words()),
            qk_rot_out: qk_rot_stage + u64::from(qk_norm_rotary.input_bytes),
            attn_header,
            attn_slabs,
            attn_slab_stride,
            attn_input_bytes,
            attn_output_arena,
            post_stage,
            post_out: post_stage + u64::from(post_mlp.input_bytes),
            deepstack_stage,
            deepstack_rhs: deepstack_stage + bytes(cfg.width),
            deepstack_out: deepstack_stage + u64::from(residual_add.input_bytes),
            final_norm_stage,
            final_norm_out: final_norm_stage + u64::from(final_norm_head.input_bytes),
            head_stage,
            head_out: head_stage + u64::from(head_shard.input_bytes),
            winner_stage,
            winner_out: winner_stage + u64::from(shard_winner.input_bytes),
            tail,
            tail_bytes,
            arena_bytes,
            guards,
        })
    }

    pub fn guards(&self) -> &[u64] {
        &self.guards
    }

    /// Total FP32 KV cache slab bytes across all layers (`num_layers * attn_slab_stride`).
    pub fn kv_slab_bytes(&self) -> u64 {
        self.config_layers as u64 * self.attn_slab_stride
    }

    /// Build the [`Arena`] streaming large tables/weights from files where provided
    /// and leaving every KV cache slab cleanly zero-initialized.
    pub fn arena(&self, tables: &ModelTables<'_>, guard_fill: Option<u8>) -> Result<Arena> {
        check(
            tables.embed_table.byte_len()? == (self.vocab as u64) * self.embed_stride
                && tables.qk_norms.byte_len()? == bytes(self.config_layers * 2 * self.head_dim)
                && tables.rotary_table.byte_len()? == bytes(self.limit * self.head_dim)
                && tables.causal_masks.byte_len()? == bytes(self.limit * self.capacity),
            "Qwen3-VL full model table length mismatch",
        )?;

        let mut mem_tables = Vec::new();
        let mut files = Vec::new();
        tables.embed_table.push_to(self.embed_table, &mut mem_tables, &mut files);
        tables.qk_norms.push_to(self.qk_norms, &mut mem_tables, &mut files);
        tables.rotary_table.push_to(self.rotary_table, &mut mem_tables, &mut files);
        tables.causal_masks.push_to(self.causal_masks, &mut mem_tables, &mut files);
        mem_tables.push((self.zero_row, vec![0u8; bytes(self.cache_move_words) as usize]));

        match (self.norm_qkv_weights, &tables.norm_qkv_weights) {
            (Some(at), Some(src)) => {
                check(
                    src.byte_len()? == ((self.config_layers - 1) as u64) * self.norm_qkv_weight_stride,
                    "norm_qkv weight bank length mismatch",
                )?;
                src.push_to(at, &mut mem_tables, &mut files);
            }
            (None, None) => {}
            _ => return Err(Error::invalid("norm_qkv_weights presence disagrees with num_layers")),
        }

        match (self.post_mlp_weights, &tables.post_mlp_weights) {
            (Some(at), Some(src)) => {
                check(
                    src.byte_len()? == ((self.config_layers - 1) as u64) * self.post_mlp_weight_stride,
                    "post_mlp weight bank length mismatch",
                )?;
                src.push_to(at, &mut mem_tables, &mut files);
            }
            (None, None) => {}
            _ => return Err(Error::invalid("post_mlp_weights presence disagrees with num_layers")),
        }

        match (self.head_shard_weights, &tables.head_shard_weights) {
            (Some(at), Some(src)) => {
                check(
                    src.byte_len()? == ((self.full_head_shards - 1) as u64) * self.head_shard_weight_stride,
                    "head_shard weight bank length mismatch",
                )?;
                src.push_to(at, &mut mem_tables, &mut files);
            }
            (None, None) => {}
            _ => return Err(Error::invalid("head_shard_weights presence disagrees with full_head_shards")),
        }

        if let Some(fill) = guard_fill {
            let guard = vec![fill; GUARD_BYTES as usize];
            for &at in &self.guards {
                mem_tables.push((at, guard.clone()));
            }
        }
        mem_tables.sort_by_key(|(at, _)| *at);
        files.sort_by_key(|(at, _)| *at);
        Ok(Arena { bytes: self.arena_bytes, tables: mem_tables, files })
    }
}

/// Output of one device-only step of [`Qwen3VlModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepResult {
    /// Greedy token ID chosen on-device when `predict == true`, else `None`.
    pub predicted_token: Option<usize>,
    /// Summed firmware microseconds across all arena calls in this step.
    pub firmware_us: u64,
    /// Exact number of device arena calls launched in this step.
    pub calls: usize,
}

/// Summary of device bytes reserved by a planned or loaded [`Qwen3VlModel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryLedger {
    /// Session graph commands, own weights, and reserved first/IO pages.
    pub graph_and_session_bytes: u64,
    /// Resident arena bytes (tables, rebound weight banks, KV slabs, stages, guards).
    pub arena_bytes: u64,
    /// Total device bytes (`graph_and_session_bytes + arena_bytes`).
    pub total_device_bytes: u64,
    /// Portion of `arena_bytes` dedicated to the per-layer KV slabs.
    pub kv_slab_bytes: u64,
}

/// Full multi-layer device-only Qwen3-VL text decoder bound to one resident arena.
#[derive(Debug)]
pub struct Qwen3VlModel {
    config: ModelConfig,
    graphs: ModelGraphs,
    layout: ModelLayout,
    attentions: Vec<SharedAttention>,
    memory: MemoryLedger,
    next: usize,
    rope_shift: usize,
    sampler: Option<sampling::Sampler>,
}

impl Qwen3VlModel {
    /// Validate every graph, guard, KV slab, memory budget (`<= LIMIT`), and call endpoint
    /// across all layers and head shards before opening a device session.
    pub fn new(plan: &SessionPlan, config: ModelConfig, graphs: ModelGraphs, layout: ModelLayout) -> Result<Self> {
        let expected = ModelLayout::plan_with_tail(plan, &config, graphs, layout.tail_bytes)?;
        check(layout == expected, "Qwen3-VL model layout disagrees with session graphs or config")?;

        let slab = config.slab();
        let attn_graphs = graphs.attention_graphs();
        let mut attentions = Vec::with_capacity(config.num_layers);
        for &slab_at in &layout.attn_slabs {
            attentions.push(SharedAttention::new(
                plan,
                slab,
                attn_graphs,
                Storage {
                    slab: slab_at,
                    masks: layout.causal_masks,
                    zero: layout.zero_row,
                    bytes: layout.arena_bytes,
                    limit: config.limit,
                },
            )?);
        }

        let graph_and_session_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes();
        let total_device_bytes = graph_and_session_bytes
            .checked_add(layout.arena_bytes)
            .ok_or_else(|| Error::invalid("device memory overflow"))?;
        check(total_device_bytes <= LIMIT, "Qwen3-VL full model exceeds DX-M1 device memory budget")?;
        let memory = MemoryLedger {
            graph_and_session_bytes,
            arena_bytes: layout.arena_bytes,
            total_device_bytes,
            kv_slab_bytes: layout.kv_slab_bytes(),
        };

        let model = Self { config, graphs, layout, attentions, memory, next: 0, rope_shift: 0, sampler: None };
        let models = plan.models();
        let lookup = |graph: usize| model_at(plan, graph);
        for (token, pos) in [(0, 0), (model.config.vocab - 1, model.config.limit - 1)] {
            for call in model.embed_calls(&lookup, token)? {
                call.validate(&models[call.graph], model.layout.arena_bytes)?;
            }
            for layer in 0..model.config.num_layers {
                for call in model.pre_attention_calls(&lookup, layer, model.text_rope_row(pos))? {
                    call.validate(&models[call.graph], model.layout.arena_bytes)?;
                }
                for call in model.post_attention_calls(&lookup, layer)? {
                    call.validate(&models[call.graph], model.layout.arena_bytes)?;
                }
            }
            if !model.config.deepstack_layers.is_empty() {
                for call in model.deepstack_calls(&lookup, model.layout.hidden)? {
                    call.validate(&models[call.graph], model.layout.arena_bytes)?;
                }
            }
            let (head_calls, winner_call) = model.head_calls(&lookup)?;
            for call in head_calls {
                call.validate(&models[call.graph], model.layout.arena_bytes)?;
            }
            winner_call.validate(&models[winner_call.graph], model.layout.arena_bytes)?;
        }
        Ok(model)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn graphs(&self) -> ModelGraphs {
        self.graphs
    }

    pub fn layout(&self) -> &ModelLayout {
        &self.layout
    }

    pub fn memory(&self) -> MemoryLedger {
        self.memory
    }

    pub fn next(&self) -> usize {
        self.next
    }

    /// Exact number of device arena calls per token (excluding optional DeepStack injections).
    pub fn calls_per_token(&self, predict: bool) -> usize {
        let embed_calls = 2;
        let cache_moves = if self.config.packed_kv { 2 } else { 2 * self.config.kv_heads };
        // pre: 2 (h->qkv, h->res) + 1 (norm_qkv) + 1 (V) + 1 (rope) + 1 (QK in) + 1 (qk_norm_rotary) + 1 (QK out) = 8
        // attn: 1 (header) + 1 (mask) + cache_moves + 1 (attention) + 1 (output)
        // post: 1 (post_mlp) + 1 (post_out->hidden) = 2
        let per_layer = 8 + (4 + cache_moves) + 2;
        let head_calls = if predict { 3 + 2 * self.config.num_head_shards() + 1 } else { 0 };
        let sampling = if predict && self.sampler.is_some() { 1 + 3 * self.config.num_head_shards() } else { 0 };
        embed_calls + self.config.num_layers * per_layer + head_calls + sampling
    }

    fn move_row<'a>(
        &self,
        lookup: &impl Fn(usize) -> Result<&'a Model>,
        graph: usize,
        src: u64,
        dst: u64,
        calls: &mut Vec<ArenaCall>,
    ) -> Result<()> {
        let model = lookup(graph)?;
        calls.extend(ArenaCall::row_move(graph, model, self.layout.arena_bytes, src, dst, None)?);
        Ok(())
    }

    fn embed_calls<'a>(&self, lookup: &impl Fn(usize) -> Result<&'a Model>, token: usize) -> Result<Vec<ArenaCall>> {
        let g = self.graphs;
        let l = &self.layout;
        let mut calls = Vec::with_capacity(2);
        let embed_row = l.embed_table + token as u64 * l.embed_stride;
        calls.push(ArenaCall { graph: g.embed, input: l.embed_stage, row: Some(embed_row) });
        self.move_row(lookup, g.move_width, l.embed_out, l.hidden, &mut calls)?;
        Ok(calls)
    }

    fn norm_qkv_row(&self, layer: usize) -> Option<u64> {
        if layer == 0 {
            None
        } else {
            self.layout.norm_qkv_weights.map(|base| base + (layer - 1) as u64 * self.layout.norm_qkv_weight_stride)
        }
    }

    fn post_mlp_row(&self, layer: usize) -> Option<u64> {
        if layer == 0 {
            None
        } else {
            self.layout.post_mlp_weights.map(|base| base + (layer - 1) as u64 * self.layout.post_mlp_weight_stride)
        }
    }

    fn head_shard_call(&self, shard: usize) -> (usize, Option<u64>) {
        if shard < self.layout.full_head_shards {
            let row = if shard == 0 {
                None
            } else {
                self.layout
                    .head_shard_weights
                    .map(|base| base + (shard - 1) as u64 * self.layout.head_shard_weight_stride)
            };
            (self.graphs.head_shard, row)
        } else {
            (self.graphs.head_tail.expect("validated head_tail graph"), None)
        }
    }

    fn pre_attention_calls<'a>(
        &self,
        lookup: &impl Fn(usize) -> Result<&'a Model>,
        layer: usize,
        rope_row: u64,
    ) -> Result<Vec<ArenaCall>> {
        let c = &self.config;
        let g = self.graphs;
        let l = &self.layout;
        let mut calls = Vec::with_capacity(8);

        // 1. Move hidden -> norm_qkv input and attention header residual slot (residual first so dummy inputs never hit live data).
        self.move_row(lookup, g.move_width, l.hidden, l.qkv_stage, &mut calls)?;
        self.move_row(lookup, g.move_width, l.hidden, l.attn_header + bytes(c.qkv_words()), &mut calls)?;

        // 2. Fused pre-attention RMSNorm + QKV projection (WEIGHT rebound per layer for layers 1..L).
        calls.push(ArenaCall { graph: g.norm_qkv, input: l.qkv_stage, row: self.norm_qkv_row(layer) });

        // 3. Move V untouched into the attention header before Q/K are written.
        let v_offset = bytes(c.qk_words());
        self.move_row(lookup, g.move_kv, l.qkv_out + v_offset, l.attn_header + v_offset, &mut calls)?;

        // 4. Fused multi-head Q/K RMSNorm + half-pair RoPE in one graph call (WEIGHT rebound per layer).
        self.move_row(lookup, g.move_head, rope_row, l.qk_rot_rope, &mut calls)?;
        self.move_row(lookup, g.move_qk, l.qkv_out, l.qk_rot_stage, &mut calls)?;
        let qk_norm_row = l.qk_norms + layer as u64 * bytes(2 * c.head_dim);
        calls.push(ArenaCall { graph: g.qk_norm_rotary, input: l.qk_rot_stage, row: Some(qk_norm_row) });
        self.move_row(lookup, g.move_qk, l.qk_rot_out, l.attn_header, &mut calls)?;

        Ok(calls)
    }

    fn post_attention_calls<'a>(
        &self,
        lookup: &impl Fn(usize) -> Result<&'a Model>,
        layer: usize,
    ) -> Result<Vec<ArenaCall>> {
        let g = self.graphs;
        let l = &self.layout;
        let mut calls = Vec::with_capacity(2);
        calls.push(ArenaCall { graph: g.post_mlp, input: l.post_stage, row: self.post_mlp_row(layer) });
        self.move_row(lookup, g.move_width, l.post_out, l.hidden, &mut calls)?;
        Ok(calls)
    }

    /// On-device DeepStack residual injection: `hidden <- hidden + arena[ds_row_offset]`.
    fn deepstack_calls<'a>(
        &self,
        lookup: &impl Fn(usize) -> Result<&'a Model>,
        ds_row_offset: u64,
    ) -> Result<Vec<ArenaCall>> {
        let g = self.graphs;
        let l = &self.layout;
        let mut calls = Vec::with_capacity(4);
        // Write RHS (DeepStack visual feature) first, then LHS (hidden), then residual_add, then hidden.
        self.move_row(lookup, g.move_width, ds_row_offset, l.deepstack_rhs, &mut calls)?;
        self.move_row(lookup, g.move_width, l.hidden, l.deepstack_stage, &mut calls)?;
        calls.push(ArenaCall { graph: g.residual_add, input: l.deepstack_stage, row: None });
        self.move_row(lookup, g.move_width, l.deepstack_out, l.hidden, &mut calls)?;
        Ok(calls)
    }

    fn head_calls<'a>(&self, lookup: &impl Fn(usize) -> Result<&'a Model>) -> Result<(Vec<ArenaCall>, ArenaCall)> {
        let g = self.graphs;
        let l = &self.layout;
        let n_shards = self.config.num_head_shards();
        let mut calls = Vec::with_capacity(3 + 2 * n_shards);

        // 1. Final RMSNorm + head_in_s + absmax normalization -> head_stage.
        self.move_row(lookup, g.move_width, l.hidden, l.final_norm_stage, &mut calls)?;
        calls.push(ArenaCall { graph: g.final_norm_head, input: l.final_norm_stage, row: None });
        self.move_row(lookup, g.move_width, l.final_norm_out, l.head_stage, &mut calls)?;

        let width = self.config.width;
        if let Some(s) = &self.sampler {
            self.move_row(lookup, g.move_width, l.final_norm_out + bytes(width), s.stage, &mut calls)?;
        }

        // 2. Sharded LM head argmax in reverse shard order so move_64 dummy inputs never overlap live slots.
        for shard in (0..n_shards).rev() {
            let (graph, row) = self.head_shard_call(shard);
            calls.push(ArenaCall { graph, input: l.head_stage, row });
            let dst = l.winner_stage + shard as u64 * GUARD_BYTES;
            let winner = if let Some(s) = &self.sampler {
                let rows = self.config.shard_live_rows(shard);
                let (mv, kernel) = s.graphs[&rows];
                let noise = s.table + bytes(s.next * self.config.vocab + shard * self.config.head_shard_size);
                // step_a v1 scratch: FP32 pair packet, INT8 input, FP32 live logits.
                let logits = l.head_out + GUARD_BYTES + width as u64;
                self.move_row(lookup, mv, logits, s.stage + bytes(width), &mut calls)?;
                self.move_row(lookup, mv, noise, s.stage + bytes(width + rows), &mut calls)?;
                calls.push(ArenaCall { graph: kernel, input: s.stage, row: None });
                s.stage + bytes(width + 2 * rows)
            } else {
                l.head_out
            };
            self.move_row(lookup, g.move_64, winner, dst, &mut calls)?;
        }

        // 3. Cross-shard exact-tie winner selection (returns only best_shard and best_local_idx).
        let winner_call = ArenaCall { graph: g.shard_winner, input: l.winner_stage, row: None };
        Ok((calls, winner_call))
    }

    fn execute_calls(&self, session: &mut Session, calls: Vec<ArenaCall>) -> Result<(u64, usize)> {
        let count = calls.len();
        let us = calls.into_iter().try_fold(0u64, |total, call| -> Result<u64> {
            Ok(total + u64::from(session.arena_call(call, None, None)?))
        })?;
        Ok((us, count))
    }

    fn decode_winner(&self, raw: &[u8]) -> Result<usize> {
        check(raw.len() == 4 * ARGMAX_CHANNELS, "unexpected shard_winner output length")?;
        // The firmware returns indices encoded as FP32 lanes. Recover their
        // exact integer values directly from the exponent and significand.
        let index = |lane: usize| -> Result<usize> {
            let bits = u32::from_le_bytes(raw[4 * lane..4 * lane + 4].try_into().unwrap());
            if bits & 0x7fff_ffff == 0 {
                return Ok(0);
            }
            let exponent = (bits >> 23) & 0xff;
            let invalid = || Error::runtime(format!("shard_winner returned an invalid index in lane {lane}"));
            if bits >> 31 != 0 || !(127..=150).contains(&exponent) {
                return Err(invalid());
            }
            let shift = 150 - exponent;
            let significand = (bits & 0x007f_ffff) | 0x0080_0000;
            if significand & ((1 << shift) - 1) != 0 {
                return Err(invalid());
            }
            Ok((significand >> shift) as usize)
        };
        let shard = index(ARGMAX_SHARD_LANE)?;
        let local = index(ARGMAX_LOCAL_LANE)?;
        let n_shards = self.config.num_head_shards();
        check(shard < n_shards, "shard_winner shard index out of range")?;
        let live = self.config.shard_live_rows(shard);
        check(local < live, "shard_winner local index out of range")?;
        let token = shard * self.config.head_shard_size + local;
        check(token < self.config.vocab, "decoded greedy token id out of vocabulary range")?;
        Ok(token)
    }

    /// Execute one sequential text token step on the NPU with zero host compute.
    pub fn step(&mut self, session: &mut Session, token: usize, pos: usize, predict: bool) -> Result<StepResult> {
        self.step_with_deepstack(session, token, pos, &[], predict)
    }

    /// Execute one sequential token step with optional on-device DeepStack visual feature
    /// additions after the layers named in `config.deepstack_layers`.
    pub fn step_with_deepstack(
        &mut self,
        session: &mut Session,
        token: usize,
        pos: usize,
        deepstack: &[DeepStackFeature],
        predict: bool,
    ) -> Result<StepResult> {
        self.step_from(session, token, pos, None, deepstack, predict)
    }

    pub(super) fn step_from(
        &mut self,
        session: &mut Session,
        token: usize,
        pos: usize,
        image: Option<u64>,
        deepstack: &[DeepStackFeature],
        predict: bool,
    ) -> Result<StepResult> {
        self.step_from_rotary(
            session,
            token,
            pos,
            image,
            deepstack,
            predict,
            self.text_rope_row(pos.min(self.config.limit)),
        )
    }

    fn text_rope_row(&self, pos: usize) -> u64 {
        self.layout.rotary_table + bytes(pos.saturating_sub(self.rope_shift) * self.config.head_dim)
    }

    pub(super) fn image_base(&self, pos: usize, tokens: usize) -> Result<usize> {
        check(pos == self.next && tokens <= self.config.limit - self.next, "image exceeds available text cache slots")?;
        Ok(pos - self.rope_shift)
    }

    pub(super) fn finish_image(&mut self, tokens: usize, span: usize) {
        self.rope_shift += tokens - span;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_from_rotary(
        &mut self,
        session: &mut Session,
        token: usize,
        pos: usize,
        image: Option<u64>,
        deepstack: &[DeepStackFeature],
        predict: bool,
        rope_row: u64,
    ) -> Result<StepResult> {
        check(
            token < self.config.vocab && pos < self.config.limit && pos == self.next,
            "invalid token or nonsequential Qwen3-VL model position",
        )?;
        check(session.arena_bytes() == self.layout.arena_bytes, "Qwen3-VL session arena size changed")?;

        if predict && self.sampler.as_ref().is_some_and(|s| s.next >= s.draws) {
            return Err(Error::invalid("resident Gumbel table exhausted"));
        }
        // Validate all DeepStack feature hooks up front before submitting any device call.
        for (i, feat) in deepstack.iter().enumerate() {
            check(
                self.config.deepstack_layers.contains(&feat.layer),
                "DeepStack feature targets a layer not enabled in config.deepstack_layers",
            )?;
            check(
                !deepstack[..i].iter().any(|prev| prev.layer == feat.layer),
                "duplicate DeepStack feature for the same layer",
            )?;
            let lookup = |graph: usize| session.model(graph);
            for call in self.deepstack_calls(&lookup, feat.row_offset)? {
                call.validate(session.model(call.graph)?, self.layout.arena_bytes)?;
            }
        }

        let mut total_us = 0u64;
        let mut total_calls = 0usize;

        // 0. Embedding row lookup -> hidden.
        let embed_calls = {
            let lookup = |graph: usize| session.model(graph);
            if let Some(image) = image {
                let mut calls = Vec::new();
                self.move_row(&lookup, self.graphs.move_width, image, self.layout.hidden, &mut calls)?;
                calls
            } else {
                self.embed_calls(&lookup, token)?
            }
        };
        let (us, n) = self.execute_calls(session, embed_calls)?;
        total_us += us;
        total_calls += n;

        // 1. Chain all transformer layers over one arena, reusing graphs via WEIGHT rebinding.
        let attn_calls_per_layer = 4 + if self.config.packed_kv { 2 } else { 2 * self.config.kv_heads };
        for layer in 0..self.config.num_layers {
            let (pre, post, ds_calls) = {
                let lookup = |graph: usize| session.model(graph);
                let ds = match deepstack.iter().find(|f| f.layer == layer) {
                    Some(feat) => Some(self.deepstack_calls(&lookup, feat.row_offset)?),
                    None => None,
                };
                (self.pre_attention_calls(&lookup, layer, rope_row)?, self.post_attention_calls(&lookup, layer)?, ds)
            };

            let (us, n) = self.execute_calls(session, pre)?;
            total_us += us;
            total_calls += n;

            total_us += self.attentions[layer].append(
                session,
                pos,
                &[AttentionRow { header: self.layout.attn_header, output: self.layout.post_stage }],
            )?;
            total_calls += attn_calls_per_layer;

            let (us, n) = self.execute_calls(session, post)?;
            total_us += us;
            total_calls += n;

            // DeepStack hook: runs on-device after any layer listed in `config.deepstack_layers`.
            if let Some(calls) = ds_calls {
                let (us, n) = self.execute_calls(session, calls)?;
                total_us += us;
                total_calls += n;
            }
        }

        // 2. Final norm + sharded LM head + cross-shard winner (only when predicting a token).
        let predicted_token = if predict {
            let (head_calls, winner_call) = {
                let lookup = |graph: usize| session.model(graph);
                self.head_calls(&lookup)?
            };
            let (us, n) = self.execute_calls(session, head_calls)?;
            total_us += us;
            total_calls += n;

            let mut winner_bytes = [0u8; 4 * ARGMAX_CHANNELS];
            total_us += u64::from(session.arena_call(winner_call, None, Some(&mut winner_bytes))?);
            total_calls += 1;
            let token = self.decode_winner(&winner_bytes)?;
            if let Some(s) = &mut self.sampler {
                s.next += 1;
            }
            Some(token)
        } else {
            None
        };

        self.next = pos + 1;
        Ok(StepResult { predicted_token, firmware_us: total_us, calls: total_calls })
    }

    /// Diagnostic helper: read the current `4 * width`-byte final hidden row from `layout.hidden`
    /// using the diagnostic tail slot (requires `layout.tail_bytes >= GUARD_BYTES + 4 * width`).
    pub fn read_hidden_bytes(&self, session: &mut Session) -> Result<Vec<u8>> {
        let len = bytes(self.config.width);
        check(
            self.layout.tail_bytes >= GUARD_BYTES + len,
            "Qwen3-VL model was not planned with a diagnostic tail buffer for read_hidden_bytes",
        )?;
        let mut out = vec![0u8; len as usize];
        session.arena_call(
            ArenaCall { graph: self.graphs.move_width, input: self.layout.tail, row: Some(self.layout.hidden) },
            None,
            Some(&mut out),
        )?;
        Ok(out)
    }

    /// Diagnostic helper: verify every 256-byte guard buffer still matches `fill`.
    pub fn check_guards(&self, session: &mut Session, fill: u8) -> Result<()> {
        check(
            self.layout.tail_bytes >= 2 * GUARD_BYTES,
            "Qwen3-VL model was not planned with a diagnostic tail buffer for check_guards",
        )?;
        let expected = [fill; GUARD_BYTES as usize];
        let mut actual = [0u8; GUARD_BYTES as usize];
        for (idx, &at) in self.layout.guards().iter().enumerate() {
            session.arena_call(
                ArenaCall { graph: self.graphs.move_64, input: self.layout.tail, row: Some(at) },
                None,
                Some(&mut actual),
            )?;
            if actual != expected {
                return Err(Error::runtime(format!("guard {idx} at {at:#x} was modified")));
            }
        }
        Ok(())
    }

    /// Clear all written KV cache positions across every layer and reset position to 0.
    pub fn reset(&mut self, session: &mut Session) -> Result<u64> {
        check(session.arena_bytes() == self.layout.arena_bytes, "Qwen3-VL session arena size changed")?;
        let mut us = 0u64;
        for attn in &mut self.attentions {
            us += attn.reset(session)?;
        }
        if let Some(s) = &mut self.sampler {
            s.next = 0;
        }
        self.next = 0;
        self.rope_shift = 0;
        Ok(us)
    }
}

/// Parsed `<kit>/manifest.json` written by `device_core_qwen3vl_full.py`.
#[derive(Clone, Debug)]
pub struct ModelManifest {
    pub kit_dir: PathBuf,
    pub config: ModelConfig,
    pub paths: Vec<PathBuf>,
    pub graphs: ModelGraphs,
    pub embed_table: PathBuf,
    pub norm_qkv_weights: Option<PathBuf>,
    pub post_mlp_weights: Option<PathBuf>,
    pub head_shard_weights: Option<PathBuf>,
    pub qk_norms: PathBuf,
    pub rotary_table: PathBuf,
    pub causal_masks: PathBuf,
}

fn json_usize(v: &Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::invalid(format!("manifest missing integer field '{key}'")))
}

fn json_f32(v: &Value, key: &str) -> Result<f32> {
    let x = v
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| Error::invalid(format!("manifest missing number field '{key}'")))? as f32;
    check(x.is_finite(), "manifest contains non-finite float")?;
    Ok(x)
}

fn json_bool(v: &Value, key: &str) -> Result<bool> {
    v.get(key).and_then(Value::as_bool).ok_or_else(|| Error::invalid(format!("manifest missing bool field '{key}'")))
}

fn json_usize_vec(v: &Value, key: &str) -> Result<Vec<usize>> {
    let arr = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| Error::invalid(format!("manifest missing array field '{key}'")))?;
    arr.iter()
        .map(|item| {
            item.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| Error::invalid(format!("manifest array '{key}' contains non-integer")))
        })
        .collect()
}

fn json_str<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v.get(key).and_then(Value::as_str).ok_or_else(|| Error::invalid(format!("manifest missing string field '{key}'")))
}

fn json_opt_path(v: &Value, key: &str, base: &Path) -> Result<Option<PathBuf>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(base.join(s))),
        _ => Err(Error::invalid(format!("manifest field '{key}' must be string or null"))),
    }
}

impl ModelManifest {
    /// Load and validate `<kit_dir>/manifest.json` without opening a device.
    pub fn load(kit_dir: &Path) -> Result<Self> {
        let path = kit_dir.join("manifest.json");
        let raw = std::fs::read_to_string(&path).map_err(|e| Error::system(&path.display().to_string(), &e))?;
        let v: Value = serde_json::from_str(&raw).map_err(|e| Error::invalid(format!("manifest JSON: {e}")))?;
        check(json_usize(&v, "version")? == 1, "unsupported Qwen3-VL full manifest version")?;

        let config = ModelConfig {
            num_layers: json_usize(&v, "num_layers")?,
            width: json_usize(&v, "width")?,
            heads: json_usize(&v, "heads")?,
            kv_heads: json_usize(&v, "kv_heads")?,
            head_dim: json_usize(&v, "head_dim")?,
            ffn: json_usize(&v, "ffn")?,
            vocab: json_usize(&v, "vocab")?,
            capacity: json_usize(&v, "capacity")?,
            limit: json_usize(&v, "limit")?,
            packed_kv: json_bool(&v, "packed_kv")?,
            eps: json_f32(&v, "eps")?,
            rope_theta: json_f32(&v, "rope_theta")?,
            tie_word_embeddings: json_bool(&v, "tie_word_embeddings")?,
            mrope_section: json_usize_vec(&v, "mrope_section")?,
            mrope_interleaved: json_bool(&v, "mrope_interleaved")?,
            head_shard_size: json_usize(&v, "head_shard_size")?,
            deepstack_layers: json_usize_vec(&v, "deepstack_layers")?,
        };
        config.check()?;

        let g_obj = v.get("graphs").ok_or_else(|| Error::invalid("manifest missing 'graphs'"))?;
        let t_obj = v.get("tables").ok_or_else(|| Error::invalid("manifest missing 'tables'"))?;
        let w_obj = v.get("weights").ok_or_else(|| Error::invalid("manifest missing 'weights'"))?;
        let m_obj = g_obj
            .get("moves")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::invalid("manifest missing 'graphs.moves'"))?;

        let mut paths = Vec::new();
        let mut push_graph = |rel: &str| -> usize {
            let idx = paths.len();
            paths.push(kit_dir.join(rel));
            idx
        };

        let embed = push_graph(json_str(g_obj, "embed")?);
        let norm_qkv = push_graph(json_str(g_obj, "norm_qkv")?);
        let qk_norm_rotary = push_graph(json_str(g_obj, "qk_norm_rotary")?);
        let attention = push_graph(json_str(g_obj, "attention")?);
        let post_mlp = push_graph(json_str(g_obj, "post_mlp")?);
        let residual_add = push_graph(json_str(g_obj, "residual_add")?);
        let final_norm_head = push_graph(json_str(g_obj, "final_norm_head")?);
        let head_shard = push_graph(json_str(g_obj, "head_shard")?);
        let head_tail = match g_obj.get("head_tail") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(push_graph(s)),
            _ => return Err(Error::invalid("manifest 'graphs.head_tail' must be string or null")),
        };
        let shard_winner = push_graph(json_str(g_obj, "shard_winner")?);

        let mut move_by_width = BTreeMap::<usize, usize>::new();
        let mut need_move = |words: usize| -> Result<usize> {
            if let Some(&idx) = move_by_width.get(&words) {
                return Ok(idx);
            }
            let key = words.to_string();
            let rel = m_obj
                .get(&key)
                .and_then(Value::as_str)
                .ok_or_else(|| Error::invalid(format!("manifest missing mover for {words} words")))?;
            let idx = push_graph(rel);
            move_by_width.insert(words, idx);
            Ok(idx)
        };

        let graphs = ModelGraphs {
            embed,
            norm_qkv,
            qk_norm_rotary,
            attention,
            post_mlp,
            residual_add,
            final_norm_head,
            head_shard,
            head_tail,
            shard_winner,
            move_64: need_move(GUARD)?,
            move_width: need_move(config.width)?,
            move_head: need_move(config.head_dim)?,
            move_kv: need_move(config.kv_words())?,
            move_qk: need_move(config.qk_words())?,
            move_header: need_move(config.slab().header_words())?,
            move_mask: need_move(config.capacity)?,
            move_cache: need_move(config.cache_move_words())?,
            move_attn_out: need_move(config.slab().output_words())?,
        };

        Ok(Self {
            kit_dir: kit_dir.to_path_buf(),
            config,
            paths,
            graphs,
            embed_table: kit_dir.join(json_str(t_obj, "embed_table")?),
            norm_qkv_weights: json_opt_path(w_obj, "norm_qkv", kit_dir)?,
            post_mlp_weights: json_opt_path(w_obj, "post_mlp", kit_dir)?,
            head_shard_weights: json_opt_path(w_obj, "head_shards", kit_dir)?,
            qk_norms: kit_dir.join(json_str(t_obj, "qk_norms")?),
            rotary_table: kit_dir.join(json_str(t_obj, "rotary")?),
            causal_masks: kit_dir.join(json_str(t_obj, "causal")?),
        })
    }

    /// Open `SessionPlan`, compute the guarded arena layout, validate everything,
    /// and load the session on the device (or registered simulator).
    pub fn load_session(
        &self,
        guard_fill: Option<u8>,
        diagnostic_tail: bool,
        spin_us: u32,
    ) -> Result<(Qwen3VlModel, Session)> {
        let plan = SessionPlan::open(&self.paths)?;
        let tail_bytes = if diagnostic_tail { GUARD_BYTES + bytes(self.config.width) } else { 0 };
        let layout = ModelLayout::plan_with_tail(&plan, &self.config, self.graphs, tail_bytes)?;
        let arena = layout.arena(&self.tables(), guard_fill)?;
        let model = Qwen3VlModel::new(&plan, self.config.clone(), self.graphs, layout)?;
        let session = plan.with_arena(arena).load(Submission::Fast, spin_us)?;
        Ok((model, session))
    }

    pub(super) fn tables(&self) -> ModelTables<'static> {
        ModelTables {
            embed_table: TableSource::File(self.embed_table.clone()),
            norm_qkv_weights: self.norm_qkv_weights.clone().map(TableSource::File),
            post_mlp_weights: self.post_mlp_weights.clone().map(TableSource::File),
            head_shard_weights: self.head_shard_weights.clone().map(TableSource::File),
            qk_norms: TableSource::File(self.qk_norms.clone()),
            rotary_table: TableSource::File(self.rotary_table.clone()),
            causal_masks: TableSource::File(self.causal_masks.clone()),
        }
    }
}

/// One FP32 reference decode step written by `device_core_qwen3vl_ref.py`.
#[derive(Clone, Debug)]
pub struct ReferenceStep {
    pub step: usize,
    pub pos: usize,
    pub input_token: usize,
    pub predicted_token: usize,
    pub top1_logit: f32,
    pub top2_token: usize,
    pub top2_logit: f32,
    pub margin: f32,
    pub hidden_fnv: String,
}

/// Fixed-prompt FP32 reference run written by `device_core_qwen3vl_ref.py`.
#[derive(Clone, Debug)]
pub struct ReferenceRun {
    pub prompt: Vec<usize>,
    pub steps: Vec<ReferenceStep>,
}

impl ReferenceRun {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| Error::system(&path.display().to_string(), &e))?;
        let v: Value = serde_json::from_str(&raw).map_err(|e| Error::invalid(format!("reference JSON: {e}")))?;
        check(json_usize(&v, "version")? == 1, "unsupported Qwen3-VL reference JSON version")?;
        let prompt = json_usize_vec(&v, "prompt")?;
        check(!prompt.is_empty(), "reference prompt must be non-empty")?;
        let arr = v
            .get("steps")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::invalid("reference missing 'steps' array"))?;
        let mut steps = Vec::with_capacity(arr.len());
        for item in arr {
            steps.push(ReferenceStep {
                step: json_usize(item, "step")?,
                pos: json_usize(item, "pos")?,
                input_token: json_usize(item, "input_token")?,
                predicted_token: json_usize(item, "predicted_token")?,
                top1_logit: json_f32(item, "top1_logit")?,
                top2_token: json_usize(item, "top2_token")?,
                top2_logit: json_f32(item, "top2_logit")?,
                margin: json_f32(item, "margin")?,
                hidden_fnv: json_str(item, "hidden_fnv")?.to_owned(),
            });
        }
        check(!steps.is_empty(), "reference steps must be non-empty")?;
        Ok(Self { prompt, steps })
    }
}

/// 64-bit FNV-1a digest over raw bytes (matching `qwen3_vl_block.rs`).
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TestPack;
    use std::io::Write as _;

    #[allow(clippy::too_many_arguments)]
    fn write_flat_dxnn(
        path: &Path,
        in_name: &str,
        out_name: &str,
        in_words: usize,
        out_words: usize,
        scratch_bytes: usize,
        weight_bytes: usize,
        commands: u32,
    ) {
        let in_bytes = in_words * 4;
        let out_bytes = out_words * 4;
        let out_arena = out_bytes + scratch_bytes;
        let cmd_bytes = commands as usize * 960;
        let mem = |name: &str, size: usize| format!(r#"{{"name":"{name}","type":"DRAM","offset":0,"size":{size}}}"#);
        let tensor = |name: &str, words: usize, region: &str, size: usize| {
            format!(
                r#"{{"name":"{name}","dtype":"FLOAT32","dtype_encoded":"FLOAT32","layout":"ALIGNED","align_unit":64,"scale":null,"bias":null,"transpose":null,"memory":{},"shape":[1,{words}],"shape_encoded":[1,{words}]}}"#,
                mem(region, size)
            )
        };
        let graph = format!(
            r#"{{"graphs":[{{"name":"g","device":"NPU"}}],"toposort_order":["g"],"inputs":["{in_name}"],"outputs":["{out_name}"]}}"#
        );
        let info = format!(
            r#"{{"name":"g","version":{{"npu":"M1A_4K"}},"counts":{{"cmd":{commands}}},"memory":[{},{},{},{},{}],"inputs":[{}],"outputs":[{}]}}"#,
            mem("RMAP", cmd_bytes),
            mem("WEIGHT", weight_bytes),
            mem("INPUT", in_bytes),
            mem("OUTPUT", out_arena),
            mem("TEMP", 0),
            tensor(in_name, in_words, "INPUT", in_bytes),
            tensor(out_name, out_words, "OUTPUT", out_bytes),
        );
        let mut payload = 0usize;
        let mut sec = |kind: &str, size: usize| {
            let off = payload;
            payload += size;
            format!(r#"{{"type":"{kind}","offset":{off},"size":{size}}}"#)
        };
        let graph_s = sec("str", graph.len());
        let info_s = sec("str", info.len());
        let weight_s = sec("bytes", weight_bytes);
        let rmap_s = sec("bytes", cmd_bytes);
        let mut offset = 32usize;
        let header = loop {
            let h = format!(
                r#"{{"version":9,"schema_version":1,"payload_offset":{offset},"payload_size":{payload},"hw_config":{{"chip_version":"M1A","mac":4}},"data":{{"graph_info":{graph_s},"compiled_data":{{"M1A_4K":{{"g":{{"rmap_info":{info_s},"rmap":{rmap_s},"weight":{weight_s}}}}}}}}}}}"#
            );
            if offset == 32 + h.len() {
                break h;
            }
            offset = 32 + h.len();
        };
        let crc = !header.bytes().fold(!0u32, |mut crc, b| {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
            }
            crc
        });
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        for w in [u32::from_le_bytes(*b"DXNN"), 9, header.len() as u32, 0, crc, 0, 0, 0] {
            f.write_all(&w.to_le_bytes()).unwrap();
        }
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(graph.as_bytes()).unwrap();
        f.write_all(info.as_bytes()).unwrap();
        f.set_len((offset + payload) as u64).unwrap();
    }

    fn build_fixture(
        dir: &Path,
        cfg: &ModelConfig,
        qkv_w: usize,
        post_w: usize,
        head_w: usize,
    ) -> (Vec<PathBuf>, ModelGraphs) {
        let slab = cfg.slab();
        let attn_name = format!(
            "kv_v1_d{}_c{}_h{}_g{}_r{}_{}",
            slab.width,
            slab.capacity,
            slab.heads,
            slab.kv_heads,
            slab.residual,
            if slab.packed { "position" } else { "head" }
        );
        let mut paths = Vec::new();
        let mut add = |name: &str,
                       in_n: &str,
                       out_n: &str,
                       inp: usize,
                       out: usize,
                       scratch: usize,
                       w: usize,
                       cmds: u32|
         -> usize {
            let p = dir.join(format!("{name}.dxnn"));
            write_flat_dxnn(&p, in_n, out_n, inp, out, scratch, w, cmds);
            let idx = paths.len();
            paths.push(p);
            idx
        };

        let embed = add("embed", "x", "y", GUARD, cfg.width, 4 * cfg.width, 2 * cfg.width + 64, 15);
        let norm_qkv = add("norm_qkv", "x", "y", cfg.width, cfg.qkv_words(), 4 * cfg.width, qkv_w, 32);
        let qk_norm_rotary = add(
            "qk_norm_rotary",
            "x",
            "y",
            cfg.qk_words() + cfg.head_dim,
            cfg.qk_words(),
            12 * cfg.head_dim,
            8 * cfg.head_dim,
            64,
        );
        let attention = add("attention", &attn_name, "context", slab.input_words(), slab.output_words(), 4096, 256, 64);
        let post_mlp = add("post_mlp", "x", "y", cfg.q_words() + cfg.width, cfg.width, 8192, post_w, 64);
        let residual_add = add("residual_add", "x", "y", 2 * cfg.width, cfg.width, 4 * cfg.width, 64, 6);
        let final_norm_head = add("final_norm_head", "x", "y", cfg.width, cfg.width, 4 * cfg.width, 4 * cfg.width, 24);
        let head_shard = add("head_shard", "x", "y", cfg.width, ARGMAX_CHANNELS, 4096, head_w, 48);
        let head_tail = if cfg.tail_head_rows() > 0 {
            Some(add("head_tail", "x", "y", cfg.width, ARGMAX_CHANNELS, 4096, head_w / 2, 40))
        } else {
            None
        };
        let shard_winner =
            add("shard_winner", "x", "y", cfg.num_head_shards() * ARGMAX_CHANNELS, ARGMAX_CHANNELS, 4096, 256, 32);

        let mut moves = BTreeMap::<usize, usize>::new();
        let mut mv = |words: usize| -> usize {
            if let Some(&idx) = moves.get(&words) {
                return idx;
            }
            let idx = add(&format!("move-{words}"), "x", "y", GUARD, words, 0, 4 * words, 2);
            moves.insert(words, idx);
            idx
        };

        let graphs = ModelGraphs {
            embed,
            norm_qkv,
            qk_norm_rotary,
            attention,
            post_mlp,
            residual_add,
            final_norm_head,
            head_shard,
            head_tail,
            shard_winner,
            move_64: mv(GUARD),
            move_width: mv(cfg.width),
            move_head: mv(cfg.head_dim),
            move_kv: mv(cfg.kv_words()),
            move_qk: mv(cfg.qk_words()),
            move_header: mv(slab.header_words()),
            move_mask: mv(cfg.capacity),
            move_cache: mv(cfg.cache_move_words()),
            move_attn_out: mv(slab.output_words()),
        };
        (paths, graphs)
    }

    #[test]
    fn full_model_chains_layers_rebinds_weights_and_supports_deepstack() {
        let (card, _guard) = dx_rt::MockCard::install(64 << 20, 4 << 20);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(5);
            c.eval = Some(Box::new(|_slot, _inp, out| {
                if out.len() == 4 * ARGMAX_CHANNELS {
                    out.fill(0);
                    out[4 * ARGMAX_SHARD_LANE..4 * ARGMAX_SHARD_LANE + 4].copy_from_slice(&2.0f32.to_le_bytes());
                    out[4 * ARGMAX_LOCAL_LANE..4 * ARGMAX_LOCAL_LANE + 4].copy_from_slice(&13.0f32.to_le_bytes());
                }
            }));
        }

        let dir = TestPack::new("qwen3vl-full-mock");
        let cfg = ModelConfig {
            num_layers: 4,
            width: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 64,
            ffn: 256,
            vocab: 200,
            capacity: 64,
            limit: 64,
            packed_kv: false,
            eps: 1e-6,
            rope_theta: 5_000_000.0,
            tie_word_embeddings: true,
            mrope_section: vec![12, 10, 10],
            mrope_interleaved: true,
            head_shard_size: 64,
            deepstack_layers: vec![0, 1],
        };
        assert_eq!(cfg.full_head_shards(), 3);
        assert_eq!(cfg.tail_head_rows(), 8);
        assert_eq!(cfg.num_head_shards(), 4);

        let (paths, graphs) = build_fixture(&dir.0, &cfg, 1024, 2048, 1024);
        let plan = SessionPlan::open(&paths).unwrap();
        let tail_bytes = GUARD_BYTES + bytes(cfg.width);
        let layout = ModelLayout::plan_with_tail(&plan, &cfg, graphs, tail_bytes).unwrap();
        assert!(layout.guards().windows(2).all(|w| w[0] + GUARD_BYTES <= w[1]));

        let embed_buf = vec![0u8; cfg.vocab * layout.embed_stride as usize];
        let qkv_buf = vec![0u8; (cfg.num_layers - 1) * layout.norm_qkv_weight_stride as usize];
        let post_buf = vec![0u8; (cfg.num_layers - 1) * layout.post_mlp_weight_stride as usize];
        let head_buf = vec![0u8; (cfg.full_head_shards() - 1) * layout.head_shard_weight_stride as usize];
        let qk_norm_buf = vec![0u8; bytes(cfg.num_layers * 2 * cfg.head_dim) as usize];
        let rotary_buf = vec![0u8; bytes(cfg.limit * cfg.head_dim) as usize];
        let causal_buf = vec![0u8; bytes(cfg.limit * cfg.capacity) as usize];

        let tables = ModelTables {
            embed_table: TableSource::Bytes(&embed_buf),
            norm_qkv_weights: Some(TableSource::Bytes(&qkv_buf)),
            post_mlp_weights: Some(TableSource::Bytes(&post_buf)),
            head_shard_weights: Some(TableSource::Bytes(&head_buf)),
            qk_norms: TableSource::Bytes(&qk_norm_buf),
            rotary_table: TableSource::Bytes(&rotary_buf),
            causal_masks: TableSource::Bytes(&causal_buf),
        };
        let arena = layout.arena(&tables, Some(0x27)).unwrap();
        let mut model = Qwen3VlModel::new(&plan, cfg.clone(), graphs, layout).unwrap();
        let mut session = plan.with_arena(arena).load(Submission::Fast, 0).unwrap();

        // Non-predicting prompt step + DeepStack injection on layers 0 and 1.
        let ds_src = model.layout().tail;
        let ds = [DeepStackFeature { layer: 0, row_offset: ds_src }, DeepStackFeature { layer: 1, row_offset: ds_src }];
        let s0 = model.step_with_deepstack(&mut session, 0, 0, &ds, false).unwrap();
        assert_eq!(s0.predicted_token, None);
        assert_eq!(s0.calls, model.calls_per_token(false) + 8);
        assert_eq!(model.next(), 1);

        // DeepStack targeting layer 2 (not in deepstack_layers) is rejected before dispatch.
        assert!(
            model
                .step_with_deepstack(&mut session, 1, 1, &[DeepStackFeature { layer: 2, row_offset: ds_src }], false)
                .is_err()
        );
        assert_eq!(model.next(), 1);

        // Predicting step decodes (best_shard=2, best_local=13) -> token 2*64 + 13 = 141.
        let s1 = model.step(&mut session, 1, 1, true).unwrap();
        assert_eq!(s1.predicted_token, Some(141));
        assert_eq!(s1.calls, model.calls_per_token(true));
        assert_eq!(model.next(), 2);

        // Reset restores position 0 across all layers.
        model.reset(&mut session).unwrap();
        assert_eq!(model.next(), 0);
        let s2 = model.step(&mut session, 141, 0, true).unwrap();
        assert_eq!(s2.predicted_token, Some(141));
    }

    #[test]
    fn qwen3_vl_2b_28_layer_budget_fits_dx_m1_limit() {
        let dir = TestPack::new("qwen3vl-2b-plan");
        let cfg = ModelConfig {
            num_layers: 28,
            width: 2048,
            heads: 16,
            kv_heads: 8,
            head_dim: 128,
            ffn: 6144,
            vocab: 151_936,
            capacity: 256,
            limit: 256,
            packed_kv: false,
            eps: 1e-6,
            rope_theta: 5_000_000.0,
            tie_word_embeddings: true,
            mrope_section: vec![24, 20, 20],
            mrope_interleaved: true,
            head_shard_size: 8192,
            deepstack_layers: vec![0, 1, 2],
        };
        // Use small stub DXNN files on disk with representative metadata for full layout/budget planning:
        // keep weight_bytes small in the file fixture while checking the real 28-layer slab/embed geometry.
        let (paths, graphs) = build_fixture(&dir.0, &cfg, 8192, 16384, 8192);
        let plan = SessionPlan::open(&paths).unwrap();
        let layout = ModelLayout::plan_with_tail(&plan, &cfg, graphs, GUARD_BYTES + bytes(cfg.width)).unwrap();
        let model = Qwen3VlModel::new(&plan, cfg, graphs, layout).unwrap();
        assert!(model.memory().total_device_bytes <= LIMIT);
        assert_eq!(model.calls_per_token(true), 2 + 28 * 30 + 3 + 2 * 19 + 1);
        assert_eq!(model.calls_per_token(false), 2 + 28 * 30);
    }
}
