// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device-only Qwen3-VL 2B text decoder block over the shared resident arena.
//!
//! Each step takes a token ID and sequential position and produces the next
//! block's hidden row in device memory with zero host floating-point math:
//! embedding row move -> pre-attention RMSNorm + QKV projection -> per-head
//! Q/K RMSNorm + half-pair RoPE -> [`SharedAttention`] over the resident KV
//! slab -> output projection, residuals, post-attention RMSNorm, and SwiGLU
//! MLP (`MegaLayer`).

use super::{GUARD, LIMIT, bytes, check};
use crate::npu_attn::shared::{Graphs as AttentionGraphs, Row as AttentionRow, SharedAttention, Slab, Storage};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, DType, Model, Session, SessionPlan, Submission};

/// Qwen3-VL 2B text hidden width.
pub const WIDTH: usize = 2048;
/// Qwen3-VL 2B text query heads.
pub const HEADS: usize = 16;
/// Qwen3-VL 2B text KV heads (GQA group size 2).
pub const KV_HEADS: usize = 8;
/// Qwen3-VL 2B text per-head dimension.
pub const HEAD_DIM: usize = 128;
/// Qwen3-VL 2B text FFN intermediate width.
pub const FFN: usize = 6144;
/// Qwen3-VL 2B RMSNorm epsilon.
pub const EPS: f32 = 1e-6;
/// Qwen3-VL 2B rotary base frequency.
pub const ROPE_THETA: f32 = 5_000_000.0;
/// Size of every guard buffer in bytes (matches the 64-word unused move input).
pub const GUARD_BYTES: u64 = 4 * GUARD as u64;
/// Number of independent 256-byte guard buffers in [`BlockLayout`].
pub const GUARD_COUNT: usize = 16;

const PAGE: u64 = 4096;

/// Geometry of one device-only Qwen3-VL text decoder block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockShape {
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub capacity: usize,
    pub limit: usize,
    pub packed: bool,
}

impl BlockShape {
    /// Standard Qwen3-VL 2B text decoder block geometry (head-major KV slab).
    pub const fn qwen3_vl_2b(vocab: usize, capacity: usize, limit: usize) -> Self {
        Self {
            width: WIDTH,
            heads: HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            vocab,
            capacity,
            limit,
            packed: false,
        }
    }

    /// Total query channels (`heads * head_dim`).
    pub const fn q_words(self) -> usize {
        self.heads * self.head_dim
    }

    /// Total key or value channels (`kv_heads * head_dim`).
    pub const fn kv_words(self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Combined QKV projection output channels (`q_words + 2 * kv_words`).
    pub const fn qkv_words(self) -> usize {
        self.q_words() + 2 * self.kv_words()
    }

    /// Words written per cache-append move in [`SharedAttention`].
    pub const fn cache_move_words(self) -> usize {
        if self.packed { self.kv_words() } else { self.head_dim }
    }

    /// Shared attention v1 slab geometry carrying `width` residual words.
    pub const fn slab(self) -> Slab {
        Slab {
            width: self.head_dim,
            capacity: self.capacity,
            heads: self.heads,
            kv_heads: self.kv_heads,
            residual: self.width,
            packed: self.packed,
        }
    }

    fn check(self) -> Result<()> {
        check(
            self.width > 0
                && self.width <= 4096
                && self.width.is_multiple_of(64)
                && matches!(self.head_dim, 64 | 128)
                && (1..=32).contains(&self.heads)
                && self.kv_heads > 0
                && self.heads.is_multiple_of(self.kv_heads)
                && self.vocab > 0
                && (64..=2048).contains(&self.capacity)
                && self.capacity.is_multiple_of(64)
                && (1..=self.capacity).contains(&self.limit),
            "invalid Qwen3-VL block geometry",
        )
    }
}

/// Session graph indices used by [`Qwen3VlBlock`].
///
/// Exact-width mover indices may alias when their widths coincide (for example
/// `move_head == move_mask == move_cache` for `head_dim == capacity == 128`,
/// head-major).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockGraphs {
    /// Step A `embed_row_graph` (`WEIGHT = 2*width + 64` B) or FP32 `resident-move` (`WEIGHT = 4*width` B).
    pub embed: usize,
    /// Fused pre-attention RMSNorm + QKV projection (`[1, width] -> [1, qkv_words]`).
    pub norm_qkv: usize,
    /// Standalone per-head RMSNorm (`[1, head_dim] -> [1, head_dim]`, `WEIGHT = 4 * head_dim` B).
    pub qk_norm: usize,
    /// Step 2 half-pair rotary (`[1, 2 * head_dim] -> [1, head_dim]`).
    pub rotary: usize,
    /// Step 3 `resident-attention` over `shape.slab()`.
    pub attention: usize,
    /// Fused `o_proj + res1 + post_norm + gate_up + SiLU*up + down + res2` (`[1, q_words + width] -> [1, width]`).
    pub post_mlp: usize,
    /// `resident-move --words <width>`.
    pub move_width: usize,
    /// `resident-move --words <head_dim>`.
    pub move_head: usize,
    /// `resident-move --words <kv_words>`.
    pub move_kv: usize,
    /// `resident-move --words <slab.header_words()>`.
    pub move_header: usize,
    /// `resident-move --words <capacity>`.
    pub move_mask: usize,
    /// `resident-move --words <cache_move_words>`.
    pub move_cache: usize,
    /// `resident-move --words <slab.output_words()>`.
    pub move_attn_out: usize,
}

impl BlockGraphs {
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

/// Immutable host-prepared tables uploaded once when loading the session arena.
#[derive(Clone, Debug)]
pub struct BlockTables<'a> {
    /// Encoded embedding table (`vocab * embed_stride` bytes).
    pub embed_table: &'a [u8],
    /// Per-head Q RMSNorm gamma (`4 * head_dim` bytes, little-endian FP32).
    pub q_norm: &'a [u8],
    /// Per-head K RMSNorm gamma (`4 * head_dim` bytes, little-endian FP32).
    pub k_norm: &'a [u8],
    /// Rotary table (`limit * 4 * head_dim` bytes: `[cos(head_dim/2) | sin(head_dim/2)]` per position).
    pub rotary_table: &'a [u8],
    /// Causal visibility mask table (`limit * 4 * capacity` bytes, `1.0` for `<= pos`, `0.0` otherwise).
    pub causal_masks: &'a [u8],
}

/// Guarded device-arena layout for one [`Qwen3VlBlock`].
///
/// Every persistent table and working stage is bracketed by 256-byte guard
/// regions exposed through [`BlockLayout::guards`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockLayout {
    pub shape: BlockShape,
    /// Byte stride of one row in `embed_table` (`2*width + 64` or `4*width`).
    pub embed_stride: u64,
    pub embed_table: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub rotary_table: u64,
    pub causal_masks: u64,
    pub zero_row: u64,
    pub embed_stage: u64,
    pub embed_stage_bytes: u64,
    pub embed_out: u64,
    pub qkv_stage: u64,
    pub qkv_stage_bytes: u64,
    pub qkv_out: u64,
    pub qk_norm_stage: u64,
    pub qk_norm_stage_bytes: u64,
    pub qk_norm_out: u64,
    pub rotary_stage: u64,
    pub rotary_stage_bytes: u64,
    pub rotary_rope: u64,
    pub rotary_out: u64,
    pub attn_header: u64,
    pub attn_slab: u64,
    pub attn_input_bytes: u64,
    pub attn_output_arena: u64,
    pub post_stage: u64,
    pub post_stage_bytes: u64,
    pub post_out: u64,
    /// Final guarded next-block hidden row (`4 * width` bytes).
    pub block_out: u64,
    /// Aligned offset immediately following the final guard (available for caller diagnostics).
    pub tail: u64,
    /// Extra bytes reserved at `tail` before rounding up to a page boundary.
    pub tail_bytes: u64,
    /// Total page-aligned arena size in bytes.
    pub arena_bytes: u64,
    guards: [u64; GUARD_COUNT],
}

fn model_at(plan: &SessionPlan, graph: usize) -> Result<&Model> {
    plan.models().get(graph).ok_or_else(|| Error::invalid("missing Qwen3-VL block graph"))
}

fn is_flat_f32_row(t: &dx_rt::Tensor, len: usize) -> bool {
    t.dtype == DType::F32
        && t.shape == [1, len as u32]
        && t.offset == 0
        && u64::from(t.bytes) == bytes(len)
        && !t.transpose
}

fn check_flat_graph(model: &Model, input_words: usize, output_words: usize, label: &str) -> Result<()> {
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
            "Qwen3-VL block graph {label} does not match contiguous FP32 {input_words} -> {output_words}"
        )));
    }
    Ok(())
}

fn check_move_graph(model: &Model, width: usize, label: &str) -> Result<()> {
    check_flat_graph(model, GUARD, width, label)?;
    let row_bytes = bytes(width);
    check(
        u64::from(model.weight.size) == row_bytes && u64::from(model.output_arena) == row_bytes && model.commands == 2,
        "Qwen3-VL block move graph has an incorrect extent",
    )
}

fn stage_bytes(model: &Model) -> Result<u64> {
    u64::from(model.input_bytes)
        .checked_add(u64::from(model.output_arena))
        .ok_or_else(|| Error::invalid("stage extent overflow"))
}

impl BlockLayout {
    /// Compute the guarded arena layout without extra trailing space.
    pub fn plan(plan: &SessionPlan, shape: BlockShape, graphs: BlockGraphs) -> Result<Self> {
        Self::plan_with_tail(plan, shape, graphs, 0)
    }

    /// Compute the guarded arena layout and reserve `tail_bytes` after the final guard.
    pub fn plan_with_tail(plan: &SessionPlan, shape: BlockShape, graphs: BlockGraphs, tail_bytes: u64) -> Result<Self> {
        shape.check()?;
        let embed = model_at(plan, graphs.embed)?;
        let norm_qkv = model_at(plan, graphs.norm_qkv)?;
        let qk_norm = model_at(plan, graphs.qk_norm)?;
        let rotary = model_at(plan, graphs.rotary)?;
        let attention = model_at(plan, graphs.attention)?;
        let post_mlp = model_at(plan, graphs.post_mlp)?;

        check_flat_graph(embed, GUARD, shape.width, "embed")?;
        let embed_stride = u64::from(embed.weight.size);
        let two_plane_stride = 2 * shape.width as u64 + 64;
        let fp32_stride = bytes(shape.width);
        check(
            embed_stride.is_multiple_of(64) && (embed_stride == two_plane_stride || embed_stride == fp32_stride),
            "embed graph weight size must be 2*width+64 (2-plane INT8) or 4*width (FP32 move)",
        )?;
        check_flat_graph(norm_qkv, shape.width, shape.qkv_words(), "norm_qkv")?;
        check_flat_graph(qk_norm, shape.head_dim, shape.head_dim, "qk_norm")?;
        check(
            u64::from(qk_norm.weight.size) == bytes(shape.head_dim),
            "qk_norm graph WEIGHT must hold exactly one head_dim FP32 gamma vector",
        )?;
        check_flat_graph(rotary, 2 * shape.head_dim, shape.head_dim, "rotary")?;
        check_flat_graph(post_mlp, shape.q_words() + shape.width, shape.width, "post_mlp")?;
        check_move_graph(model_at(plan, graphs.move_width)?, shape.width, "move_width")?;
        check_move_graph(model_at(plan, graphs.move_head)?, shape.head_dim, "move_head")?;
        check_move_graph(model_at(plan, graphs.move_kv)?, shape.kv_words(), "move_kv")?;

        let mut cursor = 0u64;
        let mut guards = [0u64; GUARD_COUNT];
        let mut guard_idx = 0usize;
        let mut push_guard = |cursor: &mut u64| -> Result<()> {
            guards[guard_idx] = *cursor;
            guard_idx += 1;
            *cursor = cursor.checked_add(GUARD_BYTES).ok_or_else(|| Error::invalid("arena offset overflow"))?;
            Ok(())
        };
        let alloc = |cursor: &mut u64, len: u64| -> Result<u64> {
            let at = *cursor;
            let aligned = len.checked_next_multiple_of(64).ok_or_else(|| Error::invalid("arena alignment overflow"))?;
            *cursor = cursor.checked_add(aligned).ok_or_else(|| Error::invalid("arena offset overflow"))?;
            Ok(at)
        };

        let embed_table_bytes = (shape.vocab as u64)
            .checked_mul(embed_stride)
            .ok_or_else(|| Error::invalid("embed table size overflow"))?;
        let norm_bytes = bytes(shape.head_dim);
        let rotary_table_bytes = bytes(shape.limit * shape.head_dim);
        let causal_masks_bytes = bytes(shape.limit * shape.capacity);
        let zero_row_bytes = bytes(shape.cache_move_words());
        let embed_stage_bytes = stage_bytes(embed)?;
        let qkv_stage_bytes = stage_bytes(norm_qkv)?;
        let qk_norm_stage_bytes = stage_bytes(qk_norm)?;
        let rotary_stage_bytes = stage_bytes(rotary)?;
        let attn_header_bytes = bytes(shape.slab().header_words());
        let attn_input_bytes = u64::from(attention.input_bytes);
        let attn_output_arena = u64::from(attention.output_arena);
        let attn_slab_bytes =
            attn_input_bytes.checked_add(attn_output_arena).ok_or_else(|| Error::invalid("slab extent overflow"))?;
        let post_stage_bytes = stage_bytes(post_mlp)?;

        push_guard(&mut cursor)?; // g[0]
        let embed_table = alloc(&mut cursor, embed_table_bytes)?;
        push_guard(&mut cursor)?; // g[1]
        let q_norm = alloc(&mut cursor, norm_bytes)?;
        push_guard(&mut cursor)?; // g[2]
        let k_norm = alloc(&mut cursor, norm_bytes)?;
        push_guard(&mut cursor)?; // g[3]
        let rotary_table = alloc(&mut cursor, rotary_table_bytes)?;
        push_guard(&mut cursor)?; // g[4]
        let causal_masks = alloc(&mut cursor, causal_masks_bytes)?;
        push_guard(&mut cursor)?; // g[5]
        let zero_row = alloc(&mut cursor, zero_row_bytes)?;
        push_guard(&mut cursor)?; // g[6]
        let embed_stage = alloc(&mut cursor, embed_stage_bytes)?;
        push_guard(&mut cursor)?; // g[7]
        let qkv_stage = alloc(&mut cursor, qkv_stage_bytes)?;
        push_guard(&mut cursor)?; // g[8]
        let qk_norm_stage = alloc(&mut cursor, qk_norm_stage_bytes)?;
        push_guard(&mut cursor)?; // g[9]
        let rotary_stage = alloc(&mut cursor, rotary_stage_bytes)?;
        push_guard(&mut cursor)?; // g[10]
        let attn_header = alloc(&mut cursor, attn_header_bytes)?;
        push_guard(&mut cursor)?; // g[11]
        let attn_slab = alloc(&mut cursor, attn_slab_bytes)?;
        push_guard(&mut cursor)?; // g[12]: trailing guard of attn_slab
        push_guard(&mut cursor)?; // g[13]: leading guard of post_stage (required >= slab_end)
        let post_stage = alloc(&mut cursor, post_stage_bytes)?;
        push_guard(&mut cursor)?; // g[14]
        let block_out = alloc(&mut cursor, bytes(shape.width))?;
        push_guard(&mut cursor)?; // g[15]
        debug_assert_eq!(guard_idx, GUARD_COUNT);

        let tail = cursor;
        let tail_aligned =
            tail_bytes.checked_next_multiple_of(64).ok_or_else(|| Error::invalid("arena tail overflow"))?;
        let end = tail.checked_add(tail_aligned).ok_or_else(|| Error::invalid("arena end overflow"))?;
        let arena_bytes =
            end.checked_next_multiple_of(PAGE).ok_or_else(|| Error::invalid("arena page alignment overflow"))?;
        check(arena_bytes <= u64::from(u32::MAX), "Qwen3-VL block arena exceeds 32-bit device addressing")?;

        Ok(Self {
            shape,
            embed_stride,
            embed_table,
            q_norm,
            k_norm,
            rotary_table,
            causal_masks,
            zero_row,
            embed_stage,
            embed_stage_bytes,
            embed_out: embed_stage + u64::from(embed.input_bytes),
            qkv_stage,
            qkv_stage_bytes,
            qkv_out: qkv_stage + u64::from(norm_qkv.input_bytes),
            qk_norm_stage,
            qk_norm_stage_bytes,
            qk_norm_out: qk_norm_stage + u64::from(qk_norm.input_bytes),
            rotary_stage,
            rotary_stage_bytes,
            rotary_rope: rotary_stage + bytes(shape.head_dim),
            rotary_out: rotary_stage + u64::from(rotary.input_bytes),
            attn_header,
            attn_slab,
            attn_input_bytes,
            attn_output_arena,
            post_stage,
            post_stage_bytes,
            post_out: post_stage + u64::from(post_mlp.input_bytes),
            block_out,
            tail,
            tail_bytes,
            arena_bytes,
            guards,
        })
    }

    /// Arena offsets of all 16 256-byte guard regions.
    pub fn guards(&self) -> &[u64; GUARD_COUNT] {
        &self.guards
    }

    /// Build the session [`Arena`] populated with the immutable tables and
    /// optional guard/scratch fill patterns. The attention KV-cache input
    /// region and `zero_row` always remain zeroed so masked future positions
    /// never carry stale non-finite values.
    pub fn arena(&self, tables: &BlockTables<'_>, guard_fill: Option<u8>, scratch_fill: Option<u8>) -> Result<Arena> {
        let s = self.shape;
        let want_embed = (s.vocab as u64) * self.embed_stride;
        check(
            tables.embed_table.len() as u64 == want_embed
                && tables.q_norm.len() as u64 == bytes(s.head_dim)
                && tables.k_norm.len() as u64 == bytes(s.head_dim)
                && tables.rotary_table.len() as u64 == bytes(s.limit * s.head_dim)
                && tables.causal_masks.len() as u64 == bytes(s.limit * s.capacity),
            "Qwen3-VL block table payload length mismatch",
        )?;

        let mut entries = Vec::with_capacity(32);
        entries.push((self.embed_table, tables.embed_table.to_vec()));
        entries.push((self.q_norm, tables.q_norm.to_vec()));
        entries.push((self.k_norm, tables.k_norm.to_vec()));
        entries.push((self.rotary_table, tables.rotary_table.to_vec()));
        entries.push((self.causal_masks, tables.causal_masks.to_vec()));
        entries.push((self.zero_row, vec![0u8; bytes(s.cache_move_words()) as usize]));

        if let Some(fill) = guard_fill {
            let guard = vec![fill; GUARD_BYTES as usize];
            for &at in &self.guards {
                entries.push((at, guard.clone()));
            }
        }
        if let Some(fill) = scratch_fill {
            for (at, len) in [
                (self.embed_stage, self.embed_stage_bytes),
                (self.qkv_stage, self.qkv_stage_bytes),
                (self.qk_norm_stage, self.qk_norm_stage_bytes),
                (self.rotary_stage, self.rotary_stage_bytes),
                (self.attn_header, bytes(s.slab().header_words())),
                (self.attn_slab + self.attn_input_bytes, self.attn_output_arena),
                (self.post_stage, self.post_stage_bytes),
                (self.block_out, bytes(s.width)),
            ] {
                entries.push((at, vec![fill; len as usize]));
            }
        }
        entries.sort_by_key(|(at, _)| *at);
        Ok(Arena { bytes: self.arena_bytes, tables: entries, ..Default::default() })
    }
}

/// One device-only Qwen3-VL 2B text decoder block bound to a resident arena.
#[derive(Debug)]
pub struct Qwen3VlBlock {
    shape: BlockShape,
    graphs: BlockGraphs,
    layout: BlockLayout,
    attention: SharedAttention,
}

impl Qwen3VlBlock {
    /// Validate every graph, guard, memory budget and schedule endpoint before
    /// loading a device session.
    pub fn new(plan: &SessionPlan, shape: BlockShape, graphs: BlockGraphs, layout: BlockLayout) -> Result<Self> {
        let expected = BlockLayout::plan_with_tail(plan, shape, graphs, layout.tail_bytes)?;
        check(layout == expected, "Qwen3-VL block layout disagrees with session graphs or shape")?;
        let attention = SharedAttention::new(
            plan,
            shape.slab(),
            graphs.attention_graphs(),
            Storage {
                slab: layout.attn_slab,
                masks: layout.causal_masks,
                zero: layout.zero_row,
                bytes: layout.arena_bytes,
                limit: shape.limit,
            },
        )?;
        let planned = plan.memory_for(Submission::Fast, &[], None)?.device_bytes();
        check(planned + layout.arena_bytes <= LIMIT, "Qwen3-VL block exceeds DX-M1 device memory budget")?;

        let block = Self { shape, graphs, layout, attention };
        let models = plan.models();
        let lookup = |graph: usize| model_at(plan, graph);
        for (token, pos) in [(0, 0), (shape.vocab - 1, shape.limit - 1)] {
            for call in block.pre_attention_calls(&lookup, token, pos)? {
                call.validate(&models[call.graph], layout.arena_bytes)?;
            }
            for call in block.post_attention_calls(&lookup)? {
                call.validate(&models[call.graph], layout.arena_bytes)?;
            }
        }
        Ok(block)
    }

    pub fn shape(&self) -> BlockShape {
        self.shape
    }

    pub fn layout(&self) -> &BlockLayout {
        &self.layout
    }

    pub fn next(&self) -> usize {
        self.attention.next()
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

    fn pre_attention_calls<'a>(
        &self,
        lookup: &impl Fn(usize) -> Result<&'a Model>,
        token: usize,
        pos: usize,
    ) -> Result<Vec<ArenaCall>> {
        let s = self.shape;
        let g = self.graphs;
        let l = self.layout;
        let mut calls = Vec::with_capacity(6 + 5 * (s.heads + s.kv_heads));

        // 1. Embedding row lookup -> embed_out (h0), then move to norm_qkv input and attention residual.
        let embed_row = l.embed_table + token as u64 * l.embed_stride;
        calls.push(ArenaCall { graph: g.embed, input: l.embed_stage, row: Some(embed_row) });
        self.move_row(lookup, g.move_width, l.embed_out, l.qkv_stage, &mut calls)?;
        self.move_row(
            lookup,
            g.move_width,
            l.embed_out,
            l.attn_header + bytes(s.q_words() + 2 * s.kv_words()),
            &mut calls,
        )?;

        // 2. Pre-attention RMSNorm + QKV projection -> qkv_out = [Q | K | V].
        calls.push(ArenaCall { graph: g.norm_qkv, input: l.qkv_stage, row: None });

        // Move V untouched into the attention header.
        let v_offset = bytes(s.q_words() + s.kv_words());
        self.move_row(lookup, g.move_kv, l.qkv_out + v_offset, l.attn_header + v_offset, &mut calls)?;

        // 3. Stage the position's [cos | sin] row once, then apply per-head Q/K RMSNorm + half-pair RoPE.
        let rope_row = l.rotary_table + bytes(pos * s.head_dim);
        self.move_row(lookup, g.move_head, rope_row, l.rotary_rope, &mut calls)?;

        for h in 0..s.heads {
            let head_off = bytes(h * s.head_dim);
            self.move_row(lookup, g.move_head, l.qkv_out + head_off, l.qk_norm_stage, &mut calls)?;
            calls.push(ArenaCall { graph: g.qk_norm, input: l.qk_norm_stage, row: Some(l.q_norm) });
            self.move_row(lookup, g.move_head, l.qk_norm_out, l.rotary_stage, &mut calls)?;
            calls.push(ArenaCall { graph: g.rotary, input: l.rotary_stage, row: None });
            self.move_row(lookup, g.move_head, l.rotary_out, l.attn_header + head_off, &mut calls)?;
        }

        for k in 0..s.kv_heads {
            let head_off = bytes(s.q_words() + k * s.head_dim);
            self.move_row(lookup, g.move_head, l.qkv_out + head_off, l.qk_norm_stage, &mut calls)?;
            calls.push(ArenaCall { graph: g.qk_norm, input: l.qk_norm_stage, row: Some(l.k_norm) });
            self.move_row(lookup, g.move_head, l.qk_norm_out, l.rotary_stage, &mut calls)?;
            calls.push(ArenaCall { graph: g.rotary, input: l.rotary_stage, row: None });
            self.move_row(lookup, g.move_head, l.rotary_out, l.attn_header + head_off, &mut calls)?;
        }

        Ok(calls)
    }

    fn post_attention_calls<'a>(&self, lookup: &impl Fn(usize) -> Result<&'a Model>) -> Result<Vec<ArenaCall>> {
        let g = self.graphs;
        let l = self.layout;
        let mut calls = Vec::with_capacity(2);
        // 5. Output projection, residual 1, post-attention RMSNorm, SwiGLU MLP, residual 2 -> post_out.
        calls.push(ArenaCall { graph: g.post_mlp, input: l.post_stage, row: None });
        // Move next-block hidden row h2 into its independently guarded output slot.
        self.move_row(lookup, g.move_width, l.post_out, l.block_out, &mut calls)?;
        Ok(calls)
    }

    fn execute_calls(&self, session: &mut Session, calls: Vec<ArenaCall>) -> Result<u64> {
        calls.into_iter().try_fold(0u64, |total, call| Ok(total + u64::from(session.arena_call(call, None, None)?)))
    }

    /// Execute one sequential token step on the device with zero host I/O or
    /// arithmetic. The resulting next-block hidden row sits at
    /// `self.layout().block_out` (`4 * shape.width` bytes).
    pub fn step(&mut self, session: &mut Session, token: usize, pos: usize) -> Result<u64> {
        check(
            token < self.shape.vocab && pos < self.shape.limit && pos == self.attention.next(),
            "invalid token or nonsequential Qwen3-VL block position",
        )?;
        check(session.arena_bytes() == self.layout.arena_bytes, "Qwen3-VL block session arena size changed")?;

        let (pre, post) = {
            let lookup = |graph: usize| session.model(graph);
            (self.pre_attention_calls(&lookup, token, pos)?, self.post_attention_calls(&lookup)?)
        };

        let mut us = self.execute_calls(session, pre)?;
        us += self.attention.append(
            session,
            pos,
            &[AttentionRow { header: self.layout.attn_header, output: self.layout.post_stage }],
        )?;
        us += self.execute_calls(session, post)?;
        Ok(us)
    }

    /// Clear all written KV cache positions in this block's slab and reset the
    /// sequence position back to zero.
    pub fn reset(&mut self, session: &mut Session) -> Result<u64> {
        check(session.arena_bytes() == self.layout.arena_bytes, "Qwen3-VL block session arena size changed")?;
        self.attention.reset(session)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TestPack;
    use std::io::Write as _;
    use std::path::{Path, PathBuf};

    /// Write a minimal rank-2 FP32 DXNN v9 fixture matching `GraphBuilder::finish()`.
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

    fn build_fixture(dir: &Path, shape: BlockShape, two_plane_embed: bool) -> (Vec<PathBuf>, BlockGraphs) {
        let slab = shape.slab();
        let embed_w = if two_plane_embed { 2 * shape.width + 64 } else { 4 * shape.width };
        let attn_name = format!(
            "kv_v1_d{}_c{}_h{}_g{}_r{}_{}",
            slab.width,
            slab.capacity,
            slab.heads,
            slab.kv_heads,
            slab.residual,
            if slab.packed { "position" } else { "head" }
        );
        type Spec<'a> = (&'a str, &'a str, &'a str, usize, usize, usize, usize, u32);
        let specs: [Spec; 11] = [
            ("embed", "x", "y", GUARD, shape.width, 4 * shape.width, embed_w, 8),
            ("norm_qkv", "x", "y", shape.width, shape.qkv_words(), 4 * shape.width, 1024, 16),
            ("qk_norm", "x", "y", shape.head_dim, shape.head_dim, 0, 4 * shape.head_dim, 12),
            ("rotary", "x", "y", 2 * shape.head_dim, shape.head_dim, 8 * shape.head_dim, 256, 12),
            ("attention", &attn_name, "context", slab.input_words(), slab.output_words(), 4096, 256, 64),
            ("post_mlp", "x", "y", shape.q_words() + shape.width, shape.width, 8192, 4096, 32),
            ("move_width", "x", "y", GUARD, shape.width, 0, 4 * shape.width, 2),
            ("move_head", "x", "y", GUARD, shape.head_dim, 0, 4 * shape.head_dim, 2),
            ("move_kv", "x", "y", GUARD, shape.kv_words(), 0, 4 * shape.kv_words(), 2),
            ("move_header", "x", "y", GUARD, slab.header_words(), 0, 4 * slab.header_words(), 2),
            ("move_attn_out", "x", "y", GUARD, slab.output_words(), 0, 4 * slab.output_words(), 2),
        ];
        let paths: Vec<PathBuf> = specs
            .iter()
            .map(|&(name, in_n, out_n, inp, out, scratch, w, cmds)| {
                let p = dir.join(format!("{name}.dxnn"));
                write_flat_dxnn(&p, in_n, out_n, inp, out, scratch, w, cmds);
                p
            })
            .collect();
        let graphs = BlockGraphs {
            embed: 0,
            norm_qkv: 1,
            qk_norm: 2,
            rotary: 3,
            attention: 4,
            post_mlp: 5,
            move_width: 6,
            move_head: 7,
            move_kv: 8,
            move_header: 9,
            move_mask: 7,
            move_cache: 7,
            move_attn_out: 10,
        };
        (paths, graphs)
    }

    #[test]
    fn layout_validates_qwen3_vl_2b_and_mock_steps() {
        for two_plane_embed in [true, false] {
            let (card, _guard) = dx_rt::MockCard::install(64 << 20, 4 << 20);
            card.lock().unwrap().exec_inf_us = Some(5);
            let dir = TestPack::new(if two_plane_embed { "qwen3vl-2p" } else { "qwen3vl-f32" });
            let shape = BlockShape::qwen3_vl_2b(16, 128, 128);
            let (paths, graphs) = build_fixture(&dir.0, shape, two_plane_embed);
            let plan = SessionPlan::open(&paths).unwrap();
            let layout = BlockLayout::plan_with_tail(&plan, shape, graphs, 4096).unwrap();
            assert_eq!(layout.embed_stride, if two_plane_embed { 4160 } else { 8192 });
            assert_eq!(layout.guards().len(), GUARD_COUNT);
            assert!(layout.guards().windows(2).all(|w| w[0] + GUARD_BYTES <= w[1]));
            assert_eq!(layout.guards()[12] + GUARD_BYTES, layout.guards()[13]);
            assert_eq!(layout.guards()[13] + GUARD_BYTES, layout.post_stage);
            assert!(layout.arena_bytes.is_multiple_of(PAGE));

            let tables = BlockTables {
                embed_table: &vec![0u8; shape.vocab * layout.embed_stride as usize],
                q_norm: &vec![0u8; 4 * shape.head_dim],
                k_norm: &vec![0u8; 4 * shape.head_dim],
                rotary_table: &vec![0u8; 4 * shape.limit * shape.head_dim],
                causal_masks: &vec![0u8; 4 * shape.limit * shape.capacity],
            };
            let arena = layout.arena(&tables, Some(0x27), Some(0x27)).unwrap();
            let mut block = Qwen3VlBlock::new(&plan, shape, graphs, layout).unwrap();
            let mut session = plan.with_arena(arena).load(Submission::Fast, 0).unwrap();

            // Nonsequential start and out-of-range token are rejected before submission.
            assert!(block.step(&mut session, 0, 1).is_err());
            assert!(block.step(&mut session, shape.vocab, 0).is_err());
            assert_eq!(block.next(), 0);

            block.step(&mut session, 0, 0).unwrap();
            assert_eq!(block.next(), 1);
            assert!(block.step(&mut session, 1, 0).is_err());
            block.step(&mut session, shape.vocab - 1, 1).unwrap();
            assert_eq!(block.next(), 2);

            block.reset(&mut session).unwrap();
            assert_eq!(block.next(), 0);
            block.step(&mut session, 0, 0).unwrap();
            assert_eq!(block.next(), 1);
        }
    }

    #[test]
    fn rejects_mismatched_graph_or_table_sizes() {
        let dir = TestPack::new("qwen3vl-bad");
        let shape = BlockShape::qwen3_vl_2b(8, 128, 128);
        let (paths, graphs) = build_fixture(&dir.0, shape, true);
        let plan = SessionPlan::open(&paths).unwrap();
        let layout = BlockLayout::plan(&plan, shape, graphs).unwrap();

        let bad_tables = BlockTables {
            embed_table: &[0u8; 64],
            q_norm: &vec![0u8; 4 * shape.head_dim],
            k_norm: &vec![0u8; 4 * shape.head_dim],
            rotary_table: &vec![0u8; 4 * shape.limit * shape.head_dim],
            causal_masks: &vec![0u8; 4 * shape.limit * shape.capacity],
        };
        assert!(layout.arena(&bad_tables, None, None).is_err());

        // Swapping qk_norm with move_head fails validation.
        let bad_graphs = BlockGraphs { qk_norm: graphs.move_head, ..graphs };
        assert!(BlockLayout::plan(&plan, shape, bad_graphs).is_err());
    }
}
