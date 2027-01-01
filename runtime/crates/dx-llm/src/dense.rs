// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Decoder for Llama-style packs: SmolLM2 and Qwen3 (`qkv_scales.f32`), and "zoo" packs
//! (`zoo.txt`): Qwen2.5 with FP32 Q/K/V bias, Llama-3.2 and MiniCPM5 through their RoPE
//! tables, and LFM2.5 with causal depthwise ShortConv layers.
//!
//! Single-token graphs may fuse the FFN (`lXX_ffn2` for all layers, or per-layer `lXX_ffn`;
//! layers without `lXX_ffn` keep `mlp_in` and `mlp_out`, and `DENSE_NO_FUSED=1` ignores every
//! `lXX_ffn`), ShortConv, a full post-attention block through the next QKV, or chained hybrid
//! blocks (`chains.txt`).
//! With `head_scale.f32` in a Llama-style pack, the LM-head input gets per-token
//! normalisation (zoo packs always have it). `outlier_k.txt` + `down_wt.bf16` split the top
//! `k <= 16` down-projection outliers onto the host. Batched prefill has its own graph layout
//! (optionally using `balanced_prefill.f32`) and shares the KV cache, convolution rings and
//! LM head with decode, swapping banks when combined graphs exceed ~3.82 GiB or need more
//! slots than execution ABI 3 allows in fast mode.

mod prefill_lanes;

pub use self::prefill_lanes::PrefillInvocation;
use self::prefill_lanes::{LaneScratch, LaneSession, PairPreparation, PrefillLanes, PreparedLanes};
use crate::down_rotation::DownRot;
use crate::kernels::{
    attend, attend_bf16, attend_bf16_on, attend_on, bf16, f16, f32_to_bf16, normalize, rms, rms_fast, rms_in_place,
    rms_in_place_fast, rotate, scaled_absmax, swiglu, swiglu_lfm3,
};
use crate::multimodal::PromptPlan;
use crate::npu_attn::{Attn, Companion, NpuAttention};
use crate::pack::{Table16, floats, invalid, positive, words};
use crate::prefill::{
    PrefillSession, Rows, check_group_rows, check_projection2_encoding, check_projection2_rows, check_rows, each_row,
    prefill_fused_ffn_rms, prefill_project, prefill_project_encoded, prefill_project_fused, prefill_sharded,
    rounding_residual,
};
use crate::shortconv::{ChainSpec, ShortConv, load_chains};
use crate::spinkv::SpinKvPool;
use crate::{
    DeviceOptions, Engine, Error, KvDtype, Numerics, Result, RowSink, Timing, add_residual, flag,
    fused_ffn as run_fused_ffn, ms, scaled_input,
};
use dx_profiler::{GraphMeta, HostOpKind, Profiler};
use dx_rt::{Arena, ArenaCall, DType, Residency, Session, SessionMemory, SessionPlan, Submission, VlaRowInput};
use rayon::prelude::*;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Which decode body layout Step-A attaches to without rebuilding the existing body graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepAMode {
    /// Existing `l00_mega..l{L-1}_mega.dxnn` body with `embed`, `l00_norm_qkv`, and `stage_att`/`stage_att0`.
    Mega,
    /// Existing per-layer body (`lXX_{qkv,o,ffn2,ffn,mlp_in,mlp_out,shortconv}`) with on-NPU
    /// `embed`, `rmsnorm`, and `add_rmsnorm` rebound to `rmsnorm_table.bin`.
    Layers,
}

/// Offline footprint of Step-A NPU decode (device-resident 2-plane embedding table, on-NPU
/// norms/residuals/staging, and on-device greedy argmax head shards).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepAPlan {
    pub mode: StepAMode,
    pub graphs: usize,
    pub arena_bytes: u64,
    pub embed_table_bytes: u64,
    pub embed_stride: u64,
    pub has_logits_head: bool,
    pub has_stage_scale: bool,
    pub has_head_norm: bool,
    pub has_argmax_reduce: bool,
    pub device_bytes: u64,
}

const STEP_A_ARGMAX_CHANNELS: usize = 64;
const STEP_A_ARGMAX_VAL_LANE: usize = 0;
const STEP_A_ARGMAX_IDX_LANE: usize = 16;
const STEP_A_ARGMAX_LOCAL_IDX_LANE: usize = 32;

fn step_a_embed_stride(width: usize) -> u64 {
    (2 * width + 64) as u64
}

/// Decode a validated `(best_shard, best_local_idx)` pair returned by `argmax_reduce.dxnn` into a
/// global vocabulary index (integer index decoding only; no host float comparisons).
fn decode_argmax_reduce(shard_f: f32, local_f: f32, shards: usize, shard_size: usize, vocab: usize) -> Result<usize> {
    if !shard_f.is_finite() || shard_f < 0.0 || shard_f.fract() != 0.0 {
        return Err(Error::runtime(format!("argmax_reduce returned non-integer shard index {shard_f}")));
    }
    if !local_f.is_finite() || local_f < 0.0 || local_f.fract() != 0.0 {
        return Err(Error::runtime(format!("argmax_reduce returned non-integer local index {local_f}")));
    }
    let shard = shard_f as usize;
    let local = local_f as usize;
    if shard >= shards {
        return Err(Error::runtime(format!("argmax_reduce returned out-of-range shard {shard} (shards={shards})")));
    }
    let off = shard * shard_size;
    if off >= vocab {
        return Err(Error::range(format!("argmax_reduce shard {shard} starts past vocab {vocab}")));
    }
    let n = shard_size.min(vocab - off);
    if local >= n {
        return Err(Error::runtime(format!(
            "argmax_reduce returned out-of-range local index {local} for shard {shard} (len {n})"
        )));
    }
    Ok(off + local)
}

/// Reduce per-shard `(max_val, local_idx)` pairs from `headXX_argmax.dxnn` into a global token id
/// with strict lower-index tie breaking.
fn reduce_argmax_shards(pairs: &[(f32, f32)], shard_size: usize, vocab: usize) -> Result<usize> {
    if pairs.is_empty() || shard_size == 0 || vocab == 0 {
        return Err(Error::invalid("empty argmax shard list"));
    }
    let (mut best_idx, mut best_val) = (0usize, f32::NEG_INFINITY);
    for (s, &(val, idx_f)) in pairs.iter().enumerate() {
        let off = s * shard_size;
        if off >= vocab {
            return Err(Error::range(format!("argmax shard {s} starts past vocab {vocab}")));
        }
        let n = shard_size.min(vocab - off);
        if !idx_f.is_finite() || idx_f < 0.0 || idx_f.fract() != 0.0 {
            return Err(Error::runtime(format!("head{s:02}_argmax returned non-integer index {idx_f}")));
        }
        let local_idx = idx_f as usize;
        if local_idx >= n {
            return Err(Error::runtime(format!(
                "head{s:02}_argmax returned out-of-range index {local_idx} (shard len {n})"
            )));
        }
        if s == 0 && val.is_nan() {
            return Ok(0);
        }
        if s == 0 || best_val < val {
            best_val = val;
            best_idx = off + local_idx;
        }
    }
    Ok(best_idx)
}

#[derive(Debug)]
enum StepAPrepMode {
    Mega {
        stage_in_off: u64,
        att0_off: u64,
        o_scales_file: Option<(u64, PathBuf)>,
    },
    Layers {
        rmsnorm_table_off: u64,
        rmsnorm_table: PathBuf,
    },
}

#[derive(Debug)]
struct StepAPrep {
    mode: StepAPrepMode,
    extra_paths: Vec<PathBuf>,
    embed_table: PathBuf,
    embed_table_bytes: u64,
    embed_stride: u64,
    arena_bytes: u64,
    h0_off: u64,
    embed_in_off: u64,
    has_logits_head: bool,
    head_norm_rel: Option<usize>,
    argmax_reduce_rel: Option<usize>,
}

impl StepAPrep {
    fn plan_mode(&self) -> StepAMode {
        match self.mode {
            StepAPrepMode::Mega { .. } => StepAMode::Mega,
            StepAPrepMode::Layers { .. } => StepAMode::Layers,
        }
    }

    fn has_stage_scale(&self) -> bool {
        matches!(self.mode, StepAPrepMode::Mega { o_scales_file: Some(_), .. })
    }

    fn arena(&self) -> Arena {
        let mut files = vec![(0, self.embed_table.clone())];
        match &self.mode {
            StepAPrepMode::Mega { o_scales_file: Some((off, path)), .. } => files.push((*off, path.clone())),
            StepAPrepMode::Mega { o_scales_file: None, .. } => {}
            StepAPrepMode::Layers { rmsnorm_table_off, rmsnorm_table } => {
                files.push((*rmsnorm_table_off, rmsnorm_table.clone()));
            }
        }
        Arena { bytes: self.arena_bytes, tables: Vec::new(), files }
    }

    fn state(&self, base_graph: usize, l00_mega_graph: usize, max_io_bytes: usize) -> StepAState {
        let mode = match &self.mode {
            StepAPrepMode::Mega { stage_in_off, att0_off, o_scales_file } => StepARunMode::Mega {
                l00_norm_qkv_graph: base_graph + 1,
                stage_att_graph: base_graph + 2,
                l00_mega_graph,
                stage_in_off: *stage_in_off,
                att0_off: *att0_off,
                o_scales_off: o_scales_file.as_ref().map(|(off, _)| *off),
            },
            StepAPrepMode::Layers { rmsnorm_table_off, .. } => StepARunMode::Layers {
                rmsnorm_graph: base_graph + 1,
                add_rmsnorm_graph: base_graph + 2,
                rmsnorm_table_off: *rmsnorm_table_off,
            },
        };
        StepAState {
            mode,
            embed_graph: base_graph,
            argmax_head_offset: base_graph + 3,
            head_norm_graph: self.head_norm_rel.map(|rel| base_graph + rel),
            argmax_reduce_graph: self.argmax_reduce_rel.map(|rel| base_graph + rel),
            has_logits_head: self.has_logits_head,
            embed_stride: self.embed_stride,
            h0_off: self.h0_off,
            embed_in_off: self.embed_in_off,
            io_bytes: vec![0u8; max_io_bytes],
            io_out_bytes: vec![0u8; max_io_bytes],
        }
    }
}

#[derive(Debug)]
enum StepARunMode {
    Mega {
        l00_norm_qkv_graph: usize,
        stage_att_graph: usize,
        l00_mega_graph: usize,
        stage_in_off: u64,
        att0_off: u64,
        o_scales_off: Option<u64>,
    },
    Layers {
        rmsnorm_graph: usize,
        add_rmsnorm_graph: usize,
        rmsnorm_table_off: u64,
    },
}

#[derive(Debug)]
struct StepAState {
    mode: StepARunMode,
    embed_graph: usize,
    argmax_head_offset: usize,
    head_norm_graph: Option<usize>,
    argmax_reduce_graph: Option<usize>,
    has_logits_head: bool,
    embed_stride: u64,
    h0_off: u64,
    embed_in_off: u64,
    io_bytes: Vec<u8>,
    io_out_bytes: Vec<u8>,
}

fn step_a_prepare(
    d: &Dimensions,
    decode: &DecodePlan,
    pack: &Path,
    graphs: &Path,
    has_logits_head: bool,
) -> Result<StepAPrep> {
    if d.layers == 0 || decode.split_mega || decode.hybrid_mega || !decode.chains.is_empty() || decode.fused_head {
        return Err(Error::invalid(
            "--npu-step-a requires dense mega (l00_mega..lXX_mega.dxnn) or per-layer (lXX_qkv/o/ffn/shortconv) decode graphs",
        ));
    }
    if decode.mega && d.conv_layers() != 0 {
        return Err(Error::invalid("--npu-step-a mega mode requires attention-only layers"));
    }
    if decode.mega && flag("DX_MEGA_HOST_BIAS") {
        return Err(Error::invalid(
            "DX_MEGA_HOST_BIAS=1 is not supported with --npu-step-a (layer-0 QKV bias must be baked into l00_norm_qkv.dxnn)",
        ));
    }
    let w = d.width;
    let w_bytes = (4 * w) as u64;
    let stride = step_a_embed_stride(w);
    let table_path = graphs.join("embed_table.bin");
    let expected_table = (d.vocab as u64)
        .checked_mul(stride)
        .ok_or_else(|| Error::invalid("embedding table byte size overflow"))?;
    let table_meta = std::fs::metadata(&table_path)
        .map_err(|_| Error::invalid(format!("missing Step-A embedding table {}", table_path.display())))?;
    if table_meta.len() != expected_table {
        return Err(Error::invalid(format!(
            "{} has {} bytes, expected {expected_table} ({} x {stride})",
            table_path.display(),
            table_meta.len(),
            d.vocab
        )));
    }

    let embed_path = graphs.join("embed.dxnn");
    if !embed_path.is_file() {
        return Err(Error::invalid(format!("missing Step-A graph {}", embed_path.display())));
    }
    let embed_m = dx_rt::inspect(&embed_path)?;
    if u64::from(embed_m.weight.size) != stride {
        return Err(Error::invalid(format!(
            "embed.dxnn WEIGHT size {} != expected stride {stride}",
            embed_m.weight.size
        )));
    }
    if embed_m.output_bytes != (4 * w) as u32 {
        return Err(Error::invalid(format!(
            "embed.dxnn output_bytes {} != {}",
            embed_m.output_bytes,
            4 * w
        )));
    }
    if embed_m.input_bytes == 0 || !embed_m.input_bytes.is_multiple_of(64) {
        return Err(Error::invalid(format!(
            "embed.dxnn input_bytes {} must be positive and 64-aligned",
            embed_m.input_bytes
        )));
    }

    let shards = d.head_shards();
    let mut argmax_paths = Vec::with_capacity(shards);
    for s in 0..shards {
        let p = graphs.join(format!("head{s:02}_argmax.dxnn"));
        if !p.is_file() {
            return Err(Error::invalid(format!("missing Step-A graph {}", p.display())));
        }
        let hm = dx_rt::inspect(&p)?;
        if hm.input_bytes != (4 * w) as u32 || hm.output_bytes != (4 * STEP_A_ARGMAX_CHANNELS) as u32 {
            return Err(Error::invalid(format!(
                "head{s:02}_argmax.dxnn I/O ({}, {}) != ({}, {})",
                hm.input_bytes,
                hm.output_bytes,
                4 * w,
                4 * STEP_A_ARGMAX_CHANNELS
            )));
        }
        argmax_paths.push(p);
    }

    let mut extra_paths = Vec::with_capacity(5 + shards);
    extra_paths.push(embed_path);

    let (mode, h0_off, embed_in_off, arena_bytes) = if decode.mega {
        let q = d.query_width();
        let qkv = d.qkv_width();
        let q_bytes = (4 * q) as u32;
        if u64::from(embed_m.input_bytes) > u64::from(q_bytes) {
            return Err(Error::invalid(format!(
                "embed.dxnn input_bytes {} exceeds {q_bytes}",
                embed_m.input_bytes
            )));
        }
        let l00_norm_qkv_path = graphs.join("l00_norm_qkv.dxnn");
        let l00_mega_path = graphs.join("l00_mega.dxnn");
        for p in [&l00_norm_qkv_path, &l00_mega_path] {
            if !p.is_file() {
                return Err(Error::invalid(format!("missing Step-A graph {}", p.display())));
            }
        }
        let l00_nq_m = dx_rt::inspect(&l00_norm_qkv_path)?;
        if l00_nq_m.input_bytes != (4 * w) as u32 || l00_nq_m.output_bytes != (4 * qkv) as u32 {
            return Err(Error::invalid(format!(
                "l00_norm_qkv.dxnn I/O ({}, {}) != ({}, {})",
                l00_nq_m.input_bytes,
                l00_nq_m.output_bytes,
                4 * w,
                4 * qkv
            )));
        }

        let pack_o_scales = pack.join("mega_o_scales.f32");
        let has_o_scales = pack_o_scales.is_file();
        let (stage_path, o_scales_file, stage_in_off) = if has_o_scales {
            let sp = graphs.join("stage_att.dxnn");
            if !sp.is_file() {
                return Err(Error::invalid(format!(
                    "pack has mega_o_scales.f32; missing Step-A scale graph {}",
                    sp.display()
                )));
            }
            let table_in_graphs = graphs.join("mega_o_scales_table.bin");
            let o_table = if table_in_graphs.is_file() { table_in_graphs } else { pack_o_scales };
            let expected_o = ((d.layers - d.conv_layers()) as u64)
                .checked_mul(u64::from(q_bytes))
                .ok_or_else(|| Error::invalid("mega_o_scales table byte size overflow"))?;
            let o_meta = std::fs::metadata(&o_table)
                .map_err(|_| Error::invalid(format!("missing {}", o_table.display())))?;
            if o_meta.len() != expected_o {
                return Err(Error::invalid(format!(
                    "{} has {} bytes, expected {expected_o}",
                    o_table.display(),
                    o_meta.len()
                )));
            }
            let sm = dx_rt::inspect(&sp)?;
            if sm.input_bytes != q_bytes
                || sm.output_bytes != q_bytes
                || sm.output_arena != q_bytes
                || sm.weight.size != q_bytes
            {
                return Err(Error::invalid(format!(
                    "stage_att.dxnn I/O/arena/weight ({}, {}, {}, {}) must all equal {q_bytes}",
                    sm.input_bytes, sm.output_bytes, sm.output_arena, sm.weight.size
                )));
            }
            let o_off = expected_table;
            (sp, Some((o_off, o_table)), o_off + expected_o)
        } else {
            let sp0 = graphs.join("stage_att0.dxnn");
            let sp = if sp0.is_file() { sp0 } else { graphs.join("stage_att.dxnn") };
            if !sp.is_file() {
                return Err(Error::invalid(format!("missing Step-A graph {}", sp.display())));
            }
            let sm = dx_rt::inspect(&sp)?;
            if sm.input_bytes != q_bytes || sm.output_bytes != q_bytes || sm.output_arena != q_bytes {
                return Err(Error::invalid(format!(
                    "{} I/O/arena ({}, {}, {}) must all equal {q_bytes}",
                    sp.display(),
                    sm.input_bytes,
                    sm.output_bytes,
                    sm.output_arena
                )));
            }
            (sp, None, expected_table)
        };

        let l00_mega_m = dx_rt::inspect(&l00_mega_path)?;
        // Arena layout (Mega):
        //   [0 .. expected_table): embed_table.bin (V * stride, 64-byte aligned)
        //   [expected_table .. stage_in_off): optional mega_o_scales_table.bin (L * 4 * Q)
        //   [stage_in_off .. att0_off): stage_att upload slot (4 * Q bytes)
        //   [att0_off .. h0_off): att_0 slot (4 * Q bytes); embed's unread dummy input sits at h0_off - embed.input_bytes
        //   [h0_off .. h0_off + 4 * D): h0 written by embed, read in place by l00_norm_qkv and l00_mega
        //   [h0_off + 4 * D .. arena_bytes): shared scratch tail
        let att0_off = stage_in_off + u64::from(q_bytes);
        let h0_off = att0_off + u64::from(q_bytes);
        let embed_in_off = h0_off - u64::from(embed_m.input_bytes);
        let tail = u64::from(embed_m.output_arena)
            .saturating_sub(w_bytes)
            .max(u64::from(l00_nq_m.output_arena))
            .max(u64::from(l00_mega_m.output_arena));
        let arena_bytes = (h0_off + w_bytes + tail).next_multiple_of(dx_uapi::PAGE);

        extra_paths.push(l00_norm_qkv_path);
        extra_paths.push(stage_path);
        (StepAPrepMode::Mega { stage_in_off, att0_off, o_scales_file }, h0_off, embed_in_off, arena_bytes)
    } else {
        let rmsnorm_path = graphs.join("rmsnorm.dxnn");
        let add_rmsnorm_path = graphs.join("add_rmsnorm.dxnn");
        let rmsnorm_table = graphs.join("rmsnorm_table.bin");
        for p in [&rmsnorm_path, &add_rmsnorm_path, &rmsnorm_table] {
            if !p.is_file() {
                return Err(Error::invalid(format!("missing Step-A per-layer file {}", p.display())));
            }
        }
        let expected_norms = ((2 * d.layers + 1) as u64)
            .checked_mul(w_bytes)
            .ok_or_else(|| Error::invalid("rmsnorm_table.bin byte size overflow"))?;
        let norm_meta = std::fs::metadata(&rmsnorm_table)
            .map_err(|_| Error::invalid(format!("missing {}", rmsnorm_table.display())))?;
        if norm_meta.len() != expected_norms {
            return Err(Error::invalid(format!(
                "{} has {} bytes, expected {expected_norms} ({} x {w_bytes})",
                rmsnorm_table.display(),
                norm_meta.len(),
                2 * d.layers + 1
            )));
        }
        let rms_m = dx_rt::inspect(&rmsnorm_path)?;
        if rms_m.input_bytes != w_bytes as u32
            || rms_m.output_bytes != w_bytes as u32
            || rms_m.weight.size != w_bytes as u32
        {
            return Err(Error::invalid(format!(
                "rmsnorm.dxnn I/O/weight ({}, {}, {}) must all equal {w_bytes}",
                rms_m.input_bytes, rms_m.output_bytes, rms_m.weight.size
            )));
        }
        let add_m = dx_rt::inspect(&add_rmsnorm_path)?;
        if add_m.input_bytes != (2 * w_bytes) as u32
            || add_m.output_bytes != (2 * w_bytes) as u32
            || add_m.weight.size != w_bytes as u32
        {
            return Err(Error::invalid(format!(
                "add_rmsnorm.dxnn I/O/weight ({}, {}, {}) != ({}, {}, {w_bytes})",
                add_m.input_bytes,
                add_m.output_bytes,
                add_m.weight.size,
                2 * w_bytes,
                2 * w_bytes
            )));
        }
        // Arena layout (Layers):
        //   [0 .. expected_table): embed_table.bin
        //   [rmsnorm_table_off .. embed_in_off): rmsnorm_table.bin ((2*L + 1) * 4 * D)
        //   [embed_in_off .. h0_off): embed dummy input (embed.input_bytes)
        //   [h0_off .. arena_bytes): embed h0 / rmsnorm input / add_rmsnorm [h | delta] + scratch tail
        let rmsnorm_table_off = expected_table;
        let embed_in_off = rmsnorm_table_off + expected_norms;
        let h0_off = embed_in_off + u64::from(embed_m.input_bytes);
        let tail = u64::from(embed_m.output_arena)
            .max(w_bytes + u64::from(rms_m.output_arena))
            .max(2 * w_bytes + u64::from(add_m.output_arena));
        let arena_bytes = (h0_off + tail).next_multiple_of(dx_uapi::PAGE);

        extra_paths.push(rmsnorm_path);
        extra_paths.push(add_rmsnorm_path);
        (StepAPrepMode::Layers { rmsnorm_table_off, rmsnorm_table }, h0_off, embed_in_off, arena_bytes)
    };

    extra_paths.extend(argmax_paths);

    let head_norm_path = graphs.join("head_norm.dxnn");
    let head_norm_rel = if (d.zoo || pack.join("head_scale.f32").is_file()) && head_norm_path.is_file() {
        let hnm = dx_rt::inspect(&head_norm_path)?;
        if hnm.input_bytes != w_bytes as u32 || hnm.output_bytes != w_bytes as u32 {
            return Err(Error::invalid(format!(
                "head_norm.dxnn I/O ({}, {}) != ({w_bytes}, {w_bytes})",
                hnm.input_bytes, hnm.output_bytes
            )));
        }
        let rel = extra_paths.len();
        extra_paths.push(head_norm_path);
        Some(rel)
    } else {
        None
    };

    let argmax_reduce_path = graphs.join("argmax_reduce.dxnn");
    let argmax_reduce_rel = if argmax_reduce_path.is_file() {
        let arm = dx_rt::inspect(&argmax_reduce_path)?;
        let p = shards.next_multiple_of(STEP_A_ARGMAX_CHANNELS);
        let expected_in = (8 * p) as u32;
        let expected_out = (4 * STEP_A_ARGMAX_CHANNELS) as u32;
        if arm.input_bytes != expected_in || arm.output_bytes != expected_out {
            return Err(Error::invalid(format!(
                "argmax_reduce.dxnn I/O ({}, {}) != ({expected_in}, {expected_out})",
                arm.input_bytes, arm.output_bytes
            )));
        }
        let rel = extra_paths.len();
        extra_paths.push(argmax_reduce_path);
        Some(rel)
    } else {
        None
    };

    Ok(StepAPrep {
        mode,
        extra_paths,
        embed_table: table_path,
        embed_table_bytes: expected_table,
        embed_stride: stride,
        arena_bytes,
        h0_off,
        embed_in_off,
        has_logits_head,
        head_norm_rel,
        argmax_reduce_rel,
    })
}

/// Offline footprint of host-light decode with NPU attention.
#[derive(Clone, Copy, Debug)]
pub struct NpuAttnPlan {
    pub graphs: usize,
    pub projection_graphs: usize,
    /// Arena calls per token for attention, KV writes and staging.
    pub attention_calls: usize,
    pub group: usize,
    pub capacity: usize,
    pub arena_bytes: u64,
    pub kv_bytes: u64,
    pub device_bytes: u64,
}

fn npu_companion(d: &Dimensions, decode: &DecodePlan, pack: &Path, aux: &Path, mode: Attn) -> Result<Companion> {
    if decode.mega || decode.hybrid_mega || !decode.chains.is_empty() || decode.fused_head || d.conv_layers() != 0 {
        return Err(Error::invalid("NPU attention needs per-layer QKV, O and MLP graphs"));
    }
    Companion::open(aux, pack, d, mode)
}

/// Contents of `dims.txt` (and `zoo.txt`).
#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub layers: usize,
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub shard: usize,
    pub rotary_rows: usize,
    pub context: usize,
    pub qk_norm: bool,
    pub epsilon: f32,
    pub theta: f32,
    pub eos: Vec<u32>,
    /// Per layer: ShortConv instead of attention.
    pub convolution: Vec<bool>,
    pub filter: usize,
    pub zoo: bool,
}

const SMOL: [i64; 8] = [30, 576, 1536, 9, 3, 64, 49152, 0];
const QWEN: [i64; 8] = [28, 1024, 3072, 16, 8, 128, 151936, 1];
/// Longest context of a zoo pack whose RoPE table is shorter.
const ZOO_CONTEXT: i64 = 4096;
/// Upper bound on zoo pack RoPE table rows (prevents `usize` overflow in table/cache sizing).
const MAX_ZOO_ROTARY_ROWS: i64 = 1_048_576;

impl Dimensions {
    pub fn load(pack: &Path, context: usize) -> Result<Self> {
        let file = pack.join("dims.txt");
        let zoo_file = pack.join("zoo.txt");
        let zoo = zoo_file.exists();
        let w = words(&file)?;
        let bad = || invalid(&file);
        let int = |i: usize| -> Result<i64> { w.get(i).and_then(|s| s.parse::<i64>().ok()).ok_or_else(bad) };
        let shape = [int(0)?, int(1)?, int(2)?, int(3)?, int(4)?, int(5)?, int(6)?, int(9)?];
        let shard = int(7)?;
        let rotary_rows = int(8)?;
        let epsilon: f32 = w.get(10).and_then(|s| s.parse().ok()).ok_or_else(bad)?;
        let n_eos = int(11)?;
        let [layers, width, ffn, heads, kv_heads, head_dim, vocab, qnorm] = shape;
        let is_smol = shape == SMOL;
        if (!zoo && !is_smol && shape != QWEN) || !(1..=8).contains(&n_eos) || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(bad());
        }
        // Positions past a zoo pack's RoPE table continue its frequencies (see `rotary_table`).
        let max_context = if zoo {
            rotary_rows.min(MAX_ZOO_ROTARY_ROWS).max(ZOO_CONTEXT)
        } else if is_smol {
            8192
        } else {
            40960
        };
        let context = context as i64;
        if context < 1 || context > max_context || rotary_rows < 1 || rotary_rows > max_context {
            return Err(Error::invalid("context or RoPE table exceeds model limits"));
        }
        if !(1..=128).contains(&layers)
            || !(1..=8192).contains(&width)
            || !(1..=32768).contains(&ffn)
            || !(1..=64).contains(&heads)
            || kv_heads < 1
            || heads % kv_heads != 0
            || !(2..=256).contains(&head_dim)
            || head_dim % 2 != 0
            || !(1..=262_144).contains(&vocab)
            || !(1..=65472).contains(&shard)
            || !(0..=1).contains(&qnorm)
        {
            return Err(bad());
        }
        let mut eos = Vec::new();
        for i in 0..n_eos as usize {
            let id = int(12 + i)?;
            if id < 0 || id >= vocab {
                return Err(bad());
            }
            eos.push(id as u32);
        }
        if w.len() != 12 + n_eos as usize {
            return Err(bad());
        }
        let mut convolution = vec![false; layers as usize];
        let mut filter = 0;
        if zoo {
            let z = words(&zoo_file)?;
            let zbad = || invalid(&zoo_file);
            filter = z.first().and_then(|s| s.parse::<i64>().ok()).filter(|f| (0..=8).contains(f)).ok_or_else(zbad)?
                as usize;
            if z.len() != 1 + convolution.len() {
                return Err(zbad());
            }
            for (kind, s) in convolution.iter_mut().zip(&z[1..]) {
                match s.parse::<i64>() {
                    Ok(0) => *kind = false,
                    Ok(1) if filter > 0 => *kind = true,
                    _ => return Err(zbad()),
                }
            }
        }
        Ok(Self {
            layers: layers as usize,
            width: width as usize,
            ffn: ffn as usize,
            heads: heads as usize,
            kv_heads: kv_heads as usize,
            head_dim: head_dim as usize,
            vocab: vocab as usize,
            shard: shard as usize,
            rotary_rows: rotary_rows as usize,
            context: context as usize,
            qk_norm: qnorm != 0,
            epsilon,
            theta: if is_smol { 100_000.0 } else { 1_000_000.0 },
            eos,
            convolution,
            filter,
            zoo,
        })
    }

    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn qkv_width(&self) -> usize {
        self.query_width() + 2 * self.kv_width()
    }

    pub fn operator_in(&self, layer: usize) -> usize {
        if self.convolution[layer] { 3 * self.width } else { self.qkv_width() }
    }

    pub fn operator_out(&self, layer: usize) -> usize {
        if self.convolution[layer] { self.width } else { self.query_width() }
    }

    pub fn norms_per_layer(&self, layer: usize) -> usize {
        2 * self.width + if self.qk_norm && !self.convolution[layer] { 2 * self.head_dim } else { 0 }
    }

    pub fn scales_per_layer(&self, layer: usize, ffn2: bool) -> usize {
        if ffn2 {
            // qkv (width + op_in), o (op_out + width), ffn2 (width + width)
            4 * self.width + self.operator_in(layer) + self.operator_out(layer)
        } else {
            4 * self.width + self.operator_in(layer) + self.operator_out(layer) + 3 * self.ffn
        }
    }

    pub fn conv_layers(&self) -> usize {
        self.convolution.iter().filter(|&&c| c).count()
    }

    pub fn norm_count(&self) -> usize {
        (2 * self.layers + 1) * self.width
            + if self.qk_norm { 2 * self.head_dim * (self.layers - self.conv_layers()) } else { 0 }
    }

    pub fn scale_count(&self, ffn2: bool) -> usize {
        (0..self.layers).map(|i| self.scales_per_layer(i, ffn2)).sum()
    }

    pub fn head_shards(&self) -> usize {
        self.vocab.div_ceil(self.shard)
    }
}

pub const GRAPHS_PER_LAYER: usize = 4;
/// The projections of a layer, in session order.
const KINDS: [&str; GRAPHS_PER_LAYER] = ["qkv", "o", "mlp_in", "mlp_out"];
/// Device bytes up to which the decode and prefill graphs stay resident together (about 3.82 GiB).
const CO_RESIDENT_LIMIT: u64 = 4_100_000_000;

fn body_kinds(ffn2: bool) -> &'static [&'static str] {
    if ffn2 { &["qkv", "o", "ffn2"] } else { &["qkv", "o", "mlp_in", "mlp_out"] }
}

/// Contiguous sharded graph files `l{layer:02}_{kind}_s{0..K}.dxnn` when `s0` and `s1` exist.
fn sharded_files(folder: &Path, layer: usize, kind: &str) -> Vec<PathBuf> {
    let s0 = folder.join(format!("l{layer:02}_{kind}_s0.dxnn"));
    let s1 = folder.join(format!("l{layer:02}_{kind}_s1.dxnn"));
    if !s0.is_file() || !s1.is_file() {
        return Vec::new();
    }
    let mut out = vec![s0, s1];
    for s in 2..dx_uapi::MAX_OPS {
        let p = folder.join(format!("l{layer:02}_{kind}_s{s}.dxnn"));
        if p.is_file() {
            out.push(p);
        } else {
            break;
        }
    }
    out
}

fn has_ffn2_graphs(folder: &Path) -> bool {
    folder.join("l00_ffn2.dxnn").is_file()
        || (folder.join("l00_ffn2_s0.dxnn").is_file() && folder.join("l00_ffn2_s1.dxnn").is_file())
}

/// Whether `folder` holds fused feed-forward graphs (`l00_ffn2.dxnn`, `l00_ffn2_s*.dxnn`, or `l00_ffn.dxnn`).
pub fn fused_ffn_graphs(folder: &Path) -> bool {
    has_ffn2_graphs(folder) || (folder.join("l00_ffn.dxnn").is_file() && std::env::var_os("DENSE_NO_FUSED").is_none())
}

/// Per layer, whether its feed-forward block runs as one fused graph: `l00_ffn2[_s0].dxnn` is
/// present, or `lXX_ffn.dxnn` is in `folder` and `DENSE_NO_FUSED` is not set.
pub fn fused_layers(folder: &Path, d: &Dimensions) -> Vec<bool> {
    if has_ffn2_graphs(folder) {
        return vec![true; d.layers];
    }
    let enabled = std::env::var_os("DENSE_NO_FUSED").is_none();
    (0..d.layers).map(|layer| enabled && folder.join(format!("l{layer:02}_ffn.dxnn")).is_file()).collect()
}

/// Whether `folder` holds fused feed-forward graphs that the decoder will use (for any layer).
pub fn fused_ffn(folder: &Path, d: &Dimensions) -> bool {
    fused_layers(folder, d).iter().any(|&f| f)
}

/// Whether `mega_path` ends at `h2` (`--no-final-norm`, outputting `d.width` floats instead of
/// `d.qkv_width() + d.width`) and therefore needs a standalone `l{i+1}_qkv.dxnn` graph.
/// Distinguishes DeepStack-boundary mega graphs from full fused mega graphs in packs that also ship
/// standalone `l{i+1}_qkv.dxnn` files for `--prefill` or `DX_NO_MEGA=1`.
fn mega_needs_standalone_next_qkv(mega_path: &Path, d: &Dimensions) -> bool {
    let Ok(model) = dxnn::inspect(mega_path) else {
        return false;
    };
    let out_elems: usize = model.outputs.iter().map(dxnn::Tensor::elements).sum();
    out_elems > 0 && out_elems < d.width + d.qkv_width()
}

#[derive(Clone, Copy, Debug)]
struct LayerGraphs {
    first: usize,
    shortconv: bool,
    fused_ffn: bool,
    qkv_shards: usize,
    o_shards: usize,
    ffn_shards: usize,
    /// Optional standalone `l{i+1}_qkv.dxnn` graph when `l{i}_mega` ends at `h2` (`--no-final-norm`),
    /// allowing host-side DeepStack residual injection between layers `i` and `i + 1`.
    next_qkv: Option<usize>,
}

#[derive(Debug, Default)]
struct DecodePlan {
    paths: Vec<PathBuf>,
    layers: Vec<LayerGraphs>,
    groups: Vec<(usize, usize)>,
    chains: Vec<ChainSpec>,
    head_paths: Vec<PathBuf>,
    head_offset: usize,
    fused_head: bool,
    mega: bool,
    split_mega: bool,
    hybrid_mega: bool,
    ffn2: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadMode {
    None,
    Logits,
    Argmax,
}

impl DecodePlan {
    fn packed_groups(&self) -> Vec<(usize, usize)> {
        self.layers
            .iter()
            .filter(|layer| layer.ffn_shards == 3)
            .map(|layer| {
                let operators = if layer.shortconv { 1 } else { layer.qkv_shards + layer.o_shards };
                (layer.first + operators, 3)
            })
            .collect()
    }

    fn detect(folder: &Path, d: &Dimensions) -> Self {
        Self::build(folder, d, !flag("DX_NO_MEGA"), !flag("DX_NO_SHORTCONV"))
    }

    /// Step-A layout: attaches to either existing mega blocks (`l00_mega..l{L-1}_mega.dxnn`) or
    /// existing per-layer decode graphs (`lXX_{qkv,o,ffn2,ffn,mlp_in,mlp_out,shortconv}`).
    /// Full-logits `head00..head{S-1}.dxnn` shards are loaded only when `load_logits_head` is true
    /// and all shards exist on disk (skipping them saves ~350-615 MB during greedy decode).
    fn detect_step_a(folder: &Path, d: &Dimensions, load_logits_head: bool) -> Result<(Self, bool)> {
        if d.layers == 0 {
            return Err(Error::invalid("--npu-step-a requires at least one layer"));
        }
        let is_mega = !flag("DX_NO_MEGA")
            && d.conv_layers() == 0
            && folder.join("l00_mega.dxnn").is_file()
            && !folder.join("l00_mega_a.dxnn").is_file();
        if is_mega {
            let mut paths = Vec::with_capacity(d.layers + d.head_shards());
            let mut layers = Vec::with_capacity(d.layers);
            for i in 0..d.layers {
                let p = folder.join(format!("l{i:02}_mega.dxnn"));
                if !p.is_file() {
                    return Err(Error::invalid(format!("missing Step-A mega graph {}", p.display())));
                }
                layers.push(LayerGraphs {
                    first: paths.len(),
                    shortconv: false,
                    fused_ffn: true,
                    qkv_shards: 1,
                    o_shards: 1,
                    ffn_shards: 1,
                    next_qkv: None,
                });
                paths.push(p);
            }
            let head_paths: Vec<PathBuf> =
                (0..d.head_shards()).map(|s| folder.join(format!("head{s:02}.dxnn"))).collect();
            let has_logits_head = load_logits_head && !head_paths.is_empty() && head_paths.iter().all(|p| p.is_file());
            let head_offset = if has_logits_head {
                let off = paths.len();
                paths.extend(head_paths.iter().cloned());
                off
            } else {
                usize::MAX
            };
            return Ok((
                Self {
                    paths,
                    layers,
                    groups: Vec::new(),
                    chains: Vec::new(),
                    head_paths,
                    head_offset,
                    fused_head: false,
                    mega: true,
                    split_mega: false,
                    hybrid_mega: false,
                    ffn2: true,
                },
                has_logits_head,
            ));
        }

        let mut decode = Self::build(folder, d, false, !flag("DX_NO_SHORTCONV"));
        decode.check_shards(folder)?;
        decode.paths.truncate(decode.head_offset);
        if let Some(missing) = decode.paths.iter().find(|p| !p.is_file()) {
            return Err(Error::invalid(format!("missing Step-A decode graph {}", missing.display())));
        }
        let has_logits_head =
            load_logits_head && !decode.head_paths.is_empty() && decode.head_paths.iter().all(|p| p.is_file());
        decode.head_offset = if has_logits_head {
            let off = decode.paths.len();
            decode.paths.extend(decode.head_paths.iter().cloned());
            off
        } else {
            usize::MAX
        };
        Ok((decode, has_logits_head))
    }

    fn build(folder: &Path, d: &Dimensions, allow_mega: bool, allow_shortconv: bool) -> Self {
        let chains = if allow_mega
            && !flag("DX_NO_CHAIN")
            && d.convolution.iter().any(|&c| c)
            && folder.join("chains.txt").is_file()
        {
            load_chains(folder).unwrap_or_default()
        } else {
            Vec::new()
        };
        let hybrid_mega = !chains.is_empty()
            || (allow_mega && d.convolution.iter().any(|&c| c) && folder.join("l00_conv_mega.dxnn").is_file());
        let split_mega = allow_mega
            && !d.convolution.iter().any(|&c| c)
            && folder.join("l00_mega_a.dxnn").is_file()
            && folder.join("l00_mega_b.dxnn").is_file();
        let mega =
            split_mega || (allow_mega && !d.convolution.iter().any(|&c| c) && folder.join("l00_mega.dxnn").is_file());
        let all_ffn2 = !mega && !hybrid_mega && has_ffn2_graphs(folder);
        let allow_fused_ffn = !mega && !hybrid_mega && !all_ffn2 && std::env::var_os("DENSE_NO_FUSED").is_none();
        let head_paths: Vec<PathBuf> = (0..d.head_shards()).map(|s| folder.join(format!("head{s:02}.dxnn"))).collect();
        let allow_fused_head = !flag("DX_NO_FUSED_HEAD");
        let mut paths = Vec::new();
        let mut layers = Vec::with_capacity(d.layers);
        let mut groups = Vec::new();
        if !chains.is_empty() {
            let fused_path = folder.join(format!("chain{:02}_head.dxnn", chains.len() - 1));
            let fused_head = allow_fused_head && fused_path.is_file();
            for (idx, ch) in chains.iter().enumerate() {
                if fused_head && idx + 1 == chains.len() {
                    paths.push(fused_path.clone());
                } else {
                    paths.push(ch.path.clone());
                }
            }
            for _ in 0..d.layers {
                layers.push(LayerGraphs {
                    first: 0,
                    shortconv: false,
                    fused_ffn: false,
                    qkv_shards: 1,
                    o_shards: 1,
                    ffn_shards: 1,
                    next_qkv: None,
                });
            }
            let head_offset = paths.len();
            if !fused_head {
                paths.extend(head_paths.iter().cloned());
            }
            return Self {
                paths,
                layers,
                groups,
                chains,
                head_paths,
                head_offset,
                fused_head,
                mega,
                split_mega,
                hybrid_mega,
                ffn2: false,
            };
        }
        if mega {
            paths.push(folder.join("l00_qkv.dxnn"));
        }
        let fused_mega_path =
            if d.layers > 0 { folder.join(format!("l{:02}_mega_head.dxnn", d.layers - 1)) } else { PathBuf::new() };
        let fused_head =
            allow_fused_head && mega && !split_mega && !hybrid_mega && d.layers > 0 && fused_mega_path.is_file();
        for (i, &conv) in d.convolution.iter().enumerate() {
            let file = |name: &str| folder.join(format!("l{i:02}_{name}.dxnn"));
            let shortconv = allow_shortconv && conv && file("shortconv").is_file();
            let ffn_kind = if all_ffn2 {
                Some("ffn2")
            } else if allow_fused_ffn && file("ffn").is_file() {
                Some("ffn")
            } else {
                None
            };
            let first = paths.len();
            let mut next_qkv = None;
            let mut qkv_shards = 1usize;
            let mut o_shards = 1usize;
            let mut ffn_shards = 1usize;
            if hybrid_mega {
                paths.push(file(if conv { "conv_mega" } else { "mega" }));
            } else if split_mega {
                paths.push(file("mega_a"));
                paths.push(file("mega_b"));
            } else if mega {
                if fused_head && i + 1 == d.layers {
                    paths.push(fused_mega_path.clone());
                } else {
                    let mega_path = file("mega");
                    let next_qkv_path = (i + 1 < d.layers)
                        .then(|| folder.join(format!("l{:02}_qkv.dxnn", i + 1)))
                        .filter(|p| p.is_file() && mega_needs_standalone_next_qkv(&mega_path, d));
                    paths.push(mega_path);
                    if let Some(p) = next_qkv_path {
                        next_qkv = Some(paths.len());
                        paths.push(p);
                    }
                }
            } else {
                if shortconv {
                    paths.push(file("shortconv"));
                } else {
                    let qkv_s = sharded_files(folder, i, "qkv");
                    if !qkv_s.is_empty() {
                        qkv_shards = qkv_s.len();
                        groups.push((paths.len(), qkv_shards));
                        paths.extend(qkv_s);
                    } else {
                        paths.push(file("qkv"));
                    }
                    let o_s = sharded_files(folder, i, "o");
                    if !o_s.is_empty() {
                        o_shards = o_s.len();
                        groups.push((paths.len(), o_shards));
                        paths.extend(o_s);
                    } else {
                        paths.push(file("o"));
                    }
                }
                if let Some(kind) = ffn_kind {
                    let ffn_s = if kind == "ffn2" { sharded_files(folder, i, "ffn2") } else { Vec::new() };
                    if !ffn_s.is_empty() {
                        ffn_shards = ffn_s.len();
                        groups.push((paths.len(), ffn_shards));
                        paths.extend(ffn_s);
                    } else {
                        paths.push(file(kind));
                    }
                } else {
                    paths.extend([file("mlp_in"), file("mlp_out")]);
                }
            }
            layers.push(LayerGraphs {
                first,
                shortconv,
                fused_ffn: ffn_kind.is_some(),
                qkv_shards,
                o_shards,
                ffn_shards,
                next_qkv,
            });
        }
        let ffn2 = d.layers > 0 && layers.iter().all(|l| l.fused_ffn);
        let head_offset = paths.len();
        if !fused_head {
            paths.extend(head_paths.iter().cloned());
        }
        Self { paths, layers, groups, chains, head_paths, head_offset, fused_head, mega, split_mega, hybrid_mega, ffn2 }
    }

    /// FFN2 partials all have the full width, so a missing part would only make their sum wrong. The
    /// numbers of a group must run from 0 without a gap, and all split FFN2 layers must have the same
    /// number of parts: that also shows a missing last file, unless every layer lacks it. Without `s0`
    /// or `s1` the plan falls back to a whole graph, so leftover parts are refused as well.
    fn check_shards(&self, folder: &Path) -> Result<()> {
        if self.mega || self.hybrid_mega || !self.chains.is_empty() {
            return Ok(());
        }
        const KINDS: [&str; 3] = ["qkv", "o", "ffn2"];
        let mut found = BTreeMap::<String, Vec<usize>>::new();
        let listing = folder.read_dir().and_then(|entries| entries.collect::<std::io::Result<Vec<_>>>());
        if let Ok(entries) = listing {
            for (stem, number, _) in entries.iter().filter_map(|entry| shard_file(entry, 'l')) {
                found.entry(stem).or_default().push(number);
            }
        } else {
            // The folder can't be listed, but its files may still open by name.
            for (i, kind) in (0..self.layers.len()).flat_map(|i| KINDS.map(|kind| (i, kind))) {
                let stem = format!("l{i:02}_{kind}");
                let numbers: Vec<_> =
                    (0..dx_uapi::MAX_OPS).filter(|s| folder.join(format!("{stem}_s{s}.dxnn")).is_file()).collect();
                found.insert(stem, numbers);
            }
        }
        let parts = self.layers.iter().map(|l| l.ffn_shards).max().unwrap_or(1);
        for (i, l) in self.layers.iter().enumerate() {
            for (kind, count) in KINDS.into_iter().zip([l.qkv_shards, l.o_shards, l.ffn_shards]) {
                if l.shortconv && kind != "ffn2" {
                    continue; // l{i}_shortconv.dxnn replaces both projections
                }
                let stem = format!("l{i:02}_{kind}");
                let numbers = found.entry(stem.clone()).or_default();
                if count < 2 && numbers.is_empty() {
                    continue;
                }
                numbers.sort_unstable();
                let expected = if kind == "ffn2" { count.max(parts) } else { count };
                if count < 2 || count != expected || !numbers.iter().copied().eq(0..count) {
                    let expected = expected.max(numbers.last().map_or(0, |s| s.saturating_add(1))).max(2);
                    let rule = if kind == "ffn2" { ", all layers need the same number of parts" } else { "" };
                    let names = |numbers: &mut dyn Iterator<Item = usize>| {
                        numbers.map(|s| format!("{stem}_s{s}.dxnn")).collect::<Vec<_>>().join(", ")
                    };
                    return Err(Error::invalid(format!(
                        "incomplete decode group in {}: found {}, missing {} (expected {expected} parts{rule}); compare the files with MANIFEST.json",
                        folder.display(),
                        names(&mut numbers.iter().copied()),
                        names(&mut (0..expected.min(dx_uapi::MAX_OPS)).filter(|s| !numbers.contains(s))),
                    )));
                }
            }
        }
        Ok(())
    }

    fn prefill_bank(&self, mut paths: Vec<PathBuf>) -> Vec<PathBuf> {
        paths.extend_from_slice(&self.head_paths);
        paths
    }
}

/// Where `quant.json` group names resolve: the decode graph folder, then a separate prefill folder.
fn quant_dirs<'a>(graphs: &'a Path, prefill_dir: Option<&'a Path>) -> Vec<&'a Path> {
    let mut dirs = vec![graphs];
    dirs.extend(prefill_dir.filter(|&dir| dir != graphs));
    dirs
}

/// Decode graphs followed by the LM head, in session order.
pub fn graph_paths(folder: &Path, d: &Dimensions) -> Vec<PathBuf> {
    DecodePlan::detect(folder, d).paths
}

#[derive(Debug, Default)]
struct PrefillPlan {
    paths: Vec<PathBuf>,
    ffn2: bool,
    layers: Vec<PrefillLayer>,
    groups: Vec<(usize, usize)>,
}

#[derive(Clone, Copy, Debug)]
struct PrefillLayer {
    first: usize,
    qkv_shards: usize,
    o_shards: usize,
    ffn_shards: usize,
}

impl PrefillPlan {
    fn detect(folder: &Path, d: &Dimensions) -> Result<Self> {
        let mut shards = shard_files(folder, 'p').peekable();
        if shards.peek().is_some() {
            return Self::build(folder, d, shards);
        }
        // In a shared directory, pXX_mlp_in takes precedence over a decode-only lXX_ffn2.
        let ffn2 = folder.join("p00_ffn2.dxnn").is_file()
            || (!folder.join("p00_mlp_in.dxnn").is_file() && folder.join("l00_ffn2.dxnn").is_file());
        let mut paths = Vec::new();
        for i in 0..d.layers {
            for kind in body_kinds(ffn2) {
                let p = folder.join(format!("p{i:02}_{kind}.dxnn"));
                paths.push(if p.is_file() { p } else { folder.join(format!("l{i:02}_{kind}.dxnn")) });
            }
        }
        Ok(if paths.iter().all(|p| p.is_file()) { Self { paths, ffn2, ..Self::default() } } else { Self::default() })
    }

    /// Strict batched-prefill plan for embedding packs: requires `pXX_{kind}.dxnn` for every layer
    /// without falling back to single-token `lXX_*` decode graphs.
    fn detect_embed(folder: &Path, d: &Dimensions) -> Result<Self> {
        if let Some((_, _, path)) = shard_files(folder, 'p').next() {
            return Err(Error::invalid(format!("--embed does not support split prefill graph {}", path.display())));
        }
        let ffn2 = folder.join("p00_ffn2.dxnn").is_file() && !folder.join("p00_mlp_in.dxnn").is_file();
        let mut paths = Vec::new();
        for i in 0..d.layers {
            for kind in body_kinds(ffn2) {
                paths.push(folder.join(format!("p{i:02}_{kind}.dxnn")));
            }
        }
        Ok(if !paths.is_empty() && paths.iter().all(|p| p.is_file()) {
            Self { paths, ffn2, ..Self::default() }
        } else {
            Self::default()
        })
    }

    fn build(folder: &Path, d: &Dimensions, shards: impl Iterator<Item = (String, usize, PathBuf)>) -> Result<Self> {
        let mut projections = BTreeMap::<_, Vec<_>>::new();
        for (stem, number, path) in shards {
            if !stem.split_once('_').is_some_and(|(_, kind)| matches!(kind, "qkv" | "o" | "ffn2")) {
                return Err(Error::invalid(format!("unsupported split prefill graph {}", path.display())));
            }
            projections.entry(stem).or_default().push((number, path));
        }
        for (stem, shards) in &mut projections {
            shards.sort_unstable();
            let whole = folder.join(format!("{stem}.dxnn"));
            if whole.is_file() {
                return Err(Error::invalid(format!(
                    "split prefill graph {} conflicts with whole graph {}",
                    shards[0].1.display(),
                    whole.display()
                )));
            }
            for (expected, (number, path)) in shards.iter().enumerate() {
                if *number != expected {
                    return Err(Error::invalid(format!(
                        "non-contiguous prefill shards at {}: expected {stem}_s{expected}.dxnn",
                        path.display()
                    )));
                }
                if expected == dx_uapi::MAX_OPS {
                    return Err(Error::invalid(format!("too many prefill shards at {}", path.display())));
                }
            }
            if shards.len() == 1 {
                return Err(Error::invalid(format!(
                    "split prefill requires at least two shards: {}",
                    shards[0].1.display()
                )));
            }
        }

        let p_mlp = folder.join("p00_mlp_in.dxnn").is_file();
        // In a shared directory pXX_mlp_in takes precedence over a decode-only lXX_ffn2.
        let ffn2 = folder.join("p00_ffn2.dxnn").is_file()
            || (!p_mlp && (projections.contains_key("p00_ffn2") || folder.join("l00_ffn2.dxnn").is_file()));
        let mut plan = Self { ffn2, ..Self::default() };
        for i in 0..d.layers {
            let first = plan.paths.len();
            let mut counts = [1; 4];
            for (j, kind) in body_kinds(ffn2).iter().enumerate() {
                let stem = format!("p{i:02}_{kind}");
                let whole = folder.join(format!("{stem}.dxnn"));
                if let Some(shards) = projections.remove(&stem) {
                    counts[j] = shards.len();
                    plan.groups.push((plan.paths.len(), shards.len()));
                    plan.paths.extend(shards.into_iter().map(|(_, path)| path));
                } else {
                    plan.paths.push(if whole.is_file() { whole } else { folder.join(format!("l{i:02}_{kind}.dxnn")) });
                }
            }
            let [qkv_shards, o_shards, ffn_shards, _] = counts;
            plan.layers.push(PrefillLayer { first, qkv_shards, o_shards, ffn_shards });
        }
        if let Some(shards) = projections.values().next() {
            return Err(Error::invalid(format!(
                "split prefill graph {} does not match the pack's layer or FFN layout",
                shards[0].1.display()
            )));
        }
        if let Some(path) = plan.paths.iter().find(|p| !p.is_file()) {
            return Err(Error::invalid(format!("missing prefill graph {}", path.display())));
        }
        Ok(plan)
    }

    /// QKV and O shards are complete when their widths add up, which [`Self::rows`] checks. FFN2
    /// partials all have the full width, so a missing last one would only make the sum wrong. The
    /// decode group is the only proof of their number, and without it the split graphs are refused.
    fn check_decode_groups(&self, decode: &DecodePlan) -> Result<()> {
        for (p, d) in self.layers.iter().zip(&decode.layers) {
            let ffn = p.first + p.qkv_shards + p.o_shards;
            if p.ffn_shards > 1 && p.ffn_shards != d.ffn_shards {
                return Err(Error::invalid(if d.ffn_shards == 1 {
                    format!(
                        "split prefill graph {} requires a matching split decode FFN2 group",
                        self.paths[ffn].display()
                    )
                } else {
                    format!(
                        "split prefill group at {} has {} shards, expected {} to match decode",
                        self.paths[ffn].display(),
                        p.ffn_shards,
                        d.ffn_shards
                    )
                }));
            }
        }
        Ok(())
    }

    fn check_quant_groups(&self, quant: &dx_pack::QuantFile, dirs: &[&Path]) -> Result<()> {
        for &(first, _) in &self.groups {
            let path = &self.paths[first];
            // The manifest resolver supports whole files and head00-style suffixes, not _sN.
            let (name, _) = path.file_stem().and_then(|s| s.to_str()).and_then(|s| s.rsplit_once("_s")).unwrap();
            // The key may still name a whole graph in the other folder.
            if quant.bits.contains_key(name) && dx_pack::group_graphs(dirs, name).is_err() {
                return Err(Error::new(
                    crate::ErrorKind::Model,
                    format!(
                        "quant.json group {name} names split prefill graph {}. Use each shard's file stem as a group name",
                        path.display()
                    ),
                ));
            }
        }
        Ok(())
    }

    fn rows(&self, models: &[dx_rt::Model], d: &Dimensions) -> Result<usize> {
        for (path, model) in self.paths.iter().zip(models) {
            if model.inputs.iter().any(|t| t.dtype == DType::I8) {
                return Err(Error::invalid(format!(
                    "encoded INT8 input is unsupported with split prefill graphs: {}",
                    path.display()
                )));
            }
        }
        let rows = models[0].inputs.first().map_or(0, |t| t.rows);
        if rows <= 1 {
            return Err(Error::runtime(format!("prefill graph {} has rows <= 1", self.paths[0].display())));
        }
        let mismatch = |graph: usize| {
            Error::runtime(format!("prefill tensor size or type mismatch in {}", self.paths[graph].display()))
        };
        let check = |first: usize, shards: usize, k, n, sum| {
            check_group_rows(&models[first..first + shards], rows, k, n, sum && shards > 1)
                .map_err(|shard| mismatch(first + shard))
        };
        for (i, &PrefillLayer { first, qkv_shards, o_shards, ffn_shards }) in self.layers.iter().enumerate() {
            let o = first + qkv_shards;
            let ffn = o + o_shards;
            check(first, qkv_shards, d.width, d.operator_in(i), false)?;
            check(o, o_shards, d.operator_out(i), d.width, false)?;
            if self.ffn2 {
                check(ffn, ffn_shards, d.width, d.width, true)?;
            } else {
                // Whole MLP graphs run through `prefill_project`, which packs inputs of several tensors.
                for (graph, k, n) in [(ffn, d.width, 2 * d.ffn), (ffn + 1, d.ffn, d.width)] {
                    if !check_rows(&models[graph], rows, k, n) {
                        return Err(mismatch(graph));
                    }
                }
            }
        }
        Ok(rows)
    }
}

/// Offsets always follow the scale file, even when a single graph replaces several projections.
fn balanced_scales(pack: &Path, d: &Dimensions, decode: &DecodePlan, pf: &PrefillPlan) -> Result<(Vec<f32>, bool)> {
    let file = pack.join("balanced.f32");
    let bytes = file.metadata().map_err(|_| invalid(&file))?.len();
    let qkv = d.width + d.qkv_width();
    let has_next_qkv = decode.layers.iter().any(|l| l.next_qkv.is_some());
    let standalone_qkvs = 1 + decode.layers.iter().filter(|l| l.next_qkv.is_some()).count();
    if decode.mega && pf.paths.is_empty() && bytes == 4 * (standalone_qkvs * qkv) as u64 {
        return Ok((positive(&file, standalone_qkvs * qkv)?, false));
    }
    if has_next_qkv {
        return Err(Error::invalid(
            "DeepStack-boundary mega packs with standalone next-layer QKV require compact standalone-QKV balanced.f32 and cannot use full-table / --prefill scales",
        ));
    }
    let compact = (decode.ffn2 || (decode.mega && pf.ffn2))
        && (pf.paths.is_empty() || pf.ffn2)
        && bytes == 4 * d.scale_count(true) as u64;
    Ok((positive(&file, d.scale_count(compact))?, compact))
}

/// Open `paths`; with `named`, a graph that can't be parsed is reported with its file name.
fn open_plan(paths: &[PathBuf], named: bool) -> Result<SessionPlan> {
    let plan = SessionPlan::open(paths);
    if named { plan.map_err(|err| name_unreadable(paths, err)) } else { plan }
}

/// `err` with the name of the first graph that can't be parsed, or unchanged if all can.
fn name_unreadable(paths: &[PathBuf], err: Error) -> Error {
    paths
        .iter()
        .find_map(|path| {
            dxnn::inspect(path)
                .err()
                .map(|source| Error::new(crate::ErrorKind::Model, format!("{}: {source}", path.display())))
        })
        .unwrap_or(err)
}

/// Refuse graphs whose tensors differ from those of the first load of the same bank.
fn check_unchanged(paths: &[PathBuf], now: &[dx_rt::Model], first: &[dx_rt::Model]) -> Result<()> {
    let io = |m: &dx_rt::Model| (m.inputs.clone(), m.outputs.clone(), m.input_bytes, m.output_bytes, m.output_arena);
    match paths.iter().zip(now.iter().zip(first)).find(|(_, (now, first))| io(now) != io(first)) {
        Some((path, _)) => {
            Err(Error::runtime(format!("{} has other inputs or outputs than at the first load", path.display())))
        }
        None => Ok(()),
    }
}

fn sum_group_bytes(session: &Session, first: usize, count: usize) -> (u64, u64, u64) {
    let (mut wb, mut rb, mut ib, mut ob) = (0u64, 0u64, 0u64, 0u64);
    for j in 0..count {
        if let Ok(m) = session.model(first + j) {
            wb = wb.saturating_add(u64::from(m.weight.size));
            rb = rb.saturating_add(u64::from(m.rmap.size));
            if j == 0 {
                ib = u64::from(m.input_bytes);
            }
            ob = ob.saturating_add(u64::from(m.output_bytes));
        }
    }
    (wb, rb, ib.saturating_add(ob))
}

fn mega_input(dst: &mut [f32], attention: &[f32], scale: &[f32], hidden: &[f32]) {
    let (attn, residual) = dst.split_at_mut(attention.len());
    scaled_input(attn, attention, scale);
    residual.copy_from_slice(hidden);
}

// Enumerate all numbered files so a shard after a gap still reaches validation.
fn shard_files(folder: &Path, prefix: char) -> impl Iterator<Item = (String, usize, PathBuf)> {
    folder.read_dir().into_iter().flatten().filter_map(move |entry| shard_file(&entry.ok()?, prefix))
}

/// Stem, number and path of a split graph file such as `p00_qkv_s1.dxnn`.
fn shard_file(entry: &std::fs::DirEntry, prefix: char) -> Option<(String, usize, PathBuf)> {
    let name = entry.file_name();
    let (stem, shard) = name.to_str()?.strip_suffix(".dxnn")?.rsplit_once("_s")?;
    let (layer, _) = stem.strip_prefix(prefix)?.split_once('_')?;
    if layer.len() < 2 || !layer.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if shard.is_empty() || !shard.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let path = entry.path();
    path.is_file().then(|| (stem.to_owned(), shard.parse().unwrap_or(usize::MAX), path))
}

/// Whether `folder` holds batched prefill graphs (`p00_qkv.dxnn` or split prompt graph files).
pub fn has_prefill(folder: &Path) -> bool {
    folder.join("p00_qkv.dxnn").is_file() || shard_files(folder, 'p').next().is_some()
}

/// Prefill graph files in session order: `pXX_{qkv,o,mlp_in,mlp_out}` for every layer.
pub fn prefill_paths(folder: &Path, d: &Dimensions) -> Vec<PathBuf> {
    (0..d.layers).flat_map(|i| KINDS.map(|kind| folder.join(format!("p{i:02}_{kind}.dxnn")))).collect()
}

fn co_resident(memory: SessionMemory) -> bool {
    memory.device_bytes() <= CO_RESIDENT_LIMIT
}

/// RoPE cosine/sine rows; positions past the pack's table continue its frequencies (see
/// [`extension_frequencies`]).
fn rotary_table(pack: &Path, d: &Dimensions) -> Result<Vec<f32>> {
    let table_len = d.rotary_rows.checked_mul(d.head_dim).ok_or_else(|| Error::invalid("RoPE table size overflow"))?;
    let mut table = floats(&pack.join("rotary.f32"), table_len)?;
    if d.context > d.rotary_rows {
        let inverse = extension_frequencies(&table, d);
        let full_len = d.context.checked_mul(d.head_dim).ok_or_else(|| Error::invalid("RoPE table size overflow"))?;
        table.resize(full_len, 0.0);
        let half = d.head_dim / 2;
        for (j, &inverse) in inverse.iter().enumerate() {
            for position in d.rotary_rows..d.context {
                let (sine, cosine) = dx_uapi::sincosf(position as f32 * inverse);
                let index = position * d.head_dim + j;
                table[index] = cosine;
                table[index + half] = sine;
            }
        }
    }
    Ok(table)
}

/// Inverse frequencies of the RoPE pairs for positions past a table of rows `[cos | sin]`:
/// `theta`'s (1e6, or 1e5 for SmolLM2) when the table follows them to 0.1 %, else the table's
/// own, read from the angles of row 1 and of the last row. Packs with another base (MiniCPM5)
/// or scaled frequencies (Llama-3.2) take the second path.
fn extension_frequencies(table: &[f32], d: &Dimensions) -> Vec<f32> {
    let (hd, half) = (d.head_dim, d.head_dim / 2);
    let from_theta: Vec<f32> = (0..half).map(|j| 1.0 / d.theta.powf((2 * j) as f32 / hd as f32)).collect();
    let last = d.rotary_rows - 1;
    if last == 0 {
        return from_theta;
    }
    let angle = |row: usize, j: usize| f64::from(table[row * hd + half + j]).atan2(f64::from(table[row * hd + j]));
    let from_table: Vec<f64> = (0..half)
        .map(|j| {
            // Row 1 gives the frequency within half a turn; the last row refines it.
            let end = angle(last, j);
            let turns = ((last as f64 * angle(1, j) - end) / std::f64::consts::TAU).round();
            (end + std::f64::consts::TAU * turns) / last as f64
        })
        .collect();
    let follows = from_table.iter().zip(&from_theta).all(|(&t, &f)| (t - f64::from(f)).abs() <= 1e-3 * f64::from(f));
    if follows { from_theta } else { from_table.iter().map(|&t| t as f32).collect() }
}

/// ShortConv filters from `short_conv.f32` order (per layer, `channel * filter + tap`) to tap-major
/// order (`tap * width + channel`), so each tap is one contiguous row.
#[cfg(test)]
fn tap_major(filters: &[f32], width: usize, filter: usize) -> Vec<f32> {
    let n = width * filter;
    filters.chunks_exact(n).flat_map(|block| (0..n).map(move |j| block[j % width * filter + j / width])).collect()
}

/// One position of a causal depthwise ShortConv. `input` is the `[B | C | x]` projection; B*x joins
/// `history` (a ring of `filter` rows), and each channel sums `taps` (tap-major, the last tap for
/// the current row) times its rows from the oldest to the current one, starting from zero, before
/// the C gate.
#[cfg(test)]
fn short_conv_row(history: &mut [f32], taps: &[f32], input: &[f32], out: &mut [f32], position: usize) {
    let width = out.len();
    let filter = taps.len() / width;
    let (b, rest) = input.split_at(width);
    let (c, x) = rest.split_at(width);
    let slot = position % filter * width;
    for ((h, &b), &x) in history[slot..slot + width].iter_mut().zip(b).zip(x) {
        *h = b * x;
    }
    out.fill(0.0);
    for t in (position + 1).saturating_sub(filter)..=position {
        let row = &history[t % filter * width..][..width];
        let tap = &taps[(t + filter - 1 - position) * width..][..width];
        for ((o, &h), &k) in out.iter_mut().zip(row).zip(tap) {
            *o += h * k;
        }
    }
    for (o, &c) in out.iter_mut().zip(c) {
        *o *= c;
    }
}

/// Most outlier inputs per down projection.
const MAX_OUTLIERS: usize = 16;

/// Host outlier inputs of the down projection.
#[derive(Debug)]
struct Outliers {
    k: usize,
    /// BF16 rows `layer * ffn + input`, `width` values each.
    weights: Table16,
}

/// The count in `outlier_k.txt`: a single integer from 0 to [`MAX_OUTLIERS`].
fn outlier_count(path: &Path) -> Result<usize> {
    match words(path)?.as_slice() {
        [k] => k.parse::<usize>().ok().filter(|&k| k <= MAX_OUTLIERS).ok_or_else(|| invalid(path)),
        _ => Err(invalid(path)),
    }
}

/// `outlier_k.txt` and `down_wt.bf16`, or none when the pack has no outliers (or `k` is 0).
fn load_outliers(pack: &Path, d: &Dimensions) -> Result<Option<Outliers>> {
    let file = pack.join("outlier_k.txt");
    if !file.exists() {
        return Ok(None);
    }
    let k = outlier_count(&file)?;
    if k == 0 {
        return Ok(None);
    }
    let weights = Table16::open(&pack.join("down_wt.bf16"), d.layers * d.ffn, d.width)?;
    Ok(Some(Outliers { k, weights }))
}

/// Take the `k` inputs with the largest `|x * scale|` off the INT8 down projection: `masked` is
/// `x` with them zeroed, and `extra` gets their products with the BF16 weight rows `first + i`,
/// largest first. Ties keep the lower index; zero products are never taken.
fn split_outliers(
    x: &[f32],
    scale: &[f32],
    k: usize,
    weights: &Table16,
    first: usize,
    masked: &mut [f32],
    extra: &mut [f32],
) {
    masked.copy_from_slice(x);
    extra.fill(0.0);
    if k == 0 {
        return;
    }
    let mut top = [(0.0f32, 0usize); MAX_OUTLIERS];
    let top = &mut top[..k];
    for (i, (&v, &s)) in x.iter().zip(scale).enumerate() {
        let magnitude = (v * s).abs();
        if magnitude > top[k - 1].0 {
            let mut at = k - 1;
            while at > 0 && magnitude > top[at - 1].0 {
                top[at] = top[at - 1];
                at -= 1;
            }
            top[at] = (magnitude, i);
        }
    }
    for &(magnitude, i) in top.iter() {
        if magnitude == 0.0 {
            continue;
        }
        let v = x[i];
        masked[i] = 0.0;
        for (e, &bits) in extra.iter_mut().zip(weights.row(first + i)) {
            *e += v * bf16(bits);
        }
    }
}

/// Second INT8 activation plane of one batched projection: the same graph on the rounding
/// residual of `x`, added to `y`. Together the two planes carry about 15 bits of each input.
#[allow(clippy::too_many_arguments)]
fn second_plane<S: PrefillSession>(
    session: &mut S,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    scales: &[f32],
    gain: &mut [f32],
    (x, xs, k): (&[f32], usize, usize),
    (y, ys, n): (&mut [f32], usize, usize),
    (e, ey): (&mut [f32], &mut [f32]),
    count: usize,
    timing: &mut Timing,
) -> Result<()> {
    let rows = gain.len();
    let in_scale = &scales[..k];
    for (r, dst) in e.chunks_exact_mut(k).take(count).enumerate() {
        let row = &x[r * xs..r * xs + k];
        rounding_residual(row, in_scale, scaled_absmax(row, in_scale), dst);
    }
    let io = Rows { x: &e[..rows * k], xs: k, k, y: &mut ey[..rows * n], ys: n, n };
    prefill_project(session, pool, graph, None, None, None, scales, gain, io, count, timing)?;
    let ey = &*ey;
    each_row(pool, y, ys, count, |r, dst| {
        for (d, &v) in dst[..n].iter_mut().zip(&ey[r * n..(r + 1) * n]) {
            *d += v;
        }
        Ok(())
    })
}

#[derive(Debug)]
struct Layer {
    keys: Vec<f32>,
    values: Vec<f32>,
    keys_bf16: Vec<u16>,
    values_bf16: Vec<u16>,
    conv: Option<ShortConv>,
    norm: usize,
    scale: usize,
}

#[derive(Debug, Default)]
struct PrefillBufs {
    rows: usize,
    lanes: Option<Arc<PrefillLanes>>,
    pipeline_path: Option<crate::paths::PathReceipt>,
    /// Graphs of the prompt and the decode bank as first loaded, kept for banks with split graphs.
    loaded: [Vec<dx_rt::Model>; 2],
    first_graph: usize,
    ffn2: bool,
    paths: Vec<PathBuf>,
    layers: Vec<PrefillLayer>,
    groups: Vec<(usize, usize)>,
    scales: Option<Vec<f32>>,
    h: Vec<f32>,
    n: Vec<f32>,
    op: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gu: Vec<f32>,
    pr: Vec<f32>,
    gain: Vec<f32>,
    masked: Vec<f32>,
    extra: Vec<f32>,
    /// INT8 activation planes per projection (1, or 2 to also run the rounding residual).
    planes: u8,
    /// Second-plane input and output rows (empty with one plane).
    res: Vec<f32>,
    res_y: Vec<f32>,
    /// Per prefill graph (indexed by `graph - first_graph`): `Some(Projection2)` when the graph
    /// takes two host-encoded INT8 planes in one call, or `None` for FP32 prefill graphs.
    encoded: Vec<Option<VlaRowInput>>,
    /// Reusable staging scratch for [`crate::quant::encode_vla_rows`].
    row_band: Vec<u8>,
    /// Sequence position of each row of a frame that packs several texts (empty: consecutive).
    positions: Vec<usize>,
}

impl PrefillBufs {
    fn first_projection2_name(&self) -> Option<String> {
        let idx = self.encoded.iter().position(Option::is_some)?;
        Some(
            self.paths
                .get(idx)
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| format!("graph {}", self.first_graph + idx)),
        )
    }

    fn check_planes_compat(&self) -> Result<()> {
        if self.planes == 1
            && let Some(name) = self.first_projection2_name()
        {
            return Err(Error::invalid(format!(
                "--planes 1 cannot run two-plane Projection2 graph {name} (use --planes 2)"
            )));
        }
        Ok(())
    }

    fn graph_encoding(&self, graph: usize) -> Option<VlaRowInput> {
        graph.checked_sub(self.first_graph).and_then(|i| self.encoded.get(i)).and_then(Option::clone)
    }
}

/// Logical `(in_width, out_width, allow_projection2)` for every `--embed` prefill graph.
fn embed_graph_dims(d: &Dimensions, ffn2: bool) -> Vec<(usize, usize, bool)> {
    let mut dims = Vec::with_capacity(d.layers * body_kinds(ffn2).len());
    for i in 0..d.layers {
        let op_in = d.operator_in(i);
        let op_out = d.operator_out(i);
        dims.push((d.width, op_in, true));
        dims.push((op_out, d.width, true));
        if ffn2 {
            dims.push((d.width, d.width, false));
        } else {
            dims.push((d.width, 2 * d.ffn, true));
            dims.push((d.ffn, d.width, true));
        }
    }
    dims
}

/// Inspect every graph of an `--embed` pack, detecting per-graph `Projection2` FORMATTED INT8
/// inputs, verifying tensor shapes and grids, and returning `(rows, per_graph_encodings)`.
/// When `planes == Some(1)`, refuses any pack containing a `Projection2` graph, naming it.
fn inspect_embed_graphs(
    paths: &[PathBuf],
    d: &Dimensions,
    ffn2: bool,
    planes: Option<u8>,
) -> Result<(usize, Vec<Option<VlaRowInput>>)> {
    let specs = embed_graph_dims(d, ffn2);
    if paths.len() != specs.len() {
        return Err(Error::runtime(format!("embed pack has {} graphs, expected {}", paths.len(), specs.len())));
    }
    let mut rows = 0usize;
    let mut encoded = Vec::with_capacity(paths.len());
    for (path, &(in_w, out_w, allow_p2)) in paths.iter().zip(&specs) {
        let (model, enc) =
            dx_rt::inspect_vla_row(path, in_w).map_err(|e| Error::new(e.kind, format!("{}: {e}", path.display())))?;
        let graph_rows = model.outputs.first().map_or(0, |t| t.rows);
        if rows == 0 {
            rows = graph_rows;
            if rows <= 1 {
                return Err(Error::runtime(format!("embed prefill graph {} has rows <= 1", path.display())));
            }
        }
        match &enc {
            Some(vla @ VlaRowInput::Projection2 { .. }) => {
                if !allow_p2 {
                    return Err(Error::invalid(format!(
                        "fused FFN graph {} cannot use two-plane Projection2 input",
                        path.display()
                    )));
                }
                if planes == Some(1) {
                    return Err(Error::invalid(format!(
                        "--planes 1 cannot run two-plane Projection2 graph {} (use --planes 2)",
                        path.display()
                    )));
                }
                check_projection2_encoding(vla).map_err(|e| Error::new(e.kind, format!("{}: {e}", path.display())))?;
                if !check_projection2_rows(&model, rows, in_w, out_w) {
                    return Err(Error::runtime(format!(
                        "Projection2 prefill graph {} tensor size or row mismatch",
                        path.display()
                    )));
                }
            }
            Some(VlaRowInput::Single(_)) => {
                return Err(Error::invalid(format!(
                    "embed mode does not support single-plane FORMATTED INT8 graph {}",
                    path.display()
                )));
            }
            None => {
                if !crate::prefill::check_rows(&model, rows, in_w, out_w) {
                    return Err(Error::runtime(format!(
                        "prefill graph {} tensor size or row mismatch",
                        path.display()
                    )));
                }
            }
        }
        encoded.push(enc);
    }
    Ok((rows, encoded))
}

/// Sequence position of row `r` in a frame that starts at `first`.
fn row_position(positions: &[usize], first: usize, r: usize) -> usize {
    positions.get(r).copied().unwrap_or(first + r)
}

/// Rows of a frame that holds texts of `lens` tokens one after another: the sequence position of
/// every row (restarting at 0 per text) and the last row of each text.
fn frame_layout(lens: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let positions = lens.iter().flat_map(|&n| 0..n).collect();
    let ends = lens.iter().scan(0, |end, &n| {
        *end += n;
        Some(*end - 1)
    });
    (positions, ends.collect())
}

/// Pack texts of `lens` tokens into batched-prefill frames of `rows` rows (first-fit decreasing).
/// Each frame lists its text indices in row order. Empty texts and texts longer than a frame are
/// left out.
pub fn pack_frames(lens: &[usize], rows: usize) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..lens.len()).filter(|&t| (1..=rows).contains(&lens[t])).collect();
    order.sort_by_key(|&t| std::cmp::Reverse(lens[t]));
    let mut frames: Vec<(usize, Vec<usize>)> = Vec::new();
    for t in order {
        match frames.iter_mut().find(|(used, _)| used + lens[t] <= rows) {
            Some((used, texts)) => {
                *used += lens[t];
                texts.push(t);
            }
            None => frames.push((lens[t], vec![t])),
        }
    }
    frames.into_iter().map(|(_, texts)| texts).collect()
}

/// Dense decoder over one resident [`Session`] (or 2-phase bank swap when decode + prefill > 3.82 GiB).
#[derive(Debug)]
pub struct Decoder {
    /// Attention over device-resident KV (host-light decode), if selected.
    npu_attn: Option<NpuAttention>,
    /// Step-A NPU decode state (arena-resident embedding + fused l00_norm_qkv + head argmax), if selected.
    step_a: Option<StepAState>,
    dims: Dimensions,
    decode: DecodePlan,
    mega_o_scales: Vec<f32>,
    mega_host_bias: bool,
    embedding: Table16,
    norms: Vec<f32>,
    qkv_scales: Vec<f32>,
    scales: Vec<f32>,
    rotary: Vec<f32>,
    qkv_bias: Vec<f32>,
    head_scale: Vec<f32>,
    outliers: Option<Outliers>,
    /// The host part of a down projection with outliers.
    extra: Vec<f32>,
    /// A version-3 pack's on-NPU `down` rotation.
    down: Option<DownRot>,
    layers: Vec<Layer>,
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    qkv: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    probabilities: Vec<f32>,
    scaled: Vec<f32>,
    gate_up: Vec<f32>,
    product: Vec<f32>,
    logits: Vec<f32>,
    /// None only after a failed bank swap.
    session: Option<Session>,
    swapped_decode_packing: Option<dx_rt::PackedGroupStatus>,
    prefill_bank: Vec<PathBuf>,
    device: DeviceOptions,
    decode_resident: bool,
    head_offset: usize,
    prefill: PrefillBufs,
    batch: bool,
    /// Reordered sums and a polynomial `exp` (not bit-identical; see [`Numerics::Fast`]).
    fast: bool,
    /// KV-cache storage precision (defaults to [`KvDtype::Fp32`], independent of `fast`).
    kv_dtype: KvDtype,
    /// Opt-in async submit+reap on dxm1-open 3.2+ (defaults to `false`).
    async_reap: bool,
    pool: Option<rayon::ThreadPool>,
    spin_kv: Option<SpinKvPool>,
    threads: usize,
    vision_token: Option<i64>,
    vision_embeds: Vec<f32>,
    vision_cursor: usize,
    deepstack: Vec<Vec<f32>>,
    mrope: Option<([usize; 3], [usize; 3])>,
    rotary_base: Vec<f32>,
    conv_past: Vec<f32>,
    profiler: Option<Arc<Profiler>>,
    /// Graph stems indexed by active session graph ID (populated only when profiler is attached).
    graph_names: Vec<String>,
    cur_pos: Option<u32>,
}

/// Load raw channel-major ShortConv filter weights (`short_conv.f32`: per conv layer,
/// `channel * filter + tap`). `ShortConv::new` performs the single transpose to tap-major order.
fn load_conv_filters(pack: &Path, d: &Dimensions) -> Result<Vec<f32>> {
    if d.conv_layers() != 0 {
        floats(&pack.join("short_conv.f32"), d.conv_layers() * d.width * d.filter)
    } else {
        Ok(Vec::new())
    }
}

/// Build per-layer KV / ShortConv state from raw channel-major `conv_filters`.
fn build_layers(d: &Dimensions, conv_filters: &[f32], compact: bool) -> Vec<Layer> {
    let mut layers = Vec::with_capacity(d.layers);
    let (mut norm, mut scale, mut kernels) = (0, 0, conv_filters);
    for i in 0..d.layers {
        let conv = d.convolution[i].then(|| {
            let (kernel, rest) = kernels.split_at(d.width * d.filter);
            kernels = rest;
            ShortConv::new(kernel, d.width, d.filter)
        });
        let kv = if conv.is_some() { 0 } else { d.context * d.kv_width() };
        layers.push(Layer {
            keys: vec![0.0; kv],
            values: vec![0.0; kv],
            keys_bf16: Vec::new(),
            values_bf16: Vec::new(),
            conv,
            norm,
            scale,
        });
        norm += d.norms_per_layer(i);
        scale += d.scales_per_layer(i, compact);
    }
    layers
}

/// `balanced_prefill.f32` (positive, laid out like `balanced.f32`), or none without the file.
fn prefill_scales(pack: &Path, d: &Dimensions, compact: bool) -> Result<Option<Vec<f32>>> {
    let file = pack.join("balanced_prefill.f32");
    if !file.exists() {
        return Ok(None);
    }
    positive(&file, d.scale_count(compact)).map(Some)
}

/// Plan the initial session. The bank paths are set when prefill runs in a separate session.
#[cfg(test)]
fn prefill_plan(
    paths: &[PathBuf],
    decode_paths: &[PathBuf],
    d: &Dimensions,
    submission: Submission,
) -> Result<(SessionPlan, usize, Vec<PathBuf>)> {
    if let Some(missing) = paths.iter().find(|path| !path.is_file()) {
        return Err(Error::invalid(format!("missing prefill graph {}", missing.display())));
    }
    if submission != Submission::Fast || decode_paths.len() + paths.len() <= dx_uapi::FAST_MAX_PLANS as usize {
        let plan = SessionPlan::open(&[decode_paths, paths].concat())?;
        if co_resident(plan.memory_for(submission, &[], None)?) {
            let rows = prefill_rows(paths, &plan.models()[decode_paths.len()..], d)?;
            return Ok((plan, rows, Vec::new()));
        }
    }

    SessionPlan::open(decode_paths)?.memory_for(submission, &[], None)?;
    let decode_head = decode_paths.len() - d.head_shards();
    let bank = [paths, &decode_paths[decode_head..]].concat();
    let plan = SessionPlan::open(&bank)?;
    plan.memory_for(submission, &[], None)?;
    let rows = prefill_rows(paths, &plan.models()[..paths.len()], d)?;
    Ok((plan, rows, bank))
}

#[cfg(test)]
fn prefill_rows(paths: &[PathBuf], models: &[dx_rt::Model], d: &Dimensions) -> Result<usize> {
    let rows = models.first().and_then(|m| m.inputs.first()).map_or(0, |t| t.rows);
    for (index, (path, m)) in paths.iter().zip(models).enumerate() {
        let layer = index / GRAPHS_PER_LAYER;
        let (k, n) = match index % GRAPHS_PER_LAYER {
            0 => (d.width, d.operator_in(layer)),
            1 => (d.operator_out(layer), d.width),
            2 => (d.width, 2 * d.ffn),
            _ => (d.ffn, d.width),
        };
        if rows < 2 || !crate::prefill::check_rows(m, rows, k, n) {
            return Err(Error::runtime(format!("prefill tensor size or type mismatch in {}", path.display())));
        }
    }
    Ok(rows)
}

/// The session, or an error after a failed bank swap.
fn active(session: &mut Option<Session>) -> Result<&mut Session> {
    session.as_mut().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))
}

fn active_ref(session: &Option<Session>) -> Result<&Session> {
    session.as_ref().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))
}

/// RMSNorm into `out`, exact or fast.
/// Open the decode graphs without a device. A down rotation's graphs must have the widths that
/// `quant.json` gives them, so a mismatch fails here, before the device opens.
fn open_decode_plan(paths: &[PathBuf], down: Option<&DownRot>) -> Result<SessionPlan> {
    let plan = SessionPlan::open(paths)?;
    if let Some(rot) = down {
        rot.check_graphs(plan.models())?;
    }
    Ok(plan)
}

fn rms_mode(fast: bool, input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    if fast { rms_fast(input, weight, out, epsilon) } else { rms(input, weight, out, epsilon) }
}

enum BuildMode<'a> {
    Text(PrefillInvocation),
    NpuAttention(&'a Path, Attn),
    StepA { load_logits_head: bool },
}

impl Decoder {
    pub fn new(
        pack: &Path,
        graphs: &Path,
        context: usize,
        submission: Submission,
        spin_us: u32,
        batch: bool,
    ) -> Result<Self> {
        Self::with_prefill(pack, graphs, None, context, submission, spin_us, batch)
    }

    pub fn new_with_prefill(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        submission: Submission,
        spin_us: u32,
        batch: bool,
    ) -> Result<Self> {
        let prefill = prefill_dir.or_else(|| has_prefill(graphs).then_some(graphs));
        Self::with_prefill(pack, graphs, prefill, context, submission, spin_us, batch)
    }

    /// [`Decoder::new`] plus the batched prefill graphs of `prefill_dir` (see the module notes).
    pub fn with_prefill(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        submission: Submission,
        spin_us: u32,
        batch: bool,
    ) -> Result<Self> {
        Self::with_prefill_options(
            pack,
            graphs,
            prefill_dir,
            context,
            batch,
            DeviceOptions { submission, spin_us, verify_shared_weights: false },
        )
    }

    /// Load a decoder with optional verification at load and around bank swaps.
    pub fn with_prefill_options(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        batch: bool,
        device: DeviceOptions,
    ) -> Result<Self> {
        Self::with_prefill_invocation(pack, graphs, prefill_dir, context, batch, device, PrefillInvocation::Dynamic)
    }

    /// Load with the prompt lengths or the ordinary-path requirement known by a caller.
    pub fn with_prefill_invocation(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        batch: bool,
        device: DeviceOptions,
        invocation: PrefillInvocation,
    ) -> Result<Self> {
        Self::build(pack, graphs, prefill_dir, context, batch, device, BuildMode::Text(invocation))
    }

    /// Host-light decode with NPU attention: the hybrid decoder's host ops
    /// and projections, with attention over device-resident FP32 KV run by
    /// the `dxcc npu-attn` graphs in `aux` (per head, KV head or layer).
    /// Plain per-layer QKV, O and MLP graphs only; no prefill graphs.
    pub fn with_npu_attention(
        pack: &Path,
        graphs: &Path,
        aux: &Path,
        context: usize,
        device: DeviceOptions,
        mode: Attn,
    ) -> Result<Self> {
        Self::build(pack, graphs, None, context, false, device, BuildMode::NpuAttention(aux, mode))
    }

    /// Step-A NPU decode (mega or per-layer packs) with full-logits `headXX.dxnn` loaded when present.
    pub fn with_step_a(
        pack: &Path,
        graphs: &Path,
        context: usize,
        batch: bool,
        device: DeviceOptions,
    ) -> Result<Self> {
        Self::with_step_a_with_logits(pack, graphs, context, batch, device, true)
    }

    /// Step-A NPU decode with explicit control over whether `headXX.dxnn` full-logits shards are
    /// loaded alongside `headXX_argmax.dxnn` (set `false` for greedy runs to save ~350-615 MB).
    pub fn with_step_a_with_logits(
        pack: &Path,
        graphs: &Path,
        context: usize,
        batch: bool,
        device: DeviceOptions,
        load_logits_head: bool,
    ) -> Result<Self> {
        Self::build(pack, graphs, None, context, batch, device, BuildMode::StepA { load_logits_head })
    }

    /// Check the Step-A pack and compute its offline device memory footprint without opening a card.
    pub fn plan_step_a(pack: &Path, graphs: &Path, context: usize, submission: Submission) -> Result<StepAPlan> {
        Self::plan_step_a_with_logits(pack, graphs, context, submission, true)
    }

    /// Like [`Decoder::plan_step_a`], controlling whether `headXX.dxnn` full-logits shards are included.
    pub fn plan_step_a_with_logits(
        pack: &Path,
        graphs: &Path,
        context: usize,
        submission: Submission,
        load_logits_head: bool,
    ) -> Result<StepAPlan> {
        let d = Dimensions::load(pack, context)?;
        let (decode, has_logits_head) = DecodePlan::detect_step_a(graphs, &d, load_logits_head)?;
        let prep = step_a_prepare(&d, &decode, pack, graphs, has_logits_head)?;
        let mut paths = decode.paths.clone();
        paths.extend(prep.extra_paths.iter().cloned());
        let memory = SessionPlan::open(&paths)?.memory_for(submission, &decode.groups, None)?;
        Ok(StepAPlan {
            mode: prep.plan_mode(),
            graphs: paths.len(),
            arena_bytes: prep.arena_bytes,
            embed_table_bytes: prep.embed_table_bytes,
            embed_stride: prep.embed_stride,
            has_logits_head,
            has_stage_scale: prep.has_stage_scale(),
            has_head_norm: prep.head_norm_rel.is_some(),
            has_argmax_reduce: prep.argmax_reduce_rel.is_some(),
            device_bytes: memory.device_bytes() + prep.arena_bytes,
        })
    }

    /// Check the NPU attention companion and its arena without a device.
    pub fn plan_npu_attention(
        pack: &Path,
        graphs: &Path,
        aux: &Path,
        context: usize,
        mode: Attn,
    ) -> Result<NpuAttnPlan> {
        let d = Dimensions::load(pack, context)?;
        let decode = DecodePlan::detect(graphs, &d);
        decode.check_shards(graphs)?;
        // as at load, refuse a pack whose quant.json does not fit, a down rotation included
        dx_pack::verify_load(pack, &[graphs], &decode.paths)
            .map_err(|e| Error::new(crate::ErrorKind::Model, e.message))?;
        let c = npu_companion(&d, &decode, pack, aux, mode)?;
        let mut paths = decode.paths.clone();
        paths.extend(c.paths.iter().cloned());
        let memory = SessionPlan::open(&paths)?.memory_for(Submission::Fast, &decode.groups, None)?;
        Ok(NpuAttnPlan {
            graphs: paths.len(),
            projection_graphs: decode.paths.len(),
            attention_calls: c.calls_per_token(),
            group: c.group,
            capacity: c.capacity,
            arena_bytes: c.arena_bytes(),
            kv_bytes: c.kv_bytes(),
            device_bytes: memory.device_bytes() + c.arena_bytes(),
        })
    }

    /// Count the standalone decode bank, including eligible packed FFN2 command copies.
    pub fn plan_decode(pack: &Path, graphs: &Path, context: usize, submission: Submission) -> Result<(usize, u64)> {
        let dimensions = Dimensions::load(pack, context)?;
        let decode = DecodePlan::detect(graphs, &dimensions);
        decode.check_shards(graphs)?;
        crate::check_quant(pack, &[graphs], &decode.paths)?;
        let plan = SessionPlan::open(&decode.paths)?.with_packed_groups(&decode.packed_groups(), u64::MAX)?;
        Ok((decode.paths.len(), plan.memory_for(submission, &decode.groups, None)?.device_bytes()))
    }

    fn build(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        batch: bool,
        device: DeviceOptions,
        mode: BuildMode<'_>,
    ) -> Result<Self> {
        let d = Dimensions::load(pack, context)?;
        let is_step_a = matches!(mode, BuildMode::StepA { .. });
        let (mut decode, step_a_prep) = match mode {
            BuildMode::StepA { load_logits_head } => {
                let (decode, has_logits_head) = DecodePlan::detect_step_a(graphs, &d, load_logits_head)?;
                let prep = step_a_prepare(&d, &decode, pack, graphs, has_logits_head)?;
                (decode, Some(prep))
            }
            _ => {
                let decode = DecodePlan::detect(graphs, &d);
                decode.check_shards(graphs)?;
                (decode, None)
            }
        };
        let packed_groups = decode.packed_groups();
        let (companion, invocation) = match mode {
            BuildMode::Text(invocation) => (None, invocation),
            BuildMode::NpuAttention(aux, mode) => {
                (Some(npu_companion(&d, &decode, pack, aux, mode)?), PrefillInvocation::Serial("npu_attention"))
            }
            BuildMode::StepA { .. } => (None, PrefillInvocation::Serial("step_a")),
        };
        let mut pf = match prefill_dir {
            Some(dir) => {
                let detected = PrefillPlan::detect(dir, &d)?;
                if detected.paths.is_empty() {
                    return Err(Error::invalid(format!("incomplete prefill graphs in {}", dir.display())));
                }
                detected
            }
            None => PrefillPlan::default(),
        };
        let split = !pf.groups.is_empty();
        let request = prefill_lanes::requested();
        let mut fallback = match (&invocation, split, pf.paths.is_empty(), device.submission) {
            (PrefillInvocation::Serial(reason), _, _, _) => Some(*reason),
            (_, true, _, _) => Some("split_prompt_graphs"),
            (_, _, true, _) => Some("no_prompt_graphs"),
            (_, _, _, Submission::Combined | Submission::Split) => Some("legacy_submission"),
            _ if flag("DX_CHECK_OUTPUTS") => Some("output_check"),
            _ => None,
        };
        let mut paired_groups = 0;
        if split {
            pf.check_decode_groups(&decode)?;
        }
        // Prefill sessions also load the head shards when the decode graphs end in a fused head.
        let heads = if pf.paths.is_empty() { &[][..] } else { &decode.head_paths[..] };
        let dirs = quant_dirs(graphs, prefill_dir);
        let quant = crate::check_quant_file(
            pack,
            &dirs,
            decode.paths.iter().chain(&pf.paths).chain(heads),
            split.then_some(|quant: &dx_pack::QuantFile| pf.check_quant_groups(quant, &dirs)),
        )?;
        let down = match quant.as_ref().and_then(|q| q.down_rotation.as_ref()) {
            Some(rotation) => {
                let per_group = !decode.mega
                    && !decode.split_mega
                    && !decode.hybrid_mega
                    && decode.chains.is_empty()
                    && pf.paths.is_empty()
                    && companion.is_none()
                    && decode.layers.iter().all(|l| !l.fused_ffn && !l.shortconv);
                if !per_group {
                    return Err(Error::invalid(
                        "a pack with an on-NPU down rotation runs only on per-group decode graphs (mlp_in, mlp_out) \
                         without prefill graphs or NPU attention",
                    ));
                }
                // the rotation graphs go between the last layer's graphs and the LM head
                let first = decode.head_offset;
                let rot = DownRot::new(rotation, d.layers, d.ffn, first)?;
                let files: Vec<PathBuf> = rot.names.iter().map(|n| graphs.join(format!("{n}.dxnn"))).collect();
                dx_pack::verify_graphs(&files).map_err(|e| Error::new(crate::ErrorKind::Model, e.message))?;
                decode.paths.splice(first..first, files);
                decode.head_offset += rot.names.len();
                Some(rot)
            }
            None => None,
        };
        let (scales, compact) = if is_step_a && decode.mega {
            (Vec::new(), true)
        } else {
            balanced_scales(pack, &d, &decode, &pf)?
        };
        let o_file = pack.join("mega_o_scales.f32");
        // In Step-A mega mode, mega_o_scales are applied on NPU via stage_att.dxnn + arena table;
        // keeping self.mega_o_scales empty prevents SpinKvPool or mega_input from applying them on host.
        let mega_o_scales = if !is_step_a && (decode.mega || decode.hybrid_mega) && o_file.exists() {
            let attn_layers = d.layers - d.conv_layers();
            floats(&o_file, attn_layers * d.query_width())?
        } else {
            Vec::new()
        };
        let embedding = Table16::open(&pack.join("embed_head.f16"), d.vocab, d.width)?;
        let norms = floats(&pack.join("norms.f32"), d.norm_count())?;
        let qkv_scales = if d.zoo || (is_step_a && decode.mega) {
            Vec::new()
        } else {
            let file = pack.join("qkv_scales.f32");
            let has_next_qkv = decode.layers.iter().any(|l| l.next_qkv.is_some());
            let first_only =
                decode.mega && !has_next_qkv && pf.paths.is_empty() && file.metadata().is_ok_and(|m| m.len() == 12);
            positive(&file, if first_only { 3 } else { d.layers * 3 })?
        };
        let rotary = rotary_table(pack, &d)?;
        let bias_file = pack.join("qkv_bias.f32");
        let qkv_bias = if bias_file.exists() {
            if d.conv_layers() != 0 {
                return Err(invalid(&bias_file));
            }
            floats(&bias_file, d.layers * d.qkv_width())?
        } else {
            Vec::new()
        };
        let conv_filters = load_conv_filters(pack, &d)?;
        // Zoo packs always carry head scales; a Llama-style pack may add them (per-token head input).
        let head_file = pack.join("head_scale.f32");
        let head_scale = if d.zoo || head_file.exists() { positive(&head_file, d.width)? } else { Vec::new() };
        let outliers = load_outliers(pack, &d)?;
        if down.is_some() && outliers.is_some() {
            return Err(Error::invalid("a pack with an on-NPU down rotation cannot also carry host outliers"));
        }
        let mut prefill_bank = Vec::new();
        let mut swapped_decode_packing = None;
        let mut loaded = <[Vec<dx_rt::Model>; 2]>::default();
        let mut head_offset = decode.head_offset;
        let mut pf_first = 0;
        let mut pf_rows = 0;
        let mut pf_paths = Vec::new();
        let mut lanes = None;
        let load = |plan: SessionPlan, groups: &[(usize, usize)]| {
            let plan = plan.with_weight_verification(device.verify_shared_weights);
            if groups.is_empty() {
                plan.load(device.submission, device.spin_us)
            } else {
                plan.load_with_groups(device.submission, device.spin_us, groups)
            }
        };
        let session = if pf.paths.is_empty() {
            let mut paths = decode.paths.clone();
            if let Some(c) = &companion {
                paths.extend(c.paths.iter().cloned());
            }
            if let Some(sa) = &step_a_prep {
                paths.extend(sa.extra_paths.iter().cloned());
            }
            let plan = open_decode_plan(&paths, down.as_ref())?;
            plan.memory_for(device.submission, &decode.groups, None)?;
            let plan = match (&companion, &step_a_prep) {
                (Some(c), _) => plan.with_arena(c.arena()),
                (_, Some(sa)) => plan.with_arena(sa.arena()),
                (None, None) => plan.with_packed_groups(&packed_groups, u64::MAX)?,
            };
            load(plan, &decode.groups)?
        } else {
            let mut combined = decode.paths.clone();
            combined.extend_from_slice(&pf.paths);
            if decode.fused_head {
                combined.extend_from_slice(&decode.head_paths);
            }
            let combined_groups;
            let groups = if split {
                combined_groups = decode
                    .groups
                    .iter()
                    .copied()
                    .chain(pf.groups.iter().map(|&(first, count)| (decode.paths.len() + first, count)))
                    .collect::<Vec<_>>();
                &combined_groups
            } else {
                &decode.groups
            };
            let mut co_plan = None;
            let plan_slots = combined.len() + if groups.is_empty() { 0 } else { groups.len() + 2 };
            if (device.submission != Submission::Fast && groups.is_empty())
                || plan_slots <= dx_uapi::FAST_MAX_PLANS as usize
            {
                let plan = open_plan(&combined, split)?;
                if split {
                    pf_rows = pf.rows(&plan.models()[decode.paths.len()..], &d)?;
                }
                let memory = plan.memory_for(device.submission, groups, None)?;
                if co_resident(memory) {
                    co_plan = Some((plan, CO_RESIDENT_LIMIT - memory.device_bytes()));
                }
            }
            if let Some((plan, budget)) = co_plan {
                if !split {
                    pf_rows = plan.models()[decode.paths.len()].inputs.first().map_or(0, |t| t.rows);
                    if pf_rows <= 1 {
                        return Err(Error::runtime("prefill graph has rows <= 1"));
                    }
                }
                pf_first = decode.paths.len();
                if decode.fused_head {
                    head_offset = decode.paths.len() + pf.paths.len();
                }
                pf_paths = pf.paths;
                let plan = plan.with_packed_groups(&packed_groups, budget)?;
                let prepared = if !request.enabled(true) || fallback.is_some() {
                    None
                } else if !matches!(pf_rows, 32 | 64 | 128) {
                    fallback = Some("prompt_graph_rows");
                    None
                } else if let Some(reason) = invocation.serial_reason(pf_rows) {
                    fallback = Some(reason);
                    None
                } else if plan.models().len() + groups.len() + 3 > dx_uapi::FAST_MAX_PLANS as usize {
                    fallback = Some("plan_slots");
                    None
                } else {
                    let ordinary = plan.memory_for(device.submission, groups, None)?.device_bytes();
                    let budget = CO_RESIDENT_LIMIT.saturating_sub(ordinary);
                    let models = &plan.models()[pf_first..pf_first + pf_paths.len()];
                    match PrefillLanes::prepare(pf_first, pf_rows, &pf_paths, models, budget)? {
                        PairPreparation::Ready(prepared) => Some(prepared),
                        PairPreparation::Serial(reason) => {
                            fallback = Some(reason);
                            None
                        }
                    }
                };
                if let Some(PreparedLanes { lanes: prepared, arena, pairs }) = prepared {
                    let session = load(plan.with_arena(arena).with_optional_arena_io(&pairs), groups)?;
                    paired_groups = prepared.ready_pairs(&session);
                    if paired_groups == 0 {
                        fallback = session.optional_arena_fallback().or(Some("pair_dma"));
                    } else {
                        lanes = Some(Arc::new(prepared));
                        if invocation.has_short_prompt(pf_rows) {
                            fallback = Some("prompt_too_short");
                        }
                    }
                    session
                } else {
                    load(plan, groups)?
                }
            } else {
                fallback = fallback.or(Some("separate_banks"));
                let packing = {
                    // Drop the decode weight snapshot before planning the prefill bank.
                    let plan = SessionPlan::open(&decode.paths)?;
                    plan.memory_for(device.submission, &decode.groups, None)?;
                    if !decode.groups.is_empty() {
                        loaded[1] = plan.models().to_vec();
                    }
                    plan.with_packed_groups(&packed_groups, u64::MAX)?.packed_group_preview()
                };
                head_offset = pf.paths.len();
                let paths = if split { pf.paths.clone() } else { std::mem::take(&mut pf.paths) };
                prefill_bank = decode.prefill_bank(paths);
                let plan = open_plan(&prefill_bank, split)?;
                if split {
                    pf_rows = pf.rows(plan.models(), &d)?;
                    loaded[0] = plan.models().to_vec();
                }
                plan.memory_for(device.submission, &pf.groups, None)?;
                if !split {
                    pf_rows = plan.models()[0].inputs.first().map_or(0, |t| t.rows);
                    if pf_rows <= 1 {
                        return Err(Error::runtime("prefill graph has rows <= 1"));
                    }
                }
                let prefill = load(plan, &pf.groups)?;
                swapped_decode_packing = Some(prefill.preview_packed_groups(packing, &decode.groups)?);
                prefill
            }
        };

        let mut prefill = if pf_rows > 0 {
            let max_op = d.qkv_width().max(if d.filter > 0 { 3 * d.width } else { 0 });
            let max_out = d.query_width().max(d.width);
            let pf_scales = prefill_scales(pack, &d, compact)?;
            let capacity = if lanes.is_some() { 2 * pf_rows } else { pf_rows };
            let mut gain = Vec::with_capacity(capacity);
            gain.resize(pf_rows, 0.0);
            PrefillBufs {
                rows: pf_rows,
                lanes,
                pipeline_path: None,
                loaded,
                first_graph: pf_first,
                ffn2: pf.ffn2,
                paths: pf_paths,
                layers: pf.layers,
                groups: pf.groups,
                scales: pf_scales,
                h: vec![0.0; capacity * d.width],
                n: vec![0.0; capacity * d.width],
                op: vec![0.0; capacity * max_op],
                attn: vec![0.0; capacity * max_out],
                proj: vec![0.0; capacity * d.width],
                gu: vec![0.0; capacity * 2 * d.ffn],
                pr: vec![0.0; capacity * d.ffn],
                gain,
                masked: if outliers.is_some() { vec![0.0; capacity * d.ffn] } else { Vec::new() },
                extra: if outliers.is_some() { vec![0.0; capacity * d.width] } else { Vec::new() },
                planes: 1,
                res: Vec::new(),
                res_y: Vec::new(),
                encoded: Vec::new(),
                row_band: Vec::new(),
                positions: Vec::new(),
            }
        } else {
            PrefillBufs::default()
        };
        let has_pairs = paired_groups != 0;
        let mode = if has_pairs && fallback.is_some() {
            "mixed"
        } else if has_pairs {
            "paired"
        } else {
            "default"
        };
        let mut path = crate::paths::PathReceipt::switched(
            "prefill_pipeline",
            request,
            mode,
            if has_pairs { "two-cores" } else { "serial" },
            if request.enabled(true) { fallback } else { None },
        );
        path.groups = has_pairs.then_some(paired_groups);
        prefill.pipeline_path = Some(path);

        let npu_attn = companion.map(|c| NpuAttention::new(c, decode.paths.len())).transpose()?;
        let step_a = step_a_prep.map(|sa| {
            let max_io_bytes = 4 * (d.qkv_width() + d.width).max(d.query_width()).max(2 * d.width);
            sa.state(decode.paths.len(), decode.layers[0].first, max_io_bytes)
        });
        let mut decoder = Self {
            npu_attn,
            step_a,
            embedding,
            norms,
            qkv_scales,
            scales,
            rotary,
            qkv_bias,
            head_scale,
            extra: if outliers.is_some() { vec![0.0; d.width] } else { Vec::new() },
            outliers,
            down,
            layers: Vec::with_capacity(d.layers),
            hidden: vec![0.0; d.width],
            normalized: vec![0.0; d.width],
            qkv: vec![0.0; d.qkv_width().max(if d.filter > 0 { 3 * d.width } else { 0 })],
            attention: vec![0.0; d.query_width().max(d.width)],
            projected: vec![0.0; d.width],
            probabilities: vec![0.0; d.context * d.heads],
            scaled: vec![0.0; d.width.max(d.query_width()).max(d.ffn)],
            gate_up: vec![0.0; 2 * d.ffn],
            product: vec![0.0; d.ffn],
            logits: vec![0.0; d.vocab],
            session: Some(session),
            swapped_decode_packing,
            decode_resident: prefill_bank.is_empty(),
            prefill_bank,
            device,
            head_offset,
            prefill,
            batch,
            fast: false,
            kv_dtype: KvDtype::Fp32,
            async_reap: dx_rt::DEFAULT_ASYNC_REAP,
            pool: None,
            spin_kv: None,
            threads: 1,
            decode,
            mega_o_scales,
            mega_host_bias: flag("DX_MEGA_HOST_BIAS"),
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
            dims: d,
            vision_token: None,
            vision_embeds: Vec::new(),
            vision_cursor: 0,
            deepstack: Vec::new(),
            mrope: None,
            rotary_base: Vec::new(),
            conv_past: Vec::new(),
        };
        decoder.layers = build_layers(&decoder.dims, &conv_filters, compact);
        decoder.check_bank()?;
        Ok(decoder)
    }

    /// Load a batched-prefill-only causal embedding model (`pXX_{qkv,o,mlp_in,mlp_out}.dxnn` or
    /// `pXX_{qkv,o,ffn2}.dxnn`) with no LM head or single-token decode graphs.
    pub fn open_embed(pack: &Path, graphs: &Path, context: usize, device: DeviceOptions) -> Result<Self> {
        Self::open_embed_inner(pack, graphs, context, None, device)
    }

    /// Like [`Decoder::open_embed`], checking the activation plane count before opening the device
    /// so `--planes 1` refuses a pack with two-plane `Projection2` graphs immediately.
    pub fn open_embed_with_planes(
        pack: &Path,
        graphs: &Path,
        context: usize,
        planes: u8,
        device: DeviceOptions,
    ) -> Result<Self> {
        if !(1..=2).contains(&planes) {
            return Err(Error::range("activation planes must be 1 or 2"));
        }
        Self::open_embed_inner(pack, graphs, context, Some(planes), device)
    }

    fn open_embed_inner(
        pack: &Path,
        graphs: &Path,
        context: usize,
        planes: Option<u8>,
        device: DeviceOptions,
    ) -> Result<Self> {
        let d = Dimensions::load(pack, context)?;
        let pf = PrefillPlan::detect_embed(graphs, &d)?;
        if pf.paths.is_empty() {
            return Err(Error::invalid(format!("incomplete prefill graphs for embed mode in {}", graphs.display())));
        }
        if planes == Some(2) && pf.ffn2 {
            return Err(Error::runtime("two activation planes need the unfused batched prefill graphs"));
        }
        crate::check_quant(pack, &[graphs], pf.paths.iter())?;
        let (pf_rows, encoded) = inspect_embed_graphs(&pf.paths, &d, pf.ffn2, planes)?;
        let compact = pf.ffn2;
        let scales = positive(&pack.join("balanced.f32"), d.scale_count(compact))?;
        let embedding = Table16::open(&pack.join("embed_head.f16"), d.vocab, d.width)?;
        let norms = floats(&pack.join("norms.f32"), d.norm_count())?;
        let qkv_scales = if d.zoo { Vec::new() } else { positive(&pack.join("qkv_scales.f32"), d.layers * 3)? };
        let rotary = rotary_table(pack, &d)?;
        let bias_file = pack.join("qkv_bias.f32");
        let qkv_bias = if bias_file.exists() {
            if d.conv_layers() != 0 {
                return Err(invalid(&bias_file));
            }
            floats(&bias_file, d.layers * d.qkv_width())?
        } else {
            Vec::new()
        };
        let conv_filters = load_conv_filters(pack, &d)?;
        let outliers = load_outliers(pack, &d)?;

        let plan = SessionPlan::open(&pf.paths)?;
        plan.memory_for(device.submission, &[], None)?;
        let session =
            plan.with_weight_verification(device.verify_shared_weights).load(device.submission, device.spin_us)?;
        let max_op = d.qkv_width().max(if d.filter > 0 { 3 * d.width } else { 0 });
        let max_out = d.query_width().max(d.width);
        let pf_scales = prefill_scales(pack, &d, compact)?;
        let prefill_bank = pf.paths.clone();
        let prefill = PrefillBufs {
            rows: pf_rows,
            lanes: None,
            pipeline_path: None,
            loaded: Default::default(),
            first_graph: 0,
            ffn2: pf.ffn2,
            paths: pf.paths,
            layers: pf.layers,
            groups: pf.groups,
            scales: pf_scales,
            h: vec![0.0; pf_rows * d.width],
            n: vec![0.0; pf_rows * d.width],
            op: vec![0.0; pf_rows * max_op],
            attn: vec![0.0; pf_rows * max_out],
            proj: vec![0.0; pf_rows * d.width],
            gu: vec![0.0; pf_rows * 2 * d.ffn],
            pr: vec![0.0; pf_rows * d.ffn],
            gain: vec![0.0; pf_rows],
            masked: if outliers.is_some() { vec![0.0; pf_rows * d.ffn] } else { Vec::new() },
            extra: if outliers.is_some() { vec![0.0; pf_rows * d.width] } else { Vec::new() },
            planes: 1,
            res: Vec::new(),
            res_y: Vec::new(),
            encoded,
            row_band: Vec::new(),
            positions: Vec::new(),
        };

        let mut decoder = Self {
            down: None,
            npu_attn: None,
            step_a: None,
            embedding,
            norms,
            qkv_scales,
            scales,
            rotary,
            qkv_bias,
            head_scale: Vec::new(),
            extra: if outliers.is_some() { vec![0.0; d.width] } else { Vec::new() },
            outliers,
            layers: Vec::with_capacity(d.layers),
            hidden: vec![0.0; d.width],
            normalized: vec![0.0; d.width],
            qkv: vec![0.0; max_op],
            attention: vec![0.0; max_out],
            projected: vec![0.0; d.width],
            probabilities: vec![0.0; d.context * d.heads],
            scaled: vec![0.0; d.width.max(d.query_width()).max(d.ffn)],
            gate_up: vec![0.0; 2 * d.ffn],
            product: vec![0.0; d.ffn],
            logits: Vec::new(),
            session: Some(session),
            swapped_decode_packing: None,
            decode_resident: false,
            prefill_bank,
            device,
            head_offset: usize::MAX,
            prefill,
            batch: false,
            fast: false,
            kv_dtype: KvDtype::Fp32,
            async_reap: dx_rt::DEFAULT_ASYNC_REAP,
            pool: None,
            spin_kv: None,
            threads: 1,
            decode: DecodePlan::default(),
            mega_o_scales: Vec::new(),
            mega_host_bias: false,
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
            dims: d,
            vision_token: None,
            vision_embeds: Vec::new(),
            vision_cursor: 0,
            deepstack: Vec::new(),
            mrope: None,
            rotary_base: Vec::new(),
            conv_past: Vec::new(),
        };
        decoder.layers = build_layers(&decoder.dims, &conv_filters, compact);
        decoder.check_embed_bank()?;
        if let Some(p) = planes {
            decoder.set_activation_planes(p)?;
        }
        Ok(decoder)
    }

    fn check_embed_bank(&self) -> Result<()> {
        let d = &self.dims;
        let rows = self.prefill.rows;
        let specs = embed_graph_dims(d, self.prefill.ffn2);
        let expected_graphs = specs.len();
        if self.session()?.residency().graphs != expected_graphs {
            return Err(Error::runtime(format!(
                "embed session loaded {} graphs, expected {expected_graphs}",
                self.session()?.residency().graphs
            )));
        }
        for (graph, &(in_width, out_width, _)) in specs.iter().enumerate() {
            self.check_prefill_io(graph, rows, in_width, out_width)?;
        }
        Ok(())
    }

    fn check_prefill_io(&self, graph: usize, rows: usize, in_width: usize, out_width: usize) -> Result<()> {
        let m = self.session()?.model(graph)?;
        let ok = match self.prefill.encoded.get(graph).and_then(Option::as_ref) {
            Some(VlaRowInput::Projection2 { .. }) => check_projection2_rows(m, rows, in_width, out_width),
            Some(VlaRowInput::Single(_)) => false,
            None => crate::prefill::check_rows(m, rows, in_width, out_width),
        };
        if !ok {
            return Err(Error::runtime(format!("prefill graph {graph} tensor size or row mismatch")));
        }
        Ok(())
    }

    /// Run causal batched prefill over `tokens`, apply the final RMSNorm to the last token's
    /// hidden state, and return the L2-normalized embedding vector of length `dims.width`.
    /// INT8 activation planes for batched prefill projections: 1 (default) or 2. Two planes run
    /// each FP32 projection graph a second time on the input's rounding residual (or submit a
    /// `Projection2` FORMATTED INT8 graph once with both planes packed), leaving about 15 bits of
    /// activation precision.
    pub fn set_activation_planes(&mut self, planes: u8) -> Result<()> {
        if !(1..=2).contains(&planes) {
            return Err(Error::range("activation planes must be 1 or 2"));
        }
        let (d, p) = (&self.dims, &mut self.prefill);
        if planes == 2 {
            if !p.groups.is_empty() {
                return Err(Error::runtime("two activation planes are unsupported with split prefill graphs"));
            }
            if p.rows == 0 || p.ffn2 {
                return Err(Error::runtime("two activation planes need the unfused batched prefill graphs"));
            }
            let has_fp32 = p.encoded.is_empty() || p.encoded.iter().any(Option::is_none);
            if has_fp32 {
                p.res = vec![0.0; p.rows * d.width.max(d.query_width()).max(d.ffn)];
                let max_op = d.qkv_width().max(if d.filter > 0 { 3 * d.width } else { 0 });
                p.res_y = vec![0.0; p.rows * max_op.max(d.width).max(2 * d.ffn)];
            } else {
                p.res = Vec::new();
                p.res_y = Vec::new();
            }
        } else {
            if let Some(name) = p.first_projection2_name() {
                return Err(Error::invalid(format!(
                    "--planes 1 cannot run two-plane Projection2 graph {name} (use --planes 2)"
                )));
            }
            p.res = Vec::new();
            p.res_y = Vec::new();
        }
        p.planes = planes;
        Ok(())
    }

    pub fn embed(&mut self, tokens: &[i64], timing: &mut Timing) -> Result<Vec<f32>> {
        if tokens.is_empty() || tokens.len() > self.dims.context {
            return Err(Error::range("invalid embedding token count"));
        }
        if self.prefill.rows == 0 {
            return Err(Error::runtime("batched prefill unavailable for embedding"));
        }
        self.prefill.check_planes_compat()?;
        self.conv_past.fill(0.0);
        self.prefill_with_plan(tokens, &PromptPlan::empty(), 0, false, timing, None)?;
        let w = self.dims.width;
        let final_norm = self.norms.len() - w;
        self.cur_pos = Some((tokens.len() - 1) as u32);
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "final_rms_norm",
                None,
                self.cur_pos,
            );
            rms_mode(self.fast, &self.hidden, &self.norms[final_norm..], &mut self.normalized, self.dims.epsilon);
        }
        Ok(l2_normalize(&self.normalized))
    }

    /// Embed several texts that together fit one batched-prefill frame, one vector per text.
    /// Projections work row by row. Attention runs text by text from position 0: each text
    /// overwrites the layer's KV cache and reads only the positions it has written, so every
    /// vector equals the one [`Decoder::embed`] returns for that text alone.
    pub fn embed_frame(&mut self, texts: &[&[i64]], timing: &mut Timing) -> Result<Vec<Vec<f32>>> {
        let rows = self.prefill.rows;
        if rows == 0 {
            return Err(Error::runtime("batched prefill unavailable for embedding"));
        }
        self.prefill.check_planes_compat()?;
        let count: usize = texts.iter().map(|t| t.len()).sum();
        if texts.is_empty() || texts.iter().any(|t| t.is_empty() || t.len() > self.dims.context) || count > rows {
            return Err(Error::range("packed texts must be non-empty and fit the context and one prefill frame"));
        }
        if texts.iter().any(|t| t.iter().any(|&k| k < 0 || k >= self.dims.vocab as i64)) {
            return Err(Error::range("invalid token"));
        }
        if self.spin_kv.is_some() || self.dims.conv_layers() != 0 {
            return Err(Error::invalid("packed embedding needs attention-only layers and an fp32 or bf16 KV cache"));
        }
        if self.decode_resident && !self.prefill_bank.is_empty() {
            self.swap_bank(false)?;
        }
        let last_rows = self.start_frame(texts);
        let run = (0..self.dims.layers).try_for_each(|i| self.prefill_layer(i, 0, count, timing));
        self.prefill.positions.clear();
        run?;
        Ok(self.frame_vectors(&last_rows))
    }

    /// Write the token embeddings and row positions of a packed frame; returns each text's last row.
    fn start_frame(&mut self, texts: &[&[i64]]) -> Vec<usize> {
        let rows = self.prefill.h.chunks_exact_mut(self.dims.width);
        for (dst, &token) in rows.zip(texts.iter().copied().flatten()) {
            for (h, &bits) in dst.iter_mut().zip(self.embedding.row(token as usize)) {
                *h = f16(bits);
            }
        }
        self.cur_pos = Some(0);
        let (positions, last_rows) = frame_layout(&texts.iter().map(|t| t.len()).collect::<Vec<_>>());
        self.prefill.positions = positions;
        last_rows
    }

    /// Final RMSNorm and L2 normalisation of the given frame rows.
    fn frame_vectors(&mut self, rows: &[usize]) -> Vec<Vec<f32>> {
        let w = self.dims.width;
        let final_norm = self.norms.len() - w;
        let mut out = Vec::with_capacity(rows.len());
        for &r in rows {
            let last = &self.prefill.h[r * w..(r + 1) * w];
            rms_mode(self.fast, last, &self.norms[final_norm..], &mut self.normalized, self.dims.epsilon);
            out.push(l2_normalize(&self.normalized));
        }
        out
    }

    fn session(&self) -> Result<&Session> {
        self.session.as_ref().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))
    }

    fn check_io(&self, graph: usize, input: usize, output: usize) -> Result<()> {
        let m = self.session()?.model(graph)?;
        let in_elems: usize = m.inputs.iter().map(|t| t.elements()).sum();
        if m.inputs.is_empty()
            || m.inputs.iter().any(|t| t.dtype != DType::F32)
            || in_elems != input
            || m.outputs.len() != 1
            || m.outputs[0].dtype != DType::F32
            || m.outputs[0].elements() < output
        {
            return Err(Error::runtime(format!("projection tensor size or type mismatch for graph {graph}")));
        }
        Ok(())
    }

    fn check_fused(&self, graph: usize, input: usize, output: usize) -> Result<()> {
        self.check_io(graph, input, output)?;
        let m = self.session()?.model(graph)?;
        if m.inputs.len() != 1 || m.outputs[0].elements() != output {
            return Err(Error::runtime(format!("unexpected fused graph layout at {graph}")));
        }
        Ok(())
    }

    fn check_sharded_io(&self, first: usize, shards: usize, input: usize, total_output: usize) -> Result<()> {
        let mut sum = 0usize;
        for s in 0..shards {
            let graph = first + s;
            let m = self.session()?.model(graph)?;
            let in_elems: usize = m.inputs.iter().map(|t| t.elements()).sum();
            if m.inputs.len() != 1
                || m.inputs[0].dtype != DType::F32
                || in_elems != input
                || m.outputs.len() != 1
                || m.outputs[0].dtype != DType::F32
                || m.outputs[0].rows != 1
                || m.outputs[0].elements() == 0
            {
                return Err(Error::runtime(format!("sharded projection tensor mismatch for graph {graph}")));
            }
            if sum >= total_output {
                return Err(Error::runtime(format!("extra sharded output graph at {graph}")));
            }
            sum += m.outputs[0].elements();
        }
        if sum < total_output {
            return Err(Error::runtime(format!(
                "sharded projection starting at {first} outputs {sum} < {total_output}"
            )));
        }
        Ok(())
    }

    fn rebuild_spin_kv(&mut self) -> Result<()> {
        let kv = self.dims.context * self.dims.kv_width();
        let d = &self.dims;
        let has_attn = d.layers > d.conv_layers();
        match self.kv_dtype {
            KvDtype::Fp32 => {
                let use_spin = self.threads >= 2
                    && (self.prefill.rows == 0 || !self.prefill.groups.is_empty())
                    && has_attn
                    && d.head_dim.is_multiple_of(4);
                self.spin_kv = if use_spin {
                    let qk_norms = self.gather_qk_norms();
                    let o_scales = self.gather_mega_o_scales();
                    SpinKvPool::new_fp32_with_scales(
                        &d.convolution,
                        d.context,
                        d.kv_heads,
                        d.heads,
                        d.head_dim,
                        self.threads,
                        qk_norms,
                        d.epsilon,
                        o_scales,
                        self.fast,
                    )
                } else {
                    None
                };
                for layer in &mut self.layers {
                    if layer.conv.is_none() && kv > 0 {
                        if self.spin_kv.is_some() {
                            layer.keys = Vec::new();
                            layer.values = Vec::new();
                        } else if layer.keys.is_empty() {
                            layer.keys.resize(kv, 0.0);
                            layer.values.resize(kv, 0.0);
                        }
                    }
                    layer.keys_bf16 = Vec::new();
                    layer.values_bf16 = Vec::new();
                }
            }
            KvDtype::Bf16 => {
                self.spin_kv = None;
                for layer in &mut self.layers {
                    if layer.conv.is_none() && kv > 0 {
                        layer.keys = Vec::new();
                        layer.values = Vec::new();
                        if layer.keys_bf16.is_empty() {
                            layer.keys_bf16.resize(kv, 0);
                            layer.values_bf16.resize(kv, 0);
                        }
                    }
                }
            }
            KvDtype::Int8 => {
                let qk_norms = self.gather_qk_norms();
                let o_scales = self.gather_mega_o_scales();
                let pool = SpinKvPool::new_with_scales(
                    &d.convolution,
                    d.context,
                    d.kv_heads,
                    d.heads,
                    d.head_dim,
                    self.threads,
                    qk_norms,
                    d.epsilon,
                    o_scales,
                );
                if pool.is_none() && has_attn {
                    return Err(Error::invalid(
                        "--kv-dtype int8 requires attention head_dim to be a positive multiple of 4",
                    ));
                }
                self.spin_kv = pool;
                for layer in &mut self.layers {
                    if layer.conv.is_none() && kv > 0 {
                        layer.keys = Vec::new();
                        layer.values = Vec::new();
                        layer.keys_bf16 = Vec::new();
                        layer.values_bf16 = Vec::new();
                    }
                }
            }
        }
        Ok(())
    }

    fn gather_mega_o_scales(&self) -> Vec<f32> {
        if self.mega_o_scales.is_empty() {
            return Vec::new();
        }
        let q = self.dims.query_width();
        let mut out = Vec::new();
        for (i, &is_conv) in self.dims.convolution.iter().enumerate() {
            if !is_conv && (i + 1) * q <= self.mega_o_scales.len() {
                out.extend_from_slice(&self.mega_o_scales[i * q..(i + 1) * q]);
            }
        }
        out
    }

    /// Register active session graphs and resident footprint with the attached profiler.
    fn sync_profiler_graphs(&mut self) {
        let enabled = self.profiler.is_some();
        if let Some(session) = self.session.as_mut() {
            session.set_exec_timing(enabled);
        }
        let Some(prof) = self.profiler.as_deref() else {
            self.graph_names.clear();
            return;
        };
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let stem =
            |p: &Path| p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "graph".to_owned());
        let mut names = Vec::new();
        if self.decode_resident {
            names.extend(self.decode.paths.iter().map(|p| stem(p)));
            if self.prefill_bank.is_empty() && !self.prefill.paths.is_empty() {
                names.extend(self.prefill.paths.iter().map(|p| stem(p)));
                if self.decode.fused_head {
                    names.extend(self.decode.head_paths.iter().map(|p| stem(p)));
                }
            }
        } else {
            names.extend(self.prefill_bank.iter().map(|p| stem(p)));
        }
        for (i, name) in names.iter().enumerate() {
            if let Ok(m) = session.model(i) {
                prof.register_graph(GraphMeta::from_model(name.as_str(), m));
            }
        }
        // Aggregate LM-head shard bytes so batched `EXEC_BATCH` head calls report exact DRAM traffic.
        let shards = self.dims.head_shards();
        if shards > 0 && self.head_offset.checked_add(shards).is_some_and(|end| end <= session.residency().graphs) {
            let mut meta = GraphMeta {
                name: "head_batch".into(),
                is_batch: true,
                batch_graphs: shards as u32,
                ..GraphMeta::default()
            };
            for s in 0..shards {
                if let Ok(m) = session.model(self.head_offset + s) {
                    meta.weight_bytes = meta.weight_bytes.saturating_add(u64::from(m.weight.size));
                    meta.rmap_bytes = meta.rmap_bytes.saturating_add(u64::from(m.rmap.size));
                    if s == 0 {
                        meta.input_bytes = u64::from(m.input_bytes);
                    }
                    meta.output_bytes = meta.output_bytes.saturating_add(u64::from(m.output_bytes));
                    meta.commands = meta.commands.saturating_add(m.commands);
                }
            }
            prof.register_graph(meta);
        }
        prof.set_resident_bytes(session.residency().device_bytes);
        self.graph_names = names;
    }

    /// Check shared weights before retiring a graph bank and after loading its replacement.
    pub fn verify_weight_bank_swaps(&mut self) {
        self.device.verify_shared_weights = true;
    }

    fn gather_qk_norms(&self) -> Vec<f32> {
        let d = &self.dims;
        if !d.qk_norm {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((d.layers - d.conv_layers()) * 2 * d.head_dim);
        for (i, layer) in self.layers.iter().enumerate() {
            if !d.convolution[i] {
                let base = layer.norm + 2 * d.width;
                out.extend_from_slice(&self.norms[base..base + 2 * d.head_dim]);
            }
        }
        out
    }

    fn check_bank(&mut self) -> Result<()> {
        let d = &self.dims;
        if self.decode_resident {
            if !self.decode.chains.is_empty() {
                let vocab_pad = d.vocab.div_ceil(64) * 64;
                let max_attn = d.layers - d.conv_layers();
                let mut attn_chains = 0usize;
                for (graph, ch) in self.decode.chains.iter().enumerate() {
                    if let Some(ai) = ch.attn_layer {
                        if ai >= d.layers || d.convolution[ai] {
                            return Err(Error::invalid(format!("chains.txt[{graph}]: invalid attention layer {ai}")));
                        }
                        attn_chains += 1;
                    }
                    for &cl in &ch.conv_layers {
                        if cl >= d.layers || !d.convolution[cl] {
                            return Err(Error::invalid(format!("chains.txt[{graph}]: invalid convolution layer {cl}")));
                        }
                    }
                    if ch.next_rows > self.qkv.len() {
                        return Err(Error::invalid(format!(
                            "chains.txt[{graph}]: next_rows {} exceeds buffer {}",
                            ch.next_rows,
                            self.qkv.len()
                        )));
                    }
                    let q_in = if ch.attn_layer.is_some() { d.query_width() } else { 0 };
                    let next_pad = if ch.next_rows > 0 {
                        ch.next_rows
                            .div_ceil(64)
                            .checked_mul(64)
                            .ok_or_else(|| Error::invalid(format!("chains.txt[{graph}]: next_rows overflow")))?
                    } else {
                        0
                    };
                    let conv_elems = ch
                        .conv_layers
                        .len()
                        .checked_mul(d.width)
                        .ok_or_else(|| Error::invalid(format!("chains.txt[{graph}]: conv count overflow")))?;
                    let expected_in = q_in
                        .checked_add(d.width)
                        .and_then(|v| v.checked_add(conv_elems))
                        .ok_or_else(|| Error::invalid(format!("chains.txt[{graph}]: input size overflow")))?;
                    let fused_last = self.decode.fused_head && graph + 1 == self.decode.chains.len();
                    let expected_out = if fused_last {
                        vocab_pad.checked_add(conv_elems)
                    } else {
                        next_pad.checked_add(d.width).and_then(|v| v.checked_add(conv_elems))
                    }
                    .ok_or_else(|| Error::invalid(format!("chains.txt[{graph}]: output size overflow")))?;
                    self.check_fused(graph, expected_in, expected_out)?;
                }
                if attn_chains > max_attn {
                    return Err(Error::invalid(format!(
                        "chains.txt has {attn_chains} attention chains, model has {max_attn} attention layers"
                    )));
                }
            } else {
                if self.decode.mega && self.step_a.is_none() {
                    self.check_io(0, d.width, d.qkv_width())?;
                }
                for (i, layer) in self.decode.layers.iter().enumerate() {
                    let graph = layer.first;
                    if self.decode.hybrid_mega {
                        let next_is_attn = i + 1 < d.layers && !d.convolution[i + 1];
                        let next = if next_is_attn { d.qkv_width().div_ceil(64) * 64 } else { 0 };
                        if d.convolution[i] {
                            let in_elems: usize =
                                self.session()?.model(graph)?.inputs.iter().map(|t| t.elements()).sum();
                            let expected =
                                if in_elems == 4 * d.width && d.filter == 4 { 4 * d.width } else { 2 * d.width };
                            self.check_fused(graph, expected, next + 2 * d.width)?;
                        } else {
                            self.check_fused(graph, d.query_width() + d.width, next + d.width)?;
                        }
                        continue;
                    }
                    if self.decode.mega {
                        let next = if i + 1 == d.layers || layer.next_qkv.is_some() { 0 } else { d.qkv_width() };
                        if self.decode.split_mega {
                            self.check_fused(graph, d.query_width() + d.width, d.ffn + d.width)?;
                            self.check_fused(graph + 1, d.ffn + d.width, next + d.width)?;
                        } else {
                            let expected_out = if self.decode.fused_head && i + 1 == d.layers {
                                d.vocab.div_ceil(64) * 64
                            } else {
                                next + d.width
                            };
                            self.check_fused(graph, d.query_width() + d.width, expected_out)?;
                            if let Some(q_idx) = layer.next_qkv {
                                self.check_io(q_idx, d.width, d.qkv_width())?;
                            }
                        }
                        continue;
                    }
                    let ffn = if layer.shortconv {
                        self.check_fused(graph, 2 * d.width, 2 * d.width)?;
                        graph + 1
                    } else {
                        let o_graph = if layer.qkv_shards > 1 {
                            self.check_sharded_io(graph, layer.qkv_shards, d.width, d.operator_in(i))?;
                            graph + layer.qkv_shards
                        } else {
                            self.check_io(graph, d.width, d.operator_in(i))?;
                            graph + 1
                        };
                        if layer.o_shards > 1 {
                            self.check_sharded_io(o_graph, layer.o_shards, d.operator_out(i), d.width)?;
                            o_graph + layer.o_shards
                        } else {
                            self.check_io(o_graph, d.operator_out(i), d.width)?;
                            o_graph + 1
                        }
                    };
                    if layer.fused_ffn {
                        if layer.ffn_shards > 1 {
                            for s in 0..layer.ffn_shards {
                                self.check_fused(ffn + s, d.width, d.width)?;
                            }
                        } else {
                            self.check_fused(ffn, d.width, d.width)?;
                        }
                    } else {
                        self.check_io(ffn, d.width, 2 * d.ffn)?;
                        self.check_io(ffn + 1, d.ffn, d.width)?;
                    }
                }
            }
        }
        if let Some(sa) = &self.step_a {
            for s in 0..d.head_shards() {
                self.check_io(sa.argmax_head_offset + s, d.width, STEP_A_ARGMAX_CHANNELS)?;
            }
            if let Some(hn) = sa.head_norm_graph {
                self.check_io(hn, d.width, d.width)?;
            }
            if let Some(red) = sa.argmax_reduce_graph {
                let p = d.head_shards().next_multiple_of(STEP_A_ARGMAX_CHANNELS);
                self.check_io(red, 2 * p, STEP_A_ARGMAX_CHANNELS)?;
            }
            if !sa.has_logits_head {
                self.logits.resize(d.vocab, 0.0);
                return Ok(());
            }
        }
        if self.decode_resident && self.decode.fused_head && self.head_offset >= self.session()?.residency().graphs {
            self.logits.resize(d.vocab, 0.0);
            return Ok(());
        }
        // EXEC_BATCH concatenates physical outputs. The last shard may include padding.
        let mut total = 0;
        for s in 0..d.head_shards() {
            let graph = self.head_offset + s;
            self.check_io(graph, d.width, d.shard.min(d.vocab - total))?;
            let m = self.session()?.model(graph)?;
            let n = m.outputs[0].elements();
            if m.inputs.len() != 1 || n > d.shard {
                return Err(Error::runtime(format!("unexpected LM head shard {s}")));
            }
            total += n;
        }
        self.logits.resize(total, 0.0);
        Ok(())
    }

    fn ensure_decode_bank(&mut self) -> Result<()> {
        if !self.decode_resident {
            self.swap_bank(true)?;
        }
        Ok(())
    }

    fn swap_bank(&mut self, decode: bool) -> Result<()> {
        let swap_start = self.profiler.as_deref().map(Profiler::now_us);
        let start = Instant::now();
        // Release the old bank's file before opening the device to upload the next bank.
        if let Some(session) = self.session.take()
            && self.device.verify_shared_weights
        {
            session.close_and_verify_shared_weights()?.check("exit")?;
        }
        let paths = if decode { &self.decode.paths } else { &self.prefill_bank };
        let groups = if decode { &self.decode.groups } else { &self.prefill.groups };
        let first = &self.prefill.loaded[usize::from(decode)];
        let plan = open_plan(paths, !first.is_empty())?;
        check_unchanged(paths, plan.models(), first)?;
        let plan = if decode { plan.with_packed_groups(&self.decode.packed_groups(), u64::MAX)? } else { plan };
        plan.memory_for(self.device.submission, groups, None)?;
        let plan = plan.with_weight_verification(self.device.verify_shared_weights);
        let mut session = if groups.is_empty() {
            plan.load(self.device.submission, self.device.spin_us)?
        } else {
            plan.load_with_groups(self.device.submission, self.device.spin_us, groups)
                .map_err(|err| name_unreadable(paths, err))?
        };
        if decode && self.swapped_decode_packing.is_some_and(|expected| expected != session.packed_group_status()) {
            return Err(Error::runtime("decode bank packed layout changed after startup"));
        }
        if self.device.verify_shared_weights {
            session.post_load_weight_report()?.check("post_load")?;
        }
        session.set_async_reap(self.async_reap);
        let r = session.residency();
        if decode {
            eprintln!(
                "{}prefill_swap_ms={:.3} decode_device_bytes={} decode_graphs={} decode_batch_capacity={}",
                if dx_rt::SIMULATED { "sim_" } else { "" },
                ms(start),
                r.device_bytes,
                r.graphs,
                if self.batch { r.batch_capacity } else { 0 }
            );
        }
        self.session = Some(session);
        self.decode_resident = decode;
        self.head_offset =
            if decode { self.decode.head_offset } else { self.prefill_bank.len() - self.dims.head_shards() };
        if let Err(err) = self.check_bank() {
            // Don't leave a bank that failed its check in use: the next call loads and checks it again.
            self.session = None;
            self.decode_resident = !decode;
            return Err(err);
        }
        if let (Some(prof), Some(s_us)) = (self.profiler.as_deref(), swap_start) {
            prof.record_host_op(
                HostOpKind::BankSwap,
                if decode { "bank_swap_decode" } else { "bank_swap_prefill" },
                s_us,
                start.elapsed().as_secs_f64() * 1_000_000.0,
                None,
                self.cur_pos,
            );
        }
        if self.profiler.is_some() {
            self.sync_profiler_graphs();
        }
        Ok(())
    }

    pub fn dimensions(&self) -> &Dimensions {
        &self.dims
    }
}

/// L2-normalize a vector in f64 precision; returns zeros if the norm is zero or non-finite.
pub fn l2_normalize(src: &[f32]) -> Vec<f32> {
    let norm = src.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        src.iter().map(|&x| (f64::from(x) / norm) as f32).collect()
    } else {
        vec![0.0; src.len()]
    }
}

impl Decoder {
    /// Normalise `input` into the graph's transfer area, run the projection, and undo both
    /// scales while reading the output. `timing.runtime` covers this whole call.
    fn linear(&mut self, graph: usize, input: In, output: Out, scale: &mut usize, timing: &mut Timing) -> Result<()> {
        let src: &[f32] = match input {
            In::Normalized => &self.normalized,
            In::Attention(n) => &self.attention[..n],
            In::Product => &self.product,
            In::Scaled(n) => &self.scaled[..n],
        };
        let out: &mut [f32] = match output {
            Out::Qkv(m) => &mut self.qkv[..m],
            Out::Projected => &mut self.projected,
            Out::GateUp => &mut self.gate_up,
        };
        let (n, m) = (src.len(), out.len());
        let (in_scale, out_scale) = self.scales[*scale..*scale + n + m].split_at(n);
        let gain = Cell::new(0.0f32);
        let start = Instant::now();
        let (r, ()) = active(&mut self.session)?.run_f32_with(
            graph,
            |dst| gain.set(normalize(src, in_scale, dst)),
            |y| {
                let g = gain.get();
                for ((o, &p), &s) in out.iter_mut().zip(&y[..m]).zip(out_scale) {
                    *o = p * (s * g);
                }
            },
        )?;
        let wall_ms = ms(start);
        let fw_us = f64::from(r.inf_time);
        timing.runtime += wall_ms;
        timing.device += fw_us / 1000.0;
        if let Some(p) = self.profiler.as_deref() {
            let name = self.graph_names.get(graph).map_or("linear", String::as_str);
            crate::record_single_exec(
                p,
                self.session.as_ref().and_then(Session::last_exec),
                name,
                None,
                wall_ms * 1000.0,
                fw_us,
                self.cur_pos,
            );
        }
        *scale += n + m;
        Ok(())
    }

    /// Run a row-sharded projection concurrently across NPU cores via its pre-installed batch group,
    /// sharing one normalized input transfer and concatenating scaled shard outputs into `output`.
    fn linear_sharded(
        &mut self,
        first: usize,
        shards: usize,
        input: In,
        output: Out,
        scale: &mut usize,
        timing: &mut Timing,
    ) -> Result<()> {
        let (n, m_out) = (
            match input {
                In::Normalized => self.normalized.len(),
                In::Attention(len) => len,
                In::Product => self.product.len(),
                In::Scaled(len) => len,
            },
            match output {
                Out::Qkv(len) => len,
                Out::Projected => self.projected.len(),
                Out::GateUp => self.gate_up.len(),
            },
        );
        let (in_scale, out_scale) = self.scales[*scale..*scale + n + m_out].split_at(n);
        let mut fallback_scaled = Vec::new();
        let (x, gain): (&[f32], f32) = match input {
            In::Normalized => {
                let g = normalize(&self.normalized, in_scale, &mut self.scaled[..n]);
                (&self.scaled[..n], g)
            }
            In::Attention(len) => {
                let g = normalize(&self.attention[..len], in_scale, &mut self.scaled[..len]);
                (&self.scaled[..len], g)
            }
            In::Product => {
                let g = normalize(&self.product, in_scale, &mut self.scaled[..n]);
                (&self.scaled[..n], g)
            }
            In::Scaled(len) => {
                fallback_scaled.resize(len, 0.0);
                let g = normalize(&self.scaled[..len], in_scale, &mut fallback_scaled);
                (&fallback_scaled, g)
            }
        };
        let out: &mut [f32] = match output {
            Out::Qkv(len) => &mut self.qkv[..len],
            Out::Projected => &mut self.projected,
            Out::GateUp => &mut self.gate_up,
        };
        let start = Instant::now();
        let session = active(&mut self.session)?;
        let fw_us = if let Some(id) = session.group_of(first) {
            let (us, ()) = session.run_group_with(
                id,
                |m, buf| {
                    let t = m.inputs.first().ok_or_else(|| Error::runtime("missing sharded input tensor"))?;
                    t.pack_f32(x, buf).map_err(Error::from)
                },
                |models, buf, offsets| {
                    let mut pos = 0usize;
                    for (m, &base) in models.iter().zip(offsets) {
                        let o = m.outputs.first().ok_or_else(|| Error::runtime("missing sharded output tensor"))?;
                        let take = o.elements().min(m_out.saturating_sub(pos));
                        let at = base + o.offset as usize;
                        let bytes =
                            buf.get(at..at + take * 4).ok_or_else(|| Error::runtime("sharded output out of bounds"))?;
                        let y: &[f32] =
                            bytemuck::try_cast_slice(bytes).map_err(|_| Error::runtime("unaligned sharded output"))?;
                        for ((dst, &p), &s) in out[pos..pos + take].iter_mut().zip(y).zip(&out_scale[pos..pos + take]) {
                            *dst = p * (s * gain);
                        }
                        pos += take;
                    }
                    if pos != m_out {
                        return Err(Error::runtime("sharded projection output shorter than expected"));
                    }
                    Ok(())
                },
            )?;
            us as f64
        } else {
            let mut pos = 0usize;
            let mut us = 0.0f64;
            for s in 0..shards {
                let take = session.model(first + s)?.outputs[0].elements().min(m_out.saturating_sub(pos));
                let (r, ()) = session.run_f32_with(
                    first + s,
                    |dst| dst[..n].copy_from_slice(x),
                    |y| {
                        for ((dst, &p), &sc) in
                            out[pos..pos + take].iter_mut().zip(&y[..take]).zip(&out_scale[pos..pos + take])
                        {
                            *dst = p * (sc * gain);
                        }
                    },
                )?;
                us += f64::from(r.inf_time);
                pos += take;
            }
            if pos != m_out {
                return Err(Error::runtime("sharded projection output shorter than expected"));
            }
            us
        };
        let wall_ms = ms(start);
        timing.runtime += wall_ms;
        timing.device += fw_us / 1000.0;
        if let Some(p) = self.profiler.as_deref() {
            let bytes = self.session.as_ref().map(|s| sum_group_bytes(s, first, shards));
            let name = self.graph_names.get(first).map_or("linear_sharded", String::as_str);
            crate::record_exec_timing(
                p,
                self.session.as_ref().and_then(Session::last_exec),
                name,
                bytes,
                &self.graph_names,
                "linear_sharded",
                wall_ms * 1000.0,
                fw_us,
                self.cur_pos,
            );
        }
        *scale += n + m_out;
        Ok(())
    }

    /// Run a column-sharded fused FFN concurrently across NPU cores and sum the partial outputs in shard order.
    fn run_fused_ffn_sharded(&mut self, first: usize, shards: usize, scale: usize, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        scaled_input(&mut self.scaled[..w], &self.normalized[..w], &self.scales[scale..scale + w]);
        let x = &self.scaled[..w];
        let out = &mut self.projected[..w];
        let start = Instant::now();
        let session = active(&mut self.session)?;
        let fw_us = if let Some(id) = session.group_of(first) {
            let (us, ()) = session.run_group_with(
                id,
                |m, buf| {
                    let t = m.inputs.first().ok_or_else(|| Error::runtime("missing sharded ffn input tensor"))?;
                    t.pack_f32(x, buf).map_err(Error::from)
                },
                |models, buf, offsets| {
                    out.fill(0.0);
                    for (m, &base) in models.iter().zip(offsets) {
                        let o = m.outputs.first().ok_or_else(|| Error::runtime("missing sharded ffn output tensor"))?;
                        let at = base + o.offset as usize;
                        let bytes = buf
                            .get(at..at + w * 4)
                            .ok_or_else(|| Error::runtime("sharded ffn output out of bounds"))?;
                        let y: &[f32] = bytemuck::try_cast_slice(bytes)
                            .map_err(|_| Error::runtime("unaligned sharded ffn output"))?;
                        for (dst, &v) in out.iter_mut().zip(y) {
                            *dst += v;
                        }
                    }
                    Ok(())
                },
            )?;
            us as f64
        } else {
            out.fill(0.0);
            let mut us = 0.0f64;
            for s in 0..shards {
                let (r, ()) = session.run_f32_with(
                    first + s,
                    |dst| dst[..w].copy_from_slice(x),
                    |y| {
                        for (dst, &v) in out.iter_mut().zip(&y[..w]) {
                            *dst += v;
                        }
                    },
                )?;
                us += f64::from(r.inf_time);
            }
            us
        };
        let wall_ms = ms(start);
        timing.runtime += wall_ms;
        timing.device += fw_us / 1000.0;
        if let Some(p) = self.profiler.as_deref() {
            let bytes = self.session.as_ref().map(|s| sum_group_bytes(s, first, shards));
            let name = self.graph_names.get(first).map_or("ffn2_sharded", String::as_str);
            crate::record_exec_timing(
                p,
                self.session.as_ref().and_then(Session::last_exec),
                name,
                bytes,
                &self.graph_names,
                "ffn2_sharded",
                wall_ms * 1000.0,
                fw_us,
                self.cur_pos,
            );
        }
        Ok(())
    }

    /// The pack's Q/K/V undo factors and bias, as every attention path applies them.
    fn qkv_fixups(&mut self, index: usize, from_mega: bool) {
        let d = &self.dims;
        let (qw, kw) = (d.query_width(), d.kv_width());
        let qkv = &mut self.qkv[..d.qkv_width()];
        // Only standalone QKV projections use the pack's Q/K/V undo factors.
        if !from_mega && !self.qkv_scales.is_empty() {
            let undo = &self.qkv_scales[3 * index..3 * index + 3];
            let (q, rest) = qkv.split_at_mut(qw);
            let (k, v) = rest.split_at_mut(kw);
            for x in q {
                *x /= undo[0];
            }
            for (k, v) in k.iter_mut().zip(v.iter_mut()) {
                *k /= undo[1];
                *v /= undo[2];
            }
        }
        if (!from_mega || self.mega_host_bias) && !self.qkv_bias.is_empty() {
            let bias = &self.qkv_bias[index * d.qkv_width()..(index + 1) * d.qkv_width()];
            for (x, &b) in qkv.iter_mut().zip(bias) {
                *x += b;
            }
        }
    }

    /// Q/K RMSNorm and RoPE in place on the host.
    fn qk_norm_rope(&mut self, index: usize, position: usize) {
        let d = &self.dims;
        let (hd, qw, kw) = (d.head_dim, d.query_width(), d.kv_width());
        let norms = &self.norms[self.layers[index].norm + 2 * d.width..];
        let row = &self.rotary[position * hd..(position + 1) * hd];
        let (cos, sin) = row.split_at(hd / 2);
        let (queries, rest) = self.qkv[..d.qkv_width()].split_at_mut(qw);
        let keys = &mut rest[..kw];
        let _rope = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::Rope,
            "qk_norm_rope",
            Some(index as u32),
            Some(position as u32),
        );
        for q in queries.chunks_exact_mut(hd) {
            if d.qk_norm {
                if self.fast {
                    rms_in_place_fast(q, &norms[..hd], d.epsilon)
                } else {
                    rms_in_place(q, &norms[..hd], d.epsilon)
                }
            }
            rotate(q, cos, sin);
        }
        for k in keys.chunks_exact_mut(hd) {
            if d.qk_norm {
                if self.fast {
                    rms_in_place_fast(k, &norms[hd..2 * hd], d.epsilon)
                } else {
                    rms_in_place(k, &norms[hd..2 * hd], d.epsilon)
                }
            }
            rotate(k, cos, sin);
        }
    }

    /// The host prepares Q, K and V as the hybrid path does; the NPU
    /// writes K and V into its cache and returns the attention rows.
    fn npu_attention_layer(&mut self, index: usize, position: usize, timing: &mut Timing) -> Result<()> {
        self.qkv_fixups(index, false);
        self.qk_norm_rope(index, position);
        let (qw, kw) = (self.dims.query_width(), self.dims.kv_width());
        let npu = self.npu_attn.as_mut().expect("NPU attention");
        let session = self.session.as_mut().ok_or_else(|| Error::runtime("no device session"))?;
        let (q, rest) = self.qkv.split_at(qw);
        let (k, v) = rest.split_at(kw);
        let _attn = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::Attention,
            "npu_attention",
            Some(index as u32),
            Some(position as u32),
        );
        let start = Instant::now();
        let us = npu.attend(session, index, position, q, k, &v[..kw], &mut self.attention[..qw])?;
        timing.device += us as f64 / 1000.;
        timing.runtime += ms(start);
        Ok(())
    }

    fn attention_layer(&mut self, index: usize, position: usize, from_mega: bool) {
        self.qkv_fixups(index, from_mega);
        if matches!(self.kv_dtype, KvDtype::Int8 | KvDtype::Fp32)
            && let Some(skv) = self.spin_kv.as_mut()
        {
            let d = &self.dims;
            let (hd, qw, kw) = (d.head_dim, d.query_width(), d.kv_width());
            let row = &self.rotary[position * hd..(position + 1) * hd];
            let (cos, sin) = row.split_at(hd / 2);
            let (queries, rest) = self.qkv[..d.qkv_width()].split_at_mut(qw);
            let (keys, values) = rest.split_at_mut(kw);
            let label = if self.kv_dtype == KvDtype::Int8 { "attention_int8" } else { "attention_fp32" };
            let _attn = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::Attention,
                label,
                Some(index as u32),
                Some(position as u32),
            );
            skv.step_attend_rope(index, position, queries, keys, &values[..kw], cos, sin, &mut self.attention[..qw]);
            return;
        }
        self.qk_norm_rope(index, position);
        let d = &self.dims;
        let (hd, qw, kw) = (d.head_dim, d.query_width(), d.kv_width());
        let layer = &mut self.layers[index];
        let qkv = &mut self.qkv[..d.qkv_width()];
        let (queries, rest) = qkv.split_at_mut(qw);
        let (keys, values) = rest.split_at_mut(kw);
        let _attn = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::Attention,
            "attention",
            Some(index as u32),
            Some(position as u32),
        );
        // Head-major cache: one run of `context` rows per KV head.
        let block = d.context * hd;
        if self.kv_dtype == KvDtype::Bf16 && !layer.keys_bf16.is_empty() {
            for (h, (k, v)) in keys.chunks_exact(hd).zip(values[..kw].chunks_exact(hd)).enumerate() {
                let at = h * block + position * hd;
                for (dst, &src) in layer.keys_bf16[at..at + hd].iter_mut().zip(k) {
                    *dst = f32_to_bf16(src);
                }
                for (dst, &src) in layer.values_bf16[at..at + hd].iter_mut().zip(v) {
                    *dst = f32_to_bf16(src);
                }
            }
            match &self.pool {
                Some(pool)
                    if position + 1 >= crate::PARALLEL_POSITIONS
                        || (d.kv_heads >= 4 && hd >= 128 && position + 1 >= 96) =>
                {
                    attend_bf16_on(
                        pool,
                        queries,
                        &layer.keys_bf16,
                        &layer.values_bf16,
                        position + 1,
                        &mut self.probabilities,
                        &mut self.attention,
                        d.kv_heads,
                        hd,
                    )
                }
                _ => attend_bf16(
                    queries,
                    &layer.keys_bf16,
                    &layer.values_bf16,
                    &mut self.probabilities[..=position],
                    &mut self.attention,
                    d.kv_heads,
                    hd,
                ),
            }
        } else {
            for (h, (k, v)) in keys.chunks_exact(hd).zip(values[..kw].chunks_exact(hd)).enumerate() {
                let at = h * block + position * hd;
                layer.keys[at..at + hd].copy_from_slice(k);
                layer.values[at..at + hd].copy_from_slice(v);
            }
            match &self.pool {
                Some(pool) if position + 1 >= crate::PARALLEL_POSITIONS => attend_on(
                    pool,
                    queries,
                    &layer.keys,
                    &layer.values,
                    position + 1,
                    &mut self.probabilities,
                    &mut self.attention,
                    d.kv_heads,
                    hd,
                    self.fast,
                ),
                _ => attend(
                    queries,
                    &layer.keys,
                    &layer.values,
                    &mut self.probabilities[..=position],
                    &mut self.attention,
                    d.kv_heads,
                    hd,
                    self.fast,
                ),
            }
        }
    }

    fn short_conv(&mut self, index: usize, position: usize) {
        let _g = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::ShortConv,
            "short_conv",
            Some(index as u32),
            Some(position as u32),
        );
        let conv = self.layers[index].conv.as_mut().expect("convolution layer");
        conv.short_conv(position, &self.qkv, &mut self.attention[..self.dims.width]);
    }

    /// Step-A body forward pass: runs either the mega-block path (arena-chained `embed` ->
    /// `l00_norm_qkv` -> `stage_att` -> `l00_mega` -> `l01..l{L-1}_mega` with NPU `mega_o_scales`)
    /// or the per-layer path (`embed` -> `rmsnorm` -> existing per-layer projections with NPU
    /// `add_rmsnorm` replacing all host norms and residual adds). Writes `final_norm(h_L)` to
    /// `self.normalized`.
    fn forward_step_a(&mut self, token: usize, position: usize, time: &mut Timing) -> Result<()> {
        let is_mega = matches!(
            self.step_a.as_ref().ok_or_else(|| Error::invalid("Step-A mode is not active"))?.mode,
            StepARunMode::Mega { .. }
        );
        if is_mega {
            self.forward_step_a_mega(token, position, time)
        } else {
            self.forward_step_a_layers(token, position, time)
        }
    }

    fn forward_step_a_mega(&mut self, token: usize, position: usize, time: &mut Timing) -> Result<()> {
        let (w, q, n) = (self.dims.width, self.dims.query_width(), self.dims.qkv_width());
        let (
            embed_graph,
            l00_nq_graph,
            stage_graph,
            l00_mega_graph,
            embed_in_off,
            h0_off,
            att0_off,
            stage_in_off,
            o_scales_off,
            stride,
        ) = {
            let sa = self.step_a.as_ref().ok_or_else(|| Error::invalid("Step-A mode is not active"))?;
            let StepARunMode::Mega {
                l00_norm_qkv_graph,
                stage_att_graph,
                l00_mega_graph,
                stage_in_off,
                att0_off,
                o_scales_off,
            } = sa.mode
            else {
                return Err(Error::invalid("expected Mega Step-A mode"));
            };
            (
                sa.embed_graph,
                l00_norm_qkv_graph,
                stage_att_graph,
                l00_mega_graph,
                sa.embed_in_off,
                sa.h0_off,
                att0_off,
                stage_in_off,
                o_scales_off,
                sa.embed_stride,
            )
        };
        let row = (token as u64)
            .checked_mul(stride)
            .ok_or_else(|| Error::range("embedding table row offset overflow"))?;

        // 1. NPU embedding lookup: rebinds WEIGHT to token row, writes h0 into arena[h0_off..], 0 PCIe bytes.
        {
            let start = Instant::now();
            let us = active(&mut self.session)?.arena_call(
                ArenaCall { graph: embed_graph, input: embed_in_off, row: Some(row) },
                None,
                None,
            )?;
            time.runtime += ms(start);
            time.device += f64::from(us) / 1000.0;
        }

        // 2. Layer-0 fused RMSNorm + QKV: reads h0 directly from arena[h0_off..], returns only qkv_0.
        {
            let qkv_bytes = 4 * n;
            let buf = &mut self.step_a.as_mut().unwrap().io_bytes[..qkv_bytes];
            let start = Instant::now();
            let us = active(&mut self.session)?.arena_call(
                ArenaCall { graph: l00_nq_graph, input: h0_off, row: None },
                None,
                Some(buf),
            )?;
            time.runtime += ms(start);
            time.device += f64::from(us) / 1000.0;
            for (dst, chunk) in self.qkv[..n].iter_mut().zip(buf.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }

        // 3. Layer-0 host Q/K RMSNorm + RoPE + causal GQA attention -> att_0.
        self.attention_layer(0, position, true);

        // 4. Stage att_0 into arena[att0_off..h0_off] directly in front of device-resident h0.
        //    When mega_o_scales is present, stage_att.dxnn multiplies by layer-0 scales on NPU.
        {
            let att0_bytes = 4 * q;
            let buf = &mut self.step_a.as_mut().unwrap().io_bytes[..att0_bytes];
            buf.copy_from_slice(bytemuck::cast_slice::<f32, u8>(&self.attention[..q]));
            let start = Instant::now();
            let us = active(&mut self.session)?.arena_call(
                ArenaCall { graph: stage_graph, input: stage_in_off, row: o_scales_off },
                Some(buf),
                None,
            )?;
            time.runtime += ms(start);
            time.device += f64::from(us) / 1000.0;
        }

        // 5. Layer-0 mega block: reads [att_0 | h0] directly from arena[att0_off..], h0 never crossed PCIe.
        let single_layer = self.dims.layers == 1;
        {
            let out_elems = if single_layer { w } else { n + w };
            let out_bytes = 4 * out_elems;
            let buf = &mut self.step_a.as_mut().unwrap().io_bytes[..out_bytes];
            let start = Instant::now();
            let us = active(&mut self.session)?.arena_call(
                ArenaCall { graph: l00_mega_graph, input: att0_off, row: None },
                None,
                Some(buf),
            )?;
            time.runtime += ms(start);
            time.device += f64::from(us) / 1000.0;
            if single_layer {
                for (dst, chunk) in self.normalized[..w].iter_mut().zip(buf.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
                return Ok(());
            }
            let (qkv_raw, h_raw) = buf.split_at(4 * n);
            for (dst, chunk) in self.qkv[..n].iter_mut().zip(qkv_raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            for (dst, chunk) in self.hidden[..w].iter_mut().zip(h_raw.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }

        // 6. Layers 1..L-1: existing mega blocks, applying mega_o_scales on NPU via stage_att when present.
        let q_bytes = 4 * q;
        for i in 1..self.dims.layers {
            let last = i + 1 == self.dims.layers;
            let g_idx = self.decode.layers[i].first;
            self.attention_layer(i, position, true);
            if let Some(base_off) = o_scales_off {
                let row_off = base_off
                    .checked_add((i as u64) * (q_bytes as u64))
                    .ok_or_else(|| Error::range("mega_o_scales table row offset overflow"))?;
                let sa = self.step_a.as_mut().unwrap();
                sa.io_bytes[..q_bytes].copy_from_slice(bytemuck::cast_slice::<f32, u8>(&self.attention[..q]));
                let start = Instant::now();
                let us = active(&mut self.session)?.arena_call(
                    ArenaCall { graph: stage_graph, input: stage_in_off, row: Some(row_off) },
                    Some(&sa.io_bytes[..q_bytes]),
                    Some(&mut sa.io_out_bytes[..q_bytes]),
                )?;
                time.runtime += ms(start);
                time.device += f64::from(us) / 1000.0;
                for (dst, chunk) in self.attention[..q].iter_mut().zip(sa.io_out_bytes[..q_bytes].chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            let start = Instant::now();
            let (r, ()) = active(&mut self.session)?.run_f32_with(
                g_idx,
                |dst| mega_input(dst, &self.attention[..q], &[], &self.hidden),
                |y| {
                    if last {
                        self.normalized[..w].copy_from_slice(&y[..w]);
                    } else {
                        self.qkv[..n].copy_from_slice(&y[..n]);
                        self.normalized[..w].copy_from_slice(&y[n..n + w]);
                    }
                },
            )?;
            let wall_ms = ms(start);
            let fw_us = f64::from(r.inf_time);
            time.runtime += wall_ms;
            time.device += fw_us / 1000.0;
            if !last {
                std::mem::swap(&mut self.hidden, &mut self.normalized);
            }
        }
        Ok(())
    }

    /// Run `add_rmsnorm.dxnn` on NPU (`[self.hidden | self.projected] -> [self.normalized | self.hidden]`),
    /// rebinding `WEIGHT` to row `norm_row` of `rmsnorm_table.bin`.
    fn step_a_add_rmsnorm(&mut self, norm_row: usize, time: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let w_bytes = 4 * w;
        let (graph, input_off, row_off) = {
            let sa = self.step_a.as_mut().ok_or_else(|| Error::invalid("Step-A mode is not active"))?;
            let StepARunMode::Layers { add_rmsnorm_graph, rmsnorm_table_off, .. } = sa.mode else {
                return Err(Error::invalid("expected Layers Step-A mode"));
            };
            let buf = &mut sa.io_bytes[..2 * w_bytes];
            buf[..w_bytes].copy_from_slice(bytemuck::cast_slice::<f32, u8>(&self.hidden[..w]));
            buf[w_bytes..2 * w_bytes].copy_from_slice(bytemuck::cast_slice::<f32, u8>(&self.projected[..w]));
            let row_off = rmsnorm_table_off
                .checked_add((norm_row as u64) * (w_bytes as u64))
                .ok_or_else(|| Error::range("rmsnorm table row offset overflow"))?;
            (add_rmsnorm_graph, sa.h0_off, row_off)
        };
        let sa = self.step_a.as_mut().unwrap();
        let start = Instant::now();
        let us = active(&mut self.session)?.arena_call(
            ArenaCall { graph, input: input_off, row: Some(row_off) },
            Some(&sa.io_bytes[..2 * w_bytes]),
            Some(&mut sa.io_out_bytes[..2 * w_bytes]),
        )?;
        time.runtime += ms(start);
        time.device += f64::from(us) / 1000.0;
        let (norm_raw, h_raw) = sa.io_out_bytes[..2 * w_bytes].split_at(w_bytes);
        for (dst, chunk) in self.normalized[..w].iter_mut().zip(norm_raw.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for (dst, chunk) in self.hidden[..w].iter_mut().zip(h_raw.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(())
    }

    /// Per-layer Step-A body forward pass: moves embedding lookup (`embed.dxnn`) and all
    /// `2 * L + 1` RMSNorms + `2 * L` residual adds (`rmsnorm.dxnn`, `add_rmsnorm.dxnn`) onto NPU
    /// while executing existing per-layer projections (`lXX_qkv/o/ffn2/ffn/mlp_in/mlp_out/shortconv`)
    /// unchanged. Leaves `final_norm(h_L)` in `self.normalized`.
    fn forward_step_a_layers(&mut self, token: usize, position: usize, time: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let w_bytes = 4 * w;
        let (embed_graph, rmsnorm_graph, embed_in_off, h0_off, rmsnorm_table_off, stride) = {
            let sa = self.step_a.as_ref().ok_or_else(|| Error::invalid("Step-A mode is not active"))?;
            let StepARunMode::Layers { rmsnorm_graph, rmsnorm_table_off, .. } = sa.mode else {
                return Err(Error::invalid("expected Layers Step-A mode"));
            };
            (sa.embed_graph, rmsnorm_graph, sa.embed_in_off, sa.h0_off, rmsnorm_table_off, sa.embed_stride)
        };
        let row = (token as u64)
            .checked_mul(stride)
            .ok_or_else(|| Error::range("embedding table row offset overflow"))?;

        // 1. NPU embedding lookup -> arena[h0_off..] and self.hidden.
        {
            let sa = self.step_a.as_mut().unwrap();
            let start = Instant::now();
            let us = active(&mut self.session)?.arena_call(
                ArenaCall { graph: embed_graph, input: embed_in_off, row: Some(row) },
                None,
                Some(&mut sa.io_out_bytes[..w_bytes]),
            )?;
            time.runtime += ms(start);
            time.device += f64::from(us) / 1000.0;
            for (dst, chunk) in self.hidden[..w].iter_mut().zip(sa.io_out_bytes[..w_bytes].chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }

        // 2. Layer-0 pre-norm on NPU: reads h0 straight from arena[h0_off..] (0 H2D bytes).
        {
            let sa = self.step_a.as_mut().unwrap();
            let start = Instant::now();
            let us = active(&mut self.session)?.arena_call(
                ArenaCall { graph: rmsnorm_graph, input: h0_off, row: Some(rmsnorm_table_off) },
                None,
                Some(&mut sa.io_out_bytes[..w_bytes]),
            )?;
            time.runtime += ms(start);
            time.device += f64::from(us) / 1000.0;
            for (dst, chunk) in self.normalized[..w].iter_mut().zip(sa.io_out_bytes[..w_bytes].chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }

        // 3. Existing per-layer operators and FFNs, with every residual add + RMSNorm on NPU.
        for index in 0..self.dims.layers {
            let LayerGraphs { first, shortconv, fused_ffn, qkv_shards, o_shards, ffn_shards, next_qkv: _ } =
                self.decode.layers[index];
            let mut scale = self.layers[index].scale;
            let op_in = self.dims.operator_in(index);
            let op_out = self.dims.operator_out(index);
            let ffn = if shortconv {
                let conv = self.layers[index].conv.as_mut().expect("convolution layer");
                let prof = self.profiler.as_deref().map(|p| {
                    let name = self.graph_names.get(first).map_or("shortconv", String::as_str);
                    (p, name, self.cur_pos)
                });
                let projected = &mut self.projected[..w];
                conv.run(
                    active(&mut self.session)?,
                    first,
                    position,
                    &self.normalized,
                    &self.scales[scale..scale + w],
                    |y| projected.copy_from_slice(&y[..w]),
                    time,
                    prof,
                )?;
                scale += w + op_in + op_out + w;
                first + 1
            } else {
                if qkv_shards > 1 {
                    self.linear_sharded(first, qkv_shards, In::Normalized, Out::Qkv(op_in), &mut scale, time)?;
                } else {
                    self.linear(first, In::Normalized, Out::Qkv(op_in), &mut scale, time)?;
                }
                if self.dims.convolution[index] {
                    self.short_conv(index, position);
                } else if self.npu_attn.is_some() {
                    self.npu_attention_layer(index, position, time)?;
                } else {
                    self.attention_layer(index, position, false);
                }
                let o_graph = first + qkv_shards;
                if o_shards > 1 {
                    self.linear_sharded(o_graph, o_shards, In::Attention(op_out), Out::Projected, &mut scale, time)?;
                } else {
                    self.linear(o_graph, In::Attention(op_out), Out::Projected, &mut scale, time)?;
                }
                o_graph + o_shards
            };

            // Post-op residual add + post_norm[index] on NPU.
            self.step_a_add_rmsnorm(2 * index + 1, time)?;

            if fused_ffn {
                if ffn_shards > 1 {
                    self.run_fused_ffn_sharded(ffn, ffn_shards, scale, time)?;
                } else {
                    let before_rt = time.runtime;
                    let before_dev = time.device;
                    run_fused_ffn(
                        active(&mut self.session)?,
                        ffn,
                        &self.normalized,
                        &self.scales[scale..scale + w],
                        &mut self.projected,
                        time,
                    )?;
                    if let Some(p) = self.profiler.as_deref() {
                        let name = self.graph_names.get(ffn).map_or("fused_ffn", String::as_str);
                        crate::record_single_exec(
                            p,
                            self.session.as_ref().and_then(Session::last_exec),
                            name,
                            None,
                            (time.runtime - before_rt) * 1000.0,
                            (time.device - before_dev) * 1000.0,
                            self.cur_pos,
                        );
                    }
                }
            } else {
                self.linear(ffn, In::Normalized, Out::GateUp, &mut scale, time)?;
                {
                    let _g = Profiler::scope_host(
                        self.profiler.as_deref(),
                        HostOpKind::SwiGlu,
                        "swiglu",
                        Some(index as u32),
                        Some(position as u32),
                    );
                    let (gate, up) = self.gate_up.split_at(self.dims.ffn);
                    if self.fast {
                        swiglu_lfm3(gate, up, &mut self.product)
                    } else {
                        swiglu(gate, up, &mut self.product)
                    }
                }
                if let Some(rot) = self.down.as_mut() {
                    rot.rotate(active(&mut self.session)?, index, &mut self.product, time)?;
                }
                if let Some(o) = &self.outliers {
                    let ffn_w = self.dims.ffn;
                    {
                        let _g = Profiler::scope_host(
                            self.profiler.as_deref(),
                            HostOpKind::OutlierMatvec,
                            "outlier_k",
                            Some(index as u32),
                            Some(position as u32),
                        );
                        let (product, masked) = (&self.product, &mut self.scaled[..ffn_w]);
                        split_outliers(
                            product,
                            &self.scales[scale..scale + ffn_w],
                            o.k,
                            &o.weights,
                            index * ffn_w,
                            masked,
                            &mut self.extra,
                        );
                    }
                    self.linear(ffn + 1, In::Scaled(ffn_w), Out::Projected, &mut scale, time)?;
                    for (p, &e) in self.projected.iter_mut().zip(&self.extra) {
                        *p += e;
                    }
                } else {
                    self.linear(ffn + 1, In::Product, Out::Projected, &mut scale, time)?;
                }
            }

            // Post-FFN residual add + next in_norm (or final_norm on the last layer) on NPU.
            self.step_a_add_rmsnorm(2 * index + 2, time)?;
        }
        Ok(())
    }

    /// Greedy argmax executed on NPU: optional `head_norm.dxnn` (eliminating host `normalize`),
    /// `head00_argmax..head{S-1}_argmax.dxnn` (256 B per shard), and optional `argmax_reduce.dxnn`
    /// (eliminating host cross-shard argmax while keeping `(best_shard, best_local_idx)` exact in FP24).
    fn predict_argmax_npu(&mut self, timing: &mut Timing) -> Result<usize> {
        let (head, head_norm_graph, argmax_reduce_graph) = {
            let sa = self
                .step_a
                .as_ref()
                .ok_or_else(|| Error::invalid("Step-A argmax head requires --npu-step-a"))?;
            (sa.argmax_head_offset, sa.head_norm_graph, sa.argmax_reduce_graph)
        };
        let w = self.dims.width;
        let shards = self.dims.head_shards();
        let shard_size = self.dims.shard;
        let vocab = self.dims.vocab;
        let has_scale = !self.head_scale.is_empty();
        let start = Instant::now();
        let body_device = timing.device;

        // 1. Prepare head input (on NPU via head_norm.dxnn when present).
        if has_scale {
            if let Some(hn_graph) = head_norm_graph {
                let normalized = &self.normalized[..w];
                let scaled = &mut self.scaled[..w];
                let (r, ()) = active(&mut self.session)?.run_f32_with(
                    hn_graph,
                    |dst| dst.copy_from_slice(normalized),
                    |src| scaled.copy_from_slice(&src[..w]),
                )?;
                timing.device += f64::from(r.inf_time) / 1000.0;
            } else {
                let _ = normalize(&self.normalized, &self.head_scale, &mut self.scaled[..w]);
            }
        } else {
            self.scaled[..w].copy_from_slice(&self.normalized);
        }

        // 2. Run per-shard LM head + local argmax on NPU.
        let mut pairs = vec![(f32::NEG_INFINITY, 0.0f32); shards];
        if self.head_batched() {
            let input = &self.scaled[..w];
            let us = active(&mut self.session)?.run_shared_f32_with(
                head,
                shards,
                |dst| dst.copy_from_slice(input),
                |s, src| {
                    pairs[s] = (src[STEP_A_ARGMAX_VAL_LANE], src[STEP_A_ARGMAX_IDX_LANE]);
                },
            )?;
            timing.device += us as f64 / 1000.0;
        } else {
            let input = &self.scaled[..w];
            for (s, slot) in pairs.iter_mut().enumerate() {
                let (r, pair) = active(&mut self.session)?.run_f32_with(
                    head + s,
                    |dst| dst.copy_from_slice(input),
                    |src| (src[STEP_A_ARGMAX_VAL_LANE], src[STEP_A_ARGMAX_IDX_LANE]),
                )?;
                timing.device += f64::from(r.inf_time) / 1000.0;
                *slot = pair;
            }
        }

        // 3. Cross-shard argmax reduction (on NPU via argmax_reduce.dxnn when present).
        let token = if let Some(red_graph) = argmax_reduce_graph {
            let p = shards.next_multiple_of(STEP_A_ARGMAX_CHANNELS);
            let (r, (shard_f, local_f)) = active(&mut self.session)?.run_f32_with(
                red_graph,
                |dst| {
                    dst[..2 * p].fill(0.0);
                    for (s, &(val, lidx)) in pairs.iter().enumerate() {
                        dst[s] = val;
                        dst[p + s] = lidx;
                    }
                },
                |src| (src[STEP_A_ARGMAX_IDX_LANE], src[STEP_A_ARGMAX_LOCAL_IDX_LANE]),
            )?;
            timing.device += f64::from(r.inf_time) / 1000.0;
            decode_argmax_reduce(shard_f, local_f, shards, shard_size, vocab)?
        } else {
            reduce_argmax_shards(&pairs, shard_size, vocab)?
        };

        timing.head_wall = ms(start);
        timing.head_device = timing.device - body_device;
        timing.runtime += timing.head_wall;
        Ok(token)
    }

    fn forward_mega(
        &mut self,
        position: usize,
        plan: Option<&PromptPlan>,
        vision_idx: Option<usize>,
        time: &mut Timing,
        head_mode: HeadMode,
    ) -> Result<Option<usize>> {
        let (w, q, n) = (self.dims.width, self.dims.query_width(), self.dims.qkv_width());
        let (hd, qw, kw) = (self.dims.head_dim, self.dims.query_width(), self.dims.kv_width());
        rms_mode(self.fast, &self.hidden, &self.norms[..w], &mut self.normalized, self.dims.epsilon);
        let mut scale = 0;
        self.linear(0, In::Normalized, Out::Qkv(n), &mut scale, time)?;
        let zero_copy = matches!(self.kv_dtype, KvDtype::Int8 | KvDtype::Fp32)
            && !self.decode.split_mega
            && (!self.mega_host_bias || self.qkv_bias.is_empty())
            && self.spin_kv.is_some();
        let mut prev_direct_graph: Option<usize> = None;
        for i in 0..self.dims.layers {
            let last = i + 1 == self.dims.layers;
            let g_idx = self.decode.layers[i].first;
            let next_qkv = self.decode.layers[i].next_qkv;
            let from_mega = i != 0 && self.decode.layers[i - 1].next_qkv.is_none();
            // Fast path: zero-copy handoff directly from previous layer's DMA output to current layer's DMA input!
            if zero_copy
                && next_qkv.is_none()
                && (from_mega || (self.qkv_scales.is_empty() && self.qkv_bias.is_empty()))
            {
                let o_scale =
                    if self.mega_o_scales.is_empty() { &[][..] } else { &self.mega_o_scales[i * q..(i + 1) * q] };
                let row = &self.rotary[position * hd..(position + 1) * hd];
                let (cos, sin) = row.split_at(hd / 2);
                // the previous output stays pending until the handoff is taken; the copy below needs it otherwise
                let prepared = if let Some(pg) = prev_direct_graph {
                    if let (Some((prev_y, next_in)), Some(skv)) =
                        (active(&mut self.session)?.direct_handoff_f32_mut(pg, g_idx), self.spin_kv.as_mut())
                    {
                        prev_direct_graph = None;
                        let (in_q, in_rest) = next_in.split_at_mut(q);
                        skv.step_attend_rope_scaled_with_copy(
                            i,
                            position,
                            &prev_y[..qw],
                            &prev_y[qw..qw + kw],
                            &prev_y[qw + kw..n],
                            cos,
                            sin,
                            o_scale,
                            &mut in_q[..qw],
                            &prev_y[n..n + w],
                            &mut in_rest[..w],
                        );
                        true
                    } else {
                        false
                    }
                } else if let (Some(next_in), Some(skv)) =
                    (active(&mut self.session)?.direct_input_f32_mut(g_idx), self.spin_kv.as_mut())
                {
                    let qkv = &self.qkv[..n];
                    let (in_q, in_rest) = next_in.split_at_mut(q);
                    skv.step_attend_rope_scaled_with_copy(
                        i,
                        position,
                        &qkv[..qw],
                        &qkv[qw..qw + kw],
                        &qkv[qw + kw..n],
                        cos,
                        sin,
                        o_scale,
                        &mut in_q[..qw],
                        &self.hidden,
                        &mut in_rest[..w],
                    );
                    true
                } else {
                    false
                };
                if prepared {
                    let start = Instant::now();
                    let r = active(&mut self.session)?.submit_direct(g_idx)?;
                    let wall_ms = ms(start);
                    let fw_us = f64::from(r.inf_time);
                    time.runtime += wall_ms;
                    time.device += fw_us / 1000.0;
                    if let Some(p) = self.profiler.as_deref() {
                        let name = self.graph_names.get(g_idx).map_or("mega", String::as_str);
                        crate::record_single_exec(
                            p,
                            self.session.as_ref().and_then(Session::last_exec),
                            name,
                            None,
                            wall_ms * 1000.0,
                            fw_us,
                            self.cur_pos,
                        );
                    }
                    if last {
                        let y = active_ref(&self.session)?.direct_output_f32(g_idx).expect("direct out");
                        if self.decode.fused_head {
                            let vocab = self.dims.vocab;
                            return Ok(match head_mode {
                                HeadMode::None => None,
                                HeadMode::Logits => {
                                    self.logits[..vocab].copy_from_slice(&y[..vocab]);
                                    None
                                }
                                HeadMode::Argmax => Some(crate::kernels::argmax(&y[..vocab])),
                            });
                        }
                        self.normalized.copy_from_slice(&y[..w]);
                        return Ok(None);
                    }
                    prev_direct_graph = Some(g_idx);
                    continue;
                }
            }
            if let Some(pg) = prev_direct_graph.take()
                && let Some(y) = active_ref(&self.session)?.direct_output_f32(pg)
            {
                self.qkv[..n].copy_from_slice(&y[..n]);
                self.hidden.copy_from_slice(&y[n..n + w]);
            }
            self.attention_layer(i, position, from_mega);
            let o_scale = if self.mega_o_scales.is_empty() { &[][..] } else { &self.mega_o_scales[i * q..(i + 1) * q] };
            let start = Instant::now();
            let dev_us = if self.decode.split_mega {
                let (r0, r1, ()) = active(&mut self.session)?.run_f32_pair_chained(
                    g_idx,
                    g_idx + 1,
                    |dst| mega_input(dst, &self.attention[..q], o_scale, &self.hidden),
                    |y| {
                        if last {
                            self.normalized.copy_from_slice(&y[..w]);
                        } else {
                            self.qkv[..n].copy_from_slice(&y[..n]);
                            self.normalized.copy_from_slice(&y[n..n + w]);
                        }
                    },
                )?;
                let fw_us = f64::from(r0.inf_time) + f64::from(r1.inf_time);
                let wall_ms = ms(start);
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(g_idx).map_or("split_mega", String::as_str);
                    match self.session.as_ref().and_then(Session::last_exec) {
                        Some(dx_rt::ExecTiming::SerialBatch(_)) => {
                            crate::record_exec_timing(
                                p,
                                self.session.as_ref().and_then(Session::last_exec),
                                name,
                                None,
                                &self.graph_names,
                                name,
                                wall_ms * 1000.0,
                                fw_us,
                                self.cur_pos,
                            );
                        }
                        other => {
                            let (mut wb, mut rb, mut ib) = (0u64, 0u64, 0u64);
                            if let Ok(sess) = active_ref(&self.session) {
                                for idx in [g_idx, g_idx + 1] {
                                    if let Ok(m) = sess.model(idx) {
                                        wb = wb.saturating_add(u64::from(m.weight.size));
                                        rb = rb.saturating_add(u64::from(m.rmap.size));
                                        ib = ib
                                            .saturating_add(u64::from(m.input_bytes))
                                            .saturating_add(u64::from(m.output_bytes));
                                    }
                                }
                            }
                            let (start_us, exec_us, dev_fw) = match other {
                                Some(dx_rt::ExecTiming::Single(span)) => {
                                    (p.us_since_origin(span.start), span.dur_us, span.fw_us as f64)
                                }
                                _ => ((p.now_us() - wall_ms * 1000.0).max(0.0), wall_ms * 1000.0, fw_us),
                            };
                            p.record_npu_call_with_bytes(
                                name,
                                start_us,
                                exec_us,
                                dev_fw,
                                wb,
                                rb,
                                ib,
                                false,
                                2,
                                self.cur_pos,
                            );
                        }
                    }
                }
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                if !last {
                    std::mem::swap(&mut self.hidden, &mut self.normalized);
                }
                continue;
            } else {
                let vocab = self.dims.vocab;
                let fused = self.decode.fused_head;
                let mut fused_best = None;
                let (r, ()) = active(&mut self.session)?.run_f32_with(
                    g_idx,
                    |dst| mega_input(dst, &self.attention[..q], o_scale, &self.hidden),
                    |y| {
                        if last {
                            if fused {
                                match head_mode {
                                    HeadMode::None => {}
                                    HeadMode::Logits => self.logits[..vocab].copy_from_slice(&y[..vocab]),
                                    HeadMode::Argmax => fused_best = Some(crate::kernels::argmax(&y[..vocab])),
                                }
                            } else {
                                self.normalized.copy_from_slice(&y[..w]);
                            }
                        } else if next_qkv.is_some() {
                            self.normalized.copy_from_slice(&y[..w]);
                        } else {
                            self.qkv[..n].copy_from_slice(&y[..n]);
                            self.normalized.copy_from_slice(&y[n..n + w]);
                        }
                    },
                )?;
                let wall_ms = ms(start);
                let fw_us = f64::from(r.inf_time);
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(g_idx).map_or("mega", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.session.as_ref().and_then(Session::last_exec),
                        name,
                        None,
                        wall_ms * 1000.0,
                        fw_us,
                        self.cur_pos,
                    );
                }
                if last && fused {
                    time.runtime += wall_ms;
                    time.device += fw_us / 1000.0;
                    return Ok(fused_best);
                }
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                fw_us
            };
            let _ = dev_us;
            if !last {
                std::mem::swap(&mut self.hidden, &mut self.normalized);
                if let Some(q_idx) = next_qkv {
                    self.apply_layer_deepstack(i, plan, position, vision_idx);
                    let next_norm = self.layers[i + 1].norm;
                    rms_mode(
                        self.fast,
                        &self.hidden,
                        &self.norms[next_norm..next_norm + w],
                        &mut self.normalized,
                        self.dims.epsilon,
                    );
                    self.linear(q_idx, In::Normalized, Out::Qkv(n), &mut scale, time)?;
                }
            }
        }
        Ok(None)
    }

    fn forward_hybrid_mega(
        &mut self,
        position: usize,
        time: &mut Timing,
        head_mode: HeadMode,
    ) -> Result<Option<usize>> {
        let (w, q, n) = (self.dims.width, self.dims.query_width(), self.dims.qkv_width());
        let n_pad = n.div_ceil(64) * 64;
        if !self.decode.chains.is_empty() {
            let vocab = self.dims.vocab;
            let vocab_pad = vocab.div_ceil(64) * 64;
            let n_chains = self.decode.chains.len();
            let mut attn_idx = 0usize;
            let mut fused_best = None;
            for chain_idx in 0..n_chains {
                let attn_layer = self.decode.chains[chain_idx].attn_layer;
                let next_rows = self.decode.chains[chain_idx].next_rows;
                if let Some(ai) = attn_layer {
                    self.attention_layer(ai, position, true);
                }
                let o_scale = if attn_layer.is_some() && !self.mega_o_scales.is_empty() {
                    &self.mega_o_scales[attn_idx * q..(attn_idx + 1) * q]
                } else {
                    &[][..]
                };
                let q_in = if attn_layer.is_some() { q } else { 0 };
                let next_pad = if next_rows > 0 { next_rows.div_ceil(64) * 64 } else { 0 };
                let convs = &self.decode.chains[chain_idx].conv_layers;
                let past_len = convs.len() * w;
                if self.conv_past.len() < past_len {
                    self.conv_past.resize(past_len, 0.0);
                }
                for (j, &cl) in convs.iter().enumerate() {
                    self.layers[cl]
                        .conv
                        .as_ref()
                        .expect("convolution layer")
                        .sum_past(position, &mut self.conv_past[j * w..(j + 1) * w]);
                }
                let fused_last = self.decode.fused_head && chain_idx + 1 == n_chains;
                let layers = &mut self.layers;
                let attention = &self.attention;
                let hidden = &self.hidden;
                let conv_past = &self.conv_past[..past_len];
                let normalized = &mut self.normalized;
                let qkv_buf = &mut self.qkv;
                let logits = &mut self.logits;
                let start = Instant::now();
                let (r, ()) = active(&mut self.session)?.run_f32_with(
                    chain_idx,
                    |dst| {
                        if attn_layer.is_some() {
                            mega_input(&mut dst[..q + w], &attention[..q], o_scale, hidden);
                        } else {
                            dst[..w].copy_from_slice(hidden);
                        }
                        if !conv_past.is_empty() {
                            dst[q_in + w..q_in + w + conv_past.len()].copy_from_slice(conv_past);
                        }
                    },
                    |y| {
                        if fused_last {
                            match head_mode {
                                HeadMode::None => {}
                                HeadMode::Logits => logits[..vocab].copy_from_slice(&y[..vocab]),
                                HeadMode::Argmax => fused_best = Some(crate::kernels::argmax(&y[..vocab])),
                            }
                            for (j, &cl) in convs.iter().enumerate() {
                                let base = vocab_pad + j * w;
                                layers[cl]
                                    .conv
                                    .as_mut()
                                    .expect("convolution layer")
                                    .push_slot(position, &y[base..base + w]);
                            }
                        } else {
                            if next_rows > 0 {
                                qkv_buf[..next_rows].copy_from_slice(&y[..next_rows]);
                            }
                            normalized.copy_from_slice(&y[next_pad..next_pad + w]);
                            for (j, &cl) in convs.iter().enumerate() {
                                let base = next_pad + (1 + j) * w;
                                layers[cl]
                                    .conv
                                    .as_mut()
                                    .expect("convolution layer")
                                    .push_slot(position, &y[base..base + w]);
                            }
                        }
                    },
                )?;
                let wall_ms = ms(start);
                let fw_us = f64::from(r.inf_time);
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(chain_idx).map_or("chain", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.session.as_ref().and_then(Session::last_exec),
                        name,
                        None,
                        wall_ms * 1000.0,
                        fw_us,
                        self.cur_pos,
                    );
                }
                if !fused_last {
                    std::mem::swap(&mut self.hidden, &mut self.normalized);
                }
                if attn_layer.is_some() {
                    attn_idx += 1;
                }
            }
            if !self.decode.fused_head {
                self.normalized.copy_from_slice(&self.hidden);
            }
            return Ok(fused_best);
        }
        let mut attn_idx = 0usize;
        for i in 0..self.dims.layers {
            let next_is_attn = i + 1 < self.dims.layers && !self.dims.convolution[i + 1];
            let graph = self.decode.layers[i].first;
            if self.dims.convolution[i] {
                let next_out = if next_is_attn { Some((&mut self.qkv[..n], n_pad)) } else { None };
                let conv = self.layers[i].conv.as_mut().expect("convolution layer");
                let prof = self.profiler.as_deref().map(|p| {
                    let name = self.graph_names.get(graph).map_or("conv_mega", String::as_str);
                    (p, name, self.cur_pos)
                });
                conv.run_mega(
                    active(&mut self.session)?,
                    graph,
                    position,
                    &self.hidden,
                    &mut self.normalized,
                    next_out,
                    time,
                    prof,
                )?;
                std::mem::swap(&mut self.hidden, &mut self.normalized);
            } else {
                self.attention_layer(i, position, true);
                let o_scale = if self.mega_o_scales.is_empty() {
                    &[][..]
                } else {
                    &self.mega_o_scales[attn_idx * q..(attn_idx + 1) * q]
                };
                let start = Instant::now();
                let (r, ()) = active(&mut self.session)?.run_f32_with(
                    graph,
                    |dst| mega_input(dst, &self.attention[..q], o_scale, &self.hidden),
                    |y| {
                        if next_is_attn {
                            self.qkv[..n].copy_from_slice(&y[..n]);
                            self.normalized.copy_from_slice(&y[n_pad..n_pad + w]);
                        } else {
                            self.normalized.copy_from_slice(&y[..w]);
                        }
                    },
                )?;
                let wall_ms = ms(start);
                let fw_us = f64::from(r.inf_time);
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(graph).map_or("mega", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.session.as_ref().and_then(Session::last_exec),
                        name,
                        None,
                        wall_ms * 1000.0,
                        fw_us,
                        self.cur_pos,
                    );
                }
                std::mem::swap(&mut self.hidden, &mut self.normalized);
                attn_idx += 1;
            }
        }
        self.normalized.copy_from_slice(&self.hidden);
        Ok(None)
    }

    fn forward_layer(&mut self, index: usize, position: usize, timing: &mut Timing) -> Result<()> {
        let (w, eps) = (self.dims.width, self.dims.epsilon);
        let LayerGraphs { first, shortconv, fused_ffn, qkv_shards, o_shards, ffn_shards, next_qkv: _ } =
            self.decode.layers[index];
        let (norm, mut scale) = (self.layers[index].norm, self.layers[index].scale);
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm",
                Some(index as u32),
                Some(position as u32),
            );
            rms_mode(self.fast, &self.hidden, &self.norms[norm..norm + w], &mut self.normalized, eps);
        }
        let op_in = self.dims.operator_in(index);
        let op_out = self.dims.operator_out(index);
        let ffn = if shortconv {
            let conv = self.layers[index].conv.as_mut().expect("convolution layer");
            let prof = self.profiler.as_deref().map(|p| {
                let name = self.graph_names.get(first).map_or("shortconv", String::as_str);
                (p, name, self.cur_pos)
            });
            conv.run(
                active(&mut self.session)?,
                first,
                position,
                &self.normalized,
                &self.scales[scale..scale + w],
                |y| add_residual(&mut self.hidden, y),
                timing,
                prof,
            )?;
            scale += w + op_in + op_out + w;
            first + 1
        } else {
            if qkv_shards > 1 {
                self.linear_sharded(first, qkv_shards, In::Normalized, Out::Qkv(op_in), &mut scale, timing)?;
            } else {
                self.linear(first, In::Normalized, Out::Qkv(op_in), &mut scale, timing)?;
            }
            if self.dims.convolution[index] {
                self.short_conv(index, position);
            } else if self.npu_attn.is_some() {
                self.npu_attention_layer(index, position, timing)?;
            } else {
                self.attention_layer(index, position, false);
            }
            let o_graph = first + qkv_shards;
            if o_shards > 1 {
                self.linear_sharded(o_graph, o_shards, In::Attention(op_out), Out::Projected, &mut scale, timing)?;
            } else {
                self.linear(o_graph, In::Attention(op_out), Out::Projected, &mut scale, timing)?;
            }
            add_residual(&mut self.hidden, &self.projected);
            o_graph + o_shards
        };
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm",
                Some(index as u32),
                Some(position as u32),
            );
            rms_mode(self.fast, &self.hidden, &self.norms[norm + w..norm + 2 * w], &mut self.normalized, eps);
        }
        if fused_ffn {
            if ffn_shards > 1 {
                self.run_fused_ffn_sharded(ffn, ffn_shards, scale, timing)?;
            } else {
                let before_rt = timing.runtime;
                let before_dev = timing.device;
                run_fused_ffn(
                    active(&mut self.session)?,
                    ffn,
                    &self.normalized,
                    &self.scales[scale..scale + w],
                    &mut self.projected,
                    timing,
                )?;
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(ffn).map_or("fused_ffn", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.session.as_ref().and_then(Session::last_exec),
                        name,
                        None,
                        (timing.runtime - before_rt) * 1000.0,
                        (timing.device - before_dev) * 1000.0,
                        self.cur_pos,
                    );
                }
            }
        } else {
            self.linear(ffn, In::Normalized, Out::GateUp, &mut scale, timing)?;
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::SwiGlu,
                    "swiglu",
                    Some(index as u32),
                    Some(position as u32),
                );
                let (gate, up) = self.gate_up.split_at(self.dims.ffn);
                if self.fast { swiglu_lfm3(gate, up, &mut self.product) } else { swiglu(gate, up, &mut self.product) }
            }
            if let Some(rot) = self.down.as_mut() {
                rot.rotate(active(&mut self.session)?, index, &mut self.product, timing)?;
            }
            if let Some(o) = &self.outliers {
                let ffn_w = self.dims.ffn;
                {
                    let _g = Profiler::scope_host(
                        self.profiler.as_deref(),
                        HostOpKind::OutlierMatvec,
                        "outlier_k",
                        Some(index as u32),
                        Some(position as u32),
                    );
                    let (product, masked) = (&self.product, &mut self.scaled[..ffn_w]);
                    split_outliers(
                        product,
                        &self.scales[scale..scale + ffn_w],
                        o.k,
                        &o.weights,
                        index * ffn_w,
                        masked,
                        &mut self.extra,
                    );
                }
                self.linear(ffn + 1, In::Scaled(ffn_w), Out::Projected, &mut scale, timing)?;
                for (p, &e) in self.projected.iter_mut().zip(&self.extra) {
                    *p += e;
                }
            } else {
                self.linear(ffn + 1, In::Product, Out::Projected, &mut scale, timing)?;
            }
        }
        add_residual(&mut self.hidden, &self.projected);
        Ok(())
    }

    /// Host attention of one prefill frame, row by row: `prefill.op` (QKV) to `prefill.attn`.
    fn attend_rows(&mut self, index: usize, first: usize, count: usize) {
        let d = &self.dims;
        let (op_in, op_out) = (d.operator_in(index), d.operator_out(index));
        let max_op = d.qkv_width().max(if d.filter > 0 { 3 * d.width } else { 0 });
        let max_out = d.query_width().max(d.width);
        for r in 0..count {
            let pos = row_position(&self.prefill.positions, first, r);
            self.qkv[..op_in].copy_from_slice(&self.prefill.op[r * max_op..r * max_op + op_in]);
            self.attention_layer(index, pos, false);
            self.prefill.attn[r * max_out..r * max_out + op_out].copy_from_slice(&self.attention[..op_out]);
        }
    }

    fn prefill_layer(&mut self, index: usize, first: usize, count: usize, timing: &mut Timing) -> Result<()> {
        let mut session =
            self.session.take().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))?;
        let res = self.prefill_layer_on(&mut session, index, first, count, timing);
        self.session = Some(session);
        res
    }

    fn prefill_layer_pair(
        &mut self,
        index: usize,
        first: usize,
        lanes: &PrefillLanes,
        scratch: &mut LaneScratch,
        trace: bool,
        timing: &mut Timing,
    ) -> Result<()> {
        let mut session =
            self.session.take().ok_or_else(|| Error::runtime("no device session after a failed prefill"))?;
        let rows = self.prefill.rows;
        self.prefill.rows = 2 * rows;
        self.prefill.gain.resize(2 * rows, 0.0);
        let mut pair = LaneSession { session: &mut session, lanes, scratch, trace, serial_timing: None };
        let result = self.prefill_layer_on(&mut pair, index, first, 2 * rows, timing);
        self.prefill.rows = rows;
        self.prefill.gain.truncate(rows);
        if result.is_ok() {
            self.session = Some(session);
        }
        result
    }

    fn prefill_layer_on<S: PrefillSession>(
        &mut self,
        session: &mut S,
        index: usize,
        first: usize,
        count: usize,
        timing: &mut Timing,
    ) -> Result<()> {
        self.prefill.check_planes_compat()?;
        let d = &self.dims;
        let (w, ffn, eps, fast) = (d.width, d.ffn, d.epsilon, self.fast);
        let op_in = d.operator_in(index);
        let op_out = d.operator_out(index);
        let max_op = d.qkv_width().max(if d.filter > 0 { 3 * w } else { 0 });
        let max_out = d.query_width().max(w);
        let (norm, mut scale) = (self.layers[index].norm, self.layers[index].scale);
        let (pf_graph, qkv_shards, o_shards, ffn_shards) = match self.prefill.layers.get(index) {
            Some(&PrefillLayer { first, qkv_shards, o_shards, ffn_shards }) => {
                (self.prefill.first_graph + first, qkv_shards, o_shards, ffn_shards)
            }
            None => (self.prefill.first_graph + index * body_kinds(self.prefill.ffn2).len(), 1, 1, 1),
        };
        let o_graph = pf_graph + qkv_shards;
        let ffn_graph = o_graph + o_shards;

        // 1. Operator input projection:
        //    - Split FP32: finish RMSNorm, then pack one shared input for the group.
        //    - Projection2 INT8: RMSNorm into p.n, pack both planes once, skip second_plane.
        //    - FP32: fuse RMSNorm(h) + scaled_absmax + DMA pack in one pass, plus second_plane if planes == 2.
        if qkv_shards > 1 {
            let pool = self.pool.as_ref();
            let profile = self.profiler.as_deref().map(|p| (p, self.graph_names.as_slice(), first as u32));
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let nw = &self.norms[norm..norm + w];
            let h = &p.h;
            each_row(pool, &mut p.n, w, count, |r, dst| {
                rms_mode(fast, &h[r * w..(r + 1) * w], nw, dst, eps);
                Ok(())
            })?;
            let io = Rows { x: &p.n, xs: w, k: w, y: &mut p.op, ys: max_op, n: op_in };
            prefill_sharded(
                session,
                pool,
                pf_graph,
                profile,
                &scales[scale..scale + w + op_in],
                &mut p.gain,
                io,
                count,
                timing,
            )?;
        } else {
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(pf_graph).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let nw = &self.norms[norm..norm + w];
            if let Some(enc) = p.graph_encoding(pf_graph) {
                let h = &p.h;
                each_row(pool, &mut p.n, w, count, |r, dst| {
                    rms_mode(fast, &h[r * w..(r + 1) * w], nw, dst, eps);
                    Ok(())
                })?;
                let io = Rows { x: &p.n, xs: w, k: w, y: &mut p.op, ys: max_op, n: op_in };
                prefill_project_encoded(
                    session,
                    pool,
                    pf_graph,
                    gname,
                    prof,
                    Some(first as u32),
                    &enc,
                    &mut p.row_band,
                    &scales[scale..scale + w + op_in],
                    &mut p.gain,
                    io,
                    count,
                    false,
                    timing,
                )?;
            } else {
                let io = Rows { x: &p.h, xs: w, k: w, y: &mut p.op, ys: max_op, n: op_in };
                prefill_project_fused(
                    session,
                    pool,
                    pf_graph,
                    gname,
                    prof,
                    Some(first as u32),
                    &scales[scale..scale + w + op_in],
                    &mut p.gain,
                    io,
                    count,
                    Some((nw, eps, fast)),
                    false,
                    timing,
                )?;
                if p.planes == 2 {
                    let h = &p.h;
                    each_row(pool, &mut p.n, w, count, |r, dst| {
                        rms_mode(fast, &h[r * w..(r + 1) * w], nw, dst, eps);
                        Ok(())
                    })?;
                    second_plane(
                        session,
                        pool,
                        pf_graph,
                        &scales[scale..scale + w + op_in],
                        &mut p.gain,
                        (&p.n, w, w),
                        (&mut p.op, max_op, op_in),
                        (&mut p.res, &mut p.res_y),
                        count,
                        timing,
                    )?;
                }
            }
        }
        scale += w + op_in;
        // 2. Host sequence mixer: ShortConv (zero-copy) or Attention (parallel QK-norm/RoPE + SpinKv).
        if self.dims.convolution[index] {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::ShortConv,
                "short_conv_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            let conv = self.layers[index].conv.as_mut().expect("convolution layer");
            conv.prefill(first, count, &self.prefill.op, max_op, &mut self.prefill.attn, max_out);
        } else if self.prefill.groups.is_empty() && self.kv_dtype == KvDtype::Int8 && self.spin_kv.is_some() {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::Attention,
                "attention_prefill_int8",
                Some(index as u32),
                Some(first as u32),
            );
            let (hd, qw, kw) = (d.head_dim, d.query_width(), d.kv_width());
            let qkv_w = d.qkv_width();
            let qkv_undo =
                if self.qkv_scales.is_empty() { None } else { Some(&self.qkv_scales[3 * index..3 * index + 3]) };
            let qkv_bias =
                if self.qkv_bias.is_empty() { None } else { Some(&self.qkv_bias[index * qkv_w..(index + 1) * qkv_w]) };
            let qk_norm = d.qk_norm;
            let qk_norms = &self.norms[norm + 2 * w..];
            let rotary = &self.rotary;
            let prep_row = |(r, row): (usize, &mut [f32])| {
                let qkv = &mut row[..qkv_w];
                if let Some(undo) = qkv_undo {
                    let (q, rest) = qkv.split_at_mut(qw);
                    let (k, v) = rest.split_at_mut(kw);
                    for x in q {
                        *x /= undo[0];
                    }
                    for (k, v) in k.iter_mut().zip(v.iter_mut()) {
                        *k /= undo[1];
                        *v /= undo[2];
                    }
                }
                if let Some(bias) = qkv_bias {
                    for (x, &b) in qkv.iter_mut().zip(bias) {
                        *x += b;
                    }
                }
                let pos = first + r;
                let rot_row = &rotary[pos * hd..(pos + 1) * hd];
                let (cos, sin) = rot_row.split_at(hd / 2);
                let (queries, rest) = qkv.split_at_mut(qw);
                let (keys, _) = rest.split_at_mut(kw);
                for q in queries.chunks_exact_mut(hd) {
                    if qk_norm {
                        rms_in_place_fast(q, &qk_norms[..hd], eps);
                    }
                    rotate(q, cos, sin);
                }
                for k in keys.chunks_exact_mut(hd) {
                    if qk_norm {
                        rms_in_place_fast(k, &qk_norms[hd..2 * hd], eps);
                    }
                    rotate(k, cos, sin);
                }
            };
            let op_slice = &mut self.prefill.op[..count * max_op];
            match self.pool.as_ref() {
                Some(pool) if count > 1 => pool.install(|| {
                    op_slice.par_chunks_exact_mut(max_op).enumerate().for_each(prep_row);
                }),
                _ => op_slice.chunks_exact_mut(max_op).enumerate().for_each(prep_row),
            }
            let skv = self.spin_kv.as_mut().expect("spin_kv");
            for r in 0..count {
                let qkv = &self.prefill.op[r * max_op..r * max_op + qkv_w];
                let queries = &qkv[..qw];
                let keys = &qkv[qw..qw + kw];
                let values = &qkv[qw + kw..qkv_w];
                let out = &mut self.prefill.attn[r * max_out..r * max_out + qw];
                skv.step_attend(index, first + r, queries, keys, values, out);
            }
        } else {
            self.attend_rows(index, first, count);
        }
        // 3. Operator output projection and residual.
        if o_shards > 1 {
            let profile = self.profiler.as_deref().map(|p| (p, self.graph_names.as_slice(), first as u32));
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let io = Rows { x: &p.attn, xs: max_out, k: op_out, y: &mut p.proj, ys: w, n: w };
            prefill_sharded(
                session,
                self.pool.as_ref(),
                o_graph,
                profile,
                &scales[scale..scale + op_out + w],
                &mut p.gain,
                io,
                count,
                timing,
            )?;
            add_residual(&mut p.h[..count * w], &p.proj[..count * w]);
        } else {
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(o_graph).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let encoding = p.graph_encoding(o_graph);
            let io = Rows { x: &p.attn, xs: max_out, k: op_out, y: &mut p.h, ys: w, n: w };
            if let Some(enc) = encoding {
                prefill_project_encoded(
                    session,
                    pool,
                    o_graph,
                    gname,
                    prof,
                    Some(first as u32),
                    &enc,
                    &mut p.row_band,
                    &scales[scale..scale + op_out + w],
                    &mut p.gain,
                    io,
                    count,
                    true,
                    timing,
                )?;
            } else {
                prefill_project_fused(
                    session,
                    pool,
                    o_graph,
                    gname,
                    prof,
                    Some(first as u32),
                    &scales[scale..scale + op_out + w],
                    &mut p.gain,
                    io,
                    count,
                    None,
                    true,
                    timing,
                )?;
                if p.planes == 2 {
                    second_plane(
                        session,
                        pool,
                        o_graph,
                        &scales[scale..scale + op_out + w],
                        &mut p.gain,
                        (&p.attn, max_out, op_out),
                        (&mut p.h, w, w),
                        (&mut p.res, &mut p.res_y),
                        count,
                        timing,
                    )?;
                }
            }
        }
        scale += op_out + w;
        // 4. A single fused FFN graph can fuse post-norm RMS, input scaling and the residual.
        if self.prefill.ffn2 && ffn_shards == 1 {
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(ffn_graph).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            prefill_fused_ffn_rms(
                session,
                pool,
                ffn_graph,
                gname,
                prof,
                Some(first as u32),
                &self.norms[norm + w..norm + 2 * w],
                eps,
                fast,
                &scales[scale..scale + w],
                p.rows,
                &mut p.h,
                w,
                count,
                timing,
            )?;
            return Ok(());
        }
        // Non-fused prefill FFN fallback
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            let h = &self.prefill.h;
            let nw = &self.norms[norm + w..norm + 2 * w];
            each_row(self.pool.as_ref(), &mut self.prefill.n, w, count, |r, dst| {
                rms_mode(fast, &h[r * w..(r + 1) * w], nw, dst, eps);
                Ok(())
            })?;
        }
        if ffn_shards > 1 {
            let profile = self.profiler.as_deref().map(|p| (p, self.graph_names.as_slice(), first as u32));
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let io = Rows { x: &p.n, xs: w, k: w, y: &mut p.proj, ys: w, n: w };
            prefill_sharded(
                session,
                self.pool.as_ref(),
                ffn_graph,
                profile,
                &scales[scale..scale + w],
                &mut p.gain,
                io,
                count,
                timing,
            )?;
            add_residual(&mut p.h[..count * w], &p.proj[..count * w]);
            return Ok(());
        }
        {
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(ffn_graph).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let encoding = p.graph_encoding(ffn_graph);
            let io = Rows { x: &p.n, xs: w, k: w, y: &mut p.gu, ys: 2 * ffn, n: 2 * ffn };
            if let Some(enc) = encoding {
                prefill_project_encoded(
                    session,
                    pool,
                    ffn_graph,
                    gname,
                    prof,
                    Some(first as u32),
                    &enc,
                    &mut p.row_band,
                    &scales[scale..scale + w + 2 * ffn],
                    &mut p.gain,
                    io,
                    count,
                    false,
                    timing,
                )?;
            } else {
                prefill_project(
                    session,
                    pool,
                    ffn_graph,
                    gname,
                    prof,
                    Some(first as u32),
                    &scales[scale..scale + w + 2 * ffn],
                    &mut p.gain,
                    io,
                    count,
                    timing,
                )?;
                if p.planes == 2 {
                    second_plane(
                        session,
                        pool,
                        ffn_graph,
                        &scales[scale..scale + w + 2 * ffn],
                        &mut p.gain,
                        (&p.n, w, w),
                        (&mut p.gu, 2 * ffn, 2 * ffn),
                        (&mut p.res, &mut p.res_y),
                        count,
                        timing,
                    )?;
                }
            }
            scale += w + 2 * ffn;
        }
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::SwiGlu,
                "swiglu_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            let gu = &self.prefill.gu;
            each_row(self.pool.as_ref(), &mut self.prefill.pr, ffn, count, |r, dst| {
                let (gate, up) = gu[r * 2 * ffn..(r + 1) * 2 * ffn].split_at(ffn);
                if fast {
                    swiglu_lfm3(gate, up, dst);
                } else {
                    swiglu(gate, up, dst);
                }
                Ok(())
            })?;
        }
        let down_enc = self.prefill.graph_encoding(ffn_graph + 1);
        if let Some(o) = &self.outliers {
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(ffn_graph + 1).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let in_s = &scales[scale..scale + ffn];
            {
                let _g = Profiler::scope_host(
                    prof,
                    HostOpKind::OutlierMatvec,
                    "outlier_k_prefill",
                    Some(index as u32),
                    Some(first as u32),
                );
                for r in 0..count {
                    let (rf, rw) = (r * ffn..(r + 1) * ffn, r * w..(r + 1) * w);
                    split_outliers(
                        &p.pr[rf.clone()],
                        in_s,
                        o.k,
                        &o.weights,
                        index * ffn,
                        &mut p.masked[rf],
                        &mut p.extra[rw],
                    );
                }
            }
            let io = Rows { x: &p.masked, xs: ffn, k: ffn, y: &mut p.proj, ys: w, n: w };
            if let Some(enc) = &down_enc {
                prefill_project_encoded(
                    session,
                    pool,
                    ffn_graph + 1,
                    gname,
                    prof,
                    Some(first as u32),
                    enc,
                    &mut p.row_band,
                    &scales[scale..scale + ffn + w],
                    &mut p.gain,
                    io,
                    count,
                    false,
                    timing,
                )?;
            } else {
                prefill_project(
                    session,
                    pool,
                    ffn_graph + 1,
                    gname,
                    prof,
                    Some(first as u32),
                    &scales[scale..scale + ffn + w],
                    &mut p.gain,
                    io,
                    count,
                    timing,
                )?;
            }
            for (proj, &a) in p.proj[..count * w].iter_mut().zip(&p.extra[..count * w]) {
                *proj += a;
            }
        } else {
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(ffn_graph + 1).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let io = Rows { x: &p.pr, xs: ffn, k: ffn, y: &mut p.proj, ys: w, n: w };
            if let Some(enc) = &down_enc {
                prefill_project_encoded(
                    session,
                    pool,
                    ffn_graph + 1,
                    gname,
                    prof,
                    Some(first as u32),
                    enc,
                    &mut p.row_band,
                    &scales[scale..scale + ffn + w],
                    &mut p.gain,
                    io,
                    count,
                    false,
                    timing,
                )?;
            } else {
                prefill_project(
                    session,
                    pool,
                    ffn_graph + 1,
                    gname,
                    prof,
                    Some(first as u32),
                    &scales[scale..scale + ffn + w],
                    &mut p.gain,
                    io,
                    count,
                    timing,
                )?;
            }
        }
        if self.prefill.planes == 2 && down_enc.is_none() {
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let x = if self.outliers.is_some() { &p.masked } else { &p.pr };
            second_plane(
                session,
                self.pool.as_ref(),
                ffn_graph + 1,
                &scales[scale..scale + ffn + w],
                &mut p.gain,
                (x, ffn, ffn),
                (&mut p.proj, w, w),
                (&mut p.res, &mut p.res_y),
                count,
                timing,
            )?;
        }
        {
            let h_all = &mut self.prefill.h[..count * w];
            let proj = &self.prefill.proj[..count * w];
            match self.pool.as_ref() {
                Some(pool) if count > 1 => pool.install(|| {
                    h_all.par_chunks_exact_mut(w).zip(proj.par_chunks_exact(w)).for_each(|(hr, pr)| {
                        for (h, &p) in hr.iter_mut().zip(pr) {
                            *h += p;
                        }
                    });
                }),
                _ => {
                    for (h, &p) in h_all.iter_mut().zip(proj) {
                        *h += p;
                    }
                }
            }
        }
        Ok(())
    }

    fn predict_hidden(&mut self, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let final_norm = self.norms.len() - w;
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "final_rms_norm",
                None,
                self.cur_pos,
            );
            rms_mode(self.fast, &self.hidden, &self.norms[final_norm..], &mut self.normalized, self.dims.epsilon);
        }
        self.predict_next(timing)
    }

    /// Consume final RMSNorm output, supplied by the host or the last Mega graph.
    fn predict_next(&mut self, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let start = Instant::now();
        let body_device = timing.device;
        let head = self.head_offset;
        let shards = self.dims.head_shards();
        let shard_size = self.dims.shard;
        let has_scale = !self.head_scale.is_empty();
        if self.head_batched() {
            let gain = Cell::new(1.0f32);
            let normalized = &self.normalized[..w];
            let head_scale = &self.head_scale;
            let logits = &mut self.logits;
            let us = active(&mut self.session)?.run_shared_f32_with(
                head,
                shards,
                |dst| {
                    if has_scale {
                        gain.set(normalize(normalized, head_scale, dst));
                    } else {
                        dst.copy_from_slice(normalized);
                    }
                },
                |s, src| {
                    let off = s * shard_size;
                    let n = shard_size.min(logits.len() - off);
                    let g = gain.get();
                    if has_scale {
                        for (d, &v) in logits[off..off + n].iter_mut().zip(&src[..n]) {
                            *d = v * g;
                        }
                    } else {
                        logits[off..off + n].copy_from_slice(&src[..n]);
                    }
                },
            )?;
            timing.head_wall = ms(start);
            timing.head_device = us as f64 / 1000.0;
            timing.runtime += timing.head_wall;
            timing.device += timing.head_device;
            if let Some(p) = self.profiler.as_deref() {
                let fallback = self.graph_names.get(head).map_or("head", String::as_str);
                crate::record_exec_timing(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    "head_batch",
                    None,
                    &self.graph_names,
                    fallback,
                    timing.head_wall * 1000.0,
                    us as f64,
                    self.cur_pos,
                );
            }
            return Ok(());
        }
        let gain = if has_scale {
            normalize(&self.normalized, &self.head_scale, &mut self.scaled[..w])
        } else {
            self.scaled[..w].copy_from_slice(&self.normalized);
            1.0
        };
        let input = &self.scaled[..w];
        for (s, shard) in self.logits.chunks_mut(shard_size).enumerate() {
            let t = Instant::now();
            let (r, ()) = active(&mut self.session)?.run_f32_with(
                head + s,
                |dst| dst.copy_from_slice(input),
                |src| {
                    if has_scale {
                        for (d, &v) in shard.iter_mut().zip(src) {
                            *d = v * gain;
                        }
                    } else {
                        shard.copy_from_slice(&src[..shard.len()]);
                    }
                },
            )?;
            let wall_ms = ms(t);
            let fw_us = f64::from(r.inf_time);
            timing.runtime += wall_ms;
            timing.device += fw_us / 1000.0;
            if let Some(p) = self.profiler.as_deref() {
                let name = self.graph_names.get(head + s).map_or("head", String::as_str);
                crate::record_single_exec(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    name,
                    None,
                    wall_ms * 1000.0,
                    fw_us,
                    self.cur_pos,
                );
            }
        }
        timing.head_wall = ms(start);
        timing.head_device = timing.device - body_device;
        Ok(())
    }

    /// Greedy argmax over final RMSNorm output without copying or rescaling `self.logits`.
    fn predict_argmax(&mut self, timing: &mut Timing) -> Result<usize> {
        let w = self.dims.width;
        let start = Instant::now();
        let body_device = timing.device;
        let head = self.head_offset;
        let shards = self.dims.head_shards();
        let shard_size = self.dims.shard;
        let vocab = self.dims.vocab;
        let has_scale = !self.head_scale.is_empty();
        let (mut best_idx, mut best_val, mut first_nan) = (0usize, f32::NEG_INFINITY, false);
        if self.head_batched() {
            let gain = Cell::new(1.0f32);
            let normalized = &self.normalized[..w];
            let head_scale = &self.head_scale;
            let us = active(&mut self.session)?.run_shared_f32_with(
                head,
                shards,
                |dst| {
                    if has_scale {
                        gain.set(normalize(normalized, head_scale, dst));
                    } else {
                        dst.copy_from_slice(normalized);
                    }
                },
                |s, src| {
                    let off = s * shard_size;
                    let n = shard_size.min(vocab - off);
                    let (local_idx, local_val) =
                        crate::host_simd::shard_argmax_uniform_in_shard(&src[..n], gain.get(), s == 0);
                    if s == 0 && local_val.is_nan() {
                        first_nan = true;
                    } else if !first_nan && (s == 0 || best_val < local_val) {
                        best_val = local_val;
                        best_idx = off + local_idx;
                    }
                },
            )?;
            timing.head_wall = ms(start);
            timing.head_device = us as f64 / 1000.0;
            timing.runtime += timing.head_wall;
            timing.device += timing.head_device;
            if let Some(p) = self.profiler.as_deref() {
                let fallback = self.graph_names.get(head).map_or("head", String::as_str);
                crate::record_exec_timing(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    "head_batch",
                    None,
                    &self.graph_names,
                    fallback,
                    timing.head_wall * 1000.0,
                    us as f64,
                    self.cur_pos,
                );
            }
            return Ok(if first_nan { 0 } else { best_idx });
        }
        let gain = if has_scale {
            normalize(&self.normalized, &self.head_scale, &mut self.scaled[..w])
        } else {
            self.scaled[..w].copy_from_slice(&self.normalized);
            1.0
        };
        let input = &self.scaled[..w];
        for s in 0..shards {
            let off = s * shard_size;
            let n = shard_size.min(vocab - off);
            let t = Instant::now();
            let (r, (local_idx, local_val)) = active(&mut self.session)?.run_f32_with(
                head + s,
                |dst| dst.copy_from_slice(input),
                |src| crate::host_simd::shard_argmax_uniform_in_shard(&src[..n], gain, s == 0),
            )?;
            let wall_ms = ms(t);
            let fw_us = f64::from(r.inf_time);
            timing.runtime += wall_ms;
            timing.device += fw_us / 1000.0;
            if let Some(p) = self.profiler.as_deref() {
                let name = self.graph_names.get(head + s).map_or("head", String::as_str);
                crate::record_single_exec(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    name,
                    None,
                    wall_ms * 1000.0,
                    fw_us,
                    self.cur_pos,
                );
            }
            if s == 0 && local_val.is_nan() {
                first_nan = true;
            } else if !first_nan && (s == 0 || best_val < local_val) {
                best_val = local_val;
                best_idx = off + local_idx;
            }
        }
        timing.head_wall = ms(start);
        timing.head_device = timing.device - body_device;
        Ok(if first_nan { 0 } else { best_idx })
    }

    fn forward_loaded(&mut self, position: usize, predict: bool, timing: &mut Timing) -> Result<()> {
        self.forward_loaded_with_plan(position, None, None, predict, timing)
    }

    fn has_vision_deepstack(&self, vision_idx: Option<usize>) -> bool {
        let Some(vi) = vision_idx else { return false };
        let w = self.dims.width;
        self.deepstack.iter().any(|ds| (vi + 1) * w <= ds.len())
    }

    fn mega_supports_deepstack(&self, plan: Option<&PromptPlan>, position: usize, vision_idx: Option<usize>) -> bool {
        if self.decode.split_mega {
            return false;
        }
        if let Some(plan) = plan {
            for layer in 0..self.dims.layers {
                if plan.deepstack(position, layer).is_some()
                    && self.decode.layers.get(layer).and_then(|l| l.next_qkv).is_none()
                {
                    return false;
                }
            }
        }
        if let Some(vi) = vision_idx {
            let w = self.dims.width;
            for (layer, ds) in self.deepstack.iter().enumerate() {
                if (vi + 1) * w <= ds.len() && self.decode.layers.get(layer).and_then(|l| l.next_qkv).is_none() {
                    return false;
                }
            }
        }
        true
    }

    fn apply_layer_deepstack(
        &mut self,
        layer: usize,
        plan: Option<&PromptPlan>,
        position: usize,
        vision_idx: Option<usize>,
    ) {
        if let Some(ds) = plan.and_then(|p| p.deepstack(position, layer)) {
            for (h, &v) in self.hidden.iter_mut().zip(ds) {
                *h += v;
            }
        }
        if let Some(vi) = vision_idx
            && layer < self.deepstack.len()
        {
            let w = self.dims.width;
            let ds = &self.deepstack[layer];
            let off = vi * w;
            if off + w <= ds.len() {
                for (h, &v) in self.hidden.iter_mut().zip(&ds[off..off + w]) {
                    *h += v;
                }
            }
        }
    }

    fn load_token_hidden(&mut self, token: i64) -> Option<usize> {
        let w = self.dims.width;
        if self.vision_token == Some(token) && (self.vision_cursor + 1) * w <= self.vision_embeds.len() {
            let vi = self.vision_cursor;
            let off = vi * w;
            self.hidden.copy_from_slice(&self.vision_embeds[off..off + w]);
            self.vision_cursor += 1;
            Some(vi)
        } else {
            for (h, &bits) in self.hidden.iter_mut().zip(self.embedding.row(token as usize)) {
                *h = f16(bits);
            }
            None
        }
    }

    fn forward_loaded_with_plan(
        &mut self,
        position: usize,
        plan: Option<&PromptPlan>,
        vision_idx: Option<usize>,
        predict: bool,
        timing: &mut Timing,
    ) -> Result<()> {
        let has_plan_ds = plan.is_some_and(|p| p.has_deepstack_at(position));
        let has_vis_ds = self.has_vision_deepstack(vision_idx);
        let has_ds = has_plan_ds || has_vis_ds;
        if self.decode.hybrid_mega {
            if has_ds {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            let mode = if predict { HeadMode::Logits } else { HeadMode::None };
            self.forward_hybrid_mega(position, timing, mode)?;
            if predict && !self.decode.fused_head {
                self.predict_next(timing)?;
            }
        } else if self.decode.mega {
            if has_ds && !self.mega_supports_deepstack(plan, position, vision_idx) {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            let mode = if predict { HeadMode::Logits } else { HeadMode::None };
            self.forward_mega(position, plan, vision_idx, timing, mode)?;
            if predict && !self.decode.fused_head {
                self.predict_next(timing)?;
            }
        } else {
            for index in 0..self.dims.layers {
                self.forward_layer(index, position, timing)?;
                self.apply_layer_deepstack(index, plan, position, vision_idx);
            }
            if predict {
                self.predict_hidden(timing)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum In {
    Normalized,
    Attention(usize),
    Product,
    Scaled(usize),
}

#[derive(Clone, Copy)]
enum Out {
    Qkv(usize),
    Projected,
    GateUp,
}

impl Engine for Decoder {
    fn packed_group_path(&self) -> Option<crate::paths::PathReceipt> {
        if self.npu_attn.is_some() {
            return Some(crate::paths::inactive_packed_groups("resident_attention"));
        }
        let status = self.swapped_decode_packing.or_else(|| self.session.as_ref().map(Session::packed_group_status))?;
        Some(crate::paths::PathReceipt::packed(status))
    }

    fn prefill_pipeline_path(&self) -> Option<crate::paths::PathReceipt> {
        let mut path = self.prefill.pipeline_path?;
        if path.groups.is_some()
            && (self.kv_dtype != KvDtype::Fp32 || self.vision_token.is_some() || self.mrope.is_some())
        {
            path.mode = "default";
            path.level = "serial";
            path.groups = None;
            if path.reason != Some("invalid_value") {
                path.reason = Some("requires_text_fp32_kv");
            }
        }
        Some(path)
    }

    fn context(&self) -> usize {
        self.dims.context
    }

    fn vocab(&self) -> usize {
        self.dims.vocab
    }

    fn width(&self) -> usize {
        self.dims.width
    }

    fn stop(&self, token: u32) -> bool {
        self.dims.eos.contains(&token)
    }

    fn output(&self) -> &[f32] {
        &self.logits[..self.dims.vocab]
    }

    fn residency(&self) -> Residency {
        self.session.as_ref().map_or_else(Residency::default, Session::residency)
    }

    fn post_load_weight_report(&self) -> Result<crate::SharedWeightReport> {
        self.session.as_ref().ok_or_else(|| Error::runtime("no device session"))?.post_load_weight_report()
    }

    fn verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        active(&mut self.session)?.verify_shared_weights()
    }

    fn close_and_verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        self.session.take().ok_or_else(|| Error::runtime("no device session"))?.close_and_verify_shared_weights()
    }

    fn kv_bytes(&self) -> u64 {
        if let Some(n) = &self.npu_attn {
            return n.kv_bytes();
        }
        let d = &self.dims;
        let elems = (d.layers - d.conv_layers()) * d.context * d.kv_width() * 2;
        let elem_bytes = match self.kv_dtype {
            KvDtype::Fp32 => 4,
            KvDtype::Bf16 => 2,
            KvDtype::Int8 => 1,
        };
        (elems * elem_bytes) as u64
    }

    fn head_shards(&self) -> usize {
        self.dims.head_shards()
    }

    fn head_batched(&self) -> bool {
        self.batch && self.residency().batch_capacity > 0
    }

    fn set_numerics(&mut self, numerics: Numerics) {
        self.set_fast_math(numerics == Numerics::Fast);
    }

    fn set_fast_math(&mut self, on: bool) {
        self.fast = on;
        if let Some(skv) = self.spin_kv.as_mut() {
            skv.set_fast(on);
        }
    }

    fn set_kv_dtype(&mut self, dtype: KvDtype) -> Result<()> {
        let prev = self.kv_dtype;
        self.kv_dtype = dtype;
        if let Err(err) = self.rebuild_spin_kv() {
            self.kv_dtype = prev;
            return Err(err);
        }
        Ok(())
    }

    fn kv_dtype(&self) -> KvDtype {
        self.kv_dtype
    }

    fn set_async_reap(&mut self, on: bool) {
        self.async_reap = on;
        if let Some(session) = self.session.as_mut() {
            session.set_async_reap(on);
        }
    }

    fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.threads = threads.max(1);
        self.pool = crate::pool(threads)?;
        self.rebuild_spin_kv()
    }

    fn prefill_rows(&self) -> usize {
        self.prefill.rows
    }

    fn prefill(
        &mut self,
        tokens: &[i64],
        start: usize,
        predict_last: bool,
        timing: &mut Timing,
        on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        self.prefill_with_plan(tokens, &PromptPlan::empty(), start, predict_last, timing, on_row)
    }

    fn prefill_with_plan(
        &mut self,
        tokens: &[i64],
        plan: &PromptPlan,
        start: usize,
        predict_last: bool,
        timing: &mut Timing,
        mut on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        let rows = self.prefill.rows;
        let n = tokens.len();
        let w = self.dims.width;
        if rows == 0 {
            return Err(Error::runtime("batched prefill unavailable"));
        }
        if n == 0 || start.checked_add(n).is_none_or(|end| end > self.dims.context) {
            return Err(Error::range("invalid prefill range"));
        }
        if self.decode_resident && !self.prefill_bank.is_empty() {
            self.swap_bank(false)?;
        }
        let plan_ref = (!plan.is_empty()).then_some(plan);
        let lanes = self.prefill.lanes.clone().filter(|_| {
            plan_ref.is_none()
                && on_row.is_none()
                && self.vision_token.is_none()
                && self.mrope.is_none()
                && self.prefill.positions.is_empty()
                && self.prefill.planes == 1
                && self.kv_dtype == KvDtype::Fp32
        });
        let trace = lanes.is_some() && flag("DX_TRACE_PIPELINE_PREFILL");
        let mut scratch = LaneScratch::default();
        let mut c0 = 0;
        while c0 < n {
            let pair = lanes.as_deref().filter(|_| n - c0 >= 2 * rows);
            let count = if pair.is_some() { 2 * rows } else { rows.min(n - c0) };
            self.cur_pos = Some((start + c0) as u32);
            let mut chunk_vis: Vec<(usize, usize)> = Vec::new();
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::Embed,
                    "embed_prefill",
                    None,
                    self.cur_pos,
                );
                for (r, &token) in tokens[c0..c0 + count].iter().enumerate() {
                    let dst = &mut self.prefill.h[r * w..(r + 1) * w];
                    if let Some(embed) = plan_ref.and_then(|pl| pl.embed(start + c0 + r)) {
                        dst.copy_from_slice(embed);
                    } else {
                        if token < 0 || token >= self.dims.vocab as i64 {
                            return Err(Error::range("invalid token"));
                        }
                        if self.vision_token == Some(token) && (self.vision_cursor + 1) * w <= self.vision_embeds.len()
                        {
                            let vis_idx = self.vision_cursor;
                            let off = vis_idx * w;
                            dst.copy_from_slice(&self.vision_embeds[off..off + w]);
                            if !self.deepstack.is_empty() {
                                chunk_vis.push((r, vis_idx));
                            }
                            self.vision_cursor += 1;
                        } else {
                            for (h, &bits) in dst.iter_mut().zip(self.embedding.row(token as usize)) {
                                *h = f16(bits);
                            }
                        }
                    }
                }
            }
            for i in 0..self.dims.layers {
                if let Some(lanes) = pair {
                    self.prefill_layer_pair(i, start + c0, lanes, &mut scratch, trace, timing)?;
                } else {
                    self.prefill_layer(i, start + c0, count, timing)?;
                }
                if let Some(pl) = plan_ref.filter(|pl| pl.has_deepstack()) {
                    for r in 0..count {
                        if let Some(ds) = pl.deepstack(start + c0 + r, i) {
                            for (h, &v) in self.prefill.h[r * w..(r + 1) * w].iter_mut().zip(ds) {
                                *h += v;
                            }
                        }
                    }
                }
                if i < self.deepstack.len() && !chunk_vis.is_empty() {
                    let ds = &self.deepstack[i];
                    for &(r, vis_idx) in &chunk_vis {
                        let off = vis_idx * w;
                        if off + w <= ds.len() {
                            let h = &mut self.prefill.h[r * w..(r + 1) * w];
                            for (a, &b) in h.iter_mut().zip(&ds[off..off + w]) {
                                *a += b;
                            }
                        }
                    }
                }
            }
            if let Some(cb) = on_row.as_mut() {
                for r in 0..count {
                    self.hidden.copy_from_slice(&self.prefill.h[r * w..(r + 1) * w]);
                    self.predict_hidden(&mut Timing::default())?;
                    cb(c0 + r, self.output())?;
                }
            } else if c0 + count == n {
                let last = count - 1;
                self.hidden.copy_from_slice(&self.prefill.h[last * w..(last + 1) * w]);
                if predict_last {
                    if pair.is_some() {
                        self.cur_pos = Some((start + c0 + rows) as u32);
                    }
                    self.predict_hidden(timing)?;
                }
            }
            if trace && pair.is_some() {
                eprintln!("prefill_pair_wave start={} rows={rows} members=2", start + c0);
            }
            c0 += count;
        }
        Ok(())
    }

    fn after_prefill(&mut self) -> Result<()> {
        self.ensure_decode_bank()
    }

    fn set_profiler(&mut self, profiler: Option<Arc<Profiler>>) {
        self.profiler = profiler;
        self.sync_profiler_graphs();
    }

    fn set_vision_embeds(&mut self, token_id: i64, embeds: Vec<f32>) -> Result<()> {
        let w = self.dims.width;
        if embeds.is_empty() || !embeds.len().is_multiple_of(w) {
            return Err(Error::invalid(format!(
                "vision embeddings must be a non-empty multiple of {w}, got {}",
                embeds.len()
            )));
        }
        self.vision_token = Some(token_id);
        self.vision_embeds = embeds;
        self.vision_cursor = 0;
        Ok(())
    }

    fn reset_vision_cursor(&mut self) {
        self.vision_cursor = 0;
    }

    fn set_deepstack(&mut self, layers: Vec<Vec<f32>>) -> Result<()> {
        let w = self.dims.width;
        for (idx, v) in layers.iter().enumerate() {
            if v.is_empty() || !v.len().is_multiple_of(w) {
                return Err(Error::invalid(format!(
                    "deepstack[{idx}] length {} is not a positive multiple of width {w}",
                    v.len()
                )));
            }
        }
        self.deepstack = layers;
        Ok(())
    }

    fn set_mrope(&mut self, grid_thw: [usize; 3], section: [usize; 3]) -> Result<()> {
        if grid_thw.contains(&0) {
            return Err(Error::invalid("mrope grid dimensions must be positive"));
        }
        if grid_thw[0].checked_mul(grid_thw[1]).and_then(|v| v.checked_mul(grid_thw[2])).is_none() {
            return Err(Error::invalid("mrope grid product overflow"));
        }
        let half = self.dims.head_dim / 2;
        if section[0].checked_add(section[1]).and_then(|s| s.checked_add(section[2])).is_none_or(|s| s > half) {
            return Err(Error::invalid(format!("mrope section {:?} sum exceeds head_dim/2={half}", section)));
        }
        self.mrope = Some((grid_thw, section));
        Ok(())
    }

    fn prepare_prompt(&mut self, prompt: &[i64]) -> Result<()> {
        self.vision_cursor = 0;
        let Some((grid, section)) = self.mrope else {
            return Ok(());
        };
        let Some(vis_tok) = self.vision_token else {
            return Err(Error::invalid("--mrope-grid requires --image-token-id / --vis4"));
        };
        if self.rotary_base.is_empty() {
            self.rotary_base = self.rotary.clone();
        }
        build_interleaved_mrope_table(
            &self.rotary_base,
            &mut self.rotary,
            self.dims.head_dim,
            self.dims.context,
            prompt,
            vis_tok,
            grid,
            section,
        )?;
        if let Some(skv) = self.spin_kv.as_mut() {
            skv.invalidate_rotary();
        }
        Ok(())
    }

    fn forward(&mut self, token: i64, position: i64, predict: bool, timing: &mut Timing) -> Result<()> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if token < 0 || token >= self.dims.vocab as i64 || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input token or position exceeds model limits"));
        }
        if let Some(sa) = &self.step_a {
            if predict && !sa.has_logits_head {
                return Err(Error::invalid(
                    "full logits requested (--trace / --ref-topk / --temperature > 0) but headXX.dxnn shards are absent",
                ));
            }
            self.forward_step_a(token as usize, position as usize, timing)?;
            if predict {
                self.predict_next(timing)?;
            }
            return Ok(());
        }
        let vision_idx = {
            let prof = self.profiler.clone();
            let _g = Profiler::scope_host(prof.as_deref(), HostOpKind::Embed, "embed", None, Some(position as u32));
            self.load_token_hidden(token)
        };
        self.forward_loaded_with_plan(position as usize, None, vision_idx, predict, timing)
    }

    fn forward_embed(&mut self, embed: &[f32], position: i64, predict: bool, timing: &mut Timing) -> Result<()> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if embed.len() != self.dims.width || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input embedding width or position exceeds model limits"));
        }
        self.hidden.copy_from_slice(embed);
        self.forward_loaded(position as usize, predict, timing)
    }

    fn forward_embed_with_plan(
        &mut self,
        embed: &[f32],
        plan: &PromptPlan,
        position: i64,
        predict: bool,
        timing: &mut Timing,
    ) -> Result<()> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if embed.len() != self.dims.width || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input embedding width or position exceeds model limits"));
        }
        self.hidden.copy_from_slice(embed);
        self.forward_loaded_with_plan(position as usize, Some(plan), None, predict, timing)
    }

    fn forward_greedy(&mut self, token: i64, position: i64, timing: &mut Timing) -> Result<usize> {
        self.forward_argmax(token, position, timing)
    }

    fn forward_argmax(&mut self, token: i64, position: i64, timing: &mut Timing) -> Result<usize> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if token < 0 || token >= self.dims.vocab as i64 || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input token or position exceeds model limits"));
        }
        if self.step_a.is_some() {
            self.forward_step_a(token as usize, position as usize, timing)?;
            return self.predict_argmax_npu(timing);
        }
        let vision_idx = {
            let prof = self.profiler.clone();
            let _g = Profiler::scope_host(prof.as_deref(), HostOpKind::Embed, "embed", None, Some(position as u32));
            self.load_token_hidden(token)
        };
        let position = position as usize;
        let has_ds = self.has_vision_deepstack(vision_idx);
        if self.decode.hybrid_mega {
            if has_ds {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            if let Some(best) = self.forward_hybrid_mega(position, timing, HeadMode::Argmax)? {
                Ok(best)
            } else {
                self.predict_argmax(timing)
            }
        } else if self.decode.mega {
            if has_ds && !self.mega_supports_deepstack(None, position, vision_idx) {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            if let Some(best) = self.forward_mega(position, None, vision_idx, timing, HeadMode::Argmax)? {
                Ok(best)
            } else {
                self.predict_argmax(timing)
            }
        } else {
            for index in 0..self.dims.layers {
                self.forward_layer(index, position, timing)?;
                self.apply_layer_deepstack(index, None, position, vision_idx);
            }
            let w = self.dims.width;
            let final_norm = self.norms.len() - w;
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::RmsNorm,
                    "final_rms_norm",
                    None,
                    self.cur_pos,
                );
                rms_mode(self.fast, &self.hidden, &self.norms[final_norm..], &mut self.normalized, self.dims.epsilon);
            }
            self.predict_argmax(timing)
        }
    }
}

/// Recompose a 1D `[rotary_rows, head_dim]` `[cos, sin]` table into an interleaved 3D MRoPE
/// table for `prompt` (plus trailing 1D decode positions up to `ctx`), matching Qwen3-VL / Qwen3.5.
#[allow(clippy::too_many_arguments)]
fn build_interleaved_mrope_table(
    base: &[f32],
    out: &mut [f32],
    hd: usize,
    ctx: usize,
    prompt: &[i64],
    vis_tok: i64,
    grid: [usize; 3],
    section: [usize; 3],
) -> Result<()> {
    let half = hd / 2;
    let base_rows = base.len() / hd;
    let [gt, gh, gw] = grid;
    let vis_count = gt
        .checked_mul(gh)
        .and_then(|v| v.checked_mul(gw))
        .ok_or_else(|| Error::invalid("mrope grid product overflow"))?;
    let mut pos3 = Vec::with_capacity(ctx);
    let mut cur = 0usize;
    let mut idx = 0usize;
    while idx < prompt.len() {
        if prompt[idx] == vis_tok {
            let mut end = idx;
            while end < prompt.len() && prompt[end] == vis_tok {
                end += 1;
            }
            let run = end - idx;
            if run != vis_count {
                return Err(Error::invalid(format!(
                    "mrope image token run {run} != grid product {gt}*{gh}*{gw}={vis_count}"
                )));
            }
            for k in 0..vis_count {
                let ti = k / (gh * gw);
                let hi = (k / gw) % gh;
                let wi = k % gw;
                pos3.push([cur + ti, cur + hi, cur + wi]);
            }
            cur += gt.max(gh).max(gw);
            idx = end;
        } else {
            pos3.push([cur, cur, cur]);
            cur += 1;
            idx += 1;
        }
    }
    while pos3.len() < ctx {
        pos3.push([cur, cur, cur]);
        cur += 1;
    }
    let h_lim = section[1] * 3;
    let w_lim = section[2] * 3;
    for (row, &[pt, ph, pw]) in pos3.iter().take(ctx).enumerate() {
        let max_p = pt.max(ph).max(pw);
        if max_p >= base_rows {
            return Err(Error::range(format!("mrope position {max_p} exceeds rotary table rows {base_rows}")));
        }
        let dst = &mut out[row * hd..(row + 1) * hd];
        for j in 0..half {
            let p = if j % 3 == 1 && j < h_lim {
                ph
            } else if j % 3 == 2 && j < w_lim {
                pw
            } else {
                pt
            };
            dst[j] = base[p * hd + j];
            dst[half + j] = base[p * hd + half + j];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn mrope_interleaved_recomposition_matches_qwen3vl() {
        let hd = 128;
        let half = hd / 2;
        let ctx = 240;
        let theta = 5_000_000.0f64;
        let mut base = vec![0.0f32; ctx * hd];
        for p in 0..ctx {
            for j in 0..half {
                let inv = 1.0 / theta.powf((2 * j) as f64 / hd as f64);
                let ang = (p as f64) * inv;
                base[p * hd + j] = ang.cos() as f32;
                base[p * hd + half + j] = ang.sin() as f32;
            }
        }
        // Prompt: 4 text tokens + 196 image tokens (1x14x14) + 5 text tokens
        let mut prompt = vec![1, 2, 3, 4];
        prompt.extend(std::iter::repeat_n(151_655, 196));
        prompt.extend([10, 11, 12, 13, 14]);
        let mut out = vec![0.0f32; ctx * hd];
        build_interleaved_mrope_table(&base, &mut out, hd, ctx, &prompt, 151_655, [1, 14, 14], [24, 20, 20]).unwrap();
        // Text token 2 -> (2, 2, 2)
        assert_eq!(&out[2 * hd..3 * hd], &base[2 * hd..3 * hd]);
        // Image token k = 3*14 + 7 = 49 (pos = 4 + 49 = 53): t=4, h=4+3=7, w=4+7=11
        let r = 53;
        assert_eq!(out[r * hd], base[4 * hd]); // j=0 -> T=4
        assert_eq!(out[r * hd + 1], base[7 * hd + 1]); // j=1 -> H=7
        assert_eq!(out[r * hd + 2], base[11 * hd + 2]); // j=2 -> W=11
        assert_eq!(out[r * hd + 58], base[7 * hd + 58]); // j=58 -> H=7 (< 60)
        assert_eq!(out[r * hd + 59], base[11 * hd + 59]); // j=59 -> W=11 (< 60)
        assert_eq!(out[r * hd + 60], base[4 * hd + 60]); // j=60 -> T=4 (>= 60)
        assert_eq!(out[r * hd + 63], base[4 * hd + 63]); // j=63 -> T=4
        // Post-image text token 0 (pos = 200): cur = 4 + 14 = 18 -> (18, 18, 18)
        assert_eq!(&out[200 * hd..201 * hd], &base[18 * hd..19 * hd]);
        // First decode token (pos = 205): cur = 18 + 5 = 23 -> (23, 23, 23)
        assert_eq!(&out[205 * hd..206 * hd], &base[23 * hd..24 * hd]);
    }

    use super::*;
    use crate::TestPack;
    use crate::test_dxnn::write_dxnn;
    use std::fs;

    #[test]
    fn wide_shards_are_independent_of_model_shape() {
        let p = TestPack::new("wide");
        for (width, count) in [(50688, 3), (25344, 6), (8192, 19)] {
            p.write("dims.txt", format!("28 1024 3072 16 8 128 151936 {width} 16 1 1e-6 1 42"));
            let d = Dimensions::load(&p.0, 16).unwrap();
            assert_eq!((d.shard, d.head_shards()), (width, count));
        }
        p.write("zoo.txt", "0 0");
        for (shard, ffn, valid) in [(65472, 32768, true), (65473, 32768, false), (1, 32769, false)] {
            p.write("dims.txt", format!("1 2048 {ffn} 16 4 128 128000 {shard} 16 1 1e-6 1 42"));
            assert_eq!(Dimensions::load(&p.0, 16).is_ok(), valid);
        }
    }

    fn tiny_pack(name: &str) -> (TestPack, Dimensions) {
        let p = TestPack::new(name);
        p.write("dims.txt", "3 64 384 2 1 64 151936 50688 16 1 1e-6 1 42");
        p.write("zoo.txt", "0 0 0 0");
        p.write("l00_mega.dxnn", []);
        let d = Dimensions::load(&p.0, 16).unwrap();
        (p, d)
    }

    #[test]
    fn decode_plan_detects_sharded_qkv_o_and_ffn2_groups() {
        let p = TestPack::new("sharded-plan");
        p.write("dims.txt", "2 64 384 2 1 64 151936 50688 16 1 1e-6 1 42");
        p.write("zoo.txt", "0 0 0");
        let d = Dimensions::load(&p.0, 16).unwrap();
        for i in 0..2 {
            for s in 0..3 {
                p.write(&format!("l{i:02}_qkv_s{s}.dxnn"), []);
                p.write(&format!("l{i:02}_o_s{s}.dxnn"), []);
                p.write(&format!("l{i:02}_ffn2_s{s}.dxnn"), []);
            }
        }
        assert!(fused_ffn_graphs(&p.0));
        assert_eq!(fused_layers(&p.0, &d), vec![true, true]);
        let plan = DecodePlan::build(&p.0, &d, true, true);
        assert!(plan.ffn2);
        assert!(!plan.mega);
        assert_eq!(plan.layers.len(), 2);
        assert_eq!(plan.layers[0].first, 0);
        assert_eq!((plan.layers[0].qkv_shards, plan.layers[0].o_shards, plan.layers[0].ffn_shards), (3, 3, 3));
        assert_eq!(plan.layers[1].first, 9);
        assert_eq!((plan.layers[1].qkv_shards, plan.layers[1].o_shards, plan.layers[1].ffn_shards), (3, 3, 3));
        assert_eq!(plan.groups, vec![(0, 3), (3, 3), (6, 3), (9, 3), (12, 3), (15, 3)]);
        assert_eq!(plan.head_offset, 18);
        assert_eq!(plan.paths.len(), 18 + d.head_shards());
    }

    #[test]
    fn sharded_prefill_plan_uses_contiguous_groups_and_validates_rows() {
        let p = tiny_zoo_pack("sharded-prefill-plan");
        let d = Dimensions::load(&p.0, 16).unwrap();
        for i in 0..d.layers {
            for (kind, k, outputs) in [
                ("qkv", d.width, [d.operator_in(i) - 32, 16, 16]),
                ("o", d.operator_out(i), [d.width - 32, 16, 16]),
                ("ffn2", d.width, [d.width; 3]),
            ] {
                for (s, n) in outputs.into_iter().enumerate() {
                    write_dxnn(&p.0.join(format!("p{i:02}_{kind}_s{s}.dxnn")), 16, k, n, &[s as u8], 960);
                }
            }
        }
        assert!(has_prefill(&p.0));
        let pf = PrefillPlan::detect(&p.0, &d).unwrap();
        assert!(pf.ffn2);
        assert_eq!(pf.groups, [(0, 3), (3, 3), (6, 3), (9, 3), (12, 3), (15, 3)]);
        assert_eq!(pf.layers[1].first, 9);
        let names: Vec<_> = pf.paths[..9].iter().map(|p| p.file_name().unwrap().to_str().unwrap()).collect();
        let order = ["qkv", "o", "ffn2"].map(|kind| [0, 1, 2].map(|s| format!("p00_{kind}_s{s}.dxnn")));
        assert_eq!(names, order.concat());
        let session = SessionPlan::open(&pf.paths).unwrap();
        assert_eq!(pf.rows(session.models(), &d).unwrap(), 16);
        assert!(session.memory_for(Submission::Fast, &pf.groups, None).is_ok());

        write_dxnn(&p.0.join("p01_ffn2_s2.dxnn"), 8, d.width, d.width, &[2], 960);
        let session = SessionPlan::open(&pf.paths).unwrap();
        assert!(pf.rows(session.models(), &d).unwrap_err().to_string().contains("p01_ffn2_s2.dxnn"));

        // The same projection cannot have both forms. Whole graphs still work on their own.
        for i in 0..d.layers {
            for kind in ["qkv", "o", "ffn2"] {
                p.write(&format!("p{i:02}_{kind}.dxnn"), []);
            }
        }
        let err = PrefillPlan::detect(&p.0, &d).unwrap_err().to_string();
        assert!(err.contains("p00_ffn2_s0.dxnn") && err.contains("p00_ffn2.dxnn"), "{err}");
        for path in &pf.paths {
            fs::remove_file(path).unwrap();
        }
        for pf in [PrefillPlan::detect(&p.0, &d).unwrap(), PrefillPlan::detect_embed(&p.0, &d).unwrap()] {
            assert!(pf.ffn2 && pf.groups.is_empty() && pf.layers.is_empty());
            assert_eq!(pf.paths[0], p.0.join("p00_qkv.dxnn"));
            assert_eq!(pf.paths.len(), 3 * d.layers);
        }
    }

    #[test]
    fn decode_only_pack_keeps_main_order_and_memory_plan() {
        let (pack, d) = bank_pack("decode-only", 1, 1);
        for path in prefill_paths(&pack.0, &d) {
            fs::remove_file(path).unwrap();
        }
        assert!(!has_prefill(&pack.0));
        let decode = DecodePlan::detect(&pack.0, &d);
        let names = ["l00_qkv.dxnn", "l00_o.dxnn", "l00_mlp_in.dxnn", "l00_mlp_out.dxnn", "head00.dxnn"];
        assert_eq!(decode.paths, names.map(|name| pack.0.join(name)));
        assert!(decode.groups.is_empty());
        assert_eq!(decode.head_offset, 4);
        let memory =
            SessionPlan::open(&decode.paths).unwrap().memory_for(Submission::Fast, &decode.groups, None).unwrap();
        assert_eq!(
            memory,
            SessionMemory { graph_bytes: 10 * dx_uapi::PAGE, io_bytes: dx_uapi::PAGE, shared_weight_bytes: 0 }
        );

        // The loader opens the same order and keeps the decode groups. Larger weight sections
        // tell the graphs of equal shape apart.
        for (name, weights) in [("l00_mlp_out.dxnn", 9000), ("head00.dxnn", 18000)] {
            fs::remove_file(pack.0.join(name)).unwrap();
            write_dxnn(&pack.0.join(name), 1, 16, 16, &vec![7; weights], 960);
        }
        for shards in [1, 3] {
            if shards > 1 {
                fs::remove_file(pack.0.join("l00_qkv.dxnn")).unwrap();
                for s in 0..shards {
                    write_dxnn(&pack.0.join(format!("l00_qkv_s{s}.dxnn")), 1, d.width, 16, b"d", 960);
                }
            }
            let expected = DecodePlan::detect(&pack.0, &d);
            let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
            let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            let dec =
                Decoder::build(&pack.0, &pack.0, None, 16, false, device, BuildMode::Text(PrefillInvocation::Dynamic))
                    .unwrap();
            let files = SessionPlan::open(&expected.paths).unwrap();
            for (i, file) in files.models().iter().enumerate() {
                let loaded = dec.session().unwrap().model(i).unwrap();
                assert!(loaded.inputs == file.inputs && loaded.outputs == file.outputs, "graph {i}");
                assert_eq!(loaded.weight.size, file.weight.size, "graph {i}");
            }
            assert!(dec.session().unwrap().model(files.models().len()).is_err());
            assert_eq!(dec.head_offset, 3 + shards);
            assert_eq!(dec.session().unwrap().group_of(0), (shards > 1).then_some(0));
        }
    }

    #[test]
    fn short_group_is_not_used_after_a_failed_swap() {
        // Room for each bank alone, not for both: the decode bank loads after the prompt.
        let (pack, d) = bank_pack("short-group-swap", 1, dx_uapi::FAST_MAX_PLANS as usize - 10);
        fs::remove_file(pack.0.join("l00_qkv.dxnn")).unwrap();
        for s in 0..2 {
            // 32 of 48 channels; without a third part the numbering has no gap.
            write_dxnn(&pack.0.join(format!("l00_qkv_s{s}.dxnn")), 1, d.width, 16, b"d", 960);
        }
        let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        let mut dec = Decoder::build(
            &pack.0,
            &pack.0,
            Some(&pack.0),
            16,
            false,
            device,
            BuildMode::Text(PrefillInvocation::Dynamic),
        )
        .unwrap();
        assert!(!dec.decode_resident);
        for attempt in 0..2 {
            let err = dec.after_prefill().expect_err(&format!("attempt {attempt} must fail"));
            assert!(err.message.contains("outputs 32 < 48"), "{err}");
            assert!(dec.session().is_err());
        }
    }

    #[test]
    fn incomplete_decode_groups_are_refused() {
        let (pack, d) = bank_pack("incomplete-decode-group", 2, 1);
        let shard = |i, s| pack.0.join(format!("l{i:02}_ffn2_s{s}.dxnn"));
        for i in 0..d.layers {
            for s in 0..4 {
                write_dxnn(&shard(i, s), 1, d.width, d.width, &[s as u8], 960);
            }
        }
        let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        let load =
            || Decoder::build(&pack.0, &pack.0, None, 16, false, device, BuildMode::Text(PrefillInvocation::Dynamic));
        drop(load().unwrap());
        // One part missing in the middle, then the last one: without it the numbering has no gap.
        // Without the first or second part, whole graphs would take the group's place.
        for (layer, missing, found) in [
            (1, 2, "l01_ffn2_s0.dxnn, l01_ffn2_s1.dxnn, l01_ffn2_s3.dxnn"),
            (1, 3, "l01_ffn2_s2.dxnn"),
            (0, 0, "l00_ffn2_s1.dxnn"),
            (0, 1, "l00_ffn2_s0.dxnn, l00_ffn2_s2.dxnn"),
            (1, 1, "l01_ffn2_s0.dxnn, l01_ffn2_s2.dxnn"),
        ] {
            let hidden = pack.0.join("hidden");
            fs::rename(shard(layer, missing), &hidden).unwrap();
            let err = load().unwrap_err();
            assert!(err.message.contains("incomplete decode group") && err.message.contains(found), "{err}");
            assert!(
                err.message.contains(&format!("missing l{layer:02}_ffn2_s{missing}.dxnn (expected 4 parts, all layers need the same number of parts)")),
                "{err}"
            );
            fs::rename(&hidden, shard(layer, missing)).unwrap();
        }
        drop(load().unwrap());

        // A two-part group that lost its last part.
        for i in 0..d.layers {
            for s in [2, 3] {
                fs::remove_file(shard(i, s)).unwrap();
            }
        }
        drop(load().unwrap());
        fs::remove_file(shard(1, 1)).unwrap();
        write_dxnn(&pack.0.join("l01_ffn2.dxnn"), 1, d.width, d.width, b"w", 960);
        let err = load().unwrap_err();
        assert!(err.message.contains("found l01_ffn2_s0.dxnn, missing l01_ffn2_s1.dxnn (expected 2 parts, all layers need the same number of parts)"), "{err}");
        write_dxnn(&shard(1, 1), 1, d.width, d.width, &[1], 960);

        // A ShortConv layer doesn't use the projections, so their parts may lie beside its graph.
        for s in 0..2 {
            write_dxnn(&pack.0.join(format!("l00_qkv_s{s}.dxnn")), 1, d.width, 24, b"c", 960);
        }
        let mut plan = DecodePlan::detect(&pack.0, &d);
        plan.check_shards(&pack.0).unwrap();
        plan.layers[0].shortconv = true;
        plan.layers[0].qkv_shards = 1;
        plan.check_shards(&pack.0).unwrap();
        plan.layers[0].shortconv = false;
        assert!(plan.check_shards(&pack.0).unwrap_err().message.contains("l00_qkv_s0.dxnn, l00_qkv_s1.dxnn"));

        // Files that open by name count even if the folder can't be listed.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |bits| fs::set_permissions(&pack.0, fs::Permissions::from_mode(bits)).unwrap();
            mode(0o300);
            let result = load().map(drop);
            mode(0o700);
            result.unwrap();
        }
    }

    #[test]
    fn split_prefill_refuses_encoded_input_before_group_planning() {
        use crate::test_dxnn::write_projection2_dxnn;

        let (pack, d) = bank_pack("split-prefill-encoded", 1, 1);
        fs::remove_file(pack.0.join("p00_qkv.dxnn")).unwrap();
        write_dxnn(&pack.0.join("p00_qkv_s0.dxnn"), 2, d.width, 16, b"a", 960);
        let encoded = pack.0.join("p00_qkv_s1.dxnn");
        write_projection2_dxnn(&encoded, 2, d.width, d.qkv_width() - 16, 127.0, 0.0, b"b", 960);

        let err =
            Decoder::new_with_prefill(&pack.0, &pack.0, None, 16, Submission::Fast, 0, false).unwrap_err().to_string();
        assert!(err.contains("encoded INT8 input") && err.contains("p00_qkv_s1.dxnn"), "{err}");
    }

    #[test]
    fn embed_refuses_split_prefill_with_the_filename() {
        let (pack, d) = bank_pack("embed-split-prefill", 1, 1);
        fs::remove_file(pack.0.join("p00_o.dxnn")).unwrap();
        for s in 0..2 {
            write_dxnn(&pack.0.join(format!("p00_o_s{s}.dxnn")), 2, d.query_width(), d.width / 2, &[s as u8], 960);
        }
        let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        for planes in [1, 2] {
            let err = Decoder::open_embed_with_planes(&pack.0, &pack.0, 16, planes, device).unwrap_err().to_string();
            assert!(err.contains("--embed does not support split prefill") && err.contains("p00_o_s"), "{err}");
        }
    }

    #[test]
    fn malformed_split_prefill_errors_name_the_file() {
        let (pack, d) = bank_pack("malformed-split-prefill", 1, 1);
        for path in prefill_paths(&pack.0, &d) {
            fs::remove_file(path).unwrap();
        }
        for (files, offending, detail) in [
            (&["p00_qkv_s0.dxnn"][..], "p00_qkv_s0.dxnn", "at least two shards"),
            (&["p00_qkv_s2.dxnn"][..], "p00_qkv_s2.dxnn", "expected p00_qkv_s0.dxnn"),
            (
                &["p00_qkv_s0.dxnn", "p00_qkv_s1.dxnn", "p00_qkv_s3.dxnn"][..],
                "p00_qkv_s3.dxnn",
                "expected p00_qkv_s2.dxnn",
            ),
            (
                &["p00_qkv.dxnn", "p00_qkv_s0.dxnn", "p00_qkv_s1.dxnn"][..],
                "p00_qkv_s0.dxnn",
                "conflicts with whole graph",
            ),
            (&["p00_mlp_in_s0.dxnn"][..], "p00_mlp_in_s0.dxnn", "unsupported split prefill"),
            (&["p00_ffn_s0.dxnn"][..], "p00_ffn_s0.dxnn", "unsupported split prefill"),
            (&["p00_mlp_out.dxnn", "p00_mlp_out_s0.dxnn"][..], "p00_mlp_out_s0.dxnn", "unsupported split prefill"),
        ] {
            for file in files {
                pack.write(file, []);
            }
            assert!(has_prefill(&pack.0));
            let err = Decoder::new_with_prefill(&pack.0, &pack.0, None, 16, Submission::Fast, 0, false)
                .unwrap_err()
                .to_string();
            assert!(err.contains(offending) && err.contains(detail), "{err}");
            for file in files {
                fs::remove_file(pack.0.join(file)).unwrap();
            }
        }
    }

    #[test]
    fn mixed_split_prefill_rejects_invalid_whole_graph_io() {
        use crate::test_dxnn::write_dxnn_tensors;
        use dx_rt_test::MockCard;

        let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let (card, _guard) = MockCard::install(1 << 20, 0);
        for (kind, split_kind, inputs, outputs, split_width) in [
            ("qkv", "o", &[8, 8][..], &[48][..], 8),
            ("o", "qkv", &[8, 8], &[16], 24),
            ("qkv", "o", &[8], &[48], 8),
            ("qkv", "o", &[16], &[24, 24], 8),
            ("qkv", "o", &[], &[48], 8),
            ("qkv", "o", &[16], &[], 8),
        ] {
            let (pack, _) = bank_pack("mixed-split-prefill", 1, 1);
            let whole = pack.0.join(format!("p00_{kind}.dxnn"));
            fs::remove_file(pack.0.join(format!("p00_{split_kind}.dxnn"))).unwrap();
            write_dxnn_tensors(&whole, 2, inputs, outputs, b"w", 960);
            for s in 0..2 {
                write_dxnn(&pack.0.join(format!("p00_{split_kind}_s{s}.dxnn")), 2, 16, split_width, b"s", 960);
            }
            let err = Decoder::build(
                &pack.0,
                &pack.0,
                Some(&pack.0),
                16,
                false,
                device,
                BuildMode::Text(PrefillInvocation::Dynamic),
            )
            .unwrap_err();
            let detail = if inputs.is_empty() || outputs.is_empty() {
                "graph tensor count"
            } else {
                "prefill tensor size or type mismatch"
            };
            assert!(err.message.contains(detail) && err.message.contains(whole.to_str().unwrap()), "{err}");
        }
        assert!(card.lock().unwrap().calls.is_empty());
    }

    #[test]
    fn whole_mlp_graphs_beside_split_prefill_may_have_several_inputs() {
        use crate::test_dxnn::write_dxnn_tensors;

        let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        for (kind, output) in [("mlp_in", 32), ("mlp_out", 16)] {
            let (pack, d) = bank_pack("mixed-split-mlp", 1, 1);
            fs::remove_file(pack.0.join("p00_qkv.dxnn")).unwrap();
            for s in 0..2 {
                write_dxnn(&pack.0.join(format!("p00_qkv_s{s}.dxnn")), 2, d.width, 24, b"s", 960);
            }
            let whole = pack.0.join(format!("p00_{kind}.dxnn"));
            let load = || {
                Decoder::build(
                    &pack.0,
                    &pack.0,
                    Some(&pack.0),
                    16,
                    false,
                    device,
                    BuildMode::Text(PrefillInvocation::Dynamic),
                )
            };
            let (card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            card.lock().unwrap().exec_inf_us = Some(1000);
            fs::remove_file(&whole).unwrap();
            write_dxnn_tensors(&whole, 2, &[8, 8], &[output], b"w", 960);
            let mut dec = load().unwrap();
            assert_eq!(dec.prefill.rows, 2);
            dec.prefill(&[0, 1, 2], 0, false, &mut Timing::default(), None).unwrap();
            let err = dec.set_activation_planes(2).unwrap_err();
            assert!(err.message.contains("unsupported with split prefill graphs"), "{err}");
            fs::remove_file(&whole).unwrap();
            write_dxnn_tensors(&whole, 2, &[8, 4], &[output], b"w", 960);
            let err = load().unwrap_err();
            assert!(err.message.contains(whole.to_str().unwrap()), "{err}");
        }
    }

    #[test]
    fn split_prefill_quant_manifest_requires_shard_stems() {
        let (pack, d) = bank_pack("split-prefill-quant", 1, 1);
        for prefix in ['l', 'p'] {
            fs::remove_file(pack.0.join(format!("{prefix}00_qkv.dxnn"))).unwrap();
            for s in 0..2 {
                let rows = if prefix == 'l' { 1 } else { 2 };
                write_dxnn(&pack.0.join(format!("{prefix}00_qkv_s{s}.dxnn")), rows, d.width, 24, b"w", 960);
            }
        }
        let err = dx_pack::group_graphs(&[&pack.0], "l00_qkv").unwrap_err();
        assert!(err.message.contains("neither l00_qkv.dxnn nor l00_qkv00.dxnn"), "{err}");
        assert_eq!(dx_pack::group_graphs(&[&pack.0], "p00_qkv_s1").unwrap(), [pack.0.join("p00_qkv_s1.dxnn")]);
        pack.write("quant.json", r#"{"version":1,"bits":{"p00_qkv":8}}"#);
        let err = Decoder::new_with_prefill(&pack.0, &pack.0, None, 16, Submission::Fast, 0, false).unwrap_err();
        assert!(err.message.contains("quant.json group p00_qkv") && err.message.contains("p00_qkv_s0.dxnn"), "{err}");
        assert!(err.message.contains("Use each shard's file stem"), "{err}");
        // A shard's stem passes the guard and reaches the check of that file.
        pack.write("quant.json", r#"{"version":1,"bits":{"p00_qkv_s1":8}}"#);
        let err = Decoder::new_with_prefill(&pack.0, &pack.0, None, 16, Submission::Fast, 0, false).unwrap_err();
        let shard = pack.0.join("p00_qkv_s1.dxnn");
        assert!(err.message.contains(&format!("{}: has no weight tiles", shard.display())), "{err}");
        pack.write("quant.json", r#"{"version":1,"bits":{"p00_qkv":8}}"#);

        // With separate folders the key may name a whole graph beside the decode graphs.
        let prefill = TestPack::new("split-prefill-quant-dir");
        for path in prefill_paths(&pack.0, &d).into_iter().skip(1) {
            fs::rename(&path, prefill.0.join(path.file_name().unwrap())).unwrap();
        }
        for name in ["p00_qkv_s0.dxnn", "p00_qkv_s1.dxnn"] {
            fs::rename(pack.0.join(name), prefill.0.join(name)).unwrap();
        }
        let whole = pack.0.join("p00_qkv.dxnn");
        write_dxnn(&whole, 2, d.width, d.qkv_width(), b"w", 960);
        let err =
            Decoder::new_with_prefill(&pack.0, &pack.0, Some(&prefill.0), 16, Submission::Fast, 0, false).unwrap_err();
        assert!(err.message.contains(&format!("{}: has no weight tiles", whole.display())), "{err}");
    }

    #[test]
    fn split_prefill_checks_decode_shard_counts() {
        for (kind, width) in [("qkv", 48), ("o", 16), ("ffn2", 16)] {
            let (pack, _) = bank_pack("split-prefill-counts", 1, 1);
            if kind == "ffn2" {
                fs::remove_file(pack.0.join("p00_mlp_in.dxnn")).unwrap();
                fs::remove_file(pack.0.join("p00_mlp_out.dxnn")).unwrap();
            } else {
                fs::remove_file(pack.0.join(format!("p00_{kind}.dxnn"))).unwrap();
            }
            let decode_shard = |s| pack.0.join(format!("l00_{kind}_s{s}.dxnn"));
            let prompt_shard = |s| pack.0.join(format!("p00_{kind}_s{s}.dxnn"));
            let width_for = |s, parts| if kind == "ffn2" { width } else { width * (s + 1) / parts - width * s / parts };
            for s in 0..3 {
                write_dxnn(&decode_shard(s), 1, 16, width_for(s, 3), b"d", 960);
            }
            for s in 0..2 {
                write_dxnn(&prompt_shard(s), 2, 16, width_for(s, 2), b"p", 960);
            }
            let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            let load = || Decoder::new_with_prefill(&pack.0, &pack.0, None, 16, Submission::Fast, 0, false);
            if kind != "ffn2" {
                // Both groups cover the projection, so their counts may differ.
                drop(load().unwrap());
                write_dxnn(&prompt_shard(1), 2, 16, width / 2 - 1, b"p", 960);
                let err = load().unwrap_err();
                assert!(err.message.contains(prompt_shard(0).to_str().unwrap()), "{err}");
                assert!(err.message.contains("prefill tensor size or type mismatch"), "{err}");
            } else {
                let err = load().unwrap_err();
                assert!(err.message.contains(prompt_shard(0).to_str().unwrap()), "{err}");
                assert!(err.message.contains("has 2 shards, expected 3 to match decode"), "{err}");
                for s in 0..3 {
                    fs::remove_file(decode_shard(s)).unwrap();
                }
                write_dxnn(&pack.0.join("l00_ffn2.dxnn"), 1, 16, width, b"d", 960);
                let err = load().unwrap_err();
                assert!(err.message.contains(prompt_shard(0).to_str().unwrap()), "{err}");
                assert!(err.message.contains("requires a matching split decode FFN2 group"), "{err}");
            }
        }
    }

    #[test]
    fn split_and_whole_prefill_match_bit_for_bit_on_the_mock_card() {
        use dx_rt_test::{Call, MockCard};

        const ROWS: usize = 4;
        const W: usize = 16;
        const TOKENS: [i64; 10] = [2, 5, 9, 3, 1, 0, 7, 8, 4, 6];
        const LAYERS: usize = 2;
        const DECODE_BODY: usize = 7 * LAYERS;
        const DECODE_GROUPS: usize = 3 * LAYERS;
        let specs = [("qkv", &[32, 16][..], 48), ("o", &[8, 8][..], W), ("ffn2", &[16, 16, 16][..], W)];
        let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };

        // `split[i]` is the form of projection `i % 3` in layer `i / 3`.
        let run = |pack: &TestPack, split: [bool; 3 * LAYERS], head_shards, swap: bool| {
            let folder = TestPack::new("prefill-parity-graphs");
            let first_graph = if swap { 0 } else { DECODE_BODY + head_shards };
            let first_group = if swap { 0 } else { DECODE_GROUPS };
            let mut prompt_graphs = 0;
            let mut groups = Vec::new();
            let slots = std::array::from_fn::<_, { 3 * LAYERS }, _>(|i| {
                let (kind, parts, full_width) = specs[i % 3];
                let widths = if split[i] { parts } else { std::slice::from_ref(&full_width) };
                for (s, &width) in widths.iter().enumerate() {
                    let shard = if split[i] { format!("_s{s}") } else { String::new() };
                    let path = folder.0.join(format!("p{:02}_{kind}{shard}.dxnn", i / 3));
                    write_dxnn(&path, ROWS, W, width, &[(4 * i + s) as u8], 960);
                }
                let graph = first_graph + prompt_graphs;
                prompt_graphs += widths.len();
                if split[i] {
                    groups.push(graph);
                    dx_uapi::FAST_MAX_PLANS - (first_group + groups.len()) as u32
                } else {
                    graph as u32
                }
            });
            let head = if swap { prompt_graphs } else { DECODE_BODY };
            let head_slots = head as u32..(head + head_shards) as u32;
            let expected_calls: Vec<_> = TOKENS
                .chunks(ROWS)
                .flat_map(|chunk| slots.into_iter().chain(chunk.iter().flat_map(|_| head_slots.clone())))
                .collect();
            let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            {
                let head_slots = head_slots.clone();
                let mut state = card.lock().unwrap();
                state.exec_inf_us = Some(1000);
                state.eval = Some(Box::new(move |slot, inp, out| {
                    let input = |row, channel| {
                        let at = (row * W + channel) * 4;
                        f32::from_le_bytes(inp[at..at + 4].try_into().unwrap())
                    };
                    let Some(index) = slots.iter().position(|&s| s == slot) else {
                        assert!(head_slots.contains(&slot), "unexpected head slot {slot}");
                        let shard = (slot - head_slots.start) as f32;
                        for (c, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                            dst.copy_from_slice(&(input(0, (c * 5) % W) + shard).to_le_bytes());
                        }
                        return;
                    };
                    let (projection, split) = (index % 3, split[index]);
                    let (_, parts, full_width) = &specs[projection];
                    let widths = if split { *parts } else { std::slice::from_ref(full_width) };
                    let mut arena = 0;
                    let mut column = 0;
                    out.fill(0xff);
                    for (shard, &width) in widths.iter().enumerate() {
                        let stride = width.next_multiple_of(16) * 4;
                        for row in 0..ROWS {
                            for c in 0..width {
                                let channel = column + c;
                                let x = input(row, (channel * 7 + index) % W);
                                let y = if projection == 2 {
                                    // Cancel large partials before adding the small partial or the residual.
                                    let partials = [x * 1e20, x * -1e20, x * 0.25];
                                    if split { partials[shard] } else { (partials[0] + partials[1]) + partials[2] }
                                } else {
                                    x * (1 + (channel + index) % 5) as f32 * 0.125
                                };
                                let dst = arena + row * stride + c * 4;
                                out[dst..dst + 4].copy_from_slice(&y.to_le_bytes());
                            }
                        }
                        arena += ROWS * stride;
                        if projection != 2 {
                            column += width;
                        }
                    }
                }));
            }
            let mut dec = Decoder::build(
                &pack.0,
                &pack.0,
                Some(&folder.0),
                16,
                false,
                device,
                BuildMode::Text(PrefillInvocation::Dynamic),
            )
            .unwrap();
            assert_eq!(dec.prefill.rows, ROWS);
            assert_eq!(dec.prefill.first_graph, first_graph);
            assert_eq!(dec.decode_resident, !swap);
            let assert_prefill_bank = |dec: &Decoder| {
                assert_eq!(dec.head_offset, head);
                let session = dec.session().unwrap();
                for (i, &graph) in groups.iter().enumerate() {
                    assert_eq!(session.group_of(graph), Some(first_group + i));
                }
            };
            assert_prefill_bank(&dec);
            if !groups.is_empty() {
                let err = dec.set_activation_planes(2).unwrap_err();
                assert!(err.message.contains("unsupported with split prefill graphs"), "{err}");
            }
            let prompt = |dec: &mut Decoder, chunk_size| {
                let mut logits = Vec::new();
                let mut timing = Timing::default();
                for (i, chunk) in TOKENS.chunks(chunk_size).enumerate() {
                    let first = i * chunk_size;
                    dec.prefill(
                        chunk,
                        first,
                        false,
                        &mut timing,
                        Some(&mut |row, values| {
                            assert_eq!(logits.len(), (first + row) * head_shards * W);
                            logits.extend(values.iter().map(|v| v.to_bits()));
                            Ok(())
                        }),
                    )
                    .unwrap();
                }
                assert_eq!(logits.len(), TOKENS.len() * head_shards * W);
                assert_eq!(timing.device, (TOKENS.len().div_ceil(ROWS) * prompt_graphs) as f64);
                let (calls, weights) = {
                    let mut card = card.lock().unwrap();
                    (std::mem::take(&mut card.executed_slots), std::mem::take(&mut card.executed_weights))
                };
                assert_eq!(calls, expected_calls);
                // Every part has a weight of its own, so a plan with swapped parts shows.
                for (slot, weights) in calls.iter().zip(weights) {
                    if let Some(i) = slots.iter().position(|s| s == slot) {
                        let parts = if split[i] { specs[i % 3].1.len() } else { 1 };
                        assert_eq!(weights, (0..parts).map(|s| (4 * i + s) as u8).collect::<Vec<_>>());
                    }
                }
                logits
            };
            let logits = prompt(&mut dec, TOKENS.len());
            if groups.is_empty() {
                // Supplying each frame's position independently checks the multi-frame loop.
                assert_eq!(logits, prompt(&mut dec, ROWS));
            }
            dec.after_prefill().unwrap();
            assert!(dec.decode_resident);
            assert_eq!(dec.head_offset, DECODE_BODY);
            for i in 0..DECODE_GROUPS {
                assert_eq!(dec.session().unwrap().group_of(7 * (i / 3) + 2 * (i % 3)), Some(i));
            }
            if swap {
                assert_eq!(logits, prompt(&mut dec, TOKENS.len()));
                assert!(!dec.decode_resident);
                assert_prefill_bank(&dec);
            }
            assert_eq!(
                card.lock().unwrap().calls.iter().filter(|&&call| call == Call::Open).count(),
                if swap { 3 } else { 1 }
            );
            if swap && split[1] {
                // The decode bank is compared with its first load too.
                assert!(!dec.decode_resident);
                let shard = pack.0.join("l00_o_s0.dxnn");
                let old = fs::read(&shard).unwrap();
                fs::remove_file(&shard).unwrap();
                write_dxnn(&shard, 1, W, 12, &[4], 960);
                let err = dec.after_prefill().unwrap_err();
                assert!(err.message.contains("l00_o_s0.dxnn has other inputs or outputs"), "{err}");
                fs::write(&shard, old).unwrap();
            }
            if swap && split[0] {
                // Graphs that no longer fit the pack are refused when their bank is loaded again.
                dec.after_prefill().unwrap();
                for (s, name) in ["p00_qkv_s0.dxnn", "p00_qkv_s1.dxnn"].into_iter().enumerate() {
                    fs::remove_file(folder.0.join(name)).unwrap();
                    write_dxnn(&folder.0.join(name), ROWS, W, 24, &[s as u8], 960);
                }
                let mut load = || dec.prefill(&TOKENS, 0, false, &mut Timing::default(), None).unwrap_err();
                // The parts still add up to 48 channels.
                let err = load();
                assert!(err.message.contains("p00_qkv_s0.dxnn has other inputs or outputs"), "{err}");
                let shard = folder.0.join("p00_qkv_s1.dxnn");
                fs::remove_file(&shard).unwrap();
                crate::test_dxnn::write_dxnn_tensors(&shard, ROWS, &[W], &[], &[1], 960);
                let err = load();
                assert!(err.message.contains("p00_qkv_s1.dxnn"), "{err}");
            }
            logits
        };

        // The large head leaves room for either bank alone and exceeds the plan limit for both.
        for (swap, head_shards) in
            [(false, 2), (true, dx_uapi::FAST_MAX_PLANS as usize - DECODE_BODY - DECODE_GROUPS - 2)]
        {
            let (pack, d) = bank_pack("prefill-parity", LAYERS, head_shards);
            let embeddings: Vec<u16> =
                (0..d.vocab * W).map(|i| [0x3800, 0xb800, 0x3c00, 0x4000, 0xbc00, 0x3400][(i + i / W) % 6]).collect();
            pack.write("embed_head.f16", bytemuck::cast_slice(&embeddings));
            let scales: Vec<f32> = (0..d.scale_count(true)).map(|i| [0.5, 1.0, 2.0][i % 3]).collect();
            pack.write("balanced.f32", bytemuck::cast_slice(&scales));
            let mut rotary = vec![0.0f32; d.rotary_rows * W];
            for (pos, row) in rotary.as_chunks_mut::<W>().0.iter_mut().enumerate() {
                let (sin, cos) = (pos as f32 * 0.125).sin_cos();
                row[..W / 2].fill(cos);
                row[W / 2..].fill(sin);
            }
            pack.write("rotary.f32", bytemuck::cast_slice(&rotary));
            for i in 0..3 * LAYERS {
                let (kind, widths, _) = specs[i % 3];
                for (s, &width) in widths.iter().enumerate() {
                    let path = pack.0.join(format!("l{:02}_{kind}_s{s}.dxnn", i / 3));
                    write_dxnn(&path, 1, W, width, &[(4 * i + s) as u8], 960);
                }
            }
            let whole = run(&pack, [false; 3 * LAYERS], head_shards, swap);
            for split in
                [[true; 3 * LAYERS], [true, false, true, false, true, false], [false, false, false, true, true, true]]
            {
                assert_eq!(whole, run(&pack, split, head_shards, swap), "{split:?}");
            }
        }
    }

    #[test]
    fn mega_graph_order_and_head_offsets_in_both_banks() {
        let (p, d) = tiny_pack("mega-order");
        let decode = DecodePlan::build(&p.0, &d, true, true);
        assert_eq!(decode.head_offset, 1 + d.layers);
        let files = ["l00_qkv", "l00_mega", "l01_mega", "l02_mega", "head00", "head01", "head02"];
        assert_eq!(decode.paths, files.map(|s| p.0.join(format!("{s}.dxnn"))));
        for (i, layer) in decode.layers.iter().enumerate() {
            assert_eq!(layer.first, i + 1);
        }
        for ffn2 in [false, true] {
            let dir = TestPack::new(if ffn2 { "pf3" } else { "pf4" });
            for i in 0..d.layers {
                for op in body_kinds(ffn2) {
                    dir.write(&format!("l{i:02}_{op}.dxnn"), []);
                }
            }
            let pf = PrefillPlan::detect(&dir.0, &d).unwrap();
            assert_eq!(pf.ffn2, ffn2);
            let pf_len = if ffn2 { 9 } else { 12 };
            assert_eq!(pf.paths.len(), pf_len);
            let mut combined = decode.paths.clone();
            combined.extend_from_slice(&pf.paths);
            assert_eq!(combined[decode.head_offset], p.0.join("head00.dxnn"));
            assert_eq!(combined[decode.paths.len()], dir.0.join("l00_qkv.dxnn"));
            let bank = decode.prefill_bank(pf.paths);
            assert_eq!(&bank[pf_len..], &decode.paths[1 + d.layers..]);
        }
        let plain = DecodePlan::build(&p.0, &d, false, true);
        assert_eq!(plain.head_offset, GRAPHS_PER_LAYER * d.layers);
    }

    #[test]
    fn mega_scale_tables_and_dma_input() {
        let (p, d) = tiny_pack("mega-scales");
        let decode = DecodePlan::build(&p.0, &d, true, true);
        let none = PrefillPlan::default();
        let mut pf = PrefillPlan { paths: vec![p.0.join("p00_qkv.dxnn")], ..PrefillPlan::default() };
        let write = |n: usize| p.write("balanced.f32", 2.0f32.to_le_bytes().repeat(n));
        let qkv = d.width + d.qkv_width();
        write(qkv);
        assert_eq!(balanced_scales(&p.0, &d, &decode, &none).unwrap().0, vec![2.0; qkv]);
        assert!(balanced_scales(&p.0, &d, &decode, &pf).is_err());
        write(d.scale_count(false));
        for plan in [&none, &pf] {
            let (scales, compact) = balanced_scales(&p.0, &d, &decode, plan).unwrap();
            assert!(!compact);
            assert_eq!(scales.len(), d.scale_count(false));
        }
        write(d.scale_count(true));
        assert!(balanced_scales(&p.0, &d, &decode, &pf).is_err());
        pf.ffn2 = true;
        assert!(balanced_scales(&p.0, &d, &decode, &pf).unwrap().1);
        write(qkv - 1);
        assert!(balanced_scales(&p.0, &d, &decode, &none).is_err());
        let mut dma = [0.0; 5];
        mega_input(&mut dma, &[4.0, -2.0, 6.0], &[], &[8.0, 9.0]);
        assert_eq!(dma, [4.0, -2.0, 6.0, 8.0, 9.0]);
        mega_input(&mut dma, &[4.0, -2.0, 6.0], &[2.0, 3.0, 0.5], &[8.0, 9.0]);
        assert_eq!(dma, [8.0, -6.0, 3.0, 8.0, 9.0]);
    }

    #[test]
    fn shortconv_is_per_layer_and_never_enables_mega() {
        let (p, mut d) = tiny_pack("hybrid");
        d.convolution = vec![true, false, true];
        d.filter = 3;
        p.write("l00_shortconv.dxnn", []);
        p.write("l01_shortconv.dxnn", []);
        p.write("l00_ffn2.dxnn", []);
        let plan = DecodePlan::build(&p.0, &d, true, true);
        assert!(!plan.mega);
        assert_eq!(plan.head_offset, 8);
        assert_eq!(plan.paths[0], p.0.join("l00_shortconv.dxnn"));
        assert_eq!(plan.paths[1], p.0.join("l00_ffn2.dxnn"));
        assert_eq!(plan.paths[plan.layers[1].first], p.0.join("l01_qkv.dxnn"));
        assert_eq!(plan.paths[plan.layers[2].first], p.0.join("l02_qkv.dxnn"));
        assert_eq!(DecodePlan::build(&p.0, &d, true, false).head_offset, 9);
    }

    #[test]
    fn fused_head_replaces_head_shards_in_decode_only() {
        let (p, d) = tiny_pack("fused-mega-head");
        p.write("l00_mega.dxnn", []);
        p.write("l02_mega_head.dxnn", []);
        let decode = DecodePlan::build(&p.0, &d, true, true);
        assert!(decode.mega);
        assert!(decode.fused_head);
        assert_eq!(decode.paths.len(), 1 + d.layers);
        assert_eq!(decode.head_offset, 1 + d.layers);
        assert_eq!(decode.paths.last().unwrap(), &p.0.join("l02_mega_head.dxnn"));
        let pf = decode.prefill_bank(vec![p.0.join("p00_qkv.dxnn")]);
        assert_eq!(pf.len(), 1 + d.head_shards());
        assert_eq!(pf[1], p.0.join("head00.dxnn"));

        let (pc, mut dc) = tiny_pack("fused-chain-head");
        dc.convolution = vec![true, false, true];
        dc.filter = 3;
        pc.write("chains.txt", b"chain00.dxnn - 0 0\nchain01.dxnn 1 0 2\n");
        pc.write("chain00.dxnn", []);
        pc.write("chain01.dxnn", []);
        pc.write("chain01_head.dxnn", []);
        let cdec = DecodePlan::build(&pc.0, &dc, true, true);
        assert!(cdec.fused_head);
        assert_eq!(cdec.paths, vec![pc.0.join("chain00.dxnn"), pc.0.join("chain01_head.dxnn")]);
        assert_eq!(cdec.head_offset, 2);
        let cpf = cdec.prefill_bank(vec![pc.0.join("p00_qkv.dxnn")]);
        assert_eq!(cpf.len(), 1 + dc.head_shards());
        assert_eq!(cpf[1], pc.0.join("head00.dxnn"));
    }

    /// Qwen3-1.7B's zoo dims: a 256-row RoPE table.
    fn zoo_pack(name: &str) -> TestPack {
        let p = TestPack::new(name);
        p.write("dims.txt", "28 2048 6144 16 8 128 151936 8192 256 1 1e-06 2 151645 151643");
        p.write("zoo.txt", format!("0{}", " 0".repeat(28)));
        p
    }

    /// Two attention layers, width 64, two 512-entry head shards.
    fn tiny_zoo_pack(name: &str) -> TestPack {
        let p = TestPack::new(name);
        p.write("dims.txt", "2 64 128 2 1 64 1000 512 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        p
    }

    fn bank_pack(name: &str, layers: usize, head_shards: usize) -> (TestPack, Dimensions) {
        let p = TestPack::new(name);
        let vocab = head_shards * 16;
        p.write("dims.txt", format!("{layers} 16 16 1 1 16 {vocab} 16 16 0 1e-06 1 1"));
        p.write("zoo.txt", format!("0{}", " 0".repeat(layers)));
        let d = Dimensions::load(&p.0, 16).unwrap();
        p.write("embed_head.f16", vec![0; 2 * d.vocab * d.width]);
        let write_floats = |name, count| p.write(name, bytemuck::cast_slice::<f32, u8>(&vec![1.0; count]));
        write_floats("norms.f32", d.norm_count());
        write_floats("balanced.f32", d.scale_count(false));
        write_floats("rotary.f32", d.rotary_rows * d.head_dim);
        write_floats("head_scale.f32", d.width);

        let decode = graph_paths(&p.0, &d);
        let prefill = prefill_paths(&p.0, &d);
        let (decode, heads) = decode.split_at(layers * GRAPHS_PER_LAYER);
        let widths = [(d.width, d.qkv_width()), (d.query_width(), d.width), (d.width, 2 * d.ffn), (d.ffn, d.width)];
        for (rows, paths) in [(1, decode), (2, &prefill)] {
            for (index, (input, output)) in widths.into_iter().enumerate() {
                let mut layers = paths[index..].iter().step_by(GRAPHS_PER_LAYER);
                let first = layers.next().unwrap();
                write_dxnn(first, rows, input, output, &[index as u8], 960);
                for path in layers {
                    fs::hard_link(first, path).unwrap();
                }
            }
        }
        let (first, others) = heads.split_first().unwrap();
        write_dxnn(first, 1, d.width, d.shard, b"h", 960);
        for path in others {
            fs::hard_link(first, path).unwrap();
        }
        (p, d)
    }

    #[test]
    fn zoo_context_may_pass_the_rope_table() {
        let p = zoo_pack("context");
        for (context, ok) in [(256, true), (512, true), (4096, true), (4097, false), (0, false)] {
            assert_eq!(Dimensions::load(&p.0, context).is_ok(), ok, "context {context}");
        }
        let d = Dimensions::load(&p.0, 512).unwrap();
        assert_eq!((d.rotary_rows, d.context, d.head_shards(), d.scale_count(false)), (256, 512, 19, 28 * 32768));
        // Llama-style packs keep their fixed limits.
        let q = TestPack::new("qwen");
        q.write("dims.txt", "28 1024 3072 16 8 128 151936 8192 40960 1 1e-06 2 151645 151643");
        assert!(Dimensions::load(&q.0, 40960).is_ok());
        assert!(Dimensions::load(&q.0, 40961).is_err());
    }

    #[test]
    fn quant_json_groups_resolve_in_the_prefill_directory() {
        let pack = tiny_zoo_pack("dense-quant-pack");
        let graphs = TestPack::new("dense-quant-graphs");
        let prefill = TestPack::new("dense-quant-prefill");
        let d = Dimensions::load(&pack.0, 16).unwrap();
        // Prefill graphs without weight fetches, only in the prefill directory.
        for path in prefill_paths(&prefill.0, &d) {
            write_dxnn(&path, 2, 16, 16, &[0], 960);
        }
        pack.write("quant.json", r#"{"version": 1, "bits": {"p00_qkv": 4}}"#);
        let device = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let err = Decoder::with_prefill_options(&pack.0, &graphs.0, Some(&prefill.0), 16, false, device).unwrap_err();
        let found =
            format!("{}: has no weight tiles; quant.json declares W4", prefill.0.join("p00_qkv.dxnn").display());
        assert!(err.message.ends_with(&found), "{err}");
        let err = Decoder::with_prefill_options(&pack.0, &graphs.0, None, 16, false, device).unwrap_err();
        assert!(err.message.ends_with(&format!("nor p00_qkv00.dxnn is in {}", graphs.0.display())), "{err}");
        assert_eq!(quant_dirs(&graphs.0, Some(&prefill.0)), [graphs.0.as_path(), prefill.0.as_path()]);
        assert_eq!(quant_dirs(&graphs.0, Some(&graphs.0)), [graphs.0.as_path()]);
    }

    #[test]
    fn prefill_graph_order() {
        let p = tiny_zoo_pack("prefill-order");
        let d = Dimensions::load(&p.0, 16).unwrap();
        assert!(!has_prefill(&p.0));
        let names: Vec<String> =
            prefill_paths(&p.0, &d).iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
        let expected =
            ["p00_qkv", "p00_o", "p00_mlp_in", "p00_mlp_out", "p01_qkv", "p01_o", "p01_mlp_in", "p01_mlp_out"];
        assert_eq!(names, expected.map(|n| format!("{n}.dxnn")));
        p.write("p00_qkv.dxnn", []);
        assert!(has_prefill(&p.0));
        // A missing graph is reported before anything is parsed.
        let err = prefill_plan(&prefill_paths(&p.0, &d), &[], &d, Submission::Fast).unwrap_err();
        assert!(err.to_string().contains("p00_o.dxnn"), "{err}");
        // Decode graphs (four per layer, then the head shards) are unchanged.
        let decode = graph_paths(&p.0, &d);
        assert_eq!(decode.len(), 2 * GRAPHS_PER_LAYER + 2);
        assert!(decode[2 * GRAPHS_PER_LAYER].ends_with("head00.dxnn"));
        // A fused layer has one feed-forward graph; the others keep both projections.
        assert!(!fused_ffn(&p.0, &d));
        p.write("l01_ffn.dxnn", []);
        assert_eq!(fused_layers(&p.0, &d), [false, true]);
        let mixed_plan = DecodePlan::detect(&p.0, &d);
        assert!(!mixed_plan.ffn2);
        assert!(!mixed_plan.layers[0].fused_ffn);
        assert!(mixed_plan.layers[1].fused_ffn);
        let names: Vec<String> =
            mixed_plan.paths.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
        let expected =
            ["l00_qkv", "l00_o", "l00_mlp_in", "l00_mlp_out", "l01_qkv", "l01_o", "l01_ffn", "head00", "head01"];
        assert_eq!(names, expected.map(|n| format!("{n}.dxnn")));
        p.write("l00_ffn.dxnn", []);
        assert!(DecodePlan::detect(&p.0, &d).ffn2);
    }

    #[test]
    fn prefill_scale_table() {
        let p = tiny_zoo_pack("prefill-scales");
        let d = Dimensions::load(&p.0, 16).unwrap();
        assert!(prefill_scales(&p.0, &d, false).unwrap().is_none());
        let table: Vec<f32> = (0..d.scale_count(false)).map(|i| 1.0 + i as f32).collect();
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&table));
        assert_eq!(prefill_scales(&p.0, &d, false).unwrap(), Some(table.clone()));
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&table[1..]));
        assert!(prefill_scales(&p.0, &d, false).is_err());
        let mut zero = table;
        zero[7] = 0.0;
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&zero));
        assert!(prefill_scales(&p.0, &d, false).is_err());
    }

    #[test]
    fn co_residency_estimate() {
        let page = dx_uapi::PAGE;
        let memory = SessionMemory {
            graph_bytes: CO_RESIDENT_LIMIT.next_multiple_of(page) - 3 * page,
            io_bytes: page,
            shared_weight_bytes: 2 * page,
        };
        assert!(co_resident(memory));
        assert!(!co_resident(SessionMemory { io_bytes: 2 * page, ..memory }));
    }

    #[test]
    fn abi4_batch_window_affects_co_residency_decision() {
        let p = TestPack::new("abi4-coresident");
        // Put the combined graph footprint just below CO_RESIDENT_LIMIT - 1 MiB so an old
        // 1 MiB window cap would keep it co-resident, while the ABI 4 batch window (1,310,720 B)
        // pushes it over CO_RESIDENT_LIMIT and forces separate banks.
        let page = dx_uapi::PAGE;
        let target = CO_RESIDENT_LIMIT - (CO_RESIDENT_LIMIT % page);
        let large_command = ((target - u64::from(dx_uapi::FAST_MAX_MAPPING) - 5 * page) / 960 * 960) as u32;
        let paths = [p.0.join("g0.dxnn"), p.0.join("g1.dxnn")];
        write_dxnn(&paths[0], 4096, 16, 32, b"a", large_command);
        write_dxnn(&paths[1], 4096, 16, 32, b"b", 960);
        let plan = SessionPlan::open(&paths).unwrap();
        let combined = plan.memory_for(Submission::Combined, &[], None).unwrap();
        let auto = plan.memory_for(Submission::Automatic, &[], None).unwrap();
        assert!(co_resident(combined));
        assert!(combined.graph_bytes + u64::from(dx_uapi::FAST_MAX_MAPPING) <= CO_RESIDENT_LIMIT);
        assert_eq!(auto.io_bytes, 1_310_720);
        assert!(!co_resident(auto));
    }

    #[test]
    fn fast_prefill_separates_banks_above_the_plan_limit() {
        let (p, d) = bank_pack("split-bank", 128, 1);
        let decode = graph_paths(&p.0, &d);
        let prefill = prefill_paths(&p.0, &d);
        let (plan, rows, bank) = prefill_plan(&prefill, &decode, &d, Submission::Fast).unwrap();
        assert_eq!((prefill.len() + decode.len(), decode.len(), bank.len()), (1025, 513, 513));
        assert_eq!(&bank[..prefill.len()], prefill.as_slice());
        assert_eq!(bank.last(), decode.last());
        assert_eq!(plan.models().len(), bank.len());
        assert_eq!(rows, 2);
        let share = std::env::var("DX_NO_WEIGHT_SHARE").as_deref() != Ok("1");
        assert_eq!(plan.memory().shared_weight_bytes > 0, share);
        drop(plan);

        let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        let decoder = Decoder::with_prefill(&p.0, &p.0, Some(&p.0), 16, Submission::Fast, 0, false).unwrap();
        assert!(!decoder.decode_resident);
        assert_eq!(decoder.prefill_bank, bank);
    }

    #[test]
    fn fast_prefill_keeps_a_combined_bank_at_the_plan_limit() {
        let (p, d) = bank_pack("combined-bank", 127, 8);
        let decode = graph_paths(&p.0, &d);
        let prefill = prefill_paths(&p.0, &d);
        let (plan, rows, bank) = prefill_plan(&prefill, &decode, &d, Submission::Fast).unwrap();
        assert_eq!(plan.models().len(), dx_uapi::FAST_MAX_PLANS as usize);
        assert_eq!(rows, 2);
        assert!(bank.is_empty());
    }

    #[test]
    fn decode_plan_refuses_rotation_graphs_of_the_wrong_width() {
        let p = TestPack::new("rotation-width");
        let rotation = dx_pack::DownRotation {
            version: 1,
            planes: 2,
            plane_scale: 256.0,
            inv: 127.498046875,
            off: -0.5019378662109375,
            graph_widths: [("rot32_b0032".to_owned(), 32)].into(),
            layers: vec![dx_pack::DownRotationLayer { block: 32, graphs: vec!["rot32_b0032".into(); 2] }],
        };
        let paths = ["l00_mlp_out.dxnn", "rot32_b0032.dxnn"].map(|n| p.0.join(n));
        write_dxnn(&paths[0], 1, 64, 16, &[1; 64], 960);
        let rot = DownRot::new(&rotation, 1, 64, 1).unwrap();
        for (rows, inputs, outputs, fits) in
            [(1, 32, 32, true), (1, 64, 32, false), (1, 32, 64, false), (1, 16, 16, false), (2, 32, 32, false)]
        {
            write_dxnn(&paths[1], rows, inputs, outputs, &[2; 64], 960);
            // no device here: only the graph files are read
            match open_decode_plan(&paths, Some(&rot)) {
                Ok(plan) => assert!(fits && plan.models().len() == 2, "{rows} x {inputs} -> {outputs}"),
                Err(e) => assert!(!fits && e.message.contains("rot32_b0032"), "{e}"),
            }
        }
        assert!(open_decode_plan(&paths, None).is_ok());
    }

    #[test]
    fn fast_prefill_rejects_an_oversized_individual_bank() {
        let (p, d) = bank_pack("oversized-bank", 128, 513);
        let prefill = prefill_paths(&p.0, &d);
        let decode = graph_paths(&p.0, &d);
        let check_limit = |decode| {
            let error = prefill_plan(&prefill, decode, &d, Submission::Fast).unwrap_err();
            assert_eq!(error.to_string(), "graph set exceeds the execution ABI 3 plan limit");
        };
        assert_eq!(decode.len(), 1025);
        check_limit(&decode);

        let head = &decode[prefill.len()];
        for layer in 0..d.layers {
            fs::hard_link(head, p.0.join(format!("l{layer:02}_ffn.dxnn"))).unwrap();
        }
        let decode = graph_paths(&p.0, &d);
        assert_eq!((decode.len(), prefill.len() + d.head_shards()), (897, 1025));
        check_limit(&decode);
    }

    /// A `[cos | sin]` table of `rows` rows for inverse frequencies `inverse` (computed in f64).
    fn rope_rows(inverse: &[f64], rows: usize) -> Vec<f32> {
        let mut table = Vec::new();
        for position in 0..rows {
            let angles = inverse.iter().map(|&f| position as f64 * f);
            table.extend(angles.clone().map(|a| a.cos() as f32));
            table.extend(angles.map(|a| a.sin() as f32));
        }
        table
    }

    #[test]
    fn rope_extension_follows_the_table() {
        let p = TestPack::new("rope");
        p.write("dims.txt", "2 128 128 2 1 64 1000 512 256 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        let d = Dimensions::load(&p.0, 512).unwrap();
        let base = |theta: f64| -> Vec<f64> { (0..32).map(|j| theta.powf(-(2 * j) as f64 / 64.0)).collect() };
        // Llama-3 scaling (factor 32, low 1, high 4, original context 8192) on base 5e5.
        let llama: Vec<f64> = base(500_000.0)
            .into_iter()
            .map(|f| {
                let wavelength = std::f64::consts::TAU / f;
                let (low, high) = (8192.0 / 1.0, 8192.0 / 4.0);
                if wavelength < high {
                    f
                } else if wavelength > low {
                    f / 32.0
                } else {
                    let smooth = (8192.0 / wavelength - 1.0) / (4.0 - 1.0);
                    (1.0 - smooth) * f / 32.0 + smooth * f
                }
            })
            .collect();
        for inverse in [llama, base(5_000_000.0)] {
            let found = extension_frequencies(&rope_rows(&inverse, 256), &d);
            for (&f, &want) in found.iter().zip(&inverse) {
                assert!((f64::from(f) - want).abs() <= 1e-6 * want, "{f} vs {want}");
            }
        }
        // A table built from theta 1e6 keeps the exact theta frequencies.
        let theta: Vec<f32> = (0..32).map(|j| 1.0 / 1_000_000f32.powf((2 * j) as f32 / 64.0)).collect();
        assert_eq!(extension_frequencies(&rope_rows(&base(1_000_000.0), 256), &d), theta);
    }

    #[test]
    fn shortconv_rows_match_the_channel_loop() {
        let (width, filter) = (37, 3);
        let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 97.0;
        let filters: Vec<f32> = (0..2 * width * filter).map(|i| value(i + 5)).collect();
        let taps = tap_major(&filters, width, filter);
        assert_eq!(taps[(filter - 1) * width + 2], filters[2 * filter + filter - 1]);
        let kernel = &filters[width * filter..];
        let (mut ring, mut ring_ref) = (vec![0.0f32; width * filter], vec![0.0f32; width * filter]);
        let mut out = vec![0.0f32; width];
        for position in 0..7 {
            let input: Vec<f32> = (0..3 * width).map(|i| value(i * 3 + position * 11)).collect();
            short_conv_row(&mut ring, &taps[width * filter..], &input, &mut out, position);
            // The per-channel loop of the original implementation.
            let slot = position % filter * width;
            for i in 0..width {
                ring_ref[slot + i] = input[i] * input[2 * width + i];
            }
            for (i, &o) in out.iter().enumerate() {
                let mut sum = 0.0f32;
                for t in (position + 1).saturating_sub(filter)..=position {
                    sum += ring_ref[t % filter * width + i] * kernel[i * filter + t + filter - 1 - position];
                }
                assert_eq!(o.to_bits(), (input[width + i] * sum).to_bits(), "position {position} channel {i}");
            }
        }
    }

    #[test]
    fn shortconv_pack_load_does_not_double_transpose() {
        for filter in [3usize, 4usize] {
            let (p, mut d) = tiny_pack(&format!("shortconv-load-f{filter}"));
            d.width = 37;
            d.layers = 3;
            d.convolution = vec![true, false, true];
            d.filter = filter;
            let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 97.0;
            let filters: Vec<f32> = (0..d.conv_layers() * d.width * d.filter).map(|i| value(i + 5)).collect();
            let raw_bytes: Vec<u8> = filters.iter().flat_map(|x| x.to_le_bytes()).collect();
            p.write("short_conv.f32", &raw_bytes);

            let loaded = load_conv_filters(&p.0, &d).unwrap();
            assert_eq!(loaded, filters);
            let mut layers = build_layers(&d, &loaded, false);
            assert!(layers[0].conv.is_some());
            assert!(layers[1].conv.is_none());
            assert!(layers[2].conv.is_some());

            let mut layers_chain = build_layers(&d, &loaded, false);
            // Verify both conv layers (including the second conv layer past an attention layer)
            // match the legacy tap_major + short_conv_row and per-channel loop bit-for-bit,
            // covering both unfused ShortConv::short_conv and chain/mega sum_past + push_slot.
            let ref_taps = tap_major(&filters, d.width, d.filter);
            for (conv_ord, layer_idx) in [(0usize, 0usize), (1usize, 2usize)] {
                let kernel_ref = &filters[conv_ord * d.width * d.filter..(conv_ord + 1) * d.width * d.filter];
                let taps_ref = &ref_taps[conv_ord * d.width * d.filter..(conv_ord + 1) * d.width * d.filter];
                let mut ring_ref = vec![0.0f32; d.width * d.filter];
                let mut out_ref = vec![0.0f32; d.width];
                let mut out_actual = vec![0.0f32; d.width];
                let chain_conv = layers_chain[layer_idx].conv.as_mut().unwrap();
                let mut s_past = vec![0.0f32; d.width];
                let mut bx = vec![0.0f32; d.width];
                let conv = layers[layer_idx].conv.as_mut().unwrap();
                assert_eq!(conv.kernel_t(), taps_ref, "double-transpose or layout mismatch at layer {layer_idx}");

                for position in 0..(2 * d.filter + 3) {
                    let input: Vec<f32> = (0..3 * d.width).map(|i| value(i * 3 + position * 11 + conv_ord)).collect();
                    short_conv_row(&mut ring_ref, taps_ref, &input, &mut out_ref, position);
                    conv.short_conv(position, &input, &mut out_actual);
                    for i in 0..d.width {
                        assert_eq!(
                            out_actual[i].to_bits(),
                            out_ref[i].to_bits(),
                            "unfused mismatch filter={filter} layer={layer_idx} pos={position} ch={i}"
                        );
                    }

                    // Also verify chain/mega sum_past + push_slot produces bit-exact output.
                    chain_conv.sum_past(position, &mut s_past);
                    for i in 0..d.width {
                        bx[i] = input[i] * input[2 * d.width + i];
                        let last_tap = kernel_ref[i * d.filter + d.filter - 1];
                        let y = input[d.width + i] * (s_past[i] + bx[i] * last_tap);
                        assert_eq!(
                            y.to_bits(),
                            out_ref[i].to_bits(),
                            "chain sum_past mismatch filter={filter} layer={layer_idx} pos={position} ch={i}"
                        );
                    }
                    chain_conv.push_slot(position, &bx);
                }
            }
        }
    }

    #[test]
    fn outlier_files() {
        let p = TestPack::new("outliers");
        p.write("k.txt", "8\n");
        assert_eq!(outlier_count(&p.0.join("k.txt")).unwrap(), 8);
        for bad in ["", "17", "-1", "8 8", "eight", "1.5"] {
            p.write("k.txt", bad);
            assert!(outlier_count(&p.0.join("k.txt")).is_err(), "{bad:?}");
        }
        assert!(outlier_count(&p.0.join("missing.txt")).is_err());
        // No outlier_k.txt, or k = 0: no outliers and no down_wt.bf16 needed.
        let z = tiny_zoo_pack("outliers-zoo");
        let d = Dimensions::load(&z.0, 16).unwrap();
        assert!(load_outliers(&z.0, &d).unwrap().is_none());
        z.write("outlier_k.txt", "0");
        assert!(load_outliers(&z.0, &d).unwrap().is_none());
        z.write("outlier_k.txt", "8");
        assert!(load_outliers(&z.0, &d).is_err());
        z.write("down_wt.bf16", vec![0u8; d.layers * d.ffn * d.width * 2 - 2]);
        assert!(load_outliers(&z.0, &d).is_err());
        z.write("down_wt.bf16", vec![0u8; d.layers * d.ffn * d.width * 2]);
        assert_eq!(load_outliers(&z.0, &d).unwrap().map(|o| o.k), Some(8));
    }

    #[test]
    fn outliers_leave_the_int8_input() {
        let p = TestPack::new("split");
        // 2 layers x 4 inputs, width 2: row r = [r + 1, -(r + 1)] in BF16 (exact small integers).
        let rows: Vec<u8> = (0..8u16)
            .flat_map(|r| {
                let v = (r + 1) as f32;
                [v, -v].map(|x| (x.to_bits() >> 16) as u16)
            })
            .flat_map(u16::to_le_bytes)
            .collect();
        p.write("w.bf16", rows);
        let weights = Table16::open(&p.0.join("w.bf16"), 8, 2).unwrap();
        let (x, scale) = ([1.0f32, -3.0, 2.0, 0.0], [1.0f32, 1.0, 2.0, 5.0]);
        let (mut masked, mut extra) = ([9.0f32; 4], [9.0f32; 2]);
        // |x * s| = 1, 3, 4, 0: the two largest are inputs 2 then 1 (layer 1: rows 6 and 5).
        split_outliers(&x, &scale, 2, &weights, 4, &mut masked, &mut extra);
        assert_eq!(masked, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(extra, [2.0 * 7.0 + -3.0 * 6.0, -(2.0 * 7.0) + 3.0 * 6.0]);
        // A zero product is never taken, and k = 0 copies the input.
        split_outliers(&x, &scale, 4, &weights, 0, &mut masked, &mut extra);
        assert_eq!(masked, [0.0, 0.0, 0.0, 0.0]);
        split_outliers(&x, &scale, 0, &weights, 0, &mut masked, &mut extra);
        assert_eq!((masked, extra), (x, [0.0, 0.0]));
        // Ties keep the lower index.
        split_outliers(&[2.0, 2.0, 1.0, 1.0], &[1.0; 4], 1, &weights, 0, &mut masked, &mut extra);
        assert_eq!(masked, [0.0, 2.0, 1.0, 1.0]);
    }

    fn host_decoder(p: &TestPack, d: &Dimensions, mega: bool, hybrid_mega: bool) -> Decoder {
        Decoder {
            down: None,
            npu_attn: None,
            step_a: None,
            dims: d.clone(),
            decode: DecodePlan {
                paths: Vec::new(),
                layers: vec![
                    LayerGraphs {
                        first: 0,
                        shortconv: false,
                        fused_ffn: false,
                        qkv_shards: 1,
                        o_shards: 1,
                        ffn_shards: 1,
                        next_qkv: None,
                    };
                    d.layers
                ],
                groups: Vec::new(),
                head_offset: 0,
                ffn2: false,
                mega,
                split_mega: false,
                hybrid_mega,
                fused_head: false,
                head_paths: Vec::new(),
                chains: Vec::new(),
            },
            mega_o_scales: Vec::new(),
            mega_host_bias: false,
            embedding: Table16::open(&p.0.join("emb.f16"), d.vocab, d.width).unwrap(),
            norms: vec![1.0; d.norm_count()],
            qkv_scales: vec![1.0; d.layers * 3],
            scales: vec![1.0; d.scale_count(false)],
            rotary: vec![0.0; d.context * d.head_dim],
            qkv_bias: Vec::new(),
            head_scale: Vec::new(),
            outliers: None,
            extra: Vec::new(),
            layers: build_layers(d, &[], false),
            hidden: vec![0.0; d.width],
            normalized: vec![0.0; d.width],
            qkv: vec![0.0; d.qkv_width()],
            attention: vec![0.0; d.query_width()],
            projected: vec![0.0; d.width],
            probabilities: vec![0.0; d.context],
            scaled: vec![0.0; d.width],
            gate_up: Vec::new(),
            product: Vec::new(),
            logits: vec![0.0; d.vocab],
            session: None,
            swapped_decode_packing: None,
            prefill_bank: Vec::new(),
            device: DeviceOptions { submission: Submission::Automatic, spin_us: 0, verify_shared_weights: false },
            decode_resident: true,
            head_offset: 0,
            prefill: PrefillBufs::default(),
            batch: false,
            fast: false,
            kv_dtype: KvDtype::Fp32,
            async_reap: false,
            pool: None,
            spin_kv: None,
            threads: 1,
            vision_token: None,
            vision_embeds: Vec::new(),
            vision_cursor: 0,
            deepstack: Vec::new(),
            mrope: None,
            rotary_base: Vec::new(),
            conv_past: Vec::new(),
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
        }
    }

    #[test]
    fn legacy_greedy_and_forward_enforce_deepstack_residuals() {
        let (p, mut d) = tiny_pack("legacy-ds-greedy");
        d.layers = 3;
        d.width = 4;
        d.vocab = 8;
        d.context = 8;
        d.convolution = vec![false; 3];
        p.write("emb.f16", vec![0u8; d.vocab * d.width * 2]);

        // 1. Both mega and hybrid_mega must reject legacy --deepstack in BOTH greedy (T=0) and forward (T>0).
        for (mega, hybrid_mega) in [(true, false), (false, true)] {
            let mut dec = host_decoder(&p, &d, mega, hybrid_mega);
            dec.set_vision_embeds(5, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
            dec.set_deepstack(vec![vec![0.75; 4], vec![1.25; 4], vec![2.0; 4]]).unwrap();

            let err_greedy = dec.forward_greedy(5, 1, &mut Timing::default()).unwrap_err();
            assert!(
                err_greedy.to_string().contains("deepstack residuals require an active --prefill path"),
                "greedy mega={mega} hybrid={hybrid_mega}: {err_greedy}"
            );

            dec.reset_vision_cursor();
            let err_fwd = dec.forward(5, 1, true, &mut Timing::default()).unwrap_err();
            assert!(
                err_fwd.to_string().contains("deepstack residuals require an active --prefill path"),
                "forward mega={mega} hybrid={hybrid_mega}: {err_fwd}"
            );

            // Non-vision text token does not trigger the DeepStack error.
            let err_text = dec.forward_greedy(1, 0, &mut Timing::default()).unwrap_err();
            assert!(
                !err_text.to_string().contains("deepstack"),
                "text token should not hit deepstack error: {err_text}"
            );
        }

        // 2. Layer-wise path loads vision row and applies all 3 legacy DeepStack layers identically.
        let mut dec = host_decoder(&p, &d, false, false);
        dec.set_vision_embeds(5, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        dec.set_deepstack(vec![vec![0.75; 4], vec![1.25; 4], vec![2.0; 4]]).unwrap();
        let vi = dec.load_token_hidden(5);
        assert_eq!(vi, Some(0));
        assert!(dec.has_vision_deepstack(vi));
        for layer in 0..3 {
            dec.apply_layer_deepstack(layer, None, 1, vi);
        }
        assert_eq!(dec.hidden, vec![5.0, 6.0, 7.0, 8.0]);

        // 3. Split-mega DeepStack admission: layers with `next_qkv` allow DeepStack; missing boundary rejects.
        let mut split_dec = host_decoder(&p, &d, true, false);
        split_dec.decode.layers[0].next_qkv = Some(2);
        split_dec.decode.layers[1].next_qkv = Some(4);
        split_dec.set_vision_embeds(5, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        split_dec.set_deepstack(vec![vec![0.5; 4], vec![0.25; 4]]).unwrap();
        assert!(split_dec.mega_supports_deepstack(None, 1, Some(0)));
        // Adding a 3rd DeepStack tensor targeting layer 2 (which has next_qkv=None) must be rejected.
        split_dec.set_deepstack(vec![vec![0.5; 4], vec![0.25; 4], vec![0.1; 4]]).unwrap();
        assert!(!split_dec.mega_supports_deepstack(None, 1, Some(0)));
        let err_split = split_dec.forward_greedy(5, 1, &mut Timing::default()).unwrap_err();
        assert!(err_split.to_string().contains("deepstack residuals require an active --prefill path"));
    }

    #[test]
    fn decode_plan_and_balanced_scales_support_deepstack_boundary_mega() {
        let (p, mut d) = tiny_pack("deepstack-mega-plan");
        d.layers = 5;
        d.width = 4;
        d.heads = 2;
        d.kv_heads = 1;
        d.head_dim = 2;
        d.vocab = 8;
        d.shard = 4;
        d.convolution = vec![false; 5];
        let qkv_w = d.qkv_width();
        let mega_in = d.query_width() + d.width;
        let mega_full_out = qkv_w + d.width;
        for i in 0..4 {
            write_dxnn(&p.0.join(format!("l{i:02}_qkv.dxnn")), 1, d.width, qkv_w, b"q", 960);
        }
        // Layers 0..=2 are DeepStack-boundary (--no-final-norm, output = d.width);
        // layer 3 is a fused mega (output = qkv + width), even if l04_qkv.dxnn also exists on disk!
        for i in 0..3 {
            write_dxnn(&p.0.join(format!("l{i:02}_mega.dxnn")), 1, mega_in, d.width, b"m", 960);
        }
        write_dxnn(&p.0.join("l03_mega.dxnn"), 1, mega_in, mega_full_out, b"m", 960);
        write_dxnn(&p.0.join("l04_qkv.dxnn"), 1, d.width, qkv_w, b"q", 960);
        write_dxnn(&p.0.join("l04_mega.dxnn"), 1, mega_in, d.width, b"m", 960);
        write_dxnn(&p.0.join("head00.dxnn"), 1, d.width, d.shard, b"h", 960);
        write_dxnn(&p.0.join("head01.dxnn"), 1, d.width, d.shard, b"h", 960);

        let plan = DecodePlan::build(&p.0, &d, true, true);
        assert!(plan.mega && !plan.split_mega && !plan.hybrid_mega);
        assert_eq!(plan.layers[0].next_qkv, Some(2));
        assert_eq!(plan.layers[1].next_qkv, Some(4));
        assert_eq!(plan.layers[2].next_qkv, Some(6));
        // l03_mega outputs qkv + width, so l04_qkv.dxnn must NOT be added as next_qkv.
        assert_eq!(plan.layers[3].next_qkv, None);
        assert_eq!(plan.layers[4].next_qkv, None);
        assert_eq!(plan.head_offset, 9);
        assert_eq!(plan.paths.len(), 11);

        let qkv = d.width + qkv_w;
        let bytes: Vec<u8> = vec![1.0f32; 4 * qkv].into_iter().flat_map(f32::to_le_bytes).collect();
        p.write("balanced.f32", bytes);
        let (scales, compact) = balanced_scales(&p.0, &d, &plan, &PrefillPlan::default()).unwrap();
        assert!(!compact);
        assert_eq!(scales.len(), 4 * qkv);

        // Full-table / --prefill scales with standalone next_qkv must be rejected explicitly.
        let full_bytes: Vec<u8> = vec![1.0f32; d.scale_count(false)].into_iter().flat_map(f32::to_le_bytes).collect();
        p.write("balanced.f32", full_bytes);
        let pf = PrefillPlan { paths: vec![p.0.join("l00_qkv.dxnn")], ..PrefillPlan::default() };
        assert!(balanced_scales(&p.0, &d, &plan, &pf).is_err());
        assert!(balanced_scales(&p.0, &d, &plan, &PrefillPlan::default()).is_err());
    }

    #[test]
    fn rounding_residual_is_what_the_int8_input_drops() {
        let x = [[0.3f32, -1.7, 0.02, 2.5, -0.9], [1.0, 0.0, -0.25, 0.125, 0.6]];
        let s = [1.0f32, 0.5, 2.0, 1.0, 0.0];
        for (r, row) in x.iter().enumerate() {
            let mut e = [f32::NAN; 5];
            let g = scaled_absmax(row, &s);
            rounding_residual(row, &s, g, &mut e);
            for (j, (&v, &d)) in row.iter().zip(&e).enumerate() {
                if s[j] == 0.0 {
                    assert_eq!(d, 0.0);
                    continue;
                }
                let kept = (v - d) * s[j] / g * 127.0;
                assert!((kept - kept.round()).abs() < 1e-3, "row {r} input {j}: {kept}");
                assert!((d * s[j]).abs() <= 0.5 * g / 127.0 * (1.0 + 1e-5));
            }
            // The largest input of each row is exactly representable, so it leaves nothing.
            assert_eq!(e[if r == 0 { 3 } else { 0 }], 0.0);
        }
    }

    #[test]
    fn l2_normalize_unit_length_and_zero_vector() {
        let v = l2_normalize(&[3.0, 4.0, 0.0]);
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        assert_eq!(v[2], 0.0);
        let n: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
        assert!((n - 1.0).abs() < 1e-6);
        assert_eq!(l2_normalize(&[0.0, 0.0]), vec![0.0, 0.0]);
        assert_eq!(l2_normalize(&[f32::NAN, 1.0]), vec![0.0, 0.0]);
    }

    #[test]
    fn prefill_plan_detect_embed_requires_p_prefix_graphs() {
        let (p, mut d) = tiny_pack("embed-plan");
        d.layers = 2;
        d.width = 4;
        d.ffn = 8;
        d.heads = 2;
        d.kv_heads = 1;
        d.head_dim = 2;
        d.convolution = vec![false; 2];
        // Decode-only lXX_* graphs must not satisfy strict embed detection.
        for i in 0..2 {
            for k in ["qkv", "o", "mlp_in", "mlp_out"] {
                write_dxnn(&p.0.join(format!("l{i:02}_{k}.dxnn")), 1, 4, 4, b"x", 960);
            }
        }
        assert!(PrefillPlan::detect_embed(&p.0, &d).unwrap().paths.is_empty());

        // Complete pXX_* graphs (rows=16) satisfy detect_embed cleanly with ffn2=false.
        for i in 0..2 {
            for k in ["qkv", "o", "mlp_in", "mlp_out"] {
                write_dxnn(&p.0.join(format!("p{i:02}_{k}.dxnn")), 16, 4, 4, b"p", 960);
            }
        }
        let pf = PrefillPlan::detect_embed(&p.0, &d).unwrap();
        assert!(!pf.ffn2);
        assert_eq!(pf.paths.len(), 8);
        assert!(pf.paths.iter().all(|path| path.file_name().unwrap().to_string_lossy().starts_with('p')));
    }

    #[test]
    fn pack_frames_places_every_short_text_once() {
        let lens = [
            32, 51, 68, 30, 23, 36, 33, 34, 29, 33, 36, 63, 54, 64, 54, 28, 31, 30, 40, 30, 27, 31, 29, 30, 28, 29, 31,
            46, 39, 41, 36, 34,
        ];
        let frames = pack_frames(&lens, 128);
        assert_eq!(frames.len(), 10);
        assert!(frames.iter().all(|f| f.iter().map(|&t| lens[t]).sum::<usize>() <= 128));
        let mut seen: Vec<usize> = frames.concat();
        seen.sort_unstable();
        assert_eq!(seen, (0..lens.len()).collect::<Vec<_>>());
        // Empty and over-long texts are left out; a full-length text gets its own frame.
        assert_eq!(pack_frames(&[0, 129, 128, 1], 128), vec![vec![2], vec![3]]);
        assert!(pack_frames(&[], 128).is_empty());
    }

    #[test]
    fn row_positions_restart_per_packed_text() {
        assert_eq!((0..3).map(|r| row_position(&[], 128, r)).collect::<Vec<_>>(), [128, 129, 130]);
        let (positions, last_rows) = frame_layout(&[3, 1, 2]);
        assert_eq!((0..6).map(|r| row_position(&positions, 0, r)).collect::<Vec<_>>(), [0, 1, 2, 0, 0, 1]);
        assert_eq!(last_rows, [2, 3, 5]);
    }

    #[test]
    fn packed_texts_attend_like_texts_alone() {
        let (p, mut d) = tiny_pack("packed-attention");
        (d.layers, d.width, d.vocab, d.context) = (1, 8, 8, 128);
        (d.heads, d.kv_heads, d.head_dim) = (4, 2, 4);
        d.convolution = vec![false];
        p.write("emb.f16", vec![0u8; d.vocab * d.width * 2]);
        let lens = [70usize, 3, 41, 1];
        let (count, qkv_w, out_w) = (lens.iter().sum::<usize>(), d.qkv_width(), d.query_width().max(d.width));
        let op: Vec<f32> = (0..count * qkv_w).map(|i| ((i * 7919 + 13) % 1009) as f32 / 504.5 - 1.0).collect();
        let run = |rows: std::ops::Range<usize>, positions: Vec<usize>, threads: bool, bf16: bool| {
            let mut dec = host_decoder(&p, &d, false, false);
            dec.rotary = (0..d.context)
                .flat_map(|t| {
                    let a = [t as f32 * 0.3, t as f32 * 0.07];
                    [a[0].cos(), a[1].cos(), a[0].sin(), a[1].sin()]
                })
                .collect();
            dec.probabilities = vec![0.0; d.context * d.heads];
            if threads {
                dec.pool = Some(rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap());
            }
            dec.fast = threads;
            dec.kv_dtype = if bf16 { KvDtype::Bf16 } else { KvDtype::Fp32 };
            dec.rebuild_spin_kv().unwrap();
            assert!(dec.spin_kv.is_none());
            let n = rows.len();
            dec.prefill.op = op[rows.start * qkv_w..rows.end * qkv_w].to_vec();
            dec.prefill.attn = vec![f32::NAN; n * out_w];
            dec.prefill.positions = positions;
            dec.attend_rows(0, 0, n);
            dec.prefill.attn.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
        };
        for (threads, bf16) in [(false, false), (true, false), (false, true)] {
            let packed = run(0..count, frame_layout(&lens).0, threads, bf16);
            let mut at = 0;
            for n in lens {
                let alone = run(at..at + n, Vec::new(), threads, bf16);
                assert!(packed[at * out_w..(at + n) * out_w] == alone[..], "text of {n} rows at {at}");
                at += n;
            }
            // Without the restarted positions the later texts would see the earlier ones.
            assert!(packed != run(0..count, Vec::new(), threads, bf16));
        }
    }

    #[test]
    fn embed_frame_checks_its_texts_and_clears_positions_after_an_error() {
        let (p, mut d) = tiny_pack("embed-frame");
        (d.layers, d.width, d.vocab, d.context) = (1, 8, 8, 6);
        (d.heads, d.kv_heads, d.head_dim) = (4, 2, 4);
        d.convolution = vec![false];
        // Token t embeds as the constant row t + 1.
        let halves = [0x3c00u16, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800];
        let rows: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes().repeat(d.width)).collect();
        p.write("emb.f16", rows);
        let mut dec = host_decoder(&p, &d, false, false);
        dec.decode_resident = false;
        let mut t = Timing::default();
        assert!(dec.embed_frame(&[&[1]], &mut t).unwrap_err().to_string().contains("batched prefill unavailable"));
        dec.prefill.rows = 8;
        dec.prefill.h = vec![9.0; 8 * d.width];
        let bad: [&[&[i64]]; 6] = [
            &[],
            &[&[1], &[]],
            &[&[1; 7]],          // longer than the context
            &[&[1; 5], &[1; 4]], // more rows than the frame
            &[&[1], &[8]],       // token outside the vocabulary
            &[&[-1]],
        ];
        for texts in bad {
            assert!(dec.embed_frame(texts, &mut t).is_err(), "{texts:?}");
            assert!(dec.prefill.h.iter().all(|&x| x == 9.0), "a refused call must not touch the frame");
        }
        // A valid frame fills its rows in text order, then fails without a session and leaves no positions behind.
        let e = dec.embed_frame(&[&[2, 0, 5], &[7]], &mut t).unwrap_err();
        assert!(e.to_string().contains("no device session"), "{e}");
        let first: Vec<f32> = dec.prefill.h.chunks_exact(d.width).map(|r| r[0]).collect();
        assert_eq!(first, [3.0, 1.0, 6.0, 8.0, 9.0, 9.0, 9.0, 9.0]);
        assert!(dec.prefill.positions.is_empty());
        // Positions restart per text, and each vector is read from its own text's last row: row r is one-hot at r.
        let last_rows = dec.start_frame(&[&[2, 0, 5], &[7], &[1, 1]]);
        assert_eq!(dec.prefill.positions, [0, 1, 2, 0, 0, 1]);
        dec.prefill.h = (0..8 * d.width).map(|i| if i / d.width == i % d.width { 1.0 } else { 0.0 }).collect();
        let hot: Vec<_> = dec.frame_vectors(&last_rows).iter().map(|v| v.iter().position(|&x| x == 1.0)).collect();
        assert_eq!(hot, [Some(2), Some(3), Some(5)]);
    }

    #[test]
    fn embed_inspect_detects_mixed_pack_checks_memory_plan_and_refuses_planes_1() {
        use crate::test_dxnn::{write_projection2_dxnn, write_vla_row_dxnn};

        const ROWS: usize = 8;
        let p = TestPack::new("embed-proj2-inspect");
        p.write("dims.txt", "2 16 16 1 1 16 16 16 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        let d = Dimensions::load(&p.0, 16).unwrap();
        p.write("embed_head.f16", vec![0u8; 2 * d.vocab * d.width]);
        let write_f32 = |pack: &TestPack, name, n| {
            pack.write(name, bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; n]));
        };
        write_f32(&p, "norms.f32", d.norm_count());
        write_f32(&p, "balanced.f32", d.scale_count(false));
        write_f32(&p, "rotary.f32", d.rotary_rows * d.head_dim);

        // Layer 0 mixes Projection2 (qkv, mlp_in) and FP32 (o, mlp_out); layer 1 is all Projection2.
        write_projection2_dxnn(&p.0.join("p00_qkv.dxnn"), ROWS, d.width, d.qkv_width(), 127.0, 0.0, b"w", 960);
        write_dxnn(&p.0.join("p00_o.dxnn"), ROWS, d.query_width(), d.width, b"w", 960);
        write_projection2_dxnn(&p.0.join("p00_mlp_in.dxnn"), ROWS, d.width, 2 * d.ffn, 127.0, 0.0, b"w", 960);
        write_dxnn(&p.0.join("p00_mlp_out.dxnn"), ROWS, d.ffn, d.width, b"w", 960);
        write_projection2_dxnn(&p.0.join("p01_qkv.dxnn"), ROWS, d.width, d.qkv_width(), 127.0, 0.0, b"w", 960);
        write_projection2_dxnn(&p.0.join("p01_o.dxnn"), ROWS, d.query_width(), d.width, 127.0, 0.0, b"w", 960);
        write_projection2_dxnn(&p.0.join("p01_mlp_in.dxnn"), ROWS, d.width, 2 * d.ffn, 127.0, 0.0, b"w", 960);
        write_projection2_dxnn(&p.0.join("p01_mlp_out.dxnn"), ROWS, d.ffn, d.width, 127.0, 0.0, b"w", 960);

        let pf = PrefillPlan::detect_embed(&p.0, &d).unwrap();
        assert!(!pf.ffn2);
        assert_eq!(pf.paths.len(), 8);

        // Detection must use output rows (8, not 2*8=16) and identify Projection2 per graph.
        let (rows, encoded) = inspect_embed_graphs(&pf.paths, &d, false, Some(2)).unwrap();
        assert_eq!(rows, ROWS);
        let flags: Vec<bool> = encoded.iter().map(Option::is_some).collect();
        assert_eq!(flags, vec![true, false, true, false, true, true, true, true]);

        // Memory planning works natively on a mixed FP32 + Projection2 pack.
        let mem = SessionPlan::open(&pf.paths).unwrap().memory_for(Submission::Fast, &[], None).unwrap();
        assert!(mem.device_bytes() > 0);

        // --planes 1 refuses the pack before device open and names the offending Projection2 graph.
        let err = inspect_embed_graphs(&pf.paths, &d, false, Some(1)).unwrap_err();
        assert!(err.to_string().contains("p00_qkv.dxnn"), "missing graph name: {err}");
        let dev = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let open_err = Decoder::open_embed_with_planes(&p.0, &p.0, 16, 1, dev).unwrap_err();
        assert!(open_err.to_string().contains("p00_qkv.dxnn"), "open_embed_with_planes: {open_err}");

        // set_activation_planes(1) refuses a Decoder carrying Projection2 graphs, naming the graph;
        // set_activation_planes(2) skips allocating res/res_y when every graph is Projection2.
        p.write("emb.f16", vec![0u8; 2 * d.vocab * d.width]);
        let mut dec = host_decoder(&p, &d, false, false);
        dec.prefill.rows = ROWS;
        dec.prefill.paths = pf.paths.clone();
        dec.prefill.encoded = encoded.clone();
        let plane1_err = dec.set_activation_planes(1).unwrap_err();
        assert!(plane1_err.to_string().contains("p00_qkv.dxnn"), "{plane1_err}");
        dec.set_activation_planes(2).unwrap();
        assert!(!dec.prefill.res.is_empty() && !dec.prefill.res_y.is_empty(), "mixed pack needs FP32 residual scratch");

        let p2_only = encoded[0].clone();
        dec.prefill.encoded = vec![p2_only; pf.paths.len()];
        dec.set_activation_planes(2).unwrap();
        assert!(dec.prefill.res.is_empty() && dec.prefill.res_y.is_empty(), "all-Projection2 skips residual scratch");

        // Single-plane FORMATTED INT8 graph is refused, naming it.
        let ps = TestPack::new("embed-proj2-single-invalid");
        ps.write("dims.txt", "1 16 16 1 1 16 16 16 16 0 1e-06 1 1");
        ps.write("zoo.txt", "0 0");
        let ds = Dimensions::load(&ps.0, 16).unwrap();
        write_vla_row_dxnn(
            &ps.0.join("p00_qkv.dxnn"),
            ROWS,
            ds.width,
            ds.qkv_width(),
            "single",
            127.0,
            0.0,
            0.0,
            b"w",
            960,
        );
        write_dxnn(&ps.0.join("p00_o.dxnn"), ROWS, ds.query_width(), ds.width, b"w", 960);
        write_dxnn(&ps.0.join("p00_mlp_in.dxnn"), ROWS, ds.width, 2 * ds.ffn, b"w", 960);
        write_dxnn(&ps.0.join("p00_mlp_out.dxnn"), ROWS, ds.ffn, ds.width, b"w", 960);
        let pfs = PrefillPlan::detect_embed(&ps.0, &ds).unwrap();
        let err_single = inspect_embed_graphs(&pfs.paths, &ds, false, Some(2)).unwrap_err();
        assert!(err_single.to_string().contains("p00_qkv.dxnn"), "{err_single}");

        // Projection2 on fused ffn2 is refused, naming p00_ffn2.dxnn.
        let pf2 = TestPack::new("embed-proj2-ffn2-invalid");
        write_dxnn(&pf2.0.join("p00_qkv.dxnn"), ROWS, ds.width, ds.qkv_width(), b"w", 960);
        write_dxnn(&pf2.0.join("p00_o.dxnn"), ROWS, ds.query_width(), ds.width, b"w", 960);
        write_projection2_dxnn(&pf2.0.join("p00_ffn2.dxnn"), ROWS, ds.width, ds.width, 127.0, 0.0, b"w", 960);
        let pff = PrefillPlan::detect_embed(&pf2.0, &ds).unwrap();
        assert!(pff.ffn2);
        let err_ffn2 = inspect_embed_graphs(&pff.paths, &ds, true, None).unwrap_err();
        assert!(err_ffn2.to_string().contains("p00_ffn2.dxnn"), "{err_ffn2}");
    }

    #[test]
    fn embed_prefill_layer_projection2_mixed_and_packed_texts_match_fp32_two_plane() {
        use crate::test_dxnn::write_projection2_dxnn;
        use dx_rt_test::{MockCard, SessionPlan as MockSessionPlan, Submission as MockSubmission};

        const ROWS: usize = 8;
        const W: usize = 16;
        const FFN: usize = 16;
        const QKV: usize = 48;
        const GU: usize = 32;

        let p = TestPack::new("embed-proj2-exec");
        p.write("dims.txt", "1 16 16 1 1 16 8 16 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0");
        let d = Dimensions::load(&p.0, 16).unwrap();

        // Non-dyadic IEEE-754 f16 palette so RMSNorm produces non-trivial INT8 residuals.
        let palette: [u16; 8] = [0x3c00, 0xb999, 0x3555, 0x3a00, 0xbb00, 0x3d00, 0xb600, 0x3800];
        let mut emb_bytes = Vec::with_capacity(2 * d.vocab * W);
        for tok in 0..d.vocab {
            for c in 0..W {
                let h = palette[(tok * 5 + c * 3) % palette.len()];
                emb_bytes.extend_from_slice(&h.to_le_bytes());
            }
        }
        p.write("emb.f16", emb_bytes);

        let make_weights = |rows_out: usize, cols_in: usize, seed: usize| -> Vec<f32> {
            (0..rows_out * cols_in).map(|i| (((i * 29 + seed * 13 + 7) % 31) as f32 - 15.0) * 0.04).collect()
        };
        let mats = [
            (W, QKV, make_weights(QKV, W, 1)),
            (W, W, make_weights(W, W, 2)),
            (W, GU, make_weights(GU, W, 3)),
            (FFN, W, make_weights(W, FFN, 4)),
        ];

        let dir_fp32 = TestPack::new("embed-proj2-exec-fp32");
        let dir_p2 = TestPack::new("embed-proj2-exec-p2");
        let dir_mixed = TestPack::new("embed-proj2-exec-mixed");
        let names = ["p00_qkv.dxnn", "p00_o.dxnn", "p00_mlp_in.dxnn", "p00_mlp_out.dxnn"];
        let mixed_p2 = [true, false, false, true];
        for (idx, (&name, (in_w, out_w, _))) in names.iter().zip(&mats).enumerate() {
            write_dxnn(&dir_fp32.0.join(name), ROWS, *in_w, *out_w, b"w", 960);
            write_projection2_dxnn(&dir_p2.0.join(name), ROWS, *in_w, *out_w, 127.0, 0.0, b"w", 960);
            if mixed_p2[idx] {
                write_projection2_dxnn(&dir_mixed.0.join(name), ROWS, *in_w, *out_w, 127.0, 0.0, b"w", 960);
            } else {
                write_dxnn(&dir_mixed.0.join(name), ROWS, *in_w, *out_w, b"w", 960);
            }
        }

        let grid = dx_rt::RowInputConversion { inv: 127.0, off: 0.0, radius: 1.0 };
        let low_gain = 33.0 / 8192.0f32;
        let run_dir = |graph_dir: &Path, texts: &[&[i64]], planes: u8| -> Result<(Vec<Vec<f32>>, Vec<u32>)> {
            let pf = PrefillPlan::detect_embed(graph_dir, &d)?;
            assert_eq!(pf.paths, names.map(|name| graph_dir.join(name)));
            assert!(pf.layers.is_empty() && pf.groups.is_empty());
            let (rows, encoded) = inspect_embed_graphs(&pf.paths, &d, false, None)?;
            assert_eq!(rows, ROWS);

            let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            let mats_eval = mats.clone();
            let enc_eval = encoded.clone();
            {
                let mut c = card.lock().unwrap();
                c.exec_inf_us = Some(10);
                c.eval = Some(Box::new(move |slot, inp, out| {
                    let s = slot as usize;
                    let (k, n, ref w_mat) = mats_eval[s];
                    let mut write_out = |row: usize, col: usize, val: f32| {
                        let at = (row * n + col) * 4;
                        out[at..at + 4].copy_from_slice(&val.to_le_bytes());
                    };
                    if enc_eval[s].is_some() {
                        for r in 0..ROWS {
                            let mut x_hi = vec![0.0f32; k];
                            let mut x_lo = vec![0.0f32; k];
                            for c_idx in 0..k {
                                let hi_idx = ((c_idx / 64) * (2 * ROWS) + r) * 64 + (c_idx % 64);
                                let lo_idx = ((c_idx / 64) * (2 * ROWS) + ROWS + r) * 64 + (c_idx % 64);
                                x_hi[c_idx] = (f32::from(inp[hi_idx] as i8) - grid.off) / grid.inv;
                                x_lo[c_idx] = (f32::from(inp[lo_idx] as i8) - grid.off) / grid.inv;
                            }
                            for o in 0..n {
                                let hi_s: f32 = (0..k).map(|c_idx| w_mat[o * k + c_idx] * x_hi[c_idx]).sum();
                                let lo_s: f32 = (0..k).map(|c_idx| w_mat[o * k + c_idx] * x_lo[c_idx]).sum();
                                write_out(r, o, hi_s + low_gain * lo_s);
                            }
                        }
                    } else {
                        for r in 0..ROWS {
                            let mut qx = vec![0.0f32; k];
                            for (c_idx, dst) in qx.iter_mut().enumerate() {
                                let at = (r * k + c_idx) * 4;
                                let v = f32::from_le_bytes(inp[at..at + 4].try_into().unwrap());
                                let q = crate::quant::device_input_q_on_grid(v, grid);
                                *dst = (f32::from(q as i8) - grid.off) / grid.inv;
                            }
                            for o in 0..n {
                                let sum: f32 = (0..k).map(|c_idx| w_mat[o * k + c_idx] * qx[c_idx]).sum();
                                write_out(r, o, sum);
                            }
                        }
                    }
                }));
            }

            let mut session = MockSessionPlan::open(&pf.paths).unwrap().load(MockSubmission::Fast, 0).unwrap();
            let mut dec = host_decoder(&p, &d, false, false);
            dec.decode_resident = false;
            dec.norms = (0..d.norm_count()).map(|i| 0.8 + 0.05 * (i % 7) as f32).collect();
            dec.scales = (0..d.scale_count(false)).map(|i| 0.7 + 0.1 * (i % 5) as f32).collect();
            dec.rotary = (0..d.context)
                .flat_map(|t| {
                    let half = d.head_dim / 2;
                    let cos = (0..half).map(move |j| (t as f32 * 0.1 * (j + 1) as f32).cos());
                    let sin = (0..half).map(move |j| (t as f32 * 0.1 * (j + 1) as f32).sin());
                    cos.chain(sin)
                })
                .collect();
            dec.prefill = PrefillBufs {
                rows: ROWS,
                lanes: None,
                pipeline_path: None,
                loaded: Default::default(),
                first_graph: 0,
                ffn2: false,
                paths: pf.paths,
                layers: pf.layers,
                groups: pf.groups,
                scales: None,
                h: vec![0.0; ROWS * W],
                n: vec![0.0; ROWS * W],
                op: vec![0.0; ROWS * QKV],
                attn: vec![0.0; ROWS * W],
                proj: vec![0.0; ROWS * W],
                gu: vec![0.0; ROWS * GU],
                pr: vec![0.0; ROWS * FFN],
                gain: vec![0.0; ROWS],
                masked: Vec::new(),
                extra: Vec::new(),
                planes: 1,
                res: Vec::new(),
                res_y: Vec::new(),
                encoded,
                row_band: Vec::new(),
                positions: Vec::new(),
            };
            dec.set_activation_planes(planes)?;
            let count: usize = texts.iter().map(|t| t.len()).sum();
            let last_rows = dec.start_frame(texts);
            let mut timing = Timing::default();
            let run = dec.prefill_layer_on(&mut session, 0, 0, count, &mut timing);
            dec.prefill.positions.clear();
            run?;
            let vecs = dec.frame_vectors(&last_rows);
            let slots = card.lock().unwrap().executed_slots.clone();
            Ok((vecs, slots))
        };

        // 1. Single prompt: check submission counts and parity across FP32-2plane, Projection2, Mixed.
        let (v_fp32_p1, slots_p1) = run_dir(&dir_fp32.0, &[&[1, 2, 3]], 1).unwrap();
        let (v_fp32_p2, slots_p2) = run_dir(&dir_fp32.0, &[&[1, 2, 3]], 2).unwrap();
        let (v_proj2, slots_proj2) = run_dir(&dir_p2.0, &[&[1, 2, 3]], 2).unwrap();
        let (v_mixed, slots_mixed) = run_dir(&dir_mixed.0, &[&[1, 2, 3]], 2).unwrap();

        // The submission sequences on main (b4bcc9f).
        assert_eq!(slots_p1, vec![0, 1, 2, 3]);
        assert_eq!(slots_p2, vec![0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!(slots_proj2, vec![0, 1, 2, 3]);
        assert_eq!(slots_mixed, vec![0, 1, 1, 2, 2, 3]);

        let max_diff =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) };
        let d_p1 = max_diff(&v_fp32_p1[0], &v_fp32_p2[0]);
        let d_p2 = max_diff(&v_proj2[0], &v_fp32_p2[0]);
        let d_mix = max_diff(&v_mixed[0], &v_fp32_p2[0]);
        assert!(d_p2 < 2e-4, "all-Projection2 vs FP32 two-plane max diff {d_p2} (1-plane diff {d_p1})");
        assert!(d_mix < 2e-4, "mixed pack vs FP32 two-plane max diff {d_mix} (1-plane diff {d_p1})");
        assert!(d_p2 < d_p1 && d_mix < d_p1, "two-plane paths ({d_p2}, {d_mix}) must beat 1-plane ({d_p1})");

        // 2. Packed texts on both all-Projection2 and mixed packs match single-text vectors bit-for-bit.
        let (v_proj2_second, _) = run_dir(&dir_p2.0, &[&[4, 5]], 2).unwrap();
        let (v_proj2_packed, slots_proj2_packed) = run_dir(&dir_p2.0, &[&[1, 2, 3], &[4, 5]], 2).unwrap();
        assert_eq!(slots_proj2_packed, vec![0, 1, 2, 3]);
        assert_eq!(v_proj2_packed[0], v_proj2[0]);
        assert_eq!(v_proj2_packed[1], v_proj2_second[0]);

        let (v_mixed_second, _) = run_dir(&dir_mixed.0, &[&[4, 5]], 2).unwrap();
        let (v_mixed_packed, slots_mixed_packed) = run_dir(&dir_mixed.0, &[&[1, 2, 3], &[4, 5]], 2).unwrap();
        assert_eq!(slots_mixed_packed, vec![0, 1, 1, 2, 2, 3]);
        assert_eq!(v_mixed_packed[0], v_mixed[0]);
        assert_eq!(v_mixed_packed[1], v_mixed_second[0]);

        // 3. --planes 1 refuses both all-Projection2 and mixed packs naming the Projection2 graph.
        for dir in [&dir_p2.0, &dir_mixed.0] {
            let err = run_dir(dir, &[&[1, 2, 3]], 1).unwrap_err();
            assert!(err.to_string().contains("p00_qkv.dxnn"), "expected graph name in error: {err}");
        }
    }

    #[test]
    fn untaken_handoff_keeps_the_previous_output() {
        use dx_rt_test::MockCard;

        const W: usize = 16;
        const QKV: usize = 48;
        let p = TestPack::new("dense-handoff");
        p.write("dims.txt", "2 16 16 1 1 16 16 16 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        let d = Dimensions::load(&p.0, 16).unwrap();

        let palette: [u16; 4] = [0x3c00, 0xb800, 0x3400, 0x3800];
        let emb: Vec<u16> = (0..d.vocab * W).map(|i| palette[(i * 3 + i / W) % palette.len()]).collect();
        p.write("embed_head.f16", bytemuck::cast_slice::<u16, u8>(&emb));
        p.write("norms.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.norm_count()]));
        p.write("balanced.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; W + QKV]));
        let mut rotary = vec![0.0f32; d.rotary_rows * d.head_dim];
        for row in rotary.chunks_exact_mut(d.head_dim) {
            row[..d.head_dim / 2].fill(1.0);
        }
        p.write("rotary.f32", bytemuck::cast_slice::<f32, u8>(&rotary));
        p.write("head_scale.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; W]));

        write_dxnn(&p.0.join("l00_qkv.dxnn"), 1, W, QKV, b"q0", 960);
        write_dxnn(&p.0.join("l00_mega.dxnn"), 1, 2 * W, QKV + W, b"m0", 960);
        write_dxnn(&p.0.join("l01_mega.dxnn"), 1, 2 * W, W, b"m1", 960);
        write_dxnn(&p.0.join("head00.dxnn"), 1, W, W, b"h0", 960);

        let run = |max_v1_mapping: u32, threads: usize| -> Vec<f32> {
            let (card, _guard) = MockCard::install(16 << 20, 0);
            {
                let mut c = card.lock().unwrap();
                c.max_v1_mapping = max_v1_mapping;
                c.exec_inf_us = Some(10);
                c.eval = Some(Box::new(|slot, inp, out| {
                    let read_f32 = |buf: &[u8], idx: usize| {
                        let at = idx * 4;
                        f32::from_le_bytes(buf[at..at + 4].try_into().unwrap())
                    };
                    let write_f32 = |buf: &mut [u8], idx: usize, val: f32| {
                        let at = idx * 4;
                        buf[at..at + 4].copy_from_slice(&val.to_le_bytes());
                    };
                    match slot {
                        0 => {
                            for i in 0..QKV {
                                write_f32(out, i, 0.1 * (i + 1) as f32);
                            }
                        }
                        1 => {
                            for i in 0..QKV {
                                write_f32(out, i, -5.0 - 0.1 * i as f32);
                            }
                            for i in 0..W {
                                write_f32(out, QKV + i, 10.0 + 0.5 * i as f32);
                            }
                        }
                        2 => {
                            for i in 0..W {
                                write_f32(out, i, read_f32(inp, i) + 2.0 * read_f32(inp, W + i));
                            }
                        }
                        3 => {
                            out[..W * 4].copy_from_slice(&inp[..W * 4]);
                        }
                        other => panic!("unexpected mock slot {other}"),
                    }
                }));
            }
            let mut dec = Decoder::new(&p.0, &p.0, 16, Submission::Fast, 0, false).unwrap();
            assert!(dec.decode.mega && !dec.decode.split_mega);
            dec.set_threads(threads).unwrap();
            dec.forward(1, 0, true, &mut Timing::default()).unwrap();
            dec.output().to_vec()
        };

        let baseline = run(dx_uapi::FAST_MAX_MAPPING, 1);
        let window_zero_copy = run(dx_uapi::FAST_MAX_MAPPING, 2);
        let fallback_buffer = run(dx_uapi::PAGE as u32, 2);

        assert_eq!(
            window_zero_copy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "window zero-copy handoff must match non-zero-copy baseline"
        );
        assert_eq!(
            fallback_buffer.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            baseline.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "direct handoff fallback must copy layer 0 output instead of reusing stale buffers"
        );
    }

    #[test]
    fn k_split_prefill_matches_one_input() {
        use crate::test_dxnn::write_dxnn_tensors;
        use dx_rt_test::MockCard;

        const ROWS: usize = 4;
        const W: usize = 32;
        const HALF: usize = W / 2;
        const FFN: usize = 32;
        const QKV: usize = 96;
        const GU: usize = 64;

        let p = TestPack::new("dense-ksplit");
        p.write("dims.txt", "1 32 32 1 1 32 8 8 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0");
        let d = Dimensions::load(&p.0, 16).unwrap();

        let palette: [u16; 6] = [0x3c00, 0xb999, 0x3555, 0x3a00, 0xbb00, 0x3d00];
        let emb: Vec<u16> = (0..d.vocab * W).map(|i| palette[(i * 5 + i / W * 3) % palette.len()]).collect();
        p.write("embed_head.f16", bytemuck::cast_slice::<u16, u8>(&emb));
        let norms: Vec<f32> = (0..d.norm_count()).map(|i| 0.5 + 0.1 * (i % 7) as f32).collect();
        p.write("norms.f32", bytemuck::cast_slice::<f32, u8>(&norms));
        let scales: Vec<f32> = (0..d.scale_count(false)).map(|i| 0.7 + 0.1 * (i % 5) as f32).collect();
        p.write("balanced.f32", bytemuck::cast_slice::<f32, u8>(&scales));
        let rotary: Vec<f32> = (0..d.rotary_rows)
            .flat_map(|t| {
                let half = d.head_dim / 2;
                let cos = (0..half).map(move |j| (t as f32 * 0.1 * (j + 1) as f32).cos());
                let sin = (0..half).map(move |j| (t as f32 * 0.1 * (j + 1) as f32).sin());
                cos.chain(sin)
            })
            .collect();
        p.write("rotary.f32", bytemuck::cast_slice::<f32, u8>(&rotary));

        let dir_single = TestPack::new("dense-ksplit-single");
        let dir_ksplit = TestPack::new("dense-ksplit-ksplit");
        write_dxnn_tensors(&dir_single.0.join("p00_qkv.dxnn"), ROWS, &[W], &[QKV], b"q", 960);
        write_dxnn_tensors(&dir_single.0.join("p00_o.dxnn"), ROWS, &[W], &[W], b"o", 960);
        write_dxnn(&dir_single.0.join("p00_mlp_in.dxnn"), ROWS, W, GU, b"i", 960);
        write_dxnn(&dir_single.0.join("p00_mlp_out.dxnn"), ROWS, FFN, W, b"m", 960);

        write_dxnn_tensors(&dir_ksplit.0.join("p00_qkv.dxnn"), ROWS, &[HALF, HALF], &[QKV], b"q", 960);
        write_dxnn_tensors(&dir_ksplit.0.join("p00_o.dxnn"), ROWS, &[HALF, HALF], &[W], b"o", 960);
        write_dxnn(&dir_ksplit.0.join("p00_mlp_in.dxnn"), ROWS, W, GU, b"i", 960);
        write_dxnn(&dir_ksplit.0.join("p00_mlp_out.dxnn"), ROWS, FFN, W, b"m", 960);

        let make_weights = |out_w: usize, in_w: usize, seed: usize| -> Vec<f32> {
            (0..out_w * in_w).map(|i| (((i * 29 + seed * 13 + 7) % 31) as f32 - 15.0) * 0.04).collect()
        };
        let mats = [
            (W, QKV, make_weights(QKV, W, 1)),
            (W, W, make_weights(W, W, 2)),
            (W, GU, make_weights(GU, W, 3)),
            (FFN, W, make_weights(W, FFN, 4)),
        ];

        let run = |graphs: &Path, ksplit: bool| -> Vec<f32> {
            let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
            let mats_eval = mats.clone();
            {
                let mut c = card.lock().unwrap();
                c.exec_inf_us = Some(10);
                c.eval = Some(Box::new(move |slot, inp, out| {
                    let s = slot as usize;
                    let (k, n, ref w_mat) = mats_eval[s];
                    let read_f32 = |idx: usize| {
                        let at = idx * 4;
                        f32::from_le_bytes(inp[at..at + 4].try_into().unwrap())
                    };
                    for r in 0..ROWS {
                        for o in 0..n {
                            let sum: f32 = (0..k)
                                .map(|c_idx| {
                                    let x_val = if ksplit && s < 2 {
                                        if c_idx < HALF {
                                            read_f32(r * HALF + c_idx)
                                        } else {
                                            read_f32(ROWS * HALF + r * HALF + (c_idx - HALF))
                                        }
                                    } else {
                                        read_f32(r * k + c_idx)
                                    };
                                    w_mat[o * k + c_idx] * x_val
                                })
                                .sum();
                            let at = (r * n + o) * 4;
                            out[at..at + 4].copy_from_slice(&sum.to_le_bytes());
                        }
                    }
                }));
            }
            let dev = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
            let mut dec = Decoder::open_embed(&p.0, graphs, 16, dev).unwrap();
            dec.embed(&[1, 2, 3], &mut Timing::default()).unwrap()
        };

        let single = run(&dir_single.0, false);
        let ksplit = run(&dir_ksplit.0, true);
        assert!(single.iter().any(|v| v.abs() > 0.1));
        for (i, (&a, &b)) in single.iter().zip(&ksplit).enumerate() {
            assert!((a - b).abs() <= 1e-5, "K-split prefill diverged at channel {i}: {b} vs {a}");
        }
    }

    #[test]
    fn automatic_submission_swaps_banks_for_sharded_decode_with_whole_prefill() {
        let (pack, d) = bank_pack("auto-sharded-whole-pf", 1, dx_uapi::FAST_MAX_PLANS as usize - 10);
        fs::remove_file(pack.0.join("l00_qkv.dxnn")).unwrap();
        for s in 0..2 {
            write_dxnn(&pack.0.join(format!("l00_qkv_s{s}.dxnn")), 1, d.width, 24, &[s as u8], 960);
        }
        let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        let decoder =
            Decoder::with_prefill(&pack.0, &pack.0, Some(&pack.0), 16, Submission::Automatic, 0, false).unwrap();
        assert!(!decoder.decode_resident);
    }

    #[test]
    fn zoo_dims_rejects_unbounded_rotary_rows() {
        let p = TestPack::new("zoo-huge-rotary");
        p.write("dims.txt", "1 128 128 1 1 128 16 16 144115188075855872 0 1e-06 1 1");
        p.write("zoo.txt", "0 0");
        assert!(Dimensions::load(&p.0, 1).is_err());

        p.write("dims.txt", "1 128 128 1 1 128 16 16 16 0 1e-06 1 1");
        let mut d = Dimensions::load(&p.0, 1).unwrap();
        d.rotary_rows = usize::MAX / 64 + 1;
        p.write("rotary.f32", []);
        assert!(rotary_table(&p.0, &d).is_err());
    }

    #[test]
    fn check_bank_rejects_invalid_chain_layer_indices_and_next_rows() {
        let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        for (tag, chains_txt, graphs) in [
            ("attn-on-conv", "chain00.dxnn 0 - 0\n", &[(32usize, 16usize)][..]),
            ("attn-oob", "chain00.dxnn 5 - 0\n", &[(32, 16)]),
            ("conv-on-attn", "chain00.dxnn - 1 0\n", &[(32, 32)]),
            ("conv-oob", "chain00.dxnn - 5 0\n", &[(32, 32)]),
            ("next-rows-oob", "chain00.dxnn - 0 64\n", &[(32, 96)]),
            ("dup-attn", "chain00.dxnn 1 - 0\nchain01.dxnn 1 - 0\n", &[(32, 16), (32, 16)]),
        ] {
            let p = TestPack::new(&format!("bad-chains-{tag}"));
            p.write("dims.txt", "2 16 16 1 1 16 16 16 16 0 1e-06 1 1");
            p.write("zoo.txt", "3 1 0");
            let d = Dimensions::load(&p.0, 16).unwrap();
            p.write("embed_head.f16", vec![0u8; 2 * d.vocab * d.width]);
            let write_f32 = |name, n| p.write(name, bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; n]));
            write_f32("norms.f32", d.norm_count());
            write_f32("balanced.f32", d.scale_count(false));
            write_f32("rotary.f32", d.rotary_rows * d.head_dim);
            write_f32("short_conv.f32", d.conv_layers() * d.width * d.filter);
            write_f32("head_scale.f32", d.width);
            p.write("chains.txt", chains_txt);
            for (idx, &(inp, out)) in graphs.iter().enumerate() {
                write_dxnn(&p.0.join(format!("chain{idx:02}.dxnn")), 1, inp, out, &[idx as u8], 960);
            }
            write_dxnn(&p.0.join("head00.dxnn"), 1, d.width, d.shard, b"h", 960);
            assert!(
                Decoder::new(&p.0, &p.0, 16, Submission::Fast, 0, false).is_err(),
                "expected chains.txt case {tag} to fail"
            );
        }
    }

    #[test]
    fn non_zoo_deepstack_mega_rejects_first_only_qkv_scales() {
        let p = TestPack::new("non-zoo-ds-qkv-scales");
        p.write("dims.txt", "30 576 1536 9 3 64 49152 49152 16 0 1e-06 1 0");
        let d = Dimensions::load(&p.0, 16).unwrap();
        assert!(!d.zoo);
        fs::File::create(p.0.join("embed_head.f16")).unwrap().set_len((2 * d.vocab * d.width) as u64).unwrap();
        let write_f32 = |name, n| p.write(name, bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; n]));
        write_f32("norms.f32", d.norm_count());
        write_f32("balanced.f32", 2 * (d.width + d.qkv_width()));
        write_f32("qkv_scales.f32", 3);
        write_f32("rotary.f32", d.rotary_rows * d.head_dim);

        let mega_in = d.query_width() + d.width;
        let mega_out = d.qkv_width() + d.width;
        write_dxnn(&p.0.join("l00_qkv.dxnn"), 1, d.width, d.qkv_width(), b"q", 960);
        fs::hard_link(p.0.join("l00_qkv.dxnn"), p.0.join("l01_qkv.dxnn")).unwrap();
        write_dxnn(&p.0.join("l00_mega.dxnn"), 1, mega_in, d.width, b"m0", 960);
        write_dxnn(&p.0.join("l01_mega.dxnn"), 1, mega_in, mega_out, b"m1", 960);
        for i in 2..d.layers - 1 {
            fs::hard_link(p.0.join("l01_mega.dxnn"), p.0.join(format!("l{i:02}_mega.dxnn"))).unwrap();
        }
        fs::hard_link(p.0.join("l00_mega.dxnn"), p.0.join(format!("l{:02}_mega.dxnn", d.layers - 1))).unwrap();
        write_dxnn(&p.0.join("head00.dxnn"), 1, d.width, d.shard, b"h", 960);

        let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        let err = Decoder::new(&p.0, &p.0, 16, Submission::Fast, 0, false).unwrap_err();
        assert!(err.to_string().contains("qkv_scales.f32"), "{err}");
    }

    #[test]
    fn failed_set_kv_dtype_preserves_previous_dtype_and_cache() {
        let (p, mut d) = tiny_pack("kv-dtype-rollback");
        (d.layers, d.width, d.heads, d.kv_heads, d.head_dim, d.vocab, d.context) = (1, 6, 1, 1, 6, 4, 4);
        d.convolution = vec![false];
        p.write("emb.f16", vec![0u8; 2 * d.vocab * d.width]);
        let mut dec = host_decoder(&p, &d, false, false);
        dec.set_kv_dtype(KvDtype::Bf16).unwrap();
        assert!(dec.set_kv_dtype(KvDtype::Int8).is_err());
        assert_eq!(dec.kv_dtype(), KvDtype::Bf16);
        dec.attention_layer(0, 0, false);
    }

    #[test]
    fn hybrid_mega_rejects_four_width_conv_graph_when_filter_is_not_4() {
        let (_card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        for (filter, ok) in [(3usize, false), (4, true), (5, false)] {
            let p = TestPack::new(&format!("conv-mega-f{filter}"));
            p.write("dims.txt", "1 16 16 1 1 16 16 16 16 0 1e-06 1 1");
            p.write("zoo.txt", format!("{filter} 1"));
            let d = Dimensions::load(&p.0, 16).unwrap();
            p.write("embed_head.f16", vec![0u8; 2 * d.vocab * d.width]);
            let write_f32 = |name, n| p.write(name, bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; n]));
            write_f32("norms.f32", d.norm_count());
            write_f32("balanced.f32", d.scale_count(false));
            write_f32("rotary.f32", d.rotary_rows * d.head_dim);
            write_f32("short_conv.f32", d.conv_layers() * d.width * d.filter);
            write_f32("head_scale.f32", d.width);
            write_dxnn(&p.0.join("l00_conv_mega.dxnn"), 1, 4 * d.width, 2 * d.width, b"c", 960);
            write_dxnn(&p.0.join("head00.dxnn"), 1, d.width, d.shard, b"h", 960);
            let res = Decoder::new(&p.0, &p.0, 16, Submission::Fast, 0, false);
            assert_eq!(res.is_ok(), ok, "filter={filter}");
        }
    }

    #[test]
    fn checked_bounds_reject_overflowing_prefill_start_and_mrope_params() {
        let (p, mut d) = tiny_pack("checked-bounds-overflow");
        (d.layers, d.width, d.heads, d.kv_heads, d.head_dim, d.vocab, d.context) = (1, 8, 2, 1, 4, 4, 4);
        d.convolution = vec![false];
        p.write("emb.f16", vec![0u8; 2 * d.vocab * d.width]);
        let mut dec = host_decoder(&p, &d, false, false);
        dec.prefill.rows = 2;
        assert!(dec.prefill(&[0], usize::MAX, false, &mut Timing::default(), None).is_err());
        assert!(dec.set_mrope([1, 1, 1], [usize::MAX, 1, 0]).is_err());
        assert!(dec.set_mrope([2, 1, (usize::MAX / 2) + 2], [1, 1, 0]).is_err());
        let base = vec![0.0f32; 16];
        let mut out = vec![0.0f32; 16];
        assert!(
            build_interleaved_mrope_table(&base, &mut out, 4, 4, &[1], 1, [2, 1, (usize::MAX / 2) + 2], [1, 1, 0])
                .is_err()
        );
    }

    #[test]
    fn step_a_reduce_argmax_shards_breaks_ties_low_and_checks_bounds() {
        // 3 shards of 64 covering vocab 160 (last shard has 32 live entries).
        assert_eq!(reduce_argmax_shards(&[(1.5, 10.0), (2.5, 3.0), (2.5, 1.0)], 64, 160).unwrap(), 67);
        assert_eq!(reduce_argmax_shards(&[(-4.0, 63.0), (-3.5, 0.0), (-2.0, 31.0)], 64, 160).unwrap(), 159);
        assert_eq!(reduce_argmax_shards(&[(f32::NAN, 0.0), (9.0, 1.0)], 64, 128).unwrap(), 0);
        assert!(reduce_argmax_shards(&[(1.0, 32.0)], 64, 32).is_err());
        assert!(reduce_argmax_shards(&[(1.0, -1.0)], 64, 64).is_err());
        assert!(reduce_argmax_shards(&[(1.0, 1.5)], 64, 64).is_err());
    }

    #[test]
    fn step_a_plan_and_mock_execution_chain_embed_and_head_argmax() {
        use dx_rt_test::MockCard;

        let p = TestPack::new("step-a-plan");
        // 2 layers, D=64, F=128, H=1, KV=1, hd=64 (Q=64, QKV=192), V=100, shard=64 (2 shards: 64 + 36).
        p.write("dims.txt", "2 64 128 1 1 64 100 64 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        let d = Dimensions::load(&p.0, 16).unwrap();
        let stride = step_a_embed_stride(d.width) as usize;
        p.write("embed_head.f16", vec![0u8; 2 * d.vocab * d.width]);
        p.write("norms.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.norm_count()]));
        p.write("rotary.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.0f32; d.rotary_rows * d.head_dim]));
        p.write("head_scale.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.width]));

        let embed_wt = vec![0u8; stride];
        p.write("embed_table.bin", vec![0u8; d.vocab * stride]);
        write_dxnn(&p.0.join("embed.dxnn"), 1, 64, d.width, &embed_wt, 960);
        write_dxnn(&p.0.join("l00_norm_qkv.dxnn"), 1, d.width, d.qkv_width(), b"q", 960);
        write_dxnn(&p.0.join("stage_att0.dxnn"), 1, d.query_width(), d.query_width(), b"s", 960);
        write_dxnn(&p.0.join("l00_mega.dxnn"), 1, d.query_width() + d.width, d.qkv_width() + d.width, b"m0", 960);
        write_dxnn(&p.0.join("l01_mega.dxnn"), 1, d.query_width() + d.width, d.width, b"m1", 960);
        write_dxnn(&p.0.join("head00_argmax.dxnn"), 1, d.width, STEP_A_ARGMAX_CHANNELS, b"a0", 960);
        write_dxnn(&p.0.join("head01_argmax.dxnn"), 1, d.width, STEP_A_ARGMAX_CHANNELS, b"a1", 960);

        let plan = Decoder::plan_step_a(&p.0, &p.0, 16, Submission::Fast).unwrap();
        assert_eq!(plan.graphs, 7); // 2 mega + embed + l00_norm_qkv + stage_att0 + 2 head_argmax
        assert!(!plan.has_logits_head);
        assert_eq!(plan.embed_stride, stride as u64);
        assert_eq!(plan.embed_table_bytes, (d.vocab * stride) as u64);
        assert!(plan.arena_bytes > plan.embed_table_bytes);

        let (card, _guard) = MockCard::install(32 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(5);
            c.eval = Some(Box::new(|slot, _inp, out| {
                // Graph indices: 0=l00_mega, 1=l01_mega, 2=embed, 3=l00_norm_qkv, 4=stage_att0, 5=head00_argmax, 6=head01_argmax.
                // head00_argmax returns (1.25, idx=7), head01_argmax returns (3.5, idx=12) -> global winner = 64 + 12 = 76.
                if matches!(slot, 5 | 6) && out.len() == 4 * STEP_A_ARGMAX_CHANNELS {
                    out.fill(0);
                    let (val, idx) = if slot == 5 { (1.25f32, 7.0f32) } else { (3.5f32, 12.0f32) };
                    out[0..4].copy_from_slice(&val.to_le_bytes());
                    out[STEP_A_ARGMAX_IDX_LANE * 4..STEP_A_ARGMAX_IDX_LANE * 4 + 4]
                        .copy_from_slice(&idx.to_le_bytes());
                }
            }));
        }
        let dev = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let mut dec = Decoder::with_step_a(&p.0, &p.0, 16, false, dev).unwrap();
        let mut timing = Timing::default();
        let tok = dec.forward_argmax(3, 0, &mut timing).unwrap();
        assert_eq!(tok, 76);
        // 4 arena calls (embed, l00_norm_qkv, stage_att0, l00_mega on the top arena slot) + l01_mega (slot 1) + 2 argmax shards (5, 6).
        let arena_slot = dx_uapi::FAST_MAX_PLANS - 1;
        assert_eq!(card.lock().unwrap().executed_slots, vec![arena_slot, arena_slot, arena_slot, arena_slot, 1, 5, 6]);
        // Full logits path rejects when headXX.dxnn shards are absent.
        let err = dec.forward(3, 1, true, &mut timing).unwrap_err();
        assert!(err.to_string().contains("headXX.dxnn"), "{err}");
    }

    #[test]
    fn step_a_mega_with_o_scales_head_norm_and_argmax_reduce_runs_all_on_npu() {
        use dx_rt_test::MockCard;

        let p = TestPack::new("step-a-mega-full-npu");
        // 2 layers, D=64, F=128, H=2, KV=1, hd=64 (Q=128, QKV=256), V=100, shard=64 (2 shards).
        p.write("dims.txt", "2 64 128 2 1 64 100 64 16 0 1e-05 1 1");
        p.write("zoo.txt", "0 0 0");
        let d = Dimensions::load(&p.0, 16).unwrap();
        let stride = step_a_embed_stride(d.width) as usize;
        p.write("embed_head.f16", vec![0u8; 2 * d.vocab * d.width]);
        p.write("norms.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.norm_count()]));
        p.write("rotary.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.0f32; d.rotary_rows * d.head_dim]));
        p.write("head_scale.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.width]));
        p.write("mega_o_scales.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.5f32; d.layers * d.query_width()]));

        let embed_wt = vec![0u8; stride];
        let stage_wt = vec![0u8; 4 * d.query_width()];
        p.write("embed_table.bin", vec![0u8; d.vocab * stride]);
        write_dxnn(&p.0.join("embed.dxnn"), 1, 64, d.width, &embed_wt, 960);
        write_dxnn(&p.0.join("l00_norm_qkv.dxnn"), 1, d.width, d.qkv_width(), b"q", 960);
        write_dxnn(&p.0.join("stage_att.dxnn"), 1, d.query_width(), d.query_width(), &stage_wt, 960);
        write_dxnn(&p.0.join("l00_mega.dxnn"), 1, d.query_width() + d.width, d.qkv_width() + d.width, b"m0", 960);
        write_dxnn(&p.0.join("l01_mega.dxnn"), 1, d.query_width() + d.width, d.width, b"m1", 960);
        write_dxnn(&p.0.join("head00.dxnn"), 1, d.width, d.shard, b"h0", 960);
        write_dxnn(&p.0.join("head01.dxnn"), 1, d.width, d.shard, b"h1", 960);
        write_dxnn(&p.0.join("head00_argmax.dxnn"), 1, d.width, STEP_A_ARGMAX_CHANNELS, b"a0", 960);
        write_dxnn(&p.0.join("head01_argmax.dxnn"), 1, d.width, STEP_A_ARGMAX_CHANNELS, b"a1", 960);
        write_dxnn(&p.0.join("head_norm.dxnn"), 1, d.width, d.width, b"hn", 960);
        write_dxnn(&p.0.join("argmax_reduce.dxnn"), 1, 128, STEP_A_ARGMAX_CHANNELS, b"ar", 960);

        // Greedy plan skips head00/head01.dxnn when load_logits_head == false (saves RAM on Phi-4-mini).
        let greedy_plan = Decoder::plan_step_a_with_logits(&p.0, &p.0, 16, Submission::Fast, false).unwrap();
        assert_eq!(greedy_plan.mode, StepAMode::Mega);
        assert!(!greedy_plan.has_logits_head);
        assert!(greedy_plan.has_stage_scale);
        assert!(greedy_plan.has_head_norm);
        assert!(greedy_plan.has_argmax_reduce);
        assert_eq!(greedy_plan.graphs, 9); // 2 mega + embed + l00_norm_qkv + stage_att + 2 argmax + head_norm + argmax_reduce

        let (card, _guard) = MockCard::install(32 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(5);
            c.eval = Some(Box::new(|slot, _inp, out| {
                // Graph slots: 0=l00_mega, 1=l01_mega, 2=embed, 3=l00_norm_qkv, 4=stage_att,
                //              5=head00_argmax, 6=head01_argmax, 7=head_norm, 8=argmax_reduce.
                if slot == 8 && out.len() == 4 * STEP_A_ARGMAX_CHANNELS {
                    out.fill(0);
                    out[0..4].copy_from_slice(&4.25f32.to_le_bytes());
                    out[STEP_A_ARGMAX_IDX_LANE * 4..STEP_A_ARGMAX_IDX_LANE * 4 + 4]
                        .copy_from_slice(&1.0f32.to_le_bytes());
                    out[STEP_A_ARGMAX_LOCAL_IDX_LANE * 4..STEP_A_ARGMAX_LOCAL_IDX_LANE * 4 + 4]
                        .copy_from_slice(&19.0f32.to_le_bytes());
                }
            }));
        }
        let dev = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let mut dec = Decoder::with_step_a_with_logits(&p.0, &p.0, 16, false, dev, false).unwrap();
        assert!(dec.mega_o_scales.is_empty(), "mega_o_scales must stay on NPU, not host");
        let mut timing = Timing::default();
        let tok = dec.forward_argmax(2, 0, &mut timing).unwrap();
        assert_eq!(tok, 64 + 19);
        // 4 arena calls on layer 0 + 1 arena stage_att on layer 1 + l01_mega(1) + head_norm(7) + head00(5) + head01(6) + argmax_reduce(8).
        let arena_slot = dx_uapi::FAST_MAX_PLANS - 1;
        assert_eq!(
            card.lock().unwrap().executed_slots,
            vec![arena_slot, arena_slot, arena_slot, arena_slot, arena_slot, 1, 7, 5, 6, 8]
        );
    }

    #[test]
    fn step_a_layers_mode_runs_hybrid_shortconv_with_npu_norms_and_residuals() {
        use dx_rt_test::MockCard;

        let p = TestPack::new("step-a-layers-hybrid");
        // 2 layers (layer 0 = ShortConv with filter=3 like LFM2.5, layer 1 = Attention), D=64, F=128, V=100, shard=64.
        p.write("dims.txt", "2 64 128 1 1 64 100 64 16 0 1e-05 1 1");
        p.write("zoo.txt", "3 1 0");
        let d = Dimensions::load(&p.0, 16).unwrap();
        assert_eq!(d.conv_layers(), 1);
        let stride = step_a_embed_stride(d.width) as usize;
        let w_bytes = 4 * d.width;
        p.write("embed_head.f16", vec![0u8; 2 * d.vocab * d.width]);
        p.write("norms.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.norm_count()]));
        p.write("balanced.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.scale_count(true)]));
        p.write("rotary.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.0f32; d.rotary_rows * d.head_dim]));
        p.write("short_conv.f32", bytemuck::cast_slice::<f32, u8>(&vec![0.25f32; d.width * d.filter]));
        p.write("head_scale.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; d.width]));

        // Existing body graphs (unchanged, not rebuilt): l00_shortconv, l00_ffn2, l01_qkv, l01_o, l01_ffn2.
        write_dxnn(&p.0.join("l00_shortconv.dxnn"), 1, 2 * d.width, 2 * d.width, b"sc", 960);
        write_dxnn(&p.0.join("l00_ffn2.dxnn"), 1, d.width, d.width, b"f0", 960);
        write_dxnn(&p.0.join("l01_qkv.dxnn"), 1, d.width, d.qkv_width(), b"q1", 960);
        write_dxnn(&p.0.join("l01_o.dxnn"), 1, d.query_width(), d.width, b"o1", 960);
        write_dxnn(&p.0.join("l01_ffn2.dxnn"), 1, d.width, d.width, b"f1", 960);

        // Added Step-A graphs & tables.
        let embed_wt = vec![0u8; stride];
        let norm_wt = vec![0u8; w_bytes];
        p.write("embed_table.bin", vec![0u8; d.vocab * stride]);
        p.write("rmsnorm_table.bin", vec![0u8; (2 * d.layers + 1) * w_bytes]);
        write_dxnn(&p.0.join("embed.dxnn"), 1, 64, d.width, &embed_wt, 960);
        write_dxnn(&p.0.join("rmsnorm.dxnn"), 1, d.width, d.width, &norm_wt, 960);
        write_dxnn(&p.0.join("add_rmsnorm.dxnn"), 1, 2 * d.width, 2 * d.width, &norm_wt, 960);
        write_dxnn(&p.0.join("head00_argmax.dxnn"), 1, d.width, STEP_A_ARGMAX_CHANNELS, b"a0", 960);
        write_dxnn(&p.0.join("head01_argmax.dxnn"), 1, d.width, STEP_A_ARGMAX_CHANNELS, b"a1", 960);
        write_dxnn(&p.0.join("head_norm.dxnn"), 1, d.width, d.width, b"hn", 960);
        write_dxnn(&p.0.join("argmax_reduce.dxnn"), 1, 128, STEP_A_ARGMAX_CHANNELS, b"ar", 960);

        let plan = Decoder::plan_step_a_with_logits(&p.0, &p.0, 16, Submission::Fast, false).unwrap();
        assert_eq!(plan.mode, StepAMode::Layers);
        assert!(plan.has_head_norm);
        assert!(plan.has_argmax_reduce);
        assert!(!plan.has_logits_head);
        assert_eq!(plan.graphs, 12); // 5 body + embed + rmsnorm + add_rmsnorm + 2 head_argmax + head_norm + argmax_reduce

        let (card, _guard) = MockCard::install(32 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(5);
            c.eval = Some(Box::new(|slot, _inp, out| {
                // Slot 11 = argmax_reduce: pick shard 0, local_idx 42.
                if slot == 11 && out.len() == 4 * STEP_A_ARGMAX_CHANNELS {
                    out.fill(0);
                    out[0..4].copy_from_slice(&2.0f32.to_le_bytes());
                    out[STEP_A_ARGMAX_IDX_LANE * 4..STEP_A_ARGMAX_IDX_LANE * 4 + 4]
                        .copy_from_slice(&0.0f32.to_le_bytes());
                    out[STEP_A_ARGMAX_LOCAL_IDX_LANE * 4..STEP_A_ARGMAX_LOCAL_IDX_LANE * 4 + 4]
                        .copy_from_slice(&42.0f32.to_le_bytes());
                }
            }));
        }
        let dev = DeviceOptions { submission: Submission::Fast, spin_us: 0, verify_shared_weights: false };
        let mut dec = Decoder::with_step_a_with_logits(&p.0, &p.0, 16, false, dev, false).unwrap();
        let mut timing = Timing::default();
        let tok = dec.forward_argmax(5, 0, &mut timing).unwrap();
        assert_eq!(tok, 42);
        // Expected slots: embed(arena), rmsnorm(arena), l00_shortconv(0), add_rmsnorm(arena), l00_ffn2(1),
        // add_rmsnorm(arena), l01_qkv(2), l01_o(3), add_rmsnorm(arena), l01_ffn2(4), add_rmsnorm(arena),
        // head_norm(10), head00_argmax(8), head01_argmax(9), argmax_reduce(11).
        let a = dx_uapi::FAST_MAX_PLANS - 1;
        assert_eq!(card.lock().unwrap().executed_slots, vec![a, a, 0, a, 1, a, 2, 3, a, 4, a, 10, 8, 9, 11]);
    }
}
