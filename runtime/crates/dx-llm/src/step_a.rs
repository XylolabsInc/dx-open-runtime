// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Shared Step-A NPU runtime engine for `dx_open_vlm` (Qwen3-VL-2B, Qwen3.5, Nemotron-3-Nano,
//! Gemma 4) and `dx_open_llm --lfm3`.
//!
//! Moves all Step-A host compute onto DX-M1 while keeping attention, Mamba-2, and Gated DeltaNet
//! recurrence unchanged:
//! - Token embedding lookup (`step_a_embed.dxnn` + `embed_table.bin`, 2-plane INT8+scale via
//!   `Session::arena_call` `WEIGHT` rebind; streams per token via `ArenaBinding::input_bytes`
//!   if the table exceeds the 3.5 GiB residency budget).
//! - Bit-equal multimodal vision splice (`step_a_vision_splice.dxnn`: pure-DMA `INPUT -> SRAM
//!   -> OUTPUT` with zero FP24 ALU rounding).
//! - RMSNorm and residual additions (`step_a_rmsnorm.dxnn`, `step_a_residual_add.dxnn`,
//!   `step_a_residual_rmsnorm.dxnn`, `step_a_rmsnorm_residual.dxnn`,
//!   `step_a_rmsnorm_residual_scaled.dxnn`) with per-layer gammas rebound from `norm_table.bin`
//!   inside the device arena.
//! - Gemma 4 per-layer embeddings (`step_a_ple_embed.dxnn` + `ple_table.bin` +
//!   `step_a_ple_combine.dxnn`).
//! - On-device final RMSNorm + `head_in_s` + `absmax` normalization (`step_a_final_norm_head.dxnn`
//!   or `step_a_head_absmax.dxnn`), sharded LM head argmax (`headXX_argmax.dxnn`), and 64-wide
//!   cross-shard argmax reduction (`step_a_argmax_reduce.dxnn`) with strict lowest-index
//!   tie-breaking and zero host floating-point comparison.

use crate::{Error, Result, Timing, ms};
use dx_rt::{Arena, ArenaBinding, ArenaCall, Model, Session};
use dx_uapi::PAGE;
use serde_json::Value;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Lane holding the shard maximum value in the `[1, 64]` FP32 argmax output.
pub const ARGMAX_VAL_LANE: usize = 0;
/// Lane holding the exact FP24 integer argmax index in the `[1, 64]` FP32 argmax output.
pub const ARGMAX_IDX_LANE: usize = 16;
/// Output channels of every argmax graph (`64` FP32 = `256` bytes).
pub const ARGMAX_CHANNELS: usize = 64;
/// Input bytes of `step_a_stage64.dxnn` (`[1, 64]` FP32 = `256` bytes).
const STAGE64_IN_BYTES: u32 = 256;

fn align_up(v: u64, m: u64) -> Result<u64> {
    v.div_ceil(m).checked_mul(m).ok_or_else(|| Error::runtime("step_a alignment overflow"))
}

/// Which per-layer norm gamma slot to rebind from `norm_table.bin`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormSlot {
    In,
    Post,
    PostOp,
    PreFfn,
    PostFfn,
    PostPleScaled,
}

/// Per-layer byte offsets inside `norm_table.bin`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerNormOffsets {
    pub in_norm: Option<u64>,
    pub post_norm: Option<u64>,
    pub post_op_norm: Option<u64>,
    pub pre_ffn_norm: Option<u64>,
    pub post_ffn_norm: Option<u64>,
    pub post_ple_scaled: Option<u64>,
}

impl LayerNormOffsets {
    pub fn get(self, slot: NormSlot) -> Option<u64> {
        match slot {
            NormSlot::In => self.in_norm,
            NormSlot::Post => self.post_norm,
            NormSlot::PostOp => self.post_op_norm,
            NormSlot::PreFfn => self.pre_ffn_norm,
            NormSlot::PostFfn => self.post_ffn_norm,
            NormSlot::PostPleScaled => self.post_ple_scaled,
        }
    }
}

/// Gemma 4 per-layer embedding manifest section.
#[derive(Clone, Debug)]
pub struct PleManifest {
    pub dim: usize,
    pub embed_graph: PathBuf,
    pub table: PathBuf,
    pub stride: u64,
    pub combine_graph: PathBuf,
    pub stage_graph: PathBuf,
}

/// One LM head argmax shard entry from `step_a_manifest.json`.
#[derive(Clone, Debug)]
pub struct HeadArgmaxEntry {
    pub graph: PathBuf,
    pub rows: usize,
}

/// Parsed and validated `step_a_manifest.json`.
#[derive(Clone, Debug)]
pub struct StepAManifest {
    pub dir: PathBuf,
    pub kind: String,
    pub width: usize,
    pub vocab: usize,
    pub layers: usize,
    pub eps: f32,
    pub embed_graph: PathBuf,
    pub embed_table: PathBuf,
    pub embed_stride: u64,
    pub stage64_graph: PathBuf,
    pub vision_splice_graph: Option<PathBuf>,
    pub rmsnorm_graph: PathBuf,
    pub residual_add_graph: PathBuf,
    pub residual_rmsnorm_graph: Option<PathBuf>,
    pub rmsnorm_residual_graph: Option<PathBuf>,
    pub rmsnorm_residual_scaled_graph: Option<PathBuf>,
    pub ple: Option<PleManifest>,
    pub final_norm_head_graph: PathBuf,
    pub head_absmax_graph: Option<PathBuf>,
    pub argmax_reduce_graph: PathBuf,
    pub head_argmax_graphs: Vec<HeadArgmaxEntry>,
    pub norm_table: PathBuf,
    pub norm_table_bytes: u64,
    pub embed_table_bytes: u64,
    pub ple_table_bytes: u64,
    pub final_norm_offset: u64,
    pub layer_norms: Vec<LayerNormOffsets>,
}

fn json_u64(v: &Value, key: &str) -> Result<u64> {
    v.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| Error::runtime(format!("step_a_manifest.json: missing or invalid integer '{key}'")))
}

fn json_opt_u64(v: &Value, key: &str) -> Result<Option<u64>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => val
            .as_u64()
            .map(Some)
            .ok_or_else(|| Error::runtime(format!("step_a_manifest.json: invalid integer '{key}'"))),
    }
}

fn json_str<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::runtime(format!("step_a_manifest.json: missing string '{key}'")))
}

fn json_opt_path(dir: &Path, v: &Value, key: &str) -> Result<Option<PathBuf>> {
    match v.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(val) => {
            let s = val
                .as_str()
                .ok_or_else(|| Error::runtime(format!("step_a_manifest.json: invalid path '{key}'")))?;
            Ok(Some(dir.join(s)))
        }
    }
}

fn file_len(path: &Path) -> Result<u64> {
    std::fs::metadata(path)
        .map_err(|e| Error::system(&format!("stat {}", path.display()), &e))
        .map(|m| m.len())
}

impl StepAManifest {
    /// Load and validate `<dir>/step_a_manifest.json`.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("step_a_manifest.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| Error::runtime(format!("parse {}: {e}", path.display())))?;

        let version = json_u64(&root, "version")?;
        if version != 1 {
            return Err(Error::runtime(format!("unsupported step_a_manifest version {version}")));
        }
        let kind = json_str(&root, "kind")?.to_owned();
        let width = json_u64(&root, "width")? as usize;
        let vocab = json_u64(&root, "vocab")? as usize;
        let layers = json_u64(&root, "layers")? as usize;
        let eps = root
            .get("eps")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| Error::runtime("step_a_manifest.json: invalid eps"))?;
        if width == 0 || !width.is_multiple_of(64) || vocab == 0 || layers == 0 {
            return Err(Error::runtime("step_a_manifest.json: invalid dimensions"));
        }

        let embed_stride = json_u64(&root, "embed_stride")?;
        let expected_stride = (2 * width + 64) as u64;
        if embed_stride != expected_stride {
            return Err(Error::runtime(format!(
                "step_a_manifest.json: embed_stride {embed_stride} != {expected_stride}"
            )));
        }

        let embed_graph = dir.join(json_str(&root, "embed_graph")?);
        let embed_table = dir.join(json_str(&root, "embed_table")?);
        let embed_table_bytes = file_len(&embed_table)?;
        let expected_embed_bytes = (vocab as u64)
            .checked_mul(embed_stride)
            .ok_or_else(|| Error::runtime("embed_table size overflow"))?;
        if embed_table_bytes != expected_embed_bytes {
            return Err(Error::runtime(format!(
                "{} has {embed_table_bytes} B, expected {expected_embed_bytes} B",
                embed_table.display()
            )));
        }

        let stage64_graph = match json_opt_path(dir, &root, "stage64_graph")? {
            Some(p) => p,
            None => dir.join("step_a_stage64.dxnn"),
        };
        let vision_splice_graph = json_opt_path(dir, &root, "vision_splice_graph")?;
        let rmsnorm_graph = dir.join(json_str(&root, "rmsnorm_graph")?);
        let residual_add_graph = dir.join(json_str(&root, "residual_add_graph")?);
        let residual_rmsnorm_graph = json_opt_path(dir, &root, "residual_rmsnorm_graph")?;
        let rmsnorm_residual_graph = json_opt_path(dir, &root, "rmsnorm_residual_graph")?;
        let rmsnorm_residual_scaled_graph = json_opt_path(dir, &root, "rmsnorm_residual_scaled_graph")?;
        let final_norm_head_graph = dir.join(json_str(&root, "final_norm_head_graph")?);
        let head_absmax_graph = json_opt_path(dir, &root, "head_absmax_graph")?;
        let argmax_reduce_graph = dir.join(json_str(&root, "argmax_reduce_graph")?);

        let (ple, ple_table_bytes) = match root.get("ple") {
            None | Some(Value::Null) => (None, 0u64),
            Some(pv) => {
                let dim = json_u64(pv, "dim")? as usize;
                let stride = json_u64(pv, "stride")?;
                if dim == 0 || !dim.is_multiple_of(64) || stride != (2 * dim + 64) as u64 {
                    return Err(Error::runtime("step_a_manifest.json: invalid ple dim/stride"));
                }
                let table = dir.join(json_str(pv, "table")?);
                let bytes = file_len(&table)?;
                let want = (vocab as u64)
                    .checked_mul(layers as u64)
                    .and_then(|n| n.checked_mul(stride))
                    .ok_or_else(|| Error::runtime("ple_table size overflow"))?;
                if bytes != want {
                    return Err(Error::runtime(format!(
                        "{} has {bytes} B, expected {want} B",
                        table.display()
                    )));
                }
                let pm = PleManifest {
                    dim,
                    embed_graph: dir.join(json_str(pv, "embed_graph")?),
                    table,
                    stride,
                    combine_graph: dir.join(json_str(pv, "combine_graph")?),
                    stage_graph: dir.join(json_str(pv, "stage_graph")?),
                };
                (Some(pm), bytes)
            }
        };

        let head_arr = root
            .get("head_argmax_graphs")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::runtime("step_a_manifest.json: missing head_argmax_graphs"))?;
        if head_arr.is_empty() || head_arr.len() > ARGMAX_CHANNELS {
            return Err(Error::runtime(format!(
                "step_a_manifest.json: head_argmax_graphs count {} must be in 1..={ARGMAX_CHANNELS}",
                head_arr.len()
            )));
        }
        let mut head_argmax_graphs = Vec::with_capacity(head_arr.len());
        let mut covered = 0usize;
        for entry in head_arr {
            let graph = dir.join(json_str(entry, "graph")?);
            let rows = json_u64(entry, "rows")? as usize;
            if rows == 0 {
                return Err(Error::runtime("step_a_manifest.json: empty head_argmax shard"));
            }
            covered = covered.checked_add(rows).ok_or_else(|| Error::runtime("head_argmax rows overflow"))?;
            head_argmax_graphs.push(HeadArgmaxEntry { graph, rows });
        }
        if covered != vocab {
            return Err(Error::runtime(format!(
                "step_a_manifest.json: head_argmax_graphs cover {covered} rows, expected vocab {vocab}"
            )));
        }

        let norm_table = dir.join(json_str(&root, "norm_table")?);
        let norm_table_bytes = file_len(&norm_table)?;
        if norm_table_bytes == 0 || !norm_table_bytes.is_multiple_of(64) {
            return Err(Error::runtime(format!("{} must be non-empty and 64-byte aligned", norm_table.display())));
        }

        let norm_offs = root
            .get("norm_offsets")
            .ok_or_else(|| Error::runtime("step_a_manifest.json: missing norm_offsets"))?;
        let row_bytes = (4 * width) as u64;
        let scaled_row_bytes = (4 * width + 64) as u64;
        let check_off = |off: u64, len: u64, name: &str| -> Result<()> {
            if !off.is_multiple_of(64) || off.checked_add(len).is_none_or(|e| e > norm_table_bytes) {
                return Err(Error::runtime(format!(
                    "step_a_manifest.json: norm offset {name}={off} (+{len}) out of norm_table ({norm_table_bytes} B)"
                )));
            }
            Ok(())
        };
        let final_norm_offset = json_u64(norm_offs, "final_norm")?;
        check_off(final_norm_offset, row_bytes, "final_norm")?;

        let layers_arr = norm_offs
            .get("layers")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::runtime("step_a_manifest.json: missing norm_offsets.layers"))?;
        if layers_arr.len() != layers {
            return Err(Error::runtime(format!(
                "step_a_manifest.json: norm_offsets.layers len {} != layers {layers}",
                layers_arr.len()
            )));
        }
        let mut layer_norms = Vec::with_capacity(layers);
        for (i, lv) in layers_arr.iter().enumerate() {
            let entry = LayerNormOffsets {
                in_norm: json_opt_u64(lv, "in_norm")?,
                post_norm: json_opt_u64(lv, "post_norm")?,
                post_op_norm: json_opt_u64(lv, "post_op_norm")?,
                pre_ffn_norm: json_opt_u64(lv, "pre_ffn_norm")?,
                post_ffn_norm: json_opt_u64(lv, "post_ffn_norm")?,
                post_ple_scaled: json_opt_u64(lv, "post_ple_scaled")?,
            };
            for (opt, len, tag) in [
                (entry.in_norm, row_bytes, "in_norm"),
                (entry.post_norm, row_bytes, "post_norm"),
                (entry.post_op_norm, row_bytes, "post_op_norm"),
                (entry.pre_ffn_norm, row_bytes, "pre_ffn_norm"),
                (entry.post_ffn_norm, row_bytes, "post_ffn_norm"),
                (entry.post_ple_scaled, scaled_row_bytes, "post_ple_scaled"),
            ] {
                if let Some(off) = opt {
                    check_off(off, len, &format!("layers[{i}].{tag}"))?;
                }
            }
            layer_norms.push(entry);
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            kind,
            width,
            vocab,
            layers,
            eps,
            embed_graph,
            embed_table,
            embed_stride,
            stage64_graph,
            vision_splice_graph,
            rmsnorm_graph,
            residual_add_graph,
            residual_rmsnorm_graph,
            rmsnorm_residual_graph,
            rmsnorm_residual_scaled_graph,
            ple,
            final_norm_head_graph,
            head_absmax_graph,
            argmax_reduce_graph,
            head_argmax_graphs,
            norm_table,
            norm_table_bytes,
            embed_table_bytes,
            ple_table_bytes,
            final_norm_offset,
            layer_norms,
        })
    }

    /// Check that the manifest matches the decoder's model kind, dimensions, and layer count.
    pub fn check_model(&self, kind: &str, width: usize, vocab: usize, layers: usize) -> Result<()> {
        if self.kind != kind || self.width != width || self.vocab != vocab || self.layers != layers {
            return Err(Error::runtime(format!(
                "step_a manifest mismatch: manifest=({}, D={}, V={}, L={}) != model=({kind}, D={width}, V={vocab}, L={layers})",
                self.kind, self.width, self.vocab, self.layers
            )));
        }
        Ok(())
    }

    /// Append all Step-A graphs to a session's graph path list and return their session indices.
    pub fn append_graphs(&self, paths: &mut Vec<PathBuf>) -> StepAGraphIds {
        let mut push = |p: &Path| {
            let id = paths.len();
            paths.push(p.to_path_buf());
            id
        };
        let embed = push(&self.embed_graph);
        let stage64 = push(&self.stage64_graph);
        let vision_splice = self.vision_splice_graph.as_deref().map(&mut push);
        let rmsnorm = push(&self.rmsnorm_graph);
        let residual_add = push(&self.residual_add_graph);
        let residual_rmsnorm = self.residual_rmsnorm_graph.as_deref().map(&mut push);
        let rmsnorm_residual = self.rmsnorm_residual_graph.as_deref().map(&mut push);
        let rmsnorm_residual_scaled = self.rmsnorm_residual_scaled_graph.as_deref().map(&mut push);
        let (ple_embed, ple_combine, ple_stage) = if let Some(ple) = &self.ple {
            let pe = push(&ple.embed_graph);
            let pc = push(&ple.combine_graph);
            let ps = if ple.stage_graph == self.stage64_graph { stage64 } else { push(&ple.stage_graph) };
            (Some(pe), Some(pc), Some(ps))
        } else {
            (None, None, None)
        };
        let final_norm_head = push(&self.final_norm_head_graph);
        let head_absmax = self.head_absmax_graph.as_deref().map(&mut push);
        let argmax_reduce = push(&self.argmax_reduce_graph);
        let head_argmax = self.head_argmax_graphs.iter().map(|e| push(&e.graph)).collect();
        StepAGraphIds {
            embed,
            stage64,
            vision_splice,
            rmsnorm,
            residual_add,
            residual_rmsnorm,
            rmsnorm_residual,
            rmsnorm_residual_scaled,
            ple_embed,
            ple_combine,
            ple_stage,
            final_norm_head,
            head_absmax,
            argmax_reduce,
            head_argmax,
        }
    }
}

/// Session graph indices of every Step-A graph.
#[derive(Clone, Debug)]
pub struct StepAGraphIds {
    pub embed: usize,
    pub stage64: usize,
    pub vision_splice: Option<usize>,
    pub rmsnorm: usize,
    pub residual_add: usize,
    pub residual_rmsnorm: Option<usize>,
    pub rmsnorm_residual: Option<usize>,
    pub rmsnorm_residual_scaled: Option<usize>,
    pub ple_embed: Option<usize>,
    pub ple_combine: Option<usize>,
    pub ple_stage: Option<usize>,
    pub final_norm_head: usize,
    pub head_absmax: Option<usize>,
    pub argmax_reduce: usize,
    pub head_argmax: Vec<usize>,
}

impl StepAGraphIds {
    fn all(&self) -> Vec<usize> {
        let mut out = vec![self.embed, self.stage64, self.rmsnorm, self.residual_add, self.final_norm_head, self.argmax_reduce];
        for opt in [
            self.vision_splice,
            self.residual_rmsnorm,
            self.rmsnorm_residual,
            self.rmsnorm_residual_scaled,
            self.ple_embed,
            self.ple_combine,
            self.ple_stage,
            self.head_absmax,
        ] {
            if let Some(id) = opt {
                out.push(id);
            }
        }
        out.extend_from_slice(&self.head_argmax);
        out
    }
}

/// Device arena layout built for Step A.
#[derive(Clone, Debug)]
pub struct StepAArenaLayout {
    pub scratch_off: u64,
    pub norm_table_off: u64,
    pub embed_table_off: Option<u64>,
    pub embed_stage_off: Option<u64>,
    pub ple_table_off: Option<u64>,
    pub ple_stage_off: Option<u64>,
    pub arena_bytes: u64,
}

/// Build the device [`Arena`] for Step A, automatically falling back to per-token DMA staging
/// (`ArenaBinding::input_bytes`) for `embed_table.bin` or Gemma 4's `ple_table.bin` when placing
/// the full table resident would exceed `arena_budget_bytes`.
pub fn build_arena(
    manifest: &StepAManifest,
    ids: &StepAGraphIds,
    models: &[Model],
    arena_budget_bytes: u64,
) -> Result<(Arena, StepAArenaLayout)> {
    let mut max_extent = 0u64;
    for id in ids.all() {
        let m = models.get(id).ok_or_else(|| Error::runtime("step_a graph index out of session models"))?;
        let extent = u64::from(m.input_bytes) + u64::from(m.output_arena);
        max_extent = max_extent.max(extent);
    }
    let scratch_off = 0u64;
    let mut cursor = align_up(max_extent.max(64), 64)?;

    let norm_table_off = cursor;
    cursor = align_up(cursor + manifest.norm_table_bytes, 64)?;

    let mut files = vec![(norm_table_off, manifest.norm_table.clone())];

    // Check if embed_table.bin fits inside the remaining device DRAM budget (leaving room for PLE staging).
    let stage_m = models
        .get(ids.stage64)
        .ok_or_else(|| Error::runtime("missing step_a stage64 model"))?;
    let ple_stage_need = manifest.ple.as_ref().map_or(0u64, |ple| {
        u64::from(STAGE64_IN_BYTES) + (manifest.layers as u64) * ple.stride + u64::from(stage_m.output_arena)
    });
    let embed_stage_need = u64::from(STAGE64_IN_BYTES) + manifest.embed_stride + u64::from(stage_m.output_arena);

    let (embed_table_off, embed_stage_off) =
        if align_up(cursor + manifest.embed_table_bytes + ple_stage_need, PAGE)? <= arena_budget_bytes
            && align_up(cursor + manifest.embed_table_bytes + ple_stage_need, PAGE)? <= u64::from(u32::MAX)
        {
            let off = cursor;
            files.push((off, manifest.embed_table.clone()));
            cursor = align_up(cursor + manifest.embed_table_bytes, 64)?;
            (Some(off), None)
        } else {
            let off = cursor;
            cursor = align_up(cursor + embed_stage_need, 64)?;
            (None, Some(off))
        };

    let (ple_table_off, ple_stage_off) = if let Some(ple) = &manifest.ple {
        if align_up(cursor + manifest.ple_table_bytes, PAGE)? <= arena_budget_bytes
            && align_up(cursor + manifest.ple_table_bytes, PAGE)? <= u64::from(u32::MAX)
        {
            let off = cursor;
            files.push((off, ple.table.clone()));
            cursor = align_up(cursor + manifest.ple_table_bytes, 64)?;
            (Some(off), None)
        } else {
            let off = cursor;
            cursor = align_up(cursor + ple_stage_need, 64)?;
            (None, Some(off))
        }
    } else {
        (None, None)
    };

    let arena_bytes = align_up(cursor, PAGE)?;
    if arena_bytes > u64::from(u32::MAX) {
        return Err(Error::runtime(format!("step_a arena ({arena_bytes} B) exceeds 4 GiB limit")));
    }
    let arena = Arena { bytes: arena_bytes, tables: Vec::new(), files };
    let layout = StepAArenaLayout {
        scratch_off,
        norm_table_off,
        embed_table_off,
        embed_stage_off,
        ple_table_off,
        ple_stage_off,
        arena_bytes,
    };
    Ok((arena, layout))
}

/// Live Step-A executor attached to a `Projector` or `Lfm3` decoder.
#[derive(Debug)]
pub struct StepARuntime {
    pub manifest: StepAManifest,
    pub ids: StepAGraphIds,
    pub layout: StepAArenaLayout,
    embed_file: Option<File>,
    ple_file: Option<File>,
    shard_offsets: Vec<usize>,
    pair_in: Vec<f32>,
    pair_out: Vec<f32>,
    head_in: Vec<f32>,
    ple_emb: Vec<f32>,
    ple_pair: Vec<f32>,
    stage_buf: Vec<u8>,
    argmax_out: [f32; ARGMAX_CHANNELS],
    reduce_in: [u8; ARGMAX_CHANNELS * 4],
    local_idxs: Vec<usize>,
}

impl StepARuntime {
    pub fn new(manifest: StepAManifest, ids: StepAGraphIds, layout: StepAArenaLayout) -> Result<Self> {
        let embed_file = if layout.embed_table_off.is_none() {
            Some(
                File::open(&manifest.embed_table)
                    .map_err(|e| Error::system(&format!("open {}", manifest.embed_table.display()), &e))?,
            )
        } else {
            None
        };
        let ple_file = if layout.ple_table_off.is_none()
            && let Some(ple) = &manifest.ple
        {
            Some(File::open(&ple.table).map_err(|e| Error::system(&format!("open {}", ple.table.display()), &e))?)
        } else {
            None
        };
        let mut shard_offsets = Vec::with_capacity(manifest.head_argmax_graphs.len());
        let mut off = 0usize;
        for entry in &manifest.head_argmax_graphs {
            shard_offsets.push(off);
            off += entry.rows;
        }
        let d = manifest.width;
        let ple_dim = manifest.ple.as_ref().map_or(0, |p| p.dim);
        let max_stage = manifest
            .embed_stride
            .max(manifest.ple.as_ref().map_or(0, |p| (manifest.layers as u64) * p.stride))
            as usize
            + STAGE64_IN_BYTES as usize;
        let shards = manifest.head_argmax_graphs.len();
        Ok(Self {
            manifest,
            ids,
            layout,
            embed_file,
            ple_file,
            shard_offsets,
            pair_in: vec![0.0f32; 2 * d],
            pair_out: vec![0.0f32; 2 * d],
            head_in: vec![0.0f32; d],
            ple_emb: vec![0.0f32; ple_dim],
            ple_pair: vec![0.0f32; 2 * ple_dim],
            stage_buf: vec![0u8; max_stage],
            argmax_out: [0.0f32; ARGMAX_CHANNELS],
            reduce_in: [0u8; ARGMAX_CHANNELS * 4],
            local_idxs: vec![0usize; shards],
        })
    }

    fn stage_raw_bytes(
        session: &mut Session,
        stage_graph: usize,
        stage_off: u64,
        buf: &[u8],
        t: &mut Timing,
    ) -> Result<()> {
        let start = Instant::now();
        let binding = ArenaBinding {
            cmds: None,
            weight_bytes: None,
            input_bytes: Some(
                u32::try_from(buf.len()).map_err(|_| Error::invalid("step_a stage upload exceeds u32"))?,
            ),
        };
        let us = session.arena_call_bound(
            ArenaCall { graph: stage_graph, input: stage_off, row: None },
            binding,
            Some(buf),
            None,
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// NPU token embedding lookup (`step_a_embed.dxnn` + `embed_table.bin`, zero host compute).
    pub fn embed_token(
        &mut self,
        session: &mut Session,
        token: usize,
        dst: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        if token >= self.manifest.vocab || dst.len() != self.manifest.width {
            return Err(Error::range("step_a embed token or width out of range"));
        }
        let stride = self.manifest.embed_stride;
        let row_off = if let Some(base) = self.layout.embed_table_off {
            base + (token as u64) * stride
        } else {
            let file = self.embed_file.as_ref().expect("streaming embed file");
            let stage_off = self.layout.embed_stage_off.expect("embed stage slot");
            let hdr = STAGE64_IN_BYTES as usize;
            let total = hdr + stride as usize;
            self.stage_buf[..hdr].fill(0);
            file.read_exact_at(&mut self.stage_buf[hdr..total], (token as u64) * stride)
                .map_err(|e| Error::system("read embed_table.bin row", &e))?;
            Self::stage_raw_bytes(session, self.ids.stage64, stage_off, &self.stage_buf[..total], t)?;
            stage_off + u64::from(STAGE64_IN_BYTES)
        };
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall { graph: self.ids.embed, input: self.layout.scratch_off, row: Some(row_off) },
            None,
            Some(bytemuck::cast_slice_mut(dst)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// Bit-equal multimodal vision embedding splice (`step_a_vision_splice.dxnn`: pure-DMA copy).
    pub fn vision_splice(
        &mut self,
        session: &mut Session,
        embed: &[f32],
        dst: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        if embed.len() != self.manifest.width || dst.len() != self.manifest.width {
            return Err(Error::invalid("step_a vision_splice width mismatch"));
        }
        let graph = self
            .ids
            .vision_splice
            .ok_or_else(|| Error::runtime("step_a pack does not include vision_splice graph"))?;
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall { graph, input: self.layout.scratch_off, row: None },
            Some(bytemuck::cast_slice(embed)),
            Some(bytemuck::cast_slice_mut(dst)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// NPU standalone RMSNorm with `WEIGHT` rebound to `norm_table.bin + gamma_off`.
    pub fn rmsnorm_at(
        &mut self,
        session: &mut Session,
        gamma_off: u64,
        x: &[f32],
        out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall {
                graph: self.ids.rmsnorm,
                input: self.layout.scratch_off,
                row: Some(self.layout.norm_table_off + gamma_off),
            },
            Some(bytemuck::cast_slice(x)),
            Some(bytemuck::cast_slice_mut(out)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// NPU per-layer RMSNorm for `(layer, slot)`.
    pub fn layer_rmsnorm(
        &mut self,
        session: &mut Session,
        layer: usize,
        slot: NormSlot,
        x: &[f32],
        out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let off = self
            .manifest
            .layer_norms
            .get(layer)
            .and_then(|l| l.get(slot))
            .ok_or_else(|| Error::runtime(format!("step_a missing norm offset for layer {layer} {slot:?}")))?;
        self.rmsnorm_at(session, off, x, out, t)
    }

    /// NPU final RMSNorm (used when full logits are requested alongside Step A).
    pub fn final_rmsnorm(&mut self, session: &mut Session, x: &[f32], out: &mut [f32], t: &mut Timing) -> Result<()> {
        let off = self.manifest.final_norm_offset;
        self.rmsnorm_at(session, off, x, out, t)
    }

    /// NPU residual addition `out = a + b` (also used for DeepStack residual injection).
    pub fn residual_add(
        &mut self,
        session: &mut Session,
        a: &[f32],
        b: &[f32],
        out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let d = self.manifest.width;
        self.pair_in[..d].copy_from_slice(a);
        self.pair_in[d..2 * d].copy_from_slice(b);
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall { graph: self.ids.residual_add, input: self.layout.scratch_off, row: None },
            Some(bytemuck::cast_slice(&self.pair_in)),
            Some(bytemuck::cast_slice_mut(out)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// In-place NPU residual addition `h = h + delta`.
    pub fn residual_add_in_place(
        &mut self,
        session: &mut Session,
        h: &mut [f32],
        delta: &[f32],
        t: &mut Timing,
    ) -> Result<()> {
        let d = self.manifest.width;
        self.pair_in[..d].copy_from_slice(h);
        self.pair_in[d..2 * d].copy_from_slice(delta);
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall { graph: self.ids.residual_add, input: self.layout.scratch_off, row: None },
            Some(bytemuck::cast_slice(&self.pair_in)),
            Some(bytemuck::cast_slice_mut(h)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// Fused NPU residual add + RMSNorm: `h = h + proj`, `normed_out = rmsnorm(h, gamma, eps)`.
    #[allow(clippy::too_many_arguments)]
    pub fn residual_rmsnorm(
        &mut self,
        session: &mut Session,
        layer: usize,
        slot: NormSlot,
        h: &mut [f32],
        proj: &[f32],
        normed_out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let graph = self
            .ids
            .residual_rmsnorm
            .ok_or_else(|| Error::runtime("step_a pack does not include residual_rmsnorm graph"))?;
        let off = self
            .manifest
            .layer_norms
            .get(layer)
            .and_then(|l| l.get(slot))
            .ok_or_else(|| Error::runtime(format!("step_a missing norm offset for layer {layer} {slot:?}")))?;
        let d = self.manifest.width;
        self.pair_in[..d].copy_from_slice(h);
        self.pair_in[d..2 * d].copy_from_slice(proj);
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall {
                graph,
                input: self.layout.scratch_off,
                row: Some(self.layout.norm_table_off + off),
            },
            Some(bytemuck::cast_slice(&self.pair_in)),
            Some(bytemuck::cast_slice_mut(&mut self.pair_out)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        normed_out.copy_from_slice(&self.pair_out[..d]);
        h.copy_from_slice(&self.pair_out[d..2 * d]);
        Ok(())
    }

    /// Fused NPU post-projection RMSNorm + residual add: `h = h + rmsnorm(proj, gamma, eps)`.
    pub fn rmsnorm_residual(
        &mut self,
        session: &mut Session,
        layer: usize,
        slot: NormSlot,
        h: &mut [f32],
        proj: &[f32],
        t: &mut Timing,
    ) -> Result<()> {
        let graph = self
            .ids
            .rmsnorm_residual
            .ok_or_else(|| Error::runtime("step_a pack does not include rmsnorm_residual graph"))?;
        let off = self
            .manifest
            .layer_norms
            .get(layer)
            .and_then(|l| l.get(slot))
            .ok_or_else(|| Error::runtime(format!("step_a missing norm offset for layer {layer} {slot:?}")))?;
        let d = self.manifest.width;
        self.pair_in[..d].copy_from_slice(h);
        self.pair_in[d..2 * d].copy_from_slice(proj);
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall {
                graph,
                input: self.layout.scratch_off,
                row: Some(self.layout.norm_table_off + off),
            },
            Some(bytemuck::cast_slice(&self.pair_in)),
            Some(bytemuck::cast_slice_mut(h)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// Fused NPU post-PLE RMSNorm + residual add + layer scalar (Gemma 4):
    /// `h = (h + rmsnorm(proj, post_ple, eps)) * layer_scalar`.
    pub fn rmsnorm_residual_scaled(
        &mut self,
        session: &mut Session,
        layer: usize,
        h: &mut [f32],
        proj: &[f32],
        t: &mut Timing,
    ) -> Result<()> {
        let graph = self
            .ids
            .rmsnorm_residual_scaled
            .ok_or_else(|| Error::runtime("step_a pack does not include rmsnorm_residual_scaled graph"))?;
        let off = self
            .manifest
            .layer_norms
            .get(layer)
            .and_then(|l| l.post_ple_scaled)
            .ok_or_else(|| Error::runtime(format!("step_a missing post_ple_scaled offset for layer {layer}")))?;
        let d = self.manifest.width;
        self.pair_in[..d].copy_from_slice(h);
        self.pair_in[d..2 * d].copy_from_slice(proj);
        let start = Instant::now();
        let us = session.arena_call(
            ArenaCall {
                graph,
                input: self.layout.scratch_off,
                row: Some(self.layout.norm_table_off + off),
            },
            Some(bytemuck::cast_slice(&self.pair_in)),
            Some(bytemuck::cast_slice_mut(h)),
        )?;
        t.device += f64::from(us) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// Gemma 4 per-layer embedding lookup + combine entirely on DX-M1 (zero host compute).
    pub fn gemma4_ple_combine(
        &mut self,
        session: &mut Session,
        ple_token: Option<usize>,
        ctx: &[f32],
        out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let (ple, ple_embed, ple_combine, ple_stage) = match (
            self.manifest.ple.as_ref(),
            self.ids.ple_embed,
            self.ids.ple_combine,
            self.ids.ple_stage,
        ) {
            (Some(p), Some(pe), Some(pc), Some(ps)) => (p, pe, pc, ps),
            _ => return Err(Error::runtime("step_a pack does not include Gemma 4 PLE graphs")),
        };
        let (layers, p, stride) = (self.manifest.layers, ple.dim, ple.stride);
        if ctx.len() != layers * p || out.len() != layers * p {
            return Err(Error::invalid("step_a Gemma 4 PLE buffer length mismatch"));
        }
        let staged_base = if let Some(tok) = ple_token {
            if tok >= self.manifest.vocab {
                return Err(Error::range("step_a PLE token out of range"));
            }
            if let Some(base) = self.layout.ple_table_off {
                Some(base + (tok as u64) * (layers as u64) * stride)
            } else {
                let file = self.ple_file.as_ref().expect("streaming PLE file");
                let stage_off = self.layout.ple_stage_off.expect("PLE stage slot");
                let hdr = STAGE64_IN_BYTES as usize;
                let payload = layers * (stride as usize);
                let total = hdr + payload;
                self.stage_buf[..hdr].fill(0);
                file.read_exact_at(&mut self.stage_buf[hdr..total], (tok as u64) * (payload as u64))
                    .map_err(|e| Error::system("read ple_table.bin token slice", &e))?;
                Self::stage_raw_bytes(session, ple_stage, stage_off, &self.stage_buf[..total], t)?;
                Some(stage_off + u64::from(STAGE64_IN_BYTES))
            }
        } else {
            None
        };

        for l in 0..layers {
            if let Some(base) = staged_base {
                let start = Instant::now();
                let us = session.arena_call(
                    ArenaCall {
                        graph: ple_embed,
                        input: self.layout.scratch_off,
                        row: Some(base + (l as u64) * stride),
                    },
                    None,
                    Some(bytemuck::cast_slice_mut(&mut self.ple_emb)),
                )?;
                t.device += f64::from(us) / 1000.0;
                t.runtime += ms(start);
            } else {
                self.ple_emb.fill(0.0);
            }
            self.ple_pair[..p].copy_from_slice(&ctx[l * p..(l + 1) * p]);
            self.ple_pair[p..2 * p].copy_from_slice(&self.ple_emb);
            let start = Instant::now();
            let us = session.arena_call(
                ArenaCall { graph: ple_combine, input: self.layout.scratch_off, row: None },
                Some(bytemuck::cast_slice(&self.ple_pair)),
                Some(bytemuck::cast_slice_mut(&mut out[l * p..(l + 1) * p])),
            )?;
            t.device += f64::from(us) / 1000.0;
            t.runtime += ms(start);
        }
        Ok(())
    }

    /// On-device final RMSNorm (unless `skip_final_norm`) + `head_in_s` + `absmax` normalization,
    /// sharded `headXX_argmax.dxnn`, and 64-wide cross-shard `step_a_argmax_reduce.dxnn` reduction.
    /// Zero host floating-point arithmetic or comparisons.
    pub fn head_argmax(
        &mut self,
        session: &mut Session,
        hidden: &[f32],
        skip_final_norm: bool,
        t: &mut Timing,
    ) -> Result<usize> {
        let start = Instant::now();
        let dev_before = t.device;

        let prep_graph = if skip_final_norm {
            self.ids
                .head_absmax
                .ok_or_else(|| Error::runtime("step_a pack lacks head_absmax graph for mega/chain mode"))?
        } else {
            self.ids.final_norm_head
        };
        let us = session.arena_call(
            ArenaCall { graph: prep_graph, input: self.layout.scratch_off, row: None },
            Some(bytemuck::cast_slice(hidden)),
            Some(bytemuck::cast_slice_mut(&mut self.head_in)),
        )?;
        t.device += f64::from(us) / 1000.0;

        let shards = self.ids.head_argmax.len();
        for s in 0..shards {
            let graph = self.ids.head_argmax[s];
            let us = session.arena_call(
                ArenaCall { graph, input: self.layout.scratch_off, row: None },
                Some(bytemuck::cast_slice(&self.head_in)),
                Some(bytemuck::cast_slice_mut(&mut self.argmax_out)),
            )?;
            t.device += f64::from(us) / 1000.0;
            // Pure raw-byte copy of shard maximum into reduce_in[s]; no host float comparison.
            let val_bytes = self.argmax_out[ARGMAX_VAL_LANE].to_le_bytes();
            self.reduce_in[s * 4..s * 4 + 4].copy_from_slice(&val_bytes);
            self.local_idxs[s] =
                parse_exact_index(self.argmax_out[ARGMAX_IDX_LANE], self.manifest.head_argmax_graphs[s].rows)?;
        }
        // Pad unused lanes s..64 with raw bytes of shard 0 so lowest-index tie-breaking never picks padding.
        let first_val = [self.reduce_in[0], self.reduce_in[1], self.reduce_in[2], self.reduce_in[3]];
        for lane in shards..ARGMAX_CHANNELS {
            self.reduce_in[lane * 4..lane * 4 + 4].copy_from_slice(&first_val);
        }

        let us = session.arena_call(
            ArenaCall { graph: self.ids.argmax_reduce, input: self.layout.scratch_off, row: None },
            Some(&self.reduce_in),
            Some(bytemuck::cast_slice_mut(&mut self.argmax_out)),
        )?;
        t.device += f64::from(us) / 1000.0;
        let best_shard = parse_exact_index(self.argmax_out[ARGMAX_IDX_LANE], shards)?;
        let wall = ms(start);
        t.head_wall = wall;
        t.head_device = t.device - dev_before;
        t.runtime += wall;
        Ok(self.shard_offsets[best_shard] + self.local_idxs[best_shard])
    }
}

/// Validate an exact non-negative integer index returned by an NPU argmax graph.
pub fn parse_exact_index(raw: f32, limit: usize) -> Result<usize> {
    if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 {
        return Err(Error::runtime(format!("step_a argmax returned invalid index {raw}")));
    }
    let idx = raw as usize;
    if idx >= limit {
        return Err(Error::runtime(format!("step_a argmax index {idx} out of range 0..{limit}")));
    }
    Ok(idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_dxnn::write_dxnn;
    use dx_rt::SessionPlan;
    use dx_rt_test::MockCard;

    #[test]
    fn parse_exact_index_validates_bounds_and_integrality() {
        assert_eq!(parse_exact_index(0.0, 64).unwrap(), 0);
        assert_eq!(parse_exact_index(63.0, 64).unwrap(), 63);
        assert!(parse_exact_index(64.0, 64).is_err());
        assert!(parse_exact_index(-1.0, 64).is_err());
        assert!(parse_exact_index(1.5, 64).is_err());
        assert!(parse_exact_index(f32::NAN, 64).is_err());
    }

    #[test]
    fn step_a_runtime_mock_end_to_end_vision_splice_norms_and_cross_shard_argmax() {
        let dir = crate::TestPack::new("step-a-vlm-runtime");
        let (d, v, l) = (64usize, 128usize, 1usize);
        let stride = (2 * d + 64) as usize;
        dir.write("embed_table.bin", vec![0u8; v * stride]);
        let mut norms: Vec<u8> = Vec::new();
        for _ in 0..3 {
            norms.extend_from_slice(bytemuck::cast_slice::<f32, u8>(&[1.0f32; 64]));
        }
        dir.write("norm_table.bin", &norms);

        write_dxnn(&dir.0.join("step_a_embed.dxnn"), 1, 64, d, &vec![0u8; stride], 960);
        write_dxnn(&dir.0.join("step_a_stage64.dxnn"), 1, 64, 64, &[0u8; 64], 960);
        write_dxnn(&dir.0.join("step_a_vision_splice.dxnn"), 1, d, d, &[0u8; 64], 960);
        write_dxnn(&dir.0.join("step_a_rmsnorm.dxnn"), 1, d, d, &vec![0u8; 4 * d], 960);
        write_dxnn(&dir.0.join("step_a_residual_add.dxnn"), 1, 2 * d, d, &[0u8; 64], 960);
        write_dxnn(&dir.0.join("step_a_residual_rmsnorm.dxnn"), 1, 2 * d, 2 * d, &vec![0u8; 4 * d], 960);
        write_dxnn(&dir.0.join("step_a_final_norm_head.dxnn"), 1, d, d, &vec![0u8; 4 * d], 960);
        write_dxnn(&dir.0.join("step_a_argmax_reduce.dxnn"), 1, 64, 64, &[0u8; 64], 960);
        write_dxnn(&dir.0.join("head00_argmax.dxnn"), 1, d, 64, &[0u8; 64], 960);
        write_dxnn(&dir.0.join("head01_argmax.dxnn"), 1, d, 64, &[0u8; 64], 960);

        let manifest_json = serde_json::json!({
            "version": 1,
            "kind": "qwen3",
            "width": d,
            "vocab": v,
            "layers": l,
            "eps": 1e-6,
            "embed_graph": "step_a_embed.dxnn",
            "embed_table": "embed_table.bin",
            "embed_stride": stride,
            "stage64_graph": "step_a_stage64.dxnn",
            "vision_splice_graph": "step_a_vision_splice.dxnn",
            "rmsnorm_graph": "step_a_rmsnorm.dxnn",
            "residual_add_graph": "step_a_residual_add.dxnn",
            "residual_rmsnorm_graph": "step_a_residual_rmsnorm.dxnn",
            "rmsnorm_residual_graph": null,
            "rmsnorm_residual_scaled_graph": null,
            "ple": null,
            "final_norm_head_graph": "step_a_final_norm_head.dxnn",
            "head_absmax_graph": null,
            "argmax_reduce_graph": "step_a_argmax_reduce.dxnn",
            "head_argmax_graphs": [
                {"graph": "head00_argmax.dxnn", "rows": 64},
                {"graph": "head01_argmax.dxnn", "rows": 64}
            ],
            "norm_table": "norm_table.bin",
            "norm_offsets": {
                "final_norm": 0,
                "layers": [{"in_norm": 256, "post_norm": 512}]
            }
        });
        dir.write("step_a_manifest.json", serde_json::to_vec_pretty(&manifest_json).unwrap());

        let manifest = StepAManifest::open(&dir.0).unwrap();
        manifest.check_model("qwen3", d, v, l).unwrap();
        let mut paths = Vec::new();
        let ids = manifest.append_graphs(&mut paths);
        let plan = SessionPlan::open(&paths).unwrap();
        let (arena, layout) = build_arena(&manifest, &ids, plan.models(), 16 << 20).unwrap();
        assert!(layout.embed_table_off.is_some());

        let (card, _guard) = MockCard::install(32 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(3);
            let mut call_num = 0usize;
            c.eval = Some(Box::new(move |_slot, inp, out| {
                call_num += 1;
                match call_num {
                    // 1: vision_splice -> bit-equal copy
                    1 => out.copy_from_slice(inp),
                    // 2: final_norm_head -> pass-through
                    2 => out.copy_from_slice(inp),
                    // 3: head00_argmax -> val=2.5, idx=11
                    3 => {
                        out.fill(0);
                        out[0..4].copy_from_slice(&2.5f32.to_le_bytes());
                        out[ARGMAX_IDX_LANE * 4..ARGMAX_IDX_LANE * 4 + 4].copy_from_slice(&11.0f32.to_le_bytes());
                    }
                    // 4: head01_argmax -> val=2.5, idx=3 (exact tie with shard 0!)
                    4 => {
                        out.fill(0);
                        out[0..4].copy_from_slice(&2.5f32.to_le_bytes());
                        out[ARGMAX_IDX_LANE * 4..ARGMAX_IDX_LANE * 4 + 4].copy_from_slice(&3.0f32.to_le_bytes());
                    }
                    // 5: argmax_reduce -> lower-index tie break over 64 lanes
                    5 => {
                        let vals: &[f32] = bytemuck::cast_slice(inp);
                        let (mut bi, mut bv) = (0usize, vals[0]);
                        for (i, &val) in vals.iter().enumerate().skip(1) {
                            if val > bv {
                                bv = val;
                                bi = i;
                            }
                        }
                        out.fill(0);
                        out[0..4].copy_from_slice(&bv.to_le_bytes());
                        out[ARGMAX_IDX_LANE * 4..ARGMAX_IDX_LANE * 4 + 4]
                            .copy_from_slice(&(bi as f32).to_le_bytes());
                    }
                    _ => out.fill(0),
                }
            }));
        }
        let mut session = plan.with_arena(arena).load(dx_rt::Submission::Fast, 0).unwrap();
        let mut rt = StepARuntime::new(manifest, ids, layout).unwrap();
        let mut timing = Timing::default();

        // Bit-equal vision splice check including low-bit FP32 mantissa patterns.
        let vision: Vec<f32> = (0..d).map(|i| f32::from_bits(0x3f80_0001u32 + i as u32)).collect();
        let mut spliced = vec![0.0f32; d];
        rt.vision_splice(&mut session, &vision, &mut spliced, &mut timing).unwrap();
        for (a, b) in spliced.iter().zip(&vision) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        // Cross-shard tie between shard 0 (idx 11, val 2.5) and shard 1 (idx 3, val 2.5) -> shard 0 wins!
        let tok = rt.head_argmax(&mut session, &spliced, false, &mut timing).unwrap();
        assert_eq!(tok, 11);
    }
}
