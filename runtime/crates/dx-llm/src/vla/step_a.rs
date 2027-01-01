// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Opt-in Step A NPU execution for SmolVLA-base (`--npu-step-a`, off by default).
//!
//! Moves cheap host ops onto DX-M1 without growing launches by fusing each op into its
//! neighbouring row graph and reusing `dxcc embed-table` (`embed.dxnn` + `embed_table.bin`)
//! in the session's persistent device arena:
//! - image normalization `(p / 255) * 2 - 1` + `vision_patch` + bias + `vision_pos` add;
//! - token embedding lookup + `text_gain` via arena-rebound `embed.dxnn`;
//! - robot state `(x - mean) / divisor` + `state_proj` + bias;
//! - vision LayerNorm (pre-attn, pre-FFN, trailing `vision_final_norm`) and prefix/expert RMSNorm
//!   (including padded `D_e = 720 -> 768` and `expert_final_norm` on `action_out`);
//! - attention/FFN residual adds and all linear bias adds.

use super::file_sums::FileSums;
use super::pack::{
    Config, ExpertAttention, Layout, Model, Op, OpId, file_error, number, optional_text, read_text_checked, records,
};
use super::profile::{Measure, Off, Phase, VisionProfile};
use super::projection::{Projections, check_residency};
use super::vector;
use crate::{Error, Result, Timing, ms};
use dx_rt::{Arena, ArenaCall, DType, Session, SessionPlan, Submission};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub(super) const STEP_A_MANIFEST: &str = "step_a.txt";
pub(super) const EMBED_GRAPH: &str = "embed.dxnn";
pub(super) const EMBED_TABLE: &str = "embed_table.bin";

const ALIGN: usize = 64;

/// Fusion role of a Step A row graph declared in `step_a.txt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StepAKind {
    /// Raw unnormalized patches + `vision_pos` -> image norm + `vision_patch` + bias + `vision_pos`.
    PatchEmbed,
    /// Pre-norm (LayerNorm or RMSNorm) + linear + bias.
    NormLinear,
    /// Plain linear + bias (also `state_proj` with `(x - mean) / div`, `vision_connector` with `image_gain`).
    Linear,
    /// Linear + bias + residual add (+ trailing `vision_final_norm` on `vision_11_down`).
    LinearResidual,
    /// Fused pre-norm + FFN + biases + residual add (+ trailing `vision_final_norm` on `vision_11_ffn`).
    NormFfnResidual,
}

impl StepAKind {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "patch_embed" => Some(Self::PatchEmbed),
            "norm_linear" => Some(Self::NormLinear),
            "linear" => Some(Self::Linear),
            "linear_residual" => Some(Self::LinearResidual),
            "norm_ffn_residual" => Some(Self::NormFfnResidual),
            _ => None,
        }
    }

    fn takes_residual(self) -> bool {
        matches!(self, Self::PatchEmbed | Self::LinearResidual)
    }
}

#[derive(Clone, Debug)]
struct StepAGraph {
    path: PathBuf,
    graph_index: usize,
    rows: usize,
    in_pad: usize,
    res_pad: usize,
    out_pad: usize,
    in_ch: usize,
    out_ch: usize,
    kind: StepAKind,
}

#[derive(Debug)]
struct StepAManifest {
    graphs: Vec<Option<StepAGraph>>,
}

/// Expected Step A fusion role for each op in a SmolVLA `Layout`.
fn expected_kinds(layout: &Layout) -> Vec<StepAKind> {
    let mut kinds = vec![StepAKind::Linear; layout.ops.len()];
    kinds[layout.patches] = StepAKind::PatchEmbed;
    for layer in layout.vision.iter().chain(&layout.prefix) {
        kinds[layer.qkv] = StepAKind::NormLinear;
        kinds[layer.out] = StepAKind::LinearResidual;
        kinds[layer.ffn.up] = StepAKind::NormLinear;
        kinds[layer.ffn.down] = StepAKind::LinearResidual;
        kinds[layer.ffn.fused] = StepAKind::NormFfnResidual;
    }
    for layer in &layout.expert {
        match layer.attention {
            ExpertAttention::Joint(qkv) => kinds[qkv] = StepAKind::NormLinear,
            ExpertAttention::Cross { query, key, value } => {
                kinds[query] = StepAKind::NormLinear;
                kinds[key] = StepAKind::Linear;
                kinds[value] = StepAKind::Linear;
            }
        }
        kinds[layer.out] = StepAKind::LinearResidual;
        kinds[layer.ffn.up] = StepAKind::NormLinear;
        kinds[layer.ffn.down] = StepAKind::LinearResidual;
        kinds[layer.ffn.fused] = StepAKind::NormFfnResidual;
    }
    kinds[layout.action_out] = StepAKind::NormLinear;
    kinds
}

fn safe_filename(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.contains("..")
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

impl StepAManifest {
    fn parse(layout: &Layout, dir: &Path, text: &str) -> Result<Self> {
        let ids: HashMap<_, _> = layout.ops.iter().enumerate().map(|(i, op)| (op.name.as_str(), i)).collect();
        let expected = expected_kinds(layout);
        let mut variants: Vec<BTreeMap<usize, StepAGraph>> = (0..layout.ops.len()).map(|_| BTreeMap::new()).collect();
        let mut seen_files = HashSet::new();

        for (line, row) in records(text) {
            let invalid = |msg: &str| Error::invalid(format!("{STEP_A_MANIFEST} line {line}: {msg}"));
            let [op_name, file, rows, in_ch, out_ch, kind_str] = row[..] else {
                return Err(invalid("expected `<op> <graph_file> <rows> <in_ch> <out_ch> <kind>`"));
            };
            let id = *ids.get(op_name).ok_or_else(|| invalid(&format!("unknown op {op_name}")))?;
            let spec = &layout.ops[id];
            let kind = StepAKind::parse(kind_str).ok_or_else(|| invalid(&format!("unknown kind {kind_str}")))?;
            if kind != expected[id] {
                return Err(invalid(&format!("op {op_name} expects kind {:?}, got {:?}", expected[id], kind)));
            }
            if !safe_filename(file) {
                return Err(invalid(&format!("invalid graph filename {file}")));
            }
            let rows: usize = number(rows, "step-a rows")?;
            let in_ch: usize = number(in_ch, "step-a input channels")?;
            let out_ch: usize = number(out_ch, "step-a output channels")?;
            if spec.rows != rows && !(layout.vision_live_rows(id).is_some() && matches!(rows, 256 | 512)) {
                return Err(invalid(&format!("unexpected row count {rows} for {op_name} (expected {})", spec.rows)));
            }
            let in_pad = spec.input.next_multiple_of(ALIGN);
            let out_pad = spec.output.next_multiple_of(ALIGN);
            let res_pad = if kind.takes_residual() { out_pad } else { 0 };
            let want_in = rows.checked_mul(in_pad + res_pad).ok_or_else(|| invalid("input channel overflow"))?;
            let want_out = rows.checked_mul(out_pad).ok_or_else(|| invalid("output channel overflow"))?;
            if in_ch != want_in || out_ch != want_out {
                return Err(invalid(&format!(
                    "shape mismatch for {op_name}: got {in_ch}->{out_ch}, expected {want_in}->{want_out}"
                )));
            }
            let file_name = if file.ends_with(".dxnn") { file.to_owned() } else { format!("{file}.dxnn") };
            if !seen_files.insert(file_name.clone()) {
                return Err(invalid(&format!("duplicate graph file {file_name}")));
            }
            let entry = StepAGraph {
                path: dir.join(file_name),
                graph_index: 0,
                rows,
                in_pad,
                res_pad,
                out_pad,
                in_ch,
                out_ch,
                kind,
            };
            if variants[id].insert(rows, entry).is_some() {
                return Err(invalid(&format!("duplicate entry for {op_name} at {rows} rows")));
            }
        }

        let mut graphs: Vec<Option<StepAGraph>> = vec![None; layout.ops.len()];
        for (id, mut map) in variants.into_iter().enumerate() {
            let op = &layout.ops[id];
            let live = layout.vision_live_rows(id).unwrap_or(op.rows);
            let rows = map.range(..=live).next_back().map_or(op.rows, |(&r, _)| r);
            graphs[id] = map.remove(&rows);
        }

        // Fused FFN (`norm_ffn_residual`) replaces unfused `up` + `down`.
        let mut replaced = HashSet::new();
        let ffns = layout
            .vision
            .iter()
            .chain(&layout.prefix)
            .map(|l| &l.ffn)
            .chain(layout.expert.iter().map(|l| &l.ffn));
        for ffn in ffns {
            if graphs[ffn.fused].is_some() {
                replaced.extend([ffn.up, ffn.down]);
                graphs[ffn.up] = None;
                graphs[ffn.down] = None;
            }
        }

        // Step A runs every projection on the NPU (no `small.f32` host linear fallback).
        for (id, (op, g)) in layout.ops.iter().zip(&graphs).enumerate() {
            if !op.fused && g.is_none() && !replaced.contains(&id) {
                return Err(Error::invalid(format!("{STEP_A_MANIFEST}: missing Step A graph for {}", op.name)));
            }
        }
        Ok(Self { graphs })
    }
}

pub(super) fn input_files(pack: &Path, dir: &Path, layout: &Layout) -> Vec<PathBuf> {
    let mut files = vec![
        pack.join(STEP_A_MANIFEST),
        pack.join("quant.json"),
        dir.join(EMBED_GRAPH),
        dir.join(EMBED_TABLE),
    ];
    if let Ok(text) = optional_text(&pack.join(STEP_A_MANIFEST))
        && let Ok(manifest) = StepAManifest::parse(layout, dir, &text)
    {
        for g in manifest.graphs.into_iter().flatten() {
            files.push(g.path);
        }
    }
    files
}

trait StepADevice: Debug + Send {
    fn run_f32(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<u64>;
    fn run_embed(&mut self, graph: usize, io_off: u64, row_off: u64, out: &mut [f32]) -> Result<u64>;
}

impl StepADevice for Session {
    fn run_f32(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<u64> {
        Ok(u64::from(self.run_f32_rows(graph, input, output)?.inf_time))
    }

    fn run_embed(&mut self, graph: usize, io_off: u64, row_off: u64, out: &mut [f32]) -> Result<u64> {
        let us = self.arena_call(
            ArenaCall { graph, input: io_off, row: Some(row_off) },
            None,
            Some(bytemuck::cast_slice_mut(out)),
        )?;
        Ok(u64::from(us))
    }
}

#[derive(Debug)]
pub(super) struct StepAProjections<D = Session> {
    device: D,
    graphs: Vec<Option<StepAGraph>>,
    embed_graph: usize,
    embed_io_off: u64,
    embed_stride: u64,
    embed_dim: usize,
    vocab: usize,
    input_buf: Vec<f32>,
    output_buf: Vec<f32>,
}

impl StepAProjections {
    pub(super) fn open(
        pack: &Path,
        dir: &Path,
        config: &Config,
        layout: &Layout,
        sums: Option<&FileSums>,
    ) -> Result<Self> {
        if config.model != Model::SmolVla {
            return Err(Error::invalid("Step A NPU path (--npu-step-a) currently supports SmolVLA only"));
        }
        let text = read_text_checked(&pack.join(STEP_A_MANIFEST), sums)?;
        let mut manifest = StepAManifest::parse(layout, dir, &text)?;

        let embed_path = dir.join(EMBED_GRAPH);
        let embed_table_path = dir.join(EMBED_TABLE);
        let embed_dim = config.prefix.width;
        if !embed_dim.is_multiple_of(ALIGN) {
            return Err(Error::invalid(format!("Step A embed dim {embed_dim} must be a multiple of {ALIGN}")));
        }
        let embed_stride = (2 * embed_dim + ALIGN) as u64;
        let table_bytes = (config.vocab as u64)
            .checked_mul(embed_stride)
            .ok_or_else(|| Error::invalid("embed_table.bin size overflow"))?;

        let proj_paths: Vec<&Path> = manifest.graphs.iter().flatten().map(|g| g.path.as_path()).collect();
        let mut sum_paths = proj_paths.clone();
        sum_paths.push(embed_path.as_path());
        if let Some(sums) = sums {
            sums.check_optional_file(&pack.join("quant.json"))?;
            sums.check_files_par(&sum_paths)?;
            sums.check_file(&embed_table_path)?;
        }
        crate::check_quant(pack, &[dir], proj_paths.iter().copied())?;

        let meta = std::fs::metadata(&embed_table_path).map_err(|e| file_error(&embed_table_path, &e))?;
        if meta.len() != table_bytes {
            return Err(Error::invalid(format!(
                "{} has {} B, expected {table_bytes} B for vocab={} dim={embed_dim} stride={embed_stride}",
                embed_table_path.display(),
                meta.len(),
                config.vocab
            )));
        }

        let mut paths: Vec<&Path> = Vec::new();
        for g in manifest.graphs.iter_mut().flatten() {
            let model = dx_rt::inspect(&g.path)?;
            let in_ok = matches!(model.inputs.as_slice(), [t] if t.dtype == DType::F32 && t.elements() == g.in_ch);
            let out_ok = matches!(model.outputs.as_slice(), [t] if t.dtype == DType::F32 && t.elements() == g.out_ch);
            if !in_ok || !out_ok {
                return Err(Error::invalid(format!(
                    "unexpected Step A I/O in {} (expected FP32 {}->{})",
                    g.path.display(),
                    g.in_ch,
                    g.out_ch
                )));
            }
            g.graph_index = paths.len();
            paths.push(g.path.as_path());
        }

        let embed_model = dx_rt::inspect(&embed_path)?;
        let embed_ok = u64::from(embed_model.weight.size) == embed_stride
            && matches!(embed_model.inputs.as_slice(), [t] if t.dtype == DType::F32)
            && matches!(embed_model.outputs.as_slice(), [t] if t.dtype == DType::F32 && t.elements() == embed_dim);
        if !embed_ok {
            return Err(Error::invalid(format!(
                "unexpected embed graph {} (expected weight={embed_stride} B, FP32 output={embed_dim})",
                embed_path.display()
            )));
        }
        let embed_graph = paths.len();
        paths.push(embed_path.as_path());

        let embed_io_off = table_bytes.next_multiple_of(ALIGN as u64);
        let embed_io_extent = u64::from(embed_model.input_bytes) + u64::from(embed_model.output_arena);
        let arena_bytes = (embed_io_off + embed_io_extent).next_multiple_of(dx_uapi::PAGE);
        let arena = Arena { bytes: arena_bytes, tables: Vec::new(), files: vec![(0, embed_table_path)] };

        let plan = SessionPlan::open(&paths)?.with_arena(arena);
        check_residency(plan.memory_for(Submission::Automatic, &[], None)?.device_bytes() + arena_bytes)?;
        let device = plan.load_with_groups(Submission::Automatic, dx_rt::DEFAULT_SPIN_US, &[])?;
        check_residency(device.residency().device_bytes)?;

        Ok(Self {
            device,
            graphs: manifest.graphs,
            embed_graph,
            embed_io_off,
            embed_stride,
            embed_dim,
            vocab: config.vocab,
            input_buf: Vec::new(),
            output_buf: Vec::new(),
        })
    }
}

impl<D: StepADevice> StepAProjections<D> {
    #[allow(clippy::too_many_arguments)]
    fn run_chunks(
        &mut self,
        id: OpId,
        op: &Op,
        x: &[f32],
        residual: Option<&[f32]>,
        timing: &mut Timing,
        p: &impl Measure,
    ) -> Result<Vec<f32>> {
        let g = self.graphs[id]
            .as_ref()
            .ok_or_else(|| Error::invalid(format!("missing Step A graph for {}", op.name)))?;
        if g.kind.takes_residual() != residual.is_some() {
            return Err(Error::invalid(format!(
                "Step A graph {} (kind {:?}) called with residual={}",
                op.name,
                g.kind,
                residual.is_some()
            )));
        }
        let total_rows = x.len() / op.input;
        if let Some(res) = residual
            && res.len() != total_rows * op.output
        {
            return Err(Error::invalid(format!(
                "residual length {} does not match {} x {} for {}",
                res.len(),
                total_rows,
                op.output,
                op.name
            )));
        }
        let (rows, in_pad, res_pad, out_pad) = (g.rows, g.in_pad, g.res_pad, g.out_pad);
        let graph_index = g.graph_index;
        let in_ch = g.in_ch;
        let out_ch = g.out_ch;

        let mut result = p.measure(Phase::Copy, || {
            self.input_buf.resize(in_ch, 0.0);
            self.output_buf.resize(out_ch, 0.0);
            vec![0.0; total_rows * op.output]
        });

        for chunk_idx in 0..total_rows.div_ceil(rows) {
            let row0 = chunk_idx * rows;
            let live = (total_rows - row0).min(rows);
            p.measure(Phase::Copy, || {
                pack_padded_rows(
                    &x[row0 * op.input..(row0 + live) * op.input],
                    op.input,
                    in_pad,
                    rows,
                    &mut self.input_buf[..rows * in_pad],
                );
                if let Some(res) = residual {
                    pack_padded_rows(
                        &res[row0 * op.output..(row0 + live) * op.output],
                        op.output,
                        res_pad,
                        rows,
                        &mut self.input_buf[rows * in_pad..rows * (in_pad + res_pad)],
                    );
                }
            });
            p.graph(in_ch * 4, out_ch * 4);
            let start = Instant::now();
            timing.device += self.device.run_f32(graph_index, &self.input_buf, &mut self.output_buf)? as f64 / 1000.0;
            timing.runtime += ms(start);
            p.measure(Phase::Copy, || {
                unpack_padded_rows(
                    &self.output_buf,
                    out_pad,
                    op.output,
                    live,
                    &mut result[row0 * op.output..(row0 + live) * op.output],
                );
            });
        }
        Ok(result)
    }
}

fn pack_padded_rows(src: &[f32], logical_w: usize, pad_w: usize, graph_rows: usize, dst: &mut [f32]) {
    let live_rows = src.len() / logical_w;
    if logical_w == pad_w {
        dst[..src.len()].copy_from_slice(src);
        dst[src.len()..].fill(0.0);
    } else {
        for (src_row, dst_row) in src.chunks_exact(logical_w).zip(dst.chunks_exact_mut(pad_w)) {
            dst_row[..logical_w].copy_from_slice(src_row);
            dst_row[logical_w..].fill(0.0);
        }
        if live_rows < graph_rows {
            dst[live_rows * pad_w..].fill(0.0);
        }
    }
}

fn unpack_padded_rows(src: &[f32], pad_w: usize, logical_w: usize, live_rows: usize, dst: &mut [f32]) {
    if logical_w == pad_w {
        dst.copy_from_slice(&src[..live_rows * logical_w]);
    } else {
        for (src_row, dst_row) in src.chunks_exact(pad_w).take(live_rows).zip(dst.chunks_exact_mut(logical_w)) {
            dst_row.copy_from_slice(&src_row[..logical_w]);
        }
    }
}

impl<D: StepADevice> Projections for StepAProjections<D> {
    fn step_a(&self) -> bool {
        true
    }

    fn fused(&self, id: OpId) -> bool {
        self.graphs[id].as_ref().is_some_and(|g| g.kind == StepAKind::NormFfnResidual)
    }

    fn run(&mut self, id: OpId, op: &Op, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        self.run_chunks(id, op, x, None, timing, &Off)
    }

    fn run_profiled(&mut self, id: OpId, op: &Op, x: &[f32], t: &mut Timing, p: &VisionProfile) -> Result<Vec<f32>> {
        self.run_chunks(id, op, x, None, t, p)
    }

    fn run_residual(
        &mut self,
        id: OpId,
        op: &Op,
        x: &[f32],
        residual: &[f32],
        timing: &mut Timing,
    ) -> Result<Vec<f32>> {
        self.run_chunks(id, op, x, Some(residual), timing, &Off)
    }

    fn run_residual_profiled(
        &mut self,
        id: OpId,
        op: &Op,
        x: &[f32],
        residual: &[f32],
        t: &mut Timing,
        p: &VisionProfile,
    ) -> Result<Vec<f32>> {
        self.run_chunks(id, op, x, Some(residual), t, p)
    }

    fn embed_tokens(&mut self, tokens: &[u32], width: usize, timing: &mut Timing) -> Result<Vec<f32>> {
        if width != self.embed_dim {
            return Err(Error::invalid(format!(
                "Step A embed width mismatch: requested {width}, loaded {}",
                self.embed_dim
            )));
        }
        let mut out = vec![0.0f32; tokens.len() * width];
        for (i, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.vocab {
                return Err(Error::invalid(format!("token {tok} out of vocab range {}", self.vocab)));
            }
            let row_off = u64::from(tok) * self.embed_stride;
            let start = Instant::now();
            let us = self.device.run_embed(
                self.embed_graph,
                self.embed_io_off,
                row_off,
                &mut out[i * width..(i + 1) * width],
            )?;
            timing.device += us as f64 / 1000.0;
            timing.runtime += ms(start);
        }
        if !vector::all_finite(&out) {
            return Err(Error::runtime("non-finite NPU token embedding output"));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vla::math::{patches, patches_raw};
    use crate::vla::pack::Config;
    use crate::vla::tests::{TINY, TestDir};
    use crate::vla::{Image, InferenceOptions, Observation, Vla};
    use std::fmt::Write as _;
    use std::sync::{Arc, Mutex};

    fn full_manifest(layout: &Layout, fused_ffn: bool) -> String {
        let kinds = expected_kinds(layout);
        let mut text = String::new();
        let mut skipped = HashSet::new();
        if fused_ffn {
            for ffn in layout
                .vision
                .iter()
                .chain(&layout.prefix)
                .map(|l| &l.ffn)
                .chain(layout.expert.iter().map(|l| &l.ffn))
            {
                skipped.extend([ffn.up, ffn.down]);
            }
        }
        for (id, op) in layout.ops.iter().enumerate() {
            if (op.fused && !fused_ffn) || skipped.contains(&id) {
                continue;
            }
            let kind = kinds[id];
            let kind_str = match kind {
                StepAKind::PatchEmbed => "patch_embed",
                StepAKind::NormLinear => "norm_linear",
                StepAKind::Linear => "linear",
                StepAKind::LinearResidual => "linear_residual",
                StepAKind::NormFfnResidual => "norm_ffn_residual",
            };
            let in_pad = op.input.next_multiple_of(ALIGN);
            let out_pad = op.output.next_multiple_of(ALIGN);
            let res_pad = if kind.takes_residual() { out_pad } else { 0 };
            writeln!(
                text,
                "{} {} {} {} {} {}",
                op.name,
                op.name,
                op.rows,
                op.rows * (in_pad + res_pad),
                op.rows * out_pad,
                kind_str
            )
            .unwrap();
        }
        text
    }

    #[test]
    fn patches_raw_affine_matches_host_patches() {
        let config = Config::parse(TINY).unwrap();
        let image = Image { height: 1, width: 2, pixels: vec![0, 128, 255, 255, 128, 0] };
        let host = patches(&image, &config);
        let raw = patches_raw(&image, &config);
        assert_eq!(host.len(), raw.len());
        // Border rows are 0.0 in raw so 0.0 * (2/255) - 1.0 == -1.0.
        assert_eq!(raw[..24], [0.0; 24]);
        for (&h, &r) in host.iter().zip(&raw) {
            let npu_norm = r * (2.0 / 255.0) - 1.0;
            assert!((h - npu_norm).abs() < 1e-6, "host={h} npu_norm={npu_norm}");
        }
    }

    #[test]
    fn step_a_manifest_validates_roles_shapes_and_fused_ffn() {
        let layout = Layout::new(&Config::parse(TINY).unwrap());
        let dir = Path::new("graphs_step_a");
        let unfused = full_manifest(&layout, false);
        let parsed = StepAManifest::parse(&layout, dir, &unfused).unwrap();
        assert!(parsed.graphs[layout.patches].as_ref().unwrap().kind == StepAKind::PatchEmbed);
        assert!(parsed.graphs[layout.action_out].as_ref().unwrap().kind == StepAKind::NormLinear);
        assert!(parsed.graphs[layout.vision[0].out].as_ref().unwrap().kind == StepAKind::LinearResidual);

        let fused = full_manifest(&layout, true);
        let parsed_fused = StepAManifest::parse(&layout, dir, &fused).unwrap();
        assert!(parsed_fused.graphs[layout.prefix[0].ffn.fused].is_some());
        assert!(parsed_fused.graphs[layout.prefix[0].ffn.up].is_none());
        assert!(parsed_fused.graphs[layout.prefix[0].ffn.down].is_none());

        // Reject wrong role, wrong shape, missing op, and unsafe filename.
        assert!(StepAManifest::parse(&layout, dir, &unfused.replace("patch_embed", "linear")).is_err());
        assert!(StepAManifest::parse(&layout, dir, &unfused.replace("vision_patch vision_patch", "vision_patch ../bad")).is_err());
        assert!(StepAManifest::parse(&layout, dir, "").is_err());
    }

    #[derive(Debug)]
    struct MockStepADevice {
        calls: Arc<Mutex<Vec<(String, usize)>>>,
        names: Vec<String>,
        embed_dim: usize,
        embed_stride: u64,
    }

    impl StepADevice for MockStepADevice {
        fn run_f32(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<u64> {
            self.calls.lock().unwrap().push((self.names[graph].clone(), input.len()));
            for (i, dst) in output.iter_mut().enumerate() {
                *dst = input[i % input.len()] * 0.05 + 0.001 * (i % 7) as f32;
            }
            Ok(5)
        }

        fn run_embed(&mut self, _graph: usize, _io_off: u64, row_off: u64, out: &mut [f32]) -> Result<u64> {
            let tok = (row_off / self.embed_stride) as usize;
            self.calls.lock().unwrap().push((format!("embed_tok_{tok}"), self.embed_dim));
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = (tok as f32 + 1.0) * 0.1 + i as f32 * 0.01;
            }
            Ok(2)
        }
    }

    #[test]
    fn step_a_runner_executes_without_host_step_a_ops_and_keeps_launch_counts() {
        let dir = TestDir::new();
        let config = Config::parse(TINY).unwrap();
        let layout = Layout::new(&config);
        let blocks: Vec<_> = layout
            .host
            .iter()
            .map(|(name, len)| {
                let value = if name.ends_with("_weight") || name == "state_divisor" || name == "action_scale" {
                    1.0
                } else {
                    0.0
                };
                (name.clone(), vec![value; *len])
            })
            .collect();
        crate::vla::tests::tensor_file(&dir.0.join("host.f32"), &blocks);
        let host =
            super::super::pack::Tensors::open(&dir.0.join("host.f32"), layout.host.iter().map(|(n, c)| (n.as_str(), *c)))
                .unwrap();

        let text = full_manifest(&layout, false);
        let mut manifest = StepAManifest::parse(&layout, &dir.0, &text).unwrap();
        let mut names = Vec::new();
        for (id, slot) in manifest.graphs.iter_mut().enumerate() {
            if let Some(g) = slot {
                g.graph_index = names.len();
                names.push(layout.ops[id].name.clone());
            }
        }
        let embed_graph = names.len();
        let embed_dim = config.prefix.width;
        let embed_stride = (2 * embed_dim + ALIGN) as u64;
        let calls = Arc::new(Mutex::new(Vec::new()));
        let projections = StepAProjections {
            device: MockStepADevice { calls: Arc::clone(&calls), names, embed_dim, embed_stride },
            graphs: manifest.graphs,
            embed_graph,
            embed_io_off: 4096,
            embed_stride,
            embed_dim,
            vocab: config.vocab,
            input_buf: Vec::new(),
            output_buf: Vec::new(),
        };
        let mut model = Vla {
            config,
            layout,
            host,
            token_embed: None,
            projections: Box::new(projections),
            exact_host_math: false,
        };
        let obs = Observation {
            cameras: vec![Image { height: 2, width: 2, pixels: vec![128; 12] }],
            tokens: vec![2, 5],
            state: vec![0.25, -0.5],
            noise: None,
        };
        let chunk = model.infer(&obs, InferenceOptions::default()).unwrap();
        assert_eq!(chunk.timings.len(), 13);
        let entries = calls.lock().unwrap();
        let count = |name: &str| entries.iter().filter(|(n, _)| n == name).count();
        // Same launch count per projection as baseline (zero launch growth) plus 2 NPU embed calls.
        assert_eq!(count("vision_patch"), 1);
        assert_eq!(count("embed_tok_2"), 1);
        assert_eq!(count("embed_tok_5"), 1);
        assert_eq!(count("state_proj"), 1);
        assert_eq!(count("prefix_00_qkv"), 1);
        assert_eq!(count("expert_00_qkv"), 10);
        assert_eq!(count("action_out"), 10);
    }
}
