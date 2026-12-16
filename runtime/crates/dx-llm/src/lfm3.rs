// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! LiquidAI LFM3-1.7B: 24 layers of gated ShortConv, full attention (every fourth layer
//! from layer 2) and 256-position sliding attention, with per-head QK norms and sigmoid
//! output gates. All projections and the 128k-entry LM head run on the NPU.
//!
//! Host math: norms accumulate in f64 without fused operations; attention runs in f32 with
//! fused lanes and SwiGLU uses [`exp_cephes`] (see [`attend_lfm3_f32`]), as in the shipped
//! LFM3 runtime. [`Numerics::Compat30`] restores the f64 attention and C-library SwiGLU of
//! the 3.0 runtime.
//!
//! Graph directories may add `lXX_downA`/`lXX_downB` K-split pairs (summed on the host;
//! `LFM3_NO_PAIR=1` ignores them), K-split `lXX_down` graphs with inputs `x0` and `x1`, and
//! `pXX_{operator_in,operator_out,gate_up,down}` graphs for batched prefill
//! (`LFM3_NO_PREFILL=1` ignores them), and `lXX_ffn` graphs that run a layer's whole feed-forward
//! block (gate/up, SiLU times up, down) in one call (`LFM3_NO_FUSED=1` ignores them). A fused
//! graph takes the normalized state times the gate/up input scales and returns the block output;
//! the gate/up and down graphs of that layer are then not loaded, and `--prefill` still runs
//! the prompt through the `pXX` graphs. Likewise `lXX_conv` graphs run a
//! convolution layer's whole ShortConv operator (in_proj, B*x, the causal depthwise convolution,
//! C*conv, out_proj) in one call (`LFM3_NO_FUSED_CONV=1` or `LFM3_NO_FUSED=1` ignores them): input
//! [normalized state times the in_proj input scales | the six previous B*x rows, oldest first],
//! output [operator output | B*x], which the host keeps in the layer's ring of B*x rows.

use crate::kernels::{
    attend_lfm3, attend_lfm3_f32, attend_lfm3_f32_on, bf16, dot_bf16, dot_f64, normalize, rms_f64, rms_f64_in_place,
    rms_fast, rms_in_place_fast, scaled_absmax, swiglu_lfm3,
};
use crate::pack::{MappedFloats, Table16, floats, positive};
use crate::prefill::{Rows, each_row};
use crate::quant::{TwoPlane, device_input_block, device_input_q, fill_blocks};
use crate::{Engine, Error, Numerics, Result, RowSink, Timing, ms};
use dx_profiler::{GraphMeta, HostOpKind, Profiler};
use dx_rt::{DType, Model, Residency, Session, Submission};
use rayon::prelude::*;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const WIDTH: usize = 2048;
pub const FFN: usize = 7680;
pub const LAYERS: usize = 24;
pub const HEADS: usize = 16;
pub const KV_HEADS: usize = 4;
pub const HEAD_DIM: usize = 128;
pub const VOCAB: usize = 128_000;
pub const WINDOW: usize = 256;
pub const FILTER: usize = 7;
pub const MAX_CONTEXT: usize = 262_144;
pub const EOS: u32 = 124_900;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
const GROUP: usize = HEADS / KV_HEADS;
const PREFILL_KINDS: [&str; 4] = ["_operator_in", "_operator_out", "_gate_up", "_down"];
const QKV_GATE: usize = WIDTH + 2 * KV_WIDTH + HEADS;
const EPSILON: f32 = 1.0e-5;
const PAGE: u64 = 4096;
const RESIDENT_LIMIT: u64 = 7 << 29;
/// Live positions from which `--threads` splits LFM3 attention over KV groups. Each group
/// covers four 128-wide heads, so the split pays off much earlier than for dense decoders.
const PARALLEL_ATTENTION: usize = 4;
/// Output elements of one prefill projection from which `--threads` splits its scaling.
const PARALLEL_ROWS_ELEMENTS: usize = 1 << 18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Convolution,
    Full,
    Sliding,
}

fn kind(layer: usize) -> Kind {
    if layer % 4 == 2 {
        Kind::Full
    } else if layer > 0 && layer.is_multiple_of(4) {
        Kind::Sliding
    } else {
        Kind::Convolution
    }
}

fn operator_rows(layer: usize) -> usize {
    if kind(layer) == Kind::Convolution { 3 * WIDTH } else { QKV_GATE }
}

fn bad_file(path: &Path) -> Error {
    Error::runtime(format!("invalid LFM3 pack file {}", path.display()))
}

/// One projection graph: input width, logical output rows and padded output rows. An input
/// width of 0 marks graphs whose I/O is checked when they run (pairs, batched prefill).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Projection {
    pub path: PathBuf,
    pub input: usize,
    pub output: usize,
    pub padded: usize,
}

struct Layout {
    head_shards: usize,
    mlp_shards: usize,
    head_rows: usize,
}

fn layout(path: &Path) -> Result<Layout> {
    let text = std::fs::read_to_string(path).map_err(|_| bad_file(path))?;
    let w: Vec<&str> = text.split_whitespace().collect();
    let num = |i: usize| w.get(i).and_then(|s| s.parse::<i64>().ok());
    match (w.first(), num(1), num(2), num(3), w.len()) {
        (Some(&"lfm3"), Some(1), Some(heads @ (18 | 24 | 30)), Some(mlp @ (1 | 2)), 4) => Ok(Layout {
            head_shards: heads as usize,
            mlp_shards: mlp as usize,
            head_rows: VOCAB.div_ceil(heads as usize).div_ceil(64) * 64,
        }),
        _ => Err(bad_file(path)),
    }
}

/// Projection graphs in session order.
pub fn graphs(pack: &Path, graphs: &Path) -> Result<Vec<Projection>> {
    let plan = layout(&pack.join("layout.txt"))?;
    let mut result = Vec::new();
    let mut add = |name: String, input: usize, output: usize| {
        result.push(Projection {
            path: graphs.join(format!("{name}.dxnn")),
            input,
            output,
            padded: output.div_ceil(64) * 64,
        });
    };
    for i in 0..LAYERS {
        let name = format!("l{i:02}");
        add(format!("{name}_operator_in"), WIDTH, operator_rows(i));
        add(format!("{name}_operator_out"), WIDTH, WIDTH);
        for j in 0..plan.mlp_shards {
            let suffix = if plan.mlp_shards == 1 { String::new() } else { format!("_{j:02}") };
            add(format!("{name}_gate_up{suffix}"), WIDTH, 2 * FFN / plan.mlp_shards);
        }
        add(format!("{name}_down"), FFN, WIDTH);
    }
    for i in 0..plan.head_shards {
        add(format!("head{i:02}"), WIDTH, plan.head_rows.min(VOCAB - i * plan.head_rows));
    }
    Ok(result)
}

fn align(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE) * PAGE
}

/// Device bytes needed to keep all graphs resident (checked against 3.5 GiB).
pub fn resident_bytes(graphs: &[Projection]) -> Result<u64> {
    if graphs.is_empty() {
        return Err(Error::invalid("empty LFM3 graph list"));
    }
    let (mut weights_commands, mut arena) = (0u64, 0u64);
    for g in graphs {
        let m = dx_rt::inspect(&g.path)?;
        // A K-split projection reads its input vector from several FP32 tensors.
        let inputs: usize = m.inputs.iter().map(|t| t.elements()).sum();
        if g.input != 0
            && (m.inputs.is_empty()
                || m.inputs.iter().any(|t| t.dtype != DType::F32)
                || inputs != g.input
                || m.outputs.len() != 1
                || m.outputs[0].dtype != DType::F32
                || m.outputs[0].elements() != g.padded)
        {
            return Err(Error::runtime(format!("unexpected LFM3 DXNN I/O in {}", g.path.display())));
        }
        weights_commands += align(u64::from(m.weight.size)) + align(u64::from(m.rmap.size));
        arena = arena.max(u64::from(m.input_bytes) + u64::from(m.output_arena));
    }
    let resident = PAGE + align(arena) + weights_commands;
    if resident >= RESIDENT_LIMIT {
        return Err(Error::runtime("LFM3 residency exceeds the 3.5 GiB limit"));
    }
    Ok(resident)
}

/// The NPU side of LFM3: one session over all projections.
#[derive(Debug)]
pub struct Backend {
    session: Session,
}

impl Backend {
    pub fn open(graphs: &[Projection], submission: Submission, spin_us: u32) -> Result<Self> {
        Self::with_groups(graphs, &[], submission, spin_us)
    }

    /// Like [`Backend::open`], with shared-input groups `(first, count)` (output-channel tiles).
    pub fn with_groups(
        graphs: &[Projection],
        groups: &[(usize, usize)],
        submission: Submission,
        spin_us: u32,
    ) -> Result<Self> {
        resident_bytes(graphs)?;
        let paths: Vec<&Path> = graphs.iter().map(|g| g.path.as_path()).collect();
        let session = if groups.is_empty() {
            Session::new(&paths, submission, spin_us)?
        } else {
            Session::with_groups(&paths, submission, spin_us, groups)?
        };
        Ok(Self { session })
    }

    fn run(&mut self, graph: usize, input: &[f32], output: &mut [f32]) -> Result<f64> {
        Ok(f64::from(self.session.run_f32(graph, input, output)?.inf_time) / 1000.0)
    }

    /// Largest batch from `first` that fits the mapping, rounded to whole core triples.
    /// One projection with in-place input and output (see `Session::run_f32_with`).
    fn run_with(
        &mut self,
        graph: usize,
        padded: usize,
        fill: impl FnOnce(&mut [f32]),
        read: impl FnOnce(&[f32]),
    ) -> Result<f64> {
        let (r, ()) = self.session.run_f32_with(graph, fill, |y| read(&y[..padded]))?;
        Ok(f64::from(r.inf_time) / 1000.0)
    }

    fn batch_limit(&self, first: usize, count: usize) -> Result<usize> {
        let mem = self.session.residency();
        if count <= 1 || mem.batch_capacity <= 1 || mem.mapped_bytes as u64 <= PAGE {
            return Ok(1);
        }
        let cap = count.min(mem.batch_capacity as usize);
        let mut bytes = PAGE + u64::from(self.session.model(first)?.input_bytes);
        let mut fit = 0;
        while fit < cap {
            let arena = u64::from(self.session.model(first + fit)?.output_arena);
            if bytes + arena > mem.mapped_bytes as u64 {
                break;
            }
            bytes += arena;
            fit += 1;
        }
        if fit < count && fit >= 3 {
            fit -= fit % 3;
        }
        Ok(fit.max(1))
    }

    fn run_shared(&mut self, first: usize, count: usize, input: &[f32], output: &mut [f32]) -> Result<f64> {
        Ok(self.session.run_shared_f32(first, count, input, output)? as f64 / 1000.0)
    }

    /// A K-split pair `graph`, `graph + 1` as one batch: both read the normalised vector
    /// that `fill` writes; `read` gets the two partial outputs.
    fn run_pair(
        &mut self,
        graph: usize,
        rows: usize,
        fill: impl FnOnce(&mut [f32]),
        read: impl FnOnce(&[f32], &[f32]),
    ) -> Result<f64> {
        let (ma, mb) = (self.session.model(graph)?, self.session.model(graph + 1)?);
        let (Some(ta), Some(tb)) = (ma.outputs.first(), mb.outputs.first()) else {
            return Err(Error::runtime("unexpected LFM3 down pair outputs"));
        };
        if ma.outputs.len() != 1
            || mb.outputs.len() != 1
            || ta.dtype != DType::F32
            || tb.dtype != DType::F32
            || ta.channels < rows
            || tb.channels < rows
            || (ma.input_bytes.max(mb.input_bytes) as usize) < FFN * 4
        {
            return Err(Error::runtime("unexpected LFM3 down pair I/O"));
        }
        let a = self.session.batch_output_offset(graph, 2, 0)? + ta.offset as usize;
        let b = self.session.batch_output_offset(graph, 2, 1)? + tb.offset as usize;
        let (us, ()) = self.session.run_batch_raw_with(
            graph,
            2,
            |buf| fill(bytemuck::cast_slice_mut(&mut buf[..FFN * 4])),
            |buf| read(bytemuck::cast_slice(&buf[a..a + rows * 4]), bytemuck::cast_slice(&buf[b..b + rows * 4])),
        )?;
        Ok(us as f64 / 1000.0)
    }
}

/// Decode tiles for a projection kind (`ffn` for fused feed-forward slices): `LFM3_TILE_SPEC`
/// ("ffn:2"), off by default. `LFM3_NO_TILES=1` turns tiles off.
fn decode_tiles(kind: &str) -> usize {
    if env_set("LFM3_NO_TILES") {
        return 0;
    }
    let spec = std::env::var("LFM3_TILE_SPEC").unwrap_or_default();
    spec.split(',')
        .filter_map(|item| item.split_once(':'))
        .find(|(k, _)| *k == kind)
        .and_then(|(_, t)| t.parse().ok())
        .unwrap_or(0)
}

/// Prefill output-channel tiles for a projection kind (`operator_in`, ...): `LFM3_PF_TILE_SPEC`
/// ("operator_in:2,gate_up:3,down:2,ffn:3", the default; kinds not listed stay whole; `ffn` is the
/// two-plane fused feed-forward prefill, `pXX_ffn_tT_J` with `pffn_manifest.json`) when the
/// `pXX_<kind>_tT_J` graphs exist. `LFM3_NO_TILES=1` turns tiles off.
fn prefill_tiles(kind: &str) -> usize {
    if env_set("LFM3_NO_TILES") {
        return 0;
    }
    let spec = std::env::var("LFM3_PF_TILE_SPEC").unwrap_or_else(|_| "operator_in:2,gate_up:3,down:2,ffn:3".into());
    spec.split(',')
        .filter_map(|item| item.split_once(':'))
        .find(|(k, _)| *k == kind)
        .and_then(|(_, t)| t.parse().ok())
        .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn prefill_project(
    session: &mut Session,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    group: Option<usize>,
    graph_name: Option<&str>,
    group_count: usize,
    profiler: Option<&Profiler>,
    token_pos: Option<u32>,
    scales: &[f32],
    gain: &mut [f32],
    io: Rows<'_>,
    count: usize,
    time: &mut Timing,
) -> Result<()> {
    let Rows { x, xs, k, y, ys, n } = io;
    let rows = gain.len();
    let (in_s, out_s) = scales[..k + n].split_at(k);
    for (r, g) in gain[..count].iter_mut().enumerate() {
        *g = scaled_absmax(&x[r * xs..r * xs + k], in_s);
    }
    let m: &Model = session.model(graph)?;
    let mut order: Vec<usize> = (0..m.inputs.len()).collect();
    order.sort_by_key(|&i| m.inputs[i].offset);
    let part = k / order.len().max(1);
    let bad = || Error::runtime(format!("unexpected LFM3 prefill I/O in graph {graph}"));
    for &i in &order {
        let t = &m.inputs[i];
        let int8 = t.dtype == DType::I8 && t.blocked && order.len() == 1 && part.is_multiple_of(64);
        if !(t.dtype == DType::F32 || int8) || t.batch != 1 || t.rows != rows || t.channels != part {
            return Err(bad());
        }
        if t.dtype == DType::F32 && t.stride < part * 4 {
            return Err(bad());
        }
    }
    if group.is_none() {
        let o = &m.outputs.first().ok_or_else(bad)?;
        if m.outputs.len() != 1 || o.dtype != DType::F32 || o.rows != rows || o.channels < n || o.stride < n * 4 {
            return Err(bad());
        }
    }
    let gain = &*gain;
    let fill = |m: &Model, buf: &mut [u8]| -> Result<()> {
        let t = &m.inputs[order[0]];
        if t.dtype == DType::I8 {
            // Blocks of 64 channels: byte ((c / 64) * rows + r) * 64 + c % 64.
            let region = buf.get_mut(t.offset as usize..(t.offset + t.bytes) as usize).ok_or_else(bad)?;
            if region.len() != part * rows {
                return Err(bad());
            }
            let zero = device_input_q(0.0);
            fill_blocks(pool, region, rows * 64, |b, block| {
                let c0 = b * 64;
                for (row, dst) in block.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                    if row >= count {
                        dst.fill(zero);
                        continue;
                    }
                    let inv = 1.0 / gain[row];
                    let src = &x[row * xs + c0..row * xs + c0 + 64];
                    let scale = &in_s[c0..c0 + 64];
                    let normalized = std::array::from_fn(|i| (src[i] * scale[i]) * inv);
                    device_input_block(&normalized, dst);
                }
            });
            return Ok(());
        }
        for (j, &i) in order.iter().enumerate() {
            let t = &m.inputs[i];
            let (offset, stride) = (t.offset as usize, t.stride);
            let region = buf.get_mut(offset..offset + rows * stride).ok_or_else(bad)?;
            for (row, chunk) in region.chunks_exact_mut(stride).enumerate() {
                let dst: &mut [f32] = bytemuck::try_cast_slice_mut(chunk).map_err(|_| bad())?;
                if row >= count {
                    dst.fill(0.0);
                    continue;
                }
                let inv = 1.0 / gain[row];
                let src = &x[row * xs + j * part..row * xs + (j + 1) * part];
                let s = &in_s[j * part..(j + 1) * part];
                for ((d, &v), &s) in dst.iter_mut().zip(src).zip(s) {
                    *d = (v * s) * inv;
                }
                dst[part..].fill(0.0);
            }
        }
        Ok(())
    };
    let prof_start = profiler.map(Profiler::now_us);
    let start = Instant::now();
    if let Some(id) = group {
        let (us, ()) = session.run_group_with(id, fill, |models, buf, offsets| {
            // Tile j holds output columns n0..n0 + c of the projection.
            let mut tiles = Vec::with_capacity(models.len());
            let mut n0 = 0;
            for (m, &base) in models.iter().zip(offsets) {
                let o = m.outputs.first().ok_or_else(bad)?;
                if m.outputs.len() != 1 || o.dtype != DType::F32 || o.rows != rows {
                    return Err(bad());
                }
                let c = o.channels.min(n - n0);
                tiles.push((base + o.offset as usize, o.stride, n0, c));
                n0 += c;
                if n0 == n {
                    break;
                }
            }
            if n0 != n {
                return Err(bad());
            }
            // Only the wide gate/up output is worth splitting; the 2048-wide ones lose to the
            // thread hand-off.
            let pool = pool.filter(|_| count * n >= PARALLEL_ROWS_ELEMENTS);
            each_row(pool, y, ys, count, |row, dst| {
                let g = gain[row];
                for &(base, stride, n0, c) in &tiles {
                    let at = base + row * stride;
                    let src: &[f32] =
                        bytemuck::try_cast_slice(buf.get(at..at + c * 4).ok_or_else(bad)?).map_err(|_| bad())?;
                    for ((d, &v), &s) in dst[n0..n0 + c].iter_mut().zip(src).zip(&out_s[n0..n0 + c]) {
                        *d = v * (s * g);
                    }
                }
                Ok(())
            })
        })?;
        let wall_ms = ms(start);
        time.runtime += wall_ms;
        time.device += us as f64 / 1000.0;
        if let (Some(p), Some(s_us)) = (profiler, prof_start) {
            let (wb, rb, ib) = sum_graph_bytes(session, graph, group_count.max(1));
            p.record_npu_call_with_bytes(
                graph_name.unwrap_or("prefill_group"),
                s_us,
                wall_ms * 1000.0,
                us as f64,
                wb,
                rb,
                ib,
                true,
                group_count.max(1) as u32,
                token_pos,
            );
        }
        return Ok(());
    }
    let (r, ()) = session.run_raw_with(graph, fill, |m, buf| {
        let o = &m.outputs[0];
        // Only the wide gate/up output is worth splitting; the 2048-wide ones lose to the
        // thread hand-off.
        let pool = pool.filter(|_| count * n >= PARALLEL_ROWS_ELEMENTS);
        each_row(pool, y, ys, count, |row, dst| {
            let at = o.offset as usize + row * o.stride;
            let src: &[f32] = bytemuck::try_cast_slice(buf.get(at..at + n * 4).ok_or_else(bad)?).map_err(|_| bad())?;
            let g = gain[row];
            for ((d, &v), &s) in dst[..n].iter_mut().zip(src).zip(out_s) {
                *d = v * (s * g);
            }
            Ok(())
        })
    })?;
    let wall_ms = ms(start);
    let fw_us = f64::from(r.inf_time);
    time.runtime += wall_ms;
    time.device += fw_us / 1000.0;
    if let (Some(p), Some(s_us)) = (profiler, prof_start) {
        p.record_npu_call(graph_name.unwrap_or("prefill_graph"), s_us, wall_ms * 1000.0, fw_us, false, 1, token_pos);
    }
    Ok(())
}

/// Sum weight, command-stream, and shared-input/output bytes across `count` consecutive session graphs.
fn sum_graph_bytes(session: &Session, first: usize, count: usize) -> (u64, u64, u64) {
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

/// A layer's 128-row two-plane fused feed-forward slices (compiler lane contract): INT8 FORMATTED
/// input [1, WIDTH, 2, rows], plane 0 of token t at row t and plane 1 at row rows + t, built from
/// x = normalized row times the decode pack's gate/up input scales: xs = r15(t15(x) * inv_x),
/// hi = rint(xs), lo = rint(r15(k * r15(xs - hi))), both clamped to INT8. Each slice returns a
/// partial block output [1, WIDTH, 1, rows] (down bias on slice 0); the host sums them in order.
#[derive(Clone, Copy, Debug)]
struct FusedPrefillFfn {
    first: usize,
    slices: usize,
    group: Option<usize>,
    inv_x: f32,
    k: f32,
}

/// Host buffers of batched prefill, `rows` tokens each.
#[derive(Debug, Default)]
struct Prefill {
    rows: usize,
    graph: Vec<[usize; 4]>,
    /// Shared-input group of each projection's tiles (`pXX_<kind>_tT_J`), when tiled.
    group: Vec<[Option<usize>; 4]>,
    /// Group requests `(first graph, tiles)` for the session.
    specs: Vec<(usize, usize)>,
    /// Scales of the prefill graphs when they differ from the decode pack's (`prefill_scales.f32`
    /// in the pack, or LFM3_PREFILL_SCALES).
    scales: Option<Vec<f32>>,
    /// Per layer: the feed-forward block as two-plane fused slices (`pXX_ffn_tT_J`), replacing the
    /// gate/up and down prefill graphs.
    ffn: Vec<Option<FusedPrefillFfn>>,
    scale: Vec<[usize; 4]>,
    h: Vec<f32>,
    n: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    p: Vec<f32>,
    gu: Vec<f32>,
    pr: Vec<f32>,
    gain: Vec<f32>,
}

/// LFM3 RMSNorm: f64 accumulation, or with fast math f32 fused lanes.
fn rms3(fast: bool, input: &[f32], weight: &[f32], out: &mut [f32]) {
    if fast { rms_fast(input, weight, out, EPSILON) } else { rms_f64(input, weight, out, EPSILON) }
}

fn rms3_in_place(fast: bool, x: &mut [f32], weight: &[f32]) {
    if fast { rms_in_place_fast(x, weight, EPSILON) } else { rms_f64_in_place(x, weight, EPSILON) }
}

fn env_set(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

#[derive(Debug)]
struct Layer {
    kind: Kind,
    slots: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
    conv: Vec<f32>,
    /// ShortConv taps, tap-major (`[FILTER][WIDTH]`).
    kernel_t: Vec<f32>,
    norms: usize,
    matrices: usize,
}

struct Rotary {
    cosine: [f32; HEAD_DIM / 2],
    sine: [f32; HEAD_DIM / 2],
}

impl Rotary {
    fn new(inverse: &[f32], position: usize) -> Self {
        let mut r = Rotary { cosine: [0.0; HEAD_DIM / 2], sine: [0.0; HEAD_DIM / 2] };
        for i in 0..HEAD_DIM / 2 {
            let (s, c) = dx_uapi::sincosf(position as f32 * inverse[i]);
            r.cosine[i] = c;
            r.sine[i] = s;
        }
        r
    }

    fn apply(&self, v: &mut [f32]) {
        let (lo, hi) = v.split_at_mut(HEAD_DIM / 2);
        for i in 0..HEAD_DIM / 2 {
            let (a, b) = (lo[i], hi[i]);
            lo[i] = a * self.cosine[i] - b * self.sine[i];
            hi[i] = b * self.cosine[i] + a * self.sine[i];
        }
    }
}

fn host_elements() -> usize {
    (LAYERS * 4 + 1) * WIDTH + 13 * FILTER * WIDTH + 11 * 2 * HEAD_DIM + HEAD_DIM
}

fn dense_elements() -> usize {
    (0..LAYERS).map(|i| WIDTH * (operator_rows(i) + WIDTH + 3 * FFN)).sum()
}

/// LFM3 decoder on the NPU, or the FP32 host reference with `fp32`.
#[derive(Debug)]
pub struct Lfm3 {
    context: usize,
    embedding: Table16,
    host: Vec<f32>,
    graphs: Vec<Projection>,
    scales: Vec<f32>,
    dense: Option<MappedFloats>,
    backend: Option<Backend>,
    layers: Vec<Layer>,
    final_norm: usize,
    inv_freq: usize,
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    operator_in: Vec<f32>,
    operator_out: Vec<f32>,
    projected: Vec<f32>,
    gate_up: Vec<f32>,
    product: Vec<f32>,
    logits: Vec<f32>,
    probabilities: Vec<f32>,
    scaled: Vec<f32>,
    head_padded: Vec<f32>,
    graph: usize,
    scale: usize,
    next_position: usize,
    cache_bytes: u64,
    head_shards: usize,
    head_first: usize,
    /// Scale offset of the first LM-head shard.
    head_scale: usize,
    batch_head: bool,
    /// Per graph: the first graph of a K-split down pair.
    pair_head: Vec<bool>,
    /// Each layer's feed-forward block is one fused graph.
    fused_ffn: bool,
    /// Fused feed-forward blocks run as intermediate-dimension slices (`lXX_ffn_tT_J`): per
    /// graph index, `(group, slices)` when a slice group starts there.
    ffn_slices: Vec<Option<(usize, usize)>>,
    /// Each convolution layer's ShortConv operator is one fused graph.
    fused_conv: bool,
    prefill: Prefill,
    conv_sum: Vec<f32>,
    double_attention: bool,
    scalar_silu: bool,
    /// Norms in f32 with fused lanes instead of f64 ([`Numerics::Fast`]).
    fast: bool,
    pool: Option<rayon::ThreadPool>,
    profiler: Option<Arc<Profiler>>,
    graph_names: Vec<String>,
    cur_pos: Option<u32>,
}

#[derive(Clone, Copy)]
enum Buf {
    Normalized,
    OperatorIn(usize),
    OperatorOut,
    Projected,
    GateUp,
    Product,
    Logits,
}

impl Lfm3 {
    /// `prefill` loads the `pXX_*` batched-prefill graphs when the graph directory has them;
    /// without it they stay on disk and take no device memory.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pack: &Path,
        graph_dir: &Path,
        fp32: Option<&Path>,
        context: usize,
        submission: Submission,
        spin_us: u32,
        use_batch: bool,
        prefill_graphs: bool,
    ) -> Result<Self> {
        if !(1..=MAX_CONTEXT).contains(&context) {
            return Err(Error::invalid("context exceeds LFM3 limits"));
        }
        let embed = pack.join("embed.bf16");
        let embedding = Table16::open(&embed, VOCAB, WIDTH).map_err(|_| bad_file(&embed))?;
        let host_file = pack.join("host.f32");
        let host = floats(&host_file, host_elements()).map_err(|_| bad_file(&host_file))?;
        let (mut graphs_list, mut scales, mut dense, mut head_shards, mut head_first) =
            (Vec::new(), Vec::new(), None, 0, 0);
        let (mut head_scale, mut pair_head, mut prefill) = (0, Vec::new(), Prefill::default());
        let (mut fused_ffn, mut fused_conv) = (false, false);
        match fp32 {
            None => {
                let plan = layout(&pack.join("layout.txt"))?;
                head_shards = plan.head_shards;
                graphs_list = graphs(pack, graph_dir)?;
                head_first = graphs_list.len() - head_shards;
                let count = graphs_list.iter().map(|g| g.input + g.output).sum();
                let file = pack.join("scales.f32");
                scales = positive(&file, count).map_err(|_| bad_file(&file))?;
                // Prefill graphs built for another pack (the deployed INT8 one) next to decode graphs
                // with their own scales: the pack's prefill_scales.f32, or LFM3_PREFILL_SCALES naming
                // that pack's scales.f32.
                let file = match std::env::var_os("LFM3_PREFILL_SCALES") {
                    Some(path) => Some(PathBuf::from(path)),
                    None => Some(pack.join("prefill_scales.f32")).filter(|f| f.exists()),
                };
                if let Some(file) = file {
                    prefill.scales = Some(positive(&file, count).map_err(|_| bad_file(&file))?);
                }
                head_scale = graphs_list[..head_first].iter().map(|g| g.input + g.output).sum();
                if graph_dir.join("l00_ffn.dxnn").exists() && !env_set("LFM3_NO_FUSED") {
                    if plan.mlp_shards != 1 {
                        return Err(Error::runtime("fused feed-forward graphs need one gate_up graph per layer"));
                    }
                    // lXX_gate_up and lXX_down give way to lXX_ffn (WIDTH in, WIDTH out)
                    let mut list = Vec::with_capacity(graphs_list.len() - LAYERS);
                    for (i, g) in graphs_list.iter().enumerate() {
                        let stem = g.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        if i < head_first && stem.ends_with("_gate_up") {
                            let t = decode_tiles("ffn");
                            let slice = |j: usize| graph_dir.join(format!("{}_ffn_t{t}_{j}.dxnn", &stem[..3]));
                            if t > 1 && slice(0).exists() {
                                // T slices over the intermediate dimension, summed on the host
                                for j in 0..t {
                                    list.push(Projection {
                                        path: slice(j),
                                        input: WIDTH,
                                        output: WIDTH,
                                        padded: WIDTH,
                                    });
                                }
                                continue;
                            }
                            let path = graph_dir.join(format!("{}_ffn.dxnn", &stem[..3]));
                            list.push(Projection { path, input: WIDTH, output: WIDTH, padded: WIDTH });
                        } else if !(i < head_first && stem.ends_with("_down")) {
                            list.push(g.clone());
                        }
                    }
                    head_first -= graphs_list.len() - list.len();
                    graphs_list = list;
                    fused_ffn = true;
                }
                if graph_dir.join("l00_conv.dxnn").exists()
                    && !env_set("LFM3_NO_FUSED")
                    && !env_set("LFM3_NO_FUSED_CONV")
                {
                    // a convolution layer's operator_in and operator_out give way to lXX_conv
                    // ([x | FILTER - 1 rows of B*x] in, [y | B*x] out)
                    let mut list = Vec::with_capacity(graphs_list.len());
                    for (i, g) in graphs_list.iter().enumerate() {
                        let stem = g.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        let layer = stem.get(1..3).and_then(|n| n.parse::<usize>().ok());
                        let conv = i < head_first && layer.is_some_and(|l| kind(l) == Kind::Convolution);
                        if conv && stem.ends_with("_operator_in") {
                            let path = graph_dir.join(format!("{}_conv.dxnn", &stem[..3]));
                            list.push(Projection { path, input: FILTER * WIDTH, output: 2 * WIDTH, padded: 2 * WIDTH });
                        } else if !(conv && stem.ends_with("_operator_out")) {
                            list.push(g.clone());
                        }
                    }
                    head_first -= graphs_list.len() - list.len();
                    graphs_list = list;
                    fused_conv = true;
                }
                let fused = fused_ffn || fused_conv;
                if graph_dir.join("l00_downA.dxnn").exists() && !env_set("LFM3_NO_PAIR") && !fused {
                    let mut list = Vec::with_capacity(graphs_list.len() + LAYERS);
                    for (i, g) in graphs_list.iter().enumerate() {
                        let stem = g.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        if i < head_first && stem.len() == 8 && stem.ends_with("_down") {
                            let pair = |suffix: &str| graph_dir.join(format!("{stem}{suffix}.dxnn"));
                            list.push(Projection { path: pair("A"), input: 0, ..g.clone() });
                            list.push(Projection { path: pair("B"), input: 0, output: 0, padded: 0 });
                            pair_head.extend([true, false]);
                        } else {
                            list.push(g.clone());
                            pair_head.push(false);
                        }
                    }
                    head_first += list.len() - graphs_list.len();
                    graphs_list = list;
                }
                // Prefill graphs also load next to fused decode graphs: the prompt runs batched, then
                // decoding continues on the fused graphs from the same KV caches and B*x rings.
                // A folder with prefill graphs has p00_operator_in whole or as its first output tile.
                let operator_in_tiles = prefill_tiles("operator_in");
                let has_prefill = graph_dir.join("p00_operator_in.dxnn").exists()
                    || (operator_in_tiles > 1
                        && graph_dir.join(format!("p00_operator_in_t{operator_in_tiles}_0.dxnn")).exists());
                if prefill_graphs && has_prefill && !env_set("LFM3_NO_PREFILL") {
                    if plan.mlp_shards != 1 {
                        return Err(Error::runtime("batched prefill needs one gate_up graph per layer"));
                    }
                    let decode = graphs(pack, graph_dir)?;
                    let mut offset = 0;
                    // Two-plane fused feed-forward prefill slices and their per-layer grid constants.
                    let ffn_t = prefill_tiles("ffn");
                    let manifest = graph_dir.join("pffn_manifest.json");
                    let fused_ffn_prefill = ffn_t > 1 && graph_dir.join(format!("p00_ffn_t{ffn_t}_0.dxnn")).exists();
                    let manifest = if fused_ffn_prefill {
                        let text = std::fs::read_to_string(&manifest).map_err(|_| bad_file(&manifest))?;
                        Some(dx_rt::Json::parse(&text).map_err(|_| bad_file(&manifest))?)
                    } else {
                        None
                    };
                    for i in 0..LAYERS {
                        let mut graph_ids = [0; 4];
                        let mut scale_ids = [0; 4];
                        let mut fused = None;
                        if let Some(m) = &manifest {
                            let l = m.get(&format!("l{i:02}")).map_err(|_| bad_file(graph_dir))?;
                            let (inv_x, k) = (l.get("inv_x").and_then(|v| v.f64()), l.get("k").and_then(|v| v.f64()));
                            let (Ok(inv_x), Ok(k)) = (inv_x, k) else {
                                return Err(Error::runtime(format!(
                                    "feed-forward prefill constants missing for layer {i}"
                                )));
                            };
                            let first = graphs_list.len();
                            for j in 0..ffn_t {
                                let path = graph_dir.join(format!("p{i:02}_ffn_t{ffn_t}_{j}.dxnn"));
                                graphs_list.push(Projection { path, input: 0, output: 0, padded: 0 });
                            }
                            prefill.specs.push((first, ffn_t));
                            fused = Some(FusedPrefillFfn {
                                first,
                                slices: ffn_t,
                                group: None,
                                inv_x: inv_x as f32,
                                k: k as f32,
                            });
                        }
                        prefill.ffn.push(fused);
                        for (k, kind) in PREFILL_KINDS.iter().enumerate() {
                            let g = &decode[i * 4 + k];
                            scale_ids[k] = offset;
                            offset += g.input + g.output;
                            if fused.is_some() && k >= 2 {
                                graph_ids[k] = usize::MAX; // gate/up and down run in the fused slices
                                continue;
                            }
                            graph_ids[k] = graphs_list.len();
                            let stem = format!("p{i:02}{kind}");
                            let tiles = prefill_tiles(&kind[1..]);
                            let tile = |j: usize| graph_dir.join(format!("{stem}_t{tiles}_{j}.dxnn"));
                            if tiles > 1 && tile(0).exists() {
                                prefill.specs.push((graph_ids[k], tiles));
                                for j in 0..tiles {
                                    graphs_list.push(Projection { path: tile(j), input: 0, output: 0, padded: 0 });
                                }
                            } else {
                                graphs_list.push(Projection {
                                    path: graph_dir.join(format!("{stem}.dxnn")),
                                    input: 0,
                                    output: 0,
                                    padded: 0,
                                });
                            }
                        }
                        prefill.graph.push(graph_ids);
                        prefill.scale.push(scale_ids);
                    }
                }
            }
            Some(path) => dense = Some(MappedFloats::open(path, dense_elements()).map_err(|_| bad_file(path))?),
        }
        let mut layers = Vec::with_capacity(LAYERS);
        let (mut norm, mut offset, mut cache_bytes) = (0, 0, 0u64);
        for i in 0..LAYERS {
            let k = kind(i);
            let slots = if k == Kind::Sliding { context.min(WINDOW) } else { context };
            let mut layer = Layer {
                kind: k,
                slots,
                keys: Vec::new(),
                values: Vec::new(),
                conv: Vec::new(),
                kernel_t: Vec::new(),
                norms: norm,
                matrices: offset,
            };
            norm += 4 * WIDTH;
            if k == Kind::Convolution {
                layer.conv = vec![0.0; FILTER * WIDTH];
                let taps = &host[norm..norm + FILTER * WIDTH];
                layer.kernel_t = (0..FILTER * WIDTH).map(|j| taps[j % WIDTH * FILTER + j / WIDTH]).collect();
                norm += FILTER * WIDTH;
            } else {
                layer.keys = vec![0.0; slots * KV_WIDTH];
                layer.values = vec![0.0; slots * KV_WIDTH];
                cache_bytes += (2 * layer.keys.len() * 4) as u64;
                norm += 2 * HEAD_DIM;
            }
            offset += WIDTH * (operator_rows(i) + WIDTH + 3 * FFN);
            layers.push(layer);
        }
        let mut model = Self {
            context,
            embedding,
            host,
            graphs: graphs_list,
            scales,
            dense,
            backend: None,
            layers,
            final_norm: norm,
            inv_freq: norm + WIDTH,
            hidden: vec![0.0; WIDTH],
            normalized: vec![0.0; WIDTH],
            operator_in: vec![0.0; 3 * WIDTH],
            operator_out: vec![0.0; WIDTH],
            projected: vec![0.0; WIDTH],
            gate_up: vec![0.0; 2 * FFN],
            product: vec![0.0; FFN],
            logits: vec![0.0; VOCAB],
            probabilities: vec![0.0; context * HEADS],
            scaled: vec![0.0; FFN],
            head_padded: Vec::new(),
            graph: 0,
            scale: 0,
            next_position: 0,
            cache_bytes,
            head_shards,
            head_first,
            head_scale,
            batch_head: false,
            pair_head,
            fused_ffn,
            ffn_slices: Vec::new(),
            fused_conv,
            prefill,
            conv_sum: vec![0.0; WIDTH],
            double_attention: false,
            scalar_silu: false,
            fast: false,
            pool: None,
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
        };
        if model.dense.is_none() {
            // Feed-forward slice groups start at each lXX_ffn_tT_0 in the final graph list.
            let mut ffn_specs = Vec::new();
            for (i, g) in model.graphs.iter().enumerate() {
                let stem = g.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                let slices = stem
                    .strip_suffix("_0")
                    .and_then(|s| s.split_once("_ffn_t"))
                    .and_then(|(_, t)| t.parse::<usize>().ok());
                if let Some(t) = slices.filter(|&t| t > 1) {
                    ffn_specs.push((i, t));
                }
            }
            let specs: Vec<(usize, usize)> = ffn_specs.iter().chain(&model.prefill.specs).copied().collect();
            let backend = Backend::with_groups(&model.graphs, &specs, submission, spin_us)?;
            model.ffn_slices = vec![None; model.graphs.len()];
            for &(first, t) in &ffn_specs {
                model.ffn_slices[first] = backend.session.group_of(first).map(|id| (id, t));
            }
            let groups: Vec<[Option<usize>; 4]> = model
                .prefill
                .graph
                .iter()
                .map(|ids| ids.map(|first| if first == usize::MAX { None } else { backend.session.group_of(first) }))
                .collect();
            model.prefill.group = groups;
            for f in model.prefill.ffn.iter_mut().flatten() {
                f.group = backend.session.group_of(f.first);
            }
            if let Some(first) = model.prefill.graph.first() {
                let rows = backend.session.model(first[0])?.inputs.first().map_or(0, |t| t.rows);
                if rows == 0 {
                    return Err(Error::runtime("unexpected LFM3 prefill graph"));
                }
                let p = &mut model.prefill;
                p.rows = rows;
                (p.h, p.n, p.b, p.p) = (
                    vec![0.0; rows * WIDTH],
                    vec![0.0; rows * WIDTH],
                    vec![0.0; rows * WIDTH],
                    vec![0.0; rows * WIDTH],
                );
                (p.a, p.gu, p.pr, p.gain) =
                    (vec![0.0; rows * 3 * WIDTH], vec![0.0; rows * 2 * FFN], vec![0.0; rows * FFN], vec![0.0; rows]);
            }
            if use_batch && head_shards > 1 && backend.batch_limit(head_first, head_shards)? > 1 {
                let offset = model.head_scale;
                let first_in = &model.scales[offset..offset + WIDTH];
                let (mut cursor, mut shared, mut total) = (offset, true, 0);
                for g in &model.graphs[head_first..] {
                    shared &= model.scales[cursor..cursor + g.input]
                        .iter()
                        .zip(first_in)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    cursor += g.input + g.output;
                    total += g.padded;
                }
                if shared {
                    model.batch_head = true;
                    model.head_padded = vec![0.0; total];
                }
            }
            model.backend = Some(backend);
        }
        Ok(model)
    }

    fn buf(&mut self, b: Buf) -> &mut [f32] {
        match b {
            Buf::Normalized => &mut self.normalized,
            Buf::OperatorIn(n) => &mut self.operator_in[..n],
            Buf::OperatorOut => &mut self.operator_out,
            Buf::Projected => &mut self.projected,
            Buf::GateUp => &mut self.gate_up,
            Buf::Product => &mut self.product,
            Buf::Logits => &mut self.logits,
        }
    }

    /// Run consecutive projection graphs until `output` is filled.
    fn project(&mut self, input: Buf, output: Buf, weight: &mut usize, time: &mut Timing) -> Result<()> {
        let n_in = self.buf(input).len();
        let n_out = self.buf(output).len();
        if self.dense.is_some() {
            let src: Vec<f32> = self.buf(input).to_vec();
            let w = self.dense.as_ref().expect("dense reference").values();
            let rows: Vec<f32> =
                (0..n_out).map(|i| dot_f64(&src, &w[*weight + i * n_in..*weight + (i + 1) * n_in])).collect();
            self.buf(output).copy_from_slice(&rows);
            *weight += n_in * n_out;
            return Ok(());
        }
        let mut done = 0;
        while done < n_out {
            let spec = self.graphs.get(self.graph).ok_or_else(|| Error::runtime("invalid LFM3 projection split"))?;
            let (rows, spec_in, padded) = (spec.output, spec.input, spec.padded);
            if self.pair_head.get(self.graph) == Some(&true) {
                if n_in != FFN || rows != n_out || !matches!((input, output), (Buf::Product, Buf::Projected)) {
                    return Err(Error::runtime("unexpected LFM3 down pair shape"));
                }
                let (in_scale, out_scale) = self.scales[self.scale..self.scale + n_in + rows].split_at(n_in);
                let (src, out) = (&self.product, &mut self.projected);
                let gain = Cell::new(0.0f32);
                let prof_start = self.profiler.as_deref().map(Profiler::now_us);
                let start = Instant::now();
                let backend = self.backend.as_mut().expect("NPU backend");
                let fw_ms = backend.run_pair(
                    self.graph,
                    rows,
                    |dst| gain.set(normalize(src, in_scale, dst)),
                    |a, b| {
                        let g = gain.get();
                        for (((o, &a), &b), &s) in out.iter_mut().zip(a).zip(b).zip(out_scale) {
                            *o = (a + b) * (s * g);
                        }
                    },
                )?;
                let wall_ms = ms(start);
                time.device += fw_ms;
                time.runtime += wall_ms;
                if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
                    let (wb, rb, ib) = sum_graph_bytes(&backend.session, self.graph, 2);
                    let name = self.graph_names.get(self.graph).map_or("down_pair", String::as_str);
                    p.record_npu_call_with_bytes(
                        name,
                        s_us,
                        wall_ms * 1000.0,
                        fw_ms * 1000.0,
                        wb,
                        rb,
                        ib,
                        true,
                        2,
                        self.cur_pos,
                    );
                }
                self.graph += 2;
                self.scale += n_in + rows;
                done += rows;
                continue;
            }
            if rows > n_out - done || spec_in != n_in {
                return Err(Error::runtime("unexpected LFM3 projection shape"));
            }
            let src: &[f32] = match input {
                Buf::Normalized => &self.normalized,
                Buf::OperatorOut => &self.operator_out,
                Buf::Product => &self.product,
                _ => return Err(Error::runtime("unexpected LFM3 projection input")),
            };
            let out: &mut [f32] = match output {
                Buf::OperatorIn(n) => &mut self.operator_in[..n],
                Buf::Projected => &mut self.projected,
                Buf::GateUp => &mut self.gate_up,
                Buf::Logits => &mut self.logits,
                _ => return Err(Error::runtime("unexpected LFM3 projection output")),
            };
            let (in_scale, out_scale) = self.scales[self.scale..self.scale + n_in + rows].split_at(n_in);
            let gain = Cell::new(0.0f32);
            let prof_start = self.profiler.as_deref().map(Profiler::now_us);
            let start = Instant::now();
            let backend = self.backend.as_mut().expect("NPU backend");
            let fw_ms = backend.run_with(
                self.graph,
                padded,
                |dst| gain.set(normalize(src, in_scale, dst)),
                |y| {
                    let g = gain.get();
                    for ((o, &p), &s) in out[done..done + rows].iter_mut().zip(&y[..rows]).zip(out_scale) {
                        *o = p * (s * g);
                    }
                },
            )?;
            let wall_ms = ms(start);
            time.device += fw_ms;
            time.runtime += wall_ms;
            if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
                let name = self.graph_names.get(self.graph).map_or("lfm3_proj", String::as_str);
                p.record_npu_call(name, s_us, wall_ms * 1000.0, fw_ms * 1000.0, false, 1, self.cur_pos);
            }
            self.graph += 1;
            self.scale += n_in + rows;
            done += rows;
        }
        Ok(())
    }

    /// One layer's feed-forward block in its fused graph: input = normalized state times the
    /// gate/up input scales, output = the block output. Skips the gate/up and down scale blocks.
    fn run_fused_ffn(&mut self, time: &mut Timing) -> Result<()> {
        let in_scale = &self.scales[self.scale..self.scale + WIDTH];
        let (src, out) = (&self.normalized, &mut self.projected);
        let prof_start = self.profiler.as_deref().map(Profiler::now_us);
        let start = Instant::now();
        let backend = self.backend.as_mut().expect("NPU backend");
        if let Some(&Some((id, slices))) = self.ffn_slices.get(self.graph) {
            // One EXEC_BATCH over the slices; each returns a partial block output, summed in order.
            let bad = || Error::runtime("unexpected LFM3 feed-forward slice I/O");
            let x: Vec<f32> = src.iter().zip(in_scale).map(|(&x, &s)| x * s).collect();
            let (us, ()) = backend.session.run_group_with(
                id,
                |m, buf| {
                    let t = m.inputs.first().ok_or_else(bad)?;
                    if m.inputs.len() != 1 || t.dtype != DType::F32 || t.elements() != WIDTH {
                        return Err(bad());
                    }
                    t.pack_f32(&x, buf).map_err(Error::from)
                },
                |models, buf, offsets| {
                    out.fill(0.0);
                    for (m, &base) in models.iter().zip(offsets) {
                        let o = m.outputs.first().ok_or_else(bad)?;
                        if m.outputs.len() != 1 || o.dtype != DType::F32 || o.rows != 1 || o.channels != WIDTH {
                            return Err(bad());
                        }
                        let at = base + o.offset as usize;
                        let y: &[f32] = bytemuck::try_cast_slice(buf.get(at..at + WIDTH * 4).ok_or_else(bad)?)
                            .map_err(|_| bad())?;
                        for (d, &v) in out.iter_mut().zip(y) {
                            *d += v;
                        }
                    }
                    Ok(())
                },
            )?;
            let wall_ms = ms(start);
            time.device += us as f64 / 1000.0;
            time.runtime += wall_ms;
            if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
                let (wb, rb, ib) = sum_graph_bytes(&backend.session, self.graph, slices);
                let name = self.graph_names.get(self.graph).map_or("ffn_slices", String::as_str);
                p.record_npu_call_with_bytes(
                    name,
                    s_us,
                    wall_ms * 1000.0,
                    us as f64,
                    wb,
                    rb,
                    ib,
                    true,
                    slices as u32,
                    self.cur_pos,
                );
            }
            self.graph += slices;
            self.scale += (WIDTH + 2 * FFN) + (FFN + WIDTH);
            return Ok(());
        }
        let fw_ms = backend.run_with(
            self.graph,
            WIDTH,
            |dst| {
                for ((d, &x), &s) in dst.iter_mut().zip(src).zip(in_scale) {
                    *d = x * s;
                }
            },
            |y| out.copy_from_slice(&y[..WIDTH]),
        )?;
        let wall_ms = ms(start);
        time.device += fw_ms;
        time.runtime += wall_ms;
        if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
            let name = self.graph_names.get(self.graph).map_or("fused_ffn", String::as_str);
            p.record_npu_call(name, s_us, wall_ms * 1000.0, fw_ms * 1000.0, false, 1, self.cur_pos);
        }
        self.graph += 1;
        self.scale += (WIDTH + 2 * FFN) + (FFN + WIDTH);
        Ok(())
    }

    /// One convolution layer's ShortConv operator in its fused graph: input = [normalized state
    /// times the in_proj input scales | B*x of positions p - 6 .. p - 1 (zero before the start)],
    /// output = [operator output | B*x of p], kept in the layer's ring. Skips the operator_in and
    /// operator_out scale blocks.
    fn run_fused_conv(&mut self, index: usize, position: usize, time: &mut Timing) -> Result<()> {
        let in_scale = &self.scales[self.scale..self.scale + WIDTH];
        let ring = &self.layers[index].conv;
        let (src, out, bx) = (&self.normalized, &mut self.projected, &mut self.conv_sum);
        let prof_start = self.profiler.as_deref().map(Profiler::now_us);
        let start = Instant::now();
        let backend = self.backend.as_mut().expect("NPU backend");
        let fw_ms = backend.run_with(
            self.graph,
            2 * WIDTH,
            |dst| {
                let (x, state) = dst.split_at_mut(WIDTH);
                for ((d, &x), &s) in x.iter_mut().zip(src).zip(in_scale) {
                    *d = x * s;
                }
                for (j, row) in state[..(FILTER - 1) * WIDTH].as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                    match (position + j + 1).checked_sub(FILTER) {
                        Some(t) => row.copy_from_slice(&ring[t % FILTER * WIDTH..(t % FILTER + 1) * WIDTH]),
                        None => row.fill(0.0),
                    }
                }
            },
            |y| {
                out.copy_from_slice(&y[..WIDTH]);
                bx.copy_from_slice(&y[WIDTH..2 * WIDTH]);
            },
        )?;
        let slot = position % FILTER * WIDTH;
        self.layers[index].conv[slot..slot + WIDTH].copy_from_slice(&self.conv_sum);
        let wall_ms = ms(start);
        time.device += fw_ms;
        time.runtime += wall_ms;
        if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
            let name = self.graph_names.get(self.graph).map_or("fused_conv", String::as_str);
            p.record_npu_call(name, s_us, wall_ms * 1000.0, fw_ms * 1000.0, false, 1, self.cur_pos);
        }
        self.graph += 1;
        self.scale += (WIDTH + operator_rows(index)) + (WIDTH + WIDTH);
        Ok(())
    }

    fn project_head_batched(&mut self, time: &mut Timing) -> Result<()> {
        let gain = normalize(&self.normalized, &self.scales[self.scale..self.scale + WIDTH], &mut self.scaled[..WIDTH]);
        let start = Instant::now();
        let (mut fw, mut done, mut offset) = (0.0, 0, 0);
        let backend = self.backend.as_mut().expect("NPU backend");
        while done < self.head_shards {
            let first = self.head_first + done;
            let chunk = backend.batch_limit(first, self.head_shards - done)?;
            let elems: usize = self.graphs[first..first + chunk].iter().map(|g| g.padded).sum();
            let out = &mut self.head_padded[offset..offset + elems];
            let prof_start = self.profiler.as_deref().map(Profiler::now_us);
            let chunk_start = Instant::now();
            let chunk_fw_ms = if chunk > 1 {
                backend.run_shared(first, chunk, &self.scaled[..WIDTH], out)?
            } else {
                backend.run(first, &self.scaled[..WIDTH], out)?
            };
            fw += chunk_fw_ms;
            if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
                let wall_us = ms(chunk_start) * 1000.0;
                if chunk > 1 {
                    let (wb, rb, ib) = sum_graph_bytes(&backend.session, first, chunk);
                    p.record_npu_call_with_bytes(
                        "head_batch",
                        s_us,
                        wall_us,
                        chunk_fw_ms * 1000.0,
                        wb,
                        rb,
                        ib,
                        true,
                        chunk as u32,
                        self.cur_pos,
                    );
                } else {
                    let name = self.graph_names.get(first).map_or("head", String::as_str);
                    p.record_npu_call(name, s_us, wall_us, chunk_fw_ms * 1000.0, false, 1, self.cur_pos);
                }
            }
            done += chunk;
            offset += elems;
        }
        time.head_wall = ms(start);
        time.head_device = fw;
        time.runtime += time.head_wall;
        time.device += time.head_device;
        let (mut out, mut padded) = (0, 0);
        for g in &self.graphs[self.head_first..] {
            self.scale += g.input;
            let scale = &self.scales[self.scale..self.scale + g.output];
            let src = &self.head_padded[padded..padded + g.output];
            for ((o, &p), &s) in self.logits[out..out + g.output].iter_mut().zip(src).zip(scale) {
                *o = p * (s * gain);
            }
            self.scale += g.output;
            out += g.output;
            padded += g.padded;
        }
        self.graph += self.head_shards;
        Ok(())
    }

    /// Gated ShortConv. Taps are summed in ascending order per channel, vectorised over
    /// channels with the tap-major kernel copy.
    fn short_conv(&mut self, index: usize, position: usize) {
        let _g = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::ShortConv,
            "short_conv",
            Some(index as u32),
            Some(position as u32),
        );
        let layer = &mut self.layers[index];
        let slot = position % FILTER * WIDTH;
        let (b, rest) = self.operator_in.split_at(WIDTH);
        for ((s, &b), &x) in layer.conv[slot..slot + WIDTH].iter_mut().zip(b).zip(&rest[WIDTH..2 * WIDTH]) {
            *s = b * x;
        }
        let start = (position + 1).saturating_sub(FILTER);
        let sum = &mut self.conv_sum;
        sum.fill(0.0);
        for t in start..=position {
            let state = &layer.conv[t % FILTER * WIDTH..(t % FILTER + 1) * WIDTH];
            let tap = t + FILTER - 1 - position;
            let kernel = &layer.kernel_t[tap * WIDTH..(tap + 1) * WIDTH];
            for ((s, &x), &k) in sum.iter_mut().zip(state).zip(kernel) {
                *s += x * k;
            }
        }
        for ((o, &g), &s) in self.operator_out.iter_mut().zip(&self.operator_in[WIDTH..2 * WIDTH]).zip(sum.iter()) {
            *o = g * s;
        }
    }

    fn attention(&mut self, index: usize, position: usize, rotary: &Rotary) {
        let fast = self.fast;
        let layer = &mut self.layers[index];
        let norm = &self.host[layer.norms + 4 * WIDTH..layer.norms + 4 * WIDTH + 2 * HEAD_DIM];
        let (query, rest) = self.operator_in.split_at_mut(WIDTH);
        let (key, rest) = rest.split_at_mut(KV_WIDTH);
        let (value, rest) = rest.split_at_mut(KV_WIDTH);
        let gates = &rest[..HEADS];
        {
            let _rope = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::Rope,
                "qk_norm_rope",
                Some(index as u32),
                Some(position as u32),
            );
            for q in query.as_chunks_mut::<HEAD_DIM>().0 {
                rms3_in_place(fast, q, &norm[..HEAD_DIM]);
                rotary.apply(q);
            }
            for k in key.as_chunks_mut::<HEAD_DIM>().0 {
                rms3_in_place(fast, k, &norm[HEAD_DIM..]);
                rotary.apply(k);
            }
        }
        let _attn = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::Attention,
            "attention",
            Some(index as u32),
            Some(position as u32),
        );
        // Head-major rings: `slots` rows per KV head.
        for (h, (k, v)) in key.as_chunks::<HEAD_DIM>().0.iter().zip(value.as_chunks::<HEAD_DIM>().0).enumerate() {
            let at = (h * layer.slots + position % layer.slots) * HEAD_DIM;
            layer.keys[at..at + HEAD_DIM].copy_from_slice(k);
            layer.values[at..at + HEAD_DIM].copy_from_slice(v);
        }
        let count = (position + 1).min(layer.slots);
        let start = position + 1 - count;
        if let (Some(pool), false, true) = (&self.pool, self.double_attention, count >= PARALLEL_ATTENTION) {
            let probs = &mut self.probabilities;
            attend_lfm3_f32_on(
                pool,
                query,
                &layer.keys,
                &layer.values,
                gates,
                count,
                probs,
                &mut self.operator_out,
                KV_HEADS,
                layer.slots,
                start,
            );
            return;
        }
        let attend = if self.double_attention { attend_lfm3 } else { attend_lfm3_f32 };
        let rows = if self.double_attention { count } else { count * GROUP };
        attend(
            query,
            &layer.keys,
            &layer.values,
            gates,
            &mut self.probabilities[..rows],
            &mut self.operator_out,
            KV_HEADS,
            layer.slots,
            start,
        );
    }

    /// The token mixers of `count` prefill rows (ShortConv or attention, from `prefill.a` into
    /// `prefill.b`) with the rows spread over the pool. Each row does the arithmetic of
    /// `short_conv` / `attention` in the same order, so the results are those of the row-by-row
    /// loop. Returns false (nothing done) without a pool, or when a sliding-window ring would wrap
    /// inside the batch (a later row's key/value would overwrite a slot an earlier row still reads).
    fn prefill_mixer_rows(&mut self, i: usize, first: usize, count: usize) -> bool {
        let Some(pool) = self.pool.as_ref() else { return false };
        let (fast, double) = (self.fast, self.double_attention);
        let layer = &mut self.layers[i];
        let (a, b) = (&mut self.prefill.a, &mut self.prefill.b);
        match layer.kind {
            Kind::Convolution => {
                // B*x of every row first; a row's sum reads the batch's own rows and, for positions
                // before `first`, the ring, which this batch only updates afterwards.
                let mut bx = vec![0.0f32; count * WIDTH];
                pool.install(|| {
                    bx.par_chunks_mut(WIDTH).enumerate().for_each(|(r, d)| {
                        let row = &a[r * 3 * WIDTH..r * 3 * WIDTH + 3 * WIDTH];
                        for ((d, &b), &x) in d.iter_mut().zip(&row[..WIDTH]).zip(&row[2 * WIDTH..]) {
                            *d = b * x;
                        }
                    });
                    let (ring, kernel) = (&layer.conv, &layer.kernel_t);
                    b.par_chunks_mut(WIDTH).take(count).enumerate().for_each(|(r, out)| {
                        let position = first + r;
                        let mut sum = vec![0.0f32; WIDTH];
                        for t in (position + 1).saturating_sub(FILTER)..=position {
                            let state = if t >= first {
                                &bx[(t - first) * WIDTH..(t - first + 1) * WIDTH]
                            } else {
                                &ring[t % FILTER * WIDTH..(t % FILTER + 1) * WIDTH]
                            };
                            let tap = t + FILTER - 1 - position;
                            for ((s, &x), &k) in sum.iter_mut().zip(state).zip(&kernel[tap * WIDTH..(tap + 1) * WIDTH])
                            {
                                *s += x * k;
                            }
                        }
                        let gate = &a[r * 3 * WIDTH + WIDTH..r * 3 * WIDTH + 2 * WIDTH];
                        for ((o, &g), &s) in out.iter_mut().zip(gate).zip(&sum) {
                            *o = g * s;
                        }
                    });
                });
                for (r, row) in bx.as_chunks::<WIDTH>().0.iter().enumerate() {
                    let slot = (first + r) % FILTER * WIDTH;
                    layer.conv[slot..slot + WIDTH].copy_from_slice(row);
                }
                true
            }
            kind => {
                if first + count > layer.slots {
                    return false;
                }
                let base = if kind == Kind::Full { self.inv_freq } else { self.inv_freq + HEAD_DIM / 2 };
                let inverse = &self.host[base..base + HEAD_DIM / 2];
                let norm = &self.host[layer.norms + 4 * WIDTH..layer.norms + 4 * WIDTH + 2 * HEAD_DIM];
                let rows = operator_rows(i);
                pool.install(|| {
                    a.par_chunks_mut(3 * WIDTH).take(count).enumerate().for_each(|(r, row)| {
                        let rotary = Rotary::new(inverse, first + r);
                        let (query, rest) = row[..rows].split_at_mut(WIDTH);
                        for q in query.as_chunks_mut::<HEAD_DIM>().0 {
                            rms3_in_place(fast, q, &norm[..HEAD_DIM]);
                            rotary.apply(q);
                        }
                        for k in rest[..KV_WIDTH].as_chunks_mut::<HEAD_DIM>().0 {
                            rms3_in_place(fast, k, &norm[HEAD_DIM..]);
                            rotary.apply(k);
                        }
                    })
                });
                for r in 0..count {
                    let position = first + r;
                    let row = &a[r * 3 * WIDTH + WIDTH..r * 3 * WIDTH + WIDTH + 2 * KV_WIDTH];
                    let (key, value) = row.split_at(KV_WIDTH);
                    for (h, (k, v)) in
                        key.as_chunks::<HEAD_DIM>().0.iter().zip(value.as_chunks::<HEAD_DIM>().0).enumerate()
                    {
                        let at = (h * layer.slots + position % layer.slots) * HEAD_DIM;
                        layer.keys[at..at + HEAD_DIM].copy_from_slice(k);
                        layer.values[at..at + HEAD_DIM].copy_from_slice(v);
                    }
                }
                let (keys, values, slots) = (&layer.keys, &layer.values, layer.slots);
                let a = &*a;
                pool.install(|| {
                    b.par_chunks_mut(WIDTH).take(count).enumerate().for_each(|(r, out)| {
                        let position = first + r;
                        let row = &a[r * 3 * WIDTH..r * 3 * WIDTH + rows];
                        let (query, gates) = (&row[..WIDTH], &row[WIDTH + 2 * KV_WIDTH..WIDTH + 2 * KV_WIDTH + HEADS]);
                        let live = (position + 1).min(slots);
                        let start = position + 1 - live;
                        if double {
                            let mut probs = vec![0.0f32; live];
                            attend_lfm3(query, keys, values, gates, &mut probs, out, KV_HEADS, slots, start);
                        } else {
                            let mut probs = vec![0.0f32; live * GROUP];
                            attend_lfm3_f32(query, keys, values, gates, &mut probs, out, KV_HEADS, slots, start);
                        }
                    })
                });
                true
            }
        }
    }

    fn swiglu(scalar: bool, gate_up: &[f32], product: &mut [f32]) {
        let (gate, up) = gate_up.split_at(FFN);
        if scalar {
            for ((p, &g), &u) in product.iter_mut().zip(gate).zip(up) {
                *p = (g / (1.0 + (-g).exp())) * u;
            }
        } else {
            swiglu_lfm3(gate, &up[..FFN], product);
        }
    }

    /// Final norm and LM head for the hidden state in `hidden`.
    fn head_logits(&mut self, time: &mut Timing) -> Result<()> {
        self.graph = self.head_first;
        self.scale = self.head_scale;
        self.predict_next(time)
    }

    fn rotary(&self, kind: Kind, position: usize) -> Rotary {
        let base = if kind == Kind::Full { self.inv_freq } else { self.inv_freq + HEAD_DIM / 2 };
        Rotary::new(&self.host[base..base + HEAD_DIM / 2], position)
    }

    fn residual(&mut self, norm: usize) {
        let _g = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::RmsNorm,
            "rms_norm_residual",
            None,
            self.cur_pos,
        );
        let fast = self.fast;
        rms3_in_place(fast, &mut self.projected, &self.host[norm..norm + WIDTH]);
        for (h, &p) in self.hidden.iter_mut().zip(&self.projected) {
            *h += p;
        }
    }

    fn predict_next(&mut self, time: &mut Timing) -> Result<()> {
        let fast = self.fast;
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "final_rms_norm",
                None,
                self.cur_pos,
            );
            rms3(fast, &self.hidden, &self.host[self.final_norm..self.final_norm + WIDTH], &mut self.normalized);
        }
        if self.dense.is_some() {
            for id in 0..VOCAB {
                self.logits[id] = dot_bf16(&self.normalized, self.embedding.row(id));
            }
        } else if self.batch_head {
            self.project_head_batched(time)?;
        } else {
            let start = Instant::now();
            let body = time.device;
            let mut unused = 0;
            self.project(Buf::Normalized, Buf::Logits, &mut unused, time)?;
            time.head_wall = ms(start);
            time.head_device = time.device - body;
        }
        Ok(())
    }
}

impl Lfm3 {
    /// One layer for `count` prefill rows at positions `first..`.
    fn prefill_layer(&mut self, i: usize, first: usize, count: usize, time: &mut Timing) -> Result<()> {
        let fast = self.fast;
        let (norm, rows) = (self.layers[i].norms, operator_rows(i));
        let (graph, scale, group) = (self.prefill.graph[i], self.prefill.scale[i], self.prefill.group[i]);
        let group_count = |first_g: usize| -> usize {
            self.prefill.specs.iter().find(|&&(f, _)| f == first_g).map_or(1, |&(_, t)| t)
        };
        let (g0_cnt, g1_cnt, g2_cnt, g3_cnt) =
            (group_count(graph[0]), group_count(graph[1]), group_count(graph[2]), group_count(graph[3]));
        let prof = self.profiler.as_deref();
        let gname = |idx: usize| self.graph_names.get(idx).map(String::as_str);
        let session = &mut self.backend.as_mut().expect("NPU backend").session;
        let pool = self.pool.as_ref();
        let p = &mut self.prefill;
        let host = &self.host;
        {
            let _g =
                Profiler::scope_host(prof, HostOpKind::RmsNorm, "rms_norm_prefill", Some(i as u32), Some(first as u32));
            for r in 0..count {
                let row = r * WIDTH..(r + 1) * WIDTH;
                rms3(fast, &p.h[row.clone()], &host[norm..norm + WIDTH], &mut p.n[row]);
            }
        }
        let io = Rows { x: &p.n, xs: WIDTH, k: WIDTH, y: &mut p.a, ys: 3 * WIDTH, n: rows };
        prefill_project(
            session,
            pool,
            graph[0],
            group[0],
            gname(graph[0]),
            g0_cnt,
            prof,
            Some(first as u32),
            &p.scales.as_deref().unwrap_or(&self.scales)[scale[0]..],
            &mut p.gain,
            io,
            count,
            time,
        )?;
        if !self.prefill_mixer_rows(i, first, count) {
            for r in 0..count {
                let position = first + r;
                self.operator_in[..rows].copy_from_slice(&self.prefill.a[r * 3 * WIDTH..r * 3 * WIDTH + rows]);
                match self.layers[i].kind {
                    Kind::Convolution => self.short_conv(i, position),
                    kind => {
                        let rotary = self.rotary(kind, position);
                        self.attention(i, position, &rotary);
                    }
                }
                self.prefill.b[r * WIDTH..(r + 1) * WIDTH].copy_from_slice(&self.operator_out);
            }
        }
        let prof = self.profiler.as_deref();
        let gname = |idx: usize| self.graph_names.get(idx).map(String::as_str);
        let session = &mut self.backend.as_mut().expect("NPU backend").session;
        let pool = self.pool.as_ref();
        let p = &mut self.prefill;
        let io = Rows { x: &p.b, xs: WIDTH, k: WIDTH, y: &mut p.p, ys: WIDTH, n: WIDTH };
        prefill_project(
            session,
            pool,
            graph[1],
            group[1],
            gname(graph[1]),
            g1_cnt,
            prof,
            Some(first as u32),
            &p.scales.as_deref().unwrap_or(&self.scales)[scale[1]..],
            &mut p.gain,
            io,
            count,
            time,
        )?;
        {
            let _g =
                Profiler::scope_host(prof, HostOpKind::RmsNorm, "rms_norm_prefill", Some(i as u32), Some(first as u32));
            for r in 0..count {
                let row = r * WIDTH..(r + 1) * WIDTH;
                let projected = &mut p.p[row.clone()];
                rms3_in_place(fast, projected, &self.host[norm + WIDTH..norm + 2 * WIDTH]);
                for (h, &x) in p.h[row.clone()].iter_mut().zip(projected.iter()) {
                    *h += x;
                }
                rms3(fast, &p.h[row.clone()], &self.host[norm + 2 * WIDTH..norm + 3 * WIDTH], &mut p.n[row]);
            }
        }
        if let Some(f) = p.ffn[i] {
            let in_s = &self.scales[scale[2]..scale[2] + WIDTH];
            prefill_ffn_fused(
                session,
                pool,
                f,
                gname(f.first),
                prof,
                Some(first as u32),
                in_s,
                &p.n,
                count,
                &mut p.p,
                time,
            )?;
            return self.prefill_ffn_residual(i, norm, count);
        }
        let io = Rows { x: &p.n, xs: WIDTH, k: WIDTH, y: &mut p.gu, ys: 2 * FFN, n: 2 * FFN };
        prefill_project(
            session,
            pool,
            graph[2],
            group[2],
            gname(graph[2]),
            g2_cnt,
            prof,
            Some(first as u32),
            &p.scales.as_deref().unwrap_or(&self.scales)[scale[2]..],
            &mut p.gain,
            io,
            count,
            time,
        )?;
        {
            let _g =
                Profiler::scope_host(prof, HostOpKind::SwiGlu, "swiglu_prefill", Some(i as u32), Some(first as u32));
            let (scalar, gate_up) = (self.scalar_silu, &p.gu);
            each_row(pool, &mut p.pr, FFN, count, |r, product| {
                Self::swiglu(scalar, &gate_up[r * 2 * FFN..(r + 1) * 2 * FFN], product);
                Ok(())
            })?;
        }
        let io = Rows { x: &p.pr, xs: FFN, k: FFN, y: &mut p.p, ys: WIDTH, n: WIDTH };
        prefill_project(
            session,
            pool,
            graph[3],
            group[3],
            gname(graph[3]),
            g3_cnt,
            prof,
            Some(first as u32),
            &p.scales.as_deref().unwrap_or(&self.scales)[scale[3]..],
            &mut p.gain,
            io,
            count,
            time,
        )?;
        self.prefill_ffn_residual(i, norm, count)
    }

    /// Post-FFN norm of the block outputs in `prefill.p`, added to the residual rows.
    fn prefill_ffn_residual(&mut self, _layer: usize, norm: usize, count: usize) -> Result<()> {
        let fast = self.fast;
        let p = &mut self.prefill;
        for r in 0..count {
            let row = r * WIDTH..(r + 1) * WIDTH;
            let projected = &mut p.p[row.clone()];
            rms3_in_place(fast, projected, &self.host[norm + 3 * WIDTH..norm + 4 * WIDTH]);
            for (h, &x) in p.h[row].iter_mut().zip(projected.iter()) {
                *h += x;
            }
        }
        Ok(())
    }
}

/// One layer's feed-forward block for `count` prefill rows on the two-plane fused slices: the
/// host builds both INT8 planes on the slices' static grid, the slices run as one group (or one
/// by one with LFM3_PF_FFN_SERIAL=1) and their partial outputs are summed in order into `y`.
#[allow(clippy::too_many_arguments)]
fn prefill_ffn_fused(
    session: &mut Session,
    pool: Option<&rayon::ThreadPool>,
    f: FusedPrefillFfn,
    graph_name: Option<&str>,
    profiler: Option<&Profiler>,
    token_pos: Option<u32>,
    in_s: &[f32],
    x: &[f32],
    count: usize,
    y: &mut [f32],
    time: &mut Timing,
) -> Result<()> {
    let bad = || Error::runtime("unexpected LFM3 feed-forward prefill slice I/O");
    let fill = |m: &Model, buf: &mut [u8]| -> Result<()> {
        let t = m.inputs.first().ok_or_else(bad)?;
        if m.inputs.len() != 1 || t.dtype != DType::I8 || !t.blocked || t.channels != WIDTH || t.rows % 2 != 0 {
            return Err(bad());
        }
        let rows = t.rows / 2;
        let region = buf.get_mut(t.offset as usize..(t.offset + t.bytes) as usize).ok_or_else(bad)?;
        if region.len() != WIDTH * 2 * rows {
            return Err(bad());
        }
        // Each 64-channel block holds the high plane's rows, then the low plane's.
        let grid = TwoPlane { inv_x: f.inv_x, low_scale: f.k };
        fill_blocks(pool, region, 2 * rows * 64, |b, block| {
            let c0 = b * 64;
            let (high, low) = block.split_at_mut(rows * 64);
            for (r, (hi, lo)) in
                high.as_chunks_mut::<64>().0.iter_mut().zip(low.as_chunks_mut::<64>().0.iter_mut()).enumerate()
            {
                if r >= count {
                    hi.fill(0);
                    lo.fill(0);
                    continue;
                }
                let src = &x[r * WIDTH + c0..r * WIDTH + c0 + 64];
                let scale = &in_s[c0..c0 + 64];
                grid.encode_block(src.try_into().unwrap(), scale.try_into().unwrap(), hi, lo);
            }
        });
        Ok(())
    };
    let add = |m: &Model, buf: &[u8], base: usize, y: &mut [f32]| -> Result<()> {
        let o = m.outputs.first().ok_or_else(bad)?;
        if m.outputs.len() != 1 || o.dtype != DType::F32 || o.channels != WIDTH || o.rows < count {
            return Err(bad());
        }
        for r in 0..count {
            let at = base + o.offset as usize + r * o.stride;
            let src: &[f32] =
                bytemuck::try_cast_slice(buf.get(at..at + WIDTH * 4).ok_or_else(bad)?).map_err(|_| bad())?;
            for (d, &v) in y[r * WIDTH..(r + 1) * WIDTH].iter_mut().zip(src) {
                *d += v;
            }
        }
        Ok(())
    };
    y[..count * WIDTH].fill(0.0);
    let prof_start = profiler.map(Profiler::now_us);
    let start = Instant::now();
    match f.group.filter(|_| !env_set("LFM3_PF_FFN_SERIAL")) {
        Some(id) => {
            let (us, ()) = session.run_group_with(id, fill, |models, buf, offsets| {
                // Row r of y = slice 0 + slice 1 + ... in slice order, rows split over the pool.
                let mut parts = Vec::with_capacity(models.len());
                for (m, &base) in models.iter().zip(offsets) {
                    let o = m.outputs.first().ok_or_else(bad)?;
                    if m.outputs.len() != 1 || o.dtype != DType::F32 || o.channels != WIDTH || o.rows < count {
                        return Err(bad());
                    }
                    parts.push((base + o.offset as usize, o.stride));
                }
                each_row(pool, y, WIDTH, count, |r, dst| {
                    for &(base, stride) in &parts {
                        let at = base + r * stride;
                        let src: &[f32] = bytemuck::try_cast_slice(buf.get(at..at + WIDTH * 4).ok_or_else(bad)?)
                            .map_err(|_| bad())?;
                        for (d, &v) in dst.iter_mut().zip(src) {
                            *d += v;
                        }
                    }
                    Ok(())
                })
            })?;
            let wall_ms = ms(start);
            time.device += us as f64 / 1000.0;
            time.runtime += wall_ms;
            if let (Some(p), Some(s_us)) = (profiler, prof_start) {
                let (wb, rb, ib) = sum_graph_bytes(session, f.first, f.slices);
                p.record_npu_call_with_bytes(
                    graph_name.unwrap_or("prefill_ffn_fused"),
                    s_us,
                    wall_ms * 1000.0,
                    us as f64,
                    wb,
                    rb,
                    ib,
                    true,
                    f.slices as u32,
                    token_pos,
                );
            }
            return Ok(());
        }
        None => {
            for j in 0..f.slices {
                let s_start = profiler.map(Profiler::now_us);
                let slice_t = Instant::now();
                let (r, ()) = session.run_raw_with(f.first + j, fill, |m, buf| add(m, buf, 0, y))?;
                let fw_us = f64::from(r.inf_time);
                time.device += fw_us / 1000.0;
                if let (Some(p), Some(s_us)) = (profiler, s_start) {
                    let (wb, rb, ib) = sum_graph_bytes(session, f.first + j, 1);
                    p.record_npu_call_with_bytes(
                        graph_name.unwrap_or("prefill_ffn_slice"),
                        s_us,
                        ms(slice_t) * 1000.0,
                        fw_us,
                        wb,
                        rb,
                        ib,
                        false,
                        1,
                        token_pos,
                    );
                }
            }
        }
    }
    time.runtime += ms(start);
    Ok(())
}

impl Engine for Lfm3 {
    fn context(&self) -> usize {
        self.context
    }

    fn vocab(&self) -> usize {
        VOCAB
    }

    fn stop(&self, token: u32) -> bool {
        token == EOS
    }

    fn output(&self) -> &[f32] {
        &self.logits
    }

    fn residency(&self) -> Residency {
        self.backend.as_ref().map(|b| b.session.residency()).unwrap_or_default()
    }

    fn kv_bytes(&self) -> u64 {
        self.cache_bytes
    }

    fn head_shards(&self) -> usize {
        self.head_shards
    }

    fn head_batched(&self) -> bool {
        self.batch_head
    }

    fn set_numerics(&mut self, numerics: Numerics) {
        self.fast = numerics == Numerics::Fast;
        self.double_attention = numerics == Numerics::Compat30;
        self.scalar_silu = numerics == Numerics::Compat30;
    }

    fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.pool = crate::pool(threads)?;
        Ok(())
    }

    fn set_profiler(&mut self, profiler: Option<Arc<Profiler>>) {
        self.profiler = profiler;
        self.graph_names.clear();
        let (Some(prof), Some(backend)) = (self.profiler.as_deref(), self.backend.as_ref()) else {
            return;
        };
        self.graph_names = self
            .graphs
            .iter()
            .map(|g| {
                g.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "lfm3_graph".to_owned())
            })
            .collect();
        for (i, name) in self.graph_names.iter().enumerate() {
            if let Ok(m) = backend.session.model(i) {
                prof.register_graph(GraphMeta::from_model(name.as_str(), m));
            }
        }
        prof.set_resident_bytes(backend.session.residency().device_bytes);
    }

    fn prefill_rows(&self) -> usize {
        self.prefill.rows
    }

    fn prefill(
        &mut self,
        tokens: &[i64],
        start: usize,
        predict_last: bool,
        time: &mut Timing,
        mut on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        let rows = self.prefill.rows;
        let n = tokens.len();
        if rows == 0 {
            return Err(Error::runtime("batched prefill unavailable"));
        }
        if n == 0 || start + n > self.context || (start != 0 && start != self.next_position) {
            return Err(Error::range("invalid LFM3 prefill range"));
        }
        for c0 in (0..n).step_by(rows) {
            let count = rows.min(n - c0);
            self.cur_pos = Some((start + c0) as u32);
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::Embed,
                    "embed_prefill",
                    None,
                    self.cur_pos,
                );
                for (r, &token) in tokens[c0..c0 + count].iter().enumerate() {
                    if !(0..VOCAB as i64).contains(&token) {
                        return Err(Error::range("invalid LFM3 token"));
                    }
                    for (h, &b) in
                        self.prefill.h[r * WIDTH..(r + 1) * WIDTH].iter_mut().zip(self.embedding.row(token as usize))
                    {
                        *h = bf16(b);
                    }
                }
            }
            for i in 0..LAYERS {
                self.prefill_layer(i, start + c0, count, time)?;
            }
            if let Some(cb) = on_row.as_mut() {
                for r in 0..count {
                    self.hidden.copy_from_slice(&self.prefill.h[r * WIDTH..(r + 1) * WIDTH]);
                    self.head_logits(&mut Timing::default())?;
                    cb(c0 + r, &self.logits)?;
                }
            }
            if predict_last && c0 + count == n {
                self.hidden.copy_from_slice(&self.prefill.h[(count - 1) * WIDTH..count * WIDTH]);
                let (head_start, body) = (Instant::now(), time.device);
                self.head_logits(time)?;
                if !self.batch_head {
                    time.head_wall = ms(head_start);
                    time.head_device = time.device - body;
                }
            }
        }
        self.next_position = start + n;
        Ok(())
    }

    fn forward(&mut self, token: i64, position: i64, predict: bool, time: &mut Timing) -> Result<()> {
        let fast = self.fast;
        if token < 0
            || token >= VOCAB as i64
            || position < 0
            || position >= self.context as i64
            || (position != 0 && position as usize != self.next_position)
        {
            return Err(Error::range("invalid LFM3 token or position"));
        }
        let (token, position) = (token as usize, position as usize);
        self.cur_pos = Some(position as u32);
        self.next_position = position + 1;
        self.graph = 0;
        self.scale = 0;
        {
            let _g = Profiler::scope_host(self.profiler.as_deref(), HostOpKind::Embed, "embed", None, self.cur_pos);
            for (h, &b) in self.hidden.iter_mut().zip(self.embedding.row(token)) {
                *h = bf16(b);
            }
        }
        let full = Rotary::new(&self.host[self.inv_freq..self.inv_freq + HEAD_DIM / 2], position);
        let sliding = Rotary::new(&self.host[self.inv_freq + HEAD_DIM / 2..self.inv_freq + HEAD_DIM], position);
        for i in 0..LAYERS {
            let (norm, mut weight) = (self.layers[i].norms, self.layers[i].matrices);
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::RmsNorm,
                    "rms_norm",
                    Some(i as u32),
                    self.cur_pos,
                );
                rms3(fast, &self.hidden, &self.host[norm..norm + WIDTH], &mut self.normalized);
            }
            if self.fused_conv && self.layers[i].kind == Kind::Convolution {
                self.run_fused_conv(i, position, time)?;
            } else {
                self.project(Buf::Normalized, Buf::OperatorIn(operator_rows(i)), &mut weight, time)?;
                match self.layers[i].kind {
                    Kind::Convolution => self.short_conv(i, position),
                    Kind::Full => self.attention(i, position, &full),
                    Kind::Sliding => self.attention(i, position, &sliding),
                }
                self.project(Buf::OperatorOut, Buf::Projected, &mut weight, time)?;
            }
            self.residual(norm + WIDTH);
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::RmsNorm,
                    "rms_norm",
                    Some(i as u32),
                    self.cur_pos,
                );
                rms3(fast, &self.hidden, &self.host[norm + 2 * WIDTH..norm + 3 * WIDTH], &mut self.normalized);
            }
            if self.fused_ffn {
                self.run_fused_ffn(time)?;
            } else {
                self.project(Buf::Normalized, Buf::GateUp, &mut weight, time)?;
                {
                    let _g = Profiler::scope_host(
                        self.profiler.as_deref(),
                        HostOpKind::SwiGlu,
                        "swiglu",
                        Some(i as u32),
                        self.cur_pos,
                    );
                    Self::swiglu(self.scalar_silu, &self.gate_up, &mut self.product);
                }
                self.project(Buf::Product, Buf::Projected, &mut weight, time)?;
            }
            self.residual(norm + 3 * WIDTH);
        }
        if predict {
            self.predict_next(time)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threaded_rows_match_serial() {
        let gate_up: Vec<f32> = (0..5 * 2 * FFN).map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 97.0).collect();
        let run = |pool: Option<&rayon::ThreadPool>| {
            let mut out = vec![0.0f32; 6 * FFN];
            each_row(pool, &mut out, FFN, 5, |r, product| {
                Lfm3::swiglu(false, &gate_up[r * 2 * FFN..(r + 1) * 2 * FFN], product);
                Ok(())
            })
            .unwrap();
            out
        };
        let pool = crate::pool(3).unwrap();
        let (serial, threaded) = (run(None), run(pool.as_ref()));
        assert!(serial[5 * FFN..].iter().all(|&v| v == 0.0));
        assert_eq!(
            serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            threaded.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
