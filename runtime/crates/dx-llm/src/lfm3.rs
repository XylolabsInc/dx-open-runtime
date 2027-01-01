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
//! block (gate/up, SiLU times up, down) in one call (`LFM3_NO_FUSED=1` ignores them). Single-token
//! `lXX_conv`, `lXX_shortconv`, `lXX_conv_mega`, `lXX_mega`, and `chains.txt` super-graphs can
//! replace unfused decode projections without changing the prefill or scale layout.
//! Set `LFM3_NO_FUSED=1`, `LFM3_NO_FUSED_CONV=1`, `LFM3_NO_SHORTCONV=1`, `LFM3_NO_MEGA=1`, or
//! `LFM3_NO_CHAIN=1` to disable each replacement.

use crate::kernels::{
    attend_lfm3, attend_lfm3_f32, attend_lfm3_f32_on, dot_bf16, dot_f64, normalize, rms_f64, rms_f64_in_place,
    rms_fast, rms_in_place_fast, scaled_absmax, swiglu_lfm3,
};
use crate::multimodal::PromptPlan;
use crate::pack::{MappedFloats, Table16, floats, positive};
use crate::prefill::{Rows, each_row, prefill_fused_ffn};
use crate::quant::{TwoPlane, device_input_block, device_input_q, fill_blocks};
use crate::shortconv::{ChainSpec, ShortConv, load_chains};
use crate::step_a::{NormSlot, StepAManifest, StepARuntime, build_arena};
use crate::{DeviceOptions, Engine, Error, Numerics, Result, RowSink, Timing, add_residual, flag, ms};
use dx_profiler::{GraphMeta, HostOpKind, Profiler};
use dx_rt::{DType, Model, Residency, Session, SessionPlan, Submission};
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
        (Some(&"lfm3"), Some(1), Some(heads @ 2..=30), Some(mlp @ (1 | 2)), 4) => Ok(Layout {
            head_shards: heads as usize,
            mlp_shards: mlp as usize,
            head_rows: VOCAB.div_ceil(heads as usize).div_ceil(64) * 64,
        }),
        _ => Err(bad_file(path)),
    }
}

#[derive(Debug, Default)]
struct GraphPlan {
    graphs: Vec<Projection>,
    heads: std::ops::Range<usize>,
    head_scale: usize,
    // Offsets into the original operator_in, operator_out, gate_up and down scale blocks.
    scales: [[usize; 4]; LAYERS],
    shortconv: [bool; LAYERS],
    fused_conv: bool,
    fused_ffn: bool,
    mega: bool,
    chains: Vec<ChainSpec>,
    prefill_ffn2: bool,
}

impl GraphPlan {
    #[cfg(test)]
    fn load(pack: &Path, dir: &Path) -> Result<Self> {
        Self::load_with_prefill(pack, dir, true)
    }

    fn load_with_prefill(pack: &Path, dir: &Path, allow_prefill: bool) -> Result<Self> {
        let layout = layout(&pack.join("layout.txt"))?;
        let chains = if !flag("LFM3_NO_CHAIN") && !flag("LFM3_NO_MEGA") && dir.join("chains.txt").is_file() {
            load_chains(dir)?
        } else {
            Vec::new()
        };
        let mega = !chains.is_empty() || (!flag("LFM3_NO_MEGA") && dir.join("l00_conv_mega.dxnn").is_file());
        let fused_ffn = !mega && !flag("LFM3_NO_FUSED") && dir.join("l00_ffn.dxnn").is_file();
        let prefill_ffn2 = allow_prefill
            && !env_set("LFM3_NO_PREFILL")
            && dir.join("p00_operator_in.dxnn").is_file()
            && dir.join("p00_ffn2.dxnn").is_file();
        let prefill =
            allow_prefill && !env_set("LFM3_NO_PREFILL") && dir.join("p00_operator_in.dxnn").is_file() && !prefill_ffn2;
        let pairs = !mega && !fused_ffn && !env_set("LFM3_NO_PAIR") && dir.join("l00_downA.dxnn").is_file();
        Self::build(
            dir,
            layout,
            mega,
            chains,
            fused_ffn,
            !flag("LFM3_NO_SHORTCONV"),
            pairs,
            prefill || prefill_ffn2,
            prefill_ffn2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        dir: &Path,
        layout: Layout,
        mega: bool,
        chains: Vec<ChainSpec>,
        fused_ffn: bool,
        shortconv: bool,
        pairs: bool,
        prefill: bool,
        prefill_ffn2: bool,
    ) -> Result<Self> {
        if layout.mlp_shards != 1 && (fused_ffn || prefill || mega) {
            return Err(Error::runtime("fused FFN and batched prefill require one gate_up graph per layer"));
        }
        let fused_conv = !mega
            && !flag("LFM3_NO_FUSED")
            && !flag("LFM3_NO_FUSED_CONV")
            && dir.join("l00_conv.dxnn").is_file()
            && !(shortconv && dir.join("l00_shortconv.dxnn").is_file());
        let mut plan = Self { fused_conv, fused_ffn, mega, chains, prefill_ffn2, ..Self::default() };
        let graph = |name: String, input, output: usize| Projection {
            path: dir.join(format!("{name}.dxnn")),
            input,
            output,
            padded: output.div_ceil(64) * 64,
        };
        let ffn_t = if fused_ffn { decode_tiles("ffn") } else { 0 };
        let attention_chains = plan.chains.iter().filter(|c| c.attn_layer.is_some()).count();
        let layer_ok = |i: usize, convolution: bool| i < LAYERS && (kind(i) == Kind::Convolution) == convolution;
        if attention_chains > 11
            || !plan.chains.iter().all(|c| {
                c.next_rows <= 3 * WIDTH
                    && c.attn_layer.is_none_or(|i| layer_ok(i, false))
                    && c.conv_layers.len() <= LAYERS
                    && c.conv_layers.iter().all(|&i| layer_ok(i, true))
            })
        {
            return Err(Error::runtime(
                "chains.txt names a layer of the wrong kind or out of range, or has too many rows or chains",
            ));
        }
        for i in 0..LAYERS {
            let op_in = plan.head_scale;
            let op_out = op_in + WIDTH + operator_rows(i);
            let gate_up = op_out + 2 * WIDTH;
            let down = gate_up + layout.mlp_shards * WIDTH + 2 * FFN;
            plan.scales[i] = [op_in, op_out, gate_up, down];
            plan.head_scale = down + FFN + WIDTH;

            if !plan.chains.is_empty() {
                continue;
            }
            let name = format!("l{i:02}");
            if mega {
                if kind(i) == Kind::Convolution {
                    let next_pad = if i + 1 < LAYERS && kind(i + 1) != Kind::Convolution {
                        operator_rows(i + 1).div_ceil(64) * 64
                    } else {
                        0
                    };
                    plan.graphs.push(graph(format!("{name}_conv_mega"), 2 * WIDTH, next_pad + 2 * WIDTH));
                } else {
                    plan.graphs.push(graph(format!("{name}_mega"), 2 * WIDTH, WIDTH));
                }
                continue;
            }
            let conv = graph(format!("{name}_shortconv"), 2 * WIDTH, 2 * WIDTH);
            plan.shortconv[i] = shortconv && kind(i) == Kind::Convolution && conv.path.is_file();
            if plan.shortconv[i] {
                plan.graphs.push(conv);
            } else if fused_conv && kind(i) == Kind::Convolution {
                plan.graphs.push(graph(format!("{name}_conv"), FILTER * WIDTH, 2 * WIDTH));
            } else {
                plan.graphs.push(graph(format!("{name}_operator_in"), WIDTH, operator_rows(i)));
                plan.graphs.push(graph(format!("{name}_operator_out"), WIDTH, WIDTH));
            }
            if fused_ffn {
                if ffn_t > 1 && dir.join(format!("{name}_ffn_t{ffn_t}_0.dxnn")).is_file() {
                    for j in 0..ffn_t {
                        plan.graphs.push(graph(format!("{name}_ffn_t{ffn_t}_{j}"), WIDTH, WIDTH));
                    }
                } else {
                    plan.graphs.push(graph(format!("{name}_ffn"), WIDTH, WIDTH));
                }
                continue;
            }
            for j in 0..layout.mlp_shards {
                let suffix = if layout.mlp_shards == 1 { String::new() } else { format!("_{j:02}") };
                plan.graphs.push(graph(format!("{name}_gate_up{suffix}"), WIDTH, 2 * FFN / layout.mlp_shards));
            }
            if pairs && !fused_conv {
                plan.graphs.push(graph(format!("{name}_downA"), 0, WIDTH));
                plan.graphs.push(graph(format!("{name}_downB"), 0, 0));
            } else {
                plan.graphs.push(graph(format!("{name}_down"), FFN, WIDTH));
            }
        }
        for ch in &plan.chains {
            let q_in = if ch.attn_layer.is_some() { WIDTH } else { 0 };
            let next_pad = if ch.next_rows > 0 { ch.next_rows.div_ceil(64) * 64 } else { 0 };
            let input = q_in + WIDTH + ch.conv_layers.len() * WIDTH;
            let output = next_pad + WIDTH + ch.conv_layers.len() * WIDTH;
            plan.graphs.push(Projection { path: ch.path.clone(), input, output, padded: output });
        }
        plan.heads = plan.graphs.len()..plan.graphs.len() + layout.head_shards;
        for i in 0..layout.head_shards {
            let rows = layout.head_rows.min(VOCAB - i * layout.head_rows);
            plan.graphs.push(graph(format!("head{i:02}"), WIDTH, rows));
        }
        if prefill {
            for i in 0..LAYERS {
                if prefill_ffn2 {
                    for kind in ["_operator_in", "_operator_out", "_ffn2"] {
                        plan.graphs.push(graph(format!("p{i:02}{kind}"), 0, 0));
                    }
                } else {
                    for kind in PREFILL_KINDS {
                        plan.graphs.push(graph(format!("p{i:02}{kind}"), 0, 0));
                    }
                }
            }
        }
        Ok(plan)
    }

    fn scale_count(&self) -> usize {
        self.head_scale + self.heads.len() * WIDTH + VOCAB
    }
    fn prefill_graph(&self, layer: usize) -> usize {
        self.heads.end + layer * if self.prefill_ffn2 { 3 } else { PREFILL_KINDS.len() }
    }

    /// A shared input is valid only if all head shards have bit-identical input scales.
    fn shared_head_size(&self, scales: &[f32]) -> Option<usize> {
        let mut cursor = self.head_scale;
        let first = &scales[cursor..cursor + WIDTH];
        let mut total = 0;
        for g in &self.graphs[self.heads.clone()] {
            if !scales[cursor..cursor + WIDTH].iter().zip(first).all(|(a, b)| a.to_bits() == b.to_bits()) {
                return None;
            }
            cursor += WIDTH + g.output;
            total += g.padded;
        }
        Some(total)
    }
}

/// Exactly the session order used by the decoder, including optional prefill.
pub fn graphs(pack: &Path, graphs: &Path) -> Result<Vec<Projection>> {
    Ok(DeviceGraphs::select(pack, graphs, true)?.plan.graphs)
}

/// Device bytes needed to keep all graphs resident (checked against 3.5 GiB).
pub fn resident_bytes(graphs: &[Projection]) -> Result<u64> {
    Ok(session_plan(graphs, Submission::Automatic, &[], &[])?.1)
}

fn check_residency(bytes: u64) -> Result<()> {
    if bytes >= RESIDENT_LIMIT {
        return Err(Error::runtime(format!("LFM3 residency exceeds the 3.5 GiB limit ({bytes} bytes)")));
    }
    Ok(())
}

fn session_plan(
    graphs: &[Projection],
    submission: Submission,
    groups: &[(usize, usize)],
    packed: &[(usize, usize)],
) -> Result<(SessionPlan, u64)> {
    if graphs.is_empty() {
        return Err(Error::invalid("empty LFM3 graph list"));
    }
    let paths: Vec<&Path> = graphs.iter().map(|g| g.path.as_path()).collect();
    let plan = SessionPlan::open(&paths)?;
    for (g, m) in graphs.iter().zip(plan.models()) {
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
    }
    let plain_bytes = plan.memory_for(submission, groups, None)?.device_bytes();
    check_residency(plain_bytes)?;
    let plan = plan.with_packed_groups(packed, RESIDENT_LIMIT - 1 - plain_bytes)?;
    let bytes = plan.memory_for(submission, groups, None)?.device_bytes();
    Ok((plan, bytes))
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
        Self::with_group_options(
            graphs,
            groups,
            &[],
            DeviceOptions { submission, spin_us, verify_shared_weights: false },
        )
    }

    fn with_group_options(
        graphs: &[Projection],
        groups: &[(usize, usize)],
        packed: &[(usize, usize)],
        device: DeviceOptions,
    ) -> Result<Self> {
        let (plan, _) = session_plan(graphs, device.submission, groups, packed)?;
        let session = plan.with_weight_verification(device.verify_shared_weights).load_with_groups(
            device.submission,
            device.spin_us,
            groups,
        )?;
        check_residency(session.residency().device_bytes)?;
        Ok(Self { session })
    }

    fn with_step_a_options(
        graphs: &[Projection],
        groups: &[(usize, usize)],
        manifest: StepAManifest,
        device: DeviceOptions,
    ) -> Result<(Self, StepARuntime)> {
        if graphs.is_empty() {
            return Err(Error::invalid("empty LFM3 graph list"));
        }
        let mut paths: Vec<PathBuf> = graphs.iter().map(|g| g.path.clone()).collect();
        let ids = manifest.append_graphs(&mut paths);
        let plan = SessionPlan::open(&paths)?;
        for (g, m) in graphs.iter().zip(plan.models()) {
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
        }
        let base_bytes = plan.memory_for(device.submission, groups, None)?.device_bytes();
        check_residency(base_bytes)?;
        let budget = RESIDENT_LIMIT.saturating_sub(base_bytes);
        let (arena, layout) = build_arena(&manifest, &ids, plan.models(), budget)?;
        let plan = plan.with_arena(arena).with_weight_verification(device.verify_shared_weights);
        let total_bytes = plan.memory_for(device.submission, groups, None)?.device_bytes() + layout.arena_bytes;
        check_residency(total_bytes)?;
        let session = if groups.is_empty() {
            plan.load(device.submission, device.spin_us)?
        } else {
            plan.load_with_groups(device.submission, device.spin_us, groups)?
        };
        check_residency(session.residency().device_bytes)?;
        let step_a = StepARuntime::new(manifest, ids, layout)?;
        Ok((Self { session }, step_a))
    }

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

    /// Largest batch from `first` that fits the mapping, rounded to whole core triples.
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
fn prefill_project_lfm3(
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
        if let Some(p) = profiler {
            let bytes = sum_graph_bytes(session, graph, group_count.max(1));
            let name = graph_name.unwrap_or("prefill_group");
            crate::record_exec_timing(
                p,
                session.last_exec(),
                name,
                Some(bytes),
                &[],
                name,
                wall_ms * 1000.0,
                us as f64,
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
    if let Some(p) = profiler {
        crate::record_single_exec(
            p,
            session.last_exec(),
            graph_name.unwrap_or("prefill_graph"),
            None,
            wall_ms * 1000.0,
            fw_us,
            token_pos,
        );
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

impl Prefill {
    // The caller has ruled out ring wrap. Gate/up has no live data until the
    // FFN runs. For long contexts the decode score buffer can be larger.
    fn attention_rows(
        &mut self,
        pool: &rayon::ThreadPool,
        layer: &Layer,
        first: usize,
        count: usize,
        double: bool,
        decode: &mut [f32],
    ) {
        if count == 0 {
            return;
        }
        let scratch = if self.gu.len() >= decode.len() { &mut self.gu[..] } else { decode };
        let planes = if double { 1 } else { GROUP };
        let stride = (first + count) * planes;
        // Decode reserves context * HEADS scores, enough for at least KV_HEADS jobs.
        let jobs = pool.current_num_threads().min(scratch.len() / stride);
        let chunk = count.div_ceil(jobs);
        let attend = if double { attend_lfm3 } else { attend_lfm3_f32 };
        let a = &self.a;
        pool.install(|| {
            self.b[..count * WIDTH]
                .par_chunks_mut(chunk * WIDTH)
                .zip(scratch.par_chunks_exact_mut(stride))
                .enumerate()
                .for_each(|(job, (rows, scores))| {
                    for (j, out) in rows.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
                        let r = job * chunk + j;
                        let row = &a[r * 3 * WIDTH..][..QKV_GATE];
                        let query = &row[..WIDTH];
                        let gates = &row[WIDTH + 2 * KV_WIDTH..];
                        let probs = &mut scores[..(first + r + 1) * planes];
                        attend(query, &layer.keys, &layer.values, gates, probs, out, KV_HEADS, layer.slots, 0);
                    }
                });
        });
    }

    fn short_conv_rows(&mut self, pool: &rayon::ThreadPool, conv: &mut ShortConv, first: usize, count: usize) {
        // B*x of every row first; a row's sum reads the batch's own rows and, for positions
        // before `first`, the ring, which this batch only updates afterwards.
        // The input projection has consumed n. The next RMSNorm overwrites it.
        let (a, b, bx) = (&self.a, &mut self.b, &mut self.n[..count * WIDTH]);
        pool.install(|| {
            bx.par_chunks_mut(WIDTH).enumerate().for_each(|(r, d)| {
                let row = &a[r * 3 * WIDTH..r * 3 * WIDTH + 3 * WIDTH];
                for ((d, &b), &x) in d.iter_mut().zip(&row[..WIDTH]).zip(&row[2 * WIDTH..]) {
                    *d = b * x;
                }
            });
            let (ring, kernel) = (conv.history(), conv.kernel_t());
            b.par_chunks_mut(WIDTH).take(count).enumerate().for_each(|(r, out)| {
                let position = first + r;
                out.fill(0.0);
                for t in (position + 1).saturating_sub(FILTER)..=position {
                    let state = if t >= first {
                        &bx[(t - first) * WIDTH..(t - first + 1) * WIDTH]
                    } else {
                        &ring[t % FILTER * WIDTH..(t % FILTER + 1) * WIDTH]
                    };
                    let tap = t + FILTER - 1 - position;
                    for ((s, &x), &k) in out.iter_mut().zip(state).zip(&kernel[tap * WIDTH..(tap + 1) * WIDTH]) {
                        *s += x * k;
                    }
                }
                let gate = &a[r * 3 * WIDTH + WIDTH..r * 3 * WIDTH + 2 * WIDTH];
                for (o, &g) in out.iter_mut().zip(gate) {
                    *o *= g;
                }
            });
        });
        // Only the last FILTER rows survive in the history ring.
        for (r, row) in bx.as_chunks::<WIDTH>().0.iter().enumerate().skip(count.saturating_sub(FILTER)) {
            conv.push_slot(first + r, row);
        }
    }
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
    conv: Option<ShortConv>,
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
    plan: GraphPlan,
    scales: Vec<f32>,
    mega_o_scales: Vec<f32>,
    dense: Option<MappedFloats>,
    backend: Option<Backend>,
    step_a: Option<StepARuntime>,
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
    graph: usize,
    scale: usize,
    next_position: usize,
    cache_bytes: u64,
    batch_head: bool,
    /// Fused feed-forward blocks run as intermediate-dimension slices (`lXX_ffn_tT_J`): per
    /// graph index, `(group, slices)` when a slice group starts there.
    ffn_slices: Vec<Option<(usize, usize)>>,
    conv_sum: Vec<f32>,
    prefill: Prefill,
    shortconv_post_norm: bool,
    double_attention: bool,
    scalar_silu: bool,
    /// Norms in f32 with fused lanes instead of f64 ([`Numerics::Fast`]).
    fast: bool,
    pool: Option<rayon::ThreadPool>,
    spin_kv: Option<crate::spinkv::Lfm3SpinPool>,
    vision_token: Option<i64>,
    vision_embeds: Vec<f32>,
    vision_cursor: usize,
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

#[derive(Debug, Default)]
struct DeviceGraphs {
    plan: GraphPlan,
    decode_groups: Vec<(usize, usize)>,
    prefill: Prefill,
}

impl DeviceGraphs {
    fn select(pack: &Path, graph_dir: &Path, prefill_graphs: bool) -> Result<Self> {
        let mut plan = GraphPlan::load_with_prefill(pack, graph_dir, prefill_graphs)?;
        let mut prefill = Prefill::default();
        // If tiled or fused-slice prefill graphs exist (and not using pXX_ffn2), build
        // their graph/group layout using the tiled prefill scheme.
        let operator_in_tiles = prefill_tiles("operator_in");
        let has_tiled_or_whole = graph_dir.join("p00_operator_in.dxnn").exists()
            || (operator_in_tiles > 1
                && graph_dir.join(format!("p00_operator_in_t{operator_in_tiles}_0.dxnn")).exists());
        if prefill_graphs && !plan.prefill_ffn2 && has_tiled_or_whole && !env_set("LFM3_NO_PREFILL") {
            let layout = layout(&pack.join("layout.txt"))?;
            if layout.mlp_shards != 1 {
                return Err(Error::runtime("batched prefill needs one gate_up graph per layer"));
            }
            plan.graphs.truncate(plan.heads.end);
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
                let scale_ids = plan.scales[i];
                let mut fused = None;
                if let Some(m) = &manifest {
                    let l = m.get(&format!("l{i:02}")).map_err(|_| bad_file(graph_dir))?;
                    let (inv_x, k) = (l.get("inv_x").and_then(|v| v.f64()), l.get("k").and_then(|v| v.f64()));
                    let (Ok(inv_x), Ok(k)) = (inv_x, k) else {
                        return Err(Error::runtime(format!("feed-forward prefill constants missing for layer {i}")));
                    };
                    let first = plan.graphs.len();
                    for j in 0..ffn_t {
                        let path = graph_dir.join(format!("p{i:02}_ffn_t{ffn_t}_{j}.dxnn"));
                        plan.graphs.push(Projection { path, input: 0, output: 0, padded: 0 });
                    }
                    prefill.specs.push((first, ffn_t));
                    fused =
                        Some(FusedPrefillFfn { first, slices: ffn_t, group: None, inv_x: inv_x as f32, k: k as f32 });
                }
                prefill.ffn.push(fused);
                for (k, kind) in PREFILL_KINDS.iter().enumerate() {
                    if fused.is_some() && k >= 2 {
                        graph_ids[k] = usize::MAX;
                        continue;
                    }
                    graph_ids[k] = plan.graphs.len();
                    let stem = format!("p{i:02}{kind}");
                    let tiles = prefill_tiles(&kind[1..]);
                    let tile = |j: usize| graph_dir.join(format!("{stem}_t{tiles}_{j}.dxnn"));
                    if tiles > 1 && tile(0).exists() {
                        prefill.specs.push((graph_ids[k], tiles));
                        for j in 0..tiles {
                            plan.graphs.push(Projection { path: tile(j), input: 0, output: 0, padded: 0 });
                        }
                    } else {
                        plan.graphs.push(Projection {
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
        // Feed-forward slice groups start at each lXX_ffn_tT_0 in the final graph list.
        let mut decode_groups = Vec::new();
        for (i, g) in plan.graphs[..plan.heads.start].iter().enumerate() {
            let stem = g.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let slices =
                stem.strip_suffix("_0").and_then(|s| s.split_once("_ffn_t")).and_then(|(_, t)| t.parse::<usize>().ok());
            if let Some(t) = slices.filter(|&t| t > 1) {
                decode_groups.push((i, t));
            }
        }
        Ok(Self { plan, decode_groups, prefill })
    }

    fn groups(&self) -> Vec<(usize, usize)> {
        self.decode_groups.iter().chain(&self.prefill.specs).copied().collect()
    }

    fn packed_groups(&self) -> Vec<(usize, usize)> {
        self.prefill.ffn.iter().flatten().map(|ffn| (ffn.first, ffn.slices)).collect()
    }
}

/// Graph count and device storage for the same resident set that inference loads.
pub fn plan(pack: &Path, graph_dir: &Path, prefill_graphs: bool, submission: Submission) -> Result<(usize, u64)> {
    let selected = DeviceGraphs::select(pack, graph_dir, prefill_graphs)?;
    let (_, bytes) = session_plan(&selected.plan.graphs, submission, &selected.groups(), &selected.packed_groups())?;
    Ok((selected.plan.graphs.len(), bytes))
}

/// Graph count, total device storage, and Step-A arena bytes for `dx_open_llm --lfm3 --npu-step-a`.
pub fn plan_step_a(pack: &Path, graph_dir: &Path, step_a_dir: &Path, submission: Submission) -> Result<(usize, u64, u64)> {
    let manifest = StepAManifest::open(step_a_dir)?;
    manifest.check_model("lfm3", WIDTH, VOCAB, LAYERS)?;
    let selected = DeviceGraphs::select(pack, graph_dir, false)?;
    let groups = selected.groups();
    let mut paths: Vec<PathBuf> = selected.plan.graphs.iter().map(|g| g.path.clone()).collect();
    let ids = manifest.append_graphs(&mut paths);
    let plan = SessionPlan::open(&paths)?;
    let base_bytes = plan.memory_for(submission, &groups, None)?.device_bytes();
    check_residency(base_bytes)?;
    let budget = RESIDENT_LIMIT.saturating_sub(base_bytes);
    let (arena, layout) = build_arena(&manifest, &ids, plan.models(), budget)?;
    let plan = plan.with_arena(arena);
    let total_bytes = plan.memory_for(submission, &groups, None)?.device_bytes() + layout.arena_bytes;
    check_residency(total_bytes)?;
    Ok((paths.len(), total_bytes, layout.arena_bytes))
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
        Self::with_options(
            pack,
            graph_dir,
            fp32,
            context,
            use_batch,
            prefill_graphs,
            DeviceOptions { submission, spin_us, verify_shared_weights: false },
        )
    }

    /// Load an LFM3 decoder with Step-A NPU graphs and tables (`step_a_manifest.json`).
    pub fn with_step_a(
        pack: &Path,
        graph_dir: &Path,
        step_a_dir: &Path,
        context: usize,
        use_batch: bool,
        device: DeviceOptions,
    ) -> Result<Self> {
        let manifest = StepAManifest::open(step_a_dir)?;
        manifest.check_model("lfm3", WIDTH, VOCAB, LAYERS)?;
        Self::open_inner(pack, graph_dir, None, Some(manifest), context, use_batch, false, device)
    }

    /// Load an LFM3 decoder with optional shared-weight read-back at load.
    pub fn with_options(
        pack: &Path,
        graph_dir: &Path,
        fp32: Option<&Path>,
        context: usize,
        use_batch: bool,
        prefill_graphs: bool,
        device: DeviceOptions,
    ) -> Result<Self> {
        Self::open_inner(pack, graph_dir, fp32, None, context, use_batch, prefill_graphs, device)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_inner(
        pack: &Path,
        graph_dir: &Path,
        fp32: Option<&Path>,
        step_a_manifest: Option<StepAManifest>,
        context: usize,
        use_batch: bool,
        prefill_graphs: bool,
        device: DeviceOptions,
    ) -> Result<Self> {
        if !(1..=MAX_CONTEXT).contains(&context) {
            return Err(Error::invalid("context exceeds LFM3 limits"));
        }
        let embed = pack.join("embed.bf16");
        let embedding = Table16::open(&embed, VOCAB, WIDTH).map_err(|_| bad_file(&embed))?;
        let host_file = pack.join("host.f32");
        let host = floats(&host_file, host_elements()).map_err(|_| bad_file(&host_file))?;
        let (selection, scales, mega_o_scales, dense) = if let Some(path) = fp32 {
            let weights = MappedFloats::open(path, dense_elements()).map_err(|_| bad_file(path))?;
            (DeviceGraphs::default(), Vec::new(), Vec::new(), Some(weights))
        } else {
            let mut selection = DeviceGraphs::select(pack, graph_dir, prefill_graphs)?;
            crate::check_quant(pack, &[graph_dir], selection.plan.graphs.iter().map(|g| &g.path))?;
            let count = selection.plan.scale_count();
            let file = pack.join("scales.f32");
            let scales = positive(&file, count).map_err(|_| bad_file(&file))?;
            let prefill_scales_file = match std::env::var_os("LFM3_PREFILL_SCALES") {
                Some(path) => Some(PathBuf::from(path)),
                None => Some(pack.join("prefill_scales.f32")).filter(|f| f.exists()),
            };
            if let Some(pf_file) = prefill_scales_file {
                selection.prefill.scales = Some(positive(&pf_file, count).map_err(|_| bad_file(&pf_file))?);
            }
            let o_file = pack.join("mega_o_scales.f32");
            let mega_o_scales =
                if selection.plan.mega && o_file.exists() { floats(&o_file, 11 * WIDTH)? } else { Vec::new() };
            (selection, scales, mega_o_scales, None)
        };
        let groups = selection.groups();
        let packed = selection.packed_groups();
        let DeviceGraphs { plan, decode_groups, prefill } = selection;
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
                conv: None,
                norms: norm,
                matrices: offset,
            };
            norm += 4 * WIDTH;
            if k == Kind::Convolution {
                layer.conv = Some(ShortConv::new(&host[norm..norm + FILTER * WIDTH], WIDTH, FILTER));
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
            plan,
            scales,
            mega_o_scales,
            dense,
            backend: None,
            step_a: None,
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
            graph: 0,
            scale: 0,
            next_position: 0,
            cache_bytes,
            batch_head: false,
            ffn_slices: Vec::new(),
            conv_sum: vec![0.0; WIDTH],
            prefill,
            shortconv_post_norm: flag("LFM3_SHORTCONV_POST_NORM"),
            double_attention: false,
            scalar_silu: false,
            fast: false,
            pool: None,
            spin_kv: None,
            vision_token: None,
            vision_embeds: Vec::new(),
            vision_cursor: 0,
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
        };
        if model.dense.is_none() {
            let (backend, step_a) = if let Some(manifest) = step_a_manifest {
                let (b, sa) = Backend::with_step_a_options(&model.plan.graphs, &groups, manifest, device)?;
                (b, Some(sa))
            } else {
                (Backend::with_group_options(&model.plan.graphs, &groups, &packed, device)?, None)
            };
            model.step_a = step_a;
            model.ffn_slices = vec![None; model.plan.graphs.len()];
            for &(first, t) in &decode_groups {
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
            let first_pf = if let Some(first) = model.prefill.graph.first() {
                Some(first[0])
            } else {
                let f = model.plan.prefill_graph(0);
                (f < model.plan.graphs.len()).then_some(f)
            };
            if let Some(first) = first_pf {
                let rows = backend.session.model(first)?.inputs.first().map_or(0, |t| t.rows);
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
                p.a = vec![0.0; rows * 3 * WIDTH];
                p.gain = vec![0.0; rows];
                let all_fused = p.ffn.len() == LAYERS && p.ffn.iter().all(Option::is_some);
                if !model.plan.prefill_ffn2 && !all_fused {
                    p.gu = vec![0.0; rows * 2 * FFN];
                    p.pr = vec![0.0; rows * FFN];
                }
            }
            let heads = &model.plan.heads;
            if use_batch
                && heads.len() > 1
                && backend.batch_limit(heads.start, heads.len())? > 1
                && model.plan.shared_head_size(&model.scales).is_some()
            {
                model.batch_head = true;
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
            let spec =
                self.plan.graphs.get(self.graph).ok_or_else(|| Error::runtime("invalid LFM3 projection split"))?;
            let (rows, spec_in, padded) = (spec.output, spec.input, spec.padded);
            if spec_in == 0 && rows != 0 {
                if n_in != FFN || rows != n_out || !matches!((input, output), (Buf::Product, Buf::Projected)) {
                    return Err(Error::runtime("unexpected LFM3 down pair shape"));
                }
                let (in_scale, out_scale) = self.scales[self.scale..self.scale + n_in + rows].split_at(n_in);
                let (src, out) = (&self.product, &mut self.projected);
                let gain = Cell::new(0.0f32);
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
                if let Some(p) = self.profiler.as_deref() {
                    let bytes = sum_graph_bytes(&backend.session, self.graph, 2);
                    let name = self.graph_names.get(self.graph).map_or("down_pair", String::as_str);
                    crate::record_exec_timing(
                        p,
                        backend.session.last_exec(),
                        name,
                        Some(bytes),
                        &self.graph_names,
                        name,
                        wall_ms * 1000.0,
                        fw_ms * 1000.0,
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
            if let Some(p) = self.profiler.as_deref() {
                let name = self.graph_names.get(self.graph).map_or("lfm3_proj", String::as_str);
                crate::record_single_exec(
                    p,
                    backend.session.last_exec(),
                    name,
                    None,
                    wall_ms * 1000.0,
                    fw_ms * 1000.0,
                    self.cur_pos,
                );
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
            if let Some(p) = self.profiler.as_deref() {
                let bytes = sum_graph_bytes(&backend.session, self.graph, slices);
                let name = self.graph_names.get(self.graph).map_or("ffn_slices", String::as_str);
                crate::record_exec_timing(
                    p,
                    backend.session.last_exec(),
                    name,
                    Some(bytes),
                    &self.graph_names,
                    name,
                    wall_ms * 1000.0,
                    us as f64,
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
        if let Some(p) = self.profiler.as_deref() {
            let name = self.graph_names.get(self.graph).map_or("fused_ffn", String::as_str);
            crate::record_single_exec(
                p,
                backend.session.last_exec(),
                name,
                None,
                wall_ms * 1000.0,
                fw_ms * 1000.0,
                self.cur_pos,
            );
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
        let ring = self.layers[index].conv.as_ref().expect("convolution layer").history();
        let (src, out, bx) = (&self.normalized, &mut self.projected, &mut self.conv_sum);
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
        self.layers[index].conv.as_mut().expect("convolution layer").push_slot(position, &self.conv_sum);
        let wall_ms = ms(start);
        time.device += fw_ms;
        time.runtime += wall_ms;
        if let Some(p) = self.profiler.as_deref() {
            let name = self.graph_names.get(self.graph).map_or("fused_conv", String::as_str);
            crate::record_single_exec(
                p,
                self.backend.as_ref().and_then(|b| b.session.last_exec()),
                name,
                None,
                wall_ms * 1000.0,
                fw_ms * 1000.0,
                self.cur_pos,
            );
        }
        self.graph += 1;
        self.scale += (WIDTH + operator_rows(index)) + (WIDTH + WIDTH);
        Ok(())
    }

    fn project_head_batched(&mut self, time: &mut Timing) -> Result<()> {
        let in_scale_off = self.scale;
        let start = Instant::now();
        let (mut fw, mut done, mut out_off) = (0.0, 0, 0);
        let mut scale_cursor = self.scale;
        let backend = self.backend.as_mut().expect("NPU backend");
        let heads = self.plan.heads.clone();
        while done < heads.len() {
            let first = heads.start + done;
            let chunk = backend.batch_limit(first, heads.len() - done)?;
            let chunk_start = self.profiler.is_some().then(Instant::now);
            let gain = Cell::new(0.0f32);
            let normalized = &self.normalized[..WIDTH];
            let in_s = &self.scales[in_scale_off..in_scale_off + WIDTH];
            let graphs = &self.plan.graphs[first..first + chunk];
            let scales = &self.scales;
            let logits = &mut self.logits;
            let us = backend.session.run_shared_f32_with(
                first,
                chunk,
                |dst| gain.set(normalize(normalized, in_s, dst)),
                |local, src| {
                    let g = &graphs[local];
                    scale_cursor += g.input;
                    let out_s = &scales[scale_cursor..scale_cursor + g.output];
                    let gf = gain.get();
                    for ((o, &p), &s) in logits[out_off..out_off + g.output].iter_mut().zip(&src[..g.output]).zip(out_s)
                    {
                        *o = p * (s * gf);
                    }
                    scale_cursor += g.output;
                    out_off += g.output;
                },
            )?;
            let chunk_fw_ms = us as f64 / 1000.0;
            fw += chunk_fw_ms;
            if let Some(p) = self.profiler.as_deref() {
                let fallback_wall = chunk_start.map_or(0.0, |t| ms(t) * 1000.0);
                let bytes = (chunk > 1).then(|| sum_graph_bytes(&backend.session, first, chunk));
                let fallback_name = self.graph_names.get(first).map_or("head", String::as_str);
                crate::record_exec_timing(
                    p,
                    backend.session.last_exec(),
                    "head_batch",
                    bytes,
                    &self.graph_names,
                    fallback_name,
                    fallback_wall,
                    us as f64,
                    self.cur_pos,
                );
            }
            done += chunk;
        }
        time.head_wall = ms(start);
        time.head_device = fw;
        time.runtime += time.head_wall;
        time.device += time.head_device;
        self.scale = scale_cursor;
        self.graph = self.plan.heads.end;
        Ok(())
    }

    /// Greedy argmax over final RMSNorm output (`self.normalized`) without writing `self.logits`.
    fn project_head_argmax(&mut self, time: &mut Timing) -> Result<usize> {
        let heads = self.plan.heads.clone();
        let in_scale_off = self.scale;
        let start = Instant::now();
        let (mut fw, mut done, mut out_off) = (0.0, 0, 0);
        let mut scale_cursor = self.scale;
        let (mut best_idx, mut best_val, mut first_nan) = (0usize, f32::NEG_INFINITY, false);
        let backend = self.backend.as_mut().expect("NPU backend");
        while done < heads.len() {
            let first = heads.start + done;
            let chunk = backend.batch_limit(first, heads.len() - done)?;
            let chunk_start = self.profiler.is_some().then(Instant::now);
            let gain = Cell::new(0.0f32);
            let normalized = &self.normalized[..WIDTH];
            let in_s = &self.scales[in_scale_off..in_scale_off + WIDTH];
            let graphs = &self.plan.graphs[first..first + chunk];
            let scales = &self.scales;
            let us = backend.session.run_shared_f32_with(
                first,
                chunk,
                |dst| gain.set(normalize(normalized, in_s, dst)),
                |local, src| {
                    let shard_id = done + local;
                    let g = &graphs[local];
                    scale_cursor += g.input;
                    let out_s = &scales[scale_cursor..scale_cursor + g.output];
                    let (local_idx, local_val) = crate::host_simd::shard_argmax_scaled_in_shard(
                        &src[..g.output],
                        &[],
                        out_s,
                        gain.get(),
                        shard_id == 0,
                    );
                    if shard_id == 0 && local_val.is_nan() {
                        first_nan = true;
                    } else if !first_nan && (shard_id == 0 || best_val < local_val) {
                        best_val = local_val;
                        best_idx = out_off + local_idx;
                    }
                    scale_cursor += g.output;
                    out_off += g.output;
                },
            )?;
            fw += us as f64 / 1000.0;
            if let Some(p) = self.profiler.as_deref() {
                let fallback_wall = chunk_start.map_or(0.0, |t| ms(t) * 1000.0);
                let bytes = (chunk > 1).then(|| sum_graph_bytes(&backend.session, first, chunk));
                let fallback_name = self.graph_names.get(first).map_or("head", String::as_str);
                crate::record_exec_timing(
                    p,
                    backend.session.last_exec(),
                    "head_batch",
                    bytes,
                    &self.graph_names,
                    fallback_name,
                    fallback_wall,
                    us as f64,
                    self.cur_pos,
                );
            }
            done += chunk;
        }
        time.head_wall = ms(start);
        time.head_device = fw;
        time.runtime += time.head_wall;
        time.device += time.head_device;
        self.scale = scale_cursor;
        self.graph = self.plan.heads.end;
        Ok(if first_nan { 0 } else { best_idx })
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
        let conv = self.layers[index].conv.as_mut().expect("convolution layer");
        conv.short_conv(position, &self.operator_in, &mut self.operator_out);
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
        // Head-major rings: `slots` rows per KV head. Always keep host KV rings authoritative
        // so mid-sequence `set_threads` and `set_numerics` transitions preserve prior entries.
        for (h, (k, v)) in key.as_chunks::<HEAD_DIM>().0.iter().zip(value.as_chunks::<HEAD_DIM>().0).enumerate() {
            let at = (h * layer.slots + position % layer.slots) * HEAD_DIM;
            layer.keys[at..at + HEAD_DIM].copy_from_slice(k);
            layer.values[at..at + HEAD_DIM].copy_from_slice(v);
        }
        if let (Some(spin), false) = (&mut self.spin_kv, self.double_attention) {
            spin.step_attend(index, position, query, key, value, gates, &mut self.operator_out);
            return;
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
        match layer.kind {
            Kind::Convolution => {
                let conv = layer.conv.as_mut().expect("convolution layer");
                self.prefill.short_conv_rows(pool, conv, first, count);
                true
            }
            kind => {
                let a = &mut self.prefill.a;
                if self.spin_kv.is_some() || first + count > layer.slots {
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
                self.prefill.attention_rows(pool, layer, first, count, double, &mut self.probabilities);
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
        self.graph = self.plan.heads.start;
        self.scale = self.plan.head_scale;
        self.predict_next(time)
    }

    fn rotary(&self, kind: Kind, position: usize) -> Rotary {
        let base = if kind == Kind::Full { self.inv_freq } else { self.inv_freq + HEAD_DIM / 2 };
        Rotary::new(&self.host[base..base + HEAD_DIM / 2], position)
    }

    fn residual_layer(&mut self, layer: usize, slot: NormSlot, norm: usize, time: &mut Timing) -> Result<()> {
        if let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) {
            return sa.rmsnorm_residual(&mut backend.session, layer, slot, &mut self.hidden, &self.projected, time);
        }
        self.residual(norm);
        Ok(())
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
        add_residual(&mut self.hidden, &self.projected);
    }

    fn predict_next(&mut self, time: &mut Timing) -> Result<()> {
        let fast = self.fast;
        if let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) {
            sa.final_rmsnorm(&mut backend.session, &self.hidden, &mut self.normalized, time)?;
        } else {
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
        let (graph, scale, group) = if !self.prefill.graph.is_empty() {
            (self.prefill.graph[i], self.prefill.scale[i], self.prefill.group[i])
        } else {
            let g0 = self.plan.prefill_graph(i);
            ([g0, g0 + 1, g0 + 2, g0 + 3], self.plan.scales[i], [None; 4])
        };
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
        prefill_project_lfm3(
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
        prefill_project_lfm3(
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
        if self.plan.prefill_ffn2 {
            let io = Rows { x: &p.n, xs: WIDTH, k: WIDTH, y: &mut p.p, ys: WIDTH, n: WIDTH };
            prefill_fused_ffn(
                session,
                pool,
                graph[2],
                &p.scales.as_deref().unwrap_or(&self.scales)[scale[2]..scale[2] + WIDTH],
                p.rows,
                io,
                count,
                false,
                time,
            )?;
            return self.prefill_ffn_residual(i, norm, count);
        }
        if let Some(f) = p.ffn.get(i).copied().flatten() {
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
        prefill_project_lfm3(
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
        prefill_project_lfm3(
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
        if rows < count {
            return Err(bad());
        }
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
            if let Some(p) = profiler {
                let bytes = sum_graph_bytes(session, f.first, f.slices);
                let name = graph_name.unwrap_or("prefill_ffn_fused");
                crate::record_exec_timing(
                    p,
                    session.last_exec(),
                    name,
                    Some(bytes),
                    &[],
                    name,
                    wall_ms * 1000.0,
                    us as f64,
                    token_pos,
                );
            }
            return Ok(());
        }
        None => {
            for j in 0..f.slices {
                let slice_t = profiler.is_some().then(Instant::now);
                let (r, ()) = session.run_raw_with(f.first + j, fill, |m, buf| add(m, buf, 0, y))?;
                let fw_us = f64::from(r.inf_time);
                time.device += fw_us / 1000.0;
                if let Some(p) = profiler {
                    let bytes = sum_graph_bytes(session, f.first + j, 1);
                    let fallback_wall = slice_t.map_or(0.0, |t| ms(t) * 1000.0);
                    crate::record_single_exec(
                        p,
                        session.last_exec(),
                        graph_name.unwrap_or("prefill_ffn_slice"),
                        Some(bytes),
                        fallback_wall,
                        fw_us,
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
    fn packed_group_path(&self) -> Option<crate::paths::PathReceipt> {
        Some(match &self.backend {
            Some(backend) => crate::paths::PathReceipt::packed(backend.session.packed_group_status()),
            None => crate::paths::inactive_packed_groups("host_backend"),
        })
    }

    fn context(&self) -> usize {
        self.context
    }

    fn vocab(&self) -> usize {
        VOCAB
    }

    fn width(&self) -> usize {
        WIDTH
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

    fn post_load_weight_report(&self) -> Result<crate::SharedWeightReport> {
        self.backend.as_ref().map_or_else(|| Ok(Default::default()), |b| b.session.post_load_weight_report())
    }

    fn verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        self.backend.as_mut().map_or_else(|| Ok(Default::default()), |b| b.session.verify_shared_weights())
    }

    fn close_and_verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        self.backend.take().map_or_else(|| Ok(Default::default()), |b| b.session.close_and_verify_shared_weights())
    }

    fn kv_bytes(&self) -> u64 {
        self.cache_bytes
    }

    fn head_shards(&self) -> usize {
        self.plan.heads.len()
    }

    fn head_batched(&self) -> bool {
        self.batch_head
    }

    fn set_numerics(&mut self, numerics: Numerics) {
        let was_double = self.double_attention;
        self.fast = numerics == Numerics::Fast;
        self.double_attention = numerics == Numerics::Compat30;
        self.scalar_silu = numerics == Numerics::Compat30;
        if was_double
            && !self.double_attention
            && self.next_position > 0
            && let Some(threads) = self.spin_kv.as_ref().map(|s| s.threads())
        {
            self.rebuild_spin_kv(threads);
        }
    }

    fn set_async_reap(&mut self, on: bool) {
        if let Some(backend) = self.backend.as_mut() {
            backend.session.set_async_reap(on);
        }
    }

    fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.pool = crate::pool(threads)?;
        self.rebuild_spin_kv(threads);
        Ok(())
    }

    fn set_profiler(&mut self, profiler: Option<Arc<Profiler>>) {
        let enabled = profiler.is_some();
        if let Some(backend) = self.backend.as_mut() {
            backend.session.set_exec_timing(enabled);
        }
        self.profiler = profiler;
        self.graph_names.clear();
        let (Some(prof), Some(backend)) = (self.profiler.as_deref(), self.backend.as_ref()) else {
            return;
        };
        self.graph_names = self
            .plan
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

    fn set_vision_embeds(&mut self, token_id: i64, embeds: Vec<f32>) -> Result<()> {
        if embeds.is_empty() || !embeds.len().is_multiple_of(WIDTH) {
            return Err(Error::invalid(format!(
                "LFM3 vision embeddings must be a non-empty multiple of {WIDTH}, got {}",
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

    fn prefill(
        &mut self,
        tokens: &[i64],
        start: usize,
        predict_last: bool,
        time: &mut Timing,
        on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        self.prefill_with_plan(tokens, &PromptPlan::empty(), start, predict_last, time, on_row)
    }

    fn prefill_with_plan(
        &mut self,
        tokens: &[i64],
        plan: &PromptPlan,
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
        if n == 0
            || start.checked_add(n).is_none_or(|end| end > self.context)
            || (start != 0 && start != self.next_position)
        {
            return Err(Error::range("invalid LFM3 prefill range"));
        }
        let plan_ref = (!plan.is_empty()).then_some(plan);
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
                    let dst = &mut self.prefill.h[r * WIDTH..(r + 1) * WIDTH];
                    if let Some(embed) = plan_ref.and_then(|pl| pl.embed(start + c0 + r)) {
                        if embed.len() != WIDTH {
                            return Err(Error::invalid("invalid LFM3 prompt embedding width"));
                        }
                        dst.copy_from_slice(embed);
                    } else if self.vision_token == Some(token)
                        && (self.vision_cursor + 1) * WIDTH <= self.vision_embeds.len()
                    {
                        let off = self.vision_cursor * WIDTH;
                        dst.copy_from_slice(&self.vision_embeds[off..off + WIDTH]);
                        self.vision_cursor += 1;
                    } else {
                        crate::host_simd::bf16_scale_into(self.embedding.row(token as usize), dst, 1.0);
                    }
                }
            }
            for i in 0..LAYERS {
                self.prefill_layer(i, start + c0, count, time)?;
                if let Some(pl) = plan_ref.filter(|pl| pl.has_deepstack()) {
                    for r in 0..count {
                        if let Some(ds) = pl.deepstack(start + c0 + r, i) {
                            if ds.len() != WIDTH {
                                return Err(Error::invalid("invalid LFM3 deepstack embedding width"));
                            }
                            for (h, &v) in self.prefill.h[r * WIDTH..(r + 1) * WIDTH].iter_mut().zip(ds) {
                                *h += v;
                            }
                        }
                    }
                }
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
        if token < 0 || token >= VOCAB as i64 {
            return Err(Error::range("invalid LFM3 token or position"));
        }
        if self.vision_token == Some(token) && (self.vision_cursor + 1) * WIDTH <= self.vision_embeds.len() {
            let mut embed = [0.0f32; WIDTH];
            let off = self.vision_cursor * WIDTH;
            embed.copy_from_slice(&self.vision_embeds[off..off + WIDTH]);
            self.vision_cursor += 1;
            return self.forward_embed(&embed, position, predict, time);
        }
        if self.step_a.is_some() {
            if position < 0
                || position >= self.context as i64
                || (position != 0 && position as usize != self.next_position)
            {
                return Err(Error::range("invalid LFM3 token or position"));
            }
            let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) else {
                unreachable!("step_a requires NPU backend");
            };
            sa.embed_token(&mut backend.session, token as usize, &mut self.hidden, time)?;
            return self.forward_from_hidden(None, position as usize, predict, time);
        }
        let mut embed = [0.0f32; WIDTH];
        crate::host_simd::bf16_scale_into(self.embedding.row(token as usize), &mut embed, 1.0);
        self.forward_embed(&embed, position, predict, time)
    }

    fn forward_embed(&mut self, embed: &[f32], position: i64, predict: bool, time: &mut Timing) -> Result<()> {
        self.forward_embed_inner(embed, None, position, predict, time)
    }

    fn forward_embed_with_plan(
        &mut self,
        embed: &[f32],
        plan: &PromptPlan,
        position: i64,
        predict: bool,
        time: &mut Timing,
    ) -> Result<()> {
        self.forward_embed_inner(embed, Some(plan), position, predict, time)
    }

    fn forward_embed_with_plan_greedy(
        &mut self,
        embed: &[f32],
        plan: &PromptPlan,
        position: i64,
        time: &mut Timing,
    ) -> Result<usize> {
        if self.step_a.is_some() {
            self.forward_embed_inner(embed, Some(plan), position, false, time)?;
            let skip_final_norm = self.plan.mega || !self.plan.chains.is_empty();
            let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) else {
                unreachable!("step_a requires NPU backend");
            };
            return sa.head_argmax(&mut backend.session, &self.hidden, skip_final_norm, time);
        }
        self.forward_embed_inner(embed, Some(plan), position, true, time)?;
        Ok(crate::kernels::argmax(&self.logits))
    }

    fn forward_greedy(&mut self, token: i64, position: i64, time: &mut Timing) -> Result<usize> {
        self.forward_argmax(token, position, time)
    }

    fn forward_argmax(&mut self, token: i64, position: i64, time: &mut Timing) -> Result<usize> {
        if self.step_a.is_some() {
            self.forward(token, position, false, time)?;
            let skip_final_norm = self.plan.mega || !self.plan.chains.is_empty();
            let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) else {
                unreachable!("step_a requires NPU backend");
            };
            return sa.head_argmax(&mut backend.session, &self.hidden, skip_final_norm, time);
        }
        if self.dense.is_some() || !self.batch_head {
            self.forward(token, position, true, time)?;
            return Ok(crate::kernels::argmax(&self.logits));
        }
        self.forward(token, position, false, time)?;
        if self.plan.mega || !self.plan.chains.is_empty() {
            self.normalized.copy_from_slice(&self.hidden);
        } else {
            rms3(self.fast, &self.hidden, &self.host[self.final_norm..self.final_norm + WIDTH], &mut self.normalized);
        }
        self.graph = self.plan.heads.start;
        self.scale = self.plan.head_scale;
        self.project_head_argmax(time)
    }
}

impl Lfm3 {
    fn rebuild_spin_kv(&mut self, threads: usize) {
        let slots: Vec<usize> =
            self.layers.iter().map(|l| if l.kind == Kind::Convolution { 0 } else { l.slots }).collect();
        let kv: Vec<(&[f32], &[f32])> = self.layers.iter().map(|l| (l.keys.as_slice(), l.values.as_slice())).collect();
        let init = (self.next_position > 0).then_some(kv.as_slice());
        self.spin_kv = crate::spinkv::Lfm3SpinPool::with_kv(&slots, KV_HEADS, HEADS, HEAD_DIM, threads, init);
    }

    fn forward_embed_inner(
        &mut self,
        embed: &[f32],
        plan: Option<&PromptPlan>,
        position: i64,
        predict: bool,
        time: &mut Timing,
    ) -> Result<()> {
        if embed.len() != WIDTH
            || position < 0
            || position >= self.context as i64
            || (position != 0 && position as usize != self.next_position)
        {
            return Err(Error::range("invalid LFM3 embedding width or position"));
        }
        let position = position as usize;
        if let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) {
            sa.vision_splice(&mut backend.session, embed, &mut self.hidden, time)?;
        } else {
            let _g = Profiler::scope_host(self.profiler.as_deref(), HostOpKind::Embed, "embed", None, Some(position as u32));
            self.hidden.copy_from_slice(embed);
        }
        self.forward_from_hidden(plan, position, predict, time)
    }

    fn forward_from_hidden(
        &mut self,
        plan: Option<&PromptPlan>,
        position: usize,
        predict: bool,
        time: &mut Timing,
    ) -> Result<()> {
        let fast = self.fast;
        let has_ds = plan.is_some_and(|p| p.has_deepstack_at(position));
        if has_ds && (!self.plan.chains.is_empty() || self.plan.mega) {
            return Err(Error::invalid(
                "deepstack residuals require an active --prefill path when mega/chain decode graphs are used",
            ));
        }
        self.cur_pos = Some(position as u32);
        self.next_position = position + 1;
        self.graph = 0;
        self.scale = 0;
        let full = Rotary::new(&self.host[self.inv_freq..self.inv_freq + HEAD_DIM / 2], position);
        let sliding = Rotary::new(&self.host[self.inv_freq + HEAD_DIM / 2..self.inv_freq + HEAD_DIM], position);
        if !self.plan.chains.is_empty() {
            let mut attn_idx = 0usize;
            for chain_idx in 0..self.plan.chains.len() {
                let attn_layer = self.plan.chains[chain_idx].attn_layer;
                let next_rows = self.plan.chains[chain_idx].next_rows;
                if let Some(ai) = attn_layer {
                    let rotary = if self.layers[ai].kind == Kind::Full { &full } else { &sliding };
                    self.attention(ai, position, rotary);
                }
                let o_scale = if attn_layer.is_some() && !self.mega_o_scales.is_empty() {
                    &self.mega_o_scales[attn_idx * WIDTH..(attn_idx + 1) * WIDTH]
                } else {
                    &[][..]
                };
                let next_pad = if next_rows > 0 { next_rows.div_ceil(64) * 64 } else { 0 };
                let q_in = if attn_layer.is_some() { WIDTH } else { 0 };
                let convs = &self.plan.chains[chain_idx].conv_layers;
                let past_len = convs.len() * WIDTH;
                let mut past_stack = [0.0f32; 12288];
                let mut past_heap = Vec::new();
                let past_buf: &mut [f32] = if past_len <= past_stack.len() {
                    &mut past_stack[..past_len]
                } else {
                    past_heap.resize(past_len, 0.0);
                    &mut past_heap[..past_len]
                };
                for (j, &cl) in convs.iter().enumerate() {
                    self.layers[cl]
                        .conv
                        .as_ref()
                        .expect("convolution layer")
                        .sum_past(position, &mut past_buf[j * WIDTH..(j + 1) * WIDTH]);
                }
                let start = Instant::now();
                let (r, ()) = self.backend.as_mut().expect("NPU backend").session.run_f32_with(
                    chain_idx,
                    |dst| {
                        if attn_layer.is_some() {
                            if o_scale.is_empty() {
                                dst[..WIDTH].copy_from_slice(&self.operator_out);
                            } else {
                                for ((d, &a), &s) in dst[..WIDTH].iter_mut().zip(&self.operator_out).zip(o_scale) {
                                    *d = a * s;
                                }
                            }
                        }
                        dst[q_in..q_in + WIDTH].copy_from_slice(&self.hidden);
                        if !past_buf.is_empty() {
                            dst[q_in + WIDTH..q_in + WIDTH + past_buf.len()].copy_from_slice(past_buf);
                        }
                    },
                    |y| {
                        if next_rows > 0 {
                            self.operator_in[..next_rows].copy_from_slice(&y[..next_rows]);
                        }
                        self.normalized.copy_from_slice(&y[next_pad..next_pad + WIDTH]);
                        for (j, &cl) in convs.iter().enumerate() {
                            let base = next_pad + (1 + j) * WIDTH;
                            self.layers[cl]
                                .conv
                                .as_mut()
                                .expect("convolution layer")
                                .push_slot(position, &y[base..base + WIDTH]);
                        }
                    },
                )?;
                let wall_ms = ms(start);
                let fw_us = f64::from(r.inf_time);
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(chain_idx).map_or("lfm3_chain", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.backend.as_ref().and_then(|b| b.session.last_exec()),
                        name,
                        None,
                        wall_ms * 1000.0,
                        fw_us,
                        self.cur_pos,
                    );
                }
                std::mem::swap(&mut self.hidden, &mut self.normalized);
                if attn_layer.is_some() {
                    attn_idx += 1;
                }
            }
            if predict {
                self.normalized.copy_from_slice(&self.hidden);
                self.graph = self.plan.heads.start;
                self.scale = self.plan.head_scale;
                if self.batch_head {
                    self.project_head_batched(time)?;
                } else {
                    let start = Instant::now();
                    let body = time.device;
                    let mut unused = 0;
                    self.project(Buf::Normalized, Buf::Logits, &mut unused, time)?;
                    time.head_wall = ms(start);
                    time.head_device = time.device - body;
                }
            }
            return Ok(());
        }
        if self.plan.mega {
            let mut attn_idx = 0usize;
            for i in 0..LAYERS {
                if self.layers[i].kind == Kind::Convolution {
                    let next_is_attn = i + 1 < LAYERS && self.layers[i + 1].kind != Kind::Convolution;
                    let next_out = if next_is_attn {
                        let r = operator_rows(i + 1);
                        Some((&mut self.operator_in[..r], r.div_ceil(64) * 64))
                    } else {
                        None
                    };
                    let conv = self.layers[i].conv.as_mut().expect("convolution layer");
                    let prof = self.profiler.as_deref().map(|p| {
                        let name = self.graph_names.get(i).map_or("lfm3_conv_mega", String::as_str);
                        (p, name, self.cur_pos)
                    });
                    conv.run_mega(
                        &mut self.backend.as_mut().expect("NPU backend").session,
                        i,
                        position,
                        &self.hidden,
                        &mut self.normalized,
                        next_out,
                        time,
                        prof,
                    )?;
                    std::mem::swap(&mut self.hidden, &mut self.normalized);
                } else {
                    let rotary = if self.layers[i].kind == Kind::Full { &full } else { &sliding };
                    self.attention(i, position, rotary);
                    let o_scale = if self.mega_o_scales.is_empty() {
                        &[][..]
                    } else {
                        &self.mega_o_scales[attn_idx * WIDTH..(attn_idx + 1) * WIDTH]
                    };
                    let start = Instant::now();
                    let (r, ()) = self.backend.as_mut().expect("NPU backend").session.run_f32_with(
                        i,
                        |dst| {
                            if o_scale.is_empty() {
                                dst[..WIDTH].copy_from_slice(&self.operator_out);
                            } else {
                                for ((d, &a), &s) in dst[..WIDTH].iter_mut().zip(&self.operator_out).zip(o_scale) {
                                    *d = a * s;
                                }
                            }
                            dst[WIDTH..2 * WIDTH].copy_from_slice(&self.hidden);
                        },
                        |y| self.normalized.copy_from_slice(&y[..WIDTH]),
                    )?;
                    let wall_ms = ms(start);
                    let fw_us = f64::from(r.inf_time);
                    time.runtime += wall_ms;
                    time.device += fw_us / 1000.0;
                    if let Some(p) = self.profiler.as_deref() {
                        let name = self.graph_names.get(i).map_or("lfm3_mega", String::as_str);
                        crate::record_single_exec(
                            p,
                            self.backend.as_ref().and_then(|b| b.session.last_exec()),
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
            if predict {
                self.normalized.copy_from_slice(&self.hidden);
                self.graph = self.plan.heads.start;
                self.scale = self.plan.head_scale;
                if self.batch_head {
                    self.project_head_batched(time)?;
                } else {
                    let start = Instant::now();
                    let body = time.device;
                    let mut unused = 0;
                    self.project(Buf::Normalized, Buf::Logits, &mut unused, time)?;
                    time.head_wall = ms(start);
                    time.head_device = time.device - body;
                }
            }
            return Ok(());
        }
        for i in 0..LAYERS {
            let (norm, mut weight) = (self.layers[i].norms, self.layers[i].matrices);
            if let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) {
                sa.layer_rmsnorm(&mut backend.session, i, NormSlot::In, &self.hidden, &mut self.normalized, time)?;
            } else {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::RmsNorm,
                    "rms_norm",
                    Some(i as u32),
                    self.cur_pos,
                );
                rms3(fast, &self.hidden, &self.host[norm..norm + WIDTH], &mut self.normalized);
            }
            if self.plan.shortconv[i] {
                let conv = self.layers[i].conv.as_mut().expect("convolution layer");
                let prof = self.profiler.as_deref().map(|p| {
                    let name = self.graph_names.get(self.graph).map_or("lfm3_shortconv", String::as_str);
                    (p, name, self.cur_pos)
                });
                let use_step_a = self.step_a.is_some();
                conv.run(
                    &mut self.backend.as_mut().expect("NPU backend").session,
                    self.graph,
                    position,
                    &self.normalized,
                    &self.scales[self.scale..self.scale + WIDTH],
                    |y| {
                        if use_step_a {
                            self.projected.copy_from_slice(y);
                        } else if self.shortconv_post_norm {
                            rms3(fast, y, &self.host[norm + WIDTH..norm + 2 * WIDTH], &mut self.projected);
                            add_residual(&mut self.hidden, &self.projected);
                        } else {
                            add_residual(&mut self.hidden, y);
                        }
                    },
                    time,
                    prof,
                )?;
                if use_step_a {
                    let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) else {
                        unreachable!("step_a requires NPU backend");
                    };
                    if self.shortconv_post_norm {
                        sa.rmsnorm_residual(
                            &mut backend.session,
                            i,
                            NormSlot::PostOp,
                            &mut self.hidden,
                            &self.projected,
                            time,
                        )?;
                    } else {
                        sa.residual_add_in_place(&mut backend.session, &mut self.hidden, &self.projected, time)?;
                    }
                }
                self.graph += 1;
                self.scale = self.plan.scales[i][2];
            } else if self.plan.fused_conv && self.layers[i].kind == Kind::Convolution {
                self.run_fused_conv(i, position, time)?;
                self.residual_layer(i, NormSlot::PostOp, norm + WIDTH, time)?;
            } else {
                self.project(Buf::Normalized, Buf::OperatorIn(operator_rows(i)), &mut weight, time)?;
                match self.layers[i].kind {
                    Kind::Convolution => self.short_conv(i, position),
                    Kind::Full => self.attention(i, position, &full),
                    Kind::Sliding => self.attention(i, position, &sliding),
                }
                self.project(Buf::OperatorOut, Buf::Projected, &mut weight, time)?;
                self.residual_layer(i, NormSlot::PostOp, norm + WIDTH, time)?;
            }
            if let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) {
                sa.layer_rmsnorm(&mut backend.session, i, NormSlot::PreFfn, &self.hidden, &mut self.normalized, time)?;
            } else {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::RmsNorm,
                    "rms_norm",
                    Some(i as u32),
                    self.cur_pos,
                );
                rms3(fast, &self.hidden, &self.host[norm + 2 * WIDTH..norm + 3 * WIDTH], &mut self.normalized);
            }
            if self.plan.fused_ffn {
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
            self.residual_layer(i, NormSlot::PostFfn, norm + 3 * WIDTH, time)?;
            if let Some(ds) = plan.and_then(|p| p.deepstack(position, i)) {
                if let (Some(backend), Some(sa)) = (self.backend.as_mut(), self.step_a.as_mut()) {
                    sa.residual_add_in_place(&mut backend.session, &mut self.hidden, ds, time)?;
                } else {
                    for (h, &v) in self.hidden.iter_mut().zip(ds) {
                        *h += v;
                    }
                }
            }
        }
        debug_assert_eq!(self.graph, self.plan.heads.start);
        debug_assert_eq!(self.scale, self.plan.head_scale);
        if predict {
            self.predict_next(time)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TestPack;

    #[test]
    fn wide_and_legacy_heads_cover_vocab_and_share_inputs() {
        let p = TestPack::new("lfm3-heads");
        let file = p.0.join("layout.txt");
        for (heads, width) in [(2, 64000), (3, 42688), (6, 21376), (18, 7168), (24, 5376), (30, 4288)] {
            p.write("layout.txt", format!("lfm3 1 {heads} 1"));
            let layout = layout(&file).unwrap();
            assert_eq!((layout.head_shards, layout.head_rows), (heads, width));
            let plan = GraphPlan::build(&p.0, layout, false, Vec::new(), false, false, false, true, false).unwrap();
            let shards = &plan.graphs[plan.heads.clone()];
            assert_eq!(shards.len(), heads);
            assert_eq!(shards[0].output, width);
            assert_eq!(shards[heads - 1].output, VOCAB - (heads - 1) * width);
            assert_eq!(shards.iter().map(|g| g.padded).sum::<usize>(), VOCAB);
            let mut scales = vec![1.0; plan.scale_count()];
            assert_eq!(plan.shared_head_size(&scales), Some(VOCAB));
            scales[plan.head_scale + WIDTH + width] = 2.0;
            assert_eq!(plan.shared_head_size(&scales), None);
        }
        for n in [1, 31] {
            p.write("layout.txt", format!("lfm3 1 {n} 1"));
            assert!(layout(&file).is_err());
        }
    }

    #[test]
    fn fused_decode_uses_original_scales_and_all_prefill_graphs() {
        let p = TestPack::new("lfm3-graphs");
        p.write("layout.txt", "lfm3 1 3 1");
        for i in 0..LAYERS {
            p.write(&format!("l{i:02}_shortconv.dxnn"), []);
        }
        let build = |ffn, conv, pairs, pf| {
            GraphPlan::build(
                &p.0,
                layout(&p.0.join("layout.txt")).unwrap(),
                false,
                Vec::new(),
                ffn,
                conv,
                pairs,
                pf,
                false,
            )
            .unwrap()
        };
        let plan = build(true, true, true, true);
        let plain = build(false, false, false, false);
        assert_eq!(plan.heads, 59..62);
        assert_eq!(plan.graphs.len(), 62 + LAYERS * 4);
        assert_eq!(plan.shortconv.iter().filter(|&&v| v).count(), 13);
        assert_eq!(
            plan.head_scale,
            plain.graphs[..plain.heads.start].iter().map(|g| g.input + g.output).sum::<usize>()
        );
        assert_eq!(plan.scale_count(), plain.graphs.iter().map(|g| g.input + g.output).sum::<usize>());
        let mut offset = 0;
        let mut index = 0;
        for i in 0..LAYERS {
            if kind(i) == Kind::Convolution {
                let g = &plan.graphs[index];
                assert_eq!(g.path, p.0.join(format!("l{i:02}_shortconv.dxnn")));
                assert_eq!((g.input, g.output), (2 * WIDTH, 2 * WIDTH));
                index += 1;
            } else {
                assert_eq!(plan.graphs[index..index + 2], plain.graphs[4 * i..4 * i + 2]);
                index += 2;
            }
            let g = &plan.graphs[index];
            assert_eq!(g.path, p.0.join(format!("l{i:02}_ffn.dxnn")));
            assert_eq!((g.input, g.output), (WIDTH, WIDTH));
            index += 1;
            for (j, op) in PREFILL_KINDS.iter().enumerate() {
                let g = &plan.graphs[plan.prefill_graph(i) + j];
                assert_eq!(g.path, p.0.join(format!("p{i:02}{op}.dxnn")));
                assert_eq!(plan.scales[i][j], offset);
                let base = &plain.graphs[4 * i + j];
                offset += base.input + base.output;
            }
        }
        assert_eq!(index, plan.heads.start);
        assert_eq!(offset, plan.head_scale);
        let pairs = build(false, true, true, true);
        assert_eq!(pairs.graphs[1].path, p.0.join("l00_gate_up.dxnn"));
        assert_eq!(pairs.graphs[2].path, p.0.join("l00_downA.dxnn"));
        assert_eq!(pairs.graphs[3].path, p.0.join("l00_downB.dxnn"));
        assert_eq!(pairs.scales, plain.scales);
    }

    #[test]
    fn shortconv_history_matches_unfused_taps_across_wrap_and_restart() {
        let kernel: Vec<f32> = (0..WIDTH * FILTER).map(|i| ((i * 17 % 101) as f32 - 43.0) / 7.0).collect();
        let mut host = ShortConv::new(&kernel, WIDTH, FILTER);
        let mut fused = ShortConv::new(&kernel, WIDTH, FILTER);
        let mut input = vec![0.0; 3 * WIDTH];
        let mut actual = vec![0.0; WIDTH];
        let mut hist = vec![0.0; WIDTH];
        for prompt in 0..2 {
            let mut rows: Vec<Vec<f32>> = Vec::new();
            for pos in 0..3 * FILTER + 2 {
                for (j, x) in input.iter_mut().enumerate() {
                    *x = (((j * 13 + pos * 43 + prompt * 71) % 139) as f32 - 66.0) / 9.0;
                }
                let bx: Vec<_> = (0..WIDTH).map(|j| input[j] * input[2 * WIDTH + j]).collect();
                host.short_conv(pos, &input, &mut actual);
                let (past, slot) = fused.step(pos);
                past.sum(&mut hist);
                for j in 0..WIDTH {
                    // Independent reference in the original channel-major pack order.
                    let taps = &kernel[j * FILTER..(j + 1) * FILTER];
                    let mut sum = 0.0;
                    for t in (pos + 1).saturating_sub(FILTER)..pos {
                        sum += rows[t][j] * taps[t + FILTER - 1 - pos];
                    }
                    assert_eq!(hist[j].to_bits(), sum.to_bits());
                    let out = input[WIDTH + j] * (sum + bx[j] * taps[FILTER - 1]);
                    assert_eq!(actual[j].to_bits(), out.to_bits());
                }
                slot.copy_from_slice(&bx);
                rows.push(bx);
            }
        }
    }

    #[test]
    fn graph_selection_includes_prefill_and_fused_substitutions() {
        let marker = "DX_TEST_LFM3_GRAPH_SELECTION";
        if std::env::var_os(marker).is_none() {
            let name = concat!(module_path!(), "::graph_selection_includes_prefill_and_fused_substitutions")
                .split_once("::")
                .unwrap()
                .1;
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(marker, "1")
                .env_remove("LFM3_NO_FUSED")
                .env_remove("LFM3_NO_FUSED_CONV")
                .env_remove("LFM3_NO_PAIR")
                .env_remove("LFM3_NO_PREFILL")
                .env_remove("LFM3_NO_TILES")
                .env("LFM3_TILE_SPEC", "ffn:3")
                .env("LFM3_PF_TILE_SPEC", "operator_in:2,ffn:3")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }

        let dir = std::env::temp_dir().join(format!("dx-lfm3-plan-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Fixture(PathBuf);
        impl Drop for Fixture {
            fn drop(&mut self) {
                std::fs::remove_dir_all(&self.0).unwrap();
            }
        }
        let Fixture(ref dir) = Fixture(dir);
        std::fs::write(dir.join("layout.txt"), "lfm3 1 18 1").unwrap();
        let touch = |name: &str| std::fs::write(dir.join(name), []).unwrap();
        let select = |prefill| DeviceGraphs::select(dir, dir, prefill).unwrap();
        touch("p00_operator_in.dxnn");
        assert_eq!(select(false).plan.graphs.len(), 114);
        assert_eq!(select(true).plan.graphs.len(), 210);

        touch("l00_ffn.dxnn");
        touch("l00_conv.dxnn");
        touch("l00_downA.dxnn");
        touch("p00_operator_in_t2_0.dxnn");
        touch("p00_ffn_t3_0.dxnn");
        for i in 0..LAYERS {
            touch(&format!("l{i:02}_ffn_t3_0.dxnn"));
        }
        let records: Vec<_> = (0..LAYERS).map(|i| format!(r#""l{i:02}":{{"inv_x":1,"k":1}}"#)).collect();
        std::fs::write(dir.join("pffn_manifest.json"), format!("{{{}}}", records.join(","))).unwrap();

        let decode = select(false);
        let both = select(true);
        let conv = (0..LAYERS).filter(|&i| kind(i) == Kind::Convolution).count();
        assert_eq!(decode.plan.heads.start, 5 * LAYERS - conv);
        assert_eq!(decode.plan.graphs.len(), decode.plan.heads.start + 18);
        assert_eq!(both.plan.graphs[..decode.plan.graphs.len()], decode.plan.graphs);
        assert_eq!(both.plan.graphs.len() - decode.plan.graphs.len(), 5 * LAYERS + 1);
        let paths: Vec<_> = both.plan.graphs.iter().map(|g| g.path.file_name().unwrap().to_str().unwrap()).collect();
        assert_eq!(&paths[..4], ["l00_conv.dxnn", "l00_ffn_t3_0.dxnn", "l00_ffn_t3_1.dxnn", "l00_ffn_t3_2.dxnn"]);
        assert_eq!(paths[decode.plan.heads.start], "head00.dxnn");
        assert_eq!(
            &paths[decode.plan.graphs.len()..][..5],
            [
                "p00_ffn_t3_0.dxnn",
                "p00_ffn_t3_1.dxnn",
                "p00_ffn_t3_2.dxnn",
                "p00_operator_in_t2_0.dxnn",
                "p00_operator_in_t2_1.dxnn",
            ]
        );
        assert!(!paths.iter().any(|p| matches!(*p, "l00_downA.dxnn" | "p00_down.dxnn" | "p00_gate_up.dxnn")));
        assert_eq!(both.groups().len(), 2 * LAYERS + 1);
        assert_eq!(graphs(dir, dir).unwrap(), both.plan.graphs);
    }

    #[test]
    fn prefill_attention_matches_fresh_scores_with_and_without_gate_scratch() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let slots = 12;
        let data = |n: usize, step: usize| (0..n).map(|i| ((i * step % 191) as f32 - 95.0) / 128.0).collect();
        let layer = Layer {
            kind: Kind::Full,
            slots,
            keys: data(slots * KV_WIDTH, 13),
            values: data(slots * KV_WIDTH, 17),
            conv: None,
            norms: 0,
            matrices: 0,
        };
        let mut p = Prefill { a: data(8 * 3 * WIDTH, 29), b: vec![f32::NAN; 8 * WIDTH], ..Prefill::default() };
        let mut decode = vec![f32::NAN; slots * HEADS];
        for double in [false, true] {
            for (first, count, size) in [(5, 7, 0), (2, 5, 1024), (10, 1, 0)] {
                p.gu.resize(size, f32::NAN);
                p.b.fill(f32::NAN);
                p.attention_rows(&pool, &layer, first, count, double, &mut decode);
                for r in 0..count {
                    let row = &p.a[r * 3 * WIDTH..];
                    let q = &row[..WIDTH];
                    let gates = &row[WIDTH + 2 * KV_WIDTH..QKV_GATE];
                    let mut out = vec![0.0; WIDTH];
                    let mut probs = vec![0.0; (first + r + 1) * if double { 1 } else { GROUP }];
                    let attend = if double { attend_lfm3 } else { attend_lfm3_f32 };
                    attend(q, &layer.keys, &layer.values, gates, &mut probs, &mut out, KV_HEADS, slots, 0);
                    assert!(out.iter().zip(&p.b[r * WIDTH..]).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
                assert!(p.b[count * WIDTH..].iter().all(|x| x.is_nan()));
            }
        }
    }

    #[test]
    fn short_conv_rows_reuses_scratch_across_partial_chunks_and_wraps() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let kernel: Vec<_> = (0..FILTER * WIDTH).map(|i| (i % 31) as f32 / 17.0 - 1.0).collect();
        let mut serial = ShortConv::new(&kernel, WIDTH, FILTER);
        let mut threaded = ShortConv::new(&kernel, WIDTH, FILTER);
        let rows = FILTER * 2 + 3;
        let mut p = Prefill {
            n: vec![f32::NAN; rows * WIDTH],
            a: vec![0.0; rows * 3 * WIDTH],
            b: vec![f32::NAN; rows * WIDTH],
            ..Prefill::default()
        };
        let mut first = 0;
        for count in [2, FILTER, rows, 1, FILTER - 1] {
            for (i, x) in p.a.iter_mut().enumerate() {
                *x = ((i + first * 41) % 193) as f32 / 83.0 - 1.0;
            }
            let mut expected = vec![0.0; count * WIDTH];
            serial.prefill(first, count, &p.a, 3 * WIDTH, &mut expected, WIDTH);
            p.n.fill(f32::NAN);
            p.b.fill(f32::NAN);
            p.short_conv_rows(&pool, &mut threaded, first, count);
            assert!(expected.iter().zip(&p.b).all(|(x, y)| x.to_bits() == y.to_bits()));
            assert!(p.b[count * WIDTH..].iter().chain(&p.n[count * WIDTH..]).all(|x| x.is_nan()));
            assert!(serial.history().iter().zip(threaded.history()).all(|(x, y)| x.to_bits() == y.to_bits()));
            first += count;
        }
    }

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

    #[test]
    fn abi4_batch_window_triggers_residency_guard() {
        let dir = std::env::temp_dir().join(format!("dx-lfm3-abi4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        struct Guard(PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let Guard(ref dir) = Guard(dir);
        let large_command =
            ((RESIDENT_LIMIT - u64::from(dx_uapi::FAST_MAX_MAPPING) - 5 * dx_uapi::PAGE) / 960 * 960) as u32;
        let p0 = dir.join("g0.dxnn");
        let p1 = dir.join("g1.dxnn");
        crate::test_dxnn::write_dxnn(&p0, 4096, 16, 32, b"a", large_command);
        crate::test_dxnn::write_dxnn(&p1, 4096, 16, 32, b"b", 960);
        let graphs = vec![
            Projection { path: p0, input: 4096 * 16, output: 4096 * 32, padded: 4096 * 32 },
            Projection { path: p1, input: 4096 * 16, output: 4096 * 32, padded: 4096 * 32 },
        ];
        let (_, combined) = session_plan(&graphs, Submission::Combined, &[], &[]).unwrap();
        assert_eq!(combined, 3_757_830_144);
        for submission in [Submission::Automatic, Submission::Fast] {
            let err = session_plan(&graphs, submission, &[], &[]).unwrap_err();
            assert!(err.to_string().contains("3.5 GiB limit"), "{err}");
        }
        assert!(check_residency(3_758_088_192).is_ok());
        assert!(check_residency(3_758_354_432).unwrap_err().to_string().contains("3.5 GiB limit"));
    }

    #[test]
    fn invalid_chains_are_refused() {
        let p = TestPack::new("lfm3-chains");
        p.write("layout.txt", "lfm3 1 3 1");
        let twelve_attn: String = (0..12).map(|i| format!("c{i}.dxnn 2 - 0\n")).collect();
        let cases = [
            ("overflowing next_rows", format!("c0.dxnn - - {}\n", usize::MAX)),
            ("next_rows exceeding 3 * WIDTH", format!("c0.dxnn - - {}\n", 3 * WIDTH + 64)),
            ("out-of-range attn_layer", format!("c0.dxnn {LAYERS} - 0\n")),
            ("conv layer used as attn_layer", "c0.dxnn 0 - 0\n".to_owned()),
            ("out-of-range conv_layer", format!("c0.dxnn - {LAYERS} 0\n")),
            ("attn layer used as conv_layer", "c0.dxnn - 2 0\n".to_owned()),
            ("more than 11 attention chains", twelve_attn),
        ];
        for (label, manifest) in cases {
            p.write("chains.txt", manifest);
            assert!(GraphPlan::load(&p.0, &p.0).is_err(), "expected GraphPlan::load to reject {label}");
        }
    }

    fn minimal_lfm3(pack: &TestPack, context: usize, prefill_rows: usize) -> Lfm3 {
        let emb_path = pack.0.join("embed.bf16");
        std::fs::write(&emb_path, vec![0u8; 2 * WIDTH]).unwrap();
        let embedding = Table16::open(&emb_path, 1, WIDTH).unwrap();
        let host = vec![1.0f32; host_elements()];
        let mut layers = Vec::with_capacity(LAYERS);
        let mut norm = 0usize;
        for i in 0..LAYERS {
            let k = kind(i);
            let slots = if k == Kind::Sliding { context.min(WINDOW) } else { context };
            let mut layer =
                Layer { kind: k, slots, keys: Vec::new(), values: Vec::new(), conv: None, norms: norm, matrices: 0 };
            norm += 4 * WIDTH;
            if k == Kind::Convolution {
                norm += FILTER * WIDTH;
            } else {
                layer.keys = vec![0.0; slots * KV_WIDTH];
                layer.values = vec![0.0; slots * KV_WIDTH];
                norm += 2 * HEAD_DIM;
            }
            layers.push(layer);
        }
        let mut prefill = Prefill::default();
        if prefill_rows > 0 {
            prefill.rows = prefill_rows;
            prefill.h = vec![0.0; prefill_rows * WIDTH];
        }
        Lfm3 {
            context,
            embedding,
            host,
            plan: GraphPlan::default(),
            scales: Vec::new(),
            mega_o_scales: Vec::new(),
            dense: None,
            backend: None,
            step_a: None,
            layers,
            final_norm: norm,
            inv_freq: norm + WIDTH,
            hidden: vec![0.0; WIDTH],
            normalized: vec![0.0; WIDTH],
            operator_in: vec![0.0; 3 * WIDTH],
            operator_out: vec![0.0; WIDTH],
            projected: Vec::new(),
            gate_up: Vec::new(),
            product: Vec::new(),
            logits: Vec::new(),
            probabilities: vec![0.0; context * HEADS],
            graph: 0,
            scale: 0,
            next_position: 0,
            cache_bytes: 0,
            batch_head: false,
            ffn_slices: Vec::new(),
            conv_sum: Vec::new(),
            prefill,
            shortconv_post_norm: false,
            double_attention: false,
            scalar_silu: false,
            fast: false,
            pool: None,
            spin_kv: None,
            vision_token: None,
            vision_embeds: Vec::new(),
            vision_cursor: 0,
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
        }
    }

    #[test]
    fn set_threads_mid_sequence_preserves_kv_cache() {
        let p = TestPack::new("lfm3-spinkv-switch");
        let layer = 2usize; // Kind::Full
        let inv: Vec<f32> = (0..HEAD_DIM / 2).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let make_in = |pos: usize| -> Vec<f32> {
            (0..QKV_GATE).map(|j| (((j * 17 + pos * 31) % 137) as f32 - 68.0) * 0.03).collect()
        };

        let mut reference = minimal_lfm3(&p, 16, 0);
        let mut expected = Vec::new();
        for pos in 0..4 {
            let rotary = Rotary::new(&inv, pos);
            reference.operator_in[..QKV_GATE].copy_from_slice(&make_in(pos));
            reference.attention(layer, pos, &rotary);
            reference.next_position = pos + 1;
            expected.push(reference.operator_out.clone());
        }

        // 1 -> 2 threads mid-sequence.
        let mut up = minimal_lfm3(&p, 16, 0);
        for pos in 0..4 {
            if pos == 2 {
                up.set_threads(2).unwrap();
            }
            let rotary = Rotary::new(&inv, pos);
            up.operator_in[..QKV_GATE].copy_from_slice(&make_in(pos));
            up.attention(layer, pos, &rotary);
            up.next_position = pos + 1;
            assert!(
                up.operator_out.iter().zip(&expected[pos]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "1->2 mismatch at pos {pos}"
            );
        }

        // 2 -> 1 threads mid-sequence.
        let mut down = minimal_lfm3(&p, 16, 0);
        down.set_threads(2).unwrap();
        for pos in 0..4 {
            if pos == 2 {
                down.set_threads(1).unwrap();
            }
            let rotary = Rotary::new(&inv, pos);
            down.operator_in[..QKV_GATE].copy_from_slice(&make_in(pos));
            down.attention(layer, pos, &rotary);
            down.next_position = pos + 1;
            assert!(
                down.operator_out.iter().zip(&expected[pos]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "2->1 mismatch at pos {pos}"
            );
        }

        // Compat30 -> Default transition with spin_kv active preserves KV written during Compat30.
        let mut num = minimal_lfm3(&p, 16, 0);
        num.set_threads(2).unwrap();
        for pos in 0..4 {
            if pos == 2 {
                num.set_numerics(Numerics::Compat30);
            } else if pos == 3 {
                num.set_numerics(Numerics::Default);
            }
            let rotary = Rotary::new(&inv, pos);
            num.operator_in[..QKV_GATE].copy_from_slice(&make_in(pos));
            num.attention(layer, pos, &rotary);
            num.next_position = pos + 1;
            if pos == 3 {
                assert!(
                    num.operator_out.iter().zip(&expected[pos]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Compat30->Default mismatch at pos {pos}"
                );
            }
        }
    }

    #[test]
    fn prefill_ffn_fused_rejects_input_shorter_than_count() {
        let p = TestPack::new("lfm3-ffn-fused-rows");
        let path = p.0.join("p00_ffn_t1_0.dxnn");
        crate::test_dxnn::write_vla_row_dxnn(
            &path,
            2,
            WIDTH,
            WIDTH,
            "projection2",
            1.0,
            0.0,
            33.0 / 8192.0,
            &[1u8; 64],
            960,
        );
        let (card, _guard) = dx_rt_test::MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        card.lock().unwrap().exec_inf_us = Some(5);
        let mut session = Session::new(&[&path], Submission::Fast, 0).unwrap();
        let f = FusedPrefillFfn { first: 0, slices: 1, group: None, inv_x: 1.0, k: 256.0 };
        let in_s = vec![1.0f32; WIDTH];
        let x = vec![0.0f32; 4 * WIDTH];
        let mut y = vec![0.0f32; 4 * WIDTH];
        let res =
            prefill_ffn_fused(&mut session, None, f, None, None, None, &in_s, &x, 4, &mut y, &mut Timing::default());
        assert!(res.is_err());
        assert!(card.lock().unwrap().executed_slots.is_empty(), "must reject short input before executing on NPU");
    }

    #[test]
    fn prefill_with_plan_validates_range_overflow_and_embed_width() {
        let p = TestPack::new("lfm3-prefill-validate");
        let mut m = minimal_lfm3(&p, 16, 4);
        let err = m.prefill(&[1], usize::MAX, false, &mut Timing::default(), None).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::OutOfRange);

        let splice = crate::multimodal::Splice {
            token_id: 5,
            tokens: crate::multimodal::SoftTokens::new(1, 1024, vec![0.5; 1024]).unwrap(),
        };
        let plan = PromptPlan::new(&[5], vec![splice], 1024).unwrap();
        let err = m.prefill_with_plan(&[5], &plan, 0, false, &mut Timing::default(), None).unwrap_err();
        assert_eq!(err.kind, crate::ErrorKind::InvalidArgument);
    }
}
