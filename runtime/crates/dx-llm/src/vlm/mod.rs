// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Text decoders of the VLM packs: Qwen3 (Qwen3-VL text), Qwen3.5 (Gated DeltaNet plus gated
//! attention), Gemma-4 (per-layer embeddings, sliding and global attention, KV sharing),
//! and Nemotron-H (Mamba2, grouped-query attention and squared-ReLU MLPs).
//!
//! Every linear projection and the vocabulary head run as INT8 graphs on DX-M1 through a
//! [`Projector`]; embeddings, norms, RoPE, attention, the DeltaNet state, activations and
//! argmax run on the host in the order of [`math`]. A pack folder holds `dims.txt` (`kind`
//! names the decoder), `graphs.txt`, `scales.f32`, `embed.bf16`, `host.f32` and optionally
//! `prefill.txt`/`scales_prefill.f32` (static S-token prefill copies of the body graphs) and
//! `outliers.txt`/`outliers_wt.bf16` (per-token outlier inputs applied on the host).
//! Qwen packs can supply `prefill128.txt`/`scales_prefill128.f32` to use 128-row
//! projections and a two-plane fused FFN alongside the split prefill graphs.
//!
//! Two more manifests are optional. `ffn.txt` (lines `lLL_ffn D F`) lists fused feed-forward
//! graphs: each takes a layer's normed state as raw f32 (the input scale is folded into the
//! norm weight) and returns the block output, in place of that layer's decode `gate_up` and
//! `down` graphs, which then stay out of the session (their prefill copies stay).
//! `graph_map.txt` (lines `NAME FILE [BITS]`, `#` starts a comment) loads `FILE`, relative
//! to the graph folder unless absolute, for graph `NAME` with the same I/O.
//! `raw.txt` (one graph name per line, `#` starts a comment) lists graphs of `graphs.txt` that
//! quantise their own input, such as a two-plane `gate_up`: they take the layer's normed state
//! as raw f32 (the input scale is folded into the norm weight) and return their real outputs,
//! with no per-token gain, output scale or outlier split. Their prefill copies (`NAME_pS` in
//! `prefill.txt`) stay ordinary scaled graphs and receive the same folded norm output, so the
//! pack divides their `scales_prefill.f32` input blocks by the folded input scale.
//!
//! Two environment variables tune the projections for calibration work: `ZOO_ZERO=1`
//! subtracts each graph's output for an all-zero input, and `ZOO_SHIFT=c` with
//! `ZOO_SHIFT_ON=PATTERN` (default `_down`) feeds `(x + c) / (1 + c)` to the matching graphs.

mod ffn_shards;
mod gemma4;
pub mod math;
mod nemotron_h;
mod prefill;
#[cfg(test)]
mod prefill_tests;
mod project;
mod qwen3;
mod qwen35;

use crate::multimodal::PromptPlan;
use crate::pack::{MappedFloats, Table16};
use crate::step_a::{NormSlot, StepAManifest, StepARuntime, build_arena};
use crate::{Error, KvDtype, Numerics, Result, RowSink, Timing, ms};
use dx_rt::{Residency, Session, SessionMemory, SessionPlan, Submission};
use math::nth_element;
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

const PAGE: u64 = 4096;
/// Device bytes above which a graph set is refused (3.5 GiB).
const RESIDENT_LIMIT: u64 = 7 << 29;

pub const DEFAULT_PREFILL_SPLIT_ROWS: usize = 64;
pub const MAX_PREFILL_SPLIT_ROWS: usize = project::ROWS + 1;

/// Read a numeric beginning-of-sequence token from the pack metadata.
pub fn start_token_id(pack: &Path) -> Option<i64> {
    ["generation_config.json", "config.json", "tokenizer_config.json"].into_iter().find_map(|name| {
        let data = std::fs::read(pack.join(name)).ok()?;
        let config: serde_json::Value = serde_json::from_slice(&data).ok()?;
        config["text_config"]["bos_token_id"].as_i64().or_else(|| config["bos_token_id"].as_i64()).filter(|&id| id >= 0)
    })
}

fn align(v: u64, m: u64) -> Result<u64> {
    v.div_ceil(m).checked_mul(m).ok_or_else(|| Error::runtime("aligned size overflow"))
}

/// The whole file as little-endian f32 values, all finite.
fn read_floats(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    let values: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::runtime(format!("non-finite in {}", path.display())));
    }
    Ok(values)
}

fn read_floats_strict(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::metadata(path).map_err(|e| Error::system(&format!("stat {}", path.display()), &e))?.len();
    if bytes % 4 != 0 {
        return Err(Error::runtime(format!("unaligned f32 file {}", path.display())));
    }
    read_floats(path)
}

/// Whitespace-separated records of `width` fields, up to the first malformed one.
fn records(path: &Path, width: usize) -> Result<Vec<Vec<String>>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    let words: Vec<&str> = text.split_whitespace().collect();
    Ok(words.chunks_exact(width).map(|r| r.iter().map(|w| (*w).to_owned()).collect()).collect())
}

/// Strict line-oriented manifest reader for new packs.
fn strict_records(path: &Path, width: usize) -> Result<Vec<Vec<String>>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let fields: Vec<String> = line.split('#').next().unwrap_or("").split_whitespace().map(str::to_owned).collect();
        if fields.is_empty() {
            continue;
        }
        if fields.len() != width {
            return Err(Error::runtime(format!("invalid {} line {}", path.display(), i + 1)));
        }
        out.push(fields);
    }
    Ok(out)
}

fn number<T: std::str::FromStr>(text: &str, what: &str) -> Result<T> {
    text.parse().map_err(|_| Error::runtime(format!("invalid {what}: {text}")))
}

/// `dims.txt`: one key per line followed by its values.
#[derive(Debug)]
pub struct Dims {
    kv: HashMap<String, Vec<String>>,
}

impl Dims {
    pub fn open(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
        let mut kv: HashMap<String, Vec<String>> = HashMap::new();
        for line in text.lines() {
            let mut words = line.split_whitespace();
            if let Some(key) = words.next() {
                let values: Vec<String> = words.map(str::to_owned).collect();
                if !values.is_empty() {
                    kv.entry(key.to_owned()).or_default().extend(values);
                }
            }
        }
        if kv.is_empty() {
            return Err(Error::runtime(format!("empty dims {}", path.display())));
        }
        Ok(Self { kv })
    }

    pub fn has(&self, key: &str) -> bool {
        self.kv.contains_key(key)
    }

    fn at(&self, key: &str) -> Result<&[String]> {
        self.kv.get(key).map(Vec::as_slice).ok_or_else(|| Error::runtime(format!("missing dims key {key}")))
    }

    pub fn usize(&self, key: &str) -> Result<usize> {
        number(&self.at(key)?[0], key)
    }

    pub fn f32(&self, key: &str) -> Result<f32> {
        number(&self.at(key)?[0], key)
    }

    pub fn text(&self, key: &str) -> Result<String> {
        Ok(self.at(key)?[0].clone())
    }

    /// The values after the leading count.
    pub fn list(&self, key: &str) -> Result<Vec<i64>> {
        self.at(key)?[1..].iter().map(|v| number(v, key)).collect()
    }
}

/// One projection graph: `input` values in, `output` rows out (`padded` on the device),
/// `seq` tokens per call for static prefill graphs.
#[derive(Clone, Debug)]
pub struct Graph {
    pub name: String,
    pub input: usize,
    pub output: usize,
    pub padded: usize,
    pub head: bool,
    pub seq: usize,
    /// A fused feed-forward graph from `ffn.txt`: raw f32 in and out.
    pub fused: bool,
    /// Replaced by a fused graph and left out of the session.
    pub skip: bool,
    /// Listed in `raw.txt`: raw f32 in and out, like a fused graph, at its `graphs.txt` place.
    pub raw: bool,
}

/// Test-only float graph emulator. It exercises the same gain, scaling, row layout and raw
/// FFN dispatch as a device session without accessing a device or emulating quantization.
#[cfg(test)]
struct MockDevice {
    weights: Vec<f32>,
    offsets: Vec<usize>,
    fused: HashMap<usize, (usize, usize)>,
}

#[cfg(test)]
impl MockDevice {
    fn run(&self, id: usize, g: &Graph, scales: &[f32], input: &[f32], output: &mut [f32]) {
        let mut row = vec![0.0; g.input];
        output.fill(0.0);
        for t in 0..g.seq {
            for i in 0..g.input {
                row[i] = input[i * g.seq + t] / scales[i];
            }
            for r in 0..g.output {
                let at = self.offsets[id] + r * g.input;
                output[r * g.seq + t] = math::dot(&row, &self.weights[at..at + g.input]) / scales[g.input + r];
            }
        }
    }

    fn run_fused(&self, id: usize, graphs: &[Graph], input: &[f32], output: &mut [f32]) {
        let (up, down) = self.fused[&id];
        let gu = &graphs[up];
        let mut hidden = vec![0.0; gu.output];
        for (r, x) in hidden.iter_mut().enumerate() {
            let at = self.offsets[up] + r * gu.input;
            let v = math::dot(input, &self.weights[at..at + gu.input]).max(0.0);
            *x = v * v;
        }
        output.fill(0.0);
        let gd = &graphs[down];
        for (r, x) in output[..gd.output].iter_mut().enumerate() {
            let at = self.offsets[down] + r * gd.input;
            *x = math::dot(&hidden, &self.weights[at..at + gd.input]);
        }
    }
}

/// The pack's projections: resident INT8 graphs with per-token input normalisation, or
/// (with a `dense.bf16` file) the same matrices in bfloat16 on the host for checking.
pub struct Projector {
    pub graphs: Vec<Graph>,
    index: HashMap<String, usize>,
    scales: Vec<f32>,
    scale_off: Vec<usize>,
    session: Option<Session>,
    device_storage: Option<SessionMemory>,
    #[cfg(test)]
    mock: Option<prefill_tests::MockDevice>,
    #[cfg(test)]
    nemotron_mock: Option<MockDevice>,
    dense: Option<Table16>,
    fp32: Option<MappedFloats>,
    embed: Option<Table16>,
    dense_off: Vec<usize>,
    fp32_off: Vec<usize>,
    head_row: Vec<usize>,
    scaled: Vec<f32>,
    head_first: usize,
    head_count: usize,
    pub batch_head: bool,
    width: usize,
    fast: bool,
    zero: Vec<Vec<f32>>,
    shift: Vec<f32>,
    batch_in: Vec<f32>,
    batch_out: Vec<f32>,
    gains: Vec<f32>,
    picked: Vec<usize>,
    pack128: Option<project::Pack>,
    row_io: Vec<Option<project::Input>>,
    row_scratch: project::RowScratch,
    pub prefill_seq: usize,
    outlier_k: Vec<usize>,
    outlier_wt: Vec<Option<usize>>,
    outlier_map: Option<Table16>,
    pub outlier_graphs: usize,
    order: Vec<usize>,
    /// Session index of each graph; `None` for graphs left out of the session.
    sid: Vec<Option<usize>>,
    /// Installed shared-input groups `(first_sid, shard_count)` for sharded fused FFNs.
    ffn_groups: Vec<(usize, usize)>,
    ffn_shard_switch: dx_rt::PathSwitch,
    /// Logical fused FFN graph index -> `(first_sid, shard_count)` when sharded.
    ffn_shards: HashMap<usize, (usize, usize)>,
    ffn_low: Vec<f32>,
    pub ffn_graphs: usize,
    gemma4_decode_first: Option<usize>,
    step_a: Option<StepARuntime>,
}

/// How a [`Projector`] runs its graphs.
#[derive(Clone, Debug)]
pub struct ProjectorOptions {
    /// Graph folder (`NAME.dxnn`); `None` with `dense` set.
    pub graphs: Option<PathBuf>,
    /// bfloat16 matrices of the body projections, run on the host.
    pub dense: Option<PathBuf>,
    /// All body and untied head matrices as little-endian f32, in graphs.txt order.
    pub host_fp32: Option<PathBuf>,
    pub submission: Submission,
    pub spin_us: u32,
    /// Run the head shards as shared-input batches when they fit.
    pub batch: bool,
    /// Load the static prefill graphs.
    pub prefill: bool,
    /// For nemotron_h, load only this row-graph size when the complete set will not fit.
    pub prefill_size: Option<usize>,
    /// Apply `outliers.txt`.
    pub outliers: bool,
    /// Use the fused feed-forward graphs `ffn.txt` lists (when the pack has one).
    pub fused_ffn: bool,
    /// Opt-in async submit+reap on dxm1-open 3.2+ (`false` = synchronous `EXEC_SYNC`).
    pub async_reap: bool,
}

impl Projector {
    pub fn open(pack: &Path, vocab: usize, width: usize, o: &ProjectorOptions) -> Result<Self> {
        Self::open_with_weight_verification(pack, vocab, width, o, false)
    }

    /// Open a projector with optional shared-weight read-back at load.
    pub fn open_with_weight_verification(
        pack: &Path,
        vocab: usize,
        width: usize,
        o: &ProjectorOptions,
        verify_shared_weights: bool,
    ) -> Result<Self> {
        let strict = Dims::open(&pack.join("dims.txt")).and_then(|d| d.text("kind")).is_ok_and(|k| k == "nemotron_h");
        let (mut p, paths) = Self::plan(pack, vocab, width, o, strict, |path, _| dx_rt::inspect(path))?;
        if p.dense.is_some() || p.fp32.is_some() {
            return Ok(p);
        }
        if let Some(dir) = &o.graphs {
            if p.ffn_shards.is_empty() {
                crate::check_quant(pack, &[dir], &paths)?;
            } else {
                let mut overrides = BTreeMap::new();
                for (&g, &(first_sid, shard_count)) in &p.ffn_shards {
                    overrides.insert(p.graphs[g].name.clone(), paths[first_sid..first_sid + shard_count].to_vec());
                }
                crate::check_quant_with_overrides(pack, &[dir], &paths, &overrides)?;
            }
        }
        let plan = p.plan_device(&paths, strict, o.submission)?.with_weight_verification(verify_shared_weights);
        let mut session = match (p.ffn_groups.is_empty(), p.pinned_graphs()) {
            (true, Some(range)) => plan.load_with_pinned_io(o.submission, o.spin_us, range, project::DMA_BUDGET)?,
            (true, None) => plan.load(o.submission, o.spin_us)?,
            (false, Some(range)) => {
                plan.load_with_groups_and_pinned_io(o.submission, o.spin_us, &p.ffn_groups, range, project::DMA_BUDGET)?
            }
            (false, None) => plan.load_with_groups(o.submission, o.spin_us, &p.ffn_groups)?,
        };
        session.set_async_reap(o.async_reap);
        p.apply_live_residency(session.residency())?;
        p.session = Some(session);
        if std::env::var_os("ZOO_ZERO").is_some() {
            p.zero_offsets()?;
        }
        if let Ok(c) = std::env::var("ZOO_SHIFT") {
            let on = std::env::var("ZOO_SHIFT_ON").unwrap_or_else(|_| "_down".to_owned());
            p.shift_offsets(number(&c, "ZOO_SHIFT")?, &on)?;
        }
        // a shared batched input cannot carry the outliers of one shard
        if o.batch && p.head_count > 1 && !p.head_has_outliers() && p.batch_limit(p.head_first, p.head_count)? > 1 {
            let first = &p.scales[p.scale_off[p.head_first]..][..width];
            let shared = (p.head_first + 1..p.head_first + p.head_count).all(|g| {
                p.scales[p.scale_off[g]..][..width].iter().zip(first).all(|(a, b)| a.to_bits() == b.to_bits())
            });
            if shared {
                p.batch_head = true;
            }
        }
        Ok(p)
    }

    /// Open a projector with Step-A NPU graphs and tables (`step_a_manifest.json`) attached
    /// to the same resident [`Session`] and persistent device arena.
    pub fn open_with_step_a(
        pack: &Path,
        vocab: usize,
        width: usize,
        o: &ProjectorOptions,
        step_a_dir: &Path,
        verify_shared_weights: bool,
    ) -> Result<Self> {
        if o.dense.is_some() || o.host_fp32.is_some() || o.graphs.is_none() {
            return Err(Error::invalid("--npu-step-a requires --graphs (device NPU backend)"));
        }
        if o.prefill {
            return Err(Error::invalid("--npu-step-a is for single-token decode and cannot be combined with --prefill"));
        }
        let dims = Dims::open(&pack.join("dims.txt"))?;
        let kind = dims.text("kind")?;
        let layers = dims.usize("layers")?;
        let strict = kind == "nemotron_h";
        let manifest = StepAManifest::open(step_a_dir)?;
        manifest.check_model(&kind, width, vocab, layers)?;

        let (mut p, mut paths) = Self::plan(pack, vocab, width, o, strict, |path, _| dx_rt::inspect(path))?;
        if let Some(dir) = &o.graphs {
            if p.ffn_shards.is_empty() {
                crate::check_quant(pack, &[dir], &paths)?;
            } else {
                let mut overrides = BTreeMap::new();
                for (&g, &(first_sid, shard_count)) in &p.ffn_shards {
                    overrides.insert(p.graphs[g].name.clone(), paths[first_sid..first_sid + shard_count].to_vec());
                }
                crate::check_quant_with_overrides(pack, &[dir], &paths, &overrides)?;
            }
        }
        let ids = manifest.append_graphs(&mut paths);
        let mut plan = SessionPlan::open(&paths)?;
        if !p.ffn_groups.is_empty() {
            if ffn_shards::compact_decode_enabled() {
                plan = plan.with_compact_decode_groups(true);
            }
            if ffn_shards::compact_prefill_enabled() {
                plan = plan.with_compact_prefill_outputs(true);
            }
        }
        let base_mem = plan.memory_for(o.submission, &p.ffn_groups, p.pinned_graphs().as_ref())?;
        let budget = RESIDENT_LIMIT.saturating_sub(base_mem.device_bytes());
        let (arena, arena_layout) = build_arena(&manifest, &ids, plan.models(), budget)?;
        plan = plan.with_arena(arena).with_weight_verification(verify_shared_weights);
        let mut memory = plan.memory_for(o.submission, &p.ffn_groups, p.pinned_graphs().as_ref())?;
        memory.io_bytes = memory.io_bytes.saturating_add(arena_layout.arena_bytes);
        if !strict {
            eprintln!("planned_device_bytes={} step_a_arena_bytes={}", memory.device_bytes(), arena_layout.arena_bytes);
        }
        p.check_device_memory(memory)?;
        let mut session = match (p.ffn_groups.is_empty(), p.pinned_graphs()) {
            (true, Some(range)) => plan.load_with_pinned_io(o.submission, o.spin_us, range, project::DMA_BUDGET)?,
            (true, None) => plan.load(o.submission, o.spin_us)?,
            (false, Some(range)) => {
                plan.load_with_groups_and_pinned_io(o.submission, o.spin_us, &p.ffn_groups, range, project::DMA_BUDGET)?
            }
            (false, None) => plan.load_with_groups(o.submission, o.spin_us, &p.ffn_groups)?,
        };
        session.set_async_reap(o.async_reap);
        let arena_bytes = session.arena_bytes();
        let live = session.residency();
        p.session = Some(session);
        p.apply_live_residency_with_arena(live, arena_bytes)?;
        p.step_a = Some(StepARuntime::new(manifest, ids, arena_layout)?);
        if std::env::var_os("ZOO_ZERO").is_some() {
            p.zero_offsets()?;
        }
        if let Ok(c) = std::env::var("ZOO_SHIFT") {
            let on = std::env::var("ZOO_SHIFT_ON").unwrap_or_else(|_| "_down".to_owned());
            p.shift_offsets(number(&c, "ZOO_SHIFT")?, &on)?;
        }
        if o.batch && p.head_count > 1 && !p.head_has_outliers() && p.batch_limit(p.head_first, p.head_count)? > 1 {
            let first = &p.scales[p.scale_off[p.head_first]..][..width];
            let shared = (p.head_first + 1..p.head_first + p.head_count).all(|g| {
                p.scales[p.scale_off[g]..][..width].iter().zip(first).all(|(a, b)| a.to_bits() == b.to_bits())
            });
            if shared {
                p.batch_head = true;
            }
        }
        Ok(p)
    }

    /// Whether Step-A NPU execution is active on this projector.
    pub fn has_step_a(&self) -> bool {
        self.step_a.is_some()
    }

    pub(super) fn step_a_embed(&mut self, token: usize, dst: &mut [f32], t: &mut Timing) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.embed_token(session, token, dst, t)
    }

    pub(super) fn step_a_vision_splice(&mut self, embed: &[f32], dst: &mut [f32], t: &mut Timing) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.vision_splice(session, embed, dst, t)
    }

    pub(super) fn step_a_rmsnorm(
        &mut self,
        layer: usize,
        slot: NormSlot,
        x: &[f32],
        out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.layer_rmsnorm(session, layer, slot, x, out, t)
    }

    pub(super) fn step_a_final_norm(&mut self, x: &[f32], out: &mut [f32], t: &mut Timing) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.final_rmsnorm(session, x, out, t)
    }

    pub(super) fn step_a_residual_add_in_place(
        &mut self,
        h: &mut [f32],
        delta: &[f32],
        t: &mut Timing,
    ) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.residual_add_in_place(session, h, delta, t)
    }

    pub(super) fn step_a_residual_rmsnorm(
        &mut self,
        layer: usize,
        slot: NormSlot,
        h: &mut [f32],
        proj: &[f32],
        normed_out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.residual_rmsnorm(session, layer, slot, h, proj, normed_out, t)
    }

    pub(super) fn step_a_rmsnorm_residual(
        &mut self,
        layer: usize,
        slot: NormSlot,
        h: &mut [f32],
        proj: &[f32],
        t: &mut Timing,
    ) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.rmsnorm_residual(session, layer, slot, h, proj, t)
    }

    pub(super) fn step_a_rmsnorm_residual_scaled(
        &mut self,
        layer: usize,
        h: &mut [f32],
        proj: &[f32],
        t: &mut Timing,
    ) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.rmsnorm_residual_scaled(session, layer, h, proj, t)
    }

    pub(super) fn step_a_gemma4_ple_combine(
        &mut self,
        ple_token: Option<usize>,
        ctx: &[f32],
        out: &mut [f32],
        t: &mut Timing,
    ) -> Result<()> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.gemma4_ple_combine(session, ple_token, ctx, out, t)
    }

    pub(super) fn step_a_head_argmax(
        &mut self,
        hidden: &[f32],
        skip_final_norm: bool,
        t: &mut Timing,
    ) -> Result<usize> {
        let (Some(session), Some(sa)) = (self.session.as_mut(), self.step_a.as_mut()) else {
            return Err(Error::runtime("step_a is not enabled"));
        };
        sa.head_argmax(session, hidden, skip_final_norm, t)
    }

    /// Shard groups installed in the live projection session.
    pub fn ffn_shard_path(&self) -> crate::paths::PathReceipt {
        let groups = self.session.as_ref().map_or(0, |_| self.ffn_groups.len());
        let reason = if groups == 0 && self.ffn_shard_switch.enabled(true) {
            Some(if self.session.is_none() { "host_backend" } else { "no_eligible_shards" })
        } else {
            None
        };
        let mut receipt = crate::paths::PathReceipt::switched(
            "ffn_shards",
            self.ffn_shard_switch,
            if groups == 0 { "default" } else { "sharded" },
            if groups == 0 { "standard" } else { "npu" },
            reason,
        );
        receipt.groups = Some(groups);
        receipt
    }

    /// Enable or disable fast SIMD math on the host BF16 verification path.
    pub fn set_fast(&mut self, fast: bool) {
        self.fast = fast;
    }

    /// Enable or disable opt-in async submit+reap on the active device session.
    pub fn set_async_reap(&mut self, enabled: bool) {
        if let Some(session) = self.session.as_mut() {
            session.set_async_reap(enabled);
        }
    }

    fn plan_device(&mut self, paths: &[PathBuf], strict: bool, submission: Submission) -> Result<SessionPlan> {
        let mut plan = SessionPlan::open(paths)?;
        if !self.ffn_groups.is_empty() {
            if ffn_shards::compact_decode_enabled() {
                plan = plan.with_compact_decode_groups(true);
            }
            if ffn_shards::compact_prefill_enabled() {
                plan = plan.with_compact_prefill_outputs(true);
            }
        }
        let memory = plan.memory_for(submission, &self.ffn_groups, self.pinned_graphs().as_ref())?;
        if !strict {
            eprintln!("planned_device_bytes={}", memory.device_bytes());
        }
        self.check_device_memory(memory)?;
        Ok(plan)
    }

    fn apply_live_residency(&mut self, residency: Residency) -> Result<()> {
        self.apply_live_residency_with_arena(residency, 0)
    }

    fn apply_live_residency_with_arena(&mut self, residency: Residency, arena_bytes: u64) -> Result<()> {
        if let Some(mut memory) = self.device_storage {
            let total = PAGE
                .checked_add(residency.graph_bytes)
                .and_then(|v| v.checked_add(residency.io_bytes))
                .ok_or_else(|| Error::runtime("device memory accounting overflow"))?;
            let with_arena = total
                .checked_add(arena_bytes)
                .ok_or_else(|| Error::runtime("device memory accounting overflow"))?;
            if total != residency.device_bytes && with_arena != residency.device_bytes {
                return Err(Error::runtime(format!(
                    "live residency mismatch: device_bytes={} != PAGE + graph_bytes({}) + io_bytes({}) (+ arena {})",
                    residency.device_bytes, residency.graph_bytes, residency.io_bytes, arena_bytes
                )));
            }
            memory.graph_bytes = residency.graph_bytes;
            memory.io_bytes = residency.device_bytes.saturating_sub(PAGE + residency.graph_bytes);
            self.check_device_memory(memory)?;
        }
        Ok(())
    }

    fn check_device_memory(&mut self, memory: SessionMemory) -> Result<()> {
        let resident = memory.device_bytes();
        if resident >= RESIDENT_LIMIT {
            return Err(Error::runtime(format!("graph set exceeds the 3.5 GiB residency limit ({resident} bytes)")));
        }
        self.device_storage = Some(memory);
        Ok(())
    }

    /// Resolve manifests and validate the graphs without opening the device.
    fn plan(
        pack: &Path,
        vocab: usize,
        width: usize,
        o: &ProjectorOptions,
        strict: bool,
        inspect: impl FnMut(&Path, &Graph) -> Result<dx_rt::Model>,
    ) -> Result<(Self, Vec<PathBuf>)> {
        Self::plan_with_sharding(pack, vocab, width, o, strict, ffn_shards::request(), inspect)
    }

    /// Like [`Projector::plan`], with explicit control over sharded fused FFN discovery.
    fn plan_with_sharding(
        pack: &Path,
        vocab: usize,
        width: usize,
        o: &ProjectorOptions,
        strict: bool,
        ffn_shard_switch: dx_rt::PathSwitch,
        mut inspect: impl FnMut(&Path, &Graph) -> Result<dx_rt::Model>,
    ) -> Result<(Self, Vec<PathBuf>)> {
        let mut p = Self {
            graphs: Vec::new(),
            index: HashMap::new(),
            scales: Vec::new(),
            scale_off: Vec::new(),
            session: None,
            device_storage: None,
            #[cfg(test)]
            mock: None,
            #[cfg(test)]
            nemotron_mock: None,
            dense: None,
            fp32: None,
            embed: None,
            dense_off: Vec::new(),
            fp32_off: Vec::new(),
            head_row: Vec::new(),
            scaled: Vec::new(),
            head_first: 0,
            head_count: 0,
            batch_head: false,
            width,
            fast: false,
            zero: Vec::new(),
            shift: Vec::new(),
            batch_in: Vec::new(),
            batch_out: Vec::new(),
            gains: Vec::new(),
            picked: Vec::new(),
            pack128: None,
            row_io: Vec::new(),
            row_scratch: project::RowScratch::default(),
            prefill_seq: 0,
            outlier_k: Vec::new(),
            outlier_wt: Vec::new(),
            outlier_map: None,
            outlier_graphs: 0,
            order: Vec::new(),
            sid: Vec::new(),
            ffn_groups: Vec::new(),
            ffn_shard_switch,
            ffn_shards: HashMap::new(),
            ffn_low: Vec::new(),
            ffn_graphs: 0,
            gemma4_decode_first: None,
            step_a: None,
        };
        let device_graphs = o.graphs.is_some() && o.dense.is_none() && o.host_fp32.is_none();
        let fused_decode = match std::env::var_os("DX_GEMMA4_FUSED_DECODE").as_deref() {
            Some(value) => value == "1",
            None if device_graphs => pack
                .join("gemma4_decode.txt")
                .try_exists()
                .map_err(|error| Error::system("check gemma4_decode.txt", &error))?,
            None => false,
        };
        if fused_decode && !device_graphs {
            return Err(Error::invalid("DX_GEMMA4_FUSED_DECODE=1 requires device graphs"));
        }
        if strict && o.dense.is_some() {
            return Err(Error::invalid("nemotron_h has an untied head; use --host-fp32 instead of --fp32"));
        }
        if o.prefill_size.is_some() && (!strict || !o.prefill || !matches!(o.prefill_size, Some(16 | 128))) {
            return Err(Error::invalid("--prefill-seq requires --prefill and nemotron_h; use 16 or 128"));
        }
        let manifest =
            if strict { strict_records(&pack.join("graphs.txt"), 3)? } else { records(&pack.join("graphs.txt"), 3)? };
        let (mut max_in, mut head_rows, mut off, mut fp32_off) = (0, 0, 0, 0usize);
        for r in manifest {
            let (Ok(input), Ok(output)) = (r[1].parse::<usize>(), r[2].parse::<usize>()) else {
                if strict {
                    return Err(Error::runtime(format!("invalid graph record {}", r[0])));
                }
                break;
            };
            if strict
                && (input == 0 || output == 0 || input > (1 << 24) || output > (1 << 24) || p.index.contains_key(&r[0]))
            {
                return Err(Error::runtime(format!("invalid or duplicate graph {}", r[0])));
            }
            let head = r[0].starts_with("head");
            let padded = align(output as u64, 64)? as usize;
            p.index.insert(r[0].clone(), p.graphs.len());
            p.graphs.push(Graph {
                name: r[0].clone(),
                input,
                output,
                padded,
                head,
                seq: 1,
                fused: false,
                skip: false,
                raw: false,
            });
            p.dense_off.push(off);
            p.fp32_off.push(fp32_off);
            fp32_off = fp32_off
                .checked_add(input.checked_mul(output).ok_or_else(|| Error::runtime("graph size overflow"))?)
                .ok_or_else(|| Error::runtime("graph size overflow"))?;
            p.head_row.push(head_rows);
            if head {
                head_rows = head_rows.checked_add(output).ok_or_else(|| Error::runtime("head size overflow"))?;
            } else {
                off += input * output;
            }
            max_in = max_in.max(input);
        }
        if p.graphs.is_empty() {
            return Err(Error::runtime("no graphs"));
        }
        let mut head_done = false;
        let mut head_total = 0usize;
        for (g, graph) in p.graphs.iter().enumerate() {
            if graph.head {
                if head_done {
                    return Err(Error::runtime("head shards must be contiguous in graphs.txt"));
                }
                if graph.input != width {
                    return Err(Error::runtime(format!(
                        "head shard {} input {} != width {width}",
                        graph.name, graph.input
                    )));
                }
                if p.head_count == 0 {
                    p.head_first = g;
                }
                p.head_count += 1;
                head_total =
                    head_total.checked_add(graph.output).ok_or_else(|| Error::runtime("head size overflow"))?;
            } else if p.head_count > 0 {
                head_done = true;
            }
        }
        if p.head_count == 0 || head_total != vocab {
            return Err(Error::runtime(format!("head shards cover {head_total} rows, expected vocab {vocab}")));
        }
        p.scaled.resize(max_in, 0.0);
        let outliers = o.outliers && pack.join("outliers.txt").exists();
        if let Some(fp32) = &o.host_fp32 {
            if o.dense.is_some() || o.graphs.is_some() || !strict {
                return Err(Error::invalid("--host-fp32 requires a nemotron_h pack and no other projector"));
            }
            fp32_off.checked_mul(4).ok_or_else(|| Error::runtime("FP32 weight size overflow"))?;
            p.fp32 = Some(MappedFloats::open(fp32, fp32_off)?);
            if outliers {
                p.load_decode_scales(pack, strict)?;
            }
            if o.prefill {
                p.load_fp32_prefill(pack, outliers, o.prefill_size)?;
            }
            p.load_outliers(pack, strict, outliers, None)?;
            return Ok((p, Vec::new()));
        }
        if let Some(dense) = &o.dense {
            p.dense = Some(Table16::open(dense, 1, off)?);
            p.embed = Some(Table16::open(&pack.join("embed.bf16"), vocab, width)?);
            if o.prefill {
                // Host check of the prefill path: `<name>_p16` runs the dense projection row by row.
                p.prefill_seq = 16;
                for g in 0..p.graphs.len() {
                    if !p.graphs[g].head {
                        let name = format!("{}_p16", p.graphs[g].name);
                        p.index.insert(name, g);
                    }
                }
            }
            return Ok((p, Vec::new()));
        }
        let graph_dir =
            o.graphs.as_deref().ok_or_else(|| Error::invalid("--graphs, --fp32 or --host-fp32 required"))?;
        p.load_decode_scales(pack, strict)?;
        if o.prefill && pack.join("prefill.txt").exists() {
            p.load_prefill(pack, strict, o.prefill_size, o.fused_ffn)?;
        } else if o.prefill_size.is_some() {
            return Err(Error::runtime("--prefill-seq requires prefill.txt"));
        }
        let legacy_rows_hint = p.graphs.iter().find(|g| g.seq > 1).map(|g| g.seq);
        if o.prefill {
            p.pack128 = project::Pack::load(&mut p, pack)?;
        }
        if p.scales.iter().any(|&s| s <= 0.0) {
            return Err(Error::runtime("non-positive scale"));
        }
        p.load_outliers(pack, strict, outliers, legacy_rows_hint)?;
        if o.fused_ffn && pack.join("ffn.txt").exists() {
            let rows =
                if strict { strict_records(&pack.join("ffn.txt"), 3)? } else { records(&pack.join("ffn.txt"), 3)? };
            if strict {
                let mut seen = std::collections::HashSet::new();
                for row in &rows {
                    let name = &row[0];
                    let Some(base) = name.strip_suffix("_ffn") else {
                        return Err(Error::runtime(format!("invalid fused graph {name}")));
                    };
                    let (d, f) = (number::<usize>(&row[1], "ffn width")?, number::<usize>(&row[2], "ffn hidden")?);
                    let up = p.id(&format!("{base}_up"))?;
                    let down = p.id(&format!("{base}_down"))?;
                    if !seen.insert(name)
                        || d == 0
                        || f == 0
                        || (p.graphs[up].input, p.graphs[up].output) != (d, f)
                        || (p.graphs[down].input, p.graphs[down].output) != (f, d)
                    {
                        return Err(Error::runtime(format!("invalid fused graph {name}")));
                    }
                }
            }
            let mut seen_ffn = std::collections::HashSet::new();
            for (name, d) in parse_ffn(&rows) {
                let Some(layer) = name.strip_suffix("_ffn").filter(|base| !base.is_empty()) else {
                    return Err(Error::runtime(format!("invalid fused graph {name}")));
                };
                if d == 0 || !seen_ffn.insert(name.clone()) || p.index.contains_key(&name) {
                    return Err(Error::runtime(format!("invalid or duplicate fused graph {name}")));
                }
                if strict && ["_up", "_down"].iter().any(|suffix| p.outlier_k[p.index[&format!("{layer}{suffix}")]] > 0)
                {
                    continue;
                }
                for suffix in ["_gate_up", "_up", "_down"] {
                    if let Some(&g) = p.index.get(&format!("{layer}{suffix}")) {
                        p.graphs[g].skip = true;
                    }
                }
                let padded = align(d as u64, 64)? as usize;
                p.index.insert(name.clone(), p.graphs.len());
                p.graphs.push(Graph {
                    name,
                    input: d,
                    output: d,
                    padded,
                    head: false,
                    seq: 1,
                    fused: true,
                    skip: false,
                    raw: false,
                });
                p.scale_off.push(0);
                p.outlier_k.push(0);
                p.outlier_wt.push(None);
                p.ffn_graphs += 1;
            }
        }
        if let Ok(text) = std::fs::read_to_string(pack.join("raw.txt")) {
            let names = parse_raw(&text);
            for name in &names {
                let g =
                    *p.index.get(name).ok_or_else(|| Error::runtime(format!("raw.txt names unknown graph {name}")))?;
                if p.graphs[g].head || p.graphs[g].seq != 1 || p.outlier_k[g] > 0 {
                    return Err(Error::runtime(format!("raw.txt graph {name} must be a body graph without outliers")));
                }
                p.graphs[g].raw = true;
            }
            eprintln!("raw graphs={}", names.len());
        }
        if fused_decode {
            gemma4::load_decode_plan(&mut p, pack, o.prefill)?;
        }
        let remap = match std::fs::read_to_string(pack.join("graph_map.txt")) {
            Ok(text) => {
                let map = parse_graph_map(&text);
                eprintln!("graph_map entries={}", map.len());
                map
            }
            Err(_) => HashMap::new(),
        };
        let resolve_path = |g: &Graph| match remap.get(&g.name) {
            Some(file) if file.is_absolute() => file.clone(),
            Some(file) => graph_dir.join(file),
            None => graph_dir.join(format!("{}.dxnn", g.name)),
        };
        let mut discovered_shards = if ffn_shard_switch.enabled(true) {
            let specs: Vec<ffn_shards::FusedGraphSpec> = p
                .graphs
                .iter()
                .enumerate()
                .filter(|&(idx, g)| {
                    !g.skip && g.fused && !p.pack128.as_ref().is_some_and(|pk| pk.graphs.contains(&idx))
                })
                .map(|(idx, g)| ffn_shards::FusedGraphSpec {
                    graph_idx: idx,
                    name: g.name.clone(),
                    seq: g.seq,
                    base_path: resolve_path(g),
                })
                .collect();
            ffn_shards::discover_all(&specs)?
        } else {
            HashMap::new()
        };
        let mut paths = Vec::new();
        let (mut batch_in, mut batch_out) = (0, 0);
        p.row_io.resize(p.graphs.len(), None);
        for (idx, g) in p.graphs.iter_mut().enumerate() {
            if g.skip {
                p.sid.push(None);
                continue;
            }
            let first_sid = paths.len();
            p.sid.push(Some(first_sid));
            let path = resolve_path(g);
            let s = g.seq;
            let rows128 = p.pack128.as_ref().is_some_and(|pack| pack.graphs.contains(&idx));
            let shard_paths = discovered_shards.remove(&idx);
            let sharded = shard_paths.is_some();
            let (m, inspect_path) = if let Some(shards) = shard_paths {
                let mut models = Vec::with_capacity(shards.len());
                for sp in &shards {
                    models.push(inspect(sp, g)?);
                }
                ffn_shards::validate_shard_models(&g.name, &models, g.output, s)?;
                p.ffn_shards.insert(idx, (first_sid, shards.len()));
                p.ffn_groups.push((first_sid, shards.len()));
                let first_path = shards[0].clone();
                paths.extend(shards);
                (models.swap_remove(0), first_path)
            } else {
                let m = inspect(&path, g)?;
                paths.push(path.clone());
                (m, path)
            };
            let row_io = if sharded {
                (s > 1).then_some(project::Input::Float)
            } else {
                project::row_layout(g, &m, p.pack128.as_ref(), idx)
            };
            let legacy = s > 0
                && m.inputs.len() == 1
                && m.inputs[0].dtype == dx_rt::DType::F32
                && m.inputs[0].elements() == g.input * s
                && m.outputs.len() == 1
                && m.outputs[0].dtype == dx_rt::DType::F32
                && m.outputs[0].elements() >= g.output * s
                && m.outputs[0].elements() <= (g.output + 128) * s
                && m.outputs[0].elements() % s == 0;
            let ok = if sharded {
                true
            } else if g.fused && !rows128 && s > 1 {
                matches!(row_io, Some(project::Input::Float))
            } else {
                row_io.is_some() || (!rows128 && legacy)
            };
            if !ok {
                return Err(Error::runtime(format!("unexpected DXNN I/O in {}", inspect_path.display())));
            }
            g.padded = if sharded { g.output } else { m.outputs[0].elements() / s };
            if s > 1 {
                if !rows128 && legacy {
                    batch_in = batch_in.max(g.input * s);
                    batch_out = batch_out.max(g.padded * s);
                }
                p.row_io[idx] = row_io;
                p.prefill_seq = if strict { p.prefill_seq.max(s) } else { s };
            }
        }
        let max_in = p.graphs.iter().map(|g| g.input).max().unwrap_or(0);
        if p.scaled.len() < max_in {
            p.scaled.resize(max_in, 0.0);
        }
        p.batch_in = prefill::prefault(batch_in, 0.0);
        p.batch_out = prefill::prefault(batch_out, 0.0);
        p.gains = prefill::prefault(p.prefill_seq, 0.0);
        p.row_scratch = project::RowScratch::new(&p);
        Ok((p, paths))
    }

    fn pinned_graphs(&self) -> Option<std::ops::Range<usize>> {
        let pack = self.pack128.as_ref()?;
        let first = self.sid[pack.graphs.start].expect("first prefill graph is resident");
        Some(first..first + pack.graphs.len())
    }

    fn legacy_prefill_rows(&self) -> usize {
        match &self.pack128 {
            Some(pack) => self.graphs[..pack.graphs.start].iter().rev().find(|g| g.seq > 1).map_or(0, |g| g.seq),
            None => self.prefill_seq,
        }
    }

    /// Loaded prefill widths for the load report.
    pub fn prefill_rows(&self) -> String {
        let legacy = self.legacy_prefill_rows();
        if self.pack128.is_some() && legacy > 0 {
            format!("{legacy}+{}", project::ROWS)
        } else if self.prefill_seq == 128 && self.graphs.iter().any(|g| g.seq == 16) {
            "16+128".to_owned()
        } else {
            self.prefill_seq.to_string()
        }
    }

    fn load_decode_scales(&mut self, pack: &Path, strict: bool) -> Result<()> {
        let path = pack.join("scales.f32");
        self.scales = if strict { read_floats_strict(&path)? } else { read_floats(&path)? };
        let mut offset = 0;
        for g in &self.graphs {
            self.scale_off.push(offset);
            offset += g.input + g.output;
        }
        if offset != self.scales.len() {
            return Err(Error::runtime("scales.f32 size mismatch"));
        }
        Ok(())
    }

    fn load_fp32_prefill(&mut self, pack: &Path, outliers: bool, selected: Option<usize>) -> Result<()> {
        let decode = self.graphs.len();
        if outliers && pack.join("prefill.txt").exists() {
            self.load_prefill(pack, true, selected, false)?;
        } else {
            self.scale_off.resize(decode, 0);
            for seq in [16, 128].into_iter().filter(|&seq| selected.is_none_or(|selected| selected == seq)) {
                for g in 0..decode {
                    if self.graphs[g].head {
                        continue;
                    }
                    let mut copy = self.graphs[g].clone();
                    copy.name = format!("{}_p{seq}", copy.name);
                    copy.seq = seq;
                    self.index.insert(copy.name.clone(), self.graphs.len());
                    self.graphs.push(copy);
                    self.scale_off.push(self.scale_off[g]);
                }
            }
        }
        for graph in &self.graphs[decode..] {
            let base = graph.name.rsplit_once("_p").expect("validated row graph name").0;
            self.fp32_off.push(self.fp32_off[self.index[base]]);
            self.prefill_seq = self.prefill_seq.max(graph.seq);
        }
        Ok(())
    }

    fn load_outliers(&mut self, pack: &Path, strict: bool, enabled: bool, legacy_rows: Option<usize>) -> Result<()> {
        self.outlier_k.resize(self.graphs.len(), 0);
        self.outlier_wt.resize(self.graphs.len(), None);
        if !enabled {
            return Ok(());
        }
        if self.scales.iter().any(|&s| s <= 0.0) {
            return Err(Error::runtime("non-positive outlier scale"));
        }
        let path = pack.join("outliers.txt");
        let rows = if strict { strict_records(&path, 2)? } else { records(&path, 2)? };
        let twins =
            if strict { [Some(16), Some(128)] } else { [legacy_rows, self.pack128.as_ref().map(|_| project::ROWS)] };
        let mut total = 0usize;
        for r in rows {
            let Ok(k) = r[1].parse::<usize>() else {
                if strict {
                    return Err(Error::runtime(format!("invalid outlier count for {}", r[0])));
                }
                break;
            };
            let g = self.id(&r[0])?;
            let graph = &self.graphs[g];
            if k > graph.input || (strict && (graph.seq != 1 || graph.head || self.outlier_wt[g].is_some())) {
                return Err(Error::runtime(format!("invalid or duplicate outlier graph {}", r[0])));
            }
            for id in std::iter::once(g).chain(
                twins
                    .into_iter()
                    .flatten()
                    .filter_map(|seq| self.index.get(&format!("{}_p{seq}", graph.name)).copied()),
            ) {
                self.outlier_k[id] = k;
                self.outlier_wt[id] = Some(total);
            }
            total = graph
                .input
                .checked_mul(graph.output)
                .and_then(|n| total.checked_add(n))
                .ok_or_else(|| Error::runtime("outlier weight size overflow"))?;
            self.outlier_graphs += usize::from(k > 0 || !strict);
        }
        if total > 0 {
            total.checked_mul(2).ok_or_else(|| Error::runtime("outlier weight size overflow"))?;
            self.outlier_map = Some(Table16::open(&pack.join("outliers_wt.bf16"), 1, total)?);
        }
        Ok(())
    }

    fn load_prefill(&mut self, pack: &Path, strict: bool, selected: Option<usize>, fused_ffn: bool) -> Result<()> {
        let base_count = self.graphs.len();
        let rows =
            if strict { strict_records(&pack.join("prefill.txt"), 4)? } else { records(&pack.join("prefill.txt"), 4)? };
        let mut seen = std::collections::HashSet::new();
        let mut sizes = std::collections::HashSet::new();
        let mut so = self.scales.len();
        for r in rows {
            let (Ok(input), Ok(output), Ok(seq)) =
                (r[1].parse::<usize>(), r[2].parse::<usize>(), r[3].parse::<usize>())
            else {
                if strict {
                    return Err(Error::runtime(format!("invalid prefill record {}", r[0])));
                }
                break;
            };
            if strict {
                if input == 0 || output == 0 || ![16, 128].contains(&seq) || !seen.insert(r[0].clone()) {
                    return Err(Error::runtime(format!("invalid or duplicate prefill graph {}", r[0])));
                }
                sizes.insert(seq);
                let suffix = format!("_p{seq}");
                let base = r[0]
                    .strip_suffix(&suffix)
                    .ok_or_else(|| Error::runtime(format!("invalid prefill graph {}", r[0])))?;
                let original = self.id(base)?;
                let g = &self.graphs[original];
                if g.head || g.seq != 1 || (g.input, g.output) != (input, output) {
                    return Err(Error::runtime(format!("prefill graph shape mismatch {}", r[0])));
                }
            }
            let is_fused = !strict && r[0].ends_with(&format!("_ffn_p{seq}"));
            if is_fused && (input == 0 || input != output || seq <= 1) {
                return Err(Error::runtime(format!("invalid fused prefill FFN shape {}", r[0])));
            }
            let offset = so;
            if !is_fused {
                so = so
                    .checked_add(input)
                    .and_then(|v| v.checked_add(output))
                    .ok_or_else(|| Error::runtime("prefill scale size overflow"))?;
            }
            if (is_fused && !fused_ffn) || selected.is_some_and(|want| want != seq) {
                continue;
            }
            let padded = if is_fused { output } else { align(output as u64, 64)? as usize };
            self.index.insert(r[0].clone(), self.graphs.len());
            self.graphs.push(Graph {
                name: r[0].clone(),
                input,
                output,
                padded,
                head: false,
                seq,
                fused: is_fused,
                skip: false,
                raw: false,
            });
            self.scale_off.push(offset);
        }
        if strict {
            if sizes.is_empty() {
                return Err(Error::runtime("empty prefill graph manifest"));
            }
            if selected.is_some_and(|seq| !sizes.contains(&seq)) {
                return Err(Error::runtime("requested prefill graph size is absent"));
            }
            for seq in sizes {
                for g in &self.graphs[..base_count] {
                    if !g.head && !seen.contains(&format!("{}_p{seq}", g.name)) {
                        return Err(Error::runtime(format!("missing prefill graph {}_p{seq}", g.name)));
                    }
                }
            }
        }
        let scales = if strict {
            read_floats_strict(&pack.join("scales_prefill.f32"))?
        } else {
            read_floats(&pack.join("scales_prefill.f32"))?
        };
        self.scales.extend(scales);
        if so != self.scales.len() {
            return Err(Error::runtime("scales_prefill.f32 size mismatch"));
        }
        Ok(())
    }

    pub fn residency(&self) -> Residency {
        self.session.as_ref().map(Session::residency).unwrap_or_default()
    }

    pub fn post_load_weight_report(&self) -> Result<crate::SharedWeightReport> {
        self.session.as_ref().map_or_else(|| Ok(Default::default()), Session::post_load_weight_report)
    }

    pub fn verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        self.session.as_mut().map_or_else(|| Ok(Default::default()), Session::verify_shared_weights)
    }

    pub fn close_and_verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        self.session.take().map_or_else(|| Ok(Default::default()), Session::close_and_verify_shared_weights)
    }

    pub fn id(&self, name: &str) -> Result<usize> {
        self.index.get(name).copied().ok_or_else(|| Error::runtime(format!("missing graph {name}")))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn measure_offset(&mut self, g: usize, sg: usize, value: f32) -> Result<Vec<f32>> {
        let graph = &self.graphs[g];
        let session = self.session.as_mut().expect("device projector");
        if let Some(layout) = self.row_io[g] {
            return project::probe_offsets(session, sg, graph, layout, value);
        }
        let (s, input, padded) = (graph.seq, graph.input, graph.padded);
        let mut out = vec![0.0f32; padded * s];
        session.run_f32(sg, &vec![value; input * s], &mut out)?;
        Ok((0..padded).map(|o| out[o * s]).collect())
    }

    /// `ZOO_ZERO`: each graph's output for an all-zero input, subtracted from later outputs.
    fn zero_offsets(&mut self) -> Result<()> {
        self.zero = vec![Vec::new(); self.graphs.len()];
        let (mut worst, mut worst_name) = (0.0f64, String::new());
        for g in 0..self.graphs.len() {
            let Some(sg) = self.sid[g].filter(|_| !self.graphs[g].fused && !self.graphs[g].raw) else { continue };
            self.zero[g] = self.measure_offset(g, sg, 0.0)?;
            let n2: f64 = self.zero[g].iter().fold(0.0, |a, &v| a + f64::from(v) * f64::from(v));
            if n2.sqrt() > worst {
                worst = n2.sqrt();
                worst_name = self.graphs[g].name.clone();
            }
        }
        eprintln!("zero_offsets graphs={} largest_norm={} ({worst_name})", self.graphs.len(), fmt_g(worst, 6));
        Ok(())
    }

    /// `ZOO_SHIFT=c` on the graphs `on` names (a substring, or `PREFIX*SUFFIX`): feed
    /// `(x + c) / (1 + c)`, so inputs near 0 no longer take INT8 code 0, and recover
    /// `x W = (1 + c) (out - r)` with `r` the graph's output for the input `c / (1 + c)`.
    fn shift_offsets(&mut self, c: f32, on: &str) -> Result<()> {
        self.shift = vec![0.0; self.graphs.len()];
        self.zero.resize(self.graphs.len(), Vec::new());
        let mut count = 0;
        for g in 0..self.graphs.len() {
            if self.graphs[g].head || !matches(&self.graphs[g].name, on) {
                continue;
            }
            let Some(sg) = self.sid[g].filter(|_| !self.graphs[g].fused && !self.graphs[g].raw) else { continue };
            self.zero[g] = self.measure_offset(g, sg, c / (1.0 + c))?;
            self.shift[g] = c;
            count += 1;
        }
        eprintln!("shift_offsets c={} graphs={count}", fmt_g(f64::from(c), 6));
        Ok(())
    }

    fn z(&self, g: usize, o: usize) -> f32 {
        self.zero.get(g).and_then(|z| z.get(o)).copied().unwrap_or(0.0)
    }

    fn sh(&self, g: usize) -> f32 {
        self.shift.get(g).copied().unwrap_or(0.0)
    }

    /// Head shards from `first` that fit one shared-input batch in the mapped window (a
    /// multiple of 3 when the rest needs another batch).
    fn batch_limit(&self, first: usize, count: usize) -> Result<usize> {
        let session = self.session.as_ref().expect("device projector");
        let mem = session.residency();
        if count <= 1 || mem.batch_capacity <= 1 || mem.mapped_bytes as u64 <= PAGE {
            return Ok(1);
        }
        let cap = count.min(mem.batch_capacity as usize);
        let sid = |g: usize| self.sid[g].ok_or_else(|| Error::runtime("head shard left out of the session"));
        let mut bytes = PAGE + u64::from(session.model(sid(first)?)?.input_bytes);
        let mut fit = 0;
        while fit < cap {
            let arena = u64::from(session.model(sid(first + fit)?)?.output_arena);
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

    fn add_outliers(&self, g: usize, x: &[f32], y: &mut [f32], k: usize) {
        let (Some(map), Some(at)) = (&self.outlier_map, self.outlier_wt[g]) else { return };
        let out = self.graphs[g].output;
        let wt = &map.all()[at..];
        for &c in &self.order[..k] {
            let xc = x[c];
            for (y, &w) in y[..out].iter_mut().zip(&wt[c * out..(c + 1) * out]) {
                *y = xc.mul_add(math_bf16(w), *y);
            }
        }
    }

    fn split_projection_outliers(&mut self, g: usize, x: &[f32], k: usize) {
        let so = self.scale_off[g];
        let input = x.len();
        let scaled = &mut self.scaled[..input];
        for ((d, &v), &scale) in scaled.iter_mut().zip(x).zip(&self.scales[so..so + input]) {
            *d = v * scale;
        }
        split_outliers(&mut self.order, scaled, k);
    }

    /// Run `n <= seq` rows (row-major `n x input`) through a static prefill graph laid out
    /// `[1, C, 1, S]`.
    pub fn run_batch(&mut self, g: usize, x: &[f32], n: usize, y: &mut [f32], t: &mut Timing) -> Result<()> {
        self.run_batch_on(g, x, n, y, None, t)
    }

    pub(super) fn run_batch_on(
        &mut self,
        g: usize,
        x: &[f32],
        n: usize,
        y: &mut [f32],
        pool: Option<&rayon::ThreadPool>,
        t: &mut Timing,
    ) -> Result<()> {
        if self.fp32.is_some() {
            let graph = &self.graphs[g];
            let (input, output) = (graph.input, graph.output);
            if n == 0 || n > graph.seq || x.len() != n * input || y.len() != n * output {
                return Err(Error::runtime(format!("prefill projection shape {}", graph.name)));
            }
            for (row, out) in x.chunks_exact(input).zip(y.chunks_exact_mut(output)) {
                self.run_on(g, row, out, pool, t)?;
            }
            return Ok(());
        }
        #[cfg(test)]
        let has_nemotron_mock = self.nemotron_mock.is_some();
        #[cfg(not(test))]
        let has_nemotron_mock = false;
        if self.dense.is_none()
            && !has_nemotron_mock
            && (self.pack128.as_ref().is_some_and(|p| p.graphs.contains(&g))
                || matches!(self.row_io.get(g), Some(Some(project::Input::Float | project::Input::Fixed))))
        {
            return self.run_qwen_batch(g, x, n, y, pool, t);
        }
        self.run_legacy_batch(g, x, n, y, t)
    }

    fn run_legacy_batch(&mut self, g: usize, x: &[f32], n: usize, y: &mut [f32], t: &mut Timing) -> Result<()> {
        let (input, output, padded, s) =
            (self.graphs[g].input, self.graphs[g].output, self.graphs[g].padded, self.graphs[g].seq);
        if n == 0 || n.checked_mul(input) != Some(x.len()) || n.checked_mul(output) != Some(y.len()) {
            return Err(Error::runtime(format!("prefill projection shape {}", self.graphs[g].name)));
        }
        if self.dense.is_some() {
            for r in 0..n {
                self.run(g, &x[r * input..(r + 1) * input], &mut y[r * output..(r + 1) * output], t)?;
            }
            return Ok(());
        }
        if s <= 1 || n > s {
            return Err(Error::runtime(format!("prefill rows exceed graph seq {}", self.graphs[g].name)));
        }
        if input.checked_mul(s).is_none_or(|need| self.batch_in.len() < need)
            || padded.checked_mul(s).is_none_or(|need| self.batch_out.len() < need)
            || self.scaled.len() < input
        {
            return Err(Error::runtime(format!("prefill scratch too small for {}", self.graphs[g].name)));
        }
        let so = self.scale_off[g];
        self.batch_in[..input * s].fill(0.0);
        self.gains.resize(n, 0.0);
        let k = self.outlier_k[g];
        self.picked.resize(n * k, 0);
        let shift = self.sh(g);
        for r in 0..n {
            let row = &x[r * input..(r + 1) * input];
            for ((d, &v), &sc) in self.scaled[..input].iter_mut().zip(row).zip(&self.scales[so..so + input]) {
                *d = v * sc;
            }
            if k > 0 {
                split_outliers(&mut self.order, &mut self.scaled[..input], k);
                self.picked[r * k..(r + 1) * k].copy_from_slice(&self.order[..k]);
            }
            let gain = absmax(&self.scaled[..input]);
            let inv = 1.0 / gain;
            let sa = 1.0 / (1.0 + shift);
            let sb = shift * sa;
            for (i, &v) in self.scaled[..input].iter().enumerate() {
                self.batch_in[i * s + r] = (v * inv).mul_add(sa, sb);
            }
            self.gains[r] = gain;
        }
        let start = Instant::now();
        let sg = self.sid[g]
            .ok_or_else(|| Error::runtime(format!("graph left out of the session: {}", self.graphs[g].name)))?;
        #[cfg(test)]
        let mocked = if let Some(mock) = &self.nemotron_mock {
            mock.run(
                g,
                &self.graphs[g],
                &self.scales[so..so + input + output],
                &self.batch_in[..input * s],
                &mut self.batch_out[..padded * s],
            );
            true
        } else {
            false
        };
        #[cfg(not(test))]
        let mocked = false;
        if !mocked {
            let session = self.session.as_mut().expect("device projector");
            let r = session.run_f32(sg, &self.batch_in[..input * s], &mut self.batch_out[..padded * s])?;
            t.device += f64::from(r.inf_time) / 1000.0;
        }
        t.runtime += ms(start);
        let m = 1.0 + shift;
        for r in 0..n {
            let row = &mut y[r * output..(r + 1) * output];
            for (o, v) in row.iter_mut().enumerate() {
                *v = (m * (self.batch_out[o * s + r] - self.z(g, o))) * (self.scales[so + input + o] * self.gains[r]);
            }
            if k > 0 {
                self.order[..k].copy_from_slice(&self.picked[r * k..(r + 1) * k]);
                self.add_outliers(g, &x[r * input..(r + 1) * input], row, k);
            }
        }
        Ok(())
    }

    /// One token through graph `g` (a `raw.txt` graph goes through [`Self::run_raw`]).
    pub fn run(&mut self, g: usize, x: &[f32], y: &mut [f32], t: &mut Timing) -> Result<()> {
        self.run_on(g, x, y, None, t)
    }

    fn run_on(
        &mut self,
        g: usize,
        x: &[f32],
        y: &mut [f32],
        pool: Option<&rayon::ThreadPool>,
        t: &mut Timing,
    ) -> Result<()> {
        let (input, output) = (self.graphs[g].input, self.graphs[g].output);
        if x.len() != input || y.len() != output {
            return Err(Error::runtime(format!("projection shape {}", self.graphs[g].name)));
        }
        if self.fp32.is_some() {
            let k = self.outlier_k[g];
            let residual = if k == 0 {
                x
            } else {
                self.split_projection_outliers(g, x, k);
                let residual = &mut self.scaled[..input];
                residual.copy_from_slice(x);
                for &channel in &self.order[..k] {
                    residual[channel] = 0.0;
                }
                residual
            };
            let fp32 = self.fp32.as_ref().expect("FP32 projector");
            let w = &fp32.values()[self.fp32_off[g]..];
            prefill::for_rows(pool, y, 1, |r, out| out[0] = math::dot(residual, &w[r * input..(r + 1) * input]));
            if k > 0 {
                self.add_outliers(g, x, y, k);
            }
            return Ok(());
        }
        if self.graphs[g].raw && self.dense.is_none() {
            return self.run_raw(g, x, y, t);
        }
        if let Some(dense) = &self.dense {
            use rayon::prelude::*;
            let w = if self.graphs[g].head {
                &self.embed.as_ref().expect("dense embed").all()[self.head_row[g] * self.width..]
            } else {
                &dense.all()[self.dense_off[g]..]
            };
            let fast = self.fast;
            y.par_iter_mut().enumerate().for_each(|(r, v)| {
                let row = &w[r * input..(r + 1) * input];
                *v = if fast { crate::host_simd::dot_bf16_fast(x, row) } else { math::dot_bf(x, row) };
            });
            return Ok(());
        }
        let so = self.scale_off[g];
        let k = self.outlier_k[g];
        let c = self.sh(g);
        let m = 1.0 + c;
        let sg = self.sid[g]
            .ok_or_else(|| Error::runtime(format!("graph left out of the session: {}", self.graphs[g].name)))?;
        if k > 0 {
            self.split_projection_outliers(g, x, k);
            let gain = absmax(&self.scaled[..input]);
            let inv = 1.0 / gain;
            if c != 0.0 {
                let sa = 1.0 / m;
                let sb = c * sa;
                for v in &mut self.scaled[..input] {
                    *v = (*v * inv).mul_add(sa, sb);
                }
            } else {
                for v in &mut self.scaled[..input] {
                    *v *= inv;
                }
            }
            let out_s = &self.scales[so + input..so + input + output];
            let zero = self.zero.get(g).map(Vec::as_slice).unwrap_or(&[]);
            let start = Instant::now();
            #[cfg(test)]
            if let Some(mock) = &self.nemotron_mock {
                let mut padded_out = vec![0.0f32; self.graphs[g].padded];
                mock.run(
                    g,
                    &self.graphs[g],
                    &self.scales[so..so + input + output],
                    &self.scaled[..input],
                    &mut padded_out,
                );
                rescale_output(&padded_out[..output], zero, out_s, m, gain, y);
                t.runtime += ms(start);
                self.add_outliers(g, x, y, k);
                return Ok(());
            }
            let scaled = &self.scaled[..input];
            let session = self.session.as_mut().expect("device projector");
            let (r, ()) = session.run_f32_with(
                sg,
                |dst| dst.copy_from_slice(scaled),
                |out| rescale_output(&out[..output], zero, out_s, m, gain, y),
            )?;
            t.device += f64::from(r.inf_time) / 1000.0;
            t.runtime += ms(start);
            self.add_outliers(g, x, y, k);
            return Ok(());
        }
        let in_s = &self.scales[so..so + input];
        let out_s = &self.scales[so + input..so + input + output];
        let zero = self.zero.get(g).map(Vec::as_slice).unwrap_or(&[]);
        let start = Instant::now();
        #[cfg(test)]
        if let Some(mock) = &self.nemotron_mock {
            let gain = crate::kernels::normalize(x, in_s, &mut self.scaled[..input]);
            if c != 0.0 {
                let sa = 1.0 / m;
                let sb = c * sa;
                for v in &mut self.scaled[..input] {
                    *v = v.mul_add(sa, sb);
                }
            }
            let mut padded_out = vec![0.0f32; self.graphs[g].padded];
            mock.run(g, &self.graphs[g], &self.scales[so..so + input + output], &self.scaled[..input], &mut padded_out);
            rescale_output(&padded_out[..output], zero, out_s, m, gain, y);
            t.runtime += ms(start);
            return Ok(());
        }
        let gain = Cell::new(0.0f32);
        let session = self.session.as_mut().expect("device projector");
        let (r, ()) = session.run_f32_with(
            sg,
            |dst| {
                let g = crate::kernels::normalize(x, in_s, dst);
                if c != 0.0 {
                    let sa = 1.0 / m;
                    let sb = c * sa;
                    for v in dst.iter_mut() {
                        *v = v.mul_add(sa, sb);
                    }
                }
                gain.set(g);
            },
            |out| rescale_output(&out[..output], zero, out_s, m, gain.get(), y),
        )?;
        t.device += f64::from(r.inf_time) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// A fused or `raw.txt` graph: raw f32 in (no input scale, gain or outlier split) and the
    /// first `y.len()` output values out.
    pub fn run_raw(&mut self, g: usize, x: &[f32], y: &mut [f32], t: &mut Timing) -> Result<()> {
        let (input, padded) = (self.graphs[g].input, self.graphs[g].padded);
        if x.len() != input || y.len() > padded {
            return Err(Error::runtime(format!("fused shape {}", self.graphs[g].name)));
        }
        let sg = self.sid[g]
            .ok_or_else(|| Error::runtime(format!("graph left out of the session: {}", self.graphs[g].name)))?;
        let start = Instant::now();
        #[cfg(test)]
        if let Some(mock) = &self.nemotron_mock {
            let mut padded_out = vec![0.0f32; padded];
            mock.run_fused(g, &self.graphs, x, &mut padded_out);
            y.copy_from_slice(&padded_out[..y.len()]);
            t.runtime += ms(start);
            return Ok(());
        }
        if let Some(&(sg_first, shard_count)) = self.ffn_shards.get(&g) {
            if y.len() != padded {
                return Err(Error::invalid("sharded FFN requires a full output row"));
            }
            let session = self.session.as_mut().expect("device projector");
            self.ffn_low.resize(y.len(), 0.0);
            let mut planes = ffn_shards::DownPlanes { width: padded, high: y, low: &mut self.ffn_low };
            let fill = |m: &dx_rt::Model, dst: &mut [u8]| ffn_shards::write_f32_decode_input(m, x, dst);
            let us = if let Some(group_id) = session.group_of(sg_first) {
                session.run_group_with(group_id, fill, |m, data, offsets| planes.group(m, data, offsets))?.0
            } else {
                let mut total_us = 0u64;
                for s in 0..shard_count {
                    let (r, ()) = session.run_raw_with(sg_first + s, fill, |m, data| planes.add(m, data, s == 0))?;
                    total_us += u64::from(r.inf_time);
                }
                total_us
            };
            planes.finish();
            t.device += us as f64 / 1000.0;
            t.runtime += ms(start);
            return Ok(());
        }
        let session = self.session.as_mut().expect("device projector");
        let (r, ()) =
            session.run_f32_with(sg, |dst| dst.copy_from_slice(x), |out| y.copy_from_slice(&out[..y.len()]))?;
        t.device += f64::from(r.inf_time) / 1000.0;
        t.runtime += ms(start);
        Ok(())
    }

    /// The fused feed-forward graph of `layer` (`lLL_ffn`), when the pack lists one.
    pub fn fused_ffn(&self, layer: usize) -> Option<usize> {
        self.index.get(&format!("l{layer:02}_ffn")).copied().filter(|&g| self.graphs[g].fused)
    }

    /// The vocabulary head: every `head*` shard on `x`, concatenated into `logits`.
    pub fn head(&mut self, x: &[f32], logits: &mut [f32], t: &mut Timing) -> Result<()> {
        self.head_on(x, logits, None, t)
    }

    fn head_on(
        &mut self,
        x: &[f32],
        logits: &mut [f32],
        pool: Option<&rayon::ThreadPool>,
        t: &mut Timing,
    ) -> Result<()> {
        let start = Instant::now();
        let (first, count) = (self.head_first, self.head_count);
        if self.dense.is_some() || self.fp32.is_some() || !self.batch_head {
            let device = t.device;
            let mut off = 0;
            for g in first..first + count {
                let out = self.graphs[g].output;
                self.run_on(g, x, &mut logits[off..off + out], pool, t)?;
                off += out;
            }
            t.head_wall = ms(start);
            t.head_device = t.device - device;
            return Ok(());
        }
        let width = self.width;
        let in_so = self.scale_off[first];
        let mut fw = 0.0;
        let (mut done, mut off) = (0, 0);
        while done < count {
            let chunk = self.batch_limit(first + done, count - done)?;
            let hs = self.sid[first + done].ok_or_else(|| Error::runtime("head shard left out of the session"))?;
            let gain = Cell::new(0.0f32);
            let in_s = &self.scales[in_so..in_so + width];
            let scales = &self.scales;
            let scale_off = &self.scale_off;
            let graphs = &self.graphs;
            let zero = &self.zero;
            let session = self.session.as_mut().expect("device projector");
            let us = session.run_shared_f32_with(
                hs,
                chunk,
                |dst| gain.set(crate::kernels::normalize(&x[..width], in_s, dst)),
                |local, out| {
                    let g = first + done + local;
                    let n = graphs[g].output;
                    let so = scale_off[g] + graphs[g].input;
                    let z = zero.get(g).map(Vec::as_slice).unwrap_or(&[]);
                    rescale_output(&out[..n], z, &scales[so..so + n], 1.0, gain.get(), &mut logits[off..off + n]);
                    off += n;
                },
            )?;
            fw += us as f64 / 1000.0;
            done += chunk;
        }
        t.head_wall = ms(start);
        t.head_device = fw;
        t.runtime += t.head_wall;
        t.device += fw;
        Ok(())
    }

    fn head_has_outliers(&self) -> bool {
        (self.head_first..self.head_first + self.head_count).any(|g| self.outlier_k.get(g).is_some_and(|&k| k > 0))
    }

    /// Greedy vocabulary head: computes the exact argmax token ID. Only host FP32
    /// materializes the full logit buffer.
    pub fn head_argmax(&mut self, x: &[f32], t: &mut Timing) -> Result<usize> {
        let start = Instant::now();
        let (first, count) = (self.head_first, self.head_count);
        if self.dense.is_some() {
            use rayon::prelude::*;
            let embed = self.embed.as_ref().expect("dense embed");
            let width = self.width;
            let vocab = embed.rows();
            let fast = self.fast;
            let w = embed.all();
            let first_val =
                if fast { crate::host_simd::dot_bf16_fast(x, &w[..width]) } else { math::dot_bf(x, &w[..width]) };
            if first_val.is_nan() {
                t.head_wall = ms(start);
                return Ok(0);
            }
            let (best_idx, _) = (0..vocab)
                .into_par_iter()
                .map(|r| {
                    let row = &w[r * width..(r + 1) * width];
                    let v = if fast { crate::host_simd::dot_bf16_fast(x, row) } else { math::dot_bf(x, row) };
                    (r, v)
                })
                .reduce(
                    || (0usize, first_val),
                    |(bi, bv), (ri, rv)| {
                        if bv < rv || (bv == rv && ri < bi) { (ri, rv) } else { (bi, bv) }
                    },
                );
            t.head_wall = ms(start);
            return Ok(best_idx);
        }
        // the device argmax below takes no outlier split; the full logits do
        if self.fp32.is_some() || self.head_has_outliers() {
            let vocab: usize = self.graphs[first..first + count].iter().map(|g| g.output).sum();
            if vocab == 0 {
                return Err(Error::runtime("missing head graphs"));
            }
            let mut logits = vec![0.0f32; vocab];
            self.head(x, &mut logits, t)?;
            return Ok(math::argmax(&logits));
        }
        let width = self.width;
        let in_so = self.scale_off[first];
        let mut fw = 0.0;
        let (mut best_idx, mut best_val, mut first_nan) = (0usize, f32::NEG_INFINITY, false);
        let (mut done, mut off) = (0usize, 0usize);
        if !self.batch_head {
            let device_before = t.device;
            for g in first..first + count {
                let sg = self.sid[g].ok_or_else(|| {
                    Error::runtime(format!("head shard left out of the session: {}", self.graphs[g].name))
                })?;
                let n = self.graphs[g].output;
                let so = self.scale_off[g];
                let in_s = &self.scales[so..so + width];
                let out_s = &self.scales[so + width..so + width + n];
                let zero = self.zero.get(g).map(Vec::as_slice).unwrap_or(&[]);
                let gain = Cell::new(0.0f32);
                let call_start = Instant::now();
                let session = self.session.as_mut().expect("device projector");
                let (r, (local_idx, local_val)) = session.run_f32_with(
                    sg,
                    |dst| gain.set(crate::kernels::normalize(&x[..width], in_s, dst)),
                    |out| {
                        crate::host_simd::shard_argmax_scaled_in_shard(&out[..n], zero, out_s, gain.get(), g == first)
                    },
                )?;
                t.device += f64::from(r.inf_time) / 1000.0;
                t.runtime += ms(call_start);
                if g == first && local_val.is_nan() {
                    first_nan = true;
                } else if !first_nan && (g == first || best_val < local_val) {
                    best_val = local_val;
                    best_idx = off + local_idx;
                }
                off += n;
            }
            t.head_wall = ms(start);
            t.head_device = t.device - device_before;
            return Ok(if first_nan { 0 } else { best_idx });
        }
        while done < count {
            let chunk = self.batch_limit(first + done, count - done)?;
            let hs = self.sid[first + done].ok_or_else(|| Error::runtime("head shard left out of the session"))?;
            let gain = Cell::new(0.0f32);
            let in_s = &self.scales[in_so..in_so + width];
            let scales = &self.scales;
            let scale_off = &self.scale_off;
            let graphs = &self.graphs;
            let zero = &self.zero;
            let session = self.session.as_mut().expect("device projector");
            let us = session.run_shared_f32_with(
                hs,
                chunk,
                |dst| gain.set(crate::kernels::normalize(&x[..width], in_s, dst)),
                |local, out| {
                    let g = first + done + local;
                    let n = graphs[g].output;
                    let so = scale_off[g] + graphs[g].input;
                    let z = zero.get(g).map(Vec::as_slice).unwrap_or(&[]);
                    let (local_idx, local_val) = crate::host_simd::shard_argmax_scaled_in_shard(
                        &out[..n],
                        z,
                        &scales[so..so + n],
                        gain.get(),
                        g == first,
                    );
                    if g == first && local_val.is_nan() {
                        first_nan = true;
                    } else if !first_nan && (g == first || best_val < local_val) {
                        best_val = local_val;
                        best_idx = off + local_idx;
                    }
                    off += n;
                },
            )?;
            fw += us as f64 / 1000.0;
            done += chunk;
        }
        t.head_wall = ms(start);
        t.head_device = fw;
        t.runtime += t.head_wall;
        t.device += fw;
        Ok(if first_nan { 0 } else { best_idx })
    }
}

/// `(shift_mul * (raw - zero)) * (out_scale * gain)` per value. The case without zero points has its own loops: with one
/// loop for both, the compiler loads the missing values with an all-zero mask from an address that does not exist. Each
/// such load (8 values) takes about 100 ns on x86-64.
#[inline]
fn rescale_output(raw: &[f32], zero: &[f32], out_scale: &[f32], shift_mul: f32, gain: f32, dst: &mut [f32]) {
    if zero.is_empty() && shift_mul == 1.0 {
        for ((d, &r), &s) in dst.iter_mut().zip(raw).zip(out_scale) {
            *d = r * (s * gain);
        }
    } else if zero.is_empty() {
        for ((d, &r), &s) in dst.iter_mut().zip(raw).zip(out_scale) {
            *d = (shift_mul * r) * (s * gain);
        }
    } else if zero.len() >= dst.len() {
        for (((d, &r), &z), &s) in dst.iter_mut().zip(raw).zip(zero).zip(out_scale) {
            *d = (shift_mul * (r - z)) * (s * gain);
        }
    } else {
        for (i, ((d, &r), &s)) in dst.iter_mut().zip(raw).zip(out_scale).enumerate() {
            let z = zero.get(i).copied().unwrap_or(0.0);
            *d = (shift_mul * (r - z)) * (s * gain);
        }
    }
}

impl std::fmt::Debug for Projector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Projector")
            .field("graphs", &self.graphs.len())
            .field("device", &self.session.is_some())
            .field("batch_head", &self.batch_head)
            .field("prefill_seq", &self.prefill_seq)
            .field("outlier_graphs", &self.outlier_graphs)
            .field("ffn_groups", &self.ffn_groups.len())
            .finish_non_exhaustive()
    }
}

fn math_bf16(bits: u16) -> f32 {
    crate::kernels::bf16(bits)
}

/// `max(1e-8, max |v|)`.
fn absmax(v: &[f32]) -> f32 {
    v.iter().fold(1.0e-8f32, |g, &x| if g < x.abs() { x.abs() } else { g })
}

/// Zero the `k` largest `|scaled|` inputs and leave their indices first in `order`, in
/// the order libstdc++'s `nth_element` leaves them.
fn split_outliers(order: &mut Vec<usize>, scaled: &mut [f32], k: usize) {
    order.resize(scaled.len(), 0);
    select_outliers(order, scaled, k);
}

fn select_outliers(order: &mut [usize], scaled: &mut [f32], k: usize) {
    for (i, at) in order.iter_mut().enumerate() {
        *at = i;
    }
    {
        let s = &*scaled;
        nth_element(order, k, &|a, b| s[a].abs() > s[b].abs());
    }
    for &i in &order[..k] {
        scaled[i] = 0.0;
    }
}

/// `ffn.txt` records (`lLL_ffn D F`): the fused graphs and their width `D`, up to the first
/// malformed record.
fn parse_ffn(records: &[Vec<String>]) -> Vec<(String, usize)> {
    records
        .iter()
        .map_while(|r| {
            let (Ok(d), Ok(_)) = (r[1].parse::<usize>(), r[2].parse::<usize>()) else { return None };
            Some((r[0].clone(), d))
        })
        .collect()
}

/// `raw.txt`: the first word of each line that does not start with `#`.
fn parse_raw(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter(|name| !name.starts_with('#'))
        .map(str::to_owned)
        .collect()
}

/// `graph_map.txt`: `NAME FILE [BITS]` per line; lines starting with `#` and lines without
/// a file are skipped.
fn parse_graph_map(text: &str) -> HashMap<String, PathBuf> {
    text.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let (name, file) = (words.next()?, words.next()?);
            (!name.starts_with('#')).then(|| (name.to_owned(), PathBuf::from(file)))
        })
        .collect()
}

/// `name` contains `on`, or matches `PREFIX*SUFFIX`.
fn matches(name: &str, on: &str) -> bool {
    match on.split_once('*') {
        None => name.contains(on),
        Some((prefix, suffix)) => name.len() + 1 >= on.len() && name.starts_with(prefix) && name.ends_with(suffix),
    }
}

/// `printf("%.*g")`: `precision` significant digits, trailing zeros removed.
pub fn fmt_g(v: f64, precision: usize) -> String {
    if !v.is_finite() {
        return if v.is_nan() {
            if v.is_sign_negative() { "-nan" } else { "nan" }.to_owned()
        } else if v < 0.0 {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    let p = precision.max(1);
    let sci = format!("{:.*e}", p - 1, v);
    let (mantissa, exp) = sci.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let trim = |s: &str| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s.to_owned() }
    };
    if exp < -4 || exp >= p as i32 {
        format!("{}e{}{:02}", trim(mantissa), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        trim(&format!("{:.*}", (p as i32 - 1 - exp) as usize, v))
    }
}

/// Pack values shared by every decoder: dims, the bfloat16 embedding and `host.f32`, read
/// in order.
enum Embedding {
    Bf16(Table16),
    Fp32(MappedFloats, usize),
}

struct Common {
    dims: Dims,
    embed: Embedding,
    host: Vec<f32>,
    cursor: usize,
}

impl Common {
    fn open(pack: &Path) -> Result<Self> {
        Self::open_with_embedding(pack, false)
    }

    fn open_with_embedding(pack: &Path, host_fp32: bool) -> Result<Self> {
        let dims = Dims::open(&pack.join("dims.txt"))?;
        let (vocab, width) = (dims.usize("vocab")?, dims.usize("width")?);
        let strict = dims.text("kind").is_ok_and(|k| k == "nemotron_h");
        let fp32 = pack.join("embed.f32");
        let use_fp32 = host_fp32 && fp32.try_exists().map_err(|e| Error::system("stat embed.f32", &e))?;
        let elements = vocab.checked_mul(width).ok_or_else(|| Error::runtime("embedding size overflow"))?;
        elements.checked_mul(if use_fp32 { 4 } else { 2 }).ok_or_else(|| Error::runtime("embedding size overflow"))?;
        let embed = if use_fp32 {
            Embedding::Fp32(MappedFloats::open(&fp32, elements)?, width)
        } else {
            Embedding::Bf16(Table16::open(&pack.join("embed.bf16"), vocab, width)?)
        };
        let host =
            if strict { read_floats_strict(&pack.join("host.f32"))? } else { read_floats(&pack.join("host.f32"))? };
        if host.len() != dims.usize("host_floats")? {
            return Err(Error::runtime("host.f32 size mismatch"));
        }
        Ok(Self { dims, embed, host, cursor: 0 })
    }

    fn take(&mut self, n: usize) -> Result<Vec<f32>> {
        let end = self.cursor.checked_add(n).ok_or_else(|| Error::runtime("host.f32 offset overflow"))?;
        let v = self.host.get(self.cursor..end).ok_or_else(|| Error::runtime("host.f32 too small"))?;
        self.cursor = end;
        Ok(v.to_vec())
    }

    fn finish(&self) -> Result<()> {
        if self.cursor != self.host.len() {
            return Err(Error::runtime("host.f32 layout mismatch"));
        }
        Ok(())
    }

    fn embedding_bytes(&self) -> u64 {
        match &self.embed {
            Embedding::Bf16(table) => size_of_val(table.all()) as u64,
            Embedding::Fp32(map, _) => size_of_val(map.values()) as u64,
        }
    }

    /// Read a token's embedding into `out` with the model's embedding gain.
    fn lookup(&self, id: usize, out: &mut [f32], scale: f32) -> Result<()> {
        let invalid = || Error::invalid(format!("token id {id} out of range"));
        match &self.embed {
            Embedding::Bf16(table) => {
                if id >= table.rows() {
                    return Err(invalid());
                }
                crate::host_simd::bf16_scale_into(table.row(id), out, scale);
            }
            Embedding::Fp32(map, width) => {
                let row = map.values().chunks_exact(*width).nth(id).ok_or_else(invalid)?;
                for (o, &v) in out.iter_mut().zip(row) {
                    *o = v * scale;
                }
            }
        }
        Ok(())
    }
}

/// Run `f(head, out, probs)` for every `hd`-wide head of `out`, on `pool` when given;
/// each head has its own `probs` row of `positions`.
fn for_heads<F>(pool: Option<&rayon::ThreadPool>, out: &mut [f32], hd: usize, probs: &mut [f32], positions: usize, f: F)
where
    F: Fn(usize, &mut [f32], &mut [f32]) + Sync + Send,
{
    let heads = out.len() / hd;
    let probs = &mut probs[..heads * positions];
    match pool {
        Some(pool) => {
            use rayon::prelude::*;
            pool.install(|| {
                out.par_chunks_mut(hd)
                    .zip(probs.par_chunks_mut(positions))
                    .enumerate()
                    .for_each(|(i, (o, p))| f(i, o, p));
            });
        }
        None => {
            for (i, (o, p)) in out.chunks_mut(hd).zip(probs.chunks_mut(positions)).enumerate() {
                f(i, o, p);
            }
        }
    }
}

enum Kind {
    Qwen3(Box<qwen3::Qwen3>),
    Qwen35(Box<qwen35::Qwen35>),
    Gemma4(Box<gemma4::Gemma4>),
    NemotronH(Box<nemotron_h::NemotronH>),
}

/// Device and host memory for a loaded Nemotron-H pack, in bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NemotronBudget {
    pub device_graphs: u64,
    pub device_shared_weight_bytes: u64,
    pub device_io: u64,
    pub device_reserved: u64,
    pub device_total: u64,
    pub device_margin: u64,
    pub device_limit: u64,
    pub host_kv: u64,
    pub host_mamba_state: u64,
    pub host_embedding: u64,
    pub host_weights: u64,
    /// Host BF16 outlier columns mapped from `outliers_wt.bf16`, if any.
    pub host_outliers: u64,
}

/// A VLM text decoder with its projector.
pub struct Vlm {
    pub kind: String,
    pub logits: Vec<f32>,
    pub eos: Vec<i64>,
    pub vocab: usize,
    pub width: usize,
    pub context: usize,
    /// Final logit softcap (Gemma-4), applied by the scorer only.
    pub softcap: f32,
    /// Host bytes of KV caches and recurrent state.
    pub state_bytes: u64,
    pub proj: Projector,
    model: Kind,
    pool: Option<rayon::ThreadPool>,
    fast: bool,
    prefill_reference: bool,
    prefill_chunked: bool,
    prefill_split_rows: usize,
}

impl std::fmt::Debug for Vlm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vlm")
            .field("kind", &self.kind)
            .field("vocab", &self.vocab)
            .field("width", &self.width)
            .field("context", &self.context)
            .field("proj", &self.proj)
            .finish_non_exhaustive()
    }
}

impl Vlm {
    pub fn qwen_host_path(&self, prefill: bool) -> Option<crate::paths::PathReceipt> {
        let Kind::Qwen35(model) = &self.model else { return None };
        let mut receipt = model.host_path;
        if receipt.mode == "fast"
            && prefill
            && self.proj.prefill_seq != 0
            && (self.prefill_reference || self.prefill_chunked)
        {
            receipt.mode = "mixed";
            receipt.reason = Some("prefill_override");
        }
        Some(receipt)
    }

    /// Open the decoder `dims.txt` names; `threads` workers split prefill work.
    pub fn open(pack: &Path, mut proj: Projector, context: usize, threads: usize) -> Result<Self> {
        let dims = Dims::open(&pack.join("dims.txt"))?;
        let kind = dims.text("kind")?;
        let (model, eos, vocab, width, state_bytes) = match kind.as_str() {
            "qwen3" => {
                let m = qwen3::Qwen3::open(pack, &proj, context, threads.max(1))?;
                let (e, v, w, s) = (m.eos.clone(), m.vocab, m.d, m.state_bytes);
                (Kind::Qwen3(Box::new(m)), e, v, w, s)
            }
            "qwen35" => {
                let m = qwen35::Qwen35::open(pack, &proj, context, threads.max(1))?;
                let (e, v, w, s) = (m.eos.clone(), m.vocab, m.d, m.state_bytes);
                (Kind::Qwen35(Box::new(m)), e, v, w, s)
            }
            "gemma4" => {
                let m = gemma4::Gemma4::open(pack, &mut proj, context, threads.max(1))?;
                let (e, v, w, s) = (m.eos.clone(), m.vocab, m.d, m.state_bytes);
                (Kind::Gemma4(Box::new(m)), e, v, w, s)
            }
            "nemotron_h" => {
                let m = nemotron_h::NemotronH::open(pack, &mut proj, context)?;
                let (e, v, w, s) = (m.eos.clone(), m.vocab, dims.usize("width")?, m.kv_bytes + m.mamba_state_bytes);
                (Kind::NemotronH(Box::new(m)), e, v, w, s)
            }
            _ => return Err(Error::runtime(format!("unknown model kind {kind}"))),
        };
        let softcap = if dims.has("softcap") { dims.f32("softcap")? } else { 0.0 };
        Ok(Self {
            kind,
            logits: prefill::prefault(vocab, 0.0),
            eos,
            vocab,
            width,
            context,
            softcap,
            state_bytes,
            proj,
            model,
            pool: crate::pool(threads)?,
            fast: false,
            prefill_reference: false,
            prefill_chunked: false,
            prefill_split_rows: DEFAULT_PREFILL_SPLIT_ROWS,
        })
    }

    pub fn nemotron_budget(&self) -> Option<NemotronBudget> {
        let Kind::NemotronH(model) = &self.model else { return None };
        let memory = self.proj.device_storage;
        let total = memory.map_or(0, SessionMemory::device_bytes);
        if total >= RESIDENT_LIMIT {
            return None;
        }
        let device_margin = RESIDENT_LIMIT.checked_sub(total)?;
        Some(NemotronBudget {
            device_graphs: memory.map_or(0, |m| m.graph_bytes),
            device_shared_weight_bytes: memory.map_or(0, |m| m.shared_weight_bytes),
            device_io: memory.map_or(0, |m| m.io_bytes),
            device_reserved: if memory.is_some() { PAGE } else { 0 },
            device_total: total,
            device_margin,
            device_limit: RESIDENT_LIMIT,
            host_kv: model.kv_bytes,
            host_mamba_state: model.mamba_state_bytes,
            host_embedding: model.embedding_bytes,
            host_weights: model.host_bytes,
            host_outliers: self.proj.outlier_map.as_ref().map_or(0, |t| 2 * t.width as u64),
        })
    }

    /// Host arithmetic mode (`Numerics::Fast` enables SIMD fast-math norms, attention, and activations).
    pub fn set_numerics(&mut self, numerics: Numerics) {
        self.fast = numerics == Numerics::Fast;
        self.proj.set_fast(self.fast);
    }

    /// Select the host KV-cache storage precision (`Fp32`, `Bf16`, or `Int8`).
    pub fn set_kv_dtype(&mut self, dtype: KvDtype) -> Result<()> {
        match &mut self.model {
            Kind::Gemma4(m) => {
                m.set_kv_dtype(dtype);
                self.state_bytes = m.state_bytes;
                Ok(())
            }
            Kind::Qwen3(m) => {
                m.set_kv_dtype(dtype);
                self.state_bytes = m.state_bytes;
                Ok(())
            }
            Kind::Qwen35(_) | Kind::NemotronH(_) => {
                if dtype == KvDtype::Fp32 {
                    Ok(())
                } else {
                    Err(Error::invalid(format!("--kv-dtype {dtype:?} is not supported for {} packs", self.kind)))
                }
            }
        }
    }

    /// Use the token-by-token Qwen prompt mixers with the selected prefill graphs.
    pub fn set_prefill_reference(&mut self, enabled: bool) {
        self.prefill_reference = enabled;
    }

    /// Use the chunked Gated DeltaNet prompt mixer for Qwen3.5. It is off by default: its results
    /// differ from the token-by-token mixer in the last bits, which changes INT8 input codes and,
    /// on silicon, greedy answers on near-tied items. Qwen3's batched attention is exact and always on.
    pub fn set_prefill_chunked(&mut self, enabled: bool) {
        self.prefill_chunked = enabled;
    }

    /// With both graph sets loaded, use the split graphs if the next chunk has fewer than
    /// `rows` active tokens. Zero always picks the 128-row pack, and 129 always picks the split graphs.
    pub fn set_prefill_split_rows(&mut self, rows: usize) {
        self.prefill_split_rows = rows;
    }

    pub fn stop(&self, id: i64) -> bool {
        self.eos.contains(&id)
    }

    /// One token at `pos`; with `predict`, logits for the next.
    pub fn forward(&mut self, token: i64, pos: usize, predict: bool, t: &mut Timing) -> Result<()> {
        self.forward_internal(token, pos, None, predict, t)
    }

    /// One token at `pos`, splicing soft-token embeddings and DeepStack residuals from `plan`.
    pub fn forward_planned(
        &mut self,
        token: i64,
        pos: usize,
        plan: &PromptPlan,
        predict: bool,
        t: &mut Timing,
    ) -> Result<()> {
        let plan = (!plan.is_empty()).then_some(plan);
        self.forward_internal(token, pos, plan, predict, t)
    }

    /// One precomputed soft-token embedding (`len == width`) at `pos`.
    pub fn forward_embed(&mut self, embed: &[f32], pos: usize, predict: bool, t: &mut Timing) -> Result<()> {
        if pos >= self.context {
            return Err(Error::invalid("context"));
        }
        let (proj, logits, pool, fast) = (&mut self.proj, &mut self.logits, self.pool.as_ref(), self.fast);
        match &mut self.model {
            Kind::Qwen3(m) => m.forward_embed(proj, pool, logits, embed, pos, predict, fast, t),
            Kind::Qwen35(m) => m.forward_embed(proj, pool, logits, embed, pos, predict, fast, t),
            Kind::Gemma4(m) => m.forward_embed(proj, pool, logits, embed, pos, predict, fast, t),
            Kind::NemotronH(_) => Err(Error::invalid("embedding injection unavailable for nemotron_h")),
        }
    }

    /// Greedy one-token predicting step returning the exact argmax token ID without writing
    /// or rescanning the full vocabulary logit buffer.
    pub fn forward_greedy(&mut self, token: i64, pos: usize, t: &mut Timing) -> Result<usize> {
        self.forward_greedy_internal(token, pos, None, t)
    }

    /// Like [`Vlm::forward_greedy`], splicing soft-token embeddings and DeepStack residuals from `plan`.
    pub fn forward_planned_greedy(
        &mut self,
        token: i64,
        pos: usize,
        plan: &PromptPlan,
        t: &mut Timing,
    ) -> Result<usize> {
        let plan = (!plan.is_empty()).then_some(plan);
        self.forward_greedy_internal(token, pos, plan, t)
    }

    fn forward_internal(
        &mut self,
        token: i64,
        pos: usize,
        plan: Option<&PromptPlan>,
        predict: bool,
        t: &mut Timing,
    ) -> Result<()> {
        if pos >= self.context {
            return Err(Error::invalid("context"));
        }
        let token = usize::try_from(token).map_err(|_| Error::invalid(format!("token id {token} out of range")))?;
        // Decode attention (and the Gated DeltaNet heads) split over the --threads pool like
        // prefill: each head writes only its own output and probability rows, so results do not
        // depend on the thread count.
        let (proj, logits, pool, fast) = (&mut self.proj, &mut self.logits, self.pool.as_ref(), self.fast);
        match &mut self.model {
            Kind::Qwen3(m) => m.forward(proj, pool, logits, token, pos, plan, predict, fast, t),
            Kind::Qwen35(m) => m.forward(proj, pool, logits, token, pos, plan, predict, fast, t),
            Kind::Gemma4(m) => m.forward(proj, pool, logits, token, pos, plan, predict, fast, t),
            Kind::NemotronH(m) => {
                if plan.is_some() {
                    return Err(Error::invalid("multimodal splice unavailable for nemotron_h"));
                }
                m.forward(proj, logits, pool, token, pos, predict, t)
            }
        }
    }

    fn forward_greedy_internal(
        &mut self,
        token: i64,
        pos: usize,
        plan: Option<&PromptPlan>,
        t: &mut Timing,
    ) -> Result<usize> {
        if pos >= self.context {
            return Err(Error::invalid("context"));
        }
        let token = usize::try_from(token).map_err(|_| Error::invalid(format!("token id {token} out of range")))?;
        let (proj, _logits, pool, fast) = (&mut self.proj, &mut self.logits, self.pool.as_ref(), self.fast);
        match &mut self.model {
            Kind::Qwen3(m) => m.forward_greedy(proj, pool, token, pos, plan, fast, t),
            Kind::Qwen35(m) => m.forward_greedy(proj, pool, token, pos, plan, fast, t),
            Kind::Gemma4(m) => m.forward_greedy(proj, pool, token, pos, plan, fast, t),
            Kind::NemotronH(m) => {
                if plan.is_some() {
                    return Err(Error::invalid("multimodal splice unavailable for nemotron_h"));
                }
                m.forward_greedy(proj, pool, token, pos, t)
            }
        }
    }

    /// Batched prompt prefill from position 0 through the static prefill graphs, with
    /// logits for the last token; `false` when the pack has none.
    pub fn prefill(&mut self, tokens: &[i64], t: &mut Timing) -> Result<bool> {
        self.prefill_at(tokens, 0, t)
    }

    /// Batched multimodal prompt prefill from position 0, splicing soft-token embeddings
    /// and DeepStack residuals from `plan`.
    pub fn prefill_with_plan(&mut self, tokens: &[i64], plan: &PromptPlan, t: &mut Timing) -> Result<bool> {
        let plan = (!plan.is_empty()).then_some(plan);
        self.prefill_at_planned(tokens, plan, 0, t)
    }

    /// Greedy batched multimodal prompt prefill returning `Some(argmax_token)` when prefill
    /// graphs ran, or `None` when no prefill graphs are loaded.
    pub fn prefill_with_plan_greedy(
        &mut self,
        tokens: &[i64],
        plan: &PromptPlan,
        t: &mut Timing,
    ) -> Result<Option<usize>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        if tokens.len() > self.context {
            return Err(Error::invalid("prompt exceeds context"));
        }
        let ids: Vec<usize> = tokens
            .iter()
            .map(|&id| usize::try_from(id).map_err(|_| Error::invalid(format!("token id {id} out of range"))))
            .collect::<Result<_>>()?;
        let plan = (!plan.is_empty()).then_some(plan);
        let (proj, logits, pool, fast) = (&mut self.proj, &mut self.logits, self.pool.as_ref(), self.fast);
        let options = prefill::Options {
            start: 0,
            split_rows: self.prefill_split_rows,
            reference: self.prefill_reference,
            chunked: self.prefill_chunked,
        };
        match &mut self.model {
            Kind::Qwen3(m) => m.prefill_greedy(proj, pool, options, &ids, plan, fast, t),
            Kind::Qwen35(m) => m.prefill_greedy(proj, pool, options, &ids, plan, fast, t),
            Kind::Gemma4(m) => m.prefill_greedy(proj, pool, &ids, plan, fast, t),
            Kind::NemotronH(m) => {
                if plan.is_some() {
                    return Err(Error::invalid("multimodal splice unavailable for nemotron_h"));
                }
                if m.prefill(proj, logits, pool, &ids, None, t)? { Ok(Some(math::argmax(logits))) } else { Ok(None) }
            }
        }
    }

    fn prefill_at(&mut self, tokens: &[i64], start: usize, t: &mut Timing) -> Result<bool> {
        self.prefill_inner(tokens, None, start, None, t)
    }

    /// Batched Nemotron-H prompt prefill, emitting the logits at every prompt position.
    pub fn prefill_with_logits(&mut self, tokens: &[i64], sink: RowSink<'_>, t: &mut Timing) -> Result<bool> {
        if !matches!(self.model, Kind::NemotronH(_)) {
            return Err(Error::invalid("per-position VLM prefill tracing requires a nemotron_h pack"));
        }
        self.prefill_inner(tokens, None, 0, Some(sink), t)
    }

    fn prefill_at_planned(
        &mut self,
        tokens: &[i64],
        plan: Option<&PromptPlan>,
        start: usize,
        t: &mut Timing,
    ) -> Result<bool> {
        self.prefill_inner(tokens, plan, start, None, t)
    }

    fn prefill_inner(
        &mut self,
        tokens: &[i64],
        plan: Option<&PromptPlan>,
        start: usize,
        sink: Option<RowSink<'_>>,
        t: &mut Timing,
    ) -> Result<bool> {
        if tokens.is_empty() {
            return Ok(false);
        }
        if tokens.len() > self.context.saturating_sub(start) {
            return Err(Error::invalid("prompt exceeds context"));
        }
        let ids: Vec<usize> = tokens
            .iter()
            .map(|&id| usize::try_from(id).map_err(|_| Error::invalid(format!("token id {id} out of range"))))
            .collect::<Result<_>>()?;
        let (proj, logits, pool, fast) = (&mut self.proj, &mut self.logits, self.pool.as_ref(), self.fast);
        let options = prefill::Options {
            start,
            split_rows: self.prefill_split_rows,
            reference: self.prefill_reference,
            chunked: self.prefill_chunked,
        };
        match &mut self.model {
            Kind::Qwen3(m) => m.prefill(proj, logits, pool, options, &ids, plan, fast, t),
            Kind::Qwen35(m) => m.prefill(proj, logits, pool, options, &ids, plan, fast, t),
            Kind::Gemma4(m) if start == 0 => m.prefill(proj, logits, pool, &ids, plan, fast, t),
            Kind::Gemma4(_) => Err(Error::invalid("Gemma-4 prefill starts at position 0")),
            Kind::NemotronH(m) if start == 0 => {
                if plan.is_some() {
                    return Err(Error::invalid("multimodal splice unavailable for nemotron_h"));
                }
                m.prefill(proj, logits, pool, &ids, sink, t)
            }
            Kind::NemotronH(_) => Err(Error::invalid("Nemotron-H prefill starts at position 0")),
        }
    }

    /// Use the sequential Mamba2 prompt recurrence, for numerical comparisons.
    pub fn set_mamba_naive(&mut self, naive: bool) {
        if let Kind::NemotronH(m) = &mut self.model {
            m.naive = naive;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printf_g() {
        assert_eq!(fmt_g(0.5, 6), "0.5");
        assert_eq!(fmt_g(1234567.0, 6), "1.23457e+06");
        assert_eq!(fmt_g(0.000012345, 6), "1.2345e-05");
        assert_eq!(fmt_g(100.0, 12), "100");
        assert_eq!(fmt_g(1.234_567_890_123_45, 12), "1.23456789012");
        assert_eq!(fmt_g(-2.5e-310, 3), "-2.5e-310");
    }

    #[test]
    fn ffn_manifest() {
        let rec = |r: &[&str]| r.iter().map(|w| (*w).to_owned()).collect::<Vec<_>>();
        let parsed = parse_ffn(&[rec(&["l00_ffn", "1024", "3584"]), rec(&["l01_ffn", "1024", "3584"])]);
        assert_eq!(parsed, [("l00_ffn".to_owned(), 1024), ("l01_ffn".to_owned(), 1024)]);
        // Like the C++ stream reads, parsing stops at the first malformed record.
        let parsed = parse_ffn(&[
            rec(&["l00_ffn", "1024", "3584"]),
            rec(&["l01_ffn", "x", "3584"]),
            rec(&["l02_ffn", "1024", "3584"]),
        ]);
        assert_eq!(parsed.len(), 1);
        let map =
            parse_graph_map("# NAME FILE BITS\nl00_ffn packed/l00_ffn_w6.dxnn 6\n\nhead00 /abs/head00.dxnn\nlonely\n");
        assert_eq!(map.len(), 2);
        assert_eq!(map["l00_ffn"], PathBuf::from("packed/l00_ffn_w6.dxnn"));
        assert!(map["head00"].is_absolute());
    }

    #[test]
    fn raw_manifest() {
        let names =
            parse_raw("# two-plane gate_up graphs\nl00_gate_up\n\n  l01_gate_up  6\n#l02_gate_up\nl03_gate_up\n");
        assert_eq!(names, ["l00_gate_up", "l01_gate_up", "l03_gate_up"]);
        assert!(parse_raw("").is_empty());
        assert!(parse_raw("# only a comment\n\n").is_empty());
    }

    #[test]
    fn shift_patterns() {
        assert!(matches("l03_down", "_down") && !matches("l03_up", "_down"));
        assert!(matches("l03_down_p16", "l*_p16") && !matches("head00", "l*_p16"));
        assert!(!matches("l", "l*l"));
    }

    #[test]
    fn non_strict_manifest_parsing_rejects_bad_ffn_names_and_align_overflow() {
        let make_opts = |dir: &Path| ProjectorOptions {
            graphs: Some(dir.to_path_buf()),
            dense: None,
            host_fp32: None,
            submission: Submission::Automatic,
            spin_us: 0,
            batch: false,
            prefill: false,
            prefill_size: None,
            outliers: false,
            fused_ffn: true,
            async_reap: false,
        };

        // (a) UTF-8 multi-byte name where len - 4 is inside a char, and (b) non-_ffn name.
        for (tag, ffn_line) in [("utf8", "l00_éffn 64 128\n"), ("non-ffn", "l00_qkv 64 128\n")] {
            let p = crate::TestPack::new(&format!("vlm-bad-ffn-{tag}"));
            p.write("graphs.txt", "l00_qkv 64 64\nhead00 64 16\n");
            p.write("scales.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; 208]));
            p.write("ffn.txt", ffn_line);
            let err = Projector::plan(&p.0, 16, 64, &make_opts(&p.0), false, |_, _| Ok(dx_rt::Model::default()))
                .err()
                .expect("expected ffn.txt error");
            assert!(err.to_string().contains("invalid fused graph"), "case {tag}: {err}");
        }

        // (c) align overflow in graphs.txt and ffn.txt.
        let p = crate::TestPack::new("vlm-align-overflow");
        p.write("graphs.txt", format!("foo 0 {}\n", u64::MAX));
        let err = Projector::plan(&p.0, 16, 64, &make_opts(&p.0), false, |_, _| Ok(dx_rt::Model::default()))
            .err()
            .expect("expected graphs.txt align overflow");
        assert!(err.to_string().contains("aligned size overflow"), "{err}");

        let p = crate::TestPack::new("vlm-ffn-align-overflow");
        p.write("graphs.txt", "l00_qkv 64 64\nhead00 64 16\n");
        p.write("scales.f32", bytemuck::cast_slice::<f32, u8>(&vec![1.0f32; 208]));
        p.write("ffn.txt", format!("l00_ffn {} 128\n", u64::MAX));
        let err = Projector::plan(&p.0, 16, 64, &make_opts(&p.0), false, |_, _| Ok(dx_rt::Model::default()))
            .err()
            .expect("expected ffn.txt align overflow");
        assert!(err.to_string().contains("aligned size overflow"), "{err}");
        assert!(align(u64::MAX, 64).is_err());
    }
}
