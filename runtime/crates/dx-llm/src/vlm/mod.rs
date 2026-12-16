// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Text decoders of the VLM packs: Qwen3 (Qwen3-VL text), Qwen3.5 (Gated DeltaNet plus gated
//! attention) and Gemma-4 (per-layer embeddings, sliding and global attention, KV sharing).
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

mod gemma4;
pub mod math;
mod prefill;
#[cfg(test)]
mod prefill_tests;
mod project;
mod qwen3;
mod qwen35;

use crate::multimodal::PromptPlan;
use crate::pack::Table16;
use crate::{Error, Numerics, Result, Timing, ms};
use dx_rt::{Residency, Session, Submission};
use math::nth_element;
use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PAGE: u64 = 4096;
/// Device bytes above which a graph set is refused (3.5 GiB).
const RESIDENT_LIMIT: u64 = 7 << 29;

pub const DEFAULT_PREFILL_SPLIT_ROWS: usize = 64;
pub const MAX_PREFILL_SPLIT_ROWS: usize = project::ROWS + 1;

fn align(v: u64, m: u64) -> u64 {
    v.div_ceil(m) * m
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

/// Whitespace-separated records of `width` fields, up to the first malformed one.
fn records(path: &Path, width: usize) -> Result<Vec<Vec<String>>> {
    let text = std::fs::read_to_string(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    let words: Vec<&str> = text.split_whitespace().collect();
    Ok(words.chunks_exact(width).map(|r| r.iter().map(|w| (*w).to_owned()).collect()).collect())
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

/// The pack's projections: resident INT8 graphs with per-token input normalisation, or
/// (with a `dense.bf16` file) the same matrices in bfloat16 on the host for checking.
pub struct Projector {
    pub graphs: Vec<Graph>,
    index: HashMap<String, usize>,
    scales: Vec<f32>,
    scale_off: Vec<usize>,
    session: Option<Session>,
    #[cfg(test)]
    mock: Option<prefill_tests::MockDevice>,
    dense: Option<Table16>,
    embed: Option<Table16>,
    dense_off: Vec<usize>,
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
    pub ffn_graphs: usize,
}

/// How a [`Projector`] runs its graphs.
#[derive(Clone, Debug)]
pub struct ProjectorOptions {
    /// Graph folder (`NAME.dxnn`); `None` with `dense` set.
    pub graphs: Option<PathBuf>,
    /// bfloat16 matrices of the body projections, run on the host.
    pub dense: Option<PathBuf>,
    pub submission: Submission,
    pub spin_us: u32,
    /// Run the head shards as shared-input batches when they fit.
    pub batch: bool,
    /// Load the static prefill graphs.
    pub prefill: bool,
    /// Apply `outliers.txt`.
    pub outliers: bool,
    /// Use the fused feed-forward graphs `ffn.txt` lists (when the pack has one).
    pub fused_ffn: bool,
}

impl Projector {
    pub fn open(pack: &Path, vocab: usize, width: usize, o: &ProjectorOptions) -> Result<Self> {
        let (mut p, paths) = Self::plan(pack, vocab, width, o, |path, _| dx_rt::inspect(path))?;
        if p.dense.is_some() {
            return Ok(p);
        }
        p.session = Some(if let Some(range) = p.pinned_graphs() {
            Session::with_pinned_io(&paths, o.submission, o.spin_us, range, project::DMA_BUDGET)?
        } else {
            Session::new(&paths, o.submission, o.spin_us)?
        });
        if std::env::var_os("ZOO_ZERO").is_some() {
            p.zero_offsets()?;
        }
        if let Ok(c) = std::env::var("ZOO_SHIFT") {
            let on = std::env::var("ZOO_SHIFT_ON").unwrap_or_else(|_| "_down".to_owned());
            p.shift_offsets(number(&c, "ZOO_SHIFT")?, &on)?;
        }
        if o.batch && p.head_count > 1 && p.batch_limit(p.head_first, p.head_count)? > 1 {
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

    /// Enable or disable fast SIMD math on the host BF16 verification path.
    pub fn set_fast(&mut self, fast: bool) {
        self.fast = fast;
    }

    /// Resolve manifests and check the full session's residency before opening the device.
    fn plan(
        pack: &Path,
        vocab: usize,
        width: usize,
        o: &ProjectorOptions,
        mut inspect: impl FnMut(&Path, &Graph) -> Result<dx_rt::Model>,
    ) -> Result<(Self, Vec<PathBuf>)> {
        let mut p = Self {
            graphs: Vec::new(),
            index: HashMap::new(),
            scales: Vec::new(),
            scale_off: Vec::new(),
            session: None,
            #[cfg(test)]
            mock: None,
            dense: None,
            embed: None,
            dense_off: Vec::new(),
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
            ffn_graphs: 0,
        };
        let (mut max_in, mut head_rows, mut off) = (0, 0, 0);
        for r in records(&pack.join("graphs.txt"), 3)? {
            let (Ok(input), Ok(output)) = (r[1].parse::<usize>(), r[2].parse::<usize>()) else { break };
            let head = r[0].starts_with("head");
            p.index.insert(r[0].clone(), p.graphs.len());
            let padded = align(output as u64, 64) as usize;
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
            p.head_row.push(head_rows);
            if head {
                head_rows += output;
            } else {
                off += input * output;
            }
            max_in = max_in.max(input);
        }
        if p.graphs.is_empty() {
            return Err(Error::runtime("no graphs"));
        }
        for (g, graph) in p.graphs.iter().enumerate() {
            if graph.head {
                if p.head_count == 0 {
                    p.head_first = g;
                }
                p.head_count += 1;
            }
        }
        p.scaled.resize(max_in, 0.0);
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
        let graph_dir = o.graphs.as_deref().ok_or_else(|| Error::invalid("--graphs or --fp32 required"))?;
        p.scales = read_floats(&pack.join("scales.f32"))?;
        let mut so = 0;
        for g in &p.graphs {
            p.scale_off.push(so);
            so += g.input + g.output;
        }
        if so != p.scales.len() {
            return Err(Error::runtime("scales.f32 size mismatch"));
        }
        let mut legacy_rows_hint = None;
        if o.prefill && pack.join("prefill.txt").exists() {
            // Static S-token prefill copies of the body projections, with their own scale tables.
            for r in records(&pack.join("prefill.txt"), 4)? {
                let (Ok(input), Ok(output), Ok(seq)) = (r[1].parse(), r[2].parse(), r[3].parse::<usize>()) else {
                    break;
                };
                legacy_rows_hint.get_or_insert(seq);
                p.index.insert(r[0].clone(), p.graphs.len());
                let padded = align(output as u64, 64) as usize;
                p.graphs.push(Graph {
                    name: r[0].clone(),
                    input,
                    output,
                    padded,
                    head: false,
                    seq,
                    fused: false,
                    skip: false,
                    raw: false,
                });
                p.scale_off.push(so);
                so += input + output;
            }
            p.scales.extend(read_floats(&pack.join("scales_prefill.f32"))?);
            if so != p.scales.len() {
                return Err(Error::runtime("scales_prefill.f32 size mismatch"));
            }
        }
        if o.prefill {
            p.pack128 = project::Pack::load(&mut p, pack)?;
        }
        if p.scales.iter().any(|&s| s <= 0.0) {
            return Err(Error::runtime("non-positive scale"));
        }
        p.outlier_k = vec![0; p.graphs.len()];
        p.outlier_wt = vec![None; p.graphs.len()];
        if o.outliers && pack.join("outliers.txt").exists() {
            // Per-token outlier split: the k largest |x * scale| inputs of these graphs are
            // applied on the host from bfloat16 W^T; the NPU sees the remaining inputs.
            let mut listed = Vec::new();
            let mut total = 0;
            for r in records(&pack.join("outliers.txt"), 2)? {
                let Ok(k) = r[1].parse::<usize>() else { break };
                let g = p.id(&r[0])?;
                if k > p.graphs[g].input || (p.graphs[g].fused && k > 0) {
                    return Err(Error::runtime(format!("invalid outlier count for {}", r[0])));
                }
                listed.push((g, k));
                total += p.graphs[g].input * p.graphs[g].output;
            }
            if total > 0 {
                p.outlier_map = Some(Table16::open(&pack.join("outliers_wt.bf16"), 1, total)?);
                let twin_rows = [legacy_rows_hint, p.pack128.as_ref().map(|_| project::ROWS)];
                let mut at = 0;
                for &(g, k) in &listed {
                    p.outlier_k[g] = k;
                    p.outlier_wt[g] = Some(at);
                    at += p.graphs[g].input * p.graphs[g].output;
                    for rows in twin_rows.into_iter().flatten() {
                        if let Some(&twin) = p.index.get(&format!("{}_p{rows}", p.graphs[g].name)) {
                            p.outlier_k[twin] = k;
                            p.outlier_wt[twin] = p.outlier_wt[g];
                        }
                    }
                }
                p.outlier_graphs = listed.len();
            }
        }
        if o.fused_ffn && pack.join("ffn.txt").exists() {
            for (name, d) in parse_ffn(&records(&pack.join("ffn.txt"), 3)?) {
                let layer = &name[..name.len() - 4];
                for suffix in ["_gate_up", "_down"] {
                    if let Some(&g) = p.index.get(&format!("{layer}{suffix}")) {
                        p.graphs[g].skip = true;
                    }
                }
                p.index.insert(name.clone(), p.graphs.len());
                let padded = align(d as u64, 64) as usize;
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
        let remap = match std::fs::read_to_string(pack.join("graph_map.txt")) {
            Ok(text) => {
                let map = parse_graph_map(&text);
                eprintln!("graph_map entries={}", map.len());
                map
            }
            Err(_) => HashMap::new(),
        };
        let mut paths = Vec::new();
        let (mut weights, mut arena) = (0u64, 0u64);
        let (mut batch_in, mut batch_out) = (0, 0);
        p.row_io.resize(p.graphs.len(), None);
        for (idx, g) in p.graphs.iter_mut().enumerate() {
            if g.skip {
                p.sid.push(None);
                continue;
            }
            p.sid.push(Some(paths.len()));
            let path = match remap.get(&g.name) {
                Some(file) if file.is_absolute() => file.clone(),
                Some(file) => graph_dir.join(file),
                None => graph_dir.join(format!("{}.dxnn", g.name)),
            };
            let m = inspect(&path, g)?;
            let s = g.seq;
            let rows128 = p.pack128.as_ref().is_some_and(|pack| pack.graphs.contains(&idx));
            let row_io = project::row_layout(g, &m, p.pack128.as_ref(), idx);
            let legacy = s > 0
                && m.inputs.len() == 1
                && m.inputs[0].dtype == dx_rt::DType::F32
                && m.inputs[0].elements() == g.input * s
                && m.outputs.len() == 1
                && m.outputs[0].dtype == dx_rt::DType::F32
                && m.outputs[0].elements() >= g.output * s
                && m.outputs[0].elements() <= (g.output + 128) * s
                && m.outputs[0].elements() % s == 0;
            let ok = row_io.is_some() || (!rows128 && legacy);
            if !ok {
                return Err(Error::runtime(format!("unexpected DXNN I/O in {}", path.display())));
            }
            g.padded = m.outputs[0].elements() / s;
            if s > 1 {
                if !rows128 && legacy {
                    batch_in = batch_in.max(g.input * s);
                    batch_out = batch_out.max(g.padded * s);
                }
                p.row_io[idx] = row_io;
                p.prefill_seq = s;
            }
            weights += align(u64::from(m.weight.size), PAGE) + align(u64::from(m.rmap.size), PAGE);
            arena = arena.max(u64::from(m.input_bytes) + u64::from(m.output_arena));
            paths.push(path);
        }
        let resident = PAGE + align(arena, PAGE) + weights;
        eprintln!("planned_device_bytes={resident}");
        if resident >= RESIDENT_LIMIT {
            return Err(Error::runtime("graph set exceeds the 3.5 GiB residency limit"));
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
        } else {
            self.prefill_seq.to_string()
        }
    }

    pub fn residency(&self) -> Residency {
        self.session.as_ref().map(Session::residency).unwrap_or_default()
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

    /// Run `n <= seq` rows (row-major `n x input`) through a static prefill graph laid out
    /// `[1, C, 1, S]`.
    pub fn run_batch(&mut self, g: usize, x: &[f32], n: usize, y: &mut [f32], t: &mut Timing) -> Result<()> {
        if self.pack128.as_ref().is_some_and(|p| p.graphs.contains(&g))
            || matches!(self.row_io.get(g), Some(Some(project::Input::Fixed)))
        {
            return self.run_qwen_batch(g, x, n, y, None, t);
        }
        self.run_legacy_batch(g, x, n, y, t)
    }

    fn run_legacy_batch(&mut self, g: usize, x: &[f32], n: usize, y: &mut [f32], t: &mut Timing) -> Result<()> {
        let (input, output, padded, s) =
            (self.graphs[g].input, self.graphs[g].output, self.graphs[g].padded, self.graphs[g].seq);
        if self.dense.is_some() {
            for r in 0..n {
                self.run(g, &x[r * input..(r + 1) * input], &mut y[r * output..(r + 1) * output], t)?;
            }
            return Ok(());
        }
        if n < 1 || n > s {
            return Err(Error::runtime(format!("prefill rows exceed graph seq {}", self.graphs[g].name)));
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
        let session = self.session.as_mut().expect("device projector");
        let r = session.run_f32(sg, &self.batch_in[..input * s], &mut self.batch_out[..padded * s])?;
        t.device += f64::from(r.inf_time) / 1000.0;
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
        let (input, output) = (self.graphs[g].input, self.graphs[g].output);
        if x.len() != input || y.len() != output {
            return Err(Error::runtime(format!("projection shape {}", self.graphs[g].name)));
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
        let in_s = &self.scales[so..so + input];
        let out_s = &self.scales[so + input..so + input + output];
        let zero = self.zero.get(g).map(Vec::as_slice).unwrap_or(&[]);
        if k > 0 {
            for ((d, &v), &sc) in self.scaled[..input].iter_mut().zip(x).zip(in_s) {
                *d = v * sc;
            }
            split_outliers(&mut self.order, &mut self.scaled[..input], k);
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
            let scaled = &self.scaled[..input];
            let start = Instant::now();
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
        let gain = Cell::new(0.0f32);
        let start = Instant::now();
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
        let start = Instant::now();
        let (first, count) = (self.head_first, self.head_count);
        if self.dense.is_some() || !self.batch_head {
            let device = t.device;
            let mut off = 0;
            for g in first..first + count {
                let out = self.graphs[g].output;
                self.run(g, x, &mut logits[off..off + out], t)?;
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

    /// Greedy vocabulary head: computes the exact argmax token ID directly over head shard
    /// outputs without materializing or rescanning the full logit buffer.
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
        .filter(|(name, _)| name.len() > 4)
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
struct Common {
    dims: Dims,
    embed: Table16,
    host: Vec<f32>,
    cursor: usize,
}

impl Common {
    fn open(pack: &Path) -> Result<Self> {
        let dims = Dims::open(&pack.join("dims.txt"))?;
        let embed = Table16::open(&pack.join("embed.bf16"), dims.usize("vocab")?, dims.usize("width")?)?;
        let host = read_floats(&pack.join("host.f32"))?;
        if host.len() != dims.usize("host_floats")? {
            return Err(Error::runtime("host.f32 size mismatch"));
        }
        Ok(Self { dims, embed, host, cursor: 0 })
    }

    fn take(&mut self, n: usize) -> Result<Vec<f32>> {
        let v = self.host.get(self.cursor..self.cursor + n).ok_or_else(|| Error::runtime("host.f32 too small"))?;
        self.cursor += n;
        Ok(v.to_vec())
    }

    fn finish(&self) -> Result<()> {
        if self.cursor != self.host.len() {
            return Err(Error::runtime("host.f32 layout mismatch"));
        }
        Ok(())
    }

    /// `out = bf16(embed[id]) * scale`.
    fn lookup(&self, id: usize, out: &mut [f32], scale: f32) -> Result<()> {
        if id >= self.embed.rows() {
            return Err(Error::invalid(format!("token id {id} out of range")));
        }
        crate::host_simd::bf16_scale_into(self.embed.row(id), out, scale);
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
                let m = gemma4::Gemma4::open(pack, &mut proj, context)?;
                let (e, v, w, s) = (m.eos.clone(), m.vocab, m.d, m.state_bytes);
                (Kind::Gemma4(Box::new(m)), e, v, w, s)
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

    /// Host arithmetic mode (`Numerics::Fast` enables SIMD fast-math norms, attention, and activations).
    pub fn set_numerics(&mut self, numerics: Numerics) {
        self.fast = numerics == Numerics::Fast;
        self.proj.set_fast(self.fast);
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
        let (proj, pool, fast) = (&mut self.proj, self.pool.as_ref(), self.fast);
        match &mut self.model {
            Kind::Qwen3(m) => m.forward_greedy(proj, pool, token, pos, plan, fast, t),
            Kind::Qwen35(m) => m.forward_greedy(proj, pool, token, pos, plan, fast, t),
            Kind::Gemma4(m) => m.forward_greedy(proj, pool, token, pos, plan, fast, t),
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
        let (proj, pool, fast) = (&mut self.proj, self.pool.as_ref(), self.fast);
        let options =
            prefill::Options { start: 0, split_rows: self.prefill_split_rows, reference: self.prefill_reference };
        match &mut self.model {
            Kind::Qwen3(m) => m.prefill_greedy(proj, pool, options, &ids, plan, fast, t),
            Kind::Qwen35(m) => {
                let options = prefill::Options { reference: options.reference || !self.prefill_chunked, ..options };
                m.prefill_greedy(proj, pool, options, &ids, plan, fast, t)
            }
            Kind::Gemma4(m) => m.prefill_greedy(proj, pool, &ids, plan, fast, t),
        }
    }

    fn prefill_at(&mut self, tokens: &[i64], start: usize, t: &mut Timing) -> Result<bool> {
        self.prefill_at_planned(tokens, None, start, t)
    }

    fn prefill_at_planned(
        &mut self,
        tokens: &[i64],
        plan: Option<&PromptPlan>,
        start: usize,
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
        let options =
            prefill::Options { start, split_rows: self.prefill_split_rows, reference: self.prefill_reference };
        match &mut self.model {
            Kind::Qwen3(m) => m.prefill(proj, logits, pool, options, &ids, plan, fast, t),
            Kind::Qwen35(m) => {
                let options = prefill::Options { reference: options.reference || !self.prefill_chunked, ..options };
                m.prefill(proj, logits, pool, options, &ids, plan, fast, t)
            }
            Kind::Gemma4(m) if start == 0 => m.prefill(proj, logits, pool, &ids, plan, fast, t),
            Kind::Gemma4(_) => Err(Error::invalid("Gemma-4 prefill starts at position 0")),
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
}
