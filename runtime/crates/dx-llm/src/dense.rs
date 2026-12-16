// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Decoder for Llama-style packs: SmolLM2 and Qwen3 (`qkv_scales.f32`), and "zoo" packs
//! (`zoo.txt`): Qwen2.5 with FP32 Q/K/V bias, Llama-3.2 and MiniCPM5 through their RoPE
//! tables, and LFM2.5 with causal depthwise ShortConv layers.
//!
//! Each layer runs four INT8 projections on the NPU (`qkv` or ShortConv `in`, `o`,
//! `mlp_in`, `mlp_out`) and the LM head as vocabulary shards. Embedding lookup, RMSNorm,
//! RoPE, attention over an FP32 KV cache, ShortConv, SwiGLU and the per-token input
//! normalisation of every projection run on the host.
//!
//! A layer with an `lXX_ffn` graph in the graph folder runs its feed-forward block (gate/up,
//! SiLU times up, down) in one call instead of `mlp_in`, SwiGLU and `mlp_out`; a layer without
//! one keeps its two projections, so a folder may fuse only some layers (`DENSE_NO_FUSED=1`
//! ignores every `lXX_ffn`). A fused graph takes the normalized state times the `mlp_in` input
//! scales and returns the block output.
//!
//! With `head_scale.f32` in a Llama-style pack, the LM-head input gets the same per-token
//! normalisation as the projections (zoo packs always have it).
//!
//! `outlier_k.txt` (one count `k`, at most 16) with `down_wt.bf16` (the down projection's
//! weights as BF16 rows, one per layer and input channel, `width` values each) takes the `k`
//! inputs of each `mlp_out` call with the largest `|x * s|` off the INT8 graph: they are zeroed
//! in its input and their products with the BF16 rows are added to its output on the host.
//!
//! Batched prefill runs `pXX_{qkv,o,mlp_in,mlp_out}` graphs of S rows (S > 1) from a prefill
//! folder: the prompt goes through them S tokens at a time, each row with its own input gain,
//! while attention, ShortConv and the KV cache stay the decode path's, row by row. The last
//! row's logits come from the decode LM head. The prefill graphs read their scales from
//! `balanced_prefill.f32` when the pack has it (the layout of `balanced.f32`), so prefill graphs
//! quantized for one pack can pair with decode graphs quantized differently; without it they
//! share `balanced.f32`. When the decode and prefill graphs together
//! exceed about 3.82 GiB, the prefill graphs and the LM head form a second bank: the session
//! holds one bank at a time and reloads the decode graphs before the first decode step.

use crate::kernels::{
    attend, attend_on, bf16, f16, normalize, rms, rms_fast, rms_in_place, rms_in_place_fast, rotate, swiglu,
    swiglu_lfm3,
};
use crate::pack::{Table16, floats, invalid, positive, words};
use crate::prefill::{Rows, check_rows, each_row, project};
use crate::{Engine, Error, Numerics, Result, RowSink, Timing, ms};
use dx_profiler::{GraphMeta, HostOpKind, Profiler};
use dx_rt::{DType, Model, Residency, Session, Submission};
use dx_uapi::PAGE;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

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

const SMOL: [i64; 9] = [30, 576, 1536, 9, 3, 64, 49152, 8192, 0];
const QWEN: [i64; 9] = [28, 1024, 3072, 16, 8, 128, 151936, 8192, 1];
/// Longest context of a zoo pack whose RoPE table is shorter.
const ZOO_CONTEXT: i64 = 4096;

impl Dimensions {
    pub fn load(pack: &Path, context: usize) -> Result<Self> {
        let file = pack.join("dims.txt");
        let zoo_file = pack.join("zoo.txt");
        let zoo = zoo_file.exists();
        let w = words(&file)?;
        let bad = || invalid(&file);
        let int = |i: usize| -> Result<i64> { w.get(i).and_then(|s| s.parse::<i64>().ok()).ok_or_else(bad) };
        let shape: [i64; 9] = [int(0)?, int(1)?, int(2)?, int(3)?, int(4)?, int(5)?, int(6)?, int(7)?, int(9)?];
        let rotary_rows = int(8)?;
        let epsilon: f32 = w.get(10).and_then(|s| s.parse().ok()).ok_or_else(bad)?;
        let n_eos = int(11)?;
        let [layers, width, ffn, heads, kv_heads, head_dim, vocab, shard, qnorm] = shape;
        let is_smol = shape == SMOL;
        if (!zoo && !is_smol && shape != QWEN) || !(1..=8).contains(&n_eos) || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(bad());
        }
        // Positions past a zoo pack's RoPE table continue its frequencies (see `rotary_table`).
        let max_context = if zoo {
            rotary_rows.max(ZOO_CONTEXT)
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
            || !(1..=16383).contains(&ffn)
            || !(1..=64).contains(&heads)
            || kv_heads < 1
            || heads % kv_heads != 0
            || !(2..=256).contains(&head_dim)
            || head_dim % 2 != 0
            || !(1..=262_144).contains(&vocab)
            || !(1..=8192).contains(&shard)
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

    pub fn scales_per_layer(&self, layer: usize) -> usize {
        4 * self.width + self.operator_in(layer) + self.operator_out(layer) + 3 * self.ffn
    }

    pub fn conv_layers(&self) -> usize {
        self.convolution.iter().filter(|&&c| c).count()
    }

    pub fn norm_count(&self) -> usize {
        (2 * self.layers + 1) * self.width
            + if self.qk_norm { 2 * self.head_dim * (self.layers - self.conv_layers()) } else { 0 }
    }

    pub fn scale_count(&self) -> usize {
        (0..self.layers).map(|i| self.scales_per_layer(i)).sum()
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

/// Whether `folder` holds fused feed-forward graphs that the decoder will use (for any layer).
pub fn fused_ffn(folder: &Path, d: &Dimensions) -> bool {
    fused_layers(folder, d).iter().any(|&f| f)
}

/// Per layer, whether its feed-forward block runs as one fused graph: `lXX_ffn.dxnn` is in
/// `folder` and `DENSE_NO_FUSED` is not set.
pub fn fused_layers(folder: &Path, d: &Dimensions) -> Vec<bool> {
    let enabled = std::env::var_os("DENSE_NO_FUSED").is_none();
    (0..d.layers).map(|layer| enabled && folder.join(format!("l{layer:02}_ffn.dxnn")).exists()).collect()
}

/// Graph files in session order: per layer `qkv`, `o`, then `ffn` (fused) or `mlp_in` and
/// `mlp_out`, then the LM-head shards.
pub fn graph_paths(folder: &Path, d: &Dimensions, fused: &[bool]) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for (layer, &f) in fused.iter().enumerate().take(d.layers) {
        let kinds: &[&str] = if f { &["qkv", "o", "ffn"] } else { &KINDS };
        for kind in kinds {
            paths.push(folder.join(format!("l{layer:02}_{kind}.dxnn")));
        }
    }
    for index in 0..d.head_shards() {
        paths.push(folder.join(format!("head{index:02}.dxnn")));
    }
    paths
}

/// Whether `folder` holds batched prefill graphs (`p00_qkv.dxnn`).
pub fn has_prefill(folder: &Path) -> bool {
    folder.join("p00_qkv.dxnn").is_file()
}

/// Prefill graph files in session order: `pXX_{qkv,o,mlp_in,mlp_out}` for every layer.
pub fn prefill_paths(folder: &Path, d: &Dimensions) -> Vec<PathBuf> {
    (0..d.layers).flat_map(|i| KINDS.map(|kind| folder.join(format!("p{i:02}_{kind}.dxnn")))).collect()
}

/// Device bytes that `models` need when resident together: page-aligned weights and commands
/// plus the largest transfer area.
fn resident_bytes(models: &[Model]) -> u64 {
    let align = |bytes: u32| u64::from(bytes).div_ceil(PAGE) * PAGE;
    let (mut weights, mut arena) = (0u64, 1u64 << 20);
    for m in models {
        weights += align(m.weight.size) + align(m.rmap.size);
        arena = arena.max(PAGE + (u64::from(m.input_bytes) + u64::from(m.output_arena)).div_ceil(PAGE) * PAGE);
    }
    weights + arena
}

/// RoPE cosine/sine rows; positions past the pack's table continue its frequencies (see
/// [`extension_frequencies`]).
fn rotary_table(pack: &Path, d: &Dimensions) -> Result<Vec<f32>> {
    let mut table = floats(&pack.join("rotary.f32"), d.rotary_rows * d.head_dim)?;
    let inverse = extension_frequencies(&table, d);
    table.resize(d.context * d.head_dim, 0.0);
    let half = d.head_dim / 2;
    for (j, &inverse) in inverse.iter().enumerate() {
        for position in d.rotary_rows..d.context {
            let (sine, cosine) = dx_uapi::sincosf(position as f32 * inverse);
            let index = position * d.head_dim + j;
            table[index] = cosine;
            table[index + half] = sine;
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
fn tap_major(filters: &[f32], width: usize, filter: usize) -> Vec<f32> {
    let n = width * filter;
    filters.chunks_exact(n).flat_map(|block| (0..n).map(move |j| block[j % width * filter + j / width])).collect()
}

/// One position of a causal depthwise ShortConv. `input` is the `[B | C | x]` projection; B*x joins
/// `history` (a ring of `filter` rows), and each channel sums `taps` (tap-major, the last tap for
/// the current row) times its rows from the oldest to the current one, starting from zero, before
/// the C gate.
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

#[derive(Debug)]
struct Layer {
    keys: Vec<f32>,
    values: Vec<f32>,
    history: Vec<f32>,
    norm: usize,
    scale: usize,
    kernel: Option<usize>,
}

/// Dense decoder over one resident [`Session`].
#[derive(Debug)]
pub struct Decoder {
    dims: Dimensions,
    embedding: Table16,
    norms: Vec<f32>,
    qkv_scales: Vec<f32>,
    scales: Vec<f32>,
    rotary: Vec<f32>,
    qkv_bias: Vec<f32>,
    conv_filters: Vec<f32>,
    head_scale: Vec<f32>,
    outliers: Option<Outliers>,
    /// The host part of a down projection with outliers.
    extra: Vec<f32>,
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
    decode_paths: Vec<PathBuf>,
    /// The session holds the decode graphs (else the prefill bank).
    decode_resident: bool,
    /// Session index of the first LM-head shard.
    head: usize,
    prefill: Option<Prefill>,
    submission: Submission,
    spin_us: u32,
    batch: bool,
    /// Per layer, whether its feed-forward block is one fused graph.
    fused: Vec<bool>,
    /// Session index of each layer's first decode graph (3 graphs for a fused layer, else 4).
    first_graph: Vec<usize>,
    /// Reordered sums and a polynomial `exp` (not bit-identical; see [`Numerics::Fast`]).
    fast: bool,
    pool: Option<rayon::ThreadPool>,
    profiler: Option<Arc<Profiler>>,
    /// Graph stems indexed by active session graph ID (populated only when profiler is attached).
    graph_names: Vec<String>,
    cur_pos: Option<u32>,
}

/// Batched prefill graphs and their row buffers.
#[derive(Debug)]
struct Prefill {
    /// Token rows per call.
    rows: usize,
    /// Session index of `p00_qkv`.
    first: usize,
    /// All prefill graph paths (used for profiler metadata naming).
    paths: Vec<PathBuf>,
    /// The prefill graphs followed by the LM-head shards when they do not fit beside the decode
    /// graphs, else empty.
    bank: Vec<PathBuf>,
    /// `balanced_prefill.f32`, or none to share the decode table.
    scales: Option<Vec<f32>>,
    /// Row strides of `op` and `attn`.
    op_width: usize,
    attn_width: usize,
    h: Vec<f32>,
    n: Vec<f32>,
    op: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gu: Vec<f32>,
    pr: Vec<f32>,
    gain: Vec<f32>,
    /// Down-projection inputs and host parts with outliers.
    masked: Vec<f32>,
    extra: Vec<f32>,
}

impl Prefill {
    fn new(d: &Dimensions, rows: usize, outliers: bool) -> Self {
        let (w, ffn) = (d.width, d.ffn);
        let op_width = d.qkv_width().max(if d.filter > 0 { 3 * w } else { 0 });
        let attn_width = d.query_width().max(w);
        Self {
            rows,
            first: 0,
            paths: Vec::new(),
            bank: Vec::new(),
            scales: None,
            op_width,
            attn_width,
            h: vec![0.0; rows * w],
            n: vec![0.0; rows * w],
            op: vec![0.0; rows * op_width],
            attn: vec![0.0; rows * attn_width],
            proj: vec![0.0; rows * w],
            gu: vec![0.0; rows * 2 * ffn],
            pr: vec![0.0; rows * ffn],
            gain: vec![0.0; rows],
            masked: if outliers { vec![0.0; rows * ffn] } else { Vec::new() },
            extra: if outliers { vec![0.0; rows * w] } else { Vec::new() },
        }
    }
}

/// `balanced_prefill.f32` (positive, laid out like `balanced.f32`), or none without the file.
fn prefill_scales(pack: &Path, d: &Dimensions) -> Result<Option<Vec<f32>>> {
    let file = pack.join("balanced_prefill.f32");
    if !file.exists() {
        return Ok(None);
    }
    positive(&file, d.scale_count()).map(Some)
}

/// Inspect the prefill graphs: all present, the same S > 1 rows, FP32 inputs and outputs of
/// the projection widths.
fn prefill_models(paths: &[PathBuf], d: &Dimensions) -> Result<Vec<Model>> {
    if let Some(missing) = paths.iter().find(|path| !path.is_file()) {
        return Err(Error::invalid(format!("missing prefill graph {}", missing.display())));
    }
    let mut models: Vec<Model> = Vec::with_capacity(paths.len());
    for (index, path) in paths.iter().enumerate() {
        let m = dx_rt::inspect(path)?;
        let rows = models.first().unwrap_or(&m).inputs.first().map_or(0, |t| t.rows);
        let layer = index / GRAPHS_PER_LAYER;
        let (k, n) = match index % GRAPHS_PER_LAYER {
            0 => (d.width, d.operator_in(layer)),
            1 => (d.operator_out(layer), d.width),
            2 => (d.width, 2 * d.ffn),
            _ => (d.ffn, d.width),
        };
        if rows < 2 || !check_rows(&m, rows, k, n) {
            return Err(Error::runtime(format!("prefill tensor size or type mismatch in {}", path.display())));
        }
        models.push(m);
    }
    Ok(models)
}

/// The session, or an error after a failed bank swap.
fn active(session: &mut Option<Session>) -> Result<&mut Session> {
    session.as_mut().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))
}

/// RMSNorm into `out`, exact or fast.
fn rms_mode(fast: bool, input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    if fast { rms_fast(input, weight, out, epsilon) } else { rms(input, weight, out, epsilon) }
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

    /// [`Decoder::new`] plus the batched prefill graphs of `prefill` (see the module notes).
    pub fn with_prefill(
        pack: &Path,
        graphs: &Path,
        prefill: Option<&Path>,
        context: usize,
        submission: Submission,
        spin_us: u32,
        batch: bool,
    ) -> Result<Self> {
        let d = Dimensions::load(pack, context)?;
        let embedding = Table16::open(&pack.join("embed_head.f16"), d.vocab, d.width)?;
        let norms = floats(&pack.join("norms.f32"), d.norm_count())?;
        let qkv_scales = if d.zoo { Vec::new() } else { floats(&pack.join("qkv_scales.f32"), d.layers * 3)? };
        let scales = floats(&pack.join("balanced.f32"), d.scale_count())?;
        let rotary = rotary_table(pack, &d)?;
        let fused = fused_layers(graphs, &d);
        if qkv_scales.iter().chain(&scales).any(|&s| s <= 0.0) {
            return Err(invalid(&pack.join("scale tables")));
        }
        let bias_file = pack.join("qkv_bias.f32");
        let qkv_bias = if bias_file.exists() {
            if d.conv_layers() != 0 {
                return Err(invalid(&bias_file));
            }
            floats(&bias_file, d.layers * d.qkv_width())?
        } else {
            Vec::new()
        };
        let conv_filters = if d.conv_layers() != 0 {
            tap_major(&floats(&pack.join("short_conv.f32"), d.conv_layers() * d.width * d.filter)?, d.width, d.filter)
        } else {
            Vec::new()
        };
        // Zoo packs always carry head scales; a Llama-style pack may add them (per-token head input).
        let head_file = pack.join("head_scale.f32");
        let head_scale = if d.zoo || head_file.exists() { positive(&head_file, d.width)? } else { Vec::new() };
        let outliers = load_outliers(pack, &d)?;
        let first_graph: Vec<usize> = fused
            .iter()
            .scan(0, |at, &f| {
                let first = *at;
                *at += if f { GRAPHS_PER_LAYER - 1 } else { GRAPHS_PER_LAYER };
                Some(first)
            })
            .collect();
        let decode_paths = graph_paths(graphs, &d, &fused);
        let decode_head = decode_paths.len() - d.head_shards();
        let (session, head, prefill) = match prefill {
            None => (Session::new(&decode_paths, submission, spin_us)?, decode_head, None),
            Some(folder) => {
                let paths = prefill_paths(folder, &d);
                let models = prefill_models(&paths, &d)?;
                let mut all = models.clone();
                for path in &decode_paths {
                    all.push(dx_rt::inspect(path)?);
                }
                let rows = models[0].inputs[0].rows;
                let mut p = Prefill::new(&d, rows, outliers.is_some());
                p.paths = paths.clone();
                p.scales = prefill_scales(pack, &d)?;
                if resident_bytes(&all) <= CO_RESIDENT_LIMIT {
                    p.first = decode_paths.len();
                    let session = Session::new(&[decode_paths.as_slice(), &paths].concat(), submission, spin_us)?;
                    (session, decode_head, Some(p))
                } else {
                    p.bank = [paths.as_slice(), &decode_paths[decode_head..]].concat();
                    (Session::new(&p.bank, submission, spin_us)?, paths.len(), Some(p))
                }
            }
        };
        let mut decoder = Self {
            embedding,
            norms,
            qkv_scales,
            scales,
            rotary,
            qkv_bias,
            conv_filters,
            head_scale,
            extra: if outliers.is_some() { vec![0.0; d.width] } else { Vec::new() },
            outliers,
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
            decode_paths,
            decode_resident: prefill.as_ref().is_none_or(|p| p.bank.is_empty()),
            head,
            prefill,
            submission,
            spin_us,
            batch,
            fused,
            first_graph,
            fast: false,
            pool: None,
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
            dims: d,
        };
        decoder.init_layers();
        decoder.check_session()?;
        Ok(decoder)
    }

    fn check_io(&self, graph: usize, input: usize, output: usize) -> Result<()> {
        let session = self.session.as_ref().ok_or_else(|| Error::runtime("no device session"))?;
        let m = session.model(graph)?;
        if m.inputs.len() != 1
            || m.inputs[0].dtype != DType::F32
            || m.inputs[0].elements() != input
            || m.outputs.len() != 1
            || m.outputs[0].dtype != DType::F32
            || m.outputs[0].elements() != output
        {
            return Err(Error::runtime(format!("projection tensor size or type mismatch for graph {graph}")));
        }
        Ok(())
    }

    /// Check the decode graphs (when resident) and the LM-head shards of the session.
    fn check_session(&self) -> Result<()> {
        let d = &self.dims;
        for i in (0..d.layers).filter(|_| self.decode_resident) {
            let graph = self.first_graph[i];
            self.check_io(graph, d.width, d.operator_in(i))?;
            self.check_io(graph + 1, d.operator_out(i), d.width)?;
            if self.fused[i] {
                self.check_io(graph + 2, d.width, d.width)?;
            } else {
                self.check_io(graph + 2, d.width, 2 * d.ffn)?;
                self.check_io(graph + 3, d.ffn, d.width)?;
            }
        }
        for s in 0..d.head_shards() {
            self.check_io(self.head + s, d.width, d.shard.min(d.vocab - s * d.shard))?;
        }
        Ok(())
    }

    /// Register active session graphs and resident footprint with the attached profiler.
    fn sync_profiler_graphs(&mut self) {
        let Some(prof) = self.profiler.as_deref() else {
            self.graph_names.clear();
            return;
        };
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let stem = |p: &Path| {
            p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "graph".to_owned())
        };
        let mut names = Vec::new();
        if self.decode_resident {
            names.extend(self.decode_paths.iter().map(|p| stem(p)));
            if let Some(p) = self.prefill.as_ref().filter(|p| p.bank.is_empty()) {
                names.extend(p.paths.iter().map(|p| stem(p)));
            }
        } else if let Some(p) = self.prefill.as_ref() {
            names.extend(p.bank.iter().map(|p| stem(p)));
        }
        for (i, name) in names.iter().enumerate() {
            if let Ok(m) = session.model(i) {
                prof.register_graph(GraphMeta::from_model(name.as_str(), m));
            }
        }
        // Aggregate LM-head shard bytes so batched `EXEC_BATCH` head calls report exact DRAM traffic.
        let shards = self.dims.head_shards();
        if shards > 0 {
            let mut meta = GraphMeta {
                name: "head_batch".into(),
                is_batch: true,
                batch_graphs: shards as u32,
                ..GraphMeta::default()
            };
            for s in 0..shards {
                if let Ok(m) = session.model(self.head + s) {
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

    /// Load the decode graphs, or the prefill bank, in place of the other.
    fn swap_bank(&mut self, decode: bool) -> Result<()> {
        let Some(p) = self.prefill.as_ref().filter(|p| !p.bank.is_empty()) else {
            return Ok(());
        };
        if decode == self.decode_resident && self.session.is_some() {
            return Ok(());
        }
        let swap_start = self.profiler.as_deref().map(Profiler::now_us);
        let wall = Instant::now();
        // Free the device memory of one bank before loading the other.
        self.session = None;
        let (paths, head) = if decode {
            (&self.decode_paths, self.decode_paths.len() - self.dims.head_shards())
        } else {
            (&p.bank, p.bank.len() - self.dims.head_shards())
        };
        self.session = Some(Session::new(paths, self.submission, self.spin_us)?);
        self.decode_resident = decode;
        self.head = head;
        self.check_session()?;
        if let (Some(prof), Some(s_us)) = (self.profiler.as_deref(), swap_start) {
            prof.record_host_op(
                HostOpKind::BankSwap,
                if decode { "bank_swap_decode" } else { "bank_swap_prefill" },
                s_us,
                wall.elapsed().as_secs_f64() * 1_000_000.0,
                None,
                self.cur_pos,
            );
        }
        if self.profiler.is_some() {
            self.sync_profiler_graphs();
        }
        Ok(())
    }

    fn init_layers(&mut self) {
        let d = &self.dims;
        let (mut norm, mut scale, mut conv) = (0, 0, 0);
        let mut layers = Vec::with_capacity(d.layers);
        for i in 0..d.layers {
            let history = if d.convolution[i] { d.width * d.filter } else { 0 };
            let kv = if history != 0 { 0 } else { d.context * d.kv_width() };
            layers.push(Layer {
                keys: vec![0.0; kv],
                values: vec![0.0; kv],
                history: vec![0.0; history],
                norm,
                scale,
                kernel: (history != 0).then_some(conv),
            });
            norm += d.norms_per_layer(i);
            scale += d.scales_per_layer(i);
            conv += history;
        }
        self.layers = layers;
    }

    pub fn dimensions(&self) -> &Dimensions {
        &self.dims
    }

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
        let prof_start = self.profiler.as_deref().map(Profiler::now_us);
        let start = Instant::now();
        let (r, ()) = active(&mut self.session)?.run_f32_with(
            graph,
            |dst| gain.set(normalize(src, in_scale, dst)),
            |y| {
                let g = gain.get();
                for ((o, &p), &s) in out.iter_mut().zip(y).zip(out_scale) {
                    *o = p * (s * g);
                }
            },
        )?;
        let wall_ms = ms(start);
        let fw_us = f64::from(r.inf_time);
        timing.runtime += wall_ms;
        timing.device += fw_us / 1000.0;
        if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
            let name = self.graph_names.get(graph).map_or("linear", String::as_str);
            p.record_npu_call(name, s_us, wall_ms * 1000.0, fw_us, false, 1, self.cur_pos);
        }
        *scale += n + m;
        Ok(())
    }

    /// One layer's feed-forward block in its fused graph: input = normalized state times the
    /// `mlp_in` input scales (at `scale`), output = the block output.
    fn fused_ffn(&mut self, graph: usize, scale: usize, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let (src, in_scale, out) = (&self.normalized, &self.scales[scale..scale + w], &mut self.projected);
        let prof_start = self.profiler.as_deref().map(Profiler::now_us);
        let start = Instant::now();
        let (r, ()) = active(&mut self.session)?.run_f32_with(
            graph,
            |dst| {
                for ((d, &x), &s) in dst.iter_mut().zip(src).zip(in_scale) {
                    *d = x * s;
                }
            },
            |y| out.copy_from_slice(&y[..w]),
        )?;
        let wall_ms = ms(start);
        let fw_us = f64::from(r.inf_time);
        timing.runtime += wall_ms;
        timing.device += fw_us / 1000.0;
        if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
            let name = self.graph_names.get(graph).map_or("fused_ffn", String::as_str);
            p.record_npu_call(name, s_us, wall_ms * 1000.0, fw_us, false, 1, self.cur_pos);
        }
        Ok(())
    }

    fn attention_layer(&mut self, index: usize, position: usize) {
        let d = &self.dims;
        let (hd, qw, kw) = (d.head_dim, d.query_width(), d.kv_width());
        let layer = &mut self.layers[index];
        let qkv = &mut self.qkv[..d.qkv_width()];
        if !self.qkv_scales.is_empty() {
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
        if !self.qkv_bias.is_empty() {
            let bias = &self.qkv_bias[index * d.qkv_width()..(index + 1) * d.qkv_width()];
            for (x, &b) in qkv.iter_mut().zip(bias) {
                *x += b;
            }
        }
        let norms = &self.norms[layer.norm + 2 * d.width..];
        let row = &self.rotary[position * hd..(position + 1) * hd];
        let (cos, sin) = row.split_at(hd / 2);
        let (queries, rest) = qkv.split_at_mut(qw);
        let (keys, values) = rest.split_at_mut(kw);
        {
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
        let _attn = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::Attention,
            "attention",
            Some(index as u32),
            Some(position as u32),
        );
        // Head-major cache: one run of `context` rows per KV head.
        let block = d.context * hd;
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

    fn short_conv(&mut self, index: usize, position: usize) {
        let _g = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::ShortConv,
            "short_conv",
            Some(index as u32),
            Some(position as u32),
        );
        let (width, filter) = (self.dims.width, self.dims.filter);
        let layer = &mut self.layers[index];
        let taps = &self.conv_filters[layer.kernel.expect("convolution layer")..][..width * filter];
        short_conv_row(&mut layer.history, taps, &self.qkv[..3 * width], &mut self.attention[..width], position);
    }

    fn forward_layer(&mut self, index: usize, position: usize, timing: &mut Timing) -> Result<()> {
        let (w, eps) = (self.dims.width, self.dims.epsilon);
        let graph = self.first_graph[index];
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
        self.linear(graph, In::Normalized, Out::Qkv(op_in), &mut scale, timing)?;
        if self.dims.convolution[index] {
            self.short_conv(index, position);
        } else {
            self.attention_layer(index, position);
        }
        let op_out = self.dims.operator_out(index);
        self.linear(graph + 1, In::Attention(op_out), Out::Projected, &mut scale, timing)?;
        for (h, &p) in self.hidden.iter_mut().zip(&self.projected) {
            *h += p;
        }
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
        if self.fused[index] {
            self.fused_ffn(graph + 2, scale, timing)?;
        } else {
            self.linear(graph + 2, In::Normalized, Out::GateUp, &mut scale, timing)?;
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
            if let Some(o) = &self.outliers {
                {
                    let _g = Profiler::scope_host(
                        self.profiler.as_deref(),
                        HostOpKind::OutlierMatvec,
                        "outlier_k",
                        Some(index as u32),
                        Some(position as u32),
                    );
                    let ffn = self.dims.ffn;
                    let (product, masked) = (&self.product, &mut self.scaled[..ffn]);
                    split_outliers(
                        product,
                        &self.scales[scale..scale + ffn],
                        o.k,
                        &o.weights,
                        index * ffn,
                        masked,
                        &mut self.extra,
                    );
                }
                let ffn = self.dims.ffn;
                self.linear(graph + 3, In::Scaled(ffn), Out::Projected, &mut scale, timing)?;
                for (p, &e) in self.projected.iter_mut().zip(&self.extra) {
                    *p += e;
                }
            } else {
                self.linear(graph + 3, In::Product, Out::Projected, &mut scale, timing)?;
            }
        }
        for (h, &p) in self.hidden.iter_mut().zip(&self.projected) {
            *h += p;
        }
        Ok(())
    }

    /// One layer of a prefill batch: rows `0..count` of `p.h` at positions `first..`. Attention
    /// and ShortConv run row by row through the decode path, which fills the KV cache.
    fn prefill_layer(
        &mut self,
        p: &mut Prefill,
        index: usize,
        first: usize,
        count: usize,
        timing: &mut Timing,
    ) -> Result<()> {
        let (w, ffn, eps, fast) = (self.dims.width, self.dims.ffn, self.dims.epsilon, self.fast);
        let (op_in, op_out) = (self.dims.operator_in(index), self.dims.operator_out(index));
        let (ow, aw) = (p.op_width, p.attn_width);
        let (norm, mut scale) = (self.layers[index].norm, self.layers[index].scale);
        let graph = p.first + index * GRAPHS_PER_LAYER;
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            for r in 0..count {
                let row = r * w..(r + 1) * w;
                rms_mode(fast, &p.h[row.clone()], &self.norms[norm..norm + w], &mut p.n[row], eps);
            }
        }
        let io = Rows { x: &p.n, xs: w, k: w, y: &mut p.op, ys: ow, n: op_in };
        let scales = &p.scales.as_deref().unwrap_or(&self.scales)[scale..scale + w + op_in];
        project(
            active(&mut self.session)?,
            self.pool.as_ref(),
            graph,
            self.graph_names.get(graph).map(String::as_str),
            self.profiler.as_deref(),
            Some(first as u32),
            scales,
            &mut p.gain,
            io,
            count,
            timing,
        )?;
        scale += w + op_in;
        for r in 0..count {
            self.qkv[..op_in].copy_from_slice(&p.op[r * ow..r * ow + op_in]);
            if self.dims.convolution[index] {
                self.short_conv(index, first + r);
            } else {
                self.attention_layer(index, first + r);
            }
            p.attn[r * aw..r * aw + op_out].copy_from_slice(&self.attention[..op_out]);
        }
        let io = Rows { x: &p.attn, xs: aw, k: op_out, y: &mut p.proj, ys: w, n: w };
        let scales = &p.scales.as_deref().unwrap_or(&self.scales)[scale..scale + op_out + w];
        project(
            active(&mut self.session)?,
            self.pool.as_ref(),
            graph + 1,
            self.graph_names.get(graph + 1).map(String::as_str),
            self.profiler.as_deref(),
            Some(first as u32),
            scales,
            &mut p.gain,
            io,
            count,
            timing,
        )?;
        scale += op_out + w;
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            for r in 0..count {
                let row = r * w..(r + 1) * w;
                for (h, &x) in p.h[row.clone()].iter_mut().zip(&p.proj[row.clone()]) {
                    *h += x;
                }
                rms_mode(fast, &p.h[row.clone()], &self.norms[norm + w..norm + 2 * w], &mut p.n[row], eps);
            }
        }
        let io = Rows { x: &p.n, xs: w, k: w, y: &mut p.gu, ys: 2 * ffn, n: 2 * ffn };
        let scales = &p.scales.as_deref().unwrap_or(&self.scales)[scale..scale + w + 2 * ffn];
        project(
            active(&mut self.session)?,
            self.pool.as_ref(),
            graph + 2,
            self.graph_names.get(graph + 2).map(String::as_str),
            self.profiler.as_deref(),
            Some(first as u32),
            scales,
            &mut p.gain,
            io,
            count,
            timing,
        )?;
        scale += w + 2 * ffn;
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::SwiGlu,
                "swiglu_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            let gate_up = &p.gu;
            each_row(self.pool.as_ref(), &mut p.pr, ffn, count, |r, product| {
                let (gate, up) = gate_up[r * 2 * ffn..(r + 1) * 2 * ffn].split_at(ffn);
                if fast {
                    swiglu_lfm3(gate, up, product);
                } else {
                    swiglu(gate, up, product);
                }
                Ok(())
            })?;
        }
        let scales = &p.scales.as_deref().unwrap_or(&self.scales)[scale..scale + ffn + w];
        let x = if let Some(o) = &self.outliers {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::OutlierMatvec,
                "outlier_k_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            for r in 0..count {
                let (rf, rw) = (r * ffn..(r + 1) * ffn, r * w..(r + 1) * w);
                let first = index * ffn;
                split_outliers(
                    &p.pr[rf.clone()],
                    &scales[..ffn],
                    o.k,
                    &o.weights,
                    first,
                    &mut p.masked[rf],
                    &mut p.extra[rw],
                );
            }
            &p.masked
        } else {
            &p.pr
        };
        let io = Rows { x, xs: ffn, k: ffn, y: &mut p.proj, ys: w, n: w };
        project(
            active(&mut self.session)?,
            self.pool.as_ref(),
            graph + 3,
            self.graph_names.get(graph + 3).map(String::as_str),
            self.profiler.as_deref(),
            Some(first as u32),
            scales,
            &mut p.gain,
            io,
            count,
            timing,
        )?;
        if self.outliers.is_some() {
            for (x, &e) in p.proj[..count * w].iter_mut().zip(&p.extra[..count * w]) {
                *x += e;
            }
        }
        for (h, &x) in p.h[..count * w].iter_mut().zip(&p.proj[..count * w]) {
            *h += x;
        }
        Ok(())
    }

    /// Prefill `tokens` (already checked) at positions `start..` in batches of `p.rows`.
    fn run_prefill(
        &mut self,
        p: &mut Prefill,
        tokens: &[i64],
        start: usize,
        predict_last: bool,
        timing: &mut Timing,
        mut on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        let (w, n) = (self.dims.width, tokens.len());
        for c0 in (0..n).step_by(p.rows) {
            let count = p.rows.min(n - c0);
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
                    for (h, &bits) in p.h[r * w..(r + 1) * w].iter_mut().zip(self.embedding.row(token as usize)) {
                        *h = f16(bits);
                    }
                }
            }
            for index in 0..self.dims.layers {
                self.prefill_layer(p, index, start + c0, count, timing)?;
            }
            if let Some(sink) = on_row.as_mut() {
                for r in 0..count {
                    self.hidden.copy_from_slice(&p.h[r * w..(r + 1) * w]);
                    self.predict_next(&mut Timing::default())?;
                    sink(c0 + r, &self.logits)?;
                }
            } else if predict_last && c0 + count == n {
                self.hidden.copy_from_slice(&p.h[(count - 1) * w..count * w]);
                self.predict_next(timing)?;
            }
        }
        Ok(())
    }

    fn predict_next(&mut self, timing: &mut Timing) -> Result<()> {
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
        let gain = if self.head_scale.is_empty() {
            self.scaled[..w].copy_from_slice(&self.normalized);
            1.0
        } else {
            normalize(&self.normalized, &self.head_scale, &mut self.scaled[..w])
        };
        let prof_start = self.profiler.as_deref().map(Profiler::now_us);
        let start = Instant::now();
        let body_device = timing.device;
        let head = self.head;
        let input = &self.scaled[..w];
        if self.head_batched() {
            let shards = self.dims.head_shards();
            let us = active(&mut self.session)?.run_shared_f32(head, shards, input, &mut self.logits)?;
            timing.head_wall = ms(start);
            timing.head_device = us as f64 / 1000.0;
            timing.runtime += timing.head_wall;
            timing.device += timing.head_device;
            if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), prof_start) {
                p.record_npu_call(
                    "head_batch",
                    s_us,
                    timing.head_wall * 1000.0,
                    us as f64,
                    true,
                    shards as u32,
                    self.cur_pos,
                );
            }
        } else {
            for (s, shard) in self.logits.chunks_mut(self.dims.shard).enumerate() {
                let s_start = self.profiler.as_deref().map(Profiler::now_us);
                let t = Instant::now();
                let r = active(&mut self.session)?.run_f32(head + s, input, shard)?;
                let wall_ms = ms(t);
                let fw_us = f64::from(r.inf_time);
                timing.runtime += wall_ms;
                timing.device += fw_us / 1000.0;
                if let (Some(p), Some(s_us)) = (self.profiler.as_deref(), s_start) {
                    let name = self.graph_names.get(head + s).map_or("head", String::as_str);
                    p.record_npu_call(name, s_us, wall_ms * 1000.0, fw_us, false, 1, self.cur_pos);
                }
            }
            timing.head_wall = ms(start);
            timing.head_device = timing.device - body_device;
        }
        if !self.head_scale.is_empty() {
            for l in &mut self.logits {
                *l *= gain;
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
    fn context(&self) -> usize {
        self.dims.context
    }

    fn vocab(&self) -> usize {
        self.dims.vocab
    }

    fn stop(&self, token: u32) -> bool {
        self.dims.eos.contains(&token)
    }

    fn output(&self) -> &[f32] {
        &self.logits
    }

    fn residency(&self) -> Residency {
        self.session.as_ref().map_or_else(Residency::default, Session::residency)
    }

    fn kv_bytes(&self) -> u64 {
        let d = &self.dims;
        ((d.layers - d.conv_layers()) * d.context * d.kv_width() * 2 * 4) as u64
    }

    fn head_shards(&self) -> usize {
        self.dims.head_shards()
    }

    fn head_batched(&self) -> bool {
        self.batch && self.residency().batch_capacity > 0
    }

    fn set_numerics(&mut self, numerics: Numerics) {
        self.fast = numerics == Numerics::Fast;
    }

    fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.pool = crate::pool(threads)?;
        Ok(())
    }

    fn prefill_rows(&self) -> usize {
        self.prefill.as_ref().map_or(0, |p| p.rows)
    }

    fn prefill(
        &mut self,
        tokens: &[i64],
        start: usize,
        predict_last: bool,
        timing: &mut Timing,
        on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        if self.prefill.is_none() {
            return Err(Error::runtime("batched prefill unavailable"));
        }
        if tokens.is_empty() || start + tokens.len() > self.dims.context {
            return Err(Error::range("prefill tokens exceed the context"));
        }
        if tokens.iter().any(|&t| t < 0 || t >= self.dims.vocab as i64) {
            return Err(Error::range("input token exceeds model limits"));
        }
        self.swap_bank(false)?;
        let mut p = self.prefill.take().expect("checked above");
        let result = self.run_prefill(&mut p, tokens, start, predict_last, timing, on_row);
        self.prefill = Some(p);
        result
    }

    fn after_prefill(&mut self) -> Result<()> {
        self.swap_bank(true)
    }

    fn set_profiler(&mut self, profiler: Option<Arc<Profiler>>) {
        self.profiler = profiler;
        self.sync_profiler_graphs();
    }

    fn forward(&mut self, token: i64, position: i64, predict: bool, timing: &mut Timing) -> Result<()> {
        self.cur_pos = u32::try_from(position).ok();
        self.swap_bank(true)?;
        if token < 0 || token >= self.dims.vocab as i64 || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input token or position exceeds model limits"));
        }
        let (token, position) = (token as usize, position as usize);
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::Embed,
                "embed",
                None,
                Some(position as u32),
            );
            for (h, &bits) in self.hidden.iter_mut().zip(self.embedding.row(token)) {
                *h = f16(bits);
            }
        }
        for index in 0..self.dims.layers {
            self.forward_layer(index, position, timing)?;
        }
        if predict {
            self.predict_next(timing)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch pack folder, removed on drop.
    struct TestPack(PathBuf);

    impl TestPack {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("dx-dense-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn write(&self, file: &str, data: impl AsRef<[u8]>) {
            std::fs::write(self.0.join(file), data).unwrap();
        }
    }

    impl Drop for TestPack {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Qwen3-1.7B's zoo dims: a 256-row RoPE table.
    fn zoo_pack(name: &str) -> TestPack {
        let p = TestPack::new(name);
        p.write("dims.txt", "28 2048 6144 16 8 128 151936 8192 256 1 1e-06 2 151645 151643");
        p.write("zoo.txt", format!("0{}", " 0".repeat(28)));
        p
    }

    /// Two attention layers, width 64, two 512-entry head shards.
    fn tiny_pack(name: &str) -> TestPack {
        let p = TestPack::new(name);
        p.write("dims.txt", "2 64 128 2 1 64 1000 512 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        p
    }

    #[test]
    fn zoo_context_may_pass_the_rope_table() {
        let p = zoo_pack("context");
        for (context, ok) in [(256, true), (512, true), (4096, true), (4097, false), (0, false)] {
            assert_eq!(Dimensions::load(&p.0, context).is_ok(), ok, "context {context}");
        }
        let d = Dimensions::load(&p.0, 512).unwrap();
        assert_eq!((d.rotary_rows, d.context, d.head_shards(), d.scale_count()), (256, 512, 19, 28 * 32768));
        // Llama-style packs keep their fixed limits.
        let q = TestPack::new("qwen");
        q.write("dims.txt", "28 1024 3072 16 8 128 151936 8192 40960 1 1e-06 2 151645 151643");
        assert!(Dimensions::load(&q.0, 40960).is_ok());
        assert!(Dimensions::load(&q.0, 40961).is_err());
    }

    #[test]
    fn prefill_graph_order() {
        let p = tiny_pack("prefill-order");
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
        let err = prefill_models(&prefill_paths(&p.0, &d), &d).unwrap_err();
        assert!(err.to_string().contains("p00_o.dxnn"), "{err}");
        // Decode graphs (four per layer, then the head shards) are unchanged.
        let decode = graph_paths(&p.0, &d, &[false, false]);
        assert_eq!(decode.len(), 2 * GRAPHS_PER_LAYER + 2);
        assert!(decode[2 * GRAPHS_PER_LAYER].ends_with("head00.dxnn"));
        // A fused layer has one feed-forward graph; the others keep both projections.
        assert!(!fused_ffn(&p.0, &d));
        p.write("l01_ffn.dxnn", []);
        assert_eq!(fused_layers(&p.0, &d), [false, true]);
        let mixed = graph_paths(&p.0, &d, &fused_layers(&p.0, &d));
        let names: Vec<String> = mixed.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
        let expected =
            ["l00_qkv", "l00_o", "l00_mlp_in", "l00_mlp_out", "l01_qkv", "l01_o", "l01_ffn", "head00", "head01"];
        assert_eq!(names, expected.map(|n| format!("{n}.dxnn")));
    }

    #[test]
    fn prefill_scale_table() {
        let p = tiny_pack("prefill-scales");
        let d = Dimensions::load(&p.0, 16).unwrap();
        assert!(prefill_scales(&p.0, &d).unwrap().is_none());
        let table: Vec<f32> = (0..d.scale_count()).map(|i| 1.0 + i as f32).collect();
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&table));
        assert_eq!(prefill_scales(&p.0, &d).unwrap(), Some(table.clone()));
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&table[1..]));
        assert!(prefill_scales(&p.0, &d).is_err());
        let mut zero = table;
        zero[7] = 0.0;
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&zero));
        assert!(prefill_scales(&p.0, &d).is_err());
    }

    #[test]
    fn co_residency_estimate() {
        let model = |weight: u32, rmap: u32, input: u32, output: u32| {
            let mut m = Model { input_bytes: input, output_arena: output, ..Model::default() };
            m.weight.size = weight;
            m.rmap.size = rmap;
            m
        };
        // Weights and commands round up to pages; the arena is the largest transfer area
        // (at least 1 MiB) plus one page.
        let models = [model(1, 4096, 100, 100), model(8192, 1, 3 << 20, 1)];
        let arena = PAGE + ((3u64 << 20) + 1).div_ceil(PAGE) * PAGE;
        assert_eq!(resident_bytes(&models), 4096 + 4096 + 8192 + 4096 + arena);
        assert_eq!(resident_bytes(&models[..1]), 2 * 4096 + (1 << 20));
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
        let z = tiny_pack("outliers-zoo");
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
}
