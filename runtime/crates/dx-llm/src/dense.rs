// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Decoder for Llama-style packs: SmolLM2 and Qwen3 (`qkv_scales.f32`), and "zoo" packs
//! (`zoo.txt`): Qwen2.5 with FP32 Q/K/V bias, Llama-3.2 and MiniCPM5 through their RoPE
//! tables, and LFM2.5 with causal depthwise ShortConv layers.
//!
//! Each layer runs four INT8 projections on the NPU (`qkv` or ShortConv `in`, `o`,
//! `mlp_in`, `mlp_out`) and the LM head as vocabulary shards. Embedding lookup, RMSNorm,
//! RoPE, attention over an FP32 KV cache, ShortConv, SwiGLU and the per-token input
//! normalisation of every projection run on the host.
//!
//! A graph folder with `lXX_ffn` graphs runs each layer's feed-forward block (gate/up, SiLU
//! times up, down) in one call instead of `mlp_in`, SwiGLU and `mlp_out` (`DENSE_NO_FUSED=1`
//! ignores them). A fused graph takes the normalized state times the `mlp_in` input scales and
//! returns the block output.
//!
//! With `head_scale.f32` in a Llama-style pack, the LM-head input gets the same per-token
//! normalisation as the projections (zoo packs always have it).
//!
//! `outlier_k.txt` (one count `k`, at most 16) with `down_wt.bf16` (the down projection's
//! weights as BF16 rows, one per layer and input channel, `width` values each) takes the `k`
//! inputs of each `mlp_out` call with the largest `|x * s|` off the INT8 graph: they are zeroed
//! in its input and their products with the BF16 rows are added to its output on the host.

use crate::kernels::{
    attend, attend_on, bf16, f16, normalize, rms, rms_fast, rms_in_place, rms_in_place_fast, rotate, swiglu,
    swiglu_lfm3,
};
use crate::pack::{Table16, floats, invalid, positive, words};
use crate::{Engine, Error, Numerics, Result, Timing, ms};
use dx_rt::{DType, Residency, Session, Submission};
use std::cell::Cell;
use std::path::{Path, PathBuf};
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
        // Positions past a zoo pack's RoPE table are computed from `theta` (see `rotary_table`).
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

/// Whether `folder` holds fused feed-forward graphs that the decoder will use.
pub fn fused_ffn(folder: &Path) -> bool {
    folder.join("l00_ffn.dxnn").exists() && std::env::var_os("DENSE_NO_FUSED").is_none()
}

/// Graph files in session order: four per layer (three with fused feed-forward graphs), then
/// the LM-head shards.
pub fn graph_paths(folder: &Path, d: &Dimensions, fused: bool) -> Vec<PathBuf> {
    let kinds: &[&str] = if fused { &["qkv", "o", "ffn"] } else { &["qkv", "o", "mlp_in", "mlp_out"] };
    let mut paths = Vec::new();
    for layer in 0..d.layers {
        for kind in kinds {
            paths.push(folder.join(format!("l{layer:02}_{kind}.dxnn")));
        }
    }
    for index in 0..d.head_shards() {
        paths.push(folder.join(format!("head{index:02}.dxnn")));
    }
    paths
}

/// RoPE cosine/sine rows; positions past the pack's table use `theta`.
fn rotary_table(pack: &Path, d: &Dimensions) -> Result<Vec<f32>> {
    let mut table = floats(&pack.join("rotary.f32"), d.rotary_rows * d.head_dim)?;
    table.resize(d.context * d.head_dim, 0.0);
    let half = d.head_dim / 2;
    for j in 0..half {
        let inverse = 1.0 / d.theta.powf((2 * j) as f32 / d.head_dim as f32);
        for position in d.rotary_rows..d.context {
            let (sine, cosine) = dx_uapi::sincosf(position as f32 * inverse);
            let index = position * d.head_dim + j;
            table[index] = cosine;
            table[index + half] = sine;
        }
    }
    Ok(table)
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
    session: Session,
    batch: bool,
    /// Each layer's feed-forward block is one fused graph.
    fused: bool,
    /// Graphs per layer in the session (3 with fused feed-forward graphs, else 4).
    per_layer: usize,
    /// Reordered sums and a polynomial `exp` (not bit-identical; see [`Numerics::Fast`]).
    fast: bool,
    pool: Option<rayon::ThreadPool>,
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
        let d = Dimensions::load(pack, context)?;
        let embedding = Table16::open(&pack.join("embed_head.f16"), d.vocab, d.width)?;
        let norms = floats(&pack.join("norms.f32"), d.norm_count())?;
        let qkv_scales = if d.zoo { Vec::new() } else { floats(&pack.join("qkv_scales.f32"), d.layers * 3)? };
        let scales = floats(&pack.join("balanced.f32"), d.scale_count())?;
        let rotary = rotary_table(pack, &d)?;
        let fused = fused_ffn(graphs);
        let session = Session::new(&graph_paths(graphs, &d, fused), submission, spin_us)?;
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
            floats(&pack.join("short_conv.f32"), d.conv_layers() * d.width * d.filter)?
        } else {
            Vec::new()
        };
        // Zoo packs always carry head scales; a Llama-style pack may add them (per-token head input).
        let head_file = pack.join("head_scale.f32");
        let head_scale = if d.zoo || head_file.exists() { positive(&head_file, d.width)? } else { Vec::new() };
        let outliers = load_outliers(pack, &d)?;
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
            session,
            batch,
            fused,
            per_layer: if fused { GRAPHS_PER_LAYER - 1 } else { GRAPHS_PER_LAYER },
            fast: false,
            pool: None,
            dims: d,
        };
        decoder.check_layout()?;
        Ok(decoder)
    }

    fn check_io(&self, graph: usize, input: usize, output: usize) -> Result<()> {
        let m = self.session.model(graph)?;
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

    fn check_layout(&mut self) -> Result<()> {
        let d = &self.dims;
        let (mut norm, mut scale, mut conv) = (0, 0, 0);
        let mut layers = Vec::with_capacity(d.layers);
        for i in 0..d.layers {
            let graph = i * self.per_layer;
            self.check_io(graph, d.width, d.operator_in(i))?;
            self.check_io(graph + 1, d.operator_out(i), d.width)?;
            if self.fused {
                self.check_io(graph + 2, d.width, d.width)?;
            } else {
                self.check_io(graph + 2, d.width, 2 * d.ffn)?;
                self.check_io(graph + 3, d.ffn, d.width)?;
            }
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
        let head = self.per_layer * d.layers;
        for s in 0..d.head_shards() {
            self.check_io(head + s, d.width, d.shard.min(d.vocab - s * d.shard))?;
        }
        self.layers = layers;
        Ok(())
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
        let start = Instant::now();
        let (r, ()) = self.session.run_f32_with(
            graph,
            |dst| gain.set(normalize(src, in_scale, dst)),
            |y| {
                let g = gain.get();
                for ((o, &p), &s) in out.iter_mut().zip(y).zip(out_scale) {
                    *o = p * (s * g);
                }
            },
        )?;
        timing.runtime += ms(start);
        timing.device += f64::from(r.inf_time) / 1000.0;
        *scale += n + m;
        Ok(())
    }

    /// One layer's feed-forward block in its fused graph: input = normalized state times the
    /// `mlp_in` input scales (at `scale`), output = the block output.
    fn fused_ffn(&mut self, graph: usize, scale: usize, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let (src, in_scale, out) = (&self.normalized, &self.scales[scale..scale + w], &mut self.projected);
        let start = Instant::now();
        let (r, ()) = self.session.run_f32_with(
            graph,
            |dst| {
                for ((d, &x), &s) in dst.iter_mut().zip(src).zip(in_scale) {
                    *d = x * s;
                }
            },
            |y| out.copy_from_slice(&y[..w]),
        )?;
        timing.runtime += ms(start);
        timing.device += f64::from(r.inf_time) / 1000.0;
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
        let (width, filter) = (self.dims.width, self.dims.filter);
        let layer = &mut self.layers[index];
        let kernel = &self.conv_filters[layer.kernel.expect("convolution layer")..][..width * filter];
        let slot = position % filter * width;
        for i in 0..width {
            layer.history[slot + i] = self.qkv[i] * self.qkv[2 * width + i];
        }
        let start = (position + 1).saturating_sub(filter);
        for i in 0..width {
            let mut sum = 0.0f32;
            for t in start..=position {
                sum += layer.history[t % filter * width + i] * kernel[i * filter + t + filter - 1 - position];
            }
            self.attention[i] = self.qkv[width + i] * sum;
        }
    }

    fn forward_layer(&mut self, index: usize, position: usize, timing: &mut Timing) -> Result<()> {
        let (w, eps) = (self.dims.width, self.dims.epsilon);
        let graph = index * self.per_layer;
        let (norm, mut scale) = (self.layers[index].norm, self.layers[index].scale);
        rms_mode(self.fast, &self.hidden, &self.norms[norm..norm + w], &mut self.normalized, eps);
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
        rms_mode(self.fast, &self.hidden, &self.norms[norm + w..norm + 2 * w], &mut self.normalized, eps);
        if self.fused {
            self.fused_ffn(graph + 2, scale, timing)?;
        } else {
            self.linear(graph + 2, In::Normalized, Out::GateUp, &mut scale, timing)?;
            let (gate, up) = self.gate_up.split_at(self.dims.ffn);
            if self.fast {
                swiglu_lfm3(gate, up, &mut self.product)
            } else {
                swiglu(gate, up, &mut self.product)
            }
            if let Some(o) = &self.outliers {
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

    fn predict_next(&mut self, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let final_norm = self.norms.len() - w;
        rms_mode(self.fast, &self.hidden, &self.norms[final_norm..], &mut self.normalized, self.dims.epsilon);
        let gain = if self.head_scale.is_empty() {
            self.scaled[..w].copy_from_slice(&self.normalized);
            1.0
        } else {
            normalize(&self.normalized, &self.head_scale, &mut self.scaled[..w])
        };
        let start = Instant::now();
        let body_device = timing.device;
        let head = self.per_layer * self.dims.layers;
        let input = &self.scaled[..w];
        if self.head_batched() {
            let us = self.session.run_shared_f32(head, self.dims.head_shards(), input, &mut self.logits)?;
            timing.head_wall = ms(start);
            timing.head_device = us as f64 / 1000.0;
            timing.runtime += timing.head_wall;
            timing.device += timing.head_device;
        } else {
            for (s, shard) in self.logits.chunks_mut(self.dims.shard).enumerate() {
                let t = Instant::now();
                let r = self.session.run_f32(head + s, input, shard)?;
                timing.runtime += ms(t);
                timing.device += f64::from(r.inf_time) / 1000.0;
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
        self.session.residency()
    }

    fn kv_bytes(&self) -> u64 {
        let d = &self.dims;
        ((d.layers - d.conv_layers()) * d.context * d.kv_width() * 2 * 4) as u64
    }

    fn head_shards(&self) -> usize {
        self.dims.head_shards()
    }

    fn head_batched(&self) -> bool {
        self.batch && self.session.residency().batch_capacity > 0
    }

    fn set_numerics(&mut self, numerics: Numerics) {
        self.fast = numerics == Numerics::Fast;
    }

    fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.pool = crate::pool(threads)?;
        Ok(())
    }

    fn forward(&mut self, token: i64, position: i64, predict: bool, timing: &mut Timing) -> Result<()> {
        if token < 0 || token >= self.dims.vocab as i64 || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input token or position exceeds model limits"));
        }
        let (token, position) = (token as usize, position as usize);
        for (h, &bits) in self.hidden.iter_mut().zip(self.embedding.row(token)) {
            *h = f16(bits);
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
