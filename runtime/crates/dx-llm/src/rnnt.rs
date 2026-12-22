// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Offline FastConformer and greedy RNN-T for Nemotron 3.5 ASR.
//!
//! The projections share the CTC device and simulator backends. The host runs causal
//! subsampling, chunked relative attention, prompt conditioning and the LSTM predictor.

use crate::ctc::{LinearBackend, ProjectOp, SessionBackend, SimBackend, layernorm_rows};
use crate::kernels::{dot, sigmoid};
use crate::pack::{floats, invalid, positive, words};
use crate::prefill::check_rows;
use crate::{Error, Result, Submission, Timing, add_residual, ms};
use dx_rt::SessionPlan;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SUB_KERNEL: usize = 3;
const SUB_TAPS: usize = SUB_KERNEL * SUB_KERNEL;
const FIRST_LAYER_GRAPH: usize = 3;
const LAYER_GRAPHS: [&str; 8] = ["ff1_1", "ff1_2", "qkv", "o", "pw1", "pw2", "ff2_1", "ff2_2"];
const QKV: usize = 2;
const ATTN_OUT: usize = 3;
const POINTWISE_IN: usize = 4;
const POINTWISE_OUT: usize = 5;
const FF2: usize = 6;

fn stride2(n: usize) -> usize {
    // Causal Conv2D pads both axes (2, 1) for kernel 3 and stride 2.
    n / 2 + 1
}

fn subsampled(n: usize) -> usize {
    stride2(stride2(stride2(n)))
}

#[derive(Clone, Debug)]
pub struct RnntDims {
    layers: usize,
    width: usize,
    ffn: usize,
    heads: usize,
    conv_kernel: usize,
    mel_bins: usize,
    sub_channels: usize,
    max_positions: usize,
    sliding_window: usize,
    lookahead: usize,
    decoder_width: usize,
    decoder_layers: usize,
    vocab: usize,
    blank: usize,
    start: usize,
    prompts: usize,
    prompt_width: usize,
    default_prompt: usize,
    max_symbols: usize,
    graph_rows: usize,
    joint_width: usize,
}

impl RnntDims {
    pub fn load(pack: &Path) -> Result<Self> {
        let path = pack.join("dims.txt");
        let toks = words(&path)?;
        let Some((version, fields)) = toks.split_first() else {
            return Err(invalid(&path));
        };
        if version != "rnnt-v1" {
            return Err(invalid(&path));
        }
        let mut values = [0usize; 21];
        if fields.len() != values.len() {
            return Err(invalid(&path));
        }
        for (v, tok) in values.iter_mut().zip(fields) {
            *v = tok.parse::<u32>().map_err(|_| invalid(&path))? as usize;
        }
        let [
            layers,
            width,
            ffn,
            heads,
            conv_kernel,
            mel_bins,
            sub_channels,
            max_positions,
            sliding_window,
            lookahead,
            decoder_width,
            decoder_layers,
            vocab,
            blank,
            start,
            prompts,
            prompt_width,
            default_prompt,
            max_symbols,
            graph_rows,
            joint_width,
        ] = values;
        if [
            layers,
            width,
            ffn,
            heads,
            conv_kernel,
            mel_bins,
            sub_channels,
            max_positions,
            sliding_window,
            decoder_width,
            decoder_layers,
            prompts,
            prompt_width,
            max_symbols,
            graph_rows,
        ]
        .contains(&0)
            || !width.is_multiple_of(2)
            || !width.is_multiple_of(heads)
            || conv_kernel.is_multiple_of(2)
            || sliding_window > max_positions
            || lookahead >= max_positions
            || vocab < 2
            || blank >= vocab
            || start >= vocab
            || default_prompt >= prompts
            || joint_width < vocab
        {
            return Err(invalid(&path));
        }
        let dims = Self {
            layers,
            width,
            ffn,
            heads,
            conv_kernel,
            mel_bins,
            sub_channels,
            max_positions,
            sliding_window,
            lookahead,
            decoder_width,
            decoder_layers,
            vocab,
            blank,
            start,
            prompts,
            prompt_width,
            default_prompt,
            max_symbols,
            graph_rows,
            joint_width,
        };
        dims.table_sizes().ok_or_else(|| invalid(&path))?;
        Ok(dims)
    }

    pub fn prompt_id(&self, prompt_id: Option<usize>) -> Result<usize> {
        let id = prompt_id.unwrap_or(self.default_prompt);
        if id >= self.prompts {
            return Err(Error::invalid(format!("prompt id {id} must be less than {}", self.prompts)));
        }
        Ok(id)
    }

    /// Validate the length of a single unpadded spectrogram and return its input frame count.
    pub fn input_frames(&self, samples: usize) -> Result<usize> {
        if !samples.is_multiple_of(self.mel_bins) {
            return Err(Error::invalid(format!("feature length must be divisible by {} mel bins", self.mel_bins)));
        }
        let frames = samples / self.mel_bins;
        if frames == 0 {
            return Err(Error::invalid("RNN-T needs at least one mel frame"));
        }
        if subsampled(frames) > self.max_positions {
            return Err(Error::invalid(format!("subsampled sequence exceeds {} encoder frames", self.max_positions)));
        }
        Ok(frames)
    }

    /// Validate the shape and values of a single unpadded spectrogram.
    pub fn validate_features(&self, features: &[f32]) -> Result<usize> {
        let frames = self.input_frames(features.len())?;
        if features.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("non-finite RNN-T input feature"));
        }
        Ok(frames)
    }

    fn layer_graph(&self, layer: usize) -> usize {
        FIRST_LAYER_GRAPH + layer * LAYER_GRAPHS.len()
    }

    fn chunk_size(&self) -> usize {
        self.lookahead + 1
    }

    fn left_chunks(&self) -> usize {
        (self.sliding_window - 1) / self.chunk_size()
    }

    fn relative_rows(&self) -> usize {
        self.left_chunks() * self.chunk_size() + 2 * self.lookahead + 1
    }

    fn table_sizes(&self) -> Option<(usize, usize, usize)> {
        // The fields are u32. Widen before multiplying, then bound the byte lengths.
        let floats = |n: u128| (n <= (isize::MAX as u128) / 4).then_some(n as usize);
        let (d, h) = (self.width as u128, self.decoder_width as u128);
        let sub = 3 * self.sub_channels as u128 * (SUB_TAPS + 1) as u128;
        let per_layer = d * (15 + self.conv_kernel as u128 + self.relative_rows() as u128);
        let lstm = 8 * h * (h + 1) * self.decoder_layers as u128;
        let predictor = self.vocab as u128 * h + lstm + h * (h + 1);
        Some((floats(sub)?, floats(per_layer * self.layers as u128)?, floats(predictor)?))
    }
}

#[derive(Debug)]
struct Norm {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0; x.len()];
        layernorm_rows(x, &self.weights, &self.bias, x.len() / self.weights.len(), &mut out);
        out
    }
}

#[derive(Debug)]
struct Conv {
    weights: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Debug)]
struct EncoderLayer {
    norm_ff1: Norm,
    norm_attn: Norm,
    norm_conv: Norm,
    norm_depthwise: Norm,
    norm_ff2: Norm,
    norm_out: Norm,
    bias_u: Vec<f32>,
    bias_v: Vec<f32>,
    relative_keys: Vec<f32>,
    depthwise: Conv,
}

#[derive(Debug)]
struct LstmWeights {
    input: Vec<f32>,
    recurrent: Vec<f32>,
    input_bias: Vec<f32>,
    recurrent_bias: Vec<f32>,
}

#[derive(Debug)]
struct PredictorWeights {
    embedding: Vec<f32>,
    layers: Vec<LstmWeights>,
    projection: Vec<f32>,
    bias: Vec<f32>,
}

struct Floats<'a>(&'a [f32]);

impl Floats<'_> {
    fn take(&mut self, n: usize) -> Vec<f32> {
        let (values, rest) = self.0.split_at(n);
        self.0 = rest;
        values.to_vec()
    }

    fn norm(&mut self, width: usize) -> Norm {
        Norm { weights: self.take(width), bias: self.take(width) }
    }

    fn conv(&mut self, channels: usize, taps: usize) -> Conv {
        Conv { weights: self.take(channels * taps), bias: self.take(channels) }
    }
}

#[derive(Debug)]
struct Graph {
    name: String,
    rows: usize,
    k: usize,
    n: usize,
    bias_len: usize,
}

impl Graph {
    fn paths(graphs: &[Self], dir: &Path) -> Vec<PathBuf> {
        graphs.iter().map(|g| dir.join(format!("{}.dxnn", g.name))).collect()
    }

    fn inspect_residual_grid(path: &Path) -> Result<dxnn::Model> {
        let (model, grid) = dx_rt::inspect_row_conversion(path).map_err(|e| {
            Error::new(
                e.kind,
                format!("cannot read the INT8 input grid in {} for --planes 2 ({e}). Use --planes 1.", path.display()),
            )
        })?;
        if grid.inv != 127.0 || grid.off.abs() > 0.002 {
            return Err(Error::invalid(format!(
                "{} has INT8 input grid inv={} off={}. --planes 2 requires inv=127 and |off| <= 0.002. Use --planes 1.",
                path.display(),
                grid.inv,
                grid.off,
            )));
        }
        Ok(model)
    }

    fn check(&self, model: &dxnn::Model) -> Result<()> {
        if !check_rows(model, self.rows, self.k, self.n) || model.outputs[0].channels != self.n {
            return Err(Error::invalid(format!(
                "unexpected I/O in {}.dxnn, expected {} rows of {} -> {} FP32 values",
                self.name, self.rows, self.k, self.n,
            )));
        }
        Ok(())
    }
}

struct Projection {
    bias: Vec<f32>,
    scale: Vec<f32>,
}

/// Biases and host weights for the offline encoder and predictor, plus graph input scales.
pub struct RnntPack {
    dims: RnntDims,
    graphs: Vec<Graph>,
    projections: Vec<Projection>,
    residual_graphs: usize,
    subsampling: [Conv; 3],
    layers: Vec<EncoderLayer>,
    predictor: PredictorWeights,
}

impl fmt::Debug for RnntPack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RnntPack").field("dims", &self.dims).finish_non_exhaustive()
    }
}

impl RnntPack {
    pub fn load(pack: &Path) -> Result<Self> {
        let dims = RnntDims::load(pack)?;
        let (sub_count, layer_count, predictor_count) = dims.table_sizes().ok_or_else(|| invalid(pack))?;
        let c = dims.sub_channels;
        let d = dims.width;
        let h = dims.decoder_width;
        let sub_values = floats(&pack.join("subsampling.f32"), sub_count)?;
        let mut sub = Floats(&sub_values);
        let subsampling = std::array::from_fn(|_| sub.conv(c, SUB_TAPS));

        let layer_values = floats(&pack.join("layers.f32"), layer_count)?;
        let mut layer = Floats(&layer_values);
        let layers = (0..dims.layers)
            .map(|_| EncoderLayer {
                norm_ff1: layer.norm(d),
                norm_attn: layer.norm(d),
                norm_conv: layer.norm(d),
                norm_depthwise: layer.norm(d),
                norm_ff2: layer.norm(d),
                norm_out: layer.norm(d),
                bias_u: layer.take(d),
                bias_v: layer.take(d),
                relative_keys: layer.take(dims.relative_rows() * d),
                depthwise: layer.conv(d, dims.conv_kernel),
            })
            .collect();

        let predictor_values = floats(&pack.join("predictor.f32"), predictor_count)?;
        let mut pred = Floats(&predictor_values);
        let predictor = PredictorWeights {
            embedding: pred.take(dims.vocab * h),
            layers: (0..dims.decoder_layers)
                .map(|_| LstmWeights {
                    input: pred.take(4 * h * h),
                    recurrent: pred.take(4 * h * h),
                    input_bias: pred.take(4 * h),
                    recurrent_bias: pred.take(4 * h),
                })
                .collect(),
            projection: pred.take(h * h),
            bias: pred.take(h),
        };

        let mut graphs = Vec::with_capacity(dims.layer_graph(dims.layers) + 4);
        let mut push = |name: String, k, n| graphs.push(Graph { name, rows: dims.graph_rows, k, n, bias_len: n });
        push("sub_pw0".into(), c, c);
        push("sub_pw1".into(), c, c);
        push("sub_linear".into(), c * subsampled(dims.mel_bins), d);
        let f = dims.ffn;
        let shapes = [(d, f), (f, d), (d, 3 * d), (d, d), (d, 2 * d), (d, d), (d, f), (f, d)];
        for li in 0..dims.layers {
            for (suffix, (k, n)) in LAYER_GRAPHS.into_iter().zip(shapes) {
                push(format!("l{li:02}_{suffix}"), k, n);
            }
        }
        push("prompt_1".into(), d + dims.prompts, dims.prompt_width);
        push("prompt_2".into(), dims.prompt_width, d);
        push("enc_proj".into(), d, h);
        graphs.push(Graph { name: "joint".into(), rows: 1, k: h, n: dims.joint_width, bias_len: dims.vocab });

        let bias_path = pack.join("biases.f32");
        let scale_path = pack.join("scales.f32");
        let bias_count =
            graphs.iter().try_fold(0usize, |n, g| n.checked_add(g.bias_len)).ok_or_else(|| invalid(&bias_path))?;
        let scale_count =
            graphs.iter().try_fold(0usize, |n, g| n.checked_add(g.k)).ok_or_else(|| invalid(&scale_path))?;
        let bias_values = floats(&bias_path, bias_count)?;
        let scale_values = positive(&scale_path, scale_count)?;
        let mut bias = Floats(&bias_values);
        let mut scale = Floats(&scale_values);
        let projections =
            graphs.iter().map(|g| Projection { bias: bias.take(g.bias_len), scale: scale.take(g.k) }).collect();

        Ok(Self { dims, graphs, projections, residual_graphs: 0, subsampling, layers, predictor })
    }

    pub fn dims(&self) -> &RnntDims {
        &self.dims
    }

    /// Set the number of INT8 input planes for backends created from this pack.
    /// The last graph is `joint` and always uses a single plane.
    pub fn set_activation_planes(&mut self, planes: u8) -> Result<()> {
        self.residual_graphs = match planes {
            1 => 0,
            2 => self.graphs.len() - 1,
            _ => return Err(Error::range("activation planes must be 1 or 2")),
        };
        Ok(())
    }

    fn plan(&self, graphs_dir: &Path) -> Result<SessionPlan> {
        let paths = Graph::paths(&self.graphs, graphs_dir);
        for path in &paths[..self.residual_graphs] {
            Graph::inspect_residual_grid(path)?;
        }
        let plan = SessionPlan::open(&paths)?;
        for (graph, model) in self.graphs.iter().zip(plan.models()) {
            graph.check(model)?;
        }
        Ok(plan)
    }

    /// Validate the graph shapes and any residual input grids, and plan device memory without opening the device.
    pub fn plan_check(&self, graphs_dir: &Path) -> Result<(usize, u64, u64)> {
        let mem = self.plan(graphs_dir)?.memory();
        Ok((self.graphs.len(), mem.graph_bytes, mem.device_bytes()))
    }

    pub fn open(self, graphs_dir: &Path, submission: Submission, spin_us: u32) -> Result<RnntRunner> {
        let session = self.plan(graphs_dir)?.load(submission, spin_us)?;
        let backend = SessionBackend::new(session, self.graphs.iter().map(|g| g.rows).collect(), self.residual_graphs);
        Ok(RnntRunner { pack: self, backend })
    }

    pub fn sim_backend(&self, sim: &Path, graphs_dir: &Path, work: &Path) -> Result<SimBackend> {
        let paths = Graph::paths(&self.graphs, graphs_dir);
        for (id, (graph, path)) in self.graphs.iter().zip(&paths).enumerate() {
            let model =
                if id < self.residual_graphs { Graph::inspect_residual_grid(path)? } else { dxnn::inspect(path)? };
            graph.check(&model)?;
        }
        SimBackend::with_graph_rows(
            sim,
            paths,
            self.graphs.iter().map(|g| g.rows).collect(),
            self.residual_graphs,
            work,
        )
    }
}

/// Resident device-backed RNN-T runner.
pub struct RnntRunner {
    pack: RnntPack,
    backend: SessionBackend,
}

impl fmt::Debug for RnntRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RnntRunner").field("dims", &self.pack.dims).finish_non_exhaustive()
    }
}

impl RnntRunner {
    pub fn transcribe(&mut self, feats: &[f32], prompt_id: Option<usize>) -> Result<RnntOutput> {
        transcribe_with_backend(&self.pack, &mut self.backend, feats, prompt_id)
    }
}

#[derive(Debug)]
pub struct RnntOutput {
    pub frames: usize,
    /// Hugging Face's generated sequence after the leading decoder start token.
    /// Blank emissions remain in the sequence.
    pub tokens: Vec<usize>,
    pub timing: Timing,
}

/// Transcribe one spectrogram using the specified projection backend.
pub fn transcribe_with_backend<B: LinearBackend + ?Sized>(
    pack: &RnntPack,
    backend: &mut B,
    feats: &[f32],
    prompt_id: Option<usize>,
) -> Result<RnntOutput> {
    let start = Instant::now();
    let input_frames = pack.dims.validate_features(feats)?;
    let prompt_id = pack.dims.prompt_id(prompt_id)?;
    let mut forward = Forward { pack, backend, timing: Timing::default() };
    let frames = subsampled(input_frames);
    let encoded = forward.encode(feats, input_frames, frames, prompt_id)?;
    let tokens = forward.decode(&encoded)?;
    forward.timing.wall = ms(start);
    Ok(RnntOutput { frames, tokens, timing: forward.timing })
}

struct Forward<'a, B: ?Sized> {
    pack: &'a RnntPack,
    backend: &'a mut B,
    timing: Timing,
}

impl<B: LinearBackend + ?Sized> Forward<'_, B> {
    fn project(&mut self, id: usize, x: &[f32]) -> Result<Vec<f32>> {
        let g = &self.pack.graphs[id];
        let rows = x.len() / g.k;
        let count = rows.checked_mul(g.n).ok_or_else(|| Error::invalid("RNN-T projection size overflow"))?;
        let mut out = vec![0.0; count];
        self.project_into(id, x, &mut out)?;
        Ok(out)
    }

    fn project_into(&mut self, id: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        let g = &self.pack.graphs[id];
        let p = &self.pack.projections[id];
        let rows = x.len() / g.k;
        debug_assert_eq!(rows * g.k, x.len());
        debug_assert_eq!(rows * g.n, out.len());
        self.backend.project(
            ProjectOp { graph_id: id, x, k: g.k, n: g.n, rows, in_scale: &p.scale },
            out,
            &mut self.timing,
        )?;
        for row in out.chunks_exact_mut(g.n) {
            add_residual(&mut row[..g.bias_len], &p.bias);
        }
        Ok(())
    }

    fn subsample(&mut self, feats: &[f32], mut frames: usize) -> Result<Vec<f32>> {
        let pack = self.pack;
        let mut bins = pack.dims.mel_bins;
        let c = pack.dims.sub_channels;
        let mut x = stride_conv2d(feats, frames, bins, 1, &pack.subsampling[0]);
        relu(&mut x);
        frames = stride2(frames);
        bins = stride2(bins);
        for j in 0..2 {
            let y = stride_conv2d(&x, frames, bins, c, &pack.subsampling[j + 1]);
            x = self.project(j, &y)?;
            relu(&mut x);
            frames = stride2(frames);
            bins = stride2(bins);
        }

        // The pointwise Conv2d graphs take (time, frequency) rows of channels.
        // The reference flattens (channel, frequency) into each subsampling.linear row.
        let mut flat = vec![0.0; x.len()];
        for (src, dst) in x.chunks_exact(c * bins).zip(flat.chunks_exact_mut(c * bins)) {
            for f in 0..bins {
                for ch in 0..c {
                    dst[ch * bins + f] = src[f * c + ch];
                }
            }
        }
        self.project(2, &flat)
    }

    fn feed_forward(&mut self, id: usize, norm: &Norm, hidden: &mut [f32]) -> Result<()> {
        let mut ff = self.project(id, &norm.apply(hidden))?;
        silu(&mut ff);
        let out = self.project(id + 1, &ff)?;
        for (x, y) in hidden.iter_mut().zip(out) {
            *x += 0.5 * y;
        }
        Ok(())
    }

    fn encoder_layer(&mut self, li: usize, mut hidden: Vec<f32>, frames: usize) -> Result<Vec<f32>> {
        let dims = &self.pack.dims;
        let layer = &self.pack.layers[li];
        let id = dims.layer_graph(li);
        self.feed_forward(id, &layer.norm_ff1, &mut hidden)?;
        let qkv = self.project(id + QKV, &layer.norm_attn.apply(&hidden))?;
        let values = attention(dims, layer, &qkv, frames);
        add_residual(&mut hidden, &self.project(id + ATTN_OUT, &values)?);

        let gates = self.project(id + POINTWISE_IN, &layer.norm_conv.apply(&hidden))?;
        let mut glu = vec![0.0; hidden.len()];
        for (row, dst) in gates.chunks_exact(2 * dims.width).zip(glu.chunks_exact_mut(dims.width)) {
            let (x, gate) = row.split_at(dims.width);
            for ((y, &x), &g) in dst.iter_mut().zip(x).zip(gate) {
                *y = x * sigmoid(g);
            }
        }
        let convolved = causal_depthwise(&glu, &layer.depthwise, dims.conv_kernel);
        let mut conv = layer.norm_depthwise.apply(&convolved);
        silu(&mut conv);
        add_residual(&mut hidden, &self.project(id + POINTWISE_OUT, &conv)?);
        self.feed_forward(id + FF2, &layer.norm_ff2, &mut hidden)?;
        Ok(layer.norm_out.apply(&hidden))
    }

    fn encode(&mut self, feats: &[f32], input_frames: usize, frames: usize, prompt_id: usize) -> Result<Vec<f32>> {
        let dims = &self.pack.dims;
        let mut hidden = self.subsample(feats, input_frames)?;
        for li in 0..dims.layers {
            hidden = self.encoder_layer(li, hidden, frames)?;
        }
        let width = dims.width + dims.prompts;
        let mut prompted = vec![0.0; frames * width];
        for (src, dst) in hidden.chunks_exact(dims.width).zip(prompted.chunks_exact_mut(width)) {
            dst[..dims.width].copy_from_slice(src);
            dst[dims.width + prompt_id] = 1.0;
        }
        let id = dims.layer_graph(dims.layers);
        let mut prompt = self.project(id, &prompted)?;
        relu(&mut prompt);
        let fused = self.project(id + 1, &prompt)?;
        self.project(id + 2, &fused)
    }

    fn decode(&mut self, encoded: &[f32]) -> Result<Vec<usize>> {
        let dims = &self.pack.dims;
        let frames = encoded.len() / dims.decoder_width;
        // Generation's default max_length counts the decoder start token as part of the budget.
        let budget = frames * dims.max_symbols - 1;
        let mut tokens = Vec::new();
        if budget == 0 {
            return Ok(tokens);
        }
        let joint_id = self.pack.graphs.len() - 1;
        let mut joint = vec![0.0; dims.decoder_width];
        let mut logits = vec![0.0; dims.joint_width];
        let mut predictor = Predictor::new(dims);
        predictor.advance(&self.pack.predictor, dims.start);
        'encoder: for frame in encoded.chunks_exact(dims.decoder_width) {
            for _ in 0..dims.max_symbols {
                for ((y, &enc), &dec) in joint.iter_mut().zip(frame).zip(&predictor.projected) {
                    *y = (enc + dec).max(0.0);
                }
                self.project_into(joint_id, &joint, &mut logits)?;
                let token = argmax(&logits[..dims.vocab])?;
                tokens.push(token);
                if tokens.len() == budget {
                    break 'encoder;
                }
                if token == dims.blank {
                    break;
                }
                predictor.advance(&self.pack.predictor, token);
            }
        }
        Ok(tokens)
    }
}

fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.0);
    }
}

fn silu(x: &mut [f32]) {
    for v in x {
        *v *= sigmoid(*v);
    }
}

fn stride_conv2d(x: &[f32], frames: usize, bins: usize, channels: usize, conv: &Conv) -> Vec<f32> {
    let out_channels = conv.bias.len();
    let out_bins = stride2(bins);
    let mut y = vec![0.0; stride2(frames) * out_bins * out_channels];
    for (r, dst) in y.chunks_exact_mut(out_channels).enumerate() {
        let (t, f) = (2 * (r / out_bins), 2 * (r % out_bins));
        dst.copy_from_slice(&conv.bias);
        for kt in 2usize.saturating_sub(t)..SUB_KERNEL {
            let src_t = t + kt - 2;
            if src_t >= frames {
                break;
            }
            for kf in 2usize.saturating_sub(f)..SUB_KERNEL {
                let src_f = f + kf - 2;
                if src_f >= bins {
                    break;
                }
                let at = (src_t * bins + src_f) * channels;
                let weight = (kt * SUB_KERNEL + kf) * out_channels;
                let weights = &conv.weights[weight..weight + out_channels];
                if channels == 1 {
                    let sample = x[at];
                    for (dst, &w) in dst.iter_mut().zip(weights) {
                        *dst += w * sample;
                    }
                } else {
                    for ((dst, &w), &sample) in dst.iter_mut().zip(weights).zip(&x[at..at + channels]) {
                        *dst += w * sample;
                    }
                }
            }
        }
    }
    y
}

fn causal_depthwise(x: &[f32], conv: &Conv, kernel: usize) -> Vec<f32> {
    let width = conv.bias.len();
    let mut out = vec![0.0; x.len()];
    for (t, row) in out.chunks_exact_mut(width).enumerate() {
        let first = (kernel - 1).saturating_sub(t);
        for (c, v) in row.iter_mut().enumerate() {
            let mut sum = conv.bias[c];
            for j in first..kernel {
                sum += conv.weights[c * kernel + j] * x[(t + j + 1 - kernel) * width + c];
            }
            *v = sum;
        }
    }
    out
}

fn attention(dims: &RnntDims, layer: &EncoderLayer, qkv: &[f32], frames: usize) -> Vec<f32> {
    let d = dims.width;
    let head = d / dims.heads;
    let scale = (head as f32).sqrt().recip();
    let size = dims.chunk_size();
    let mut out = vec![0.0; frames * d];
    let mut q_u = vec![0.0; head];
    let mut q_v = vec![0.0; head];
    let mut scores = Vec::new();
    for (t, dst) in out.chunks_exact_mut(d).enumerate() {
        // Queries can see their entire chunk and a whole number of previous chunks.
        let chunk = t / size;
        let begin = chunk.saturating_sub(dims.left_chunks()) * size;
        let end = ((chunk + 1) * size).min(frames);
        for (h, (q, dst)) in
            qkv[t * 3 * d..t * 3 * d + d].chunks_exact(head).zip(dst.chunks_exact_mut(head)).enumerate()
        {
            let offset = h * head;
            for (j, &q) in q.iter().enumerate() {
                q_u[j] = q + layer.bias_u[offset + j];
                q_v[j] = q + layer.bias_v[offset + j];
            }
            scores.clear();
            for k in begin..end {
                let k_at = (k * 3 + 1) * d + offset;
                // Offline relative shift selects position t - k. The table begins at -lookahead.
                let r_at = (t + dims.lookahead - k) * d + offset;
                let content = dot(&q_u, &qkv[k_at..k_at + head]);
                let position = dot(&q_v, &layer.relative_keys[r_at..r_at + head]);
                scores.push(content * scale + position * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut denom = 0.0;
            for s in &mut scores {
                *s = (*s - max).exp();
                denom += *s;
            }
            for (k, &s) in (begin..end).zip(&scores) {
                let v_at = (k * 3 + 2) * d + offset;
                let p = s / denom;
                for (y, &v) in dst.iter_mut().zip(&qkv[v_at..v_at + head]) {
                    *y += p * v;
                }
            }
        }
    }
    out
}

struct LstmState {
    hidden: Vec<f32>,
    cell: Vec<f32>,
}

struct Predictor {
    state: Vec<LstmState>,
    gates: Vec<f32>,
    projected: Vec<f32>,
}

impl Predictor {
    fn new(dims: &RnntDims) -> Self {
        let h = dims.decoder_width;
        Self {
            state: (0..dims.decoder_layers).map(|_| LstmState { hidden: vec![0.0; h], cell: vec![0.0; h] }).collect(),
            gates: vec![0.0; 4 * h],
            projected: vec![0.0; h],
        }
    }

    fn advance(&mut self, weights: &PredictorWeights, token: usize) {
        let h = self.projected.len();
        let mut x = &weights.embedding[token * h..(token + 1) * h];
        for (state, w) in self.state.iter_mut().zip(&weights.layers) {
            for (i, gate) in self.gates.iter_mut().enumerate() {
                let range = i * h..(i + 1) * h;
                let from_x = dot(x, &w.input[range.clone()]) + w.input_bias[i];
                let from_h = dot(&state.hidden, &w.recurrent[range]) + w.recurrent_bias[i];
                *gate = from_x + from_h;
            }
            // PyTorch gate order is input, forget, candidate, output.
            for j in 0..h {
                let i = sigmoid(self.gates[j]);
                let f = sigmoid(self.gates[h + j]);
                let g = self.gates[2 * h + j].tanh();
                let o = sigmoid(self.gates[3 * h + j]);
                state.cell[j] = f * state.cell[j] + i * g;
                state.hidden[j] = o * state.cell[j].tanh();
            }
            x = &state.hidden;
        }
        for ((y, w), &b) in self.projected.iter_mut().zip(weights.projection.chunks_exact(h)).zip(&weights.bias) {
            *y = dot(x, w) + b;
        }
    }
}

fn argmax(logits: &[f32]) -> Result<usize> {
    let mut best = 0;
    let mut max = f32::NEG_INFINITY;
    for (i, &logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            return Err(Error::runtime("non-finite RNN-T logit"));
        }
        if logit > max {
            best = i;
            max = logit;
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_dxnn::write_dxnn;
    use serde_json::Value;
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicU32, Ordering};

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/rnnt-tiny.bin");
    const PACK_FILES: [&str; 6] =
        ["dims.txt", "subsampling.f32", "layers.f32", "predictor.f32", "biases.f32", "scales.f32"];

    struct TempPack(PathBuf);

    impl TempPack {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let next = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("dx-rnnt-{}-{next}", std::process::id()));
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempPack {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    // Length-prefixed little-endian buffers. Each trace stores one mel input, its
    // generated IDs without the start, and selected module outputs and projection inputs.
    struct Fixture(&'static [u8]);

    struct Trace {
        features: Vec<f32>,
        tokens: Vec<usize>,
        subsampled: Vec<f32>,
        blocks: Vec<Vec<f32>>,
        inputs: BTreeMap<usize, Vec<f32>>,
        projected: Vec<f32>,
        joint_inputs: Vec<Vec<f32>>,
    }

    impl Fixture {
        fn load() -> (Self, TempPack, RnntPack) {
            let mut reader = Self(FIXTURE);
            let dir = TempPack::new();
            for file in PACK_FILES {
                std::fs::write(dir.0.join(file), reader.take()).unwrap();
            }
            let pack = RnntPack::load(&dir.0).unwrap();
            (reader, dir, pack)
        }

        fn take(&mut self) -> &'static [u8] {
            let (size, rest) = self.0.split_first_chunk::<4>().unwrap();
            let (bytes, tail) = rest.split_at(u32::from_le_bytes(*size) as usize);
            self.0 = tail;
            bytes
        }

        fn f32s(&mut self) -> Vec<f32> {
            self.take().as_chunks::<4>().0.iter().map(|&x| f32::from_le_bytes(x)).collect()
        }

        fn trace(&mut self, dims: &RnntDims) -> Trace {
            let features = self.f32s();
            let tokens = self.take().iter().copied().map(usize::from).collect();
            let subsampled = self.f32s();
            let blocks = (0..dims.layers).map(|_| self.f32s()).collect();
            let prompt = dims.layer_graph(dims.layers);
            let inputs = BTreeMap::from([
                (0, self.f32s()),
                (1, self.f32s()),
                (dims.layer_graph(0) + ATTN_OUT, self.f32s()),
                (dims.layer_graph(0) + POINTWISE_OUT, self.f32s()),
                (dims.layer_graph(1) + ATTN_OUT, self.f32s()),
                (dims.layer_graph(1) + POINTWISE_OUT, self.f32s()),
                (prompt + 1, self.f32s()),
                (prompt + 2, self.f32s()),
            ]);
            let projected = self.f32s();
            let joint_inputs = (0..6).map(|_| self.f32s()).collect();
            Trace { features, tokens, subsampled, blocks, inputs, projected, joint_inputs }
        }
    }

    fn close(label: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "{label} length");
        for (i, (&x, &y)) in actual.iter().zip(expected).enumerate() {
            assert!((x - y).abs() <= 1e-4, "{label}[{i}] = {x}, expected {y}");
        }
    }

    struct Fp32Backend<'a> {
        pack: &'a RnntPack,
        weights: &'a [Vec<f32>],
        inputs: BTreeMap<usize, Vec<f32>>,
        joint_inputs: Vec<Vec<f32>>,
        joint_calls: usize,
    }

    impl<'a> Fp32Backend<'a> {
        fn new(pack: &'a RnntPack, weights: &'a [Vec<f32>]) -> Self {
            Self { pack, weights, inputs: BTreeMap::new(), joint_inputs: Vec::new(), joint_calls: 0 }
        }
    }

    impl LinearBackend for Fp32Backend<'_> {
        fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], _: &mut Timing) -> Result<()> {
            let ProjectOp { graph_id: id, x, k, n, rows, .. } = op;
            assert_eq!(x.len(), rows * k);
            assert_eq!(out.len(), rows * n);
            let graph = &self.pack.graphs[id];
            if let Some(expected) = self.inputs.get(&id) {
                close(&graph.name, x, expected);
            }
            if graph.name == "joint" {
                assert_eq!(rows, 1);
                if let Some(expected) = self.joint_inputs.get(self.joint_calls) {
                    close("joint input", x, expected);
                }
                self.joint_calls += 1;
            }
            let weight = &self.weights[id];
            assert_eq!(weight.len(), graph.bias_len * k);
            for (src, dst) in x.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
                for (y, w) in dst.iter_mut().zip(weight.chunks_exact(k)) {
                    *y = dot(src, w);
                }
                dst[graph.bias_len..].fill(0.0);
            }
            Ok(())
        }
    }

    #[test]
    fn fp32_traces_match_encoder_and_generate() {
        let (mut fixture, _dir, mut pack) = Fixture::load();
        let dims = pack.dims();
        let weights: Vec<_> = pack.graphs.iter().map(|_| fixture.f32s()).collect();
        let features = [(61, 9), (233, 30)].map(|(input_frames, frames)| {
            let Trace { features, tokens, subsampled, blocks, inputs, projected, joint_inputs } = fixture.trace(dims);
            let mut backend = Fp32Backend { inputs, joint_inputs, ..Fp32Backend::new(&pack, &weights) };
            let mut forward = Forward { pack: &pack, backend: &mut backend, timing: Timing::default() };
            let mut hidden = forward.subsample(&features, input_frames).unwrap();
            close("subsampling", &hidden, &subsampled);
            for (i, want) in blocks.iter().enumerate() {
                hidden = forward.encoder_layer(i, hidden, frames).unwrap();
                close("encoder block", &hidden, want);
            }
            close(
                "encoder projection",
                &forward.encode(&features, input_frames, frames, dims.default_prompt).unwrap(),
                &projected,
            );
            let result = transcribe_with_backend(&pack, &mut backend, &features, None).unwrap();
            assert_eq!(result.frames, frames);
            assert_eq!(result.tokens, tokens);
            // Each frame reaches the non-blank cap until the default length limit stops generation.
            assert_eq!(result.tokens.len(), 10 * frames - 1);
            assert!(!result.tokens.contains(&dims.blank));
            features
        });
        assert!(fixture.0.is_empty());

        // Each record in blank_refs.json order holds a one-byte length followed by the emitted IDs.
        let mut refs: &[u8] = include_bytes!("../tests/fixtures/rnnt-tiny-blank.bin");
        assert_eq!(pack.dims.blank, 39);
        for bias in [6.0, 8.0, 10.0] {
            pack.projections.last_mut().unwrap().bias[39] = bias;
            for (trace, features) in ['a', 'b'].into_iter().zip(&features) {
                for prompt in [101, 7] {
                    let (&len, ids) = refs.split_first().unwrap();
                    let (ids, rest) = ids.split_at(usize::from(len));
                    refs = rest;
                    let expected: Vec<_> = ids.iter().copied().map(usize::from).collect();
                    let mut backend = Fp32Backend::new(&pack, &weights);
                    let result = transcribe_with_backend(&pack, &mut backend, features, Some(prompt)).unwrap();
                    assert_eq!(result.tokens, expected, "{trace}|bias={bias:.1}|prompt={prompt}");
                }
            }
        }
        assert!(refs.is_empty());
    }

    #[test]
    fn trimmed_features_match_masked_generate() {
        let (mut fixture, _dir, mut pack) = Fixture::load();
        let weights: Vec<_> = pack.graphs.iter().map(|_| fixture.f32s()).collect();
        fixture.trace(pack.dims()); // Skip trace_a.
        let trace_b = fixture.trace(pack.dims());
        let refs: Value = serde_json::from_str(include_str!("../tests/fixtures/rnnt-tiny-masked.json")).unwrap();
        pack.projections.last_mut().unwrap().bias[pack.dims.blank] = refs["blank_bias"].as_f64().unwrap() as f32;
        let prompt = Some(refs["prompt"].as_u64().unwrap() as usize);
        let mut backend = Fp32Backend::new(&pack, &weights);

        for case in refs["cases"].as_object().unwrap().values() {
            let frames = case["valid_frames"].as_u64().unwrap() as usize;
            let ids = |key: &str| {
                case[key].as_array().unwrap().iter().map(|id| id.as_u64().unwrap() as usize).collect::<Vec<_>>()
            };
            let features = &trace_b.features[..frames * pack.dims.mel_bins];
            let trimmed = transcribe_with_backend(&pack, &mut backend, features, prompt).unwrap();
            assert_eq!(trimmed.tokens, ids("ids"), "{frames} valid mel frames");

            let mut untrimmed = features.to_vec();
            untrimmed.resize(untrimmed.len() + pack.dims.mel_bins, 0.0);
            let untrimmed = transcribe_with_backend(&pack, &mut backend, &untrimmed, prompt).unwrap();
            assert_eq!(untrimmed.tokens, ids("ids_if_not_cut"), "{frames} valid mel frames plus padding");
            assert_ne!(trimmed.tokens, untrimmed.tokens, "{frames} valid mel frames must require trimming");
        }
    }

    #[test]
    fn rejects_empty_or_partial_mel_frames() {
        let (mut fixture, _dir, pack) = Fixture::load();
        let weights: Vec<_> = pack.graphs.iter().map(|_| fixture.f32s()).collect();
        let mut backend = Fp32Backend::new(&pack, &weights);
        let mels = pack.dims.mel_bins;
        assert!(transcribe_with_backend(&pack, &mut backend, &[], None).is_err());
        assert!(transcribe_with_backend(&pack, &mut backend, &vec![0.0; mels - 1], None).is_err());
        assert!(transcribe_with_backend(&pack, &mut backend, &vec![f32::NAN; mels], None).is_err());
        assert!(transcribe_with_backend(&pack, &mut backend, &vec![0.0; mels], Some(pack.dims.prompts)).is_err());
        assert_eq!(backend.joint_calls, 0);
        assert_eq!(transcribe_with_backend(&pack, &mut backend, &vec![0.0; mels], None).unwrap().frames, 1);
    }

    #[test]
    fn rejects_malformed_dims() {
        let (_, dir, _) = Fixture::load();
        let path = dir.0.join("dims.txt");
        let valid = std::fs::read_to_string(&path).unwrap();
        for (index, bad) in [(0, "wrong-version"), (4, "0"), (4, "3"), (11, "4294967295"), (21, "39")] {
            let mut tokens: Vec<_> = valid.split_whitespace().collect();
            tokens[index] = bad;
            std::fs::write(&path, tokens.join(" ")).unwrap();
            assert!(RnntPack::load(&dir.0).is_err(), "field {index}={bad}");
        }
        std::fs::write(&path, "rnnt-v1 1 32").unwrap();
        assert!(RnntPack::load(&dir.0).is_err());
        std::fs::write(&path, format!("{valid} 9")).unwrap();
        assert!(RnntPack::load(&dir.0).is_err());
    }

    #[test]
    fn fp32_encoder_matches_hf_with_window_57() {
        let (mut fixture, _dir, mut pack) = Fixture::load();
        let weights: Vec<_> = pack.graphs.iter().map(|_| fixture.f32s()).collect();
        fixture.trace(pack.dims()); // Skip trace_a.
        let trace_b = fixture.trace(pack.dims());
        let mel_frames = 521;
        let features: Vec<_> = trace_b.features.into_iter().cycle().take(mel_frames * pack.dims.mel_bins).collect();
        let frames = subsampled(mel_frames);
        assert_eq!(frames, 66);

        // Hugging Face's FP32 encoder with SDPA, using trace_b repeated to 521 mel frames.
        // The first two buffers extend the relative-key tables from offsets 12 through 59.
        let mut reference = Fixture(include_bytes!("../tests/fixtures/rnnt-tiny-window57.bin"));
        pack.dims.sliding_window = 57;
        for layer in &mut pack.layers {
            layer.relative_keys.extend(reference.f32s());
            assert_eq!(layer.relative_keys.len(), pack.dims.relative_rows() * pack.dims.width);
        }

        let mut backend = Fp32Backend::new(&pack, &weights);
        let mut forward = Forward { pack: &pack, backend: &mut backend, timing: Timing::default() };
        let mut hidden = forward.subsample(&features, mel_frames).unwrap();
        for layer in 0..pack.dims.layers {
            hidden = forward.encoder_layer(layer, hidden, frames).unwrap();
        }
        close("window 57 encoder output", &hidden, &reference.f32s());
        assert!(reference.0.is_empty());
    }

    #[test]
    fn dry_run_rejects_unpadded_joint_graph() {
        let (_, dir, pack) = Fixture::load();
        let paths = Graph::paths(&pack.graphs, &dir.0);
        for (graph, path) in pack.graphs.iter().zip(&paths) {
            write_dxnn(path, graph.rows, graph.k, graph.n, &[11; 32], 960);
        }
        assert_eq!(pack.plan_check(&dir.0).unwrap().0, pack.graphs.len());
        let joint = paths.last().unwrap();
        write_dxnn(joint, 1, pack.dims.decoder_width, pack.dims.vocab, &[11; 32], 960);
        let error = pack.plan_check(&dir.0).unwrap_err().to_string();
        assert!(error.contains("unexpected I/O in joint.dxnn"), "{error}");
    }

    fn set_row_grid(path: &Path, inv: f32, off: f32) {
        let model = dxnn::inspect(path).unwrap();
        let mut bytes = std::fs::read(path).unwrap();
        let start = model.rmap.offset as usize + 68;
        bytes[start..start + 4].copy_from_slice(&inv.to_le_bytes());
        bytes[start + 4..start + 8].copy_from_slice(&off.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    fn write_row_graphs(pack: &RnntPack, dir: &Path) -> Vec<PathBuf> {
        let paths = Graph::paths(&pack.graphs, dir);
        for (graph, path) in pack.graphs.iter().zip(&paths) {
            write_dxnn(path, graph.rows, graph.k, graph.n, &[11; 32], 960);
            set_row_grid(path, 127.0, 0.0);
        }
        paths
    }

    #[test]
    fn two_planes_require_a_compatible_grid_in_plan_and_simulator() {
        let (_, dir, mut pack) = Fixture::load();
        let paths = write_row_graphs(&pack, &dir.0);
        set_row_grid(paths.last().unwrap(), 134.2, -0.502);
        let enc_proj = &paths[paths.len() - 2];
        let sim = dir.0.join("sim");
        std::fs::write(&sim, b"").unwrap();
        let check = |pack: &RnntPack| {
            [pack.plan_check(&dir.0).map(|_| ()), pack.sim_backend(&sim, &dir.0, &dir.0.join("sim-work")).map(|_| ())]
        };

        pack.set_activation_planes(2).unwrap();
        for off in [0.0, -0.001_937_866_2, 0.002, -0.002] {
            set_row_grid(enc_proj, 127.0, off);
            for result in check(&pack) {
                result.unwrap();
            }
        }
        for (inv, off) in [(127.498, -0.502), (134.2, -0.502), (127.0, 0.0021), (127.00001, 0.0)] {
            set_row_grid(enc_proj, inv, off);
            pack.set_activation_planes(2).unwrap();
            for result in check(&pack) {
                let error = result.unwrap_err().to_string();
                assert!(error.contains("enc_proj.dxnn"), "{error}");
                assert!(error.contains(&format!("inv={inv} off={off}")), "{error}");
                assert!(error.contains("--planes 1"), "{error}");
            }
            pack.set_activation_planes(1).unwrap();
            for result in check(&pack) {
                result.unwrap();
            }
        }
    }

    #[test]
    fn simulator_uses_two_planes_for_encoder_and_one_padded_row_for_joint() {
        use std::os::unix::fs::PermissionsExt;

        let (_, dir, mut pack) = Fixture::load();
        pack.set_activation_planes(2).unwrap();
        write_row_graphs(&pack, &dir.0);
        let sim = dir.0.join("sim");
        let raw_output = dir.0.join("raw-output");
        std::fs::write(
            &sim,
            "#!/bin/sh\ncase \"$4\" in\n  */joint.dxnn) cp \"${0%/*}/raw-output\" \"$6\";;\n  *) cat \"$5\" >> \"${0%/*}/encoder-inputs\" && cp \"$5\" \"$6\";;\nesac\n",
        )
        .unwrap();
        std::fs::set_permissions(&sim, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut backend = pack.sim_backend(&sim, &dir.0, &dir.0.join("sim-work")).unwrap();
        let id = pack.graphs.len() - 1;
        let mut forward = Forward { pack: &pack, backend: &mut backend, timing: Timing::default() };

        // sub_pw0 is square, so the mock can copy the normalized input to its output.
        let g = &pack.graphs[0];
        let x: Vec<_> = (1..=g.k).map(|i| i as f32).collect();
        forward.project(0, &x).unwrap();
        assert_eq!(forward.backend.calls(), 2);
        let inputs = std::fs::read(dir.0.join("encoder-inputs")).unwrap();
        let plane_bytes = g.k * g.rows * 4;
        assert_eq!(inputs.len(), 2 * plane_bytes);
        for channel in inputs.chunks_exact(g.rows * 4) {
            assert!(channel[4..].iter().all(|&b| b == 0));
        }

        let x = vec![0.0; pack.dims.decoder_width];

        std::fs::write(&raw_output, vec![0u8; pack.dims.joint_width * 4]).unwrap();
        let logits = forward.project(id, &x).unwrap();
        assert_eq!(&logits[..pack.dims.vocab], &pack.projections[id].bias);
        assert_eq!(forward.backend.calls(), 3);
        std::fs::write(&raw_output, vec![0u8; pack.dims.vocab * 4]).unwrap();
        let error = forward.project(id, &x).unwrap_err().to_string();
        assert!(error.contains("joint.dxnn wrote"), "{error}");
    }

    #[test]
    fn blank_reuses_prediction_and_joint_padding_cannot_win() {
        let (_, _, mut pack) = Fixture::load();
        let joint_id = pack.graphs.len() - 1;
        let dims = &pack.dims;
        let emissions = [dims.blank, 3, dims.blank, dims.blank];
        pack.projections[joint_id].bias.fill(0.0);

        struct Joint<'a> {
            vocab: usize,
            width: usize,
            next: std::slice::Iter<'a, usize>,
            seen: Vec<Vec<f32>>,
        }

        impl LinearBackend for Joint<'_> {
            fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], _: &mut Timing) -> Result<()> {
                self.seen.push(op.x.to_vec());
                assert_eq!((op.rows, op.n, out.len()), (1, self.width, self.width));
                out[..self.vocab].fill(-2.0);
                out[*self.next.next().unwrap()] = -1.0;
                out[self.vocab..].fill(100.0);
                Ok(())
            }
        }

        let mut backend = Joint { vocab: dims.vocab, width: dims.joint_width, next: emissions.iter(), seen: vec![] };
        let mut forward = Forward { pack: &pack, backend: &mut backend, timing: Timing::default() };
        let enc = vec![10.0; 3 * dims.decoder_width];
        let actual = forward.decode(&enc).unwrap();
        assert_eq!(actual, emissions);
        assert_eq!(backend.seen[0], backend.seen[1]);
        assert_ne!(backend.seen[1], backend.seen[2]);
        assert_eq!(backend.seen[2], backend.seen[3]);
    }
}
