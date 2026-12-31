// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Hybrid Conformer CTC speech encoder (`GraniteSpeech5ForCTC`) on DX-M1.
//!
//! The NPU runs all 133 linear projections (input projection, both feed-forward modules,
//! QKV and output projections, the two pointwise convolutions, the CTC head and the
//! self-conditioning projection) as batched `S`-frame INT8 graphs in one resident
//! [`dx_rt::Session`]. The host runs the light ops: LayerNorm, SiLU and GLU, Shaw block-local
//! self-attention (`context_size = 128`), the folded-BatchNorm depthwise convolution (`k = 7`,
//! stride 2 on the subsampling layers), the subsampling average, the mid-layer softmax and the
//! greedy CTC collapse.
//!
//! [`SimBackend`] runs the same projections through `dxcc-sim` instead of the device, so the
//! whole host path can be checked against a reference without opening `/dev/dxrt0`.

use crate::kernels::scaled_absmax;
use crate::pack::{floats, invalid, positive, words};
pub use crate::prefill::ProjectionTiming;
use crate::prefill::{PrefillTiming, Rows, prefill_project, rounding_residual};
use crate::quant::{EncodeParallel, encode_vla_rows};
use crate::{Error, Result, Submission, Timing, add_residual, ms};
use dx_rt::{Session, SessionPlan, VlaRowInput};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const LN_EPS: f64 = 1e-5;
const DW_KERNEL: usize = 7;

/// Model geometry loaded from `pack/dims.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtcDims {
    pub layers: usize,
    pub d_model: usize,
    pub f_model: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub context_size: usize,
    pub max_pos: usize,
    pub vocab: usize,
    pub ctc_shard: usize,
    pub seq_len: usize,
    pub subsample_layers: Vec<usize>,
}

impl CtcDims {
    /// Fewest input frames a clip may have: each subsampling layer halves them and needs at least one.
    pub fn min_frames(&self) -> usize {
        u32::try_from(self.subsample_layers.len()).ok().and_then(|n| 1usize.checked_shl(n)).unwrap_or(usize::MAX)
    }

    pub fn load(pack: &Path) -> Result<Self> {
        let path = pack.join("dims.txt");
        let toks = words(&path)?;
        if toks.len() < 10 {
            return Err(invalid(&path));
        }
        let parse = |i: usize| -> Result<usize> { toks[i].parse().map_err(|_| invalid(&path)) };
        let layers = parse(0)?;
        let d_model = parse(1)?;
        let f_model = parse(2)?;
        let heads = parse(3)?;
        let head_dim = parse(4)?;
        let context_size = parse(5)?;
        let max_pos = parse(6)?;
        let vocab = parse(7)?;
        let ctc_shard = parse(8)?;
        let seq_len = parse(9)?;
        let mut subsample_layers = Vec::with_capacity(toks.len() - 10);
        for tok in &toks[10..] {
            let layer: usize = tok.parse().map_err(|_| invalid(&path))?;
            if layer >= layers || subsample_layers.contains(&layer) {
                return Err(invalid(&path));
            }
            subsample_layers.push(layer);
        }
        if layers == 0
            || !layers.is_multiple_of(2)
            || d_model == 0
            || f_model == 0
            || heads == 0
            || head_dim == 0
            // far above any model; the size arithmetic on these values stays in range
            || layers > 1 << 10
            || [d_model, f_model, heads, head_dim, max_pos, vocab, seq_len].into_iter().any(|v| v > 1 << 24)
            || heads.checked_mul(head_dim) != Some(d_model)
            || context_size == 0
            || vocab == 0
            || ctc_shard == 0
            || !vocab.is_multiple_of(ctc_shard)
            || seq_len == 0
            || max_pos + 1 < context_size
            || subsample_layers.len() > 16
        {
            return Err(invalid(&path));
        }
        Ok(Self {
            layers,
            d_model,
            f_model,
            heads,
            head_dim,
            context_size,
            max_pos,
            vocab,
            ctc_shard,
            seq_len,
            subsample_layers,
        })
    }

    pub fn ctc_shards(&self) -> usize {
        self.vocab / self.ctc_shard
    }

    pub fn feat_dim(&self) -> usize {
        320
    }
}

#[derive(Clone, Debug)]
struct LayerAux {
    n_ff1_w: Vec<f32>,
    n_ff1_b: Vec<f32>,
    b_ff1_1: Vec<f32>,
    b_ff1_2: Vec<f32>,
    n_sa_w: Vec<f32>,
    n_sa_b: Vec<f32>,
    rel_pos_emb: Vec<f32>, // (2*max_pos + 1) * head_dim
    b_o: Vec<f32>,
    n_cv_w: Vec<f32>,
    n_cv_b: Vec<f32>,
    b_pw1: Vec<f32>,
    dw_w: Vec<f32>, // (2*d_model) * 7
    dw_b: Vec<f32>, // 2*d_model
    b_pw2: Vec<f32>,
    n_ff2_w: Vec<f32>,
    n_ff2_b: Vec<f32>,
    b_ff2_1: Vec<f32>,
    b_ff2_2: Vec<f32>,
    n_out_w: Vec<f32>,
    n_out_b: Vec<f32>,
}

/// Host-side biases, norms, folded depthwise convs, and per-graph input scales.
#[derive(Clone, Debug)]
pub struct CtcPack {
    pub dims: CtcDims,
    b_in: Vec<f32>,
    b_out: Vec<f32>,
    b_mid: Vec<f32>,
    layers: Vec<LayerAux>,
    in_scales: Vec<Vec<f32>>,
}

impl CtcPack {
    pub fn load(pack: &Path) -> Result<Self> {
        let dims = CtcDims::load(pack)?;
        let d = dims.d_model;
        let f = dims.f_model;
        let v = dims.vocab;
        let hd = dims.head_dim;
        let rel_rows = 2 * dims.max_pos + 1;

        let io_path = pack.join("io_aux.f32");
        let io_all = floats(&io_path, d + v + d)?;
        let b_in = io_all[..d].to_vec();
        let b_out = io_all[d..d + v].to_vec();
        let b_mid = io_all[d + v..].to_vec();

        let per_layer = d * 14 + f * 2 + rel_rows * hd + (4 * d) + (2 * d) * DW_KERNEL + (2 * d);
        let lay_path = pack.join("layers.f32");
        let lay_all = floats(&lay_path, dims.layers * per_layer)?;
        let mut layers = Vec::with_capacity(dims.layers);
        let mut off = 0;
        let mut take = |n: usize| -> Vec<f32> {
            let s = lay_all[off..off + n].to_vec();
            off += n;
            s
        };
        for _ in 0..dims.layers {
            let n_ff1_w = take(d);
            let n_ff1_b = take(d);
            let b_ff1_1 = take(f);
            let b_ff1_2 = take(d);
            let n_sa_w = take(d);
            let n_sa_b = take(d);
            let rel_pos_emb = take(rel_rows * hd);
            let b_o = take(d);
            let n_cv_w = take(d);
            let n_cv_b = take(d);
            let b_pw1 = take(4 * d);
            let dw_w = take(2 * d * DW_KERNEL);
            let dw_b = take(2 * d);
            let b_pw2 = take(d);
            let n_ff2_w = take(d);
            let n_ff2_b = take(d);
            let b_ff2_1 = take(f);
            let b_ff2_2 = take(d);
            let n_out_w = take(d);
            let n_out_b = take(d);
            layers.push(LayerAux {
                n_ff1_w,
                n_ff1_b,
                b_ff1_1,
                b_ff1_2,
                n_sa_w,
                n_sa_b,
                rel_pos_emb,
                b_o,
                n_cv_w,
                n_cv_b,
                b_pw1,
                dw_w,
                dw_b,
                b_pw2,
                n_ff2_w,
                n_ff2_b,
                b_ff2_1,
                b_ff2_2,
                n_out_w,
                n_out_b,
            });
        }
        debug_assert_eq!(off, lay_all.len());

        // Scale widths in exact graph order:
        // 0: input_linear (320)
        // 1 + li*8 + {0..7}: ff1_1(d), ff1_2(f), qkv(d), o(d), pw1(d), pw2(2d), ff2_1(d), ff2_2(f)
        // ctc_out (d) [repeated/shared for each ctc_outXX shard]
        // out_mid_h0.. (ctc_shard each)
        let mut widths = Vec::with_capacity(1 + dims.layers * 8 + dims.ctc_shards() * 2);
        widths.push(dims.feat_dim());
        for _ in 0..dims.layers {
            widths.extend_from_slice(&[d, f, d, d, d, 2 * d, d, f]);
        }
        for _ in 0..dims.ctc_shards() {
            widths.push(d);
        }
        for _ in 0..dims.ctc_shards() {
            widths.push(dims.ctc_shard);
        }
        let total_scales: usize = widths.iter().sum();
        let sc_all = positive(&pack.join("scales.f32"), total_scales)?;
        let mut in_scales = Vec::with_capacity(widths.len());
        let mut so = 0;
        for w in widths {
            in_scales.push(sc_all[so..so + w].to_vec());
            so += w;
        }
        Ok(Self { dims, b_in, b_out, b_mid, layers, in_scales })
    }

    pub fn graph_paths(&self, graphs: &Path) -> Vec<PathBuf> {
        let mut paths = Vec::with_capacity(self.in_scales.len());
        paths.push(graphs.join("input_linear.dxnn"));
        for li in 0..self.dims.layers {
            for suf in ["ff1_1", "ff1_2", "qkv", "o", "pw1", "pw2", "ff2_1", "ff2_2"] {
                paths.push(graphs.join(format!("l{li:02}_{suf}.dxnn")));
            }
        }
        for s in 0..self.dims.ctc_shards() {
            paths.push(graphs.join(format!("ctc_out{s:02}.dxnn")));
        }
        for s in 0..self.dims.ctc_shards() {
            paths.push(graphs.join(format!("out_mid_h{s}.dxnn")));
        }
        paths
    }
}

/// Shape and input slice for one batched linear projection.
#[derive(Clone, Copy, Debug)]
pub struct ProjectOp<'a> {
    pub graph_id: usize,
    pub x: &'a [f32],
    pub k: usize,
    pub n: usize,
    pub rows: usize,
    pub in_scale: &'a [f32],
}

/// Batched linear backend for hybrid encoders.
pub trait LinearBackend {
    fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut Timing) -> Result<()>;

    fn project_profiled(&mut self, op: ProjectOp<'_>, out: &mut [f32], _: &mut ProjectionTiming) -> Result<()> {
        self.project(op, out, &mut Timing::default())
    }
}

#[derive(Debug, Default)]
struct ResidualPlane {
    /// Number of graphs, starting at graph ID zero, that use the second plane.
    graphs: usize,
    input: Vec<f32>,
    output: Vec<f32>,
}

impl ResidualPlane {
    fn project(
        &mut self,
        op: ProjectOp<'_>,
        out: &mut [f32],
        gain: &mut [f32],
        mut run_plane: impl FnMut(ProjectOp<'_>, &mut [f32], &mut [f32]) -> Result<()>,
    ) -> Result<()> {
        run_plane(op, out, gain)?;
        if op.graph_id < self.graphs {
            self.input.resize(op.rows * op.k, 0.0);
            self.output.resize(op.rows * op.n, 0.0);
            for ((row, residual), &g) in op.x.chunks_exact(op.k).zip(self.input.chunks_exact_mut(op.k)).zip(&*gain) {
                rounding_residual(row, op.in_scale, g, residual);
            }
            run_plane(ProjectOp { x: &self.input, ..op }, &mut self.output, gain)?;
            add_residual(&mut out[..op.rows * op.n], &self.output);
        }
        Ok(())
    }
}

pub(crate) struct SessionBackend {
    session: Session,
    graph_rows: Vec<usize>,
    gain: Vec<f32>,
    /// Per graph: the input scales followed by `n` unit output scales, the layout
    /// [`prefill_project`] takes.
    scales: Vec<Vec<f32>>,
    residual: ResidualPlane,
}

impl SessionBackend {
    pub(crate) fn new(session: Session, graph_rows: Vec<usize>, residual_graphs: usize) -> Self {
        let gain = vec![1.0; graph_rows.iter().copied().max().unwrap_or(0)];
        let scales = vec![Vec::new(); graph_rows.len()];
        let residual = ResidualPlane { graphs: residual_graphs, ..ResidualPlane::default() };
        Self { session, graph_rows, gain, scales, residual }
    }
}

impl LinearBackend for SessionBackend {
    fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut Timing) -> Result<()> {
        let ProjectOp { graph_id, x, k, n, rows, in_scale } = op;
        let scales = &mut self.scales[graph_id];
        if scales.len() != k + n {
            scales.clear();
            scales.extend_from_slice(in_scale);
            scales.resize(k + n, 1.0);
        }
        let seq = self.graph_rows[graph_id];
        let mut row = 0;
        while row < rows {
            let count = (rows - row).min(seq);
            self.residual.project(
                ProjectOp { x: &x[row * k..], rows: count, ..op },
                &mut out[row * n..],
                &mut self.gain[..seq],
                |op, out, gain| {
                    let io = Rows { x: op.x, xs: k, k, y: out, ys: n, n };
                    prefill_project(
                        &mut self.session,
                        None,
                        graph_id,
                        None,
                        None,
                        None,
                        scales,
                        gain,
                        io,
                        count,
                        timing,
                    )
                },
            )?;
            row += count;
        }
        Ok(())
    }
}

/// Runs every projection through `dxcc-sim run` (no device). Rows are scaled and normalised
/// exactly as on the device ([`prefill_project`]): each row is multiplied by the graph's input
/// scales, divided by its own gain `max |x * s|`, and the output is multiplied back by the gain.
/// The simulator takes logical NCHW frames, so each `S`-row chunk is written channel-major.
#[derive(Debug)]
pub struct SimBackend {
    sim: PathBuf,
    graphs: Vec<PathBuf>,
    graph_rows: Vec<usize>,
    work: PathBuf,
    calls: usize,
    residual: ResidualPlane,
    padded_outputs: Option<Vec<Vec<f32>>>,
    /// Row encoder of each graph with an INT8 input; empty when all inputs are FP32.
    encodings: Vec<Option<VlaRowInput>>,
}

impl SimBackend {
    pub fn new(sim: &Path, graphs: Vec<PathBuf>, seq_len: usize, work: &Path) -> Result<Self> {
        let graph_rows = vec![seq_len; graphs.len()];
        Self::with_graph_rows(sim, graphs, graph_rows, 0, work)
    }

    pub(crate) fn with_graph_rows(
        sim: &Path,
        graphs: Vec<PathBuf>,
        graph_rows: Vec<usize>,
        residual_graphs: usize,
        work: &Path,
    ) -> Result<Self> {
        if !sim.is_file() {
            return Err(Error::invalid(format!("no dxcc-sim at {}", sim.display())));
        }
        std::fs::create_dir_all(work).map_err(|e| Error::system(&work.display().to_string(), &e))?;
        let residual = ResidualPlane { graphs: residual_graphs, ..ResidualPlane::default() };
        Ok(Self {
            sim: sim.to_path_buf(),
            graphs,
            graph_rows,
            work: work.to_path_buf(),
            calls: 0,
            residual,
            padded_outputs: None,
            encodings: Vec::new(),
        })
    }

    /// Apply per-channel output scales and discard the padding to 64 channels.
    pub(crate) fn with_padded_outputs(mut self, output_scales: Vec<Vec<f32>>) -> Self {
        self.padded_outputs = Some(output_scales);
        self
    }

    /// Give INT8 input graphs the bytes that the device path sends, from the same encoder.
    pub(crate) fn with_encodings(mut self, encodings: Vec<Option<VlaRowInput>>) -> Self {
        self.encodings = encodings;
        self
    }

    /// Number of `dxcc-sim run` calls so far.
    pub fn calls(&self) -> usize {
        self.calls
    }

    fn project_timed<T: PrefillTiming>(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut T) -> Result<()> {
        let id = op.graph_id;
        let graph = self.graphs.get(id).ok_or_else(|| Error::invalid(format!("no graph {id}")))?;
        let seq = self.graph_rows[id];
        let out_scale = self.padded_outputs.as_ref().map(|scales| &scales[id]);
        let encoding = self.encodings.get(id).and_then(Option::as_ref);
        let mut gain = vec![1.0f32; op.rows];
        self.residual.project(op, out, &mut gain, |op, out, gain| {
            let ProjectOp { x, k, n, rows, in_scale, .. } = op;
            let output_channels = if out_scale.is_some() { n.next_multiple_of(64) } else { n };
            let chunks = rows.div_ceil(seq);
            let start = Instant::now();
            let (inp, outp) = (self.work.join("in.bin"), self.work.join("out.bin"));
            let write =
                |bytes: &[u8]| std::fs::write(&inp, bytes).map_err(|e| Error::system(&inp.display().to_string(), &e));
            let finite = |g: f32| {
                if T::SPLIT_IO && !g.is_finite() {
                    return Err(Error::invalid(format!("non-finite scaled input in {}", graph.display())));
                }
                Ok(())
            };
            if let Some(encoding) = encoding {
                let frame = encoding.planes() * k.next_multiple_of(64) * seq;
                let mut frames = vec![0u8; chunks * frame];
                let mut band = Vec::new();
                for ((x, gain), frame) in
                    x[..rows * k].chunks(seq * k).zip(gain.chunks_mut(seq)).zip(frames.chunks_exact_mut(frame))
                {
                    let (live, scale, pool) = (gain.len(), Some(in_scale), EncodeParallel::Pool(None));
                    encode_vla_rows(encoding, x, k, k, live, seq, scale, false, gain, &mut band, frame, pool);
                    gain.iter().try_for_each(|&g| finite(g))?;
                }
                write(&frames)?;
            } else {
                let mut frames = vec![0.0f32; chunks * k * seq];
                for (r, g) in gain.iter_mut().enumerate() {
                    let src = &x[r * k..(r + 1) * k];
                    *g = scaled_absmax(src, in_scale);
                    finite(*g)?;
                    let inv = 1.0 / *g;
                    let (c, i) = (r / seq, r % seq);
                    for (j, (&v, &s)) in src.iter().zip(in_scale).enumerate() {
                        frames[(c * k + j) * seq + i] = (v * s) * inv;
                    }
                }
                write(bytemuck::cast_slice(&frames))?;
            }
            let removed = std::fs::remove_file(&outp);
            if out_scale.is_some()
                && let Err(e) = removed
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(Error::system(&outp.display().to_string(), &e));
            }
            let call_start = T::SPLIT_IO.then(Instant::now);
            let status = Command::new(&self.sim)
                .arg("run")
                .arg("--frames")
                .arg(chunks.to_string())
                .args(encoding.map_or(&[][..], |_| &["--input-order", "blocked"]))
                .arg(graph)
                .arg(&inp)
                .arg(&outp)
                .output()
                .map_err(|e| Error::system(&self.sim.display().to_string(), &e))?;
            let call = call_start.map_or(Duration::ZERO, |at| at.elapsed());
            if !status.status.success() {
                return Err(Error::runtime(format!(
                    "dxcc-sim {} failed: {}",
                    graph.display(),
                    String::from_utf8_lossy(&status.stderr).trim()
                )));
            }
            let count = chunks * output_channels * seq;
            let raw = if out_scale.is_some() {
                floats(&outp, count).map_err(|e| Error::runtime(format!("dxcc-sim {}: {e}", graph.display())))?
            } else {
                let bytes = std::fs::read(&outp).map_err(|e| Error::system(&outp.display().to_string(), &e))?;
                if bytes.len() != count * 4 {
                    return Err(Error::runtime(format!(
                        "dxcc-sim {} wrote {} bytes, expected {}",
                        graph.display(),
                        bytes.len(),
                        count * 4
                    )));
                }
                bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
            };
            for (r, &g) in gain.iter().enumerate() {
                let (c, i) = (r / seq, r % seq);
                for (j, d) in out[r * n..(r + 1) * n].iter_mut().enumerate() {
                    let restore = out_scale.map_or(g, |s| s[j] * g);
                    *d = raw[(c * output_channels + j) * seq + i] * restore;
                }
            }
            self.calls += 1;
            let wall = start.elapsed();
            let io = if T::SPLIT_IO { wall - call } else { Duration::ZERO };
            timing.record(wall, io, Duration::ZERO, Duration::ZERO);
            Ok(())
        })
    }
}

impl LinearBackend for SimBackend {
    fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut Timing) -> Result<()> {
        self.project_timed(op, out, timing)
    }

    fn project_profiled(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut ProjectionTiming) -> Result<()> {
        self.project_timed(op, out, timing)
    }
}

/// Resident DX-M1 Conformer CTC encoder.
pub struct CtcEncoder {
    pack: CtcPack,
    backend: SessionBackend,
}

impl std::fmt::Debug for CtcEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CtcEncoder").field("dims", &self.pack.dims).finish_non_exhaustive()
    }
}

impl CtcEncoder {
    pub fn open(pack_dir: &Path, graphs_dir: &Path, submission: Submission, spin_us: u32) -> Result<Self> {
        let pack = CtcPack::load(pack_dir)?;
        let paths = pack.graph_paths(graphs_dir);
        if let Some(missing) = paths.iter().find(|p| !p.is_file()) {
            return Err(Error::invalid(format!("missing CTC graph {}", missing.display())));
        }
        let session = SessionPlan::open(&paths)?.load(submission, spin_us)?;
        let backend = SessionBackend::new(session, vec![pack.dims.seq_len; paths.len()], 0);
        Ok(Self { pack, backend })
    }

    /// Validate the pack files and plan all graphs without opening `/dev/dxrt0`.
    pub fn plan_check(pack_dir: &Path, graphs_dir: &Path) -> Result<(usize, u64, u64)> {
        let pack = CtcPack::load(pack_dir)?;
        let paths = pack.graph_paths(graphs_dir);
        if let Some(missing) = paths.iter().find(|p| !p.is_file()) {
            return Err(Error::invalid(format!("missing CTC graph {}", missing.display())));
        }
        let mem = SessionPlan::open(&paths)?.memory();
        Ok((paths.len(), mem.graph_bytes, mem.device_bytes()))
    }

    pub fn dims(&self) -> &CtcDims {
        &self.pack.dims
    }

    /// Run one utterance (`feats` length = `frames * 320`), returning `(out_frames, logits_f32, timing)`.
    pub fn encode(&mut self, feats: &[f32]) -> Result<(usize, Vec<f32>, Timing)> {
        encode_with_backend(&self.pack, &mut self.backend, feats)
    }
}

fn add_bias_rows(buf: &mut [f32], bias: &[f32], rows: usize) {
    let n = bias.len();
    for r in 0..rows {
        let row = &mut buf[r * n..(r + 1) * n];
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
}

pub(crate) fn layernorm_rows(x: &[f32], w: &[f32], b: &[f32], rows: usize, out: &mut [f32]) {
    let d = w.len();
    for r in 0..rows {
        let src = &x[r * d..(r + 1) * d];
        let dst = &mut out[r * d..(r + 1) * d];
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
        let var = src
            .iter()
            .map(|&v| {
                let diff = f64::from(v) - mean;
                diff * diff
            })
            .sum::<f64>()
            / d as f64;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        for i in 0..d {
            dst[i] = ((f64::from(src[i]) - mean) * inv * f64::from(w[i]) + f64::from(b[i])) as f32;
        }
    }
}

fn silu_in_place(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        let x = f64::from(*v).clamp(-60.0, 60.0);
        *v = (x / (1.0 + (-x).exp())) as f32;
    }
}

fn glu_rows(src: &[f32], rows: usize, half: usize, out: &mut [f32]) {
    let full = half * 2;
    for r in 0..rows {
        let row = &src[r * full..(r + 1) * full];
        let dst = &mut out[r * half..(r + 1) * half];
        for i in 0..half {
            let b = f64::from(row[half + i]).clamp(-60.0, 60.0);
            dst[i] = (f64::from(row[i]) / (1.0 + (-b).exp())) as f32;
        }
    }
}

fn depthwise_conv1d_silu(x: &[f32], rows: usize, ch: usize, w: &[f32], b: &[f32], stride: usize) -> (usize, Vec<f32>) {
    if rows == 0 {
        return (0, Vec::new());
    }
    let pad = (DW_KERNEL - 1) / 2;
    let out_rows = (rows + 2 * pad - DW_KERNEL) / stride + 1;
    let mut out = vec![0.0f32; out_rows * ch];
    for t in 0..out_rows {
        let base_in = (t * stride) as isize - pad as isize;
        let dst = &mut out[t * ch..(t + 1) * ch];
        for c in 0..ch {
            let mut acc = f64::from(b[c]);
            let wc = &w[c * DW_KERNEL..(c + 1) * DW_KERNEL];
            for (k, &wk) in wc.iter().enumerate() {
                let src_t = base_in + k as isize;
                if src_t >= 0 && (src_t as usize) < rows {
                    acc += f64::from(x[(src_t as usize) * ch + c]) * f64::from(wk);
                }
            }
            let clamped = acc.clamp(-60.0, 60.0);
            dst[c] = (clamped / (1.0 + (-clamped).exp())) as f32;
        }
    }
    (out_rows, out)
}

fn softmax_rows(logits: &[f32], rows: usize, cols: usize, probs: &mut [f32]) {
    for r in 0..rows {
        let src = &logits[r * cols..(r + 1) * cols];
        let dst = &mut probs[r * cols..(r + 1) * cols];
        let mx = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mx64 = f64::from(mx);
        let mut sum = 0.0f64;
        for (d, &v) in dst.iter_mut().zip(src) {
            let e = (f64::from(v) - mx64).exp();
            *d = e as f32;
            sum += e;
        }
        let inv = (1.0 / sum) as f32;
        for d in dst.iter_mut() {
            *d *= inv;
        }
    }
}

/// Collapse CTC argmax logits (blank id = 0) into token IDs.
pub fn ctc_greedy_collapse(logits: &[f32], rows: usize, vocab: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev: Option<usize> = None;
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if prev != Some(best_i) && best_i != 0 {
            out.push(best_i);
        }
        prev = Some(best_i);
    }
    out
}

/// Run the full Conformer CTC forward pass against any [`LinearBackend`].
pub fn encode_with_backend<B: LinearBackend>(
    pack: &CtcPack,
    backend: &mut B,
    feats: &[f32],
) -> Result<(usize, Vec<f32>, Timing)> {
    let start_wall = Instant::now();
    let mut timing = Timing::default();
    let dims = &pack.dims;
    let feat_d = dims.feat_dim();
    if feats.is_empty() || !feats.len().is_multiple_of(feat_d) {
        return Err(Error::invalid("CTC feature float count must be a positive multiple of 320"));
    }
    let mut t = feats.len() / feat_d;
    let min_frames = dims.min_frames();
    if t < min_frames {
        return Err(Error::invalid(format!("CTC input has {t} frames; at least {min_frames} are needed")));
    }
    let d = dims.d_model;
    let f = dims.f_model;
    let h_cnt = dims.heads;
    let hd = dims.head_dim;
    let ctx = dims.context_size;
    let scale = 1.0 / (hd as f64).sqrt();
    let ctc_base = 1 + dims.layers * 8;
    let mid_base = ctc_base + dims.ctc_shards();

    let mut hidden = vec![0.0f32; t * d];
    backend.project(
        ProjectOp { graph_id: 0, x: feats, k: feat_d, n: d, rows: t, in_scale: &pack.in_scales[0] },
        &mut hidden,
        &mut timing,
    )?;
    add_bias_rows(&mut hidden, &pack.b_in, t);

    let mut norm_buf = Vec::new();
    let mut ff_mid = Vec::new();
    let mut ff_out = Vec::new();
    let mut pw1_buf = Vec::new();
    let mut glu_buf = Vec::new();
    let mut cv_out = Vec::new();
    let mut ctc_shard_buf = Vec::new();
    let mut acc = vec![0.0f64; hd];

    for (li, lay) in pack.layers.iter().enumerate() {
        let g0 = 1 + li * 8;

        // 1. FF1 (0.5x residual)
        norm_buf.resize(t * d, 0.0);
        layernorm_rows(&hidden, &lay.n_ff1_w, &lay.n_ff1_b, t, &mut norm_buf);
        ff_mid.resize(t * f, 0.0);
        backend.project(
            ProjectOp { graph_id: g0, x: &norm_buf, k: d, n: f, rows: t, in_scale: &pack.in_scales[g0] },
            &mut ff_mid,
            &mut timing,
        )?;
        add_bias_rows(&mut ff_mid, &lay.b_ff1_1, t);
        silu_in_place(&mut ff_mid);
        ff_out.resize(t * d, 0.0);
        backend.project(
            ProjectOp { graph_id: g0 + 1, x: &ff_mid, k: f, n: d, rows: t, in_scale: &pack.in_scales[g0 + 1] },
            &mut ff_out,
            &mut timing,
        )?;
        add_bias_rows(&mut ff_out, &lay.b_ff1_2, t);
        for (h, &v) in hidden.iter_mut().zip(&ff_out) {
            *h += 0.5 * v;
        }

        // 2. Block-local Shaw relative self-attention (blocks of context_size = 128)
        let pad_n = (ctx - (t % ctx)) % ctx;
        let tp = t + pad_n;
        let nb = tp / ctx;
        let mut xs = vec![0.0f32; tp * d];
        layernorm_rows(&hidden, &lay.n_sa_w, &lay.n_sa_b, t, &mut xs[..t * d]);
        let mut qkv = vec![0.0f32; tp * (3 * d)];
        backend.project(
            ProjectOp { graph_id: g0 + 2, x: &xs, k: d, n: 3 * d, rows: tp, in_scale: &pack.in_scales[g0 + 2] },
            &mut qkv,
            &mut timing,
        )?;

        let mut att_ctx = vec![0.0f32; t * d];
        let mut scores = vec![0.0f64; ctx];
        for b in 0..nb {
            let b_off = b * ctx;
            let valid_k = if b + 1 == nb { ctx - pad_n } else { ctx };
            let valid_q = valid_k;
            for head in 0..h_cnt {
                for qi in 0..valid_q {
                    let q_row = b_off + qi;
                    let q_slice = &qkv[q_row * 3 * d + head * hd..q_row * 3 * d + (head + 1) * hd];
                    let mut max_s = f64::NEG_INFINITY;
                    for (ki, score_slot) in scores.iter_mut().enumerate().take(valid_k) {
                        let k_row = b_off + ki;
                        let k_slice = &qkv[k_row * 3 * d + d + head * hd..k_row * 3 * d + d + (head + 1) * hd];
                        let dist =
                            (qi as isize - ki as isize).clamp(-(ctx as isize), ctx as isize) + dims.max_pos as isize;
                        let r_off = (dist as usize) * hd;
                        let r_slice = &lay.rel_pos_emb[r_off..r_off + hd];
                        let mut dot = 0.0f64;
                        for j in 0..hd {
                            dot += f64::from(q_slice[j]) * (f64::from(k_slice[j]) + f64::from(r_slice[j]));
                        }
                        let s = dot * scale;
                        *score_slot = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f64;
                    for s in &mut scores[..valid_k] {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    let inv = 1.0 / sum;
                    let dst = &mut att_ctx[q_row * d + head * hd..q_row * d + (head + 1) * hd];
                    acc.fill(0.0);
                    for (ki, &score_w) in scores.iter().enumerate().take(valid_k) {
                        let p = score_w * inv;
                        let v_row = b_off + ki;
                        let v_slice = &qkv[v_row * 3 * d + 2 * d + head * hd..v_row * 3 * d + 2 * d + (head + 1) * hd];
                        for j in 0..hd {
                            acc[j] += p * f64::from(v_slice[j]);
                        }
                    }
                    for j in 0..hd {
                        dst[j] = acc[j] as f32;
                    }
                }
            }
        }
        ff_out.resize(t * d, 0.0);
        backend.project(
            ProjectOp { graph_id: g0 + 3, x: &att_ctx, k: d, n: d, rows: t, in_scale: &pack.in_scales[g0 + 3] },
            &mut ff_out,
            &mut timing,
        )?;
        add_bias_rows(&mut ff_out, &lay.b_o, t);
        for (h, &v) in hidden.iter_mut().zip(&ff_out) {
            *h += v;
        }

        // 3. Convolution module (stride=2 subsampling on subsample_layers)
        let is_sub = dims.subsample_layers.contains(&li);
        norm_buf.resize(t * d, 0.0);
        layernorm_rows(&hidden, &lay.n_cv_w, &lay.n_cv_b, t, &mut norm_buf);
        pw1_buf.resize(t * (4 * d), 0.0);
        backend.project(
            ProjectOp { graph_id: g0 + 4, x: &norm_buf, k: d, n: 4 * d, rows: t, in_scale: &pack.in_scales[g0 + 4] },
            &mut pw1_buf,
            &mut timing,
        )?;
        add_bias_rows(&mut pw1_buf, &lay.b_pw1, t);
        glu_buf.resize(t * (2 * d), 0.0);
        glu_rows(&pw1_buf, t, 2 * d, &mut glu_buf);
        let (t_dw, dw_out) =
            depthwise_conv1d_silu(&glu_buf, t, 2 * d, &lay.dw_w, &lay.dw_b, if is_sub { 2 } else { 1 });
        cv_out.resize(t_dw * d, 0.0);
        backend.project(
            ProjectOp { graph_id: g0 + 5, x: &dw_out, k: 2 * d, n: d, rows: t_dw, in_scale: &pack.in_scales[g0 + 5] },
            &mut cv_out,
            &mut timing,
        )?;
        add_bias_rows(&mut cv_out, &lay.b_pw2, t_dw);
        if is_sub {
            let t_half = t / 2;
            if t_half == 0 {
                return Err(Error::invalid("CTC input too short for subsampling layers"));
            }
            let mut next_h = vec![0.0f32; t_half * d];
            for r in 0..t_half {
                for c in 0..d {
                    let pooled = 0.5 * (hidden[2 * r * d + c] + hidden[(2 * r + 1) * d + c]);
                    next_h[r * d + c] = pooled + cv_out[r * d + c];
                }
            }
            hidden = next_h;
            t = t_half;
        } else {
            for (h, &v) in hidden.iter_mut().zip(&cv_out) {
                *h += v;
            }
        }

        // 4. FF2 (0.5x residual) + norm_out
        norm_buf.resize(t * d, 0.0);
        layernorm_rows(&hidden, &lay.n_ff2_w, &lay.n_ff2_b, t, &mut norm_buf);
        ff_mid.resize(t * f, 0.0);
        backend.project(
            ProjectOp { graph_id: g0 + 6, x: &norm_buf, k: d, n: f, rows: t, in_scale: &pack.in_scales[g0 + 6] },
            &mut ff_mid,
            &mut timing,
        )?;
        add_bias_rows(&mut ff_mid, &lay.b_ff2_1, t);
        silu_in_place(&mut ff_mid);
        ff_out.resize(t * d, 0.0);
        backend.project(
            ProjectOp { graph_id: g0 + 7, x: &ff_mid, k: f, n: d, rows: t, in_scale: &pack.in_scales[g0 + 7] },
            &mut ff_out,
            &mut timing,
        )?;
        add_bias_rows(&mut ff_out, &lay.b_ff2_2, t);
        for (h, &v) in hidden.iter_mut().zip(&ff_out) {
            *h += 0.5 * v;
        }
        norm_buf.resize(t * d, 0.0);
        layernorm_rows(&hidden, &lay.n_out_w, &lay.n_out_b, t, &mut norm_buf);
        std::mem::swap(&mut hidden, &mut norm_buf);

        // 5. Self-conditioned mid-layer CTC injection after layers / 2
        if li + 1 == dims.layers / 2 {
            let mut mid_logits = vec![0.0f32; t * dims.vocab];
            run_ctc_head(pack, backend, ctc_base, &hidden, t, &mut ctc_shard_buf, &mut mid_logits, &mut timing)?;
            let mut probs = vec![0.0f32; t * dims.vocab];
            softmax_rows(&mid_logits, t, dims.vocab, &mut probs);
            let sh = dims.ctc_shard;
            let mut part_in = vec![0.0f32; t * sh];
            let mut part_out = vec![0.0f32; t * d];
            for s in 0..dims.ctc_shards() {
                for r in 0..t {
                    part_in[r * sh..(r + 1) * sh]
                        .copy_from_slice(&probs[r * dims.vocab + s * sh..r * dims.vocab + (s + 1) * sh]);
                }
                backend.project(
                    ProjectOp {
                        graph_id: mid_base + s,
                        x: &part_in,
                        k: sh,
                        n: d,
                        rows: t,
                        in_scale: &pack.in_scales[mid_base + s],
                    },
                    &mut part_out,
                    &mut timing,
                )?;
                for (h, &v) in hidden.iter_mut().zip(&part_out) {
                    *h += v;
                }
            }
            add_bias_rows(&mut hidden, &pack.b_mid, t);
        }
    }

    let mut logits = vec![0.0f32; t * dims.vocab];
    run_ctc_head(pack, backend, ctc_base, &hidden, t, &mut ctc_shard_buf, &mut logits, &mut timing)?;
    timing.wall = ms(start_wall);
    Ok((t, logits, timing))
}

#[allow(clippy::too_many_arguments)]
fn run_ctc_head<B: LinearBackend>(
    pack: &CtcPack,
    backend: &mut B,
    ctc_base: usize,
    hidden: &[f32],
    t: usize,
    shard_buf: &mut Vec<f32>,
    logits: &mut [f32],
    timing: &mut Timing,
) -> Result<()> {
    let d = pack.dims.d_model;
    let v = pack.dims.vocab;
    let sh = pack.dims.ctc_shard;
    shard_buf.resize(t * sh, 0.0);
    for s in 0..pack.dims.ctc_shards() {
        backend.project(
            ProjectOp {
                graph_id: ctc_base + s,
                x: hidden,
                k: d,
                n: sh,
                rows: t,
                in_scale: &pack.in_scales[ctc_base + s],
            },
            shard_buf,
            timing,
        )?;
        for r in 0..t {
            logits[r * v + s * sh..r * v + (s + 1) * sh].copy_from_slice(&shard_buf[r * sh..(r + 1) * sh]);
        }
    }
    add_bias_rows(logits, &pack.b_out, t);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ZeroMockBackend;
    impl LinearBackend for ZeroMockBackend {
        fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], _timing: &mut Timing) -> Result<()> {
            let ProjectOp { x, k, n, rows, .. } = op;
            assert_eq!(x.len(), rows * k);
            assert_eq!(out.len(), rows * n);
            for r in 0..rows {
                for j in 0..n {
                    out[r * n + j] = x[r * k + (j % k)] * 0.01;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn residual_plane_reduces_int8_projection_error() {
        const K: usize = 4;
        const N: usize = 2;
        let x = [[0.31, -1.71, 0.02, 2.4], [0.08, 0.31, -0.17, 0.14], [0.0; K]];
        let scale = [1.0, 0.5, 2.0, 0.75];
        let weights = [[0.35, -0.65, 0.25, 0.125], [-0.6, 0.55, 0.5, -0.45]];
        let op = ProjectOp { graph_id: 0, x: x.as_flattened(), k: K, n: N, rows: x.len(), in_scale: &scale };
        let mut calls = 0;
        let mut quantized = |op: ProjectOp<'_>, out: &mut [f32], gain: &mut [f32]| {
            let input = op.x.as_chunks::<K>().0;
            let output = out.as_chunks_mut::<N>().0;
            for ((src, dst), row_gain) in input.iter().zip(output).zip(&mut gain[..op.rows]) {
                let g = scaled_absmax(src, op.in_scale);
                *row_gain = g;
                let inv = 1.0 / g;
                let q: [f32; K] = std::array::from_fn(|j| ((src[j] * op.in_scale[j]) * inv * 127.0).round_ties_even());
                for (d, w) in dst.iter_mut().zip(&weights) {
                    *d = w.iter().zip(q).map(|(&w, q)| w * (q / 127.0)).sum::<f32>() * g;
                }
            }
            calls += 1;
            Ok(())
        };

        // The output has room for the graph padding after the three live rows.
        let mut gain = [1.0; 4];
        let mut legacy = [0.0; 4 * N];
        quantized(op, &mut legacy, &mut gain).unwrap();
        let mut residual = ResidualPlane::default();
        let mut one = [0.0; 4 * N];
        residual.project(op, &mut one, &mut gain, &mut quantized).unwrap();
        assert_eq!(one.map(f32::to_bits), legacy.map(f32::to_bits));

        residual.graphs = 1;
        let mut two = [0.0; 4 * N];
        residual.project(op, &mut two, &mut gain, &mut quantized).unwrap();
        assert_eq!(calls, 4);
        assert_eq!(&two[2 * N..], &[0.0; 2 * N]);

        let max_error = |out: &[f32]| {
            let mut error = 0.0f32;
            for (src, dst) in x.iter().zip(out.as_chunks::<N>().0) {
                for (d, w) in dst.iter().zip(&weights) {
                    let fp32: f32 = src.iter().zip(scale).zip(w).map(|((&v, s), &w)| (v * s) * w).sum();
                    error = error.max((d - fp32).abs());
                }
            }
            error
        };
        let (one_error, two_error) = (max_error(&one), max_error(&two));
        assert!(one_error > 1e-3 && two_error < one_error * 0.05, "one plane: {one_error}, two planes: {two_error}");
    }

    #[cfg(unix)]
    #[test]
    fn sim_backend_writes_channel_major_frames_and_undoes_the_gain() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("dx_ctc_sim_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // An identity "simulator": `run --frames N GRAPH IN OUT` copies IN to OUT.
        let sim = dir.join("fake-sim");
        std::fs::write(&sim, "#!/bin/sh\ncp \"$5\" \"$6\"\n").unwrap();
        std::fs::set_permissions(&sim, std::fs::Permissions::from_mode(0o755)).unwrap();
        let graph = dir.join("g.dxnn");
        std::fs::write(&graph, b"").unwrap();
        let mut b = SimBackend::new(&sim, vec![graph], 4, &dir.join("work")).unwrap();
        let (rows, k) = (5, 3);
        let x: Vec<f32> = (0..rows * k).map(|i| (i as f32 - 7.0) * 0.37).collect();
        let s = [1.0f32, 2.0, 0.5];
        let mut out = vec![0.0f32; rows * k];
        let op = ProjectOp { graph_id: 0, x: &x, k, n: k, rows, in_scale: &s };
        b.project(op, &mut out, &mut Timing::default()).unwrap();
        assert_eq!(b.calls(), 1);
        for r in 0..rows {
            for j in 0..k {
                let want = x[r * k + j] * s[j];
                assert!((out[r * k + j] - want).abs() <= 1e-6 * want.abs().max(1.0), "row {r} col {j}");
            }
        }
        // Padded rows of the last chunk stay zero in the frames the simulator sees.
        let frames = std::fs::read(dir.join("work/in.bin")).unwrap();
        let f: Vec<f32> = frames.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        assert_eq!(f.len(), 2 * k * 4);
        for j in 0..k {
            for i in 1..4 {
                assert_eq!(f[(k + j) * 4 + i], 0.0);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ctc_greedy_collapse_skips_blanks_and_repeats() {
        let vocab = 5;
        let mut logits = vec![-10.0f32; 7 * vocab];
        let seq = [0, 2, 2, 0, 2, 3, 3];
        for (t, &id) in seq.iter().enumerate() {
            logits[t * vocab + id] = 5.0;
        }
        assert_eq!(ctc_greedy_collapse(&logits, 7, vocab), vec![2, 2, 3]);
    }

    #[test]
    fn subsampling_conformer_roundtrip_runs_cleanly() {
        let d = 8;
        let f = 16;
        let v = 8;
        let sh = 4;
        let dims = CtcDims {
            layers: 2,
            d_model: d,
            f_model: f,
            heads: 2,
            head_dim: 4,
            context_size: 4,
            max_pos: 8,
            vocab: v,
            ctc_shard: sh,
            seq_len: 4,
            subsample_layers: vec![0],
        };
        let rel_rows = 2 * dims.max_pos + 1;
        let mk_layer = || LayerAux {
            n_ff1_w: vec![1.0; d],
            n_ff1_b: vec![0.0; d],
            b_ff1_1: vec![0.0; f],
            b_ff1_2: vec![0.0; d],
            n_sa_w: vec![1.0; d],
            n_sa_b: vec![0.0; d],
            rel_pos_emb: vec![0.0; rel_rows * dims.head_dim],
            b_o: vec![0.0; d],
            n_cv_w: vec![1.0; d],
            n_cv_b: vec![0.0; d],
            b_pw1: vec![0.0; 4 * d],
            dw_w: vec![0.1; 2 * d * DW_KERNEL],
            dw_b: vec![0.0; 2 * d],
            b_pw2: vec![0.0; d],
            n_ff2_w: vec![1.0; d],
            n_ff2_b: vec![0.0; d],
            b_ff2_1: vec![0.0; f],
            b_ff2_2: vec![0.0; d],
            n_out_w: vec![1.0; d],
            n_out_b: vec![0.0; d],
        };
        let mut in_scales = vec![vec![1.0; 320]];
        for _ in 0..2 {
            for w in [d, f, d, d, d, 2 * d, d, f] {
                in_scales.push(vec![1.0; w]);
            }
        }
        in_scales.push(vec![1.0; d]);
        in_scales.push(vec![1.0; d]);
        in_scales.push(vec![1.0; sh]);
        in_scales.push(vec![1.0; sh]);
        let layers = vec![mk_layer(), mk_layer()];
        let pack = CtcPack { dims, b_in: vec![0.1; d], b_out: vec![0.2; v], b_mid: vec![0.0; d], layers, in_scales };
        let feats = vec![0.5f32; 6 * 320];
        let mut mock = ZeroMockBackend;
        let (out_t, logits, _timing) = encode_with_backend(&pack, &mut mock, &feats).unwrap();
        assert_eq!(out_t, 3);
        assert_eq!(logits.len(), 3 * v);
        assert!(logits.iter().all(|x| x.is_finite()));
        // One frame cannot survive a stride-2 subsampling layer.
        assert!(encode_with_backend(&pack, &mut mock, &vec![0.5f32; 320]).is_err());
        // Two of them need four frames, as in the released pack.
        let mut two = pack.clone();
        two.dims.subsample_layers = vec![0, 1];
        assert!(encode_with_backend(&two, &mut mock, &vec![0.5f32; 3 * 320]).is_err());
        assert_eq!(encode_with_backend(&two, &mut mock, &vec![0.5f32; 4 * 320]).unwrap().0, 1);

        // Also exercise CtcPack::load end-to-end from flat binary pack files.
        let dir = std::env::temp_dir().join(format!("dx_ctc_pack_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("dims.txt"), format!("2 {d} {f} 2 4 4 8 {v} {sh} 4 0\n")).unwrap();
        let write_f32 = |name: &str, vals: &[f32]| {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &x in vals {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            std::fs::write(dir.join(name), bytes).unwrap();
        };
        write_f32("io_aux.f32", &vec![0.0f32; d + v + d]);
        let per_layer = d * 14 + f * 2 + rel_rows * 4 + (4 * d) + (2 * d) * DW_KERNEL + (2 * d);
        write_f32("layers.f32", &vec![0.5f32; 2 * per_layer]);
        let total_scales: usize = pack.in_scales.iter().map(Vec::len).sum();
        write_f32("scales.f32", &vec![1.0f32; total_scales]);
        let loaded = CtcPack::load(&dir).unwrap();
        assert_eq!(loaded.dims, pack.dims);
        assert_eq!(loaded.layers.len(), 2);
        assert_eq!(loaded.graph_paths(&dir).len(), 1 + 2 * 8 + 2 * 2);
        // The position table must cover the attention block, and each subsampling layer must exist once.
        for (max_pos, sub, ok) in
            [(3, "0", true), (2, "0", false), (3, "0 1", true), (3, "0 0 1", false), (3, "2", false)]
        {
            std::fs::write(dir.join("dims.txt"), format!("2 {d} {f} 2 4 4 {max_pos} {v} {sh} 4 {sub}\n")).unwrap();
            assert_eq!(CtcDims::load(&dir).is_ok(), ok, "max_pos {max_pos}, subsampling {sub}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overflowing_dims_are_refused() {
        let p = crate::TestPack::new("speech-1");

        // 1. heads * head_dim overflows usize and wraps to d_model.
        let half_bits = usize::BITS / 2;
        let d_model = 1usize << half_bits;
        let heads = d_model + 1;
        let head_dim = d_model;
        p.write("dims.txt", format!("2 {d_model} 16 {heads} {head_dim} 4 8 8 4 4\n"));
        assert!(CtcDims::load(&p.0).is_err(), "expected CtcDims::load to reject overflowing heads * head_dim");

        // 2. max_pos + 1 overflows usize in CtcDims::load.
        p.write("dims.txt", format!("2 2 2 1 2 1 {} 2 2 1\n", usize::MAX));
        assert!(CtcDims::load(&p.0).is_err(), "expected CtcDims::load to reject max_pos == usize::MAX");

        // 3. 2 * max_pos + 1 overflows usize and wraps to 1 in CtcPack::load.
        let high_bit = 1usize << (usize::BITS - 1);
        p.write("dims.txt", format!("2 2 2 1 2 1 {high_bit} 2 2 1\n"));
        let write_f32 = |name: &str, count: usize, val: f32| {
            let mut bytes = Vec::with_capacity(count * 4);
            for _ in 0..count {
                bytes.extend_from_slice(&val.to_le_bytes());
            }
            p.write(name, bytes);
        };
        write_f32("io_aux.f32", 6, 0.0);
        write_f32("layers.f32", 2 * 74, 0.0);
        write_f32("scales.f32", 360, 1.0);
        assert!(CtcPack::load(&p.0).is_err(), "expected CtcPack::load to reject overflowing 2 * max_pos + 1");

        // 4. d_model + vocab + d_model overflows usize and wraps to 1 in CtcPack::load.
        let big_vocab = usize::MAX - 2;
        p.write("dims.txt", format!("2 2 2 1 2 1 1 {big_vocab} {big_vocab} 1\n"));
        write_f32("io_aux.f32", 1, 0.0);
        assert!(CtcPack::load(&p.0).is_err(), "expected CtcPack::load to reject overflowing d + v + d");
    }

    #[test]
    fn ctc_rejects_more_than_16_subsampling_layers_and_enforces_exact_min_frames() {
        let p = crate::TestPack::new("speech-subsampling");
        let sub: String = (0..18).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
        p.write("dims.txt", format!("18 8 16 2 4 4 8 8 4 4 {sub}\n"));
        assert!(CtcDims::load(&p.0).is_err(), "expected CtcDims::load to reject > 16 subsampling layers");

        let direct = CtcDims {
            layers: 18,
            d_model: 8,
            f_model: 16,
            heads: 2,
            head_dim: 4,
            context_size: 4,
            max_pos: 8,
            vocab: 8,
            ctc_shard: 4,
            seq_len: 4,
            subsample_layers: (0..18).collect(),
        };
        assert_eq!(direct.min_frames(), 1 << 18);
        assert_eq!(depthwise_conv1d_silu(&[], 0, 16, &vec![0.0; 16 * DW_KERNEL], &vec![0.0; 16], 2), (0, Vec::new()));
    }
}
