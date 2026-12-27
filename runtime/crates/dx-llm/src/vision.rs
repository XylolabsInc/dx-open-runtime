// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Gemma 4 vision encoder with DX-M1, simulator and CPU projection backends.

mod math;
mod pack;
#[cfg(test)]
mod tests;

use crate::ctc::{LinearBackend, ProjectOp, ProjectionTiming, SimBackend};
use crate::host_simd::{dot_bf16_fast, gelu_mul_in_place_fast};
use crate::multimodal::SoftTokens;
use crate::pack::Table16;
use crate::prefill::{PrefillSession, PrefillTiming, Rows, each_row, prefill_project, prefill_project_encoded};
use crate::{Error, Result, Submission, Timing, add_residual};
use dx_rt::{Model, Session, SessionPlan, VlaRowInput};
use math::{Attention, norm_in_place, norm_into, rotary, spatial_pool};
use pack::{Layout, PATCH_WIDTH, PIXEL_ROWS, Pack, check_size, read_f32};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::path::Path;
use std::time::{Duration, Instant};

/// One image's forward wall time, excluding model load and pixels/embeddings file I/O.
#[derive(Clone, Copy, Debug, Default)]
pub struct VisionTiming {
    pub wall: Duration,
    /// Firmware time, bounded by the measured call time.
    pub npu_fw: Duration,
    /// Submission, transfers and wait outside firmware time, or the simulator process.
    pub npu_rt: Duration,
    /// Key layout and query-key products.
    pub qk: Duration,
    /// FP32 normalization of the attention scores.
    pub softmax: Duration,
    /// Value layout and probability-value products.
    pub pv: Duration,
    /// All RMSNorm work, including per-head and pre-projection norms.
    pub norm: Duration,
    /// GELU and the gate/up product.
    pub act: Duration,
    /// Linear clipping, per-row gain, scaling and graph I/O layout or simulator files.
    pub pack: Duration,
    /// Spatial average and sqrt(width) scaling.
    pub pool: Duration,
    /// Pixel scaling, position additions, RoPE, residuals, CPU linears and bookkeeping.
    pub other: Duration,
    /// Device dispatches or simulator invocations. CPU projections leave this at zero.
    pub calls: usize,
}

impl VisionTiming {
    pub fn attention(&self) -> Duration {
        self.qk + self.softmax + self.pv
    }

    fn finish(&mut self, wall: Duration, graph: ProjectionTiming) -> Result<()> {
        self.wall = wall;
        self.npu_fw = graph.firmware;
        self.npu_rt = graph.runtime;
        self.pack += graph.pack;
        self.calls = graph.calls;
        let parts = self.npu_fw + self.npu_rt + self.attention() + self.norm + self.act + self.pack + self.pool;
        self.other = wall.checked_sub(parts).ok_or_else(|| Error::runtime("vision timing exceeds wall time"))?;
        Ok(())
    }
}

/// Loads the host tensors once and shares the worker pool across projections and host math.
#[derive(Debug)]
pub struct VisionEncoder {
    pack: Pack,
    pool: Option<ThreadPool>,
    attention_path: crate::paths::PathReceipt,
}

impl VisionEncoder {
    pub fn load(dir: &Path, model_config: Option<&Path>, threads: usize) -> Result<Self> {
        if threads == 0 {
            return Err(Error::invalid("vision needs at least one thread"));
        }
        let pack = Pack::load(dir, model_config)?;
        let attention_path =
            math::attention_path(dx_rt::PathSwitch::read(math::FAST_ATTN_ENV), crate::host_simd::simd_level(true));
        Ok(Self { pack, pool: crate::pool(threads)?, attention_path })
    }

    pub fn attention_path(&self) -> crate::paths::PathReceipt {
        self.attention_path
    }

    /// Read all processor rows, including padding, and validate the full file. The position tables of
    /// the pack fit one patch grid only, and the pixels do not show their grid, so `FILE.grid` beside
    /// `FILE.f32` must name it ("ROWS COLUMNS").
    pub fn read_pixels(&self, path: &Path) -> Result<Vec<f32>> {
        let d = &self.pack.dims;
        let grid_path = path.with_extension("grid");
        let grid = std::fs::read_to_string(&grid_path).map_err(|e| {
            Error::invalid(format!(
                "{}: {e}; make the pixel and grid files with tools/llm/export_gemma4_pixels.py",
                grid_path.display()
            ))
        })?;
        let sides: Vec<_> = grid.split_whitespace().map(str::parse::<usize>).collect();
        if sides != [Ok(d.grid_h), Ok(d.grid_w)] {
            return Err(Error::invalid(format!(
                "{}: the pack needs a grid of {} x {} patches; resize the picture with tools/llm/export_gemma4_pixels.py",
                grid_path.display(),
                d.grid_h,
                d.grid_w
            )));
        }
        let pixels = read_f32(path, PIXEL_ROWS * PATCH_WIDTH)?;
        self.check_padding(&pixels).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
        Ok(pixels)
    }

    fn check_padding(&self, pixels: &[f32]) -> Result<()> {
        let rows = self.pack.dims.patches;
        if pixels[rows * PATCH_WIDTH..].iter().any(|&v| v != 0.0) {
            return Err(Error::invalid(format!("more than {rows} patches; the picture does not fit the pack's grid")));
        }
        Ok(())
    }

    pub fn device_backend(
        &self,
        graphs: &Path,
        submission: Submission,
        spin_us: u32,
    ) -> Result<impl LinearBackend + '_> {
        let paths = self.pack.graph_paths(graphs)?;
        let checked = self.pack.check_models(&paths)?;
        let plan = SessionPlan::open(&paths)?;
        // the plan opens the files again: they must still be the ones that were checked
        if !same_files(&checked, plan.models(), &self.pack.check_models(&paths)?) {
            return Err(Error::invalid(format!("{}: graph files changed while loading", graphs.display())));
        }
        let session = plan.load(submission, spin_us)?;
        let encodings = checked.into_iter().map(|(_, encoding)| encoding).collect();
        Ok(DeviceBackend::new(session, &self.pack, self.pool.as_ref(), encodings))
    }

    pub fn sim_backend(&self, sim: &Path, graphs: &Path, work: &Path) -> Result<SimBackend> {
        let paths = self.pack.graph_paths(graphs)?;
        let encodings = self.pack.check_models(&paths)?.into_iter().map(|(_, encoding)| encoding).collect();
        let rows = self.pack.graphs.iter().map(|g| g.seq).collect();
        let scales = self.pack.graphs.iter().map(|g| self.pack.scales[g.scales.start + g.input..g.scales.end].to_vec());
        let sim = SimBackend::with_graph_rows(sim, paths, rows, 0, work)?;
        Ok(sim.with_padded_outputs(scales.collect()).with_encodings(encodings))
    }

    pub fn fp32_backend(&self, weights: &Path) -> Result<impl LinearBackend + '_> {
        check_size(weights, self.pack.weight_count, 2)?;
        let dense = Table16::open(weights, 1, self.pack.weight_count)?;
        if dense.all().iter().any(|&b| !crate::kernels::bf16(b).is_finite()) {
            return Err(Error::invalid(format!("{}: non-finite BF16 weight", weights.display())));
        }
        Ok(DenseBackend { dense, pack: &self.pack, pool: self.pool.as_ref() })
    }

    /// Encode one processor tensor `[2520][768]` into row-major language-model embeddings.
    pub fn encode_with_backend(
        &self,
        backend: &mut (impl LinearBackend + ?Sized),
        pixels: &[f32],
    ) -> Result<(SoftTokens, VisionTiming)> {
        let start = Instant::now();
        if pixels.len() != PIXEL_ROWS * PATCH_WIDTH || pixels.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("expected 2520 rows of 768 finite pixel values"));
        }
        self.check_padding(pixels)?;
        let pack = &self.pack;
        let d = &pack.dims;
        let pool = self.pool.as_ref();
        let (rows, width, q_width, kv_width, eps) = (d.patches, d.width, d.query_width(), pack.kv_width, d.eps);
        let (cos, sin) = (&pack.host[pack.cos.clone()], &pack.host[pack.sin.clone()]);
        let mut timing = VisionTiming::default();
        let mut project = Projector::new(backend, pack, pool);

        let pixels: Vec<f32> = pixels[..rows * PATCH_WIDTH].iter().map(|&x| 2.0 * (x - 0.5)).collect();
        let mut hidden = zeroed(rows, width)?;
        project.run(0, &pixels, &mut [&mut hidden], &mut timing.pack)?;
        add_residual(&mut hidden, &pack.host[pack.pos.clone()]);

        let mut norm = zeroed(rows, width)?;
        let mut q = zeroed(rows, q_width)?;
        let mut k = zeroed(rows, kv_width)?;
        let mut v = zeroed(rows, kv_width)?;
        let mut context = zeroed(rows, q_width)?;
        let mut gate = zeroed(rows, d.ffn)?;
        let mut up = zeroed(rows, d.ffn)?;
        let mut attn = Attention::with_fast(rows, d.heads, d.head_dim, kv_width, self.attention_path.mode == "fast")?;

        for (layer, weights) in pack.norms.iter().enumerate() {
            let [input, query, key, post_attn, pre_ffn, post_ffn] = weights.each_ref().map(|r| &pack.host[r.clone()]);
            let id = 1 + layer * pack.layout.layer_graphs();
            measure(&mut timing.norm, || norm_into(pool, &hidden, input, eps, &mut norm))?;
            let id = match pack.layout {
                Layout::Separate => {
                    project.run(id, &norm, &mut [&mut q], &mut timing.pack)?;
                    project.run(id + 1, &norm, &mut [&mut k], &mut timing.pack)?;
                    project.run(id + 2, &norm, &mut [&mut v], &mut timing.pack)?;
                    id + 3
                }
                Layout::Shared => {
                    project.run(id, &norm, &mut [&mut q, &mut k, &mut v], &mut timing.pack)?;
                    id + 1
                }
            };
            measure(&mut timing.norm, || {
                norm_in_place(pool, &mut q, d.head_dim, Some(query), eps)?;
                norm_in_place(pool, &mut k, d.head_dim, Some(key), eps)?;
                norm_in_place(pool, &mut v, d.head_dim, None, eps)
            })?;
            rotary(pool, &mut q, q_width, d.head_dim, cos, sin)?;
            rotary(pool, &mut k, kv_width, d.head_dim, cos, sin)?;
            attn.run(pool, [&q, &k, &v], &mut context, &mut timing)?;
            project.run(id, &context, &mut [&mut norm], &mut timing.pack)?;
            measure(&mut timing.norm, || norm_in_place(pool, &mut norm, width, Some(post_attn), eps))?;
            add_residual(&mut hidden, &norm);

            measure(&mut timing.norm, || norm_into(pool, &hidden, pre_ffn, eps, &mut norm))?;
            let id = match pack.layout {
                Layout::Separate => {
                    project.run(id + 1, &norm, &mut [&mut gate], &mut timing.pack)?;
                    project.run(id + 2, &norm, &mut [&mut up], &mut timing.pack)?;
                    id + 3
                }
                Layout::Shared => {
                    project.run(id + 1, &norm, &mut [&mut gate, &mut up], &mut timing.pack)?;
                    id + 2
                }
            };
            measure(&mut timing.act, || {
                each_row(pool, &mut gate, d.ffn, rows, |r, gate| {
                    gelu_mul_in_place_fast(gate, &up[r * d.ffn..(r + 1) * d.ffn]);
                    Ok(())
                })
            })?;
            project.run(id, &gate, &mut [&mut norm], &mut timing.pack)?;
            measure(&mut timing.norm, || norm_in_place(pool, &mut norm, width, Some(post_ffn), eps))?;
            add_residual(&mut hidden, &norm);
        }

        let pooled_rows = d.pooled_rows();
        let mut pooled = zeroed(pooled_rows, width)?;
        measure(&mut timing.pool, || {
            spatial_pool(pool, &hidden, width, d.pool_k * d.pool_k, &pack.pool_members, &mut pooled)
        })?;
        measure(&mut timing.norm, || norm_in_place(pool, &mut pooled, width, None, eps))?;
        let mut embeddings = zeroed(pooled_rows, d.out)?;
        project.run(pack.graphs.len() - 1, &pooled, &mut [&mut embeddings], &mut timing.pack)?;
        let tokens = SoftTokens::new(pooled_rows, d.out, embeddings)?;
        timing.finish(start.elapsed(), project.timing)?;
        Ok((tokens, timing))
    }
}

type Checked = (Model, Option<VlaRowInput>);

/// Whether the files checked before the session plan, the plan's own models and the files checked after it agree.
fn same_files(before: &[Checked], plan: &[Model], after: &[Checked]) -> bool {
    before == after && before.iter().map(|(model, _)| model).eq(plan)
}

struct Projector<'a, B: ?Sized> {
    backend: &'a mut B,
    pack: &'a Pack,
    pool: Option<&'a ThreadPool>,
    clipped: Vec<f32>,
    joined: Vec<f32>,
    timing: ProjectionTiming,
}

impl<'a, B: LinearBackend + ?Sized> Projector<'a, B> {
    fn new(backend: &'a mut B, pack: &'a Pack, pool: Option<&'a ThreadPool>) -> Self {
        Self { backend, pack, pool, clipped: Vec::new(), joined: Vec::new(), timing: ProjectionTiming::default() }
    }

    /// Run graph `id` and write each projection in its output to its own buffer.
    fn run(&mut self, id: usize, x: &[f32], outs: &mut [&mut [f32]], pack_time: &mut Duration) -> Result<()> {
        let g = &self.pack.graphs[id];
        let x = measure(pack_time, || {
            let invalid = || Error::invalid(format!("{}: non-finite input", g.name));
            if g.input_clip.bounded() {
                if self.clipped.len() < x.len() {
                    self.clipped = zeroed(x.len(), 1)?;
                }
                let clipped = &mut self.clipped[..x.len()];
                each_row(self.pool, clipped, g.input, x.len() / g.input, |r, row| {
                    let x = &x[r * g.input..(r + 1) * g.input];
                    if x.iter().any(|v| !v.is_finite()) {
                        return Err(invalid());
                    }
                    for (to, &v) in row.iter_mut().zip(x) {
                        *to = g.input_clip.apply(v);
                    }
                    Ok(())
                })?;
                Ok(&*clipped)
            } else {
                let finite = |row: &[f32]| row.iter().all(|v| v.is_finite());
                let all = match self.pool {
                    Some(pool) => pool.install(|| x.par_chunks(g.input).all(finite)),
                    None => finite(x),
                };
                if all { Ok(x) } else { Err(invalid()) }
            }
        })?;
        let in_scale = &self.pack.scales[g.scales.start..g.scales.start + g.input];
        let op = ProjectOp { graph_id: id, x, k: g.input, n: g.output, rows: x.len() / g.input, in_scale };
        let rows = op.rows;
        let invalid = || Error::runtime(format!("{}: non-finite output", g.name));
        if let ([out], [(_, clip)]) = (&mut *outs, g.parts.as_slice()) {
            self.backend.project_profiled(op, out, &mut self.timing)?;
            return measure(pack_time, || {
                each_row(self.pool, out, g.output, rows, |_, row| {
                    if row.iter().any(|v| !v.is_finite()) {
                        return Err(invalid());
                    }
                    if clip.bounded() {
                        for v in row {
                            *v = clip.apply(*v);
                        }
                    }
                    Ok(())
                })
            });
        }
        if outs.len() != g.parts.len() {
            return Err(Error::invalid(format!("{}: {} outputs for {} parts", g.name, outs.len(), g.parts.len())));
        }
        if self.joined.len() < rows * g.output {
            self.joined = zeroed(rows, g.output)?;
        }
        let joined = &mut self.joined[..rows * g.output];
        self.backend.project_profiled(op, joined, &mut self.timing)?;
        measure(pack_time, || {
            let mut start = 0;
            for (out, &(width, clip)) in outs.iter_mut().zip(&g.parts) {
                each_row(self.pool, out, width, rows, |r, row| {
                    let from = &joined[r * g.output + start..][..width];
                    if from.iter().any(|v| !v.is_finite()) {
                        return Err(invalid());
                    }
                    for (to, &v) in row.iter_mut().zip(from) {
                        *to = clip.apply(v);
                    }
                    Ok(())
                })?;
                start += width;
            }
            Ok(())
        })
    }
}

struct DeviceBackend<'a, S = Session> {
    session: S,
    pack: &'a Pack,
    pool: Option<&'a ThreadPool>,
    encodings: Vec<Option<VlaRowInput>>,
    gain: Vec<f32>,
    band: Vec<u8>,
}

impl<'a, S: PrefillSession> DeviceBackend<'a, S> {
    fn new(session: S, pack: &'a Pack, pool: Option<&'a ThreadPool>, encodings: Vec<Option<VlaRowInput>>) -> Self {
        Self { session, pack, pool, encodings, gain: Vec::new(), band: Vec::new() }
    }

    fn project_timed(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut impl PrefillTiming) -> Result<()> {
        let ProjectOp { graph_id, x, k, n, rows, .. } = op;
        let g = &self.pack.graphs[graph_id];
        self.gain.resize(g.seq, 1.0);
        for r in (0..rows).step_by(g.seq) {
            let count = (rows - r).min(g.seq);
            let io = Rows { x: &x[r * k..], xs: k, k, y: &mut out[r * n..], ys: n, n };
            let (session, pool, name) = (&mut self.session, self.pool, Some(g.name.as_str()));
            let (scales, gain) = (&self.pack.scales[g.scales.clone()], &mut self.gain);
            if let Some(encoding) = &self.encodings[graph_id] {
                let band = &mut self.band;
                prefill_project_encoded(
                    session, pool, graph_id, name, None, None, encoding, band, scales, gain, io, count, false, timing,
                )?;
            } else {
                prefill_project(session, pool, graph_id, name, None, None, scales, gain, io, count, timing)?;
            }
        }
        Ok(())
    }
}

impl<S: PrefillSession> LinearBackend for DeviceBackend<'_, S> {
    fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut Timing) -> Result<()> {
        self.project_timed(op, out, timing)
    }

    fn project_profiled(&mut self, op: ProjectOp<'_>, out: &mut [f32], timing: &mut ProjectionTiming) -> Result<()> {
        self.project_timed(op, out, timing)
    }
}

struct DenseBackend<'a> {
    dense: Table16,
    pack: &'a Pack,
    pool: Option<&'a ThreadPool>,
}

impl LinearBackend for DenseBackend<'_> {
    fn project(&mut self, op: ProjectOp<'_>, out: &mut [f32], _: &mut Timing) -> Result<()> {
        let ProjectOp { graph_id, x, k, n, rows, .. } = op;
        let weights = &self.dense.all()[self.pack.graphs[graph_id].weights.clone()];
        each_row(self.pool, out, n, rows, |r, row| {
            let x = &x[r * k..(r + 1) * k];
            for (y, w) in row.iter_mut().zip(weights.chunks_exact(k)) {
                *y = dot_bf16_fast(x, w);
            }
            Ok(())
        })
    }
}

fn measure<T>(bucket: &mut Duration, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = f();
    *bucket += start.elapsed();
    value
}

fn zeroed(rows: usize, width: usize) -> Result<Vec<f32>> {
    let size = rows.checked_mul(width).ok_or_else(|| Error::invalid("vision buffer size overflow"))?;
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|_| Error::runtime(format!("cannot allocate vision buffer ({size} floats)")))?;
    data.resize(size, 0.0);
    Ok(data)
}
