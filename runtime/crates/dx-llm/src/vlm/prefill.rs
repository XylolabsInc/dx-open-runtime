// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::math::{Rope, RopeTable, attend_mode, rms_in_place_mode, rms_mode, sigmoid};
use super::project;
use super::{Common, Projector};
use crate::multimodal::PromptPlan;
use crate::{Error, Result, Timing};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::hint::black_box;

/// Commit every page, including the last partial page. A zeroed allocation can
/// otherwise leave private pages uncommitted until the first prompt writes them.
pub(super) fn prefault<T: Copy>(len: usize, zero: T) -> Vec<T> {
    let mut values = vec![zero; len];
    let step = (4096 / std::mem::size_of::<T>()).max(1);
    for value in values.iter_mut().step_by(step) {
        *black_box(value) = zero;
    }
    if let Some(last) = values.last_mut() {
        *black_box(last) = zero;
    }
    values
}

pub(super) fn for_rows<T: Send>(
    pool: Option<&ThreadPool>,
    data: &mut [T],
    width: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    match pool {
        Some(pool) if data.len() > width => {
            pool.install(|| data.par_chunks_exact_mut(width).enumerate().for_each(|(i, row)| f(i, row)))
        }
        _ => data.chunks_exact_mut(width).enumerate().for_each(|(i, row)| f(i, row)),
    }
}

#[derive(Clone, Copy)]
pub(super) struct LayerGraphs {
    pub input: usize,
    pub output: usize,
    pub ffn: Ffn,
}

#[derive(Clone, Copy)]
pub(super) enum Ffn {
    Split { gate_up: usize, down: usize },
    Fused(usize),
}

#[derive(Clone, Copy)]
pub(super) struct Options {
    pub start: usize,
    pub split_rows: usize,
    pub reference: bool,
    pub chunked: bool,
}

pub(super) struct PrefillSets {
    legacy: Option<Prefill>,
    packed: Option<Prefill>,
}

impl PrefillSets {
    pub fn open(
        proj: &Projector,
        body: impl Iterator<Item = (usize, usize)> + Clone,
        d: usize,
        f: usize,
        rot: usize,
        context: usize,
        workers: usize,
    ) -> Result<Self> {
        let open = |rows, fused| Prefill::open(proj, body.clone(), d, f, rot, context, workers, rows, fused);
        let legacy_rows = proj.legacy_prefill_rows();
        let legacy_fused = legacy_rows > 0
            && proj.fused_ffn(0).is_some()
            && proj.id(&format!("l00_ffn_p{legacy_rows}")).is_ok_and(|id| proj.graphs[id].fused);
        let legacy = open(legacy_rows, legacy_fused)?;
        let packed = if proj.pack128.is_some() { open(project::ROWS, true)? } else { None };
        Ok(Self { legacy, packed })
    }

    pub fn max_rows(&self) -> usize {
        self.packed.iter().chain(&self.legacy).map(|p| p.rows).max().unwrap_or(0)
    }

    pub fn for_chunks(
        &mut self,
        mut tokens: &[usize],
        options: Options,
        mut run: impl FnMut(&mut Prefill, &[usize], usize) -> Result<()>,
    ) -> Result<()> {
        let mut pos = options.start;
        while !tokens.is_empty() {
            let p = match (&mut self.legacy, &mut self.packed) {
                (Some(legacy), Some(packed)) if tokens.len().min(packed.rows) < options.split_rows => legacy,
                (_, Some(packed)) => packed,
                (Some(legacy), None) => legacy,
                (None, None) => unreachable!("prefill enabled"),
            };
            let (chunk, tail) = tokens.split_at(tokens.len().min(p.rows));
            run(p, chunk, pos)?;
            pos += chunk.len();
            tokens = tail;
        }
        Ok(())
    }
}

/// One chunk's scratch, reused across layers, prompts and calls.
pub(super) struct Prefill {
    pub rows: usize,
    pub layers: Vec<LayerGraphs>,
    pub hidden: Vec<f32>,
    pub norm: Vec<f32>,
    pub input: Vec<f32>,
    pub mixed: Vec<f32>,
    pub out: Vec<f32>,
    gate_up: Vec<f32>,
    product: Vec<f32>,
    pub ropes: Vec<Rope>,
    pub probs: Vec<f32>,
}

impl Prefill {
    #[allow(clippy::too_many_arguments)]
    fn open(
        proj: &Projector,
        mut body: impl Iterator<Item = (usize, usize)>,
        d: usize,
        f: usize,
        rot: usize,
        context: usize,
        workers: usize,
        rows: usize,
        fused: bool,
    ) -> Result<Option<Self>> {
        let chunk = |g: usize| format!("{}_p{rows}", proj.graphs[g].name);
        let Some(first) = body.next().filter(|&(g, _)| rows > 0 && proj.has(&chunk(g))) else {
            return Ok(None);
        };
        let mut layers = Vec::new();
        let (mut input_w, mut mixed_w) = (0, 0);
        for (l, (input, output)) in std::iter::once(first).chain(body).enumerate() {
            let twin = |g| {
                let id = proj.id(&chunk(g))?;
                let (src, dst) = (&proj.graphs[g], &proj.graphs[id]);
                if src.input != dst.input || src.output != dst.output || !(dst.seq == rows || id == g) {
                    return Err(Error::runtime(format!("prefill graph shape {}", dst.name)));
                }
                Ok(id)
            };
            let (input, output) = (twin(input)?, twin(output)?);
            let ffn = if fused {
                let id = proj.id(&format!("l{l:02}_ffn_p{rows}"))?;
                if !proj.graphs[id].fused || proj.graphs[id].input != d || proj.graphs[id].output != d {
                    return Err(Error::runtime(format!("prefill FFN shape at layer {l}")));
                }
                Ffn::Fused(id)
            } else {
                let (gate_up, down) = (proj.id(&format!("l{l:02}_gate_up"))?, proj.id(&format!("l{l:02}_down"))?);
                Ffn::Split { gate_up: twin(gate_up)?, down: twin(down)? }
            };
            input_w = input_w.max(proj.graphs[input].output);
            mixed_w = mixed_w.max(proj.graphs[output].input);
            layers.push(LayerGraphs { input, output, ffn });
        }
        let rows_in_context = rows.min(context);
        let ffn_rows = if fused { 0 } else { rows_in_context };
        Ok(Some(Self {
            rows,
            layers,
            hidden: prefault(rows_in_context * d, 0.0),
            norm: prefault(rows_in_context * d, 0.0),
            input: prefault(rows_in_context * input_w, 0.0),
            mixed: prefault(rows_in_context * mixed_w, 0.0),
            out: prefault(rows_in_context * d, 0.0),
            gate_up: prefault(ffn_rows * 2 * f, 0.0),
            product: prefault(ffn_rows * f, 0.0),
            ropes: (0..rows_in_context).map(|_| Rope { cos: prefault(rot, 0.0), sin: prefault(rot, 0.0) }).collect(),
            probs: prefault(rows_in_context.min(workers.saturating_mul(2)) * context, 0.0),
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embed_planned(
        &mut self,
        c: &Common,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        d: usize,
        table: &RopeTable,
        inv: &[f32],
        p0: usize,
    ) -> Result<()> {
        for (r, &tok) in tokens.iter().enumerate() {
            let dst = &mut self.hidden[r * d..(r + 1) * d];
            if let Some(embed) = plan.and_then(|p| p.embed(p0 + r)) {
                dst.copy_from_slice(embed);
            } else {
                c.lookup(tok, dst, 1.0)?;
            }
            table.fill(p0 + r, inv, &mut self.ropes[r]);
        }
        Ok(())
    }

    pub fn normalize(&mut self, count: usize, weight: &[f32], eps: f32, fast: bool, pool: Option<&ThreadPool>) {
        let d = weight.len();
        let hidden = &self.hidden;
        for_rows(pool.filter(|_| count * d >= 32_768), &mut self.norm[..count * d], d, |r, dst| {
            rms_mode(fast, &hidden[r * d..(r + 1) * d], Some(weight), dst, eps);
        });
    }

    pub fn residual(&mut self, len: usize) {
        for (v, &o) in self.hidden[..len].iter_mut().zip(&self.out) {
            *v += o;
        }
    }

    pub fn add_deepstack(&mut self, plan: Option<&PromptPlan>, layer: usize, d: usize, n: usize, p0: usize) {
        let Some(plan) = plan.filter(|p| p.has_deepstack()) else { return };
        for r in 0..n {
            if let Some(ds) = plan.deepstack(p0 + r, layer) {
                for (h, &v) in self.hidden[r * d..(r + 1) * d].iter_mut().zip(ds) {
                    *h += v;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ffn(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        ffn: Ffn,
        d: usize,
        f: usize,
        n: usize,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        let x = &self.norm[..n * d];
        let out = &mut self.out[..n * d];
        match ffn {
            Ffn::Fused(id) => proj.run_qwen_batch(id, x, n, out, pool, t),
            Ffn::Split { gate_up, down } => {
                let gu = &mut self.gate_up[..n * 2 * f];
                let prod = &mut self.product[..n * f];
                proj.run_qwen_batch(gate_up, x, n, gu, pool, t)?;
                for_rows(pool.filter(|_| n * f >= 8192), prod, f, |r, row| {
                    let (gate, up) = gu[r * 2 * f..(r + 1) * 2 * f].split_at(f);
                    if fast {
                        crate::kernels::swiglu_lfm3(gate, up, row);
                    } else {
                        crate::kernels::swiglu(gate, up, row);
                    }
                });
                proj.run_qwen_batch(down, prod, n, out, pool, t)
            }
        }
    }
}

pub(super) struct Attention {
    pub heads: usize,
    pub kv: usize,
    pub hd: usize,
    pub eps: f32,
    pub context: usize,
    pub gated: bool,
    pub fast: bool,
}

impl Attention {
    /// Populate the chunk's KV range first, then parallelize independent causal rows.
    /// A query still reads only positions through its own and uses the decode reductions.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        self,
        qkv: &mut [f32],
        norms: (&[f32], &[f32]),
        (keys, values): (&mut [f32], &mut [f32]),
        out: &mut [f32],
        probs: &mut [f32],
        ropes: &[Rope],
        p0: usize,
        pool: Option<&ThreadPool>,
    ) {
        let Self { heads, kv, hd, eps, context, gated, fast } = self;
        let n = ropes.len();
        let q_width = heads * hd;
        let q_stride = hd * (1 + usize::from(gated));
        let key_at = heads * q_stride;
        let kv_width = kv * hd;
        let stride = key_at + 2 * kv_width;
        let kv_range = p0 * kv_width..(p0 + n) * kv_width;
        let prepare = |r: usize, x: &mut [f32], keys: &mut [f32], values: &mut [f32]| {
            let (q, rest) = x.split_at_mut(key_at);
            let (k, v) = rest.split_at_mut(kv_width);
            for head in q.chunks_exact_mut(q_stride) {
                rms_in_place_mode(fast, &mut head[..hd], Some(norms.0), eps);
                ropes[r].apply(&mut head[..hd]);
            }
            for head in k.chunks_exact_mut(hd) {
                rms_in_place_mode(fast, head, Some(norms.1), eps);
                ropes[r].apply(head);
            }
            keys.copy_from_slice(k);
            values.copy_from_slice(v);
        };
        let rows_per_job = n.div_ceil(probs.len() / context);
        let work = |parallel| {
            let ks = &mut keys[kv_range.clone()];
            let vs = &mut values[kv_range];
            if parallel {
                qkv.par_chunks_exact_mut(stride)
                    .zip(ks.par_chunks_exact_mut(kv_width))
                    .zip(vs.par_chunks_exact_mut(kv_width))
                    .enumerate()
                    .for_each(|(r, ((x, k), v))| prepare(r, x, k, v));
            } else {
                for (r, ((x, k), v)) in qkv
                    .chunks_exact_mut(stride)
                    .zip(ks.chunks_exact_mut(kv_width))
                    .zip(vs.chunks_exact_mut(kv_width))
                    .enumerate()
                {
                    prepare(r, x, k, v);
                }
            }
            let scale = 1.0 / (hd as f32).sqrt();
            let attend_tile = |tile: usize, rows: &mut [f32], p: &mut [f32]| {
                for (r, row) in rows.chunks_exact_mut(q_width).enumerate() {
                    let r = tile * rows_per_job + r;
                    let q = &qkv[r * stride..r * stride + key_at];
                    for (h, (q, o)) in q.chunks_exact(q_stride).zip(row.chunks_exact_mut(hd)).enumerate() {
                        let at = h / (heads / kv) * hd;
                        attend_mode(
                            fast,
                            &q[..hd],
                            &keys[at..],
                            &values[at..],
                            kv_width,
                            context,
                            p0 + r,
                            context,
                            scale,
                            p,
                            o,
                        );
                        if gated {
                            if fast {
                                crate::host_simd::sigmoid_mul_in_place_fast(o, &q[hd..]);
                            } else {
                                for (o, &g) in o.iter_mut().zip(&q[hd..]) {
                                    *o *= sigmoid(g);
                                }
                            }
                        }
                    }
                }
            };
            if parallel {
                out.par_chunks_mut(rows_per_job * q_width)
                    .zip(probs.par_chunks_exact_mut(context))
                    .enumerate()
                    .for_each(|(i, (rows, p))| attend_tile(i, rows, p));
            } else {
                for (i, (rows, p)) in
                    out.chunks_mut(rows_per_job * q_width).zip(probs.chunks_exact_mut(context)).enumerate()
                {
                    attend_tile(i, rows, p);
                }
            }
        };
        match pool {
            Some(pool) if n > 1 => pool.install(|| work(true)),
            _ => work(false),
        }
    }
}
