// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! SmolVLA and Pi05 flow policies with resident DX-M1 row projections and host attention.
//! Prefix keys and values belong to a single observation and are immutable while denoising.

mod math;
mod observation;
mod pack;
mod projection;
pub mod score;
#[cfg(test)]
mod tests;

use crate::vlm::math::{Rope, gelu_tanh, rms_in_place, silu};
use crate::{Error, Result, Timing, ms};
use math::{Kv, Mask, attend, euler, layer_norm, patches, rope_table, rotate, shuffle, split_qkv, time_embedding};
use pack::{Config, ExpertAttention, ExpertNorm, Ffn, Heads, Layer, Layout, Model, Norm, OpId, Tensors};
use projection::{DeviceProjections, Matrices, Projections};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

pub use math::seeded_noise;
pub use observation::{Image, Observation};

pub const CHUNK_ROWS: usize = 50;
const ACTION_ROWS: usize = 64;
const MAX_STEPS: usize = 1000;

/// Projection mode. The host variant only opens the pack's host tensors and FP32 matrices.
#[derive(Clone, Copy, Debug)]
pub enum Weights<'a> {
    Graphs(&'a Path),
    HostFp32(&'a Path),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct InferenceOptions {
    /// Use the pack's step count when absent.
    pub steps: Option<usize>,
    /// Each observation starts a fresh stream unless it carries fixed noise.
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Vision,
    Prefix,
    Denoise(usize),
    Total,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageTiming {
    pub stage: Stage,
    pub time: Timing,
}

#[derive(Debug)]
pub struct ActionChunk {
    /// Fifty rows of action_dim values, in the action units declared by the pack.
    pub actions: Vec<f32>,
    pub action_dim: usize,
    pub noise_fingerprint: u64,
    pub steps: usize,
    pub timings: Vec<StageTiming>,
}

#[derive(Debug)]
pub struct Vla {
    config: Config,
    layout: Layout,
    host: Tensors,
    projections: Box<dyn Projections>,
}

impl Vla {
    pub fn open(pack: &Path, weights: Weights<'_>) -> Result<Self> {
        let config = Config::open(&pack.join("vla.txt"))?;
        let layout = Layout::new(&config);
        let host =
            Tensors::open(&pack.join("host.f32"), layout.host.iter().map(|(name, count)| (name.as_str(), *count)))?;
        if let Some(state) = &layout.state
            && host[state.divisor].iter().any(|&v| v <= 0.0)
        {
            return Err(Error::invalid("state_divisor must be positive"));
        }
        let projections: Box<dyn Projections> = match weights {
            Weights::Graphs(dir) => Box::new(DeviceProjections::open(pack, dir, &layout)?),
            Weights::HostFp32(file) => Box::new(Matrices::open(file, &layout, |_, op| !op.fused)?),
        };
        Ok(Self { config, layout, host, projections })
    }

    fn validate(&self, obs: &Observation, steps: usize) -> Result<()> {
        let c = &self.config;
        if !(1..=MAX_STEPS).contains(&steps) {
            return Err(Error::invalid(format!("steps must be in 1..={MAX_STEPS}")));
        }
        if obs.cameras.is_empty()
            || obs.cameras.len() > c.cameras
            || obs.cameras.iter().any(|img| img.size() != Some(img.pixels.len()))
            || obs.tokens.len() > c.tokens
            || obs.tokens.iter().any(|&id| id as usize >= c.vocab)
            || (c.model == Model::Pi05 && obs.tokens.is_empty())
            || obs.state.len() != c.state
            || obs.state.iter().any(|x| !x.is_finite())
            || obs
                .noise
                .as_ref()
                .is_some_and(|x| x.len() != CHUNK_ROWS * c.action_pad || x.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::invalid("observation geometry or values do not match the VLA pack"));
        }
        Ok(())
    }

    pub fn infer(&mut self, obs: &Observation, options: InferenceOptions) -> Result<ActionChunk> {
        let c = &self.config;
        let steps = options.steps.unwrap_or(c.steps);
        self.validate(obs, steps)?;
        let start = Instant::now();
        let mut t = Timing::default();
        let mut timings = Vec::with_capacity(steps + 3);
        let mut runner = Runner { c, layout: &self.layout, host: &self.host, projections: self.projections.as_mut() };
        let stage = Instant::now();
        let mut prefix = Vec::new();
        for image in &obs.cameras {
            prefix.extend(runner.vision(image, &mut t)?);
        }
        t.wall = ms(stage);
        timings.push(StageTiming { stage: Stage::Vision, time: t });

        let stage = Instant::now();
        let mut t = Timing::default();
        runner.embed_prefix(obs, &mut prefix, &mut t)?;
        let prefix_rows = prefix.len() / c.prefix.width;
        let rope = rope_table(c.heads.dim, c.theta, prefix_rows + CHUNK_ROWS);
        let cache = runner.prefix(prefix, &rope, &mut t)?;
        t.wall = ms(stage);
        timings.push(StageTiming { stage: Stage::Prefix, time: t });

        let mut x = obs.noise.clone().unwrap_or_else(|| seeded_noise(options.seed, CHUNK_ROWS * c.action_pad));
        let noise_fingerprint = observation::fingerprint(x.iter().flat_map(|v| v.to_le_bytes()));
        euler(
            &mut x,
            steps,
            |time, x, t| runner.velocity(x, time, &cache, &rope, prefix_rows, t),
            |step, time| timings.push(StageTiming { stage: Stage::Denoise(step + 1), time }),
        )?;
        if x.iter().any(|x| !x.is_finite()) {
            return Err(Error::runtime("non-finite flow state"));
        }
        let mut actions = Vec::with_capacity(CHUNK_ROWS * c.action);
        let scale = &self.host[self.layout.action_scale];
        let offset = &self.host[self.layout.action_offset];
        for row in x.chunks_exact(c.action_pad) {
            actions.extend(row.iter().zip(scale).zip(offset).map(|((&x, &s), &b)| x * s + b));
        }
        if actions.iter().any(|x| !x.is_finite()) {
            return Err(Error::runtime("non-finite action chunk"));
        }
        let time = Timing {
            wall: ms(start),
            device: timings.iter().map(|stage| stage.time.device).sum(),
            runtime: timings.iter().map(|stage| stage.time.runtime).sum(),
            ..Timing::default()
        };
        timings.push(StageTiming { stage: Stage::Total, time });
        Ok(ActionChunk { actions, action_dim: c.action, noise_fingerprint, steps, timings })
    }
}

struct Runner<'a> {
    c: &'a Config,
    layout: &'a Layout,
    host: &'a Tensors,
    projections: &'a mut dyn Projections,
}

impl Runner<'_> {
    fn project(&mut self, id: OpId, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        let op = &self.layout.ops[id];
        debug_assert!(!x.is_empty() && x.len().is_multiple_of(op.input));
        let mut output = self.projections.run(id, op, x, timing)?;
        // Unfused row graphs are bias-free on both passes. Add the host bias once to the combined result.
        if let Some(id) = op.bias {
            add_rows(&mut output, &self.host[id]);
        }
        Ok(output)
    }

    fn norm(&self, x: &mut [f32], norm: &Norm, eps: f32) {
        let w = &self.host[norm.weight];
        if let Some(id) = norm.bias {
            let b = &self.host[id];
            x.par_chunks_exact_mut(w.len()).for_each(|row| layer_norm(row, w, b, eps));
        } else {
            x.par_chunks_exact_mut(w.len()).for_each(|row| rms_in_place(row, Some(w), eps));
        }
    }

    fn ffn(&mut self, ffn: &Ffn, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        if self.projections.fused(ffn.fused) {
            return self.project(ffn.fused, x, timing);
        }
        let mut up = self.project(ffn.up, x, timing)?;
        if ffn.split == 0 {
            up.par_iter_mut().for_each(|v| *v = gelu_tanh(*v));
            return self.project(ffn.down, &up, timing);
        }
        let f = ffn.split;
        let activation = match self.c.model {
            Model::SmolVla => silu,
            Model::Pi05 => gelu_tanh,
        };
        let mut hidden = vec![0.0; up.len() / 2];
        hidden.par_chunks_exact_mut(f).zip(up.par_chunks_exact(2 * f)).for_each(|(y, row)| {
            let (gate, up) = row.split_at(f);
            for ((y, &g), &u) in y.iter_mut().zip(gate).zip(up) {
                *y = activation(g) * u;
            }
        });
        self.project(ffn.down, &hidden, timing)
    }

    fn finish_layer(
        &mut self,
        x: &mut [f32],
        layer: &Layer,
        attention: &[f32],
        eps: f32,
        t: &mut Timing,
    ) -> Result<()> {
        let mut residual = self.project(layer.out, attention, t)?;
        add_residual(x, &residual, None);
        residual.copy_from_slice(x);
        self.norm(&mut residual, &layer.ffn_norm, eps);
        add_residual(x, &self.ffn(&layer.ffn, &residual, t)?, None);
        Ok(())
    }

    fn vision(&mut self, image: &Image, t: &mut Timing) -> Result<Vec<f32>> {
        let c = self.c;
        let layout = self.layout;
        let mut x = self.project(layout.patches, &patches(image, c), t)?;
        add_residual(&mut x, &self.host[layout.vision_pos], None);
        let heads = Heads { q: c.vision_heads, kv: c.vision_heads, dim: c.vision.width / c.vision_heads };
        for layer in &layout.vision {
            let mut normed = x.clone();
            self.norm(&mut normed, &layer.attn_norm, c.vision.eps);
            let (q, k, v) = split_qkv(&self.project(layer.qkv, &normed, t)?, heads);
            let att = attend(&q, heads, None, &Kv::new(&k, &v, heads), Mask::Full);
            self.finish_layer(&mut x, layer, &att, c.vision.eps, t)?;
        }
        self.norm(&mut x, &layout.vision_norm, c.vision.eps);
        let tokens = shuffle(x, c.grid(), c.vision.width, c.shuffle);
        let mut image_tokens = self.project(layout.connector, &tokens, t)?;
        image_tokens.iter_mut().for_each(|v| *v *= c.image_gain);
        Ok(image_tokens)
    }

    fn embed_prefix(&mut self, obs: &Observation, prefix: &mut Vec<f32>, t: &mut Timing) -> Result<()> {
        let c = self.c;
        let w = c.prefix.width;
        let table = &self.host[self.layout.token_embed];
        for &token in &obs.tokens {
            let at = token as usize * w;
            prefix.extend(table[at..at + w].iter().map(|v| v * c.text_gain));
        }
        if let Some(state) = &self.layout.state {
            let mut input = vec![0.0; c.state_pad];
            for (((out, &x), &mean), &divisor) in
                input.iter_mut().zip(&obs.state).zip(&self.host[state.mean]).zip(&self.host[state.divisor])
            {
                *out = (x - mean) / divisor;
            }
            prefix.extend(self.project(state.op, &input, t)?);
        }
        Ok(())
    }

    fn prefix(&mut self, mut x: Vec<f32>, rope: &[Rope], t: &mut Timing) -> Result<Vec<Kv>> {
        let c = self.c;
        let layout = self.layout;
        let h = c.heads;
        let mut cache = Vec::with_capacity(layout.expert.len());
        let mask = match c.model {
            Model::SmolVla => Mask::StateLast,
            Model::Pi05 => Mask::Full,
        };
        for (i, layer) in layout.prefix.iter().enumerate() {
            let mut normed = x.clone();
            self.norm(&mut normed, &layer.attn_norm, c.prefix.eps);
            let (mut q, mut k, v) = split_qkv(&self.project(layer.qkv, &normed, t)?, h);
            rotate(&mut q, h.query(), h.dim, rope);
            rotate(&mut k, h.key_value(), h.dim, rope);
            let kv = Kv::new(&k, &v, h);
            let att = attend(&q, h, None, &kv, mask);
            self.finish_layer(&mut x, layer, &att, c.prefix.eps, t)?;
            if cache.len() < layout.expert.len() && c.prefix_layer(cache.len()) == i {
                match layout.expert[cache.len()].attention {
                    ExpertAttention::Joint(_) => cache.push(kv),
                    ExpertAttention::Cross { key, value, .. } => {
                        // The expert projects the already rotated prefix keys.
                        let key = self.project(key, &k, t)?;
                        let value = self.project(value, &v, t)?;
                        cache.push(Kv::new(&key, &value, h));
                    }
                }
            }
        }
        debug_assert_eq!(cache.len(), layout.expert.len());
        Ok(cache)
    }

    fn conditioned_norm(
        &mut self,
        x: &mut [f32],
        norm: &ExpertNorm,
        cond: &[f32],
        t: &mut Timing,
    ) -> Result<Option<Vec<f32>>> {
        let eps = self.c.expert.eps;
        match norm {
            ExpertNorm::Rms(norm) => {
                self.norm(x, norm, eps);
                Ok(None)
            }
            ExpertNorm::Adaptive(op) => {
                let modulation = self.project(*op, cond, t)?;
                let w = self.c.expert.width;
                let (scale, rest) = modulation.split_at(w);
                let (shift, gate) = rest.split_at(w);
                x.par_chunks_exact_mut(w).for_each(|row| {
                    rms_in_place(row, None, eps);
                    for ((x, &a), &b) in row.iter_mut().zip(scale).zip(shift) {
                        *x = *x * (1.0 + a) + b;
                    }
                });
                Ok(Some(gate.to_vec()))
            }
        }
    }

    fn velocity(
        &mut self,
        noisy: &[f32],
        time: f32,
        cache: &[Kv],
        rope: &[Rope],
        prefix_rows: usize,
        t: &mut Timing,
    ) -> Result<Vec<f32>> {
        let c = self.c;
        let layout = self.layout;
        let w = c.expert.width;
        let h = c.heads;
        let mut x = self.project(layout.action_in, noisy, t)?;
        let mut cond = time_embedding(time, w, c.min_period, c.max_period);
        match c.model {
            Model::SmolVla => {
                let mut joined = Vec::with_capacity(CHUNK_ROWS * 2 * w);
                for row in x.chunks_exact(w) {
                    joined.extend_from_slice(row);
                    joined.extend_from_slice(&cond);
                }
                x = self.time_mlp(&joined, t)?;
            }
            Model::Pi05 => {
                cond = self.time_mlp(&cond, t)?;
                cond.iter_mut().for_each(|v| *v = silu(*v));
            }
        }
        let mask = match c.model {
            Model::SmolVla => Mask::Causal,
            Model::Pi05 => Mask::Full,
        };
        for (layer, prefix) in layout.expert.iter().zip(cache) {
            let mut normed = x.clone();
            let gate = self.conditioned_norm(&mut normed, &layer.attn_norm, &cond, t)?;
            let att = match layer.attention {
                ExpertAttention::Cross { query, .. } => {
                    let mut q = self.project(query, &normed, t)?;
                    // Cross-attention uses positions relative to the start of the suffix.
                    rotate(&mut q, h.query(), h.dim, rope);
                    attend(&q, h, None, prefix, Mask::Full)
                }
                ExpertAttention::Joint(qkv) => {
                    let (mut q, mut k, v) = split_qkv(&self.project(qkv, &normed, t)?, h);
                    rotate(&mut q, h.query(), h.dim, &rope[prefix_rows..]);
                    rotate(&mut k, h.key_value(), h.dim, &rope[prefix_rows..]);
                    attend(&q, h, Some(prefix), &Kv::new(&k, &v, h), mask)
                }
            };
            let mut delta = self.project(layer.out, &att, t)?;
            add_residual(&mut x, &delta, gate.as_deref());
            delta.copy_from_slice(&x);
            let gate = self.conditioned_norm(&mut delta, &layer.ffn_norm, &cond, t)?;
            let delta = self.ffn(&layer.ffn, &delta, t)?;
            add_residual(&mut x, &delta, gate.as_deref());
        }
        self.conditioned_norm(&mut x, &layout.expert_norm, &cond, t)?;
        self.project(layout.action_out, &x, t)
    }

    fn time_mlp(&mut self, x: &[f32], t: &mut Timing) -> Result<Vec<f32>> {
        let mut hidden = self.project(self.layout.time_in, x, t)?;
        hidden.iter_mut().for_each(|v| *v = silu(*v));
        self.project(self.layout.time_out, &hidden, t)
    }
}

fn add_rows(x: &mut [f32], broadcast: &[f32]) {
    for row in x.chunks_exact_mut(broadcast.len()) {
        add_residual(row, broadcast, None);
    }
}

fn add_residual(x: &mut [f32], delta: &[f32], gate: Option<&[f32]>) {
    if let Some(gate) = gate {
        for ((x, &d), &g) in x.iter_mut().zip(delta).zip(gate.iter().cycle()) {
            *x += d * g;
        }
    } else {
        for (x, &d) in x.iter_mut().zip(delta) {
            *x += d;
        }
    }
}
