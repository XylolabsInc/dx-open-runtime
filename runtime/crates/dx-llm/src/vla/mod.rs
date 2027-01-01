// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! SmolVLA and Pi05 flow policies with resident DX-M1 row projections and host attention.
//! Prefix keys and values belong to a single observation and are immutable while denoising.

mod attention;
#[doc(hidden)]
pub mod benchmark;
pub mod file_sums;
mod math;
mod observation;
mod pack;
mod profile;
mod projection;
pub mod score;
mod step_a;
#[cfg(test)]
mod tests;
mod vector;

use crate::kernels::bf16;
use crate::pack::Table16;
use crate::vlm::math::{Rope, gelu_tanh, rms_in_place, silu};
use crate::{Error, Result, Timing, ms};
use file_sums::{FileSums, exists_or_broken};
use math::{
    Kv, Mask, attend, attend_qkv, euler, layer_norm, layer_norm_into, patches, patches_raw, rope_table, rotate,
    shuffle, time_embedding,
};
use pack::{Config, ExpertAttention, ExpertNorm, Ffn, Heads, Layer, Layout, Model, Norm, OpId, Tensors};
use profile::{Measure, Off, Phase};
use projection::{DeviceProjections, Matrices, Projections};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub use math::seeded_noise;
pub use observation::{Image, Observation};
pub use profile::VisionProfile;

pub const CHUNK_ROWS: usize = 50;
const ACTION_ROWS: usize = 64;
const MAX_STEPS: usize = 1000;

/// Projection mode. The host variant only opens the pack's host tensors and FP32 matrices.
/// `GraphsStepA` enables the opt-in Step A NPU path (off by default) for SmolVLA-base.
#[derive(Clone, Copy, Debug)]
pub enum Weights<'a> {
    Graphs(&'a Path),
    GraphsStepA(&'a Path),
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

/// Diagnostic only. Capture one complete trajectory for independent device replay.
#[derive(Debug, Default)]
pub struct FlowTrace {
    pub attention: std::collections::BTreeMap<String, Vec<f32>>,
    pub noise: Vec<f32>,
    pub velocity: Vec<f32>,
    pub time_rows: Vec<f32>,
    pub projected: Vec<f32>,
    pub scale: Vec<f32>,
    pub offset: Vec<f32>,
}

#[derive(Debug)]
pub struct Vla {
    config: Config,
    layout: Layout,
    host: Tensors,
    token_embed: Option<Table16>,
    projections: Box<dyn Projections>,
    exact_host_math: bool,
}

impl Vla {
    /// CPU oracle for testing raw patch layout before projection.
    #[doc(hidden)]
    pub fn camera_reference(&self, image: &Image) -> Result<(Vec<f32>, &[f32])> {
        if image.size() != Some(image.pixels.len()) {
            return Err(Error::invalid("invalid camera byte count"));
        }
        Ok((patches_raw(image, &self.config), &self.host[self.layout.vision_pos]))
    }

    pub fn open(pack: &Path, weights: Weights<'_>) -> Result<Self> {
        let sums = FileSums::for_pack(pack)?;
        let config = Config::open_checked(&pack.join("vla.txt"), sums.as_ref())?;
        let layout = Layout::new(&config);
        // `token_embed.bf16` (vocab x prefix width) replaces the FP32 table; host.f32 then holds it empty.
        // In Step A mode, token embeddings live in the device arena (`embed.dxnn` + `embed_table.bin`)
        // and `token_embed.bf16` is not mapped on the host.
        let bf16_path = pack.join("token_embed.bf16");
        let has_bf16 = exists_or_broken(&bf16_path);
        let token_embed = if matches!(weights, Weights::GraphsStepA(_)) {
            None
        } else if has_bf16 {
            let table = Table16::open(&bf16_path, config.vocab, config.prefix.width)?;
            if let Some(sums) = &sums {
                sums.check(&bf16_path, table.as_bytes())?;
            }
            Some(table)
        } else if let Some(sums) = sums.as_ref().filter(|s| s.lists(&bf16_path)) {
            return Err(sums.missing(&bf16_path));
        } else {
            None
        };
        if token_embed
            .as_ref()
            .is_some_and(|t| t.all().par_chunks(1 << 20).any(|x| x.iter().any(|&v| !bf16(v).is_finite())))
        {
            return Err(Error::invalid(format!("non-finite value in {}", bf16_path.display())));
        }
        let host = Tensors::open_checked(
            &pack.join("host.f32"),
            layout.host.iter().enumerate().map(|(i, (name, count))| {
                (name.as_str(), if has_bf16 && i == layout.token_embed { 0 } else { *count })
            }),
            sums.as_ref(),
        )?;
        if let Some(state) = &layout.state
            && host[state.divisor].iter().any(|&v| v <= 0.0)
        {
            return Err(Error::invalid("state_divisor must be positive"));
        }
        let projections: Box<dyn Projections> = match weights {
            Weights::Graphs(dir) => Box::new(DeviceProjections::open(pack, dir, &layout, sums.as_ref())?),
            Weights::GraphsStepA(dir) => {
                Box::new(step_a::StepAProjections::open(pack, dir, &config, &layout, sums.as_ref())?)
            }
            Weights::HostFp32(file) => {
                // Host FP32 weights may lie outside the pack: check them only when listed.
                let host_sums = sums.as_ref().filter(|s| s.lists(file));
                Box::new(Matrices::open_checked(file, &layout, |_, op| !op.fused, host_sums)?)
            }
        };
        Ok(Self { config, layout, host, token_embed, projections, exact_host_math: false })
    }

    /// Pack, manifest, weight and graph paths that [`Vla::open`] may read.
    /// Malformed or absent pack files are skipped here and reported by [`Vla::open`].
    pub fn input_files(pack: &Path, weights: Weights<'_>) -> Vec<PathBuf> {
        // The folders count too: a run would delete a link to them that has the name of an output.
        let mut files =
            vec![pack.to_path_buf(), pack.join("vla.txt"), pack.join("host.f32"), pack.join("token_embed.bf16")];
        if let Ok(Some(manifest)) = file_sums::manifest_for(pack) {
            files.push(manifest);
        }
        match weights {
            Weights::HostFp32(file) => files.push(file.to_path_buf()),
            Weights::GraphsStepA(dir) => {
                files.push(dir.to_path_buf());
                if let Ok(config) = Config::open(&pack.join("vla.txt")) {
                    let layout = Layout::new(&config);
                    files.extend(step_a::input_files(pack, dir, &layout));
                } else {
                    files.push(pack.join(step_a::STEP_A_MANIFEST));
                    files.push(dir.join(step_a::EMBED_GRAPH));
                    files.push(dir.join(step_a::EMBED_TABLE));
                }
            }
            Weights::Graphs(dir) => {
                files.push(dir.to_path_buf());
                for name in [
                    "prefill.txt",
                    "ffn.txt",
                    "graph_map.txt",
                    "twoplane.txt",
                    "quant.json",
                    "scales_prefill.f32",
                    "small.f32",
                ] {
                    files.push(pack.join(name));
                }
                if let Ok(config) = Config::open(&pack.join("vla.txt")) {
                    let layout = Layout::new(&config);
                    if let Ok(graphs) = projection::graph_paths(pack, dir, &layout) {
                        files.extend(graphs);
                        return files;
                    }
                }
                if let Ok(map) = pack::optional_text(&pack.join("graph_map.txt")) {
                    for (_, row) in pack::records(&map) {
                        if let Some(target) = row.get(1) {
                            files.push(dir.join(target));
                        }
                    }
                }
            }
        }
        files
    }

    /// Use the original dot reduction order and scalar exp and tanh for host math.
    pub fn set_exact_host_math(&mut self, exact: bool) {
        self.exact_host_math = exact;
    }

    /// Read every observation file and check it against the pack, without its weights and without a device.
    pub fn check_observations(pack: &Path, files: &[PathBuf], steps: Option<usize>) -> Result<()> {
        let sums = FileSums::for_pack(pack)?;
        let config = Config::open_checked(&pack.join("vla.txt"), sums.as_ref())?;
        for file in files {
            let (obs, _) = Observation::open(file)?;
            Self::validate(&config, &obs, steps.unwrap_or(config.steps))
                .map_err(|e| Error::new(e.kind, format!("{}: {e}", file.display())))?;
        }
        Ok(())
    }

    fn validate(c: &Config, obs: &Observation, steps: usize) -> Result<()> {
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
        self.infer_with(obs, options, &Off, None)
    }

    /// Run one observation and collect a detailed profile of its vision stage.
    pub fn infer_profiled(
        &mut self,
        obs: &Observation,
        options: InferenceOptions,
    ) -> Result<(ActionChunk, VisionProfile)> {
        let profile = VisionProfile::default();
        let chunk = self.infer_with(obs, options, &profile, None)?;
        Ok((chunk, profile))
    }

    /// Materialize the inputs and reference outputs of the flow graphs, outside measurements.
    pub fn trace_flow(&mut self, obs: &Observation, options: InferenceOptions) -> Result<(ActionChunk, FlowTrace)> {
        let mut trace = FlowTrace::default();
        let chunk = self.infer_with(obs, options, &Off, Some(&mut trace))?;
        Ok((chunk, trace))
    }

    fn infer_with(
        &mut self,
        obs: &Observation,
        options: InferenceOptions,
        profile: &impl Measure,
        mut trace: Option<&mut FlowTrace>,
    ) -> Result<ActionChunk> {
        let c = &self.config;
        let steps = options.steps.unwrap_or(c.steps);
        Self::validate(c, obs, steps)?;
        let start = Instant::now();
        let mut t = Timing::default();
        let mut timings = Vec::with_capacity(steps + 3);
        let mut runner = Runner {
            c,
            layout: &self.layout,
            host: &self.host,
            token_embed: self.token_embed.as_ref(),
            projections: self.projections.as_mut(),
            exact: self.exact_host_math,
            attention: trace.as_ref().map(|_| Default::default()),
        };
        let stage = Instant::now();
        let mut prefix = runner.vision_cameras(&obs.cameras, &mut t, profile)?;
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
        if let Some(trace) = trace.as_deref_mut() {
            trace.noise.clone_from(&x);
            trace.scale.extend_from_slice(&self.host[self.layout.action_scale]);
            trace.offset.extend_from_slice(&self.host[self.layout.action_offset]);
        }
        euler(
            &mut x,
            steps,
            |time, x, t| {
                let v = runner.velocity(x, time, &cache, &rope, prefix_rows, t, trace.as_deref_mut())?;
                if let Some(trace) = trace.as_deref_mut() {
                    trace.velocity.extend_from_slice(&v);
                }
                Ok(v)
            },
            |step, time| timings.push(StageTiming { stage: Stage::Denoise(step + 1), time }),
        )?;
        if let (Some(trace), Some(rows)) = (trace, runner.attention) {
            trace.attention = rows;
        }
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
    token_embed: Option<&'a Table16>,
    projections: &'a mut dyn Projections,
    exact: bool,
    attention: Option<std::collections::BTreeMap<String, Vec<f32>>>,
}

impl Runner<'_> {
    fn project(&mut self, id: OpId, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        self.project_with(id, x, timing, &Off)
    }

    fn project_with(&mut self, id: OpId, x: &[f32], timing: &mut Timing, p: &impl Measure) -> Result<Vec<f32>> {
        let op = &self.layout.ops[id];
        debug_assert!(!x.is_empty() && x.len().is_multiple_of(op.input));
        // INT8 encoding turns NaN into an ordinary code, so it has to stop here and not at the final actions.
        if !vector::all_finite(x) {
            return Err(Error::runtime(format!("non-finite input to {}", op.name)));
        }
        let mut output = p.project(self.projections, id, op, x, timing)?;
        if !vector::all_finite(&output) {
            return Err(Error::runtime(format!("non-finite output of {}", op.name)));
        }
        // Unfused row graphs are bias-free on both passes. Add the host bias once to the combined result.
        // In Step A mode every linear graph folds its bias into the M1A hardware prefix.
        if !self.projections.step_a()
            && let Some(id) = op.bias
        {
            p.measure(Phase::Copy, || add_rows(&mut output, &self.host[id]));
        }
        if let Some(rows) = &mut self.attention
            && matches!(
                op.name.as_str(),
                "vision_00_qkv" | "prefix_00_qkv" | "expert_00_qkv" | "expert_01_q" | "expert_01_k" | "expert_01_v"
            )
            && !rows.contains_key(&op.name)
        {
            rows.insert(op.name.clone(), output.clone());
        }
        Ok(output)
    }

    fn project_residual(&mut self, id: OpId, x: &[f32], residual: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        self.project_residual_with(id, x, residual, timing, &Off)
    }

    fn project_residual_with(
        &mut self,
        id: OpId,
        x: &[f32],
        residual: &[f32],
        timing: &mut Timing,
        p: &impl Measure,
    ) -> Result<Vec<f32>> {
        let op = &self.layout.ops[id];
        debug_assert!(!x.is_empty() && x.len().is_multiple_of(op.input));
        if !vector::all_finite(x) || !vector::all_finite(residual) {
            return Err(Error::runtime(format!("non-finite input to {}", op.name)));
        }
        let output = p.project_residual(self.projections, id, op, x, residual, timing)?;
        if !vector::all_finite(&output) {
            return Err(Error::runtime(format!("non-finite output of {}", op.name)));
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

    fn norm_into(&self, x: &[f32], out: &mut [f32], norm: &Norm, eps: f32, p: &impl Measure) {
        if let Some(id) = norm.bias {
            let w = &self.host[norm.weight];
            let b = &self.host[id];
            p.measure(Phase::Norm, || {
                out.par_chunks_exact_mut(w.len()).zip(x.par_chunks_exact(w.len())).with_min_len(8).for_each(
                    |(out, row)| {
                        layer_norm_into(row, out, w, b, eps);
                    },
                );
            });
        } else {
            p.measure(Phase::Copy, || out.copy_from_slice(x));
            p.measure(Phase::Norm, || self.norm(out, norm, eps));
        }
    }

    fn ffn(&mut self, ffn: &Ffn, x: &[f32], timing: &mut Timing) -> Result<Vec<f32>> {
        self.ffn_with(ffn, x, timing, &Off)
    }

    fn ffn_with(&mut self, ffn: &Ffn, x: &[f32], timing: &mut Timing, p: &impl Measure) -> Result<Vec<f32>> {
        if self.projections.fused(ffn.fused) {
            return self.project_with(ffn.fused, x, timing, p);
        }
        let mut up = self.project_with(ffn.up, x, timing, p)?;
        if ffn.split == 0 {
            p.measure(Phase::Gelu, || vector::gelu(&mut up, self.exact));
            return self.project_with(ffn.down, &up, timing, p);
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
        self.project_with(ffn.down, &hidden, timing, p)
    }

    fn ffn_residual_with(&mut self, ffn: &Ffn, x: &[f32], timing: &mut Timing, p: &impl Measure) -> Result<Vec<f32>> {
        if self.projections.fused(ffn.fused) {
            return self.project_with(ffn.fused, x, timing, p);
        }
        let mut up = self.project_with(ffn.up, x, timing, p)?;
        if ffn.split == 0 {
            p.measure(Phase::Gelu, || vector::gelu(&mut up, self.exact));
            return self.project_residual_with(ffn.down, &up, x, timing, p);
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
        self.project_residual_with(ffn.down, &hidden, x, timing, p)
    }

    fn finish_layer(
        &mut self,
        x: &mut [f32],
        layer: &Layer,
        attention: &[f32],
        eps: f32,
        t: &mut Timing,
        p: &impl Measure,
    ) -> Result<()> {
        let mut residual = self.project_with(layer.out, attention, t, p)?;
        p.measure(Phase::Residual, || add_residual(x, &residual, None));
        self.norm_into(x, &mut residual, &layer.ffn_norm, eps, p);
        let delta = self.ffn_with(&layer.ffn, &residual, t, p)?;
        p.measure(Phase::Residual, || add_residual(x, &delta, None));
        Ok(())
    }

    fn vision_cameras(&mut self, images: &[Image], t: &mut Timing, p: &impl Measure) -> Result<Vec<f32>> {
        let mut tokens = Vec::new();
        for image in images {
            tokens.extend(self.vision(image, t, p)?);
        }
        Ok(tokens)
    }

    fn vision(&mut self, image: &Image, t: &mut Timing, p: &impl Measure) -> Result<Vec<f32>> {
        let c = self.c;
        let layout = self.layout;
        if self.projections.step_a() {
            let input = p.measure(Phase::Patches, || patches_raw(image, c));
            let mut x = self.project_residual_with(layout.patches, &input, &self.host[layout.vision_pos], t, p)?;
            drop(input);
            let heads = Heads { q: c.vision_heads, kv: c.vision_heads, dim: c.vision.width / c.vision_heads };
            for layer in &layout.vision {
                let qkv = self.project_with(layer.qkv, &x, t, p)?;
                let att = math::attend_vision(&qkv, heads, self.exact, p);
                drop(qkv);
                x = self.project_residual_with(layer.out, &att, &x, t, p)?;
                x = self.ffn_residual_with(&layer.ffn, &x, t, p)?;
            }
            let tokens = p.measure(Phase::Shuffle, || shuffle(x, c.grid(), c.vision.width, c.shuffle));
            return self.project_with(layout.connector, &tokens, t, p);
        }
        let input = p.measure(Phase::Patches, || patches(image, c));
        let mut x = self.project_with(layout.patches, &input, t, p)?;
        drop(input);
        p.measure(Phase::Residual, || add_residual(&mut x, &self.host[layout.vision_pos], None));
        let heads = Heads { q: c.vision_heads, kv: c.vision_heads, dim: c.vision.width / c.vision_heads };
        let mut normed = p.measure(Phase::Copy, || vec![0.0; x.len()]);
        for layer in &layout.vision {
            self.norm_into(&x, &mut normed, &layer.attn_norm, c.vision.eps, p);
            let qkv = self.project_with(layer.qkv, &normed, t, p)?;
            let att = math::attend_vision(&qkv, heads, self.exact, p);
            drop(qkv);
            self.finish_layer(&mut x, layer, &att, c.vision.eps, t, p)?;
        }
        p.measure(Phase::Norm, || self.norm(&mut x, &layout.vision_norm, c.vision.eps));
        let tokens = p.measure(Phase::Shuffle, || shuffle(x, c.grid(), c.vision.width, c.shuffle));
        let mut image_tokens = self.project_with(layout.connector, &tokens, t, p)?;
        p.measure(Phase::Scale, || image_tokens.iter_mut().for_each(|v| *v *= c.image_gain));
        Ok(image_tokens)
    }

    fn embed_prefix(&mut self, obs: &Observation, prefix: &mut Vec<f32>, t: &mut Timing) -> Result<()> {
        let c = self.c;
        let w = c.prefix.width;
        if self.projections.step_a() {
            prefix.extend(self.projections.embed_tokens(&obs.tokens, w, t)?);
            if let Some(state) = &self.layout.state {
                let mut input = vec![0.0; c.state_pad];
                input[..obs.state.len()].copy_from_slice(&obs.state);
                prefix.extend(self.project(state.op, &input, t)?);
            }
            return Ok(());
        }
        if let Some(table) = self.token_embed {
            for &token in &obs.tokens {
                prefix.extend(table.row(token as usize).iter().map(|&v| bf16(v) * c.text_gain));
            }
        } else {
            let table = &self.host[self.layout.token_embed];
            for &token in &obs.tokens {
                let at = token as usize * w;
                prefix.extend(table[at..at + w].iter().map(|v| v * c.text_gain));
            }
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
        let mut normed = Vec::with_capacity(if self.projections.step_a() { 0 } else { x.len() });
        for (i, layer) in layout.prefix.iter().enumerate() {
            let mut qkv = if self.projections.step_a() {
                self.project(layer.qkv, &x, t)?
            } else {
                normed.clone_from(&x);
                self.norm(&mut normed, &layer.attn_norm, c.prefix.eps);
                self.project(layer.qkv, &normed, t)?
            };
            let (att, kv) = attend_qkv(&mut qkv, h, rope, None, mask, self.exact);
            if self.projections.step_a() {
                x = self.project_residual(layer.out, &att, &x, t)?;
                x = self.ffn_residual_with(&layer.ffn, &x, t, &Off)?;
            } else {
                self.finish_layer(&mut x, layer, &att, c.prefix.eps, t, &Off)?;
            }
            if cache.len() < layout.expert.len() && c.prefix_layer(cache.len()) == i {
                match layout.expert[cache.len()].attention {
                    ExpertAttention::Joint(_) => cache.push(kv),
                    ExpertAttention::Cross { key, value, .. } => {
                        // Only cross-attention needs contiguous projected K and V.
                        let width = h.key_value();
                        let mut rows = Vec::with_capacity(kv.rows * width);
                        let gather = |rows: &mut Vec<f32>, at: usize| {
                            rows.clear();
                            for row in qkv.chunks_exact(h.query() + 2 * width) {
                                rows.extend_from_slice(&row[at..at + width]);
                            }
                        };
                        gather(&mut rows, h.query());
                        let key = self.project(key, &rows, t)?;
                        gather(&mut rows, h.query() + width);
                        let value = self.project(value, &rows, t)?;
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
        trace: Option<&mut FlowTrace>,
    ) -> Result<Vec<f32>> {
        let c = self.c;
        let layout = self.layout;
        let w = c.expert.width;
        let h = c.heads;
        let mut x = self.project(layout.action_in, noisy, t)?;
        let mut cond = time_embedding(time, w, c.min_period, c.max_period);
        if let Some(trace) = trace {
            trace.projected.extend_from_slice(&x);
            trace.time_rows.extend_from_slice(&cond);
        }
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
        let mut normed = Vec::with_capacity(if self.projections.step_a() { 0 } else { x.len() });
        for (layer, prefix) in layout.expert.iter().zip(cache) {
            let (att, gate) = if self.projections.step_a() {
                let att = match layer.attention {
                    ExpertAttention::Cross { query, .. } => {
                        let mut q = self.project(query, &x, t)?;
                        // Cross-attention uses positions relative to the start of the suffix.
                        rotate(&mut q, h.query(), h.dim, rope);
                        attend(&q, h, None, prefix, Mask::Full, self.exact)
                    }
                    ExpertAttention::Joint(qkv) => {
                        let mut rows = self.project(qkv, &x, t)?;
                        attend_qkv(&mut rows, h, &rope[prefix_rows..], Some(prefix), mask, self.exact).0
                    }
                };
                (att, None)
            } else {
                normed.clone_from(&x);
                let gate = self.conditioned_norm(&mut normed, &layer.attn_norm, &cond, t)?;
                let att = match layer.attention {
                    ExpertAttention::Cross { query, .. } => {
                        let mut q = self.project(query, &normed, t)?;
                        // Cross-attention uses positions relative to the start of the suffix.
                        rotate(&mut q, h.query(), h.dim, rope);
                        attend(&q, h, None, prefix, Mask::Full, self.exact)
                    }
                    ExpertAttention::Joint(qkv) => {
                        let mut rows = self.project(qkv, &normed, t)?;
                        attend_qkv(&mut rows, h, &rope[prefix_rows..], Some(prefix), mask, self.exact).0
                    }
                };
                (att, gate)
            };
            if self.projections.step_a() {
                x = self.project_residual(layer.out, &att, &x, t)?;
                x = self.ffn_residual_with(&layer.ffn, &x, t, &Off)?;
            } else {
                let mut delta = self.project(layer.out, &att, t)?;
                add_residual(&mut x, &delta, gate.as_deref());
                delta.copy_from_slice(&x);
                let gate = self.conditioned_norm(&mut delta, &layer.ffn_norm, &cond, t)?;
                let delta = self.ffn(&layer.ffn, &delta, t)?;
                add_residual(&mut x, &delta, gate.as_deref());
            }
        }
        if !self.projections.step_a() {
            self.conditioned_norm(&mut x, &layout.expert_norm, &cond, t)?;
        }
        self.project(layout.action_out, &x, t)
    }

    fn time_mlp(&mut self, x: &[f32], t: &mut Timing) -> Result<Vec<f32>> {
        let mut hidden = self.project(self.layout.time_in, x, t)?;
        hidden.iter_mut().for_each(|v| *v = silu(*v));
        self.project(self.layout.time_out, &hidden, t)
    }
}

fn add_rows(x: &mut [f32], broadcast: &[f32]) {
    if x.len() >= 256 * 1024 {
        x.par_chunks_exact_mut(broadcast.len()).with_min_len(16).for_each(|row| add(row, broadcast));
    } else {
        for row in x.chunks_exact_mut(broadcast.len()) {
            add(row, broadcast);
        }
    }
}

fn add_residual(x: &mut [f32], delta: &[f32], gate: Option<&[f32]>) {
    if let Some(gate) = gate {
        for ((x, &d), &g) in x.iter_mut().zip(delta).zip(gate.iter().cycle()) {
            *x += d * g;
        }
    } else if x.len().min(delta.len()) >= 256 * 1024 {
        x.par_chunks_mut(16 * 1024).zip(delta.par_chunks(16 * 1024)).for_each(|(x, delta)| add(x, delta));
    } else {
        add(x, delta);
    }
}

#[inline]
fn add(x: &mut [f32], delta: &[f32]) {
    for (x, &d) in x.iter_mut().zip(delta) {
        *x += d;
    }
}

impl FlowTrace {
    /// Independent reference for the first vision and prefix attention,
    /// and the first joint and cross layers at the first Euler step.
    #[doc(hidden)]
    pub fn attention_reference(&self) -> (Vec<f32>, Vec<f32>) {
        let r = &self.attention;
        let h = Heads { q: 15, kv: 5, dim: 64 };
        let vh = Heads { q: 12, kv: 12, dim: 64 };
        let mut p = r["prefix_00_qkv"].clone();
        let mut j = r["expert_00_qkv"].clone();
        let mut c = r["expert_01_q"].clone();
        let rows = p.len() / 1600;
        let rope = rope_table(64, 10000., rows + 50);
        let mut out = math::attend_vision(&r["vision_00_qkv"], vh, true, &Off);
        let (a, kv) = attend_qkv(&mut p, h, &rope, None, Mask::StateLast, true);
        out.extend(a);
        out.extend(attend_qkv(&mut j, h, &rope[rows..], Some(&kv), Mask::Causal, true).0);
        let pair = Kv::new(&r["expert_01_k"], &r["expert_01_v"], h);
        rotate(&mut c, 960, 64, &rope);
        out.extend(attend(&c, h, None, &pair, Mask::Full, true));
        let table = rope.into_iter().flat_map(|r| r.cos.into_iter().chain(r.sin)).collect();
        (out, table)
    }
}
