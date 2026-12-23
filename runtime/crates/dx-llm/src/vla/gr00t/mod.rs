// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! GR00T-N1.7 flow policy: Qwen3-VL vision tower with DeepStack, a 16-layer Qwen3-VL text model,
//! VL self-attention, embodiment state/action heads and a 32-block alternating VL DiT.
//!
//! Every weight matmul is a projection group (`pack.rs`); attention, norms, activations, rotary
//! embeddings and the Euler update run on the host. The time path (TimestepEncoder, every AdaLN
//! modulation and the output modulation) runs once per chunk for all steps, and the DiT's
//! cross-attention keys and values once per observation.

mod case;
mod math;
mod pack;
#[cfg(test)]
mod tests;

use super::observation::fingerprint;
use super::pack::{Norm, OpId, Tensors};
use super::projection::{DeviceProjections, Matrices, Projections};
use super::{ActionChunk, InferenceOptions, Stage, StageTiming, Weights, seeded_noise};
use crate::call_list::{Part, ReplayOptions, ReplayReport};
use crate::kernels::bf16;
use crate::pack::Table16;
use crate::vlm::math::{gelu_tanh, silu};
use crate::{Error, Result, Timing, ms};
use math::{Operand, Rotary, attention, gelu_erf, layer_norm, rms_norm};
use pack::{Config, DitAttention, Layout};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

/// The DiT's output norm uses a fixed epsilon.
const NORM_OUT_EPS: f32 = 1e-6;

/// One GR00T-N1.7 observation.
#[derive(Clone, Debug)]
pub struct Gr00tObservation {
    /// Normalized patch rows of all images in prompt order, each image in merge-block order
    /// ([`Gr00t::patches`]).
    pub patches: Vec<f32>,
    /// Patch rows and columns of each image.
    pub grids: Vec<[usize; 2]>,
    /// Prompt token IDs with one image token per merged patch.
    pub tokens: Vec<u32>,
    /// Normalized state, padded to the pack's state width.
    pub state: Vec<f32>,
    pub embodiment: u32,
    /// Optional fixed noise [horizon, action].
    pub noise: Option<Vec<f32>>,
}

impl Gr00tObservation {
    /// Normalize an RGB HWC frame to CHW pixels (Qwen3-VL normalization, (x / 255 - 0.5) / 0.5).
    pub fn pixels_from_rgb(height: usize, width: usize, rgb: &[u8]) -> Result<Vec<f32>> {
        if rgb.len() != height * width * 3 {
            return Err(Error::invalid("expected an RGB frame of the given size"));
        }
        let mut out = vec![0.0; rgb.len()];
        for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                out[c * height * width + i] = (f32::from(px[c]) / 255.0 - 0.5) / 0.5;
            }
        }
        Ok(out)
    }
}

/// The projections of a pack, for tests of the graph path.
#[cfg(test)]
pub(super) fn layout(pack: &Path) -> Result<Layout> {
    Ok(Layout::new(&Config::open(&pack.join("vla.txt"))?))
}

#[derive(Debug)]
pub struct Gr00t {
    config: Config,
    layout: Layout,
    host: Tensors,
    token_embed: Option<Table16>,
    projections: Box<dyn Projections>,
}

/// Position rows and rotary tables of one image size.
struct ImagePlan {
    grid: [usize; 2],
    positions: Vec<f32>,
    rotary: Rotary,
}

impl Gr00t {
    /// Whether `pack` holds a GR00T model, by the `model` line of its `vla.txt`.
    pub fn is_pack(pack: &Path) -> Result<bool> {
        let path = pack.join("vla.txt");
        let text = std::fs::read_to_string(&path).map_err(|e| super::pack::file_error(&path, &e))?;
        Ok(super::pack::records(&text).any(|(_, fields)| fields == ["model", "gr00t-n1.7"]))
    }

    pub fn open(pack: &Path, weights: Weights<'_>) -> Result<Self> {
        let config = Config::open(&pack.join("vla.txt"))?;
        let layout = Layout::new(&config);
        let bf16_path = pack.join("token_embed.bf16");
        let token_embed =
            bf16_path.exists().then(|| Table16::open(&bf16_path, config.vocab, config.text_width)).transpose()?;
        // BF16 with all exponent bits set is an infinity or NaN.
        if token_embed.as_ref().is_some_and(|t| t.all().par_iter().any(|&v| v & 0x7f80 == 0x7f80)) {
            return Err(Error::invalid(format!("{}: a token embedding is not finite", bf16_path.display())));
        }
        let host = Tensors::open(
            &pack.join("host.f32"),
            layout.host.iter().enumerate().map(|(i, (name, count))| {
                (name.as_str(), if token_embed.is_some() && i == layout.token_embed { 0 } else { *count })
            }),
        )?;
        let projections: Box<dyn Projections> = match weights {
            Weights::HostFp32(file) => Box::new(Matrices::open(file, &layout.ops, |_, _| true)?),
            Weights::Graphs(dir) => Box::new(DeviceProjections::open(pack, dir, &layout)?),
            Weights::Emulated(dir) => Box::new(DeviceProjections::emulated(pack, dir, &layout)?),
        };
        Ok(Self { config, layout, host, token_embed, projections })
    }

    pub fn horizon(&self) -> usize {
        self.config.horizon
    }

    pub fn action_dim(&self) -> usize {
        self.config.action
    }

    /// Values per patch row.
    pub fn patch_features(&self) -> usize {
        self.config.patch_features()
    }

    /// Patch rows of one normalized CHW image [3, height, width] for [`Gr00tObservation::patches`].
    pub fn patches(&self, pixels: &[f32], size: [usize; 2]) -> Result<(Vec<f32>, [usize; 2])> {
        let c = &self.config;
        let block = c.patch * c.merge;
        if size.iter().any(|&s| !(1..=4096).contains(&s) || !s.is_multiple_of(block))
            || pixels.len() != 3 * size[0] * size[1]
        {
            return Err(Error::invalid(format!("expected CHW pixels with sides that are multiples of {block}")));
        }
        Ok((math::patchify(pixels, size, c.patch, c.merge, c.temporal), size.map(|s| s / c.patch)))
    }

    /// The embodiment's index and the text position of every token.
    fn validate(&self, obs: &Gr00tObservation, steps: usize) -> Result<(usize, Vec<[usize; 3]>)> {
        let c = &self.config;
        let side = 1..=pack::MAX_PATCHES;
        let grids_ok = (1..=pack::MAX_PATCHES).contains(&obs.grids.len())
            && obs.grids.iter().flatten().all(|s| side.contains(s) && s.is_multiple_of(c.merge));
        let patches = if grids_ok { obs.grids.iter().map(|g| g[0] * g[1]).sum() } else { 0 };
        let merged: Vec<_> = obs.grids.iter().map(|g| g.map(|s| s / c.merge)).collect();
        let positions = if grids_ok { math::prompt_positions(&obs.tokens, c.image_token, &merged) } else { None };
        let embodiment = self.layout.embodiments.iter().position(|e| e.id == obs.embodiment);
        if !(1..=super::MAX_STEPS).contains(&steps)
            || !(1..=pack::MAX_PATCHES).contains(&patches)
            || obs.patches.len() != patches * c.patch_features()
            || obs.patches.iter().any(|x| !x.is_finite())
            || obs.tokens.len() > c.tokens
            || obs.tokens.iter().any(|&t| t as usize >= c.vocab)
            || obs.state.len() != c.state
            || obs.state.iter().any(|x| !x.is_finite())
            || obs.noise.as_ref().is_some_and(|x| x.len() != c.horizon * c.action || x.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::invalid("observation geometry or values do not match the GR00T-N1.7 pack"));
        }
        let positions =
            positions.ok_or_else(|| Error::invalid("the image tokens of the prompt do not match the images"))?;
        let embodiment =
            embodiment.ok_or_else(|| Error::invalid(format!("embodiment {} is not in the pack", obs.embodiment)))?;
        Ok((embodiment, positions))
    }

    /// [`Self::infer`], with every graph submission and the hashes of its outputs written to a call
    /// list in `dir` ([`crate::call_list`]). A run that fails leaves no list. Needs graphs with
    /// host-encoded INT8 inputs, on the card or emulated.
    pub fn infer_recorded(
        &mut self,
        obs: &Gr00tObservation,
        options: InferenceOptions,
        dir: &Path,
    ) -> Result<ActionChunk> {
        let parts = self.layout.ops.iter().map(|op| part(&op.name)).collect();
        self.projections.record(dir, parts)?;
        let chunk = self.infer(obs, options);
        self.projections.end_recording(chunk.is_ok())?;
        chunk
    }

    /// Submit the calls recorded in `dir` to the graphs in use and compare the outputs. Once the
    /// file `stop` exists, the replay ends with an error before its next call.
    pub fn replay(&mut self, dir: &Path, options: ReplayOptions, stop: Option<&Path>) -> Result<ReplayReport> {
        self.projections.replay(dir, options, stop)
    }

    /// What the loaded graphs take on the device; none without a device.
    pub fn residency(&self) -> Option<dx_rt::Residency> {
        self.projections.residency()
    }

    pub fn infer(&mut self, obs: &Gr00tObservation, options: InferenceOptions) -> Result<ActionChunk> {
        let steps = options.steps.unwrap_or(self.config.steps);
        let (embodiment, prompt) = self.validate(obs, steps)?;
        let start = Instant::now();
        let mut runner = Runner {
            c: &self.config,
            layout: &self.layout,
            host: &self.host,
            token_embed: self.token_embed.as_ref(),
            projections: self.projections.as_mut(),
        };
        let mut timings = Vec::with_capacity(steps + 3);
        let stage = Instant::now();
        let mut t = Timing::default();
        let (image, deepstack) = runner.vision(&obs.patches, &obs.grids, &mut t)?;
        t.wall = ms(stage);
        timings.push(StageTiming { stage: Stage::Vision, time: t });

        let stage = Instant::now();
        let mut t = Timing::default();
        let features = runner.text(&obs.tokens, &prompt, &image, &deepstack, &mut t)?;
        let vl = runner.vl(features, &mut t)?;
        let mask: Vec<bool> = obs.tokens.iter().map(|&id| id == runner.c.image_token).collect();
        let kv = runner.project(runner.layout.kv, &vl, &mut t)?;
        let modulation = runner.time(steps, &mut t)?;
        let state = runner.state(embodiment, &obs.state, &mut t)?;
        t.wall = ms(stage);
        timings.push(StageTiming { stage: Stage::Prefix, time: t });

        let c = runner.c;
        let mut x = obs.noise.clone().unwrap_or_else(|| seeded_noise(options.seed, c.horizon * c.action));
        let noise_fingerprint = fingerprint(x.iter().flat_map(|v| v.to_le_bytes()));
        let dt = 1.0 / steps as f32;
        let width = 2 * c.dit_width * (c.dit_layers + 1);
        for step in 0..steps {
            let stage = Instant::now();
            let mut t = Timing::default();
            let flow = Flow { time: c.bucket(step, steps), modulation: &modulation[step * width..][..width] };
            let v = runner.velocity(embodiment, &x, &state, &kv, &mask, flow, &mut t)?;
            for (x, v) in x.iter_mut().zip(v) {
                *x += dt * v;
            }
            t.wall = ms(stage);
            timings.push(StageTiming { stage: Stage::Denoise(step + 1), time: t });
        }
        if !sound(&x) {
            return Err(Error::runtime("non-finite action chunk"));
        }
        let time = Timing {
            wall: ms(start),
            device: timings.iter().map(|s| s.time.device).sum(),
            runtime: timings.iter().map(|s| s.time.runtime).sum(),
            ..Timing::default()
        };
        timings.push(StageTiming { stage: Stage::Total, time });
        Ok(ActionChunk { actions: x, action_dim: c.action, noise_fingerprint, steps, timings })
    }
}

/// The part of the model a projection belongs to, by its name.
fn part(op: &str) -> Part {
    match op.as_bytes()[0] {
        b'v' => Part::Vision,
        b'l' => Part::Lm,
        b's' => Part::Vl,
        b'e' => Part::Head,
        _ => Part::Dit,
    }
}

#[derive(Clone, Copy)]
struct Flow<'a> {
    time: f32,
    /// This step's AdaLN (scale, shift) per block, then the output (shift, scale).
    modulation: &'a [f32],
}

struct Runner<'a> {
    c: &'a Config,
    layout: &'a Layout,
    host: &'a Tensors,
    token_embed: Option<&'a Table16>,
    projections: &'a mut dyn Projections,
}

fn add(x: &mut [f32], delta: &[f32]) {
    x.par_iter_mut().zip(delta.par_iter()).for_each(|(x, &d)| *x += d);
}

fn map(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    x.par_iter_mut().for_each(|v| *v = f(*v));
}

/// Keeps NaN, unlike `max(0.0)`.
fn relu(v: f32) -> f32 {
    if v < 0.0 { 0.0 } else { v }
}

/// Whether every value has a finite square. NaN, infinities and values such as 1e30 fail: norms and
/// softmax would turn them into ordinary numbers.
fn sound(x: &[f32]) -> bool {
    x.par_iter().all(|v| (v * v).is_finite())
}

/// `x * (1 + scale) + shift` on every `width` row.
fn modulate(x: &mut [f32], width: usize, scale: &[f32], shift: &[f32]) {
    x.par_chunks_exact_mut(width).for_each(|row| {
        for ((v, &a), &b) in row.iter_mut().zip(scale).zip(shift) {
            *v = *v * (1.0 + a) + b;
        }
    });
}

impl Runner<'_> {
    fn project(&mut self, id: OpId, x: &[f32], t: &mut Timing) -> Result<Vec<f32>> {
        let op = &self.layout.ops[id];
        debug_assert!(!x.is_empty() && x.len().is_multiple_of(op.input));
        if !sound(x) {
            return Err(Error::runtime(format!("the input of {} is not finite or overflows", op.name)));
        }
        let mut y = self.projections.run(id, op, x, t)?;
        if let Some(b) = op.bias {
            let b = &self.host[b];
            y.par_chunks_exact_mut(b.len()).for_each(|row| row.iter_mut().zip(b).for_each(|(v, &b)| *v += b));
        }
        if !sound(&y) {
            return Err(Error::runtime(format!("the output of {} is not finite or overflows", op.name)));
        }
        Ok(y)
    }

    fn affine(&self, norm: &Norm) -> Option<(&[f32], &[f32])> {
        Some((&self.host[norm.weight], &self.host[norm.bias?]))
    }

    fn vision(&mut self, patches: &[f32], grids: &[[usize; 2]], t: &mut Timing) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let (c, layout) = (self.c, self.layout);
        let v = c.vision_width;
        let heads = c.vision_heads;
        let dim = v / heads;
        let mut plans: Vec<ImagePlan> = Vec::new();
        // Each image's plan and first patch row.
        let mut images = Vec::with_capacity(grids.len());
        let mut first = 0;
        for &grid in grids {
            let plan = plans.iter().position(|p| p.grid == grid).unwrap_or_else(|| {
                let table = &self.host[layout.pos_table];
                plans.push(ImagePlan {
                    grid,
                    positions: math::resample_positions(table, c.pos_grid, v, grid, c.merge),
                    rotary: Rotary::vision(&math::patch_positions(grid, c.merge), dim, 10000.0),
                });
                plans.len() - 1
            });
            images.push((plan, first));
            first += grid[0] * grid[1];
        }
        let mut x = self.project(layout.patch, patches, t)?;
        for &(plan, first) in &images {
            let p = &plans[plan].positions;
            add(&mut x[first * v..][..p.len()], p);
        }
        let mut deepstack = Vec::with_capacity(c.deepstack.len());
        for (i, block) in layout.vision.iter().enumerate() {
            let mut h = x.clone();
            layer_norm(&mut h, v, self.affine(&block.norm1), c.vision_eps);
            let mut qkv = self.project(block.qkv, &h, t)?;
            // Patches attend within their own image only.
            let mut att = Vec::with_capacity(x.len());
            for &(plan, first) in &images {
                let ImagePlan { grid, rotary, .. } = &plans[plan];
                let rows = &mut qkv[first * 3 * v..][..grid[0] * grid[1] * 3 * v];
                rotary.apply(rows, 3 * v, 0, 2 * heads);
                let op = |offset| Operand { data: rows, stride: 3 * v, offset };
                att.extend(attention(op(0), op(v), op(2 * v), (heads, heads, dim), |_, _| true));
            }
            add(&mut x, &self.project(block.proj, &att, t)?);
            h.copy_from_slice(&x);
            layer_norm(&mut h, v, self.affine(&block.norm2), c.vision_eps);
            let mut up = self.project(block.fc1, &h, t)?;
            map(&mut up, gelu_tanh);
            add(&mut x, &self.project(block.fc2, &up, t)?);
            if let Some(j) = c.deepstack.iter().position(|&l| l == i) {
                deepstack.push(self.merge(&layout.deepstack[j], &x, t)?);
            }
        }
        let image = self.merge(&layout.merger, &x, t)?;
        Ok((image, deepstack))
    }

    fn merge(&mut self, m: &pack::Merger, x: &[f32], t: &mut Timing) -> Result<Vec<f32>> {
        let c = self.c;
        let merged = c.vision_width * c.merge.pow(2);
        // Consecutive patches of one merge block are adjacent rows, so the merge is a reshape.
        let mut h = x.to_vec();
        layer_norm(&mut h, if m.post_shuffle { merged } else { c.vision_width }, self.affine(&m.norm), c.vision_eps);
        let mut up = self.project(m.fc1, &h, t)?;
        map(&mut up, gelu_erf);
        self.project(m.fc2, &up, t)
    }

    fn text(
        &mut self,
        tokens: &[u32],
        positions: &[[usize; 3]],
        image: &[f32],
        deepstack: &[Vec<f32>],
        t: &mut Timing,
    ) -> Result<Vec<f32>> {
        let (c, layout) = (self.c, self.layout);
        let w = c.text_width;
        let n = tokens.len();
        let mut x = Vec::with_capacity(n * w);
        let mut image_rows = image.chunks_exact(w);
        let mut slots = Vec::with_capacity(image.len() / w);
        for (i, &id) in tokens.iter().enumerate() {
            if id == c.image_token {
                x.extend_from_slice(image_rows.next().ok_or_else(|| Error::runtime("missing image rows"))?);
                slots.push(i);
            } else if let Some(table) = self.token_embed {
                x.extend(table.row(id as usize).iter().map(|&b| bf16(b)));
            } else {
                x.extend_from_slice(&self.host[layout.token_embed][id as usize * w..][..w]);
            }
        }
        let rope = Rotary::text(positions, c.text_dim, c.text_theta, c.mrope);
        let (q, kv, dim) = (c.text_query(), c.text_kv(), c.text_dim);
        let stride = q + 2 * kv;
        for (l, layer) in layout.text.iter().enumerate() {
            let mut h = x.clone();
            rms_norm(&mut h, w, &self.host[layer.input_norm], c.text_eps);
            let mut qkv = self.project(layer.qkv, &h, t)?;
            let (qn, kn) = (&self.host[layer.q_norm], &self.host[layer.k_norm]);
            qkv.par_chunks_exact_mut(stride).for_each(|row| {
                for (i, head) in row[..q + kv].chunks_exact_mut(dim).enumerate() {
                    math::rms_row(head, if i < c.text_heads { qn } else { kn }, c.text_eps);
                }
            });
            rope.apply(&mut qkv, stride, 0, c.text_heads + c.text_kv_heads);
            let op = |offset| Operand { data: &qkv, stride, offset };
            let att = attention(op(0), op(q), op(q + kv), (c.text_heads, c.text_kv_heads, dim), |i, j| j <= i);
            add(&mut x, &self.project(layer.o, &att, t)?);
            h.copy_from_slice(&x);
            rms_norm(&mut h, w, &self.host[layer.post_norm], c.text_eps);
            let gu = self.project(layer.gate_up, &h, t)?;
            let f = c.text_ffn;
            let mut hidden = vec![0.0; n * f];
            hidden.par_chunks_exact_mut(f).zip(gu.par_chunks_exact(2 * f)).for_each(|(y, row)| {
                let (gate, up) = row.split_at(f);
                for ((y, &g), &u) in y.iter_mut().zip(gate).zip(up) {
                    *y = silu(g) * u;
                }
            });
            add(&mut x, &self.project(layer.down, &hidden, t)?);
            if let Some(ds) = deepstack.get(l) {
                for (k, &slot) in slots.iter().enumerate() {
                    add(&mut x[slot * w..][..w], &ds[k * w..][..w]);
                }
            }
        }
        rms_norm(&mut x, w, &self.host[layout.text_norm], c.text_eps);
        Ok(x)
    }

    fn vl(&mut self, mut x: Vec<f32>, t: &mut Timing) -> Result<Vec<f32>> {
        let (c, layout) = (self.c, self.layout);
        let w = c.vl_width;
        layer_norm(&mut x, w, self.affine(&layout.vlln), c.vl_eps);
        for block in &layout.vl {
            let mut h = x.clone();
            layer_norm(&mut h, w, self.affine(&block.norm1), c.vl_eps);
            let qkv = self.project(block.qkv, &h, t)?;
            let op = |offset| Operand { data: &qkv, stride: 3 * w, offset };
            let att = attention(op(0), op(w), op(2 * w), (c.vl_heads, c.vl_heads, c.vl_dim), |_, _| true);
            add(&mut x, &self.project(block.out, &att, t)?);
            h.copy_from_slice(&x);
            layer_norm(&mut h, w, self.affine(&block.norm3), c.vl_eps);
            let mut up = self.project(block.ff1, &h, t)?;
            map(&mut up, gelu_tanh);
            add(&mut x, &self.project(block.ff2, &up, t)?);
        }
        Ok(x)
    }

    /// AdaLN and output modulation of every step, one row per step.
    fn time(&mut self, steps: usize, t: &mut Timing) -> Result<Vec<f32>> {
        let c = self.c;
        let features: Vec<f32> =
            (0..steps).flat_map(|s| math::timestep_features(c.bucket(s, steps), c.time_channels)).collect();
        let mut h = self.project(self.layout.time1, &features, t)?;
        map(&mut h, silu);
        let mut temb = self.project(self.layout.time2, &h, t)?;
        map(&mut temb, silu);
        self.project(self.layout.ada, &temb, t)
    }

    fn state(&mut self, embodiment: usize, state: &[f32], t: &mut Timing) -> Result<Vec<f32>> {
        let e = &self.layout.embodiments[embodiment];
        let mut h = self.project(e.state1, state, t)?;
        map(&mut h, relu);
        self.project(e.state2, &h, t)
    }

    #[allow(clippy::too_many_arguments)]
    fn velocity(
        &mut self,
        embodiment: usize,
        actions: &[f32],
        state: &[f32],
        kv: &[f32],
        image: &[bool],
        flow: Flow<'_>,
        t: &mut Timing,
    ) -> Result<Vec<f32>> {
        let (c, layout) = (self.c, self.layout);
        let heads = &layout.embodiments[embodiment];
        let e = c.dit_width;
        let a_emb = self.project(heads.action1, actions, t)?;
        let tau = math::action_time(flow.time, e);
        let mut joined = Vec::with_capacity(2 * a_emb.len());
        for row in a_emb.chunks_exact(e) {
            joined.extend_from_slice(row);
            joined.extend_from_slice(&tau);
        }
        let mut h = self.project(heads.action2, &joined, t)?;
        map(&mut h, silu);
        let mut features = self.project(heads.action3, &h, t)?;
        let rows = features.len();
        add(&mut features, &self.host[layout.position][..rows]);
        let mut x = Vec::with_capacity(state.len() + features.len());
        x.extend_from_slice(state);
        x.extend_from_slice(&features);
        let kv_stride = 2 * e * c.cross_blocks();
        let dims = (c.dit_heads, c.dit_heads, c.dit_dim);
        for (i, block) in layout.dit.iter().enumerate() {
            let m = &flow.modulation[2 * e * i..][..2 * e];
            let mut h = x.clone();
            layer_norm(&mut h, e, None, c.dit_eps);
            modulate(&mut h, e, &m[..e], &m[e..]);
            let att = match block.attention {
                DitAttention::Joint(qkv) => {
                    let qkv = self.project(qkv, &h, t)?;
                    let op = |offset| Operand { data: &qkv, stride: 3 * e, offset };
                    attention(op(0), op(e), op(2 * e), dims, |_, _| true)
                }
                DitAttention::Cross { query, index, text } => {
                    let q = self.project(query, &h, t)?;
                    let q = Operand { data: &q, stride: e, offset: 0 };
                    let k = Operand { data: kv, stride: kv_stride, offset: 2 * e * index };
                    let v = Operand { data: kv, stride: kv_stride, offset: 2 * e * index + e };
                    attention(q, k, v, dims, |_, j| image[j] != text)
                }
            };
            add(&mut x, &self.project(block.out, &att, t)?);
            h.copy_from_slice(&x);
            layer_norm(&mut h, e, None, c.dit_eps);
            let mut up = self.project(block.ff1, &h, t)?;
            map(&mut up, gelu_tanh);
            add(&mut x, &self.project(block.ff2, &up, t)?);
        }
        let m = &flow.modulation[2 * e * c.dit_layers..][..2 * e];
        layer_norm(&mut x, e, None, NORM_OUT_EPS);
        modulate(&mut x, e, &m[e..], &m[..e]);
        let out = self.project(layout.proj_out, &x, t)?;
        let mut h = self.project(heads.decode1, &out, t)?;
        map(&mut h, relu);
        let pred = self.project(heads.decode2, &h, t)?;
        Ok(pred[pred.len() - c.horizon * c.action..].to_vec())
    }
}
