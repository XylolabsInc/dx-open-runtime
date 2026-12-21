// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! GR00T-N1.7 pack geometry, projection groups and host tensors.
//!
//! A projection group is one NPU input: its members are concatenated on the output axis and share
//! one host scaling. Group names, member order and rows per graph follow the DX-M1 graph builder.

use super::super::pack::{Norm, Op, OpId, TensorId, number, read_text, records};
use crate::{Error, Result};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug)]
pub(in crate::vla) struct Config {
    /// Square input image side in pixels, ViT patch, spatial merge and temporal patch.
    pub image: usize,
    pub patch: usize,
    pub merge: usize,
    pub temporal: usize,
    pub vision_width: usize,
    pub vision_heads: usize,
    pub vision_layers: usize,
    pub vision_ffn: usize,
    /// Side of the learned square position table that is resampled to the image grid.
    pub pos_grid: usize,
    pub vision_eps: f32,
    pub deepstack: Vec<usize>,
    pub text_width: usize,
    pub text_layers: usize,
    pub text_ffn: usize,
    pub vocab: usize,
    pub text_eps: f32,
    pub text_heads: usize,
    pub text_kv_heads: usize,
    pub text_dim: usize,
    pub text_theta: f32,
    pub mrope: [usize; 3],
    pub image_token: u32,
    pub tokens: usize,
    pub vl_width: usize,
    pub vl_blocks: usize,
    pub vl_heads: usize,
    pub vl_dim: usize,
    pub vl_ffn: usize,
    pub vl_eps: f32,
    pub dit_width: usize,
    pub dit_layers: usize,
    pub dit_heads: usize,
    pub dit_dim: usize,
    pub dit_ffn: usize,
    pub dit_output: usize,
    pub dit_eps: f32,
    pub steps: usize,
    pub buckets: usize,
    pub time_channels: usize,
    /// Cross-attention blocks alternate text and image keys every this many blocks.
    pub text_every: usize,
    pub horizon: usize,
    pub action: usize,
    pub state: usize,
    pub head_hidden: usize,
    pub embodiments: Vec<u32>,
}

impl Config {
    pub fn open(path: &Path) -> Result<Self> {
        Self::parse(&read_text(path)?).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut fields = HashMap::new();
        for (line, row) in records(text) {
            if fields.insert(row[0], row[1..].to_vec()).is_some() {
                return Err(Error::invalid(format!("duplicate key {} at line {line}", row[0])));
            }
        }
        let mut field = |key: &str, n: Option<usize>| {
            fields.remove(key).filter(|row| n.is_none_or(|n| row.len() == n) && !row.is_empty()).ok_or_else(|| {
                Error::invalid(format!("expected {key} with {} values", n.map_or("some".into(), |n| n.to_string())))
            })
        };
        if field("vla", Some(1))? != ["1"] {
            return Err(Error::invalid("expected VLA pack version 1"));
        }
        if field("model", Some(1))? != ["gr00t-n1.7"] {
            return Err(Error::invalid("expected model gr00t-n1.7"));
        }
        let ints = |row: &[&str]| row.iter().map(|s| number(s, "dimension")).collect::<Result<Vec<usize>>>();
        let image = ints(&field("image", Some(4))?)?;
        let vision = field("vision", Some(6))?;
        let v = ints(&vision[..5])?;
        let deepstack = ints(&field("deepstack", None)?)?;
        let text = field("text", Some(5))?;
        let t = ints(&text[..4])?;
        let heads = field("text_heads", Some(4))?;
        let h = ints(&heads[..3])?;
        let mrope = ints(&field("mrope", Some(3))?)?;
        let tokens = ints(&field("tokens", Some(2))?)?;
        let vl = field("vl", Some(6))?;
        let l = ints(&vl[..5])?;
        let dit = field("dit", Some(7))?;
        let d = ints(&dit[..6])?;
        let flow = ints(&field("flow", Some(4))?)?;
        let action = ints(&field("action", Some(4))?)?;
        let embodiments =
            field("embodiments", None)?.iter().map(|s| number::<u32>(s, "embodiment")).collect::<Result<Vec<_>>>()?;
        if !fields.is_empty() {
            return Err(Error::invalid("unknown GR00T config key"));
        }
        let c = Self {
            image: image[0],
            patch: image[1],
            merge: image[2],
            temporal: image[3],
            vision_width: v[0],
            vision_heads: v[1],
            vision_layers: v[2],
            vision_ffn: v[3],
            pos_grid: v[4],
            vision_eps: number(vision[5], "vision epsilon")?,
            deepstack,
            text_width: t[0],
            text_layers: t[1],
            text_ffn: t[2],
            vocab: t[3],
            text_eps: number(text[4], "text epsilon")?,
            text_heads: h[0],
            text_kv_heads: h[1],
            text_dim: h[2],
            text_theta: number(heads[3], "text RoPE theta")?,
            mrope: [mrope[0], mrope[1], mrope[2]],
            image_token: u32::try_from(tokens[0]).map_err(|_| Error::invalid("image token id"))?,
            tokens: tokens[1],
            vl_width: l[0],
            vl_blocks: l[1],
            vl_heads: l[2],
            vl_dim: l[3],
            vl_ffn: l[4],
            vl_eps: number(vl[5], "VL epsilon")?,
            dit_width: d[0],
            dit_layers: d[1],
            dit_heads: d[2],
            dit_dim: d[3],
            dit_ffn: d[4],
            dit_output: d[5],
            dit_eps: number(dit[6], "DiT epsilon")?,
            steps: flow[0],
            buckets: flow[1],
            time_channels: flow[2],
            text_every: flow[3],
            horizon: action[0],
            action: action[1],
            state: action[2],
            head_hidden: action[3],
            embodiments,
        };
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<()> {
        let positive = |x: f32| x.is_finite() && x > 0.0;
        let width = |w: usize| (1..=16384).contains(&w);
        let block = self.patch * self.merge;
        let mut ids = self.embodiments.clone();
        ids.sort_unstable();
        ids.dedup();
        if !(1..=1024).contains(&self.image)
            || !(1..=64).contains(&self.patch)
            || !(1..=4).contains(&self.merge)
            || !(1..=4).contains(&self.temporal)
            || !self.image.is_multiple_of(block)
            || self.patches() > 4096
            || ![self.vision_width, self.vision_ffn, self.text_width, self.text_ffn, self.vl_width, self.vl_ffn]
                .into_iter()
                .chain([self.dit_width, self.dit_ffn, self.dit_output, self.head_hidden])
                .all(width)
            || self.vision_heads == 0
            || !self.vision_width.is_multiple_of(self.vision_heads)
            || !(self.vision_width / self.vision_heads).is_multiple_of(4)
            || !(1..=64).contains(&self.vision_layers)
            || !(1..=4096).contains(&self.pos_grid)
            || self.deepstack.len() > self.text_layers
            || self.deepstack.windows(2).any(|w| w[0] >= w[1])
            || self.deepstack.iter().any(|&l| l >= self.vision_layers)
            || !(1..=64).contains(&self.text_layers)
            || !(1..=262144).contains(&self.vocab)
            || self.text_heads == 0
            || self.text_kv_heads == 0
            || !self.text_heads.is_multiple_of(self.text_kv_heads)
            || !(2..=256).contains(&self.text_dim)
            || !self.text_dim.is_multiple_of(2)
            || self.mrope.iter().sum::<usize>() != self.text_dim / 2
            || self.mrope[1] * 3 > self.text_dim / 2
            || self.mrope[2] * 3 > self.text_dim / 2
            || self.image_token as usize >= self.vocab
            || !(1..=1024).contains(&self.tokens)
            || self.merged() > self.tokens
            || !(1..=64).contains(&self.vl_blocks)
            || self.vl_heads * self.vl_dim != self.vl_width
            || self.vl_width != self.text_width
            || !(1..=64).contains(&self.dit_layers)
            || !self.dit_layers.is_multiple_of(2)
            || self.dit_heads * self.dit_dim != self.dit_width
            || !(1..=super::super::MAX_STEPS).contains(&self.steps)
            || !(1..=100_000).contains(&self.buckets)
            || !(2..=4096).contains(&self.time_channels)
            || !self.time_channels.is_multiple_of(2)
            || self.text_every == 0
            || !(1..=128).contains(&self.horizon)
            || !(1..=256).contains(&self.action)
            || !(1..=256).contains(&self.state)
            || self.embodiments.is_empty()
            || ids.len() != self.embodiments.len()
            || ![self.vision_eps, self.text_eps, self.vl_eps, self.dit_eps, self.text_theta].into_iter().all(positive)
        {
            return Err(Error::invalid("invalid GR00T-N1.7 geometry"));
        }
        Ok(())
    }

    pub fn grid(&self) -> usize {
        self.image / self.patch
    }

    pub fn patches(&self) -> usize {
        self.grid().pow(2)
    }

    pub fn merged(&self) -> usize {
        self.patches() / self.merge.pow(2)
    }

    pub fn patch_features(&self) -> usize {
        3 * self.temporal * self.patch.pow(2)
    }

    pub fn text_query(&self) -> usize {
        self.text_heads * self.text_dim
    }

    pub fn text_kv(&self) -> usize {
        self.text_kv_heads * self.text_dim
    }

    /// Cross-attention blocks are the even ones; odd blocks attend to the action rows.
    pub fn cross_blocks(&self) -> usize {
        self.dit_layers / 2
    }

    /// Discrete flow time of an Euler step (`int(step / steps * buckets)` in FP64).
    pub fn bucket(&self, step: usize, steps: usize) -> f32 {
        ((step as f64 / steps as f64) * self.buckets as f64) as i64 as f32
    }
}

#[derive(Debug)]
pub(in crate::vla) struct VisionBlock {
    pub norm1: Norm,
    pub norm2: Norm,
    pub qkv: OpId,
    pub proj: OpId,
    pub fc1: OpId,
    pub fc2: OpId,
}

#[derive(Debug)]
pub(in crate::vla) struct Merger {
    pub norm: Norm,
    /// DeepStack mergers normalize the merged rows; the final merger normalizes each patch.
    pub post_shuffle: bool,
    pub fc1: OpId,
    pub fc2: OpId,
}

#[derive(Debug)]
pub(in crate::vla) struct TextLayer {
    pub input_norm: TensorId,
    pub post_norm: TensorId,
    pub q_norm: TensorId,
    pub k_norm: TensorId,
    pub qkv: OpId,
    pub o: OpId,
    pub gate_up: OpId,
    pub down: OpId,
}

#[derive(Debug)]
pub(in crate::vla) struct VlBlock {
    pub norm1: Norm,
    pub norm3: Norm,
    pub qkv: OpId,
    pub out: OpId,
    pub ff1: OpId,
    pub ff2: OpId,
}

#[derive(Debug)]
pub(in crate::vla) enum DitAttention {
    /// Self-attention over the state and action rows.
    Joint(OpId),
    /// Cross-attention to the VL embeddings; `index` selects this block's K and V in `kv`.
    Cross { query: OpId, index: usize, text: bool },
}

#[derive(Debug)]
pub(in crate::vla) struct DitBlock {
    pub attention: DitAttention,
    pub out: OpId,
    pub ff1: OpId,
    pub ff2: OpId,
}

#[derive(Debug)]
pub(in crate::vla) struct Embodiment {
    pub id: u32,
    pub state1: OpId,
    pub state2: OpId,
    pub action1: OpId,
    pub action2: OpId,
    pub action3: OpId,
    pub decode1: OpId,
    pub decode2: OpId,
}

#[derive(Debug)]
pub(in crate::vla) struct Layout {
    pub ops: Vec<Op>,
    pub host: Vec<(String, usize)>,
    pub patch: OpId,
    pub pos_table: TensorId,
    pub vision: Vec<VisionBlock>,
    pub deepstack: Vec<Merger>,
    pub merger: Merger,
    pub token_embed: TensorId,
    pub text: Vec<TextLayer>,
    pub text_norm: TensorId,
    pub vlln: Norm,
    pub vl: Vec<VlBlock>,
    pub time1: OpId,
    pub time2: OpId,
    /// Every DiT block's AdaLN (scale, shift) and the output (shift, scale), all from silu(temb).
    pub ada: OpId,
    /// K and V of every cross-attention block from the VL embeddings.
    pub kv: OpId,
    pub dit: Vec<DitBlock>,
    pub proj_out: OpId,
    pub position: TensorId,
    pub embodiments: Vec<Embodiment>,
}

#[derive(Default)]
struct Builder {
    ops: Vec<Op>,
    host: Vec<(String, usize)>,
}

impl Builder {
    fn host(&mut self, name: impl Into<String>, size: usize) -> TensorId {
        self.host.push((name.into(), size));
        self.host.len() - 1
    }

    fn op(&mut self, name: impl Into<String>, (input, output): (usize, usize), rows: usize, bias: bool) -> OpId {
        let name = name.into();
        let bias = bias.then(|| self.host(format!("{name}.bias"), output));
        self.ops.push(Op { name, input, output, rows, bias, fused: false, host_allowed: false });
        self.ops.len() - 1
    }

    fn norm(&mut self, name: &str, width: usize) -> Norm {
        Norm {
            weight: self.host(format!("{name}.weight"), width),
            bias: Some(self.host(format!("{name}.bias"), width)),
        }
    }
}

/// Rows per graph: the ViT runs its patches in tiles of 128, the DiT 48 rows for the state and actions.
const VISION_ROWS: usize = 128;
const MERGER_ROWS: usize = 64;
const PROMPT_ROWS: usize = 128;
const TIME_ROWS: usize = 4;
const DIT_ROWS: usize = 48;
const STATE_ROWS: usize = 2;

impl Layout {
    pub fn new(c: &Config) -> Self {
        let mut b = Builder::default();
        let (v, t, w, e) = (c.vision_width, c.text_width, c.vl_width, c.dit_width);
        let patch = b.op("v.patch", (c.patch_features(), v), VISION_ROWS, true);
        let pos_table = b.host("v.pos_embed", c.pos_grid.pow(2) * v);
        let vision = (0..c.vision_layers)
            .map(|i| {
                let n = format!("v{i:02}");
                VisionBlock {
                    norm1: b.norm(&format!("{n}.norm1"), v),
                    norm2: b.norm(&format!("{n}.norm2"), v),
                    qkv: b.op(format!("{n}.qkv"), (v, 3 * v), VISION_ROWS, true),
                    proj: b.op(format!("{n}.proj"), (v, v), VISION_ROWS, true),
                    fc1: b.op(format!("{n}.fc1"), (v, c.vision_ffn), VISION_ROWS, true),
                    fc2: b.op(format!("{n}.fc2"), (c.vision_ffn, v), VISION_ROWS, true),
                }
            })
            .collect();
        let merged = v * c.merge.pow(2);
        let merger = |b: &mut Builder, j: usize, post_shuffle: bool| Merger {
            norm: b.norm(&format!("vm{j}.norm"), if post_shuffle { merged } else { v }),
            post_shuffle,
            fc1: b.op(format!("vm{j}.fc1"), (merged, merged), MERGER_ROWS, true),
            fc2: b.op(format!("vm{j}.fc2"), (merged, t), MERGER_ROWS, true),
        };
        let deepstack = (0..c.deepstack.len()).map(|j| merger(&mut b, j, true)).collect();
        let merger = merger(&mut b, c.deepstack.len(), false);
        let token_embed = b.host("l.embed_tokens", c.vocab * t);
        let text = (0..c.text_layers)
            .map(|i| {
                let n = format!("l{i:02}");
                TextLayer {
                    input_norm: b.host(format!("{n}.input_norm"), t),
                    post_norm: b.host(format!("{n}.post_norm"), t),
                    q_norm: b.host(format!("{n}.q_norm"), c.text_dim),
                    k_norm: b.host(format!("{n}.k_norm"), c.text_dim),
                    qkv: b.op(format!("{n}.qkv"), (t, c.text_query() + 2 * c.text_kv()), PROMPT_ROWS, false),
                    o: b.op(format!("{n}.o"), (c.text_query(), t), PROMPT_ROWS, false),
                    gate_up: b.op(format!("{n}.gu"), (t, 2 * c.text_ffn), PROMPT_ROWS, false),
                    down: b.op(format!("{n}.down"), (c.text_ffn, t), PROMPT_ROWS, false),
                }
            })
            .collect();
        let text_norm = b.host("l.norm", t);
        let vlln = b.norm("vlln", w);
        let vl = (0..c.vl_blocks)
            .map(|i| {
                let n = format!("s{i}");
                VlBlock {
                    norm1: b.norm(&format!("{n}.norm1"), w),
                    norm3: b.norm(&format!("{n}.norm3"), w),
                    qkv: b.op(format!("{n}.qkv"), (w, 3 * w), PROMPT_ROWS, true),
                    out: b.op(format!("{n}.out"), (w, w), PROMPT_ROWS, true),
                    ff1: b.op(format!("{n}.ff1"), (w, c.vl_ffn), PROMPT_ROWS, true),
                    ff2: b.op(format!("{n}.ff2"), (c.vl_ffn, w), PROMPT_ROWS, true),
                }
            })
            .collect();
        let time1 = b.op("t.l1", (c.time_channels, e), TIME_ROWS, true);
        let time2 = b.op("t.l2", (e, e), TIME_ROWS, true);
        let ada = b.op("t.ada", (e, 2 * e * (c.dit_layers + 1)), TIME_ROWS, true);
        let kv = b.op("d.kv", (w, 2 * e * c.cross_blocks()), PROMPT_ROWS, true);
        let dit = (0..c.dit_layers)
            .map(|i| {
                let n = format!("d{i:02}");
                let attention = if i % 2 == 1 {
                    DitAttention::Joint(b.op(format!("{n}.qkv"), (e, 3 * e), DIT_ROWS, true))
                } else {
                    DitAttention::Cross {
                        query: b.op(format!("{n}.q"), (e, e), DIT_ROWS, true),
                        index: i / 2,
                        text: i.is_multiple_of(2 * c.text_every),
                    }
                };
                DitBlock {
                    attention,
                    out: b.op(format!("{n}.out"), (e, e), DIT_ROWS, true),
                    ff1: b.op(format!("{n}.ff1"), (e, c.dit_ffn), DIT_ROWS, true),
                    ff2: b.op(format!("{n}.ff2"), (c.dit_ffn, e), DIT_ROWS, true),
                }
            })
            .collect();
        let proj_out = b.op("d.po2", (e, c.dit_output), DIT_ROWS, true);
        let position = b.host("d.position_embedding", c.horizon * e);
        let (s, a, hh) = (c.state, c.action, c.head_hidden);
        let embodiments = c
            .embodiments
            .iter()
            .map(|&id| {
                let n = format!("e{id:02}");
                Embodiment {
                    id,
                    state1: b.op(format!("{n}.se1"), (s, hh), STATE_ROWS, true),
                    state2: b.op(format!("{n}.se2"), (hh, e), STATE_ROWS, true),
                    action1: b.op(format!("{n}.ae1"), (a, e), c.horizon, true),
                    action2: b.op(format!("{n}.ae2"), (2 * e, e), c.horizon, true),
                    action3: b.op(format!("{n}.ae3"), (e, e), c.horizon, true),
                    decode1: b.op(format!("{n}.ad1"), (c.dit_output, hh), DIT_ROWS, true),
                    decode2: b.op(format!("{n}.ad2"), (hh, a), DIT_ROWS, true),
                }
            })
            .collect();
        Self {
            ops: b.ops,
            host: b.host,
            patch,
            pos_table,
            vision,
            deepstack,
            merger,
            token_embed,
            text,
            text_norm,
            vlln,
            vl,
            time1,
            time2,
            ada,
            kv,
            dit,
            proj_out,
            position,
            embodiments,
        }
    }
}
