// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Model geometry, projection names and host tensors of a VLA pack.

use super::file_sums::{FileSums, exists_or_broken};
use super::{ACTION_ROWS, CHUNK_ROWS};
use crate::{Error, Result};
use dx_uapi::MappedFile;
use std::collections::HashMap;
use std::ops::{Index, Range};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Model {
    SmolVla,
    Pi05,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Heads {
    pub q: usize,
    pub kv: usize,
    pub dim: usize,
}

impl Heads {
    pub fn query(self) -> usize {
        self.q * self.dim
    }

    pub fn key_value(self) -> usize {
        self.kv * self.dim
    }
}

#[derive(Debug)]
pub(super) struct Tower {
    pub width: usize,
    pub layers: usize,
    pub ffn: usize,
    pub eps: f32,
}

#[derive(Debug)]
pub(super) struct Config {
    pub model: Model,
    pub image: usize,
    pub patch: usize,
    pub shuffle: usize,
    pub cameras: usize,
    pub vision: Tower,
    pub vision_heads: usize,
    pub vision_rows: usize,
    pub prefix: Tower,
    pub prefix_rows: usize,
    pub expert: Tower,
    pub heads: Heads,
    pub theta: f32,
    pub self_every: usize,
    pub vocab: usize,
    pub tokens: usize,
    pub state: usize,
    pub state_pad: usize,
    pub action: usize,
    pub action_pad: usize,
    pub image_gain: f32,
    pub text_gain: f32,
    pub steps: usize,
    pub min_period: f64,
    pub max_period: f64,
}

pub(super) fn file_error(path: &Path, error: &std::io::Error) -> Error {
    Error::system(&format!("read {}", path.display()), error)
}

pub(super) fn read_text(path: &Path) -> Result<String> {
    std::fs::read_to_string(path).map_err(|e| file_error(path, &e))
}

pub(super) fn read_text_checked(path: &Path, sums: Option<&FileSums>) -> Result<String> {
    let bytes = std::fs::read(path).map_err(|e| file_error(path, &e))?;
    if let Some(sums) = sums {
        sums.check(path, &bytes)?;
    }
    String::from_utf8(bytes).map_err(|e| file_error(path, &std::io::Error::new(std::io::ErrorKind::InvalidData, e)))
}

pub(super) fn optional_text(path: &Path) -> Result<String> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(String::new()),
        Err(e) => Err(file_error(path, &e)),
    }
}

pub(super) fn optional_text_checked(path: &Path, sums: Option<&FileSums>) -> Result<String> {
    if !exists_or_broken(path) {
        if let Some(sums) = sums.filter(|s| s.lists(path)) {
            return Err(sums.missing(path));
        }
        return Ok(String::new());
    }
    read_text_checked(path, sums)
}

pub(super) fn records(text: &str) -> impl Iterator<Item = (usize, Vec<&str>)> {
    text.lines().enumerate().filter_map(|(i, line)| {
        let fields: Vec<_> = line.split('#').next().unwrap_or("").split_whitespace().collect();
        (!fields.is_empty()).then_some((i + 1, fields))
    })
}

pub(super) fn number<T: std::str::FromStr>(value: &str, field: &str) -> Result<T> {
    value.parse().map_err(|_| Error::invalid(format!("invalid {field}: {value}")))
}

impl Config {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_checked(path, None)
    }

    pub fn open_checked(path: &Path, sums: Option<&FileSums>) -> Result<Self> {
        Self::parse(&read_text_checked(path, sums)?).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))
    }

    pub(super) fn parse(text: &str) -> Result<Self> {
        let mut fields = HashMap::new();
        for (line, row) in records(text) {
            if fields.insert(row[0], row[1..].to_vec()).is_some() {
                return Err(Error::invalid(format!("duplicate key {} at line {line}", row[0])));
            }
        }
        let mut field = |key, n| {
            fields
                .remove(key)
                .filter(|row| row.len() == n)
                .ok_or_else(|| Error::invalid(format!("expected {key} with {n} values")))
        };
        if field("vla", 1)? != ["1"] {
            return Err(Error::invalid("expected VLA pack version 1"));
        }
        let model = match field("model", 1)?[0] {
            "smolvla" => Model::SmolVla,
            "pi05" => Model::Pi05,
            other => return Err(Error::invalid(format!("unknown VLA model {other}"))),
        };
        let ints = |row: &[&str]| row.iter().map(|s| number(s, "dimension")).collect::<Result<Vec<usize>>>();
        let image = ints(&field("image", 4)?)?;
        let vision = field("vision", 6)?;
        let v = ints(&vision[..5])?;
        let prefix = field("prefix", 5)?;
        let p = ints(&prefix[..4])?;
        let expert = field("expert", 4)?;
        let e = ints(&expert[..3])?;
        let attention = field("attention", 5)?;
        let h = ints(&attention[..3])?;
        let f = ints(&field("features", 6)?)?;
        let gain = field("embedding", 2)?;
        let flow = field("flow", 3)?;
        if !fields.is_empty() {
            return Err(Error::invalid("unknown VLA config key"));
        }
        let config = Self {
            model,
            image: image[0],
            patch: image[1],
            shuffle: image[2],
            cameras: image[3],
            vision: Tower { width: v[0], layers: v[2], ffn: v[3], eps: number(vision[5], "vision epsilon")? },
            vision_heads: v[1],
            vision_rows: v[4],
            prefix: Tower { width: p[0], layers: p[1], ffn: p[2], eps: number(prefix[4], "prefix epsilon")? },
            prefix_rows: p[3],
            expert: Tower { width: e[0], layers: e[1], ffn: e[2], eps: number(expert[3], "expert epsilon")? },
            heads: Heads { q: h[0], kv: h[1], dim: h[2] },
            theta: number(attention[3], "RoPE theta")?,
            self_every: number(attention[4], "self-attention interval")?,
            vocab: f[0],
            tokens: f[1],
            state: f[2],
            state_pad: f[3],
            action: f[4],
            action_pad: f[5],
            image_gain: number(gain[0], "image gain")?,
            text_gain: number(gain[1], "text gain")?,
            steps: number(flow[0], "step count")?,
            min_period: number(flow[1], "minimum period")?,
            max_period: number(flow[2], "maximum period")?,
        };
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let positive = |x: f32| x.is_finite() && x > 0.0;
        for tower in [&self.vision, &self.prefix, &self.expert] {
            if !(1..=8192).contains(&tower.width)
                || !(1..=64).contains(&tower.layers)
                || !(1..=32768).contains(&tower.ffn)
                || !positive(tower.eps)
            {
                return Err(Error::invalid("invalid VLA tower geometry"));
            }
        }
        let heads = self.heads;
        if !(1..=1024).contains(&self.image)
            || !(1..=64).contains(&self.patch)
            || !self.image.is_multiple_of(self.patch)
            || self.grid() > 64
            || !(1..=8).contains(&self.shuffle)
            || !self.grid().is_multiple_of(self.shuffle)
            || !(1..=16).contains(&self.cameras)
            || self.vision_heads == 0
            || !self.vision.width.is_multiple_of(self.vision_heads)
            || !(1..=64).contains(&heads.q)
            || heads.kv == 0
            || !heads.q.is_multiple_of(heads.kv)
            || !(2..=256).contains(&heads.dim)
            || !heads.dim.is_multiple_of(2)
            || !self.expert.width.is_multiple_of(2)
            || !matches!(self.prefix_rows, 64 | 128)
            || !matches!(self.vision_rows, 64 | 128 | 256 | 512)
        {
            return Err(Error::invalid("invalid VLA image, row or attention geometry"));
        }
        if !self.prefix.layers.is_multiple_of(self.expert.layers)
            || !(1..=262144).contains(&self.vocab)
            || self.tokens > 1024
            || !(1..=256).contains(&self.state)
            || !(1..=256).contains(&self.action_pad)
            || !(1..=self.action_pad).contains(&self.action)
            || !positive(self.theta)
            || self.theta < 1.0
            || !positive(self.image_gain)
            || !positive(self.text_gain)
            || !(1..=super::MAX_STEPS).contains(&self.steps)
            || !self.min_period.is_finite()
            || !self.max_period.is_finite()
            || self.min_period <= 0.0
            || self.max_period < self.min_period
            || !(std::f64::consts::TAU / self.min_period).is_finite()
            || !(self.max_period / self.min_period).is_finite()
        {
            return Err(Error::invalid("invalid VLA dimensions or flow schedule"));
        }
        match self.model {
            Model::SmolVla => {
                if !(self.state..=256).contains(&self.state_pad)
                    || self.max_prefix() > 2 * self.prefix_rows
                    || (0..self.expert.layers).any(|i| self.cross(i) != self.cross(self.prefix_layer(i)))
                {
                    return Err(Error::invalid("invalid SmolVLA state, prefill capacity or expert layer mapping"));
                }
            }
            Model::Pi05 => {
                if self.state_pad != 0 || self.self_every != 1 || self.shuffle != 1 || self.tokens == 0 {
                    return Err(Error::invalid("Pi05 requires prompt state, joint attention and no pixel shuffle"));
                }
            }
        }
        Ok(())
    }

    pub fn grid(&self) -> usize {
        self.image / self.patch
    }

    pub fn max_prefix(&self) -> usize {
        self.cameras * (self.grid() / self.shuffle).pow(2) + self.tokens + usize::from(self.model == Model::SmolVla)
    }

    pub fn prefix_layer(&self, expert_layer: usize) -> usize {
        expert_layer * (self.prefix.layers / self.expert.layers)
    }

    pub fn cross(&self, prefix_layer: usize) -> bool {
        self.self_every == 0 || !prefix_layer.is_multiple_of(self.self_every)
    }
}

pub(super) type OpId = usize;
pub(super) type TensorId = usize;

#[derive(Debug)]
pub(super) struct Op {
    pub name: String,
    pub input: usize,
    pub output: usize,
    pub rows: usize,
    pub bias: Option<TensorId>,
    pub fused: bool,
    pub host_allowed: bool,
}

#[derive(Debug)]
pub(super) struct Norm {
    pub weight: TensorId,
    pub bias: Option<TensorId>,
}

#[derive(Debug)]
pub(super) struct Ffn {
    pub up: OpId,
    pub down: OpId,
    pub fused: OpId,
    pub split: usize,
}

#[derive(Debug)]
pub(super) struct Layer {
    pub qkv: OpId,
    pub out: OpId,
    pub attn_norm: Norm,
    pub ffn_norm: Norm,
    pub ffn: Ffn,
}

#[derive(Debug)]
pub(super) enum ExpertNorm {
    Rms(Norm),
    Adaptive(OpId),
}

#[derive(Debug)]
pub(super) enum ExpertAttention {
    Joint(OpId),
    Cross { query: OpId, key: OpId, value: OpId },
}

#[derive(Debug)]
pub(super) struct ExpertLayer {
    pub attention: ExpertAttention,
    pub out: OpId,
    pub attn_norm: ExpertNorm,
    pub ffn_norm: ExpertNorm,
    pub ffn: Ffn,
}

#[derive(Debug)]
pub(super) struct StateProjection {
    pub mean: TensorId,
    pub divisor: TensorId,
    pub op: OpId,
}

#[derive(Debug)]
pub(super) struct Layout {
    pub ops: Vec<Op>,
    pub host: Vec<(String, usize)>,
    pub patches: OpId,
    pub vision_pos: TensorId,
    pub vision: Vec<Layer>,
    pub vision_norm: Norm,
    pub connector: OpId,
    pub token_embed: TensorId,
    pub state: Option<StateProjection>,
    pub prefix: Vec<Layer>,
    pub expert: Vec<ExpertLayer>,
    pub expert_norm: ExpertNorm,
    pub action_in: OpId,
    pub time_in: OpId,
    pub time_out: OpId,
    pub action_out: OpId,
    pub action_scale: TensorId,
    pub action_offset: TensorId,
    vision_tokens: usize,
    connector_tokens: usize,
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

    fn linear(&mut self, name: impl Into<String>, (input, output): (usize, usize), rows: usize, bias: bool) -> OpId {
        let name = name.into();
        let bias = bias.then(|| self.host(format!("{name}_bias"), output));
        self.ops.push(Op { name, input, output, rows, bias, fused: false, host_allowed: false });
        self.ops.len() - 1
    }

    fn small(&mut self, name: impl Into<String>, shape: (usize, usize), rows: usize, live: usize) -> OpId {
        let op = self.linear(name, shape, rows, true);
        self.ops[op].host_allowed = 2 * shape.0 * shape.1 * live < 1_000_000;
        op
    }

    fn norm(&mut self, name: &str, width: usize, affine: bool) -> Norm {
        Norm {
            weight: self.host(format!("{name}_weight"), width),
            bias: affine.then(|| self.host(format!("{name}_bias"), width)),
        }
    }

    fn expert_norm(&mut self, name: &str, c: &Config) -> ExpertNorm {
        let width = c.expert.width;
        match c.model {
            Model::SmolVla => ExpertNorm::Rms(self.norm(name, width, false)),
            Model::Pi05 => ExpertNorm::Adaptive(self.small(name, (width, 3 * width), 1, 1)),
        }
    }

    fn ffn(&mut self, name: &str, tower: &Tower, rows: usize, vision: bool) -> Ffn {
        let (w, f) = (tower.width, tower.ffn);
        let up = self.linear(format!("{name}_up"), (w, if vision { f } else { 2 * f }), rows, vision);
        let down = self.linear(format!("{name}_down"), (f, w), rows, vision);
        let fused = self.linear(format!("{name}_ffn"), (w, w), rows, false);
        self.ops[fused].fused = true;
        Ffn { up, down, fused, split: if vision { 0 } else { f } }
    }

    fn layer(&mut self, name: &str, tower: &Tower, (query, kv): (usize, usize), rows: usize, vision: bool) -> Layer {
        let w = tower.width;
        Layer {
            qkv: self.linear(format!("{name}_qkv"), (w, query + 2 * kv), rows, vision),
            out: self.linear(format!("{name}_o"), (query, w), rows, vision),
            attn_norm: self.norm(&format!("{name}_attn_norm"), w, vision),
            ffn_norm: self.norm(&format!("{name}_ffn_norm"), w, vision),
            ffn: self.ffn(name, tower, rows, vision),
        }
    }
}

impl Layout {
    pub fn new(c: &Config) -> Self {
        let mut b = Builder::default();
        let (v, p, e) = (c.vision.width, c.prefix.width, c.expert.width);
        let (q, kv) = (c.heads.query(), c.heads.key_value());
        let qkv = q + 2 * kv;
        let patches = b.linear("vision_patch", (3 * c.patch.pow(2), v), c.vision_rows, true);
        let vision_pos = b.host("vision_pos", c.grid().pow(2) * v);
        let vision = (0..c.vision.layers)
            .map(|i| b.layer(&format!("vision_{i:02}"), &c.vision, (v, v), c.vision_rows, true))
            .collect();
        let vision_norm = b.norm("vision_final_norm", v, true);
        let connector_rows = if c.model == Model::SmolVla { 64 } else { c.vision_rows };
        let connector = b.linear("vision_connector", (v * c.shuffle.pow(2), p), connector_rows, c.model == Model::Pi05);
        let token_embed = b.host("token_embed", c.vocab * p);
        let state = (c.model == Model::SmolVla).then(|| StateProjection {
            mean: b.host("state_mean", c.state),
            divisor: b.host("state_divisor", c.state),
            op: b.small("state_proj", (c.state_pad, p), 1, 1),
        });
        let prefix = (0..c.prefix.layers)
            .map(|i| b.layer(&format!("prefix_{i:02}"), &c.prefix, (q, kv), c.prefix_rows, false))
            .collect();
        let expert = (0..c.expert.layers)
            .map(|i| {
                let name = format!("expert_{i:02}");
                let attention = if c.cross(c.prefix_layer(i)) {
                    ExpertAttention::Cross {
                        query: b.linear(format!("{name}_q"), (e, q), ACTION_ROWS, false),
                        key: b.linear(format!("{name}_k"), (kv, kv), c.prefix_rows, false),
                        value: b.linear(format!("{name}_v"), (kv, kv), c.prefix_rows, false),
                    }
                } else {
                    ExpertAttention::Joint(b.linear(format!("{name}_qkv"), (e, qkv), ACTION_ROWS, false))
                };
                ExpertLayer {
                    attention,
                    out: b.linear(format!("{name}_o"), (q, e), ACTION_ROWS, false),
                    attn_norm: b.expert_norm(&format!("{name}_attn_norm"), c),
                    ffn_norm: b.expert_norm(&format!("{name}_ffn_norm"), c),
                    ffn: b.ffn(&name, &c.expert, ACTION_ROWS, false),
                }
            })
            .collect();
        let expert_norm = b.expert_norm("expert_final_norm", c);
        let action_in = b.small("action_in", (c.action_pad, e), ACTION_ROWS, CHUNK_ROWS);
        let (time_width, time_rows, live) = match c.model {
            Model::SmolVla => (2 * e, ACTION_ROWS, CHUNK_ROWS),
            Model::Pi05 => (e, 1, 1),
        };
        let time_in = b.small("time_in", (time_width, e), time_rows, live);
        let time_out = b.small("time_out", (e, e), time_rows, live);
        let action_out = b.small("action_out", (e, c.action_pad), ACTION_ROWS, CHUNK_ROWS);
        let action_scale = b.host("action_scale", c.action);
        let action_offset = b.host("action_offset", c.action);
        Self {
            ops: b.ops,
            host: b.host,
            patches,
            vision_pos,
            vision,
            vision_norm,
            connector,
            token_embed,
            state,
            prefix,
            expert,
            expert_norm,
            action_in,
            time_in,
            time_out,
            action_out,
            action_scale,
            action_offset,
            vision_tokens: c.grid().pow(2),
            connector_tokens: (c.grid() / c.shuffle).pow(2),
        }
    }

    pub fn vision_live_rows(&self, id: OpId) -> Option<usize> {
        if id == self.connector {
            Some(self.connector_tokens)
        } else {
            self.ops[id].name.starts_with("vision_").then_some(self.vision_tokens)
        }
    }
}

/// A named, memory-mapped f32 tensor file. Header order determines payload order.
#[derive(Debug)]
pub(super) struct Tensors {
    map: Option<MappedFile>,
    spans: Vec<Range<usize>>,
}

impl Tensors {
    pub fn open<'a>(path: &Path, expected: impl IntoIterator<Item = (&'a str, usize)>) -> Result<Self> {
        Self::open_checked(path, expected, None)
    }

    pub fn open_checked<'a>(
        path: &Path,
        expected: impl IntoIterator<Item = (&'a str, usize)>,
        sums: Option<&FileSums>,
    ) -> Result<Self> {
        let expected: Vec<_> = expected.into_iter().collect();
        if expected.is_empty() {
            return Ok(Self { map: None, spans: Vec::new() });
        }
        let invalid = || Error::invalid(format!("invalid VLA tensor file {}", path.display()));
        let size = std::fs::metadata(path).map_err(|e| file_error(path, &e))?.len() as usize;
        let map = MappedFile::open(path, size).map_err(|e| file_error(path, &e))?;
        let bytes = map.as_bytes();
        if let Some(sums) = sums {
            sums.check(path, bytes)?;
        }
        const RECORD: usize = 72;
        let header_end = 16 + RECORD * expected.len();
        if bytes.get(..8) != Some(b"DXVLAF32")
            || bytes.len() < header_end
            || !bytes.len().is_multiple_of(4)
            || u64::from_le_bytes(bytes[8..16].try_into().unwrap()) != expected.len() as u64
        {
            return Err(invalid());
        }
        let mut blocks: HashMap<&str, Range<usize>> = HashMap::new();
        let mut at = header_end / 4;
        for record in bytes[16..header_end].as_chunks::<RECORD>().0 {
            let (name, len) = record.split_at(64);
            let name_end = name.iter().position(|&b| b == 0).ok_or_else(invalid)?;
            let key = std::str::from_utf8(&name[..name_end]).map_err(|_| invalid())?;
            let len = u64::from_le_bytes(len.try_into().unwrap()) as usize;
            let end = at.checked_add(len).filter(|&end| end <= bytes.len() / 4).ok_or_else(invalid)?;
            if key.is_empty() || name[name_end..].iter().any(|&b| b != 0) || blocks.insert(key, at..end).is_some() {
                return Err(invalid());
            }
            at = end;
        }
        if at != bytes.len() / 4 {
            return Err(invalid());
        }
        let mut spans = Vec::with_capacity(expected.len());
        for (key, count) in expected {
            let span = blocks.remove(key).filter(|span| span.len() == count).ok_or_else(|| {
                Error::invalid(format!("{} must contain {key} with {count} f32 values", path.display()))
            })?;
            spans.push(span);
        }
        let data = Self { map: Some(map), spans };
        if data.spans.iter().enumerate().any(|(i, _)| data[i].iter().any(|v| !v.is_finite())) {
            return Err(Error::invalid(format!("non-finite value in {}", path.display())));
        }
        Ok(data)
    }
}

impl Index<TensorId> for Tensors {
    type Output = [f32];

    fn index(&self, index: TensorId) -> &[f32] {
        let values: &[f32] = bytemuck::cast_slice(self.map.as_ref().unwrap().as_bytes());
        &values[self.spans[index].clone()]
    }
}
