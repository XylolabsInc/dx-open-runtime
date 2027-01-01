// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host-light decode with NPU attention over device-resident FP32 KV.
//! The host keeps the hybrid decoder's light ops (embedding, norms, Q/K
//! norm, RoPE, residuals, SwiGLU, argmax) and its NPU projections. Per
//! layer it uploads the rotated Q, K and V once. Row moves write K and V
//! at the position and place Q and the causal mask row in front of each
//! KV head's slab, and the attention graph returns its output.

pub mod shared;

use crate::{Error, Result, dense::Dimensions, pack};
use dx_rt::{Arena, ArenaCall, DType, Model, Session};
use std::{
    fs,
    path::{Path, PathBuf},
};

const HD: usize = 128;
/// Unused input of a row move, in FP32 words. Its output starts right after.
const GUARD: usize = 64;
const PAGE: usize = 4096;

fn bytes(words: usize) -> u64 {
    4 * words as u64
}

fn check(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::invalid(message)) }
}

/// KV capacity of a `dxcc npu-attn` folder.
pub fn capacity(dir: &Path) -> Result<usize> {
    let file = dir.join("npu-attn.txt");
    fs::read_to_string(&file)
        .map_err(|_| pack::invalid(&file))?
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| Error::invalid("missing NPU attention capacity"))
}

/// One record of `DX_NPU_ATTN_DUMP`: tag, layer, position, the uploaded
/// rotated Q, K and V, then the attention rows the device returned.
pub const DUMP_TAG: &[u8; 4] = b"NA01";

/// Transfer of one arena call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Io {
    None,
    /// Upload the layer's rotated Q, K and V as the graph input.
    Upload,
    /// Read the output into the attention row starting at this word.
    Read(usize),
}

/// Attention graph per call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attn {
    /// `attention`: one query head over one KV slab.
    Head,
    /// `attention-g{G}`: every query head of one KV head.
    Group,
    /// `attention-layer`: every head of a layer; the staging call writes
    /// Q, K and V straight into the layer's slab.
    Layer,
}

/// One arena call; `call.graph` indexes the companion graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Op {
    pub(crate) call: ArenaCall,
    pub(crate) io: Io,
}

/// In layer mode the staging call's output region starts at the slab's unused row, right before the
/// mask and the first K rows, so it must be that one row: a larger region overwrites cached keys.
fn check_stage(m: &Model) -> Result<()> {
    check(u64::from(m.output_arena) == bytes(HD), "the staging graph's output region is not one row")
}

/// Graphs, arena layout and schedule. Built and checked without a device.
#[derive(Debug)]
pub struct Companion {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) models: Vec<Model>,
    pub(crate) capacity: usize,
    pub(crate) context: usize,
    /// Query heads per attention call: 1, all heads of one KV head, or all heads.
    pub(crate) group: usize,
    pub(crate) mode: Attn,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    causal: usize,
    stage: usize,
    slots: usize,
    stride: usize,
    words: usize,
    mask: Vec<u8>,
    g_stage: usize,
    g_row: usize,
    g_mask: usize,
    g_query: usize,
    g_attention: usize,
}

impl Companion {
    /// `dir` is a `dxcc npu-attn` folder for the pack's dimensions.
    pub fn open(dir: &Path, pack_dir: &Path, d: &Dimensions, mode: Attn) -> Result<Self> {
        let read = |f: &str| fs::read_to_string(dir.join(f)).map_err(|_| pack::invalid(&dir.join(f)));
        let meta = read("npu-attn.txt")?;
        let mut words = meta.split_whitespace();
        check(words.next() == Some("QWEN3-A1"), "unknown NPU attention graph version")?;
        let cap = words.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        let dims =
            fs::read_to_string(pack_dir.join("dims.txt")).map_err(|_| pack::invalid(&pack_dir.join("dims.txt")))?;
        check(
            words.eq(dims.split_whitespace())
                && (64..=2048).contains(&cap)
                && cap.is_multiple_of(64)
                && d.context <= cap
                && cap <= d.rotary_rows,
            "NPU attention graphs disagree with dims.txt or context",
        )?;
        check(
            d.head_dim == HD
                && d.qk_norm
                && !d.convolution.contains(&true)
                && d.kv_heads > 0
                && d.heads.is_multiple_of(d.kv_heads),
            "NPU attention expects Qwen3 GQA attention with head_dim 128",
        )?;
        let per_kv = d.heads / d.kv_heads;
        let group = match mode {
            Attn::Head => 1,
            Attn::Group => per_kv,
            Attn::Layer => d.heads,
        };
        check(mode != Attn::Group || per_kv > 1, "grouped NPU attention needs more query than KV heads")?;
        let n = (d.heads + 2 * d.kv_heads) * HD;
        let attention = match mode {
            Attn::Head => "attention".into(),
            Attn::Group => format!("attention-g{group}"),
            Attn::Layer => "attention-layer".into(),
        };
        // A Q group moves as one 256-word row when it has that width.
        let query = if group * HD == 256 { 256 } else { HD };
        let mut names = vec![format!("stage-{n}"), "move-128".into(), format!("move-{cap}")];
        for name in [format!("move-{query}"), attention] {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        let index = |name: &str| names.iter().position(|x| x == name).unwrap();
        let (g_stage, g_row, g_mask) = (0, 1, index(&format!("move-{cap}")));
        let (g_query, g_attention) = (index(&format!("move-{query}")), names.len() - 1);
        let paths: Vec<_> = names.iter().map(|s| dir.join(format!("{s}.dxnn"))).collect();
        let mut models = Vec::with_capacity(paths.len());
        for (path, name) in paths.iter().zip(&names) {
            let m = dx_rt::inspect(path)?;
            let row = |ts: &[dx_rt::Tensor], len: usize| {
                matches!(ts, [t] if t.dtype == DType::F32 && !t.blocked && t.batch == 1 && t.rows == 1
                    && t.offset == 0 && t.elements() == len && u64::from(t.bytes) == bytes(len))
            };
            let (input, output) = if let Some(w) = name.strip_prefix("move-") {
                let w: usize = w.parse().unwrap();
                check(
                    u64::from(m.weight.size) == bytes(w) && u64::from(m.output_arena) == bytes(w),
                    "bad row move graph",
                )?;
                (GUARD, w)
            } else if name.starts_with("stage-") {
                (n, HD)
            } else if mode == Attn::Layer {
                (n + HD + cap + d.kv_heads * 2 * cap * HD, group * HD)
            } else {
                (group * HD + cap + 2 * cap * HD, group * HD)
            };
            if !row(&m.inputs, input) || !row(&m.outputs, output) || u64::from(m.input_bytes) != bytes(input) {
                return Err(Error::invalid(format!(
                    "expected a contiguous FP32 {input} -> {output} row in {}",
                    path.display()
                )));
            }
            models.push(m);
        }
        check_stage(&models[g_stage])?;
        let words_of = |g: usize| (models[g].input_bytes / 4 + models[g].output_arena / 4) as usize;
        let causal = GUARD;
        let stage = causal + cap * cap + GUARD;
        let slots = stage + words_of(g_stage) + GUARD;
        let stride = words_of(g_attention) + GUARD;
        let calls = if mode == Attn::Layer { d.layers } else { d.layers * d.kv_heads };
        let total = (slots + calls * stride).next_multiple_of(PAGE / 4);
        check(bytes(total) <= u64::from(u32::MAX) / 2, "NPU attention arena exceeds DX-M1 memory")?;
        let mask = fs::read(dir.join("causal.f32")).map_err(|_| pack::invalid(&dir.join("causal.f32")))?;
        check(mask.len() as u64 == bytes(cap * cap), "invalid causal mask table")?;
        let c = Self {
            paths,
            models,
            capacity: cap,
            context: d.context,
            group,
            mode,
            layers: d.layers,
            heads: d.heads,
            kv_heads: d.kv_heads,
            causal,
            stage,
            slots,
            stride,
            words: total,
            mask,
            g_stage,
            g_row,
            g_mask,
            g_query,
            g_attention,
        };
        // Check every binding at both ends of the layer and position ranges.
        for layer in [0, d.layers - 1] {
            for pos in [0, d.context - 1] {
                for op in c.ops(layer, pos) {
                    op.call.validate(&c.models[op.call.graph], c.arena_bytes())?;
                }
            }
        }
        Ok(c)
    }

    pub fn arena_bytes(&self) -> u64 {
        bytes(self.words)
    }

    pub fn arena(&self) -> Arena {
        Arena { bytes: self.arena_bytes(), tables: vec![(bytes(self.causal), self.mask.clone())], ..Arena::default() }
    }

    /// Calls per decoded token (attention only; projections and head are extra).
    pub fn calls_per_token(&self) -> usize {
        self.layers * self.ops(0, 0).len()
    }

    /// FP32 K and V bytes on the device.
    pub fn kv_bytes(&self) -> u64 {
        bytes(2 * self.layers * self.kv_heads * self.capacity * HD)
    }

    fn slot(&self, layer: usize, kv: usize) -> usize {
        self.slots + (layer * self.kv_heads + kv) * self.stride
    }

    /// Head-major slab of one KV head: [Q (group x 128), mask, K, V].
    pub(crate) fn slab(&self, layer: usize, kv: usize) -> (usize, usize, usize) {
        let q = self.slot(layer, kv);
        let mask = q + self.group * HD;
        (q, mask, mask + self.capacity)
    }

    fn row(&self, graph: usize, dst: usize, src: usize) -> Op {
        Op { call: ArenaCall { graph, input: bytes(dst - GUARD), row: Some(bytes(src)) }, io: Io::None }
    }

    /// Per-layer slab: [Q, new K and V rows, one unused row, mask, then K
    /// and V of each KV head]. Returns its start, mask and first K row.
    pub(crate) fn layer_slab(&self, layer: usize) -> (usize, usize, usize) {
        let at = self.slots + layer * self.stride;
        let mask = at + (self.heads + 2 * self.kv_heads) * HD + HD;
        (at, mask, mask + self.capacity)
    }

    fn layer_ops(&self, layer: usize, pos: usize) -> Vec<Op> {
        let (qw, kw, cap) = (self.heads * HD, self.kv_heads * HD, self.capacity);
        let (at, mask, k) = self.layer_slab(layer);
        // The staging upload lands in place; its placeholder row is unused.
        let mut ops = vec![Op { call: ArenaCall { graph: self.g_stage, input: bytes(at), row: None }, io: Io::Upload }];
        ops.push(self.row(self.g_mask, mask, self.causal + pos * cap));
        for j in 0..self.kv_heads {
            let slab = k + j * 2 * cap * HD;
            ops.push(self.row(self.g_row, slab + pos * HD, at + qw + j * HD));
            ops.push(self.row(self.g_row, slab + (cap + pos) * HD, at + qw + kw + j * HD));
        }
        ops.push(Op { call: ArenaCall { graph: self.g_attention, input: bytes(at), row: None }, io: Io::Read(0) });
        ops
    }

    pub(crate) fn ops(&self, layer: usize, pos: usize) -> Vec<Op> {
        if self.mode == Attn::Layer {
            return self.layer_ops(layer, pos);
        }
        let (qw, kw, cap) = (self.heads * HD, self.kv_heads * HD, self.capacity);
        let per_kv = self.heads / self.kv_heads;
        let mut ops =
            vec![Op { call: ArenaCall { graph: self.g_stage, input: bytes(self.stage), row: None }, io: Io::Upload }];
        for j in 0..self.kv_heads {
            let (q, mask, k) = self.slab(layer, j);
            ops.push(self.row(self.g_mask, mask, self.causal + pos * cap));
            ops.push(self.row(self.g_row, k + pos * HD, self.stage + qw + j * HD));
            ops.push(self.row(self.g_row, k + (cap + pos) * HD, self.stage + qw + kw + j * HD));
            let attend =
                |at| Op { call: ArenaCall { graph: self.g_attention, input: bytes(q), row: None }, io: Io::Read(at) };
            let first = j * per_kv;
            if self.group > 1 {
                let width = if self.g_query == self.g_row { HD } else { 256 };
                for i in (0..self.group * HD).step_by(width) {
                    ops.push(self.row(self.g_query, q + i, self.stage + first * HD + i));
                }
                ops.push(attend(first * HD));
            } else {
                for h in first..first + per_kv {
                    ops.push(self.row(self.g_row, q, self.stage + h * HD));
                    ops.push(attend(h * HD));
                }
            }
        }
        ops
    }
}

/// Device state of a loaded session: companion graphs start at `first`.
#[derive(Debug)]
pub struct NpuAttention {
    pub(crate) companion: Companion,
    first: usize,
    staging: Vec<f32>,
    /// Per layer, the K rows of the prompt's first position (see `stage_rows`).
    centers: Vec<f32>,
    /// `DX_NPU_ATTN_DUMP`: host file for offline replay of each layer step.
    dump: Option<fs::File>,
}

impl NpuAttention {
    pub fn new(companion: Companion, first: usize) -> Result<Self> {
        let n = (companion.heads + 2 * companion.kv_heads) * HD;
        let dump = match std::env::var_os("DX_NPU_ATTN_DUMP") {
            Some(path) => Some(fs::File::create(&path).map_err(|e| Error::system(&path.to_string_lossy(), &e))?),
            None => None,
        };
        let centers = vec![0.; companion.layers * companion.kv_heads * HD];
        Ok(Self { companion, first, staging: vec![0.; n], centers, dump })
    }

    /// Fill the staging rows. K is uploaded relative to the K rows of the
    /// prompt's first position: every score of a query then shifts by the
    /// same q.k0, which softmax cancels, while FP24 products and sums see
    /// much smaller terms. Masked stale rows of an earlier prompt keep their
    /// old offset and stay masked.
    pub(crate) fn stage_rows(&mut self, layer: usize, pos: usize, q: &[f32], k: &[f32], v: &[f32]) {
        let (qw, kw) = (q.len(), k.len());
        let center = &mut self.centers[layer * kw..(layer + 1) * kw];
        if pos == 0 {
            center.copy_from_slice(k);
        }
        self.staging[..qw].copy_from_slice(q);
        for ((dst, &x), &c) in self.staging[qw..qw + kw].iter_mut().zip(k).zip(center.iter()) {
            *dst = x - c;
        }
        self.staging[qw + kw..].copy_from_slice(v);
    }

    pub fn calls_per_token(&self) -> usize {
        self.companion.calls_per_token()
    }

    pub fn kv_bytes(&self) -> u64 {
        self.companion.kv_bytes()
    }

    /// Attend one layer with rotated `q` and the new `k`, `v` rows.
    /// Returns summed firmware microseconds.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        session: &mut Session,
        layer: usize,
        pos: usize,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        out: &mut [f32],
    ) -> Result<u64> {
        let c = &self.companion;
        let (qw, kw) = (c.heads * HD, c.kv_heads * HD);
        check(
            layer < c.layers && pos < c.context && q.len() == qw && k.len() == kw && v.len() == kw && out.len() == qw,
            "invalid NPU attention step",
        )?;
        let width = c.group * HD;
        self.stage_rows(layer, pos, q, k, v);
        let c = &self.companion;
        let mut us = 0u64;
        for op in c.ops(layer, pos) {
            let call = ArenaCall { graph: self.first + op.call.graph, ..op.call };
            us += u64::from(match op.io {
                Io::None => session.arena_call(call, None, None)?,
                Io::Upload => session.arena_call(call, Some(bytemuck::cast_slice(&self.staging)), None)?,
                Io::Read(at) => {
                    session.arena_call(call, None, Some(bytemuck::cast_slice_mut(&mut out[at..at + width])))?
                }
            });
        }
        if let Some(file) = self.dump.as_mut() {
            use std::io::Write;
            let mut record = DUMP_TAG.to_vec();
            record.extend_from_slice(&(layer as u32).to_le_bytes());
            record.extend_from_slice(&(pos as u32).to_le_bytes());
            record.extend_from_slice(bytemuck::cast_slice(&self.staging));
            record.extend_from_slice(bytemuck::cast_slice(out));
            file.write_all(&record).map_err(|e| Error::system("DX_NPU_ATTN_DUMP", &e))?;
        }
        Ok(us)
    }
}

pub mod probe;

#[cfg(test)]
mod tests;
