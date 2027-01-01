// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

//! Resident Qwen3-VL 2B tower for fixed-shape, packed RGB8 stills.

use super::qwen3_vl_full::{
    DeepStackFeature, GUARD_BYTES, MemoryLedger, ModelLayout, ModelManifest, Qwen3VlModel, StepResult,
    check_flat_graph, check_move_graph,
};
use super::{bytes, check};
use crate::npu_attn::shared::Slab;
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, DType, Model, Session, SessionPlan, Submission};
use serde_json::Value;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};

pub const STILL32_IMAGE_BYTES: usize = 32 * 32 * 3;
pub const IMAGE_TOKEN: usize = 151655;
const PATCHES: usize = 4;
const WIDTH: usize = 1024;
const QKV: usize = 3 * WIDTH;
const SPATIAL: usize = 2 * WIDTH + 64;
const ROWS: usize = PATCHES * WIDTH;
const MATRIX_WORDS: usize = 16 * WIDTH;
const TEXT: usize = 2048;
const DEPTH: usize = 24;
const TAPS: [usize; 3] = [5, 11, 17];
const TEXT_HEAD: usize = 128;

#[derive(Clone, Copy, Debug)]
struct Geometry {
    height: usize,
    width: usize,
    resized_height: usize,
}

impl Geometry {
    fn image_bytes(self) -> usize {
        self.height * self.width * 3
    }

    fn merged(self) -> (usize, usize) {
        (self.resized_height / 32, self.width / 32)
    }

    fn patches(self) -> usize {
        let (h, w) = self.merged();
        PATCHES * h * w
    }

    fn slab(self) -> Slab {
        Slab {
            width: 64,
            capacity: self.patches().next_multiple_of(64),
            heads: 16,
            kv_heads: 16,
            residual: 0,
            packed: true,
        }
    }
}

struct Frame {
    project: usize,
    mrope: usize,
    positions: Vec<u8>,
    text_axes: Vec<u8>,
}

const STILL32: Geometry = Geometry { height: 32, width: 32, resized_height: 32 };

struct Graphs {
    patch: usize,
    frame: Option<Frame>,
    shape: Geometry,
    rotary: Option<usize>,
    block_move: Option<usize>,
    // v5 stages a complete QKV tile and a tile of merged text features.
    tile_moves: Option<[usize; 2]>,
    attention: usize,
    kv_transpose: Option<usize>,
    moves: [usize; 5],
    range: Range<usize>,
    blocks: Vec<[usize; 3]>,
    activation: usize,
    mergers: [Option<[usize; 2]>; 4],
}

impl Graphs {
    fn block_words(&self) -> usize {
        if self.tile_moves.is_some() {
            match self.shape.patches() {
                784 => 112 * WIDTH,
                _ => 80 * WIDTH,
            }
        } else if self.block_move.is_some() {
            MATRIX_WORDS
        } else {
            ROWS
        }
    }

    fn merge_rows(&self) -> usize {
        if self.tile_moves.is_some() { self.block_words() / ROWS } else { 1 }
    }

    fn check(&self, plan: &SessionPlan) -> Result<()> {
        let flat = |graph, input, output, name| check_flat_graph(&plan.models()[graph], input, output, name);
        let patch = &plan.models()[self.patch];
        let shape = self.shape;
        let raster_words = shape.patches() * WIDTH;
        check(
            matches!(patch.inputs.as_slice(), [input]
                if input.dtype == DType::U8 && input.shape == [1, shape.height as u32, shape.width as u32, 3]
                    && input.offset == 0 && input.stride as usize == shape.width * 3 && !input.transpose)
                && patch.input_bytes as usize == shape.image_bytes()
                && matches!(patch.outputs.as_slice(), [output]
                    if output.dtype == DType::F32 && output.shape == [1, raster_words as u32]
                        && output.offset == 0 && !output.transpose)
                && u64::from(patch.output_bytes) == bytes(raster_words)
                && patch.output_arena >= patch.output_bytes
                && patch.output_arena.is_multiple_of(64),
            "vision frontend must map packed RGB8 to contiguous patch rows",
        )?;
        if let Some(rotary) = self.rotary {
            flat(rotary, SPATIAL, 2 * WIDTH, "vision rotary")?;
        }
        if let Some(frame) = &self.frame {
            flat(frame.project, 2 * ROWS, ROWS, "vision patch projection")?;
            flat(frame.mrope, 3 * TEXT_HEAD, TEXT_HEAD, "vision M-RoPE")?;
            check_move_graph(&plan.models()[self.moves[4]], TEXT_HEAD, "text rotary move")?;
        }
        let slab = Slab { packed: self.kv_transpose.is_none(), ..shape.slab() };
        if let Some(mover) = self.block_move {
            check(matches!(shape.patches(), 784 | 1200), "unsupported matrix attention geometry")?;
            if let Some([qkv, feature]) = self.tile_moves {
                check_move_graph(&plan.models()[qkv], 3 * self.block_words(), "vision QKV move")?;
                check_move_graph(&plan.models()[feature], TEXT * self.merge_rows(), "vision feature move")?;
            }
            check_move_graph(&plan.models()[mover], self.block_words(), "vision tile move")?;
            flat(self.attention, shape.patches() * (QKV + 64), raster_words, "vision matrix attention")?;
            check(plan.models()[self.attention].inputs[0].name == "vision_qkv_rope_v1", "vision QKV layout mismatch")?;
        } else {
            flat(self.attention, slab.input_words(), WIDTH, "vision attention")?;
            check(
                plan.models()[self.attention].inputs[0].name == slab.input_name(),
                "vision attention cache order mismatch",
            )?;
        }
        if let Some(graph) = self.kv_transpose {
            let cache = 2 * WIDTH * slab.capacity;
            flat(graph, slab.input_words(), cache, "vision K/V transpose")?;
            check(u64::from(plan.models()[graph].output_arena) == bytes(cache), "unexpected K/V transpose scratch")?;
        }
        let r = self.merge_rows();
        flat(self.activation, ROWS * r, ROWS * r, "vision merger activation")?;
        for (graph, width) in self.moves.into_iter().zip([64, WIDTH, TEXT, ROWS]) {
            check_move_graph(&plan.models()[graph], width, "vision move")?;
        }
        let words = self.block_words();
        for &[qkv, proj, ffn] in &self.blocks {
            flat(qkv, words, 3 * words, "vision qkv")?;
            flat(proj, 2 * words, words, "vision projection")?;
            flat(ffn, words, words, "vision FFN")?;
        }
        for [up, down] in self.mergers.into_iter().flatten() {
            flat(up, ROWS * r, ROWS * r, "vision merger up")?;
            flat(down, ROWS * r, TEXT * r, "vision merger down")?;
        }
        Ok(())
    }
}

fn file(base: &Path, value: &Value) -> Result<PathBuf> {
    let name = value.as_str().ok_or_else(|| Error::invalid("missing vision kit file name"))?;
    let mut components = Path::new(name).components();
    check(
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none(),
        "vision kit file must have a single path component",
    )?;
    Ok(base.join(name))
}

fn entries<const N: usize>(value: &Value) -> Result<&[Value; N]> {
    value
        .as_array()
        .and_then(|arr| arr.as_slice().try_into().ok())
        .ok_or_else(|| Error::invalid(format!("vision manifest expects an array of length {N}")))
}

fn graph_ids<const N: usize>(values: &[Value; N], add: &mut impl FnMut(&Value) -> Result<usize>) -> Result<[usize; N]> {
    let mut indices = [0; N];
    for (index, value) in indices.iter_mut().zip(values) {
        *index = add(value)?;
    }
    Ok(indices)
}

fn load_graphs(
    base: &Path,
    paths: &mut Vec<PathBuf>,
    text_limit: usize,
    range: Range<usize>,
) -> Result<(Graphs, Vec<u8>)> {
    check(range.start < range.end && range.end <= DEPTH, "invalid encoder block range")?;
    let raw = std::fs::read(base.join("vision.json")).map_err(|e| Error::system("read vision manifest", &e))?;
    let m: Value = serde_json::from_slice(&raw).map_err(|e| Error::invalid(e.to_string()))?;
    let read = |name| std::fs::read(file(base, &m[name])?).map_err(|e| Error::system("read vision table", &e));
    let (is_frame, head_major, matrix) = match m["format"].as_str() {
        Some("qwen3vl-vision-still32-v1") => (false, false, false),
        Some("qwen3vl-vision-frame-v2") => (true, false, false),
        Some("qwen3vl-vision-frame-v3") => (true, true, false),
        Some("qwen3vl-vision-frame-v4" | "qwen3vl-vision-frame-v5") => (true, false, true),
        _ => return Err(Error::invalid("unsupported Qwen3-VL vision manifest")),
    };
    let shape = if is_frame {
        let dim = |key| {
            m[key]
                .as_u64()
                .filter(|n| (32..=1024).contains(n))
                .map(|n| n as usize)
                .ok_or_else(|| Error::invalid(format!("invalid vision dimension {key}")))
        };
        let shape = Geometry { height: dim("height")?, width: dim("width")?, resized_height: dim("resized_height")? };
        check(
            shape.width.is_multiple_of(64) && shape.resized_height.is_multiple_of(32) && shape.patches() <= 2048,
            "unsupported vision frame geometry",
        )?;
        shape
    } else {
        STILL32
    };
    let rope = read("rope")?;
    check(rope.len() == shape.patches() * 64 * 4, "wrong vision rotary table length")?;
    let mut add = |value: &Value| {
        let id = paths.len();
        paths.push(file(base, value)?);
        Ok(id)
    };
    // Checkpointed inference only uploads weights for blocks and taps it executes.
    let mut blocks = Vec::with_capacity(range.len());
    for values in &entries::<DEPTH>(&m["blocks"])?[range.clone()] {
        blocks.push(graph_ids(entries(values)?, &mut add)?);
    }
    let mut mergers = [None; 4];
    if range.end == DEPTH {
        mergers[0] = Some(graph_ids(entries(&m["merger"])?, &mut add)?);
    }
    for (index, values) in entries::<3>(&m["deepstack"])?.iter().enumerate() {
        if range.contains(&TAPS[index]) {
            mergers[index + 1] = Some(graph_ids(entries(values)?, &mut add)?);
        }
    }
    let mut moves = [0; 5];
    for (slot, width) in moves.iter_mut().zip([64, WIDTH, TEXT, ROWS]) {
        *slot = add(&m["moves"][width.to_string()])?;
    }
    let frame = if is_frame {
        let positions = read("positions")?;
        let mut text_axes = if text_limit == 0 { Vec::new() } else { read("text_axes")? };
        check(positions.len() == shape.patches() * WIDTH * 4, "wrong vision position table length")?;
        check(text_axes.len() >= text_limit * 3 * TEXT_HEAD * 4, "short text M-RoPE table")?;
        text_axes.truncate(text_limit * 3 * TEXT_HEAD * 4);
        moves[4] = add(&m["moves"][TEXT_HEAD.to_string()])?;
        Some(Frame { project: add(&m["project"])?, mrope: add(&m["mrope"])?, positions, text_axes })
    } else {
        None
    };
    let tiled = m["format"] == "qwen3vl-vision-frame-v5";
    let words = if tiled {
        match shape.patches() {
            784 => 112 * WIDTH,
            1200 => 80 * WIDTH,
            _ => return Err(Error::invalid("unsupported vision tile geometry")),
        }
    } else {
        MATRIX_WORDS
    };
    Ok((
        Graphs {
            patch: add(&m["patch"])?,
            frame,
            shape,
            rotary: (!matrix).then(|| add(&m["rotary"])).transpose()?,
            block_move: matrix.then(|| add(&m["moves"][words.to_string()])).transpose()?,
            tile_moves: if tiled {
                Some([add(&m["moves"][(3 * words).to_string()])?, add(&m["moves"][(words / ROWS * TEXT).to_string()])?])
            } else {
                None
            },
            attention: add(&m["attention"])?,
            kv_transpose: head_major.then(|| add(&m["kv_transpose"])).transpose()?,
            moves,
            range,
            blocks,
            activation: add(&m["activation"])?,
            mergers,
        },
        rope,
    ))
}

#[derive(Debug)]
struct Scratch {
    patch: u64,
    project: u64,
    mrope: u64,
    positions: u64,
    text_axes: u64,
    hidden: u64,
    rotary: u64,
    packed_keys: u64,
    attention: u64,
    qkv: u64,
    proj: u64,

    merge_up: u64,

    queries: u64,
    rope: u64,
    features: [u64; 4],
    guards: Vec<u64>,
}

impl Scratch {
    fn plan(plan: &SessionPlan, g: &Graphs, base: u64) -> (Self, u64) {
        // The first tail slot is reserved for the text model's diagnostic reader.
        let mut at = base + GUARD_BYTES + bytes(TEXT);
        let mut guards = Vec::new();
        let mut alloc = |size: u64| {
            guards.push(at);
            let slot = at + GUARD_BYTES;
            at = slot + size.next_multiple_of(64);
            slot
        };
        let extent = |graph: usize| {
            let m = &plan.models()[graph];
            u64::from(m.input_bytes) + u64::from(m.output_arena)
        };
        let block = |slot: usize| g.blocks.iter().map(|l| extent(l[slot])).max().unwrap();
        let merger = |slot: usize| g.mergers.iter().flatten().map(|m| extent(m[slot])).max().unwrap_or(0);
        // A graph writes its output just beyond its input. Feed this
        // region straight into the next graph once its scratch is dead.
        let proj = alloc(block(1).max(bytes(2 * g.block_words()) + block(2)));
        let count = ROWS * g.merge_rows();
        let merge_up = alloc(merger(0).max(bytes(count) + extent(g.activation)).max(bytes(2 * count) + merger(1)));
        let mut stage = |graph| alloc(extent(graph));
        let patch = stage(g.patch);
        let (project, mrope) = g.frame.as_ref().map_or((0, 0), |f| (stage(f.project), stage(f.mrope)));
        let mut s = Self {
            patch,
            project,
            mrope,
            positions: 0,
            text_axes: 0,
            hidden: 0,
            rotary: g.rotary.map_or(0, stage),
            packed_keys: 0,
            attention: 0,
            qkv: alloc(block(0)),
            proj,
            merge_up,
            queries: if g.block_move.is_some() { 0 } else { alloc(bytes(g.shape.patches() * WIDTH)) },
            rope: if g.block_move.is_some() { 0 } else { alloc(bytes(g.shape.patches() * 64)) },
            guards: Vec::new(),
            features: std::array::from_fn(|_| alloc(bytes(g.shape.patches() / PATCHES * TEXT))),
        };
        // The transpose consumes [packed K/V, query header, mask] and writes
        // the head-major cache immediately after the mask. The header and
        // mask stay live for all queries. Older kits write K/V there directly.
        let slab = g.shape.slab();
        let prefix = if g.kv_transpose.is_some() { bytes(2 * WIDTH * slab.capacity) } else { 0 };
        let m = &plan.models()[g.attention];
        let stage_start = alloc(prefix + u64::from(m.input_bytes) + u64::from(m.output_arena));
        s.attention = stage_start + prefix;
        if g.block_move.is_some() {
            s.rope = s.attention + bytes(g.shape.patches() * QKV);
        }
        s.packed_keys = if g.kv_transpose.is_some() {
            stage_start
        } else {
            stage_start + bytes(slab.header_words() + slab.capacity)
        };
        if let Some(frame) = &g.frame {
            s.positions = alloc(frame.positions.len() as u64);
            if !frame.text_axes.is_empty() {
                s.text_axes = alloc(frame.text_axes.len() as u64);
            }
            s.hidden = alloc(bytes(g.shape.patches() * WIDTH));
        }
        s.guards = guards;
        (s, at - base)
    }
}

fn output(m: &Model, input: u64) -> u64 {
    input + u64::from(m.input_bytes)
}

fn inference_calls(
    plan: &SessionPlan,
    g: &Graphs,
    s: &Scratch,
    arena: u64,
) -> Result<(Vec<ArenaCall>, [usize; DEPTH + 1])> {
    let m = plan.models();
    let [move64, move1024, move2048, move4096, _] = g.moves;
    let patches = g.shape.patches();
    let slab = g.shape.slab();
    let mut calls = Vec::new();
    let transfer = |calls: &mut Vec<ArenaCall>, graph, old, new| -> Result<()> {
        let model = &m[graph];
        calls.extend(ArenaCall::row_move(graph, model, arena, old, new, None)?);
        Ok(())
    };
    let launch = |calls: &mut Vec<ArenaCall>, graph, input| -> Result<u64> {
        let call = ArenaCall { graph, input, row: None };
        call.validate(&m[graph], arena)?;
        calls.push(call);
        Ok(output(&m[graph], input))
    };
    let merge = |calls: &mut Vec<ArenaCall>, hidden, slot: usize, index: usize| -> Result<()> {
        let [up, down] = g.mergers[slot].ok_or_else(|| Error::invalid("missing vision merger"))?;
        let (input, output) =
            g.tile_moves.map_or((move4096, move2048), |[_, feature]| (g.block_move.unwrap(), feature));
        transfer(calls, input, hidden, s.merge_up)?;
        let merged = launch(calls, up, s.merge_up)?;
        let activated = launch(calls, g.activation, merged)?;
        let feature = launch(calls, down, activated)?;
        transfer(calls, output, feature, s.features[slot] + bytes(index * TEXT))
    };
    let hidden = if g.range.start != 0 {
        s.hidden
    } else {
        let raster = launch(&mut calls, g.patch, s.patch)?;
        if let Some(frame) = &g.frame {
            for tile in 0..patches / PATCHES {
                let offset = bytes(tile * ROWS);
                transfer(&mut calls, move4096, raster + offset, s.project)?;
                transfer(&mut calls, move4096, s.positions + offset, s.project + bytes(ROWS))?;
                let patch = launch(&mut calls, frame.project, s.project)?;
                transfer(&mut calls, move4096, patch, s.hidden + offset)?;
            }
            s.hidden
        } else {
            raster
        }
    };
    let words = g.block_words();
    let mover = g.block_move.unwrap_or(move4096);
    let tiles = patches * WIDTH / words;
    let mut ends = [0; DEPTH + 1];
    for (layer, &[qkv, proj, ffn]) in g.range.clone().zip(&g.blocks) {
        // All K/V rows must be resident before launching a bidirectional query.
        let keys = s.packed_keys;
        let values = keys + bytes(slab.capacity * WIDTH);
        for tile in 0..tiles {
            transfer(&mut calls, mover, hidden + bytes(tile * words), s.qkv)?;
            let qkv_out = launch(&mut calls, qkv, s.qkv)?;
            if let Some([qkv_move, _]) = g.tile_moves {
                transfer(&mut calls, qkv_move, qkv_out, s.attention + bytes(3 * tile * words))?;
                continue;
            }
            if g.block_move.is_some() {
                for part in 0..3 {
                    transfer(
                        &mut calls,
                        mover,
                        qkv_out + bytes(part * words),
                        s.attention + bytes((3 * tile + part) * words),
                    )?;
                }
                continue;
            }
            for lane in 0..PATCHES {
                let patch = tile * PATCHES + lane;
                let row = qkv_out + bytes(lane * QKV);
                let patch_offset = bytes(patch * WIDTH);
                transfer(&mut calls, move2048, row, s.rotary)?;
                transfer(&mut calls, move64, s.rope + bytes(patch * 64), s.rotary + bytes(2 * WIDTH))?;
                let rotated = launch(&mut calls, g.rotary.unwrap(), s.rotary)?;
                transfer(&mut calls, move1024, rotated, s.queries + patch_offset)?;
                transfer(&mut calls, move1024, rotated + bytes(WIDTH), keys + patch_offset)?;
                transfer(&mut calls, move1024, row + bytes(2 * WIDTH), values + patch_offset)?;
            }
        }
        if let Some(graph) = g.kv_transpose {
            let cache = launch(&mut calls, graph, keys)?;
            debug_assert_eq!(cache, s.attention + bytes(slab.header_words() + slab.capacity));
        }
        let image = g.block_move.map(|_| launch(&mut calls, g.attention, s.attention)).transpose()?;
        for tile in 0..tiles {
            if let Some(ctx) = image {
                transfer(&mut calls, mover, ctx + bytes(tile * words), s.proj)?;
            } else {
                for lane in 0..PATCHES {
                    let patch_offset = bytes((tile * PATCHES + lane) * WIDTH);
                    transfer(&mut calls, move1024, s.queries + patch_offset, s.attention)?;
                    let context = launch(&mut calls, g.attention, s.attention)?;
                    transfer(&mut calls, move1024, context, s.proj + bytes(lane * WIDTH))?;
                }
            }
            let row = hidden + bytes(tile * words);
            transfer(&mut calls, mover, row, s.proj + bytes(words))?;
            let residual = launch(&mut calls, proj, s.proj)?;
            let result = launch(&mut calls, ffn, residual)?;
            transfer(&mut calls, mover, result, row)?;
        }
        let slot =
            if layer + 1 == DEPTH { Some(0) } else { TAPS.iter().position(|&block| block == layer).map(|tap| tap + 1) };
        if let Some(slot) = slot {
            for index in (0..patches / PATCHES).step_by(g.merge_rows()) {
                merge(&mut calls, hidden + bytes(index * ROWS), slot, index)?;
            }
        }
        ends[layer + 1] = calls.len();
    }
    Ok((calls, ends))
}

#[derive(Debug)]
pub struct Qwen3VlVision {
    calls: Vec<ArenaCall>,
    ends: [usize; DEPTH + 1],
    next_block: usize,
    range: Range<usize>,
    hidden: u64,
    rows: [u64; 4],
    diagnostic: ArenaCall,
    encoder_guards: Vec<ArenaCall>,
    arena_bytes: u64,
    ready: bool,
    shape: Geometry,
    mrope: Option<ImageRotary>,
}

pub type Still32Vision = Qwen3VlVision;

#[derive(Debug)]
struct ImageRotary {
    graph: usize,
    mover: usize,
    stage: u64,
    axes: u64,
}

struct PlannedVision {
    graphs: Graphs,
    scratch: Scratch,
    rope: Vec<u8>,
    plan: SessionPlan,
    layout: ModelLayout,
    model: Qwen3VlModel,
}

impl PlannedVision {
    fn new(text: &ModelManifest, dir: &Path) -> Result<Self> {
        check(
            text.config.width == TEXT
                && text.config.head_dim == TEXT_HEAD
                && text.config.vocab > IMAGE_TOKEN
                && text.config.deepstack_layers == [0, 1, 2],
            "vision graph requires Qwen3-VL 2B with three enabled DeepStack text layers",
        )?;
        let mut paths = text.paths.clone();
        let (graphs, rope) = load_graphs(dir, &mut paths, text.config.limit, 0..DEPTH)?;
        let plan = SessionPlan::open(&paths)?;
        graphs.check(&plan)?;
        let prefix = ModelLayout::plan(&plan, &text.config, text.graphs)?;
        let (scratch, tail_bytes) = Scratch::plan(&plan, &graphs, prefix.tail);
        let layout = ModelLayout::plan_with_tail(&plan, &text.config, text.graphs, tail_bytes)?;
        let model = Qwen3VlModel::new(&plan, text.config.clone(), text.graphs, layout.clone())?;
        Ok(Self { graphs, scratch, rope, plan, layout, model })
    }

    fn arena(&self, text: &ModelManifest, guard_fill: Option<u8>) -> Result<Arena> {
        let mut arena = self.layout.arena(&text.tables(), guard_fill)?;
        if self.graphs.block_move.is_some() {
            return Ok(arena);
        }
        let shape = self.graphs.shape;
        let slab = shape.slab();
        // Visible patches precede zero-initialized K/V padding.
        let mut mask = vec![0; slab.capacity * 4];
        for word in mask.chunks_exact_mut(4).take(shape.patches()) {
            word.copy_from_slice(&1.0f32.to_le_bytes());
        }
        arena.tables.push((self.scratch.attention + bytes(slab.header_words()), mask));
        Ok(arena)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VisionTiming {
    pub firmware_us: u64,
    pub calls: usize,
}

impl Qwen3VlVision {
    /// Compute combined text and vision memory without opening the device.
    pub fn memory(text: &ModelManifest, vision_dir: &Path) -> Result<MemoryLedger> {
        let planned = PlannedVision::new(text, vision_dir)?;
        inference_calls(&planned.plan, &planned.graphs, &planned.scratch, planned.layout.arena_bytes)?;
        Ok(planned.model.memory())
    }

    pub fn image_tokens(&self) -> usize {
        self.shape.patches() / PATCHES
    }

    /// Load vision and text graphs into a single arena. Only immutable tables
    /// are placed by the loader. All input-dependent activations stay on device.
    pub fn load(
        text: &ModelManifest,
        vision_dir: &Path,
        guard_fill: Option<u8>,
        spin_us: u32,
    ) -> Result<(Self, Qwen3VlModel, Session)> {
        Self::load_from(text, vision_dir, guard_fill, spin_us, None)
    }

    /// Restore opaque device bytes for a segmented diagnostic. Block 24 needs
    /// only the four output grids, so the text diagnostic has its own hold.
    pub fn load_diagnostic(
        text: &ModelManifest,
        vision_dir: &Path,
        guard_fill: Option<u8>,
        block: usize,
        from: &Path,
    ) -> Result<(Self, Qwen3VlModel, Session)> {
        check((1..=DEPTH).contains(&block), "invalid vision diagnostic block")?;
        Self::load_from(text, vision_dir, guard_fill, 0, Some((block, from)))
    }

    fn load_from(
        text: &ModelManifest,
        vision_dir: &Path,
        guard_fill: Option<u8>,
        spin_us: u32,
        checkpoint: Option<(usize, &Path)>,
    ) -> Result<(Self, Qwen3VlModel, Session)> {
        let planned = PlannedVision::new(text, vision_dir)?;
        let mut arena = planned.arena(text, guard_fill)?;
        let PlannedVision { graphs, scratch, rope, plan, layout, model } = planned;
        let vision = Self::prepare(&plan, graphs, scratch, rope, &mut arena, layout.tail, checkpoint)?;
        let session = plan.with_arena(arena).load(Submission::Fast, spin_us)?;
        Ok((vision, model, session))
    }

    /// Load just the frame encoder. A diagnostic segment can resume from
    /// opaque device bytes without loading any decoder weights or KV state.
    pub fn load_encoder(
        vision_dir: &Path,
        guard: u8,
        end: usize,
        checkpoint: Option<(usize, &Path)>,
    ) -> Result<(Self, Session)> {
        let mut paths = Vec::new();
        let first = checkpoint.map_or(0, |(block, _)| block);
        let (graphs, rope) = load_graphs(vision_dir, &mut paths, 0, first..end)?;
        check(graphs.block_move.is_some(), "encoder-only load requires a v4 camera kit")?;
        let plan = SessionPlan::open(&paths)?;
        graphs.check(&plan)?;
        let (mut scratch, extent) = Scratch::plan(&plan, &graphs, 0);
        scratch.guards.push(extent);
        let mut arena = Arena { bytes: (extent + GUARD_BYTES).next_multiple_of(4096), ..Arena::default() };
        let mut guards = Vec::new();
        for &at in &scratch.guards {
            arena.tables.push((at, vec![guard; GUARD_BYTES as usize]));
            guards.push(ArenaCall { graph: graphs.moves[0], input: 0, row: Some(at) });
        }
        let mut vision = Self::prepare(&plan, graphs, scratch, rope, &mut arena, 0, checkpoint)?;
        vision.encoder_guards = guards;
        let session = plan.with_arena(arena).load(Submission::Fast, 0)?;
        Ok((vision, session))
    }

    pub fn check_encoder_guards(&self, session: &mut Session, guard: u8) -> Result<()> {
        check(!self.encoder_guards.is_empty(), "no encoder guards")?;
        for &call in &self.encoder_guards {
            let mut data = [0u8; GUARD_BYTES as usize];
            session.arena_call(call, None, Some(&mut data))?;
            check(data == [guard; GUARD_BYTES as usize], "vision encoder guard was modified")?;
        }
        Ok(())
    }

    fn prepare(
        plan: &SessionPlan,
        graphs: Graphs,
        scratch: Scratch,
        rope: Vec<u8>,
        arena: &mut Arena,
        tail: u64,
        checkpoint: Option<(usize, &Path)>,
    ) -> Result<Self> {
        let (calls, ends) = inference_calls(plan, &graphs, &scratch, arena.bytes)?;
        arena.tables.push((scratch.rope, rope));
        let mrope = graphs.frame.map(|frame| {
            if graphs.range.start == 0 {
                arena.tables.push((scratch.positions, frame.positions));
            }
            if !frame.text_axes.is_empty() {
                arena.tables.push((scratch.text_axes, frame.text_axes));
            }
            ImageRotary { graph: frame.mrope, mover: graphs.moves[4], stage: scratch.mrope, axes: scratch.text_axes }
        });
        let next_block = checkpoint.map_or(0, |(block, _)| block);
        let vision = Self {
            calls,
            ends,
            next_block,
            range: graphs.range,
            hidden: scratch.hidden,
            rows: scratch.features,
            diagnostic: ArenaCall { graph: graphs.moves[2], input: tail, row: None },
            encoder_guards: Vec::new(),
            arena_bytes: arena.bytes,
            ready: next_block == DEPTH,
            shape: graphs.shape,
            mrope,
        };
        if let Some((block, from)) = checkpoint {
            for (name, at, len) in vision.checkpoint_regions(block)? {
                let file = from.join(name);
                let actual = std::fs::metadata(&file).map_err(|e| Error::system("read vision checkpoint", &e))?.len();
                check(actual == len as u64, "wrong vision checkpoint byte count")?;
                arena.files.push((at, file));
            }
        }
        Ok(vision)
    }

    /// Upload uninterpreted RGB sample bytes and execute all vision layers.
    pub fn encode(&mut self, session: &mut Session, rgb: &[u8]) -> Result<VisionTiming> {
        check(self.range == (0..DEPTH), "only a segment of the encoder is loaded")?;
        self.ready = false;
        self.next_block = 0;
        self.encode_through(session, DEPTH, Some(rgb))
    }

    /// Execute complete vision blocks up to `end` (exclusive). Pass RGB
    /// only for the first call. The ordinary path calls this once.
    pub fn encode_through(&mut self, session: &mut Session, end: usize, rgb: Option<&[u8]>) -> Result<VisionTiming> {
        let start = self.next_block;
        check(start < end && self.range.contains(&start) && end <= self.range.end, "invalid vision block range")?;
        check(session.arena_bytes() == self.arena_bytes, "vision session arena size changed")?;
        check(rgb.map(<[u8]>::len) == (start == 0).then(|| self.shape.image_bytes()), "wrong RGB sample byte count")?;
        let calls = &self.calls[self.ends[start]..self.ends[end]];
        let mut firmware_us = 0;
        for (index, &call) in calls.iter().enumerate() {
            let upload = if index == 0 { rgb } else { None };
            firmware_us += u64::from(session.arena_call(call, upload, None)?);
        }
        self.next_block = end;
        self.ready = end == DEPTH;
        Ok(VisionTiming { firmware_us, calls: calls.len() })
    }

    fn checkpoint_regions(&self, block: usize) -> Result<Vec<(&'static str, u64, usize)>> {
        check(self.mrope.is_some() && (1..=DEPTH).contains(&block), "checkpoint requires a camera profile")?;
        let mut regions = Vec::new();
        let grid_bytes = self.image_tokens() * TEXT * 4;
        if block == DEPTH {
            regions.push(("main.bin", self.rows[0], grid_bytes));
        } else {
            regions.push(("hidden.bin", self.hidden, self.shape.patches() * WIDTH * 4));
        }
        for (index, (tap, name)) in
            TAPS.into_iter().zip(["deepstack0.bin", "deepstack1.bin", "deepstack2.bin"]).enumerate()
        {
            if tap < block {
                regions.push((name, self.rows[index + 1], grid_bytes));
            }
        }
        Ok(regions)
    }

    /// Save a completed block prefix for the segmented diagnostic.
    pub fn save_diagnostic(&self, session: &mut Session, to: &Path) -> Result<()> {
        check(session.arena_bytes() == self.arena_bytes, "vision session arena size changed")?;
        std::fs::create_dir_all(to).map_err(|e| Error::system("create vision checkpoint", &e))?;
        for (name, at, len) in self.checkpoint_regions(self.next_block)? {
            let mut buffer = vec![0; len];
            self.read_rows(session, at, &mut buffer)?;
            std::fs::write(to.join(name), buffer).map_err(|e| Error::system("write vision checkpoint", &e))?;
        }
        Ok(())
    }

    /// Consume all resident image tokens and their corresponding DeepStack rows.
    /// Predict from the last image row when requested.
    pub fn step_image(
        &self,
        text: &mut Qwen3VlModel,
        session: &mut Session,
        pos: usize,
        predict: bool,
    ) -> Result<StepResult> {
        check(self.encoder_guards.is_empty(), "encoder-only session has no text model")?;
        check(self.ready && session.arena_bytes() == self.arena_bytes, "vision features are not ready")?;
        let count = self.image_tokens();
        let base = text.image_base(pos, count)?;
        let (height, width) = self.shape.merged();
        let mut result = StepResult { predicted_token: None, firmware_us: 0, calls: 0 };
        for index in 0..count {
            let at = bytes(index * TEXT);
            let deepstack: [DeepStackFeature; 3] =
                std::array::from_fn(|layer| DeepStackFeature { layer, row_offset: self.rows[layer + 1] + at });
            let image = Some(self.rows[0] + at);
            let predict = predict && index + 1 == count;
            let step = if let Some(rotary) = &self.mrope {
                let coords = [base, base + index / width, base + index % width];
                for (axis, coord) in coords.into_iter().enumerate() {
                    let src = rotary.axes + bytes((coord * 3 + axis) * TEXT_HEAD);
                    let dst = rotary.stage + bytes(axis * TEXT_HEAD);
                    let moves = ArenaCall::row_move(
                        rotary.mover,
                        session.model(rotary.mover)?,
                        self.arena_bytes,
                        src,
                        dst,
                        None,
                    )?;
                    for call in moves {
                        result.firmware_us += u64::from(session.arena_call(call, None, None)?);
                        result.calls += 1;
                    }
                }
                let call = ArenaCall { graph: rotary.graph, input: rotary.stage, row: None };
                result.firmware_us += u64::from(session.arena_call(call, None, None)?);
                result.calls += 1;
                let rope = rotary.stage + bytes(3 * TEXT_HEAD);
                text.step_from_rotary(session, IMAGE_TOKEN, pos + index, image, &deepstack, predict, rope)?
            } else {
                text.step_from(session, IMAGE_TOKEN, pos, image, &deepstack, predict)?
            };
            result.predicted_token = step.predicted_token;
            result.firmware_us += step.firmware_us;
            result.calls += step.calls;
        }
        text.finish_image(count, height.max(width));
        Ok(result)
    }

    /// Diagnostic only. Read the main embedding grid followed by the three DeepStack grids.
    pub fn read_features(&self, session: &mut Session) -> Result<Vec<u8>> {
        check(self.ready && session.arena_bytes() == self.arena_bytes, "vision features are not ready")?;
        let count = self.image_tokens();
        let mut features = vec![0; 4 * count * TEXT * 4];
        for (&base, grid) in self.rows.iter().zip(features.chunks_exact_mut(count * TEXT * 4)) {
            self.read_rows(session, base, grid)?;
        }
        Ok(features)
    }

    fn read_rows(&self, session: &mut Session, base: u64, dst: &mut [u8]) -> Result<()> {
        for (index, dst) in dst.chunks_exact_mut(TEXT * 4).enumerate() {
            let call = ArenaCall { row: Some(base + bytes(index * TEXT)), ..self.diagnostic };
            session.arena_call(call, None, Some(dst))?;
        }
        Ok(())
    }
}
