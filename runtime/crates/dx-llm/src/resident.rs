// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Qwen3 decode with resident projections, activations and FP32 KV.
//! The host selects row addresses. A schedule is checked before device open.

pub mod ling3_full;
pub mod ling3_kda;
pub mod ling3_mla;
pub mod ling3_moe;
pub mod openpilot;
pub mod qwen3_vl;
pub mod qwen3_vl_full;
pub mod qwen3_vl_vision;
pub mod smolvla;
pub mod smolvla_attention;
pub mod smolvla_camera;
pub mod smolvla_prefix;
pub mod tts;

use crate::{Engine, Error, Residency, Result, Timing, check_quant, dense::Dimensions, ms, pack};
use dx_rt::{DType, ResidentCall, ResidentSession, SessionPlan};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    time::Instant,
};

pub(crate) const LIMIT: u64 = (4096 - 80) << 20;
const HD: usize = 128;
const GUARD: usize = 64; // unused input of row-transfer graphs, in FP32 words

fn check(ok: bool, message: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(Error::invalid(message)) }
}

fn bytes(words: usize) -> u64 {
    4 * words as u64
}

#[derive(Clone, Copy, Debug)]
enum Index {
    Fixed,
    Token(usize),
    ReadPosition(usize),
    WritePosition,
    Draw(usize),
}

#[derive(Clone, Copy, Debug)]
struct Step {
    call: ResidentCall,
    index: Index,
}
impl Step {
    fn bind(self, id: usize, pos: usize, draw: usize) -> ResidentCall {
        let mut c = self.call;
        match self.index {
            Index::Fixed => (),
            Index::Token(stride) => c.row = c.row.map(|at| at + bytes(id * stride)),
            Index::ReadPosition(stride) => c.row = c.row.map(|at| at + bytes(pos * stride)),
            Index::Draw(stride) => c.row = c.row.map(|at| at + bytes(draw * stride)),
            Index::WritePosition => c.input += bytes(pos * HD),
        }
        c
    }
}

#[derive(Debug, Clone, Copy)]
struct Graph {
    id: usize,
    input: usize,
    output: usize,
    arena: usize,
    weight: usize,
}

/// Gumbel-max draws are prepared offline by the compiler. Reserve one
/// independent noise row per predicted token across the entire session.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub seed: u64,
    pub draws: usize,
}

#[derive(Debug)]
struct Noise {
    file: PathBuf,
    rows: usize,
    temperature: usize,
    config: Sampling,
}

#[derive(Debug)]
struct Program {
    noise: Option<Noise>,
    dims: Dimensions,
    steps: Vec<Step>,
    head: usize,
    arena: usize,
    embedding: usize,
    kv: std::ops::Range<usize>,
    capacity: usize,
    tables: Vec<(usize, Vec<f32>)>,
    paths: Vec<PathBuf>,
}

struct Builder<'a> {
    graphs: &'a Path,
    aux: &'a Path,
    paths: Vec<PathBuf>,
    kernels: BTreeMap<PathBuf, Graph>,
    steps: Vec<Step>,
    cursor: usize,
    stage: usize,
    tables: Vec<(usize, Vec<f32>)>,
}

impl Builder<'_> {
    fn alloc(&mut self, n: usize) -> usize {
        let at = self.cursor;
        self.cursor += n;
        at
    }
    fn table(&mut self, v: Vec<f32>) -> usize {
        let at = self.alloc(v.len());
        self.tables.push((at, v));
        at
    }
    fn graph(&mut self, name: &str, n: usize, m: usize) -> Result<Graph> {
        let projection = name.starts_with('l') || name.starts_with("head");
        let path = if projection { self.graphs } else { self.aux }.join(format!("{name}.dxnn"));
        if let Some(g) = self.kernels.get(&path) {
            check((n, m) == (g.input, g.output), "inconsistent resident kernel binding")?;
            return Ok(*g);
        }
        let model = dx_rt::inspect(&path)?;
        let row = |ts: &[dx_rt::Tensor], len: usize| {
            matches!(ts,[t] if t.dtype==DType::F32 && !t.blocked &&
            t.batch==1 && t.rows==1 && t.offset==0 && t.elements()==len && u64::from(t.bytes)==bytes(len))
        };
        if !row(&model.inputs, n)
            || !row(&model.outputs, m)
            || u64::from(model.input_bytes) != bytes(n)
            || u64::from(model.output_bytes) != bytes(m)
        {
            return Err(Error::invalid(format!("expected a contiguous FP32 {n} -> {m} row in {}", path.display())));
        }
        let graph = Graph {
            id: self.paths.len(),
            input: n,
            output: m,
            arena: model.output_arena as usize / 4,
            weight: model.weight.size as usize,
        };
        self.paths.push(path.clone());
        self.kernels.insert(path, graph);
        Ok(graph)
    }

    fn launch(&mut self, g: Graph, input: usize, row: Option<usize>, index: Index, return_word: bool) -> usize {
        self.cursor = self.cursor.max(input + g.input + g.arena);
        self.steps.push(Step {
            call: ResidentCall { graph: g.id, input: bytes(input), row: row.map(bytes), return_word },
            index,
        });
        input + g.input
    }

    fn transfer(&mut self, n: usize, src: usize, dst: usize, index: Index) -> Result<()> {
        let g = self.graph(&format!("move-{n}"), GUARD, n)?;
        check(g.weight == 4 * n && g.arena == n, "bad resident DMA kernel extent")?;
        self.launch(g, dst - GUARD, Some(src), index, false);
        Ok(())
    }

    // All transient graph inputs are gathered from persistent slots. The
    // output (including private scratch) starts immediately after the input.
    fn apply(&mut self, name: &str, inputs: &[(usize, usize)], m: usize) -> Result<usize> {
        let mut dst = self.stage;
        for &(src, n) in inputs {
            self.transfer(n, src, dst, Index::Fixed)?;
            dst += n;
        }
        let g = self.graph(name, dst - self.stage, m)?;
        Ok(self.launch(g, self.stage, None, Index::Fixed, false))
    }
    fn save(&mut self, name: &str, inputs: &[(usize, usize)], dst: usize, n: usize) -> Result<()> {
        let out = self.apply(name, inputs, n)?;
        self.transfer(n, out, dst, Index::Fixed)
    }
    fn project(&mut self, name: &str, x: usize, n: usize, y: usize, m: usize, scales: usize) -> Result<()> {
        let gain = self.apply(&format!("balance-{n}"), &[(x, n), (scales, n)], n + 64)?;
        let proj = self.graph(name, n, m)?;
        // Leave the gain in front of the normalized projection input.
        let raw = self.launch(proj, gain + 64, None, Index::Fixed, false);
        self.transfer(m, scales + n, raw + m, Index::Fixed)?;
        self.transfer(64, gain, raw + 2 * m, Index::Fixed)?;
        let post = self.graph(&format!("post-{m}"), 2 * m + 64, m)?;
        let out = self.launch(post, raw, None, Index::Fixed, false);
        self.transfer(m, out, y, Index::Fixed)
    }
}

fn read(dir: &Path, file: &str) -> Result<String> {
    let path = dir.join(file);
    fs::read_to_string(&path).map_err(|_| pack::invalid(&path))
}

pub fn capacity(aux: &Path) -> Result<usize> {
    read(aux, "resident.txt")?
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| Error::invalid("missing resident context"))
}

impl Program {
    fn build(dir: &Path, graphs: &Path, aux: &Path, context: usize, sampling: Option<Sampling>) -> Result<Self> {
        let d = Dimensions::load(dir, context)?;
        let meta = read(aux, "resident.txt")?;
        let mut words = meta.split_whitespace();
        check(words.next() == Some("QWEN3-R1"), "unknown resident graph version")?;
        let cap = words.next().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        check(
            words.eq(read(dir, "dims.txt")?.split_whitespace())
                && (64..=2048).contains(&cap)
                && cap.is_multiple_of(64)
                && cap <= d.rotary_rows
                && context <= cap,
            "resident graphs disagree with dims.txt or context",
        )?;
        let (w, f, q, k, n) = (d.width, d.ffn, d.query_width(), d.kv_width(), d.qkv_width());
        check(
            d.zoo
                && d.head_dim == HD
                && d.qk_norm
                && !d.convolution.contains(&true)
                && [w, f, d.vocab, d.shard].iter().all(|v| v.is_multiple_of(64))
                && d.rotary_rows <= LIMIT as usize / (4 * HD)
                && f <= 16384
                && d.shard <= 32768
                && !dir.join("qkv_bias.f32").exists(),
            "expected a dense bias-free Qwen3 zoo pack",
        )?;
        let mega = graphs.join("l00_mega.dxnn").is_file();
        let ffn2 = graphs.join("l00_ffn2.dxnn").is_file();
        let fused = |i: usize| ffn2 || graphs.join(format!("l{i:02}_ffn.dxnn")).is_file();
        if !mega && (0..d.layers).any(|i| !fused(i)) && dir.join("outlier_k.txt").exists() {
            check(read(dir, "outlier_k.txt")?.trim() == "0", "split BF16 outliers require a repack or --hybrid")?;
        }
        let mut b = Builder {
            graphs,
            aux,
            paths: vec![],
            kernels: BTreeMap::new(),
            steps: vec![],
            cursor: GUARD,
            stage: 0,
            tables: vec![],
        };
        let embedding = b.alloc(w * d.vocab / 2);
        let file = dir.join("embed_head.f16");
        check(file.metadata().is_ok_and(|m| m.len() == bytes(w * d.vocab / 2)), "invalid embedding table size")?;
        let norm = b.table(pack::floats(&dir.join("norms.f32"), d.norm_count())?);
        let scale_path = dir.join("balanced.f32");
        let size = scale_path.metadata().map_err(|_| pack::invalid(&scale_path))?.len();
        let compact = (mega || (0..d.layers).all(fused)) && size == bytes(d.scale_count(true));
        let count = if mega && size == bytes(w + n) { w + n } else { d.scale_count(compact) };
        let scales = b.table(pack::positive(&scale_path, count)?);
        let head_scale = b.table(pack::positive(&dir.join("head_scale.f32"), w)?);
        let o_scale = if mega && dir.join("mega_o_scales.f32").exists() {
            Some(b.table(pack::floats(&dir.join("mega_o_scales.f32"), q * d.layers)?))
        } else {
            None
        };
        let rope = b.table(pack::floats(&dir.join("rotary.f32"), d.rotary_rows * HD)?);
        let mask = b.table(pack::floats(&aux.join("causal.f32"), cap * cap)?);
        let noise = if let Some(config) = sampling {
            check(
                config.temperature.is_normal()
                    && config.temperature > 0.
                    && config.temperature <= 1e35
                    && config.draws > 0
                    && config.draws <= LIMIT as usize / (4 * d.vocab),
                "invalid temperature or draw count",
            )?;
            let file = aux.join(format!("gumbel-{}.f32", config.seed));
            let row = bytes(d.vocab);
            check(
                file.metadata().is_ok_and(|m| m.len().is_multiple_of(row) && m.len() >= row * config.draws as u64),
                "missing or short sampling table. Recompile with matching --seed and enough --draws",
            )?;
            Some(Noise {
                file,
                rows: b.alloc(config.draws * d.vocab),
                temperature: b.table(vec![config.temperature; 64]),
                config,
            })
        } else {
            None
        };
        let hidden = b.alloc(w);
        let normalized = b.alloc(w);
        let combined = b.alloc(n);
        let rotated = b.alloc(n);
        let attention = b.alloc(q);
        let projected = b.alloc(w);
        let gate_up = b.alloc(2 * f);
        let product = b.alloc(f);
        let att = b.graph("attention", HD + cap + 2 * cap * HD, HD)?;
        // Each KV head owns one persistent graph input. The Q slot is
        // overwritten for its GQA group; the output arena ends before
        // the next head. Stale rows are masked on a new prompt.
        let stride = att.input + att.arena;
        let kv_size = d.layers * d.kv_heads * stride;
        let kv_base = b.alloc(kv_size);
        let kv = kv_base..kv_base + kv_size;
        let winner = b.graph("winner", d.vocab, 64)?;
        let logits = b.alloc(d.vocab + winner.arena);
        b.stage = b.alloc(GUARD) + GUARD;
        let embed = b.graph("embed", GUARD, w)?;
        check(embed.weight == 2 * w, "invalid embedding graph")?;
        let embedded = b.launch(embed, b.stage, Some(embedding), Index::Token(w / 2), false);
        b.transfer(w, embedded, hidden, Index::Fixed)?;
        for i in 0..d.layers {
            let l = |s: &str| format!("l{i:02}_{s}");
            let gamma = norm + i * (2 * w + 2 * HD);
            let scale = scales + i * d.scales_per_layer(i, compact);
            if !mega || i == 0 {
                b.save("norm", &[(hidden, w), (gamma, w)], normalized, w)?;
                b.project(&l("qkv"), normalized, w, combined, n, scale)?;
            }
            b.transfer(n, combined, b.stage, Index::Fixed)?;
            b.transfer(2 * HD, gamma + 2 * w, b.stage + n, Index::Fixed)?;
            b.transfer(HD, rope, b.stage + n + 2 * HD, Index::ReadPosition(HD))?;
            let rotate = b.graph("rotate", n + 3 * HD, n)?;
            let row = b.launch(rotate, b.stage, None, Index::Fixed, false);
            b.transfer(n, row, rotated, Index::Fixed)?;
            let group = d.heads / d.kv_heads;
            for j in 0..d.kv_heads {
                let base = kv_base + (i * d.kv_heads + j) * stride;
                b.transfer(cap, mask, base + HD, Index::ReadPosition(cap))?;
                for plane in 0..2 {
                    let from = rotated + q + plane * k + j * HD;
                    let into = base + HD + cap + plane * cap * HD;
                    b.transfer(HD, from, into, Index::WritePosition)?;
                }
                for h in j * group..(j + 1) * group {
                    b.transfer(HD, rotated + h * HD, base, Index::Fixed)?;
                    let out = b.launch(att, base, None, Index::Fixed, false);
                    b.transfer(HD, out, attention + h * HD, Index::Fixed)?;
                }
            }
            if mega {
                if let Some(o) = o_scale {
                    b.save(&format!("product-{q}"), &[(attention, q), (o + i * q, q)], attention, q)?;
                }
                let last = i + 1 == d.layers;
                let row = b.apply(&l("mega"), &[(attention, q), (hidden, w)], if last { w } else { n + w })?;
                if last {
                    b.transfer(w, row, normalized, Index::Fixed)?;
                } else {
                    b.transfer(n, row, combined, Index::Fixed)?;
                    b.transfer(w, row + n, hidden, Index::Fixed)?;
                }
            } else {
                let o = scale + w + n;
                b.project(&l("o"), attention, q, projected, w, o)?;
                b.save("add", &[(hidden, w), (projected, w)], hidden, w)?;
                b.save("norm", &[(hidden, w), (gamma + w, w)], normalized, w)?;
                let mlp = o + q + w;
                if fused(i) {
                    let input = b.apply(&format!("product-{w}"), &[(normalized, w), (mlp, w)], w)?;
                    let ffn = b.graph(&l(if ffn2 { "ffn2" } else { "ffn" }), w, w)?;
                    let out = b.launch(ffn, input, None, Index::Fixed, false);
                    b.transfer(w, out, projected, Index::Fixed)?;
                } else {
                    b.project(&l("mlp_in"), normalized, w, gate_up, f * 2, mlp)?;
                    b.save("swiglu", &[(gate_up, f * 2)], product, f)?;
                    b.project(&l("mlp_out"), product, f, projected, w, mlp + w + 2 * f)?;
                }
                b.save("add", &[(hidden, w), (projected, w)], hidden, w)?;
            }
        }
        let head = b.steps.len();
        if !mega {
            b.save("norm", &[(hidden, w), (norm + d.norm_count() - w, w)], normalized, w)?;
        }
        let gain = b.apply(&format!("balance-{w}"), &[(normalized, w), (head_scale, w)], w + 64)?;
        for i in 0..d.head_shards() {
            let len = d.shard.min(d.vocab - i * d.shard);
            let shard = b.graph(&format!("head{i:02}"), w, len)?;
            let out = b.launch(shard, gain + 64, None, Index::Fixed, false);
            let out = if let Some(noise) = &noise {
                b.transfer(64, gain, out + len, Index::Fixed)?;
                b.transfer(64, noise.temperature, out + len + 64, Index::Fixed)?;
                let draw = b.graph(&format!("draw-{len}"), len + 128, len)?;
                check(draw.weight == len * 4, "invalid draw graph")?;
                b.launch(draw, out, Some(noise.rows + i * d.shard), Index::Draw(d.vocab), false)
            } else {
                out
            };
            b.transfer(len, out, logits + i * d.shard, Index::Fixed)?;
        }
        b.launch(winner, logits, None, Index::Fixed, true);
        check_quant(dir, &[graphs], b.paths.iter().filter(|p| p.parent() == Some(graphs)))?;
        Ok(Self {
            noise,
            dims: d,
            steps: b.steps,
            head,
            arena: b.cursor,
            embedding,
            kv,
            capacity: cap,
            tables: b.tables,
            paths: b.paths,
        })
    }
}

/// Reorder FP16 bytes at upload, without changing the magnitude or
/// rounding the table. No embedding data remains mapped during decode.
fn encode_row(src: &[u8], dst: &mut [u8]) -> Result<()> {
    let (hi, lo) = dst.split_at_mut(src.len() / 2);
    for (i, &[l, h]) in src.as_chunks::<2>().0.iter().enumerate() {
        let magnitude = h & 127;
        check(magnitude < 124, "non-finite FP16 embedding")?;
        let code = (magnitude + 1) as i8;
        hi[i] = if h & 128 == 0 { code } else { -code } as u8;
        lo[i] = l ^ 128;
    }
    Ok(())
}

impl Program {
    fn upload(&self, path: &Path, send: &mut dyn FnMut(u64, &[u8]) -> Result<()>) -> Result<()> {
        let mut file = File::open(path).map_err(|_| pack::invalid(path))?;
        let row = self.dims.width * 2;
        let mut input = vec![0; row * 128];
        let mut planes = vec![0; input.len()];
        for i in (0..self.dims.vocab).step_by(128) {
            let len = (self.dims.vocab - i).min(128) * row;
            file.read_exact(&mut input[..len]).map_err(|_| pack::invalid(path))?;
            for (src, dst) in input[..len].chunks_exact(row).zip(planes.chunks_exact_mut(row)) {
                encode_row(src, dst)?;
            }
            send(bytes(self.embedding) + (i * row) as u64, &planes[..len])?;
        }
        for (at, table) in &self.tables {
            send(bytes(*at), bytemuck::cast_slice(table))?;
        }
        if let Some(noise) = &self.noise {
            let mut file = File::open(&noise.file).map_err(|_| pack::invalid(&noise.file))?;
            let mut row = vec![0f32; self.dims.vocab];
            for i in 0..noise.config.draws {
                file.read_exact(bytemuck::cast_slice_mut(&mut row)).map_err(|_| pack::invalid(&noise.file))?;
                check(row.iter().all(|x| x.is_finite()), "invalid Gumbel row")?;
                send(bytes(noise.rows + i * self.dims.vocab), bytemuck::cast_slice(&row))?;
            }
        }
        // Initialize even masked rows: zero probability times a stale NaN is NaN.
        let zero = vec![0u8; 1 << 20];
        for offset in (bytes(self.kv.start)..bytes(self.kv.end)).step_by(zero.len()) {
            send(offset, &zero[..zero.len().min((bytes(self.kv.end) - offset) as usize)])?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Plan {
    program: Program,
    plan: SessionPlan,
    file: PathBuf,
    pub device_bytes: u64,
    pub calls: usize,
    pub commands: u64,
    pub kv_bytes: u64,
}

impl Plan {
    /// Inspect both endpoints of every affine row binding and the full
    /// command, weight, table, KV and scratch footprint without a device.
    pub fn open(dir: &Path, graphs: &Path, aux: &Path, context: usize) -> Result<Self> {
        Self::with_sampling(dir, graphs, aux, context, None)
    }
    pub fn with_sampling(
        dir: &Path,
        graphs: &Path,
        aux: &Path,
        context: usize,
        sampling: Option<Sampling>,
    ) -> Result<Self> {
        let program = Program::build(dir, graphs, aux, context, sampling)?;
        let plan = SessionPlan::open(&program.paths)?;
        let arena = bytes(program.arena);
        let device_bytes = plan.resident_bytes(arena)?;
        check(device_bytes <= LIMIT, "resident graph bank, tables, KV and scratch exceed DX-M1 memory")?;
        let mut commands = 0;
        for step in &program.steps {
            let model = &plan.models()[step.call.graph];
            commands += u64::from(model.commands);
            step.call.validate(model, arena)?;
            step.bind(program.dims.vocab - 1, context - 1, sampling.map_or(0, |s| s.draws - 1))
                .validate(model, arena)?;
        }
        let calls = program.steps.len();
        let kv_bytes = bytes(2 * program.capacity * program.dims.layers * program.dims.kv_width());
        Ok(Self { program, plan, file: dir.join("embed_head.f16"), device_bytes, calls, commands, kv_bytes })
    }
    pub fn load(self, spin_us: u32) -> Result<Decoder> {
        let p = self.program;
        let session = self.plan.load_resident(bytes(p.arena), spin_us, |send| p.upload(&self.file, send))?;
        Ok(Decoder {
            session,
            sampling: p.noise.map(|n| n.config),
            draw: 0,
            steps: p.steps,
            dims: p.dims,
            head: p.head,
            kv_bytes: self.kv_bytes,
            next: 0,
        })
    }
}

#[derive(Debug)]
pub struct Decoder {
    sampling: Option<Sampling>,
    draw: usize,
    session: ResidentSession,
    steps: Vec<Step>,
    dims: Dimensions,
    head: usize,
    kv_bytes: u64,
    next: usize,
}

fn token(word: u32, vocab: usize) -> Result<usize> {
    let delta = 0x4000_0000u32.wrapping_sub(word);
    let id = (delta >> 8) as usize;
    check(delta & 255 == 0 && id < vocab, "invalid device winner code")?;
    Ok(id)
}

fn indices(id: i64, pos: i64, vocab: usize, ctx: usize, next: usize) -> Result<(usize, usize)> {
    check(
        (0..vocab as i64).contains(&id) && (0..ctx as i64).contains(&pos) && (pos == 0 || pos as usize == next),
        "invalid token or nonsequential resident position",
    )?;
    Ok((id as usize, pos as usize))
}

impl Decoder {
    fn step(&mut self, id: i64, pos: i64, predict: bool, time: &mut Timing) -> Result<Option<usize>> {
        let (id, pos) = indices(id, pos, self.dims.vocab, self.dims.context, self.next)?;
        let start = Instant::now();
        let mut head_start = None;
        let mut result = None;
        self.next = 0;
        let end = if predict { self.steps.len() } else { self.head };
        for (i, step) in self.steps[..end].iter().enumerate() {
            if i == self.head {
                head_start = Some(Instant::now());
            }
            let (us, word) = self.session.execute(step.bind(id, pos, self.draw))?;
            let ms = f64::from(us) / 1000.;
            time.device += ms;
            if i >= self.head {
                time.head_device += ms;
            }
            if let Some(w) = word {
                result = Some(token(w, self.dims.vocab)?);
            }
        }
        time.runtime += ms(start);
        if let Some(t) = head_start {
            time.head_wall += ms(t);
        }
        check(predict == result.is_some(), "missing resident result")?;
        self.next = pos + 1;
        Ok(result)
    }
}

impl Engine for Decoder {
    fn context(&self) -> usize {
        self.dims.context
    }
    fn vocab(&self) -> usize {
        self.dims.vocab
    }
    fn width(&self) -> usize {
        self.dims.width
    }
    fn stop(&self, t: u32) -> bool {
        self.dims.eos.contains(&t)
    }
    fn output(&self) -> &[f32] {
        &[]
    }
    fn ids_only(&self) -> bool {
        true
    }
    fn residency(&self) -> Residency {
        self.session.residency()
    }
    fn kv_bytes(&self) -> u64 {
        self.kv_bytes
    }
    fn head_shards(&self) -> usize {
        self.dims.head_shards()
    }
    fn head_batched(&self) -> bool {
        false
    }
    fn forward(&mut self, id: i64, pos: i64, predict: bool, t: &mut Timing) -> Result<()> {
        check(!predict, "resident decode returns IDs only")?;
        self.step(id, pos, false, t).map(drop)
    }
    fn forward_greedy(&mut self, id: i64, pos: i64, t: &mut Timing) -> Result<usize> {
        check(self.sampling.is_none(), "a sampling plan cannot return greedy predictions")?;
        self.step(id, pos, true, t)?.ok_or_else(|| Error::runtime("no resident token"))
    }
    fn forward_sampled(&mut self, id: i64, pos: i64, temperature: f32, t: &mut Timing) -> Option<Result<usize>> {
        Some((|| {
            let s = self.sampling.ok_or_else(|| Error::invalid("no resident sampling table"))?;
            check(temperature == s.temperature && self.draw < s.draws, "temperature mismatch or exhausted draw table")?;
            let id = self.step(id, pos, true, t)?.ok_or_else(|| Error::runtime("no resident token"))?;
            self.draw += 1;
            Ok(id)
        })())
    }
    fn forward_argmax(&mut self, id: i64, pos: i64, t: &mut Timing) -> Result<usize> {
        self.forward_greedy(id, pos, t)
    }
}

#[cfg(test)]
mod tests;
