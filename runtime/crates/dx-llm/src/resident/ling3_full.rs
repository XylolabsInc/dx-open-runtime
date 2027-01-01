// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Ling-3.0-tiny, 24 resident layers. The fixed embedding bank bounds
//! admissible input IDs. Argmax always spans the entire vocabulary.
use super::{
    LIMIT, bytes, check,
    ling3_moe::{Bank, CALLS},
    qwen3_vl_full::check_move_graph,
};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, DType, Session, SessionPlan, Submission};
use std::{
    fs,
    path::{Path, PathBuf},
};

const H: usize = 1536;
const VOCAB: usize = 157184;
const MOVES: [usize; 13] = [16, 64, 256, 832, 1536, 2048, 4096, 8192, 9216, 10240, 18432, 32768, 512];
const SAVED: usize = 262144 + 18432;
const ATT: usize = 50304;
const SLOTS: usize = 64;
fn file(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| Error::system(&path.display().to_string(), &e))
}
fn reserve(a: &mut Arena, words: usize) -> u64 {
    let at = a.bytes + 256;
    a.bytes = at + bytes(words.next_multiple_of(64));
    at
}
fn table(a: &mut Arena, path: PathBuf, words: usize) -> Result<u64> {
    check(
        fs::metadata(&path).map_err(|e| Error::system(&path.display().to_string(), &e))?.len() == bytes(words),
        "Ling table length",
    )?;
    let at = reserve(a, words);
    a.files.push((at, path));
    Ok(at)
}
fn mover(first: usize, n: usize) -> usize {
    first + MOVES.iter().position(|&w| w == n).expect("fixed Ling move")
}

#[derive(Debug)]
enum Op {
    Call(ArenaCall),
    Position(ArenaCall, usize, bool),
    // The normalized input for this layer precedes dispatch. Its result
    // and the expert weights remain inside the bank.
    Moe(usize, u64, u64),
}
#[derive(Debug)]
struct Builder {
    ops: Vec<Op>,
    moves: usize,
    balance: usize,
    descale: usize,
    scale: u64,
    bal: u64,
    des: u64,
    proj: u64,
}
impl Builder {
    fn graph(&mut self, graph: usize, input: u64, row: Option<u64>) {
        self.ops.push(Op::Call(ArenaCall { graph, input, row }));
    }
    fn mv(&mut self, n: usize, src: u64, dst: u64) {
        self.graph(mover(self.moves, n), dst - 256, Some(src));
    }
    fn position(&mut self, n: usize, src: u64, dst: u64, source: bool) {
        let call = ArenaCall { graph: mover(self.moves, n), input: dst - 256, row: Some(src) };
        self.ops.push(Op::Position(call, n, source));
    }
    fn encode(&mut self, n: usize, src: u64, scale: usize) {
        // All 2048 balance inputs are significant to the reduction. Clear
        // unused channels through zero padding in the immutable scale table.
        self.mv(n, src, self.bal);
        self.mv(2048, self.scale + bytes(scale * 2048), self.bal + bytes(2048));
        self.graph(self.balance, self.bal, None);
        self.mv(64, self.bal + bytes(4096), self.des);
    }
    fn project(&mut self, graph: usize, k: usize, n: usize, to: u64) {
        self.mv(k, self.bal + bytes(4096 + 64), self.proj);
        self.graph(graph, self.proj, None);
        self.mv(n, self.proj + bytes(k), self.des + bytes(64));
        self.graph(self.descale, self.des, None);
        self.mv(n, self.des + bytes(16448), to);
    }
    fn state(&mut self, src: u64, dst: u64) {
        for i in 0..8 {
            self.mv(32768, src + bytes(i * 32768), dst + bytes(i * 32768));
        }
        self.mv(18432, src + bytes(262144), dst + bytes(262144));
    }
}

#[derive(Debug)]
pub struct Decoder {
    bank: Bank,
    ops: Vec<Op>,
    head: usize,
    token: ArenaCall,
    moves: usize,
    hidden: u64,
    ids: Vec<u32>,
    embed: u64,
    logits: u64,
    diagnostic: u64,
    pending: bool,
    has_logits: bool,
    pos: usize,
    pub device_bytes: u64,
}

#[derive(Debug)]
pub struct Step {
    pub token: Option<u32>,
    pub calls: usize,
    pub firmware_us: u64,
}

fn shifted(mut call: ArenaCall, n: usize, source: bool, pos: usize) -> ArenaCall {
    if !source {
        call.input += bytes(n * pos);
    } else {
        call.row = call.row.map(|at| at + bytes(n * pos));
    }
    call
}

impl Decoder {
    pub fn load(base: &Path, root: &Path) -> Result<(Self, Session)> {
        let dir = root.join("full");
        let moe = root.join("ling");
        let mut paths = Bank::paths(base, &moe);
        let moves = paths.len();
        for n in MOVES {
            paths.push(dir.join(format!("move-{n}.dxnn")));
        }
        let aux = paths.len();
        for name in ["add", "rmsnorm", "plus_balance", "plus_descale", "argmax"] {
            paths.push(base.join(format!("export/graphs/ling3_{name}.dxnn")));
        }
        let token = paths.len();
        paths.push(dir.join("token.dxnn"));
        let mixer = paths.len();
        paths.push(root.join("kda/l00/mixer.dxnn"));
        paths.push(root.join("mla/l03/prepare.dxnn"));
        paths.push(root.join("mla/l03/attend.dxnn"));
        let dense = paths.len();
        let g = base.join("base/graphs");
        paths.push(g.join("l00_mlp.dxnn"));
        let mut layers = vec![];
        for i in 0..24 {
            let key = if i % 4 == 3 { "qa" } else { "qkv" };
            layers.push(paths.len());
            for suffix in [key, &format!("{key}_tail"), "o"] {
                paths.push(g.join(format!("l{i:02}_{suffix}.dxnn")));
            }
            if i % 4 == 3 {
                paths.push(g.join(format!("l{i:02}_qb.dxnn")));
            }
        }
        let shards = paths.len();
        for i in 0..20 {
            paths.push(g.join(format!("head{i:02}.dxnn")));
        }
        let plan = SessionPlan::open(&paths)?;
        let (bank, mut a) = Bank::plan(&plan, base, &moe, None)?;
        let m = plan.models();
        for (i, n) in MOVES.iter().enumerate() {
            check_move_graph(&m[moves + i], *n, "Ling schedule")?;
        }
        let require = |graph: usize, k: usize, n: usize| -> Result<()> {
            let model = &m[graph];
            check(
                u64::from(model.input_bytes) == bytes(k)
                    && u64::from(model.output_bytes) == bytes(n)
                    && matches!(model.inputs.as_slice(),[x] if x.dtype==DType::F32 && x.offset==0)
                    && matches!(model.outputs.as_slice(),[y] if y.dtype==DType::F32 && y.offset==0),
                "Ling graph extent or type",
            )
        };
        for (j, (k, n)) in [
            (3072, H),
            (3072, H),
            (4096, 2112),
            (16448, 16384),
            (VOCAB, 64),
            (64, 64),
            (SAVED + 10304, SAVED + 2048),
            (4992, 896),
            (ATT, 2048),
            (3072, H),
        ]
        .into_iter()
        .enumerate()
        {
            require(aux + j, k, n)?;
        }
        let raw = file(&dir.join("embed.ids"))?;
        let ids: Vec<u32> = raw.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
        check(
            !ids.is_empty()
                && raw.len() == 4 * ids.len()
                && ids.windows(2).all(|x| x[0] < x[1])
                && ids[ids.len() - 1] < VOCAB as u32,
            "Ling input map",
        )?;
        let embed = table(&mut a, dir.join("embed.bin"), ids.len() * H)?;
        let norms = table(&mut a, dir.join("norms.bin"), 49 * H)?;
        let scales = table(&mut a, dir.join("scales.bin"), 79 * 2048)?;
        let rot = table(&mut a, root.join("mla/l03/rotation.bin"), 64 * 4096)?;
        let masks = table(&mut a, root.join("mla/l03/masks.bin"), 64 * 64)?;
        let mut weights = [0; 3];
        for (i, (name, count)) in [("mixer", 17), ("prepare", 5), ("attend", 5)].into_iter().enumerate() {
            let len = m[mixer + i].weight.size as usize;
            check(len.is_multiple_of(64), "unaligned Ling weights")?;
            weights[i] = table(&mut a, dir.join(format!("{name}.weights")), count * len / 4)?;
        }
        let rebound =
            |j: usize, i: usize| i.checked_sub(1).map(|r| weights[j] + u64::from(m[mixer + j].weight.size) * r as u64);
        let span = |idx: usize| (m[idx].input_bytes as usize + m[idx].output_arena as usize) / 4;
        let hidden = reserve(&mut a, H);
        let norm = reserve(&mut a, span(aux + 1));
        let normed = norm + bytes(3072);
        let sum = reserve(&mut a, span(aux));
        let row = reserve(&mut a, 10304);
        let mixed = reserve(&mut a, 2048);
        let delta = reserve(&mut a, H);
        let state = reserve(&mut a, SAVED * 18);
        let slab = reserve(&mut a, span(mixer));
        let prep = reserve(&mut a, span(mixer + 1));
        let cache_stride = span(mixer + 2).next_multiple_of(64);
        let cache = reserve(&mut a, cache_stride * 6);
        let dense_in = reserve(&mut a, span(1).max(1600 + span(dense)));
        let params = dir.join("dense.bin");
        check(file(&params)?.len() == 256, "Ling dense parameters")?;
        a.files.push((dense_in + bytes(H), params));
        let logits = reserve(&mut a, span(aux + 4).max(VOCAB + span(token)));
        let diagnostic = reserve(&mut a, 8192 + 64);
        let mut b = Builder {
            ops: vec![],
            moves,
            balance: aux + 2,
            descale: aux + 3,
            scale: scales,
            bal: reserve(&mut a, span(aux + 2)),
            des: reserve(&mut a, span(aux + 3)),
            proj: reserve(&mut a, (dense + 1..m.len()).map(span).max().unwrap()),
        };
        let mut scale = 0;
        let mut kda = 0;
        for (i, idx) in layers.into_iter().enumerate() {
            let mla = i % 4 == 3;
            let wide = if mla { 832 } else { 10240 };
            require(idx, H, wide)?;
            require(idx + 1, H, 16)?;
            require(idx + 2, 2048, H)?;
            check(m[idx + 1].output_arena >= 64, "Ling gate padding")?;
            b.mv(H, hidden, norm);
            b.mv(H, norms + bytes(i * 2 * H), norm + bytes(H));
            b.graph(aux + 1, norm, None);
            b.encode(H, normed, scale);
            b.project(idx, H, wide, row);
            b.encode(H, normed, scale + 1);
            // The tail has 16 live lanes. The mixer consumes only the first
            // 16 of the padded 64-column gate row.
            b.project(idx + 1, H, 16, row + bytes(wide));
            if mla {
                let group = i / 4;
                require(idx + 3, 256, 9216)?;
                let att = cache + bytes(group * cache_stride);
                let prepared = prep + bytes(4992);
                b.position(4096, rot, prep, true);
                b.mv(832, row, prep + bytes(4096));
                b.mv(64, row + bytes(832), prep + bytes(4096 + 832));
                b.graph(mixer + 1, prep, rebound(1, group));
                b.encode(256, prepared, scale + 3);
                b.position(4096, rot, att, true);
                b.project(idx + 3, 256, 9216, att + bytes(4096));
                b.mv(64, prepared + bytes(832), att + bytes(4096 + 9216));
                b.position(64, masks, att + bytes(4096 + 9216 + 64), true);
                b.position(512, prepared + bytes(256), att + bytes(13440), false);
                b.position(64, prepared + bytes(768), att + bytes(13440 + 64 * 512), false);
                b.graph(mixer + 2, att, rebound(2, group));
                b.mv(2048, att + bytes(ATT), mixed);
            } else {
                let old = state + bytes(SAVED * kda);
                b.state(old, slab);
                b.mv(10240, row, slab + bytes(SAVED));
                b.mv(64, row + bytes(10240), slab + bytes(SAVED + 10240));
                b.graph(mixer, slab, rebound(0, kda));
                let out = slab + bytes(SAVED + 10304);
                b.mv(2048, out, mixed);
                b.state(out + bytes(2048), old);
                kda += 1;
            }
            b.encode(2048, mixed, scale + 2);
            b.project(idx + 2, 2048, H, delta);
            scale += if mla { 4 } else { 3 };
            b.mv(H, hidden, sum);
            b.mv(H, delta, sum + bytes(H));
            b.graph(aux, sum, None);
            b.mv(H, sum + bytes(2 * H), hidden);
            b.mv(H, hidden, norm);
            b.mv(H, norms + bytes((2 * i + 1) * H), norm + bytes(H));
            b.graph(aux + 1, norm, None);
            if i == 0 {
                b.mv(H, normed, dense_in);
                b.graph(1, dense_in, None);
                b.graph(dense, dense_in + bytes(1600), None);
                b.mv(H, dense_in + bytes(1600 + 3072), delta);
            } else {
                b.ops.push(Op::Moe(i, normed, delta));
            }
            b.mv(H, hidden, sum);
            b.mv(H, delta, sum + bytes(H));
            b.graph(aux, sum, None);
            b.mv(H, sum + bytes(3072), hidden);
        }
        let head = b.ops.len();
        b.mv(H, hidden, norm);
        b.mv(H, norms + bytes(48 * H), norm + bytes(H));
        b.graph(aux + 1, norm, None);
        b.encode(H, normed, scale);
        for i in 0..20 {
            let n = if i == 19 { 1536 } else { 8192 };
            require(shards + i, H, n)?;
            b.project(shards + i, H, n, logits + bytes(i * 8192));
        }
        b.graph(aux + 4, logits, None);
        let read = ArenaCall { graph: token, input: logits + bytes(VOCAB), row: None };
        a.bytes = a.bytes.next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + a.bytes;
        check(device_bytes <= LIMIT, &format!("Ling full decoder exceeds device limit ({device_bytes})"))?;
        read.validate(&m[token], a.bytes)?;
        for op in &b.ops {
            match *op {
                Op::Call(c) => c.validate(&m[c.graph], a.bytes)?,
                Op::Position(c, n, source) => {
                    for pos in [0, SLOTS - 1] {
                        shifted(c, n, source, pos).validate(&m[c.graph], a.bytes)?;
                    }
                }
                Op::Moe(..) => {}
            }
        }
        let session = plan.with_arena(a).with_packed_window(1 << 20).load(Submission::Fast, 0)?;
        Ok((
            Self {
                bank,
                ops: b.ops,
                head,
                token: read,
                moves,
                hidden,
                ids,
                embed,
                logits,
                diagnostic,
                pending: false,
                has_logits: false,
                pos: 0,
                device_bytes,
            },
            session,
        ))
    }

    pub fn accepts(&self, id: u32) -> bool {
        !self.pending && self.pos < SLOTS && self.ids.binary_search(&id).is_ok()
    }

    /// Submit a token from the fixed input bank. An unsuccessful device call
    /// leaves the state unusable. Rejected IDs do not consume a cache slot.
    pub fn step(&mut self, s: &mut Session, id: u32, predict: bool) -> Result<Step> {
        check(!self.pending, "partial Ling step")?;
        check(self.pos < SLOTS, "Ling context full")?;
        let index = self.ids.binary_search(&id).map_err(|_| Error::invalid("Ling embedding is not resident"))?;
        self.pending = true;
        let copy = |src, dst| ArenaCall { graph: mover(self.moves, H), input: dst - 256, row: Some(src) };
        let mut us = u64::from(s.arena_call(copy(self.embed + bytes(index * H), self.hidden), None, None)?);
        let mut calls = 1;
        for op in &self.ops[..if predict { self.ops.len() } else { self.head }] {
            let call = match *op {
                Op::Call(c) => c,
                Op::Position(c, n, source) => shifted(c, n, source, self.pos),
                Op::Moe(i, src, dst) => {
                    let packet = self.bank.forward(s, i, src)?;
                    us += packet.firmware_us;
                    calls += CALLS;
                    copy(packet.output, dst)
                }
            };
            us += u64::from(
                s.arena_call(call, None, None)
                    .map_err(|e| Error::runtime(format!("Ling call {calls} at position {}: {e}", self.pos)))?,
            );
            calls += 1;
        }
        let token = if predict {
            let mut raw = [0u8; 256];
            us += u64::from(s.arena_call(self.token, None, Some(&mut raw))?);
            calls += 1;
            Some(decode_id(&raw)?)
        } else {
            None
        };
        self.pending = false;
        self.has_logits = predict;
        self.pos += 1;
        Ok(Step { token, calls, firmware_us: us })
    }

    /// Read the last projected row for parity diagnostics only.
    pub fn diagnostic_logits(&self, s: &mut Session) -> Result<Vec<u8>> {
        check(self.has_logits && !self.pending, "no complete Ling step")?;
        let mut data = vec![0u8; 4 * VOCAB];
        for (i, buf) in data.chunks_mut(4 * 8192).enumerate() {
            let call = ArenaCall {
                graph: mover(self.moves, buf.len() / 4),
                input: self.diagnostic,
                row: Some(self.logits + bytes(i * 8192)),
            };
            s.arena_call(call, None, Some(buf))?;
        }
        Ok(data)
    }
}

fn decode_id(raw: &[u8; 256]) -> Result<u32> {
    fn part(bits: u32) -> Result<u32> {
        if bits == 0 {
            return Ok(0);
        }
        check((0x3f800000..0x46800000).contains(&bits), "Ling token index out of range")?;
        let shift = 150 - (bits >> 23);
        let significand = (bits & 0x7fffff) | 0x800000;
        check(significand & ((1 << shift) - 1) == 0, "fractional Ling token index")?;
        Ok(significand >> shift)
    }
    let lane = |i: usize| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
    check((0..64).filter(|&i| i != 1 && i != 2).all(|i| lane(i) & 0x7fff_ffff == 0), "nonzero Ling token padding")?;
    let token = (part(lane(1))? << 14) | part(lane(2))?;
    check(token < VOCAB as u32, "invalid Ling token")?;
    Ok(token)
}
