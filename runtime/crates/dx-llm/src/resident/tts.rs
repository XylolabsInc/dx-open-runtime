// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Qwen3-TTS 0.6B CustomVoice, calibrated 28 + 5 layer Step A pack.
//! Text IDs or prepared vectors in, codec IDs out. A session owns
//! one request. Reopen after any error, including a partial cache append.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, bytes, check};
use crate::npu_attn::shared::{Graphs, Row, SharedAttention, Slab, Storage};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, Session, SessionPlan, Submission};
use std::path::{Path, PathBuf};

pub mod prompt;

const TALKER: usize = 28;
const PREDICTOR: usize = 5;
const D: usize = 1024;
const VOCAB: usize = 3072;
const EOS: usize = 2150;
const STRIDE: u64 = 2112;
const T_HEAD: usize = 29;
const CP: usize = 30;
const CP_HEAD: usize = 36;
const EMBED: usize = 51;
const CP2_RESIDUAL: usize = 52;
const MARK: usize = 53;
const CODE: usize = 54;
const ROTATE: usize = 55;
const ATTEND: usize = 56;
const MOVE: usize = 57;
const SHORT: usize = MOVE;
const HEAD: usize = MOVE + 1;
const HIDDEN: usize = MOVE + 2;
const QK: usize = MOVE + 3;
const HEADER: usize = MOVE + 4;
const POLICY: usize = MOVE + 5;

struct Layout {
    next: u64,
    files: Vec<(u64, PathBuf)>,
}
impl Layout {
    fn reserve(&mut self, size: u64) -> u64 {
        let at = self.next + 256;
        self.next = at + size.next_multiple_of(256);
        at
    }
    fn file(&mut self, path: PathBuf, size: u64) -> Result<u64> {
        let n = std::fs::metadata(&path).map_err(|e| Error::system("TTS arena input", &e))?.len();
        check(n == size, "wrong TTS arena table extent")?;
        let at = self.reserve(n);
        self.files.push((at, path));
        Ok(at)
    }
}

#[derive(Debug)]
pub struct Codes {
    pub ids: Vec<u16>,
    /// Model predictions, also when alternate IDs are supplied by a teacher.
    pub predictions: Vec<u16>,
    pub firmware_us: u64,
    pub elapsed: std::time::Duration,
}

#[derive(Debug)]
pub struct Decoder {
    s: Session,
    conditioning: Option<prompt::Conditioning>,
    attention: Vec<SharedAttention>,
    proj: u64,
    rotate: u64,
    header: u64,
    mega: u64,
    head: u64,
    code: u64,
    mark: u64,
    acc: u64,
    prompt: u64,
    trail: u64,
    pad: u64,
    prefix: usize,
    trailing: usize,
    embed: u64,
    gains: u64,
    rope: u64,
    updates: u64,
    eos: u64,
    us: u64,
    pub device_bytes: u64,
}

impl Decoder {
    /// Load a fixture or an equivalent directory of prepared conditioning rows.
    pub fn load(graphs: &Path, overlay: &Path, inputs: &Path) -> Result<Self> {
        Self::open(graphs, overlay, inputs, None)
    }

    /// Streaming CustomVoice, with text projection folded offline for the entire vocabulary.
    /// The prompt kit includes the calibrated residual predictor used to score text inputs.
    pub fn load_text(graphs: &Path, overlay: &Path, dir: &Path, ids: &[u32], voice: prompt::Voice) -> Result<Self> {
        Self::open(graphs, overlay, dir, Some((ids, voice)))
    }

    fn open(graphs: &Path, overlay: &Path, inputs: &Path, text: Option<(&[u32], prompt::Voice)>) -> Result<Self> {
        let mut paths = vec![graphs.join("t00_norm_qkv.dxnn")];
        paths.extend((0..TALKER).map(|l| graphs.join(format!("t{l:02}_mega.dxnn"))));
        paths.push(graphs.join("t_head_argmax.dxnn"));
        paths.push(graphs.join("cp0_norm_qkv.dxnn"));
        paths.extend((0..PREDICTOR).map(|l| graphs.join(format!("cp{l}_mega.dxnn"))));
        paths.extend((0..15).map(|l| graphs.join(format!("cp_head_{l:02}_argmax.dxnn"))));
        paths.push(graphs.join("embed_acc.dxnn"));
        let residual = if text.is_some() { inputs } else { graphs };
        paths.push(residual.join("cp2_residual_mega.dxnn"));
        paths.extend(["mark", "code", "rotate", "attend"].map(|n| overlay.join(format!("{n}.dxnn"))));
        let moves = [64, 128, D, 3072, 5120, 9216];
        paths.extend(moves.map(|n| overlay.join(format!("move-{n}.dxnn"))));
        if text.is_some() {
            paths.push(inputs.join("add.dxnn"));
        }
        let plan = SessionPlan::open(&paths)?;
        let m = plan.models();
        for (i, w) in moves.into_iter().enumerate() {
            check_move_graph(&m[MOVE + i], w, "TTS move")?;
        }
        for (i, model) in m.iter().enumerate().take(ATTEND) {
            let (x, y) = match i {
                0 | CP => (D, 4096),
                28 | 35 => (3072, D),
                T_HEAD => (D + 3 * VOCAB, 64),
                CP_HEAD..=50 => (D, 64),
                EMBED => (D, 2 * D),
                MARK => (128, 128),
                CODE => (64, 64),
                ROTATE => (3200, 3072),
                _ => (3072, 5120),
            };
            check_flat_graph(model, x, y, &format!("TTS graph {i}"))?;
        }
        for (i, size) in [(EMBED, STRIDE), (MARK, 1024), (ROTATE, 1024)] {
            check(u64::from(m[i].weight.size) == size, "wrong TTS rebound weight span")?;
        }
        let shape = Slab { width: 128, capacity: 64, heads: 16, kv_heads: 8, residual: D, packed: true };
        let mut mem = Layout { next: 0, files: Vec::new() };
        let extent = |i: usize| u64::from(m[i].input_bytes) + u64::from(m[i].output_arena);
        let proj = mem.reserve((CP_HEAD..=50).map(extent).fold(extent(0).max(extent(CP)), u64::max));
        let rotate = mem.reserve(extent(ROTATE));
        let header = mem.reserve(bytes(shape.header_words()));
        let mega = mem.reserve((1..=28).chain(31..=35).chain([CP2_RESIDUAL]).map(extent).max().unwrap());
        let head = mem.reserve(extent(T_HEAD));
        let code = mem.reserve(extent(CODE));
        let mark = mem.reserve(extent(MARK));
        let acc = mem.reserve(bytes(15 * D) + extent(EMBED));
        let slabs: Vec<_> = (0..TALKER + PREDICTOR).map(|_| mem.reserve(extent(ATTEND))).collect();
        let zero = mem.reserve(bytes(D));
        let masks = mem.file(overlay.join("masks.bin"), bytes(64 * 64))?;
        let gains = mem.file(overlay.join("qk.bin"), bytes(33 * 256))?;
        let rope = mem.file(overlay.join("rope.bin"), bytes(64 * 128))?;
        let updates = mem.file(overlay.join("mark.bin"), bytes(64 * 256))?;
        let eos = mem.file(overlay.join("eos.bin"), bytes(64))?;
        let policy = mem.file(overlay.join("policy.bin"), bytes(3 * VOCAB))?;
        let embed = mem.file(graphs.join("embed_table.bin"), STRIDE * 33792)?;
        let (prompt, trail, pad, prefix, trailing, conditioning) = if let Some((ids, voice)) = text {
            let prepared = prompt::Conditioning::plan(&plan, &mut mem, inputs, HIDDEN, POLICY + 1, ids, voice)?;
            (prepared.prompt, prepared.trail, prepared.pad, prompt::PREFIX, prepared.trailing, Some(prepared))
        } else {
            let count = |name: &str| -> Result<usize> {
                let len = std::fs::metadata(inputs.join(name)).map_err(|e| Error::system("TTS prompt", &e))?.len();
                check(len.is_multiple_of(bytes(D)) && len <= bytes(64 * D), "wrong TTS conditioning row count")?;
                Ok((len / bytes(D)) as usize)
            };
            let prefix = count("prompt_embeds.f32")?;
            let trailing = count("trailing.f32")?;
            check(prefix > 0, "empty TTS prompt")?;
            let prompt = mem.file(inputs.join("prompt_embeds.f32"), bytes(prefix * D))?;
            let trail = if trailing > 0 { mem.file(inputs.join("trailing.f32"), bytes(trailing * D))? } else { 0 };
            let pad = mem.file(inputs.join("pad_embed.f32"), bytes(D))?;
            (prompt, trail, pad, prefix, trailing, None)
        };
        let size = mem.next.next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + size;
        check(device_bytes <= LIMIT, "TTS exceeds device budget")?;
        let g = Graphs { attention: ATTEND, header: HEADER, mask: SHORT, cache: HIDDEN, output: QK };
        let mut attention = Vec::new();
        for slab in slabs {
            attention.push(SharedAttention::new(
                &plan,
                shape,
                g,
                Storage { slab, masks, zero, bytes: size, limit: 64 },
            )?);
        }
        let arena = Arena { bytes: size, tables: vec![(zero, vec![0; 4 * D])], files: mem.files };
        let s = plan.with_arena(arena).load(Submission::Fast, 0)?;
        let mut this = Self {
            s,
            conditioning,
            attention,
            proj,
            rotate,
            header,
            mega,
            head,
            code,
            mark,
            acc,
            prompt,
            trail,
            pad,
            prefix,
            trailing,
            embed,
            gains,
            rope,
            updates,
            eos,
            us: 0,
            device_bytes,
        };
        this.copy(POLICY, policy, head + bytes(D))?;
        this.us = 0;
        Ok(this)
    }

    fn copy(&mut self, graph: usize, src: u64, dst: u64) -> Result<()> {
        for c in ArenaCall::row_move(graph, self.s.model(graph)?, self.s.arena_bytes(), src, dst, None)? {
            self.us += u64::from(self.s.arena_call(c, None, None)?);
        }
        Ok(())
    }

    fn call(&mut self, graph: usize, input: u64, row: Option<u64>) -> Result<u64> {
        self.us += u64::from(self.s.arena_call(ArenaCall { graph, input, row }, None, None)?);
        Ok(input + u64::from(self.s.model(graph)?.input_bytes))
    }

    fn block(&mut self, cp: bool, pos: usize, src: u64) -> Result<u64> {
        let (base, first, layers) = if cp { (CP, TALKER, PREDICTOR) } else { (0, 0, TALKER) };
        self.copy(HIDDEN, src, self.proj)?;
        self.copy(HIDDEN, src, self.header + bytes(4096))?;
        let mut qkv = self.call(base, self.proj, None)?;
        for l in 0..layers {
            let index = first + l;
            self.copy(HIDDEN, qkv + bytes(3072), self.header + bytes(3072))?;
            self.copy(HEAD, self.rope + bytes(pos * 128), self.rotate + bytes(3072))?;
            self.copy(QK, qkv, self.rotate)?;
            let rotated = self.call(ROTATE, self.rotate, Some(self.gains + bytes(index * 256)))?;
            self.copy(QK, rotated, self.header)?;
            let row = Row { header: self.header, output: self.mega };
            self.us += self.attention[index].append(&mut self.s, pos, &[row])?;
            let graph = if cp && l == 2 && pos != 0 { CP2_RESIDUAL } else { base + 1 + l };
            qkv = self.call(graph, self.mega, None)?;
            if l + 1 < layers {
                self.copy(HIDDEN, qkv + bytes(4096), self.header + bytes(4096))?;
            }
        }
        Ok(qkv)
    }

    fn predict(&mut self, graph: usize, src: u64) -> Result<u16> {
        // Predictor heads use a separate input so they cannot overwrite
        // the talker's persistent penalty and suppression vectors.
        let at = if graph == T_HEAD { self.head } else { self.proj };
        self.copy(HIDDEN, src, at)?;
        let result = self.call(graph, at, None)?;
        self.copy(SHORT, result, self.code)?;
        let mut packet = [0u8; 256];
        let call = ArenaCall { graph: CODE, input: self.code, row: None };
        self.us += u64::from(self.s.arena_call(call, None, Some(&mut packet))?);
        let v = f32::from_le_bytes(packet[64..68].try_into().unwrap());
        let limit = if graph == T_HEAD { VOCAB } else { 2048 };
        check(v >= 0. && v < limit as f32 && v == v as u16 as f32, "invalid TTS index packet")?;
        Ok(v as u16)
    }

    fn penalize(&mut self, id: usize, frame: usize) -> Result<()> {
        let at = self.head + bytes(D + id / 64 * 64);
        self.copy(SHORT, at, self.mark)?;
        self.copy(SHORT, at + bytes(VOCAB), self.mark + 256)?;
        let out = self.call(MARK, self.mark, Some(self.updates + bytes((id % 64) * 256)))?;
        self.copy(SHORT, out, at)?;
        self.copy(SHORT, out + 256, at + bytes(VOCAB))?;
        if frame == 1 {
            self.copy(SHORT, self.eos, self.head + bytes(D + 2 * VOCAB + EOS / 64 * 64))?;
        }
        Ok(())
    }

    /// Fixed 1.05 repetition penalty and two-frame minimum. No activation
    /// readbacks. Teacher forcing is for quality diagnostics only.
    pub fn decode(mut self, frames: usize, teacher: Option<&[u16]>) -> Result<Codes> {
        check((1..=65 - self.prefix).contains(&frames), "TTS request exceeds the 64-position cache")?;
        if let Some(ids) = teacher {
            check(ids.len() == frames * 16 && ids.iter().all(|&id| id < 2048), "invalid TTS teacher codes")?;
        }
        let start = std::time::Instant::now();
        if let Some(conditioning) = &self.conditioning {
            self.us += conditioning.run(&mut self.s)?;
        }
        let mut ids = Vec::with_capacity(frames * 16);
        let mut predictions = Vec::with_capacity(frames * 16);
        let mut last = 0;
        for pos in 0..self.prefix {
            last = self.block(false, pos, self.prompt + bytes(pos * D))?;
        }
        for frame in 0..frames {
            let top = self.predict(T_HEAD, last)?;
            predictions.push(top);
            let first = teacher.map_or(top, |t| t[frame * 16]);
            if usize::from(first) == EOS {
                break;
            }
            check(first < 2048, "suppressed TTS code")?;
            ids.push(first);
            self.penalize(usize::from(first), frame)?;
            for cache in &mut self.attention[TALKER..] {
                self.us += cache.reset(&mut self.s)?;
            }
            self.block(true, 0, last)?;
            let trail = if frame < self.trailing { self.trail + bytes(frame * D) } else { self.pad };
            self.copy(HIDDEN, trail, self.acc)?;
            let mut row = usize::from(first);
            for group in 0..16 {
                let acc = self.call(EMBED, self.acc + bytes(group * D), Some(self.embed + row as u64 * STRIDE))?;
                if group == 15 {
                    break;
                }
                let cp = self.block(true, group + 1, acc + bytes(D))?;
                let top = self.predict(CP_HEAD + group, cp)?;
                predictions.push(top);
                let actual = teacher.map_or(top, |t| t[frame * 16 + group + 1]);
                ids.push(actual);
                row = VOCAB + group * 2048 + usize::from(actual);
            }
            if frame + 1 < frames {
                last = self.block(false, self.prefix + frame, self.acc + bytes(16 * D))?;
            }
        }
        Ok(Codes { ids, predictions, firmware_us: self.us, elapsed: start.elapsed() })
    }
}
