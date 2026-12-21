// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Encoder-only sessions. The same validated calls drive ABI 3 and CPU replay.
//! A plan cannot be passed to Engine::forward or generate.

use super::{LIMIT, bytes, check, token};
use crate::{Error, Result};
use dx_rt::{DType, Model, ResidentCall, ResidentSession, SessionPlan};
use serde::Deserialize;
use std::{
    fs,
    io::Read,
    ops::Range,
    path::{Path, PathBuf},
};

mod replay;

const TABLE: u32 = 1 << 31;
const NONE: u32 = u32::MAX;
const PREDICTED: u32 = NONE - 1;
const FRAME: u32 = NONE;

#[derive(Debug, Deserialize)]
struct Graph {
    kind: String,
    width: usize,
    rows: usize,
    scale: f32,
    input: usize,
    output: usize,
    arena_bytes: usize,
    weight_bytes: usize,
}

#[derive(Debug, Deserialize)]
struct Meta {
    version: usize,
    family: String,
    length: usize,
    vocab: usize,
    workspace: usize,
    input: usize,
    input_words: usize,
    frames: usize,
    output: usize,
    phase: Vec<usize>,
    graphs: Vec<Graph>,
    #[serde(default)]
    vision: Vec<(usize, usize)>,
}

impl Meta {
    fn embedding(&self) -> bool {
        matches!(self.family.as_str(), "qwen3" | "embeddinggemma2")
    }
    fn vision(&self) -> bool {
        matches!(self.family.as_str(), "granite-vision" | "gemma4-vision")
    }
    fn rnnt(&self) -> bool {
        self.family == "nemotron"
    }
    fn validate(&self, len: usize) -> Result<()> {
        check(
            self.version == 1
                && self.length > 0
                && self.length <= 65536
                && len > 0
                && self.workspace <= LIMIT as usize / 4
                && self.vocab <= 262144
                && self.output <= 32768
                && self.frames <= 65536
                && self.input <= self.workspace
                && self.input_words <= self.workspace - self.input
                && self.input.is_multiple_of(64)
                && self.input_words.is_multiple_of(64)
                && self.workspace.is_multiple_of(64),
            "invalid encoder dimensions",
        )?;
        if self.embedding() {
            check(
                self.vocab > 0 && self.input_words == 0 && self.output > 0 && self.frames == 0,
                "invalid embedding boundary",
            )?;
        } else {
            check(self.input_words > 0 && self.frames > 0, "missing encoder input or output")?;
            if self.vision() {
                check(
                    self.output > 0
                        && self.output.is_multiple_of(64)
                        && !self.vision.is_empty()
                        && self.vision.len() <= 8
                        && self.vision.iter().enumerate().all(|(i, &(layer, at))| {
                            self.vision[..i].iter().all(|&(other, start)| {
                                layer != other && start.abs_diff(at) >= self.frames * self.output
                            })
                        })
                        && self.vision.iter().all(|&(_, at)| {
                            at.is_multiple_of(64)
                                && at <= self.workspace
                                && self.frames * self.output <= self.workspace - at
                        }),
                    "invalid vision feature spans",
                )?;
            } else {
                check(
                    (self.rnnt() || self.family == "granite-ctc") && self.vocab > 1 && self.output == 1,
                    "invalid speech boundary",
                )?;
            }
        }
        check(
            if self.rnnt() { matches!(&self.phase[..], [a,b] if *a>0 && a<b && *b<len) } else { self.phase.is_empty() },
            "invalid predictor phases",
        )
    }
}

fn check_embed_bank(g: &Graph, m: &Model) -> Result<()> {
    let flat = |ts: &[dx_rt::Tensor], n: usize| {
        matches!(ts,[t] if t.batch==1 && t.rows==1 && t.channels==n
        && t.dtype==DType::F32 && t.offset==0 && !t.blocked && u64::from(t.bytes)==bytes(n))
    };
    check(
        g.input <= LIMIT as usize / 4
            && g.output <= 32768
            && g.output > 0
            && flat(&m.inputs, g.input)
            && flat(&m.outputs, g.output)
            && u64::from(m.input_bytes) == bytes(g.input)
            && u64::from(m.output_bytes) == bytes(g.output)
            && m.output_arena as usize == g.arena_bytes
            && m.weight.size as usize == g.weight_bytes,
        "encoder graph row count, width or arena mismatch",
    )?;
    let n = g.width;
    let t = g.rows;
    check(
        (64..=32768).contains(&n) && n.is_multiple_of(64) && (1..=32768).contains(&t) && g.scale.is_finite(),
        "invalid graph dimensions",
    )?;
    let shape = match g.kind.as_str() {
        "move" | "embed" => {
            check(g.weight_bytes == n * if g.kind == "move" { 4 } else { 2 }, "bad DMA weight extent")?;
            (64, n)
        }
        "linear" => (n, t),
        "balance" => (2 * n, n + 64),
        "post" => (2 * n + 64, n),
        "ln" | "clip" => (3 * n, n),
        "rms" | "add" | "mul" | "swiglu" | "geglu" | "glu" => (2 * n, n),
        "rope" => {
            check(t <= 2, "bad RoPE axes")?;
            (2 * n, n)
        }
        "silu" | "sigmoid" | "relu" | "gelu" | "gelu_erf" | "tanh" | "l2" | "softmax" => (n, n),
        "depthwise" if matches!(t, 7 | 9) => ((2 * t + 1) * n, n),
        "mean" => (t * n, n),
        "attn" => (n + t + 2 * t * n, n),
        "relative" => (2 * n + t + 3 * t * n, n),
        "winner" => (n, 64),
        _ => return Err(Error::invalid("unrecognized encoder primitive")),
    };
    check(shape == (g.input, g.output), "encoder kernel shape mismatch")
}

#[derive(Debug)]
struct Step {
    call: ResidentCall,
    selector: u32,
    read: usize,
}

impl Step {
    fn bind(&self, meta: &Meta, id: usize) -> ResidentCall {
        let mut call = self.call;
        if let Some(base) = call.row {
            call.row = Some(base + (id * meta.graphs[call.graph].weight_bytes) as u64);
        }
        call
    }
}

#[derive(Debug)]
pub struct Plan {
    meta: Meta,
    steps: Vec<Step>,
    paths: Vec<PathBuf>,
    tables: PathBuf,
    plan: SessionPlan,
    arena: u64,
    pub device_bytes: u64,
}

/// Packed input features or token IDs. Sequence length is specialized at export.
#[derive(Debug, Default)]
pub struct Input {
    pub ids: Vec<usize>,
    pub features: Vec<u8>,
}

#[derive(Debug, Default)]
pub struct Output {
    pub vectors: Vec<u8>,
    /// Per-frame CTC winners or each RNNT decision, including blanks.
    pub ids: Vec<usize>,
}

fn io(e: std::io::Error) -> Error {
    Error::system("encoder I/O", &e)
}

impl Plan {
    pub fn open_embed(dir: &Path) -> Result<Self> {
        let p = Self::open(dir)?;
        check(p.meta.embedding(), "--embed requires a text embedding plan")?;
        Ok(p)
    }

    pub fn open(dir: &Path) -> Result<Self> {
        let meta: Meta = serde_json::from_slice(&fs::read(dir.join("encoder.json")).map_err(io)?)
            .map_err(|e| Error::invalid(format!("invalid encoder manifest: {e}")))?;
        let raw = fs::read(dir.join("calls.bin")).map_err(io)?;
        let (records, tail) = raw.as_chunks::<20>();
        check(tail.is_empty(), "truncated encoder calls")?;
        meta.validate(records.len())?;
        let tables = dir.join("tables.bin");
        let size = tables.metadata().map_err(io)?.len();
        let base = bytes(meta.workspace);
        check(size > 0 && size <= LIMIT - base && size.is_multiple_of(64), "invalid encoder table length")?;
        let arena = base + size;
        let paths: Vec<_> = (0..meta.graphs.len()).map(|i| dir.join(format!("{i}.dxnn"))).collect();
        let plan = SessionPlan::open(&paths)?;
        for (g, m) in meta.graphs.iter().zip(plan.models()) {
            check_embed_bank(g, m)?;
        }
        let device_bytes = plan.resident_bytes(arena)?;
        check(device_bytes <= LIMIT, "encoder graphs and arena exceed device capacity")?;
        let mut steps = Vec::with_capacity(records.len());
        let mut returned = 0;
        let mut tokens = 0;
        for (i, r) in records.iter().enumerate() {
            let [id, input, row, selector, read] =
                std::array::from_fn(|j| u32::from_le_bytes(r[j * 4..j * 4 + 4].try_into().unwrap()));
            let graph = id as usize;
            let g = meta.graphs.get(graph).ok_or_else(|| Error::invalid("bad encoder graph index"))?;
            let m = &plan.models()[graph];
            let bound = row != NONE;
            check(
                bound == matches!(g.kind.as_str(), "move" | "embed") && (selector == 0 || bound),
                "invalid row rebind",
            )?;
            let row = bound.then(|| bytes((row & !TABLE) as usize) + if row & TABLE != 0 { base } else { 0 });
            let call = ResidentCall { graph, input: bytes(input as usize), row, return_word: read == 1 };
            call.validate(m, arena)?;
            check(call.input + bytes(g.input) + g.arena_bytes as u64 <= base, "encoder writes immutable tables")?;
            let count = match selector {
                0 => 1,
                PREDICTED if meta.rnnt() && (meta.phase[0]..meta.phase[1]).contains(&i) && g.kind == "embed" => {
                    meta.vocab
                }
                FRAME if meta.rnnt() && i >= meta.phase[1] && g.kind == "move" => meta.frames,
                s if meta.embedding() && s as usize == tokens + 1 && g.kind == "embed" => {
                    tokens += 1;
                    meta.vocab
                }
                _ => return Err(Error::invalid("invalid indexed row selector")),
            };
            if let Some(at) = row {
                let end = at + (count * g.weight_bytes) as u64;
                check(end <= if at < base { base } else { arena }, "row table overrun")?;
                if g.kind == "embed" {
                    check(at >= base && selector != 0, "missing indexed embedding")?;
                }
                if selector == FRAME {
                    check(
                        end <= call.input || at >= call.input + bytes(g.input) + g.arena_bytes as u64,
                        "frame overlaps I/O",
                    )?;
                }
            }
            if read != 0 {
                returned += 1;
                let terminal = if meta.embedding() {
                    g.kind == "l2" && i + 1 == records.len()
                } else if meta.vision() {
                    let index = returned - 1;
                    g.kind == "move"
                        && i + meta.vision.len() * meta.frames == records.len() + index
                        && meta
                            .vision
                            .get(index / meta.frames)
                            .is_some_and(|&(_, at)| row == Some(bytes(at + index % meta.frames * meta.output)))
                } else {
                    g.kind == "winner" && (!meta.rnnt() || i + 1 == records.len())
                };
                check(
                    terminal && read as usize == meta.output && (read == 1 || read as usize == g.output),
                    "unexpected activation readback",
                )?;
            }
            steps.push(Step { call, selector, read: read as usize });
        }
        if meta.rnnt() {
            for selector in [PREDICTED, FRAME] {
                check(steps.iter().filter(|s| s.selector == selector).count() == 1, "missing or duplicate RNNT index")?;
            }
        }
        let expected = if meta.vision() {
            meta.vision.len() * meta.frames
        } else if meta.family == "granite-ctc" {
            meta.frames
        } else {
            1
        };
        check(
            returned == expected && (!meta.embedding() || tokens == meta.length),
            "wrong output count or missing token",
        )?;
        Ok(Self { meta, steps, paths, tables, plan, arena, device_bytes })
    }

    pub fn calls(&self) -> usize {
        self.steps.len()
    }

    fn validate_input(&self, x: &Input) -> Result<()> {
        check(
            x.ids.len() == if self.meta.embedding() { self.meta.length } else { 0 }
                && x.ids.iter().all(|id| *id < self.meta.vocab)
                && x.features.len() == 4 * self.meta.input_words
                && x.features.as_chunks::<4>().0.iter().all(|v| f32::from_le_bytes(*v).is_finite()),
            "encoder input length, value or token ID out of bounds",
        )
    }

    pub fn replay(&self, x: &Input, sim: Option<&Path>, hybrid: bool) -> Result<Output> {
        self.validate_input(x)?;
        replay::run(self, x, sim, hybrid)
    }

    pub fn embed(self, ids: Vec<usize>) -> Result<Vec<u8>> {
        check(self.meta.embedding(), "expected embedding model")?;
        Ok(self.run(Input { ids, features: vec![] }, true)?.0.vectors)
    }

    /// Keep a vision tower's final features in this same session. The offset
    /// for each decoder layer is relative to the resident arena, in bytes.
    pub fn vision_spans(&self) -> Vec<(usize, Range<u64>)> {
        self.meta
            .vision
            .iter()
            .map(|&(layer, at)| (layer, bytes(at)..bytes(at + self.meta.frames * self.meta.output)))
            .collect()
    }

    pub fn run(self, x: Input, export_vectors: bool) -> Result<(Output, ResidentSession)> {
        self.validate_input(&x)?;
        let Self { meta, steps, tables, plan, arena, .. } = self;
        let mut session = plan.load_resident(arena, 0, |send| {
            let mut file = fs::File::open(tables).map_err(io)?;
            let mut offset = bytes(meta.workspace);
            let mut chunk = vec![0; 1 << 20];
            while offset < arena {
                let len = chunk.len().min((arena - offset) as usize);
                file.read_exact(&mut chunk[..len]).map_err(io)?;
                send(offset, &chunk[..len])?;
                offset += len as u64;
            }
            if !x.features.is_empty() {
                send(bytes(meta.input), &x.features)?;
            }
            Ok(())
        })?;
        let result = dispatch(&meta, &steps, &x.ids, |call, read| {
            if read > 1 {
                if !export_vectors && meta.vision() {
                    return Ok(vec![]);
                }
                let mut out = vec![0; 4 * read];
                session.execute_vector(call, &mut out)?;
                Ok(out)
            } else {
                let (_, word) = session.execute(call)?;
                Ok(word.map_or_else(Vec::new, |w| w.to_le_bytes().to_vec()))
            }
        })?;
        Ok((result, session))
    }
}

fn dispatch(
    meta: &Meta,
    steps: &[Step],
    ids: &[usize],
    mut launch: impl FnMut(ResidentCall, usize) -> Result<Vec<u8>>,
) -> Result<Output> {
    let mut out = Output::default();
    let mut run = |range: Range<usize>, last: usize, frame: usize| -> Result<Option<usize>> {
        let mut current = None;
        for s in &steps[range] {
            let id = match s.selector {
                0 => 0,
                PREDICTED => last,
                FRAME => frame,
                sel => ids[sel as usize - 1],
            };
            let result = launch(s.bind(meta, id), s.read)?;
            if s.read == 1 {
                let word = u32::from_le_bytes(result.try_into().map_err(|_| Error::runtime("missing winner"))?);
                let id = token(word, meta.vocab)?;
                out.ids.push(id);
                current = Some(id);
            } else {
                out.vectors.extend(result);
            }
        }
        Ok(current)
    };
    if let [predict, joint] = meta.phase[..] {
        let blank = meta.vocab - 1;
        run(0..predict, 0, 0)?;
        run(predict..joint, blank, 0)?;
        for frame in 0..meta.frames {
            for _ in 0..10 {
                let id = run(joint..steps.len(), 0, frame)?.ok_or_else(|| Error::runtime("missing RNNT result"))?;
                if id == blank {
                    break;
                }
                run(predict..joint, id, 0)?;
            }
        }
    } else {
        run(0..steps.len(), 0, 0)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TestPack, test_dxnn::write_dxnn};
    use serde_json::json;

    #[test]
    fn open_embed_and_bind_one_token_in_mock_session() {
        let pack = TestPack::new("embed-only");
        pack.write("encoder.json",json!({
            "family":"qwen3","version":1,"length":1,"vocab":2,"workspace":256,
            "input":0,"input_words":0,"output":64,"frames":0,"phase":[],
            "graphs":[
                {"kind":"embed","width":64,"rows":1,"scale":1,"input":64,"output":64,"arena_bytes":256,"weight_bytes":128},
                {"kind":"l2","width":64,"rows":1,"scale":1,"input":64,"output":64,"arena_bytes":256,"weight_bytes":64}
            ]
        }).to_string());
        pack.write("tables.bin", [0; 256]);
        pack.write("calls.bin", bytemuck::cast_slice::<u32, u8>(&[0, 0, TABLE, 1, 0, 1, 64, NONE, 0, 64]));
        write_dxnn(&pack.0.join("0.dxnn"), 1, 64, 64, &[0; 128], 960);
        let open = || Plan::open_embed(&pack.0);
        for (rows, width) in [(2, 64), (1, 128), (1, 64)] {
            write_dxnn(&pack.0.join("1.dxnn"), rows, width, 64, &[0; 64], 960);
            if rows != 1 || width != 64 {
                assert!(open().is_err());
            }
        }
        let p = open().unwrap();
        for ids in [vec![], vec![2], vec![1, 0]] {
            assert!(open().unwrap().embed(ids).is_err());
        }
        let mut calls = 0;
        let y = dispatch(&p.meta, &p.steps, &[1], |c, n| {
            calls += 1;
            assert!(!c.return_word);
            if calls == 1 {
                assert_eq!(c.row, Some(1024 + 128));
                assert_eq!(n, 0);
                Ok(vec![])
            } else {
                assert_eq!(n, 64);
                Ok(bytemuck::cast_slice(&[0.125f32; 64]).to_vec())
            }
        })
        .unwrap();
        assert_eq!(calls, 2);
        assert_eq!(y.vectors.len(), 256);
        assert!(y.ids.is_empty());
        pack.write("calls.bin", bytemuck::cast_slice::<u32, u8>(&[0, 0, TABLE, 1, 64, 1, 64, NONE, 0, 64]));
        assert!(open().is_err());
        pack.write("calls.bin", bytemuck::cast_slice::<u32, u8>(&[0, 0, TABLE + 64, 1, 0, 1, 64, NONE, 0, 64]));
        assert!(open().is_err());
    }
    #[test]
    fn vision_retains_disjoint_features_in_decoder_layer_order() {
        let pack = TestPack::new("vision-spans");
        let mut manifest = json!({
            "version":1,"family":"granite-vision","length":1,"vocab":0,
            "input":0,"input_words":64,"workspace":512,"output":64,"frames":1,
            "phase":[],"vision":[[9,128],[0,192]],
            "graphs":[{"kind":"move","width":64,"rows":1,"scale":1,
                "input":64,"output":64,"arena_bytes":256,"weight_bytes":256}]
        });
        pack.write("tables.bin", [0; 256]);
        write_dxnn(&pack.0.join("0.dxnn"), 1, 64, 64, &[0; 256], 960);
        let set = |m: &serde_json::Value| pack.write("encoder.json", m.to_string());
        set(&manifest);
        let mut calls = [0u32, 64, TABLE, 0, 0, 0, 128, TABLE, 0, 0, 0, 320, 128, 0, 64, 0, 320, 192, 0, 64];
        pack.write("calls.bin", bytemuck::cast_slice::<u32, u8>(&calls));
        let plan = Plan::open(&pack.0).unwrap();
        assert_eq!(plan.vision_spans(), [(9, 512..768), (0, 768..1024)]);
        assert!(Plan::open_embed(&pack.0).is_err());
        for bad in [json!([0, 128]), json!([9, 192]), json!([0, 512])] {
            manifest["vision"][1] = bad;
            set(&manifest);
            assert!(Plan::open(&pack.0).is_err());
        }
        manifest["vision"][1] = json!([0, 192]);
        set(&manifest);
        calls[12] = 192;
        pack.write("calls.bin", bytemuck::cast_slice::<u32, u8>(&calls));
        assert!(Plan::open(&pack.0).is_err());
    }

    #[test]
    fn rnnt_blank_preserves_predictor_and_cap_advances_frame() {
        let meta: Meta = serde_json::from_value(json!({
            "family":"nemotron","version":1,"length":16,"vocab":96,"workspace":1024,
            "input":0,"input_words":64,"output":1,"frames":3,"phase":[1,2],
            "graphs":[{"kind":"move","width":64,"rows":1,"scale":1,"input":64,"output":64,
                "arena_bytes":256,"weight_bytes":256}]
        }))
        .unwrap();
        let steps = [0, PREDICTED, FRAME, 0].map(|selector| Step {
            call: ResidentCall { graph: 0, input: 0, row: (selector != 0).then_some(0), return_word: false },
            selector,
            read: 0,
        });
        let mut steps = steps;
        steps[3].read = 1;
        let mut tokens = vec![];
        let mut frames = vec![];
        let mut count = 0;
        let out = dispatch(&meta, &steps, &[], |call, n| {
            if let Some(at) = call.row {
                if count <= 10 && tokens.len() == count {
                    tokens.push(at / 256);
                } else {
                    frames.push(at / 256);
                }
            }
            if n == 0 {
                return Ok(vec![]);
            }
            count += 1;
            let winner = if count <= 10 { count as u32 } else { 95 };
            Ok((0x40000000u32 - (winner << 8)).to_le_bytes().to_vec())
        })
        .unwrap();
        assert_eq!(tokens, [95, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(frames, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2]);
        assert_eq!(out.ids, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 95, 95]);
    }
}
