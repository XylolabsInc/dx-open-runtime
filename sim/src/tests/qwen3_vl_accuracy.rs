// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::CompilerProgram;
use dx_llm::resident::qwen3_vl_full::{ModelManifest, fnv1a_64};
use dx_rt::sim::{self, Layout, Output, Program};
use dxnn::Container;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Copy, Debug)]
enum Capture {
    Head(usize),
    Norm,
    None,
}

struct Config {
    commands: Vec<(Vec<u8>, Capture)>,
    width: usize,
    shards: Vec<usize>,
}

#[derive(Default)]
struct Sample {
    scale: Option<f32>,
    shards: Vec<Vec<u8>>,
}

static CONFIG: OnceLock<Config> = OnceLock::new();
static SAMPLE: Mutex<Sample> = Mutex::new(Sample { scale: None, shards: Vec::new() });

#[derive(Debug)]
struct TraceProgram {
    compiler: CompilerProgram,
    capture: Capture,
}

fn f32s(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()))
}

impl Program for TraceProgram {
    fn decode(commands: &[u8], layout: Layout) -> io::Result<Self> {
        let cfg = CONFIG.get().expect("configure trace before loading graphs");
        let capture =
            cfg.commands.iter().find(|(rmap, _)| rmap == commands).map_or(Capture::None, |(_, capture)| *capture);
        Ok(Self { compiler: CompilerProgram::decode(commands, layout)?, capture })
    }

    fn run(&self, weights: &[u8], input: &[u8], unknown: &[u64]) -> io::Result<Output> {
        let result = self.compiler.run(weights, input, unknown)?;
        let cfg = CONFIG.get().unwrap();
        match self.capture {
            Capture::Norm => {
                // The final norm reserves the logical output first, then its pre-absmax RMSNorm vector.
                let start = 4 * cfg.width;
                let mut peak = 0.0f64;
                for val in f32s(&result.bytes[start..2 * start]) {
                    assert!(val.is_finite(), "non-finite pre-absmax output");
                    peak = peak.max(f64::from(val.abs()));
                }
                SAMPLE.lock().unwrap().scale = Some((peak * peak + 2.0f64.powi(-28)).sqrt() as f32);
            }
            Capture::Head(rows) => {
                // head_argmax_graph reserves 64 FP32 output lanes, then its width-byte INT8 input,
                // then its FP32 logits. Check against both argmax output lanes on every shard.
                let start = 256 + cfg.width;
                let mut sample = SAMPLE.lock().unwrap();
                let slot = cfg.shards.len() - 1 - sample.shards.len();
                assert_eq!(rows, cfg.shards[slot]);
                let raw = &result.bytes[start..start + 4 * rows];
                let (mut best, mut index) = (f32::NEG_INFINITY, 0);
                for (i, val) in f32s(raw).enumerate() {
                    assert!(val.is_finite(), "non-finite simulated logit");
                    if val > best {
                        (best, index) = (val, i);
                    }
                }
                assert_eq!(best, f32s(&result.bytes[..4]).next().unwrap(), "shard max");
                assert_eq!(index as f32, f32s(&result.bytes[64..68]).next().unwrap(), "shard argmax");
                sample.shards.push(raw.to_vec());
            }
            Capture::None => {}
        }
        Ok(result)
    }

    fn estimated_us(&self) -> u32 {
        self.compiler.estimated_us()
    }
}

fn commands(path: &Path) -> Vec<u8> {
    let mut file = Container::open(path).unwrap();
    let model = dxnn::parse(&mut file).unwrap();
    let mut bytes = vec![0; model.rmap.size as usize];
    file.read(model.rmap, &mut bytes).unwrap();
    bytes
}

fn register_trace(manifest: &ModelManifest) {
    let cfg = &manifest.config;
    let g = manifest.graphs;
    let mut capture = vec![
        (commands(&manifest.paths[g.final_norm_head]), Capture::Norm),
        (commands(&manifest.paths[g.head_shard]), Capture::Head(cfg.shard_live_rows(0))),
    ];
    if let Some(tail) = g.head_tail {
        capture.push((commands(&manifest.paths[tail]), Capture::Head(cfg.tail_head_rows())));
    }
    assert!(
        CONFIG
            .set(Config {
                commands: capture,
                width: cfg.width,
                shards: (0..cfg.num_head_shards()).map(|shard| cfg.shard_live_rows(shard)).collect(),
            })
            .is_ok()
    );
    sim::register::<TraceProgram>().unwrap();
}

fn write_sample(logits: &mut impl Write, pos: usize, winner: usize) {
    let mut trace = std::mem::take(&mut *SAMPLE.lock().unwrap());
    let factor = trace.scale.expect("missing head normalization");
    assert_eq!(trace.shards.len(), CONFIG.get().unwrap().shards.len());
    let (mut best, mut best_idx) = (f32::NEG_INFINITY, 0);
    for (i, logit) in trace
        .shards
        .drain(..)
        .rev()
        .flat_map(|bytes| bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>())
        .enumerate()
    {
        if logit > best {
            (best, best_idx) = (logit, i);
        }
        logits.write_all(&(logit * factor).to_le_bytes()).unwrap();
    }
    assert_eq!(best_idx, winner, "winner must agree with full logit argmax at position {pos}");
    logits.flush().unwrap();
}

fn env(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
}

#[test]
#[ignore = "requires calibrated kit, a token/score plan and an output path"]
fn qwen3_vl_held_out() {
    let kit = env("DEVICE_QWEN3VL_FULL_KIT");
    let manifest = ModelManifest::load(&kit).unwrap();
    register_trace(&manifest);
    let plan = std::fs::read_to_string(env("DEVICE_QWEN3VL_SCORE_PLAN")).unwrap();
    let mut logits = BufWriter::new(File::create(env("DEVICE_QWEN3VL_SCORE_LOGITS")).unwrap());
    let (mut model, mut session) = manifest.load_session(Some(0x27), true, 0).unwrap();
    for (pos, line) in plan.lines().enumerate() {
        let (token, score) = line.split_once(' ').expect("each line is TOKEN SCORE");
        let predict = match score {
            "0" => false,
            "1" => true,
            _ => panic!("invalid SCORE flag"),
        };
        let out = model.step(&mut session, token.parse().unwrap(), pos, predict).unwrap();
        if let Some(winner) = out.predicted_token {
            write_sample(&mut logits, pos, winner);
            let hidden = model.read_hidden_bytes(&mut session).unwrap();
            println!("byte-check {pos} {winner} {:016x}", fnv1a_64(&hidden));
        }
    }
    model.check_guards(&mut session, 0x27).unwrap();
}

#[test]
#[ignore = "requires text and camera vision kits and a full-vocabulary output path"]
fn qwen3_vl_frame_accuracy() {
    let manifest = ModelManifest::load(&env("DEVICE_QWEN3VL_FULL_KIT")).unwrap();
    register_trace(&manifest);
    let mut logits = BufWriter::new(File::create(env("DEVICE_QWEN3VL_SCORE_LOGITS")).unwrap());
    super::qwen3_vl_port::run_vision_check(true, |pos, winner| write_sample(&mut logits, pos, winner));
}

/// Diagnostic-only reference. Replay the unmodified greedy model, capture
/// every live logit and compare a *single* full-vocabulary FP32 reduction
/// with the independently scheduled device sampler in the port test.
#[test]
#[ignore = "requires Qwen3-VL 2B calibration and fixed T=0.7 sampling kit"]
fn qwen3_vl_sample_reference() {
    let manifest = ModelManifest::load(&env("DEVICE_QWEN3VL_FULL_KIT")).unwrap();
    register_trace(&manifest);
    let plan = std::fs::read_to_string(env("DEVICE_QWEN3VL_PORT_PLAN")).unwrap();
    let draws = std::fs::read(env("DEVICE_QWEN3VL_SAMPLE").join("draws.f32")).unwrap();
    let stride = 4 * manifest.config.vocab;
    assert_eq!(draws.len(), 9 * stride);
    let mut packet = Vec::new();
    let (mut model, mut session) = manifest.load_session(Some(0x27), true, 0).unwrap();
    let mut different = 0;
    for (pos, line) in plan.lines().take(9).enumerate() {
        let (token, _) = line.split_once(' ').unwrap();
        let out = model.step(&mut session, token.parse().unwrap(), pos, true).unwrap();
        let greedy = out.predicted_token.unwrap();
        let mut logits = Vec::with_capacity(stride);
        write_sample(&mut logits, pos, greedy);
        assert_eq!(logits.len(), stride);
        let mut best = (f32::NEG_INFINITY, 0u32);
        for (i, (logit, noise)) in f32s(&logits).zip(f32s(&draws[pos * stride..])).enumerate() {
            let score = logit + 0.7 * noise;
            if score > best.0 {
                best = (score, i as u32);
            }
        }
        different += usize::from(greedy != best.1 as usize);
        packet.extend(best.1.to_le_bytes());
        packet.extend(model.read_hidden_bytes(&mut session).unwrap());
    }
    assert_eq!(packet.len(), 9 * (4 + 4 * manifest.config.width));
    assert!(different > 0);
    println!("FP32 reference differs from greedy on {different}/9 rows");
    model.check_guards(&mut session, 0x27).unwrap();
    std::fs::write(env("DEVICE_QWEN3VL_PORT_ORACLE").join("sample.bin"), packet).unwrap();
}
