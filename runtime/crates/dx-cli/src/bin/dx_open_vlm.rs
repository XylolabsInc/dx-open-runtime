// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Open DX-M1 decoder for Qwen3, Qwen3-VL text, Qwen3.5, Gemma-4 and Nemotron-H packs.
//! Projections and the vocabulary head run on DX-M1. The host handles embeddings,
//! norms, attention, recurrent state, activations and token selection.

#[path = "../version.rs"]
mod version;

use dx_llm::driver::write_run_info_with_paths;
use dx_llm::multimodal::{
    AudioPreset, AudioSpec, EmbedSpec, MediaInputs, PromptPlan, Splice, VisionPreset, VisionSpec, parse_deepstack_arg,
    parse_splice_arg,
};
use dx_llm::sample::{Mt19937_64, sample};
use dx_llm::vlm::{DEFAULT_PREFILL_SPLIT_ROWS, MAX_PREFILL_SPLIT_ROWS, Projector, ProjectorOptions, Vlm, fmt_g, math};
use dx_llm::{Error, KvDtype, Numerics, Result, Submission, Timing};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = concat!(
    env!("CARGO_BIN_NAME"),
    " --pack DIR (--graphs DIR | --fp32 dense.bf16 | --host-fp32 weights.f32) --output DIR --ids FILE [--ids FILE ...]
        [--ctx N] [--max-new N] [--repeat N] [--ignore-eos] [--trace] [--continuation-only] [--fast-math]
        [--kv-dtype fp32|bf16|int8] [--async-reap]
        [--split|--v2|--fast] [--spin-us N] [--no-batch] [--prefill] [--outliers] [--no-fused-ffn]
        [--npu-step-a] [--step-a-dir DIR]
        [--verify-shared-weights]
        [--prefill-split-rows T] [--prefill-reference] [--prefill-chunked] [--threads N] [--ref DIR] [--stop ID,ID]
        [--mamba-naive] [--compare-prefill] [--prefill-seq 16|128]
        [--temperature T] [--seed N]
        [--embeds FILE --splice-token ID | --splice ID:FILE] [--deepstack LAYER:FILE]
        [--vision-graph FILE --image FILE [--image-token ID] [--vision-preset NAME] [--npu-vision-step-a]]
        [--audio-graph FILE --audio FILE [--audio-token ID] [--audio-preset NAME]]"
);

struct Options {
    pack: PathBuf,
    graphs: Option<PathBuf>,
    dense: Option<PathBuf>,
    host_fp32: Option<PathBuf>,
    output: PathBuf,
    reference: Option<PathBuf>,
    stop: Vec<i64>,
    ids: Vec<PathBuf>,
    context: usize,
    max_new: usize,
    repeat: usize,
    threads: usize,
    trace: bool,
    continuation_only: bool,
    ignore_eos: bool,
    fast_math: bool,
    kv_dtype: KvDtype,
    async_reap: bool,
    batch: bool,
    verify_shared_weights: bool,
    prefill: bool,
    prefill_reference: bool,
    prefill_chunked: bool,
    prefill_split_rows: usize,
    prefill_size: Option<usize>,
    outliers: bool,
    fused_ffn: bool,
    npu_step_a: bool,
    step_a_dir: Option<PathBuf>,
    mamba_naive: bool,
    compare_prefill: bool,
    temperature: f32,
    seed: u64,
    submission: Submission,
    spin_us: u32,
    media: MediaInputs,
}

fn parse() -> Result<Options> {
    parse_args(std::env::args().skip(1))
}

fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let mut o = Options {
        pack: PathBuf::new(),
        graphs: None,
        dense: None,
        host_fp32: None,
        output: PathBuf::new(),
        reference: None,
        stop: Vec::new(),
        ids: Vec::new(),
        context: 320,
        max_new: 128,
        repeat: 1,
        threads: 1,
        trace: false,
        continuation_only: false,
        ignore_eos: false,
        fast_math: false,
        kv_dtype: KvDtype::Fp32,
        async_reap: dx_rt::DEFAULT_ASYNC_REAP,
        batch: true,
        verify_shared_weights: std::env::var("DX_VERIFY_SHARED_WEIGHTS").as_deref() == Ok("1"),
        prefill: false,
        prefill_reference: false,
        prefill_chunked: false,
        prefill_split_rows: DEFAULT_PREFILL_SPLIT_ROWS,
        prefill_size: None,
        outliers: false,
        fused_ffn: true,
        npu_step_a: false,
        step_a_dir: None,
        mamba_naive: false,
        compare_prefill: false,
        temperature: 0.0,
        seed: 0,
        submission: Submission::Automatic,
        spin_us: dx_rt::DEFAULT_SPIN_US,
        media: MediaInputs::default(),
    };
    let mut pending_splice_token: Option<i64> = None;
    let mut vision_graph: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut image_token: Option<i64> = None;
    let mut vision_preset = VisionPreset::Qwen3Vl;
    let mut vision_step_a = false;
    let mut audio_graph: Option<PathBuf> = None;
    let mut audio_path: Option<PathBuf> = None;
    let mut audio_token: Option<i64> = None;
    let mut audio_preset = AudioPreset::Qwen3Asr;

    let usage = || Error::invalid(USAGE);
    let number = |v: &str| v.parse::<usize>().map_err(|_| usage());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--trace" => o.trace = true,
            "--continuation-only" => o.continuation_only = true,
            "--ignore-eos" => o.ignore_eos = true,
            "--fast-math" => o.fast_math = true,
            "--async-reap" => o.async_reap = true,
            "--no-batch" => o.batch = false,
            "--verify-shared-weights" => o.verify_shared_weights = true,
            "--prefill" => o.prefill = true,
            "--prefill-reference" => o.prefill_reference = true,
            "--prefill-chunked" => o.prefill_chunked = true,
            "--outliers" => o.outliers = true,
            "--no-fused-ffn" => o.fused_ffn = false,
            "--npu-step-a" => o.npu_step_a = true,
            "--mamba-naive" => o.mamba_naive = true,
            "--compare-prefill" => o.compare_prefill = true,
            "--npu-vision-step-a" => vision_step_a = true,
            "--fast" => o.submission = Submission::Fast,
            "--v2" => o.submission = Submission::Combined,
            "--split" => o.submission = Submission::Split,
            _ => {
                let v = args.next().ok_or_else(usage)?;
                match a.as_str() {
                    "--pack" => o.pack = v.into(),
                    "--graphs" => o.graphs = Some(v.into()),
                    "--step-a-dir" => {
                        o.step_a_dir = Some(v.into());
                        o.npu_step_a = true;
                    }
                    "--fp32" => o.dense = Some(v.into()),
                    "--host-fp32" => o.host_fp32 = Some(v.into()),
                    "--output" => o.output = v.into(),
                    "--ids" => o.ids.push(v.into()),
                    "--ctx" => o.context = number(&v)?,
                    "--max-new" => o.max_new = number(&v)?,
                    "--repeat" => o.repeat = number(&v)?,
                    "--threads" => o.threads = number(&v)?,
                    "--kv-dtype" => o.kv_dtype = KvDtype::parse(&v)?,
                    "--prefill-split-rows" => {
                        let rows = number(&v)?;
                        if rows > MAX_PREFILL_SPLIT_ROWS {
                            return Err(Error::invalid(format!(
                                "--prefill-split-rows requires a value from 0 to {MAX_PREFILL_SPLIT_ROWS}"
                            )));
                        }
                        o.prefill_split_rows = rows;
                    }
                    "--prefill-seq" => o.prefill_size = Some(number(&v)?),
                    "--temperature" => o.temperature = v.parse().map_err(|_| usage())?,
                    "--seed" => o.seed = v.parse().map_err(|_| usage())?,
                    "--ref" => o.reference = Some(v.into()),
                    "--stop" => {
                        o.stop = v.split(',').map(|t| t.trim().parse().map_err(|_| usage())).collect::<Result<_>>()?;
                    }
                    "--spin-us" => o.spin_us = v.parse().map_err(|_| usage())?,
                    "--embeds" => {
                        o.media.embeds.push(EmbedSpec {
                            token_id: pending_splice_token.take(),
                            path: v.into(),
                            deepstack: Vec::new(),
                        });
                    }
                    "--splice-token" => {
                        let tok: i64 = v.parse().map_err(|_| usage())?;
                        if let Some(last) = o.media.embeds.last_mut().filter(|e| e.token_id.is_none()) {
                            last.token_id = Some(tok);
                        } else {
                            pending_splice_token = Some(tok);
                        }
                    }
                    "--splice" => {
                        let (tok, path) = parse_splice_arg(&v)?;
                        o.media.embeds.push(EmbedSpec { token_id: Some(tok), path, deepstack: Vec::new() });
                    }
                    "--deepstack" => {
                        let pair = parse_deepstack_arg(&v)?;
                        let last = o
                            .media
                            .embeds
                            .last_mut()
                            .ok_or_else(|| Error::invalid("--deepstack must follow --embeds or --splice"))?;
                        last.deepstack.push(pair);
                    }
                    "--vision-graph" => vision_graph = Some(v.into()),
                    "--image" => image_path = Some(v.into()),
                    "--image-token" => image_token = Some(v.parse().map_err(|_| usage())?),
                    "--vision-preset" => vision_preset = VisionPreset::parse(&v)?,
                    "--audio-graph" => audio_graph = Some(v.into()),
                    "--audio" => audio_path = Some(v.into()),
                    "--audio-token" => audio_token = Some(v.parse().map_err(|_| usage())?),
                    "--audio-preset" => audio_preset = AudioPreset::parse(&v)?,
                    _ => return Err(Error::invalid(format!("unknown option {a}\n{USAGE}"))),
                }
            }
        }
    }
    if vision_graph.is_some() != image_path.is_some() {
        return Err(Error::invalid("--vision-graph and --image must be provided together"));
    }
    if vision_step_a && vision_graph.is_none() {
        return Err(Error::invalid("--npu-vision-step-a requires --vision-graph and --image"));
    }
    if let (Some(graph), Some(image)) = (vision_graph, image_path) {
        o.media.vision =
            Some(VisionSpec { graph, image, token_id: image_token, preset: vision_preset, npu_step_a: vision_step_a });
    }
    if audio_graph.is_some() != audio_path.is_some() {
        return Err(Error::invalid("--audio-graph and --audio must be provided together"));
    }
    if let (Some(graph), Some(audio)) = (audio_graph, audio_path) {
        o.media.audio = Some(AudioSpec { graph, audio, token_id: audio_token, preset: audio_preset });
    }
    if o.pack.as_os_str().is_empty()
        || o.output.as_os_str().is_empty()
        || o.ids.is_empty()
        || usize::from(o.graphs.is_some()) + usize::from(o.dense.is_some()) + usize::from(o.host_fp32.is_some()) != 1
        || (o.npu_step_a
            && (o.graphs.is_none() || o.prefill || matches!(o.submission, Submission::Combined | Submission::Split)))
        || (o.compare_prefill && !o.prefill)
        || !o.temperature.is_finite()
        || o.temperature < 0.0
    {
        return Err(usage());
    }
    Ok(o)
}

/// Integers of one line, up to the first that does not parse.
fn token_line(line: &str) -> Vec<i64> {
    line.split_whitespace().map_while(|t| t.parse().ok()).collect()
}

/// Per-row score of traced logits against the full-vocabulary FP32 reference (`NAME.lp16`,
/// float16 log-softmax, and `NAME.arg`, the FP32 argmax): KL(FP32 || device), top-1
/// agreement and NLL, accumulated without storing logits.
struct RefScore {
    file: BufReader<File>,
    arg: BufReader<File>,
    half: Vec<u8>,
    x: Vec<f64>,
    kl: f64,
    nll: f64,
    rows: u64,
    top1: u64,
    softcap: f32,
}

impl RefScore {
    fn open(lp16: &Path, vocab: usize, softcap: f32) -> Result<Self> {
        let open =
            |p: &Path| File::open(p).map_err(|_| Error::runtime(format!("cannot open reference {}", lp16.display())));
        Ok(Self {
            file: BufReader::new(open(lp16)?),
            arg: BufReader::new(open(&lp16.with_extension("arg"))?),
            half: vec![0; vocab * 2],
            x: vec![0.0; vocab],
            kl: 0.0,
            nll: 0.0,
            rows: 0,
            top1: 0,
            softcap,
        })
    }

    fn f16(h: u16) -> f64 {
        let (e, m) = (i32::from((h >> 10) & 31), f64::from(h & 1023));
        if e == 31 {
            return if h & 0x8000 != 0 { f64::NEG_INFINITY } else { f64::INFINITY };
        }
        let v = if e == 0 { m * 2f64.powi(-24) } else { (m + 1024.0) * 2f64.powi(e - 25) };
        if h & 0x8000 != 0 { -v } else { v }
    }

    fn score(&mut self, raw: &[f32], target: i64) -> Result<()> {
        let mut top = [0u8; 4];
        if self.file.read_exact(&mut self.half).is_err() || self.arg.read_exact(&mut top).is_err() {
            return Err(Error::runtime("reference shorter than the trace"));
        }
        let ref_top = i32::from_ne_bytes(top);
        if raw.is_empty() || raw.len() != self.x.len() {
            return Err(Error::runtime("logit length mismatch against reference"));
        }
        // -1 and below: a position without a target
        if usize::try_from(target).is_ok_and(|t| t >= self.x.len()) {
            return Err(Error::runtime(format!("target token {target} is outside the vocabulary of {}", self.x.len())));
        }
        let softcap = self.softcap;
        for (dst, &r) in self.x.iter_mut().zip(raw) {
            *dst = f64::from(if softcap > 0.0 { (r / softcap).tanh() * softcap } else { r });
        }
        let x = &self.x;
        let hi = x.iter().fold(x[0], |m, &v| if m < v { v } else { m });
        let z = x.iter().fold(0.0f64, |z, &v| z + (v - hi).exp());
        let logz = hi + z.ln();
        let mut part = 0.0f64;
        for (i, c) in self.half.as_chunks::<2>().0.iter().enumerate() {
            let lr = Self::f16(u16::from_le_bytes(*c));
            if lr.is_finite() {
                part = lr.exp().mul_add(lr - (x[i] - logz), part);
            }
        }
        self.kl += part;
        let best = x.iter().enumerate().fold(0, |b, (i, &v)| if x[b] < v { i } else { b });
        self.top1 += u64::from(best as i64 == i64::from(ref_top));
        if let Ok(t) = usize::try_from(target) {
            self.nll -= x[t] - logz;
        }
        self.rows += 1;
        Ok(())
    }
}

fn create(path: &str) -> Result<BufWriter<File>> {
    File::create(path).map(BufWriter::new).map_err(|e| Error::system(&format!("create {path}"), &e))
}

fn io(e: std::io::Error) -> Error {
    Error::system("write output", &e)
}

fn choose(m: &Vlm, temperature: f32, rng: &mut Mt19937_64) -> i64 {
    if temperature == 0.0 {
        return math::argmax(&m.logits) as i64;
    }
    if m.softcap > 0.0 {
        let logits: Vec<f32> = m.logits.iter().map(|&x| (x / m.softcap).tanh() * m.softcap).collect();
        sample(&logits, temperature, rng) as i64
    } else {
        sample(&m.logits, temperature, rng) as i64
    }
}

fn check_context_fit(prompt_len: usize, max_new: usize, trace: bool, context: usize) -> Result<()> {
    let extra = if trace { 0 } else { max_new };
    if prompt_len.checked_add(extra).is_none_or(|total| total > context) {
        return Err(Error::invalid("prompt exceeds --ctx"));
    }
    Ok(())
}

fn run_prompt(m: &mut Vlm, o: &Options, ids: &Path, splices: &[Splice], rep: usize, bos: Option<i64>) -> Result<()> {
    let text = std::fs::read_to_string(ids).map_err(|e| Error::system(&format!("read {}", ids.display()), &e))?;
    let mut lines = text.lines();
    let mut prompt = token_line(lines.next().unwrap_or(""));
    let truth = token_line(lines.next().unwrap_or(""));
    let first = prompt.len();
    if first == 0 {
        return Err(Error::invalid("prompt is empty"));
    }
    if rep == 0
        && let Some(expected) = bos
        && prompt[0] != expected
    {
        eprintln!(
            "warning=missing_start_token expected_id={expected} first_id={} prompt={ids:?} input_unchanged=true",
            prompt[0],
        );
    }
    let plan = PromptPlan::new(&prompt, splices.to_vec(), m.width)?;
    if o.trace {
        prompt.extend_from_slice(&truth[..truth.len().saturating_sub(1)]);
    }
    check_context_fit(prompt.len(), o.max_new, o.trace, m.context)?;
    let name = ids.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut stem = o.output.join(&name).to_string_lossy().into_owned();
    if o.repeat > 1 {
        stem += &format!(".r{rep}");
    }
    let mut tokens = create(&format!("{stem}.tokens"))?;
    let mut csv = create(&format!("{stem}.csv"))?;
    let mut reference = match (&o.reference, o.trace) {
        (Some(dir), true) => Some(RefScore::open(&dir.join(format!("{name}.lp16")), m.logits.len(), m.softcap)?),
        _ => None,
    };
    let mut trace = if o.trace && reference.is_none() { Some(create(&format!("{stem}.logits.f32"))?) } else { None };
    let mut rng = Mt19937_64::new(o.seed);
    let columns = if dx_rt::SIMULATED {
        "pos,stage,sim_wall_ms,npu_est_ms,sim_runtime_ms,host_ms,prediction,sim_head_ms,head_npu_est_sum_ms"
    } else {
        "pos,stage,wall_ms,npu_ms,runtime_ms,host_ms,prediction,head_ms,head_npu_sum_ms"
    };
    writeln!(csv, "{columns}").map_err(io)?;
    let row = |csv: &mut BufWriter<File>, pos: usize, stage: &str, t: &Timing, next: i64| {
        writeln!(
            csv,
            "{pos},{stage},{:.4},{:.4},{:.4},{:.4},{next},{:.4},{:.4}",
            t.wall,
            t.device,
            t.runtime,
            t.wall - t.runtime,
            t.head_wall,
            t.head_device
        )
        .map_err(io)
    };
    let write_trace = |trace: &mut Option<BufWriter<File>>,
                       reference: &mut Option<RefScore>,
                       pos: usize,
                       logits: &[f32]|
     -> Result<()> {
        if let Some(r) = reference {
            let target = prompt.get(pos + 1).copied().or_else(|| truth.last().copied()).unwrap_or(-1);
            r.score(logits, target)?;
        } else if let Some(f) = trace {
            f.write_all(bytemuck::cast_slice(logits)).map_err(io)?;
        }
        Ok(())
    };
    let step = |m: &mut Vlm,
                csv: &mut BufWriter<File>,
                trace: &mut Option<BufWriter<File>>,
                reference: &mut Option<RefScore>,
                rng: &mut Mt19937_64,
                tok: i64,
                pos: usize,
                predict: bool,
                stage: &str|
     -> Result<i64> {
        let mut t = Timing::default();
        let start = Instant::now();
        let next = if predict && !o.trace && o.temperature == 0.0 {
            m.forward_planned_greedy(tok, pos, &plan, &mut t)? as i64
        } else {
            m.forward_planned(tok, pos, &plan, predict, &mut t)?;
            if predict { choose(m, if o.trace { 0.0 } else { o.temperature }, rng) } else { -1 }
        };
        t.wall = start.elapsed().as_secs_f64() * 1000.0;
        row(csv, pos, stage, &t, next)?;
        if o.trace && predict {
            write_trace(trace, reference, pos, &m.logits)?;
        }
        Ok(next)
    };
    let mut next = -1;
    let mut begin = 0;
    let trace_prompt = o.trace && !o.continuation_only && m.kind == "nemotron_h";
    if o.prefill && (!o.trace || o.continuation_only || trace_prompt) {
        // Batched prompt prefill (positions 0 to first - 1), logits or greedy prediction for the first new token.
        let mut t = Timing::default();
        let compare = if o.compare_prefill {
            for (pos, &token) in prompt[..first].iter().enumerate() {
                m.forward(token, pos, pos + 1 == first, &mut Timing::default())?;
            }
            let logits = m.logits.clone();
            Some(logits)
        } else {
            None
        };
        let start = Instant::now();
        let greedy_prefill = !o.trace && o.temperature == 0.0 && !o.compare_prefill;
        let filled = if trace_prompt {
            let emit = &mut |pos, logits: &[f32]| {
                write_trace(&mut trace, &mut reference, pos, logits)?;
                if pos + 1 < first {
                    row(&mut csv, pos, "prefill_batch", &Timing::default(), math::argmax(logits) as i64)?;
                }
                Ok(())
            };
            m.prefill_with_logits(&prompt[..first], emit, &mut t)?
        } else if greedy_prefill {
            if let Some(pred) = m.prefill_with_plan_greedy(&prompt[..first], &plan, &mut t)? {
                next = pred as i64;
                true
            } else {
                false
            }
        } else {
            m.prefill_with_plan(&prompt[..first], &plan, &mut t)?
        };
        if filled {
            if let Some(reference) = compare {
                if m.logits.iter().chain(&reference).any(|v| !v.is_finite()) {
                    return Err(Error::runtime("non-finite logits in prefill comparison"));
                }
                let max = m.logits.iter().zip(reference).map(|(&a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                println!("prefill_max_logit_diff={max:.9e} prompt={name}");
            }
            if !greedy_prefill || trace_prompt {
                next = choose(m, if o.trace { 0.0 } else { o.temperature }, &mut rng);
            }
            t.wall = start.elapsed().as_secs_f64() * 1000.0;
            row(&mut csv, first - 1, "prefill_batch", &t, next)?;
            if o.trace && !trace_prompt {
                write_trace(&mut trace, &mut reference, first - 1, &m.logits)?;
            }
            begin = first;
        } else if o.compare_prefill {
            return Err(Error::runtime("--compare-prefill requires prompt graphs"));
        }
    }
    for (i, &token) in prompt.iter().enumerate().skip(begin) {
        let stage = if i + 1 < first {
            "prefill"
        } else if i + 1 == first {
            "first"
        } else {
            "decode"
        };
        let predict = (o.trace && !o.continuation_only) || i + 1 >= first;
        next = step(m, &mut csv, &mut trace, &mut reference, &mut rng, token, i, predict, stage)?;
    }
    if !o.trace {
        for i in 0..o.max_new {
            writeln!(tokens, "{next}").map_err(io)?;
            if (!o.ignore_eos && m.stop(next)) || i + 1 == o.max_new {
                break;
            }
            next = step(m, &mut csv, &mut trace, &mut reference, &mut rng, next, prompt.len() + i, true, "decode")?;
        }
    }
    if let Some(r) = &reference {
        let mut st = create(&format!("{stem}.stats"))?;
        writeln!(
            st,
            "{{\"rows\": {}, \"kl_sum\": {}, \"top1\": {}, \"nll_sum\": {}}}",
            r.rows,
            fmt_g(r.kl, 12),
            r.top1,
            fmt_g(r.nll, 12)
        )
        .map_err(io)?;
        st.flush().map_err(io)?;
    }
    for f in [&mut tokens, &mut csv].into_iter().chain(trace.as_mut()) {
        f.flush().map_err(io)?;
    }
    println!("done={name} rep={rep} prompt_tokens={first} spliced_tokens={}", plan.total_spliced());
    Ok(())
}

fn run() -> Result<()> {
    let o = parse()?;
    std::fs::create_dir_all(&o.output).map_err(|e| Error::system(&format!("create {}", o.output.display()), &e))?;
    let start = Instant::now();
    let dims = dx_llm::vlm::Dims::open(&o.pack.join("dims.txt"))?;
    let (vocab, width) = (dims.usize("vocab")?, dims.usize("width")?);
    // Run any standalone vision/audio encoder before opening the resident LLM session so encoder
    // device memory is released prior to loading decoder weights.
    let splices = o.media.resolve(width, o.submission, o.spin_us)?;
    let options = ProjectorOptions {
        graphs: o.graphs.clone(),
        dense: o.dense.clone(),
        host_fp32: o.host_fp32.clone(),
        submission: o.submission,
        spin_us: o.spin_us,
        batch: o.batch,
        prefill: o.prefill,
        prefill_size: o.prefill_size,
        outliers: o.outliers,
        fused_ffn: o.fused_ffn,
        async_reap: o.async_reap,
    };
    let proj = if o.npu_step_a {
        let step_a_dir = o
            .step_a_dir
            .clone()
            .unwrap_or_else(|| o.graphs.as_ref().expect("validated").join("step_a"));
        Projector::open_with_step_a(&o.pack, vocab, width, &options, &step_a_dir, o.verify_shared_weights)?
    } else {
        Projector::open_with_weight_verification(&o.pack, vocab, width, &options, o.verify_shared_weights)?
    };
    let mut m = Vlm::open(&o.pack, proj, o.context, o.threads.max(1))?;
    if o.fast_math {
        m.set_numerics(Numerics::Fast);
    }
    m.set_kv_dtype(o.kv_dtype)?;
    m.set_prefill_reference(o.prefill_reference);
    m.set_prefill_chunked(o.prefill_chunked);
    m.set_prefill_split_rows(o.prefill_split_rows);
    if (o.mamba_naive || o.compare_prefill) && m.kind != "nemotron_h" {
        return Err(Error::invalid("Mamba prompt comparison requires a nemotron_h pack"));
    }
    m.set_mamba_naive(o.mamba_naive);
    if !o.stop.is_empty() {
        m.eos = o.stop.clone();
    }
    let r = m.proj.residency();
    let load = if dx_rt::SIMULATED { "sim_load_ms" } else { "load_ms" };
    println!(
        "kind={} {load}={:.3} graphs={} device_bytes={} pinned_buffers={}/{} mapped_bytes={} batch_head={} batch_capacity={} ctx={} host_state_bytes={} outlier_graphs={} ffn_graphs={} prefill_rows={}",
        m.kind,
        start.elapsed().as_secs_f64() * 1000.0,
        m.proj.graphs.len(),
        r.device_bytes,
        r.pinned_buffers,
        r.dma_buffers,
        r.mapped_bytes,
        u8::from(m.proj.batch_head),
        r.batch_capacity,
        o.context,
        m.state_bytes,
        m.proj.outlier_graphs,
        m.proj.ffn_graphs,
        m.proj.prefill_rows()
    );
    if let Some(b) = m.nemotron_budget() {
        println!(
            "nemotron_h_budget ctx={} device_graph_bytes={} device_shared_weight_bytes={} device_io_bytes={} device_reserved_bytes={} \
             device_total_bytes={} device_margin_bytes={} device_limit_bytes={} host_kv_bytes={} \
             host_mamba_state_bytes={} host_embedding_bytes={} host_f32_bytes={} host_outlier_bytes={}",
            m.context,
            b.device_graphs,
            b.device_shared_weight_bytes,
            b.device_io,
            b.device_reserved,
            b.device_total,
            b.device_margin,
            b.device_limit,
            b.host_kv,
            b.host_mamba_state,
            b.host_embedding,
            b.host_weights,
            b.host_outliers,
        );
    }
    if o.verify_shared_weights {
        m.proj.post_load_weight_report()?.check("post_load")?;
    }
    let numerics = if o.fast_math { Numerics::Fast } else { Numerics::Default };
    let mut paths = vec![m.proj.ffn_shard_path()];
    paths.extend(m.qwen_host_path(o.prefill));
    write_run_info_with_paths(&o.output, env!("CARGO_BIN_NAME"), numerics, o.kv_dtype, o.prefill, &paths)?;
    let bos = dx_llm::vlm::start_token_id(&o.pack);
    for rep in 0..o.repeat {
        for ids in &o.ids {
            run_prompt(&mut m, &o, ids, &splices, rep, bos)?;
            if o.verify_shared_weights && r.mapped_bytes == 0 {
                m.proj.verify_shared_weights()?.check("post_run")?;
            }
        }
    }
    if o.verify_shared_weights {
        m.proj.close_and_verify_shared_weights()?.check("exit")?;
    }
    Ok(())
}

pub(crate) fn main() -> ExitCode {
    let tool = env!("CARGO_BIN_NAME");
    if version::printed(tool) {
        return ExitCode::SUCCESS;
    }
    if let Err(e) = dx_llm::build_info::check(tool, false) {
        eprintln!("{tool}: {e}");
        return ExitCode::from(2);
    }
    match dx_rt::catch_panic(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{tool}: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_cli(args: &[&str]) -> Result<Options> {
        parse_args(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn async_reap_and_kv_dtype_default_and_opt_in() {
        let base = parse_cli(&["--pack", "p", "--graphs", "g", "--output", "o", "--ids", "i.txt"]).unwrap();
        assert!(!base.async_reap);
        assert_eq!(base.kv_dtype, KvDtype::Fp32);

        let opt = parse_cli(&[
            "--pack",
            "p",
            "--graphs",
            "g",
            "--output",
            "o",
            "--ids",
            "i.txt",
            "--async-reap",
            "--kv-dtype",
            "int8",
        ])
        .unwrap();
        assert!(opt.async_reap);
        assert_eq!(opt.kv_dtype, KvDtype::Int8);

        let bf16 =
            parse_cli(&["--pack", "p", "--graphs", "g", "--output", "o", "--ids", "i.txt", "--kv-dtype", "bf16"])
                .unwrap();
        assert_eq!(bf16.kv_dtype, KvDtype::Bf16);

        let sa =
            parse_cli(&["--pack", "p", "--graphs", "g", "--output", "o", "--ids", "i.txt", "--npu-step-a"]).unwrap();
        assert!(sa.npu_step_a);
        assert!(sa.step_a_dir.is_none());

        let sa_dir = parse_cli(&[
            "--pack",
            "p",
            "--graphs",
            "g",
            "--output",
            "o",
            "--ids",
            "i.txt",
            "--step-a-dir",
            "sa",
        ])
        .unwrap();
        assert!(sa_dir.npu_step_a);
        assert_eq!(sa_dir.step_a_dir.as_deref(), Some(Path::new("sa")));

        assert!(
            parse_cli(&[
                "--pack",
                "p",
                "--graphs",
                "g",
                "--output",
                "o",
                "--ids",
                "i.txt",
                "--npu-step-a",
                "--prefill",
            ])
            .is_err()
        );
    }

    #[test]
    fn target_outside_the_vocabulary_is_an_error() {
        struct Guard(PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("dx-open-vlm-cli-target-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let _guard = Guard(dir.clone());
        let lp16 = dir.join("prompt.lp16");
        std::fs::write(&lp16, [0u8; 8]).unwrap();
        std::fs::write(lp16.with_extension("arg"), 0i32.to_ne_bytes()).unwrap();

        let mut r = RefScore::open(&lp16, 4, 0.0).unwrap();
        let err = r.score(&[0.1, 0.2, 0.3, 0.4], 4).unwrap_err();
        assert!(!err.message.is_empty());
    }

    #[test]
    fn context_fit_rejects_prompt_plus_max_new_overflow() {
        assert!(check_context_fit(4, usize::MAX, false, 320).is_err());
        assert!(check_context_fit(4, usize::MAX, true, 320).is_ok());
        assert!(check_context_fit(4, 316, false, 320).is_ok());
        assert!(check_context_fit(4, 317, false, 320).is_err());
    }

    #[test]
    fn npu_vision_step_a_flag_is_off_by_default_and_requires_vision_graph() {
        let base = ["--pack", "p", "--graphs", "g", "--output", "o", "--ids", "i.txt"];
        assert!(parse_cli(&[base[0], base[1], base[2], base[3], base[4], base[5], base[6], base[7], "--npu-vision-step-a"]).is_err());

        let with_vis = [
            "--pack", "p", "--graphs", "g", "--output", "o", "--ids", "i.txt", "--vision-graph", "v.dxnn", "--image",
            "img.ppm",
        ];
        let def = parse_cli(&with_vis).unwrap();
        assert!(!def.media.vision.as_ref().unwrap().npu_step_a);

        let mut opt_args = with_vis.to_vec();
        opt_args.push("--npu-vision-step-a");
        let opt = parse_cli(&opt_args).unwrap();
        assert!(opt.media.vision.as_ref().unwrap().npu_step_a);
    }
}
