// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Greedy or sampled decoding, and teacher-forced logit traces, for DX-M1 LLM packs.

use dx_llm::driver::{Options as RunOptions, number, run_multimodal_prompt};
use dx_llm::multimodal::{
    AudioPreset, AudioSpec, EmbedSpec, MediaInputs, Splice, VisionPreset, VisionSpec, parse_deepstack_arg,
    parse_splice_arg,
};
use dx_llm::sample::Mt19937_64;
use dx_llm::{Engine, Error, Numerics, Result, Submission, dense, lfm3};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "dx_open_llm --pack DIR --graphs DIR --output DIR --ids FILE [--ids FILE ...]
            [--lfm3] [--fp32 FILE] [--plan] [--continuation-only]
            [--ctx N] [--max-new N] [--temperature T] [--seed N] [--trace] [--ref-topk DIR]
            [--ignore-eos] [--prefill] [--prefill-dir DIR] [--compat-3.0 | --fast-math] [--threads N]
            [--split|--v2|--fast] [--spin-us N] [--no-batch]
            [--embeds FILE --splice-token ID | --splice ID:FILE] [--deepstack LAYER:FILE]
            [--vision-graph FILE --image FILE [--image-token ID] [--vision-preset NAME]]
            [--audio-graph FILE --audio FILE [--audio-token ID] [--audio-preset NAME]]
";

#[derive(Debug)]
struct Options {
    pack: Option<PathBuf>,
    graphs: Option<PathBuf>,
    prefill_dir: Option<PathBuf>,
    fp32: Option<PathBuf>,
    output: Option<PathBuf>,
    ids: Vec<PathBuf>,
    context: i64,
    max_new: i64,
    temperature: f32,
    seed: u64,
    lfm3: bool,
    plan: bool,
    trace: bool,
    continuation_only: bool,
    fixed_length: bool,
    prefill: bool,
    numerics: Numerics,
    threads: usize,
    reference: Option<PathBuf>,
    submission: Submission,
    spin_us: u32,
    batch: bool,
    media: MediaInputs,
}

fn parse(args: &[String]) -> Result<Options> {
    let mut o = Options {
        pack: None,
        graphs: None,
        prefill_dir: None,
        fp32: None,
        output: None,
        ids: Vec::new(),
        context: 1024,
        max_new: 16,
        temperature: 0.0,
        seed: 0,
        lfm3: false,
        plan: false,
        trace: false,
        continuation_only: false,
        fixed_length: false,
        prefill: false,
        numerics: Numerics::Default,
        threads: 1,
        reference: None,
        submission: Submission::Automatic,
        spin_us: dx_rt_default_spin(),
        batch: true,
        media: MediaInputs::default(),
    };
    let mut pending_splice_token: Option<i64> = None;
    let mut vision_graph: Option<PathBuf> = None;
    let mut image_path: Option<PathBuf> = None;
    let mut image_token: Option<i64> = None;
    let mut vision_preset = VisionPreset::Lfm3Vl;
    let mut audio_graph: Option<PathBuf> = None;
    let mut audio_path: Option<PathBuf> = None;
    let mut audio_token: Option<i64> = None;
    let mut audio_preset = AudioPreset::Whisper;

    let mut i = 1;
    while i < args.len() {
        let option = args[i].as_str();
        match option {
            "--lfm3" => o.lfm3 = true,
            "--plan" => o.plan = true,
            "--trace" => o.trace = true,
            "--fixed-length" | "--ignore-eos" => o.fixed_length = true,
            "--prefill" => o.prefill = true,
            "--fast-math" if o.numerics == Numerics::Default => o.numerics = Numerics::Fast,
            "--compat-3.0" if o.numerics == Numerics::Default => o.numerics = Numerics::Compat30,
            "--continuation-only" => o.continuation_only = true,
            "--fast" => o.submission = Submission::Fast,
            "--v2" => o.submission = Submission::Combined,
            "--no-batch" => o.batch = false,
            "--split" => o.submission = Submission::Split,
            _ => {
                i += 1;
                let value = args.get(i).ok_or_else(|| Error::invalid(format!("missing value for {option}")))?;
                match option {
                    "--pack" => o.pack = Some(value.into()),
                    "--graphs" => o.graphs = Some(value.into()),
                    "--prefill-dir" => {
                        o.prefill_dir = Some(value.into());
                        o.prefill = true;
                    }
                    "--fp32" => o.fp32 = Some(value.into()),
                    "--output" => o.output = Some(value.into()),
                    "--ids" => o.ids.push(value.into()),
                    "--ref-topk" => o.reference = Some(value.into()),
                    "--ctx" => o.context = i64::from(number::<i32>(value)?),
                    "--max-new" => o.max_new = i64::from(number::<i32>(value)?),
                    "--temperature" => o.temperature = number::<f32>(value)?,
                    "--spin-us" => o.spin_us = number::<u32>(value)?,
                    "--seed" => o.seed = number::<u64>(value)?,
                    "--threads" => o.threads = number::<usize>(value)?,
                    "--embeds" => {
                        o.media.embeds.push(EmbedSpec {
                            token_id: pending_splice_token.take(),
                            path: value.into(),
                            deepstack: Vec::new(),
                        });
                    }
                    "--splice-token" => {
                        let tok = i64::from(number::<i32>(value)?);
                        if let Some(last) = o.media.embeds.last_mut().filter(|e| e.token_id.is_none()) {
                            last.token_id = Some(tok);
                        } else {
                            pending_splice_token = Some(tok);
                        }
                    }
                    "--splice" => {
                        let (tok, path) = parse_splice_arg(value)?;
                        o.media.embeds.push(EmbedSpec { token_id: Some(tok), path, deepstack: Vec::new() });
                    }
                    "--deepstack" => {
                        let pair = parse_deepstack_arg(value)?;
                        let last = o
                            .media
                            .embeds
                            .last_mut()
                            .ok_or_else(|| Error::invalid("--deepstack must follow --embeds or --splice"))?;
                        last.deepstack.push(pair);
                    }
                    "--vision-graph" => vision_graph = Some(value.into()),
                    "--image" => image_path = Some(value.into()),
                    "--image-token" => image_token = Some(i64::from(number::<i32>(value)?)),
                    "--vision-preset" => vision_preset = VisionPreset::parse(value)?,
                    "--audio-graph" => audio_graph = Some(value.into()),
                    "--audio" => audio_path = Some(value.into()),
                    "--audio-token" => audio_token = Some(i64::from(number::<i32>(value)?)),
                    "--audio-preset" => audio_preset = AudioPreset::parse(value)?,
                    _ => return Err(Error::invalid(format!("unknown option: {option}"))),
                }
            }
        }
        i += 1;
    }
    if vision_graph.is_some() != image_path.is_some() {
        return Err(Error::invalid("--vision-graph and --image must be provided together"));
    }
    if let (Some(graph), Some(image)) = (vision_graph, image_path) {
        o.media.vision = Some(VisionSpec { graph, image, token_id: image_token, preset: vision_preset });
    }
    if audio_graph.is_some() != audio_path.is_some() {
        return Err(Error::invalid("--audio-graph and --audio must be provided together"));
    }
    if let (Some(graph), Some(audio)) = (audio_graph, audio_path) {
        o.media.audio = Some(AudioSpec { graph, audio, token_id: audio_token, preset: audio_preset });
    }
    if o.plan {
        if !o.lfm3 || o.pack.is_none() || o.graphs.is_none() {
            return Err(Error::invalid(USAGE));
        }
        return Ok(o);
    }
    let has_model = o.graphs.is_some() != o.fp32.is_some();
    if (!o.lfm3 && o.fp32.is_some())
        || (o.lfm3 && o.prefill_dir.is_some())
        || o.pack.is_none()
        || !has_model
        || o.output.is_none()
        || o.ids.is_empty()
        || o.max_new < 1
        || o.context < 1
        || !o.temperature.is_finite()
        || o.temperature < 0.0
    {
        return Err(Error::invalid(USAGE));
    }
    let mut stems = BTreeSet::new();
    for ids in &o.ids {
        if !stems.insert(ids.file_stem().map(|s| s.to_owned())) {
            return Err(Error::invalid("each prompt must have a distinct filename stem"));
        }
    }
    Ok(o)
}

fn dx_rt_default_spin() -> u32 {
    dx_rt::DEFAULT_SPIN_US
}

fn run_all(engine: &mut dyn Engine, o: &Options, splices: &[Splice], start: Instant) -> Result<()> {
    engine.set_numerics(o.numerics);
    engine.set_threads(o.threads)?;
    let r = engine.residency();
    println!(
        "load_ms={:.3} graphs={} device_bytes={} pinned_buffers={}/{} mapped_bytes={} spin_us={} head_shards={} batch_capacity={} ctx={} fp32_kv_bytes={}",
        start.elapsed().as_secs_f64() * 1000.0,
        r.graphs,
        r.device_bytes,
        r.pinned_buffers,
        r.dma_buffers,
        r.mapped_bytes,
        r.spin_us,
        engine.head_shards(),
        if engine.head_batched() { r.batch_capacity } else { 0 },
        engine.context(),
        engine.kv_bytes()
    );
    let options = RunOptions {
        output: o.output.clone().expect("validated"),
        max_new: o.max_new as usize,
        temperature: o.temperature,
        trace: o.trace,
        continuation_only: o.continuation_only,
        fixed_length: o.fixed_length,
        prefill: o.prefill,
        reference: o.reference.clone(),
    };
    let mut rng = Mt19937_64::new(o.seed);
    for ids in &o.ids {
        let result = run_multimodal_prompt(engine, &options, ids, splices, &mut rng)?;
        let stem = ids.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        println!("done={stem} prompt_tokens={}", result.prompt_tokens);
    }
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    if args.len() == 2 && args[1] == "--help" {
        print!("{USAGE}");
        return Ok(());
    }
    let o = parse(args)?;
    let pack = o.pack.clone().expect("validated");
    if o.plan {
        let graphs = lfm3::graphs(&pack, o.graphs.as_ref().expect("validated"))?;
        let bytes = lfm3::resident_bytes(&graphs)?;
        println!("graphs={} device_bytes={bytes}", graphs.len());
        return Ok(());
    }
    let output = o.output.clone().expect("validated");
    std::fs::create_dir_all(&output).map_err(|e| Error::system(&output.display().to_string(), &e))?;
    let start = Instant::now();
    let context = o.context as usize;
    // Resolve precomputed embeddings and run any standalone vision/audio encoder before opening
    // the resident decoder session so encoder DRAM is freed first.
    let width = if o.lfm3 { lfm3::WIDTH } else { dense::Dimensions::load(&pack, context)?.width };
    let splices = o.media.resolve(width, o.submission, o.spin_us)?;
    if o.lfm3 {
        let graphs = o.graphs.clone().unwrap_or_default();
        let mut engine =
            lfm3::Lfm3::new(&pack, &graphs, o.fp32.as_deref(), context, o.submission, o.spin_us, o.batch, o.prefill)?;
        run_all(&mut engine, &o, &splices, start)
    } else {
        let graphs = o.graphs.clone().expect("validated");
        // --prefill-dir names the pXX folder; plain --prefill uses pXX graphs beside the decode ones.
        let prefill = match &o.prefill_dir {
            Some(dir) => Some(dir.as_path()),
            None => (o.prefill && dense::has_prefill(&graphs)).then_some(graphs.as_path()),
        };
        let mut engine =
            dense::Decoder::with_prefill(&pack, &graphs, prefill, context, o.submission, o.spin_us, o.batch)?;
        run_all(&mut engine, &o, &splices, start)
    }
}

fn main() -> ExitCode {
    if let Err(e) = dx_llm::build_info::check("dx_open_llm", false) {
        eprintln!("dx_open_llm: {e}");
        return ExitCode::from(2);
    }
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dx_open_llm: {e}");
            ExitCode::from(1)
        }
    }
}
