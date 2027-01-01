// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Greedy or sampled decoding, and teacher-forced logit traces, for DX-M1 LLM packs.

#[path = "../version.rs"]
mod version;

use dx_llm::driver::{
    Options as RunOptions, number, run_multimodal_prompt, write_path_info, write_run_info_with_paths,
};
use dx_llm::multimodal::{
    AudioPreset, AudioSpec, EmbedSpec, MediaInputs, Splice, VisionPreset, VisionSpec, parse_deepstack_arg,
    parse_splice_arg,
};
use dx_llm::sample::Mt19937_64;
use dx_llm::{
    DeviceOptions, Engine, Error, KvDtype, Numerics, Profiler, Result, Submission, dense, lfm3, moe, npu_attn, resident,
};
use std::collections::BTreeSet;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = concat!(
    env!("CARGO_BIN_NAME"),
    " --pack DIR --graphs DIR --output DIR --ids FILE [--ids FILE ...]
            [--resident-dir DIR | --hybrid | --npu-step-a [--step-a-dir DIR] | --npu-attn DIR [--npu-attn-group | --npu-attn-layer]]
            [--lfm3] [--fp32 FILE]
            [--plan] [--embed [--planes 1|2] [--pack-texts]] [--continuation-only]
            [--ctx N] [--max-new N] [--temperature T] [--seed N] [--trace] [--ref-topk DIR]
            [--ignore-eos] [--prefill] [--prefill-dir DIR] [--compat-3.0 | --fast-math]
            [--kv-dtype fp32|bf16|int8] [--async-reap] [--threads N]
            [--split|--v2|--fast] [--spin-us N] [--no-batch] [--batch-packed] [--verify-shared-weights]
            [--image-embeds FILE] [--image-token-id N]
            [--embeds FILE --splice-token ID | --splice ID:FILE] [--deepstack LAYER:FILE]
            [--vision-graph FILE --image FILE [--image-token ID] [--vision-preset NAME]]
            [--audio-graph FILE --audio FILE [--audio-token ID] [--audio-preset NAME]]
            [--profile TRACE.json] [--profile-summary] [--profile-json SUMMARY.json] [--profile-label LABEL] [--peak-bw-gbs GB/s]
"
);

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
    hybrid: bool,
    npu_step_a: bool,
    step_a_dir: Option<PathBuf>,
    resident_dir: Option<PathBuf>,
    npu_attn: Option<PathBuf>,
    npu_attn_group: bool,
    npu_attn_layer: bool,
    explicit_context: bool,
    plan: bool,
    embed: bool,
    planes: u8,
    pack_texts: bool,
    trace: bool,
    continuation_only: bool,
    fixed_length: bool,
    prefill: bool,
    numerics: Numerics,
    kv_dtype: KvDtype,
    async_reap: bool,
    threads: usize,
    reference: Option<PathBuf>,
    submission: Submission,
    spin_us: u32,
    batch: bool,
    batch_packed: bool,
    image_embeds: Option<PathBuf>,
    vis4: Option<PathBuf>,
    deepstack: Option<PathBuf>,
    image_token_id: Option<i64>,
    mrope_grid: Option<[usize; 3]>,
    mrope_section: [usize; 3],
    media: MediaInputs,
    profile_trace: Option<PathBuf>,
    profile_summary: bool,
    profile_json: Option<PathBuf>,
    profile_label: Option<String>,
    peak_bw_gbs: Option<f64>,
    verify_shared_weights: bool,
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
        hybrid: false,
        npu_step_a: false,
        step_a_dir: None,
        resident_dir: None,
        npu_attn: None,
        npu_attn_group: false,
        npu_attn_layer: false,
        explicit_context: false,
        plan: false,
        embed: false,
        planes: 1,
        pack_texts: false,
        trace: false,
        continuation_only: false,
        fixed_length: false,
        prefill: false,
        numerics: Numerics::Default,
        kv_dtype: KvDtype::Fp32,
        async_reap: dx_rt::DEFAULT_ASYNC_REAP,
        threads: 1,
        reference: None,
        submission: Submission::Automatic,
        spin_us: dx_rt_default_spin(),
        batch: true,
        batch_packed: false,
        image_embeds: None,
        vis4: None,
        deepstack: None,
        image_token_id: None,
        mrope_grid: None,
        mrope_section: [24, 20, 20],
        media: MediaInputs::default(),
        profile_trace: None,
        profile_summary: false,
        profile_json: None,
        profile_label: None,
        peak_bw_gbs: None,
        verify_shared_weights: std::env::var("DX_VERIFY_SHARED_WEIGHTS").as_deref() == Ok("1"),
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
            "--hybrid" => o.hybrid = true,
            "--npu-step-a" => o.npu_step_a = true,
            "--npu-attn-group" => o.npu_attn_group = true,
            "--npu-attn-layer" => o.npu_attn_layer = true,
            "--lfm3" => o.lfm3 = true,
            "--plan" => o.plan = true,
            "--embed" => o.embed = true,
            "--pack-texts" => o.pack_texts = true,
            "--trace" => o.trace = true,
            "--fixed-length" | "--ignore-eos" => o.fixed_length = true,
            "--prefill" => o.prefill = true,
            "--fast-math" if o.numerics == Numerics::Default => o.numerics = Numerics::Fast,
            "--compat-3.0" if o.numerics == Numerics::Default => o.numerics = Numerics::Compat30,
            "--async-reap" => o.async_reap = true,
            "--continuation-only" => o.continuation_only = true,
            "--fast" => o.submission = Submission::Fast,
            "--v2" => o.submission = Submission::Combined,
            "--no-batch" => o.batch = false,
            "--batch-packed" => o.batch_packed = true,
            "--verify-shared-weights" => o.verify_shared_weights = true,
            "--split" => o.submission = Submission::Split,
            "--profile-summary" => o.profile_summary = true,
            _ => {
                i += 1;
                let value = args.get(i).ok_or_else(|| Error::invalid(format!("missing value for {option}")))?;
                match option {
                    "--pack" => o.pack = Some(value.into()),
                    "--step-a-dir" => {
                        o.step_a_dir = Some(value.into());
                        o.npu_step_a = true;
                    }
                    "--resident-dir" => o.resident_dir = Some(value.into()),
                    "--npu-attn" => o.npu_attn = Some(value.into()),
                    "--graphs" => o.graphs = Some(value.into()),
                    "--prefill-dir" => {
                        o.prefill_dir = Some(value.into());
                        o.prefill = true;
                    }
                    "--fp32" => o.fp32 = Some(value.into()),
                    "--output" => o.output = Some(value.into()),
                    "--ids" => o.ids.push(value.into()),
                    "--ref-topk" => o.reference = Some(value.into()),
                    "--ctx" => {
                        o.context = i64::from(number::<i32>(value)?);
                        o.explicit_context = true;
                    }
                    "--max-new" => o.max_new = i64::from(number::<i32>(value)?),
                    "--temperature" => o.temperature = number::<f32>(value)?,
                    "--spin-us" => o.spin_us = number::<u32>(value)?,
                    "--seed" => o.seed = number::<u64>(value)?,
                    "--threads" => o.threads = number::<usize>(value)?,
                    "--planes" => o.planes = number::<u8>(value)?,
                    "--kv-dtype" => o.kv_dtype = KvDtype::parse(value)?,
                    "--image-embeds" => o.image_embeds = Some(value.into()),
                    "--vis4" => o.vis4 = Some(value.into()),
                    "--image-token-id" => o.image_token_id = Some(number::<i64>(value)?),
                    "--mrope-grid" => o.mrope_grid = Some(parse_triplet(value, option)?),
                    "--mrope-section" => o.mrope_section = parse_triplet(value, option)?,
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
                        if value.contains(':') {
                            let pair = parse_deepstack_arg(value)?;
                            let last = o
                                .media
                                .embeds
                                .last_mut()
                                .ok_or_else(|| Error::invalid("--deepstack must follow --embeds or --splice"))?;
                            last.deepstack.push(pair);
                        } else {
                            o.deepstack = Some(value.into());
                        }
                    }
                    "--vision-graph" => vision_graph = Some(value.into()),
                    "--image" => image_path = Some(value.into()),
                    "--image-token" => image_token = Some(i64::from(number::<i32>(value)?)),
                    "--vision-preset" => vision_preset = VisionPreset::parse(value)?,
                    "--audio-graph" => audio_graph = Some(value.into()),
                    "--audio" => audio_path = Some(value.into()),
                    "--audio-token" => audio_token = Some(i64::from(number::<i32>(value)?)),
                    "--audio-preset" => audio_preset = AudioPreset::parse(value)?,
                    "--profile" => o.profile_trace = Some(value.into()),
                    "--profile-json" => o.profile_json = Some(value.into()),
                    "--profile-label" => {
                        let label =
                            dx_profiler::sanitize_model_label(value).map_err(|e| Error::invalid(e.to_string()))?;
                        o.profile_label = Some(label);
                    }
                    "--peak-bw-gbs" => {
                        let v = number::<f64>(value)?;
                        if !v.is_finite() || v <= 0.0 {
                            return Err(Error::invalid("--peak-bw-gbs must be finite and positive"));
                        }
                        o.peak_bw_gbs = Some(v);
                    }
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
        o.media.vision =
            Some(VisionSpec { graph, image, token_id: image_token, preset: vision_preset, npu_step_a: false });
    }
    if audio_graph.is_some() != audio_path.is_some() {
        return Err(Error::invalid("--audio-graph and --audio must be provided together"));
    }
    if let (Some(graph), Some(audio)) = (audio_graph, audio_path) {
        o.media.audio = Some(AudioSpec { graph, audio, token_id: audio_token, preset: audio_preset });
    }
    if (o.hybrid && (o.resident_dir.is_some() || (o.plan && !o.batch_packed) || o.lfm3 || o.npu_step_a))
        || (o.lfm3 && o.resident_dir.is_some())
        || (o.batch_packed && (o.resident_dir.is_some() || o.npu_attn.is_some() || o.embed || o.npu_step_a))
        || (o.npu_attn.is_some() && (o.hybrid || o.lfm3 || o.resident_dir.is_some() || o.npu_step_a))
        || (o.npu_step_a && (o.resident_dir.is_some() || o.embed || o.prefill || o.prefill_dir.is_some() || o.fp32.is_some()))
        || ((o.npu_attn_group || o.npu_attn_layer) && o.npu_attn.is_none())
        || (o.npu_attn_group && o.npu_attn_layer)
    {
        return Err(Error::invalid("incompatible decoder selection"));
    }
    if o.plan {
        if o.context < 1
            || o.pack.is_none()
            || o.graphs.is_none()
            || o.fp32.is_some()
            || o.prefill_dir.is_some()
            || o.embed
        {
            return Err(Error::invalid(USAGE));
        }
        return Ok(o);
    }
    if !(1..=2).contains(&o.planes) || (o.planes == 2 && !o.embed) {
        return Err(Error::invalid("--planes takes 1 or 2, and 2 only with --embed"));
    }
    if o.pack_texts && !o.embed {
        return Err(Error::invalid("--pack-texts needs --embed"));
    }
    if o.embed
        && (o.lfm3
            || o.hybrid
            || o.resident_dir.is_some()
            || o.npu_attn.is_some()
            || o.fp32.is_some()
            || o.trace
            || o.reference.is_some()
            || o.prefill_dir.is_some()
            || o.image_embeds.is_some()
            || o.vis4.is_some()
            || o.deepstack.is_some()
            || o.mrope_grid.is_some()
            || !o.media.embeds.is_empty()
            || o.media.vision.is_some()
            || o.media.audio.is_some())
    {
        return Err(Error::invalid("--embed is only supported for dense batched-prefill graph packs"));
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

fn parse_triplet(value: &str, flag: &str) -> Result<[usize; 3]> {
    let parts: Vec<&str> = value.split(",").collect();
    if parts.len() != 3 {
        return Err(Error::invalid(format!("{flag} expects T,H,W")));
    }
    Ok([
        parts[0].parse().map_err(|_| Error::invalid(format!("bad {flag}")))?,
        parts[1].parse().map_err(|_| Error::invalid(format!("bad {flag}")))?,
        parts[2].parse().map_err(|_| Error::invalid(format!("bad {flag}")))?,
    ])
}

fn dx_rt_default_spin() -> u32 {
    dx_rt::DEFAULT_SPIN_US
}

fn read_f32_file(path: &std::path::Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| Error::system(&path.display().to_string(), &e))?;
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::invalid(format!("{} is not a multiple of 4 bytes", path.display())));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn prefill_invocation(o: &Options, splices: &[Splice]) -> dense::PrefillInvocation {
    use dense::PrefillInvocation;
    use std::io::BufRead;

    if !o.prefill {
        return PrefillInvocation::Serial("prefill_disabled");
    }
    if o.trace && !o.continuation_only {
        return PrefillInvocation::Serial("per_row_trace");
    }
    if !text_only(o) || !splices.is_empty() || o.kv_dtype != KvDtype::Fp32 {
        return PrefillInvocation::Serial("requires_text_fp32_kv");
    }
    if !dx_rt::PathSwitch::read("DX_PIPELINE_PREFILL").enabled(true) {
        return PrefillInvocation::Serial("switch_off");
    }
    let mut shortest = usize::MAX;
    let mut longest = 0;
    for ids in &o.ids {
        if !std::fs::metadata(ids).is_ok_and(|meta| meta.is_file()) {
            return PrefillInvocation::Serial("prompt_length_unknown");
        }
        let mut line = String::new();
        let read = std::fs::File::open(ids).and_then(|f| std::io::BufReader::new(f).read_line(&mut line));
        if read.is_err() {
            // The normal prompt reader still reports the input error in its usual format.
            return PrefillInvocation::Serial("prompt_unavailable");
        }
        let count = line.split_whitespace().count();
        shortest = shortest.min(count);
        longest = longest.max(count);
    }
    PrefillInvocation::Text { shortest, longest }
}

fn resolve_profile_label(o: &Options) -> String {
    o.profile_label.clone().unwrap_or_else(|| if o.lfm3 { "lfm3".into() } else { "dense".into() })
}

fn run_all(engine: &mut dyn Engine, o: &Options, splices: &[Splice], start: Instant) -> Result<()> {
    engine.set_async_reap(o.async_reap);
    engine.set_numerics(o.numerics);
    engine.set_threads(o.threads)?;
    engine.set_kv_dtype(o.kv_dtype)?;
    if let Some(ref vis4_path) = o.vis4 {
        let token_id = o.image_token_id.unwrap_or(151_655);
        let all = read_f32_file(vis4_path)?;
        if all.is_empty() || !all.len().is_multiple_of(4) {
            return Err(Error::invalid("--vis4 float count must be a positive multiple of 4"));
        }
        let chunk = all.len() / 4;
        engine.set_vision_embeds(token_id, all[..chunk].to_vec())?;
        engine.set_deepstack(vec![
            all[chunk..2 * chunk].to_vec(),
            all[2 * chunk..3 * chunk].to_vec(),
            all[3 * chunk..4 * chunk].to_vec(),
        ])?;
    } else if let Some(ref embeds_path) = o.image_embeds {
        let token_id = match o.image_token_id {
            Some(id) => id,
            None if o.lfm3 => 125_030,
            None => return Err(Error::invalid("--image-embeds requires --image-token-id for dense decoders")),
        };
        let embeds = read_f32_file(embeds_path)?;
        engine.set_vision_embeds(token_id, embeds)?;
    }
    if let Some(ref ds_path) = o.deepstack {
        let all = read_f32_file(ds_path)?;
        if all.is_empty() || !all.len().is_multiple_of(3) {
            return Err(Error::invalid("--deepstack float count must be a positive multiple of 3"));
        }
        let chunk = all.len() / 3;
        engine.set_deepstack(vec![
            all[..chunk].to_vec(),
            all[chunk..2 * chunk].to_vec(),
            all[2 * chunk..3 * chunk].to_vec(),
        ])?;
    }
    if let Some(grid) = o.mrope_grid {
        engine.set_mrope(grid, o.mrope_section)?;
    }
    let profiling = o.profile_trace.is_some() || o.profile_summary || o.profile_json.is_some();
    let profiler = if profiling {
        let model_label = resolve_profile_label(o);
        let p = Arc::new(Profiler::new(model_label));
        p.set_peak_bw_gbs(o.peak_bw_gbs);
        engine.set_profiler(Some(Arc::clone(&p)));
        Some(p)
    } else {
        engine.set_profiler(None);
        None
    };
    let r = engine.residency();
    let load = if dx_rt::SIMULATED { "sim_load_ms" } else { "load_ms" };
    println!(
        "{load}={:.3} graphs={} device_bytes={} pinned_buffers={}/{} mapped_bytes={} spin_us={} head_shards={} batch_capacity={} ctx={} fp32_kv_bytes={}",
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
    if o.verify_shared_weights {
        engine.post_load_weight_report()?.check("post_load")?;
    }
    let options = RunOptions {
        output: o.output.clone().expect("validated"),
        max_new: o.max_new as usize,
        temperature: o.temperature,
        trace: o.trace,
        continuation_only: o.continuation_only,
        fixed_length: o.fixed_length,
        prefill: o.prefill,
        reference: o.reference.clone(),
        profiler: profiler.clone(),
    };
    let packing =
        engine.packed_group_path().unwrap_or_else(|| dx_llm::paths::inactive_packed_groups("resident_decoder"));
    let mut paths = vec![packing];
    paths.extend(engine.prefill_pipeline_path());
    write_run_info_with_paths(&options.output, env!("CARGO_BIN_NAME"), o.numerics, o.kv_dtype, o.prefill, &paths)?;
    let mut rng = Mt19937_64::new(o.seed);
    for ids in &o.ids {
        let result = run_multimodal_prompt(engine, &options, ids, splices, &mut rng)?;
        if o.verify_shared_weights && engine.residency().mapped_bytes == 0 {
            engine.verify_shared_weights()?.check("post_run")?;
        }
        let stem = ids.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        println!("done={stem} prompt_tokens={}", result.prompt_tokens);
    }
    if let Some(p) = profiler {
        if let Some(path) = &o.profile_trace {
            p.write_perfetto_json(path).map_err(|e| Error::runtime(e.to_string()))?;
        }
        if let Some(path) = &o.profile_json {
            p.write_summary_json(path).map_err(|e| Error::runtime(e.to_string()))?;
        }
        if o.profile_summary {
            print!("{}", p.analyze().format_table());
        }
    }
    if o.verify_shared_weights {
        engine.close_and_verify_shared_weights()?.check("exit")?;
    }
    Ok(())
}

fn text_only(o: &Options) -> bool {
    o.media.is_empty()
        && o.image_embeds.is_none()
        && o.vis4.is_none()
        && o.deepstack.is_none()
        && o.mrope_grid.is_none()
}

fn resident_options(o: &Options) -> Result<()> {
    if !text_only(o)
        || !o.temperature.is_finite()
        || o.temperature < 0.
        || o.max_new < 1
        || ((o.trace || o.reference.is_some()) && o.temperature != 0.)
        || o.prefill
        || o.numerics != Numerics::Default
        || o.kv_dtype != KvDtype::Fp32
        || o.async_reap
        || matches!(o.submission, Submission::Combined | Submission::Split)
        || o.profile_trace.is_some()
        || o.profile_summary
        || o.profile_json.is_some()
        || o.verify_shared_weights
    {
        return Err(Error::invalid(
            "resident decode requires serial text, FP32 KV and synchronous ABI 3 without logit reads or profiling; traces are greedy and record device IDs. Use --hybrid for comparison",
        ));
    }
    Ok(())
}

/// Without `--resident-dir` or `--hybrid`, a Qwen3-1.7B or -4B text run selects resident
/// decode only when the graph folder holds a compiled `resident/` companion. Packs and
/// scripts without one keep the hybrid decoder.
fn default_resident(o: &Options) -> Result<bool> {
    let companion = o.graphs.as_ref().is_some_and(|g| g.join("resident").join("resident.txt").is_file());
    if !companion || !text_only(o) {
        return Ok(false);
    }
    let d = dense::Dimensions::load(o.pack.as_ref().expect("validated"), 1)?;
    Ok(matches!(
        (d.layers, d.width, d.ffn, d.heads, d.kv_heads, d.head_dim, d.vocab, d.qk_norm),
        (28, 2048, 6144, 16, 8, 128, 151936, true) | (36, 2560, 9728, 32, 8, 128, 151936, true)
    ))
}

fn run_resident(o: &Options, start: Instant) -> Result<()> {
    resident_options(o)?;
    let graphs = o.graphs.as_ref().expect("validated");
    let aux = o.resident_dir.clone().unwrap_or_else(|| graphs.join("resident"));
    if !aux.join("resident.txt").is_file() {
        return Err(Error::invalid(
            "missing resident graphs. Run dxcc resident --pack PACK --context 256 -o GRAPHS/resident or select --hybrid for comparison",
        ));
    }
    let context = if o.explicit_context { o.context as usize } else { resident::capacity(&aux)? };
    let sampling = (o.temperature > 0.).then(|| resident::Sampling {
        temperature: o.temperature,
        seed: o.seed,
        draws: (o.max_new as usize).saturating_mul(o.ids.len().max(1)),
    });
    let plan = resident::Plan::with_sampling(o.pack.as_ref().expect("validated"), graphs, &aux, context, sampling)?;
    if let Some(s) = sampling {
        println!("sampler=gumbel-max draws={} seed={} temperature={}", s.draws, s.seed, s.temperature);
    }
    println!(
        "resident=1 ctx={context} calls={} commands={} device_bytes={} fp32_kv_bytes={} activation_h2d=0 result_d2h=4",
        plan.calls, plan.commands, plan.device_bytes, plan.kv_bytes
    );
    if o.plan {
        return Ok(());
    }
    let output = o.output.as_ref().expect("validated");
    std::fs::create_dir_all(output).map_err(|e| Error::system(&output.display().to_string(), &e))?;
    let mut engine = plan.load(o.spin_us)?;
    run_all(&mut engine, o, &[], start)
}

/// Host-light decode keeps the hybrid decoder's host ops and NPU
/// projections and moves only attention over the KV cache to the NPU.
fn npu_attn_options(o: &Options) -> Result<()> {
    if !text_only(o)
        || o.prefill
        || o.prefill_dir.is_some()
        || o.fp32.is_some()
        || o.kv_dtype != KvDtype::Fp32
        || o.async_reap
        || matches!(o.submission, Submission::Combined | Submission::Split)
        || o.verify_shared_weights
    {
        return Err(Error::invalid(
            "NPU attention requires text decode with FP32 KV and synchronous execution ABI 3, without prefill graphs",
        ));
    }
    Ok(())
}

fn run_step_a(o: &Options, start: Instant) -> Result<()> {
    if !text_only(o)
        || o.async_reap
        || matches!(o.submission, Submission::Combined | Submission::Split)
        || o.verify_shared_weights
    {
        return Err(Error::invalid(
            "--npu-step-a requires text decode with synchronous execution ABI 3, without prefill graphs",
        ));
    }
    let (pack, graphs) = (o.pack.as_ref().expect("validated"), o.graphs.as_ref().expect("validated"));
    let context = o.context as usize;
    let need_logits = o.trace || o.reference.is_some() || o.temperature > 0.0;
    let plan = dense::Decoder::plan_step_a_with_logits(pack, graphs, context, o.submission, need_logits)?;
    let mode = match plan.mode {
        dense::StepAMode::Mega => "mega",
        dense::StepAMode::Layers => "layers",
    };
    println!(
        "step_a=1 mode={mode} ctx={context} graphs={} embed_stride={} embed_table_bytes={} arena_bytes={} stage_scale={} head_norm={} argmax_reduce={} logits_head={} device_bytes={}",
        plan.graphs,
        plan.embed_stride,
        plan.embed_table_bytes,
        plan.arena_bytes,
        usize::from(plan.has_stage_scale),
        usize::from(plan.has_head_norm),
        usize::from(plan.has_argmax_reduce),
        usize::from(plan.has_logits_head),
        plan.device_bytes
    );
    if o.plan {
        return Ok(());
    }
    let output = o.output.as_ref().expect("validated");
    std::fs::create_dir_all(output).map_err(|e| Error::system(&output.display().to_string(), &e))?;
    let device =
        DeviceOptions { submission: o.submission, spin_us: o.spin_us, verify_shared_weights: o.verify_shared_weights };
    let mut engine = dense::Decoder::with_step_a_with_logits(pack, graphs, context, o.batch, device, need_logits)?;
    run_all(&mut engine, o, &[], start)
}

fn run_lfm3_step_a(o: &Options, start: Instant) -> Result<()> {
    if matches!(o.submission, Submission::Combined | Submission::Split) {
        return Err(Error::invalid("--lfm3 --npu-step-a requires execution ABI 3 (--fast or automatic)"));
    }
    let (pack, graphs) = (o.pack.as_ref().expect("validated"), o.graphs.as_ref().expect("validated"));
    let step_a_dir = o.step_a_dir.clone().unwrap_or_else(|| graphs.join("step_a"));
    let context = o.context as usize;
    let (graph_count, device_bytes, arena_bytes) = lfm3::plan_step_a(pack, graphs, &step_a_dir, o.submission)?;
    println!(
        "step_a=1 kind=lfm3 ctx={context} graphs={graph_count} arena_bytes={arena_bytes} device_bytes={device_bytes}"
    );
    if o.plan {
        return Ok(());
    }
    let output = o.output.as_ref().expect("validated");
    std::fs::create_dir_all(output).map_err(|e| Error::system(&output.display().to_string(), &e))?;
    let splices = o.media.resolve(lfm3::WIDTH, o.submission, o.spin_us)?;
    let device =
        DeviceOptions { submission: o.submission, spin_us: o.spin_us, verify_shared_weights: o.verify_shared_weights };
    let mut engine = lfm3::Lfm3::with_step_a(pack, graphs, &step_a_dir, context, o.batch, device)?;
    run_all(&mut engine, o, &splices, start)
}

fn run_npu_attn(o: &Options, start: Instant) -> Result<()> {
    npu_attn_options(o)?;
    let (pack, graphs) = (o.pack.as_ref().expect("validated"), o.graphs.as_ref().expect("validated"));
    let aux = o.npu_attn.as_ref().expect("selected");
    let context = if o.explicit_context { o.context as usize } else { npu_attn::capacity(aux)? };
    let mode = match (o.npu_attn_group, o.npu_attn_layer) {
        (true, _) => npu_attn::Attn::Group,
        (_, true) => npu_attn::Attn::Layer,
        _ => npu_attn::Attn::Head,
    };
    let plan = dense::Decoder::plan_npu_attention(pack, graphs, aux, context, mode)?;
    println!(
        "npu_attn=1 ctx={context} capacity={} group={} graphs={} projection_graphs={} attention_calls={} arena_bytes={} fp32_kv_bytes={} device_bytes={}",
        plan.capacity,
        plan.group,
        plan.graphs,
        plan.projection_graphs,
        plan.attention_calls,
        plan.arena_bytes,
        plan.kv_bytes,
        plan.device_bytes
    );
    if o.plan {
        return Ok(());
    }
    let output = o.output.as_ref().expect("validated");
    std::fs::create_dir_all(output).map_err(|e| Error::system(&output.display().to_string(), &e))?;
    let device =
        DeviceOptions { submission: o.submission, spin_us: o.spin_us, verify_shared_weights: o.verify_shared_weights };
    let mut engine = dense::Decoder::with_npu_attention(pack, graphs, aux, context, device, mode)?;
    run_all(&mut engine, o, &[], start)
}

/// `--embed --pack-texts`: texts share prefill frames; one longer than a frame runs alone. Writes the
/// same `<stem>.embed.f32` vectors and one `frames.csv` row per frame.
fn embed_packed(engine: &mut dense::Decoder, o: &Options, output: &std::path::Path) -> Result<()> {
    use dx_llm::Timing;
    let mut texts = Vec::with_capacity(o.ids.len());
    for ids in &o.ids {
        let text = std::fs::read_to_string(ids).map_err(|e| Error::system(&ids.display().to_string(), &e))?;
        let tokens = dx_llm::driver::token_ids(text.lines().find(|l| !l.trim().is_empty()).unwrap_or(""))?;
        if tokens.is_empty() || tokens.len() > engine.context() {
            return Err(Error::range("invalid embedding token count"));
        }
        texts.push(tokens);
    }
    let rows = engine.prefill_rows();
    let lens: Vec<usize> = texts.iter().map(Vec::len).collect();
    let mut frames = dense::pack_frames(&lens, rows);
    frames.extend((0..texts.len()).filter(|&t| lens[t] > rows).map(|t| vec![t]));
    let sim = dx_rt::SIMULATED;
    let wall = if sim { "sim_wall_ms" } else { "wall_ms" };
    let mut csv = String::from(if sim {
        "frame,texts,tokens,sim_wall_ms,npu_est_ms,sim_runtime_ms,host_ms\n"
    } else {
        "frame,texts,tokens,wall_ms,npu_fw_ms,npu_rt_ms,host_ms\n"
    });
    let mut total = 0.0;
    for (i, frame) in frames.iter().enumerate() {
        let parts: Vec<&[i64]> = frame.iter().map(|&t| texts[t].as_slice()).collect();
        let tokens: usize = parts.iter().map(|p| p.len()).sum();
        let mut timing = Timing::default();
        let t0 = Instant::now();
        let vectors = if tokens > rows {
            vec![engine.embed(parts[0], &mut timing)?]
        } else {
            engine.embed_frame(&parts, &mut timing)?
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        total += wall_ms;
        if o.verify_shared_weights && engine.residency().mapped_bytes == 0 {
            engine.verify_shared_weights()?.check("post_run")?;
        }
        for (&t, v) in frame.iter().zip(&vectors) {
            let stem = o.ids[t].file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let path = output.join(format!("{stem}.embed.f32"));
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(&path, &bytes).map_err(|e| Error::system(&path.display().to_string(), &e))?;
        }
        let host_ms = (wall_ms - timing.runtime).max(0.0);
        csv += &format!(
            "{i},{},{tokens},{wall_ms:.3},{:.3},{:.3},{host_ms:.3}\n",
            frame.len(),
            timing.device,
            timing.runtime
        );
        println!("frame={i} texts={} tokens={tokens} {wall}={wall_ms:.3}", frame.len());
    }
    let path = output.join("frames.csv");
    std::fs::write(&path, csv).map_err(|e| Error::system(&path.display().to_string(), &e))?;
    println!("packed texts={} frames={} {wall}={total:.3}", texts.len(), frames.len());
    Ok(())
}

fn run_embed(engine: &mut dense::Decoder, o: &Options, start: Instant) -> Result<()> {
    use dx_llm::Timing;
    engine.set_async_reap(o.async_reap);
    engine.set_numerics(o.numerics);
    engine.set_threads(o.threads)?;
    engine.set_kv_dtype(o.kv_dtype)?;
    engine.set_activation_planes(o.planes)?;
    let profiling = o.profile_trace.is_some() || o.profile_summary || o.profile_json.is_some();
    let profiler = if profiling {
        let model_label = resolve_profile_label(o);
        let p = Arc::new(Profiler::new(model_label));
        p.set_peak_bw_gbs(o.peak_bw_gbs);
        engine.set_profiler(Some(Arc::clone(&p)));
        Some(p)
    } else {
        engine.set_profiler(None);
        None
    };
    let r = engine.residency();
    let sim = dx_rt::SIMULATED;
    let load = if sim { "sim_load_ms" } else { "load_ms" };
    println!(
        "{load}={:.3} graphs={} device_bytes={} pinned_buffers={}/{} mapped_bytes={} spin_us={} prefill_rows={} ctx={} embed_dim={}",
        start.elapsed().as_secs_f64() * 1000.0,
        r.graphs,
        r.device_bytes,
        r.pinned_buffers,
        r.dma_buffers,
        r.mapped_bytes,
        r.spin_us,
        engine.prefill_rows(),
        engine.context(),
        engine.width()
    );
    if o.verify_shared_weights {
        engine.post_load_weight_report()?.check("post_load")?;
    }
    let output = o.output.clone().expect("validated");
    write_path_info(Some(&output), env!("CARGO_BIN_NAME"), if sim { "simulated" } else { "card" }, &[])?;
    if o.pack_texts {
        embed_packed(engine, o, &output)?;
    }
    for ids in o.ids.iter().filter(|_| !o.pack_texts) {
        let text = std::fs::read_to_string(ids).map_err(|e| Error::system(&ids.display().to_string(), &e))?;
        let first_line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
        let tokens = dx_llm::driver::token_ids(first_line)?;
        let t0 = Instant::now();
        let mut timing = Timing::default();
        let vec = engine.embed(&tokens, &mut timing)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if o.verify_shared_weights && engine.residency().mapped_bytes == 0 {
            engine.verify_shared_weights()?.check("post_run")?;
        }
        let stem = ids.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let emb_path = output.join(format!("{stem}.embed.f32"));
        let bytes: Vec<u8> = vec.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&emb_path, &bytes).map_err(|e| Error::system(&emb_path.display().to_string(), &e))?;
        let host_ms = (wall_ms - timing.runtime).max(0.0);
        let csv_path = output.join(format!("{stem}.csv"));
        let count = tokens.len();
        let rate = (!sim).then_some(if wall_ms > 0.0 { count as f64 / (wall_ms / 1000.0) } else { 0.0 });
        let csv = if let Some(tok_per_s) = rate {
            format!(
                "prompt,tokens,wall_ms,npu_fw_ms,npu_rt_ms,host_ms,tok_per_s\n{stem},{count},{wall_ms:.3},{:.3},{:.3},{host_ms:.3},{tok_per_s:.2}\n",
                timing.device, timing.runtime,
            )
        } else {
            format!(
                "prompt,tokens,sim_wall_ms,npu_est_ms,sim_runtime_ms,host_ms\n{stem},{count},{wall_ms:.3},{:.3},{:.3},{host_ms:.3}\n",
                timing.device, timing.runtime,
            )
        };
        std::fs::write(&csv_path, csv).map_err(|e| Error::system(&csv_path.display().to_string(), &e))?;
        if let Some(tok_per_s) = rate {
            println!("done={stem} prompt_tokens={count} wall_ms={wall_ms:.3} tok_per_s={tok_per_s:.2}");
        } else {
            println!("done={stem} prompt_tokens={count} sim_wall_ms={wall_ms:.3}");
        }
    }
    if let Some(p) = profiler {
        if let Some(path) = &o.profile_trace {
            p.write_perfetto_json(path).map_err(|e| Error::runtime(e.to_string()))?;
        }
        if let Some(path) = &o.profile_json {
            p.write_summary_json(path).map_err(|e| Error::runtime(e.to_string()))?;
        }
        if o.profile_summary {
            print!("{}", p.analyze().format_table());
        }
    }
    if o.verify_shared_weights {
        engine.close_and_verify_shared_weights()?.check("exit")?;
    }
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    if args.len() == 2 && args[1] == "--help" {
        print!("{USAGE}");
        return Ok(());
    }
    // dx_open_llm --arena-probe DIR [--spin-us N]: device probe of arena calls, then exit.
    if args.len() >= 3 && args[1] == "--arena-probe" {
        let spin = match &args[3..] {
            [] => dx_rt_default_spin(),
            [flag, n] if flag == "--spin-us" => number::<u32>(n)?,
            _ => return Err(Error::invalid("dx_open_llm --arena-probe DIR [--spin-us N]")),
        };
        let report = npu_attn::probe::run(std::path::Path::new(&args[2]), spin)?;
        for line in &report.lines {
            println!("{line}");
        }
        println!("{}", if report.pass { "PROBE_PASS" } else { "PROBE_DIFF" });
        return Ok(());
    }
    // dx_open_llm --expert-probe|--slot-probe DIR [--spin-us N] [--dump FILE] [--replay FILE]: rebound
    // expert calls, or slot calls from a command list stored in the arena, then exit.
    if args.len() >= 3 && (args[1] == "--expert-probe" || args[1] == "--slot-probe") {
        let usage = format!("dx_open_llm {} DIR [--spin-us N] [--dump FILE] [--replay FILE]", args[1]);
        let (mut spin, mut dump, mut replay) = (dx_rt_default_spin(), None, None);
        let mut rest = args[3..].iter();
        while let Some(flag) = rest.next() {
            let value = rest.next().ok_or_else(|| Error::invalid(usage.clone()))?;
            match flag.as_str() {
                "--spin-us" => spin = number::<u32>(value)?,
                "--dump" => dump = Some(PathBuf::from(value)),
                "--replay" => replay = Some(PathBuf::from(value)),
                _ => return Err(Error::invalid(usage)),
            }
        }
        let (dir, dump, replay) = (std::path::Path::new(&args[2]), dump.as_deref(), replay.as_deref());
        let mut emit = |line: String| println!("{line}");
        if args[1] == "--slot-probe" {
            let (spec, r) = moe::slots::run(dir, spin, dump, replay, &mut emit)?;
            let mode = if matches!(spec.mode, moe::slots::Mode::Stale { .. }) { "stale" } else { "wide" };
            let verdict = if r.pass { "SLOT_PROBE_PASS" } else { "SLOT_PROBE_DIFF" };
            println!("{verdict} mode={mode} calls={} diff={} stale={}", r.calls, r.diffs, r.stale);
            return Ok(());
        }
        let report = moe::probe::run(dir, spin, dump, replay, &mut emit)?;
        if report.pass {
            println!("EXPERT_PROBE_PASS calls={}", report.calls);
        } else {
            println!("EXPERT_PROBE_DIFF calls={} diff={}", report.calls, report.diffs);
        }
        return Ok(());
    }
    if args.len() >= 3 && args[1] == "--ling3-host" {
        return run_ling3_host(&args[2..]);
    }
    if args.len() >= 3 && args[1] == "--ling3" {
        return run_ling3(&args[2..]);
    }
    if args.len() == 3 && args[1] == "--ling3-plan" {
        return ling3_plan(Path::new(&args[2])).map(|_| ());
    }
    if args.len() >= 3 && args[1] == "--ling3-sim" {
        return run_ling3_sim(&args[2..]);
    }
    let o = parse(args)?;
    if dx_rt::SIMULATED && (o.profile_trace.is_some() || o.profile_summary || o.profile_json.is_some()) {
        return Err(Error::invalid("hardware profiling requires a DX-M1 card"));
    }
    if o.embed {
        let graphs = o.graphs.as_deref().expect("validated");
        // Reject before selecting the default resident decoder, which bypasses the embed loader.
        for entry in graphs.read_dir().into_iter().flatten().flatten() {
            let name = entry.file_name();
            let Some((stem, shard)) = name.to_str().and_then(|s| s.strip_suffix(".dxnn")?.rsplit_once("_s")) else {
                continue;
            };
            let Some((layer, _)) = stem.strip_prefix('p').and_then(|s| s.split_once('_')) else {
                continue;
            };
            if layer.len() >= 2
                && layer.bytes().all(|b| b.is_ascii_digit())
                && !shard.is_empty()
                && shard.bytes().all(|b| b.is_ascii_digit())
                && entry.path().is_file()
            {
                return Err(Error::invalid(format!(
                    "--embed does not support split prefill graph {}",
                    entry.path().display()
                )));
            }
        }
    }
    let pack = o.pack.clone().expect("validated");
    let start = Instant::now();
    if o.npu_attn.is_some() {
        return run_npu_attn(&o, start);
    }
    if o.npu_step_a {
        if o.lfm3 {
            return run_lfm3_step_a(&o, start);
        }
        return run_step_a(&o, start);
    }
    if !o.lfm3
        && !o.hybrid
        && !o.batch_packed
        && !o.embed
        && (o.plan || o.resident_dir.is_some() || default_resident(&o)?)
    {
        return run_resident(&o, start);
    }
    if o.plan {
        let paths = o.graphs.as_ref().expect("validated");
        let (graphs, bytes) = if o.lfm3 {
            lfm3::plan(&pack, paths, o.prefill, o.submission)?
        } else {
            dense::Decoder::plan_decode(&pack, paths, o.context as usize, o.submission)?
        };
        println!("graphs={graphs} device_bytes={bytes}");
        return Ok(());
    }
    let output = o.output.clone().expect("validated");
    std::fs::create_dir_all(&output).map_err(|e| Error::system(&output.display().to_string(), &e))?;
    let context = o.context as usize;
    // Resolve precomputed embeddings and run any standalone vision/audio encoder before opening
    // the resident decoder session so encoder DRAM is freed first.
    let width = if o.lfm3 { lfm3::WIDTH } else { dense::Dimensions::load(&pack, context)?.width };
    let splices = o.media.resolve(width, o.submission, o.spin_us)?;
    let device =
        DeviceOptions { submission: o.submission, spin_us: o.spin_us, verify_shared_weights: o.verify_shared_weights };
    if o.lfm3 {
        let graphs = o.graphs.clone().unwrap_or_default();
        let mut engine =
            lfm3::Lfm3::with_options(&pack, &graphs, o.fp32.as_deref(), context, o.batch, o.prefill, device)?;
        run_all(&mut engine, &o, &splices, start)
    } else if o.embed {
        let graphs = o.graphs.clone().expect("validated");
        let mut engine = dense::Decoder::open_embed_with_planes(&pack, &graphs, context, o.planes, device)?;
        run_embed(&mut engine, &o, start)
    } else {
        let graphs = o.graphs.clone().expect("validated");
        // --prefill-dir names the pXX folder; plain --prefill uses pXX graphs beside the decode ones.
        let prefill = match &o.prefill_dir {
            Some(dir) => Some(dir.as_path()),
            None => (o.prefill && dense::has_prefill(&graphs)).then_some(graphs.as_path()),
        };
        let invocation = prefill_invocation(&o, &splices);
        let mut engine =
            dense::Decoder::with_prefill_invocation(&pack, &graphs, prefill, context, o.batch, device, invocation)?;
        run_all(&mut engine, &o, &splices, start)
    }
}

const LING3_USAGE: &str =
    "dx_open_llm --ling3-host CKPT --ids FILE [--ids FILE ...] [--max-new N] [--threads N] [--ctx N] [--layers N] [--ignore-eos]
dx_open_llm --ling3-sim PACK --ids FILE [--ids FILE ...] [--steps N | --score-logits FILE] [--sim DXCC_SIM] [--threads N] [--trace DIR] [--ctx N] [--host-route]
dx_open_llm --ling3 PACK --ids FILE [--ids FILE ...] [--steps N | --score-logits FILE] [--threads N] [--trace DIR] [--ctx N] [--verify-tables] [--batch] [--batch-packed] [--batch-tails] [--host-route] [--profile] [--ignore-eos]
    --score-logits FILE: one prompt, little-endian FP32 vocabulary rows for each observed next token
dx_open_llm --ling3-plan PACK";

/// Options of `--ling3-host`, `--ling3-sim` and `--ling3`.
struct Ling3Options {
    ids: Vec<PathBuf>,
    max_new: usize,
    threads: usize,
    context: usize,
    sim: PathBuf,
    trace: Option<PathBuf>,
    score_logits: Option<PathBuf>,
    /// Run only the model's first layers (`--ling3-host`).
    layers: Option<usize>,
    /// Keep decoding past the end-of-text token, for timing.
    ignore_eos: bool,
    /// Force host-side MoE routing and combining even when the pack has NPU router/combine graphs.
    host_route: bool,
}

fn ling3_options(args: &[String], sim: bool) -> Result<Ling3Options> {
    let mut o = Ling3Options {
        ids: Vec::new(),
        max_new: 16,
        threads: 1,
        context: 2048,
        sim: std::env::var_os("DXCC_SIM").map_or_else(|| "dxcc-sim".into(), PathBuf::from),
        trace: None,
        score_logits: None,
        layers: None,
        ignore_eos: false,
        host_route: false,
    };
    let mut rest = args.iter();
    let mut explicit_steps = false;
    while let Some(flag) = rest.next() {
        if flag == "--ignore-eos" {
            o.ignore_eos = true;
            continue;
        }
        if flag == "--host-route" && sim {
            o.host_route = true;
            continue;
        }
        let value = rest.next().ok_or_else(|| Error::invalid(LING3_USAGE))?;
        match (flag.as_str(), sim) {
            ("--ids", _) => o.ids.push(PathBuf::from(value)),
            ("--max-new", false) | ("--steps", true) => {
                explicit_steps = true;
                o.max_new = number::<usize>(value)?;
            }
            ("--threads", _) => o.threads = number::<usize>(value)?,
            ("--ctx", _) => o.context = number::<usize>(value)?,
            ("--sim", true) => o.sim = PathBuf::from(value),
            ("--trace", true) => o.trace = Some(PathBuf::from(value)),
            ("--score-logits", true) => o.score_logits = Some(PathBuf::from(value)),
            ("--layers", false) => o.layers = Some(number::<usize>(value)?),
            _ => return Err(Error::invalid(LING3_USAGE)),
        }
    }
    if o.ids.is_empty() {
        return Err(Error::invalid(LING3_USAGE));
    }
    if o.score_logits.is_some() && (o.ids.len() != 1 || explicit_steps || o.ignore_eos) {
        return Err(Error::invalid("--score-logits requires one --ids file and no generation options"));
    }
    Ok(o)
}

fn check_ling3_context(path: &Path, prompt_len: usize, max_new: usize, context: usize) -> Result<()> {
    if prompt_len.checked_add(max_new).is_none_or(|n| n > context) {
        return Err(Error::invalid(format!("{}: prompt and new tokens exceed --ctx {}", path.display(), context)));
    }
    Ok(())
}

/// Greedy tokens and timing for each prompt file.
fn ling3_prompts(
    tag: &str,
    runner: &mut dx_llm::ling3::runner::Runner,
    npu: &mut dyn dx_llm::ling3::runner::Ling3Npu,
    o: &Ling3Options,
) -> Result<()> {
    let eos = runner.config().eos_token_id.filter(|_| !o.ignore_eos);
    for path in &o.ids {
        let text = std::fs::read_to_string(path).map_err(|e| Error::system(&path.display().to_string(), &e))?;
        let prompt: Vec<u32> = dx_llm::driver::token_ids(text.lines().next().unwrap_or(""))?
            .into_iter()
            .map(|t| u32::try_from(t).map_err(|_| Error::invalid(format!("token {t}"))))
            .collect::<Result<_>>()?;
        if let Some(output) = &o.score_logits {
            if prompt.len() < 2 || prompt.iter().any(|&id| id as usize >= runner.config().vocab_size) {
                return Err(Error::invalid(format!("{}: scoring needs at least two valid token IDs", path.display())));
            }
            check_ling3_context(path, prompt.len() - 1, 0, o.context)?;
            runner.reset();
            let output_error = |e| Error::system(&output.display().to_string(), &e);
            let file = std::fs::File::create_new(output).map_err(output_error)?;
            let mut writer = BufWriter::new(file);
            let mut row = vec![0; runner.config().vocab_size * 4];
            for &id in &prompt[..prompt.len() - 1] {
                let logits = runner.step(npu, id)?;
                for (bytes, logit) in row.chunks_exact_mut(4).zip(logits) {
                    bytes.copy_from_slice(&logit.to_le_bytes());
                }
                writer.write_all(&row).map_err(output_error)?;
            }
            writer.flush().map_err(output_error)?;
            eprintln!("{tag}: scored {} rows", prompt.len() - 1);
            return Ok(());
        }
        check_ling3_context(path, prompt.len(), o.max_new, o.context)?;
        runner.reset();
        // The first token ends the prompt; the ones after it are decode steps.
        let (mut first, mut npu_ms) = (None, 0.0);
        let t = Instant::now();
        let out = runner.generate(npu, &prompt, o.max_new, eos, |_, s| match first {
            None => first = Some(t.elapsed().as_secs_f64() * 1000.0),
            Some(_) => npu_ms += s.npu,
        })?;
        let wall = t.elapsed().as_secs_f64() * 1000.0;
        let ttft = first.unwrap_or(wall);
        let n = out.len().saturating_sub(1).max(1) as f64;
        let line: Vec<String> = out.iter().map(u32::to_string).collect();
        println!("{}: {}", path.display(), line.join(" "));
        if tag == "ling3" && dx_rt::SIMULATED {
            continue;
        }
        eprintln!(
            "{tag}: {} prompt tokens, {} generated, TTFT {ttft:.1} ms, {:.2} ms/token decode ({:.2} in NPU calls), \
             {wall:.0} ms wall",
            prompt.len(),
            out.len(),
            (wall - ttft) / n,
            npu_ms / n,
        );
    }
    Ok(())
}

/// Ling-3.0 on the host CPU from a safetensors checkpoint.
fn run_ling3_host(args: &[String]) -> Result<()> {
    let ckpt = PathBuf::from(&args[0]);
    let o = ling3_options(&args[1..], false)?;
    let start = Instant::now();
    let (cfg, weights, mut npu) = dx_llm::ling3::host::load_layers(&ckpt, o.threads, o.layers)?;
    let mut runner = dx_llm::ling3::runner::Runner::new(cfg, weights, o.context, o.threads)?;
    eprintln!("ling3-host: loaded {} in {:.1} s", ckpt.display(), start.elapsed().as_secs_f64());
    write_path_info(None, env!("CARGO_BIN_NAME"), "host", &[])?;
    ling3_prompts("ling3-host", &mut runner, &mut npu, &o)
}

/// Print the device memory a Ling-3.0 pack needs, without opening a device; returns its manifest path.
fn ling3_plan(pack: &Path) -> Result<PathBuf> {
    let path = if pack.is_dir() { pack.join("ling3.json") } else { pack.to_path_buf() };
    let m = dx_llm::ling3::device::Manifest::load(&path)?.without_slots();
    let (graphs, arena) = dx_llm::ling3::device::memory(&m)?;
    println!(
        "ling3-plan: graphs={} graph_bytes={graphs} arena_bytes={arena} total_bytes={}",
        m.graphs().len(),
        graphs + arena
    );
    Ok(path)
}

/// Ling-3.0 from a pack on the device, routed experts as rebound calls.
fn run_ling3(args: &[String]) -> Result<()> {
    if args.iter().any(|a| a == "--sim") {
        return Err(Error::invalid(LING3_USAGE));
    }
    let verify = args.iter().any(|a| a == "--verify-tables");
    let profile = args.iter().any(|a| a == "--profile");
    let sim = dx_rt::SIMULATED;
    if profile && sim {
        return Err(Error::invalid("hardware profiling requires a DX-M1 card"));
    }
    let has = |flag: &str| args.iter().any(|a| a == flag);
    let packed = has("--batch-packed");
    let groups = dx_llm::ling3::device::Groups { batch: packed || has("--batch"), packed, tails: has("--batch-tails") };
    let own = ["--verify-tables", "--profile", "--batch", "--batch-packed", "--batch-tails"];
    let args: Vec<String> = args.iter().filter(|a| !own.contains(&a.as_str())).cloned().collect();
    let [pack, rest @ ..] = &args[..] else { return Err(Error::invalid(LING3_USAGE)) };
    let o = ling3_options(rest, true)?;
    let path = ling3_plan(Path::new(pack))?;
    let start = Instant::now();
    // Made before the load, so a used folder is refused at once.
    let trace = match &o.trace {
        Some(dir) => {
            let m = dx_llm::ling3::device::Manifest::load(&path)?.without_slots();
            Some(dx_llm::ling3::device::Trace::new(dir, &m)?)
        }
        None => None,
    };
    let (cfg, weights, mut npu) = dx_llm::ling3::device::open_with(&path, dx_rt_default_spin(), false, verify, groups)?;
    npu.set_host_moe(o.host_route);
    npu.device_mut().trace = trace;
    let mut runner = dx_llm::ling3::runner::Runner::new(cfg, weights, o.context, o.threads)?;
    if !sim {
        eprintln!("ling3: loaded {} in {:.1} s", path.display(), start.elapsed().as_secs_f64());
    }
    if groups.batch {
        let r = npu.device().session.residency();
        eprintln!(
            "ling3: mapped_bytes={} pinned_buffers={} batch_head={}",
            r.mapped_bytes,
            r.pinned_buffers,
            npu.batches_head()
        );
    }
    if !npu.has_head() {
        if o.score_logits.is_some() {
            return Err(Error::invalid("--score-logits requires a pack with an LM head"));
        }
        eprintln!("ling3: the pack has no head; logits are zero and the tokens mean nothing");
    }
    write_path_info(o.trace.as_deref(), env!("CARGO_BIN_NAME"), if sim { "simulated" } else { "card" }, &[])?;
    if !profile {
        return ling3_prompts("ling3", &mut runner, &mut npu, &o);
    }
    let names: Vec<String> = dx_llm::ling3::device::Manifest::load(&path)?
        .without_slots()
        .graphs()
        .iter()
        .map(|g| g.file_stem().and_then(|s| s.to_str()).unwrap_or("graph").to_string())
        .collect();
    npu.device_mut().profile = Some(vec![dx_llm::ling3::device::CallTime::default(); names.len()]);
    ling3_prompts("ling3", &mut runner, &mut npu, &o)?;
    // One line a kind of graph: `l07_o` counts under `o`, `head03` under `head`.
    let mut kinds: std::collections::BTreeMap<&str, dx_llm::ling3::device::CallTime> =
        std::collections::BTreeMap::new();
    for (name, t) in names.iter().zip(npu.device().profile.iter().flatten()) {
        let kind = name.split_once('_').map_or(name.trim_end_matches(|c: char| c.is_ascii_digit()), |(_, k)| k);
        let k = kinds.entry(kind).or_default();
        k.calls += t.calls;
        k.wall_us += t.wall_us;
        k.device_us += t.device_us;
    }
    for (kind, t) in kinds {
        let n = t.calls.max(1) as f64;
        eprintln!(
            "ling3-profile: {kind} calls={} wall_us={:.1} device_us={:.1} total_ms={:.1}",
            t.calls,
            t.wall_us / n,
            t.device_us as f64 / n,
            t.wall_us / 1000.0
        );
    }
    Ok(())
}

/// Ling-3.0 from a pack, every NPU call run in `dxcc-sim`.
fn run_ling3_sim(args: &[String]) -> Result<()> {
    let pack = PathBuf::from(&args[0]);
    let o = ling3_options(&args[1..], true)?;
    let work = std::env::temp_dir().join(format!("dx-ling3-sim-{}", std::process::id()));
    let start = Instant::now();
    let (cfg, weights, mut npu) = dx_llm::ling3::sim::open_sim(&pack, &o.sim, &work, o.trace.as_deref())?;
    npu.set_host_moe(o.host_route);
    let mut runner = dx_llm::ling3::runner::Runner::new(cfg, weights, o.context, o.threads)?;
    eprintln!("ling3-sim: opened {} in {:.1} s", pack.display(), start.elapsed().as_secs_f64());
    if !npu.has_head() {
        if o.score_logits.is_some() {
            return Err(Error::invalid("--score-logits requires a pack with an LM head"));
        }
        eprintln!("ling3-sim: the pack has no head; logits are zero and the tokens mean nothing");
    }
    write_path_info(o.trace.as_deref(), env!("CARGO_BIN_NAME"), "simulated", &[])?;
    let r = ling3_prompts("ling3-sim", &mut runner, &mut npu, &o);
    let dev = npu.device();
    eprintln!("ling3-sim: {} dxcc-sim calls, {:.0} ms in the simulator", dev.calls, dev.ms);
    let _ = std::fs::remove_dir_all(&work);
    r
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
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{tool}: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(xs: &[&str]) -> Vec<String> {
        let mut v: Vec<String> =
            vec!["dx_open_llm", "--pack", "pack", "--graphs", "graphs", "--output", "out", "--ids", "p.ids"]
                .into_iter()
                .map(String::from)
                .collect();
        v.extend(xs.iter().map(|s| (*s).to_owned()));
        v
    }

    #[test]
    fn resident_decode_never_falls_back_for_sampling_or_logits() {
        assert!(resident_options(&parse(&args(&[])).unwrap()).is_ok());
        assert!(resident_options(&parse(&args(&["--trace"])).unwrap()).is_ok());
        for extra in [&["--trace", "--temperature", "0.7"][..], &["--prefill"], &["--kv-dtype", "bf16"], &["--split"]] {
            assert!(resident_options(&parse(&args(extra)).unwrap()).is_err());
        }
        assert!(parse(&args(&["--hybrid", "--resident-dir", "aux"])).is_err());
        assert!(parse(&args(&["--hybrid", "--plan"])).is_err());
        assert!(parse(&args(&["--plan"])).is_ok());
    }

    #[test]
    fn npu_attention_is_explicit_and_keeps_host_light_terms() {
        let o = parse(&args(&["--npu-attn", "aux"])).unwrap();
        assert_eq!(o.npu_attn.as_deref(), Some(std::path::Path::new("aux")));
        assert!(!o.npu_attn_group && !o.hybrid);
        assert!(npu_attn_options(&o).is_ok());
        assert!(parse(&args(&["--npu-attn", "aux", "--npu-attn-group", "--plan"])).is_ok());
        assert!(parse(&args(&["--npu-attn", "aux", "--npu-attn-layer"])).unwrap().npu_attn_layer);
        for bad in [
            &["--npu-attn", "aux", "--hybrid"][..],
            &["--npu-attn", "aux", "--lfm3"],
            &["--npu-attn-group"],
            &["--npu-attn-layer"],
            &["--npu-attn", "aux", "--npu-attn-group", "--npu-attn-layer"],
        ] {
            assert!(parse(&args(bad)).is_err(), "{bad:?}");
        }
        for extra in [&["--prefill"][..], &["--kv-dtype", "int8"], &["--split"], &["--v2"], &["--async-reap"]] {
            let mut a = vec!["--npu-attn", "aux"];
            a.extend_from_slice(extra);
            assert!(npu_attn_options(&parse(&args(&a)).unwrap()).is_err(), "{extra:?}");
        }
        assert!(parse(&args(&["--hybrid"])).unwrap().npu_attn.is_none());
    }

    #[test]
    fn hybrid_stays_default_without_a_resident_companion() {
        let dir = std::env::temp_dir().join(format!("dx-open-llm-default-{}", std::process::id()));
        let (pack, graphs) = (dir.join("pack"), dir.join("graphs"));
        std::fs::create_dir_all(graphs.join("resident")).unwrap();
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::write(pack.join("dims.txt"), "28 2048 6144 16 8 128 151936 8192 2048 1 1e-06 2 151645 151643\n")
            .unwrap();
        std::fs::write(pack.join("zoo.txt"), "0 ".repeat(29)).unwrap();
        let options = |extra: &[&str]| {
            let mut a = args(extra);
            a[2] = pack.display().to_string();
            a[4] = graphs.display().to_string();
            parse(&a).unwrap()
        };
        assert!(!default_resident(&options(&[])).unwrap());
        std::fs::write(graphs.join("resident").join("resident.txt"), "QWEN3-R1 256").unwrap();
        assert!(default_resident(&options(&[])).unwrap());
        std::fs::write(pack.join("dims.txt"), "28 1024 3072 16 8 128 151936 8192 2048 1 1e-06 2 151645 151643\n")
            .unwrap();
        assert!(!default_resident(&options(&[])).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn embed_rejects_split_prefill_before_dispatch_with_or_without_resident() {
        let dir = std::env::temp_dir().join(format!("dx-open-llm-embed-split-{}", std::process::id()));
        let (pack, graphs, output) = (dir.join("pack"), dir.join("graphs"), dir.join("out"));
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::create_dir_all(graphs.join("resident")).unwrap();
        std::fs::write(pack.join("dims.txt"), "36 2560 9728 32 8 128 151936 8192 256 1 1e-6 1 151645").unwrap();
        std::fs::write(pack.join("zoo.txt"), "0 ".repeat(37)).unwrap();
        for (resident, name) in [(false, "p00_o_s1.dxnn"), (false, "p00_ffn_s0.dxnn"), (true, "p00_o_s1.dxnn")] {
            let split_file = graphs.join(name);
            std::fs::write(&split_file, []).unwrap();
            if resident {
                std::fs::write(graphs.join("resident/resident.txt"), "QWEN3-R1 256").unwrap();
            }
            for (planes, pack_texts) in [("1", false), ("2", false), ("1", true), ("2", true)] {
                let mut a = args(&["--embed", "--planes", planes]);
                if pack_texts {
                    a.push("--pack-texts".to_owned());
                }
                a[2] = pack.display().to_string();
                a[4] = graphs.display().to_string();
                a[6] = output.display().to_string();
                assert_eq!(default_resident(&parse(&a).unwrap()).unwrap(), resident);
                let err = run(&a).unwrap_err();
                assert!(err.message.contains("--embed does not support split prefill graph"), "{err}");
                assert!(err.message.contains(split_file.to_str().unwrap()), "{err}");
                assert!(!output.exists());
            }
            std::fs::remove_file(&split_file).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fast_math_keeps_fp32_kv_and_async_reap_defaults_off() {
        let base = parse(&args(&[])).unwrap();
        assert_eq!(base.numerics, Numerics::Default);
        assert_eq!(base.kv_dtype, KvDtype::Fp32);
        assert!(!base.async_reap);

        let fast = parse(&args(&["--fast-math"])).unwrap();
        assert_eq!(fast.numerics, Numerics::Fast);
        assert_eq!(fast.kv_dtype, KvDtype::Fp32);
        assert!(!fast.async_reap);

        let bf16 = parse(&args(&["--fast-math", "--kv-dtype", "bf16", "--async-reap"])).unwrap();
        assert_eq!(bf16.numerics, Numerics::Fast);
        assert_eq!(bf16.kv_dtype, KvDtype::Bf16);
        assert!(bf16.async_reap);

        let int8 = parse(&args(&["--kv-dtype", "int8"])).unwrap();
        assert_eq!(int8.numerics, Numerics::Default);
        assert_eq!(int8.kv_dtype, KvDtype::Int8);

        assert!(parse(&args(&["--kv-dtype", "fp16"])).is_err());

        let lfm3_sa = parse(&args(&["--lfm3", "--npu-step-a"])).unwrap();
        assert!(lfm3_sa.lfm3 && lfm3_sa.npu_step_a && lfm3_sa.step_a_dir.is_none());
        let lfm3_sa_dir = parse(&args(&["--lfm3", "--step-a-dir", "sa"])).unwrap();
        assert!(lfm3_sa_dir.lfm3 && lfm3_sa_dir.npu_step_a && lfm3_sa_dir.step_a_dir.as_deref() == Some(Path::new("sa")));
        assert!(parse(&args(&["--lfm3", "--npu-step-a", "--prefill"])).is_err());
    }

    #[test]
    fn legacy_deepstack_cli_wires_both_greedy_and_sampled_terminal_image_token() {
        use dx_llm::{Residency, Timing};

        struct ProbeEngine {
            logits: Vec<f32>,
            vision_token: Option<i64>,
            vision_embeds: Vec<f32>,
            deepstack: Vec<Vec<f32>>,
            calls: Vec<String>,
        }
        impl Engine for ProbeEngine {
            fn context(&self) -> usize {
                16
            }
            fn vocab(&self) -> usize {
                self.logits.len()
            }
            fn width(&self) -> usize {
                4
            }
            fn stop(&self, _token: u32) -> bool {
                false
            }
            fn output(&self) -> &[f32] {
                &self.logits
            }
            fn residency(&self) -> Residency {
                Residency::default()
            }
            fn kv_bytes(&self) -> u64 {
                0
            }
            fn head_shards(&self) -> usize {
                0
            }
            fn head_batched(&self) -> bool {
                false
            }
            fn set_vision_embeds(&mut self, token_id: i64, embeds: Vec<f32>) -> Result<()> {
                self.vision_token = Some(token_id);
                self.vision_embeds = embeds;
                Ok(())
            }
            fn set_deepstack(&mut self, layers: Vec<Vec<f32>>) -> Result<()> {
                self.deepstack = layers;
                Ok(())
            }
            fn forward(&mut self, token: i64, position: i64, predict: bool, _t: &mut Timing) -> Result<()> {
                self.calls.push(format!("forward:{token}@{position}:{predict}"));
                Ok(())
            }
            fn forward_greedy(&mut self, token: i64, position: i64, _t: &mut Timing) -> Result<usize> {
                self.calls.push(format!("greedy:{token}@{position}"));
                Ok(2)
            }
        }

        let dir = std::env::temp_dir().join(format!("dx-open-llm-legacy-ds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ids = dir.join("prompt.ids");
        let emb = dir.join("img.f32");
        let ds = dir.join("ds3.f32");
        std::fs::write(&ids, "1 5\n").unwrap();
        std::fs::write(&emb, [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        std::fs::write(&ds, [0.75f32; 12].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()).unwrap();

        for (temp, expect_last) in [("0", "greedy:5@1"), ("0.1", "forward:5@1:true")] {
            let out = dir.join(format!("out-{temp}"));
            std::fs::create_dir_all(&out).unwrap();
            let argv: Vec<String> = vec![
                "dx_open_llm",
                "--pack",
                "pack",
                "--graphs",
                "graphs",
                "--output",
                out.to_str().unwrap(),
                "--ids",
                ids.to_str().unwrap(),
                "--max-new",
                "1",
                "--temperature",
                temp,
                "--image-embeds",
                emb.to_str().unwrap(),
                "--image-token-id",
                "5",
                "--deepstack",
                ds.to_str().unwrap(),
            ]
            .into_iter()
            .map(String::from)
            .collect();
            let o = parse(&argv).unwrap();
            let mut eng = ProbeEngine {
                logits: vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                vision_token: None,
                vision_embeds: Vec::new(),
                deepstack: Vec::new(),
                calls: Vec::new(),
            };
            run_all(&mut eng, &o, &[], Instant::now()).unwrap();
            assert_eq!(eng.vision_token, Some(5));
            assert_eq!(eng.vision_embeds, vec![1.0, 2.0, 3.0, 4.0]);
            assert_eq!(eng.deepstack, vec![vec![0.75; 4]; 3]);
            assert_eq!(eng.calls.last().map(String::as_str), Some(expect_last));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_profile_flags_without_breaking_defaults() {
        let base = parse(&args(&[])).unwrap();
        assert!(base.profile_trace.is_none());
        assert!(!base.profile_summary);
        assert!(base.profile_json.is_none());
        assert!(base.peak_bw_gbs.is_none());

        let prof = parse(&args(&[
            "--profile",
            "/tmp/trace.json",
            "--profile-summary",
            "--profile-json",
            "/tmp/summary.json",
            "--peak-bw-gbs",
            "50.0",
        ]))
        .unwrap();
        assert_eq!(prof.profile_trace.as_deref(), Some(std::path::Path::new("/tmp/trace.json")));
        assert!(prof.profile_summary);
        assert_eq!(prof.profile_json.as_deref(), Some(std::path::Path::new("/tmp/summary.json")));
        assert_eq!(prof.peak_bw_gbs, Some(50.0));

        assert!(parse(&args(&["--peak-bw-gbs", "0"])).is_err());
    }

    #[test]
    fn profile_label_defaults_to_family_and_never_copies_pack_basename() {
        let canary_args: Vec<String> = vec![
            "dx_open_llm",
            "--pack",
            "/tmp/review-node.invalid_review_canary_value",
            "--graphs",
            "graphs",
            "--output",
            "out",
            "--ids",
            "p.ids",
            "--profile-summary",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let dense_opt = parse(&canary_args).unwrap();
        assert_eq!(resolve_profile_label(&dense_opt), "dense");

        let mut lfm3_args = canary_args.clone();
        lfm3_args.push("--lfm3".into());
        let lfm3_opt = parse(&lfm3_args).unwrap();
        assert_eq!(resolve_profile_label(&lfm3_opt), "lfm3");

        let explicit = parse(&args(&["--profile-label", "qwen3_06b-int8"])).unwrap();
        assert_eq!(resolve_profile_label(&explicit), "qwen3_06b-int8");

        assert!(parse(&args(&["--profile-label", "node.invalid"])).is_err());
        assert!(parse(&args(&["--profile-label", "a/b"])).is_err());
        assert!(parse(&args(&["--profile-label", ""])).is_err());
    }

    #[test]
    fn parses_embed_flag_and_rejects_incompatible_modes() {
        let emb = parse(&args(&["--embed", "--fast", "--threads", "4"])).unwrap();
        assert!(emb.embed);
        assert_eq!(emb.threads, 4);
        assert!(parse(&args(&["--embed", "--lfm3"])).is_err());
        assert!(parse(&args(&["--embed", "--trace"])).is_err());
        assert!(parse(&args(&["--embed", "--ref-topk", "r"])).is_err());
        assert!(parse(&args(&["--embed", "--plan"])).is_err());
        assert!(parse(&args(&["--embed", "--prefill-dir", "p"])).is_err());
        assert_eq!(emb.planes, 1);
        assert_eq!(parse(&args(&["--embed", "--planes", "2"])).unwrap().planes, 2);
        assert!(parse(&args(&["--embed", "--planes", "3"])).is_err());
        assert!(parse(&args(&["--planes", "2"])).is_err());
        assert!(!emb.pack_texts);
        assert!(parse(&args(&["--embed", "--pack-texts"])).unwrap().pack_texts);
        assert!(parse(&args(&["--pack-texts"])).is_err());
    }

    #[test]
    fn embed_uses_the_embed_loader() {
        struct Guard(PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("dx-open-llm-cli-embed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (pack, graphs, output) = (dir.join("pack"), dir.join("graphs"), dir.join("out"));
        std::fs::create_dir_all(&pack).unwrap();
        std::fs::create_dir_all(graphs.join("resident")).unwrap();
        let _guard = Guard(dir);
        std::fs::write(pack.join("dims.txt"), "36 2560 9728 32 8 128 151936 8192 256 1 1e-6 1 151645").unwrap();
        std::fs::write(pack.join("zoo.txt"), "0 ".repeat(37)).unwrap();
        std::fs::write(graphs.join("resident").join("resident.txt"), "QWEN3-R1 256").unwrap();

        let mut a = args(&["--embed"]);
        a[2] = pack.display().to_string();
        a[4] = graphs.display().to_string();
        a[6] = output.display().to_string();

        let err = run(&a).unwrap_err();
        assert!(
            err.message.contains("incomplete prefill graphs for embed mode"),
            "expected --embed to dispatch to embed loader instead of run_resident, got: {err}"
        );
    }

    #[test]
    fn ling3_context_check_rejects_overflow() {
        assert!(check_ling3_context(Path::new("prompt.ids"), 2, usize::MAX, 16).is_err());
        assert!(check_ling3_context(Path::new("prompt.ids"), 2, 14, 16).is_ok());
        assert!(check_ling3_context(Path::new("prompt.ids"), 2, 15, 16).is_err());
    }

    #[test]
    fn ling3_options_parses_host_route() {
        let base: Vec<String> = ["--ids", "p.ids"].into_iter().map(String::from).collect();
        assert!(!ling3_options(&base, true).unwrap().host_route);
        let with_flag: Vec<String> = ["--ids", "p.ids", "--host-route"].into_iter().map(String::from).collect();
        assert!(ling3_options(&with_flag, true).unwrap().host_route);
        assert!(ling3_options(&with_flag, false).is_err());
    }
    #[test]
    fn parses_npu_step_a_flag_and_rejects_incompatible_modes() {
        let sa = parse(&args(&["--npu-step-a", "--fast"])).unwrap();
        assert!(sa.npu_step_a);
        assert!(parse(&args(&["--npu-step-a", "--hybrid"])).is_err());
        assert!(parse(&args(&["--npu-step-a", "--prefill"])).is_err());
        assert!(parse(&args(&["--npu-step-a", "--embed"])).is_err());
        assert!(parse(&args(&["--npu-step-a", "--resident-dir", "r"])).is_err());
        assert!(parse(&args(&["--npu-step-a", "--npu-attn", "a"])).is_err());
        // --npu-step-a allows --trace and --temperature > 0 (when headXX.dxnn shards exist).
        assert!(parse(&args(&["--npu-step-a", "--trace"])).is_ok());
        assert!(parse(&args(&["--npu-step-a", "--temperature", "0.7"])).is_ok());
    }
}
