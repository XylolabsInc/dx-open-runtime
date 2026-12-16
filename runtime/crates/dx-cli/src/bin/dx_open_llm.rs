// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Greedy or sampled decoding, and teacher-forced logit traces, for DX-M1 LLM packs.

use dx_llm::driver::{Options as RunOptions, number, run_prompt};
use dx_llm::sample::Mt19937_64;
use dx_llm::{Engine, Error, Numerics, Profiler, Result, Submission, dense, lfm3};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "dx_open_llm --pack DIR --graphs DIR --output DIR --ids FILE [--ids FILE ...]
            [--lfm3] [--fp32 FILE] [--plan] [--continuation-only]
            [--ctx N] [--max-new N] [--temperature T] [--seed N] [--trace] [--ref-topk DIR]
            [--ignore-eos] [--prefill] [--prefill-dir DIR] [--compat-3.0 | --fast-math] [--threads N]
            [--split|--v2|--fast] [--spin-us N] [--no-batch]
            [--profile TRACE.json] [--profile-summary] [--profile-json SUMMARY.json] [--peak-bw-gbs GB/s]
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
    profile_trace: Option<PathBuf>,
    profile_summary: bool,
    profile_json: Option<PathBuf>,
    peak_bw_gbs: Option<f64>,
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
        profile_trace: None,
        profile_summary: false,
        profile_json: None,
        peak_bw_gbs: None,
    };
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
            "--profile-summary" => o.profile_summary = true,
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
                    "--profile" => o.profile_trace = Some(value.into()),
                    "--profile-json" => o.profile_json = Some(value.into()),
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

fn run_all(engine: &mut dyn Engine, o: &Options, start: Instant) -> Result<()> {
    engine.set_numerics(o.numerics);
    engine.set_threads(o.threads)?;
    let profiling = o.profile_trace.is_some() || o.profile_summary || o.profile_json.is_some();
    let profiler = if profiling {
        let model_label = o
            .pack
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| if o.lfm3 { "lfm3".into() } else { "dense".into() });
        let p = Arc::new(Profiler::new(model_label));
        p.set_peak_bw_gbs(o.peak_bw_gbs);
        engine.set_profiler(Some(Arc::clone(&p)));
        Some(p)
    } else {
        engine.set_profiler(None);
        None
    };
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
        profiler: profiler.clone(),
    };
    let mut rng = Mt19937_64::new(o.seed);
    for ids in &o.ids {
        let result = run_prompt(engine, &options, ids, &mut rng)?;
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
    if o.lfm3 {
        let graphs = o.graphs.clone().unwrap_or_default();
        let mut engine =
            lfm3::Lfm3::new(&pack, &graphs, o.fp32.as_deref(), context, o.submission, o.spin_us, o.batch, o.prefill)?;
        run_all(&mut engine, &o, start)
    } else {
        let graphs = o.graphs.clone().expect("validated");
        // --prefill-dir names the pXX folder; plain --prefill uses pXX graphs beside the decode ones.
        let prefill = match &o.prefill_dir {
            Some(dir) => Some(dir.as_path()),
            None => (o.prefill && dense::has_prefill(&graphs)).then_some(graphs.as_path()),
        };
        let mut engine =
            dense::Decoder::with_prefill(&pack, &graphs, prefill, context, o.submission, o.spin_us, o.batch)?;
        run_all(&mut engine, &o, start)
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

#[cfg(test)]
mod tests {
    use super::parse;

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_profile_flags_without_breaking_defaults() {
        let base = parse(&argv(&[
            "dx_open_llm",
            "--pack",
            "/tmp/pack",
            "--graphs",
            "/tmp/graphs",
            "--output",
            "/tmp/out",
            "--ids",
            "/tmp/p0.ids",
        ]))
        .unwrap();
        assert!(base.profile_trace.is_none());
        assert!(!base.profile_summary);
        assert!(base.profile_json.is_none());
        assert!(base.peak_bw_gbs.is_none());

        let prof = parse(&argv(&[
            "dx_open_llm",
            "--pack",
            "/tmp/pack",
            "--graphs",
            "/tmp/graphs",
            "--output",
            "/tmp/out",
            "--ids",
            "/tmp/p0.ids",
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

        assert!(
            parse(&argv(&[
                "dx_open_llm",
                "--pack",
                "/tmp/pack",
                "--graphs",
                "/tmp/graphs",
                "--output",
                "/tmp/out",
                "--ids",
                "/tmp/p0.ids",
                "--peak-bw-gbs",
                "0",
            ]))
            .is_err()
        );
    }
}
