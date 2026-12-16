// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Greedy or sampled decoding, and teacher-forced logit traces, for DX-M1 LLM packs.

use dx_llm::driver::{Options as RunOptions, number, run_prompt};
use dx_llm::sample::Mt19937_64;
use dx_llm::{Engine, Error, KvDtype, Numerics, Result, Submission, dense, lfm3};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "dx_open_llm --pack DIR --graphs DIR --output DIR --ids FILE [--ids FILE ...]
            [--lfm3] [--fp32 FILE] [--plan] [--continuation-only]
            [--ctx N] [--max-new N] [--temperature T] [--seed N] [--trace] [--ref-topk DIR]
            [--ignore-eos] [--prefill] [--prefill-dir DIR] [--compat-3.0 | --fast-math]
            [--kv-dtype fp32|bf16|int8] [--async-reap] [--threads N]
            [--split|--v2|--fast] [--spin-us N] [--no-batch]
            [--image-embeds FILE] [--image-token-id N]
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
    kv_dtype: KvDtype,
    async_reap: bool,
    threads: usize,
    reference: Option<PathBuf>,
    submission: Submission,
    spin_us: u32,
    batch: bool,
    image_embeds: Option<PathBuf>,
    vis4: Option<PathBuf>,
    deepstack: Option<PathBuf>,
    image_token_id: Option<i64>,
    mrope_grid: Option<[usize; 3]>,
    mrope_section: [usize; 3],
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
        kv_dtype: KvDtype::Fp32,
        async_reap: dx_rt::DEFAULT_ASYNC_REAP,
        threads: 1,
        reference: None,
        submission: Submission::Automatic,
        spin_us: dx_rt_default_spin(),
        batch: true,
        image_embeds: None,
        vis4: None,
        deepstack: None,
        image_token_id: None,
        mrope_grid: None,
        mrope_section: [24, 20, 20],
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
            "--async-reap" => o.async_reap = true,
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
                    "--kv-dtype" => o.kv_dtype = KvDtype::parse(value)?,
                    "--image-embeds" => o.image_embeds = Some(value.into()),
                    "--vis4" => o.vis4 = Some(value.into()),
                    "--deepstack" => o.deepstack = Some(value.into()),
                    "--image-token-id" => o.image_token_id = Some(number::<i64>(value)?),
                    "--mrope-grid" => o.mrope_grid = Some(parse_triplet(value, option)?),
                    "--mrope-section" => o.mrope_section = parse_triplet(value, option)?,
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

fn run_all(engine: &mut dyn Engine, o: &Options, start: Instant) -> Result<()> {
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
        let result = run_prompt(engine, &options, ids, &mut rng)?;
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
    }
}
