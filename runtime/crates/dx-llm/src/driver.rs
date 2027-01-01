// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Prompt files in, `<stem>.tokens`, `<stem>.csv` and `<stem>.logits.f32` out.
//!
//! An ids file holds the prompt token IDs on its first line. With `trace`, the second
//! line holds the reference continuation; the decoder is teacher-forced through it and
//! every predicted logit vector is written as raw little-endian f32, or, with a reference
//! directory, scored against it into `<stem>.stats`.

use crate::multimodal::{PromptPlan, Splice};
use crate::paths::PathReceipt;
use crate::sample::{Mt19937_64, sample};
use crate::{Engine, Error, KvDtype, Numerics, Result, Timing, ms};
use dx_profiler::{HostOpKind, Profiler};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct Options {
    pub output: PathBuf,
    pub max_new: usize,
    pub temperature: f32,
    pub trace: bool,
    pub continuation_only: bool,
    /// Keep decoding through end-of-sequence tokens.
    pub fixed_length: bool,
    /// Run the prompt through the decoder's batched prefill when it has one.
    pub prefill: bool,
    /// Score traces against `<dir>/<stem>.lp16` and `<stem>.arg` instead of writing logits.
    pub reference: Option<PathBuf>,
    /// Optional profiler attached for Perfetto trace & roofline summary export (`None` = zero overhead).
    pub profiler: Option<Arc<Profiler>>,
}

/// Streaming accuracy against an FP32 reference. Each `.lp16` row holds the reference
/// log-softmax as IEEE halves (exact KL to about 1e-4 relative) and each `.arg` entry the
/// reference argmax as a little-endian i32, so traces need no logit storage.
struct Reference {
    /// Absent for device-ID traces, which read only the argmax file.
    lp: Option<std::io::BufReader<File>>,
    arg: std::io::BufReader<File>,
    half: Vec<u8>,
    kl: f64,
    nll: f64,
    rows: u64,
    top1: u64,
}

impl Reference {
    fn open(path: &Path, vocab: usize, ids_only: bool) -> Result<Self> {
        let open = |p: &Path| {
            File::open(p)
                .map(std::io::BufReader::new)
                .map_err(|e| Error::system(&format!("cannot open reference {}", p.display()), &e))
        };
        Ok(Self {
            lp: if ids_only { None } else { Some(open(path)?) },
            arg: open(&path.with_extension("arg"))?,
            half: vec![0; 2 * vocab],
            kl: 0.0,
            nll: 0.0,
            rows: 0,
            top1: 0,
        })
    }

    fn score(&mut self, logits: &[f32], target: i64) -> Result<()> {
        use std::io::Read;
        let mut arg = [0u8; 4];
        let lp = self.lp.as_mut().ok_or_else(|| Error::runtime("reference without log-probabilities"))?;
        if lp.read_exact(&mut self.half).is_err() || self.arg.read_exact(&mut arg).is_err() {
            return Err(Error::runtime("reference shorter than the trace"));
        }
        let high = crate::kernels::max(logits);
        let z: f64 = logits.iter().fold(0.0, |z, &x| z + (f64::from(x) - f64::from(high)).exp());
        let log_z = f64::from(high) + z.ln();
        let mut part = 0.0f64;
        for (h, &x) in self.half.as_chunks::<2>().0.iter().zip(logits) {
            let lp = half_to_f64(u16::from_le_bytes([h[0], h[1]]));
            part += lp.exp() * (lp - (f64::from(x) - log_z));
        }
        self.kl += part;
        self.top1 += u64::from(crate::kernels::argmax(logits) as i64 == i64::from(i32::from_le_bytes(arg)));
        if target >= 0 {
            self.nll -= f64::from(logits[target as usize]) - log_z;
        }
        self.rows += 1;
        Ok(())
    }

    /// Score a device-selected token ID: top-1 against the reference argmax only.
    fn score_id(&mut self, id: i64) -> Result<()> {
        use std::io::Read;
        let mut arg = [0u8; 4];
        if self.arg.read_exact(&mut arg).is_err() {
            return Err(Error::runtime("reference shorter than the trace"));
        }
        self.top1 += u64::from(id == i64::from(i32::from_le_bytes(arg)));
        self.rows += 1;
        Ok(())
    }
}

fn half_to_f64(h: u16) -> f64 {
    let (e, m) = (i32::from(h >> 10) & 31, f64::from(h & 1023));
    let v = if e == 0 { m * 2f64.powi(-24) } else { (m + 1024.0) * 2f64.powi(e - 25) };
    if h & 0x8000 != 0 { -v } else { v }
}

/// `x` the way C++ streams print a double at precision 17 (`%.17g`).
fn general17(x: f64) -> String {
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let trim = |s: String| {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_owned() } else { s }
    };
    let sci = format!("{x:.16e}");
    let (mantissa, exponent) = sci.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent");
    if !(-4..17).contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa.to_owned()), exponent.abs())
    } else {
        trim(format!("{x:.*}", (16 - exponent) as usize))
    }
}

/// Parse whitespace-separated token IDs.
pub fn token_ids(line: &str) -> Result<Vec<i64>> {
    line.split_whitespace().map(|t| number::<i32>(t).map(i64::from)).collect()
}

/// Parse a decimal number the way `std::from_chars` does (no leading `+`).
pub fn number<T: std::str::FromStr>(text: &str) -> Result<T> {
    match text.as_bytes().first() {
        Some(b'+') | None => Err(Error::invalid(format!("invalid number: {text}"))),
        _ => text.parse().map_err(|_| Error::invalid(format!("invalid number: {text}"))),
    }
}

/// Marks how the C library rounds the functions that the host math calls. glibc 2.39 and 2.43 differ
/// in the last bit of some values, and so do the logits of decoders that call them.
fn math_fingerprint() -> String {
    let points = (0..8192).map(|i| std::hint::black_box((i as f32 - 6144.0) * 0.003_1));
    let bits = points.flat_map(|x| [x.exp().to_bits(), x.tanh().to_bits()]);
    format!("{:08x}", bits.fold(0x811c_9dc5_u32, |h, b| (h ^ b).wrapping_mul(0x0100_0193)))
}

/// Write the run's reproducibility fields and log its host math path.
pub fn write_run_info(output: &Path, tool: &str, numerics: Numerics, kv_dtype: KvDtype, prefill: bool) -> Result<()> {
    write_run_info_with_paths(output, tool, numerics, kv_dtype, prefill, &[])
}

/// Write run metadata and log each realized path once before inference.
pub fn write_run_info_with_paths(
    output: &Path,
    tool: &str,
    numerics: Numerics,
    kv_dtype: KvDtype,
    prefill: bool,
    paths: &[PathReceipt],
) -> Result<()> {
    let mut info = run_info(tool, if dx_rt::SIMULATED { "simulated" } else { "card" });
    info["numerics"] = numerics.name().into();
    info["kv_dtype"] = kv_dtype.name().into();
    info["prefill"] = prefill.into();
    record_paths(Some(output), info, paths)
}

/// Record startup paths for a program without language-model run options.
pub fn write_path_info(output: Option<&Path>, tool: &str, device: &str, paths: &[PathReceipt]) -> Result<()> {
    record_paths(output, run_info(tool, device), paths)
}

fn run_info(tool: &str, device: &str) -> serde_json::Value {
    serde_json::json!({
        "tool": tool,
        "device": device,
        "arch": std::env::consts::ARCH,
        "libm": math_fingerprint(),
    })
}

fn record_paths(output: Option<&Path>, mut info: serde_json::Value, paths: &[PathReceipt]) -> Result<()> {
    let paths = std::iter::once(crate::paths::host_math()).chain(paths.iter().copied());
    if let Some(output) = output {
        info["paths"] = serde_json::Value::Array(paths.clone().map(PathReceipt::json).collect());
        let path = output.join("run.json");
        std::fs::write(&path, format!("{info:#}\n")).map_err(write_err(&path))?;
    }
    for receipt in paths {
        eprintln!("{receipt}");
    }
    Ok(())
}

fn create(path: &Path) -> Result<BufWriter<File>> {
    File::create(path).map(BufWriter::new).map_err(|e| Error::system(&format!("cannot write {}", path.display()), &e))
}

fn write_err(path: &Path) -> impl Fn(std::io::Error) -> Error + '_ {
    move |e| Error::system(&format!("cannot write {}", path.display()), &e)
}

fn process_cpu_ms() -> Result<f64> {
    let t = dx_uapi::process_cpu_time().map_err(|e| Error::system("read process CPU time", &e))?;
    Ok(t.as_secs_f64() * 1000.0)
}

/// What one prompt produced.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PromptResult {
    pub prompt_tokens: usize,
    pub generated: Vec<u32>,
}

/// Run one ids file through `engine` and write its outputs.
pub fn run_prompt<E: Engine + ?Sized>(
    engine: &mut E,
    options: &Options,
    ids: &Path,
    rng: &mut Mt19937_64,
) -> Result<PromptResult> {
    run_multimodal_prompt(engine, options, ids, &[], rng)
}

/// Run one ids file with optional multimodal soft-token splices through `engine`.
pub fn run_multimodal_prompt<E: Engine + ?Sized>(
    engine: &mut E,
    options: &Options,
    ids: &Path,
    splices: &[Splice],
    rng: &mut Mt19937_64,
) -> Result<PromptResult> {
    if !options.trace && (!options.temperature.is_finite() || options.temperature < 0.0) {
        return Err(Error::invalid("temperature must be finite and >= 0"));
    }
    let bad = || Error::runtime(format!("invalid data in {}", ids.display()));
    let text = std::fs::read_to_string(ids).map_err(|_| bad())?;
    let mut lines = text.split('\n');
    let prompt_line = lines.next().filter(|_| !text.is_empty()).ok_or_else(bad)?;
    let truth = if options.trace { token_ids(lines.next().unwrap_or(""))? } else { Vec::new() };
    let mut prompt = token_ids(prompt_line)?;
    let first_prediction = prompt.len();
    if prompt.is_empty() || (options.trace && truth.is_empty()) {
        return Err(bad());
    }
    let plan = PromptPlan::new(&prompt, splices.to_vec(), engine.width())?;
    if options.trace {
        prompt.extend_from_slice(&truth[..truth.len() - 1]);
    }
    let generated_steps = if options.trace { 0 } else { options.max_new.saturating_sub(1) };
    if prompt.len().checked_add(generated_steps).is_none_or(|n| n > engine.context()) {
        return Err(Error::invalid("prompt and generation exceed --ctx"));
    }
    if prompt.iter().any(|&t| t < 0 || t >= engine.vocab() as i64) {
        return Err(bad());
    }
    let stem = ids.file_stem().ok_or_else(bad)?.to_string_lossy().into_owned();
    let file = |suffix: &str| options.output.join(format!("{stem}.{suffix}"));
    let (tokens_path, csv_path, trace_path) = (file("tokens"), file("csv"), file("logits.f32"));
    let mut tokens = create(&tokens_path)?;
    let mut csv = create(&csv_path)?;
    // An engine without host logits traces the device argmax per position: `<stem>.argmax`
    // holds one ID per predicting position and `<stem>.stats` only rows and top-1.
    let ids_trace = options.trace && engine.ids_only();
    let mut reference = match (&options.reference, options.trace) {
        (Some(dir), true) => Some(Reference::open(&dir.join(format!("{stem}.lp16")), engine.vocab(), ids_trace)?),
        _ => None,
    };
    let argmax_path = file("argmax");
    let mut argmax = if ids_trace { Some(create(&argmax_path)?) } else { None };
    let mut trace = if options.trace && reference.is_none() && !ids_trace { Some(create(&trace_path)?) } else { None };
    // The token each predicting position is scored against.
    let target = |position: usize| prompt.get(position + 1).or(truth.last()).copied().unwrap_or(-1);
    let columns = if dx_rt::SIMULATED {
        "pos,stage,sim_wall_ms,npu_est_ms,sim_runtime_ms,prediction,sim_head_ms,head_npu_est_sum_ms,host_cpu_ms,sim_since_prompt_ms"
    } else {
        "pos,stage,wall_ms,npu_ms,runtime_ms,prediction,head_ms,head_npu_sum_ms,host_cpu_ms,since_prompt_ms"
    };
    writeln!(csv, "{columns}").map_err(write_err(&csv_path))?;
    engine.prepare_prompt(&prompt)?;
    let prompt_start = Instant::now();
    let mut next = -1;
    let batched = options.prefill && engine.prefill_rows() > 0;
    // A continuation-only trace prefills just the prompt, then teacher-forces the continuation
    // through the decode graphs; otherwise a batched trace prefills every row.
    let split = batched && options.trace && options.continuation_only;
    let prefilled = match (batched, split) {
        (false, _) => 0,
        (true, true) => first_prediction,
        (true, false) => prompt.len(),
    };
    if batched {
        let mut t = Timing::default();
        let cpu = process_cpu_ms()?;
        let start = Instant::now();
        if split {
            engine.prefill_with_plan(&prompt[..prefilled], &plan, 0, true, &mut t, None)?;
            if let Some(reference) = reference.as_mut() {
                reference.score(engine.output(), target(prefilled - 1))?;
            } else if let Some(trace) = trace.as_mut() {
                trace.write_all(bytemuck::cast_slice(engine.output())).map_err(write_err(&trace_path))?;
            }
        } else if options.trace {
            let mut row = |r: usize, logits: &[f32]| -> Result<()> {
                if let Some(reference) = reference.as_mut() {
                    reference.score(logits, target(r))
                } else if let Some(trace) = trace.as_mut() {
                    trace.write_all(bytemuck::cast_slice(logits)).map_err(write_err(&trace_path))
                } else {
                    Ok(())
                }
            };
            engine.prefill_with_plan(&prompt, &plan, 0, false, &mut t, Some(&mut row))?;
        } else {
            engine.prefill_with_plan(&prompt, &plan, 0, true, &mut t, None)?;
            let _g = Profiler::scope_host(
                options.profiler.as_deref(),
                HostOpKind::Sampling,
                "sample",
                None,
                Some((prefilled - 1) as u32),
            );
            next = sample(engine.output(), options.temperature, rng) as i64;
        }
        t.wall = ms(start);
        let (elapsed, cpu) = (ms(prompt_start), process_cpu_ms()? - cpu);
        if let Some(p) = options.profiler.as_deref() {
            p.record_token_step(
                (prefilled - 1) as u32,
                "first",
                t.wall,
                t.device,
                t.runtime,
                cpu,
                Some(engine.residency().device_bytes),
                None,
            );
        }
        writeln!(
            csv,
            "{},first,{:.7},{:.7},{:.7},{next},{:.7},{:.7},{cpu:.7},{elapsed:.7}",
            prefilled - 1,
            t.wall,
            t.device,
            t.runtime,
            t.head_wall,
            t.head_device
        )
        .map_err(write_err(&csv_path))?;
        // Decode steps follow: the continuation of a split trace, or generated tokens.
        if split || (!options.trace && options.max_new > 1) {
            engine.after_prefill()?;
        }
    }
    let greedy_direct = !options.trace && options.temperature == 0.0;
    let mut step = |engine: &mut E, token: i64, position: usize, predict: bool, stage: &str| -> Result<i64> {
        let mut t = Timing::default();
        let cpu = process_cpu_ms()?;
        let start = Instant::now();
        let spliced = plan.embed(position);
        let next = if let Some(embed) = spliced {
            if predict && greedy_direct {
                engine.forward_embed_with_plan_greedy(embed, &plan, position as i64, &mut t)? as i64
            } else {
                engine.forward_embed_with_plan(embed, &plan, position as i64, predict, &mut t)?;
                let temperature = if options.trace { 0.0 } else { options.temperature };
                if predict {
                    let _g = Profiler::scope_host(
                        options.profiler.as_deref(),
                        HostOpKind::Sampling,
                        "sample",
                        None,
                        Some(position as u32),
                    );
                    sample(engine.output(), temperature, rng) as i64
                } else {
                    -1
                }
            }
        } else if plan.has_deepstack_at(position) {
            return Err(Error::invalid("deepstack residuals require an active --prefill path"));
        } else if predict && greedy_direct {
            engine.forward_greedy(token, position as i64, &mut t)? as i64
        } else if predict && ids_trace {
            engine.forward_argmax(token, position as i64, &mut t)? as i64
        } else if predict
            && !options.trace
            && let Some(result) = engine.forward_sampled(token, position as i64, options.temperature, &mut t)
        {
            result? as i64
        } else {
            engine.forward(token, position as i64, predict, &mut t)?;
            let temperature = if options.trace { 0.0 } else { options.temperature };
            if predict {
                let _g = Profiler::scope_host(
                    options.profiler.as_deref(),
                    HostOpKind::Sampling,
                    "sample",
                    None,
                    Some(position as u32),
                );
                sample(engine.output(), temperature, rng) as i64
            } else {
                -1
            }
        };
        t.wall = ms(start);
        let elapsed = ms(prompt_start);
        let cpu = process_cpu_ms()? - cpu;
        if let Some(p) = options.profiler.as_deref() {
            p.record_token_step(
                position as u32,
                stage,
                t.wall,
                t.device,
                t.runtime,
                cpu,
                Some(engine.residency().device_bytes),
                None,
            );
        }
        writeln!(
            csv,
            "{position},{stage},{:.7},{:.7},{:.7},{next},{:.7},{:.7},{cpu:.7},{elapsed:.7}",
            t.wall, t.device, t.runtime, t.head_wall, t.head_device
        )
        .map_err(write_err(&csv_path))?;
        if let (Some(a), true) = (argmax.as_mut(), predict) {
            writeln!(a, "{next}").map_err(write_err(&argmax_path))?;
        }
        if let (Some(r), true, true) = (reference.as_mut(), predict, ids_trace) {
            r.score_id(next)?;
        } else if let (Some(r), true) = (reference.as_mut(), predict) {
            r.score(engine.output(), target(position))?;
        } else if let (Some(trace), true) = (trace.as_mut(), predict) {
            trace.write_all(bytemuck::cast_slice(engine.output())).map_err(write_err(&trace_path))?;
        }
        Ok(next)
    };
    for (i, &token) in prompt.iter().enumerate().skip(prefilled) {
        let stage = match (i + 1).cmp(&first_prediction) {
            std::cmp::Ordering::Less => "prefill",
            std::cmp::Ordering::Equal => "first",
            std::cmp::Ordering::Greater => "decode",
        };
        let predict = (options.trace && !options.continuation_only) || i + 1 >= first_prediction;
        next = step(engine, token, i, predict, stage)?;
    }
    let mut generated = Vec::new();
    if !options.trace {
        for i in 0..options.max_new {
            writeln!(tokens, "{next}").map_err(write_err(&tokens_path))?;
            generated.push(next as u32);
            if (!options.fixed_length && engine.stop(next as u32)) || i + 1 == options.max_new {
                break;
            }
            next = step(engine, next, prompt.len() + i, true, "decode")?;
        }
    }
    if let Some(r) = reference {
        let stats_path = file("stats");
        let mut stats = create(&stats_path)?;
        if ids_trace {
            writeln!(stats, "rows {} top1 {}", r.rows, r.top1)
        } else {
            writeln!(stats, "rows {} kl_sum {} top1 {} nll_sum {}", r.rows, general17(r.kl), r.top1, general17(r.nll))
        }
        .map_err(write_err(&stats_path))?;
        stats.flush().map_err(write_err(&stats_path))?;
    } else if let Some(mut trace) = trace {
        trace.flush().map_err(write_err(&trace_path))?;
    }
    if let Some(mut a) = argmax {
        a.flush().map_err(write_err(&argmax_path))?;
    }
    tokens.flush().map_err(write_err(&tokens_path))?;
    csv.flush().map_err(write_err(&csv_path))?;
    Ok(PromptResult { prompt_tokens: first_prediction, generated })
}

/// Decode `prompt` from position 0 and generate up to `max_new` tokens without writing
/// files. Sampling follows [`run_prompt`]; generation stops at an end-of-sequence token
/// when `stop_at_eos` is set.
pub fn generate<E: Engine + ?Sized>(
    engine: &mut E,
    prompt: &[i64],
    max_new: usize,
    temperature: f32,
    stop_at_eos: bool,
    rng: &mut Mt19937_64,
) -> Result<Vec<u32>> {
    if prompt.is_empty() || max_new == 0 || !temperature.is_finite() || temperature < 0.0 {
        return Err(Error::invalid("generate needs a prompt, max_new >= 1 and a finite temperature >= 0"));
    }
    if prompt.len().checked_add(max_new - 1).is_none_or(|n| n > engine.context()) {
        return Err(Error::invalid("prompt and generation exceed the context"));
    }
    if prompt.iter().any(|&t| t < 0 || t >= engine.vocab() as i64) {
        return Err(Error::invalid("prompt token outside the vocabulary"));
    }
    let mut timing = Timing::default();
    for (i, &token) in prompt.iter().enumerate() {
        engine.forward(token, i as i64, i + 1 == prompt.len(), &mut timing)?;
    }
    let mut next = sample(engine.output(), temperature, rng) as u32;
    let mut generated = Vec::with_capacity(max_new);
    for i in 0..max_new {
        generated.push(next);
        if (stop_at_eos && engine.stop(next)) || i + 1 == max_new {
            break;
        }
        engine.forward(i64::from(next), (prompt.len() + i) as i64, true, &mut timing)?;
        next = sample(engine.output(), temperature, rng) as u32;
    }
    Ok(generated)
}

/// Options of [`generate_with`].
#[derive(Clone, Copy, Debug)]
pub struct GenerateOptions {
    /// Most IDs to select, a stop ID included. The prompt plus all but the last must fit the context.
    pub max_new: usize,
    /// 0 selects the most likely ID. Above 0, IDs are sampled from the logits with `rng`.
    pub temperature: f32,
    /// End the run at an end-of-sequence ID.
    pub stop_at_eos: bool,
    /// Run the prompt through the decoder's batched prefill when it has one.
    pub prefill: bool,
}

/// Generate from `prompt` without writing files, in the step order of [`run_prompt`], so the IDs
/// equal its `.tokens` file. Returns the IDs so far.
///
/// `on_token` receives each selected ID, a stop ID included. It runs between two steps, with no
/// device call in flight, so it may take its time. `Break` ends the run after that ID, and the
/// engine is ready for the next prompt after that, or after a panic in `on_token`.
///
/// A resident engine built with a sampling table draws its noise from that table and ignores
/// `rng`. Each sampled ID uses one row, over all prompts: an export compiled with `--draws 16`
/// fails after 16 of them.
pub fn generate_with<E: Engine + ?Sized>(
    engine: &mut E,
    prompt: &[i64],
    options: GenerateOptions,
    rng: &mut Mt19937_64,
    on_token: &mut dyn FnMut(u32) -> ControlFlow<()>,
) -> Result<Vec<u32>> {
    let GenerateOptions { max_new, temperature, stop_at_eos, prefill } = options;
    if prompt.is_empty() || max_new == 0 || !temperature.is_finite() || temperature < 0.0 {
        return Err(Error::invalid("generate needs a prompt, max_new >= 1 and a finite temperature >= 0"));
    }
    if prompt.len().checked_add(max_new - 1).is_none_or(|n| n > engine.context()) {
        return Err(Error::invalid("prompt and generation exceed the context"));
    }
    if prompt.iter().any(|&t| t < 0 || t >= engine.vocab() as i64) {
        return Err(Error::invalid("prompt token outside the vocabulary"));
    }
    let mut timing = Timing::default();
    let mut predict = |engine: &mut E, rng: &mut Mt19937_64, token: i64, position: i64| -> Result<u32> {
        if temperature == 0.0 {
            return Ok(engine.forward_greedy(token, position, &mut timing)? as u32);
        }
        if let Some(id) = engine.forward_sampled(token, position, temperature, &mut timing) {
            return Ok(id? as u32);
        }
        engine.forward(token, position, true, &mut timing)?;
        Ok(sample(engine.output(), temperature, rng) as u32)
    };
    engine.prepare_prompt(prompt)?;
    let last = prompt.len() - 1;
    let batched = prefill && engine.prefill_rows() > 0;
    let mut next = if batched {
        let mut timing = Timing::default();
        engine.prefill(prompt, 0, true, &mut timing, None)?;
        sample(engine.output(), temperature, rng) as u32
    } else {
        let mut timing = Timing::default();
        for (i, &token) in prompt[..last].iter().enumerate() {
            engine.forward(token, i as i64, false, &mut timing)?;
        }
        predict(engine, rng, prompt[last], last as i64)?
    };
    let mut generated = Vec::with_capacity(max_new);
    for i in 0..max_new {
        generated.push(next);
        if on_token(next).is_break() || (stop_at_eos && engine.stop(next)) || i + 1 == max_new {
            break;
        }
        // The first ID goes out before a decoder swaps its graph banks.
        if batched && i == 0 {
            engine.after_prefill()?;
        }
        next = predict(engine, rng, i64::from(next), (prompt.len() + i) as i64)?;
    }
    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::{general17, half_to_f64};

    #[test]
    fn doubles_print_like_iostream_precision_17() {
        assert_eq!(general17(0.0), "0");
        assert_eq!(general17(1.5), "1.5");
        assert_eq!(general17(0.1), "0.10000000000000001");
        assert_eq!(general17(123456.789), "123456.789");
        assert_eq!(general17(2.0 / 3.0), "0.66666666666666663");
        assert_eq!(general17(1e-5), "1.0000000000000001e-05");
        assert_eq!(general17(-2.5e20), "-2.5e+20");
        assert_eq!(general17(12.0), "12");
    }

    #[test]
    fn halves_widen_exactly() {
        assert_eq!(half_to_f64(0x3c00), 1.0);
        assert_eq!(half_to_f64(0xc400), -4.0);
        assert_eq!(half_to_f64(0x0001), 2f64.powi(-24));
    }

    #[test]
    fn id_only_trace_scores_device_argmax_without_logits() {
        use super::{Options, run_prompt};
        use crate::sample::Mt19937_64;
        use crate::{Engine, Error, Result, Timing};

        struct Ids;
        impl Engine for Ids {
            fn context(&self) -> usize {
                16
            }
            fn vocab(&self) -> usize {
                8
            }
            fn stop(&self, _token: u32) -> bool {
                false
            }
            fn output(&self) -> &[f32] {
                &[]
            }
            fn residency(&self) -> crate::Residency {
                crate::Residency::default()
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
            fn ids_only(&self) -> bool {
                true
            }
            fn forward(&mut self, _token: i64, _position: i64, predict: bool, _timing: &mut Timing) -> Result<()> {
                if predict { Err(Error::invalid("no logits")) } else { Ok(()) }
            }
            fn forward_argmax(&mut self, token: i64, _position: i64, _timing: &mut Timing) -> Result<usize> {
                Ok((token as usize + 1) % 8)
            }
        }

        let dir = std::env::temp_dir().join(format!("dx-llm-id-trace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ids = dir.join("w.ids");
        std::fs::write(&ids, "1 2\n3 4 5\n").unwrap();
        let arg: Vec<u8> = [2i32, 3, 0, 5].iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(dir.join("w.arg"), arg).unwrap();
        let opts = Options {
            output: dir.clone(),
            max_new: 1,
            temperature: 0.0,
            trace: true,
            continuation_only: false,
            prefill: false,
            fixed_length: false,
            reference: Some(dir.clone()),
            profiler: None,
        };
        run_prompt(&mut Ids, &opts, &ids, &mut Mt19937_64::new(0)).unwrap();
        assert_eq!(std::fs::read_to_string(dir.join("w.argmax")).unwrap(), "2\n3\n4\n5\n");
        assert_eq!(std::fs::read_to_string(dir.join("w.stats")).unwrap(), "rows 4 top1 3\n");
        assert!(!dir.join("w.logits.f32").exists());
        std::fs::write(dir.join("w.arg"), [0u8; 12]).unwrap();
        assert!(run_prompt(&mut Ids, &opts, &ids, &mut Mt19937_64::new(0)).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn serial_prompt_carries_deepstack_or_fails_explicitly() {
        use super::{Options, run_multimodal_prompt};
        use crate::multimodal::{PromptPlan, SoftTokens, Splice};
        use crate::sample::Mt19937_64;
        use crate::{Engine, Result, Timing};

        struct MockEngine {
            logits: [f32; 8],
            accept_serial_ds: bool,
            seen_ds: Vec<(usize, usize, f32)>,
        }

        impl Engine for MockEngine {
            fn context(&self) -> usize {
                16
            }
            fn vocab(&self) -> usize {
                8
            }
            fn width(&self) -> usize {
                4
            }
            fn stop(&self, token: u32) -> bool {
                token == 7
            }
            fn output(&self) -> &[f32] {
                &self.logits
            }
            fn residency(&self) -> crate::Residency {
                crate::Residency::default()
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
            fn forward(&mut self, _token: i64, _position: i64, _predict: bool, _timing: &mut Timing) -> Result<()> {
                Ok(())
            }
            fn forward_embed(
                &mut self,
                _embed: &[f32],
                _position: i64,
                _predict: bool,
                _timing: &mut Timing,
            ) -> Result<()> {
                Ok(())
            }
            fn forward_embed_with_plan(
                &mut self,
                embed: &[f32],
                plan: &PromptPlan,
                position: i64,
                predict: bool,
                timing: &mut Timing,
            ) -> Result<()> {
                if !self.accept_serial_ds {
                    if position >= 0 && plan.has_deepstack_at(position as usize) {
                        return Err(crate::Error::invalid(
                            "deepstack residuals require an active --prefill path on this engine",
                        ));
                    }
                    return self.forward_embed(embed, position, predict, timing);
                }
                let pos = position as usize;
                for layer in 0..3 {
                    if let Some(ds) = plan.deepstack(pos, layer) {
                        self.seen_ds.push((pos, layer, ds[0]));
                    }
                }
                Ok(())
            }
        }

        let dir = std::env::temp_dir().join(format!("dx-llm-ds-serial-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ids_path = dir.join("p.ids");
        std::fs::write(&ids_path, "1 5 2\n").unwrap();
        let soft = SoftTokens::new(1, 4, vec![1.0; 4]).unwrap().with_deepstack(0, vec![0.75; 4]).unwrap();
        let splices = [Splice { token_id: 5, tokens: soft }];
        let opts = Options {
            output: dir.clone(),
            max_new: 1,
            temperature: 0.0,
            trace: false,
            continuation_only: false,
            prefill: false,
            fixed_length: false,
            reference: None,
            profiler: None,
        };

        // An engine that supports serial DeepStack receives the exact residual at position 1, layer 0.
        let mut eng_ok = MockEngine {
            logits: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            accept_serial_ds: true,
            seen_ds: Vec::new(),
        };
        let mut rng = Mt19937_64::new(0);
        run_multimodal_prompt(&mut eng_ok, &opts, &ids_path, &splices, &mut rng).unwrap();
        assert_eq!(eng_ok.seen_ds, vec![(1, 0, 0.75)]);

        // An engine that cannot inject DeepStack serially fails loudly instead of silently dropping it.
        let mut eng_no = MockEngine { logits: [0.0; 8], accept_serial_ds: false, seen_ds: Vec::new() };
        let err = run_multimodal_prompt(&mut eng_no, &opts, &ids_path, &splices, &mut rng).unwrap_err();
        assert!(err.to_string().contains("--prefill"), "unexpected error: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Records every engine call, so two drivers can be compared call by call.
    struct Recorder {
        rows: usize,
        logits: Vec<f32>,
        calls: Vec<String>,
    }

    impl Recorder {
        fn new(rows: usize) -> Self {
            Self { rows, logits: vec![0.0; 32], calls: Vec::new() }
        }
        fn select(&mut self, token: i64, position: i64) {
            for (i, x) in self.logits.iter_mut().enumerate() {
                *x = ((i as i64 * 7 + token * 5 + position * 3) % 31) as f32 / 8.0;
            }
        }
    }

    impl crate::Engine for Recorder {
        fn context(&self) -> usize {
            16
        }
        fn vocab(&self) -> usize {
            32
        }
        fn stop(&self, token: u32) -> bool {
            token == 9
        }
        fn output(&self) -> &[f32] {
            &self.logits
        }
        fn residency(&self) -> crate::Residency {
            crate::Residency::default()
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
        fn prefill_rows(&self) -> usize {
            self.rows
        }
        fn prepare_prompt(&mut self, prompt: &[i64]) -> crate::Result<()> {
            self.calls.push(format!("prepare {prompt:?}"));
            Ok(())
        }
        fn after_prefill(&mut self) -> crate::Result<()> {
            self.calls.push("after_prefill".into());
            Ok(())
        }
        fn prefill(
            &mut self,
            tokens: &[i64],
            start: usize,
            predict_last: bool,
            _t: &mut crate::Timing,
            on_row: Option<crate::RowSink<'_>>,
        ) -> crate::Result<()> {
            self.calls.push(format!("prefill {tokens:?} {start} {predict_last} {}", on_row.is_some()));
            self.select(tokens[tokens.len() - 1], tokens.len() as i64);
            Ok(())
        }
        fn forward(&mut self, token: i64, position: i64, predict: bool, _t: &mut crate::Timing) -> crate::Result<()> {
            self.calls.push(format!("forward {token}@{position} {predict}"));
            self.select(token, position);
            Ok(())
        }
        fn forward_greedy(&mut self, token: i64, position: i64, _t: &mut crate::Timing) -> crate::Result<usize> {
            self.calls.push(format!("greedy {token}@{position}"));
            self.select(token, position);
            Ok(crate::kernels::argmax(&self.logits))
        }
    }

    #[test]
    fn generate_with_makes_the_calls_of_run_prompt() {
        use super::{GenerateOptions, Options, generate_with, run_prompt};
        use crate::sample::Mt19937_64;
        use std::ops::ControlFlow;

        let dir = std::env::temp_dir().join(format!("dx-llm-generate-with-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ids = dir.join("p.ids");
        let mut stopped = 0;
        for prompt in [vec![1i64], vec![4, 2, 8], vec![3, 3, 3, 30, 12]] {
            let text: Vec<String> = prompt.iter().map(i64::to_string).collect();
            std::fs::write(&ids, text.join(" ") + "\n").unwrap();
            for (rows, prefill) in [(0, false), (4, true), (4, false), (0, true)] {
                for (max_new, temperature) in [(1, 0.0), (8, 0.0), (8, 0.8)] {
                    for stop_at_eos in [true, false] {
                        let options = Options {
                            output: dir.clone(),
                            max_new,
                            temperature,
                            trace: false,
                            continuation_only: false,
                            fixed_length: !stop_at_eos,
                            prefill,
                            reference: None,
                            profiler: None,
                        };
                        let mut want = Recorder::new(rows);
                        let file = run_prompt(&mut want, &options, &ids, &mut Mt19937_64::new(5)).unwrap().generated;
                        let (mut got, mut seen) = (Recorder::new(rows), Vec::new());
                        let options = GenerateOptions { max_new, temperature, stop_at_eos, prefill };
                        let out = generate_with(&mut got, &prompt, options, &mut Mt19937_64::new(5), &mut |id| {
                            seen.push(id);
                            ControlFlow::Continue(())
                        })
                        .unwrap();
                        assert_eq!(out, file);
                        assert_eq!(seen, file);
                        // `run_prompt` prepares the decode graphs even when the first ID ends the run.
                        if file.len() == 1 && want.calls.last().is_some_and(|c| c == "after_prefill") {
                            want.calls.pop();
                        }
                        assert_eq!(got.calls, want.calls);
                        stopped += usize::from(out.len() < max_new);
                        // Break on the first ID, then reuse the engine.
                        let mut first = Recorder::new(rows);
                        let mut rng = Mt19937_64::new(5);
                        let one =
                            generate_with(&mut first, &prompt, options, &mut rng, &mut |_| ControlFlow::Break(()));
                        assert_eq!(one.unwrap(), file[..1]);
                        assert_eq!(first.calls, want.calls[..first.calls.len()]);
                        assert!(!first.calls.contains(&"after_prefill".to_owned()));
                        first.calls.clear();
                        let mut go = |_| ControlFlow::Continue(());
                        let again = generate_with(&mut first, &prompt, options, &mut Mt19937_64::new(5), &mut go);
                        assert_eq!((again.unwrap(), &first.calls), (file.clone(), &want.calls));
                        if file.len() > 2 {
                            let (mut cut, mut n) = (Recorder::new(rows), 0);
                            let out = generate_with(&mut cut, &prompt, options, &mut Mt19937_64::new(5), &mut |_| {
                                n += 1;
                                if n == 2 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
                            })
                            .unwrap();
                            assert_eq!(out, file[..2]);
                            assert_eq!(cut.calls, want.calls[..cut.calls.len()]);
                            assert!(cut.calls.len() < want.calls.len());
                        }
                    }
                }
            }
        }
        let huge = GenerateOptions { max_new: usize::MAX, temperature: 0.0, stop_at_eos: true, prefill: false };
        let mut engine = Recorder::new(0);
        let refused =
            generate_with(&mut engine, &[1, 2], huge, &mut Mt19937_64::new(5), &mut |_| ControlFlow::Continue(()));
        assert!(refused.is_err() && engine.calls.is_empty());
        assert!(stopped > 0, "no case stopped at an end-of-sequence token");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
