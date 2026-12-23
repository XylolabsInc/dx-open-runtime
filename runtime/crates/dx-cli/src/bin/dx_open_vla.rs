// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run and score VLA action chunks.

use dx_llm::call_list::{CallList, Check, Part, ReplayOptions};
use dx_llm::vla::score::{RunIdentity, score_directory, valid_case_id};
use dx_llm::vla::{ActionChunk, Gr00t, InferenceOptions, Observation, Stage, Vla, Weights};
use dx_llm::{Error, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
dx_open_vla --pack DIR --graphs DIR --obs FILE [FILE ...] --out DIR [--steps N] [--seed S] [--vision-profile] [--exact-host-math] [--stop-file PATH] [--allow-generic-build]
dx_open_vla --pack DIR --host-fp32 FILE --obs FILE [FILE ...] --out DIR [--steps N] [--seed S] [--vision-profile] [--exact-host-math]
dx_open_vla --score REF_DIR [--out PRODUCED_DIR]
GR00T-N1.7 packs, also with --emulated DIR in place of --graphs DIR (the graphs on the CPU, slow):
dx_open_vla --pack DIR --graphs DIR --obs FILE [FILE ...] --out DIR [--record] [--steps N] [--seed S] [--stop-file PATH]
dx_open_vla --pack DIR --graphs DIR --replay CALLS_DIR [--chunks N] [--check all|ends|none] [--stop-file PATH]
dx_open_vla --pack DIR --graphs DIR --load-only";

#[derive(Default)]
struct Args {
    pack: Option<PathBuf>,
    graphs: Option<PathBuf>,
    emulated: Option<PathBuf>,
    host: Option<PathBuf>,
    output: Option<PathBuf>,
    observations: Vec<PathBuf>,
    steps: Option<usize>,
    seed: Option<u64>,
    score: Option<PathBuf>,
    vision_profile: bool,
    exact_host_math: bool,
    allow_generic_build: bool,
    stop_file: Option<PathBuf>,
    record: bool,
    load_only: bool,
    replay: Option<PathBuf>,
    chunks: Option<usize>,
    check: Option<Check>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut options = Self::default();
        let mut args = std::env::args().skip(1).peekable();
        while let Some(flag) = args.next() {
            let switch = match flag.as_str() {
                "--record" => Some(&mut options.record),
                "--load-only" => Some(&mut options.load_only),
                "--vision-profile" => Some(&mut options.vision_profile),
                "--exact-host-math" => Some(&mut options.exact_host_math),
                "--allow-generic-build" => Some(&mut options.allow_generic_build),
                _ => None,
            };
            if let Some(value) = switch {
                if std::mem::replace(value, true) {
                    return Err(Error::invalid(format!("duplicate option {flag}")));
                }
                continue;
            }
            let arg = args.next_if(|s| !s.starts_with("--")).ok_or_else(|| Error::invalid(USAGE))?;
            let duplicate = match flag.as_str() {
                "--pack" => options.pack.replace(arg.into()).is_some(),
                "--graphs" => options.graphs.replace(arg.into()).is_some(),
                "--emulated" => options.emulated.replace(arg.into()).is_some(),
                "--replay" => options.replay.replace(arg.into()).is_some(),
                "--chunks" => {
                    options.chunks.replace(arg.parse().map_err(|_| Error::invalid("invalid --chunks"))?).is_some()
                }
                "--check" => {
                    let check = match arg.as_str() {
                        "all" => Check::All,
                        "ends" => Check::FirstAndLast,
                        "none" => Check::None,
                        _ => return Err(Error::invalid("--check takes all, ends or none")),
                    };
                    options.check.replace(check).is_some()
                }
                "--host-fp32" => options.host.replace(arg.into()).is_some(),
                "--out" => options.output.replace(arg.into()).is_some(),
                "--stop-file" => options.stop_file.replace(arg.into()).is_some(),
                "--score" => options.score.replace(arg.into()).is_some(),
                "--steps" => {
                    options.steps.replace(arg.parse().map_err(|_| Error::invalid("invalid --steps"))?).is_some()
                }
                "--seed" => options.seed.replace(arg.parse().map_err(|_| Error::invalid("invalid --seed"))?).is_some(),
                "--obs" => {
                    options.observations.push(arg.into());
                    while let Some(path) = args.next_if(|s| !s.starts_with("--")) {
                        options.observations.push(path.into());
                    }
                    false
                }
                _ => return Err(Error::invalid(format!("unknown option {flag}\n{USAGE}"))),
            };
            if duplicate {
                return Err(Error::invalid(format!("duplicate option {flag}")));
            }
        }
        Ok(options)
    }
}

fn write_file(path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    std::fs::write(path, bytes).map_err(|e| Error::system(&format!("write {}", path.display()), &e))
}

fn score(reference: &Path, produced: &Path) -> Result<bool> {
    let report = score_directory(reference, produced)?;
    print!("case,mode,normalized_l2,success");
    for d in 0..report.cases[0].candidate.max_abs.len() {
        print!(",max_abs_{d}");
    }
    println!();
    for row in &report.cases {
        for (name, m) in [("candidate", &row.candidate), ("rtn4", &row.baseline)] {
            print!("{},{name},{:.12e},{}", row.id, m.normalized_l2, u8::from(m.success));
            for error in &m.max_abs {
                print!(",{error:.12e}");
            }
            println!();
        }
    }
    let n = report.cases.len();
    let candidate = report.candidates;
    let rtn = report.baseline;
    eprintln!(
        "{n} cases | mean normalized L2 candidate {:.9e}, RTN4 {:.9e} | success candidate {}/{} ({:.2}%), RTN4 {}/{} ({:.2}%) | {}",
        candidate.mean_normalized_l2,
        rtn.mean_normalized_l2,
        candidate.successful,
        n,
        100.0 * candidate.successful as f64 / n as f64,
        rtn.successful,
        n,
        100.0 * rtn.successful as f64 / n as f64,
        if report.passes() { "PASS" } else { "FAIL" },
    );
    Ok(report.passes())
}

enum Model {
    Policy(Vla),
    Gr00t(Gr00t),
}

/// One observation's chunk, its fingerprint and the vision profile's CSV.
struct Output {
    chunk: ActionChunk,
    observation: u64,
    profile: Option<String>,
}

impl Model {
    fn run(&mut self, path: &Path, options: InferenceOptions, profile: bool, calls: Option<&Path>) -> Result<Output> {
        match self {
            Self::Policy(model) => {
                let (obs, observation) = Observation::open(path)?;
                let (chunk, profile) = if profile {
                    let (chunk, profile) = model.infer_profiled(&obs, options)?;
                    (chunk, Some(profile.to_string()))
                } else {
                    (model.infer(&obs, options)?, None)
                };
                Ok(Output { chunk, observation, profile })
            }
            Self::Gr00t(model) => {
                let (obs, observation) = model.observation(path)?;
                let chunk = match calls {
                    Some(dir) => model.infer_recorded(&obs, options, dir)?,
                    None => model.infer(&obs, options)?,
                };
                Ok(Output { chunk, observation, profile: None })
            }
        }
    }
}

/// Submits a recorded chunk's calls again, compares the outputs and prints the times.
fn replay(model: &mut Gr00t, dir: &Path, options: ReplayOptions, stop: Option<&Path>) -> Result<()> {
    let calls = CallList::open(dir)?.calls().len();
    let report = model.replay(dir, options, stop)?;
    println!("chunk,checked,wall_ms");
    for (i, (checked, wall)) in report.checked.iter().zip(&report.chunk_wall).enumerate() {
        println!("{i},{},{:.6}", u8::from(*checked), wall.as_secs_f64() * 1000.0);
    }
    println!("part,wall_ms_per_chunk,npu_sum_ms_per_chunk");
    let chunks = options.chunks as f64;
    for part in Part::ALL {
        let t = report.part(part);
        println!("{part},{:.6},{:.6}", t.wall_ms() / chunks, t.device_ms() / chunks);
    }
    let checked = report.checked.iter().filter(|c| **c).count();
    let result = if checked > 0 { "no difference" } else { "outputs not compared" };
    eprintln!("dx_open_vla: {calls} calls, {} chunks, {checked} compared, {result}", options.chunks);
    Ok(())
}

fn run() -> Result<bool> {
    let a = Args::parse()?;
    dx_llm::build_info::check("dx_open_vla", a.allow_generic_build)?;
    let usage = || Error::invalid(USAGE);
    if let Some(reference) = a.score {
        if a.pack.is_some()
            || a.graphs.is_some()
            || a.host.is_some()
            || !a.observations.is_empty()
            || a.steps.is_some()
            || a.seed.is_some()
            || a.vision_profile
            || a.exact_host_math
            || a.emulated.is_some()
            || a.record
            || a.load_only
            || a.replay.is_some()
            || a.chunks.is_some()
            || a.check.is_some()
        {
            return Err(usage());
        }
        return score(&reference, a.output.as_deref().unwrap_or(Path::new(".")));
    }

    let pack = a.pack.ok_or_else(usage)?;
    let weights = match (a.host.as_deref(), a.graphs.as_deref(), a.emulated.as_deref()) {
        (Some(file), _, None) => Weights::HostFp32(file),
        (None, Some(dir), None) => Weights::Graphs(dir),
        (None, None, Some(dir)) => Weights::Emulated(dir),
        _ => return Err(usage()),
    };
    let gr00t = Gr00t::is_pack(&pack)?;
    if !gr00t && (a.record || a.replay.is_some() || a.load_only) {
        return Err(Error::invalid("--record, --replay and --load-only need a GR00T-N1.7 pack"));
    }
    if a.host.is_some() && (a.record || a.replay.is_some() || a.load_only) {
        return Err(Error::invalid("--record, --replay and --load-only need graphs, not --host-fp32"));
    }
    if gr00t && (a.vision_profile || a.exact_host_math) {
        return Err(Error::invalid("--vision-profile and --exact-host-math are not available for GR00T-N1.7 packs"));
    }
    if a.replay.is_none() && (a.chunks.is_some() || a.check.is_some()) {
        return Err(usage());
    }
    if a.load_only {
        let extra = a.output.is_some() || a.record || a.replay.is_some() || a.steps.is_some() || a.seed.is_some();
        if extra || a.stop_file.is_some() || !a.observations.is_empty() {
            return Err(usage());
        }
        let model = Gr00t::open(&pack, weights)?;
        match model.residency() {
            Some(r) => println!("graphs={} device_bytes={} mapped_bytes={}", r.graphs, r.device_bytes, r.mapped_bytes),
            None => println!("loaded without a device"),
        }
        return Ok(true);
    }
    if let Some(calls) = a.replay {
        let extra = a.output.is_some() || a.record || a.steps.is_some() || a.seed.is_some();
        if extra || !a.observations.is_empty() {
            return Err(usage());
        }
        let options = ReplayOptions { check: a.check.unwrap_or_default(), chunks: a.chunks.unwrap_or(1) };
        replay(&mut Gr00t::open(&pack, weights)?, &calls, options, a.stop_file.as_deref())?;
        return Ok(true);
    }
    let output = a.output.ok_or_else(usage)?;
    if a.observations.is_empty() {
        return Err(usage());
    }
    let mut stems = HashSet::new();
    let inputs: Vec<&str> = a
        .observations
        .iter()
        .map(|file| {
            let stem = file
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| valid_case_id(s))
                .ok_or_else(|| Error::invalid(format!("invalid observation stem {}", file.display())))?;
            if !stems.insert(stem.to_ascii_lowercase()) {
                return Err(Error::invalid(format!("duplicate observation stem {stem}")));
            }
            Ok(stem)
        })
        .collect::<Result<_>>()?;
    std::fs::create_dir_all(&output).map_err(|e| Error::system(&format!("create {}", output.display()), &e))?;
    let options = InferenceOptions { steps: a.steps, seed: a.seed.unwrap_or(0) };
    let mut model = if gr00t {
        Model::Gr00t(Gr00t::open(&pack, weights)?)
    } else {
        let mut model = Vla::open(&pack, weights)?;
        model.set_exact_host_math(a.exact_host_math);
        Model::Policy(model)
    };
    for (done, (path, stem)) in a.observations.iter().zip(inputs).enumerate() {
        // A stop file ends the run between observations, never inside one: the device hold
        // creates it shortly before its deadline so no submission is cut off.
        if a.stop_file.as_deref().is_some_and(Path::exists) {
            eprintln!("dx_open_vla: stop file present, stopping before observation {done} of {}", a.observations.len());
            break;
        }
        let calls = a.record.then(|| output.join(format!("{stem}.calls")));
        let Output { chunk, observation, profile } = model.run(path, options, a.vision_profile, calls.as_deref())?;
        if let Some(profile) = profile {
            write_file(&output.join(format!("{stem}.vision.csv")), profile)?;
        }
        let actions: Vec<u8> = chunk.actions.iter().flat_map(|x| x.to_le_bytes()).collect();
        let identity = RunIdentity { observation, noise: chunk.noise_fingerprint, steps: chunk.steps };
        let mut csv = String::from("stage,step,wall_ms,npu_sum_ms,submit_ms,host_ms\n");
        use std::fmt::Write as _;
        for entry in chunk.timings {
            let (name, step) = match entry.stage {
                Stage::Vision => ("vision", 0),
                Stage::Prefix => ("vlm_prefix", 0),
                Stage::Denoise(i) => ("denoise", i),
                Stage::Total => ("total", 0),
            };
            let t = entry.time;
            writeln!(
                csv,
                "{name},{step},{:.6},{:.6},{:.6},{:.6}",
                t.wall,
                t.device,
                t.runtime,
                (t.wall - t.runtime).max(0.0)
            )
            .unwrap();
        }
        write_file(&output.join(format!("{stem}.actions.f32")), &actions)?;
        write_file(&output.join(format!("{stem}.timings.csv")), csv)?;
        write_file(&output.join(format!("{stem}.run.txt")), identity.sidecar(&actions))?;
    }
    Ok(true)
}

fn main() -> ExitCode {
    if std::env::args().nth(1).is_some_and(|arg| matches!(arg.as_str(), "--help" | "-h")) {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    match dx_rt::catch_panic(run) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("dx_open_vla: {e}");
            ExitCode::from(2)
        }
    }
}
