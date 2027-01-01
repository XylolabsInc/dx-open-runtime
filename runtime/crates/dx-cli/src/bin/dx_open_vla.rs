// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run and score VLA action chunks.

#[path = "../version.rs"]
mod version;

use dx_llm::vla::file_sums::{FILE_SUMS, manifest_for};
use dx_llm::vla::score::{RunIdentity, score_directory, valid_case_id};
use dx_llm::vla::{InferenceOptions, Observation, Stage, Vla, Weights};
use dx_llm::{Error, Result};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
dx_open_vla --pack DIR --graphs DIR --obs FILE [FILE ...] --out DIR [--steps N] [--seed S] [--npu-step-a] [--vision-profile] [--exact-host-math] [--stop-file PATH] [--allow-generic-build]
dx_open_vla --pack DIR --host-fp32 FILE --obs FILE [FILE ...] --out DIR [--steps N] [--seed S] [--vision-profile] [--exact-host-math]
dx_open_vla --score REF_DIR [--out PRODUCED_DIR]";

const OUTPUTS: [&str; 4] = ["actions.f32", "run.txt", "timings.csv", "vision.csv"];

#[derive(Default)]
struct Args {
    pack: Option<PathBuf>,
    graphs: Option<PathBuf>,
    host: Option<PathBuf>,
    output: Option<PathBuf>,
    observations: Vec<PathBuf>,
    steps: Option<usize>,
    seed: Option<u64>,
    score: Option<PathBuf>,
    step_a: bool,
    vision_profile: bool,
    exact_host_math: bool,
    allow_generic_build: bool,
    stop_file: Option<PathBuf>,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut options = Self::default();
        let mut args = std::env::args().skip(1).peekable();
        while let Some(flag) = args.next() {
            let switch = match flag.as_str() {
                "--npu-step-a" => Some(&mut options.step_a),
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

/// Canonicalize the longest existing prefix of `path`, normalizing any missing tail.
fn resolve_existing_prefix(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    if let Ok(canon) = abs.canonicalize() {
        return canon;
    }
    let mut prefix = abs.clone();
    let mut tail = Vec::new();
    while let Some(part) = prefix.components().next_back().map(|c| c.as_os_str().to_owned()) {
        if !prefix.pop() {
            break;
        }
        tail.push(part);
        if let Ok(mut canon) = prefix.canonicalize() {
            for comp in tail.into_iter().rev() {
                if comp == "." {
                    continue;
                }
                if comp == ".." {
                    canon.pop();
                } else {
                    canon.push(comp);
                }
            }
            return canon;
        }
    }
    abs
}

/// Resolve `path`, following symlinks even if the final target does not exist yet.
fn resolve_path(path: &Path) -> PathBuf {
    let mut cur = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    for _ in 0..40 {
        if let Ok(canon) = cur.canonicalize() {
            return canon;
        }
        match std::fs::read_link(&cur) {
            Ok(link) => {
                cur = if link.is_absolute() { link } else { cur.parent().unwrap_or(Path::new("")).join(link) };
            }
            Err(_) => break,
        }
    }
    resolve_existing_prefix(&cur)
}

/// Resolve the parent of `path` while keeping its leaf name without following a leaf symlink.
fn resolve_parent(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    match (abs.parent(), abs.file_name()) {
        (Some(parent), Some(name)) => resolve_existing_prefix(parent).join(name),
        _ => resolve_existing_prefix(&abs),
    }
}

#[cfg(unix)]
fn file_ids(path: &Path) -> [Option<(u64, u64)>; 2] {
    use std::os::unix::fs::MetadataExt;
    let id = |m: std::fs::Metadata| (m.dev(), m.ino());
    [std::fs::metadata(path).ok().map(id), std::fs::symlink_metadata(path).ok().map(id)]
}

/// Refuse if any input refers to the same file as an output or `.partial` name.
fn check_output_clashes(output: &Path, stems: &[&str], inputs: &[PathBuf]) -> Result<()> {
    let mut target_paths: HashMap<PathBuf, PathBuf> = HashMap::new();
    #[cfg(unix)]
    let mut target_ids: HashMap<(u64, u64), PathBuf> = HashMap::new();

    for stem in stems {
        for kind in OUTPUTS {
            let base = output.join(format!("{stem}.{kind}"));
            let mut partial = base.as_os_str().to_owned();
            partial.push(".partial");
            let partial = PathBuf::from(partial);
            for target in [base, partial] {
                target_paths.entry(resolve_parent(&target)).or_insert_with(|| target.clone());
                target_paths.entry(resolve_path(&target)).or_insert_with(|| target.clone());
                #[cfg(unix)]
                for id in file_ids(&target).into_iter().flatten() {
                    target_ids.entry(id).or_insert_with(|| target.clone());
                }
            }
        }
    }

    for input in inputs {
        if let Some(clash) = target_paths.get(&resolve_parent(input)).or_else(|| target_paths.get(&resolve_path(input)))
        {
            return Err(Error::invalid(format!("input {} clashes with output {}", input.display(), clash.display())));
        }
        #[cfg(unix)]
        for id in file_ids(input).into_iter().flatten() {
            if let Some(clash) = target_ids.get(&id) {
                return Err(Error::invalid(format!(
                    "input {} clashes with output {}",
                    input.display(),
                    clash.display()
                )));
            }
        }
    }
    Ok(())
}

fn write_file(path: &Path, bytes: impl AsRef<[u8]>) -> Result<()> {
    // A reader never sees half a file, and an interrupted write leaves nothing under the final name.
    let mut partial = path.as_os_str().to_owned();
    partial.push(".partial");
    // An old partial file may be a link: remove it and create a new file, so that nothing is written through it.
    let remove = match std::fs::remove_file(&partial) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    };
    remove
        .and_then(|()| std::fs::OpenOptions::new().write(true).create_new(true).open(&partial))
        .and_then(|mut file| std::io::Write::write_all(&mut file, bytes.as_ref()))
        .and_then(|()| std::fs::rename(&partial, path))
        .map_err(|e| Error::system(&format!("write {}", path.display()), &e))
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
            || a.step_a
            || a.vision_profile
            || a.exact_host_math
        {
            return Err(usage());
        }
        return score(&reference, a.output.as_deref().unwrap_or(Path::new(".")));
    }

    let pack = a.pack.ok_or_else(usage)?;
    let output = a.output.ok_or_else(usage)?;
    let weights = match (a.host.as_deref(), a.graphs.as_deref()) {
        (Some(_), _) if a.step_a => {
            return Err(Error::invalid("--npu-step-a requires --graphs and cannot be combined with --host-fp32"));
        }
        (Some(file), _) => Weights::HostFp32(file),
        (None, Some(dir)) if a.step_a => Weights::GraphsStepA(dir),
        (None, Some(dir)) => Weights::Graphs(dir),
        (None, None) => return Err(usage()),
    };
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
    let manifest = manifest_for(&pack)?;
    let mut input_files = Vla::input_files(&pack, weights);
    if let Some(path) = &manifest {
        input_files.push(path.clone());
    }
    input_files.extend(a.observations.iter().cloned());
    if let Some(stop) = &a.stop_file {
        input_files.push(stop.clone());
    }
    check_output_clashes(&output, &inputs, &input_files)?;
    // Clear earlier outputs first, so that a refused run leaves no old actions behind.
    for file in inputs.iter().flat_map(|stem| OUTPUTS.map(|kind| output.join(format!("{stem}.{kind}")))) {
        match std::fs::remove_file(&file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(Error::system(&format!("remove {}", file.display()), &e));
            }
            _ => {}
        }
    }
    Vla::check_observations(&pack, &a.observations, a.steps)?;
    std::fs::create_dir_all(&output).map_err(|e| Error::system(&format!("create {}", output.display()), &e))?;
    let options = InferenceOptions { steps: a.steps, seed: a.seed.unwrap_or(0) };
    if manifest.is_none() {
        eprintln!("dx_open_vla: warning: no {FILE_SUMS} found for {}; pack files are not checked", pack.display());
    }
    let mut model = Vla::open(&pack, weights)?;
    model.set_exact_host_math(a.exact_host_math);
    let device = if dx_rt::SIMULATED { "simulated" } else { "card" };
    dx_llm::driver::write_path_info(Some(&output), env!("CARGO_BIN_NAME"), device, &[])?;
    for (done, (path, stem)) in a.observations.iter().zip(inputs).enumerate() {
        // A stop file ends the run between observations, never inside one: the device hold
        // creates it shortly before its deadline so no submission is cut off.
        if a.stop_file.as_deref().is_some_and(Path::exists) {
            eprintln!("dx_open_vla: stop file present, stopping before observation {done} of {}", a.observations.len());
            break;
        }
        let (obs, observation) = Observation::open(path)?;
        let chunk = if a.vision_profile {
            let (chunk, profile) = model.infer_profiled(&obs, options)?;
            write_file(&output.join(format!("{stem}.vision.csv")), profile.to_string())?;
            chunk
        } else {
            model.infer(&obs, options)?
        };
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
        write_file(&output.join(format!("{stem}.timings.csv")), csv)?;
        write_file(&output.join(format!("{stem}.run.txt")), identity.sidecar(&actions))?;
        // The actions come last: when they are there, the observation is complete.
        write_file(&output.join(format!("{stem}.actions.f32")), &actions)?;
    }
    Ok(true)
}

fn main() -> ExitCode {
    if version::printed("dx_open_vla") {
        return ExitCode::SUCCESS;
    }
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
