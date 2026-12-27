// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run offline Nemotron 3.5 ASR on DX-M1 or with dxcc-sim.

mod asr;
#[path = "../version.rs"]
mod version;

use dx_llm::ctc::SimBackend;
use dx_llm::rnnt::{RnntDims, RnntOutput, RnntPack, RnntRunner, transcribe_with_backend};
use dx_llm::{Error, Result, Submission};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
dx_open_rnnt --pack DIR --graphs DIR [--dry-run | --feats FILE [FILE ...] --output DIR]
             [--prompt-id N] [--planes 1|2] [--sim DXCC_SIM] [--fast] [--spin-us N] [--repeat N]
             [--allow-generic-build]";

struct Options {
    pack: Option<PathBuf>,
    graphs: Option<PathBuf>,
    output: Option<PathBuf>,
    feats: Vec<PathBuf>,
    submission: Submission,
    spin_us: u32,
    repeat: usize,
    prompt_id: Option<usize>,
    planes: u8,
    dry_run: bool,
    sim: Option<PathBuf>,
    allow_generic_build: bool,
}

impl Options {
    fn parse() -> Result<Self> {
        let mut o = Self {
            pack: None,
            graphs: None,
            output: None,
            feats: Vec::new(),
            submission: Submission::Automatic,
            spin_us: 0,
            repeat: 1,
            prompt_id: None,
            planes: 1,
            dry_run: false,
            sim: None,
            allow_generic_build: false,
        };
        let mut args = std::env::args().skip(1).peekable();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or_else(|| Error::invalid(format!("missing value for {flag}")));
            match flag.as_str() {
                "--pack" => o.pack = Some(value()?.into()),
                "--graphs" => o.graphs = Some(value()?.into()),
                "--output" | "--out" => o.output = Some(value()?.into()),
                "--sim" => o.sim = Some(value()?.into()),
                "--fast" => o.submission = Submission::Fast,
                "--dry-run" => o.dry_run = true,
                "--allow-generic-build" => o.allow_generic_build = true,
                "--prompt-id" => {
                    o.prompt_id = Some(value()?.parse().map_err(|_| Error::invalid("invalid --prompt-id"))?);
                }
                "--planes" => {
                    o.planes = match value()?.as_str() {
                        "1" => 1,
                        "2" => 2,
                        _ => return Err(Error::invalid("--planes must be 1 or 2")),
                    };
                }
                "--spin-us" => o.spin_us = value()?.parse().map_err(|_| Error::invalid("invalid --spin-us"))?,
                "--repeat" => {
                    o.repeat = value()?.parse().map_err(|_| Error::invalid("invalid --repeat"))?;
                    if o.repeat == 0 {
                        return Err(Error::invalid("--repeat must be >= 1"));
                    }
                }
                "--feats" => {
                    o.feats.push(value()?.into());
                    while let Some(next) = args.next_if(|s| !s.starts_with("--")) {
                        o.feats.push(next.into());
                    }
                }
                "-h" | "--help" => {
                    println!("{USAGE}");
                    std::process::exit(0);
                }
                _ => return Err(Error::invalid(format!("unknown option {flag}\n{USAGE}"))),
            }
        }
        let mut stems = BTreeSet::new();
        if !o.dry_run && o.feats.iter().filter_map(|path| path.file_stem()).any(|stem| !stems.insert(stem)) {
            return Err(Error::invalid("each feature file must have a distinct filename stem"));
        }
        Ok(o)
    }
}

fn read_clip<'a>(path: &'a Path, dims: &RnntDims) -> Result<(&'a str, Vec<f32>, usize)> {
    let stem = path.file_stem().and_then(|s| s.to_str()).ok_or_else(|| Error::invalid("invalid filename stem"))?;
    let bytes = std::fs::read(path).map_err(|e| Error::system("read features", &e))?;
    let (floats, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(Error::invalid("feature byte length must be a multiple of 4"));
    }
    let features: Vec<_> = floats.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let frames = dims.validate_features(&features)?;
    Ok((stem, features, frames))
}

enum Engine {
    Device(Box<RnntRunner>),
    Sim(Box<RnntPack>, Box<SimBackend>),
}

impl Engine {
    fn transcribe(&mut self, feats: &[f32], prompt_id: Option<usize>) -> Result<RnntOutput> {
        match self {
            Self::Device(runner) => runner.transcribe(feats, prompt_id),
            Self::Sim(pack, backend) => transcribe_with_backend(pack, backend.as_mut(), feats, prompt_id),
        }
    }
}

struct SimWork(PathBuf);

impl SimWork {
    fn create(output: &Path) -> Result<Self> {
        let path = output.join(format!("sim-work-{}", std::process::id()));
        std::fs::create_dir(&path).map_err(|e| Error::system(&format!("mkdir {}", path.display()), &e))?;
        Ok(Self(path))
    }
}

impl Drop for SimWork {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run() -> Result<()> {
    let o = Options::parse()?;
    dx_llm::build_info::check("dx_open_rnnt", o.allow_generic_build)?;
    let pack_dir = o.pack.as_deref().ok_or_else(|| Error::invalid(USAGE))?;
    let graphs = o.graphs.as_deref().ok_or_else(|| Error::invalid(USAGE))?;
    let output = if o.dry_run {
        None
    } else {
        let output = o.output.as_deref().ok_or_else(|| Error::invalid(USAGE))?;
        if o.feats.is_empty() {
            return Err(Error::invalid(USAGE));
        }
        asr::prepare_outputs(output, &o.feats, &[".tokens"])?;
        Some(output)
    };
    let mut pack = RnntPack::load(pack_dir)?;
    pack.set_activation_planes(o.planes)?;
    let dims = pack.dims().clone();
    dims.prompt_id(o.prompt_id)?;
    let Some(output) = output else {
        let (n, graph_bytes, device_bytes) = pack.plan_check(graphs)?;
        println!("DRY_RUN_OK graphs={n} graph_bytes={graph_bytes} device_bytes={device_bytes}");
        return Ok(());
    };

    let sim_work;
    let mut engine = if let Some(sim) = &o.sim {
        sim_work = SimWork::create(output)?;
        let backend = pack.sim_backend(sim, graphs, &sim_work.0)?;
        Engine::Sim(Box::new(pack), Box::new(backend))
    } else {
        Engine::Device(Box::new(pack.open(graphs, o.submission, o.spin_us)?))
    };

    let device = if o.sim.is_some() || dx_rt::SIMULATED { "simulated" } else { "card" };
    dx_llm::driver::write_path_info(Some(output), env!("CARGO_BIN_NAME"), device, &[])?;
    let mut skipped = 0;
    for path in &o.feats {
        let (stem, feats, in_frames) = match read_clip(path, &dims) {
            Ok(clip) => clip,
            Err(e) => {
                eprintln!("skipped {}: {e}", path.display());
                skipped += 1;
                continue;
            }
        };
        for rep in 1..=o.repeat {
            let RnntOutput { frames, tokens, timing } = engine.transcribe(&feats, o.prompt_id)?;
            if rep == 1 {
                let dest = output.join(format!("{stem}.tokens"));
                let line = tokens.iter().map(ToString::to_string).collect::<Vec<_>>().join(" ");
                std::fs::write(&dest, format!("{line}\n"))
                    .map_err(|e| Error::system(&format!("write {}", dest.display()), &e))?;
            }
            println!(
                "rnnt={stem} rep={rep} in_frames={in_frames} out_frames={frames} tokens={} wall_ms={:.3} device_ms={:.3} runtime_ms={:.3}",
                tokens.len(),
                timing.wall,
                timing.device,
                timing.runtime,
            );
        }
    }
    if skipped > 0 {
        return Err(Error::invalid(format!("{skipped} of {} clips could not be run", o.feats.len())));
    }
    Ok(())
}

fn main() -> ExitCode {
    if version::printed("dx_open_rnnt") {
        return ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
