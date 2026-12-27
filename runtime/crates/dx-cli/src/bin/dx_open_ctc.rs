// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run hybrid Conformer CTC speech recognition (`GraniteSpeech5ForCTC`) on DX-M1: projections
//! on the NPU, light ops and attention on the host. `--sim DXCC_SIM` runs the projections in
//! `dxcc-sim` instead and never opens the device.

mod asr;
#[path = "../version.rs"]
mod version;

use dx_llm::ctc::{CtcEncoder, CtcPack, SimBackend, ctc_greedy_collapse, encode_with_backend};
use dx_llm::{Error, Result, Submission};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
dx_open_ctc --pack DIR --graphs DIR [--dry-run | --feats FILE [FILE ...] --output DIR] [--fast] [--spin-us N] [--repeat N]
            [--sim DXCC_SIM] [--allow-generic-build]";

struct Options {
    pack: Option<PathBuf>,
    graphs: Option<PathBuf>,
    output: Option<PathBuf>,
    feats: Vec<PathBuf>,
    submission: Submission,
    spin_us: u32,
    repeat: usize,
    dry_run: bool,
    sim: Option<PathBuf>,
    allow_generic_build: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            pack: None,
            graphs: None,
            output: None,
            feats: Vec::new(),
            submission: Submission::Automatic,
            spin_us: 0,
            repeat: 1,
            dry_run: false,
            sim: None,
            allow_generic_build: false,
        }
    }
}

impl Options {
    fn parse() -> Result<Self> {
        let mut o = Self::default();
        let mut args = std::env::args().skip(1).peekable();
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--fast" => o.submission = Submission::Fast,
                "--dry-run" => o.dry_run = true,
                "--allow-generic-build" => o.allow_generic_build = true,
                "--pack" => o.pack = Some(args.next().ok_or_else(|| Error::invalid(USAGE))?.into()),
                "--graphs" => o.graphs = Some(args.next().ok_or_else(|| Error::invalid(USAGE))?.into()),
                "--sim" => o.sim = Some(args.next().ok_or_else(|| Error::invalid(USAGE))?.into()),
                "--output" | "--out" => o.output = Some(args.next().ok_or_else(|| Error::invalid(USAGE))?.into()),
                "--spin-us" => {
                    let v = args.next().ok_or_else(|| Error::invalid(USAGE))?;
                    o.spin_us = v.parse().map_err(|_| Error::invalid("invalid --spin-us"))?;
                }
                "--repeat" => {
                    let v = args.next().ok_or_else(|| Error::invalid(USAGE))?;
                    o.repeat = v.parse().map_err(|_| Error::invalid("invalid --repeat"))?;
                    if o.repeat == 0 {
                        return Err(Error::invalid("--repeat must be >= 1"));
                    }
                }
                "--feats" => {
                    let first = args.next().ok_or_else(|| Error::invalid(USAGE))?;
                    o.feats.push(first.into());
                    while let Some(next) = args.next_if(|s| !s.starts_with("--")) {
                        o.feats.push(next.into());
                    }
                }
                "-h" | "--help" => {
                    eprintln!("{USAGE}");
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

fn read_f32_file(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(Error::invalid(format!("{} byte length must be a positive multiple of 4", path.display())));
    }
    let vals: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid(format!("non-finite float in {}", path.display())));
    }
    Ok(vals)
}

fn run() -> Result<()> {
    let o = Options::parse()?;
    dx_llm::build_info::check("dx_open_ctc", o.allow_generic_build)?;
    let pack = o.pack.as_deref().ok_or_else(|| Error::invalid(USAGE))?;
    let graphs = o.graphs.as_deref().ok_or_else(|| Error::invalid(USAGE))?;
    if o.dry_run {
        let (n, graph_bytes, device_bytes) = CtcEncoder::plan_check(pack, graphs)?;
        println!("DRY_RUN_OK graphs={n} graph_bytes={graph_bytes} device_bytes={device_bytes}");
        return Ok(());
    }
    let output = o.output.as_deref().ok_or_else(|| Error::invalid(USAGE))?;
    if o.feats.is_empty() {
        return Err(Error::invalid(USAGE));
    }
    asr::prepare_outputs(output, &o.feats, &[".tokens", ".logits.f32"])?;

    let mut engine = match &o.sim {
        Some(sim) => {
            let pack_data = CtcPack::load(pack)?;
            let paths = pack_data.graph_paths(graphs);
            let seq = pack_data.dims.seq_len;
            Engine::Sim(Box::new(pack_data), Box::new(SimBackend::new(sim, paths, seq, &output.join("sim-work"))?))
        }
        None => Engine::Device(Box::new(CtcEncoder::open(pack, graphs, o.submission, o.spin_us)?)),
    };
    let dims = engine.dims().clone();
    let vocab = dims.vocab;

    let device = if o.sim.is_some() || dx_rt::SIMULATED { "simulated" } else { "card" };
    dx_llm::driver::write_path_info(Some(output), env!("CARGO_BIN_NAME"), device, &[])?;
    let mut too_short = 0;
    for feat_path in &o.feats {
        let stem = feat_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Error::invalid(format!("invalid feature path {}", feat_path.display())))?;
        let feats = read_f32_file(feat_path)?;
        let in_frames = feats.len() / dims.feat_dim();
        if in_frames < dims.min_frames() {
            eprintln!("skipped {stem}: {in_frames} frames, at least {} are needed", dims.min_frames());
            too_short += 1;
            continue;
        }
        for rep in 1..=o.repeat {
            let (out_frames, logits, timing) = engine.encode(&feats)?;
            let ids = ctc_greedy_collapse(&logits, out_frames, vocab);
            if rep == 1 {
                let lg_path = output.join(format!("{stem}.logits.f32"));
                std::fs::write(&lg_path, bytemuck::cast_slice(&logits))
                    .map_err(|e| Error::system(&format!("write {}", lg_path.display()), &e))?;
                let tok_path = output.join(format!("{stem}.tokens"));
                let tok_line = ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(" ");
                std::fs::write(&tok_path, format!("{tok_line}\n"))
                    .map_err(|e| Error::system(&format!("write {}", tok_path.display()), &e))?;
            }
            println!(
                "ctc={stem} rep={rep} in_frames={in_frames} out_frames={out_frames} tokens={} wall_ms={:.3} device_ms={:.3} runtime_ms={:.3}",
                ids.len(),
                timing.wall,
                timing.device,
                timing.runtime,
            );
        }
    }
    if too_short > 0 {
        return Err(Error::invalid(format!("{too_short} of {} clips were too short to run", o.feats.len())));
    }
    Ok(())
}

enum Engine {
    Device(Box<CtcEncoder>),
    Sim(Box<CtcPack>, Box<SimBackend>),
}

impl Engine {
    fn dims(&self) -> &dx_llm::ctc::CtcDims {
        match self {
            Engine::Device(e) => e.dims(),
            Engine::Sim(p, _) => &p.dims,
        }
    }

    fn encode(&mut self, feats: &[f32]) -> Result<(usize, Vec<f32>, dx_llm::Timing)> {
        match self {
            Engine::Device(e) => e.encode(feats),
            Engine::Sim(p, b) => encode_with_backend(p, &mut **b, feats),
        }
    }
}

fn main() -> ExitCode {
    if version::printed("dx_open_ctc") {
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
