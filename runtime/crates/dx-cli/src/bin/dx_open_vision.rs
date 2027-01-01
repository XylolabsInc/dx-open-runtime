// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Encode Gemma 4 image patches into soft tokens for `dx_open_vlm --embeds`.

#[path = "../version.rs"]
mod version;

use dx_llm::ctc::LinearBackend;
use dx_llm::vision::{StepABackend, VisionEncoder, VisionTiming};
use dx_llm::{Error, Result, Submission};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

const TOOL: &str = env!("CARGO_BIN_NAME");
const USAGE: &str = concat!(
    env!("CARGO_BIN_NAME"),
    " --pack DIR (--graphs DIR [--sim DXCC_SIM] [--npu-step-a] | --fp32 DENSE.bf16)
               --pixels F.f32 [--pixels F.f32 ...] --output DIR [--repeat N] [--threads N]
               [--model-config CONFIG.json] [--split|--v2|--fast] [--spin-us N] [--allow-generic-build]"
);

#[derive(Debug)]
struct Options {
    pack: PathBuf,
    graphs: Option<PathBuf>,
    output: PathBuf,
    pixels: Vec<PathBuf>,
    model_config: Option<PathBuf>,
    sim: Option<PathBuf>,
    fp32: Option<PathBuf>,
    npu_step_a: bool,
    repeat: usize,
    threads: usize,
    submission: Submission,
    spin_us: u32,
    allow_generic_build: bool,
}

impl Options {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>> {
        let (mut pack, mut graphs, mut output, mut model_config, mut sim, mut fp32) =
            (None, None, None, None, None, None);
        let (mut repeat, mut threads, mut spin_us) = (1, 1, 0);
        let (mut submission, mut allow_generic_build, mut npu_step_a) = (Submission::Automatic, false, false);
        let mut pixels = Vec::new();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            let mut value = || {
                args.next()
                    .filter(|s| !s.starts_with("--"))
                    .ok_or_else(|| Error::invalid(format!("missing value for {flag}")))
            };
            match flag.as_str() {
                "--pack" => pack = Some(value()?.into()),
                "--graphs" => graphs = Some(value()?.into()),
                "--output" | "--out" => output = Some(value()?.into()),
                "--pixels" => pixels.push(value()?.into()),
                "--model-config" => model_config = Some(value()?.into()),
                "--sim" => sim = Some(value()?.into()),
                "--fp32" => fp32 = Some(value()?.into()),
                "--npu-step-a" => npu_step_a = true,
                "--repeat" => repeat = positive(&flag, &value()?)?,
                "--threads" => threads = positive(&flag, &value()?)?,
                "--spin-us" => spin_us = value()?.parse().map_err(|_| Error::invalid("invalid --spin-us"))?,
                "--split" => submission = Submission::Split,
                "--v2" => submission = Submission::Combined,
                "--fast" => submission = Submission::Fast,
                "--allow-generic-build" => allow_generic_build = true,
                "-h" | "--help" => return Ok(None),
                _ => return Err(Error::invalid(format!("unknown option {flag}\n{USAGE}"))),
            }
        }
        if sim.is_some() && fp32.is_some() {
            return Err(Error::invalid("choose one of --sim and --fp32"));
        }
        if npu_step_a && (graphs.is_none() || fp32.is_some()) {
            return Err(Error::invalid("--npu-step-a requires --graphs (cannot be combined with --fp32)"));
        }
        if (graphs.is_none() && fp32.is_none()) || pixels.is_empty() {
            return Err(Error::invalid(USAGE));
        }
        Ok(Some(Self {
            pack: pack.ok_or_else(|| Error::invalid(USAGE))?,
            graphs,
            output: output.ok_or_else(|| Error::invalid(USAGE))?,
            pixels,
            model_config,
            sim,
            fp32,
            npu_step_a,
            repeat,
            threads,
            submission,
            spin_us,
            allow_generic_build,
        }))
    }
}

fn positive(flag: &str, value: &str) -> Result<usize> {
    value.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error::invalid(format!("{flag} must be >= 1")))
}

fn prepare_outputs(dir: &Path, pixels: &[PathBuf]) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(dir).map_err(|e| Error::system(&format!("mkdir {}", dir.display()), &e))?;
    let mut stems = BTreeSet::new();
    pixels
        .iter()
        .map(|input| {
            let stem =
                input.file_stem().ok_or_else(|| Error::invalid(format!("invalid pixel path {}", input.display())))?;
            if !stems.insert(stem) {
                return Err(Error::invalid("pixel files must have distinct filename stems"));
            }
            let mut name = stem.to_os_string();
            name.push(".embeds.f32");
            let path = dir.join(name);
            match fs::symlink_metadata(&path) {
                Ok(_) => Err(Error::invalid(format!("output already exists: {}", path.display()))),
                Err(e) if e.kind() == ErrorKind::NotFound => Ok(path),
                Err(e) => Err(Error::system(&format!("check {}", path.display()), &e)),
            }
        })
        .collect()
}

/// The simulator's folder for its two exchange files. Dropping it removes those files and the folder.
struct SimWork(Option<PathBuf>);

impl Drop for SimWork {
    fn drop(&mut self) {
        if let Some(dir) = &self.0 {
            for name in ["in.bin", "out.bin"] {
                let _ = fs::remove_file(dir.join(name));
            }
            let _ = fs::remove_dir(dir);
        }
    }
}

fn run(o: Options) -> Result<()> {
    dx_llm::build_info::check(TOOL, o.allow_generic_build)?;
    let outputs = prepare_outputs(&o.output, &o.pixels)?;
    let vision = VisionEncoder::load(&o.pack, o.model_config.as_deref(), o.threads)?;
    // Refuse a bad pixel file before the card is opened or anything is written.
    for path in &o.pixels {
        vision.read_pixels(path)?;
    }
    let mut work = SimWork(None);
    let device = if o.fp32.is_some() {
        "host"
    } else if o.sim.is_some() || dx_rt::SIMULATED {
        "simulated"
    } else {
        "card"
    };
    dx_llm::driver::write_path_info(Some(&o.output), TOOL, device, &[vision.attention_path()])?;

    if o.npu_step_a {
        let graphs = o.graphs.as_deref().ok_or_else(|| Error::invalid(USAGE))?;
        let mut backend: Box<dyn StepABackend + '_> = match &o.sim {
            Some(sim) => {
                let dir = o.output.join(format!("sim-work-{}", std::process::id()));
                fs::create_dir(&dir).map_err(|e| Error::system(&format!("mkdir {}", dir.display()), &e))?;
                Box::new(vision.sim_step_a_backend(sim, graphs, work.0.insert(dir))?)
            }
            None => Box::new(vision.device_step_a_backend(graphs, o.submission, o.spin_us)?),
        };
        for (path, output) in o.pixels.iter().zip(&outputs) {
            let pixels = vision.read_pixels(path)?;
            for rep in 1..=o.repeat {
                let (embeddings, timing) = vision.encode_step_a_with_backend(&mut *backend, &pixels)?;
                if rep == 1 {
                    File::options()
                        .write(true)
                        .create_new(true)
                        .open(output)
                        .and_then(|mut file| file.write_all(bytemuck::cast_slice(&embeddings.data)))
                        .map_err(|e| Error::system(&format!("write {}", output.display()), &e))?;
                }
                print_timing(path, rep, timing);
            }
        }
        return Ok(());
    }

    let mut backend: Box<dyn LinearBackend + '_> = match (&o.fp32, &o.sim, &o.graphs) {
        (Some(dense), _, _) => Box::new(vision.fp32_backend(dense)?),
        (_, Some(sim), Some(graphs)) => {
            let dir = o.output.join(format!("sim-work-{}", std::process::id()));
            fs::create_dir(&dir).map_err(|e| Error::system(&format!("mkdir {}", dir.display()), &e))?;
            Box::new(vision.sim_backend(sim, graphs, work.0.insert(dir))?)
        }
        (_, _, Some(graphs)) => Box::new(vision.device_backend(graphs, o.submission, o.spin_us)?),
        _ => return Err(Error::invalid(USAGE)),
    };

    for (path, output) in o.pixels.iter().zip(&outputs) {
        let pixels = vision.read_pixels(path)?;
        for rep in 1..=o.repeat {
            let (embeddings, timing) = vision.encode_with_backend(&mut *backend, &pixels)?;
            if rep == 1 {
                File::options()
                    .write(true)
                    .create_new(true)
                    .open(output)
                    .and_then(|mut file| file.write_all(bytemuck::cast_slice(&embeddings.data)))
                    .map_err(|e| Error::system(&format!("write {}", output.display()), &e))?;
            }
            print_timing(path, rep, timing);
        }
    }
    Ok(())
}

fn print_timing(path: &Path, rep: usize, t: VisionTiming) {
    let ms = |d: Duration| {
        let ns = d.as_nanos();
        format!("{}.{:06}", ns / 1_000_000, ns % 1_000_000)
    };
    let (wall, npu, runtime) = if dx_rt::SIMULATED {
        ("sim_wall_ms", "npu_est_ms", "sim_runtime_ms")
    } else {
        ("wall_ms", "npu_fw_ms", "npu_rt_ms")
    };
    println!(
        "vision={:?} rep={rep} {wall}={} {npu}={} {runtime}={} attn_ms={} norm_ms={} act_ms={} pack_ms={} pool_ms={} other_ms={} calls={} qk_ms={} softmax_ms={} pv_ms={}",
        path.file_stem().unwrap_or_default(),
        ms(t.wall),
        ms(t.npu_fw),
        ms(t.npu_rt),
        ms(t.attention()),
        ms(t.norm),
        ms(t.act),
        ms(t.pack),
        ms(t.pool),
        ms(t.other),
        t.calls,
        ms(t.qk),
        ms(t.softmax),
        ms(t.pv),
    );
}

pub(crate) fn main() -> ExitCode {
    if version::printed(TOOL) {
        return ExitCode::SUCCESS;
    }
    let result = Options::parse(std::env::args().skip(1)).and_then(|opts| match opts {
        Some(o) => run(o),
        None => {
            println!("{USAGE}");
            Ok(())
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_allow_multiple_images_and_cpu_without_graphs() {
        let base = ["--pack", "p", "--pixels", "a.f32", "--pixels", "b.f32", "--output", "out", "--fp32", "w"];
        let parse = |extra: &[&str]| Options::parse(base.iter().chain(extra).map(|s| (*s).into()));
        let opts = parse(&["--repeat", "2", "--threads", "3", "--model-config", "cfg"]).unwrap().unwrap();
        assert_eq!((opts.repeat, opts.threads, opts.pixels.len()), (2, 3, 2));
        assert_eq!(opts.model_config, Some(PathBuf::from("cfg")));
        assert!(opts.graphs.is_none());
        assert!(!opts.npu_step_a);
        assert!(parse(&["--threads", "0"]).is_err());
        assert!(parse(&["--sim", "sim"]).is_err());
        assert!(parse(&["--npu-step-a"]).is_err());
    }

    #[test]
    fn npu_step_a_flag_is_off_by_default_and_opt_in_with_graphs() {
        let base = ["--pack", "p", "--graphs", "g", "--pixels", "a.f32", "--output", "out"];
        let parse = |extra: &[&str]| Options::parse(base.iter().chain(extra).map(|s| (*s).into()));
        let default_opts = parse(&[]).unwrap().unwrap();
        assert!(!default_opts.npu_step_a);
        let step_a_opts = parse(&["--npu-step-a"]).unwrap().unwrap();
        assert!(step_a_opts.npu_step_a);
    }

    #[test]
    fn rejects_stale_outputs_and_duplicate_stems() {
        let dir = std::env::temp_dir().join(format!("dx-vision-cli-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let a = PathBuf::from("a.f32");
        assert!(prepare_outputs(&dir, &[a.clone(), PathBuf::from("other/a.f32")]).is_err());
        let output = dir.join("a.embeds.f32");
        fs::write(&output, b"old").unwrap();
        let err = prepare_outputs(&dir, &[a]).unwrap_err();
        assert!(err.to_string().contains("output already exists"));
        assert_eq!(fs::read(&output).unwrap(), b"old");
        fs::remove_dir_all(dir).unwrap();
    }
}
