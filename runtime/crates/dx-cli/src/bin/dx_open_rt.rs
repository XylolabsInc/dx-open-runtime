// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device checks, model inspection and single-model inference.

#[path = "../version.rs"]
mod version;

use dx_rt::{DEFAULT_SPIN_US, DType, Error, Model, Result, Runtime, Submission, Tensor};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

/// Open one model, first refusing a graph whose weight widths contradict its `xylo_ext` quant section.
fn open_runtime(model: &Path, submission: Submission, spin_us: u32) -> Result<Runtime> {
    dx_llm::check_graphs([model])?;
    Runtime::new(model, submission, spin_us)
}

const USAGE: &str =
    "dx_open_rt --model MODEL --inputs DIR [--outputs DIR] [--frames N] [--bench N] [--split|--v2|--fast] [--spin-us N]
           --inspect MODEL | --info | --caps | --dma-test | --recover [DEVICE] [--force]
           --run MODEL IN_DIR OUT_DIR FRAMES | --bench MODEL LOOPS [IN_DIR]
";

fn count(s: &str) -> Result<u32> {
    match dx_llm::driver::number::<i64>(s) {
        Ok(n) if n > 0 && n <= i64::from(i32::MAX) => Ok(n as u32),
        _ => Err(Error::invalid("expected a positive count")),
    }
}

fn filename(dir: &Path, t: &Tensor, frame: u32) -> PathBuf {
    dir.join(format!("{}_{frame}.bin", t.name))
}

fn load(rt: &mut Runtime, dir: &Path, frame: u32) -> Result<()> {
    let names: Vec<Tensor> = rt.model().inputs.clone();
    for t in &names {
        let path = filename(dir, t, frame);
        let data = rt.input_data(&t.name)?;
        match std::fs::read(&path) {
            Ok(bytes) if bytes.len() == data.len() => data.copy_from_slice(&bytes),
            _ => return Err(Error::runtime(format!("invalid input {}", path.display()))),
        }
    }
    Ok(())
}

fn save(rt: &Runtime, dir: &Path, frame: u32) -> Result<()> {
    for t in &rt.model().outputs {
        let path = filename(dir, t, frame);
        std::fs::write(&path, rt.output_data(&t.name)?)
            .map_err(|_| Error::runtime(format!("cannot write {}", path.display())))?;
    }
    Ok(())
}

fn bench(rt: &mut Runtime, loops: u32) -> Result<()> {
    const WARMUP: u32 = 10;
    for _ in 0..WARMUP {
        rt.run()?;
    }
    let mut us = 0u64;
    let start = Instant::now();
    for _ in 0..loops {
        us += u64::from(rt.run()?.inf_time);
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let loops_f = f64::from(loops);
    println!(
        "warmup={WARMUP} loops={loops} mean_ms={:.6} fps={:.6} device_ms={:.6}",
        ms / loops_f,
        loops_f * 1000.0 / ms,
        us as f64 / (loops_f * 1000.0)
    );
    Ok(())
}

fn describe(model: &Model) {
    println!("npu=1 cpu=0 commands={}", model.commands);
    let print = |direction: &str, t: &Tensor| {
        let shape: Vec<String> = t.shape.iter().map(u32::to_string).collect();
        let dtype = if t.dtype == DType::F32 { "FLOAT32" } else { "UINT8" };
        println!("{direction} {} {dtype} shape={} bytes={}", t.name, shape.join("x"), t.logical_bytes());
    };
    model.inputs.iter().for_each(|t| print("input", t));
    model.outputs.iter().for_each(|t| print("output", t));
}

fn run_frames(rt: &mut Runtime, inputs: &Path, outputs: &Path, frames: u32) -> Result<()> {
    std::fs::create_dir_all(outputs).map_err(|e| Error::system(&outputs.display().to_string(), &e))?;
    for frame in 0..frames {
        load(rt, inputs, frame)?;
        rt.run()?;
        save(rt, outputs, frame)?;
    }
    println!("frames={frames}");
    Ok(())
}

fn model_command(args: &[String]) -> Result<()> {
    let model = PathBuf::from(&args[2]);
    let (mut inputs, mut outputs) = (None::<PathBuf>, None::<PathBuf>);
    let (mut loops, mut frames) = (0u32, 1u32);
    let mut submission = Submission::Automatic;
    let mut spin_us = DEFAULT_SPIN_US;
    let mut i = 3;
    while i < args.len() {
        let option = args[i].as_str();
        match option {
            "--fast" => submission = Submission::Fast,
            "--v2" => submission = Submission::Combined,
            "--split" => submission = Submission::Split,
            _ => {
                i += 1;
                let value = args.get(i).ok_or_else(|| Error::invalid(format!("missing argument for {option}")))?;
                match option {
                    "--inputs" => inputs = Some(value.into()),
                    "--outputs" => outputs = Some(value.into()),
                    "--frames" => frames = count(value)?,
                    "--spin-us" => spin_us = if value == "0" { 0 } else { count(value)? },
                    "--bench" => loops = count(value)?,
                    _ => return Err(Error::invalid(format!("unknown argument: {option}"))),
                }
            }
        }
        i += 1;
    }
    let inputs = inputs.ok_or_else(|| Error::invalid("--model requires --inputs and either --outputs or --bench"))?;
    if loops == 0 && outputs.is_none() {
        return Err(Error::invalid("--model requires --inputs and either --outputs or --bench"));
    }
    let mut rt = open_runtime(&model, submission, spin_us)?;
    let r = rt.residency();
    println!(
        "device_bytes={} pinned_buffers={}/{} mapped_bytes={} spin_us={}",
        r.device_bytes, r.pinned_buffers, r.dma_buffers, r.mapped_bytes, r.spin_us
    );
    if loops != 0 {
        load(&mut rt, &inputs, 0)?;
        bench(&mut rt, loops)?;
    }
    if let Some(outputs) = outputs {
        run_frames(&mut rt, &inputs, &outputs, frames)?;
    }
    Ok(())
}

fn run(args: &[String]) -> Result<bool> {
    let mode = args.get(1).map_or("", String::as_str);
    match (mode, args.len()) {
        ("--help", _) => print!("{USAGE}"),
        ("--inspect", 3) => {
            // The checks a run makes before it opens the device.
            dx_llm::check_graphs([&args[2]])?;
            describe(&dx_rt::inspect(Path::new(&args[2]))?);
        }
        ("--model", n) if n >= 3 => model_command(args)?,
        ("--caps", 2) => {
            let c = dx_rt::driver_capabilities()?;
            println!(
                "exec_abi={} ops={} plans={} max_mapping={} max_spin_us={} channels={}",
                c.version, c.max_ops, c.max_plans, c.max_mapping, c.max_spin_us, c.channels
            );
        }
        ("--info", 2) => {
            let d = dx_rt::device_info()?;
            println!(
                "DX-M1 type={} variant={} fw={}.{}.{} board={} rev={} base=0x{:x} size=0x{:x} dma_channels={} ddr_type={} ddr_freq={}",
                d.r#type,
                d.variant,
                d.fw_ver / 100,
                d.fw_ver / 10 % 10,
                d.fw_ver % 10,
                d.bd_type,
                d.bd_rev,
                d.mem_addr,
                d.mem_size,
                d.num_dma_ch,
                d.ddr_type,
                d.ddr_freq
            );
        }
        ("--recover", 2..=4) => {
            let (mut device, mut force, mut named) = (PathBuf::from("/dev/dxrt0"), false, false);
            for a in &args[2..] {
                match a.as_str() {
                    "--force" if !force => force = true,
                    p if !named && !p.starts_with("--") => (device, named) = (PathBuf::from(p), true),
                    _ => {
                        eprint!("{USAGE}");
                        return Ok(false);
                    }
                }
            }
            let d = dx_rt::recover(&device, force)?;
            println!("recovered fw={}.{}.{}", d.fw_ver / 100, d.fw_ver / 10 % 10, d.fw_ver % 10);
        }
        ("--dma-test", 2) => {
            let r = dx_rt::dma_test()?;
            println!("4 MiB bit-exact write_GB/s={:.6} read_GB/s={:.6}", r.write_gbps, r.read_gbps);
        }
        ("--run", 6) => {
            let frames = count(&args[5])?;
            let mut rt = open_runtime(Path::new(&args[2]), Submission::Automatic, DEFAULT_SPIN_US)?;
            run_frames(&mut rt, Path::new(&args[3]), Path::new(&args[4]), frames)?;
        }
        ("--bench", 4 | 5) => {
            let loops = count(&args[3])?;
            let mut rt = open_runtime(Path::new(&args[2]), Submission::Automatic, DEFAULT_SPIN_US)?;
            if args.len() == 5 {
                load(&mut rt, Path::new(&args[4]), 0)?;
            }
            bench(&mut rt, loops)?;
        }
        _ => {
            eprint!("{USAGE}");
            return Ok(false);
        }
    }
    Ok(true)
}

fn main() -> ExitCode {
    if version::printed("dx_open_rt") {
        return ExitCode::SUCCESS;
    }
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(e) => {
            eprintln!("dx_open_rt: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contradicting_quant_metadata_is_refused_before_the_device_opens() {
        let fixture = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../dx-pack/tests/data/ffn.packed.w8-ext.dxnn"));
        let err = open_runtime(fixture, Submission::Automatic, DEFAULT_SPIN_US).unwrap_err();
        assert_eq!(
            err.message,
            format!("{}: command 2 PE0 fetches W4 weights; default_bits declares W8", fixture.display())
        );
        assert!(run(&["dx_open_rt".into(), "--bench".into(), fixture.display().to_string(), "1".into()]).is_err());
    }
}
