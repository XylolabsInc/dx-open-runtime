// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `dx_open_tts`: Qwen3-TTS 12 Hz speech codec decoder on DEEPX DX-M1.

#[path = "../version.rs"]
mod version;

use dx_llm::tts::{TtsDecoder, TtsOptions, plan, plan_step_a};
use dx_llm::{Error, Result, Submission};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Debug)]
struct Args {
    pack: PathBuf,
    graphs: PathBuf,
    output: Option<PathBuf>,
    prompt_embeds: Option<PathBuf>,
    trailing: Option<PathBuf>,
    pad_embed: Option<PathBuf>,
    teacher_force: Option<PathBuf>,
    max_frames: usize,
    min_frames: usize,
    ctx: usize,
    repetition_penalty: f32,
    repeat: usize,
    spin_us: u32,
    submission: Submission,
    fast_math: bool,
    async_reap: bool,
    npu_step_a: bool,
    trace: bool,
    plan_only: bool,
}

fn usage() {
    eprintln!(
        "dx_open_tts --pack DIR --graphs DIR (--plan | --prompt-embeds FILE --trailing FILE --pad-embed FILE --output DIR)\n\
         \t[--max-frames N] [--min-frames N] [--ctx N] [--repetition-penalty F]\n\
         \t[--teacher-force REF_CODES.u16] [--trace] [--repeat N]\n\
         \t[--fast] [--spin-us N] [--fast-math] [--async-reap] [--npu-step-a]"
    );
}

fn parse_args() -> Result<Args> {
    parse_args_from(std::env::args().skip(1))
}

fn parse_args_from<I: IntoIterator<Item = String>>(args: I) -> Result<Args> {
    let mut a = Args {
        pack: PathBuf::new(),
        graphs: PathBuf::new(),
        output: None,
        prompt_embeds: None,
        trailing: None,
        pad_embed: None,
        teacher_force: None,
        max_frames: 96,
        min_frames: 2,
        ctx: 512,
        repetition_penalty: 1.05,
        repeat: 1,
        spin_us: dx_rt::DEFAULT_SPIN_US,
        submission: Submission::Fast,
        fast_math: false,
        async_reap: dx_rt::DEFAULT_ASYNC_REAP,
        npu_step_a: false,
        trace: false,
        plan_only: false,
    };
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        let mut need = |flag: &str| -> Result<String> {
            it.next().ok_or_else(|| Error::invalid(format!("missing value for {flag}")))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            "--pack" => a.pack = PathBuf::from(need("--pack")?),
            "--graphs" => a.graphs = PathBuf::from(need("--graphs")?),
            "--output" => a.output = Some(PathBuf::from(need("--output")?)),
            "--prompt-embeds" => a.prompt_embeds = Some(PathBuf::from(need("--prompt-embeds")?)),
            "--trailing" => a.trailing = Some(PathBuf::from(need("--trailing")?)),
            "--pad-embed" => a.pad_embed = Some(PathBuf::from(need("--pad-embed")?)),
            "--teacher-force" => a.teacher_force = Some(PathBuf::from(need("--teacher-force")?)),
            "--max-frames" => {
                a.max_frames = need("--max-frames")?.parse().map_err(|_| Error::invalid("invalid --max-frames"))?;
            }
            "--min-frames" => {
                a.min_frames = need("--min-frames")?.parse().map_err(|_| Error::invalid("invalid --min-frames"))?;
            }
            "--ctx" => {
                a.ctx = need("--ctx")?.parse().map_err(|_| Error::invalid("invalid --ctx"))?;
                if a.ctx == 0 {
                    return Err(Error::invalid("--ctx must be positive"));
                }
            }
            "--repetition-penalty" => {
                a.repetition_penalty = need("--repetition-penalty")?
                    .parse()
                    .map_err(|_| Error::invalid("invalid --repetition-penalty"))?;
                if !a.repetition_penalty.is_finite() || a.repetition_penalty <= 0.0 {
                    return Err(Error::invalid("--repetition-penalty must be finite and positive"));
                }
            }
            "--repeat" => {
                a.repeat = need("--repeat")?.parse().map_err(|_| Error::invalid("invalid --repeat"))?;
            }
            "--spin-us" => {
                a.spin_us = need("--spin-us")?.parse().map_err(|_| Error::invalid("invalid --spin-us"))?;
            }
            "--fast" => a.submission = Submission::Fast,
            "--combined" | "--split" => {
                return Err(Error::invalid(
                    "dx_open_tts requires checked fast execution (--fast); legacy --combined/--split are unsupported",
                ));
            }
            "--fast-math" => a.fast_math = true,
            "--async-reap" => a.async_reap = true,
            "--npu-step-a" => a.npu_step_a = true,
            "--trace" => a.trace = true,
            "--plan" => a.plan_only = true,
            other => return Err(Error::invalid(format!("unknown option {other}"))),
        }
    }
    if a.pack.as_os_str().is_empty() || a.graphs.as_os_str().is_empty() {
        return Err(Error::invalid("--pack and --graphs are required"));
    }
    Ok(a)
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).map_err(|_| Error::runtime(format!("cannot read {}", path.display())))?;
    if !bytes.len().is_multiple_of(4) {
        return Err(Error::invalid(format!("{} size not a multiple of 4", path.display())));
    }
    Ok(bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
}

fn read_u16(path: &Path) -> Result<Vec<u16>> {
    let bytes = std::fs::read(path).map_err(|_| Error::runtime(format!("cannot read {}", path.display())))?;
    if !bytes.len().is_multiple_of(2) {
        return Err(Error::invalid(format!("{} size not a multiple of 2", path.display())));
    }
    Ok(bytes.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect())
}

fn run_cli() -> Result<()> {
    let a = parse_args()?;
    if a.plan_only {
        let out = if a.npu_step_a {
            let p = plan_step_a(&a.pack, &a.graphs, a.submission)?;
            serde_json::json!({
                "npu_step_a": true,
                "graphs": p.graph_count,
                "arena_bytes": p.arena_bytes,
                "embed_table_bytes": p.embed_table_bytes,
                "embed_stride": p.embed_stride,
                "device_bytes": p.device_bytes,
                "graph_bytes": p.graph_bytes,
                "io_bytes": p.io_bytes,
                "shared_weight_bytes": p.shared_weight_bytes,
                "talker_layers": p.config.talker_layers,
                "cp_layers": p.config.cp_layers,
                "num_code_groups": p.config.num_code_groups,
            })
        } else {
            let p = plan(&a.pack, &a.graphs, a.submission)?;
            serde_json::json!({
                "graphs": p.graph_count,
                "device_bytes": p.device_bytes,
                "graph_bytes": p.graph_bytes,
                "io_bytes": p.io_bytes,
                "shared_weight_bytes": p.shared_weight_bytes,
                "talker_layers": p.config.talker_layers,
                "cp_layers": p.config.cp_layers,
                "num_code_groups": p.config.num_code_groups,
            })
        };
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
        return Ok(());
    }

    let prompt_p = a.prompt_embeds.as_ref().ok_or_else(|| Error::invalid("--prompt-embeds required"))?;
    let trail_p = a.trailing.as_ref().ok_or_else(|| Error::invalid("--trailing required"))?;
    let pad_p = a.pad_embed.as_ref().ok_or_else(|| Error::invalid("--pad-embed required"))?;
    let out_dir = a.output.as_ref().ok_or_else(|| Error::invalid("--output required"))?;
    std::fs::create_dir_all(out_dir).map_err(|_| Error::runtime(format!("cannot create {}", out_dir.display())))?;

    let prompt = read_f32(prompt_p)?;
    let trailing = read_f32(trail_p)?;
    let pad = read_f32(pad_p)?;
    let teacher = match &a.teacher_force {
        Some(p) => Some(read_u16(p)?),
        None => None,
    };

    let mut dec = TtsDecoder::open(
        &a.pack,
        &a.graphs,
        TtsOptions {
            max_ctx: a.ctx,
            submission: a.submission,
            spin_us: a.spin_us,
            fast_math: a.fast_math,
            async_reap: a.async_reap,
            npu_step_a: a.npu_step_a,
        },
    )?;
    let res = dec.residency();
    let record_logits = a.trace || (teacher.is_some() && !a.npu_step_a);
    let device = if dx_rt::SIMULATED { "simulated" } else { "card" };
    dx_llm::driver::write_path_info(Some(out_dir), env!("CARGO_BIN_NAME"), device, &[])?;

    let mut last = None;
    for rep in 0..a.repeat.max(1) {
        let r = dec.run(
            &prompt,
            &trailing,
            &pad,
            a.max_frames,
            a.min_frames,
            a.repetition_penalty,
            teacher.as_deref(),
            record_logits && rep + 1 == a.repeat.max(1),
        )?;
        let audio_sec = r.frames as f64 / 12.5;
        let frame_ms = if r.frames > 0 { r.decode_ms / r.frames as f64 } else { 0.0 };
        let rtf = if audio_sec > 0.0 { (r.decode_ms / 1000.0) / audio_sec } else { 0.0 };
        let total_rtf = if audio_sec > 0.0 { ((r.prefill_ms + r.decode_ms) / 1000.0) / audio_sec } else { 0.0 };
        let line = serde_json::json!({
            "rep": rep,
            "load_ms": (dec.load_ms() * 100.0).round() / 100.0,
            "device_bytes": res.device_bytes,
            "prefill_tokens": r.prefill_tokens,
            "frames": r.frames,
            "audio_sec": (audio_sec * 1000.0).round() / 1000.0,
            "prefill_ms": (r.prefill_ms * 100.0).round() / 100.0,
            "decode_ms": (r.decode_ms * 100.0).round() / 100.0,
            "talker_ms": (r.talker_ms * 100.0).round() / 100.0,
            "cp_ms": (r.cp_ms * 100.0).round() / 100.0,
            "frame_ms": (frame_ms * 100.0).round() / 100.0,
            "npu_fw_ms": (r.npu_fw_ms * 100.0).round() / 100.0,
            "npu_rt_ms": (r.npu_rt_ms * 100.0).round() / 100.0,
            "decode_rtf": (rtf * 10000.0).round() / 10000.0,
            "total_rtf": (total_rtf * 10000.0).round() / 10000.0,
        });
        println!("{line}");
        last = Some((r, line));
    }

    if let Some((r, summary)) = last {
        let code_bytes: Vec<u8> = r.codes.iter().flat_map(|c| c.to_le_bytes()).collect();
        std::fs::write(out_dir.join("codes.u16"), code_bytes)
            .map_err(|_| Error::runtime("failed writing codes.u16"))?;
        if !r.talker_logits.is_empty() {
            let b: Vec<u8> = r.talker_logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(out_dir.join("talker_logits.f32"), b)
                .map_err(|_| Error::runtime("failed writing talker_logits.f32"))?;
        }
        if !r.cp_logits.is_empty() {
            let b: Vec<u8> = r.cp_logits.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(out_dir.join("cp_logits.f32"), b)
                .map_err(|_| Error::runtime("failed writing cp_logits.f32"))?;
        }
        std::fs::write(out_dir.join("metrics.json"), serde_json::to_string_pretty(&summary).unwrap() + "\n")
            .map_err(|_| Error::runtime("failed writing metrics.json"))?;
    }
    Ok(())
}

fn main() -> ExitCode {
    if version::printed("dx_open_tts") {
        return ExitCode::SUCCESS;
    }
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dx_open_tts: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn async_reap_defaults_off_and_opts_in() {
        let base = parse_args_from(["--pack", "p", "--graphs", "g", "--plan"].map(String::from)).unwrap();
        assert!(!base.async_reap);
        assert!(!base.npu_step_a);
        assert_eq!(base.spin_us, dx_rt::DEFAULT_SPIN_US);
        assert_eq!(base.submission, Submission::Fast);
        let opt_step_a =
            parse_args_from(["--pack", "p", "--graphs", "g", "--plan", "--npu-step-a"].map(String::from)).unwrap();
        assert!(opt_step_a.npu_step_a);
        let err_comb =
            parse_args_from(["--pack", "p", "--graphs", "g", "--plan", "--combined"].map(String::from)).unwrap_err();
        assert_eq!(err_comb.kind, dx_rt::ErrorKind::InvalidArgument);
        assert!(err_comb.message.contains("--combined/--split"), "unexpected error: {err_comb}");
        let err_split =
            parse_args_from(["--pack", "p", "--graphs", "g", "--plan", "--split"].map(String::from)).unwrap_err();
        assert_eq!(err_split.kind, dx_rt::ErrorKind::InvalidArgument);
        assert!(err_split.message.contains("--combined/--split"), "unexpected error: {err_split}");
        let err_ctx =
            parse_args_from(["--pack", "p", "--graphs", "g", "--plan", "--ctx", "0"].map(String::from)).unwrap_err();
        assert_eq!(err_ctx.kind, dx_rt::ErrorKind::InvalidArgument);
        assert!(err_ctx.message.contains("--ctx must be positive"), "unexpected error: {err_ctx}");
        let opt =
            parse_args_from(["--pack", "p", "--graphs", "g", "--plan", "--async-reap"].map(String::from)).unwrap();
        assert!(opt.async_reap);
    }

    use super::*;

    #[test]
    fn parses_plan_and_generation_flags() {
        let args = ["--pack", "p", "--graphs", "g", "--plan", "--fast", "--spin-us", "1500", "--max-frames", "64"]
            .into_iter()
            .map(str::to_owned);
        let parsed = parse_args_from(args).unwrap();
        assert!(parsed.plan_only);
        assert_eq!(parsed.submission, Submission::Fast);
        assert_eq!(parsed.spin_us, 1500);
        assert_eq!(parsed.max_frames, 64);
    }

    #[test]
    fn rejects_missing_pack_or_graphs() {
        let args = ["--pack", "p", "--plan"].into_iter().map(str::to_owned);
        let err = parse_args_from(args).unwrap_err();
        assert_eq!(err.kind, dx_rt::ErrorKind::InvalidArgument);
        assert!(err.message.contains("--pack and --graphs are required"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_invalid_repetition_penalty() {
        for bad in ["0", "-1.0", "NaN", "inf"] {
            let err = parse_args_from(
                ["--pack", "p", "--graphs", "g", "--plan", "--repetition-penalty", bad].map(String::from),
            )
            .unwrap_err();
            assert_eq!(err.kind, dx_rt::ErrorKind::InvalidArgument, "bad={bad}");
        }
    }
}
