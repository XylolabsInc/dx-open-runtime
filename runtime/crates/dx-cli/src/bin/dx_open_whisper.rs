// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Whisper speech recognition on DX-M1 (three-core encoder and published decoder in one session,
//! plus backwards-compatible execution of published one-core packs).

#[path = "../version.rs"]
mod version;

use dx_llm::whisper::decoder::{
    ENC_FRAMES, EncoderKind, UtteranceOutput, WhisperManifest, WhisperOpenOptions, WhisperRunSummary, WhisperRunner,
    format_timing_json, read_f32_file,
};
use dx_llm::whisper::mel::read_audio_f32;
use dx_llm::whisper::{ENV_WHISPER_BATCH3, ENV_WHISPER_FAST_HOST};
use dx_llm::{Error, Residency, Result, Submission};
use dx_rt::PathSwitch;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const TOOL: &str = env!("CARGO_BIN_NAME");
const USAGE: &str = concat!(
    env!("CARGO_BIN_NAME"),
    " run PACK AUDIO.f32 OUT [--runs N] [--warmup N] [--max-new N] [--enc-only] [--enc-file FILE] [--force IDS.txt] [--dump] [--allow-generic-build]"
);

#[derive(Debug)]
struct Options {
    pack: PathBuf,
    audio: PathBuf,
    outdir: PathBuf,
    runs: usize,
    warmup: usize,
    max_new: usize,
    enc_only: bool,
    enc_file: Option<PathBuf>,
    force: Option<PathBuf>,
    dump: bool,
    allow_generic_build: bool,
}

impl Options {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Option<Self>> {
        let args: Vec<String> = args.into_iter().collect();
        if args.is_empty() {
            return Err(Error::invalid(format!("usage: {USAGE}")));
        }
        if matches!(args[0].as_str(), "-h" | "--help") {
            return Ok(None);
        }
        if args[0] != "run" || args.len() < 4 {
            return Err(Error::invalid(format!("usage: {USAGE}")));
        }
        let mut o = Self {
            pack: PathBuf::from(&args[1]),
            audio: PathBuf::from(&args[2]),
            outdir: PathBuf::from(&args[3]),
            runs: 10,
            warmup: 1,
            max_new: 200,
            enc_only: false,
            enc_file: None,
            force: None,
            dump: false,
            allow_generic_build: false,
        };
        let mut i = 4usize;
        while i < args.len() {
            let flag = args[i].as_str();
            match flag {
                "--enc-only" => o.enc_only = true,
                "--dump" => o.dump = true,
                "--allow-generic-build" => o.allow_generic_build = true,
                "-h" | "--help" => return Ok(None),
                "--runs" | "--warmup" | "--max-new" | "--enc-file" | "--force" => {
                    i += 1;
                    let val = args.get(i).ok_or_else(|| Error::invalid(format!("missing value for {flag}")))?;
                    match flag {
                        "--runs" => {
                            o.runs = val.parse().map_err(|_| Error::invalid("invalid --runs"))?;
                            if o.runs == 0 {
                                return Err(Error::invalid("--runs must be >= 1"));
                            }
                        }
                        "--warmup" => {
                            o.warmup = val.parse().map_err(|_| Error::invalid("invalid --warmup"))?;
                        }
                        "--max-new" => {
                            o.max_new = val.parse().map_err(|_| Error::invalid("invalid --max-new"))?;
                            if o.max_new == 0 {
                                return Err(Error::invalid("--max-new must be >= 1"));
                            }
                        }
                        "--enc-file" => o.enc_file = Some(PathBuf::from(val)),
                        "--force" => o.force = Some(PathBuf::from(val)),
                        _ => unreachable!(),
                    }
                }
                _ => return Err(Error::invalid(format!("unknown option {flag}\nusage: {USAGE}"))),
            }
            i += 1;
        }
        if o.warmup.checked_add(o.runs).is_none() {
            return Err(Error::invalid("--warmup + --runs overflows"));
        }
        Ok(Some(o))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParsedSubmission {
    submission: Submission,
    from_env: bool,
    retired_split: bool,
}

fn parse_submission(mode: Option<&str>, split: Option<&str>) -> Result<ParsedSubmission> {
    match mode {
        Some("fast") => Ok(ParsedSubmission { submission: Submission::Fast, from_env: true, retired_split: false }),
        Some("legacy") => {
            Ok(ParsedSubmission { submission: Submission::Combined, from_env: true, retired_split: false })
        }
        Some("split") => {
            Ok(ParsedSubmission { submission: Submission::Automatic, from_env: true, retired_split: true })
        }
        Some(other) => Err(Error::invalid(format!("WHISPER_MODE must be fast, legacy, or split (got {other:?})"))),
        None => match split {
            Some("1") => {
                Ok(ParsedSubmission { submission: Submission::Automatic, from_env: true, retired_split: true })
            }
            Some("0") | None => {
                Ok(ParsedSubmission { submission: Submission::Automatic, from_env: false, retired_split: false })
            }
            Some(other) => Err(Error::invalid(format!("WHISPER_SPLIT must be 0 or 1 (got {other:?})"))),
        },
    }
}

fn parse_no_inplace(raw: Option<&str>) -> Result<bool> {
    match raw {
        Some("1") => Ok(true),
        Some("0") | None => Ok(false),
        Some(other) => Err(Error::invalid(format!("WHISPER_NO_INPLACE must be 0 or 1 (got {other:?})"))),
    }
}

fn env_spin_us() -> Result<u32> {
    match std::env::var("WHISPER_SPIN_US") {
        Ok(v) => v.parse::<u32>().map_err(|_| Error::invalid(format!("invalid WHISPER_SPIN_US={v:?}"))),
        Err(std::env::VarError::NotPresent) => Ok(dx_rt::DEFAULT_SPIN_US),
        Err(_) => Err(Error::invalid("invalid UTF-8 in WHISPER_SPIN_US")),
    }
}

fn env_threads() -> Result<usize> {
    for name in ["DX_HOST_THREADS", "OMP_NUM_THREADS"] {
        match std::env::var(name) {
            Ok(v) => {
                let n = v.parse::<usize>().map_err(|_| Error::invalid(format!("invalid {name}={v:?}")))?;
                if n == 0 {
                    return Err(Error::invalid(format!("{name} must be >= 1")));
                }
                return Ok(n);
            }
            Err(std::env::VarError::NotPresent) => continue,
            Err(_) => return Err(Error::invalid(format!("invalid UTF-8 in {name}"))),
        }
    }
    Ok(std::thread::available_parallelism().map_or(1, usize::from))
}

fn env_open_options() -> Result<WhisperOpenOptions> {
    let mode = std::env::var("WHISPER_MODE").ok();
    let split = std::env::var("WHISPER_SPLIT").ok();
    let parsed = parse_submission(mode.as_deref(), split.as_deref())?;
    if parsed.retired_split {
        eprintln!(
            "{TOOL}: split-session mode is retired; running encoder and decoder in one session (automatic submission)"
        );
    }
    let spin_us = env_spin_us()?;
    let threads = env_threads()?;
    let no_inplace = match std::env::var("WHISPER_NO_INPLACE") {
        Ok(v) => parse_no_inplace(Some(&v))?,
        Err(std::env::VarError::NotPresent) => false,
        Err(_) => return Err(Error::invalid("invalid UTF-8 in WHISPER_NO_INPLACE")),
    };
    let batch3_switch = PathSwitch::read(ENV_WHISPER_BATCH3);
    let fast_host_switch = PathSwitch::read(ENV_WHISPER_FAST_HOST);
    Ok(WhisperOpenOptions {
        submission: parsed.submission,
        submission_from_env: parsed.from_env,
        spin_us,
        threads,
        no_inplace,
        batch3_switch,
        fast_host_switch,
    })
}

fn write_f32_file(path: &Path, data: &[f32]) -> Result<()> {
    fs::write(path, bytemuck::cast_slice(data)).map_err(|e| Error::system(&format!("write {}", path.display()), &e))
}

fn read_forced_ids(path: &Path, vocab: usize, max_pos: usize) -> Result<Vec<i32>> {
    let text = fs::read_to_string(path).map_err(|e| Error::system(&format!("read {}", path.display()), &e))?;
    let ids: Vec<i32> = text
        .split_whitespace()
        .map(|tok| {
            tok.parse::<i32>().map_err(|_| Error::invalid(format!("invalid token ID {tok:?} in {}", path.display())))
        })
        .collect::<Result<_>>()?;
    if ids.len() < 2 {
        return Err(Error::invalid(format!("{} must contain at least 2 token IDs", path.display())));
    }
    if ids.len() - 1 > max_pos {
        return Err(Error::range(format!(
            "{} has {} forced decode steps, exceeding max_pos {max_pos}",
            path.display(),
            ids.len() - 1
        )));
    }
    if ids.iter().any(|&t| t < 0 || (t as usize) >= vocab) {
        return Err(Error::invalid(format!("token ID out of vocab range in {}", path.display())));
    }
    Ok(ids)
}

struct RunMeta {
    model: String,
    encoder_kind: EncoderKind,
    encoder_batch3: bool,
    residency: Residency,
    fast_only: bool,
    load_s: f64,
    threads: usize,
    prompt_tokens: usize,
    paths: Vec<dx_llm::paths::PathReceipt>,
}

fn run_and_write_outputs(
    o: &Options,
    meta: RunMeta,
    // One utterance, and whether its graphs ran with in-place I/O.
    mut run_one: impl FnMut(bool) -> Result<(UtteranceOutput, bool)>,
) -> Result<String> {
    let (mut t_mel, mut t_enc, mut t_ckv, mut t_dec, mut t_total) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut enc_fw, mut enc_host) = (Vec::new(), Vec::new());
    let (mut dec_fw, mut dec_host, mut dec_wall_npu, mut dec_fwb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut ckv_fw, mut ckv_host, mut ckv_wall) = (Vec::new(), Vec::new(), Vec::new());
    let (mut dec_calls, mut dec_ops, mut dec_steps, mut enc_calls) = (0usize, 0usize, 0usize, 0usize);
    let (mut enc_batch3_calls, mut enc_serial_calls) = (0usize, 0usize);
    let mut last_ids = Vec::new();
    let mut last_enc = Vec::new();
    let mut inplace_io = false;
    let mut dir_created = false;
    let mut ensure_outdir = || -> Result<()> {
        if !dir_created {
            fs::create_dir_all(&o.outdir).map_err(|e| Error::system(&format!("mkdir {}", o.outdir.display()), &e))?;
            dir_created = true;
        }
        Ok(())
    };

    let total_runs = o.warmup.checked_add(o.runs).ok_or_else(|| Error::invalid("--warmup + --runs overflows"))?;
    for run_idx in 0..total_runs {
        let do_dump = o.dump && run_idx == 0;
        let (out, inplace) = run_one(do_dump)?;
        inplace_io = inplace;
        if do_dump {
            ensure_outdir()?;
            if let Some(ref mel_cm) = out.mel_cm {
                write_f32_file(&o.outdir.join("mel.f32"), mel_cm)?;
            }
            for (i, layer) in out.enc_layers_dump.iter().enumerate() {
                write_f32_file(&o.outdir.join(format!("enc_layer{i}.f32")), layer)?;
            }
        }
        if run_idx == 0
            && let Some(ref lg) = out.forced_logits
        {
            ensure_outdir()?;
            write_f32_file(&o.outdir.join("forced_logits.f32"), lg)?;
        }
        if run_idx >= o.warmup {
            t_mel.push(out.mel_s);
            t_enc.push(out.encoder_s);
            enc_fw.push(out.encoder_npu_fw_s);
            enc_host.push(out.encoder_host_s);
            enc_calls = out.encoder_submissions;
            enc_batch3_calls = out.encoder_batch3_calls;
            enc_serial_calls = out.encoder_serial_calls;
            if !o.enc_only {
                t_ckv.push(out.crosskv_s);
                t_dec.push(out.decode_s);
                t_total.push(out.transcribe_s);
                dec_fw.push(out.decode_timer.npu_fw_s);
                dec_host.push(out.decode_timer.host_s);
                dec_wall_npu.push(out.decode_timer.npu_wall_s);
                dec_fwb.push(out.decode_timer.npu_fw_batch_s);
                ckv_fw.push(out.crosskv_timer.npu_fw_s);
                ckv_host.push(out.crosskv_timer.host_s);
                ckv_wall.push(out.crosskv_timer.npu_wall_s);
                dec_calls = out.decode_timer.calls;
                dec_ops = out.decode_timer.ops;
                dec_steps = out.decode_steps;
            }
        }
        last_ids = out.ids;
        last_enc = out.encoder_hidden;
    }

    ensure_outdir()?;
    if !o.enc_only {
        let mut line = String::new();
        for tok in &last_ids {
            line.push_str(&tok.to_string());
            line.push(' ');
        }
        line.push('\n');
        let ids_path = o.outdir.join("ids.txt");
        fs::write(&ids_path, line).map_err(|e| Error::system(&format!("write {}", ids_path.display()), &e))?;
    }
    write_f32_file(&o.outdir.join("encoder.f32"), &last_enc)?;

    let summary = WhisperRunSummary {
        tool: TOOL.to_owned(),
        model: meta.model,
        encoder_kind: meta.encoder_kind,
        encoder_batch3: meta.encoder_batch3,
        encoder_batch3_calls: enc_batch3_calls,
        encoder_serial_calls: enc_serial_calls,
        residency: meta.residency,
        fast_only: meta.fast_only,
        runs: o.runs,
        warmup: o.warmup,
        load_s: meta.load_s,
        threads: meta.threads,
        tokens: last_ids.len(),
        prompt_tokens: meta.prompt_tokens,
        enc_only: o.enc_only,
        inplace_io,
        decode_steps: dec_steps,
        decode_submissions: dec_calls,
        decode_graph_ops: dec_ops,
        encoder_submissions: enc_calls,
        t_mel,
        t_enc,
        t_ckv,
        t_dec,
        t_total,
        enc_fw,
        enc_host,
        dec_fw,
        dec_host,
        dec_wall_npu,
        dec_fwb,
        ckv_fw,
        ckv_host,
        ckv_wall,
        paths: meta.paths,
    };
    let json = format_timing_json(&summary);
    let timing_path = o.outdir.join("timing.json");
    fs::write(&timing_path, &json).map_err(|e| Error::system(&format!("write {}", timing_path.display()), &e))?;
    Ok(json)
}

fn run(o: Options) -> Result<()> {
    dx_llm::build_info::check(TOOL, o.allow_generic_build)?;
    let open_opts = env_open_options()?;

    // Validate audio, pack, and optional files before opening the DX-M1 card.
    let audio = read_audio_f32(&o.audio)?;
    let manifest = WhisperManifest::load(&o.pack)?;
    let enc_override = match &o.enc_file {
        Some(path) => Some(read_f32_file(path, Some(ENC_FRAMES * manifest.d))?),
        None => None,
    };
    let forced = match &o.force {
        Some(path) => Some(read_forced_ids(path, manifest.vocab, manifest.max_pos)?),
        None => None,
    };

    let mut runner = WhisperRunner::open(manifest, open_opts)?;
    let res = runner.residency();
    eprintln!(
        "loaded {} graphs, device bytes {}, load {:.6} s, threads {}",
        res.graphs,
        res.device_bytes,
        runner.load_s(),
        runner.threads()
    );
    for receipt in runner.paths() {
        eprintln!("{receipt}");
    }

    let meta = RunMeta {
        model: runner.manifest().model.clone(),
        encoder_kind: runner.manifest().encoder_kind,
        encoder_batch3: runner.batch3_active(),
        residency: runner.residency(),
        fast_only: runner.fast_only(),
        load_s: runner.load_s(),
        threads: runner.threads(),
        prompt_tokens: runner.manifest().prompt.len(),
        paths: runner.paths().to_vec(),
    };
    let json = run_and_write_outputs(&o, meta, |do_dump| {
        let out =
            runner.run_utterance(&audio, o.max_new, o.enc_only, enc_override.as_deref(), forced.as_deref(), do_dump)?;
        Ok((out, runner.inplace_io()))
    })?;
    print!("{json}");
    Ok(())
}

pub(crate) fn main() -> ExitCode {
    if version::printed(TOOL) {
        return ExitCode::SUCCESS;
    }
    let result = Options::parse(std::env::args().skip(1)).and_then(|opts| match opts {
        Some(o) => run(o),
        None => {
            println!("usage: {USAGE}");
            Ok(())
        }
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{TOOL}: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Option<Options>> {
        Options::parse(args.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn parses_published_model_card_command_line() {
        let o = parse(&["run", "pack", "speech.f32", "out", "--runs", "1", "--warmup", "0"]).unwrap().unwrap();
        assert_eq!(o.pack, PathBuf::from("pack"));
        assert_eq!(o.audio, PathBuf::from("speech.f32"));
        assert_eq!(o.outdir, PathBuf::from("out"));
        assert_eq!((o.runs, o.warmup, o.max_new), (1, 0, 200));
        assert!(!o.enc_only && !o.dump);

        let d = parse(&["run", "p", "a.f32", "o", "--enc-only", "--max-new", "32", "--dump"]).unwrap().unwrap();
        assert_eq!((d.runs, d.warmup, d.max_new, d.enc_only, d.dump), (10, 1, 32, true, true));

        assert!(parse(&["run", "p", "a.f32", "o", "--runs", "0"]).is_err());
        assert!(parse(&["run", "p", "a.f32", "o", "--max-new", "0"]).is_err());
        assert!(parse(&["run", "p", "a.f32"]).is_err());
        assert!(parse(&["bad", "p", "a.f32", "o"]).is_err());
        assert!(parse(&["--help"]).unwrap().is_none());
    }

    #[test]
    fn parses_whisper_mode_and_split_env() {
        assert_eq!(
            parse_submission(Some("fast"), None).unwrap(),
            ParsedSubmission { submission: Submission::Fast, from_env: true, retired_split: false }
        );
        assert_eq!(
            parse_submission(Some("legacy"), None).unwrap(),
            ParsedSubmission { submission: Submission::Combined, from_env: true, retired_split: false }
        );
        assert_eq!(
            parse_submission(Some("split"), None).unwrap(),
            ParsedSubmission { submission: Submission::Automatic, from_env: true, retired_split: true }
        );
        assert_eq!(
            parse_submission(None, Some("1")).unwrap(),
            ParsedSubmission { submission: Submission::Automatic, from_env: true, retired_split: true }
        );
        assert_eq!(
            parse_submission(None, Some("0")).unwrap(),
            ParsedSubmission { submission: Submission::Automatic, from_env: false, retired_split: false }
        );
        assert_eq!(
            parse_submission(None, None).unwrap(),
            ParsedSubmission { submission: Submission::Automatic, from_env: false, retired_split: false }
        );
        assert!(parse_submission(Some("bogus"), None).is_err());
        assert!(parse_submission(None, Some("2")).is_err());
    }

    #[test]
    fn parses_whisper_no_inplace_env() {
        assert!(!parse_no_inplace(None).unwrap());
        assert!(!parse_no_inplace(Some("0")).unwrap());
        assert!(parse_no_inplace(Some("1")).unwrap());
        for bad in ["", "2", "true", "false", " 1"] {
            assert!(parse_no_inplace(Some(bad)).is_err(), "must reject WHISPER_NO_INPLACE={bad:?}");
        }
    }

    #[test]
    fn error_status_on_one_of_three_cores_writes_no_output_files() {
        let outdir = std::env::temp_dir().join(format!("dx-open-whisper-err-{}", std::process::id()));
        let _ = fs::remove_dir_all(&outdir);
        fs::create_dir_all(&outdir).unwrap();
        let o = Options {
            pack: PathBuf::from("pack"),
            audio: PathBuf::from("speech.f32"),
            outdir: outdir.clone(),
            runs: 1,
            warmup: 0,
            max_new: 16,
            enc_only: false,
            enc_file: None,
            force: None,
            dump: true,
            allow_generic_build: false,
        };
        let meta = RunMeta {
            model: "whisper-test".to_owned(),
            encoder_kind: EncoderKind::ThreeCore,
            encoder_batch3: true,
            residency: Residency::default(),
            fast_only: true,
            load_s: 0.1,
            threads: 1,
            prompt_tokens: 2,
            paths: Vec::new(),
        };
        let err = run_and_write_outputs(&o, meta, |_dump| Err(Error::runtime("unexpected completion id=2 status=1")))
            .unwrap_err();
        assert!(err.message.contains("status=1"), "{err}");
        for file in ["ids.txt", "encoder.f32", "timing.json", "mel.f32", "enc_layer0.f32", "forced_logits.f32"] {
            assert!(!outdir.join(file).exists(), "output file {file} must not be written after a core error");
        }
        let _ = fs::remove_dir_all(&outdir);
    }

    #[test]
    fn warmup_plus_runs_overflow_is_rejected() {
        let max = usize::MAX.to_string();
        assert!(parse(&["run", "p", "a.f32", "o", "--warmup", &max, "--runs", "1"]).is_err());

        let o = Options {
            pack: PathBuf::from("pack"),
            audio: PathBuf::from("speech.f32"),
            outdir: std::env::temp_dir().join(format!("dx-open-whisper-ovf-{}", std::process::id())),
            runs: 1,
            warmup: usize::MAX,
            max_new: 16,
            enc_only: false,
            enc_file: None,
            force: None,
            dump: false,
            allow_generic_build: false,
        };
        let meta = RunMeta {
            model: "whisper-test".to_owned(),
            encoder_kind: EncoderKind::ThreeCore,
            encoder_batch3: true,
            residency: Residency::default(),
            fast_only: true,
            load_s: 0.1,
            threads: 1,
            prompt_tokens: 2,
            paths: Vec::new(),
        };
        assert!(run_and_write_outputs(&o, meta, |_dump| unreachable!("must fail before running")).is_err());
    }

    #[test]
    fn read_forced_ids_rejects_sequence_exceeding_max_pos() {
        let path = std::env::temp_dir().join(format!("dx-open-whisper-forced-{}.txt", std::process::id()));
        fs::write(&path, "1 2 3 4 5\n").unwrap();
        assert!(read_forced_ids(&path, 16, 4).is_ok());
        let err = read_forced_ids(&path, 16, 3).unwrap_err();
        assert_eq!(err.kind, dx_llm::ErrorKind::OutOfRange);
        let _ = fs::remove_file(&path);
    }
}
