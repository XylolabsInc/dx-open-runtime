// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! `npu40-rt decide`: a state and questions in, one answer per question out.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};

use npu40_ext::{
    DispatchPhaseReport, MobiusAnswer, MobiusDecideReport, MobiusRequest, N40PackArchive,
    PackBackend, PackLlmOptions, PackLlmRunner, answers_from_logits, decision_vocab_size,
    schema::ArchFamily,
};
use serde::Serialize;

#[derive(clap::Args)]
pub struct Args {
    /// Path to the `.n40pack` of a decision model
    pack: PathBuf,
    /// Request as JSON: `{"state": [token ids], "questions": [{"type", "ids", "options"}]}`
    #[arg(long, required_unless_present = "requests")]
    request: Option<PathBuf>,
    /// Many requests as JSON Lines, answered in order with one line each; the pack is loaded once
    #[arg(long, value_name = "FILE", conflicts_with_all = ["request", "json"])]
    requests: Option<PathBuf>,
    /// Write one row of 255 little-endian f32 logits per question, before the temperature is applied
    /// (unused options: -1e9)
    #[arg(long, value_name = "PATH")]
    logits_out: Option<PathBuf>,
    /// Target PCIe NPU card device node
    #[arg(long, default_value = "/dev/npu40_0")]
    device: PathBuf,
    /// Run without a card on a stand-in that computes nothing
    #[arg(long, conflicts_with = "cpu_sim")]
    mock: bool,
    /// Run on the exact CPU simulator, without a card
    #[arg(long)]
    cpu_sim: bool,
    /// Number of 4 GiB LPDDR4X banks to stripe across
    #[arg(long, default_value_t = 4)]
    banks: usize,
    /// Most positions a request may take: the state and its longest question
    #[arg(long, default_value_t = 2048)]
    max_seq_len: usize,
    /// Per-dispatch timeout in milliseconds
    #[arg(long, default_value_t = PackLlmOptions::default().timeout_ms)]
    timeout_ms: u32,
    /// Print the whole report as JSON instead of one answer per line
    #[arg(long)]
    json: bool,
    /// Verbose layer-by-layer loading logs
    #[arg(long)]
    verbose: bool,
}

/// Whether `pack` holds a decision model, which answers questions and generates no text.
pub fn is_decision_pack(pack: &Path) -> Result<bool, String> {
    let reader = N40PackArchive::open(pack).map_err(|e| e.to_string())?;
    Ok(reader
        .xylo_ext()
        .xylo_arch
        .as_ref()
        .is_some_and(|arch| arch.family == ArchFamily::MobiusDecision))
}

pub fn run(args: &Args) -> Result<(), String> {
    if args.cpu_sim {
        npu40_ext::with_cpu_sim_device_order(|| decide(args))
    } else {
        decide(args)
    }
}

#[derive(Serialize)]
struct Usage {
    input_tokens: usize,
}

/// One request's answers and metrics. A struct, so that option names keep the request's order.
#[derive(Serialize)]
struct Output<'a> {
    answers: &'a [MobiusAnswer],
    usage: Usage,
    rows: usize,
    load_ms: f64,
    total_ms: f64,
    npu_ms: f64,
    ddr_allocated_mib: f64,
    dispatch: &'a DispatchPhaseReport,
}

impl<'a> Output<'a> {
    fn new(
        answers: &'a [MobiusAnswer],
        request: &MobiusRequest,
        report: &'a MobiusDecideReport,
    ) -> Self {
        Self {
            answers,
            usage: Usage {
                input_tokens: request.total_rows(),
            },
            rows: report.rows,
            load_ms: report.load_ms,
            total_ms: report.total_ms,
            npu_ms: report.npu_ms,
            ddr_allocated_mib: report.ddr_allocated_mib,
            dispatch: &report.dispatch,
        }
    }
}

/// Parse and check every request before any of them runs. Each comes with its place (file, and line
/// for JSON Lines), which starts every error about it.
fn parse_requests(
    path: &Path,
    bytes: &[u8],
    json_lines: bool,
    vocab_size: usize,
    max_seq_len: usize,
) -> Result<Vec<(String, MobiusRequest)>, String> {
    let parts: Vec<(String, &[u8])> = if json_lines {
        bytes
            .split(|b| *b == b'\n')
            .enumerate()
            .filter(|(_, line)| !line.trim_ascii().is_empty())
            .map(|(i, line)| (format!("{}, line {}", path.display(), i + 1), line))
            .collect()
    } else {
        vec![(path.display().to_string(), bytes)]
    };
    if parts.is_empty() {
        return Err(format!("{} holds no request", path.display()));
    }
    parts
        .into_iter()
        .map(|(place, part)| {
            let request =
                MobiusRequest::from_json_bytes(part).map_err(|e| format!("{place}: {e}"))?;
            request
                .check_vocab(vocab_size)
                .map_err(|e| format!("{place}: {e}"))?;
            if request.max_positions() > max_seq_len {
                return Err(format!(
                    "{place}: the request takes {} positions, more than --max-seq-len {max_seq_len}",
                    request.max_positions()
                ));
            }
            Ok((place, request))
        })
        .collect()
}

fn decide(args: &Args) -> Result<(), String> {
    if !is_decision_pack(&args.pack)? {
        return Err(format!(
            "{} is not a decision model; use `npu40-rt pack-llm`",
            args.pack.display()
        ));
    }
    let vocab_size = decision_vocab_size(&args.pack).map_err(|e| e.to_string())?;
    let path = args
        .requests
        .as_ref()
        .or(args.request.as_ref())
        .ok_or("--request or --requests is needed")?;
    let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let requests = parse_requests(
        path,
        &bytes,
        args.requests.is_some(),
        vocab_size,
        args.max_seq_len,
    )?;
    if let Some(path) = &args.logits_out {
        check_writable(path).map_err(|e| format!("writing {}: {e}", path.display()))?;
    }
    let backend = if args.cpu_sim {
        PackBackend::CpuSim
    } else if args.mock {
        PackBackend::Mock
    } else {
        PackBackend::Device(args.device.clone())
    };
    let opts = PackLlmOptions {
        backend,
        num_banks: args.banks,
        max_seq_len: args.max_seq_len,
        timeout_ms: args.timeout_ms,
        verbose: args.verbose,
        ..PackLlmOptions::default()
    };
    let mut runner = PackLlmRunner::load(&args.pack, opts).map_err(|e| e.to_string())?;
    let answered = answer_all(args, &mut runner, &requests);
    let closed = runner.shutdown().map_err(|e| e.to_string());
    drop(runner);
    let written = answered.and_then(|raw| match &args.logits_out {
        Some(path) => {
            std::fs::write(path, raw).map_err(|e| format!("writing {}: {e}", path.display()))
        }
        None => Ok(()),
    });
    match (written, closed) {
        (Err(e), Err(c)) => Err(format!("{e}; closing the card: {c}")),
        (written, closed) => written.and(closed),
    }
}

/// Open the output file before the first request, so that a bad path costs no run. An existing file
/// keeps its content, a new one is removed again.
fn check_writable(path: &Path) -> std::io::Result<()> {
    let existed = path.exists();
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    if existed {
        Ok(())
    } else {
        std::fs::remove_file(path)
    }
}

/// Answer the requests in order and print each one; returns the logits if they are to be written.
fn answer_all(
    args: &Args,
    runner: &mut PackLlmRunner,
    requests: &[(String, MobiusRequest)],
) -> Result<Vec<u8>, String> {
    let mut raw: Vec<u8> = Vec::new();
    for (place, request) in requests {
        let at = |e: &dyn std::fmt::Display| format!("{place}: {e}");
        let branches: Vec<&[u32]> = request.questions.iter().map(|q| q.ids.as_slice()).collect();
        let counts: Vec<usize> = request.questions.iter().map(|q| q.options.len()).collect();
        let (logits, report) = runner
            .decide_logits_with_report(&request.state, &branches, &counts)
            .map_err(|e| at(&e))?;
        if args.logits_out.is_some() {
            raw.extend(logits.iter().flat_map(|v| v.to_le_bytes()));
        }
        let decision = runner
            .decision_config()
            .ok_or("the pack has no decision_config.json")?;
        let answers = answers_from_logits(&logits, request, decision).map_err(|e| at(&e))?;
        if args.json || args.requests.is_some() {
            let out = Output::new(&answers, request, &report);
            let text = if args.json {
                serde_json::to_string_pretty(&out)
            } else {
                serde_json::to_string(&out)
            };
            println!("{}", text.map_err(|e| at(&e))?);
        } else {
            for answer in &answers {
                println!("{}", serde_json::to_string(answer).map_err(|e| at(&e))?);
            }
        }
    }
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"{"state":[1],"questions":[{"type":"choice","ids":[2],"options":["positive","neutral","negative"]}]}"#;

    #[test]
    fn json_output_keeps_the_order_of_the_options() {
        let request = MobiusRequest::from_json_bytes(GOOD.as_bytes()).unwrap();
        let answers = [MobiusAnswer::Choice {
            choice: "positive".into(),
            confidence: 0.5,
            probabilities: npu40_ext::OrderedMap(
                request.questions[0]
                    .options
                    .iter()
                    .map(|name| (name.clone(), 0.25))
                    .collect(),
            ),
        }];
        let report = MobiusDecideReport {
            rows: 2,
            load_ms: 0.0,
            total_ms: 0.0,
            npu_ms: 0.0,
            ddr_allocated_mib: 0.0,
            dispatch: DispatchPhaseReport::default(),
        };
        let out = Output::new(&answers, &request, &report);
        for text in [
            serde_json::to_string(&out).unwrap(),
            serde_json::to_string_pretty(&out).unwrap(),
        ] {
            let at = |name: &str| text.find(&format!("\"{name}\":")).unwrap();
            assert!(at("positive") < at("neutral") && at("neutral") < at("negative"));
        }
    }

    #[test]
    fn a_bad_line_is_named_before_anything_runs() {
        let path = Path::new("batch.jsonl");
        let parse = |text: &str, vocab| parse_requests(path, text.as_bytes(), true, vocab, 8);
        let token = GOOD.replace("[1]", "[99]");
        let twice = GOOD.replace("neutral", "positive");
        let long = GOOD.replace("[1]", "[1,1,1,1,1,1,1,1]");
        for (bad, part) in [
            (token.as_str(), "token ID 99"),
            (twice.as_str(), "more than once"),
            (long.as_str(), "--max-seq-len"),
            ("{bad", "request JSON"),
        ] {
            let err = parse(&format!("{GOOD}\n\n{bad}\n"), 64).unwrap_err();
            assert!(err.starts_with("batch.jsonl, line 3: "), "{err}");
            assert!(err.contains(part), "{err}");
            let err = parse_requests(Path::new("one.json"), bad.as_bytes(), false, 64, 8);
            let err = err.unwrap_err();
            assert!(err.starts_with("one.json: "), "{err}");
        }
        let good = parse(&format!("{GOOD}\n{GOOD}\n"), 64).unwrap();
        assert_eq!(good.len(), 2);
        assert_eq!(good[1].0, "batch.jsonl, line 2");
        assert!(parse("\n \n", 64).is_err());
    }
}
