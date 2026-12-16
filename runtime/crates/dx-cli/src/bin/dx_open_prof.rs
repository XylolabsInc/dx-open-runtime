// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Offline roofline & hotspot analyzer CLI for DX-M1 Open Profiler Perfetto traces.

use dx_profiler::{GraphMeta, HostOpKind, Profiler, analyze_trace_json};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "dx_open_prof report <trace.json> [--json <summary.json>]
dx_open_prof demo [--out <trace.json>] [--json <summary.json>]
";

fn run(args: &[String]) -> Result<(), String> {
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print!("{USAGE}");
        return Ok(());
    }
    match args[1].as_str() {
        "report" => {
            let trace_path = args.get(2).ok_or_else(|| format!("missing <trace.json>\n{USAGE}"))?;
            let mut json_out: Option<PathBuf> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--json" => {
                        i += 1;
                        let val = args.get(i).ok_or_else(|| "missing value for --json".to_owned())?;
                        json_out = Some(PathBuf::from(val));
                    }
                    other => return Err(format!("unknown option: {other}\n{USAGE}")),
                }
                i += 1;
            }
            let raw = std::fs::read_to_string(trace_path).map_err(|e| format!("{trace_path}: {e}"))?;
            let summary = analyze_trace_json(&raw).map_err(|e| e.to_string())?;
            if let Some(path) = json_out {
                let text = serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?;
                std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            print!("{}", summary.format_table());
            Ok(())
        }
        "demo" => {
            let mut trace_out: Option<PathBuf> = None;
            let mut json_out: Option<PathBuf> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--out" => {
                        i += 1;
                        let val = args.get(i).ok_or_else(|| "missing value for --out".to_owned())?;
                        trace_out = Some(PathBuf::from(val));
                    }
                    "--json" => {
                        i += 1;
                        let val = args.get(i).ok_or_else(|| "missing value for --json".to_owned())?;
                        json_out = Some(PathBuf::from(val));
                    }
                    other => return Err(format!("unknown option: {other}\n{USAGE}")),
                }
                i += 1;
            }
            let prof = build_demo_trace();
            if let Some(path) = trace_out {
                prof.write_perfetto_json(&path).map_err(|e| e.to_string())?;
            }
            if let Some(path) = json_out {
                prof.write_summary_json(&path).map_err(|e| e.to_string())?;
            }
            print!("{}", prof.analyze().format_table());
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other}\n{USAGE}")),
    }
}

fn build_demo_trace() -> Profiler {
    let prof = Profiler::new("dx-m1-synthetic-decode");
    prof.set_poll_temperature(false);
    prof.set_resident_bytes(2_200_000_000);
    prof.register_graph(GraphMeta {
        name: "l00_ffn".into(),
        weight_bytes: 34_000_000,
        rmap_bytes: 512_000,
        input_bytes: 8_192,
        output_bytes: 8_192,
        commands: 480,
        is_batch: false,
        batch_graphs: 1,
    });
    prof.register_graph(GraphMeta {
        name: "l00_qkv".into(),
        weight_bytes: 12_000_000,
        rmap_bytes: 192_000,
        input_bytes: 8_192,
        output_bytes: 24_576,
        commands: 180,
        is_batch: false,
        batch_graphs: 1,
    });
    prof.register_graph(GraphMeta {
        name: "head_batch".into(),
        weight_bytes: 96_000_000,
        rmap_bytes: 768_000,
        input_bytes: 8_192,
        output_bytes: 512_000,
        commands: 960,
        is_batch: true,
        batch_graphs: 18,
    });

    let mut ts = 0.0;
    for tok in 0..8u32 {
        prof.record_host_op(HostOpKind::RmsNorm, "rms_norm", ts, 45.0, Some(0), Some(tok));
        ts += 45.0;
        prof.record_npu_call("l00_qkv", ts, 460.0, 380.0, false, 1, Some(tok));
        ts += 460.0;
        prof.record_host_op(HostOpKind::Rope, "qk_norm_rope", ts, 35.0, Some(0), Some(tok));
        ts += 35.0;
        prof.record_host_op(
            HostOpKind::Attention,
            "spin_kv_pool",
            ts,
            240.0 + f64::from(tok) * 8.0,
            Some(0),
            Some(tok),
        );
        ts += 240.0 + f64::from(tok) * 8.0;
        prof.record_npu_call("l00_ffn", ts, 1020.0, 940.0, false, 1, Some(tok));
        ts += 1020.0;
        prof.record_host_op(HostOpKind::OutlierMatvec, "outlier_k8", ts, 40.0, Some(0), Some(tok));
        ts += 40.0;
        prof.record_npu_call("head_batch", ts, 2950.0, 2720.0, true, 18, Some(tok));
        ts += 2950.0;
        prof.record_host_op(HostOpKind::Sampling, "sample", ts, 60.0, None, Some(tok));
        ts += 60.0;
        let step_ms = 4.85 + f64::from(tok) * 0.08;
        prof.record_token_step(tok, "decode", step_ms, 4.04, 4.43, 0.42, None, Some(53.0 + f64::from(tok) * 0.2));
    }
    prof
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("dx_open_prof: {e}");
            ExitCode::from(1)
        }
    }
}
