// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run GR00T-N1.7 observations with host FP32 projections, or, given a directory of graphs instead of
//! `LINEAR.f32`, with those graphs computed on the CPU as the card would.
//!
//! `cargo run --release --example gr00t_host -- PACK LINEAR.f32 OUT_DIR CASE.g17obs...`
//!
//! Cases are `DXG17OB1` or `DXG17OB2` files. Each case writes `OUT_DIR/NAME.actions.f32` and prints its stage times.
//!
//! With `--record` before `PACK`, every graph submission of a case goes to a call list in
//! `OUT_DIR/NAME.calls`. With `--replay`, the last arguments are such directories instead of cases:
//! their calls are submitted again and the outputs compared.

use dx_llm::call_list::{CallList, Part, ReplayOptions};
use dx_llm::vla::{Gr00t, InferenceOptions, Weights};
use std::path::PathBuf;

fn main() -> Result<(), String> {
    let mut args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let mode = args.first().and_then(|a| a.to_str()).filter(|a| a.starts_with("--")).map(str::to_owned);
    if mode.is_some() {
        args.remove(0);
    }
    let (record, replay) = match mode.as_deref() {
        None => (false, false),
        Some("--record") => (true, false),
        Some("--replay") => (false, true),
        Some(other) => return Err(format!("unknown option {other}")),
    };
    let [pack, linear, out, cases @ ..] = args.as_slice() else {
        return Err(
            "usage: gr00t_host [--record|--replay] PACK LINEAR.f32|GRAPH_DIR OUT_DIR CASE.g17obs|CALLS_DIR...".into()
        );
    };
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut model =
        Gr00t::open(pack, if linear.is_dir() { Weights::Emulated(linear) } else { Weights::HostFp32(linear) })
            .map_err(|e| e.to_string())?;
    println!("open {:.1} s", t0.elapsed().as_secs_f64());
    if replay {
        for dir in cases {
            let calls = CallList::open(dir).map_err(|e| e.to_string())?.calls().len();
            let report = model.replay(dir, ReplayOptions::default(), None).map_err(|e| e.to_string())?;
            let parts = Part::ALL.map(|p| format!("{p} {:.0} ms", report.part(p).wall_ms()));
            println!("{}: {calls} calls, no difference; {}", dir.display(), parts.join(", "));
        }
        return Ok(());
    }
    for case in cases {
        let (obs, _) = model.observation(case).map_err(|e| e.to_string())?;
        let name = case.file_stem().unwrap().to_string_lossy();
        let options = InferenceOptions::default();
        let chunk = if record {
            model.infer_recorded(&obs, options, &out.join(format!("{name}.calls")))
        } else {
            model.infer(&obs, options)
        }
        .map_err(|e| e.to_string())?;
        let bytes: Vec<u8> = chunk.actions.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{name}.actions.f32")), bytes).map_err(|e| e.to_string())?;
        let stages: Vec<String> =
            chunk.timings.iter().map(|t| format!("{:?} {:.0} ms", t.stage, t.time.wall)).collect();
        println!("{name}: {}", stages.join(", "));
    }
    Ok(())
}
