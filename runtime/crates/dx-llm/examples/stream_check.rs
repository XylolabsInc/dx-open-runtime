// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Greedy decoding through the token callback on a DX-M1: the IDs handed to the callback must equal the
//! returned IDs and the `.tokens` file that `dx_open_llm` wrote for the same prompt and flags.
//! `cargo run --release -p dx-llm --example stream_check -- PACK GRAPHS PREFILL_DIR|- CTX MAX_NEW THREADS IDS TOKENS [IDS TOKENS ...]`.
//! Uses `--fast --fast-math --spin-us 2000 --ignore-eos` settings.

use dx_llm::driver::{GenerateOptions, generate_with, token_ids};
use dx_llm::sample::Mt19937_64;
use dx_llm::{DeviceOptions, Engine, Numerics, dense};
use dx_rt::Submission;
use std::ops::ControlFlow;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 8 || !a.len().is_multiple_of(2) {
        return Err("PACK GRAPHS PREFILL_DIR|- CTX MAX_NEW THREADS IDS TOKENS [IDS TOKENS ...]".into());
    }
    let prefill = (a[2] != "-").then(|| Path::new(&a[2]));
    let (context, max_new, threads): (usize, usize, usize) = (a[3].parse()?, a[4].parse()?, a[5].parse()?);
    let device = DeviceOptions { submission: Submission::Fast, spin_us: 2000, verify_shared_weights: false };
    let mut engine =
        dense::Decoder::with_prefill_options(Path::new(&a[0]), Path::new(&a[1]), prefill, context, true, device)?;
    let r = engine.residency();
    println!("stream_check graphs={} device_bytes={}", r.graphs, r.device_bytes);
    engine.set_numerics(Numerics::Fast);
    engine.set_threads(threads)?;
    let options = GenerateOptions { max_new, temperature: 0.0, stop_at_eos: false, prefill: prefill.is_some() };
    let mut failed = 0;
    for pair in a[6..].as_chunks::<2>().0 {
        let ids = std::fs::read_to_string(&pair[0])?;
        let prompt = token_ids(ids.lines().next().unwrap_or_default())?;
        let want = token_ids(&std::fs::read_to_string(&pair[1])?)?; // one ID per line
        let mut streamed = Vec::new();
        let returned = generate_with(&mut engine, &prompt, options, &mut Mt19937_64::new(0), &mut |id| {
            streamed.push(i64::from(id));
            ControlFlow::Continue(())
        })?;
        let returned: Vec<i64> = returned.into_iter().map(i64::from).collect();
        let ok = streamed.len() == max_new && streamed == returned && streamed == want;
        failed += usize::from(!ok);
        println!(
            "STREAM {} prompt {} streamed {} file {} {}",
            pair[0],
            prompt.len(),
            streamed.len(),
            want.len(),
            if ok { "EQUAL" } else { "DIFFERENT" }
        );
        // A run that is stopped from the callback must leave the engine ready: the same prompt again, cut after 3 IDs.
        let mut cut = Vec::new();
        generate_with(&mut engine, &prompt, options, &mut Mt19937_64::new(0), &mut |id| {
            cut.push(i64::from(id));
            if cut.len() == 3 { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        })?;
        let ok = cut.len() == 3 && want.starts_with(&cut);
        failed += usize::from(!ok);
        println!("STREAM_CUT {} {}", pair[0], if ok { "EQUAL" } else { "DIFFERENT" });
    }
    if failed > 0 {
        Err(format!("{failed} checks failed").into())
    } else {
        println!("STREAM_CHECK PASSED");
        Ok(())
    }
}
