// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A built Ling-3.0 pack against the publisher's layers in FP32, over whole Korean and English
//! chats. The reference never touches this crate's code or the pack, so a mistake the simulator
//! and the device share (a row order, the recurrent state, the router) shows here.
//!
//! `tests/data/ling3_fp32.json` holds each prompt (over 128 tokens) and its greedy FP32
//! continuation from inclusionAI/Ling-3.0-tiny (revision 9a98e35f) in PyTorch. The pack reads the
//! prompt and then the FP32 tokens, and has to rank each next FP32 token first; quantization may
//! flip a close call, so [`AGREE`] of them must. `dxcc-sim` needs hours for this;
//! `ling3_emulate.py serve` in dx-open-compiler gives the same bits in minutes, and `DXCC_SIM` may
//! be its socket.
//!
//! ```sh
//! LING3_PACK=/path/to/pack DXCC_SIM=/path/to/dxcc-sim cargo test --release -p dx-llm --test ling3_pack -- --ignored --nocapture
//! ```

use dx_llm::kernels::argmax;
use dx_llm::ling3::{runner::Runner, sim::open_sim};
use std::path::Path;

/// Share of FP32 tokens the pack has to rank first.
const AGREE: f64 = 0.9;

fn ids(v: &serde_json::Value) -> Vec<u32> {
    v.as_array().unwrap().iter().map(|t| u32::try_from(t.as_u64().unwrap()).unwrap()).collect()
}

fn cases() -> Vec<(String, Vec<u32>, Vec<u32>)> {
    let v: serde_json::Value = serde_json::from_str(include_str!("data/ling3_fp32.json")).unwrap();
    let one = |c: &serde_json::Value| (c["id"].as_str().unwrap().to_string(), ids(&c["prompt"]), ids(&c["fp32"]));
    v["cases"].as_array().unwrap().iter().map(one).collect()
}

#[test]
fn the_reference_has_long_korean_and_english_prompts() {
    for lang in ["ko-", "en-"] {
        assert!(cases().iter().any(|(id, p, t)| id.starts_with(lang) && p.len() > 128 && t.len() > 16), "{lang}");
    }
}

#[test]
#[ignore = "needs LING3_PACK (a full pack) and DXCC_SIM"]
fn a_pack_follows_the_fp32_text() {
    let var = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("set {n}"));
    let (pack, sim) = (var("LING3_PACK"), var("DXCC_SIM"));
    let one = |(id, prompt, fp32): &(String, Vec<u32>, Vec<u32>)| {
        let work = std::env::temp_dir().join(format!("dx-llm-ling3-pack-{}-{id}", std::process::id()));
        let (cfg, w, mut npu) = open_sim(Path::new(&pack), Path::new(&sim), &work, None).unwrap();
        let mut r = Runner::new(cfg, w, 1024, 2).unwrap();
        let (&last, head) = prompt.split_last().unwrap();
        for &t in head {
            r.step(&mut npu, t).unwrap();
        }
        let (mut next, mut same) = (last, 0);
        for &want in fp32 {
            same += usize::from(argmax(r.step(&mut npu, next).unwrap()) as u32 == want);
            next = want;
        }
        let _ = std::fs::remove_dir_all(&work);
        println!("{id}: {} prompt tokens, {same} of {} FP32 tokens ranked first", prompt.len(), fp32.len());
        same as f64 / fp32.len() as f64
    };
    let shares: Vec<f64> = std::thread::scope(|s| {
        let runs: Vec<_> = cases()
            .into_iter()
            .map(|c| {
                let one = &one;
                s.spawn(move || one(&c))
            })
            .collect();
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    });
    assert!(shares.iter().all(|&s| s >= AGREE), "FP32 tokens ranked first: {shares:.3?}, want {AGREE} in every case");
}
