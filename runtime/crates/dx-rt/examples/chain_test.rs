// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `EXEC_CHAIN` hardware check (dxm1-open 3.2). Runs graphs G0..Gn-1 as one chain and as
//! separate `EXEC_SYNC` calls with the output carried through the host, and compares the
//! final output bytes. Each graph's input size must equal the previous graph's output size.
//! Also checks that a chain with a plain plan, or a chain of one, is refused before any
//! transfer.
//!
//! `--expect-fault`: run with `dxrt_driver fast_fault=1` armed. The first call must fail with
//! EPROTO and the next call on the same file with EIO (the session ends, the device is not
//! fenced); the test then stops.
//!
//! ```sh
//! cargo run --release --example chain_test -- --rounds 20 G0.dxnn G1.dxnn [G2.dxnn ...]
//! ```
mod common;

use common::{FNV_SEED, PAGE, Raw, Result, align_page, fail, fnv, model, strerror};
use dx_uapi::{Chain, EXTENSION_VERSION, FEATURE_CHAIN, FastGraph, MAX_CHAIN, Plan, SKIP_IN, SKIP_OUT};
use std::process::ExitCode;

struct Graph {
    model: dxnn::Model,
    cmd_offset: u32,
    weight_offset: u32,
}

/// Completion records `0..count`: nonzero request id, status 0, this process, model type 0.
fn check(raw: &Raw, count: usize) -> Result<()> {
    for i in 0..count {
        let r = raw.response(i);
        if r.status != 0 || r.req_id == 0 || r.proc_id != std::process::id() || r.model_type != 0 {
            return Err(format!("bad completion {i}"));
        }
    }
    Ok(())
}

fn run() -> Result<u8> {
    let (mut rounds, mut expect_fault, mut paths) = (10usize, false, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--rounds" => rounds = args.next().and_then(|v| v.parse().ok()).ok_or("--rounds needs a number")?,
            "--expect-fault" => expect_fault = true,
            _ => paths.push(a),
        }
    }
    let n = paths.len();
    if !(2..=MAX_CHAIN).contains(&n) {
        return Err("need 2..8 graphs".into());
    }
    let mut raw = Raw::open()?;
    let ext = raw.dev.fast_caps_v2().map_err(fail("FAST_CAPS_V2"))?;
    if ext.version != EXTENSION_VERSION || ext.features & FEATURE_CHAIN == 0 {
        return Err("EXEC_CHAIN not supported".into());
    }
    let mut graphs: Vec<Graph> = Vec::with_capacity(n);
    let (mut top, mut arena_end, mut window) = (raw.info.mem_size, PAGE, PAGE);
    let mut offset = vec![PAGE as u32; n];
    for (i, path) in paths.iter().enumerate() {
        let (mut file, m) = model(path)?;
        if i > 0 {
            if m.input_bytes != graphs[i - 1].model.output_bytes {
                return Err(format!("graph {i} input differs from previous output"));
            }
            offset[i] = offset[i - 1] + graphs[i - 1].model.input_bytes;
        }
        let (input, arena) = (u64::from(m.input_bytes), u64::from(m.output_arena));
        arena_end = arena_end.max(u64::from(offset[i]) + input + arena).max(PAGE + input + arena);
        window = window.max(align_page(PAGE + input + u64::from(m.output_bytes)));
        top -= align_page(u64::from(m.weight.size));
        let weight_offset = top as u32;
        top -= align_page(u64::from(m.rmap.size));
        let cmd_offset = top as u32;
        raw.upload(&mut file, m.rmap, cmd_offset)?;
        raw.upload(&mut file, m.weight, weight_offset)?;
        graphs.push(Graph { model: m, cmd_offset, weight_offset });
    }
    if arena_end > top {
        return Err("arena overlaps weights or commands".into());
    }
    raw.schedule(0)?;
    raw.dev.map_window(window as usize).map_err(fail("mmap"))?;

    // Slots 0..n-1: the chain. Slots 100..: the same graphs as plain plans.
    for (i, g) in graphs.iter().enumerate() {
        let m = &g.model;
        for chained in [true, false] {
            let mut plan = Plan {
                slot: if chained { i as u32 } else { 100 + i as u32 },
                count: 1,
                spin_us: 2000,
                input_offset: if chained { offset[i] } else { PAGE as u32 },
                input_bytes: m.input_bytes,
                ..Plan::default()
            };
            if chained {
                plan.flags = if i > 0 { SKIP_IN } else { 0 } | if i + 1 < n { SKIP_OUT } else { 0 };
            }
            plan.graph[0] = FastGraph {
                cmd_offset: g.cmd_offset,
                commands: m.commands,
                weight_offset: g.weight_offset,
                weight_bytes: m.weight.size,
                output_bytes: m.output_bytes,
                output_arena: m.output_arena,
            };
            raw.dev.install_plan(&plan, None).map_err(fail("FAST_PLAN"))?;
        }
    }
    // Refusals: a plain plan inside a chain, and a chain of one.
    let mut chain = Chain { count: n as u32, ..Chain::default() };
    for (i, s) in chain.slots[..n].iter_mut().enumerate() {
        *s = i as u32;
    }
    let mut bad = chain;
    bad.slots[n - 1] = 100 + n as u32 - 1;
    if raw.dev.exec_chain(&bad).err().and_then(|e| e.raw_os_error()) != Some(libc::EINVAL) {
        return Err("chain with a plain plan was not refused".into());
    }
    let one = Chain { count: 1, ..Chain::default() };
    if raw.dev.exec_chain(&one).err().and_then(|e| e.raw_os_error()) != Some(libc::EINVAL) {
        return Err("chain of one was not refused".into());
    }
    if expect_fault {
        let first = raw.dev.exec(100, false).err();
        let second = raw.dev.exec(100, false).err();
        let text = |e: &Option<std::io::Error>| e.as_ref().map_or_else(|| "ok".to_owned(), strerror);
        println!("fault first={} second={}", text(&first), text(&second));
        let code = |e: &Option<std::io::Error>| e.as_ref().and_then(std::io::Error::raw_os_error);
        return Ok(u8::from(!(code(&first) == Some(libc::EPROTO) && code(&second) == Some(libc::EIO))));
    }
    let in0 = graphs[0].model.input_bytes as usize;
    let last_in = graphs[n - 1].model.input_bytes as usize;
    let last_out = graphs[n - 1].model.output_bytes as usize;
    let page = PAGE as usize;
    let mut input = vec![0u8; in0];
    let (mut seed, mut hash) = (0x9e37_79b9_7f4a_7c15u64, FNV_SEED);
    for r in 0..rounds {
        for b in &mut input {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = seed as u8;
        }
        // Reference: each graph alone, the output carried through host memory.
        let mut reference = input.clone();
        for (i, g) in graphs.iter().enumerate() {
            let (gi, go) = (g.model.input_bytes as usize, g.model.output_bytes as usize);
            raw.dev.window_mut()[page..page + gi].copy_from_slice(&reference);
            raw.dev.exec(100 + i as u32, false).map_err(fail("EXEC_SYNC"))?;
            check(&raw, 1)?;
            reference = raw.dev.window()[page + gi..page + gi + go].to_vec();
        }
        let w = raw.dev.window_mut();
        w[page..].fill(0);
        w[page..page + in0].copy_from_slice(&input);
        raw.dev.exec_chain(&chain).map_err(fail("EXEC_CHAIN"))?;
        check(&raw, n)?;
        let got = &raw.dev.window()[page + last_in..page + last_in + last_out];
        if got != reference.as_slice() {
            let k = got.iter().zip(&reference).take_while(|(a, b)| a == b).count();
            return Err(format!("chain output differs at byte {k} in round {r}"));
        }
        hash = fnv(got, hash);
    }
    println!("chain graphs={n} rounds={rounds} bytes={last_out} refusals=ok chain=byte-exact hash={hash:016x}");
    Ok(0)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("chain_test: {e}");
            ExitCode::from(1)
        }
    }
}
