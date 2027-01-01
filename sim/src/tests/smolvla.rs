// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::register;
use dx_llm::resident::smolvla::Flow;
use std::{path::PathBuf, time::Instant};

fn run(check: bool) {
    register();
    let kit = PathBuf::from(std::env::var_os("SMOLVLA_FLOW").unwrap());
    let (flow, mut session) = Flow::load(&kit).unwrap();
    println!("device_bytes={}", flow.device_bytes);
    let reference = check.then(|| std::fs::read(kit.join("reference.bin")).unwrap());
    let mut data = Vec::new();
    let mut capture = |n: usize| {
        let off = data.len();
        data.resize(off + 4 * n, 0);
        off
    };
    let mut spans = Vec::new();
    if check {
        assert!(flow.sample(4).is_err());
        assert!(flow.condition(&mut session, 10, 0, None).is_err());
        for _ in 0..4 {
            for _ in 0..10 {
                spans.push(capture(72000));
                spans.push(capture(1600));
            }
            spans.push(capture(320));
        }
    } else {
        let (noise, v, p) = flow.sample(0).unwrap();
        flow.begin(&mut session, noise).unwrap();
        flow.condition(&mut session, 0, p, None).unwrap();
        flow.update(&mut session, v, None).unwrap();
        flow.finish(&mut session, None).unwrap();
    }
    let mut us = 0;
    let start = Instant::now();
    for i in 0..4 {
        let (noise, v, p) = flow.sample(i).unwrap();
        us += flow.begin(&mut session, noise).unwrap();
        for step in 0..10 {
            let pos = i * 21 + 2 * step;
            let diag = check.then(|| &mut data[spans[pos]..][..72000 * 4]);
            us += flow.condition(&mut session, step, p + (step * 36096 * 4) as u64, diag).unwrap().1;
            let diag = check.then(|| &mut data[spans[pos + 1]..][..1600 * 4]);
            us += flow.update(&mut session, v + (step * 1600 * 4) as u64, diag).unwrap();
        }
        let diag = check.then(|| &mut data[spans[i * 21 + 20]..][..320 * 4]);
        us += flow.finish(&mut session, diag).unwrap().1;
    }
    if let Some(raw) = reference {
        assert_eq!(data.len(), raw.len());
        assert_eq!(data.iter().zip(raw).position(|(x, y)| *x != y), None, "first differing byte");
        println!("flow trajectories=4 updates=40 bytes={}", data.len());
    } else {
        println!(
            "flow trajectories=4 updates=40 calls=292 wall_ms={:.3} firmware_us={us}",
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[test]
#[ignore = "requires SmolVLA flow kit"]
fn smolvla_flow_bytes() {
    run(true)
}

#[test]
#[ignore = "requires SmolVLA flow kit"]
fn smolvla_flow_speed() {
    run(false)
}
