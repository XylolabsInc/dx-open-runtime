// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::register;
use dx_llm::resident::ling3_mla::{Attention, CALLS};
use std::{path::PathBuf, time::Instant};

fn run(check: bool) {
    register();
    let kit = PathBuf::from(std::env::var_os("LING3_MLA").unwrap());
    let (mut att, mut session) = Attention::load(&kit).unwrap();
    println!("device_bytes={}", att.device_bytes);
    let oracle = check.then(|| std::fs::read(kit.join("reference.bin")).unwrap());
    if check {
        assert!(att.sample(8).is_err());
        assert!(att.attend(&mut session, 0).is_err());
    }
    let mut offset = 0;
    let mut us = 0;
    if !check {
        let (a, b) = att.sample(0).unwrap();
        att.prepare(&mut session, a).unwrap();
        att.attend(&mut session, b).unwrap();
        att.reset();
    }
    let start = Instant::now();
    for i in 0..8 {
        let (a, b) = att.sample(i).unwrap();
        us += att.prepare(&mut session, a).unwrap().1;
        if check {
            assert!(att.prepare(&mut session, a).is_err());
        }
        us += att.attend(&mut session, b).unwrap().1;
        if let Some(expected) = &oracle {
            let raw = att.read_step(&mut session).unwrap();
            let chunk = &expected[offset..offset + raw.len()];
            assert_eq!(raw.iter().zip(chunk).position(|(a, b)| a != b), None, "MLA step {i} first byte");
            offset += raw.len();
        }
    }
    if let Some(expected) = oracle {
        assert_eq!(offset, expected.len());
        att.reset();
        let (a, b) = att.sample(0).unwrap();
        att.prepare(&mut session, a).unwrap();
        att.attend(&mut session, b).unwrap();
        assert!(expected.starts_with(&att.read_step(&mut session).unwrap()));
        println!("byte-check MLA steps=8 bytes={offset}");
    } else {
        println!(
            "MLA steps=8 calls={} wall_ms={:.3} firmware_us={us}",
            8 * CALLS,
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[test]
#[ignore = "requires Ling MLA trained rows and reference"]
fn ling3_mla_bytes() {
    run(true)
}

#[test]
#[ignore = "requires Ling MLA trained rows"]
fn ling3_mla_speed() {
    run(false)
}
