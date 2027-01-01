// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::register;
use dx_llm::resident::ling3_kda::{CALLS, Mixer};
use std::{path::PathBuf, time::Instant};

fn run(check: bool) {
    register();
    let kit = PathBuf::from(std::env::var_os("LING3_KDA").unwrap());
    let (mixer, mut session) = Mixer::load(&kit).unwrap();
    println!("device_bytes={}", mixer.device_bytes);
    let oracle = check.then(|| std::fs::read(kit.join("reference.bin")).unwrap());
    let mut offset = 0;
    let mut us = 0;
    if !check {
        mixer.step(&mut session, mixer.sample(0).unwrap()).unwrap();
        mixer.reset(&mut session).unwrap();
    }
    let start = Instant::now();
    for i in 0..8 {
        us += mixer.step(&mut session, mixer.sample(i).unwrap()).unwrap().1;
        if let Some(expected) = &oracle {
            let raw = mixer.read_step(&mut session).unwrap();
            let chunk = &expected[offset..offset + raw.len()];
            assert_eq!(raw.iter().zip(chunk).position(|(a, b)| a != b), None, "KDA step {i} first byte");
            offset += raw.len();
        }
    }
    if let Some(expected) = oracle {
        assert_eq!(offset, expected.len());
        mixer.reset(&mut session).unwrap();
        mixer.step(&mut session, mixer.sample(0).unwrap()).unwrap();
        assert!(expected.starts_with(&mixer.read_step(&mut session).unwrap()));
        println!("byte-check KDA steps=8 bytes={offset}");
    } else {
        println!(
            "KDA steps=8 calls={} wall_ms={:.3} firmware_us={us}",
            8 * CALLS,
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[test]
#[ignore = "requires Ling KDA trained rows and reference"]
fn ling3_kda_bytes() {
    run(true)
}

#[test]
#[ignore = "requires Ling KDA trained rows"]
fn ling3_kda_speed() {
    run(false)
}
