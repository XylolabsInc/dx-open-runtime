// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::register;
use dx_llm::resident::ling3_moe::{Bank, CALLS};
use std::{path::PathBuf, time::Instant};

fn run(diagnostic: bool) {
    register();
    let base = PathBuf::from(std::env::var_os("LING3_KIT").unwrap());
    let overlay = PathBuf::from(std::env::var_os("LING3_DISPATCH").unwrap());
    let tables = std::env::var_os("LING3_TABLES").map(PathBuf::from);
    let start = Instant::now();
    let (bank, mut session) = Bank::load(&base, &overlay, tables.as_deref()).unwrap();
    println!("device_bytes={} load_ms={:.3}", bank.device_bytes, start.elapsed().as_secs_f64() * 1000.);
    let expected = diagnostic.then(|| std::fs::read(overlay.join("dense.bin")).unwrap());
    const STRIDE: usize = 64 + 6144;
    if let Some(raw) = &expected {
        assert_eq!(raw.len(), STRIDE * 23 * 8);
    } else {
        bank.forward(&mut session, 1, bank.sample(1, 0).unwrap()).unwrap();
    }
    let start = Instant::now();
    let mut us = 0;
    let mut count = 0;
    for layer in 1..=23 {
        for row in 0..8 {
            let step = bank.forward(&mut session, layer, bank.sample(layer, row).unwrap()).unwrap();
            us += step.firmware_us;
            if let Some(reference) = &expected {
                let bytes = bank.read_output(&mut session, &step).unwrap();
                let packet = &reference[count * STRIDE..(count + 1) * STRIDE];
                assert_eq!(step.ids, packet[..64], "dispatch layer {layer} row {row}");
                assert_eq!(
                    bytes.iter().zip(&packet[64..]).position(|(a, b)| a != b),
                    None,
                    "first differing byte in combined layer {layer} row {row}"
                );
            }
            count += 1;
        }
    }
    if diagnostic {
        println!("byte-check rows={count} bytes={}", count * STRIDE);
    } else {
        let wall = start.elapsed().as_secs_f64();
        println!(
            "routed_rows={count} calls={} wall_ms={:.3} rows_per_s={:.3} firmware_us={us}",
            count * CALLS,
            wall * 1000.,
            count as f64 / wall
        );
    }
}

#[test]
#[ignore = "requires all trained W4 banks and the dense reference"]
fn ling3_dispatch_bytes() {
    run(true)
}

#[test]
#[ignore = "requires all trained W4 banks"]
fn ling3_dispatch_speed() {
    run(false)
}
