// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::register;
use dx_llm::resident::smolvla_prefix::{CALLS, Prefix};
use std::{fs, path::PathBuf, time::Instant};
fn run(check: bool) {
    register();
    let root = PathBuf::from(std::env::var_os("SMOLVLA_RESIDENT").unwrap());
    let dir = root.join("prefix");
    let (prefix, mut s) = Prefix::load(&root).unwrap();
    let raw = fs::read(dir.join("tokens.bin")).unwrap();
    assert_eq!(raw.len(), 48);
    let tokens: Vec<_> = raw.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect();
    let state = fs::read(dir.join("state.bin")).unwrap();
    assert_eq!(state.len(), 24);
    let mut packet = [0; 256];
    packet[..24].copy_from_slice(&state);
    assert!(prefix.project(&mut s, &[49280; 12], None).is_err());
    println!("device_bytes={}", prefix.device_bytes);
    prefix.project(&mut s, &tokens, None).unwrap();
    let start = Instant::now();
    let (_, us) = prefix.project(&mut s, &tokens, Some(&packet)).unwrap();
    if check {
        let result = prefix.diagnostic(&mut s).unwrap();
        let reference = fs::read(dir.join("reference.bin")).unwrap();
        assert_eq!(reference.len(), result.len());
        assert_eq!(result.iter().zip(reference).position(|(a, b)| *a != b), None, "first differing QKV byte");
        println!("byte-check text and state projection bytes={}", result.len());
    } else {
        println!("prefix calls={CALLS} wall_ms={:.3} firmware_us={us}", start.elapsed().as_secs_f64() * 1000.);
    }
}
#[test]
#[ignore = "requires SmolVLA state and prompt replay"]
fn smolvla_prefix_bytes() {
    run(true)
}
#[test]
#[ignore = "requires SmolVLA state and prompt replay"]
fn smolvla_prefix_speed() {
    run(false)
}
