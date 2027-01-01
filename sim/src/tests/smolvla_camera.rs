// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::register;
use dx_llm::resident::smolvla_camera::{Camera, RGB};
use std::{path::PathBuf, time::Instant};

fn run(check: bool) {
    register();
    let dir = PathBuf::from(std::env::var_os("SMOLVLA_CAMERA").unwrap());
    let input = std::fs::read(dir.join("rgb.bin")).unwrap();
    assert_eq!(input.len(), 8 * RGB);
    let oracle = check.then(|| std::fs::read(dir.join("reference.bin")).unwrap());
    let (camera, mut session) = Camera::load(&dir).unwrap();
    println!("device_bytes={}", camera.device_bytes);
    assert_eq!(camera.calls(), 81);
    if check {
        assert!(camera.encode(&mut session, &input[..RGB - 1]).is_err());
    } else {
        camera.encode(&mut session, &input[..RGB]).unwrap();
    }
    let mut offset = 0;
    let mut us = 0;
    let start = Instant::now();
    for (i, rgb) in input.chunks_exact(RGB).enumerate() {
        us += camera.encode(&mut session, rgb).unwrap().1;
        if let Some(expected) = &oracle {
            let raw = camera.read_features(&mut session).unwrap();
            let chunk = &expected[offset..offset + raw.len()];
            assert_eq!(raw.iter().zip(chunk).position(|(a, b)| a != b), None, "camera {i} first differing byte");
            offset += raw.len();
        }
    }
    if let Some(expected) = oracle {
        assert_eq!(offset, expected.len());
        println!("byte-check camera frames=8 bytes={offset}");
    } else {
        println!(
            "camera frames=8 calls={} wall_ms={:.3} firmware_us={us}",
            8 * camera.calls(),
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[test]
#[ignore = "requires the trained SmolVLA camera kit"]
fn smolvla_camera_bytes() {
    run(true)
}

#[test]
#[ignore = "requires the trained SmolVLA camera kit"]
fn smolvla_camera_speed() {
    run(false)
}
