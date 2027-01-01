// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::register;
use dx_llm::resident::openpilot::Stream;
use std::{fs, path::PathBuf, time::Instant};

// Logical output views in graph order. Padding is not a model prediction.
const ROAD: &[(usize, usize)] = &[
    (0, 220),
    (256, 128),
    (512, 48),
    (768, 24),
    (1024, 48),
    (1280, 2112),
    (3584, 32),
    (3840, 1056),
    (5120, 576),
    (5888, 12),
    (6144, 2048),
    (8192, 3960),
    (12288, 32),
    (12544, 8),
];

fn run(stream: Stream, check: bool) {
    register();
    let dir = PathBuf::from(std::env::var_os("OPENPILOT_KIT").unwrap());
    let path = dir.join(stream.name());
    let (n, frame, label, views) = match stream {
        Stream::Road => (6, "imgs_u8", "outputs", ROAD),
        Stream::Cabin => (3, "input_img", "decoded", &[(0, 164)][..]),
    };
    let frames: Vec<_> = (0..n).map(|i| fs::read(path.join(format!("inputs/{frame}_{i}.bin"))).unwrap()).collect();
    let (model, mut session) = stream.load(&dir, n).unwrap();
    println!("{stream:?} device_bytes={}", model.device_bytes);
    let mut row = vec![0; model.output_bytes];
    if check {
        assert!(model.run(&mut session, n, &frames[0], &mut row).is_err());
        assert!(model.run(&mut session, 0, &frames[0][1..], &mut row).is_err());
    } else {
        model.run(&mut session, 0, &frames[0], &mut row).unwrap();
    }
    let (mut count, mut us, mut bytes) = (0, 0, 0);
    let start = Instant::now();
    for (i, rgb) in frames.iter().enumerate() {
        let (calls, elapsed) = model.run(&mut session, i, rgb, &mut row).unwrap();
        count += calls;
        us += elapsed;
        if check {
            let expected = fs::read(path.join(format!("expected/{label}_{i}.bin"))).unwrap();
            let mut cursor = 0;
            for &(at, len) in views {
                let actual = &row[at..at + len];
                let target = &expected[cursor..cursor + len];
                assert_eq!(
                    actual.iter().zip(target).position(|(a, b)| a != b),
                    None,
                    "{stream:?} frame={i} part={at} first differing byte"
                );
                cursor += len;
            }
            assert_eq!(cursor, expected.len());
            bytes += cursor;
        }
    }
    if check {
        println!("byte-check {stream:?} frames={n} bytes={bytes}");
    } else {
        println!(
            "{stream:?} frames={n} calls={count} wall_ms={:.3} firmware_us={us}",
            start.elapsed().as_secs_f64() * 1000.
        );
    }
}

#[test]
#[ignore = "requires the six-frame driving kit"]
fn openpilot_road_bytes() {
    run(Stream::Road, true)
}
#[test]
#[ignore = "requires the six-frame driving kit"]
fn openpilot_road_speed() {
    run(Stream::Road, false)
}
#[test]
#[ignore = "requires the three-frame monitoring kit"]
fn openpilot_cabin_bytes() {
    run(Stream::Cabin, true)
}
#[test]
#[ignore = "requires the three-frame monitoring kit"]
fn openpilot_cabin_speed() {
    run(Stream::Cabin, false)
}
