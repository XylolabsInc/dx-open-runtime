// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{register, write_oracle};
use dx_llm::resident::tts::Decoder;
use std::{fs, path::PathBuf};

fn run(check: bool) {
    register();
    let root = PathBuf::from(std::env::var_os("TTS_KIT").unwrap());
    let overlay = PathBuf::from(std::env::var_os("TTS_RESIDENT").unwrap());
    let case = std::env::var("TTS_CASE").unwrap();
    assert!(matches!(case.as_str(), "en_02" | "ko_02"));
    let fixture = root.join("fixtures").join(&case);
    let read = |name: &str| -> Vec<u16> {
        let raw = fs::read(fixture.join(name)).unwrap();
        assert!(raw.len().is_multiple_of(2));
        raw.as_chunks::<2>().0.iter().map(|&p| u16::from_le_bytes(p)).collect()
    };
    let build = || Decoder::load(&root.join("export/graphs"), &overlay, &fixture).unwrap();
    let mut bytes = Vec::new();
    if check {
        let trace = build().decode(8, Some(&read("teacher.u16"))).unwrap();
        let hybrid: Vec<u16> = fs::read_to_string(fixture.join("sim-heads.tsv"))
            .unwrap()
            .lines()
            .map(|row| row.split_whitespace().nth(1).unwrap().parse().unwrap())
            .collect();
        for (name, reference) in [("FP32", read("fp32-argmax.u16")), ("hybrid", hybrid)] {
            assert_eq!(reference.len(), 128);
            assert_eq!(trace.predictions.len(), 128);
            let mut counts = [0usize; 2];
            for (i, (a, b)) in trace.predictions.iter().zip(reference).enumerate() {
                if *a == b {
                    counts[usize::from(i % 16 != 0)] += 1;
                }
            }
            println!("TTS {case} teacher versus {name}: talker={}/8 residual={}/120", counts[0], counts[1]);
            assert!(counts[0] >= 6 && counts[1] >= 100, "unexpected code drift");
        }
        bytes.extend(trace.predictions.iter().flat_map(|v| v.to_le_bytes()));
    }
    let decoder = build();
    let device = decoder.device_bytes;
    let codes = decoder.decode(16, None).unwrap();
    assert_eq!(codes.ids.len(), 256);
    if check {
        let old = read("sim-greedy.u16");
        let common = old.iter().zip(&codes.ids).take_while(|(a, b)| a == b).count();
        println!("TTS {case} greedy hybrid common prefix={common}/256");
        bytes.extend(codes.ids.iter().flat_map(|v| v.to_le_bytes()));
        let oracle = overlay.join(format!("{case}.bin"));
        if write_oracle() {
            fs::write(&oracle, &bytes).unwrap();
        }
        let expected = fs::read(oracle).unwrap();
        assert_eq!(bytes.len(), expected.len());
        assert_eq!(bytes.iter().zip(expected).position(|(a, b)| *a != b), None, "first differing code byte");
        println!("TTS {case} byte-check {}", bytes.len());
    } else {
        println!(
            "TTS {case} frames=16 device_bytes={device} wall_ms={:.3} firmware_us={}",
            codes.elapsed.as_secs_f64() * 1000.,
            codes.firmware_us
        );
    }
}

#[test]
#[ignore = "requires trained Qwen3-TTS pack and overlay"]
fn tts_resident_bytes() {
    run(true)
}
#[test]
#[ignore = "requires trained Qwen3-TTS pack and overlay"]
fn tts_resident_speed() {
    run(false)
}
