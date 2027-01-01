// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::{register, write_oracle};
use dx_llm::resident::tts::{
    Decoder,
    prompt::{Conditioning, Voice},
};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

fn input(dir: &Path, case: &str) -> Vec<u32> {
    let ids = fs::read_to_string(dir.join(format!("{case}.json"))).unwrap();
    let array = ids.trim().strip_prefix('[').unwrap().strip_suffix(']').unwrap();
    array.split(',').map(|id| id.trim().parse().unwrap()).collect()
}

const CASES: [(&str, Voice); 2] = [("en_02", Voice::Serena), ("ko_02", Voice::Sohee)];

fn reference(case: &str, out: &[u8]) {
    let dir = PathBuf::from(std::env::var_os("TTS_KIT").unwrap()).join("fixtures").join(case);
    let expected: Vec<u8> = ["prompt_embeds.f32", "trailing.f32", "pad_embed.f32"]
        .into_iter()
        .flat_map(|name| fs::read(dir.join(name)).unwrap())
        .collect();
    assert_eq!(out.len(), expected.len());
    let mut peak = 0f64;
    for (i, (a, b)) in out.chunks_exact(4096).zip(expected.chunks_exact(4096)).enumerate() {
        let mut norm = 0.;
        let mut diff = 0.;
        for (&x, &y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            let x = f64::from(f32::from_le_bytes(x));
            let y = f64::from(f32::from_le_bytes(y));
            norm += y * y;
            diff += (x - y) * (x - y);
        }
        let error = (diff / norm).sqrt();
        assert!(error < 0.001, "{case} row {i} relative L2={error}");
        peak = peak.max(error);
    }
    println!("TTS {case} rows={} worst_row_rel_l2={peak:.9}", out.len() / 4096);
}

fn run(check: bool) {
    register();
    let root = PathBuf::from(std::env::var_os("TTS_PROMPT").unwrap());
    let dir = root.join("prompt");
    for (case, voice) in CASES {
        let mut ids = input(&dir, case);
        if check {
            assert!(Conditioning::load(&root, &ids[1..], voice).is_err());
            let first = std::mem::replace(&mut ids[3], 151936);
            assert!(Conditioning::load(&root, &ids, voice).is_err());
            ids[3] = first;
        }
        let (p, mut s, device) = Conditioning::load(&root, &ids, voice).unwrap();
        let start = Instant::now();
        let us = p.run(&mut s).unwrap();
        if check {
            let raw = p.diagnostic(&mut s).unwrap();
            let oracle = dir.join(format!("{case}.bin"));
            if write_oracle() {
                reference(case, &raw);
                fs::write(&oracle, &raw).unwrap();
            }
            let expected = fs::read(oracle).unwrap();
            assert_eq!(raw.len(), expected.len());
            assert_eq!(raw.iter().zip(expected).position(|(x, y)| *x != y), None, "first differing TTS text byte");
            println!("TTS {case} byte-check {}", raw.len());
        } else {
            println!(
                "TTS {case} device_bytes={device} wall_ms={:.3} firmware_us={us}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
}

#[test]
#[ignore = "requires Qwen3-TTS text and codec embeddings"]
fn tts_prompt_bytes() {
    run(true)
}
#[test]
#[ignore = "requires Qwen3-TTS text and codec embeddings"]
fn tts_prompt_speed() {
    run(false)
}

fn decode(check: bool) {
    register();
    let root = PathBuf::from(std::env::var_os("TTS_PROMPT").unwrap());
    let base = PathBuf::from(std::env::var_os("TTS_KIT").unwrap());
    let case = std::env::var("TTS_CASE").unwrap();
    let voice = CASES.into_iter().find(|&(key, _)| key == case).unwrap().1;
    let ids = input(&root.join("prompt"), &case);
    let graphs = base.join("export/graphs");
    let overlay = root.join("tts");
    let load = || Decoder::load_text(&graphs, &overlay, &root.join("prompt"), &ids, voice).unwrap();
    let decoder = load();
    let device = decoder.device_bytes;
    if check {
        let dir = base.join("fixtures").join(&case);
        let read = |name: &str| -> Vec<u16> {
            let raw = fs::read(dir.join(name)).unwrap();
            assert_eq!(raw.len(), 256);
            raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect()
        };
        let teacher = read("teacher.u16");
        let predicted = decoder.decode(8, Some(&teacher)).unwrap().predictions;
        let reference = read("fp32-argmax.u16");
        let matches = |talker| {
            predicted
                .iter()
                .zip(&reference)
                .enumerate()
                .filter(|(i, (x, y))| (*i % 16 == 0) == talker && x == y)
                .count()
        };
        println!("TTS text {case} FP32 talker={}/8 residual={}/120", matches(true), matches(false));
        let greedy = load().decode(16, None).unwrap().ids;
        let bytes: Vec<_> = predicted.iter().chain(&greedy).flat_map(|id| id.to_le_bytes()).collect();
        assert_eq!(bytes.len(), 768);
        let path = root.join("prompt").join(format!("{case}-codes.bin"));
        if write_oracle() {
            // Independently replay the calibrated, prepared-input path first.
            let prepared = || Decoder::load(&graphs, &overlay, &dir).unwrap();
            let p = prepared().decode(8, Some(&teacher)).unwrap().predictions;
            let g = prepared().decode(16, None).unwrap().ids;
            let baseline: Vec<_> = p.iter().chain(&g).flat_map(|id| id.to_le_bytes()).collect();
            let recorded = fs::read(overlay.join(format!("{case}.bin"))).unwrap();
            assert_eq!(baseline.len(), recorded.len());
            assert_eq!(baseline.iter().zip(recorded).position(|(a, b)| *a != b), None, "prepared-input decoder drift");
            let equal = p.iter().zip(&predicted).filter(|(a, b)| a == b).count();
            let common = g.iter().zip(&greedy).take_while(|(a, b)| a == b).count();
            println!(
                "TTS {case} prepared replay exact {} bytes, text versus prepared teacher={equal}/128 greedy common={common}/256",
                baseline.len()
            );
            assert!(matches(true) >= 6 && matches(false) >= 100, "unexpected text code drift");
            fs::write(&path, &bytes).unwrap();
        }
        let expected = fs::read(path).unwrap();
        assert_eq!(expected.len(), 768);
        assert_eq!(bytes.iter().zip(expected).position(|(a, b)| *a != b), None, "first differing TTS code byte");
        println!("TTS text {case} byte-check {}", bytes.len());
    } else {
        let codes = decoder.decode(16, None).unwrap();
        assert_eq!(codes.ids.len(), 256);
        println!(
            "TTS text {case} frames=16 device_bytes={device} wall_ms={:.3} firmware_us={}",
            codes.elapsed.as_secs_f64() * 1000.,
            codes.firmware_us
        );
    }
}

#[test]
#[ignore = "requires Qwen3-TTS graphs and prompt kit"]
fn tts_text_bytes() {
    decode(true)
}
#[test]
#[ignore = "requires Qwen3-TTS graphs and prompt kit"]
fn tts_text_speed() {
    decode(false)
}
