// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::{SIMULATED, register};
use dx_llm::resident::ling3_full::Decoder;
use std::{fs, path::PathBuf, time::Instant};

const WIDTH: usize = 157184;
fn quality(case: &str, raw: &[u8]) {
    let file = PathBuf::from(std::env::var_os("LING3_REFERENCE").unwrap()).join(format!("{case}.logits.f32"));
    let reference = fs::read(file).unwrap();
    assert_eq!(reference.len(), 8 * 4 * WIDTH);
    let hybrid =
        if case == "w0" { [220, 2, 220, 355, 13, 1812, 198, 198] } else { [220, 16, 11, 220, 220, 17, 11, 11] };
    fn log_probs(data: &[u8]) -> (usize, Vec<f64>) {
        let mut x: Vec<_> = data.chunks_exact(4).map(|p| f32::from_le_bytes(p.try_into().unwrap()) as f64).collect();
        assert!(x.iter().all(|p| p.is_finite()));
        let top = (0..WIDTH).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
        let z = x[top] + x.iter().map(|v| (v - x[top]).exp()).sum::<f64>().ln();
        x.iter_mut().for_each(|p| *p -= z);
        (top, x)
    }
    let (mut kl, mut same, mut prior) = (0., 0, 0);
    for (i, (p, q)) in reference.chunks_exact(4 * WIDTH).zip(raw.chunks_exact(4 + 4 * WIDTH)).enumerate() {
        let id = u32::from_le_bytes(q[..4].try_into().unwrap()) as usize;
        let (a, p) = log_probs(p);
        let (b, q) = log_probs(&q[4..]);
        assert_eq!(id, b, "argmax mismatch at {i}");
        let d = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum::<f64>();
        println!("{case} step={i} fp32={a} selected={b} kl={d:.7}");
        kl += d;
        same += usize::from(a == b);
        prior += usize::from(b == hybrid[i]);
    }
    println!("{case} top1={same}/8 previous_top1={prior}/8 mean_kl={:.8}", kl / 8.);
    assert!(kl.is_finite());
}

fn run(check: bool) {
    register();
    let base = PathBuf::from(std::env::var_os("LING3_KIT").unwrap());
    let root = PathBuf::from(std::env::var_os("LING3_RESIDENT").unwrap());
    let case = std::env::var("LING3_CASE").unwrap();
    assert!(matches!(case.as_str(), "w0" | "w3"));
    let path = root.join("full").join(&case);
    let raw = fs::read(path.with_extension("ids")).unwrap();
    assert_eq!(raw.len(), 32);
    let ids: Vec<_> = raw.chunks_exact(4).map(|r| u32::from_le_bytes(r.try_into().unwrap())).collect();
    let start = Instant::now();
    let (mut model, mut s) = Decoder::load(&base, &root).unwrap();
    println!("device_bytes={} load_ms={:.3}", model.device_bytes, start.elapsed().as_secs_f64() * 1000.);
    assert!(model.step(&mut s, 157183, true).is_err());
    let mut bytes = Vec::new();
    let mut calls = 0;
    let mut us = 0;
    let start = Instant::now();
    for id in ids {
        let step = model.step(&mut s, id, true).unwrap();
        calls += step.calls;
        us += step.firmware_us;
        if check {
            bytes.extend(step.token.unwrap().to_le_bytes());
            bytes.extend(model.diagnostic_logits(&mut s).unwrap());
        }
    }
    if check {
        let fixture = path.with_extension("bin");
        if SIMULATED && std::env::var("LING3_WRITE_FULL").as_deref() == Ok("1") {
            quality(&case, &bytes);
            fs::write(fixture, &bytes).unwrap();
        } else {
            let reference = fs::read(fixture).unwrap();
            assert_eq!(reference.len(), 8 * (4 + 4 * WIDTH));
            assert_eq!(bytes.len(), reference.len());
            assert_eq!(bytes.iter().zip(reference).position(|(a, b)| *a != b), None, "first different byte");
            println!("byte-check {case} steps=8 bytes={}", bytes.len());
        }
    } else {
        let wall = start.elapsed().as_secs_f64();
        println!(
            "{case} teacher_forced=8 calls={calls} wall_ms={:.3} steps_per_s={:.3} firmware_us={us}",
            wall * 1000.,
            8. / wall
        );
    }
}
#[test]
#[ignore = "requires Ling kit, resident overlay and parity rows"]
fn ling3_full_bytes() {
    run(true)
}
#[test]
#[ignore = "requires Ling kit and resident overlay"]
fn ling3_full_speed() {
    run(false)
}

/// Warm state by consuming the prompt without reading back intermediate
/// logits, then feed the winner of each step into the next step.
fn generate(check: bool) {
    register();
    let base = PathBuf::from(std::env::var_os("LING3_KIT").unwrap());
    let root = PathBuf::from(std::env::var_os("LING3_RESIDENT").unwrap());
    let path = root.join("full/w0.ids");
    let raw = fs::read(path).unwrap();
    let prompt: Vec<_> = raw[..16].chunks_exact(4).map(|r| u32::from_le_bytes(r.try_into().unwrap())).collect();
    let (mut model, mut s) = Decoder::load(&base, &root).unwrap();
    let mut last = None;
    let mut calls = 0;
    let mut us = 0;
    let prefill = Instant::now();
    for (i, id) in prompt.into_iter().enumerate() {
        let step = model.step(&mut s, id, i == 3).unwrap();
        assert_eq!(step.token.is_some(), i == 3);
        calls += step.calls;
        us += step.firmware_us;
        last = step.token;
    }
    let elapsed = prefill.elapsed().as_secs_f64();
    let mut winner = last.unwrap();
    let mut tokens = [0u32; 5];
    tokens[0] = winner;
    let mut count = 0;
    let mut decode_calls = 0;
    let mut decode_us = 0;
    let decode = Instant::now();
    for _ in 0..4 {
        if !model.accepts(winner) {
            break;
        }
        let step = model.step(&mut s, winner, true).unwrap();
        winner = step.token.unwrap();
        decode_calls += step.calls;
        decode_us += step.firmware_us;
        count += 1;
        if check {
            tokens[count] = winner;
        }
    }
    let wall = decode.elapsed().as_secs_f64();
    assert!(count > 0);
    if check {
        let fixture = root.join("full/greedy.bin");
        let bytes: Vec<_> = tokens[..=count].iter().flat_map(|t| t.to_le_bytes()).collect();
        if SIMULATED && std::env::var("LING3_WRITE_FULL").as_deref() == Ok("1") {
            let rows = fs::read(root.join("full/w0.bin")).unwrap();
            let offset = 3 * (4 + 4 * WIDTH);
            assert_eq!(bytes[..4], rows[offset..offset + 4]);
            fs::write(fixture, bytes).unwrap();
        } else {
            assert_eq!(fs::read(fixture).unwrap(), bytes);
            println!("byte-check four prompt IDs and {count} feedback steps");
        }
    } else {
        println!("prefill=4 calls={calls} wall_ms={:.3} firmware_us={us}", elapsed * 1000.);
        println!(
            "decode={count} calls={decode_calls} wall_ms={:.3} tok_s={:.3} firmware_us={decode_us}",
            wall * 1000.,
            count as f64 / wall
        );
    }
}

#[test]
#[ignore = "requires the trained Ling resident kit"]
fn ling3_generate_bytes() {
    generate(true)
}
#[test]
#[ignore = "requires the trained Ling resident kit"]
fn ling3_generate_speed() {
    generate(false)
}
