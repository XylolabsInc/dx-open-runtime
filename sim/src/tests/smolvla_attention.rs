// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
use super::{SIMULATED, register};
use dx_llm::resident::smolvla_attention::Attention;
use std::{fs, path::PathBuf, time::Instant};

fn run(check: bool) {
    register();
    let dir = PathBuf::from(std::env::var_os("SMOLVLA_ATTN").unwrap());
    let (model, mut session) = Attention::load(&dir).unwrap();
    println!("device_bytes={}", model.device_bytes);
    let start = Instant::now();
    let (_, calls, us) = model.run(&mut session).unwrap();
    if !check {
        println!(
            "attention vision/prefix/joint/cross calls={calls:?} wall_ms={:.3} firmware_us={us:?}",
            start.elapsed().as_secs_f64() * 1000.
        );
        return;
    }
    let raw = model.diagnostic(&mut session).unwrap();
    let path = dir.join("reference.bin");
    if SIMULATED && std::env::var("SMOLVLA_WRITE_ATTN").as_deref() == Ok("1") {
        let host = fs::read(dir.join("host.bin")).unwrap();
        assert_eq!(host.len(), raw.len());
        let mut start = 0;
        for (name, n, w) in [("vision", 1024, 768), ("prefix", 141, 960), ("joint", 50, 960), ("cross", 50, 960)] {
            let mut diff = 0.;
            let mut norm = 0.;
            let mut worst = 0f64;
            for _ in 0..n {
                let mut d = 0.;
                let mut r = 0.;
                for i in (start..start + w * 4).step_by(4) {
                    let val = |b: &[u8]| f64::from(f32::from_le_bytes(b[i..i + 4].try_into().unwrap()));
                    let (x, y) = (val(&raw), val(&host));
                    assert!(x.is_finite() && y.is_finite());
                    d += (x - y).powi(2);
                    r += y * y;
                }
                start += w * 4;
                worst = worst.max((d / r.max(1e-12)).sqrt());
                diff += d;
                norm += r;
            }
            let l2 = (diff / norm.max(1e-12)).sqrt();
            println!("attention {name} rows={n} relative_l2={l2} worst_row={worst}");
            assert!(l2 < 0.01 && worst < 0.05);
        }
        assert_eq!(start, raw.len());
        fs::write(path, raw).unwrap();
    } else {
        let expected = fs::read(path).unwrap();
        assert_eq!(raw.len(), expected.len());
        assert_eq!(raw.iter().zip(&expected).position(|(a, b)| a != b), None, "first attention byte");
        println!("byte-check policy attention bytes={}", raw.len());
    }
}

#[test]
#[ignore = "requires trained SmolVLA attention fixture"]
fn smolvla_attention_bytes() {
    run(true)
}

#[test]
#[ignore = "requires trained SmolVLA attention fixture"]
fn smolvla_attention_speed() {
    run(false)
}
