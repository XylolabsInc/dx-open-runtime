// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{WhisperAttention, conv1d_k3_gelu, pool};
use std::{fs, path::Path, time::Instant};

fn f32_file(dir: &Path, name: &str) -> Vec<f32> {
    let bytes = fs::read(dir.join(name)).expect(name);
    let (values, leftover) = bytes.as_chunks::<4>();
    assert!(leftover.is_empty());
    values.iter().map(|&word| f32::from_le_bytes(word)).collect()
}

fn compare(directory: &Path, kernel: &str, values: &[f32], start: Instant) {
    let wall = start.elapsed().as_secs_f64() * 1e3;
    let bytes = fs::read(directory.join(format!("{kernel}.ref.f64"))).expect("FP64 output");
    let (reference, leftover) = bytes.as_chunks::<8>();
    assert!(leftover.is_empty() && reference.len() == values.len());
    let (mut max_absolute, mut error_sq, mut reference_sq) = (0.0f64, 0.0, 0.0);
    let mut outside = 0usize;
    for (&a, &b) in values.iter().zip(reference) {
        let b = f64::from_le_bytes(b);
        let a = f64::from(a);
        let absolute = (a - b).abs();
        max_absolute = max_absolute.max(absolute);
        error_sq += absolute * absolute;
        reference_sq += b * b;
        if !a.is_finite() || !b.is_finite() || absolute > 0.0001 + 0.0001 * b.abs() {
            outside += 1;
        }
    }
    println!(
        "{} {kernel} values={} max_abs={max_absolute:.9} rel_l2={:.9} wall_ms={wall:.3} outside={outside}",
        directory.display(),
        values.len(),
        (error_sq / reference_sq).sqrt()
    );
    assert_eq!(outside, 0, "{kernel} float64 parity");
}

#[test]
#[ignore = "requires pinned real Whisper host-kernel fixtures from prepare-probe.py"]
fn real_host_against_float64() {
    let root = std::env::var_os("DX_TEST_WHISPER_HOST").expect("DX_TEST_WHISPER_HOST");
    let root = Path::new(&root);
    let threads = 6;
    let pool = pool(threads).unwrap();
    for language in ["en", "ko"] {
        let directory = root.join(language);
        for (stride, width) in [(1, 128), (2, 1280)] {
            let name = format!("conv{stride}");
            let x = f32_file(&directory, &format!("{name}.input.f32"));
            let w = f32_file(&directory, &format!("{name}.weight.f32"));
            let b = f32_file(&directory, &format!("{name}.bias.f32"));
            let start = Instant::now();
            let output = conv1d_k3_gelu(pool.as_ref(), &x, 3000, width, &w, &b, 1280, stride).unwrap();
            compare(&directory, &name, &output, start);
        }
        let mut attention = WhisperAttention::new(1500, 20, 64).unwrap();
        let q = f32_file(&directory, "attention.q.f32");
        let k = f32_file(&directory, "attention.k.f32");
        let v = f32_file(&directory, "attention.v.f32");
        let mut result = vec![0.0; q.len()];
        let start = Instant::now();
        attention.run(pool.as_ref(), &q, &k, &v, &mut result).unwrap();
        compare(&directory, "attention", &result, start);
    }
}
