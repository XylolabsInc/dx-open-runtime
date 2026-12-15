// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host-math timing for a SmolLM2-shaped token: 30 layers of 9-head attention at position
//! 192 (head_dim 64, 3 KV heads) and the argmax over 49,152 logits.

use dx_llm::kernels::{argmax, attend};
use std::time::Instant;

fn main() {
    let (heads, kv, hd, ctx, layers, p, vocab) = (9usize, 3usize, 64usize, 256usize, 30usize, 192usize, 49_152usize);
    let keys: Vec<f32> = (0..ctx * kv * hd).map(|i| (i as f32 * 0.37).sin() * 0.5).collect();
    let values: Vec<f32> = (0..ctx * kv * hd).map(|i| (i as f32 * 0.11).cos()).collect();
    let q: Vec<f32> = (0..heads * hd).map(|i| (i as f32 * 1.3).sin()).collect();
    let logits: Vec<f32> = (0..vocab).map(|i| (i as f32 * 0.001).sin()).collect();
    let (mut probs, mut out) = (vec![0f32; ctx], vec![0f32; heads * hd]);
    let (reps, mut sink) = (200, 0f64);
    let start = Instant::now();
    for _ in 0..reps {
        for l in 0..layers {
            attend(&q, &keys, &values, &mut probs[..=p], &mut out, kv, hd, false);
            sink += f64::from(out[l % (heads * hd)]);
        }
        sink += argmax(&logits) as f64;
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(reps);
    println!("rust attention+argmax per token: {ms:.3} ms (sink {sink})");
}
