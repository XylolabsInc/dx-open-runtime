// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host-op timing for one Ling-3.0-tiny token: a KDA step (16 heads of 128, 4 taps), an MLA
//! step at a given context (latent 512, RoPE 64) with the up-projections on the host and with
//! both folded into the NPU graphs, and the router (128 experts, 1536 hidden).
//! `cargo run --release -p dx-llm --example ling3_host_bench -- [threads] [context]`.

use dx_llm::ling3::{kda, mla, route};
use std::hint::black_box;
use std::time::Instant;

fn synth(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 8_388_608.0 - 1.0) * scale
        })
        .collect()
}

fn time(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    let start = Instant::now();
    for _ in 0..reps {
        f();
    }
    start.elapsed().as_secs_f64() * 1e6 / reps as f64
}

fn main() {
    let args: Vec<usize> =
        std::env::args().skip(1).map(|a| a.parse().expect("threads and context are numbers")).collect();
    let threads = args.first().copied().unwrap_or(1);
    let context = args.get(1).copied().unwrap_or(512);
    let pool = (threads > 1).then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap());

    let ks = kda::Shape { heads: 16, head_dim: 128, taps: 4, lower_bound: -5.0, eps: 1e-6 };
    let n = ks.width();
    let conv = synth(1, 3 * n * 4, 0.5);
    let w = kda::Weights::new(
        ks,
        &conv[..n * 4],
        &conv[n * 4..2 * n * 4],
        &conv[2 * n * 4..],
        &synth(2, 16, 1.0),
        &synth(3, n, 1.0),
        &synth(4, 128, 1.0),
    )
    .unwrap();
    let mut st = kda::State::new(ks);
    let row = synth(5, ks.row(), 1.0);
    let mut out = vec![0.0; n];
    let kda_us = time(2000, || kda::step(ks, &w, &mut st, black_box(&row), &mut out, pool.as_ref()));

    let ms =
        mla::Shape { heads: 16, q_rank: 256, kv_rank: 512, nope: 128, rope: 64, v_dim: 128, theta: 6.0e6, eps: 1e-6 };
    let mw = mla::Weights::new(ms, &synth(6, 256, 1.0), &synth(7, 512, 1.0), &synth(8, 16 * 256 * 512, 0.05)).unwrap();
    let mut cache = mla::Cache::new(ms, context);
    let a = synth(9, ms.a_width(), 1.0);
    let q = synth(10, ms.q_width(), 1.0);
    let mut mout = vec![0.0; ms.out_width()];
    for _ in 0..context - 1 {
        mla::step(ms, &mw, &mut cache, &a, &q, &mut mout, None).unwrap();
    }
    let mla_us = time(500, || {
        cache.truncate(context - 1);
        mla::step(ms, &mw, &mut cache, black_box(&a), &q, &mut mout, pool.as_ref()).unwrap();
    });

    // W_UK and W_UV folded into the q_b and dense graphs: the host keeps the latent attention.
    let fw = mla::Weights::with_fold(ms, mla::Fold::BOTH, &synth(6, 256, 1.0), &synth(7, 512, 1.0), &[]).unwrap();
    let qf = synth(14, mla::Fold::BOTH.q_width(&ms), 1.0);
    let mut fout = vec![0.0; mla::Fold::BOTH.out_width(&ms)];
    let mut fcache = mla::Cache::new(ms, context);
    for _ in 0..context - 1 {
        mla::step(ms, &fw, &mut fcache, &a, &qf, &mut fout, None).unwrap();
    }
    let fold_us = time(500, || {
        fcache.truncate(context - 1);
        mla::step(ms, &fw, &mut fcache, black_box(&a), &qf, &mut fout, pool.as_ref()).unwrap();
    });

    let rs = route::Shape { experts: 128, top_k: 8, groups: 8, keep_groups: 4, scale: 2.5 };
    let r = route::Router::new(rs, &synth(11, 128, 0.05)).unwrap();
    let gate = synth(12, 128 * 1536, 0.05);
    let x = synth(13, 1536, 1.0);
    let (mut logits, mut ids, mut weights) = (vec![0.0; 128], vec![0; 8], vec![0.0; 8]);
    let route_us = time(20_000, || {
        route::logits(&gate, black_box(&x), &mut logits);
        r.route(&logits, &mut ids, &mut weights);
    });
    let pick_us = time(20_000, || r.route(black_box(&logits), &mut ids, &mut weights));

    println!("threads {threads}, MLA context {context}");
    println!("KDA step          {kda_us:8.1} us/layer  x18 = {:7.1} us", kda_us * 18.0);
    println!("MLA step          {mla_us:8.1} us/layer  x6  = {:7.1} us", mla_us * 6.0);
    println!("MLA step, folded  {fold_us:8.1} us/layer  x6  = {:7.1} us", fold_us * 6.0);
    println!(
        "router logits+pick{route_us:8.1} us/layer  x23 = {:7.1} us (pick alone {pick_us:.1} us)",
        route_us * 23.0
    );
    black_box((&out, &mout, &fout, &ids, &weights));
}
