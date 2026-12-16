// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_llm::vla::benchmark::HostEncodingBench;
use std::error::Error;
use std::hint::black_box;
use std::time::Instant;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let samples = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(31);
    let repeats = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(16);
    if samples == 0 || repeats == 0 || args.next().is_some() {
        return Err("usage: vla_hostenc_bench [samples] [repeats-per-sample]".into());
    }
    println!("stage,rows,width,planes,threads,old_us,new_us");
    for threads in [1, 4, 16] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        pool.install(|| {
            for (stage, rows, width) in
                [("vision", 128, 768), ("vision", 128, 3072), ("expert", 64, 720), ("expert", 64, 2048)]
            {
                for planes in [1, 2] {
                    let mut bench = HostEncodingBench::new(rows, width, planes == 2);
                    let expected = bench.previous().to_vec();
                    assert_eq!(bench.current(), expected);
                    let paths = [HostEncodingBench::previous, HostEncodingBench::current];
                    let mut results: [Vec<f64>; 2] = std::array::from_fn(|_| Vec::with_capacity(samples));
                    for sample in 0..samples + 3 {
                        for k in 0..paths.len() {
                            let path = (sample + k) % paths.len();
                            let start = Instant::now();
                            for _ in 0..repeats {
                                black_box(paths[path](black_box(&mut bench)));
                            }
                            if sample >= 3 {
                                results[path].push(start.elapsed().as_secs_f64() * 1e6 / repeats as f64);
                            }
                        }
                    }
                    for values in &mut results {
                        values.sort_unstable_by(f64::total_cmp);
                    }
                    let [old, new] = results.map(|values| values[samples / 2]);
                    println!("{stage},{rows},{width},{planes},{threads},{old:.3},{new:.3}");
                }
            }
        });
    }
    Ok(())
}
