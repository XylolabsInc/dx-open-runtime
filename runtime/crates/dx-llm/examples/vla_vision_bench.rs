// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)

use dx_llm::vla::benchmark::VisionBench;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let repeats = args.next().map(|s| s.parse::<usize>()).transpose()?.unwrap_or(3);
    if repeats == 0 || args.next().is_some() {
        return Err("usage: vla_vision_bench [repeats]".into());
    }
    let mut bench = VisionBench::new()?;
    println!("threads,run,wall_ms,mock_ms,host_ms,checksum");
    for threads in [1, 4, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        pool.install(|| bench.run())?;
        for run in 1..=repeats {
            let (t, checksum) = pool.install(|| bench.run())?;
            println!("{threads},{run},{:.6},{:.6},{:.6},{checksum:016x}", t.wall, t.runtime, t.wall - t.runtime);
        }
        let (t, checksum, profile) = pool.install(|| bench.run_profiled())?;
        println!("{threads},profile,{:.6},{:.6},{:.6},{checksum:016x}", t.wall, t.runtime, t.wall - t.runtime);
        print!("{profile}");
    }
    Ok(())
}
