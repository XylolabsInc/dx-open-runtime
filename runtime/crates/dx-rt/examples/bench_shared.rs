// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Compare serial and batched execution of independent projections that share one FP32
//! input. Pass graphs in output order:
//! `cargo run --release --example bench_shared -- input.f32 graph0.dxnn graph1.dxnn ...`

use dx_rt::{DEFAULT_SPIN_US, Error, Result, Session, Submission};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err(Error::invalid("usage: bench_shared input.f32 graph0.dxnn graph1.dxnn ..."));
    }
    let paths = &args[1..];
    let mut session = Session::new(paths, Submission::Fast, DEFAULT_SPIN_US)?;
    let mem = session.residency();
    if paths.len() > mem.batch_capacity as usize {
        return Err(Error::invalid("unsupported batch size"));
    }
    let mut bytes = session.model(0)?.input_bytes as usize + 4096;
    let mut count = 0;
    for i in 0..paths.len() {
        count += session.model(i)?.outputs[0].elements();
        bytes += session.model(i)?.output_arena as usize;
    }
    if bytes > mem.mapped_bytes {
        return Err(Error::invalid("batch exceeds DMA window"));
    }
    let raw = std::fs::read(&args[0]).map_err(|e| Error::system("cannot read input vector", &e))?;
    let n = session.model(0)?.inputs[0].elements();
    if raw.len() < n * 4 {
        return Err(Error::runtime("cannot read input vector"));
    }
    let input: Vec<f32> = raw[..n * 4].as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let mut output = vec![0f32; count];
    let execute = |session: &mut Session, shared: bool, output: &mut [f32]| -> Result<u64> {
        if shared {
            return session.run_shared_f32(0, paths.len(), &input, output);
        }
        let (mut us, mut rest) = (0u64, output);
        for i in 0..paths.len() {
            let (head, tail) = rest.split_at_mut(session.model(i)?.outputs[0].elements());
            us += u64::from(session.run_f32(i, &input, head)?.inf_time);
            rest = tail;
        }
        Ok(us)
    };
    execute(&mut session, false, &mut output)?;
    let reference = output.clone();
    const ITERATIONS: i32 = 100;
    for shared in [false, true] {
        let (mut fw, mut us) = (0u64, 0f64);
        for i in -10..ITERATIONS {
            let start = Instant::now();
            let sum = execute(&mut session, shared, &mut output)?;
            let elapsed = start.elapsed().as_secs_f64() * 1e6;
            if output.iter().zip(&reference).any(|(a, b)| a.to_bits() != b.to_bits()) {
                return Err(Error::runtime("output mismatch"));
            }
            if i >= 0 {
                fw += sum;
                us += elapsed;
            }
        }
        let iterations = f64::from(ITERATIONS);
        println!(
            "{} graphs={} wall_us={} fw_sum_us={} graphs_per_s={} verified_floats={count}",
            if shared { "shared" } else { "serial" },
            paths.len(),
            us / iterations,
            fw as f64 / iterations,
            paths.len() as f64 * iterations * 1e6 / us
        );
    }
    Ok(())
}
