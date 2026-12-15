// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run graphs as a device-resident chain and through the host, and compare the outputs
//! byte for byte: `cargo run --release --example chain -- input.f32 a.dxnn b.dxnn ...`

use dx_rt::{DEFAULT_SPIN_US, Error, Result, Session, Submission};
use std::time::Instant;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err(Error::invalid("usage: chain input.f32 graph0.dxnn graph1.dxnn ..."));
    }
    let mut session = Session::new(&args[1..], Submission::Fast, DEFAULT_SPIN_US)?;
    let order: Vec<usize> = (0..args.len() - 1).collect();
    let input = std::fs::read(&args[0]).map_err(|e| Error::system("cannot read input", &e))?;
    let need = session.model(0)?.inputs[0].logical_bytes();
    let input = input.get(..need).ok_or_else(|| Error::runtime("input file too short"))?;
    let out_bytes = session.model(order[order.len() - 1])?.outputs[0].logical_bytes();
    let (mut serial, mut resident) = (vec![0u8; out_bytes], vec![0u8; out_bytes]);
    let time = |session: &mut Session, out: &mut [u8], host: bool| -> Result<(f64, u64, bool)> {
        let mut us = 0;
        let mut on_device = false;
        let start = Instant::now();
        for _ in 0..100 {
            if host {
                let mut current = input.to_vec();
                for (i, &g) in order.iter().enumerate() {
                    let mut next = vec![0u8; session.model(g)?.outputs[0].logical_bytes()];
                    us += u64::from(session.run(g, &[&current], &mut [&mut next])?.inf_time);
                    if i + 1 == order.len() {
                        out.copy_from_slice(&next);
                    }
                    current = next;
                }
            } else {
                let r = session.run_chain(&order, input, out)?;
                us += r.firmware_us;
                on_device = r.device_resident;
            }
        }
        Ok((start.elapsed().as_secs_f64() * 1e4, us / 100, on_device))
    };
    for _ in 0..10 {
        session.run_chain(&order, input, &mut resident)?;
    }
    let (host_us, host_fw, _) = time(&mut session, &mut serial, true)?;
    let (chain_us, chain_fw, on_device) = time(&mut session, &mut resident, false)?;
    println!(
        "graphs={} host_wall_us={host_us:.2} host_fw_us={host_fw} chain_wall_us={chain_us:.2} chain_fw_us={chain_fw} device_resident={on_device} identical={} bytes={out_bytes}",
        order.len(),
        serial == resident
    );
    if serial != resident {
        return Err(Error::runtime("chain output differs from the host path"));
    }
    Ok(())
}
