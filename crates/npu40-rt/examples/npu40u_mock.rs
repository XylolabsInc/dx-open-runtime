// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Exercise transport and lifecycle with a deterministic simulated device-side operation.

use npu40_ioctl::npu40u_usb::{Fault, MockNpu40u};
use npu40_rt::Npu40Runtime;
use std::{path::PathBuf, sync::Arc};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("need an owned Single linear N40")?,
    );
    let mock = MockNpu40u::new(2 * 1024 * 1024)?;
    let rt = Npu40Runtime::from_device(mock.device());
    let mut model = rt.load_npu40u_n40(&path, &[0; 8])?;
    let input = model.input_spans()[0].clone();
    let output = model.output_spans()[0].clone();
    assert_eq!(input.end - input.start, 64);
    assert_eq!(output.end - output.start, 64);
    mock.on_start(Arc::new(move |mem, base| {
        let mut bytes = [0; 64];
        mem.read(base + input.start, &mut bytes);
        for b in &mut bytes {
            *b ^= 0xa5;
        }
        mem.write(base + output.start, &bytes);
    }));
    for pass in 0..32u8 {
        let data: Vec<u8> = (0..64).map(|c| c ^ pass).collect();
        let out = model.execute(&[&data], 2_000)?;
        assert_eq!(
            out,
            [data.into_iter().map(|b| b ^ 0xa5).collect::<Vec<_>>()]
        );
    }
    model.release()?;
    let stats = mock.stats();
    assert_eq!((stats.starts, stats.waits, stats.active_bytes), (32, 32, 0));
    assert_eq!(
        (
            stats.reserves,
            stats.locks,
            stats.imem_writes,
            stats.rmem_writes,
            stats.unlocks,
            stats.releases
        ),
        (1, 1, 1, 1, 1, 1)
    );
    println!("mock body: 32/32 raw I/O matches, 32 STARTs, 32 WAITs, 1 grant, 1 loader, 1 release");

    let short = MockNpu40u::new(256)?;
    let rt = Npu40Runtime::from_device(short.device());
    assert!(rt.load_npu40u_n40(&path, &[]).is_err());
    assert_eq!(
        (
            short.stats().reserves,
            short.stats().writes,
            short.stats().starts
        ),
        (1, 0, 0)
    );
    let fault = MockNpu40u::new(2 * 1024 * 1024)?;
    let rt = Npu40Runtime::from_device(fault.device());
    let mut model = rt.load_npu40u_n40(&path, &[])?;
    fault.inject(Fault::LostStartReply);
    assert!(model.execute(&[&[0; 64]], 2_000).is_err());
    assert!(model.execute(&[&[0; 64]], 2_000).is_err());
    assert!(model.release().is_err());
    assert_eq!((fault.stats().starts, fault.stats().releases), (1, 0));
    println!(
        "mock fault: short capacity made zero writes; lost POST retained grant with one START"
    );
    Ok(())
}
