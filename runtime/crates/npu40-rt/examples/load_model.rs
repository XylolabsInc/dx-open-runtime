// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Load and upload an N40 without dispatching inference.

use npu40_ioctl::NPU40_DRAM_BASE_ADDR;
use npu40_n40::{BlobKind, CoreMode};
use npu40_rt::Npu40Runtime;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let device = args.next().ok_or("usage: load_model DEVICE N40 MODE")?;
    let path = args.next().ok_or("usage: load_model DEVICE N40 MODE")?;
    let mode_name = args.next().ok_or("usage: load_model DEVICE N40 MODE")?;
    if args.next().is_some() {
        return Err("usage: load_model DEVICE N40 MODE".into());
    }
    let mode = CoreMode::from_str_name(&mode_name).ok_or("invalid core mode")?;
    let runtime = if device == "--mock" {
        Npu40Runtime::open_mock()
    } else {
        Npu40Runtime::open_device(device)?
    };
    let model = runtime.load_n40(path, Some(mode))?;
    let stats = model.memory_stats();
    let archive = model.n40_file().parse()?;
    let largest_weight = archive
        .bundles
        .first()
        .into_iter()
        .flat_map(|bundle| &bundle.static_blobs)
        .filter(|blob| {
            blob.kind == BlobKind::Weights
                && blob
                    .addrs_for_mode(mode)
                    .iter()
                    .any(|&addr| addr >= NPU40_DRAM_BASE_ADDR)
        })
        .map(|blob| blob.data_len)
        .max()
        .unwrap_or(0);
    println!(
        "loaded {} static blobs ({} bytes), {} instruction blobs ({} bytes); DDR span {} bytes",
        stats.static_blobs_loaded,
        stats.static_bytes_loaded,
        stats.instruction_blobs_loaded,
        stats.instruction_bytes_loaded,
        stats.ddr_span_bytes
    );
    println!("largest uploaded weight blob: {largest_weight} bytes");
    Ok(())
}
