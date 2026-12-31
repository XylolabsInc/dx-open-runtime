// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use npu40_ioctl::{
    Npu40Device,
    npu40u_usb::{self, MockNpu40u, Npu40uDevice},
};
use std::{path::Path, sync::Arc};

fn connect(path: &Path, mock: bool) -> Result<Arc<dyn Npu40Device>, String> {
    if mock {
        return MockNpu40u::new(2 * 1024 * 1024)
            .map(|mock| mock.device())
            .map_err(|err| err.to_string());
    }
    npu40u_usb::open(path).map_err(|err| err.to_string())
}

pub(crate) fn info(path: &Path, mock: bool, json: bool) -> Result<(), String> {
    let dev = connect(path, mock)?;
    let identity = dev.npu40u_usb().unwrap().identity();
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&identity).map_err(|err| err.to_string())?
        );
    } else {
        println!(
            "{} {} (host {:?}, device {:?}, release {:?}, {} CMA pages)",
            identity.product,
            identity.target,
            identity.host_driver,
            identity.device_driver,
            identity.release,
            identity.cma_total_pages
        );
    }
    Ok(())
}

fn copy_cycle(dev: &dyn Npu40uDevice, cycle: usize) -> Result<usize, String> {
    const GUARD: usize = 64;
    const LENGTHS: [usize; 5] = [64, 4096, 65520, 65521, 1 << 20];
    let grant = dev
        .reserve(((1 << 20) + 2 * GUARD) as u64)
        .map_err(|err| err.to_string())?;
    let run = || -> Result<usize, String> {
        let mut bytes_checked = 0;
        for len in LENGTHS {
            let left = [0x6b; GUARD];
            let right = [0xa2; GUARD];
            let payload = (0..len)
                .map(|n| (n ^ (n >> 8) ^ len ^ cycle) as u8)
                .collect::<Vec<_>>();
            let right_start = GUARD + len;
            dev.write(grant, 0, &left).map_err(|err| err.to_string())?;
            dev.write(grant, right_start as u64, &right)
                .map_err(|err| err.to_string())?;
            dev.write(grant, GUARD as u64, &payload)
                .map_err(|err| err.to_string())?;
            let mut readback = vec![0; len + 2 * GUARD];
            dev.read(grant, 0, &mut readback)
                .map_err(|err| err.to_string())?;
            if readback[..GUARD] != left
                || readback[GUARD..right_start] != payload
                || readback[right_start..] != right
            {
                return Err(format!(
                    "cycle {cycle}, length {len}: CMA payload or guard mismatch"
                ));
            }
            bytes_checked += readback.len();
        }
        Ok(bytes_checked)
    };
    let result = run();
    let release = dev.release(grant).map_err(|err| err.to_string());
    match (result, release) {
        (Ok(bytes), Ok(())) => Ok(bytes),
        (Err(err), Ok(())) | (Ok(_), Err(err)) => Err(err),
        (Err(err), Err(release)) => Err(format!("{err}. Release status: {release}")),
    }
}

pub(crate) fn copy_check(path: &Path, mock: bool) -> Result<(), String> {
    let dev = connect(path, mock)?;
    let usb = dev.npu40u_usb().unwrap();
    let mut bytes = 0;
    for cycle in 1..=10 {
        bytes += copy_cycle(usb, cycle)?;
        println!("cycle {cycle}/10: five copies and release passed");
    }
    println!("50/50 CMA copy checks, 10/10 releases, {bytes} bytes verified, zero starts");
    Ok(())
}
