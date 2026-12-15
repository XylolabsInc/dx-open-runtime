// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Fast-window mapping check for dxm1-open 3.2. An ABI 3 client (the 3.1.0 runtime) maps
//! `FAST_CAPS.max_mapping` for multi-graph sessions and gives up on ENOMEM. `FAST_CAPS` must
//! stay at 1 MiB and that mapping must succeed. The ABI 4 size is tried too and timed: a
//! failure there is allowed (the 3.2 runtime steps down) but must be fast. Each attempt uses
//! its own open file (one window per file).
//!
//! ```sh
//! cargo run --release --example map_probe -- 20
//! ```
mod common;

use common::{Result, fail};
use dx_uapi::{Capabilities, CapabilitiesV2, Device};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

struct Session {
    dev: Device,
    caps: Capabilities,
    ext: CapabilitiesV2,
}

impl Session {
    fn open() -> Result<Self> {
        let dev = Device::open(Path::new("/dev/dxrt0")).map_err(fail("open"))?;
        dev.try_lock().map_err(fail("open"))?;
        dev.identify().map_err(|_| "IDENTIFY")?;
        let caps = dev.fast_caps().map_err(|_| "FAST_CAPS")?;
        let ext = dev.fast_caps_v2().unwrap_or_default();
        Ok(Self { dev, caps, ext })
    }

    /// Map and touch `bytes`; the errno on failure, and the time `mmap` took.
    fn map(mut self, bytes: usize) -> (Option<i32>, f64) {
        let start = Instant::now();
        let mapped = self.dev.map_window(bytes);
        let us = start.elapsed().as_secs_f64() * 1e6;
        match mapped {
            Ok(()) => {
                self.dev.window_mut()[bytes - 1] = 1;
                (None, us)
            }
            Err(e) => (Some(e.raw_os_error().unwrap_or(-1)), us),
        }
    }
}

fn run() -> Result<u8> {
    let rounds: usize = match std::env::args().nth(1) {
        Some(v) => v.parse().map_err(|_| "rounds must be a number")?,
        None => 20,
    };
    let (mut v3_fail, mut v4_fail, mut v3_max, mut v4_max) = (0, 0, 0.0f64, 0.0f64);
    let (mut v3_size, mut v4_size) = (0u32, 0u32);
    for _ in 0..rounds {
        let s = Session::open()?;
        if s.caps.version != 3 {
            return Err("FAST_CAPS version".into());
        }
        v3_size = s.caps.max_mapping;
        let (e, us) = s.map(v3_size as usize);
        v3_fail += usize::from(e.is_some());
        v3_max = v3_max.max(us);
        let s = Session::open()?;
        v4_size = s.ext.max_mapping;
        if v4_size == 0 {
            continue;
        }
        let (e, us) = s.map(v4_size as usize);
        match e {
            Some(libc::ENOMEM) => v4_fail += 1,
            Some(e) => {
                return Err(format!("ABI 4 mmap: {}", common::strerror(&std::io::Error::from_raw_os_error(e))));
            }
            None => {}
        }
        v4_max = v4_max.max(us);
    }
    println!(
        "abi3 max_mapping={v3_size} maps={}/{rounds} max_us={v3_max:.0}; abi4 max_mapping={v4_size} maps={}/{rounds} (ENOMEM {v4_fail}) max_us={v4_max:.0}",
        rounds - v3_fail,
        rounds - v4_fail
    );
    Ok(u8::from(v3_fail > 0 || v3_size > 1 << 20))
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("map_probe: {e}");
            ExitCode::from(2)
        }
    }
}
