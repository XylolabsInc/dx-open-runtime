// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Raw execution-ABI setup shared by the driver probes (`chain_test`, `dispatch_bench`,
//! `map_probe`). They drive `/dev/dxrt0` through `dx_uapi` directly, without a session, so
//! each driver path can be checked on its own.
#![allow(dead_code)]

use dx_uapi::{Command, Device, DeviceInfo, DmaBuffer, Response};
use dxnn::{Blob, Container};
use std::io;
use std::path::Path;

pub const PAGE: u64 = 4096;
pub type Result<T> = std::result::Result<T, String>;

pub fn align_page(v: u64) -> u64 {
    v.div_ceil(PAGE) * PAGE
}

/// The C library's text for an OS error, without Rust's ` (os error N)` suffix.
pub fn strerror(e: &io::Error) -> String {
    let text = e.to_string();
    match text.find(" (os error ") {
        Some(end) => text[..end].to_owned(),
        None => text,
    }
}

/// `what: strerror`.
pub fn fail(what: impl std::fmt::Display) -> impl FnOnce(io::Error) -> String {
    move |e| format!("{what}: {}", strerror(&e))
}

pub fn fnv(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

pub const FNV_SEED: u64 = 0xcbf2_9ce4_8422_2325;

/// An exclusively locked `/dev/dxrt0` with its IDENTIFY record and the scheduler bindings
/// to remove on drop.
pub struct Raw {
    pub dev: Device,
    pub info: DeviceInfo,
    bounds: Vec<u32>,
}

impl Raw {
    pub fn open() -> Result<Self> {
        let dev = Device::open(Path::new("/dev/dxrt0")).map_err(fail("/dev/dxrt0"))?;
        dev.try_lock().map_err(fail("lock /dev/dxrt0"))?;
        let info = dev.identify().map_err(fail(command(Command::Identify)))?;
        Ok(Self { dev, info, bounds: Vec::new() })
    }

    /// SCHEDULE add for `bound`, removed again on drop.
    pub fn schedule(&mut self, bound: u32) -> Result<()> {
        self.dev.schedule(dx_uapi::SCHEDULE_ADD, bound).map_err(fail(command(Command::Schedule)))?;
        self.bounds.push(bound);
        Ok(())
    }

    /// Copy one section of a model file to device memory through a page-aligned buffer.
    pub fn upload(&mut self, file: &mut Container, blob: Blob, offset: u32) -> Result<()> {
        let mut staging = DmaBuffer::new(blob.size as usize).map_err(fail("DMA allocation"))?;
        file.read(blob, staging.as_mut_slice()).map_err(|e| e.message)?;
        self.dev
            .write_mem_from(&staging.as_slice()[..blob.size as usize], self.info.mem_addr, offset)
            .map_err(fail(command(Command::WriteMem)))
    }

    /// Completion record `index` from the first mapped page.
    pub fn response(&self, index: usize) -> Response {
        let mut raw = [0u8; 40];
        raw.copy_from_slice(&self.dev.window()[index * 40..index * 40 + 40]);
        Response::from_bytes(&raw)
    }
}

impl Drop for Raw {
    fn drop(&mut self) {
        for &b in &self.bounds {
            let _ = self.dev.schedule(dx_uapi::SCHEDULE_REMOVE, b);
        }
    }
}

pub fn command(cmd: Command) -> String {
    format!("DXRT command {}", cmd as i32)
}

/// Parse a model file.
pub fn model(path: &str) -> Result<(Container, dxnn::Model)> {
    let mut file = Container::open(Path::new(path)).map_err(|e| e.message)?;
    let model = dxnn::parse(&mut file).map_err(|e| e.message)?;
    Ok((file, model))
}
