// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Arithmetic supplied by a program using the simulated device.

use std::io;
use std::sync::{Arc, OnceLock};

/// Encoding of the device INPUT bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputKind {
    F32,
    I8,
    U8 { padded_rgb_width: Option<usize> },
}

/// Byte extents relative to the command list's INPUT, OUTPUT and WEIGHT bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub input_kind: InputKind,
    pub input_bytes: usize,
    /// Reachable OUTPUT bytes, including scratch.
    pub output_bytes: usize,
    pub weight_bytes: usize,
}

/// The full decoded OUTPUT extent, with one mask word per 64 bytes.
/// Bit `i % 64` in `unknown[i / 64]` marks byte `i` as unknown.
/// Unknown bytes are exposed as `0xff` in device memory.
#[derive(Debug)]
pub struct Output {
    pub bytes: Vec<u8>,
    pub unknown: Vec<u64>,
}

/// A decoded command list that can run concurrently with other lists.
pub trait Program: std::fmt::Debug + Send + Sync {
    fn decode(commands: &[u8], layout: Layout) -> io::Result<Self>
    where
        Self: Sized;

    /// Run over borrowed device memory. The INPUT mask is empty or has one word per 64 bytes.
    fn run(&self, weights: &[u8], input: &[u8], unknown: &[u64]) -> io::Result<Output>;

    /// Estimated NPU execution time in microseconds.
    fn estimated_us(&self) -> u32;
}

pub(crate) type Decode = fn(&[u8], Layout) -> io::Result<Arc<dyn Program>>;

static DECODE: OnceLock<Decode> = OnceLock::new();

/// Register the process's simulation engine before opening a device.
pub fn register<P: Program + 'static>() -> io::Result<()> {
    DECODE
        .set(|commands, layout| Ok(Arc::new(P::decode(commands, layout)?)))
        .map_err(|_| io::Error::new(io::ErrorKind::AlreadyExists, "a simulation engine is already registered"))
}

pub(crate) fn decoder() -> io::Result<Decode> {
    DECODE.get().copied().ok_or_else(|| {
        io::Error::other("no simulation engine registered. Call dx_rt::sim::register before opening a device")
    })
}
