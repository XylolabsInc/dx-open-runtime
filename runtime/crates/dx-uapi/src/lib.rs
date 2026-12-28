// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! DX-M1 driver UAPI mirror (legacy message interface, execution ABI 3 and its dxm1-open 3.2
//! extension) plus the operating-system wrappers the runtime needs.
//!
//! [`abi`] holds plain data. [`os`] wraps the device ioctls and documents their
//! safety invariants.
#![cfg(all(any(target_os = "linux", target_os = "macos"), target_pointer_width = "64"))]

pub mod abi;
pub mod os;
#[cfg(target_arch = "x86_64")]
pub mod whisper_simd;

pub use abi::*;
pub use os::{
    BufferId, Device, DmaBuffer, Host, MappedFile, Submitted, memlock_limit, page_size, process_cpu_time,
    set_cpu_affinity, sincosf, thread_cpu_time,
};
