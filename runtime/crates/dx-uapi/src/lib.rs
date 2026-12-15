// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! DX-M1 driver UAPI mirror (legacy message interface, execution ABI 3 and its dxm1-open 3.2
//! extension) plus the operating-system wrappers the runtime needs.
//!
//! [`abi`] holds plain data. [`os`] is the only module in the workspace that uses
//! `unsafe`; see its documentation for the invariants.
#![cfg(all(target_os = "linux", target_pointer_width = "64"))]

pub mod abi;
pub mod os;

pub use abi::*;
pub use os::{
    BufferId, Device, DmaBuffer, Host, MappedFile, Submitted, memlock_limit, page_size, set_cpu_affinity, sincosf,
    thread_cpu_time,
};
