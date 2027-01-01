// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

//! The simulator's full device-only Qwen3-VL 2B greedy text decode check,
//! built without the simulator so it runs directly on the DX-M1 card.

#![cfg(target_os = "linux")]

use std::path::PathBuf;

/// The card build needs no simulator backend.
fn register() {}

mod full {
    include!("../../../../sim/src/tests/qwen3_vl_full.rs");
}
