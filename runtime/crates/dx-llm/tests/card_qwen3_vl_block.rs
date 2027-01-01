// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

//! The simulator's Qwen3-VL block and shared attention checks, built without the simulator so
//! they run on the card.

#![cfg(target_os = "linux")]

use dx_rt::{Arena, ArenaCall, Session, SessionPlan, Submission};
use dx_uapi::PAGE;
use std::path::PathBuf;

/// The card build needs no simulator backend.
fn register() {}

mod block {
    include!("../../../../sim/src/tests/qwen3_vl_block.rs");
}

mod attention {
    include!("../../../../sim/src/tests/shared_attention.rs");
}
