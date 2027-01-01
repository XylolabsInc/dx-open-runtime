// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
#![cfg(target_os = "linux")]

fn register() {}
const SIMULATED: bool = false;

mod port {
    include!("../../../../sim/src/tests/smolvla_attention.rs");
}
