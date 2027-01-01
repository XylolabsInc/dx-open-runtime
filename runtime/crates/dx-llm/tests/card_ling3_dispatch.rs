// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
#![cfg(target_os = "linux")]

fn register() {}

mod port {
    include!("../../../../sim/src/tests/ling3_dispatch.rs");
}
