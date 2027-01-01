// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
#![cfg(target_os = "linux")]

fn register() {}
fn write_oracle() -> bool {
    false
}

mod port {
    include!("../../../../sim/src/tests/tts_prompt.rs");
}
