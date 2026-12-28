// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#[path = "../../../runtime/crates/dx-cli/src/bin/dx_open_whisper.rs"]
mod tool;

fn main() -> std::process::ExitCode {
    dx_open_sim::run(env!("CARGO_BIN_NAME"), tool::main)
}
