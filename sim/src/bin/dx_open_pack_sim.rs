// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#[path = "../../../runtime/crates/dx-cli/src/bin/dx_open_pack.rs"]
mod tool;

fn main() -> std::process::ExitCode {
    if std::env::args().nth(1).is_some_and(|arg| arg == "--version" || arg == "-V") {
        println!("dx_open_pack_sim, dx-open-runtime {}", include_str!("../../../VERSION").trim());
        return std::process::ExitCode::SUCCESS;
    }
    dx_open_sim::run(env!("CARGO_BIN_NAME"), tool::main)
}
