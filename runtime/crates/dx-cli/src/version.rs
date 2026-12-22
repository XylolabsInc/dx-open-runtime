// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! `--version` of the command-line tools: the dx-open-runtime release and the commit.

/// Print the version line and return true when `--version` or `-V` is the first argument.
pub fn printed(tool: &str) -> bool {
    let asked = std::env::args().nth(1).is_some_and(|a| a == "--version" || a == "-V");
    if asked {
        println!("{tool}, dx-open-runtime {}", env!("DX_OPEN_BUILD"));
    }
    asked
}
