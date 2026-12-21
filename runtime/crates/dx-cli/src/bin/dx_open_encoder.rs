// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

fn main() -> dx_llm::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--help"] {
        println!("{}", dx_cli::USAGE);
        return Ok(());
    }
    dx_cli::encoder(&args, false)
}
