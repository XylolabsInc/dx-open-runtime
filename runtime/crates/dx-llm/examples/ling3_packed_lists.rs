// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Write the command lists that `--batch-packed` and `--batch-tails` make for a pack, for checks off the device.
//! `cargo run --example ling3_packed_lists -- PACK OUT`: one file `gGGG-JofN.cmd` a member.
fn main() -> dx_rt::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [pack, out] = &args[..] else { return Err(dx_rt::Error::invalid("PACK/ling3.json OUT")) };
    let n = dx_llm::ling3::device::write_packed_lists(pack.as_ref(), out.as_ref())?;
    println!("{n} lists");
    Ok(())
}
