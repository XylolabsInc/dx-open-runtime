// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_llm::resident::encoder::{Input, Plan};
use dx_llm::{Error, Result};
use std::{fs, path::PathBuf};

pub const USAGE: &str =
    "dx_open_encoder --pack DIR [--plan | (--ids FILE | --input FILE) --output FILE] [--simulate DXCC_SIM] [--hybrid]";

/// Keep embedding-only argument validation independent of the generation CLI.
pub fn encoder(args: &[String], embed: bool) -> Result<()> {
    let invalid = || Error::invalid(USAGE);
    let mut args = args.iter();
    let (mut dir, mut ids, mut input, mut output, mut sim) = (None, None, None, None, None);
    let mut plan_only = false;
    let mut hybrid = false;
    while let Some(arg) = args.next() {
        let dest = match arg.as_str() {
            "--pack" => &mut dir,
            "--ids" => &mut ids,
            "--input" if !embed => &mut input,
            "--output" => &mut output,
            "--simulate" => &mut sim,
            "--hybrid" if !hybrid => {
                hybrid = true;
                continue;
            }
            "--plan" if !plan_only => {
                plan_only = true;
                continue;
            }
            _ => return Err(invalid()),
        };
        if dest.replace(PathBuf::from(args.next().ok_or_else(invalid)?)).is_some() {
            return Err(invalid());
        }
    }
    let dir = dir.ok_or_else(invalid)?;
    if plan_only && (ids.is_some() || input.is_some() || output.is_some() || sim.is_some() || hybrid)
        || !plan_only && (ids.is_some() == input.is_some() || output.is_none())
    {
        return Err(invalid());
    }
    let plan = if embed { Plan::open_embed(&dir)? } else { Plan::open(&dir)? };
    if plan_only {
        println!("device_bytes={} calls={} vision_spans={:?}", plan.device_bytes, plan.calls(), plan.vision_spans());
        return Ok(());
    }
    let io = |e| Error::system("encoder file", &e);
    let mut x = Input::default();
    if let Some(file) = ids {
        x.ids = fs::read_to_string(file)
            .map_err(io)?
            .split_whitespace()
            .map(dx_llm::driver::number)
            .collect::<Result<_>>()?;
    }
    if let Some(file) = input {
        x.features = fs::read(file).map_err(io)?;
    }
    let y = if sim.is_some() || hybrid {
        plan.replay(&x, sim.as_deref(), hybrid)?
    } else if embed {
        return fs::write(output.unwrap(), plan.embed(x.ids)?).map_err(io);
    } else {
        plan.run(x, true)?.0
    };
    let data =
        if y.ids.is_empty() { y.vectors } else { y.ids.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect() };
    fs::write(output.unwrap(), data).map_err(io)
}

#[cfg(test)]
mod tests {
    #[test]
    fn refuses_generation_controls() {
        for bad in ["--temperature", "--max-new", "--lfm3", "--prefill", "--input", "--graphs"] {
            let args = ["--pack", "pack", "--ids", "ids", "--output", "out", bad, "1"].map(String::from);
            assert_eq!(super::encoder(&args, true).unwrap_err().message, super::USAGE);
        }
    }
}
