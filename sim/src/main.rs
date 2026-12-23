// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#[path = "../../runtime/crates/dx-cli/src/bin/dx_open_llm.rs"]
mod dx_open_llm;
#[cfg(test)]
mod tests;

use dx_rt::sim::{self, InputKind, Layout, Output, Program};
use std::io;
use std::process::ExitCode;

#[derive(Debug)]
struct CompilerProgram(dxcc_sim::Program);

impl Program for CompilerProgram {
    fn decode(commands: &[u8], layout: Layout) -> io::Result<Self> {
        let kind = match layout.input_kind {
            InputKind::F32 => dxcc_sim::InputKind::F32,
            InputKind::I8 => dxcc_sim::InputKind::I8,
            InputKind::U8 { padded_rgb_width } => dxcc_sim::InputKind::U8 { padded_rgb_width },
        };
        dxcc_sim::Program::decode(commands, kind, layout.input_bytes, layout.output_bytes, layout.weight_bytes)
            .map(Self)
            .map_err(io::Error::other)
    }

    fn run(&self, weights: &[u8], input: &[u8], unknown: &[u64]) -> io::Result<Output> {
        let result = self.0.run_with_unknown_input(weights, input, unknown).map_err(io::Error::other)?;
        Ok(Output { bytes: result.bytes, unknown: result.unknown })
    }

    fn estimated_us(&self) -> u32 {
        self.0.approximate_latency().npu_us.round() as u32
    }
}

fn main() -> ExitCode {
    if let Err(error) = sim::register::<CompilerProgram>() {
        eprintln!("dx_open_llm_sim: {error}");
        return ExitCode::FAILURE;
    }
    dx_open_llm::main()
}
