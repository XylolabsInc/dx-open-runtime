// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! The DX-M1 tools of `dx-open-runtime` on a simulated card.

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

/// Register the simulator as the card, then start the tool.
pub fn run(tool: &str, main: fn() -> ExitCode) -> ExitCode {
    if let Err(error) = sim::register::<CompilerProgram>() {
        eprintln!("{tool}: {error}");
        return ExitCode::FAILURE;
    }
    main()
}
