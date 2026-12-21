// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run GR00T-N1.7 observations with host FP32 projections.
//!
//! `cargo run --release --example gr00t_host -- PACK LINEAR.f32 OUT_DIR CASE.g17obs...`
//!
//! A `DXG17OB1` case holds, little-endian: u32 image side, normalized CHW pixels [3, side, side]
//! (f32), u32 token count and u32 tokens, u32 state width and f32 state, u32 embodiment, u32 noise
//! count and f32 noise. Each case writes `OUT_DIR/NAME.actions.f32` and prints its stage times.

use dx_llm::vla::{Gr00t, Gr00tObservation, InferenceOptions, Weights};
use std::path::{Path, PathBuf};

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn words(&mut self, n: usize) -> Option<impl Iterator<Item = [u8; 4]> + '_> {
        let b = self.bytes.get(self.at..self.at.checked_add(n.checked_mul(4)?)?)?;
        self.at += 4 * n;
        Some(b.as_chunks::<4>().0.iter().copied())
    }

    fn u32s(&mut self, n: usize) -> Option<Vec<u32>> {
        Some(self.words(n)?.map(u32::from_le_bytes).collect())
    }

    fn f32s(&mut self, n: usize) -> Option<Vec<f32>> {
        Some(self.words(n)?.map(f32::from_le_bytes).collect())
    }

    fn count(&mut self) -> Option<usize> {
        Some(self.u32s(1)?[0] as usize)
    }
}

fn read_case(path: &Path) -> Result<Gr00tObservation, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{}: invalid DXG17OB1 case", path.display());
    if bytes.get(..8) != Some(b"DXG17OB1") {
        return Err(bad());
    }
    let mut c = Cursor { bytes: &bytes, at: 8 };
    let mut parse = || -> Option<Gr00tObservation> {
        let side = c.count()?;
        let pixels = c.f32s(3 * side * side)?;
        let n = c.count()?;
        let tokens = c.u32s(n)?;
        let n = c.count()?;
        let state = c.f32s(n)?;
        let embodiment = c.u32s(1)?[0];
        let n = c.count()?;
        let noise = if n > 0 { Some(c.f32s(n)?) } else { None };
        Some(Gr00tObservation { pixels, tokens, state, embodiment, noise })
    };
    let obs = parse().ok_or_else(bad)?;
    if c.at != bytes.len() {
        return Err(bad());
    }
    Ok(obs)
}

fn main() -> Result<(), String> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [pack, linear, out, cases @ ..] = args.as_slice() else {
        return Err("usage: gr00t_host PACK LINEAR.f32 OUT_DIR CASE.g17obs...".into());
    };
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut model = Gr00t::open(pack, Weights::HostFp32(linear)).map_err(|e| e.to_string())?;
    println!("open {:.1} s", t0.elapsed().as_secs_f64());
    for case in cases {
        let obs = read_case(case)?;
        let chunk = model.infer(&obs, InferenceOptions::default()).map_err(|e| e.to_string())?;
        let name = case.file_stem().unwrap().to_string_lossy();
        let bytes: Vec<u8> = chunk.actions.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{name}.actions.f32")), bytes).map_err(|e| e.to_string())?;
        let stages: Vec<String> =
            chunk.timings.iter().map(|t| format!("{:?} {:.0} ms", t.stage, t.time.wall)).collect();
        println!("{name}: {}", stages.join(", "));
    }
    Ok(())
}
