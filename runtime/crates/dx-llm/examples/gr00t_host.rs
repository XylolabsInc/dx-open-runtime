// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Run GR00T-N1.7 observations with host FP32 projections, or, given a directory of graphs instead of
//! `LINEAR.f32`, with those graphs computed on the CPU as the card would.
//!
//! `cargo run --release --example gr00t_host -- PACK LINEAR.f32 OUT_DIR CASE.g17obs...`
//!
//! A `DXG17OB1` case holds, little-endian: u32 image side, normalized CHW pixels [3, side, side]
//! (f32), u32 token count and u32 tokens, u32 state width and f32 state, u32 embodiment, u32 noise
//! count and f32 noise. In a `DXG17OB2` case the images come as a u32 count, u32 patch rows and columns
//! of each, and the f32 patch rows of all, as Qwen3-VL's processor returns them. Each case writes `OUT_DIR/NAME.actions.f32` and prints its stage times.
//!
//! With `--record` before `PACK`, every graph submission of a case goes to a call list in
//! `OUT_DIR/NAME.calls`. With `--replay`, the last arguments are such directories instead of cases:
//! their calls are submitted again and the outputs compared.

use dx_llm::call_list::{CallList, Part, ReplayOptions};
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

fn read_case(path: &Path, model: &Gr00t) -> Result<Gr00tObservation, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{}: invalid DXG17OB1 or DXG17OB2 case", path.display());
    let ready_patches = match bytes.get(..8) {
        Some(b"DXG17OB1") => false,
        Some(b"DXG17OB2") => true,
        _ => return Err(bad()),
    };
    let mut c = Cursor { bytes: &bytes, at: 8 };
    let mut parse = || -> Option<Gr00tObservation> {
        let (patches, grids) = if ready_patches {
            let n = c.count()?;
            let sizes = c.u32s(n.checked_mul(2)?)?;
            let grids: Vec<_> = sizes.as_chunks::<2>().0.iter().map(|g| g.map(|s| s as usize)).collect();
            let rows = grids.iter().try_fold(0usize, |sum, g| sum.checked_add(g[0].checked_mul(g[1])?))?;
            (c.f32s(rows.checked_mul(model.patch_features())?)?, grids)
        } else {
            let side = c.count()?;
            let pixels = c.f32s(side.checked_mul(side)?.checked_mul(3)?)?;
            let (patches, grid) = model.patches(&pixels, [side; 2]).ok()?;
            (patches, vec![grid])
        };
        let n = c.count()?;
        let tokens = c.u32s(n)?;
        let n = c.count()?;
        let state = c.f32s(n)?;
        let embodiment = c.u32s(1)?[0];
        let n = c.count()?;
        let noise = if n > 0 { Some(c.f32s(n)?) } else { None };
        Some(Gr00tObservation { patches, grids, tokens, state, embodiment, noise })
    };
    let obs = parse().ok_or_else(bad)?;
    if c.at != bytes.len() {
        return Err(bad());
    }
    Ok(obs)
}

fn main() -> Result<(), String> {
    let mut args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let mode = args.first().and_then(|a| a.to_str()).filter(|a| a.starts_with("--")).map(str::to_owned);
    if mode.is_some() {
        args.remove(0);
    }
    let (record, replay) = match mode.as_deref() {
        None => (false, false),
        Some("--record") => (true, false),
        Some("--replay") => (false, true),
        Some(other) => return Err(format!("unknown option {other}")),
    };
    let [pack, linear, out, cases @ ..] = args.as_slice() else {
        return Err(
            "usage: gr00t_host [--record|--replay] PACK LINEAR.f32|GRAPH_DIR OUT_DIR CASE.g17obs|CALLS_DIR...".into()
        );
    };
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let t0 = std::time::Instant::now();
    let mut model =
        Gr00t::open(pack, if linear.is_dir() { Weights::Emulated(linear) } else { Weights::HostFp32(linear) })
            .map_err(|e| e.to_string())?;
    println!("open {:.1} s", t0.elapsed().as_secs_f64());
    if replay {
        for dir in cases {
            let calls = CallList::open(dir).map_err(|e| e.to_string())?.calls().len();
            let report = model.replay(dir, ReplayOptions::default()).map_err(|e| e.to_string())?;
            let parts = Part::ALL.map(|p| format!("{p} {:.0} ms", report.part(p).wall_ms()));
            println!("{}: {calls} calls, no difference; {}", dir.display(), parts.join(", "));
        }
        return Ok(());
    }
    for case in cases {
        let obs = read_case(case, &model)?;
        let name = case.file_stem().unwrap().to_string_lossy();
        let options = InferenceOptions::default();
        let chunk = if record {
            model.infer_recorded(&obs, options, &out.join(format!("{name}.calls")))
        } else {
            model.infer(&obs, options)
        }
        .map_err(|e| e.to_string())?;
        let bytes: Vec<u8> = chunk.actions.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{name}.actions.f32")), bytes).map_err(|e| e.to_string())?;
        let stages: Vec<String> =
            chunk.timings.iter().map(|t| format!("{:?} {:.0} ms", t.stage, t.time.wall)).collect();
        println!("{name}: {}", stages.join(", "));
    }
    Ok(())
}
