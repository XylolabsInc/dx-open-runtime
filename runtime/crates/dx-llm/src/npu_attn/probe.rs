// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Device probe for arena calls: WEIGHT rebinding at several source
//! alignments, a store followed by a rebound read, and the attention graph
//! at a page-aligned and an unaligned input base. Each case reads its
//! result back, so one run localises which binding the device honours.

use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, SessionPlan, Submission};
use std::path::Path;

const TABLE: u64 = 16 << 10;
const TABLE_WORDS: usize = 8192;
const FRAME_A: u64 = 64 << 10;
const FRAME_B: u64 = FRAME_A + (1 << 20) + 256;
const DST: u64 = 3 << 20;
const BYTES: u64 = 4 << 20;
const _: () = assert!(FRAME_B.is_multiple_of(64) && !FRAME_B.is_multiple_of(4096) && DST.is_multiple_of(4096));
const _: () = assert!(FRAME_B + 263_680 + 135_424 < DST && TABLE + 4 * TABLE_WORDS as u64 <= FRAME_A);
/// Source offsets into the table, in bytes.
pub const OFFSETS: [u64; 11] = [0, 64, 128, 256, 512, 1024, 2048, 3072, 4096, 4608, 8128];

fn table() -> Vec<f32> {
    (0..TABLE_WORDS).map(|i| 1000. + i as f32).collect()
}

/// Byte offset into the table of a returned row, if it is one.
fn located(row: &[f32]) -> Option<u64> {
    let i = row[0] - 1000.;
    (i >= 0. && i.fract() == 0. && (i as usize) + row.len() <= TABLE_WORDS)
        .then_some(i as usize)
        .filter(|&i| row.iter().enumerate().all(|(k, &v)| v == 1000. + (i + k) as f32))
        .map(|i| 4 * i as u64)
}

#[derive(Debug)]
pub struct Report {
    pub lines: Vec<String>,
    pub pass: bool,
}

/// `dir` holds move-128.dxnn and attention.dxnn, and optionally
/// probe_x.bin and probe_y.bin: one attention input frame and its
/// expected output (a frame already run on silicon).
pub fn run(dir: &Path, spin_us: u32) -> Result<Report> {
    let paths = [dir.join("move-128.dxnn"), dir.join("attention.dxnn")];
    let frame = match (std::fs::read(dir.join("probe_x.bin")), std::fs::read(dir.join("probe_y.bin"))) {
        (Ok(x), Ok(y)) => Some((x, y)),
        _ => None,
    };
    let mut tables = vec![(TABLE, bytemuck::cast_slice::<f32, u8>(&table()).to_vec())];
    if let Some((x, _)) = &frame {
        tables.push((FRAME_A, x.clone()));
        tables.push((FRAME_B, x.clone()));
    }
    let plan = SessionPlan::open(&paths)?;
    if let Some((x, y)) = &frame {
        let m = &plan.models()[1];
        if x.len() != m.input_bytes as usize || y.len() != m.output_bytes as usize {
            return Err(Error::invalid("probe frame does not match attention.dxnn"));
        }
    }
    let mut s = plan.with_arena(Arena { bytes: BYTES, tables, ..Arena::default() }).load(Submission::Fast, spin_us)?;
    let (mut lines, mut pass) = (Vec::new(), true);
    let mut out = vec![0f32; 128];
    let want = table();
    // 1. Rebinding reads: each move copies a table row into DST and returns it.
    for o in OFFSETS {
        let call = ArenaCall { graph: 0, input: DST - 256, row: Some(TABLE + o) };
        s.arena_call(call, None, Some(bytemuck::cast_slice_mut(&mut out)))?;
        let ok = out[..] == want[o as usize / 4..o as usize / 4 + 128];
        pass &= ok;
        let got = located(&out).map_or("none".into(), |g| format!("+{g}"));
        lines.push(format!("rebind src=+{o} returned={got} {}", if ok { "MATCH" } else { "DIFF" }));
    }
    // 2. A SKIP_OUT store at an unaligned and an aligned destination, read back by rebinding.
    for dst in [DST + 8192 + 512, DST + 16384] {
        s.arena_call(ArenaCall { graph: 0, input: dst - 256, row: Some(TABLE + 512) }, None, None)?;
        out.fill(0.);
        s.arena_call(
            ArenaCall { graph: 0, input: DST - 256, row: Some(dst) },
            None,
            Some(bytemuck::cast_slice_mut(&mut out)),
        )?;
        let ok = out[..] == want[128..256];
        pass &= ok;
        let got = located(&out).map_or("none".into(), |g| format!("+{g}"));
        lines.push(format!("store dst=+{} readback={got} {}", dst - DST, if ok { "MATCH" } else { "DIFF" }));
    }
    // 3. The attention graph at a page-aligned and an unaligned input base.
    if let Some((_, y)) = &frame {
        let want: &[f32] = bytemuck::cast_slice(y);
        let mut got = vec![0f32; want.len()];
        for (name, base) in [("aligned", FRAME_A), ("unaligned", FRAME_B)] {
            s.arena_call(
                ArenaCall { graph: 1, input: base, row: None },
                None,
                Some(bytemuck::cast_slice_mut(&mut got)),
            )?;
            let exact = got.iter().zip(want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
            let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let ok = got.iter().zip(want).all(|(a, b)| a.is_finite() && (a - b).abs() <= 5e-4 + 5e-4 * b.abs());
            pass &= ok;
            lines.push(format!(
                "attention {name} base=+{base} exact={exact}/{} max_abs={worst:.3e} {}",
                want.len(),
                if ok { "MATCH" } else { "DIFF" }
            ));
        }
    }
    Ok(Report { lines, pass })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returned_rows_are_located_in_the_table() {
        let t = table();
        assert_eq!(located(&t[16..144]), Some(64));
        assert_eq!(located(&t[0..128]), Some(0));
        let mut bad = t[16..144].to_vec();
        bad[5] = 0.;
        assert_eq!(located(&bad), None);
        assert_eq!(located(&[0.; 128]), None);
    }
}
