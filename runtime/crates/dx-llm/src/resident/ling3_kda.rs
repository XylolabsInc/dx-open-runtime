// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

//! Ling KDA recurrence with arena-resident state and convolution history.
//! Input is a resident projected row with beta padded to 64 lanes.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, bytes, check};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, Session, SessionPlan, Submission};
use std::path::Path;

const H: usize = 2048;
const BLOCK: usize = 32768;
const STATE: usize = 8 * BLOCK;
const HISTORY: usize = 9 * H;
const SAVED: usize = STATE + HISTORY;
const ROW: usize = 5 * H + 64;
const OUTPUT: usize = H + SAVED;
const STAGE: u64 = 4096;
pub const CALLS: usize = 11;

#[derive(Debug)]
pub struct Mixer {
    out: u64,
    rows: u64,
    zero: u64,
    diagnostic: u64,
    pub device_bytes: u64,
}

impl Mixer {
    /// Load one trained layer. The eight projected rows are for the replay kit.
    pub fn load(dir: &Path) -> Result<(Self, Session)> {
        let mut paths = vec![dir.join("mixer.dxnn")];
        let widths = [BLOCK, HISTORY, ROW, H];
        paths.extend(widths.map(|n| dir.join(format!("move-{n}.dxnn"))));
        let plan = SessionPlan::open(&paths)?;
        let models = plan.models();
        check_flat_graph(&models[0], SAVED + ROW, OUTPUT, "Ling KDA")?;
        for (i, width) in widths.into_iter().enumerate() {
            check_move_graph(&models[i + 1], width, "KDA transfer")?;
        }
        let out = STAGE + bytes(SAVED + ROW);
        let rows = out + u64::from(models[0].output_arena);
        let zero = rows + bytes(8 * ROW);
        let diagnostic = zero + bytes(SAVED);
        let arena_bytes = (diagnostic + 256 + bytes(BLOCK)).next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + arena_bytes;
        check(device_bytes <= LIMIT, "KDA layer exceeds device budget")?;
        let input = dir.join("rows.bin");
        check(
            std::fs::metadata(&input).map_err(|e| Error::system("KDA replay input", &e))?.len() == bytes(8 * ROW),
            "KDA replay extent mismatch",
        )?;
        let arena = Arena {
            bytes: arena_bytes,
            tables: vec![(zero, vec![0; bytes(SAVED) as usize])],
            files: vec![(rows, input)],
        };
        let mut session = plan.with_arena(arena).load(Submission::Fast, 0)?;
        let mixer = Self { out, rows, zero, diagnostic, device_bytes };
        mixer.reset(&mut session)?;
        Ok((mixer, session))
    }

    pub fn sample(&self, index: usize) -> Result<u64> {
        check(index < 8, "KDA replay row out of range")?;
        Ok(self.rows + bytes(index * ROW))
    }

    fn transfer(&self, session: &mut Session, graph: usize, src: u64, dst: u64) -> Result<u64> {
        let mut us = 0;
        for call in ArenaCall::row_move(graph, session.model(graph)?, session.arena_bytes(), src, dst, None)? {
            us += u64::from(session.arena_call(call, None, None)?);
        }
        Ok(us)
    }

    fn restore(&self, session: &mut Session, src: u64) -> Result<u64> {
        let mut us = 0;
        for block in 0..8 {
            let at = bytes(block * BLOCK);
            us += self.transfer(session, 1, src + at, STAGE + at)?;
        }
        Ok(us + self.transfer(session, 2, src + bytes(STATE), STAGE + bytes(STATE))?)
    }

    pub fn reset(&self, session: &mut Session) -> Result<()> {
        self.restore(session, self.zero)?;
        Ok(())
    }

    /// Return the mixed row address and summed firmware time. Copy the
    /// next transposed state and three raw history rows entirely on device.
    pub fn step(&self, session: &mut Session, src: u64) -> Result<(u64, u64)> {
        let mut us = self.transfer(session, 3, src, STAGE + bytes(SAVED))?;
        let call = ArenaCall { graph: 0, input: STAGE, row: None };
        us += u64::from(session.arena_call(call, None, None)?);
        us += self.restore(session, self.out + bytes(H))?;
        Ok((self.out, us))
    }

    /// Read mixed activations and the actual feedback rows for diagnostics only.
    pub fn read_step(&self, session: &mut Session) -> Result<Vec<u8>> {
        let mut data = Vec::with_capacity(4 * OUTPUT);
        let mut read = |graph, at, n| -> Result<()> {
            let call = ArenaCall { graph, input: self.diagnostic, row: Some(at) };
            let off = data.len();
            data.resize(off + 4 * n, 0);
            session.arena_call(call, None, Some(&mut data[off..]))?;
            Ok(())
        };
        read(4, self.out, H)?;
        for block in 0..8 {
            read(1, STAGE + bytes(block * BLOCK), BLOCK)?;
        }
        read(2, STAGE + bytes(STATE), HISTORY)?;
        Ok(data)
    }
}
