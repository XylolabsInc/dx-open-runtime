// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Ling MLA over resident [q_a | kv_a | g] and folded U_K q_b rows.
//! The two calls are split so that q_b can consume prepare's normalized row.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, bytes, check};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, Session, SessionPlan, Submission};
use std::path::Path;

const ROT: usize = 4096;
const A: usize = 896;
const B: usize = 9216;
const GATE: usize = ROT + B;
const MASK: usize = GATE + 64;
const LATENT: usize = MASK + 64;
const KEY: usize = LATENT + 64 * 512;
const INPUT: usize = KEY + 64 * 64;
const STAGE: u64 = 4096;
pub const CALLS: usize = 10;

#[derive(Debug)]
pub struct Attention {
    prep: u64,
    att: u64,
    out: u64,
    rotation: u64,
    masks: u64,
    rows: u64,
    diagnostic: u64,
    pos: usize,
    pending: bool,
    pub device_bytes: u64,
}

impl Attention {
    pub fn load(dir: &Path) -> Result<(Self, Session)> {
        let mut paths = vec![dir.join("prepare.dxnn"), dir.join("attend.dxnn")];
        let widths = [ROT, A, B, 512, 64, 2048];
        paths.extend(widths.map(|n| dir.join(format!("move-{n}.dxnn"))));
        let plan = SessionPlan::open(&paths)?;
        let m = plan.models();
        check_flat_graph(&m[0], ROT + A, A, "MLA prepare")?;
        check_flat_graph(&m[1], INPUT, 2048, "MLA attention")?;
        for (i, n) in widths.into_iter().enumerate() {
            check_move_graph(&m[i + 2], n, "MLA transfer")?;
        }
        let prep = STAGE + bytes(ROT + A);
        let att = prep + u64::from(m[0].output_arena);
        let out = att + bytes(INPUT);
        let rotation = out + u64::from(m[1].output_arena);
        let masks = rotation + bytes(64 * ROT);
        let rows = masks + bytes(64 * 64);
        let diagnostic = rows + bytes(8 * (A + B));
        let arena_bytes = (diagnostic + 256 + bytes(2048)).next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + arena_bytes;
        check(device_bytes <= LIMIT, "MLA exceeds device budget")?;
        let mut files = vec![];
        for (at, name, n) in
            [(rotation, "rotation.bin", 64 * ROT), (masks, "masks.bin", 64 * 64), (rows, "rows.bin", 8 * (A + B))]
        {
            let path = dir.join(name);
            check(
                std::fs::metadata(&path).map_err(|e| Error::system("MLA input", &e))?.len() == bytes(n),
                "MLA table extent mismatch",
            )?;
            files.push((at, path));
        }
        let arena = Arena {
            bytes: arena_bytes,
            tables: vec![(att + bytes(LATENT), vec![0; bytes(INPUT - LATENT) as usize])],
            files,
        };
        let session = plan.with_arena(arena).load(Submission::Fast, 0)?;
        Ok((Self { prep, att, out, rotation, masks, rows, diagnostic, pos: 0, pending: false, device_bytes }, session))
    }

    // Only positions 0..=pos are unmasked after the current append.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.pending = false;
    }

    pub fn sample(&self, index: usize) -> Result<(u64, u64)> {
        check(index < 8, "MLA replay row out of range")?;
        let a = self.rows + bytes(index * (A + B));
        Ok((a, a + bytes(A)))
    }

    fn transfer(session: &mut Session, graph: usize, src: u64, dst: u64) -> Result<u64> {
        let mut us = 0;
        for call in ArenaCall::row_move(graph, session.model(graph)?, session.arena_bytes(), src, dst, None)? {
            us += u64::from(session.arena_call(call, None, None)?);
        }
        Ok(us)
    }

    /// Return q_b's input address and the elapsed firmware microseconds.
    pub fn prepare(&mut self, session: &mut Session, a: u64) -> Result<(u64, u64)> {
        check(!self.pending && self.pos < 64, "MLA pending row or cache full")?;
        let mut us = Self::transfer(session, 2, self.rotation + bytes(self.pos * ROT), STAGE)?;
        us += Self::transfer(session, 3, a, STAGE + bytes(ROT))?;
        us += u64::from(session.arena_call(ArenaCall { graph: 0, input: STAGE, row: None }, None, None)?);
        self.pending = true;
        Ok((self.prep, us))
    }

    /// Append only the new compressed cache rows and return the gated heads.
    pub fn attend(&mut self, session: &mut Session, b: u64) -> Result<(u64, u64)> {
        check(self.pending, "MLA requires prepared q_a")?;
        let mut us = 0;
        for (graph, from, to) in [
            (2, self.rotation + bytes(self.pos * ROT), 0),
            (4, b, ROT),
            (6, self.prep + bytes(832), GATE),
            (6, self.masks + bytes(self.pos * 64), MASK),
            (5, self.prep + bytes(256), LATENT + self.pos * 512),
            (6, self.prep + bytes(768), KEY + self.pos * 64),
        ] {
            us += Self::transfer(session, graph, from, self.att + bytes(to))?;
        }
        us += u64::from(session.arena_call(ArenaCall { graph: 1, input: self.att, row: None }, None, None)?);
        self.pending = false;
        self.pos += 1;
        Ok((self.out, us))
    }

    /// Diagnostics only. Read the prepared row and gated heads.
    pub fn read_step(&self, session: &mut Session) -> Result<Vec<u8>> {
        check(self.pos > 0 && !self.pending, "MLA step incomplete")?;
        let mut data = vec![0; 4 * (A + 2048)];
        for (graph, src, start, end) in [(3, self.prep, 0, A), (7, self.out, A, A + 2048)] {
            let call = ArenaCall { graph, input: self.diagnostic, row: Some(src) };
            session.arena_call(call, None, Some(&mut data[4 * start..4 * end]))?;
        }
        Ok(data)
    }
}
