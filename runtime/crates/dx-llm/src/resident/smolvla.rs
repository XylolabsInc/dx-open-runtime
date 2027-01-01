// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! SmolVLA-base flow operations. The velocity network is a separate producer.
//! The replay kit supplies its projected action and velocity rows from traces.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, bytes, check};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, Session, SessionPlan, Submission};
use std::path::Path;

const N: usize = 1600;
const HALF: usize = 18048;
const TIME: usize = 768;
const STEPS: usize = 10;
const TRAJECTORY: usize = N + STEPS * (N + 2 * HALF);
const X: u64 = 4096;

#[derive(Debug)]
pub struct Flow {
    join: u64,
    action: u64,
    rows: u64,
    pub device_bytes: u64,
}

impl Flow {
    pub fn load(dir: &Path) -> Result<(Self, Session)> {
        let mut paths = ["join", "update", "actions"].map(|s| dir.join(format!("{s}.dxnn"))).to_vec();
        let widths = [N, HALF, TIME];
        paths.extend(widths.map(|n| dir.join(format!("move-{n}.dxnn"))));
        let plan = SessionPlan::open(&paths)?;
        let m = plan.models();
        check_flat_graph(&m[0], 2 * HALF + TIME, 72000, "SmolVLA time")?;
        check_flat_graph(&m[1], 2 * N, N, "SmolVLA Euler")?;
        check_flat_graph(&m[2], N, 320, "SmolVLA actions")?;
        for (i, w) in widths.into_iter().enumerate() {
            check_move_graph(&m[3 + i], w, "SmolVLA move")?;
        }
        let join = (X + bytes(2 * N) + u64::from(m[1].output_arena) + 256).next_multiple_of(256);
        let action = (join + bytes(2 * HALF + TIME) + u64::from(m[0].output_arena) + 256).next_multiple_of(256);
        let rows = (action + bytes(N) + u64::from(m[2].output_arena) + 256).next_multiple_of(256);
        let data = dir.join("rows.bin");
        let size = bytes(STEPS * TIME + 4 * TRAJECTORY);
        check(
            std::fs::metadata(&data).map_err(|e| Error::system("SmolVLA replay", &e))?.len() == size,
            "SmolVLA replay extent mismatch",
        )?;
        let arena_bytes = (rows + size).next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + arena_bytes;
        check(device_bytes <= LIMIT, "SmolVLA flow exceeds device budget")?;
        let arena = Arena { bytes: arena_bytes, tables: vec![], files: vec![(rows, data)] };
        let session = plan.with_arena(arena).load(Submission::Fast, 0)?;
        Ok((Self { join, action, rows, device_bytes }, session))
    }

    /// Addresses of initial noise, ten velocities and ten projected action batches.
    pub fn sample(&self, index: usize) -> Result<(u64, u64, u64)> {
        check(index < 4, "SmolVLA replay observation out of range")?;
        let start = self.rows + bytes(STEPS * TIME + index * TRAJECTORY);
        Ok((start, start + bytes(N), start + bytes((STEPS + 1) * N)))
    }

    fn copy(session: &mut Session, graph: usize, src: u64, dst: u64) -> Result<u64> {
        let mut us = 0;
        for call in ArenaCall::row_move(graph, session.model(graph)?, session.arena_bytes(), src, dst, None)? {
            us += u64::from(session.arena_call(call, None, None)?);
        }
        Ok(us)
    }

    pub fn begin(&self, session: &mut Session, noise: u64) -> Result<u64> {
        Self::copy(session, 3, noise, X)
    }

    pub fn state(&self) -> u64 {
        X
    }

    /// Select the resident time row and return the address of 50 x 1440 features.
    pub fn condition(
        &self,
        session: &mut Session,
        step: usize,
        projected: u64,
        diagnostic: Option<&mut [u8]>,
    ) -> Result<(u64, u64)> {
        check(step < STEPS, "SmolVLA time step out of range")?;
        let mut us = 0;
        for offset in [0, bytes(HALF)] {
            let src = projected.checked_add(offset).ok_or_else(|| Error::invalid("projected address overflow"))?;
            us += Self::copy(session, 4, src, self.join + offset)?;
        }
        us += Self::copy(session, 5, self.rows + bytes(step * TIME), self.join + bytes(2 * HALF))?;
        let call = ArenaCall { graph: 0, input: self.join, row: None };
        us += u64::from(session.arena_call(call, None, diagnostic)?);
        Ok((self.join + bytes(2 * HALF + TIME), us))
    }

    pub fn update(&self, session: &mut Session, velocity: u64, diagnostic: Option<&mut [u8]>) -> Result<u64> {
        let mut us = Self::copy(session, 3, velocity, X + bytes(N))?;
        let call = ArenaCall { graph: 1, input: X, row: None };
        us += u64::from(session.arena_call(call, None, diagnostic)?);
        Ok(us + Self::copy(session, 3, X + bytes(2 * N), X)?)
    }

    /// The first 300 floats at the returned address are the packed action chunk.
    pub fn finish(&self, session: &mut Session, diagnostic: Option<&mut [u8]>) -> Result<(u64, u64)> {
        let mut us = Self::copy(session, 3, X, self.action)?;
        let call = ArenaCall { graph: 2, input: self.action, row: None };
        us += u64::from(session.arena_call(call, None, diagnostic)?);
        Ok((self.action + bytes(N), us))
    }
}
