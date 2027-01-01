// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! SmolVLA StateLast prefix, second block. After 128 image tokens the
//! next 12 text tokens and the raw robot state share a 128-row projection.
//! Padding is supplied by the zeroed arena. No host tensor construction.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, bytes, check};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, Session, SessionPlan, Submission};
use std::{fs, path::Path};

const STATE: u64 = 4096;
const H: usize = 960;
const Q: usize = 1600;
const ROW: u64 = 1984;
const TOKENS: usize = 12;
pub const CALLS: usize = 2 * (TOKENS + 1) + 1;

#[derive(Debug)]
pub struct Prefix {
    ids: Vec<u32>,
    table: u64,
    embed: u64,
    batch: u64,
    scratch: u64,
    pub device_bytes: u64,
}
impl Prefix {
    pub fn load(root: &Path) -> Result<(Self, Session)> {
        let dir = root.join("prefix");
        let plan = SessionPlan::open(&[
            dir.join("state_proj.dxnn"),
            dir.join("embed.dxnn"),
            dir.join("prefix_00_qkv.dxnn"),
            root.join("vattn/move-960.dxnn"),
            root.join("flow/move-1600.dxnn"),
        ])?;
        let m = plan.models();
        for (j, (k, n)) in [(64, H), (64, H), (128 * H, 128 * Q)].into_iter().enumerate() {
            check_flat_graph(&m[j], k, n, "SmolVLA state and prefix")?;
        }
        check(u64::from(m[1].weight.size) == ROW, "SmolVLA text embedding stride")?;
        check_move_graph(&m[3], H, "SmolVLA hidden")?;
        check_move_graph(&m[4], Q, "SmolVLA QKV")?;
        let raw = fs::read(dir.join("rows.ids")).map_err(|e| Error::system("SmolVLA token index", &e))?;
        let ids: Vec<_> = raw.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect();
        check(
            !ids.is_empty()
                && raw.len() == 4 * ids.len()
                && ids.windows(2).all(|x| x[0] < x[1])
                && ids[ids.len() - 1] < 49280,
            "SmolVLA token map",
        )?;
        let after = |start: u64, j: usize| start + u64::from(m[j].input_bytes) + u64::from(m[j].output_arena) + 256;
        let embed = after(STATE, 0);
        let batch = after(embed, 1);
        let scratch = after(batch, 2);
        let table = after(scratch, 4);
        let arena_bytes = (table + ROW * ids.len() as u64).next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + arena_bytes;
        check(device_bytes <= LIMIT, "SmolVLA prefix exceeds memory limit")?;
        let mut files = Vec::new();
        for (offset, size, file) in [(STATE, 24, "state.bin"), (table, ROW * ids.len() as u64, "rows.bin")] {
            let path = dir.join(file);
            check(
                fs::metadata(&path).map_err(|e| Error::system(file, &e))?.len() == size,
                "SmolVLA prefix input length",
            )?;
            files.push((offset, path));
        }
        let session = plan.with_arena(Arena { bytes: arena_bytes, files, tables: vec![] }).load(Submission::Fast, 0)?;
        Ok((Self { ids, table, embed, batch, scratch, device_bytes }, session))
    }

    /// The state comes from the recorded six-FP32 observation unless a native
    /// padded state packet is supplied. Return the QKV address and elapsed firmware time.
    pub fn project(&self, s: &mut Session, tokens: &[u32], state: Option<&[u8; 256]>) -> Result<(u64, u64)> {
        check(tokens.len() == TOKENS, "SmolVLA text length")?;
        let mut rows = [0; TOKENS];
        for (row, t) in rows.iter_mut().zip(tokens) {
            let i = self.ids.binary_search(t).map_err(|_| Error::invalid("SmolVLA token not resident"))?;
            *row = self.table + ROW * i as u64;
        }
        let mut us = 0u64;
        let mut call = |graph, input, row, data| -> Result<()> {
            us += u64::from(s.arena_call(ArenaCall { graph, input, row }, data, None)?);
            Ok(())
        };
        for (i, row) in rows.into_iter().enumerate() {
            call(1, self.embed, Some(row), None)?;
            call(3, self.batch + bytes(i * H) - 256, Some(self.embed + 256), None)?;
        }
        call(0, STATE, None, state.map(|v| v.as_slice()))?;
        call(3, self.batch + bytes(TOKENS * H) - 256, Some(STATE + 256), None)?;
        call(2, self.batch, None, None)?;
        Ok((self.batch + bytes(128 * H), us))
    }

    pub fn diagnostic(&self, s: &mut Session) -> Result<Vec<u8>> {
        let mut out = vec![0; 4 * (TOKENS + 1) * Q];
        for (i, row) in out.chunks_mut(4 * Q).enumerate() {
            let src = self.batch + bytes(128 * H + i * Q);
            s.arena_call(ArenaCall { graph: 4, input: self.scratch, row: Some(src) }, None, Some(row))?;
        }
        Ok(out)
    }
}
