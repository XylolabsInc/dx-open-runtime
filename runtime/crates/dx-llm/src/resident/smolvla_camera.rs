// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Packed RGB8 through the calibrated SmolVLA Step A patch embedding.
//! Only the original frame is uploaded. The result stays in the arena.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, bytes, check};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, DType, Session, SessionPlan, Submission};
use std::path::Path;

pub const RGB: usize = 480 * 640 * 3;
const WORDS: usize = 1024 * 768;
const BATCH: usize = 128 * 768;
const BLOCK: usize = 32768;
const FRAME: u64 = 4096;

#[derive(Debug)]
pub struct Camera {
    calls: Vec<ArenaCall>,
    result: u64,
    diagnostic: u64,
    pub device_bytes: u64,
}

impl Camera {
    pub fn load(dir: &Path) -> Result<(Self, Session)> {
        let plan = SessionPlan::open(&["prep.dxnn", "move.dxnn", "vision_patch.dxnn"].map(|f| dir.join(f)))?;
        let m = plan.models();
        let prep = &m[0];
        check(
            matches!(prep.inputs.as_slice(),[x] if x.dtype==DType::U8&&x.shape==[1,480,640,3]&&x.offset==0&&x.stride==1920&&!x.transpose)
                && prep.input_bytes as usize == RGB
                && matches!(prep.outputs.as_slice(),[x] if x.dtype==DType::F32&&x.shape==[1,WORDS as u32]&&x.offset==0&&!x.transpose)
                && u64::from(prep.output_bytes) == bytes(WORDS)
                && prep.output_arena >= prep.output_bytes
                && prep.output_arena.is_multiple_of(64),
            "camera expects packed 640x480 RGB8 and 1024 CHW patches",
        )?;
        check_move_graph(&m[1], BLOCK, "camera transfer")?;
        check_flat_graph(&m[2], 2 * BATCH, BATCH, "vision patch embedding")?;
        let patches = FRAME + RGB as u64;
        let position = patches + u64::from(prep.output_arena) + 256;
        let stage = position + bytes(WORDS) + 256;
        let projected = stage + bytes(2 * BATCH);
        let result = projected + u64::from(m[2].output_arena) + 256;
        let diagnostic = result + bytes(WORDS);
        let arena_bytes = (diagnostic + 256 + bytes(BLOCK)).next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + arena_bytes;
        check(device_bytes <= LIMIT, "SmolVLA camera exceeds device budget")?;
        let table = dir.join("position.bin");
        check(
            std::fs::metadata(&table).map_err(|e| Error::system("vision position table", &e))?.len() == bytes(WORDS),
            "vision position extent",
        )?;
        let mut calls = vec![ArenaCall { graph: 0, input: FRAME, row: None }];
        let transfer = |src, dst| ArenaCall::row_move(1, &m[1], arena_bytes, src, dst, None);
        for start in (0..WORDS).step_by(BATCH) {
            for (origin, dest) in [(patches, stage), (position, stage + bytes(BATCH))] {
                for offset in (0..BATCH).step_by(BLOCK) {
                    calls.extend(transfer(origin + bytes(start + offset), dest + bytes(offset))?);
                }
            }
            calls.push(ArenaCall { graph: 2, input: stage, row: None });
            for offset in (0..BATCH).step_by(BLOCK) {
                calls.extend(transfer(projected + bytes(offset), result + bytes(start + offset))?);
            }
        }
        let arena = Arena { bytes: arena_bytes, tables: vec![], files: vec![(position, table)] };
        let session = plan.with_arena(arena).load(Submission::Fast, 0)?;
        Ok((Self { calls, result, diagnostic, device_bytes }, session))
    }

    pub fn calls(&self) -> usize {
        self.calls.len()
    }

    pub fn encode(&self, session: &mut Session, rgb: &[u8]) -> Result<(u64, u64)> {
        check(rgb.len() == RGB, "SmolVLA camera input size")?;
        let mut us = 0;
        for (i, &call) in self.calls.iter().enumerate() {
            us += u64::from(session.arena_call(call, (i == 0).then_some(rgb), None)?);
        }
        Ok((self.result, us))
    }

    /// Diagnostic readback only, excluded from the speed test.
    pub fn read_features(&self, session: &mut Session) -> Result<Vec<u8>> {
        let mut data = vec![0; 4 * WORDS];
        for (i, dst) in data.chunks_exact_mut(4 * BLOCK).enumerate() {
            let call = ArenaCall { graph: 1, input: self.diagnostic, row: Some(self.result + bytes(i * BLOCK)) };
            session.arena_call(call, None, Some(dst))?;
        }
        Ok(data)
    }
}
