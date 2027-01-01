// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Fixed road and cabin replays. Historical inputs and camera calibration
//! are supplied by the caller. Intermediate images and features stay resident.
use super::qwen3_vl_full::check_move_graph;
use super::{LIMIT, check};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaBinding, ArenaCall, DType, Session, SessionPlan, Submission};
use std::path::Path;

#[derive(Clone, Copy, Debug)]
pub enum Stream {
    Road,
    Cabin,
}

#[derive(Debug)]
pub struct Replay {
    frames: Vec<Vec<ArenaCall>>,
    chunks: Option<[ArenaCall; 2]>,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub device_bytes: u64,
}

impl Stream {
    pub fn name(self) -> &'static str {
        match self {
            Self::Road => "driving-packed-road",
            Self::Cabin => "monitoring-packed-cabin",
        }
    }

    pub fn load(self, root: &Path, count: usize) -> Result<(Replay, Session)> {
        check((1..=64).contains(&count), "openpilot frame count")?;
        let dir = root.join(self.name());
        let road = matches!(self, Self::Road);
        let mut paths = vec![
            if road { root.join("road.dxnn") } else { dir.join("prep.dxnn") },
            if road { dir.join("vision.dxnn") } else { root.join("pad.dxnn") },
            dir.join("model.dxnn"),
        ];
        if !road {
            paths.push(dir.join("post.dxnn"));
        }
        let moves = paths.len();
        let aux: &[(&str, usize, usize, u64)] = if road {
            &[("desire_hist", 800, 256, 4096), ("feat_hist", 49152, 12288, 5120), ("traffic_convention", 8, 64, 54272)]
        } else {
            &[("calib", 12, 64, 22118400)]
        };
        for &(_, _, words, _) in aux {
            paths.push(root.join(format!("move-{words}.dxnn")));
        }
        let plan = SessionPlan::open(&paths)?;
        let m = plan.models();
        let sizes: &[(u32, u32)] = if road {
            &[(786432, 8388608), (8388608, 4096), (54528, 12800)]
        } else {
            &[(1382400, 5529600), (5529600, 22118400), (22118656, 2304), (2304, 256)]
        };
        let mut at = 4096;
        let mut end = at;
        let mut stages = Vec::new();
        for (graph, &(input, output)) in sizes.iter().enumerate() {
            let g = &m[graph];
            let kind = if graph == 0 { DType::U8 } else { DType::F32 };
            check(
                matches!(g.inputs.as_slice(), [x] if x.dtype==kind && x.offset==0 && x.transpose==(road && graph==1))
                    && matches!(g.outputs.as_slice(), [y] if y.dtype==DType::F32 && y.offset==0 && y.transpose==(!road && graph==0))
                    && g.input_bytes == input
                    && g.output_bytes == output,
                "openpilot graph layout",
            )?;
            stages.push(ArenaCall { graph, input: at, row: None });
            at += u64::from(input);
            end = end.max(at + u64::from(g.output_arena));
        }
        let mut tables = vec![];
        let mut frames = vec![];
        let mut next = end.next_multiple_of(4096);
        for frame in 0..count {
            let mut ops = stages[..2].to_vec();
            for (i, &(name, len, words, dst)) in aux.iter().enumerate() {
                let graph = moves + i;
                check_move_graph(&m[graph], words, name)?;
                let file = dir.join(format!("inputs/{name}_{frame}.bin"));
                let mut row = std::fs::read(file).map_err(|e| Error::system("openpilot input", &e))?;
                check(row.len() == len, "openpilot auxiliary extent")?;
                row.resize(words * 4, 0);
                let src = next;
                next += row.len() as u64;
                tables.push((src, row));
                ops.extend(ArenaCall::row_move(graph, &m[graph], next, src, stages[2].input + dst, None)?);
            }
            ops.extend_from_slice(&stages[2..]);
            frames.push(ops);
        }
        let bytes = next.next_multiple_of(4096);
        for &call in frames.iter().flatten() {
            call.validate(&m[call.graph], bytes)?;
        }
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + bytes;
        check(device_bytes <= LIMIT, "openpilot arena exceeds device budget")?;
        // The upload window holds one half of a packed cabin frame. Use the
        // move graph's unused input for each half. Its 256-byte result is
        // overwritten by the next upload or preprocessing, respectively.
        let chunks = if road {
            None
        } else {
            let pair = [0, 691200].map(|offset| ArenaCall { graph: moves, input: stages[0].input + offset, row: None });
            for call in pair {
                call.validate_bound(&m[moves], bytes, chunk_binding())?;
            }
            Some(pair)
        };
        let replay = Replay {
            chunks,
            frames,
            input_bytes: m[0].input_bytes as usize,
            output_bytes: m[moves - 1].output_bytes as usize,
            device_bytes,
        };
        let sent = if road { 786432 } else { 691200 };
        let session = plan
            .with_arena(Arena { bytes, tables, files: vec![] })
            .with_packed_window(4096 + u64::from(sent))
            .load(Submission::Fast, 0)?;
        check(session.packed_arena_dma(sent, 0) == Some("window"), "openpilot upload window")?;
        Ok((replay, session))
    }
}

impl Replay {
    /// Return the final packed output unchanged. No per-frame layout conversions.
    pub fn run(&self, session: &mut Session, index: usize, frame: &[u8], output: &mut [u8]) -> Result<(usize, u64)> {
        check(frame.len() == self.input_bytes && output.len() == self.output_bytes, "openpilot I/O extent")?;
        let calls = self.frames.get(index).ok_or_else(|| Error::invalid("openpilot frame index"))?;
        let mut us = 0;
        if let Some(pair) = self.chunks {
            for (call, half) in pair.into_iter().zip(frame.chunks_exact(691200)) {
                us += u64::from(session.arena_call_bound(call, chunk_binding(), Some(half), None)?);
            }
        }
        for (i, &call) in calls.iter().enumerate() {
            let read = if i + 1 == calls.len() { Some(&mut *output) } else { None };
            us += u64::from(session.arena_call(call, (i == 0 && self.chunks.is_none()).then_some(frame), read)?);
        }
        Ok((calls.len() + if self.chunks.is_some() { 2 } else { 0 }, us))
    }
}

fn chunk_binding() -> ArenaBinding {
    ArenaBinding { input_bytes: Some(691200), ..Default::default() }
}
