// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
//! Fixed SmolVLA replay. QKV remains row-major up to the device-side split.
//! A prefix cache is reused by joint attention. Cross projections have a
//! separate immutable input and replace the visible prefix only.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, bytes, check};
use crate::{Error, Result};
use dx_rt::{Arena, ArenaCall, Session, SessionPlan, Submission};
use std::path::Path;

const V: usize = 1024;
const P: usize = 141;
const A: usize = 50;
const CAP: usize = 192;
const PREFIX: usize = V * 2304;
const JOINT: usize = PREFIX + P * 1600;
const CROSS: usize = JOINT + A * 1600;
const K: usize = CROSS + A * 960;
const VALUE: usize = K + P * 320;
const TOTAL: usize = VALUE + P * 320;
const VI: usize = 2304 + V + 2 * V * 768;
const AI: usize = 1600 + CAP + 2 * CAP * 320;
const MOVES: [usize; 7] = [64, 192, 320, 768, 960, 1024, 1280];
const VO: usize = V * 768;
const SIZES: [usize; 4] = [VO, P * 960, A * 960, A * 960];

#[derive(Debug)]
pub struct Attention {
    calls: [Vec<ArenaCall>; 4],
    outputs: [u64; 4],
    diagnostic: u64,
    pub device_bytes: u64,
}

fn copy_call(n: usize, src: u64, dst: u64) -> ArenaCall {
    let graph = 4 + MOVES.iter().position(|&k| k == n).unwrap();
    ArenaCall { graph, input: dst - 256, row: Some(src) }
}

impl Attention {
    pub fn load(dir: &Path) -> Result<(Self, Session)> {
        let mut paths = ["vision", "action", "rope-15", "rope-20"].map(|s| dir.join(format!("{s}.dxnn"))).to_vec();
        paths.extend(MOVES.map(|n| dir.join(format!("move-{n}.dxnn"))));
        let plan = SessionPlan::open(&paths)?;
        let models = plan.models();
        for (m, (i, o)) in models.iter().zip([(VI, 768), (AI, 960), (1024, 960), (1344, 1280)]) {
            check_flat_graph(m, i, o, "policy attention")?;
        }
        for (i, n) in MOVES.into_iter().enumerate() {
            check_move_graph(&models[4 + i], n, "attention move")?;
        }
        let vision = 4096;
        let action = vision + bytes(VI) + u64::from(models[0].output_arena) + 256;
        let rot = action + bytes(AI) + u64::from(models[1].output_arena) + 256;
        let input = rot + bytes(1344) + u64::from(models[2].output_arena.max(models[3].output_arena)) + 256;
        let rope = input + bytes(TOTAL) + 256;
        let mask = rope + bytes((P + A) * 64) + 256;
        let masks = V + 52 * CAP;
        let result = mask + bytes(masks) + 256;
        let diagnostic = result + bytes(SIZES.iter().sum());
        let arena_bytes = (diagnostic + bytes(960) + 256).next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + arena_bytes;
        check(device_bytes <= LIMIT, "policy attention exceeds device budget")?;
        let mut files = vec![];
        for (at, n, name) in [(input, TOTAL, "input"), (rope, (P + A) * 64, "rope"), (mask, masks, "mask")] {
            let p = dir.join(format!("{name}.bin"));
            check(
                std::fs::metadata(&p).map_err(|e| Error::system("policy attention table", &e))?.len() == bytes(n),
                "attention table extent",
            )?;
            files.push((at, p));
        }
        let outputs = [result, result + bytes(VO), result + bytes(VO + P * 960), result + bytes(VO + (P + A) * 960)];
        let mut calls: [Vec<ArenaCall>; 4] = Default::default();
        let vc = vision + bytes(2304 + V);
        let ac = action + bytes(1600 + CAP);
        let v = &mut calls[0];
        v.push(copy_call(V, mask, vision + bytes(2304)));
        for i in 0..V {
            for plane in 0..2 {
                v.push(copy_call(768, input + bytes(i * 2304 + (plane + 1) * 768), vc + bytes((plane * V + i) * 768)));
            }
        }
        for i in 0..V {
            v.push(copy_call(768, input + bytes(i * 2304), vision));
            v.push(ArenaCall { graph: 0, input: vision, row: None });
            v.push(copy_call(768, vision + bytes(VI), result + bytes(i * 768)));
        }
        for (phase, first, count) in [(1, PREFIX, P), (2, JOINT, A), (3, CROSS, A)] {
            let cross = phase == 3;
            let graph = if cross { 2 } else { 3 };
            let width = if cross { 960 } else { 1280 };
            let list = &mut calls[phase];
            if cross {
                for (plane, offset) in [K, VALUE].into_iter().enumerate() {
                    for i in 0..P {
                        list.push(copy_call(320, input + bytes(offset + i * 320), ac + bytes((plane * CAP + i) * 320)));
                    }
                }
            }
            for i in 0..count {
                let pos = if phase == 2 { P + i } else { i };
                let src = input + bytes(first + i * if cross { 960 } else { 1600 });
                list.push(copy_call(width, src, rot));
                list.push(copy_call(64, rope + bytes(pos * 64), rot + bytes(width)));
                list.push(ArenaCall { graph, input: rot, row: None });
                let out = rot + bytes(width + 64);
                list.push(copy_call(960, out, outputs[phase] + bytes(i * 960)));
                if !cross {
                    list.push(copy_call(320, out + bytes(960), ac + bytes(pos * 320)));
                    list.push(copy_call(320, src + bytes(1280), ac + bytes((CAP + pos) * 320)));
                }
            }
            for i in 0..count {
                let visible = match phase {
                    1 => P - usize::from(i + 1 < P),
                    2 => P + i + 1,
                    _ => P,
                };
                let row = outputs[phase] + bytes(i * 960);
                list.push(copy_call(960, row, action));
                list.push(copy_call(CAP, mask + bytes(V + (visible - (P - 1)) * CAP), action + bytes(1600)));
                list.push(ArenaCall { graph: 1, input: action, row: None });
                list.push(copy_call(960, action + bytes(AI), row));
            }
        }
        for &call in calls.iter().flatten() {
            call.validate(&models[call.graph], arena_bytes)?;
        }
        let arena = Arena { bytes: arena_bytes, tables: vec![(ac, vec![0; 2 * CAP * 320 * 4])], files };
        let session = plan.with_arena(arena).load(Submission::Fast, 0)?;
        Ok((Self { calls, outputs, diagnostic, device_bytes }, session))
    }

    /// Return the output addresses, call counts and firmware microseconds.
    pub fn run(&self, session: &mut Session) -> Result<([u64; 4], [usize; 4], [u64; 4])> {
        let mut elapsed = [0; 4];
        for (i, calls) in self.calls.iter().enumerate() {
            for &call in calls {
                elapsed[i] += u64::from(session.arena_call(call, None, None)?);
            }
        }
        Ok((self.outputs, self.calls.each_ref().map(Vec::len), elapsed))
    }

    /// Feature readback for comparison with the independent CPU reference.
    pub fn diagnostic(&self, session: &mut Session) -> Result<Vec<u8>> {
        let mut result = vec![];
        for (i, &size) in SIZES.iter().enumerate() {
            let width = if i == 0 { 768 } else { 960 };
            for offset in (0..size).step_by(width) {
                let start = result.len();
                result.resize(start + 4 * width, 0);
                let call = copy_call(width, self.outputs[i] + bytes(offset), self.diagnostic + 256);
                session.arena_call(call, None, Some(&mut result[start..]))?;
            }
        }
        Ok(result)
    }
}
