// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.

//! Ling-3.0-tiny routed FFNs. Static rows, scale parameters and W4 expert
//! banks are loaded once. Only a 64-byte dispatch packet crosses the host
//! boundary. The output is an arena address that the next graph can consume.
use super::qwen3_vl_full::{check_flat_graph, check_move_graph};
use super::{LIMIT, check};
use crate::ling3::device::expert_offsets;
use crate::{Error, Result};
use dx_rt::{Arena, ArenaBinding, ArenaCall, Session, SessionPlan, Submission};
use std::path::Path;

const LAYERS: usize = 23;
const EXPERTS: usize = 128;
const H: usize = 1536;
const ROW: u64 = 4 * H as u64;
const PARAM: u64 = 256;
const HEADER: u64 = 128;
const MOVE: usize = 0;
const ENCODE: usize = 1;
const COMBINE: usize = 2;
const K: usize = 8;
pub const CALLS: usize = 1 + 1 + 1 + 1 + K + 1;

/// These byte offsets are relative to a layer's input row. Extended
/// bindings protect earlier outputs while the next graph writes past them.
const PLANES: u64 = ROW + PARAM;
const SHARED: u64 = PLANES + 2 * ROW;
const IDS: u64 = SHARED + ROW;
const ROUTED: u64 = IDS + HEADER;
const OUTPUT: u64 = ROUTED + K as u64 * ROW;

#[derive(Debug)]
struct Layer {
    router: usize,
    expert: usize,
    offsets: Vec<u64>,
    shared: u64,
    stage: u64,
    samples: u64,
}

#[derive(Debug)]
pub struct Bank {
    layers: Vec<Layer>,
    diagnostic: u64,
    pub device_bytes: u64,
}

#[derive(Debug)]
pub struct Dispatch {
    pub ids: [u8; 64],
    pub output: u64,
    pub firmware_us: u64,
}

fn row_id(bits: u32) -> Result<usize> {
    // Exact integer FP32 lanes, without float conversion, selection or sorting.
    if bits == 0 {
        return Ok(0);
    }
    if !(0x3f80_0000..=0x42fe_0000).contains(&bits) {
        return Err(Error::runtime("expert ID outside 0..128"));
    }
    let shift = 150 - (bits >> 23);
    let significand = (bits & 0x7f_ffff) | 0x80_0000;
    check(significand & ((1 << shift) - 1) == 0, "fractional expert ID")?;
    Ok((significand >> shift) as usize)
}

fn binding(bytes: u64) -> ArenaBinding {
    ArenaBinding { input_bytes: Some(bytes as u32), ..Default::default() }
}

fn file_len(path: &Path) -> Result<u64> {
    Ok(std::fs::metadata(path).map_err(|e| Error::system(&path.display().to_string(), &e))?.len())
}

impl Bank {
    /// The overlay contains the dispatch graphs, fixed two-plane parameters
    /// and eight diagnostic inputs per layer. The base kit supplies all 129
    /// expert rows per layer. A local table directory is optional for simulation.
    pub fn load(base: &Path, overlay: &Path, tables: Option<&Path>) -> Result<(Self, Session)> {
        let plan = SessionPlan::open(&Self::paths(base, overlay))?;
        let (bank, arena) = Self::plan(&plan, base, overlay, tables)?;
        let session = plan.with_arena(arena).load(Submission::Fast, 0)?;
        Ok((bank, session))
    }

    pub(super) fn paths(base: &Path, overlay: &Path) -> Vec<std::path::PathBuf> {
        let g = base.join("base/graphs");
        let mut paths = vec![
            overlay.join("move.dxnn"),
            base.join("export/graphs/ling3_two_plane.dxnn"),
            overlay.join("combine.dxnn"),
        ];
        for i in 1..=LAYERS {
            paths.push(overlay.join(format!("l{i:02}.dxnn")));
            paths.push(g.join(format!("l{i:02}_experts/experts.dxnn")));
        }
        paths
    }

    pub(super) fn plan(
        plan: &SessionPlan,
        base: &Path,
        overlay: &Path,
        tables: Option<&Path>,
    ) -> Result<(Self, Arena)> {
        let g = base.join("base/graphs");
        let models = plan.models();
        check_move_graph(&models[MOVE], H, "row move")?;
        check_flat_graph(&models[ENCODE], H + 64, 2 * H, "two plane")?;
        check_flat_graph(&models[COMBINE], 9 * H + 32, H, "compact combine")?;
        let mut arena = Arena::default();
        let mut cursor = 4096u64;
        let mut layers = Vec::new();
        for i in 1..=LAYERS {
            let router = 3 + 2 * (i - 1);
            let expert = router + 1;
            check_flat_graph(&models[router], H, 16, "dispatch")?;
            check(models[router].output_arena >= HEADER as u32, "missing resident weights")?;
            check_flat_graph(&models[expert], 2 * H, H, "expert")?;
            let dir = g.join(format!("l{i:02}_experts"));
            let table = match tables {
                Some(root) => root.join(format!("{i:02}.bin")),
                None => dir.join("table.bin"),
            };
            let index =
                std::fs::read_to_string(dir.join("index.json")).map_err(|e| Error::system("expert index", &e))?;
            let (mut offsets, shared) = expert_offsets(&index, EXPERTS)?;
            let stride = u64::from(models[expert].weight.size);
            let len = file_len(&table)?;
            let mut ordered = offsets.clone();
            ordered.push(shared);
            ordered.sort_unstable();
            check(
                stride > 0 && len == 129 * stride && ordered.iter().enumerate().all(|(j, &o)| o == stride * j as u64),
                "expert table is incomplete, aliased or out of bounds",
            )?;
            arena.files.push((cursor, table));
            for offset in &mut offsets {
                *offset += cursor;
            }
            let shared = cursor + shared;
            cursor += len;
            let rows = overlay.join(format!("l{i:02}.rows"));
            let params = overlay.join(format!("l{i:02}.params"));
            check(file_len(&rows)? == 8 * ROW && file_len(&params)? == PARAM, "incorrect Ling input extent")?;
            let samples = cursor;
            arena.files.push((samples, rows));
            let stage = samples + 8 * ROW + PARAM;
            arena.files.push((stage + ROW, params));
            let extent = |at: u64, graph: usize| at + u64::from(models[graph].output_arena);
            cursor = stage
                + extent(PLANES, ENCODE)
                    .max(extent(IDS, router))
                    .max(extent(OUTPUT - ROW, expert))
                    .max(extent(OUTPUT, COMBINE));
            layers.push(Layer { router, expert, offsets, shared, samples, stage });
        }
        let diagnostic = cursor;
        arena.bytes = (diagnostic + PARAM + ROW).next_multiple_of(4096);
        let device_bytes = plan.memory_for(Submission::Fast, &[], None)?.device_bytes() + arena.bytes;
        check(device_bytes <= LIMIT, "Ling MoE bank exceeds device memory")?;
        Ok((Self { layers, diagnostic, device_bytes }, arena))
    }

    fn layer(&self, layer: usize) -> Result<&Layer> {
        self.layers.get(layer.wrapping_sub(1)).ok_or_else(|| Error::invalid("expected Ling routed layer 1..23"))
    }

    pub fn sample(&self, layer: usize, index: usize) -> Result<u64> {
        check(index < 8, "Ling sample out of range")?;
        Ok(self.layer(layer)?.samples + ROW * index as u64)
    }

    /// Select an already resident normalized hidden row. No host tensor
    /// upload or activation readback occurs during this call.
    pub fn forward(&self, session: &mut Session, layer: usize, src: u64) -> Result<Dispatch> {
        let l = self.layer(layer)?;
        let x = l.stage;
        let planes = x + PLANES;
        let mut us = 0u64;
        for call in ArenaCall::row_move(MOVE, session.model(MOVE)?, session.arena_bytes(), src, x, None)? {
            us += u64::from(session.arena_call(call, None, None)?);
        }
        let mut run = |graph, input, row, span, read: Option<&mut [u8]>| -> Result<()> {
            let call = ArenaCall { graph, input, row };
            us += u64::from(session.arena_call_bound(call, binding(span), None, read)?);
            Ok(())
        };
        run(ENCODE, x, None, PLANES, None)?;
        run(l.expert, planes, Some(l.shared), 2 * ROW, None)?;
        let mut ids = [0u8; 64];
        run(l.router, x, None, IDS, Some(&mut ids))?;
        check(ids[32..].iter().all(|&v| v == 0), "nonzero expert ID padding")?;
        let mut rows = [0; K];
        for (row, value) in rows.iter_mut().zip(ids.chunks_exact(4)) {
            *row = l.offsets[row_id(u32::from_le_bytes(value.try_into().unwrap()))?];
        }
        for (slot, row) in rows.into_iter().enumerate() {
            run(l.expert, planes, Some(row), ROUTED - PLANES + slot as u64 * ROW, None)?;
        }
        run(COMBINE, x + SHARED, None, OUTPUT - SHARED, None)?;
        Ok(Dispatch { ids, output: x + OUTPUT, firmware_us: us })
    }

    /// Separate diagnostic path excluded from timing.
    pub fn read_output(&self, session: &mut Session, step: &Dispatch) -> Result<Vec<u8>> {
        let mut data = vec![0u8; ROW as usize];
        let call = ArenaCall { graph: MOVE, input: self.diagnostic, row: Some(step.output) };
        session.arena_call(call, None, Some(&mut data))?;
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn dispatch_accepts_exact_expert_addresses_only() {
        for i in 0..128 {
            assert_eq!(super::row_id((i as f32).to_bits()).unwrap(), i);
        }
        for value in [-1., -0., 0.5, 7.5, 128., f32::NAN, f32::INFINITY] {
            assert!(super::row_id(value.to_bits()).is_err());
        }
    }
}
