// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Synchronous ABI 3 execution with persistent device storage and no
//! serial host fallback. Only terminal graphs need an output transfer.

use super::{
    CHUNK_BYTES, Device, DmaBuffer, Error, FastGraph, MapOutcome, PAGE, Plan, Residency, ResidentGraph, Result,
    SKIP_IN, SKIP_OUT, SessionPlan, align_page, mapping_size, place_graphs, upload_graphs,
};
use dxnn::Model;

/// All addresses are byte offsets relative to the arena after the reserved
/// first page. The driver sets OUTPUT immediately after INPUT.
#[derive(Clone, Copy, Debug)]
pub struct ResidentCall {
    pub graph: usize,
    pub input: u64,
    /// Rebind the full WEIGHT region to a read-only span within the arena.
    pub row: Option<u64>,
    pub return_word: bool,
}

fn range(at: u64, len: u64, bytes: u64) -> Result<u32> {
    if !at.is_multiple_of(64)
        || len == 0
        || at.checked_add(len).is_none_or(|e| e > bytes)
        || bytes > u64::from(u32::MAX) - PAGE
    {
        return Err(Error::invalid("resident region exceeds arena or is misaligned"));
    }
    Ok((PAGE + at) as u32)
}

impl ResidentCall {
    pub fn validate(&self, m: &Model, bytes: u64) -> Result<()> {
        let extent = u64::from(m.input_bytes) + u64::from(m.output_arena);
        range(self.input, extent, bytes)?;
        if m.input_bytes == 0
            || m.weight.size == 0
            || m.output_bytes < 4
            || m.output_bytes > m.output_arena
            || !m.input_bytes.is_multiple_of(64)
            || !m.output_arena.is_multiple_of(64)
        {
            return Err(Error::invalid("invalid resident graph memory layout"));
        }
        if let Some(row) = self.row {
            let size = u64::from(m.weight.size);
            range(row, size, bytes)?;
            if row < self.input + extent && self.input < row + size {
                return Err(Error::invalid("resident row overlaps graph I/O"));
            }
        }
        Ok(())
    }

    fn plan(self, g: &ResidentGraph, bytes: u64, spin_us: u32) -> Result<Plan> {
        let m = &g.model;
        self.validate(m, bytes)?;
        let mut plan = Plan {
            count: 1,
            flags: SKIP_IN | if self.return_word { 0 } else { SKIP_OUT },
            spin_us,
            input_offset: (PAGE + self.input) as u32,
            input_bytes: m.input_bytes,
            ..Plan::default()
        };
        plan.graph[0] = FastGraph {
            cmd_offset: g.request.cmd_offset,
            commands: m.commands,
            weight_offset: self.row.map_or(g.request.weight_offset, |at| (PAGE + at) as u32),
            weight_bytes: m.weight.size,
            output_bytes: if self.return_word { 4 } else { m.output_bytes },
            output_arena: m.output_arena,
        };
        Ok(plan)
    }
}

/// A failed submission poisons the session. A subsequent token cannot
/// consume partial cache writes from a failed decode.
#[derive(Debug)]
pub struct ResidentSession {
    device: Device,
    graphs: Vec<ResidentGraph>,
    bytes: u64,
    info: Residency,
    failed: bool,
}

impl SessionPlan {
    pub fn resident_bytes(&self, arena: u64) -> Result<u64> {
        range(0, arena, arena)?;
        Ok(PAGE + align_page(arena) + self.memory().graph_bytes)
    }

    /// Stage immutable tables and initial state before mapping the driver
    /// window. The initializer can stream blocks and cannot access graphs.
    pub fn load_resident(
        self,
        arena: u64,
        spin_us: u32,
        init: impl FnOnce(&mut dyn FnMut(u64, &[u8]) -> Result<()>) -> Result<()>,
    ) -> Result<ResidentSession> {
        if self.verify_shared_weights {
            return Err(Error::invalid("resident sessions do not support readback verification"));
        }
        let total = self.resident_bytes(arena)?;
        let mut device = Device::open()?;
        let caps = device.capabilities()?;
        let window = self.models.iter().map(mapping_size).max().unwrap_or_default();
        if total > device.info.mem_size
            || device.info.mem_size > 1 << 32
            || caps.max_plans == 0
            || spin_us > caps.max_spin_us
            || window > u64::from(caps.max_mapping.max(device.extensions()?.max_mapping))
        {
            return Err(Error::runtime("resident plan exceeds device memory, mapping or ABI limits"));
        }
        let mut graphs: Vec<_> = self.models.into_iter().map(ResidentGraph::new).collect();
        let top = place_graphs(&mut graphs, &self.weights, device.info.mem_size)?;
        if PAGE + arena > top {
            return Err(Error::runtime("resident arena overlaps weights"));
        }
        upload_graphs(&mut graphs, &self.paths, &self.weights, |buf, at| device.upload(buf, at))?;
        // Match the alignment and transfer ceiling of graph uploads. A
        // caller can stream ordinary, unaligned slices of large tables.
        let mut staging = DmaBuffer::new(CHUNK_BYTES).map_err(|e| Error::system("DMA allocation", &e))?;
        init(&mut |at, buf| {
            let base = range(at, buf.len() as u64, arena)?;
            for (i, chunk) in buf.chunks(CHUNK_BYTES).enumerate() {
                let dst = &mut staging.as_mut_slice()[..chunk.len()];
                dst.copy_from_slice(chunk);
                device.upload(dst, base + (i * CHUNK_BYTES) as u32)?;
            }
            Ok(())
        })?;
        device.schedule()?;
        if device.map(window as usize)? != MapOutcome::Mapped {
            return Err(Error::runtime("resident execution requires a coherent mapping"));
        }
        let info = Residency {
            graphs: graphs.len(),
            device_bytes: total,
            mapped_bytes: window as usize,
            spin_us,
            ..Default::default()
        };
        Ok(ResidentSession { device, graphs, bytes: arena, info, failed: false })
    }
}

impl ResidentSession {
    pub fn residency(&self) -> Residency {
        self.info
    }

    /// Return firmware microseconds and optionally the four-byte result.
    /// Reusing a single synchronous slot keeps dynamic row bindings bounded.
    pub fn execute(&mut self, call: ResidentCall) -> Result<(u32, Option<u32>)> {
        let mut word = [0; 4];
        let out = if call.return_word { &mut word[..] } else { &mut [][..] };
        let us = self.execute_into(call, out)?;
        Ok((us, call.return_word.then(|| u32::from_le_bytes(word))))
    }

    /// Copy exactly one complete FP32 terminal vector. Ordinary calls keep
    /// SKIP_OUT and the decoder's winner path still transfers only four bytes.
    pub fn execute_vector(&mut self, call: ResidentCall, out: &mut [u8]) -> Result<u32> {
        let graph = self.graphs.get(call.graph).ok_or_else(|| Error::invalid("invalid graph index"))?;
        if call.return_word || out.len() != graph.model.output_bytes as usize {
            return Err(Error::invalid("terminal vector size mismatch"));
        }
        self.execute_into(call, out)
    }

    fn execute_into(&mut self, call: ResidentCall, out: &mut [u8]) -> Result<u32> {
        if self.failed {
            return Err(Error::runtime("resident submission previously failed"));
        }
        let g = self.graphs.get(call.graph).ok_or_else(|| Error::invalid("invalid resident graph index"))?;
        let mut plan = call.plan(g, self.bytes, self.info.spin_us)?;
        if !out.is_empty() {
            plan.flags &= !SKIP_OUT;
            plan.graph[0].output_bytes = out.len() as u32;
        }
        self.failed = true;
        self.device.install(&plan, None)?;
        self.device.execute(plan.slot, false)?;
        let response = self.device.result(0)?;
        if !out.is_empty() {
            let start = PAGE as usize + plan.input_bytes as usize;
            let bytes = self
                .device
                .os
                .window()
                .get(start..start + out.len())
                .ok_or_else(|| Error::runtime("missing terminal output"))?;
            out.copy_from_slice(bytes);
        }
        self.failed = false;
        Ok(response.inf_time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_last_word_crosses_the_mapping() {
        let m = Model {
            input_bytes: 256,
            output_bytes: 256,
            output_arena: 512,
            commands: 2,
            weight: dxnn::Blob { size: 256, ..Default::default() },
            ..Default::default()
        };
        let g = ResidentGraph::new(m);
        let mut call = ResidentCall { graph: 0, input: 256, row: Some(0), return_word: false };
        let p = call.plan(&g, 1024, 0).unwrap();
        assert_eq!(p.input_offset, PAGE as u32 + 256);
        assert_eq!(p.graph[0].weight_offset, PAGE as u32);
        assert_eq!(p.flags, SKIP_IN | SKIP_OUT);
        call.return_word = true;
        let p = call.plan(&g, 1024, 0).unwrap();
        assert_eq!(p.flags, SKIP_IN);
        assert_eq!(p.graph[0].output_bytes, 4);
        assert_eq!(p.graph[0].output_arena, 512);
        assert!(call.validate(&g.model, 1023).is_err());
        for bad in [1, 64, 256, 960, 1024, u64::MAX - 63] {
            call.row = Some(bad);
            assert!(call.validate(&g.model, 1024).is_err());
        }
    }
}
