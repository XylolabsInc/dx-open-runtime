// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A persistent device arena inside an ordinary session. The session's
//! graphs keep their own plans; arena calls place a graph's input and
//! output at arena offsets, may rebind WEIGHT to an arena row, and
//! choose per call whether the input is uploaded and the output read.

use super::{
    Error, FastGraph, Model, PAGE, Plan, Request, Result, SKIP_IN, SKIP_OUT, Session, SessionPlan, host, host_mut,
};
use crate::device::Host;

/// Device bytes kept for the whole session. Tables are written before the
/// execution window is mapped; every other byte starts zeroed.
#[derive(Clone, Debug, Default)]
pub struct Arena {
    pub bytes: u64,
    pub tables: Vec<(u64, Vec<u8>)>,
}

/// Offsets are arena-relative bytes. The driver places OUTPUT right after INPUT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaCall {
    pub graph: usize,
    pub input: u64,
    /// Rebind the full WEIGHT region to a span inside the arena.
    pub row: Option<u64>,
}

/// An [`ArenaCall`] that runs a command list stored in the arena and may upload more than the
/// graph's input. The extra bytes land behind the input and the output follows them, so a call
/// can carry another call's command records into the arena: the driver copies a plan's input
/// before it runs it and finishes that copy before it queues the next plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaRun {
    pub call: ArenaCall,
    /// Arena offset of the `commands` records to run instead of the graph's own list. They must
    /// lie outside this call's own input and output (the driver refuses that) and its WEIGHT row.
    pub cmd: Option<u64>,
    /// Bytes placed (and uploaded) before the output: at least the graph's input, a multiple of 64.
    pub input_bytes: u32,
}

/// Bytes of one command record.
pub const COMMAND_BYTES: u64 = 960;

/// Optional parts of an arena call that a command list stored in the
/// arena needs. Offsets are arena-relative bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaBinding {
    /// Run the command list stored here (as many records as the graph
    /// has) instead of the graph's own commands. An earlier call can
    /// rewrite it, for example as part of that call's input upload.
    pub cmds: Option<u64>,
    /// Length of the rebound WEIGHT span when the commands read past the
    /// graph's own WEIGHT size: at least that size. Needs `row`.
    pub weight_bytes: Option<u64>,
}

fn overlaps(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a < b + b_len && b < a + a_len
}

#[derive(Debug)]
pub(crate) struct ArenaState {
    pub(crate) base: u64,
    pub(crate) bytes: u64,
    pub(crate) slot: u32,
    pub(crate) failed: bool,
}

impl SessionPlan {
    pub fn with_arena(mut self, arena: Arena) -> Self {
        self.arena = Some(arena);
        self
    }
}

fn span(at: u64, len: u64, bytes: u64) -> Result<()> {
    if !at.is_multiple_of(64) || len == 0 || at.checked_add(len).is_none_or(|end| end > bytes) {
        return Err(Error::invalid("arena region is misaligned or out of range"));
    }
    Ok(())
}

impl Arena {
    pub(crate) fn check(&self) -> Result<()> {
        if self.bytes == 0 || !self.bytes.is_multiple_of(PAGE) || self.bytes > u64::from(u32::MAX) {
            return Err(Error::invalid("arena size must be a positive multiple of a page"));
        }
        for (at, data) in &self.tables {
            span(*at, data.len() as u64, self.bytes)?;
        }
        Ok(())
    }
}

impl ArenaCall {
    pub fn validate(&self, m: &Model, bytes: u64) -> Result<()> {
        self.validate_bound(m, bytes, ArenaBinding::default())
    }

    /// [`ArenaCall::validate`] with a stored command list or a wider WEIGHT span.
    pub fn validate_bound(&self, m: &Model, bytes: u64, b: ArenaBinding) -> Result<()> {
        let extent = u64::from(m.input_bytes) + u64::from(m.output_arena);
        span(self.input, extent, bytes)?;
        if m.input_bytes == 0
            || m.weight.size == 0
            || m.output_bytes < 4
            || m.output_bytes > m.output_arena
            || !m.input_bytes.is_multiple_of(64)
            || !m.output_arena.is_multiple_of(64)
        {
            return Err(Error::invalid("invalid arena graph memory layout"));
        }
        let size = match b.weight_bytes {
            None => u64::from(m.weight.size),
            Some(n) if self.row.is_some() && n >= u64::from(m.weight.size) && n <= u64::from(u32::MAX) => n,
            Some(_) => {
                return Err(Error::invalid(
                    "a WEIGHT span needs a rebound row, at least the graph's own WEIGHT size, and must fit 32 bits",
                ));
            }
        };
        if let Some(row) = self.row {
            span(row, size, bytes)?;
            if overlaps(row, size, self.input, extent) {
                return Err(Error::invalid("arena row overlaps graph I/O"));
            }
        }
        if let Some(cmds) = b.cmds {
            let len = COMMAND_BYTES * u64::from(m.commands);
            span(cmds, len, bytes)?;
            if overlaps(cmds, len, self.input, extent) {
                return Err(Error::invalid("arena command list overlaps graph I/O"));
            }
        }
        Ok(())
    }

    pub(crate) fn plan(
        &self,
        m: &Model,
        request: &Request,
        state: &ArenaState,
        spin_us: u32,
        io: (bool, bool),
        b: ArenaBinding,
    ) -> Result<Plan> {
        self.validate_bound(m, state.bytes, b)?;
        let (upload, read) = io;
        let mut plan = Plan {
            slot: state.slot,
            count: 1,
            flags: if upload { 0 } else { SKIP_IN } | if read { 0 } else { SKIP_OUT },
            spin_us,
            input_offset: (state.base + self.input) as u32,
            input_bytes: m.input_bytes,
            ..Plan::default()
        };
        plan.graph[0] = FastGraph {
            cmd_offset: b.cmds.map_or(request.cmd_offset, |at| (state.base + at) as u32),
            commands: m.commands,
            weight_offset: self.row.map_or(request.weight_offset, |at| (state.base + at) as u32),
            weight_bytes: b.weight_bytes.map_or(m.weight.size, |n| n as u32),
            output_bytes: m.output_bytes,
            output_arena: m.output_arena,
        };
        Ok(plan)
    }
}

impl ArenaRun {
    /// The call's own span in the arena: its input bytes and the graph's output region.
    pub fn extent(&self, m: &Model) -> u64 {
        u64::from(self.input_bytes) + u64::from(m.output_arena)
    }

    pub fn validate(&self, m: &Model, bytes: u64) -> Result<()> {
        let (input, extent) = (self.call.input, self.extent(m));
        if self.input_bytes < m.input_bytes || !self.input_bytes.is_multiple_of(64) {
            return Err(Error::invalid("arena call input bytes below the graph's input or unaligned"));
        }
        span(input, extent, bytes)?;
        if m.input_bytes == 0
            || m.weight.size == 0
            || m.output_bytes < 4
            || m.output_bytes > m.output_arena
            || !m.input_bytes.is_multiple_of(64)
            || !m.output_arena.is_multiple_of(64)
        {
            return Err(Error::invalid("invalid arena graph memory layout"));
        }
        let size = u64::from(m.weight.size);
        if let Some(row) = self.call.row {
            span(row, size, bytes)?;
            if overlaps(row, size, input, extent) {
                return Err(Error::invalid("arena row overlaps graph I/O"));
            }
        }
        if let Some(cmd) = self.cmd {
            let len = u64::from(m.commands) * COMMAND_BYTES;
            span(cmd, len, bytes)?;
            if overlaps(cmd, len, input, extent) {
                return Err(Error::invalid("arena command list overlaps the call's own I/O"));
            }
            if self.call.row.is_some_and(|row| overlaps(cmd, len, row, size)) {
                return Err(Error::invalid("arena command list overlaps the WEIGHT row"));
            }
        }
        Ok(())
    }

    pub(crate) fn plan(
        &self,
        m: &Model,
        request: &Request,
        state: &ArenaState,
        spin_us: u32,
        io: (bool, bool),
    ) -> Result<Plan> {
        self.validate(m, state.bytes)?;
        let (upload, read) = io;
        let mut plan = Plan {
            slot: state.slot,
            count: 1,
            flags: if upload { 0 } else { SKIP_IN } | if read { 0 } else { SKIP_OUT },
            spin_us,
            input_offset: (state.base + self.call.input) as u32,
            input_bytes: self.input_bytes,
            ..Plan::default()
        };
        plan.graph[0] = FastGraph {
            cmd_offset: self.cmd.map_or(request.cmd_offset, |at| (state.base + at) as u32),
            commands: m.commands,
            weight_offset: self.call.row.map_or(request.weight_offset, |at| (state.base + at) as u32),
            weight_bytes: m.weight.size,
            output_bytes: m.output_bytes,
            output_arena: m.output_arena,
        };
        Ok(plan)
    }
}

impl Session {
    /// Arena bytes, or zero without an arena.
    pub fn arena_bytes(&self) -> u64 {
        self.arena.as_ref().map_or(0, |a| a.bytes)
    }

    /// Run one graph inside the arena and return firmware microseconds.
    /// `upload` replaces the graph's input and `read` receives its output;
    /// without them the input stays as stored and the output stays on the
    /// device. Before a call that reads its output, the window's output
    /// bytes are set to all ones (NaN), so a call that returns without
    /// writing them never hands back an earlier call's output. A failed
    /// call poisons later arena calls.
    pub fn arena_call(&mut self, call: ArenaCall, upload: Option<&[u8]>, read: Option<&mut [u8]>) -> Result<u32> {
        self.arena_call_bound(call, ArenaBinding::default(), upload, read)
    }

    /// [`Session::arena_call`] with a command list stored in the arena or a
    /// wider rebound WEIGHT span.
    pub fn arena_call_bound(
        &mut self,
        call: ArenaCall,
        binding: ArenaBinding,
        upload: Option<&[u8]>,
        read: Option<&mut [u8]>,
    ) -> Result<u32> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let state = self.arena.as_ref().ok_or_else(|| Error::invalid("session has no arena"))?;
        if state.failed {
            return Err(Error::runtime("an arena call previously failed"));
        }
        let g = self.graphs.get(call.graph).ok_or_else(|| Error::range("graph index out of range"))?;
        let m = &g.model;
        let (input, output) = (m.input_bytes as usize, m.output_bytes as usize);
        if upload.is_some_and(|u| u.len() != input) || read.as_ref().is_some_and(|r| r.len() != output) {
            return Err(Error::invalid("arena call I/O size mismatch"));
        }
        let need = PAGE as usize
            + if upload.is_some() || read.is_some() { input } else { 0 }
            + if read.is_some() { output } else { 0 };
        if need > self.device.os.window_len() {
            return Err(Error::runtime("arena call I/O exceeds the execution window"));
        }
        let plan = call.plan(m, &g.request, state, self.spin, (upload.is_some(), read.is_some()), binding)?;
        if let Some(u) = upload {
            host_mut(&mut self.device.os, Host::Window(PAGE as usize), input).copy_from_slice(u);
        }
        if read.is_some() {
            host_mut(&mut self.device.os, Host::Window(PAGE as usize + input), output).fill(0xFF);
        }
        let slot = plan.slot;
        self.arena.as_mut().unwrap().failed = true;
        self.device.install(&plan, None)?;
        self.device.execute(slot, false)?;
        let response = self.device.result(0)?;
        if let Some(r) = read {
            r.copy_from_slice(&host(&self.device.os, Host::Window(PAGE as usize + input), output)[..output]);
        }
        self.arena.as_mut().unwrap().failed = false;
        Ok(response.inf_time)
    }

    /// Run an [`ArenaRun`]: `upload` fills all of `run.input_bytes` and `read` receives the
    /// output that follows them.
    pub fn arena_run(&mut self, run: ArenaRun, upload: Option<&[u8]>, read: Option<&mut [u8]>) -> Result<u32> {
        let call = run.call;
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let state = self.arena.as_ref().ok_or_else(|| Error::invalid("session has no arena"))?;
        if state.failed {
            return Err(Error::runtime("an arena call previously failed"));
        }
        let g = self.graphs.get(call.graph).ok_or_else(|| Error::range("graph index out of range"))?;
        let m = &g.model;
        let (input, output) = (run.input_bytes as usize, m.output_bytes as usize);
        if upload.is_some_and(|u| u.len() != input) || read.as_ref().is_some_and(|r| r.len() != output) {
            return Err(Error::invalid("arena call I/O size mismatch"));
        }
        let need = PAGE as usize
            + if upload.is_some() || read.is_some() { input } else { 0 }
            + if read.is_some() { output } else { 0 };
        if need > self.device.os.window_len() {
            return Err(Error::runtime("arena call I/O exceeds the execution window"));
        }
        let plan = run.plan(m, &g.request, state, self.spin, (upload.is_some(), read.is_some()))?;
        if let Some(u) = upload {
            host_mut(&mut self.device.os, Host::Window(PAGE as usize), input).copy_from_slice(u);
        }
        let slot = plan.slot;
        self.arena.as_mut().unwrap().failed = true;
        self.device.install(&plan, None)?;
        self.device.execute(slot, false)?;
        let response = self.device.result(0)?;
        if let Some(r) = read {
            r.copy_from_slice(&host(&self.device.os, Host::Window(PAGE as usize + input), output)[..output]);
        }
        self.arena.as_mut().unwrap().failed = false;
        Ok(response.inf_time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        Model {
            input_bytes: 256,
            output_bytes: 512,
            output_arena: 512,
            commands: 2,
            weight: dxnn::Blob { size: 512, ..Default::default() },
            ..Default::default()
        }
    }

    #[test]
    fn calls_bind_arena_offsets_and_choose_transfers() {
        let m = model();
        let request = Request { cmd_offset: 1 << 20, weight_offset: 2 << 20, ..Request::default() };
        let state = ArenaState { base: 1 << 16, bytes: 8192, slot: 1023, failed: false };
        let call = ArenaCall { graph: 0, input: 1024, row: Some(4096) };
        let p = call.plan(&m, &request, &state, 7, (false, false), ArenaBinding::default()).unwrap();
        assert_eq!((p.slot, p.count, p.spin_us), (1023, 1, 7));
        assert_eq!(p.flags, SKIP_IN | SKIP_OUT);
        assert_eq!((p.input_offset, p.input_bytes), ((1 << 16) + 1024, 256));
        assert_eq!(p.graph[0].weight_offset, (1 << 16) + 4096);
        assert_eq!(p.graph[0].cmd_offset, 1 << 20);
        let p = ArenaCall { row: None, ..call }
            .plan(&m, &request, &state, 0, (true, true), ArenaBinding::default())
            .unwrap();
        assert_eq!(p.flags, 0);
        assert_eq!(p.graph[0].weight_offset, 2 << 20);
        assert_eq!(
            ArenaCall { row: None, ..call }
                .plan(&m, &request, &state, 0, (true, false), ArenaBinding::default())
                .unwrap()
                .flags,
            SKIP_OUT
        );
        // I/O extent 768 bytes from 1024; the row must stay outside [1024, 1792).
        for bad in [1600, 1024, 600, 7900, 8192, 100] {
            assert!(ArenaCall { row: Some(bad), ..call }.validate(&m, 8192).is_err(), "{bad}");
        }
        for bad in [7680, 7500, 8192] {
            assert!(ArenaCall { input: bad, row: None, ..call }.validate(&m, 8192).is_err(), "{bad}");
        }
        assert!(ArenaCall { row: Some(1792), ..call }.validate(&m, 8192).is_ok());
        assert!(ArenaCall { row: Some(512), ..call }.validate(&m, 8192).is_ok());
    }

    #[test]
    fn stored_command_lists_and_wide_weight_spans_bind_and_stay_in_range() {
        let m = model();
        let request = Request { cmd_offset: 1 << 20, weight_offset: 2 << 20, ..Request::default() };
        let state = ArenaState { base: 1 << 16, bytes: 16384, slot: 1023, failed: false };
        let call = ArenaCall { graph: 0, input: 1024, row: Some(4096) };
        let b = ArenaBinding { cmds: Some(8192), weight_bytes: Some(4096) };
        let p = call.plan(&m, &request, &state, 0, (true, true), b).unwrap();
        assert_eq!(p.graph[0].cmd_offset, (1 << 16) + 8192);
        assert_eq!((p.graph[0].weight_offset, p.graph[0].weight_bytes), ((1 << 16) + 4096, 4096));
        assert_eq!(p.graph[0].commands, 2);
        // Two 960-byte records from 8192 end at 10112; I/O covers [1024, 1792).
        assert!(call.validate_bound(&m, 10112, ArenaBinding { cmds: Some(8192), ..b }).is_ok());
        for bad in [
            ArenaBinding { cmds: Some(1088), ..b },
            ArenaBinding { cmds: Some(8200), ..b },
            ArenaBinding { cmds: Some(15488), ..b },
            ArenaBinding { weight_bytes: Some(12289), ..b },
            ArenaBinding { weight_bytes: Some(0), ..b },
            ArenaBinding { weight_bytes: Some(448), ..b },
        ] {
            assert!(call.validate_bound(&m, 16384, bad).is_err(), "{bad:?}");
        }
        let unbound = ArenaCall { row: None, ..call };
        assert!(unbound.validate_bound(&m, 16384, ArenaBinding { cmds: None, weight_bytes: Some(512) }).is_err());
        assert!(unbound.validate_bound(&m, 16384, ArenaBinding { cmds: Some(8192), weight_bytes: None }).is_ok());
        let p = unbound.plan(&m, &request, &state, 0, (false, true), ArenaBinding::default()).unwrap();
        assert_eq!((p.graph[0].cmd_offset, p.graph[0].weight_bytes), (1 << 20, 512));
    }

    #[test]
    fn runs_take_arena_command_lists_and_longer_inputs() {
        let m = Model { commands: 2, ..model() };
        let request = Request { cmd_offset: 1 << 20, weight_offset: 2 << 20, ..Request::default() };
        let state = ArenaState { base: 1 << 16, bytes: 16384, slot: 1023, failed: false };
        let call = ArenaCall { graph: 0, input: 1024, row: Some(8192) };
        // 256 input bytes plus 1920 carried bytes, then the 512-byte output: [1024, 3712).
        let run = ArenaRun { call, cmd: Some(4096), input_bytes: 2176 };
        let p = run.plan(&m, &request, &state, 0, (true, true)).unwrap();
        assert_eq!((p.input_offset, p.input_bytes), ((1 << 16) + 1024, 2176));
        assert_eq!((p.graph[0].cmd_offset, p.graph[0].weight_offset), ((1 << 16) + 4096, (1 << 16) + 8192));
        assert_eq!(run.extent(&m), 2176 + 512);
        // The two 960-byte records may not reach into [1024, 3712) or the row [8192, 8704).
        for bad in [0, 1024, 2048, 3712 - 64, 8192 - 1920 + 64, 8192, 16384 - 1856] {
            assert!(ArenaRun { cmd: Some(bad), ..run }.validate(&m, 16384).is_err(), "{bad}");
        }
        for good in [3712, 8192 - 1920, 8704] {
            assert!(ArenaRun { cmd: Some(good), ..run }.validate(&m, 16384).is_ok(), "{good}");
        }
        // Input bytes below the graph's input, or unaligned.
        assert!(ArenaRun { input_bytes: 192, ..run }.validate(&m, 16384).is_err());
        assert!(ArenaRun { input_bytes: 2200, ..run }.validate(&m, 16384).is_err());
        // The plain call is the run of the graph's own list and input.
        let plain = call.plan(&m, &request, &state, 0, (true, true), ArenaBinding::default()).unwrap();
        assert_eq!((plain.input_bytes, plain.graph[0].cmd_offset), (256, 1 << 20));
    }

    #[test]
    fn arena_tables_stay_inside_and_aligned() {
        assert!(Arena { bytes: 8192, tables: vec![(64, vec![0; 64])] }.check().is_ok());
        assert!(Arena { bytes: 8192, tables: vec![(8190, vec![0; 4])] }.check().is_err());
        assert!(Arena { bytes: 8192, tables: vec![(4, vec![0; 4])] }.check().is_err());
        assert!(Arena { bytes: 1000, tables: vec![] }.check().is_err());
    }
}
