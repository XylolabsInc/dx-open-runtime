// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A persistent device arena inside an ordinary session. The session's
//! graphs keep their own plans; arena calls place a graph's input and
//! output at arena offsets, may rebind WEIGHT to an arena row, may run a
//! command list stored in the arena, and choose per call whether the
//! input is uploaded and the output read.

use super::{
    ArenaPolicy, Error, ExecSpan, ExecTiming, FastGraph, Model, PAGE, Plan, Request, Result, SKIP_IN, SKIP_OUT,
    Session, SessionPlan, align_page, host, host_mut, measure_exec,
};
use crate::device::Host;

/// Device bytes kept for the whole session. Tables are written before the
/// execution window is mapped; every other byte starts zeroed.
#[derive(Clone, Debug, Default)]
pub struct Arena {
    pub bytes: u64,
    pub tables: Vec<(u64, Vec<u8>)>,
    /// Tables streamed from files, so large ones never sit in host memory.
    pub files: Vec<(u64, std::path::PathBuf)>,
}

/// Offsets are arena-relative bytes. The driver places OUTPUT right after INPUT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaCall {
    pub graph: usize,
    pub input: u64,
    /// Rebind the full WEIGHT region to a span inside the arena.
    pub row: Option<u64>,
}

/// Most members of one [`Session::arena_batch`].
pub const MAX_BATCH: usize = dx_uapi::MAX_OPS;

/// One member of [`Session::arena_packed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedMember {
    pub graph: usize,
    /// Rebind the full WEIGHT region to a span inside the arena.
    pub row: Option<u64>,
    /// Arena offset of the member's own command list: [`super::packed_commands`] for its place in this group.
    pub cmds: u64,
}

/// Bytes of one command record.
pub const COMMAND_BYTES: u64 = 960;

/// Optional parts of an arena call. The default runs the graph's own
/// commands over its own WEIGHT size and input size. Offsets are
/// arena-relative bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaBinding {
    /// Run the command list stored here (as many records as the graph
    /// has) instead of the graph's own commands. It must lie outside the
    /// call's input and output and, with a rebound `row`, outside the
    /// WEIGHT span. An earlier call can rewrite it, for example as part
    /// of that call's input upload.
    pub cmds: Option<u64>,
    /// Length of the rebound WEIGHT span when the commands read past the
    /// graph's own WEIGHT size: at least that size and at most
    /// `u32::MAX`. Needs `row`.
    pub weight_bytes: Option<u64>,
    /// Bytes placed (and uploaded) at the call's input before its output:
    /// at least the graph's input and a multiple of 64. The bytes past the
    /// graph's input land behind it and the output follows them, so a call
    /// can carry another call's command records into the arena: the driver
    /// copies a plan's input before it runs it and finishes that copy
    /// before it queues the next plan.
    pub input_bytes: Option<u32>,
}

impl ArenaBinding {
    fn input_len(&self, m: &Model) -> u32 {
        self.input_bytes.unwrap_or(m.input_bytes)
    }

    /// The call's own span in the arena: its input bytes and the graph's
    /// output region.
    pub fn extent(&self, m: &Model) -> u64 {
        u64::from(self.input_len(m)) + u64::from(m.output_arena)
    }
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
    #[cfg(all(not(test), feature = "sim"))]
    pub(crate) packed_graph_metadata: bool,
}

struct PackedPlan {
    plan: Plan,
    spans: Vec<(usize, usize)>,
    io: Option<(Host, Host)>,
}

impl SessionPlan {
    pub fn with_arena(mut self, arena: Arena) -> Self {
        self.arena = Some(arena);
        self
    }

    /// Try to register any shared-input [`Session::arena_batch`] transfers that do not fit the
    /// eventual mapping. Each pair is (input bytes, through the last output excluding its scratch).
    /// Check [`Session::packed_arena_dma`] after load before choosing a batch over single calls.
    pub fn with_arena_batch_io(mut self, pairs: &[(u32, u32)]) -> Self {
        self.arena_batch_io = pairs.to_vec();
        self
    }

    /// Describe the exact upload and readback lengths used by the packed arena. The loader
    /// registers any pairs that do not fit the eventual coherent window, before mapping it.
    pub fn with_arena_io(mut self, pairs: &[(u32, u32)]) -> Self {
        self.arena_io = pairs.to_vec();
        self.arena_policy = ArenaPolicy::Required;
        self.packed_window = 0;
        self
    }

    /// Try to prepare each pair. The loader uses the ordinary session if the device lacks room or
    /// the checked ABI. Callers execute members separately if the pair's DMA is unavailable.
    pub fn with_optional_arena_io(mut self, pairs: &[(u32, u32)]) -> Self {
        self.arena_io = pairs.to_vec();
        self.arena_policy = ArenaPolicy::OptionalRegistered;
        self.packed_window = 0;
        self
    }

    /// Request a larger coherent window for the attached arena's packed calls.
    pub fn with_packed_window(mut self, bytes: u64) -> Self {
        self.packed_window = align_page(bytes);
        self
    }

    /// Use the arena when device memory, plan slots, the mapped window and batch capacity
    /// can support its coherent packed calls. Otherwise load an ordinary session.
    pub fn with_optional_arena(mut self, arena: Arena, min_window: u64, min_batch: u32) -> Self {
        self.arena = Some(arena);
        self.arena_io.clear();
        self.arena_policy = ArenaPolicy::OptionalCoherent { min_batch };
        self.with_packed_window(min_window)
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
        let mut spans = Vec::new();
        for (at, data) in &self.tables {
            span(*at, data.len() as u64, self.bytes)?;
            spans.push((*at, data.len() as u64));
        }
        for (at, path) in &self.files {
            let len = std::fs::metadata(path).map_err(|e| Error::system(&path.display().to_string(), &e))?.len();
            span(*at, len, self.bytes)?;
            spans.push((*at, len));
        }
        spans.sort_unstable();
        if spans.windows(2).any(|w| w[0].0 + w[0].1 > w[1].0) {
            return Err(Error::invalid("arena tables overlap"));
        }
        Ok(())
    }
}

impl ArenaCall {
    /// Plan a contiguous `dxcc resident-move` v1. All positions are byte offsets and
    /// `dst` begins after a 256-byte unused input. If the source overlaps the call's
    /// I/O, `staging` must name a reserved row with its own preceding guard.
    /// Validate every invocation before submitting the first one.
    pub fn row_move(
        graph: usize,
        model: &Model,
        arena_bytes: u64,
        src: u64,
        dst: u64,
        staging: Option<u64>,
    ) -> Result<Vec<Self>> {
        const GUARD: u64 = 256;
        let row_bytes = u64::from(model.weight.size);
        if model.input_bytes != GUARD as u32
            || model.output_bytes != model.weight.size
            || model.output_arena != model.weight.size
            || row_bytes == 0
            || u64::from(model.commands) != 2 * row_bytes.div_ceil(128 * 1024)
            || !row_bytes.is_multiple_of(GUARD)
        {
            return Err(Error::invalid("expected a contiguous resident move v1 graph"));
        }
        let input_at =
            |out: u64| out.checked_sub(GUARD).ok_or_else(|| Error::invalid("resident move needs a preceding guard"));
        let input = input_at(dst)?;
        span(src, row_bytes, arena_bytes)?;
        let io_bytes = GUARD + row_bytes;
        span(input, io_bytes, arena_bytes)?;
        if !overlaps(src, row_bytes, input, io_bytes) {
            return Ok(vec![Self { graph, input, row: Some(src) }]);
        }

        let stage = staging.ok_or_else(|| Error::invalid("overlapping resident move needs a staging row"))?;
        let stage_input = input_at(stage)?;
        span(stage_input, io_bytes, arena_bytes)?;
        if overlaps(stage_input, io_bytes, input, io_bytes) {
            return Err(Error::invalid("resident move staging overlaps destination I/O"));
        }
        let calls = [Self { graph, input: stage_input, row: Some(src) }, Self { graph, input, row: Some(stage) }];
        for call in &calls {
            call.validate(model, arena_bytes)?;
        }
        Ok(calls.to_vec())
    }

    pub fn validate(&self, m: &Model, bytes: u64) -> Result<()> {
        self.validate_bound(m, bytes, ArenaBinding::default())
    }

    /// [`ArenaCall::validate`] with the parts `b` sets: a stored command
    /// list, a wider WEIGHT span or more input bytes.
    pub fn validate_bound(&self, m: &Model, bytes: u64, b: ArenaBinding) -> Result<()> {
        if b.input_bytes.is_some_and(|n| n < m.input_bytes || !n.is_multiple_of(64)) {
            return Err(Error::invalid("arena call input bytes below the graph's input or unaligned"));
        }
        let extent = b.extent(m);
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
            if self.row.is_some_and(|row| overlaps(cmds, len, row, size)) {
                return Err(Error::invalid("arena command list overlaps the WEIGHT span"));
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
            input_bytes: b.input_len(m),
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

impl Session {
    /// Move a row between guarded arena locations. Both PCIe transfers are suppressed.
    /// The graph must be a validated contiguous `dxcc resident-move` v1 export.
    pub fn arena_move_row(&mut self, graph: usize, src: u64, dst: u64, staging: Option<u64>) -> Result<u64> {
        let calls = ArenaCall::row_move(graph, self.model(graph)?, self.arena_bytes(), src, dst, staging)?;
        calls.into_iter().try_fold(0, |total, call| Ok(total + u64::from(self.arena_call(call, None, None)?)))
    }

    /// Arena bytes, or zero without an arena.
    pub fn arena_bytes(&self) -> u64 {
        self.arena.as_ref().map_or(0, |a| a.bytes)
    }

    /// DMA path for an arena batch's combined input and exact readback lengths.
    pub fn packed_arena_dma(&self, input: u32, output: u32) -> Option<&'static str> {
        self.arena.as_ref()?;
        let span = PAGE + u64::from(input) + u64::from(output);
        if span <= self.device.os.window_len() as u64 {
            Some("window")
        } else if self.pinned == self.inputs.len() + self.outputs.len()
            && self.inputs.contains_key(&input)
            && self.outputs.contains_key(&output)
        {
            Some("registered")
        } else {
            None
        }
    }

    /// Run one graph inside the arena and return firmware microseconds.
    /// `upload` replaces the graph's input and `read` receives its output;
    /// without them the input stays as stored and the output stays on the
    /// device. Before a call that reads its output, the window's output
    /// bytes are set to all ones (NaN), which shows an output that was not
    /// copied back. It does not show a graph that reports success without
    /// writing its output: the copy then returns what an earlier call left
    /// in device memory. If a request fails after submission starts, discard the session.
    pub fn arena_call(&mut self, call: ArenaCall, upload: Option<&[u8]>, read: Option<&mut [u8]>) -> Result<u32> {
        self.arena_call_bound(call, ArenaBinding::default(), upload, read)
    }

    /// [`Session::arena_call`] with the parts `binding` sets: a command list
    /// stored in the arena, a wider rebound WEIGHT span or more input bytes.
    /// `upload` fills all of the input bytes and `read` receives the output
    /// that follows them.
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
        let (input, output) = (binding.input_len(m) as usize, m.output_bytes as usize);
        if upload.is_some_and(|u| u.len() != input) || read.as_ref().is_some_and(|r| r.len() != output) {
            return Err(Error::invalid("arena call I/O size mismatch"));
        }
        let plan = call.plan(m, &g.request, state, self.spin, (upload.is_some(), read.is_some()), binding)?;
        let io = self.arena_call_dma(&plan, output as u64)?;
        let (in_host, out_host) = io.unwrap_or((Host::Window(PAGE as usize), Host::Window(PAGE as usize + input)));
        if let Some(u) = upload {
            host_mut(&mut self.device.os, in_host, input).copy_from_slice(u);
        }
        if read.is_some() {
            host_mut(&mut self.device.os, out_host, output).fill(0xFF);
        }
        let slot = plan.slot;
        self.arena.as_mut().unwrap().failed = true;
        #[cfg(not(all(not(test), feature = "sim")))]
        self.device.install(&plan, io)?;
        #[cfg(all(not(test), feature = "sim"))]
        self.device.install_bound(&plan, io, g.request.cmd_offset)?;
        // A failed submission or completion leaves the DMA window fenced.
        self.pending = true;
        self.device.execute(slot, false)?;
        let response = self.device.result(0)?;
        if let Some(c) = &mut self.output_check {
            c.skip_call();
        }
        if let Some(r) = read {
            r.copy_from_slice(&host(&self.device.os, out_host, output)[..output]);
        }
        self.pending = false;
        self.arena.as_mut().unwrap().failed = false;
        Ok(response.inf_time)
    }

    /// Run up to the driver's batch limit of independent calls as one request group: they
    /// share the input at arena offset `input`, and each member may rebind WEIGHT to its own
    /// arena row. The driver uploads the input once, the firmware spreads the members over the
    /// cores, and the outputs follow the input in member order. Returns the firmware
    /// microseconds summed over the members. `read` gets the outputs only after every member's completion
    /// record reports success; any error, also one `read` returns, ends the session: later calls are refused.
    /// Outputs are poisoned on the host first, as in [`Session::arena_call`]; a member that reports success
    /// without writing leaves an earlier call's bytes, which only the caller can tell.
    pub fn arena_batch(
        &mut self,
        input: u64,
        members: &[(usize, Option<u64>)],
        upload: &[u8],
        read: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<u64> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let state = self.arena.as_ref().ok_or_else(|| Error::invalid("session has no arena"))?;
        if state.failed {
            return Err(Error::runtime("an arena call previously failed"));
        }
        if members.len() < 2 || members.len() > self.batch_capacity as usize {
            return Err(Error::invalid(format!(
                "an arena batch takes 2 to {} members, not {}",
                self.batch_capacity,
                members.len()
            )));
        }
        let mut plan = Plan::default();
        let mut spans = Vec::with_capacity(members.len());
        let mut extent = upload.len() as u64;
        for (i, &(graph, row)) in members.iter().enumerate() {
            let g = self.graphs.get(graph).ok_or_else(|| Error::range("graph index out of range"))?;
            let m = &g.model;
            if m.input_bytes as usize != upload.len() {
                return Err(Error::invalid("arena batch members need one input size"));
            }
            let one = ArenaCall { graph, input, row }.plan(
                m,
                &g.request,
                state,
                self.spin,
                (true, true),
                ArenaBinding::default(),
            )?;
            if i == 0 {
                plan = one;
            } else {
                plan.graph[i] = one.graph[0];
            }
            spans.push((extent as usize - upload.len(), m.output_bytes as usize));
            extent += u64::from(m.output_arena);
        }
        plan.count = members.len() as u32;
        // Every member's output lies behind the shared input: check that whole span once more.
        span(input, extent, state.bytes)?;
        for &(graph, row) in members {
            let size = u64::from(self.graphs[graph].model.weight.size);
            if row.is_some_and(|row| overlaps(row, size, input, extent)) {
                return Err(Error::invalid("arena row overlaps the batch I/O"));
            }
        }
        // The final scratch region stays on the device. All preceding gaps are transferred.
        let (offset, len) = spans[members.len() - 1];
        let io = self.group_dma(plan.input_bytes, (offset + len) as u64, true)?;
        self.run_group(&plan, &spans, io, upload, read)
    }

    /// [`Session::arena_batch`] with the outputs next to each other, so that only they are copied back: every member
    /// runs a command list of its own, stored in the arena, that keeps its scratch behind all outputs
    /// (see [`super::packed_places`]). `upload` holds the members' inputs; which part a member reads is in its list.
    /// The caller answers for the lists: they must be made for this order of these graphs.
    pub fn arena_packed(
        &mut self,
        input: u64,
        members: &[PackedMember],
        upload: &[u8],
        read: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<u64> {
        self.arena_packed_prefix(input, members, upload, None, read)
    }

    /// Like [`Session::arena_packed`], optionally stopping the contiguous readback partway
    /// through the last output. This never changes command placement or device storage.
    pub fn arena_packed_prefix(
        &mut self,
        input: u64,
        members: &[PackedMember],
        upload: &[u8],
        last_bytes: Option<u32>,
        read: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<u64> {
        let PackedPlan { mut plan, mut spans, .. } = self.packed_plan(input, members, upload.len(), false, true)?;
        if let Some(bytes) = last_bytes {
            let i = members.len() - 1;
            if bytes == 0 || bytes > plan.graph[i].output_bytes || !bytes.is_multiple_of(64) {
                return Err(Error::invalid("invalid final packed output prefix"));
            }
            plan.graph[i].output_bytes = bytes;
            spans[i].1 = bytes as usize;
        }
        #[cfg(all(not(test), feature = "sim"))]
        if self.arena.as_ref().is_some_and(|arena| arena.packed_graph_metadata) {
            for (i, member) in members.iter().enumerate() {
                let original = self.graphs[member.graph].request.cmd_offset;
                self.device
                    .os
                    .remember_packed_graph(plan.graph[i].cmd_offset, original)
                    .map_err(|e| Error::system("packed command metadata", &e))?;
            }
        }
        self.run_group(&plan, &spans, None, upload, read)
    }

    /// [`Session::arena_packed`] with `SKIP_OUT`: upload `upload` at `input`, run the packed
    /// command lists so every member writes its output straight into device memory behind `input`,
    /// and skip copying outputs back to the host. A follow-up [`Session::arena_call`] with
    /// `upload: None` (`SKIP_IN`) can consume those outputs in place.
    pub fn arena_packed_no_read(&mut self, input: u64, members: &[PackedMember], upload: &[u8]) -> Result<u64> {
        self.packed_no_read(input, members, upload.len(), Some(upload))
    }

    /// Consume an existing input range in the arena, leaving every output there too.
    /// The lists must have been built for this exact input length and member order.
    pub fn arena_packed_resident(&mut self, input: u64, members: &[PackedMember], input_bytes: usize) -> Result<u64> {
        self.packed_no_read(input, members, input_bytes, None)
    }

    fn packed_no_read(
        &mut self,
        input: u64,
        members: &[PackedMember],
        input_bytes: usize,
        upload: Option<&[u8]>,
    ) -> Result<u64> {
        let PackedPlan { mut plan, spans, .. } = self.packed_plan(input, members, input_bytes, false, false)?;
        if upload.is_none() {
            plan.flags |= SKIP_IN;
        }
        #[cfg(all(not(test), feature = "sim"))]
        if self.arena.as_ref().is_some_and(|arena| arena.packed_graph_metadata) {
            for (i, member) in members.iter().enumerate() {
                let original = self.graphs[member.graph].request.cmd_offset;
                self.device
                    .os
                    .remember_packed_graph(plan.graph[i].cmd_offset, original)
                    .map_err(|e| Error::system("packed command metadata", &e))?;
            }
        }
        let (last_offset, last_bytes) = spans[spans.len() - 1];
        let io = self.arena_call_dma(&plan, (last_offset + last_bytes) as u64)?;
        self.run_arena_group_no_read(&plan, spans.len(), io, upload)
    }

    /// A packed batch with zero-copy access to the combined upload and readback ranges, using the coherent window
    /// when `PAGE + input_bytes + read_bytes` fits and pre-registered exact-length DMA buffers otherwise.
    /// Both closures run with no outstanding request. `read` runs only after every member has completed
    /// successfully with distinct nonzero request IDs. An error once dispatch begins poisons the session.
    pub fn arena_packed_with<R>(
        &mut self,
        input: u64,
        members: &[PackedMember],
        input_bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
        read: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<(u64, R)> {
        let PackedPlan { plan, spans, io } = self.packed_plan(input, members, input_bytes, true, true)?;
        self.run_arena_group(&plan, &spans, io, true, fill, read)
    }

    fn packed_plan(
        &self,
        input: u64,
        members: &[PackedMember],
        input_bytes: usize,
        registered: bool,
        read_out: bool,
    ) -> Result<PackedPlan> {
        if self.is_in_flight() {
            return Err(Error::runtime("previous request incomplete"));
        }
        let state = self.arena.as_ref().ok_or_else(|| Error::invalid("session has no arena"))?;
        if state.failed {
            return Err(Error::runtime("an arena call previously failed"));
        }
        if members.len() < 2 || members.len() > self.batch_capacity as usize {
            return Err(Error::invalid(format!(
                "a packed group takes 2 to {} members, not {}",
                self.batch_capacity,
                members.len()
            )));
        }
        let sent = u32::try_from(input_bytes).map_err(|_| Error::invalid("packed group input too large"))?;
        let mut plan = Plan::default();
        let mut spans = Vec::with_capacity(members.len());
        let (mut out_at, mut scratch) = (0u64, 0u64);
        for (i, p) in members.iter().enumerate() {
            let g = self.graphs.get(p.graph).ok_or_else(|| Error::range("graph index out of range"))?;
            let m = &g.model;
            let binding = ArenaBinding { cmds: Some(p.cmds), input_bytes: Some(sent), ..Default::default() };
            let call = ArenaCall { graph: p.graph, input, row: p.row };
            let mut one = call.plan(m, &g.request, state, self.spin, (true, read_out), binding)?;
            // The driver puts the next output this far behind; the member's scratch lies further back.
            let len = u64::from(m.output_bytes).next_multiple_of(64);
            one.graph[0].output_arena = len as u32;
            if i == 0 {
                plan = one;
            } else {
                plan.graph[i] = one.graph[0];
            }
            spans.push((out_at as usize, m.output_bytes as usize));
            out_at += len;
            scratch += u64::from(m.output_arena)
                .checked_sub(len)
                .ok_or_else(|| Error::invalid("packed output exceeds its arena"))?;
        }
        plan.count = members.len() as u32;
        // The driver keeps commands and weights clear of the last member's region, so that one covers all scratch.
        let last = &mut plan.graph[members.len() - 1].output_arena;
        *last = u32::try_from(u64::from(*last) + scratch).map_err(|_| Error::invalid("packed group too large"))?;
        let extent = u64::from(sent) + out_at + scratch;
        span(input, extent, state.bytes)?;
        for p in members {
            let m = &self.graphs[p.graph].model;
            let (weight, list) = (u64::from(m.weight.size), COMMAND_BYTES * u64::from(m.commands));
            if p.row.is_some_and(|row| overlaps(row, weight, input, extent)) || overlaps(p.cmds, list, input, extent) {
                return Err(Error::invalid("arena row or command list overlaps the packed group's I/O"));
            }
        }
        let &(last_off, last_len) = spans.last().expect("validated nonempty batch");
        let io = if read_out { self.group_dma(sent, (last_off + last_len) as u64, registered)? } else { None };
        Ok(PackedPlan { plan, spans, io })
    }

    fn arena_call_dma(&self, plan: &Plan, read_bytes: u64) -> Result<Option<(Host, Host)>> {
        let input = plan.input_bytes;
        // FAST_PLAN checks both lengths in coherent mode, even with SKIP_IN or SKIP_OUT.
        if PAGE + u64::from(input) + read_bytes <= self.device.os.window_len() as u64 {
            return Ok(None);
        }
        let endpoint = |skip, len, pool: &std::collections::BTreeMap<u32, _>| {
            if plan.flags & skip != 0 {
                // The driver only needs a paired nonzero address and never transfers here.
                return Ok(Host::Window(0));
            }
            u32::try_from(len)
                .ok()
                .and_then(|len| pool.get(&len))
                .filter(|_| self.pinned == self.inputs.len() + self.outputs.len())
                .map(|&id| Host::Buffer(id, 0))
                .ok_or_else(|| Error::runtime(format!("arena call needs a registered {len}-byte DMA buffer")))
        };
        Ok(Some((endpoint(SKIP_IN, u64::from(input), &self.inputs)?, endpoint(SKIP_OUT, read_bytes, &self.outputs)?)))
    }

    fn group_dma(&self, sent: u32, read_bytes: u64, registered: bool) -> Result<Option<(Host, Host)>> {
        if PAGE + u64::from(sent) + read_bytes <= self.device.os.window_len() as u64 {
            return Ok(None);
        }
        if !registered {
            return Err(Error::runtime("packed group I/O exceeds the execution window"));
        }
        let read = u32::try_from(read_bytes).map_err(|_| Error::invalid("arena group output too large"))?;
        let Some(&in_id) = self.inputs.get(&sent) else {
            return Err(Error::runtime(format!(
                "arena group I/O ({sent} + {read} B) exceeds window without registered input buffer"
            )));
        };
        let Some(&out_id) = self.outputs.get(&read) else {
            return Err(Error::runtime(format!(
                "arena group I/O ({sent} + {read} B) exceeds window without registered output buffer"
            )));
        };
        if self.pinned != self.inputs.len() + self.outputs.len() {
            return Err(Error::runtime("arena group registered DMA buffers are not pinned"));
        }
        Ok(Some((Host::Buffer(in_id, 0), Host::Buffer(out_id, 0))))
    }

    /// Run a checked group plan. `spans`: every member's output offset and length from the start of the output range.
    fn run_group(
        &mut self,
        plan: &Plan,
        spans: &[(usize, usize)],
        io: Option<(Host, Host)>,
        upload: &[u8],
        mut read: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<u64> {
        self.run_arena_group(
            plan,
            spans,
            io,
            false,
            |buf| {
                buf.copy_from_slice(upload);
                Ok(())
            },
            |buf| {
                for (i, &(at, len)) in spans.iter().enumerate() {
                    read(i, &buf[at..at + len])?;
                }
                Ok(())
            },
        )
        .map(|(us, ())| us)
    }

    fn run_arena_group<R>(
        &mut self,
        plan: &Plan,
        spans: &[(usize, usize)],
        io: Option<(Host, Host)>,
        timed: bool,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
        read: impl FnOnce(&[u8]) -> Result<R>,
    ) -> Result<(u64, R)> {
        let input_bytes = plan.input_bytes as usize;
        let &(last_off, last_len) = spans.last().expect("validated nonempty batch");
        let read_bytes = last_off + last_len;
        let (in_host, out_host) =
            io.unwrap_or((Host::Window(PAGE as usize), Host::Window(PAGE as usize + input_bytes)));
        fill(host_mut(&mut self.device.os, in_host, input_bytes))?;
        let output = host_mut(&mut self.device.os, out_host, read_bytes);
        for &(at, len) in spans {
            output[at..at + len].fill(0xFF);
        }
        // The driver owns result writes and never reads page 0. Clear all member slots first
        // so a missing write cannot validate as a stale completion from an earlier batch.
        let results = spans.len() * size_of::<crate::Response>();
        host_mut(&mut self.device.os, Host::Window(0), results).fill(0);
        let slot = plan.slot;
        // Both stay set after any error below: no later call of any kind runs in this session.
        self.arena.as_mut().unwrap().failed = true;
        self.pending = true;
        self.device.install(plan, io)?;
        let (exec_res, timing) = measure_exec(timed && self.exec_timing, || self.device.execute(slot, true));
        exec_res?;
        if let Some(c) = &mut self.output_check {
            c.skip_call();
        }
        let mut us = 0u64;
        let mut ids = [0u32; dx_uapi::MAX_OPS];
        for i in 0..spans.len() {
            let result = self.device.result(i)?;
            if ids[..i].contains(&result.req_id) {
                return Err(Error::runtime("duplicate batch completion"));
            }
            ids[i] = result.req_id;
            us += u64::from(result.inf_time);
        }
        if let Some((start, dur_us)) = timing {
            let span = ExecSpan { start, dur_us, fw_us: us };
            self.last_exec = Some(ExecTiming::ConcurrentBatch { span, count: plan.count });
        }
        let out = read(host(&self.device.os, out_host, read_bytes))?;
        self.pending = false;
        self.arena.as_mut().unwrap().failed = false;
        Ok((us, out))
    }

    fn run_arena_group_no_read(
        &mut self,
        plan: &Plan,
        count: usize,
        io: Option<(Host, Host)>,
        upload: Option<&[u8]>,
    ) -> Result<u64> {
        let input_bytes = plan.input_bytes as usize;
        if let Some(bytes) = upload {
            let input = io.map_or(Host::Window(PAGE as usize), |(input, _)| input);
            host_mut(&mut self.device.os, input, input_bytes).copy_from_slice(bytes);
        }
        let results = count * size_of::<crate::Response>();
        host_mut(&mut self.device.os, Host::Window(0), results).fill(0);
        let slot = plan.slot;
        // Both stay set after any error below: no later call of any kind runs in this session.
        self.arena.as_mut().unwrap().failed = true;
        self.pending = true;
        self.device.install(plan, io)?;
        self.device.execute(slot, true)?;
        if let Some(c) = &mut self.output_check {
            c.skip_call();
        }
        let mut us = 0u64;
        let mut ids = [0u32; dx_uapi::MAX_OPS];
        for i in 0..count {
            let result = self.device.result(i)?;
            if ids[..i].contains(&result.req_id) {
                return Err(Error::runtime("duplicate batch completion"));
            }
            ids[i] = result.req_id;
            us += u64::from(result.inf_time);
        }
        self.pending = false;
        self.arena.as_mut().unwrap().failed = false;
        Ok(us)
    }

    /// Arena bytes a batch of `members` spans from its input: the input and every output region.
    pub fn arena_batch_extent(&self, members: &[usize]) -> Result<u64> {
        let mut bytes = 0;
        for (i, &graph) in members.iter().enumerate() {
            let m = &self.graphs.get(graph).ok_or_else(|| Error::range("graph index out of range"))?.model;
            bytes += u64::from(m.output_arena) + if i == 0 { u64::from(m.input_bytes) } else { 0 };
        }
        Ok(bytes)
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
        let b = ArenaBinding { cmds: Some(8192), weight_bytes: Some(4096), input_bytes: None };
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
        let only = |cmds, weight_bytes| ArenaBinding { cmds, weight_bytes, input_bytes: None };
        assert!(unbound.validate_bound(&m, 16384, only(None, Some(512))).is_err());
        assert!(unbound.validate_bound(&m, 16384, only(Some(8192), None)).is_ok());
        let p = unbound.plan(&m, &request, &state, 0, (false, true), ArenaBinding::default()).unwrap();
        assert_eq!((p.graph[0].cmd_offset, p.graph[0].weight_bytes), (1 << 20, 512));
    }

    #[test]
    fn calls_take_arena_command_lists_and_longer_inputs() {
        let m = Model { commands: 2, ..model() };
        let request = Request { cmd_offset: 1 << 20, weight_offset: 2 << 20, ..Request::default() };
        let state = ArenaState { base: 1 << 16, bytes: 16384, slot: 1023, failed: false };
        let call = ArenaCall { graph: 0, input: 1024, row: Some(8192) };
        // 256 input bytes plus 1920 carried bytes, then the 512-byte output: [1024, 3712).
        let b = ArenaBinding { cmds: Some(4096), weight_bytes: None, input_bytes: Some(2176) };
        let p = call.plan(&m, &request, &state, 0, (true, true), b).unwrap();
        assert_eq!((p.input_offset, p.input_bytes), ((1 << 16) + 1024, 2176));
        assert_eq!((p.graph[0].cmd_offset, p.graph[0].weight_offset), ((1 << 16) + 4096, (1 << 16) + 8192));
        assert_eq!(b.extent(&m), 2176 + 512);
        // The two 960-byte records may not reach into [1024, 3712) or the row [8192, 8704).
        for bad in [0, 1024, 2048, 3712 - 64, 8192 - 1920 + 64, 8192, 16384 - 1856] {
            assert!(call.validate_bound(&m, 16384, ArenaBinding { cmds: Some(bad), ..b }).is_err(), "{bad}");
        }
        for good in [3712, 8192 - 1920, 8704] {
            assert!(call.validate_bound(&m, 16384, ArenaBinding { cmds: Some(good), ..b }).is_ok(), "{good}");
        }
        // Input bytes below the graph's input, or unaligned.
        assert!(call.validate_bound(&m, 16384, ArenaBinding { input_bytes: Some(192), ..b }).is_err());
        assert!(call.validate_bound(&m, 16384, ArenaBinding { input_bytes: Some(2200), ..b }).is_err());
        // The graph's own input size, given or not, is the plain call.
        let plain = call.plan(&m, &request, &state, 0, (true, true), ArenaBinding::default()).unwrap();
        assert_eq!((plain.input_bytes, plain.graph[0].cmd_offset), (256, 1 << 20));
        let own = ArenaBinding { input_bytes: Some(256), ..ArenaBinding::default() };
        assert_eq!(call.plan(&m, &request, &state, 0, (true, true), own).unwrap(), plain);
    }

    #[test]
    fn lists_stay_off_a_widened_weight_span_and_rows_off_a_longer_input() {
        let m = model();
        let call = ArenaCall { graph: 0, input: 1024, row: Some(4096) };
        // [4608, 6528) misses the graph's own WEIGHT [4096, 4608) but not a 4096-byte span.
        let listed = ArenaBinding { cmds: Some(4608), ..ArenaBinding::default() };
        assert!(call.validate_bound(&m, 16384, listed).is_ok());
        assert!(call.validate_bound(&m, 16384, ArenaBinding { weight_bytes: Some(4096), ..listed }).is_err());
        assert!(
            call.validate_bound(&m, 16384, ArenaBinding { cmds: Some(8192), weight_bytes: Some(4096), ..listed })
                .is_ok()
        );
        // Without a rebound row the list may sit anywhere outside the call's own span.
        assert!(ArenaCall { row: None, ..call }.validate_bound(&m, 16384, listed).is_ok());
        // 2176 input bytes stretch the call to [1024, 3712): a row at 2048 now overlaps it.
        let row = ArenaCall { row: Some(2048), ..call };
        assert!(row.validate_bound(&m, 16384, ArenaBinding::default()).is_ok());
        let longer = ArenaBinding { input_bytes: Some(2176), ..ArenaBinding::default() };
        assert!(row.validate_bound(&m, 16384, longer).is_err());
        assert!(ArenaCall { row: Some(3712), ..call }.validate_bound(&m, 16384, longer).is_ok());
        let late = ArenaCall { input: 16384 - 2624, ..call };
        assert!(late.validate_bound(&m, 16384, ArenaBinding::default()).is_ok());
        assert!(late.validate_bound(&m, 16384, longer).is_err());
    }

    /// A graph with these I/O, command and WEIGHT sizes.
    fn graph(input_bytes: u32, output_bytes: u32, commands: u32, weight: u32) -> Model {
        Model {
            input_bytes,
            output_bytes,
            output_arena: output_bytes,
            commands,
            weight: dxnn::Blob { size: weight, ..Default::default() },
            ..Default::default()
        }
    }

    /// Run `call` with `b` the way a session at device offset 64 KiB on slot 1023 does.
    fn plan_at(m: &Model, call: ArenaCall, b: ArenaBinding, bytes: u64, io: (bool, bool)) -> Plan {
        let request = Request { cmd_offset: OWN_CMDS, weight_offset: OWN_WEIGHT, ..Request::default() };
        let state = ArenaState { base: 1 << 16, bytes, slot: 1023, failed: false };
        call.plan(m, &request, &state, 7, io, b).unwrap()
    }

    /// Output regions of the one-expert and three-slot graphs, larger than their 6,144 and 18,432 output bytes.
    const EXPERT_OUT: u32 = 53_760;
    const SLOTS_OUT: u32 = 161_280;

    /// The whole plan of one arena call: every other field stays zero.
    fn pinned(flags: u32, input_offset: u32, input_bytes: u32, graph: FastGraph) -> Plan {
        let mut p = Plan { slot: 1023, count: 1, flags, spin_us: 7, input_offset, input_bytes, ..Plan::default() };
        p.graph[0] = graph;
        p
    }

    // Expert graphs of 3072 inputs and 1536 outputs (FP32), 29 commands and 1,200,128 WEIGHT bytes;
    // the expert table sits 1 MiB into the arena at that stride.
    const STRIDE: u64 = 1_200_128;
    const TABLE: u64 = 1 << 20;
    const OWN_CMDS: u32 = 0xF000_0000;
    const OWN_WEIGHT: u32 = 0xF100_0000;

    #[test]
    fn rebound_expert_calls_keep_their_plans() {
        // One expert graph rebound to table rows; I/O at the arena start; the first call of a
        // token uploads its input and the next ones keep it.
        let m = Model { output_arena: EXPERT_OUT, ..graph(12288, 6144, 29, 1_200_128) };
        let bytes = TABLE + 129 * STRIDE;
        let expert = |id: u64| ArenaCall { graph: 0, input: 0, row: Some(TABLE + id * STRIDE) };
        let fg = |weight_offset| FastGraph {
            cmd_offset: OWN_CMDS,
            commands: 29,
            weight_offset,
            weight_bytes: 1_200_128,
            output_bytes: 6144,
            output_arena: EXPERT_OUT,
        };
        let none = ArenaBinding::default();
        assert_eq!(plan_at(&m, expert(29), none, bytes, (true, true)), pinned(0, 65536, 12288, fg(35_917_824)));
        assert_eq!(
            plan_at(&m, expert(114), none, bytes, (false, true)),
            pinned(SKIP_IN, 65536, 12288, fg(137_928_704))
        );
        assert_eq!(
            plan_at(&m, expert(127), none, bytes, (false, true)),
            pinned(SKIP_IN, 65536, 12288, fg(153_530_368))
        );
    }

    #[test]
    fn stored_list_calls_keep_their_plans() {
        // A three-slot graph of 87 commands runs the list stored at 256 KiB. `stale`: a staging
        // graph uploads records 2..87 of the list (from 264,064), then the slot graph runs with
        // its own WEIGHT. `wide`: the slot graph's WEIGHT spans the table up to section 2966.
        const CMDS: u64 = 256 << 10;
        let slots = Model { output_arena: SLOTS_OUT, ..graph(12288, 18432, 87, 3 * 1_200_128) };
        let stage = graph(81664, 64, 1, 64);
        let listed = ArenaBinding { cmds: Some(CMDS), ..ArenaBinding::default() };
        let staged = ArenaCall { graph: 0, input: CMDS + 2 * COMMAND_BYTES, row: None };
        let fg = FastGraph {
            cmd_offset: OWN_CMDS,
            commands: 1,
            weight_offset: OWN_WEIGHT,
            weight_bytes: 64,
            output_bytes: 64,
            output_arena: 64,
        };
        let stale = 348_160;
        assert_eq!(
            plan_at(&stage, staged, ArenaBinding::default(), stale, (true, false)),
            pinned(SKIP_OUT, 329_600, 81664, fg)
        );
        let b = ArenaCall { graph: 1, input: 0, row: None };
        let fg = FastGraph {
            cmd_offset: 327_680,
            commands: 87,
            weight_offset: OWN_WEIGHT,
            weight_bytes: 3_600_384,
            output_bytes: 18432,
            output_arena: SLOTS_OUT,
        };
        assert_eq!(plan_at(&slots, b, listed, stale, (true, true)), pinned(0, 65536, 12288, fg));
        assert_eq!(plan_at(&slots, b, listed, stale, (false, true)), pinned(SKIP_IN, 65536, 12288, fg));
        let span = 2967 * STRIDE;
        let wide = ArenaBinding { weight_bytes: Some(span), ..listed };
        let b = ArenaCall { graph: 0, input: 0, row: Some(TABLE) };
        let fg = FastGraph { weight_offset: 1_114_112, weight_bytes: 3_560_779_776, ..fg };
        assert_eq!(plan_at(&slots, b, wide, TABLE + span, (true, true)), pinned(0, 65536, 12288, fg));
        assert_eq!(plan_at(&slots, b, wide, TABLE + span, (false, true)), pinned(SKIP_IN, 65536, 12288, fg));
    }

    #[test]
    fn carried_and_carrier_list_calls_keep_their_plans() {
        // A layer table of 129 sections from the arena start, the shared expert in the last one.
        // The carrier at 154,849,280 takes the shared expert's input and three 87-record lists
        // (262,848 bytes); slot call j then runs list j with WEIGHT over the whole table and its
        // own I/O 172 KiB apart from 155,168,768.
        let expert = Model { output_arena: EXPERT_OUT, ..graph(12288, 6144, 29, 1_200_128) };
        let slots = Model { output_arena: SLOTS_OUT, ..graph(12288, 18432, 87, 129 * 1_200_128) };
        let bytes = 155_697_152;
        let carrier = 154_849_280;
        let list = 87 * COMMAND_BYTES;
        let carry = ArenaCall { graph: 0, input: carrier, row: Some(128 * STRIDE) };
        let carried = ArenaBinding { input_bytes: Some(12288 + 3 * list as u32), ..ArenaBinding::default() };
        let fg = FastGraph {
            cmd_offset: OWN_CMDS,
            commands: 29,
            weight_offset: 153_681_920,
            weight_bytes: 1_200_128,
            output_bytes: 6144,
            output_arena: EXPERT_OUT,
        };
        assert_eq!(plan_at(&expert, carry, carried, bytes, (true, true)), pinned(0, 154_914_816, 262_848, fg));
        let fg = |cmd_offset| FastGraph {
            cmd_offset,
            commands: 87,
            weight_offset: 65536,
            weight_bytes: 154_816_512,
            output_bytes: 18432,
            output_arena: SLOTS_OUT,
        };
        for (j, input_offset, cmd_offset) in [(0, 155_234_304, 154_927_104), (2, 155_586_560, 155_094_144)] {
            let call = ArenaCall { graph: 1, input: 155_168_768 + j * 176_128, row: Some(0) };
            let cmds = Some(carrier + 12288 + j * list);
            for input_bytes in [None, Some(12288)] {
                let b = ArenaBinding { cmds, weight_bytes: None, input_bytes };
                assert_eq!(
                    plan_at(&slots, call, b, bytes, (true, true)),
                    pinned(0, input_offset, 12288, fg(cmd_offset))
                );
            }
        }
    }

    /// `call` on a session whose arena starts at `base` and whose graph has these own blobs,
    /// against the whole expected plan; a call that uploads and one that keeps its input.
    fn pin_real(
        m: &Model,
        base: u64,
        own: (u32, u32),
        spin: u32,
        call: ArenaCall,
        b: ArenaBinding,
        want: (u32, FastGraph),
    ) {
        let request = Request { cmd_offset: own.0, weight_offset: own.1, ..Request::default() };
        let state = ArenaState { base, bytes: (1 << 32) - base, slot: 1023, failed: false };
        for (io, flags) in [((true, true), 0), ((false, true), SKIP_IN), ((true, false), SKIP_OUT)] {
            let input_bytes = b.input_bytes.unwrap_or(m.input_bytes);
            let mut p = Plan {
                slot: 1023,
                count: 1,
                flags,
                spin_us: spin,
                input_offset: want.0,
                input_bytes,
                ..Plan::default()
            };
            p.graph[0] = want.1;
            assert_eq!(call.plan(m, &request, &state, spin, io, b).unwrap(), p);
        }
    }

    /// Plans of the Ling-3.0-tiny expert graphs on a 4 GiB card. Unlike the graphs above, an
    /// expert graph's output region is larger than its output: 53,760 bytes for 6,144, and
    /// 161,280 for the 18,432 of three slots. Offsets are those a session computes for them.
    #[test]
    fn real_expert_and_slot_graphs_keep_their_plans() {
        let real = |input_bytes, output_bytes, output_arena, commands, weight| Model {
            output_arena,
            ..graph(input_bytes, output_bytes, commands, weight)
        };
        let expert = real(12_288, 6_144, 53_760, 29, 1_200_128);
        let slots4 = real(12_288, 18_432, 161_280, 87, 4_800_512);
        let slots129 = real(12_288, 18_432, 161_280, 87, 154_816_512);
        let stage = real(98_304, 512, 512, 2, 512);
        let fg = |m: &Model, cmd_offset, weight_offset, weight_bytes| FastGraph {
            cmd_offset,
            commands: m.commands,
            weight_offset,
            weight_bytes,
            output_bytes: m.output_bytes,
            output_arena: m.output_arena,
        };
        let none = ArenaBinding::default();

        // Rebound experts: I/O at the arena start, the table 1 MiB in, experts 29, 114 and 21.
        let (base, own) = (4_137_873_408, (4_293_738_496, 4_293_767_168));
        for (id, weight) in [(29, 4_173_725_696), (114, 4_275_736_576), (21, 4_164_124_672)] {
            let call = ArenaCall { graph: 0, input: 0, row: Some(TABLE + id * STRIDE) };
            pin_real(&expert, base, own, 2000, call, none, (4_137_873_408, fg(&expert, own.0, weight, 1_200_128)));
        }

        // A list stored at 256 KiB whose records 2..87 the staging graph uploads; the slot graph
        // over a table of four sections keeps its own WEIGHT.
        let (base, list) = (4_289_708_032, 256 << 10);
        let listed = ArenaBinding { cmds: Some(list), ..none };
        let own = (4_294_959_104, 4_294_963_200);
        let call = ArenaCall { graph: 0, input: list + 2 * COMMAND_BYTES, row: None };
        pin_real(&stage, base, own, 2000, call, none, (4_289_972_096, fg(&stage, own.0, own.1, 512)));
        let own = (4_290_072_576, 4_290_158_592);
        let call = ArenaCall { graph: 1, input: 0, row: None };
        let want = (4_289_708_032, fg(&slots4, 4_289_970_176, own.1, 4_800_512));
        pin_real(&slots4, base, own, 2000, call, listed, want);
        // The slot graph's I/O ends below the list only because the probe leaves 256 KiB for it.
        assert_eq!(none.extent(&slots4), 173_568);
        assert!(ArenaCall { input: 128 << 10, ..call }.validate_bound(&slots4, 1 << 20, listed).is_err());

        // The same list with WEIGHT spanning 2,967 table sections from 1 MiB.
        let (base, own) = (728_252_416, (4_290_080_768, 4_290_166_784));
        let wide = ArenaBinding { weight_bytes: Some(2967 * STRIDE), ..listed };
        let call = ArenaCall { graph: 0, input: 0, row: Some(TABLE) };
        let want = (728_252_416, fg(&slots4, 728_514_560, 729_300_992, 3_560_779_776));
        pin_real(&slots4, base, own, 2000, call, wide, want);

        // A pack of three expert layers: 129-section tables from the arena start. The shared
        // expert carries three lists; each slot call has its own I/O region.
        let (base, own) = (3_113_476_096, (4_249_030_656, 4_249_059_328));
        let (carrier, list) = (464_728_064, 87 * COMMAND_BYTES);
        let carried = ArenaBinding { input_bytes: Some(262_848), ..none };
        let call = ArenaCall { graph: 0, input: carrier, row: Some(128 * STRIDE) };
        let want = (3_578_204_160, fg(&expert, own.0, 3_267_092_480, 1_200_128));
        pin_real(&expert, base, own, 0, call, carried, want);
        let calls = [(3_578_736_640, 3_578_216_448), (3_579_015_168, 3_578_299_968), (3_579_293_696, 3_578_383_488)];
        for (j, (input, cmds)) in (0..).zip(calls) {
            let call = ArenaCall { graph: 1, input: 465_260_544 + j * 278_528, row: Some(0) };
            let b = ArenaBinding { cmds: Some(carrier + 12_288 + j * list), ..none };
            pin_real(&slots129, base, own, 0, call, b, (input, fg(&slots129, cmds, 3_113_476_096, 154_816_512)));
        }
        // The carrier's output region follows the lists, so no slot call may start inside it.
        assert_eq!(carried.extent(&expert), 316_608);
    }

    #[test]
    fn resident_row_move_checks_guards_before_dispatch() {
        let m = graph(256, 512, 2, 512);
        let direct = |src, dst, staging| ArenaCall::row_move(2, &m, 4096, src, dst, staging);
        assert_eq!(direct(1024, 256, None).unwrap(), [ArenaCall { graph: 2, input: 0, row: Some(1024) }]);
        assert_eq!(
            direct(1024, 1280, Some(2560)).unwrap(),
            [
                ArenaCall { graph: 2, input: 2304, row: Some(1024) },
                ArenaCall { graph: 2, input: 1024, row: Some(2560) }
            ],
        );
        assert!(direct(1024, 1280, None).is_err());
        assert!(direct(1024, 1280, Some(1536)).is_err());
        assert!(direct(1024, 1280, Some(896)).is_err());
        assert!(direct(1024, 0, None).is_err());
        assert!(direct(1024, 4096, None).is_err());
        assert!(direct(u64::MAX - 63, 256, None).is_err());
        assert!(direct(1025, 256, None).is_err());
        let extra_scratch = Model { output_arena: 576, ..m };
        assert!(ArenaCall::row_move(0, &extra_scratch, 4096, 1024, 256, None).is_err());
    }

    #[test]
    fn tiled_row_move_requires_a_pair_of_commands_per_chunk() {
        let bytes = 128 * 1024 + 256;
        let calls = |count| {
            let m = graph(256, bytes, count, bytes);
            ArenaCall::row_move(1, &m, 1 << 20, 1 << 19, 256, None)
        };
        assert_eq!(calls(4).unwrap().len(), 1);
        assert!(calls(2).is_err());
        assert!(calls(6).is_err());
    }

    #[test]
    fn arena_tables_stay_inside_and_aligned() {
        assert!(Arena { bytes: 8192, tables: vec![(64, vec![0; 64])], ..Arena::default() }.check().is_ok());
        assert!(Arena { bytes: 8192, tables: vec![(8190, vec![0; 4])], ..Arena::default() }.check().is_err());
        assert!(Arena { bytes: 8192, tables: vec![(4, vec![0; 4])], ..Arena::default() }.check().is_err());
        let two = |at| Arena { bytes: 8192, tables: vec![(at, vec![0; 64]), (64, vec![0; 65])], ..Arena::default() };
        assert!(two(0).check().is_ok() && two(192).check().is_ok());
        assert!(two(128).check().is_err(), "overlapping tables");
        assert!(Arena { bytes: 1000, ..Arena::default() }.check().is_err());
    }
}
