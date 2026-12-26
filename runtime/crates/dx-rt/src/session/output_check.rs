// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! A debug check for graphs that report success without writing their output (`DX_CHECK_OUTPUTS=1`).
//!
//! Every graph on the coherent window runs at one place of device memory: its input, then its
//! output. If a graph wrote nothing, the copy back would return the bytes an earlier call left there.
//! The host cannot write device memory while the window is mapped, but a call may upload more than its
//! input. So one call carries a pattern behind its input to the place where the next graph's
//! output will lie, with its own output behind the pattern. A 64-byte piece of the next output that still
//! holds the pattern was not written.
//!
//! What runs next is known from the time before, so the first pass over the graphs is not checked. If the whole pattern
//! does not fit in the window, it covers the first part of the next outputs. The call that carries is not checked itself, so at most every second call is. Now and then one call
//! carries nothing, so that a loop with an even number of calls does not always check the same half.
//! Only whole pieces inside FP32 output tensors without padding count: no finite value has the pattern's bytes, while
//! INT8 or INT32 outputs may, and nothing need write the gaps between tensors.
//! A group or a batch of graphs on one shared input counts as one call: the outputs of all its members follow the input,
//! so the same pattern covers them. It counts as checked only if every member had a piece to check. Batches with inputs of their own, chains, arena calls and anything on registered
//! buffers are not checked. With the check on, [`Session::last_exec`] also contains its own work.

use super::{Error, PAGE, Plan, Result, Session, host, host_mut};
use crate::device::Host;
use std::collections::{BTreeSet, HashMap};

/// As FP32 a NaN.
const PATTERN: u8 = 0xFF;
const PIECE: usize = 64;
/// One call in this many carries nothing.
const SHIFT: u64 = 251;

#[derive(Debug, Default)]
pub(crate) struct OutputCheck {
    /// What ran after each call last time. A call is its first graph and its number of graphs.
    next: HashMap<(usize, usize), (usize, usize)>,
    last: Option<(usize, usize)>,
    /// Device bytes that hold the pattern, and the device's call count when they were written.
    carried: Option<(u64, u64, u64)>,
    calls: u64,
    checked: u64,
    /// Every call seen, and those whose outputs were checked at least once.
    seen: BTreeSet<(usize, usize)>,
    covered: BTreeSet<(usize, usize)>,
}

/// An FP32 tensor whose every encoded byte is a value's.
fn full(t: &dxnn::Tensor) -> bool {
    t.dtype == dxnn::DType::F32 && !t.blocked && t.stride == t.channels * 4 && t.bytes as usize == t.logical_bytes()
}

impl OutputCheck {
    /// Something this check does not follow may write the graphs' place.
    pub(crate) fn drop_pattern(&mut self) {
        self.carried = None;
    }

    /// An arena call ran: it leaves the ordinary graphs' place alone.
    pub(crate) fn skip_call(&mut self) {
        if let Some(c) = &mut self.carried {
            c.2 += 1;
        }
    }
}

impl Session {
    /// Turn the output check on or off. It needs a mapped execution window and a free plan slot.
    pub fn check_outputs(&mut self, on: bool) -> Result<()> {
        if !on {
            self.output_check = None;
            return Ok(());
        }
        if self.output_check.is_some() {
            return Ok(());
        }
        if self.groups.iter().any(|g| g.compact) {
            return Err(Error::runtime("the output check needs the original group layout"));
        }
        if self.device.os.window_len() == 0 {
            return Err(Error::runtime("the output check needs execution ABI 3"));
        }
        if self.check_slot.is_none() {
            // Below the batch plan and the chain's plans, which count up behind the graphs'.
            if self.top_slot <= self.fast_count + 1 + self.chain.len() {
                return Err(Error::runtime("no execution plan slot left for the output check"));
            }
            self.top_slot -= 1;
            self.check_slot = Some(self.top_slot as u32);
        }
        self.output_check = Some(OutputCheck::default());
        Ok(())
    }

    /// `(calls whose outputs were checked, calls seen)` since the check was turned on.
    pub fn outputs_checked(&self) -> Option<(u64, u64)> {
        self.output_check.as_ref().map(|c| (c.checked, c.calls))
    }

    /// The calls seen since the check was turned on of which it never checked every member's output, as first graph and number of graphs.
    pub fn outputs_never_checked(&self) -> Vec<(usize, usize)> {
        self.output_check.as_ref().map_or_else(Vec::new, |c| c.seen.difference(&c.covered).copied().collect())
    }

    /// The report at the end of a session.
    pub(super) fn output_check_report(&self) -> Option<String> {
        let (checked, calls) = self.outputs_checked()?;
        let mut text = format!("dx-rt: checked the outputs of {checked} of {calls} calls for bytes left unwritten");
        let missed = self.outputs_never_checked();
        if !missed.is_empty() {
            let name = |&(first, count): &(usize, usize)| match count {
                1 => format!("{first}"),
                _ => format!("{first}-{}", first + count - 1),
            };
            let some: Vec<String> = missed.iter().take(12).map(name).collect();
            let more = if missed.len() > some.len() { ", ..." } else { "" };
            text +=
                &format!("; never checked in full: {} kinds of call (graphs {}{more})", missed.len(), some.join(", "));
        }
        Some(text)
    }

    /// Run a plan on the coherent window: `count` graphs from `first` on one input at `slot`, or a single graph. Checks the
    /// outputs or carries the pattern for the next call. Completion records and outputs are then where the plain plan
    /// leaves them.
    pub(super) fn execute_checked(&mut self, (first, count): (usize, usize), slot: u32) -> Result<()> {
        let mut c = self.output_check.take().expect("the check is on");
        let r = self.checked((first, count), slot, &mut c);
        self.output_check = Some(c);
        r
    }

    /// Window bytes of a call's outputs: their start, their end and the end of the device memory the call may use.
    pub(super) fn outputs(&self, (first, count): (usize, usize)) -> (u64, u64, u64) {
        let start = PAGE + u64::from(self.graphs[first].model.input_bytes);
        let (mut at, mut end) = (start, start);
        for g in &self.graphs[first..first + count] {
            end = at + u64::from(g.model.output_bytes);
            at += u64::from(g.model.output_arena);
        }
        (start, end, at)
    }

    /// Whether whole pieces of every graph's outputs lie in `[first, last)` of the window. An error names a graph and the
    /// first byte of its output that still holds the pattern.
    fn unwritten(&self, call: (usize, usize), (first, last): (u64, u64)) -> Result<bool> {
        let (mut all, mut at) = (true, self.outputs(call).0);
        for (i, g) in self.graphs.iter().enumerate().skip(call.0).take(call.1) {
            let mut seen = false;
            for t in g.model.outputs.iter().filter(|t| full(t)) {
                let from = (at + u64::from(t.offset)).max(first).next_multiple_of(PIECE as u64);
                let to = (at + u64::from(t.offset) + u64::from(t.bytes)).min(last);
                if from + PIECE as u64 > to {
                    continue;
                }
                seen = true;
                let n = (to - from) as usize;
                let y = &host(&self.device.os, Host::Window(from as usize), n)[..n];
                if let Some(k) = y.as_chunks::<PIECE>().0.iter().position(|p| *p == [PATTERN; PIECE]) {
                    let byte = from - at + (k * PIECE) as u64;
                    return Err(Error::runtime(format!(
                        "graph {i} reported success but did not write output byte {byte}"
                    )));
                }
            }
            all &= seen;
            at += u64::from(g.model.output_arena);
        }
        Ok(all)
    }

    fn checked(&mut self, call: (usize, usize), slot: u32, c: &mut OutputCheck) -> Result<()> {
        let batch = call.1 > 1;
        let (start, end, arena) = self.outputs(call);
        if let Some(last) = c.last.replace(call) {
            c.next.insert(last, call);
        }
        c.calls += 1;
        c.seen.insert(call);
        if let Some((from, to, stamp)) = c.carried.take()
            && stamp == self.device.executions()
        {
            self.device.execute(slot, batch)?;
            for i in 0..call.1 {
                self.device.result(i)?;
            }
            // The pattern may start behind the first output's first bytes, after a longer input.
            if self.unwritten(call, (start.max(from), end.min(to)))? {
                c.checked += 1;
                c.covered.insert(call);
            }
            return Ok(());
        }
        // The pattern reaches to the end of the next outputs, or as far as this call's own outputs leave room.
        let to = c.next.get(&call).map_or(0, |&n| self.outputs(n).1.next_multiple_of(PIECE as u64));
        let room = (self.device.os.window_len() as u64).min(PAGE + self.available);
        let to = to.min(room.saturating_sub(arena - start) / PIECE as u64 * PIECE as u64);
        if c.calls.is_multiple_of(SHIFT) || to < start + PIECE as u64 {
            return self.device.execute(slot, batch);
        }
        let (n, len) = ((to - start) as usize, (end - start) as usize);
        host_mut(&mut self.device.os, Host::Window(start as usize), n)[..n].fill(PATTERN);
        let own = self.check_slot.expect("allocated when the check was turned on");
        let mut plan = Plan {
            slot: own,
            count: call.1 as u32,
            spin_us: self.spin,
            input_offset: PAGE as u32,
            input_bytes: (to - PAGE) as u32,
            ..Plan::default()
        };
        for (p, graph) in plan.graph.iter_mut().zip(call.0..call.0 + call.1) {
            *p = self.descriptor(graph);
        }
        self.device.install(&plan, None)?;
        self.device.execute(own, batch)?;
        // Callers read the outputs right behind the input.
        self.device.os.window_mut().copy_within(to as usize..to as usize + len, start as usize);
        c.carried = Some((start, to, self.device.executions()));
        Ok(())
    }
}
