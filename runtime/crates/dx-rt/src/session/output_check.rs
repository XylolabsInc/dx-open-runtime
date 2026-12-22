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
//! The call that carries is not checked itself, so at most every second call is. Now and then one call
//! carries nothing, so that a loop with an even number of calls does not always check the same half.
//! Only whole pieces inside FP32 output tensors without padding count: no finite value has the pattern's bytes, while
//! INT8 or INT32 outputs may, and nothing need write the gaps between tensors.
//! Batches, groups, chains, arena calls and graphs on registered buffers are not checked. With the check on,
//! [`Session::last_exec`] also contains its own work.

use super::{Error, PAGE, Plan, Response, Result, Session, host, host_mut};
use crate::device::Host;

/// As FP32 a NaN.
const PATTERN: u8 = 0xFF;
const PIECE: usize = 64;
/// One call in this many carries nothing.
const SHIFT: u64 = 251;

#[derive(Debug, Default)]
pub(crate) struct OutputCheck {
    /// The graph that ran after each graph last time.
    next: Vec<Option<usize>>,
    last: Option<usize>,
    /// Device bytes that hold the pattern, and the device's call count when they were written.
    carried: Option<(u64, u64, u64)>,
    calls: u64,
    checked: u64,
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
        if self.device.os.window_len() == 0 {
            return Err(Error::runtime("the output check needs execution ABI 3"));
        }
        if self.check_slot.is_none() {
            // Below the batch plan and the chain's plans, which count up behind the graphs'.
            if self.top_slot <= self.graphs.len() + 1 + self.chain.len() {
                return Err(Error::runtime("no execution plan slot left for the output check"));
            }
            self.top_slot -= 1;
            self.check_slot = Some(self.top_slot as u32);
        }
        self.output_check = Some(OutputCheck { next: vec![None; self.graphs.len()], ..Default::default() });
        Ok(())
    }

    /// `(outputs checked, graph calls seen)` since the check was turned on.
    pub fn outputs_checked(&self) -> Option<(u64, u64)> {
        self.output_check.as_ref().map(|c| (c.checked, c.calls))
    }

    /// Run graph `index` on the coherent window and check its output or carry the pattern for the next.
    pub(super) fn execute_checked(&mut self, index: usize) -> Result<Response> {
        let mut c = self.output_check.take().expect("the check is on");
        let r = self.checked(index, &mut c);
        self.output_check = Some(c);
        r
    }

    /// The first byte of graph `index`'s output in `[first, last)` of the window where a whole piece still holds the
    /// pattern, or `Ok(false)` if no piece lies there.
    fn unwritten(&self, index: usize, start: u64, (first, last): (u64, u64)) -> std::result::Result<bool, u64> {
        let mut seen = false;
        for t in self.graphs[index].model.outputs.iter().filter(|t| full(t)) {
            let from = (start + u64::from(t.offset)).max(first).next_multiple_of(PIECE as u64);
            let to = (start + u64::from(t.offset) + u64::from(t.bytes)).min(last);
            if from + PIECE as u64 > to {
                continue;
            }
            seen = true;
            let y = &host(&self.device.os, Host::Window(from as usize), (to - from) as usize)[..(to - from) as usize];
            if let Some(i) = y.as_chunks::<PIECE>().0.iter().position(|p| *p == [PATTERN; PIECE]) {
                return Err(from - start + (i * PIECE) as u64);
            }
        }
        Ok(seen)
    }

    fn checked(&mut self, index: usize, c: &mut OutputCheck) -> Result<Response> {
        let ends = |s: &Self, g: usize| {
            let m = &s.graphs[g].model;
            let start = PAGE + u64::from(m.input_bytes);
            (start, start + u64::from(m.output_bytes))
        };
        let (start, end) = ends(self, index);
        if let Some(last) = c.last.replace(index) {
            c.next[last] = Some(index);
        }
        c.calls += 1;
        if let Some((from, to, stamp)) = c.carried.take()
            && stamp == self.device.executions()
        {
            self.device.execute(index as u32, false)?;
            let r = self.device.result(0)?;
            // The pattern may start behind this output's first bytes, after a longer input.
            match self.unwritten(index, start, (start.max(from), end.min(to))) {
                Ok(seen) => c.checked += u64::from(seen),
                Err(at) => {
                    return Err(Error::runtime(format!(
                        "graph {index} reported success but did not write output byte {at}"
                    )));
                }
            }
            return Ok(r);
        }
        let output = u64::from(self.graphs[index].model.output_arena);
        let to = c.next[index].map_or(0, |n| ends(self, n).1.next_multiple_of(PIECE as u64));
        let room = (self.device.os.window_len() as u64).min(PAGE + self.available);
        if c.calls.is_multiple_of(SHIFT) || to < start + PIECE as u64 || to + output > room {
            self.device.execute(index as u32, false)?;
            return self.device.result(0);
        }
        let (n, len) = ((to - start) as usize, (end - start) as usize);
        host_mut(&mut self.device.os, Host::Window(start as usize), n)[..n].fill(PATTERN);
        let slot = self.check_slot.expect("allocated when the check was turned on");
        let mut plan = Plan {
            slot,
            count: 1,
            spin_us: self.spin,
            input_offset: PAGE as u32,
            input_bytes: (to - PAGE) as u32,
            ..Plan::default()
        };
        plan.graph[0] = self.descriptor(index);
        self.device.install(&plan, None)?;
        self.device.execute(slot, false)?;
        let r = self.device.result(0)?;
        // Callers read the output right behind the input.
        self.device.os.window_mut().copy_within(to as usize..to as usize + len, start as usize);
        c.carried = Some((start, to, self.device.executions()));
        Ok(r)
    }
}
