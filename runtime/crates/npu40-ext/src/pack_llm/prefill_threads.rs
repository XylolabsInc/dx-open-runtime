// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Dense prompt workers. The caller owns even blocks and a scoped thread owns odd
//! blocks. Each owns its activations and, on the device, one slot except for M=1 programs.

use super::*;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Condvar, MutexGuard};

pub(crate) struct Plan<'a, B> {
    phases: Vec<Vec<PrefillJob<'a, B>>>,
    prefix: usize,
    per_layer: usize,
}

type HostPhase<'a, S> = dyn for<'turn> Fn(
        &mut S,
        usize,
        Option<(usize, LayerTurn<'turn>)>,
        &mut [f32],
        &mut Vec<Vec<f32>>,
    ) -> Result<()>
    + Sync
    + 'a;

impl<'a, B: Copy + Sync> Plan<'a, B> {
    pub(crate) fn for_sim(
        per_layer: usize,
        count: usize,
        jobs: impl Fn(usize) -> Vec<PrefillJob<'a, B>>,
    ) -> Self {
        Self {
            phases: (0..count).map(jobs).collect(),
            prefix: 0,
            per_layer,
        }
    }

    /// Check the same row splits that stage_prefill_job will use. Only M=1
    /// parts use the original program without a second-slot copy.
    pub(crate) fn new(
        bounds: &[(usize, usize)],
        prefix: usize,
        per_layer: usize,
        count: usize,
        jobs: impl Fn(usize) -> Vec<PrefillJob<'a, B>>,
    ) -> Option<Self> {
        let phases: Vec<_> = (0..count).map(jobs).collect();
        let &(first, last) = bounds.first()?;
        let full = last - first;
        let &(start, end) = bounds.last()?;
        for job in phases.iter().flatten() {
            let proj = job.proj;
            let cap = proj.max_prefill_rows();
            if !proj.second_slot_candidate() || cap < 2 {
                return None;
            }
            for rows in [full, end - start] {
                if rows == 1 {
                    continue;
                }
                if !proj.has_second_slot_for(rows.min(cap))
                    || (rows > cap && rows % cap > 1 && !proj.has_second_slot_for(rows % cap))
                {
                    return None;
                }
            }
        }
        Some(Self {
            phases,
            prefix,
            per_layer,
        })
    }

    pub(crate) fn run<S: PrefillChunk<B>, const TRACE: bool>(
        &self,
        bounds: &[(usize, usize)],
        npu: &mut PrefillNpu<'_, TRACE>,
        slot_dma: &mut Option<SlotDma>,
        final_xn: &mut [f32],
        make: impl Fn((usize, usize), usize) -> S + Sync,
        host: &HostPhase<'_, S>,
    ) -> Result<Vec<Vec<f32>>> {
        let arena = npu.io.as_deref_mut().expect("verified slot arena");
        arena.ensure_usable()?;
        let dma = slot_dma.get_or_insert_with(|| SlotDma::new(arena).expect("slot ledger"));
        if TRACE {
            dma.follow_trace(arena);
        }
        let gate = Gate::new(self.phases.len());
        // SlotDma already uses a single issuer. Apply the same rule to any
        // one-row tail handled by the arena, then restore it for decode.
        let threads = std::mem::replace(&mut arena.dma_threads, 1);
        let joined = {
            let device = Device {
                card: Mutex::new(&mut *npu),
                dma: Mutex::new(&mut *dma),
                slot0: Mutex::new(()),
                gate: &gate,
            };
            self.workers(
                &gate,
                bounds,
                final_xn,
                make,
                host,
                |b, start, k, jobs, st| device.phase(b, start, k, jobs, st),
            )
        };

        // Both workers and their helpers have returned. A failed submit can have
        // posted the program, and a failed wait is not a completion.
        let arena = npu.io.as_deref_mut().expect("verified slot arena");
        arena.dma_threads = threads;
        if TRACE {
            if let Some(trace) = &mut arena.trace {
                trace.context.block = None;
            }
            dma.trace = None;
        }
        if let Some(failure) = gate.failure() {
            let msg = match &failure {
                Failure::Error(err) => err.to_string(),
                Failure::Panic(_) => "prompt worker panicked".to_owned(),
            };
            arena.mark_aborted(msg);
            let idle = arena.confirm_idle(npu.dev.unwrap().as_ref(), npu.timeout_ms);
            return match failure {
                Failure::Panic(payload) => resume_unwind(payload),
                Failure::Error(err) if idle => Err(err),
                Failure::Error(err) => Err(ExtRuntimeError::Validation(format!(
                    "{err}; device idle unconfirmed, retaining allocations"
                ))),
            };
        }
        joined
    }

    pub(crate) fn run_sim<S: PrefillChunk<B>>(
        &self,
        bounds: &[(usize, usize)],
        final_xn: &mut [f32],
        make: impl Fn((usize, usize), usize) -> S + Sync,
        host: &HostPhase<'_, S>,
    ) -> Result<Vec<Vec<f32>>> {
        let gate = Gate::new(self.phases.len());
        // The multiply order is set per thread, and the odd blocks run on their own.
        let device_order = CPU_SIM_DEVICE_ORDER.with(std::cell::Cell::get);
        let joined = self.workers(&gate, bounds, final_xn, make, host, |_, _, _, jobs, st| {
            drop(gate.wait(|_| true)?);
            let mut npu_ns = 0;
            let mut npu = PrefillNpu::<false> {
                backend: &PackBackend::CpuSim,
                dev: None,
                io: None,
                timeout_ms: 0,
                npu_ns: &mut npu_ns,
            };
            let mut run = || prefill_dispatch(&mut npu, jobs, st, None);
            if device_order {
                with_cpu_sim_device_order(run)
            } else {
                run()
            }
        });
        match gate.failure() {
            Some(Failure::Error(err)) => Err(err),
            Some(Failure::Panic(payload)) => resume_unwind(payload),
            None => joined,
        }
    }

    fn workers<S: PrefillChunk<B>>(
        &self,
        gate: &Gate,
        bounds: &[(usize, usize)],
        final_xn: &mut [f32],
        make: impl Fn((usize, usize), usize) -> S + Sync,
        host: &HostPhase<'_, S>,
        phase: impl Fn(usize, usize, usize, &[PrefillJob<'a, B>], &mut S) -> Result<()> + Sync,
    ) -> Result<Vec<Vec<f32>>> {
        let width = final_xn.len();
        let output = Mutex::new((vec![Vec::new(); bounds.len()], final_xn));
        let worker = |slot: usize| -> Result<()> {
            let mut xn = vec![0.0; width];
            for block in (slot..bounds.len()).step_by(2) {
                let (start, _) = bounds[block];
                let mut chunk = make(bounds[block], slot);
                let mut rows = Vec::new();
                host(&mut chunk, 0, None, &mut xn, &mut rows)?;
                for (k, jobs) in self.phases.iter().enumerate() {
                    phase(block, start, k, jobs, &mut chunk)?;
                    let mixer =
                        k >= self.prefix && (k - self.prefix).is_multiple_of(self.per_layer);
                    let layer = mixer.then(|| {
                        let l = (k - self.prefix) / self.per_layer;
                        (l, LayerTurn { gate, k, block })
                    });
                    host(&mut chunk, k + 1, layer, &mut xn, &mut rows)?;
                }
                let mut out = output.lock().unwrap();
                out.0[block] = rows;
                if block + 1 == bounds.len() {
                    out.1.copy_from_slice(&xn);
                }
            }
            Ok(())
        };
        let run = |slot| {
            let _ = gate.protect(|| crate::host_simd::with_prefill_pool(slot, || worker(slot)));
        };
        std::thread::scope(|scope| -> Result<()> {
            std::thread::Builder::new()
                .name("npu40-prompt-1".into())
                .spawn_scoped(scope, || run(1))?;
            run(0);
            Ok(())
        })?;
        Ok(output
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .into_iter()
            .flatten()
            .collect())
    }
}

enum Failure {
    Error(ExtRuntimeError),
    Panic(Box<dyn std::any::Any + Send>),
}

pub(crate) struct LayerTurn<'a> {
    gate: &'a Gate,
    k: usize,
    block: usize,
}

impl LayerTurn<'_> {
    pub(crate) fn mixer(&self, work: impl FnOnce() -> Result<()>) -> Result<()> {
        self.run(0, work)
    }

    pub(crate) fn recurrent(&self, work: impl FnOnce() -> Result<()>) -> Result<()> {
        self.run(1, work)
    }

    fn run(&self, step: usize, work: impl FnOnce() -> Result<()>) -> Result<()> {
        // Wait before borrowing layer state and release it before waking the next block.
        drop(self.gate.wait(|s| s.mixer[self.k][step] == self.block)?);
        work()?;
        self.gate.update(|s| s.mixer[self.k][step] += 1);
        Ok(())
    }
}

struct Schedule {
    // The next block allowed to start each projection and layer state update.
    phase: Vec<usize>,
    mixer: Vec<[usize; 2]>,
    issued: usize,
    launched: usize,
    serving: usize,
    failure: Option<Failure>,
}

struct Gate {
    state: Mutex<Schedule>,
    changed: Condvar,
}

impl Gate {
    fn new(count: usize) -> Self {
        Self {
            state: Mutex::new(Schedule {
                phase: vec![0; count],
                mixer: vec![[0; 2]; count],
                issued: 0,
                launched: 0,
                serving: 0,
                failure: None,
            }),
            changed: Condvar::new(),
        }
    }

    fn update(&self, f: impl FnOnce(&mut Schedule)) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut state);
        self.changed.notify_all();
    }

    fn failure(self) -> Option<Failure> {
        self.state
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .failure
    }

    fn wait(&self, ready: impl Fn(&Schedule) -> bool) -> Result<MutexGuard<'_, Schedule>> {
        let state = self.state.lock().unwrap();
        let state = self
            .changed
            .wait_while(state, |s| s.failure.is_none() && !ready(s))
            .unwrap();
        if state.failure.is_some() {
            return Err(ExtRuntimeError::Validation("prompt cancelled".into()));
        }
        Ok(state)
    }

    fn protect<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        let failure = match catch_unwind(AssertUnwindSafe(work)) {
            Ok(Ok(value)) => return Ok(value),
            Ok(Err(err)) => Failure::Error(err),
            Err(payload) => Failure::Panic(payload),
        };
        self.update(|s| {
            if s.failure.is_none()
                || matches!(
                    (&s.failure, &failure),
                    (Some(Failure::Error(_)), Failure::Panic(_))
                )
            {
                s.failure = Some(failure);
            }
        });
        Err(ExtRuntimeError::Validation("prompt cancelled".into()))
    }

    /// The earlier block has priority for each phase. Take a FIFO ticket only
    /// *after* that dependency is met. A ticket holder never waits for layer state or
    /// another phase, so a later block cannot prevent its predecessor running.
    fn take_turn(&self, block: usize, phase: usize, last: bool) -> Result<()> {
        let ticket = {
            let mut state = self.wait(|s| s.phase[phase] == block)?;
            let ticket = state.issued;
            state.issued += 1;
            if last {
                // The successor can queue now, but its ticket cannot run until
                // this program's wait succeeds.
                state.phase[phase] += 1;
                self.changed.notify_all();
            }
            ticket
        };
        drop(self.wait(|s| s.serving == ticket)?);
        Ok(())
    }

    /// Give a queued launch first use of the DMA lock. Its input is already in
    /// DDR, so the only dependency is the card we just released. The old output
    /// can then be read during that program instead of delaying its IMEM write.
    fn handoff(&self) -> Result<()> {
        let target = {
            let mut state = self.state.lock().unwrap();
            state.serving += 1;
            self.changed.notify_all();
            state.issued
        };
        drop(self.wait(|s| s.launched >= target)?);
        Ok(())
    }
}

struct Device<'a, 'b, const TRACE: bool> {
    card: Mutex<&'a mut PrefillNpu<'b, TRACE>>,
    dma: Mutex<&'a mut SlotDma>,
    slot0: Mutex<()>,
    gate: &'a Gate,
}

fn context<const TRACE: bool>(card: &mut PrefillNpu<'_, TRACE>, block: usize, start: usize) {
    if TRACE && let Some(trace) = &mut card.io.as_deref_mut().unwrap().trace {
        trace.context.token = start;
        trace.context.block = Some(block);
    }
}

impl<const TRACE: bool> Device<'_, '_, TRACE> {
    fn transfer<T>(&self, block: usize, f: impl FnOnce(&mut SlotDma) -> Result<T>) -> Result<T> {
        let mut dma = self.dma.lock().unwrap();
        drop(self.gate.wait(|_| true)?);
        if TRACE && let Some(trace) = &mut dma.trace {
            trace.context.block = Some(block);
        }
        // Publish any fault while we still own the DMA lock used by launch.
        self.gate.protect(|| f(&mut dma))
    }

    fn phase<B: Copy, S: PrefillChunk<B>>(
        &self,
        block: usize,
        start: usize,
        k: usize,
        jobs: &[PrefillJob<'_, B>],
        chunk: &mut S,
    ) -> Result<()> {
        let rows = chunk.rows();
        let slot = chunk.slot();
        // The regular path uses slot 0 whenever a split ends in M=1. Protect
        // slot 0 from upload through download, including while no program runs.
        // Wait for phase eligibility BEFORE reserving it, and reserve it BEFORE
        // taking a card ticket. No ticket can depend on the slot holder.
        let regular = jobs
            .iter()
            .any(|job| rows % job.proj.max_prefill_rows() == 1);
        let _base = if regular || slot == 0 {
            drop(self.gate.wait(|s| s.phase[k] == block)?);
            Some(self.slot0.lock().unwrap())
        } else {
            None
        };
        if regular {
            self.gate.take_turn(block, k, true)?;
            {
                // M=1 has no relocated copy or verified overlap ranges. Exclude
                // all other transfers until the synchronous dispatch returns.
                let mut card = self.card.lock().unwrap();
                let _dma = self.dma.lock().unwrap();
                drop(self.gate.wait(|_| true)?);
                context(&mut card, block, start);
                self.gate
                    .protect(|| prefill_dispatch(&mut card, jobs, chunk, None))?;
            }
            self.gate.update(|s| s.launched += 1);
            return self.gate.handoff();
        }
        for (i, job) in jobs.iter().enumerate() {
            let proj = job.proj;
            // The preceding host phase can prepare this input while it still
            // has the raw output. Slot assignment and transfer stay here.
            let staged = chunk.staged().get_mut(i).and_then(Option::take);
            let staged = staged
                .or_else(|| stage_prefill_job(proj, rows, chunk.buf(job.input)))
                .ok_or_else(|| {
                    ExtRuntimeError::Validation(format!(
                        "{}: could not stage {rows} rows",
                        proj.label()
                    ))
                })?;
            if !chunk.defer_float_output(job.output) {
                zeroed_rows(chunk.buf(job.output), rows * proj.total_n());
            }
            let mut dispatch = |mut part: StagedRows| -> Result<()> {
                part.slot = slot;
                part.defer_output = true;
                let token = start + part.row_offset;
                self.transfer(block, |dma| {
                    upload_staged::<TRACE>(proj, &mut part, dma, token)
                })?;
                let last = i + 1 == jobs.len() && part.row_offset + part.rows == rows;
                self.gate.take_turn(block, k, last)?;
                let mut raw = {
                    let mut card = self.card.lock().unwrap();
                    context(&mut card, block, start);
                    // The IMEM fallback also uses DMA. Hold the transfer lock
                    // through submit (including ledger publication), then release
                    // it in run_staged's post-submit callback *before* wait_done.
                    let mut pins = Some(self.dma.lock().unwrap());
                    drop(self.gate.wait(|_| true)?);
                    self.gate.protect(|| {
                        card.run_staged(
                            proj,
                            part,
                            Some(&mut || {
                                drop(pins.take());
                                self.gate.update(|s| s.launched += 1);
                                Ok(())
                            }),
                        )
                    })?
                };
                self.gate.handoff()?;
                self.transfer(block, |dma| {
                    download_raw::<TRACE>(&mut raw, slot, dma, token)
                })?;
                chunk.pending().push((i, raw));
                Ok(())
            };
            match staged {
                StagedPrefillJob::Single(part) => dispatch(part)?,
                StagedPrefillJob::Parts(parts) => parts.into_iter().try_for_each(dispatch)?,
            }
        }
        Ok(())
    }
}

#[test]
fn two_host_prefill_handoff_allows_download_before_next_completion() {
    // Force a queued second program without relying on the speed of the mock or OS.
    let gate = Gate::new(1);
    let downloading = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        gate.take_turn(0, 0, true).unwrap();
        gate.update(|s| s.launched += 1);
        scope.spawn(|| {
            gate.take_turn(1, 0, true).unwrap();
            gate.update(|s| s.launched += 1);
            downloading.wait();
            gate.handoff().unwrap();
        });
        drop(gate.wait(|s| s.issued == 2).unwrap());
        gate.handoff().unwrap();
        let snapshot = {
            let s = gate.state.lock().unwrap();
            (s.serving, s.launched)
        };
        downloading.wait();
        assert_eq!(snapshot, (1, 2));
    });
}
