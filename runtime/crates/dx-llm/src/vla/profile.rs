// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::pack::{Op, OpId};
use super::projection::Projections;
use crate::{Result, Timing};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Patches,
    Norm,
    Normalize,
    Encode,
    Scale,
    Copy,
    HostLinear,
    PackAttention,
    Attention,
    Qk,
    Softmax,
    Av,
    Gelu,
    Residual,
    Shuffle,
}

const PHASES: [(Phase, &str); 15] = [
    (Phase::Patches, "patches"),
    (Phase::Norm, "layer_norm"),
    (Phase::Normalize, "projection_normalize"),
    (Phase::Encode, "projection_input_encode"),
    (Phase::Scale, "projection_output_scale"),
    (Phase::Copy, "projection_copies_and_bias"),
    (Phase::HostLinear, "projection_host_linear"),
    (Phase::PackAttention, "attention_layout"),
    (Phase::Attention, "attention"),
    (Phase::Qk, "qk"),
    (Phase::Softmax, "softmax"),
    (Phase::Av, "av"),
    (Phase::Gelu, "gelu"),
    (Phase::Residual, "residual"),
    (Phase::Shuffle, "shuffle"),
];

/// Optional vision measurements. Attention subphases sum time across workers.
/// Graph counts are submissions. Byte counts include DXNN layout padding on a device.
#[derive(Debug, Default)]
pub struct VisionProfile {
    nanos: [AtomicU64; PHASES.len()],
    calls: AtomicU64,
    input: AtomicU64,
    output: AtomicU64,
}

impl fmt::Display for VisionProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "phase,wall_ms,worker_ms,calls,input_bytes,output_bytes")?;
        for (p, name) in PHASES {
            let ms = self.nanos[p as usize].load(Relaxed) as f64 / 1e6;
            if matches!(p, Phase::Qk | Phase::Softmax | Phase::Av) {
                writeln!(f, "{name},,{ms:.6},,,")?;
            } else {
                writeln!(f, "{name},{ms:.6},,,,")?;
            }
        }
        writeln!(
            f,
            "graph_rows,,,{},{},{}",
            self.calls.load(Relaxed),
            self.input.load(Relaxed),
            self.output.load(Relaxed)
        )
    }
}

pub(super) trait Measure: Sync {
    type Stamp;

    fn start(&self) -> Self::Stamp;
    fn elapsed(&self, start: Self::Stamp) -> u64;
    fn add(&self, phase: Phase, ns: u64);
    fn graph(&self, input: usize, output: usize);
    fn project(&self, device: &mut dyn Projections, id: OpId, op: &Op, x: &[f32], t: &mut Timing) -> Result<Vec<f32>>;
    fn project_residual(
        &self,
        device: &mut dyn Projections,
        id: OpId,
        op: &Op,
        x: &[f32],
        residual: &[f32],
        t: &mut Timing,
    ) -> Result<Vec<f32>>;

    #[inline]
    fn measure<T>(&self, phase: Phase, f: impl FnOnce() -> T) -> T {
        let start = self.start();
        let result = f();
        self.add(phase, self.elapsed(start));
        result
    }
}

pub(super) struct Off;

impl Measure for Off {
    type Stamp = ();

    #[inline]
    fn start(&self) {}
    #[inline]
    fn elapsed(&self, _: ()) -> u64 {
        0
    }
    #[inline]
    fn add(&self, _: Phase, _: u64) {}
    #[inline]
    fn graph(&self, _: usize, _: usize) {}
    #[inline]
    fn project(&self, device: &mut dyn Projections, id: OpId, op: &Op, x: &[f32], t: &mut Timing) -> Result<Vec<f32>> {
        device.run(id, op, x, t)
    }
    #[inline]
    fn project_residual(
        &self,
        device: &mut dyn Projections,
        id: OpId,
        op: &Op,
        x: &[f32],
        residual: &[f32],
        t: &mut Timing,
    ) -> Result<Vec<f32>> {
        device.run_residual(id, op, x, residual, t)
    }
}

impl Measure for VisionProfile {
    type Stamp = Instant;

    #[inline]
    fn start(&self) -> Instant {
        Instant::now()
    }
    #[inline]
    fn elapsed(&self, start: Instant) -> u64 {
        start.elapsed().as_nanos() as u64
    }
    #[inline]
    fn add(&self, phase: Phase, ns: u64) {
        self.nanos[phase as usize].fetch_add(ns, Relaxed);
    }
    #[inline]
    fn graph(&self, input: usize, output: usize) {
        self.calls.fetch_add(1, Relaxed);
        self.input.fetch_add(input as u64, Relaxed);
        self.output.fetch_add(output as u64, Relaxed);
    }
    #[inline]
    fn project(&self, device: &mut dyn Projections, id: OpId, op: &Op, x: &[f32], t: &mut Timing) -> Result<Vec<f32>> {
        device.run_profiled(id, op, x, t, self)
    }
    #[inline]
    fn project_residual(
        &self,
        device: &mut dyn Projections,
        id: OpId,
        op: &Op,
        x: &[f32],
        residual: &[f32],
        t: &mut Timing,
    ) -> Result<Vec<f32>> {
        device.run_residual_profiled(id, op, x, residual, t, self)
    }
}
