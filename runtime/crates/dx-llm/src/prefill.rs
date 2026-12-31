// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Token-major helpers for batched prefill, shared by the decoders.

use crate::kernels::{normalize, rms, rms_fast, scaled_absmax};
use crate::quant::{EncodeParallel, encode_vla_rows};
use crate::{Error, Result, Timing, ms, scaled_input};
use dx_profiler::Profiler;
use dx_rt::{DType, ExecTiming, Model, Response, RowInputConversion, Session, VlaRowInput};
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Session calls used by batched prefill projections.
pub(crate) trait PrefillSession {
    fn model(&self, graph: usize) -> Result<&Model>;
    fn run_raw_with<R>(
        &mut self,
        graph: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&Model, &[u8]) -> Result<R>,
    ) -> Result<(Response, R)>;
    fn group_of(&self, first: usize) -> Option<usize>;
    fn run_group_with<R>(
        &mut self,
        group: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&[&Model], &[u8], &[usize]) -> Result<R>,
    ) -> Result<(u64, R)>;
    fn last_exec(&self) -> Option<&ExecTiming>;
}

impl PrefillSession for Session {
    fn model(&self, graph: usize) -> Result<&Model> {
        Session::model(self, graph)
    }

    fn run_raw_with<R>(
        &mut self,
        graph: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&Model, &[u8]) -> Result<R>,
    ) -> Result<(Response, R)> {
        Session::run_raw_with(self, graph, fill, read)
    }

    fn group_of(&self, first: usize) -> Option<usize> {
        Session::group_of(self, first)
    }

    fn run_group_with<R>(
        &mut self,
        group: usize,
        fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
        read: impl FnOnce(&[&Model], &[u8], &[usize]) -> Result<R>,
    ) -> Result<(u64, R)> {
        Session::run_group_with(self, group, fill, read)
    }

    fn last_exec(&self) -> Option<&ExecTiming> {
        Session::last_exec(self)
    }
}

/// One batched prefill projection: `rows` token rows of `k` inputs (row stride `xs`) to `n`
/// outputs (row stride `ys`). Every row gets the deployed input scale and its own gain;
/// rows past `count` are zero.
pub(crate) struct Rows<'a> {
    pub x: &'a [f32],
    pub xs: usize,
    pub k: usize,
    pub y: &'a mut [f32],
    pub ys: usize,
    pub n: usize,
}

/// The part of an input row dropped when the graph rounds to INT8. Use the same input scales
/// and gain as the first plane, and return the residual in the original input units.
pub(crate) fn rounding_residual(x: &[f32], in_scale: &[f32], gain: f32, residual: &mut [f32]) {
    let inv = 1.0 / gain;
    for ((d, &v), &s) in residual.iter_mut().zip(x).zip(in_scale) {
        let u = (v * s) * inv * 127.0;
        *d = if s == 0.0 { 0.0 } else { (u - u.round_ties_even()) * (gain / (127.0 * s)) };
    }
}

/// Run `f(row, y_row)` over the first `count` rows of `y`, on `pool` when given. Rows are
/// independent, so the result does not depend on the thread count.
pub(crate) fn each_row<F>(
    pool: Option<&rayon::ThreadPool>,
    y: &mut [f32],
    stride: usize,
    count: usize,
    f: F,
) -> Result<()>
where
    F: Fn(usize, &mut [f32]) -> Result<()> + Sync,
{
    match pool {
        Some(pool) if count > 1 => {
            pool.install(|| y.par_chunks_mut(stride).take(count).enumerate().try_for_each(|(r, row)| f(r, row)))
        }
        _ => y.chunks_mut(stride).take(count).enumerate().try_for_each(|(r, row)| f(r, row)),
    }
}

/// Check a dense prefill graph: FP32 inputs of `rows` rows whose channels add up to `k` (a
/// K-split input is several tensors, concatenated in offset order), and one FP32 output of
/// `rows` rows with at least `n` channels.
pub(crate) fn check_rows(m: &Model, rows: usize, k: usize, n: usize) -> bool {
    let inputs_ok = !m.inputs.is_empty()
        && m.inputs.iter().map(|t| t.channels).sum::<usize>() == k
        && m.inputs
            .iter()
            .all(|t| t.dtype == DType::F32 && t.batch == 1 && t.rows == rows && t.stride >= t.channels * 4);
    let output_ok = m.outputs.len() == 1 && {
        let o = &m.outputs[0];
        o.dtype == DType::F32 && o.batch == 1 && o.rows == rows && o.channels >= n && o.stride >= n * 4
    };
    inputs_ok && output_ok
}

/// Validate the single-input FP32 layouts and report the index of the offending member.
pub(crate) fn check_group_rows(
    models: &[Model],
    rows: usize,
    k: usize,
    n: usize,
    sum: bool,
) -> std::result::Result<(), usize> {
    let mut remaining = n;
    let first = &models[0];
    for (index, m) in models.iter().enumerate() {
        let channels = m.outputs.first().map_or(0, |o| o.channels);
        let take = if sum { n } else { remaining.min(channels) };
        if take == 0
            || m.inputs.len() != 1
            || (sum && channels != n)
            || !check_rows(m, rows, k, take)
            || m.input_bytes != first.input_bytes
            || m.inputs != first.inputs
        {
            return Err(index);
        }
        if !sum {
            remaining -= take;
        }
    }
    if sum || remaining == 0 { Ok(()) } else { Err(0) }
}

fn pack_sharded_rows(
    pool: Option<&rayon::ThreadPool>,
    (x, xs): (&[f32], usize),
    (dst, stride): (&mut [f32], usize),
    scales: &[f32],
    gains: &mut [f32],
    dynamic: bool,
    count: usize,
) {
    let k = scales.len();
    let pack = |(row, (dst, gain)): (usize, (&mut [f32], &mut f32))| {
        if row >= count {
            dst.fill(0.0);
            *gain = 1.0;
            return;
        }
        let x = &x[row * xs..row * xs + k];
        let (dst, padding) = dst.split_at_mut(k);
        *gain = if dynamic {
            normalize(x, scales, dst)
        } else {
            scaled_input(dst, x, scales);
            1.0
        };
        padding.fill(0.0);
    };
    match pool {
        Some(pool) if count > 1 => {
            pool.install(|| dst.par_chunks_exact_mut(stride).zip(gains).enumerate().for_each(pack))
        }
        _ => dst.chunks_exact_mut(stride).zip(gains).enumerate().for_each(pack),
    }
}

#[allow(clippy::too_many_arguments)]
fn read_sharded_rows(
    pool: Option<&rayon::ThreadPool>,
    models: &[&Model],
    buf: &[u8],
    offsets: &[usize],
    gains: &[f32],
    scales: &[f32],
    (y, ys, n): (&mut [f32], usize, usize),
    count: usize,
    #[cfg(test)] on_partial: impl Fn(usize, usize) + Sync,
) -> Result<()> {
    let sum = scales.is_empty();
    let bad = || Error::runtime("unexpected sharded prefill output");
    each_row(pool, y, ys, count, |row, dst| {
        let mut pos = 0;
        if sum {
            dst[..n].fill(0.0);
        }
        for (m, &base) in models.iter().zip(offsets) {
            let o = &m.outputs[0];
            let take = if sum { n } else { o.channels.min(n - pos) };
            let at = base + o.offset as usize + row * o.stride;
            let src: &[f32] =
                bytemuck::try_cast_slice(buf.get(at..at + take * 4).ok_or_else(bad)?).map_err(|_| bad())?;
            if sum {
                #[cfg(test)]
                on_partial(row, at);
                for (d, &v) in dst[..n].iter_mut().zip(src) {
                    *d += v;
                }
            } else {
                for ((d, &v), &s) in dst[pos..pos + take].iter_mut().zip(src).zip(&scales[pos..pos + take]) {
                    *d = v * (s * gains[row]);
                }
                pos += take;
            }
        }
        Ok(())
    })
}

/// Submit one shared FP32 input to all shards. Linear shards concatenate with one gain per row;
/// an FFN consumes only input scales and sums its shard outputs in decode order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_sharded<S: PrefillSession>(
    session: &mut S,
    pool: Option<&rayon::ThreadPool>,
    first: usize,
    profile: Option<(&Profiler, &[String], u32)>,
    scales: &[f32],
    gains: &mut [f32],
    io: Rows<'_>,
    count: usize,
    time: &mut Timing,
) -> Result<()> {
    let group = session.group_of(first).ok_or_else(|| Error::runtime(format!("missing prefill group at {first}")))?;
    let Rows { x, xs, k, y, ys, n } = io;
    let (in_s, out_s) = scales.split_at(k);
    let rows = gains.len();
    let gains = RefCell::new(gains);
    let start = Instant::now();
    let (us, bytes) = session.run_group_with(
        group,
        |m, buf| {
            let t = &m.inputs[0];
            let start = t.offset as usize;
            let bad = || Error::runtime("unexpected sharded prefill input");
            if t.channels != k || t.rows != rows || t.stride < k * 4 {
                return Err(bad()); // the files changed since the loader checked them
            }
            let buf = buf.get_mut(start..start + rows * t.stride).ok_or_else(bad)?;
            let dst = bytemuck::try_cast_slice_mut(buf).map_err(|_| bad())?;
            pack_sharded_rows(
                pool,
                (x, xs),
                (dst, t.stride / 4),
                in_s,
                &mut gains.borrow_mut(),
                !out_s.is_empty(),
                count,
            );
            Ok(())
        },
        |models, buf, offsets| {
            read_sharded_rows(
                pool,
                models,
                buf,
                offsets,
                &gains.borrow(),
                out_s,
                (y, ys, n),
                count,
                #[cfg(test)]
                |_, _| {},
            )?;
            Ok(profile.map(|_| {
                models.iter().fold((0, 0, u64::from(models[0].input_bytes)), |(w, r, io), m| {
                    (w + u64::from(m.weight.size), r + u64::from(m.rmap.size), io + u64::from(m.output_bytes))
                })
            }))
        },
    )?;
    let wall_ms = ms(start);
    time.runtime += wall_ms;
    time.device += us as f64 / 1000.0;
    if let Some((prof, names, pos)) = profile {
        let name = names.get(first).map_or("prefill_sharded", String::as_str);
        crate::record_exec_timing(
            prof,
            session.last_exec(),
            name,
            bytes,
            names,
            name,
            wall_ms * 1000.0,
            us as f64,
            Some(pos),
        );
    }
    Ok(())
}

/// Validate that a `VlaRowInput` is a two-plane `Projection2` grid that
/// [`crate::quant::RowEncoder`] can represent without clipping normalized `[-1, 1]` inputs or
/// their plane-1 rounding residuals.
pub(crate) fn check_projection2_encoding(encoding: &VlaRowInput) -> Result<(RowInputConversion, f32)> {
    let VlaRowInput::Projection2 { grid, low_gain } = *encoding else {
        return Err(Error::invalid("expected a two-plane Projection2 FORMATTED INT8 graph"));
    };
    let ok = grid.inv.is_finite()
        && grid.inv > 0.0
        && grid.off.is_finite()
        && grid.off > -128.0
        && grid.off < 127.0
        && grid.radius.is_finite()
        && grid.radius >= 1.0
        && grid.inv * grid.radius >= 126.0
        && low_gain.is_finite()
        && low_gain > 0.0
        && 0.5 / (grid.inv * low_gain) <= grid.radius;
    if !ok {
        return Err(Error::invalid(format!(
            "unsupported Projection2 quantization grid (inv={}, off={}, radius={}, low_gain={})",
            grid.inv, grid.off, grid.radius, low_gain
        )));
    }
    let expected_radius = ((128.0 + grid.off) / grid.inv).min((127.0 - grid.off) / grid.inv);
    if !expected_radius.is_finite() || (grid.radius - expected_radius).abs() > 1e-5 * expected_radius.max(1.0) {
        return Err(Error::invalid(format!(
            "inconsistent Projection2 grid radius {} (expected {expected_radius})",
            grid.radius
        )));
    }
    Ok((grid, low_gain))
}

/// Check a two-plane `Projection2` prefill graph: one FORMATTED INT8 blocked input of shape
/// `[1, k.next_multiple_of(64), 2, rows]` and one FP32 output of `rows` rows with at least `n`
/// channels.
pub(crate) fn check_projection2_rows(m: &Model, rows: usize, k: usize, n: usize) -> bool {
    check_encoded_rows(m, 2, rows, k, n)
}

/// As [`check_projection2_rows`], for an input of `planes` INT8 planes.
pub(crate) fn check_encoded_rows(m: &Model, planes: usize, rows: usize, k: usize, n: usize) -> bool {
    let padded = k.next_multiple_of(64);
    let input_ok = m.inputs.len() == 1 && {
        let t = &m.inputs[0];
        t.dtype == DType::I8
            && t.blocked
            && t.transpose
            && t.batch == 1
            && t.channels == padded
            && t.shape == [1, padded as u32, planes as u32, rows as u32]
            && t.rows == planes * rows
            && t.stride == padded
            && t.offset == 0
            && t.bytes == m.input_bytes
            && t.bytes as usize == planes * rows * padded
    };
    let output_ok = m.outputs.len() == 1 && {
        let o = &m.outputs[0];
        o.dtype == DType::F32 && o.batch == 1 && o.rows == rows && o.channels >= n && o.stride >= n * 4
    };
    input_ok && output_ok
}

/// Disjoint wall times for batched linear graph calls.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProjectionTiming {
    pub firmware: Duration,
    pub runtime: Duration,
    pub pack: Duration,
    pub calls: usize,
}

pub(crate) trait PrefillTiming {
    const SPLIT_IO: bool;

    fn record(&mut self, wall: Duration, io: Duration, setup: Duration, firmware: Duration);
}

impl PrefillTiming for Timing {
    const SPLIT_IO: bool = false;

    fn record(&mut self, wall: Duration, _: Duration, _: Duration, firmware: Duration) {
        self.runtime += wall.as_secs_f64() * 1000.0;
        self.device += firmware.as_micros() as f64 / 1000.0;
    }
}

impl PrefillTiming for ProjectionTiming {
    const SPLIT_IO: bool = true;

    fn record(&mut self, wall: Duration, io: Duration, setup: Duration, firmware: Duration) {
        let execution = wall.saturating_sub(io);
        // Firmware reports whole microseconds. Bound that reading by the measured call.
        let firmware = firmware.min(execution);
        self.firmware += firmware;
        self.runtime += execution - firmware;
        self.pack += setup + io;
        self.calls += 1;
    }
}

/// Run one dense prefill projection over `count` rows of `io` (graph rows = `gain.len()`).
/// `scales` holds the `k` input scales followed by the `n` output scales. Each row is scaled by
/// its own gain `max |x * s|` on the way in and multiplied back on the way out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_project<S: PrefillSession, T: PrefillTiming>(
    session: &mut S,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    graph_name: Option<&str>,
    profiler: Option<&Profiler>,
    token_pos: Option<u32>,
    scales: &[f32],
    gain: &mut [f32],
    io: Rows<'_>,
    count: usize,
    time: &mut T,
) -> Result<()> {
    let setup_start = T::SPLIT_IO.then(Instant::now);
    let Rows { x, xs, k, y, ys, n } = io;
    let rows = gain.len();
    // A fused prefill FFN can span two original projection scale blocks.
    let (in_s, out_s) = (&scales[..k], &scales[scales.len() - n..]);
    match pool {
        Some(pool) if count > 1 => {
            pool.install(|| {
                gain[..count].par_iter_mut().enumerate().for_each(|(r, g)| {
                    *g = scaled_absmax(&x[r * xs..r * xs + k], in_s);
                });
            });
        }
        _ => {
            for (r, g) in gain[..count].iter_mut().enumerate() {
                *g = scaled_absmax(&x[r * xs..r * xs + k], in_s);
            }
        }
    }
    if T::SPLIT_IO && gain[..count].iter().any(|g| !g.is_finite()) {
        return Err(Error::invalid(format!("non-finite scaled input in graph {}", graph_name.unwrap_or("prefill"))));
    }
    let unit_out = out_s.iter().all(|&s| s == 1.0);
    let bad = || Error::runtime(format!("unexpected prefill I/O in graph {graph}"));
    let m = session.model(graph)?;
    if !check_rows(m, rows, k, n) {
        return Err(bad());
    }
    let mut order: Vec<usize> = (0..m.inputs.len()).collect();
    order.sort_by_key(|&i| m.inputs[i].offset);
    let gain = &*gain;
    let (mut pack, mut unpack) = (Duration::ZERO, Duration::ZERO);
    let start = Instant::now();
    let setup = setup_start.map_or(Duration::ZERO, |at| start - at);
    let (r, ()) = session.run_raw_with(
        graph,
        |m, buf| {
            let start = T::SPLIT_IO.then(Instant::now);
            let mut begin = 0;
            for &i in &order {
                let t = &m.inputs[i];
                let (offset, stride, ch) = (t.offset as usize, t.stride, t.channels);
                let end = begin + ch;
                let region = buf.get_mut(offset..offset + rows * stride).ok_or_else(bad)?;
                let s = &in_s[begin..end];
                let pack_row = |(row, chunk): (usize, &mut [u8])| -> Result<()> {
                    let dst: &mut [f32] = bytemuck::try_cast_slice_mut(chunk).map_err(|_| bad())?;
                    if row >= count {
                        dst.fill(0.0);
                        return Ok(());
                    }
                    let inv = 1.0 / gain[row];
                    let src = &x[row * xs + begin..row * xs + end];
                    for ((d, &v), &sv) in dst.iter_mut().zip(src).zip(s) {
                        *d = (v * sv) * inv;
                    }
                    if dst.len() > ch {
                        dst[ch..].fill(0.0);
                    }
                    Ok(())
                };
                match pool {
                    Some(pool) if rows > 1 => {
                        pool.install(|| region.par_chunks_exact_mut(stride).enumerate().try_for_each(pack_row))?;
                    }
                    _ => {
                        region.chunks_exact_mut(stride).enumerate().try_for_each(pack_row)?;
                    }
                }
                begin = end;
            }
            pack = start.map_or(Duration::ZERO, |at| at.elapsed());
            Ok(())
        },
        |m, buf| {
            let start = T::SPLIT_IO.then(Instant::now);
            let o = &m.outputs[0];
            each_row(pool, y, ys, count, |row, dst| {
                let at = o.offset as usize + row * o.stride;
                let src: &[f32] =
                    bytemuck::try_cast_slice(buf.get(at..at + n * 4).ok_or_else(bad)?).map_err(|_| bad())?;
                let g = gain[row];
                if unit_out {
                    for (d, &v) in dst[..n].iter_mut().zip(src) {
                        *d = v * g;
                    }
                } else {
                    for ((d, &v), &s) in dst[..n].iter_mut().zip(src).zip(out_s) {
                        *d = v * (s * g);
                    }
                }
                Ok(())
            })?;
            unpack = start.map_or(Duration::ZERO, |at| at.elapsed());
            Ok(())
        },
    )?;
    let wall = start.elapsed();
    time.record(wall, pack + unpack, setup, Duration::from_micros(u64::from(r.inf_time)));
    if let Some(p) = profiler {
        let name = graph_name.unwrap_or("prefill_graph");
        let wall_ms = wall.as_secs_f64() * 1000.0;
        crate::record_single_exec(
            p,
            session.last_exec(),
            name,
            None,
            wall_ms * 1000.0,
            f64::from(r.inf_time),
            token_pos,
        );
    }
    Ok(())
}

/// Run one batched FORMATTED INT8 prefill projection (one plane or `Projection2`) over `count` rows
/// of `io` (graph rows = `gain.len()`). Encodes the planes with [`encode_vla_rows`] directly into
/// the graph's DMA input buffer, submits once, and multiplies the FP32 output by
/// `out_scale * row_gain` (accumulating into `y` when `add_to_y` is true).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_project_encoded<S: PrefillSession, T: PrefillTiming>(
    session: &mut S,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    graph_name: Option<&str>,
    profiler: Option<&Profiler>,
    token_pos: Option<u32>,
    encoding: &VlaRowInput,
    row_band: &mut Vec<u8>,
    scales: &[f32],
    gain: &mut [f32],
    io: Rows<'_>,
    count: usize,
    add_to_y: bool,
    time: &mut T,
) -> Result<()> {
    let planes = encoding.planes();
    if planes == 2 {
        check_projection2_encoding(encoding)?;
    }
    let Rows { x, xs, k, y, ys, n } = io;
    let rows = gain.len();
    if count > rows || xs < k || ys < n || scales.len() < k + n {
        return Err(Error::invalid(format!("invalid INT8 prefill dimensions for graph {graph}")));
    }
    let (in_s, out_s) = (&scales[..k], &scales[scales.len() - n..]);
    let unit_out = out_s.iter().all(|&s| s == 1.0);
    let bad = || Error::runtime(format!("unexpected INT8 prefill I/O in graph {graph}"));
    let m = session.model(graph)?;
    if !check_encoded_rows(m, planes, rows, k, n) {
        return Err(bad());
    }
    let padded = k.next_multiple_of(64);
    let input_len = planes * rows * padded;
    let gain_cell = RefCell::new(gain);
    let (mut pack, mut unpack) = (Duration::ZERO, Duration::ZERO);
    let start = Instant::now();
    let (r, ()) = session.run_raw_with(
        graph,
        |m, buf| {
            let start = T::SPLIT_IO.then(Instant::now);
            let t = &m.inputs[0];
            let offset = t.offset as usize;
            let region = buf.get_mut(offset..offset + input_len).ok_or_else(bad)?;
            let mut gain_guard = gain_cell.borrow_mut();
            encode_vla_rows(
                encoding,
                x,
                xs,
                k,
                count,
                rows,
                Some(in_s),
                false,
                &mut gain_guard[..count],
                row_band,
                region,
                EncodeParallel::Pool(pool),
            );
            if T::SPLIT_IO && gain_guard[..count].iter().any(|g| !g.is_finite()) {
                return Err(Error::invalid(format!(
                    "non-finite scaled input in graph {}",
                    graph_name.unwrap_or("prefill")
                )));
            }
            pack = start.map_or(Duration::ZERO, |at| at.elapsed());
            Ok(())
        },
        |m, buf| {
            let start = T::SPLIT_IO.then(Instant::now);
            let o = &m.outputs[0];
            let gain_guard = gain_cell.borrow();
            let gains: &[f32] = &gain_guard;
            each_row(pool, y, ys, count, |row, dst| {
                let at = o.offset as usize + row * o.stride;
                let src: &[f32] =
                    bytemuck::try_cast_slice(buf.get(at..at + n * 4).ok_or_else(bad)?).map_err(|_| bad())?;
                let g = gains[row];
                if add_to_y {
                    if unit_out {
                        for (d, &v) in dst[..n].iter_mut().zip(src) {
                            *d += v * g;
                        }
                    } else {
                        for ((d, &v), &s) in dst[..n].iter_mut().zip(src).zip(out_s) {
                            *d += v * (s * g);
                        }
                    }
                } else if unit_out {
                    for (d, &v) in dst[..n].iter_mut().zip(src) {
                        *d = v * g;
                    }
                } else {
                    for ((d, &v), &s) in dst[..n].iter_mut().zip(src).zip(out_s) {
                        *d = v * (s * g);
                    }
                }
                Ok(())
            })?;
            unpack = start.map_or(Duration::ZERO, |at| at.elapsed());
            Ok(())
        },
    )?;
    let wall = start.elapsed();
    time.record(wall, pack + unpack, Duration::ZERO, Duration::from_micros(u64::from(r.inf_time)));
    if let Some(p) = profiler {
        let name = graph_name.unwrap_or("prefill_graph");
        let (wall_us, fw_us) = (wall.as_secs_f64() * 1e6, f64::from(r.inf_time));
        crate::record_single_exec(p, session.last_exec(), name, None, wall_us, fw_us, token_pos);
    }
    Ok(())
}

/// Fused nonlinear prefill FFN (`pXX_ffn2.dxnn`, `[1, D, 1, S] -> [1, D, 1, S]`):
/// scales each input row by `in_scale` directly (no per-row gain normalization) and copies
/// the FP32 output directly, matching decode [`crate::fused_ffn`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_fused_ffn(
    session: &mut Session,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    in_s: &[f32],
    rows: usize,
    io: Rows<'_>,
    count: usize,
    add_to_y: bool,
    time: &mut Timing,
) -> Result<()> {
    let Rows { x, xs, k, y, ys, n } = io;
    let m = session.model(graph)?;
    let bad = || Error::runtime(format!("unexpected prefill ffn2 I/O in graph {graph}"));
    let inp = m.inputs.first().ok_or_else(bad)?;
    let out = m.outputs.first().ok_or_else(bad)?;
    if m.inputs.len() != 1
        || inp.dtype != DType::F32
        || inp.batch != 1
        || inp.rows != rows
        || inp.channels != k
        || inp.stride < k * 4
        || m.outputs.len() != 1
        || out.dtype != DType::F32
        || out.batch != 1
        || out.rows != rows
        || out.channels < n
        || out.stride < n * 4
    {
        return Err(bad());
    }
    let start = Instant::now();
    let (r, ()) = session.run_raw_with(
        graph,
        |m, buf| {
            let t = &m.inputs[0];
            let (offset, stride) = (t.offset as usize, t.stride);
            let region = buf.get_mut(offset..offset + rows * stride).ok_or_else(bad)?;
            let pack_row = |(row, chunk): (usize, &mut [u8])| -> Result<()> {
                let dst: &mut [f32] = bytemuck::try_cast_slice_mut(chunk).map_err(|_| bad())?;
                if row >= count {
                    dst.fill(0.0);
                    return Ok(());
                }
                let src = &x[row * xs..row * xs + k];
                for ((d, &v), &sv) in dst[..k].iter_mut().zip(src).zip(in_s) {
                    *d = v * sv;
                }
                if dst.len() > k {
                    dst[k..].fill(0.0);
                }
                Ok(())
            };
            match pool {
                Some(pool) if rows > 1 => {
                    pool.install(|| region.par_chunks_exact_mut(stride).enumerate().try_for_each(pack_row))
                }
                _ => region.chunks_exact_mut(stride).enumerate().try_for_each(pack_row),
            }
        },
        |m, buf| {
            let o = &m.outputs[0];
            each_row(pool, y, ys, count, |row, dst| {
                let at = o.offset as usize + row * o.stride;
                let src: &[f32] =
                    bytemuck::try_cast_slice(buf.get(at..at + n * 4).ok_or_else(bad)?).map_err(|_| bad())?;
                if add_to_y {
                    for (d, &v) in dst[..n].iter_mut().zip(src) {
                        *d += v;
                    }
                } else {
                    dst[..n].copy_from_slice(src);
                }
                Ok(())
            })
        },
    )?;
    time.runtime += ms(start);
    time.device += f64::from(r.inf_time) / 1000.0;
    Ok(())
}

/// Fused prefill projection: optionally applies RMSNorm `(norm_w, eps)` on-the-fly from `x`
/// (avoiding a separate `p.n` buffer pass), computes per-row `scaled_absmax` + packs DMA input
/// in a single L1-hot parallel pass when single-input (`K <= 4096`), and optionally accumulates
/// (`add_to_y`) directly into `y` (avoiding `p.proj`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_project_fused<S: PrefillSession>(
    session: &mut S,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    graph_name: Option<&str>,
    profiler: Option<&Profiler>,
    token_pos: Option<u32>,
    scales: &[f32],
    gain: &mut [f32],
    io: Rows<'_>,
    count: usize,
    rms_cfg: Option<(&[f32], f32, bool)>,
    add_to_y: bool,
    time: &mut Timing,
) -> Result<()> {
    let Rows { x, xs, k, y, ys, n } = io;
    let rows = gain.len();
    let (in_s, out_s) = (&scales[..k], &scales[scales.len() - n..]);
    let unit_out = out_s.iter().all(|&s| s == 1.0);
    let m = session.model(graph)?;
    let mut order: Vec<usize> = (0..m.inputs.len()).collect();
    order.sort_by_key(|&i| m.inputs[i].offset);
    let bad = || Error::runtime(format!("unexpected prefill I/O in graph {graph}"));
    if m.inputs.iter().map(|t| t.channels).sum::<usize>() != k {
        return Err(bad());
    }
    for &i in &order {
        let t = &m.inputs[i];
        if t.dtype != DType::F32 || t.batch != 1 || t.rows != rows || t.stride < t.channels * 4 {
            return Err(bad());
        }
    }
    let o = m.outputs.first().ok_or_else(bad)?;
    if m.outputs.len() != 1
        || o.dtype != DType::F32
        || o.batch != 1
        || o.rows != rows
        || o.channels < n
        || o.stride < n * 4
    {
        return Err(bad());
    }
    if order.len() == 1 {
        let gain_bits: Vec<AtomicU32> = (0..rows).map(|_| AtomicU32::new(1.0f32.to_bits())).collect();
        let start = Instant::now();
        let (r, ()) = session.run_raw_with(
            graph,
            |m, buf| {
                let t = &m.inputs[order[0]];
                let (offset, stride, ch) = (t.offset as usize, t.stride, t.channels);
                let region = buf.get_mut(offset..offset + rows * stride).ok_or_else(bad)?;
                let pack_row = |(row, chunk): (usize, &mut [u8])| -> Result<()> {
                    let dst: &mut [f32] = bytemuck::try_cast_slice_mut(chunk).map_err(|_| bad())?;
                    if row >= count {
                        dst.fill(0.0);
                        return Ok(());
                    }
                    let src = &x[row * xs..row * xs + k];
                    if let Some((nw, eps, fast)) = rms_cfg {
                        if fast {
                            rms_fast(src, nw, &mut dst[..k], eps);
                        } else {
                            rms(src, nw, &mut dst[..k], eps);
                        }
                        let g = scaled_absmax(&dst[..k], in_s);
                        gain_bits[row].store(g.to_bits(), Ordering::Relaxed);
                        let inv = 1.0 / g;
                        for (d, &sv) in dst[..k].iter_mut().zip(in_s) {
                            *d = (*d * sv) * inv;
                        }
                    } else {
                        let g = scaled_absmax(src, in_s);
                        gain_bits[row].store(g.to_bits(), Ordering::Relaxed);
                        let inv = 1.0 / g;
                        for ((d, &v), &sv) in dst[..k].iter_mut().zip(src).zip(in_s) {
                            *d = (v * sv) * inv;
                        }
                    }
                    if dst.len() > ch {
                        dst[ch..].fill(0.0);
                    }
                    Ok(())
                };
                match pool {
                    Some(pool) if rows > 1 => {
                        pool.install(|| region.par_chunks_exact_mut(stride).enumerate().try_for_each(pack_row))
                    }
                    _ => region.chunks_exact_mut(stride).enumerate().try_for_each(pack_row),
                }
            },
            |m, buf| {
                let o = &m.outputs[0];
                each_row(pool, y, ys, count, |row, dst| {
                    let at = o.offset as usize + row * o.stride;
                    let src: &[f32] =
                        bytemuck::try_cast_slice(buf.get(at..at + n * 4).ok_or_else(bad)?).map_err(|_| bad())?;
                    let g = f32::from_bits(gain_bits[row].load(Ordering::Relaxed));
                    if add_to_y {
                        if unit_out {
                            for (d, &v) in dst[..n].iter_mut().zip(src) {
                                *d += v * g;
                            }
                        } else {
                            for ((d, &v), &s) in dst[..n].iter_mut().zip(src).zip(out_s) {
                                *d += v * (s * g);
                            }
                        }
                    } else if unit_out {
                        for (d, &v) in dst[..n].iter_mut().zip(src) {
                            *d = v * g;
                        }
                    } else {
                        for ((d, &v), &s) in dst[..n].iter_mut().zip(src).zip(out_s) {
                            *d = v * (s * g);
                        }
                    }
                    Ok(())
                })
            },
        )?;
        let wall_ms = ms(start);
        let fw_us = f64::from(r.inf_time);
        time.runtime += wall_ms;
        time.device += fw_us / 1000.0;
        if let Some(p) = profiler {
            let name = graph_name.unwrap_or("prefill_graph");
            crate::record_single_exec(p, session.last_exec(), name, None, wall_ms * 1000.0, fw_us, token_pos);
        }
        return Ok(());
    }
    // Several inputs (K > 4096): RMSNorm and the residual are applied around the plain projection.
    let normalized = rms_cfg.map(|(nw, eps, fast)| {
        let mut v = vec![0f32; count * k];
        for (row, dst) in v.chunks_exact_mut(k).enumerate() {
            let src = &x[row * xs..row * xs + k];
            if fast {
                rms_fast(src, nw, dst, eps);
            } else {
                rms(src, nw, dst, eps);
            }
        }
        v
    });
    let (x, xs) = match &normalized {
        Some(v) => (v.as_slice(), k),
        None => (x, xs),
    };
    let mut sum = add_to_y.then(|| vec![0f32; count * n]);
    let (out, out_stride) = match &mut sum {
        Some(v) => (v.as_mut_slice(), n),
        None => (&mut *y, ys),
    };
    let io = Rows { x, xs, k, y: out, ys: out_stride, n };
    prefill_project(session, pool, graph, graph_name, profiler, token_pos, scales, gain, io, count, time)?;
    if let Some(sum) = sum {
        for (row, src) in sum.chunks_exact(n).enumerate() {
            for (d, &v) in y[row * ys..row * ys + n].iter_mut().zip(src) {
                *d += v;
            }
        }
    }
    Ok(())
}

/// Fused prefill FFN with on-the-fly RMSNorm `(norm_w, eps, fast)` from `x` directly into DMA input
/// (`dst = rms(x, norm_w) * in_s`) and direct residual accumulation into `y` (`y += out`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_fused_ffn_rms<S: PrefillSession>(
    session: &mut S,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    graph_name: Option<&str>,
    profiler: Option<&Profiler>,
    token_pos: Option<u32>,
    norm_w: &[f32],
    eps: f32,
    fast: bool,
    in_s: &[f32],
    rows: usize,
    y: &mut [f32],
    w: usize,
    count: usize,
    time: &mut Timing,
) -> Result<()> {
    let m = session.model(graph)?;
    let bad = || Error::runtime(format!("unexpected prefill ffn2 I/O in graph {graph}"));
    let inp = m.inputs.first().ok_or_else(bad)?;
    let out = m.outputs.first().ok_or_else(bad)?;
    if m.inputs.len() != 1
        || inp.dtype != DType::F32
        || inp.batch != 1
        || inp.rows != rows
        || inp.channels != w
        || inp.stride < w * 4
        || m.outputs.len() != 1
        || out.dtype != DType::F32
        || out.batch != 1
        || out.rows != rows
        || out.channels < w
        || out.stride < w * 4
    {
        return Err(bad());
    }
    // Pre-multiply norm_w * in_s once (length w <= 4096, 8 KiB) so fill runs a single rms call!
    let scaled_nw: Vec<f32> = norm_w.iter().zip(in_s).map(|(&nw, &s)| nw * s).collect();
    let y_cell = RefCell::new(y);
    let start = Instant::now();
    let (r, ()) = session.run_raw_with(
        graph,
        |m, buf| {
            let t = &m.inputs[0];
            let (offset, stride) = (t.offset as usize, t.stride);
            let region = buf.get_mut(offset..offset + rows * stride).ok_or_else(bad)?;
            let y_guard = y_cell.borrow();
            let y_ro: &[f32] = &y_guard;
            let pack_row = |(row, chunk): (usize, &mut [u8])| -> Result<()> {
                let dst: &mut [f32] = bytemuck::try_cast_slice_mut(chunk).map_err(|_| bad())?;
                if row >= count {
                    dst.fill(0.0);
                    return Ok(());
                }
                let src = &y_ro[row * w..(row + 1) * w];
                if fast {
                    rms_fast(src, &scaled_nw, &mut dst[..w], eps);
                } else {
                    rms(src, &scaled_nw, &mut dst[..w], eps);
                }
                if dst.len() > w {
                    dst[w..].fill(0.0);
                }
                Ok(())
            };
            match pool {
                Some(pool) if rows > 1 => {
                    pool.install(|| region.par_chunks_exact_mut(stride).enumerate().try_for_each(pack_row))
                }
                _ => region.chunks_exact_mut(stride).enumerate().try_for_each(pack_row),
            }
        },
        |m, buf| {
            let o = &m.outputs[0];
            let mut y_guard = y_cell.borrow_mut();
            each_row(pool, &mut y_guard, w, count, |row, dst| {
                let at = o.offset as usize + row * o.stride;
                let src: &[f32] =
                    bytemuck::try_cast_slice(buf.get(at..at + w * 4).ok_or_else(bad)?).map_err(|_| bad())?;
                for (d, &v) in dst[..w].iter_mut().zip(src) {
                    *d += v;
                }
                Ok(())
            })
        },
    )?;
    let wall_ms = ms(start);
    let fw_us = f64::from(r.inf_time);
    time.runtime += wall_ms;
    time.device += fw_us / 1000.0;
    if let Some(p) = profiler {
        let name = graph_name.unwrap_or("prefill_graph");
        crate::record_single_exec(p, session.last_exec(), name, None, wall_ms * 1000.0, fw_us, token_pos);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dx_rt::Tensor;

    fn tensor(offset: u32, rows: usize, channels: usize, stride: usize) -> Tensor {
        Tensor {
            name: String::new(),
            shape: Vec::new(),
            offset,
            bytes: (rows * stride) as u32,
            batch: 1,
            rows,
            channels,
            stride,
            dtype: DType::F32,
            transpose: false,
            blocked: false,
        }
    }

    #[test]
    fn prefill_graph_shapes() {
        // A K-split input: two tensors whose channels add up to k.
        let mut m = Model {
            inputs: vec![tensor(0, 16, 64, 256), tensor(4096, 16, 64, 256)],
            outputs: vec![tensor(0, 16, 96, 384)],
            ..Model::default()
        };
        assert!(check_rows(&m, 16, 128, 96));
        // The output may be padded past n.
        assert!(check_rows(&m, 16, 128, 80));
        assert!(!check_rows(&m, 16, 128, 97));
        assert!(!check_rows(&m, 32, 128, 96));
        assert!(!check_rows(&m, 16, 64, 96));
        m.inputs[1].dtype = DType::I8;
        assert!(!check_rows(&m, 16, 128, 96));
        m.inputs[1].dtype = DType::F32;
        m.inputs[0].stride = 255;
        assert!(!check_rows(&m, 16, 128, 96));
        m.inputs.clear();
        assert!(!check_rows(&m, 16, 0, 96));
    }

    #[test]
    fn projection2_shape_and_grid_checks() {
        let p = crate::TestPack::new("prefill-proj2-checks");
        let path = p.0.join("proj2.dxnn");
        crate::test_dxnn::write_projection2_dxnn(&path, 8, 70, 80, 127.0, 0.0, b"w", 960);
        let (mut m, enc) = dx_rt::inspect_vla_row(&path, 70).unwrap();
        let enc = enc.expect("Projection2 metadata");
        let (grid, low_gain) = check_projection2_encoding(&enc).unwrap();
        assert_eq!(grid, RowInputConversion { inv: 127.0, off: 0.0, radius: 1.0 });
        assert_eq!(low_gain, 33.0 / 8192.0);

        let vla_rad = ((128.0 + crate::quant::INPUT_OFF) / crate::quant::INPUT_INV)
            .min((127.0 - crate::quant::INPUT_OFF) / crate::quant::INPUT_INV);
        let vla_enc = VlaRowInput::Projection2 {
            grid: RowInputConversion { inv: crate::quant::INPUT_INV, off: crate::quant::INPUT_OFF, radius: vla_rad },
            low_gain: 33.0 / 8192.0,
        };
        assert!(check_projection2_encoding(&vla_enc).is_ok());

        let bad_encodings = [
            VlaRowInput::Single(grid),
            VlaRowInput::Projection2 { grid: RowInputConversion { inv: 0.0, off: 0.0, radius: 1.0 }, low_gain },
            VlaRowInput::Projection2 { grid: RowInputConversion { inv: f32::NAN, off: 0.0, radius: 1.0 }, low_gain },
            VlaRowInput::Projection2 { grid: RowInputConversion { inv: 127.0, off: -128.0, radius: 1.0 }, low_gain },
            VlaRowInput::Projection2 { grid: RowInputConversion { inv: 127.0, off: 127.0, radius: 1.0 }, low_gain },
            VlaRowInput::Projection2 { grid: RowInputConversion { inv: 127.0, off: 0.0, radius: 0.9 }, low_gain },
            VlaRowInput::Projection2 { grid: RowInputConversion { inv: 127.0, off: 0.0, radius: 1.5 }, low_gain },
            VlaRowInput::Projection2 { grid: RowInputConversion { inv: 125.0, off: 2.0, radius: 1.0 }, low_gain },
            VlaRowInput::Projection2 { grid, low_gain: 0.0 },
            VlaRowInput::Projection2 { grid, low_gain: 0.001 },
        ];
        for bad in &bad_encodings {
            assert!(check_projection2_encoding(bad).is_err(), "accepted invalid encoding {bad:?}");
        }

        // Padded K (70 -> 128) and output padded past n (80 -> 80, or n = 64 <= 80).
        assert!(check_projection2_rows(&m, 8, 70, 80));
        assert!(check_projection2_rows(&m, 8, 70, 64));
        assert!(!check_projection2_rows(&m, 8, 70, 81));
        assert!(!check_projection2_rows(&m, 16, 70, 80));
        assert!(!check_projection2_rows(&m, 8, 129, 80));
        m.inputs[0].dtype = DType::F32;
        assert!(!check_projection2_rows(&m, 8, 70, 80));
        m.inputs[0].dtype = DType::I8;
        m.inputs[0].blocked = false;
        assert!(!check_projection2_rows(&m, 8, 70, 80));
        m.inputs[0].blocked = true;
        m.inputs[0].offset = 64;
        assert!(!check_projection2_rows(&m, 8, 70, 80));
    }

    /// A one-plane INT8 graph gets the codes that the FP32 graph makes on the card, so both give the same bytes.
    #[test]
    fn one_plane_int8_input_matches_fp32_input() {
        use dx_rt_test::{MockCard, SessionPlan as MockSessionPlan, Submission as MockSubmission};

        const ROWS: usize = 8;
        const COUNT: usize = 5;
        const K: usize = 80; // two blocks of 64 channels, the second one padded
        const N: usize = 16;

        let p = crate::TestPack::new("prefill-one-plane");
        let paths = [p.0.join("fp32.dxnn"), p.0.join("int8.dxnn")];
        crate::test_dxnn::write_dxnn(&paths[0], ROWS, K, N, b"w", 960);
        crate::test_dxnn::write_vla_row_dxnn(&paths[1], ROWS, K, N, "single", 127.0, 0.0, 0.0, b"w", 960);
        let encoding = dx_rt::inspect_vla_row(&paths[1], K).unwrap().1.expect("one-plane encoding");
        let VlaRowInput::Single(grid) = encoding else { panic!("expected one plane") };

        let weight = |o: usize, k: usize| (((o * K + k) * 37 + 11) % 29) as f32 * 0.05 - 0.7;
        let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        {
            let mut card = card.lock().unwrap();
            card.exec_inf_us = Some(10);
            card.eval = Some(Box::new(move |slot, input, output| {
                for r in 0..ROWS {
                    let code = |k: usize| match slot {
                        0 => {
                            let at = (r * K + k) * 4;
                            let v = f32::from_le_bytes(input[at..at + 4].try_into().unwrap());
                            crate::quant::device_input_q_on_grid(v, grid) as i8
                        }
                        _ => input[(k / 64 * ROWS + r) * 64 + k % 64] as i8,
                    };
                    assert!(r < COUNT || (0..K).all(|k| code(k) == 0), "padding row {r}");
                    assert!(slot == 0 || (K..128).all(|k| code(k) == 0), "padding channel in row {r}");
                    for o in 0..N {
                        let y: f32 = (0..K).map(|k| f32::from(code(k)) * weight(o, k)).sum();
                        output[(r * N + o) * 4..][..4].copy_from_slice(&y.to_le_bytes());
                    }
                }
            }));
        }
        let mut session = MockSessionPlan::open(&paths).unwrap().load(MockSubmission::Fast, 0).unwrap();
        let scales: Vec<f32> = (0..K + N).map(|i| 0.5 + 0.1 * (i % 7) as f32).collect();
        let x: Vec<f32> = (0..ROWS * K).map(|i| ((i * 31 % 101) as f32 - 50.0) * 0.037).collect();
        let (mut fp32, mut int8) = (vec![0.0f32; ROWS * N], vec![0.0f32; ROWS * N]);
        let (mut gain, mut band) = (vec![1.0f32; ROWS], Vec::new());
        let mut t = ProjectionTiming::default();
        let s = &mut session;
        let io = Rows { x: &x, xs: K, k: K, y: &mut fp32, ys: N, n: N };
        prefill_project(s, None, 0, None, None, None, &scales, &mut gain, io, COUNT, &mut t).unwrap();
        let io = Rows { x: &x, xs: K, k: K, y: &mut int8, ys: N, n: N };
        prefill_project_encoded(
            s, None, 1, None, None, None, &encoding, &mut band, &scales, &mut gain, io, COUNT, false, &mut t,
        )
        .unwrap();
        assert!(fp32[..COUNT * N].iter().any(|v| v.abs() > 1.0), "a reference of zeros proves nothing");
        assert_eq!(fp32, int8);
        assert_eq!(t.calls, 2);
        let before = t.pack;
        let io = Rows { x: &x, xs: K, k: K, y: &mut int8, ys: N, n: N };
        prefill_project_encoded(
            s, None, 1, None, None, None, &encoding, &mut band, &scales, &mut gain, io, COUNT, false, &mut t,
        )
        .unwrap();
        assert!(t.pack > before, "INT8 encoding and output scaling count as packing");

        let mut bad = x.clone();
        bad[3] = f32::INFINITY;
        let io = Rows { x: &bad, xs: K, k: K, y: &mut int8, ys: N, n: N };
        let err = prefill_project_encoded(
            s,
            None,
            1,
            Some("g"),
            None,
            None,
            &encoding,
            &mut band,
            &scales,
            &mut gain,
            io,
            COUNT,
            false,
            &mut t,
        );
        assert!(err.unwrap_err().to_string().contains("non-finite scaled input in graph g"));
    }

    #[test]
    fn projection2_submits_once_and_matches_two_run_fp32_on_same_weights() {
        use dx_rt_test::{MockCard, SessionPlan as MockSessionPlan, Submission as MockSubmission};

        const ROWS: usize = 8;
        const COUNT: usize = 5;
        const K: usize = 16;
        const XS: usize = 20;
        const N: usize = 16;
        const YS: usize = 20;
        const PADDED: usize = 64;

        let p = crate::TestPack::new("prefill-proj2-exec");
        let fp32_path = p.0.join("fp32.dxnn");
        let proj2_path = p.0.join("proj2.dxnn");
        crate::test_dxnn::write_dxnn(&fp32_path, ROWS, K, N, b"w", 960);
        crate::test_dxnn::write_projection2_dxnn(&proj2_path, ROWS, K, N, 127.0, 0.0, b"w", 960);

        let (_, enc_opt) = dx_rt::inspect_vla_row(&proj2_path, K).unwrap();
        let enc = enc_opt.expect("Projection2 encoding");
        let VlaRowInput::Projection2 { grid, low_gain } = enc else {
            panic!("expected Projection2");
        };
        assert_eq!(grid, RowInputConversion { inv: 127.0, off: 0.0, radius: 1.0 });

        let weights: Vec<f32> = (0..N * K).map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.05).collect();
        let in_s: Vec<f32> = (0..K).map(|c| 0.5 + 0.1 * (c % 5) as f32).collect();
        let out_s: Vec<f32> = (0..N).map(|o| 0.75 + 0.15 * (o % 4) as f32).collect();
        let mut scales = Vec::with_capacity(K + N);
        scales.extend_from_slice(&in_s);
        scales.extend_from_slice(&out_s);

        let (card, _guard) = MockCard::install(16 << 20, dx_uapi::FAST_V2_MAX_MAPPING);
        let w_eval = weights.clone();
        {
            let mut c = card.lock().unwrap();
            c.exec_inf_us = Some(10);
            c.eval = Some(Box::new(move |slot, inp, out| {
                let mut write_out = |row: usize, col: usize, val: f32| {
                    let at = (row * N + col) * 4;
                    out[at..at + 4].copy_from_slice(&val.to_le_bytes());
                };
                match slot {
                    0 => {
                        for r in 0..ROWS {
                            let mut qx = [0.0f32; K];
                            for (c_idx, dst) in qx.iter_mut().enumerate() {
                                let at = (r * K + c_idx) * 4;
                                let v = f32::from_le_bytes(inp[at..at + 4].try_into().unwrap());
                                let q = crate::quant::device_input_q_on_grid(v, grid);
                                *dst = (f32::from(q as i8) - grid.off) / grid.inv;
                            }
                            for o in 0..N {
                                let sum: f32 = (0..K).map(|c_idx| w_eval[o * K + c_idx] * qx[c_idx]).sum();
                                write_out(r, o, sum);
                            }
                        }
                    }
                    1 => {
                        // Verify padding channels (K..PADDED) and padding rows (COUNT..ROWS) hold zero.
                        for r in 0..ROWS {
                            for plane in 0..2 {
                                for c_idx in 0..PADDED {
                                    let idx = ((c_idx / 64) * (2 * ROWS) + plane * ROWS + r) * 64 + (c_idx % 64);
                                    if r >= COUNT || c_idx >= K {
                                        assert_eq!(inp[idx], 0, "non-zero pad at r={r} plane={plane} c={c_idx}");
                                    }
                                }
                            }
                        }
                        for r in 0..ROWS {
                            let mut x_hi = [0.0f32; K];
                            let mut x_lo = [0.0f32; K];
                            for c_idx in 0..K {
                                let hi_idx = ((c_idx / 64) * (2 * ROWS) + r) * 64 + (c_idx % 64);
                                let lo_idx = ((c_idx / 64) * (2 * ROWS) + ROWS + r) * 64 + (c_idx % 64);
                                x_hi[c_idx] = (f32::from(inp[hi_idx] as i8) - grid.off) / grid.inv;
                                x_lo[c_idx] = (f32::from(inp[lo_idx] as i8) - grid.off) / grid.inv;
                            }
                            for o in 0..N {
                                let hi_sum: f32 = (0..K).map(|c_idx| w_eval[o * K + c_idx] * x_hi[c_idx]).sum();
                                let lo_sum: f32 = (0..K).map(|c_idx| w_eval[o * K + c_idx] * x_lo[c_idx]).sum();
                                write_out(r, o, hi_sum + low_gain * lo_sum);
                            }
                        }
                    }
                    other => panic!("unexpected mock slot {other}"),
                }
            }));
        }

        let mut session =
            MockSessionPlan::open(&[&fp32_path, &proj2_path]).unwrap().load(MockSubmission::Fast, 0).unwrap();

        let run_fp32_two_plane = |session: &mut dx_rt_test::Session, x: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let mut y1 = vec![0.0f32; ROWS * YS];
            let mut gain = vec![0.0f32; ROWS];
            let mut t = Timing::default();
            prefill_project(
                session,
                None,
                0,
                None,
                None,
                None,
                &scales,
                &mut gain,
                Rows { x, xs: XS, k: K, y: &mut y1, ys: YS, n: N },
                COUNT,
                &mut t,
            )
            .unwrap();
            let mut e = vec![0.0f32; ROWS * K];
            for r in 0..COUNT {
                let row = &x[r * XS..r * XS + K];
                let g = scaled_absmax(row, &in_s);
                let inv = 1.0 / g;
                for ((d, &v), &s) in e[r * K..(r + 1) * K].iter_mut().zip(row).zip(&in_s) {
                    let u = (v * s) * inv * 127.0;
                    *d = (u - u.round_ties_even()) * (g / (127.0 * s));
                }
            }
            let mut ey = vec![0.0f32; ROWS * N];
            prefill_project(
                session,
                None,
                0,
                None,
                None,
                None,
                &scales,
                &mut gain,
                Rows { x: &e, xs: K, k: K, y: &mut ey, ys: N, n: N },
                COUNT,
                &mut t,
            )
            .unwrap();
            let mut y2 = y1.clone();
            for r in 0..COUNT {
                for o in 0..N {
                    y2[r * YS + o] += ey[r * N + o];
                }
            }
            (y1, y2)
        };

        // Case 1: inputs with active plane-2 residuals exact on both grids (+ one all-zero row).
        // Both paths have zero plane-2 quantization error and must match within FP32 rounding.
        let r_exact = 120.0 / 127.0 * low_gain; // < 0.5 / 127, exact on both plane-2 grids
        let mut x_exact = vec![99.0f32; ROWS * XS];
        for r in 0..COUNT {
            for c_idx in 0..K {
                let u = if r == COUNT - 1 {
                    0.0
                } else if c_idx == 0 {
                    1.0
                } else {
                    let base = (((r * 7 + c_idx * 3) % 19) as f32 - 9.0) / 127.0;
                    let sign = if (r + c_idx).is_multiple_of(2) { 1.0 } else { -1.0 };
                    base + sign * r_exact
                };
                x_exact[r * XS + c_idx] = (u * (1.0 + 0.25 * r as f32)) / in_s[c_idx];
            }
        }

        card.lock().unwrap().executed_slots.clear();
        let (y_fp32_p1, y_fp32_p2) = run_fp32_two_plane(&mut session, &x_exact);
        assert_eq!(card.lock().unwrap().executed_slots, vec![0, 0]);

        card.lock().unwrap().executed_slots.clear();
        let mut y_proj2 = vec![-7.0f32; ROWS * YS];
        let mut gain = vec![0.0f32; ROWS];
        let mut row_band = Vec::new();
        let mut t = Timing::default();
        prefill_project_encoded(
            &mut session,
            None,
            1,
            None,
            None,
            None,
            &enc,
            &mut row_band,
            &scales,
            &mut gain,
            Rows { x: &x_exact, xs: XS, k: K, y: &mut y_proj2, ys: YS, n: N },
            COUNT,
            false,
            &mut t,
        )
        .unwrap();
        assert_eq!(card.lock().unwrap().executed_slots, vec![1], "Projection2 must submit once per batch");

        let mut max_p1_err = 0.0f32;
        let mut max_p2_diff = 0.0f32;
        for r in 0..COUNT {
            for o in 0..N {
                let exact: f64 = (0..K)
                    .map(|c_idx| {
                        f64::from(weights[o * K + c_idx]) * f64::from(x_exact[r * XS + c_idx]) * f64::from(in_s[c_idx])
                    })
                    .sum::<f64>()
                    * f64::from(out_s[o]);
                let p1_err = (y_fp32_p1[r * YS + o] - exact as f32).abs();
                let p2_diff = (y_proj2[r * YS + o] - y_fp32_p2[r * YS + o]).abs();
                max_p1_err = max_p1_err.max(p1_err);
                max_p2_diff = max_p2_diff.max(p2_diff);
                if r == COUNT - 1 {
                    assert_eq!(y_proj2[r * YS + o], 0.0);
                }
            }
            // Stride padding past N must stay untouched.
            for o in N..YS {
                assert_eq!(y_proj2[r * YS + o], -7.0);
            }
        }
        assert!(max_p1_err > 1e-3, "expected plane-2 to be materially active, got max_p1_err={max_p1_err}");
        assert!(max_p2_diff < 1e-5, "Projection2 vs two-run FP32 diff {max_p2_diff} exceeded FP32 rounding");

        // Case 2: general inputs, add_to_y = true, and multi-threaded pool bit-exactness.
        let mut x_gen = vec![0.0f32; ROWS * XS];
        for r in 0..COUNT {
            for c_idx in 0..K {
                x_gen[r * XS + c_idx] = ((r * 31 + c_idx * 17 + 5) as f32 * 0.37).sin() * 2.5;
            }
        }
        let (_, y_gen_fp32_p2) = run_fp32_two_plane(&mut session, &x_gen);

        let base = vec![1.25f32; ROWS * YS];
        let mut y_add = base.clone();
        card.lock().unwrap().executed_slots.clear();
        prefill_project_encoded(
            &mut session,
            None,
            1,
            None,
            None,
            None,
            &enc,
            &mut row_band,
            &scales,
            &mut gain,
            Rows { x: &x_gen, xs: XS, k: K, y: &mut y_add, ys: YS, n: N },
            COUNT,
            true,
            &mut t,
        )
        .unwrap();
        assert_eq!(card.lock().unwrap().executed_slots, vec![1]);

        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut y_add_mt = base;
        prefill_project_encoded(
            &mut session,
            Some(&pool),
            1,
            None,
            None,
            None,
            &enc,
            &mut row_band,
            &scales,
            &mut gain,
            Rows { x: &x_gen, xs: XS, k: K, y: &mut y_add_mt, ys: YS, n: N },
            COUNT,
            true,
            &mut t,
        )
        .unwrap();
        assert_eq!(
            y_add.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y_add_mt.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        for r in 0..COUNT {
            for o in 0..N {
                let got = y_add[r * YS + o] - 1.25;
                let diff = (got - y_gen_fp32_p2[r * YS + o]).abs();
                assert!(
                    diff < 2e-4,
                    "row {r} out {o}: proj2={got}, fp32_p2={}, diff={diff}",
                    y_gen_fp32_p2[r * YS + o]
                );
            }
            for o in N..YS {
                assert_eq!(y_add[r * YS + o], 1.25);
            }
        }
    }

    #[test]
    fn sharded_prefill_packs_decode_gains_and_zeros_tail() {
        let x = [0.17, -0.63, 999.0, 6.13, 0.21, 999.0, 42.0, 42.0, 42.0];
        let scales = [1.31, 0.83];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        for (i, dynamic) in [true, false].into_iter().enumerate() {
            let mut gains = [f32::NAN; 3];
            let mut packed = [f32::NAN; 12];
            let pool = (i == 0).then_some(&pool);
            pack_sharded_rows(pool, (&x, 3), (&mut packed, 4), &scales, &mut gains, dynamic, 2);
            for r in 0..2 {
                let mut expected = [0.0; 4];
                let src = &x[r * 3..r * 3 + 2];
                let gain = if dynamic {
                    normalize(src, &scales, &mut expected[..2])
                } else {
                    scaled_input(&mut expected[..2], src, &scales);
                    1.0
                };
                assert_eq!(gains[r].to_bits(), gain.to_bits());
                let actual = std::array::from_fn::<_, 4, _>(|c| packed[r * 4 + c].to_bits());
                assert_eq!(actual, expected.map(f32::to_bits));
            }
            assert_eq!(&packed[8..], &[0.0; 4]);
            assert_eq!(gains[2], 1.0);
        }
    }

    #[test]
    fn sharded_prefill_reads_strided_rows_in_decode_order() {
        let model = |channels| Model { outputs: vec![tensor(4, 3, channels, 16)], ..Model::default() };
        let (a, b) = (model(1), model(3));
        let mut encoded = [f32::NAN; 32];
        encoded[1] = 0.19;
        encoded[5] = -0.27;
        encoded[17..20].copy_from_slice(&[0.41, 0.97, 42.0]);
        encoded[21..24].copy_from_slice(&[0.53, 0.69, 42.0]);
        let scale = [0.67, 1.21, 0.57];
        let gain = [0.79, 5.14, f32::NAN];
        let mut y = [17.0; 12];
        read_sharded_rows(
            None,
            &[&a, &b],
            bytemuck::cast_slice(&encoded),
            &[0, 64],
            &gain,
            &scale,
            (&mut y, 4, 3),
            2,
            |_, _| unreachable!(),
        )
        .unwrap();
        for (r, values) in [[0.19f32, 0.41, 0.97], [-0.27, 0.53, 0.69]].into_iter().enumerate() {
            let expected = std::array::from_fn::<_, 3, _>(|c| (values[c] * (scale[c] * gain[r])).to_bits());
            assert_eq!(y[r * 4..r * 4 + 3].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected);
            assert_eq!(y[r * 4 + 3], 17.0);
        }
        assert_eq!(&y[8..], &[17.0; 4]);

        let mut encoded = [f32::NAN; 48];
        for (shard, (first, second)) in [(1e20, 1e20), (-1e20, 0.125), (0.125, -1e20)].into_iter().enumerate() {
            encoded[16 * shard + 1] = first;
            encoded[16 * shard + 5] = second;
        }
        // Swapping the first two finite addends preserves their sum, so check the reads as well.
        let reads = std::sync::Mutex::new(Vec::new());
        read_sharded_rows(
            None,
            &[&a, &a, &a],
            bytemuck::cast_slice(&encoded),
            &[0, 64, 128],
            &gain,
            &[],
            (&mut y, 1, 1),
            2,
            |row, at| reads.lock().unwrap().push((row, at)),
        )
        .unwrap();
        assert_eq!(&y[..2], &[0.125, 0.0]);
        assert_eq!(reads.into_inner().unwrap(), [(0, 4), (0, 68), (0, 132), (1, 20), (1, 84), (1, 148)]);
    }

    #[test]
    fn fused_projection_handles_several_inputs() {
        const ROWS: usize = 4;
        const COUNT: usize = 3;
        const K: usize = 8;
        const HALF: usize = K / 2;
        const N: usize = 6;

        struct MultiInputMock {
            model: Model,
            weights: Vec<f32>,
        }

        impl PrefillSession for MultiInputMock {
            fn model(&self, graph: usize) -> Result<&Model> {
                assert_eq!(graph, 0);
                Ok(&self.model)
            }

            fn run_raw_with<R>(
                &mut self,
                graph: usize,
                fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
                read: impl FnOnce(&Model, &[u8]) -> Result<R>,
            ) -> Result<(Response, R)> {
                assert_eq!(graph, 0);
                let mut in_f = vec![0.0f32; self.model.input_bytes as usize / 4];
                fill(&self.model, bytemuck::cast_slice_mut::<f32, u8>(&mut in_f))?;
                let mut out_f = vec![0.0f32; ROWS * N];
                for r in 0..ROWS {
                    for o in 0..N {
                        let sum: f32 = (0..K)
                            .map(|c| {
                                let v = if c < HALF {
                                    in_f[r * HALF + c]
                                } else {
                                    in_f[ROWS * HALF + r * HALF + (c - HALF)]
                                };
                                self.weights[o * K + c] * v
                            })
                            .sum();
                        out_f[r * N + o] = sum;
                    }
                }
                let res = read(&self.model, bytemuck::cast_slice::<f32, u8>(&out_f))?;
                Ok((Response::default(), res))
            }

            fn group_of(&self, _first: usize) -> Option<usize> {
                None
            }

            fn run_group_with<R>(
                &mut self,
                _group: usize,
                _fill: impl FnOnce(&Model, &mut [u8]) -> Result<()>,
                _read: impl FnOnce(&[&Model], &[u8], &[usize]) -> Result<R>,
            ) -> Result<(u64, R)> {
                unreachable!()
            }

            fn last_exec(&self) -> Option<&ExecTiming> {
                None
            }
        }

        let half_bytes = (ROWS * HALF * 4) as u32;
        let out_bytes = (ROWS * N * 4) as u32;
        let mut session = MultiInputMock {
            model: Model {
                inputs: vec![tensor(0, ROWS, HALF, HALF * 4), tensor(half_bytes, ROWS, HALF, HALF * 4)],
                outputs: vec![tensor(0, ROWS, N, N * 4)],
                input_bytes: 2 * half_bytes,
                output_bytes: out_bytes,
                ..Model::default()
            },
            weights: (0..N * K).map(|i| (((i * 29 + 7) % 23) as f32 - 11.0) * 0.08).collect(),
        };

        let x: Vec<f32> = (0..ROWS * K).map(|i| ((i * 19 + 3) % 37) as f32 * 0.15 - 2.5).collect();
        let scales: Vec<f32> = (0..K + N).map(|i| 0.5 + 0.125 * (i % 6) as f32).collect();
        let nw: Vec<f32> = (0..K).map(|i| 0.6 + 0.2 * (i % 5) as f32).collect();
        let eps = 1e-5f32;

        // 1. Multi-input with rms_cfg = Some(...) must match separate RMSNorm + prefill_project.
        let mut x_norm = vec![0.0f32; ROWS * K];
        for r in 0..COUNT {
            rms(&x[r * K..(r + 1) * K], &nw, &mut x_norm[r * K..(r + 1) * K], eps);
        }
        let mut ref_rms = vec![-9.0f32; ROWS * N];
        let mut gain = vec![0.0f32; ROWS];
        let mut t = Timing::default();
        prefill_project(
            &mut session,
            None,
            0,
            None,
            None,
            None,
            &scales,
            &mut gain,
            Rows { x: &x_norm, xs: K, k: K, y: &mut ref_rms, ys: N, n: N },
            COUNT,
            &mut t,
        )
        .unwrap();

        let mut got_rms = vec![-9.0f32; ROWS * N];
        prefill_project_fused(
            &mut session,
            None,
            0,
            None,
            None,
            None,
            &scales,
            &mut gain,
            Rows { x: &x, xs: K, k: K, y: &mut got_rms, ys: N, n: N },
            COUNT,
            Some((&nw, eps, false)),
            false,
            &mut t,
        )
        .unwrap();
        for (i, (&a, &b)) in ref_rms.iter().zip(&got_rms).enumerate() {
            assert!((a - b).abs() <= 1e-5, "multi-input rms mismatch at {i}: got {b}, expected {a}");
        }

        // 2. Multi-input with add_to_y = true must accumulate into non-zero y rather than overwrite.
        let mut proj = vec![0.0f32; ROWS * N];
        prefill_project(
            &mut session,
            None,
            0,
            None,
            None,
            None,
            &scales,
            &mut gain,
            Rows { x: &x, xs: K, k: K, y: &mut proj, ys: N, n: N },
            COUNT,
            &mut t,
        )
        .unwrap();
        let base: Vec<f32> = (0..ROWS * N).map(|i| 3.5 + 0.25 * i as f32).collect();
        let mut ref_add = base.clone();
        for i in 0..COUNT * N {
            ref_add[i] += proj[i];
        }
        let mut got_add = base;
        prefill_project_fused(
            &mut session,
            None,
            0,
            None,
            None,
            None,
            &scales,
            &mut gain,
            Rows { x: &x, xs: K, k: K, y: &mut got_add, ys: N, n: N },
            COUNT,
            None,
            true,
            &mut t,
        )
        .unwrap();
        for (i, (&a, &b)) in ref_add.iter().zip(&got_add).enumerate() {
            assert!((a - b).abs() <= 1e-5, "multi-input add_to_y mismatch at {i}: got {b}, expected {a}");
        }
    }
}
