// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Token-major helpers for batched prefill, shared by the decoders.

use crate::kernels::{rms, rms_fast, scaled_absmax};
use crate::{Error, Result, Timing, ms};
use dx_profiler::Profiler;
use dx_rt::{DType, Model, Session};
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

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

/// Run one dense prefill projection over `count` rows of `io` (graph rows = `gain.len()`).
/// `scales` holds the `k` input scales followed by the `n` output scales. Each row is scaled by
/// its own gain `max |x * s|` on the way in and multiplied back on the way out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_project(
    session: &mut Session,
    pool: Option<&rayon::ThreadPool>,
    graph: usize,
    graph_name: Option<&str>,
    profiler: Option<&Profiler>,
    token_pos: Option<u32>,
    scales: &[f32],
    gain: &mut [f32],
    io: Rows<'_>,
    count: usize,
    time: &mut Timing,
) -> Result<()> {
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
    let unit_out = out_s.iter().all(|&s| s == 1.0);
    let bad = || Error::runtime(format!("unexpected prefill I/O in graph {graph}"));
    let m = session.model(graph)?;
    if !check_rows(m, rows, k, n) {
        return Err(bad());
    }
    let mut order: Vec<usize> = (0..m.inputs.len()).collect();
    order.sort_by_key(|&i| m.inputs[i].offset);
    let gain = &*gain;
    let start = Instant::now();
    let (r, ()) = session.run_raw_with(
        graph,
        |m, buf| {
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
            Ok(())
        },
        |m, buf| {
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
pub(crate) fn prefill_project_fused(
    session: &mut Session,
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
    // Fallback for multi-input (K > 4096): not used with rms_cfg or add_to_y on dense LFM2.5.
    debug_assert!(rms_cfg.is_none() && !add_to_y);
    prefill_project(
        session,
        pool,
        graph,
        graph_name,
        profiler,
        token_pos,
        scales,
        gain,
        Rows { x, xs, k, y, ys, n },
        count,
        time,
    )
}

/// Fused prefill FFN with on-the-fly RMSNorm `(norm_w, eps, fast)` from `x` directly into DMA input
/// (`dst = rms(x, norm_w) * in_s`) and direct residual accumulation into `y` (`y += out`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_fused_ffn_rms(
    session: &mut Session,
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
}
