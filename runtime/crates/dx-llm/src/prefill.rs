// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Token-major helpers for batched prefill, shared by the decoders.

use crate::kernels::scaled_absmax;
use crate::{Error, Result, Timing, ms};
use dx_profiler::Profiler;
use dx_rt::{DType, Model, Session};
use rayon::prelude::*;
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
pub(crate) fn project(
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
    let (in_s, out_s) = scales[..k + n].split_at(k);
    for (r, g) in gain[..count].iter_mut().enumerate() {
        *g = scaled_absmax(&x[r * xs..r * xs + k], in_s);
    }
    let bad = || Error::runtime(format!("unexpected prefill I/O in graph {graph}"));
    let m = session.model(graph)?;
    if !check_rows(m, rows, k, n) {
        return Err(bad());
    }
    let mut order: Vec<usize> = (0..m.inputs.len()).collect();
    order.sort_by_key(|&i| m.inputs[i].offset);
    let gain = &*gain;
    let prof_start = profiler.map(Profiler::now_us);
    let start = Instant::now();
    let (r, ()) = session.run_raw_with(
        graph,
        |m, buf| {
            let mut begin = 0;
            for &i in &order {
                let t = &m.inputs[i];
                let (offset, stride) = (t.offset as usize, t.stride);
                let end = begin + t.channels;
                let region = buf.get_mut(offset..offset + rows * stride).ok_or_else(bad)?;
                for (row, chunk) in region.chunks_exact_mut(stride).enumerate() {
                    let dst: &mut [f32] = bytemuck::try_cast_slice_mut(chunk).map_err(|_| bad())?;
                    if row >= count {
                        dst.fill(0.0);
                        continue;
                    }
                    let inv = 1.0 / gain[row];
                    let src = &x[row * xs + begin..row * xs + end];
                    for ((d, &v), &s) in dst.iter_mut().zip(src).zip(&in_s[begin..end]) {
                        *d = (v * s) * inv;
                    }
                    dst[t.channels..].fill(0.0);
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
                for ((d, &v), &s) in dst[..n].iter_mut().zip(src).zip(out_s) {
                    *d = v * (s * g);
                }
                Ok(())
            })
        },
    )?;
    let wall_ms = ms(start);
    let fw_us = f64::from(r.inf_time);
    time.runtime += wall_ms;
    time.device += fw_us / 1000.0;
    if let (Some(p), Some(s_us)) = (profiler, prof_start) {
        let name = graph_name.unwrap_or("prefill_graph");
        p.record_npu_call(name, s_us, wall_ms * 1000.0, fw_us, false, 1, token_pos);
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
