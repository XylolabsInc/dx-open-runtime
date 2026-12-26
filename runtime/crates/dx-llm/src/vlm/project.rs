// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Row-major prompt projections and the optional 128-row pack.

use super::prefill::{for_rows, prefault};
use super::{Dims, Graph, Projector, absmax, number, read_floats, select_outliers};
use crate::kernels::{bf16, scaled_absmax};
use crate::quant::{TwoPlane, device_input_block, device_input_q, fill_blocks};
use crate::{Error, Result, Timing, ms};
use dx_rt::{DType, Model, Session};
use rayon::ThreadPool;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

pub(super) const ROWS: usize = 128;
pub(super) const DMA_BUDGET: usize = 20_000_000 - 1;

pub(super) struct Pack {
    pub graphs: Range<usize>,
    grids: HashMap<usize, TwoPlane>,
}

impl Pack {
    pub fn load(p: &mut Projector, dir: &Path) -> Result<Option<Self>> {
        let path = dir.join("prefill128.txt");
        if !path.exists() {
            return Ok(None);
        }
        let dims = Dims::open(&dir.join("dims.txt"))?;
        let (input_name, output_name) = match dims.text("kind")?.as_str() {
            "qwen3" => ("qkv", "o"),
            "qwen35" => ("in", "out"),
            _ => return Ok(None),
        };
        let text = std::fs::read_to_string(&path).map_err(|e| Error::system("read prefill128.txt", &e))?;
        let (layers, width) = (dims.usize("layers")?, dims.usize("width")?);
        let mut expected = HashMap::new();
        for l in 0..layers {
            for op in [input_name, output_name] {
                let name = format!("l{l:02}_{op}");
                let g = &p.graphs[p.id(&name)?];
                expected.insert(format!("{name}_p{ROWS}"), (g.input, g.output, false));
            }
            expected.insert(format!("l{l:02}_ffn_p{ROWS}"), (width, width, true));
        }
        let first = p.graphs.len();
        let (mut grids, mut so) = (HashMap::new(), p.scales.len());
        for line in text.lines() {
            let mut fields = line.split('#').next().unwrap_or_default().split_whitespace();
            let Some(name) = fields.next() else { continue };
            let bad = || Error::runtime(format!("invalid prefill128.txt record for {name}"));
            let (input, output, fused) = expected.remove(name).ok_or_else(bad)?;
            if p.has(name)
                || fields.next().and_then(|s| s.parse().ok()) != Some(input)
                || fields.next().and_then(|s| s.parse().ok()) != Some(output)
            {
                return Err(bad());
            }
            if fused {
                let inv_x: f32 = number(fields.next().ok_or_else(bad)?, "prefill FFN inverse step")?;
                let low_scale: f32 = number(fields.next().ok_or_else(bad)?, "prefill FFN low-plane scale")?;
                // The first product requires two FP24 operands for exact rounding.
                if !inv_x.is_finite()
                    || inv_x <= 0.0
                    || inv_x.to_bits() & 0xff != 0
                    || !low_scale.is_finite()
                    || low_scale <= 0.0
                {
                    return Err(bad());
                }
                grids.insert(p.graphs.len(), TwoPlane { inv_x, low_scale });
            }
            if fields.next().is_some() {
                return Err(bad());
            }
            p.index.insert(name.to_owned(), p.graphs.len());
            p.graphs.push(Graph {
                name: name.to_owned(),
                input,
                output,
                padded: output,
                head: false,
                seq: ROWS,
                fused,
                skip: false,
                raw: false,
            });
            p.scale_off.push(so);
            so += input + if fused { 0 } else { output };
        }
        if !expected.is_empty() || first == p.graphs.len() {
            return Err(Error::runtime("prefill128.txt must list the input, output and fused FFN of every layer"));
        }
        p.scales.extend(read_floats(&dir.join("scales_prefill128.f32"))?);
        if p.scales.len() != so {
            return Err(Error::runtime("scales_prefill128.f32 size mismatch"));
        }
        Ok(Some(Self { graphs: first..p.graphs.len(), grids }))
    }

    pub fn grid(&self, g: usize) -> Option<TwoPlane> {
        self.grids.get(&g).copied()
    }
}

#[derive(Clone, Copy)]
pub(super) enum Input {
    Float,
    Fixed,
    TwoPlane(TwoPlane),
}

/// The packed rows are channel-last for FP32 and blocked for INT8. The old FP32
/// projector takes channel-first logical data, so only bypass it when its
/// transpose would produce precisely these encoded rows.
pub(super) fn row_layout(graph: &Graph, m: &Model, pack: Option<&Pack>, g: usize) -> Option<Input> {
    let ([i], [o]) = (m.inputs.as_slice(), m.outputs.as_slice()) else { return None };
    let seq = graph.seq;
    let is_new = pack.is_some_and(|p| p.graphs.contains(&g));
    if seq <= 1
        || i.batch != 1
        || i.channels != graph.input
        || o.dtype != DType::F32
        || o.batch != 1
        || o.rows != seq
        || !(graph.output..=graph.output + 128).contains(&o.channels)
        || if is_new { o.offset != 0 } else { !o.transpose }
    {
        return None;
    }
    match (i.dtype, pack.and_then(|p| p.grid(g))) {
        (DType::F32, None) if i.rows == seq && (is_new || i.transpose) => Some(Input::Float),
        (DType::I8, None) if i.rows == seq && i.blocked => Some(Input::Fixed),
        (DType::I8, Some(grid)) if i.rows == 2 * seq && i.blocked => Some(Input::TwoPlane(grid)),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct RowScratch {
    scaled: Vec<f32>,
    gain: Vec<f32>,
    order: Vec<usize>,
}

impl RowScratch {
    pub fn new(proj: &Projector) -> Self {
        let (mut scaled, mut order, mut rows) = (0, 0, 0);
        for (g, layout) in proj.row_io.iter().enumerate() {
            if matches!(layout, Some(Input::Float | Input::Fixed)) {
                let graph = &proj.graphs[g];
                if graph.fused && matches!(layout, Some(Input::Float)) {
                    continue;
                }
                if proj.outlier_k[g] != 0 || matches!(layout, Some(Input::Fixed)) {
                    scaled = scaled.max(graph.seq * graph.input);
                }
                rows = rows.max(graph.seq);
                if proj.outlier_k[g] != 0 {
                    order = order.max(graph.seq * graph.input);
                }
            }
        }
        Self { scaled: prefault(scaled, 0.0), gain: prefault(rows, 0.0), order: prefault(order.max(rows), 0) }
    }
}

#[allow(clippy::too_many_arguments)]
fn normalize(
    x: &[f32],
    scale: &[f32],
    scaled: &mut [f32],
    gain: &mut [f32],
    order: &mut [usize],
    k: usize,
    shift: f32,
    pool: Option<&ThreadPool>,
) {
    let w = scale.len();
    let order_width = if k == 0 { 1 } else { w };
    let a = 1.0 / (1.0 + shift);
    let b = shift * a;
    let prepare = |r: usize, dst: &mut [f32], gain: &mut f32, order: &mut [usize]| {
        let src = &x[r * w..(r + 1) * w];
        if k > 0 {
            for ((d, &v), &s) in dst.iter_mut().zip(src).zip(scale) {
                *d = v * s;
            }
            select_outliers(order, dst, k);
            *gain = absmax(dst);
            let inv = 1.0 / *gain;
            for d in dst {
                *d = (*d * inv).mul_add(a, b);
            }
        } else {
            *gain = scaled_absmax(src, scale);
            let inv = 1.0 / *gain;
            for ((d, &v), &s) in dst.iter_mut().zip(src).zip(scale) {
                *d = ((v * s) * inv).mul_add(a, b);
            }
        }
    };
    match pool.filter(|_| x.len() >= 8192) {
        Some(pool) => pool.install(|| {
            scaled
                .par_chunks_exact_mut(w)
                .zip(gain.par_iter_mut())
                .zip(order.par_chunks_exact_mut(order_width))
                .enumerate()
                .for_each(|(r, ((dst, gain), order))| prepare(r, dst, gain, order));
        }),
        None => {
            scaled
                .chunks_exact_mut(w)
                .zip(gain)
                .zip(order.chunks_exact_mut(order_width))
                .enumerate()
                .for_each(|(r, ((dst, gain), order))| prepare(r, dst, gain, order));
        }
    }
}

/// Write normalized FP32 rows directly into the transfer buffer. Inactive
/// rows and stride padding must match the standard tensor packer.
fn pack_normalized_float(
    m: &Model,
    dst: &mut [u8],
    x: &[f32],
    scale: &[f32],
    gains: &[f32],
    shift: f32,
    pool: Option<&ThreadPool>,
) -> Result<()> {
    let t = &m.inputs[0];
    let bytes = &mut dst[t.offset as usize..(t.offset + t.bytes) as usize];
    let rows: &mut [f32] =
        bytemuck::try_cast_slice_mut(bytes).map_err(|_| Error::runtime("misaligned FP32 prefill input"))?;
    let (width, stride) = (t.channels, t.stride / 4);
    let (active, tail) = rows.split_at_mut(gains.len() * stride);
    tail.fill(0.0);
    let a = 1.0 / (1.0 + shift);
    let b = shift * a;
    for_rows(pool.filter(|_| x.len() >= 8192), active, stride, |r, row| {
        let inv = 1.0 / gains[r];
        let src = &x[r * width..(r + 1) * width];
        for ((d, &v), &s) in row[..width].iter_mut().zip(src).zip(scale) {
            *d = ((v * s) * inv).mul_add(a, b);
        }
        row[width..].fill(0.0);
    });
    Ok(())
}

fn pack_rows(
    m: &Model,
    dst: &mut [u8],
    input: Input,
    x: &[f32],
    scale: &[f32],
    n: usize,
    pool: Option<&ThreadPool>,
) -> Result<()> {
    let t = &m.inputs[0];
    let dst = &mut dst[t.offset as usize..(t.offset + t.bytes) as usize];
    let w = t.channels;
    match input {
        Input::Float => {
            let dst: &mut [f32] =
                bytemuck::try_cast_slice_mut(dst).map_err(|_| Error::runtime("misaligned FP32 prefill input"))?;
            for (r, row) in dst.chunks_exact_mut(t.stride / 4).enumerate() {
                if r < n {
                    row[..w].copy_from_slice(&x[r * w..(r + 1) * w]);
                    row[w..].fill(0.0);
                } else {
                    row.fill(0.0);
                }
            }
        }
        Input::Fixed => {
            let pad = device_input_q(0.0);
            fill_blocks(pool, dst, 64 * t.rows, |c, block| {
                let c = c * 64;
                for (r, row) in block.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                    if r < n {
                        let at = r * w + c;
                        device_input_block(x[at..at + 64].try_into().unwrap(), row);
                    } else {
                        row.fill(pad);
                    }
                }
            });
        }
        Input::TwoPlane(grid) => {
            let rows = t.rows / 2;
            fill_blocks(pool, dst, 64 * t.rows, |c, block| {
                let c = c * 64;
                let s = scale[c..c + 64].try_into().unwrap();
                let (hi, lo) = block.split_at_mut(rows * 64);
                for (r, (h, l)) in hi.as_chunks_mut::<64>().0.iter_mut().zip(lo.as_chunks_mut::<64>().0).enumerate() {
                    if r < n {
                        let at = r * w + c;
                        grid.encode_block(x[at..at + 64].try_into().unwrap(), s, h, l);
                    } else {
                        h.fill(0);
                        l.fill(0);
                    }
                }
            });
        }
    }
    Ok(())
}

fn output_rows<'a>(m: &Model, data: &'a [u8]) -> Result<(&'a [f32], usize)> {
    let out = &m.outputs[0];
    let floats = bytemuck::try_cast_slice(&data[out.offset as usize..(out.offset + out.bytes) as usize])
        .map_err(|_| Error::runtime("misaligned FP32 prefill output"))?;
    Ok((floats, out.stride / 4))
}

pub(super) fn probe_offsets(
    session: &mut Session,
    sg: usize,
    graph: &Graph,
    layout: Input,
    v: f32,
) -> Result<Vec<f32>> {
    let x = vec![v; graph.input * graph.seq];
    let (_, offsets) = session.run_raw_with(
        sg,
        |m, dst| pack_rows(m, dst, layout, &x, &[], graph.seq, None),
        |m, data| Ok(output_rows(m, data)?.0[..graph.padded].to_vec()),
    )?;
    Ok(offsets)
}

impl Projector {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_qwen_batch(
        &mut self,
        g: usize,
        x: &[f32],
        n: usize,
        y: &mut [f32],
        pool: Option<&ThreadPool>,
        time: &mut Timing,
    ) -> Result<()> {
        let Some(layout) = self.row_io.get(g).copied().flatten() else {
            return self.run_legacy_batch(g, x, n, y, time);
        };
        let graph = &self.graphs[g];
        let (iw, ow) = (graph.input, graph.output);
        if n == 0 || n > graph.seq || x.len() != n * iw || y.len() != n * ow {
            return Err(Error::runtime(format!("prefill projection shape {}", graph.name)));
        }
        let sg = self.sid[g].ok_or_else(|| Error::runtime(format!("graph left out of the session: {}", graph.name)))?;
        let offset = self.scale_off[g];
        let is_fused = graph.fused;
        let (in_s, out_s): (&[f32], &[f32]) = if is_fused && matches!(layout, Input::Float) {
            (&[], &[])
        } else {
            self.scales[offset..offset + iw + if is_fused { 0 } else { ow }].split_at(iw)
        };
        let shift = self.shift.get(g).copied().unwrap_or(0.0);
        let zero = self.zero.get(g).map(Vec::as_slice).unwrap_or_default();
        let k = self.outlier_k[g];
        let gain = &mut self.row_scratch.gain[..if is_fused { 0 } else { n }];
        let order = &mut self.row_scratch.order[..if is_fused {
            0
        } else if k == 0 {
            n
        } else {
            n * iw
        }];
        let direct = !is_fused && k == 0 && matches!(layout, Input::Float);
        let input = if is_fused {
            x
        } else if direct {
            for_rows(pool.filter(|_| x.len() >= 8192), gain, 1, |r, g| {
                g[0] = scaled_absmax(&x[r * iw..(r + 1) * iw], in_s);
            });
            x
        } else {
            let scaled = &mut self.row_scratch.scaled[..x.len()];
            normalize(x, in_s, scaled, gain, order, k, shift, pool);
            scaled
        };
        let weights = self.outlier_wt[g].and_then(|at| self.outlier_map.as_ref().map(|m| &m.all()[at..]));
        let start = Instant::now();
        let fill = |m: &Model, dst: &mut [u8]| {
            if direct {
                pack_normalized_float(m, dst, input, in_s, gain, shift, pool)
            } else {
                pack_rows(m, dst, layout, input, in_s, n, pool)
            }
        };
        let read = |m: &Model, data: &[u8]| {
            let (data, stride) = output_rows(m, data)?;
            let rescale = |r: usize, row: &mut [f32]| {
                let src = &data[r * stride..r * stride + ow];
                if is_fused {
                    row.copy_from_slice(src);
                } else {
                    super::rescale_output(src, zero, out_s, 1.0 + shift, gain[r], row);
                    if let Some(w) = weights.filter(|_| k > 0) {
                        for &c in &order[r * iw..r * iw + k] {
                            let v = x[r * iw + c];
                            for (d, &w) in row.iter_mut().zip(&w[c * ow..(c + 1) * ow]) {
                                *d = v.mul_add(bf16(w), *d);
                            }
                        }
                    }
                }
            };
            for_rows(pool.filter(|_| n * ow >= 16_384), y, ow, rescale);
            Ok(())
        };
        #[cfg(test)]
        if let Some(device) = &mut self.mock {
            return device.run(sg, n, fill, read);
        }
        if let Some(&(sg_first, shard_count)) = self.ffn_shards.get(&g) {
            let session = self.session.as_mut().expect("device projector");
            self.ffn_low.resize(y.len(), 0.0);
            let mut planes = super::ffn_shards::DownPlanes { width: ow, high: y, low: &mut self.ffn_low };
            let us = if let Some(group_id) = session.group_of(sg_first) {
                session.run_group_with(group_id, fill, |m, data, offsets| planes.group(m, data, offsets))?.0
            } else {
                let mut total_us = 0u64;
                for s in 0..shard_count {
                    let (r, ()) = session.run_raw_with(sg_first + s, fill, |m, data| planes.add(m, data, s == 0))?;
                    total_us += u64::from(r.inf_time);
                }
                total_us
            };
            planes.finish();
            time.runtime += ms(start);
            time.device += us as f64 / 1000.0;
            return Ok(());
        }
        let session = self.session.as_mut().expect("device projector");
        let (r, ()) = session.run_raw_with(sg, fill, read)?;
        time.runtime += ms(start);
        time.device += f64::from(r.inf_time) / 1000.0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dx_rt::Tensor;

    #[test]
    fn rescaled_rows_equal_the_formula_with_and_without_zero_points() {
        let n = 37;
        let mut raw: Vec<f32> = (0..n).map(|j| ((j * 37 % 181) as f32 - 90.0) / 90.0).collect();
        raw[..5].copy_from_slice(&[-0.0, 0.0, f32::INFINITY, f32::MIN_POSITIVE, 1e30]);
        let scale: Vec<f32> = (0..n).map(|j| 0.125 + (j % 8) as f32 * 0.25).collect();
        let zeros: Vec<f32> = (0..n).map(|j| (j % 5) as f32 * 0.01 - 0.02).collect();
        for zero in [&[][..], &zeros[..n - 9], &zeros[..]] {
            for shift in [0.0f32, 0.03] {
                let (mul, gain, mut got) = (1.0 + shift, 1.7f32, vec![0.0; n]);
                super::super::rescale_output(&raw, zero, &scale, mul, gain, &mut got);
                for c in 0..n {
                    let want = (mul * (raw[c] - zero.get(c).copied().unwrap_or(0.0))) * (scale[c] * gain);
                    assert_eq!(
                        got[c].to_bits(),
                        want.to_bits(),
                        "value {c}, {} zero points, shift {shift}",
                        zero.len()
                    );
                }
            }
        }
    }

    #[test]
    fn direct_fp32_rows_equal_legacy_transpose_and_padding() {
        let (w, n, seq) = (517usize, 17, 32);
        let stride = w.div_ceil(16) * 64;
        let m = Model {
            inputs: vec![Tensor {
                name: "x".into(),
                shape: vec![1, w as u32, 1, seq as u32],
                offset: 64,
                bytes: (seq * stride) as u32,
                batch: 1,
                rows: seq,
                channels: w,
                stride,
                dtype: DType::F32,
                transpose: true,
                blocked: false,
            }],
            ..Model::default()
        };
        let pool = crate::pool(4).unwrap();
        let mut x: Vec<f32> = (0..n * w).map(|j| ((j * 37 % 181) as f32 - 90.0) / 90.0).collect();
        x[..w].fill(-0.0);
        let s: Vec<f32> = (0..w).map(|j| 0.125 + (j % 8) as f32 * 0.25).collect();
        for (k, shift) in [(0, 0.0), (0, 0.03), (13, 0.0), (7, 0.1)] {
            let mut legacy = vec![0.0; seq * w];
            let mut scaled = vec![0.0; n * w];
            let (mut gain, mut order) = (vec![0.0; n], vec![0; n * w]);
            let mut old_order = Vec::new();
            let a = 1.0 / (1.0 + shift);
            for r in 0..n {
                let mut row: Vec<_> = x[r * w..(r + 1) * w].iter().zip(&s).map(|(&v, &s)| v * s).collect();
                if k > 0 {
                    super::super::split_outliers(&mut old_order, &mut row, k);
                }
                let inv = 1.0 / absmax(&row);
                for (c, &v) in row.iter().enumerate() {
                    legacy[c * seq + r] = (v * inv).mul_add(a, shift * a);
                }
            }
            normalize(&x, &s, &mut scaled, &mut gain, &mut order, k, shift, pool.as_ref());
            let mut expected = vec![0xa5a5_a5a5u32; (64 + seq * stride) / 4];
            let mut packed = expected.clone();
            m.inputs[0].pack_f32(&legacy, bytemuck::cast_slice_mut(&mut expected)).unwrap();
            pack_rows(&m, bytemuck::cast_slice_mut(&mut packed), Input::Float, &scaled, &s, n, pool.as_ref()).unwrap();
            assert_eq!(expected, packed, "k={k} shift={shift}");
            if k == 0 {
                packed[16..].fill(0xdead_beef);
                pack_normalized_float(&m, bytemuck::cast_slice_mut(&mut packed), &x, &s, &gain, shift, pool.as_ref())
                    .unwrap();
                assert_eq!(expected, packed);
            }
        }
    }

    #[test]
    fn two_plane_rows_keep_block_plane_and_token_order() {
        let (w, seq, n) = (128, 128, 113);
        let m = Model {
            inputs: vec![Tensor {
                name: "x".into(),
                shape: vec![1, w as u32, 2, seq as u32],
                offset: 64,
                bytes: (2 * seq * w) as u32,
                batch: 1,
                rows: 2 * seq,
                channels: w,
                stride: w,
                dtype: DType::I8,
                transpose: true,
                blocked: true,
            }],
            ..Model::default()
        };
        let grid = TwoPlane { inv_x: 32.0, low_scale: 256.0 };
        let x: Vec<_> = (0..n * w).map(|j| ((j * 193 % 1009) as f32 - 502.0) / 502.0).collect();
        let s = vec![1.0; w];
        let mut packed = vec![0xa5; 64 + 2 * seq * w];
        let pool = crate::pool(3).unwrap();
        pack_rows(&m, &mut packed, Input::TwoPlane(grid), &x, &s, n, pool.as_ref()).unwrap();
        assert_eq!(&packed[..64], &[0xa5; 64]);
        let t = &m.inputs[0];
        for r in 0..seq {
            for c in 0..w {
                let (mut hi, mut lo) = ([0; 64], [0; 64]);
                if r < n {
                    grid.encode_block(&[x[r * w + c]; 64], &[1.0; 64], &mut hi, &mut lo);
                }
                assert_eq!(packed[64 + t.blocked_index(r, c)], hi[0]);
                assert_eq!(packed[64 + t.blocked_index(seq + r, c)], lo[0]);
            }
        }
    }
}
