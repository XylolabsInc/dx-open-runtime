// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! The same causal ring serves host prefill, host decode and single-token ShortConv graphs.

use crate::{Error, Result, Timing, ms, scaled_input};
use dx_profiler::Profiler;
use dx_rt::Session;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// One fused multi-layer LFM super-graph (`dxcc lfm-chain`) parsed from `chains.txt`.
/// Format per non-empty non-comment line: `<file> <attn_layer|-> <c0,c1,...|-> <next_rows>`.
#[derive(Debug, Clone)]
pub(crate) struct ChainSpec {
    pub path: PathBuf,
    pub attn_layer: Option<usize>,
    pub conv_layers: Vec<usize>,
    pub next_rows: usize,
}

pub(crate) fn load_chains(dir: &Path) -> Result<Vec<ChainSpec>> {
    let manifest = dir.join("chains.txt");
    let text = std::fs::read_to_string(&manifest)
        .map_err(|e| Error::runtime(format!("reading {}: {e}", manifest.display())))?;
    let mut out = Vec::new();
    for (ln, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() != 4 {
            return Err(Error::runtime(format!("bad chains.txt line {}", ln + 1)));
        }
        let attn_layer = if cols[1] == "-" || cols[1] == "-1" {
            None
        } else {
            Some(cols[1].parse::<usize>().map_err(|_| Error::runtime(format!("bad attn layer on line {}", ln + 1)))?)
        };
        let conv_layers = if cols[2] == "-" {
            Vec::new()
        } else {
            cols[2]
                .split(',')
                .map(|s| s.parse::<usize>().map_err(|_| Error::runtime(format!("bad conv layer on line {}", ln + 1))))
                .collect::<Result<Vec<_>>>()?
        };
        let next_rows =
            cols[3].parse::<usize>().map_err(|_| Error::runtime(format!("bad next_rows on line {}", ln + 1)))?;
        out.push(ChainSpec { path: dir.join(cols[0]), attn_layer, conv_layers, next_rows });
    }
    if out.is_empty() {
        return Err(Error::runtime("chains.txt has no entries"));
    }
    Ok(out)
}

#[derive(Debug)]
pub(crate) struct ShortConv {
    width: usize,
    history: Vec<f32>,
    kernel_t: Vec<f32>,
}

/// The DMA input reads past rows while the output writes the disjoint current row.
pub(crate) struct Past<'a> {
    before: &'a [f32],
    after: &'a [f32],
    taps: &'a [f32],
    missing: usize,
}

impl Past<'_> {
    pub(crate) fn sum(&self, dst: &mut [f32]) {
        let w = dst.len();
        dst.fill(0.0);
        // After the current slot comes the oldest row. Skip stale rows on a new prompt.
        let rows = self.after.chunks_exact(w).chain(self.before.chunks_exact(w));
        for (row, tap) in rows.zip(self.taps.chunks_exact(w)).skip(self.missing) {
            for ((s, &x), &k) in dst.iter_mut().zip(row).zip(tap) {
                *s += x * k;
            }
        }
    }

    /// Copy the 3 past rows (oldest to newest) into `dst` (`3 * w` floats), zero-filling
    /// missing positions at the start of a sequence.
    pub(crate) fn copy_taps(&self, dst: &mut [f32]) {
        let w = dst.len() / 3;
        let rows = self.after.chunks_exact(w).chain(self.before.chunks_exact(w));
        for (i, row) in rows.enumerate() {
            let out = &mut dst[i * w..(i + 1) * w];
            if i < self.missing {
                out.fill(0.0);
            } else {
                out.copy_from_slice(row);
            }
        }
    }
}

impl ShortConv {
    /// Build a causal ShortConv state from raw channel-major filter weights
    /// (`short_conv.f32` order: `channel * filter + tap`), transposing once to tap-major
    /// (`tap * width + channel`) for contiguous per-tap inner loops.
    pub(crate) fn new(kernel: &[f32], width: usize, filter: usize) -> Self {
        let kernel_t = (0..width * filter).map(|i| kernel[i % width * filter + i / width]).collect();
        Self { width, history: vec![0.0; width * filter], kernel_t }
    }

    pub(crate) fn step(&mut self, position: usize) -> (Past<'_>, &mut [f32]) {
        let w = self.width;
        let filter = self.history.len() / w;
        let (before, rest) = self.history.split_at_mut(position % filter * w);
        let (slot, after) = rest.split_at_mut(w);
        let missing = (filter - 1).saturating_sub(position);
        (Past { before, after, taps: &self.kernel_t, missing }, slot)
    }

    /// Accumulate pre-summed causal history (`s_past`) for `position` without mutating state.
    pub(crate) fn sum_past(&self, position: usize, dst: &mut [f32]) {
        let w = self.width;
        let filter = self.history.len() / w;
        let cur = position % filter * w;
        let before = &self.history[..cur];
        let after = &self.history[cur + w..];
        let missing = (filter - 1).saturating_sub(position);
        Past { before, after, taps: &self.kernel_t, missing }.sum(dst);
    }

    /// Store current `B * X` into the causal ring slot for `position`.
    pub(crate) fn push_slot(&mut self, position: usize, bx: &[f32]) {
        let w = self.width;
        let filter = self.history.len() / w;
        let cur = position % filter * w;
        self.history[cur..cur + w].copy_from_slice(bx);
    }

    pub(crate) fn history(&self) -> &[f32] {
        &self.history
    }

    pub(crate) fn kernel_t(&self) -> &[f32] {
        &self.kernel_t
    }

    /// Host projection output is [B, C, x_in]. Accumulate the current tap last.
    pub(crate) fn short_conv(&mut self, position: usize, input: &[f32], out: &mut [f32]) {
        let w = self.width;
        let filter = self.history.len() / w;
        let (past, slot) = self.step(position);
        let (b, rest) = input.split_at(w);
        let (c, x) = rest.split_at(w);
        if filter == 3 && past.missing == 0 {
            let (p0, p1) = if past.after.len() == 2 * w {
                past.after.split_at(w)
            } else if past.after.len() == w {
                (past.after, past.before)
            } else {
                past.before.split_at(w)
            };
            let k0 = &past.taps[..w];
            let k1 = &past.taps[w..2 * w];
            let k2 = &past.taps[2 * w..3 * w];
            for i in 0..w {
                let acc = (0.0f32 + p0[i] * k0[i]) + p1[i] * k1[i];
                let bx = b[i] * x[i];
                slot[i] = bx;
                out[i] = c[i] * (acc + bx * k2[i]);
            }
            return;
        }
        past.sum(out);
        let last = &past.taps[past.taps.len() - w..];
        for i in 0..w {
            slot[i] = b[i] * x[i];
            out[i] = c[i] * (out[i] + slot[i] * last[i]);
        }
    }

    /// Zero-copy batched prefill over token-major `op` (`[count, op_stride]`) into `out` (`[count, out_stride]`).
    pub(crate) fn prefill(
        &mut self,
        first: usize,
        count: usize,
        op: &[f32],
        op_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        let w = self.width;
        for r in 0..count {
            self.short_conv(
                first + r,
                &op[r * op_stride..r * op_stride + 3 * w],
                &mut out[r * out_stride..r * out_stride + w],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &mut self,
        session: &mut Session,
        graph: usize,
        position: usize,
        normalized: &[f32],
        scales: &[f32],
        add_projection: impl FnOnce(&[f32]),
        time: &mut Timing,
        profiler: Option<(&Profiler, &str, Option<u32>)>,
    ) -> Result<()> {
        let w = self.width;
        let (past, slot) = self.step(position);
        let prof_start = profiler.map(|(p, _, _)| p.now_us());
        let start = Instant::now();
        let (r, ()) = session.run_f32_with(
            graph,
            |dst| {
                let (x, history) = dst.split_at_mut(w);
                scaled_input(x, normalized, scales);
                past.sum(history);
            },
            |y| {
                add_projection(&y[..w]);
                slot.copy_from_slice(&y[w..2 * w]);
            },
        )?;
        let wall_ms = ms(start);
        let fw_us = f64::from(r.inf_time);
        time.runtime += wall_ms;
        time.device += fw_us / 1000.0;
        if let (Some((p, name, pos)), Some(s_us)) = (profiler, prof_start) {
            let exec_us = session.last_exec_us().unwrap_or(wall_ms * 1000.0);
            p.record_npu_call(name, s_us, exec_us, fw_us, false, 1, pos);
        }
        Ok(())
    }

    /// Run a fused `conv-mega` graph: input `[h, s_past]` (`2 * w`) or `[h, s0, s1, s2]` (`4 * w`),
    /// output `[next (next_pad), h2_or_norm (w), bx (w)]`. Reads `hidden`, writes `out_hidden` and ring slot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mega(
        &mut self,
        session: &mut Session,
        graph: usize,
        position: usize,
        hidden: &[f32],
        out_hidden: &mut [f32],
        mut next_out: Option<(&mut [f32], usize)>,
        time: &mut Timing,
        profiler: Option<(&Profiler, &str, Option<u32>)>,
    ) -> Result<()> {
        let w = self.width;
        let in_elems: usize = session.model(graph)?.inputs.iter().map(|t| t.elements()).sum();
        let (past, slot) = self.step(position);
        let next_pad = next_out.as_ref().map_or(0, |(_, p)| *p);
        let prof_start = profiler.map(|(p, _, _)| p.now_us());
        let start = Instant::now();
        let (r, ()) = session.run_f32_with(
            graph,
            |dst| {
                dst[..w].copy_from_slice(hidden);
                if in_elems == 2 * w {
                    past.sum(&mut dst[w..2 * w]);
                } else {
                    past.copy_taps(&mut dst[w..4 * w]);
                }
            },
            |y| {
                if let Some((dst, _)) = next_out.as_mut() {
                    dst.copy_from_slice(&y[..dst.len()]);
                }
                out_hidden.copy_from_slice(&y[next_pad..next_pad + w]);
                slot.copy_from_slice(&y[next_pad + w..next_pad + 2 * w]);
            },
        )?;
        let wall_ms = ms(start);
        let fw_us = f64::from(r.inf_time);
        time.runtime += wall_ms;
        time.device += fw_us / 1000.0;
        if let (Some((p, name, pos)), Some(s_us)) = (profiler, prof_start) {
            let exec_us = session.last_exec_us().unwrap_or(wall_ms * 1000.0);
            p.record_npu_call(name, s_us, exec_us, fw_us, false, 1, pos);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_conv_prefill_is_bit_exact() {
        let w = 64;
        let filter = 3;
        let count = 16;
        let kernel: Vec<f32> = (0..w * filter).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let op: Vec<f32> = (0..count * 3 * w).map(|i| ((i as f32 * 0.07).cos()) * 0.9).collect();

        let mut sc_ref = ShortConv::new(&kernel, w, filter);
        let mut out_ref = vec![0.0f32; count * w];
        for r in 0..count {
            let (past, slot) = sc_ref.step(r);
            let out = &mut out_ref[r * w..(r + 1) * w];
            past.sum(out);
            let last = &past.taps[past.taps.len() - w..];
            let inp = &op[r * 3 * w..(r + 1) * 3 * w];
            let (b, rest) = inp.split_at(w);
            let (c, x) = rest.split_at(w);
            for i in 0..w {
                slot[i] = b[i] * x[i];
                out[i] = c[i] * (out[i] + slot[i] * last[i]);
            }
        }

        let mut sc_fast = ShortConv::new(&kernel, w, filter);
        let mut out_fast = vec![0.0f32; count * w];
        sc_fast.prefill(0, count, &op, 3 * w, &mut out_fast, w);
        for i in 0..out_ref.len() {
            assert_eq!(out_ref[i].to_bits(), out_fast[i].to_bits(), "mismatch at {i}");
        }
        assert_eq!(sc_ref.history, sc_fast.history);
    }
}
