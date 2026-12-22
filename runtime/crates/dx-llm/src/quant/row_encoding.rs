// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Block-major host packing for FORMATTED INT8 row projections (`[K/64][plane][row][64]`).

use crate::{kernels, quant::RowEncoder};
use dx_rt::VlaRowInput;
use rayon::ThreadPool;

const CHANNELS: usize = 64;
const VALUES_PER_JOB: usize = 24 * 1024;
const ROW_BAND: usize = 16;

/// Parallelism policy for [`encode_vla_rows`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum EncodeParallel<'a> {
    /// Use the current / global Rayon thread pool (the VLA path).
    Global,
    /// Use the caller's worker pool when `Some`, or run single-threaded when `None`.
    Pool(Option<&'a ThreadPool>),
}

struct Block<'a> {
    hi: &'a mut [[u8; CHANNELS]],
    lo: &'a mut [[u8; CHANNELS]],
}

impl<'a> Block<'a> {
    fn take_rows(&mut self, rows: usize) -> Self {
        let (hi, rest) = std::mem::take(&mut self.hi).split_at_mut(rows);
        self.hi = rest;
        let low_rows = self.lo.len().min(rows);
        let (lo, rest) = std::mem::take(&mut self.lo).split_at_mut(low_rows);
        self.lo = rest;
        Self { hi, lo }
    }
}

struct RowPacking<'a> {
    encoder: RowEncoder,
    scale: Option<&'a [f32]>,
    width: usize,
    stride: usize,
    padded: usize,
    planes: usize,
    zero: (u8, u8),
    reuse_gains: bool,
}

impl RowPacking<'_> {
    fn write_rows(&self, x: &[f32], gains: &mut [f32], blocks: &mut [Block<'_>], buf: &mut [u8]) {
        let row_bytes = self.padded * self.planes;
        let band_bytes = row_bytes * ROW_BAND;
        if buf.len() > band_bytes {
            // Give each job disjoint row ranges in both planes of every channel block.
            let jobs = buf.len() / band_bytes;
            let first = jobs / 2;
            let rows = gains.len() * first / jobs;
            let (x, rest_x) = x.split_at(rows * self.stride);
            let (gains, rest_gains) = gains.split_at_mut(rows);
            let (buf, rest_buf) = buf.split_at_mut(first * band_bytes);
            let mut left: Vec<_> = blocks.iter_mut().map(|block| block.take_rows(rows)).collect();
            rayon::join(
                || self.write_rows(x, gains, &mut left, buf),
                || self.write_rows(rest_x, rest_gains, blocks, rest_buf),
            );
            return;
        }
        for (band, (x, gains)) in x.chunks(self.stride * ROW_BAND).zip(gains.chunks_mut(ROW_BAND)).enumerate() {
            let rows = band * ROW_BAND..band * ROW_BAND + gains.len();
            for ((row, buf), gain) in x.chunks_exact(self.stride).zip(buf.chunks_exact_mut(row_bytes)).zip(gains) {
                let row = &row[..self.width];
                let norm = self.scale.map(|scale| {
                    if !self.reuse_gains {
                        *gain = kernels::scaled_absmax(row, scale);
                    }
                    (scale, 1.0 / *gain)
                });
                let (hi, lo) = buf.split_at_mut(self.padded);
                let (hi, hi_pad) = hi.split_at_mut(self.width);
                let (lo, lo_pad) = lo.split_at_mut(lo.len().min(self.width));
                self.encoder.encode(row, norm, hi, lo);
                hi_pad.fill(self.zero.0);
                lo_pad.fill(self.zero.1);
            }
            // [row][plane][block] -> [block][plane][row], copying 64 bytes at a time.
            let groups = buf.as_chunks::<CHANNELS>().0;
            let row_groups = row_bytes / CHANNELS;
            for (channel, block) in blocks.iter_mut().enumerate() {
                for (&src, dst) in groups[channel..].iter().step_by(row_groups).zip(&mut block.hi[rows.clone()]) {
                    *dst = src;
                }
                if self.planes == 2 {
                    let low = channel + self.padded / CHANNELS;
                    for (&src, dst) in groups[low..].iter().step_by(row_groups).zip(&mut block.lo[rows.clone()]) {
                        *dst = src;
                    }
                }
            }
        }
    }
}

/// Encode `live` rows of `width` inputs (row stride `stride >= width`) into `dst`, laid out as
/// `[width.next_multiple_of(64) / 64][planes][rows][64]` FORMATTED INT8 bytes. Padding channels
/// (`width..padded`) and padding rows (`live..rows`) are filled with the grid's encoded zero.
/// When `scale` is `Some` and `reuse_gains` is `false`, writes each live row's `scaled_absmax`
/// gain into `gains[..live]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_vla_rows(
    encoding: &VlaRowInput,
    x: &[f32],
    stride: usize,
    width: usize,
    live: usize,
    rows: usize,
    scale: Option<&[f32]>,
    reuse_gains: bool,
    gains: &mut [f32],
    row_band: &mut Vec<u8>,
    dst: &mut [u8],
    parallel: EncodeParallel<'_>,
) {
    let planes = encoding.planes();
    let padded = width.next_multiple_of(CHANNELS);
    debug_assert!(stride >= width && live <= rows);
    debug_assert!(x.len() >= live * stride);
    debug_assert_eq!(gains.len(), live);
    debug_assert_eq!(dst.len(), rows * padded * planes);
    let encoder = match *encoding {
        VlaRowInput::Single(grid) => RowEncoder { grid, low_gain: None },
        VlaRowInput::Projection2 { grid, low_gain } => RowEncoder { grid, low_gain: Some(low_gain) },
    };
    let zero = encoder.zero();
    let pack = RowPacking { encoder, scale, width, stride, padded, planes, zero, reuse_gains };
    let mut run = |threads: usize| {
        let jobs = (live * width * planes / VALUES_PER_JOB).clamp(1, live.div_ceil(ROW_BAND).max(1));
        let jobs = if jobs > 1 { jobs.min(threads.max(1)) } else { 1 };
        let band_bytes = jobs * padded * planes * ROW_BAND;
        if row_band.len() < band_bytes {
            row_band.resize(band_bytes, 0);
        }
        let mut blocks: Vec<_> = dst
            .chunks_exact_mut(rows * CHANNELS * planes)
            .map(|block| {
                let (hi, lo) = block.split_at_mut(rows * CHANNELS);
                let (hi, hi_pad) = hi.split_at_mut(live * CHANNELS);
                let (lo, lo_pad) = lo.split_at_mut(lo.len().min(live * CHANNELS));
                hi_pad.fill(zero.0);
                lo_pad.fill(zero.1);
                Block { hi: hi.as_chunks_mut::<CHANNELS>().0, lo: lo.as_chunks_mut::<CHANNELS>().0 }
            })
            .collect();
        pack.write_rows(&x[..live * stride], gains, &mut blocks, &mut row_band[..band_bytes]);
    };
    match parallel {
        EncodeParallel::Global => run(rayon::current_num_threads()),
        EncodeParallel::Pool(Some(pool)) => pool.install(|| run(rayon::current_num_threads())),
        EncodeParallel::Pool(None) => run(1),
    }
}
