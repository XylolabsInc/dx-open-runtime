// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use super::{RowScratch, normalize_batch};
use crate::quant::{device_input_block_on_grid, device_input_q_on_grid};
use dx_rt::{RowInputConversion, VlaRowInput};
use rayon::prelude::*;

/// Host-only benchmark of the full input preparation, with reusable scratch buffers.
#[derive(Debug)]
pub struct HostEncodingBench {
    rows: usize,
    width: usize,
    x: Vec<f32>,
    scales: Vec<f32>,
    encoding: VlaRowInput,
    previous: RowScratch,
    current: RowScratch,
}

impl HostEncodingBench {
    pub fn new(rows: usize, width: usize, two_planes: bool) -> Self {
        let inv = f32::from_bits(0x42fd_ff00);
        let off = f32::from_bits(0xbafd_ff00);
        let grid = RowInputConversion { inv, off, radius: (128.0 + off).min(127.0 - off) / inv };
        let encoding = if two_planes {
            VlaRowInput::Projection2 { grid, low_gain: 33.0 / 8192.0 }
        } else {
            VlaRowInput::Single(grid)
        };
        let mut state = 0x1234_abcd_u32;
        let mut random = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 16_777_216.0
        };
        Self {
            rows,
            width,
            x: (0..rows * width).map(|_| 2.0 * random() - 1.0).collect(),
            scales: (0..width).map(|_| 0.25 + random()).collect(),
            encoding,
            previous: RowScratch::default(),
            current: RowScratch::default(),
        }
    }

    pub fn previous(&mut self) -> &[u8] {
        self.previous.prepare_previous(&self.encoding, &self.x, self.width, self.rows, Some(&self.scales));
        &self.previous.encoded
    }

    pub fn current(&mut self) -> &[u8] {
        self.current.prepare_encoded(&self.encoding, &self.x, self.width, self.rows, Some(&self.scales), false);
        &self.current.encoded
    }
}

impl RowScratch {
    pub(super) fn prepare_previous(
        &mut self,
        encoding: &VlaRowInput,
        x: &[f32],
        width: usize,
        rows: usize,
        scale: Option<&[f32]>,
    ) {
        self.input.resize(rows * width, 0.0);
        self.gains.resize(rows, 1.0);
        if let Some(s) = scale {
            normalize_batch(x, &mut self.input, &mut self.gains, s);
        } else {
            self.input[..x.len()].copy_from_slice(x);
        }
        self.prepare_encoded_old(encoding, width, rows, x.len() / width);
    }

    fn prepare_encoded_old(&mut self, encoding: &VlaRowInput, width: usize, rows: usize, live: usize) {
        let blocks = width.div_ceil(64);
        let planes = encoding.planes();
        let block = 64 * rows;
        self.encoded.resize(blocks * block * planes, 0);
        let fill = |(b, dst): (usize, &mut [u8])| {
            let start = b * 64;
            let end = (start + 64).min(width);
            let len = end - start;
            let (hi, lo) = dst.split_at_mut(block);
            let hi = hi.as_chunks_mut::<64>().0;
            let lo = lo.as_chunks_mut::<64>().0;
            match encoding {
                VlaRowInput::Single(grid) | VlaRowInput::Projection2 { grid, .. } => {
                    let zero = device_input_q_on_grid(0.0, *grid);
                    for h in &mut hi[live..] {
                        h.fill(zero);
                    }
                    let mut x = [0.0; 64];
                    for (r, h) in hi[..live].iter_mut().enumerate() {
                        x[..len].copy_from_slice(&self.input[r * width + start..r * width + end]);
                        device_input_block_on_grid(*grid, &x, h);
                    }
                    if let VlaRowInput::Projection2 { low_gain, .. } = encoding {
                        let residual = |x, q: u8| {
                            let back = (f32::from(q as i8) - grid.off) / grid.inv;
                            (x - back) / *low_gain
                        };
                        for l in &mut lo[live..] {
                            l.fill(device_input_q_on_grid(residual(0.0, zero), *grid));
                        }
                        for (r, (h, l)) in hi[..live].iter().zip(&mut lo[..live]).enumerate() {
                            let row = &self.input[r * width + start..r * width + end];
                            for (j, v) in x.iter_mut().enumerate() {
                                *v = residual(row.get(j).copied().unwrap_or(0.0), h[j]);
                            }
                            device_input_block_on_grid(*grid, &x, l);
                        }
                    }
                }
            }
        };
        if self.encoded.len() >= 256 * 1024 {
            self.encoded.par_chunks_exact_mut(block * planes).enumerate().for_each(fill);
        } else {
            self.encoded.chunks_exact_mut(block * planes).enumerate().for_each(fill);
        }
    }
}
