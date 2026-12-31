// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Turn a downloaded gate/up projection into the next down input on the prompt worker.

use super::*;
use crate::host_simd;

/// Leave the readback untouched for ordinary dequantization on any unsupported layout.
pub(crate) fn stage(
    gate_up: &ShardedProj,
    down: &ShardedProj,
    pending: &[(usize, RawRows)],
    rows: usize,
    inter: usize,
    hblk: usize,
    smooth: Option<&[f32]>,
) -> Option<StagedPrefillJob> {
    let [(0, raw)] = pending else {
        return None;
    };
    let (gu, output) = gate_up.single_dispatch(rows).ok()?;
    let (d, input) = down.single_dispatch(rows).ok()?;
    if !gu.out_is_16
        || !d.in_is_16
        || output.output_layout != GemmOutputLayout::PlanarPerOcTile
        || input.input_layout != GemmInputLayout::PlanarTileMajor
        || inter == 0
        || !inter.is_multiple_of(64)
        || gu.n != inter.checked_mul(2)?
        || d.k != inter
        || raw.in_slot.is_some()
        || raw.row_offset != 0
        || raw.rows != rows
        || raw.m_rows != output.rows
        || raw.inv_ratios.len() != rows
        || raw.bytes.len() != output.out_bytes
        || output.out_row_bytes != gu.n.checked_mul(2)?
        || output.out_bytes != output.rows.checked_mul(output.out_row_bytes)?
        || input.in_row_bytes != inter.checked_mul(if d.w6 { 4 } else { 2 })?
        || input.in_bytes != input.rows.checked_mul(input.in_row_bytes)?
        || smooth.is_some_and(|s| s.len() != inter)
    {
        return None;
    }
    let mut bytes = vec![0; input.in_bytes];
    let mut inv_ratios = vec![0.0; rows];
    GateRows {
        raw,
        scales: &gu.out_scales,
        inter,
        hblk,
        smooth,
    }
    .pack(
        input.rows,
        input.k_super_lim,
        &mut bytes,
        &mut inv_ratios,
        |x, row| quantize_gemm_row(x, true, d.w6, d.in_scale, d.max_w_l2.max(0.0), row),
    );
    Some(StagedPrefillJob::Single(StagedRows {
        m_rows: input.rows,
        rows,
        row_offset: 0,
        bytes,
        inv_ratios,
        quant_ns: 0, // The host gate phase counts the entire fused operation.
        slot: 0,
        uploaded: false,
        defer_output: false,
    }))
}

struct GateRows<'a> {
    raw: &'a RawRows,
    scales: &'a [f32],
    inter: usize,
    hblk: usize,
    smooth: Option<&'a [f32]>,
}

// Four Qwen3-8B rows use 192 KiB each for the activations and W6 scratch.
const BLOCK: usize = 4;

impl GateRows<'_> {
    fn activate(&self, start: usize, act: &mut [f32]) {
        let plane = self.raw.m_rows * 64;
        let per_ch = self.scales.len() >= 2 * self.inter;
        let scale = self.scales.first().copied().unwrap_or(1.0);
        let decode = |col: usize, r: usize, dst: &mut [f32; 64]| {
            let hi = col / 64 * 2 * plane + r * 64;
            let lo = hi + plane;
            let inv = self.raw.inv_ratios[r];
            host_simd::dequant_o16_tile_into(
                &self.raw.bytes[hi..hi + 64],
                &self.raw.bytes[lo..lo + 64],
                if per_ch {
                    &self.scales[col..col + 64]
                } else {
                    &[]
                },
                scale * inv,
                per_ch,
                inv,
                dst,
            );
        };
        let (mut gate, mut up) = ([0.0; 64], [0.0; 64]);
        // Read consecutive rows of the same tile before moving to the next page.
        for col in (0..self.inter).step_by(64) {
            for (i, row) in act.chunks_exact_mut(self.inter).enumerate() {
                decode(col, start + i, &mut gate);
                decode(self.inter + col, start + i, &mut up);
                host_simd::silu_mul_into(&gate, &up, &mut row[col..col + 64]);
            }
        }
    }

    /// Each task owns the same row range of every high and low plane. The
    /// unwritten tails of padded variants stay zero in the new input buffer.
    fn pack(
        &self,
        m_rows: usize,
        super_lim: usize,
        dst: &mut [u8],
        ratios: &mut [f32],
        quantize: impl Fn(&[f32], &mut [u8]) -> f32 + Sync,
    ) {
        let row_bytes = dst.len() / m_rows;
        let order = planar_tile_order(row_bytes / 128, super_lim);
        let rows = ratios.len();
        let threads = if rows >= 16 && rows.saturating_mul(self.inter) >= 65_536 {
            host_simd::host_thread_cap().min(rows)
        } else {
            1
        };
        let (starts, counts) = split_rows(rows, threads, 1);
        let mut tasks: Vec<_> = counts
            .iter()
            .map(|_| Vec::with_capacity(order.len() * 2))
            .collect();
        for mut plane in dst.chunks_exact_mut(m_rows * 64) {
            for (task, &count) in tasks.iter_mut().zip(&counts) {
                let (part, rest) = plane.split_at_mut(count * 64);
                task.push(part);
                plane = rest;
            }
        }
        let task_lens = vec![1; tasks.len()];
        host_simd::parallel_for_chunks_mut2(
            &mut tasks,
            &task_lens,
            ratios,
            &counts,
            threads,
            |ci, task, inv| {
                let cap = BLOCK.min(inv.len());
                let mut act = vec![0.0; cap * self.inter];
                let mut packed = vec![0; cap * row_bytes];
                for (block, out) in inv.chunks_mut(BLOCK).enumerate() {
                    let first = block * BLOCK;
                    let act = &mut act[..out.len() * self.inter];
                    self.activate(starts[ci] + first, act);
                    // Keep the same full row for the transform and both scale reductions.
                    for ((row, bytes), ratio) in act
                        .chunks_exact_mut(self.inter)
                        .zip(packed.chunks_exact_mut(row_bytes))
                        .zip(out.iter_mut())
                    {
                        apply_prep_inplace(row, self.hblk, self.smooth);
                        *ratio = quantize(row, bytes);
                    }
                    for (&tile, pair) in order.iter().zip(task[0].as_chunks_mut::<2>().0) {
                        for (p, plane) in pair.iter_mut().enumerate() {
                            let offset = tile * 128 + p * 64;
                            for i in 0..out.len() {
                                let src = i * row_bytes + offset;
                                let dest = (first + i) * 64;
                                plane[dest..dest + 64].copy_from_slice(&packed[src..src + 64]);
                            }
                        }
                    }
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare(rows: usize, m: usize, k: usize, w6: bool, per_ch: bool, hblk: usize) {
        let mut seed = 0x478a_5a9bu32;
        let raw = RawRows {
            m_rows: m,
            rows,
            row_offset: 0,
            bytes: (0..m * k * 4)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (seed >> 24) as u8
                })
                .collect(),
            inv_ratios: (0..rows).map(|i| (i % 9) as f32 * 0.231).collect(),
            in_slot: None,
            traced_name: None,
        };
        let scales: Vec<_> = (0..if per_ch { k * 2 } else { 1 })
            .map(|i| 0.0001 * (1 + i % 23) as f32)
            .collect();
        let smooth: Vec<_> = (0..k).map(|i| 0.37 + (i % 5) as f32).collect();
        let smooth = (hblk > 1).then_some(smooth.as_slice());
        let mut gu = vec![0.0; rows * 2 * k];
        dequant_planar_per_oc_tile_into(
            &raw.bytes,
            m,
            rows,
            2 * k,
            true,
            &scales,
            &raw.inv_ratios,
            0,
            2 * k,
            0,
            &mut gu,
        );
        let mut act = vec![0.0; rows * k];
        for (pair, row) in gu.chunks_exact(2 * k).zip(act.chunks_exact_mut(k)) {
            host_simd::silu_mul_into(&pair[..k], &pair[k..], row);
            apply_prep_inplace(row, hblk, smooth);
        }

        // The down program may use a different padded row count from gate/up.
        let down_m = if rows == m { m } else { m + 2 };
        let row_bytes = k * if w6 { 4 } else { 2 };
        let mut want = vec![0xa5; down_m * row_bytes];
        let mut got = vec![0; want.len()];
        let mut reference = vec![0.0; rows];
        let mut ratios = vec![0.0; rows];
        let limit = if per_ch { 32 } else { 7 };
        let guard = if per_ch { 50_000.0 } else { 0.0 };
        let quant = |x: &[f32], dst: &mut [u8]| quantize_gemm_row(x, true, w6, 0.003, guard, dst);
        stage_gemm_rows_into(
            k,
            true,
            (down_m, row_bytes, GemmInputLayout::PlanarTileMajor, limit),
            &act,
            quant,
            &mut want,
            &mut Vec::new(),
            &mut reference,
        );
        GateRows {
            raw: &raw,
            scales: &scales,
            inter: k,
            hblk,
            smooth,
        }
        .pack(down_m, limit, &mut got, &mut ratios, quant);
        assert!(want.iter().any(|&b| b != 0));
        assert_eq!(got.iter().zip(&want).position(|(a, b)| a != b), None);
        for (r, (a, b)) in ratios.iter().zip(reference).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "down scale at row {r}");
        }
    }

    #[test]
    fn fused_gate_matches_packed_bytes_and_scale_bits() {
        for level in host_simd::supported_simd_levels() {
            host_simd::with_simd_level(level, || {
                for w6 in [false, true] {
                    compare(7, 8, 17 * 64, w6, false, 1);
                    compare(13, 16, 2048, w6, true, 256);
                }
            });
        }
        // Use the native pool and actual down width, including both W6 planes.
        compare(64, 64, 12_288, true, true, 1024);
        compare(63, 64, 12_288, false, false, 512);
    }
}
