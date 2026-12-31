// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use std::collections::VecDeque;

use npu40_ioctl::{NPU40_DRAM_BANK_SIZE, MockComputeHook, MockMemorySpace};

use super::tests::synthetic_global8_gemm_with_rows;
use super::*;
use crate::pack_qwen::tests::SynthEntry;

struct Program {
    cpu: Arc<ResidentSubgraph>,
    rows: usize,
    io: [u64; 2],
}

impl Program {
    fn run(&self, mem: &mut MockMemorySpace, valid_rows: usize) {
        let sh = &self.cpu;
        run_a16_program(
            sh.cpu_sim.as_ref().unwrap(),
            mem,
            self.io,
            (sh.k, sh.n),
            (self.rows, valid_rows, sh.in_bytes / 128),
        );
    }
}

type DdrRange = (u64, u64);

fn check_dmas(
    dmas: &[TracedDma],
    label: &str,
    reloc: &RelocGroup,
    sh: &ResidentSubgraph,
    io: [DdrRange; 2],
    coverage: &mut [Vec<DdrRange>; 2],
) {
    for d in dmas {
        let sides = [
            (d.bank_src, d.src, d.src_stride),
            (d.bank_dst, d.dst, d.dst_stride),
        ];
        for (side, (bank, addr, stride)) in sides.into_iter().enumerate() {
            let extent = traced_ddr_extent(bank, addr, stride, d.chunk_len, d.num_lines)
                .unwrap_or_else(|err| panic!("{label} word {}: {err}", d.word));
            // The compiled bank patch identifies the region this DMA side belongs to.
            // Its extent includes any instruction padding loaded by a bootstrap.
            let patch = reloc
                .patches
                .iter()
                .find(|p| p.offset_lists[side + 1].contains(&(d.word as u32)));
            assert_eq!(
                extent.is_some(),
                patch.is_some(),
                "{label} word {}: DDR operand and bank patch disagree",
                d.word
            );
            let Some((start, end)) = extent else { continue };
            let base = patch.unwrap().base_addr;
            let region = reloc.regions.iter().find(|r| r.addr == base).unwrap();
            let (area, (lo, hi)) = match (side, region.kind) {
                (0, 1) => ("input", io[0]),
                (1, 2) => ("output", io[1]),
                (0, 5 | 6) => {
                    let lo = translate_multibank_addr(base, &sh.bank_windows).unwrap();
                    ("weight, parameter or code", (lo, lo + region.size))
                }
                _ => panic!("{label} word {}: unexpected DMA region {region:?}", d.word),
            };
            assert!(
                lo <= start && start < end && end <= hi,
                "{label} word {}: {area} DMA {start:#x}..{end:#x} outside {lo:#x}..{hi:#x}",
                d.word
            );

            if matches!(region.kind, 1 | 2) {
                let len = u64::from(d.chunk_len.unwrap());
                let stride = u64::from(stride.unwrap());
                let lines = u64::from(d.num_lines.unwrap());
                if stride <= len {
                    assert!(
                        side == 0 || stride == len || lines == 1,
                        "{label} word {}: overlapping output DMA lines",
                        d.word
                    );
                    coverage[side].push((start, end));
                } else {
                    coverage[side].extend((0..lines).map(|line| {
                        let at = start + line * stride;
                        (at, at + len)
                    }));
                }
            }
        }
    }
}

fn check_coverage(label: &str, (start, end): DdrRange, mut ranges: Vec<DdrRange>, overlap: bool) {
    ranges.sort_unstable();
    let mut next = start;
    for (lo, hi) in ranges {
        assert!(lo <= next, "{label}: DMA gap at {next:#x}..{lo:#x}");
        assert!(overlap || lo == next, "{label}: DMA overlap at {lo:#x}");
        next = next.max(hi);
    }
    assert_eq!(next, end, "{label}: incomplete DMA coverage");
}

/// Trace the relocated bootstraps and uploaded M=64 streams for cold and warm dispatches.
fn check_program_dmas(
    mock: &MockDevice,
    archive: &N40Archive,
    sh: &ResidentSubgraph,
    v: &BatchedVariant,
    [input, output]: [u64; 2],
) {
    let variant = archive
        .select_variant(sh.exec_mode, v.rows as u64, 0)
        .unwrap();
    let io = [
        (input, input + v.in_bytes as u64),
        (output, output + v.out_bytes as u64),
    ];
    let global = matches!(sh.exec_mode, CoreMode::Global4 | CoreMode::Global8);
    let mut warm = [Vec::new(), Vec::new()];
    let mut cold = [Vec::new(), Vec::new()];
    for blob in &archive.bundles[0].instruction_blobs {
        if blob.variant_id != Some(variant.variant_idx)
            || !matches!(blob.kind, BlobKind::Instruction | BlobKind::ImemBootstrap)
        {
            continue;
        }
        let reloc = blob.inline_reloc.as_ref().unwrap();
        for compiled in blob.addrs_for_mode(sh.exec_mode) {
            let check = |bytes: &[u8], role, coverage: &mut [Vec<DdrRange>; 2]| {
                let label = format!("{} M{} {compiled:#x} {role:?}", sh.name, v.rows);
                let (dmas, next) = trace_dmas(bytes, role, global, &[])
                    .unwrap_or_else(|err| panic!("{label}: {err}"));
                check_dmas(&dmas, &label, reloc, sh, io, coverage);
                if role == StreamRole::Boot {
                    assert_eq!(next, 8, "{label}: unexpected bootstrap handoff");
                }
            };
            if blob.kind == BlobKind::ImemBootstrap {
                let seq = imem_addr_to_core_seq(compiled).unwrap();
                let (_, boot) = v.imem_boots.iter().find(|(s, _)| *s == seq).unwrap();
                check(boot, StreamRole::Boot, &mut cold);
            } else {
                let addr = translate_multibank_addr(compiled, &sh.bank_windows).unwrap();
                let mut uploaded = vec![0; blob.data_len];
                mock.dma_read(addr, &mut uploaded).unwrap();
                check(&uploaded, StreamRole::Stream { entry: 0 }, &mut warm);
                check(&uploaded, StreamRole::Stream { entry: 8 }, &mut cold);
            }
        }
    }
    for (entry, [loads, stores]) in [(0, warm), (8, cold)] {
        let label = format!("{} M{} entry {entry}", sh.name, v.rows);
        check_coverage(&format!("{label} input"), io[0], loads, true);
        check_coverage(&format!("{label} output"), io[1], stores, false);
    }
}

pub(crate) fn hook(
    reader: &N40PackArchive,
    mock: &MockDevice,
    io: &SharedIoArena,
    projections: &[&ShardedProj],
    pending_rows: Arc<Mutex<VecDeque<usize>>>,
    routed: MockComputeHook,
    trace: Arc<Mutex<Vec<String>>>,
) -> MockComputeHook {
    let mut programs = HashMap::new();
    let mut add = |boots: &[(usize, Vec<u8>)], cpu, rows, io| {
        // The relocated bootstrap identifies the projection and the selected program.
        let key = (boots[0].0, <[u8; 64]>::try_from(&boots[0].1[..64]).unwrap());
        assert!(programs.insert(key, Program { cpu, rows, io }).is_none());
    };
    let mut alloc = BankAllocator::new(4);
    for p in projections {
        assert_eq!(p.shards.len(), 1);
        let sh = &p.shards[0];
        assert!(sh.in_is_16 && sh.out_is_16 && !sh.w6);
        let name = sh.name.strip_suffix(".n40").unwrap();
        let mut cpu = load_sharded_proj(
            reader,
            name,
            &PackBackend::CpuSim,
            None,
            &mut alloc,
            None,
            true,
        )
        .unwrap();
        let cpu = Arc::new(cpu.shards.remove(0));
        let decode_io = [sh.in_ddr_addr, sh.out_ddr_addr];
        add(&sh.imem_boots, cpu.clone(), 1, decode_io);
        let raw = reader.read_n40_subgraph(&sh.name).unwrap();
        let archive = N40Archive::parse(&raw).unwrap();
        for v in &sh.prefill_variants {
            assert_eq!(v.rows, 64);
            assert_eq!(v.input_layout, GemmInputLayout::PlanarTileMajor);
            assert_eq!(v.output_layout, GemmOutputLayout::PlanarPerOcTile);
            assert!(sh.in_bytes / 128 <= v.k_super_lim);
            assert_eq!(v.in_row_bytes, sh.in_bytes);
            assert_eq!(v.out_row_bytes, sh.out_bytes);
            assert_eq!(v.io_addrs.is_none(), io.shared_io_enabled);
            if let Some([input, output]) = v.io_addrs {
                assert_ne!(input, decode_io[0]);
                assert_ne!(output, decode_io[1]);
            }
            let program_io = v.io_addrs.unwrap_or(decode_io);
            check_program_dmas(mock, &archive, sh, v, program_io);
            add(&v.imem_boots, cpu.clone(), v.rows, program_io);
        }
    }
    Arc::new(move |sel, cq, mem| {
        let mut boot = [0; 64];
        let seq = sel.to_bitmask().trailing_zeros() as usize;
        mem.read(core_seq_to_imem_addr(seq).unwrap(), &mut boot);
        if let Some(program) = programs.get(&(seq, boot)) {
            let valid = if program.rows == 1 {
                1
            } else {
                pending_rows
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("unexpected M64 dispatch")
            };
            program.run(mem, valid);
            trace.lock().unwrap().push(program.cpu.name.clone());
        } else {
            routed(sel, cq, mem);
        }
    })
}

thread_local! {
    static EXPERT_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) };
}

pub(crate) fn note_expert_rows(valid: usize) {
    EXPERT_ROWS.set(valid);
}

pub(crate) fn expert_rows() -> usize {
    EXPERT_ROWS.get()
}

/// Compute O16 codes from actual staged A16 bytes. Padded rows return poison codes.
pub(crate) fn run_a16_program(
    sim: &CpuSimLinear,
    mem: &mut MockMemorySpace,
    [input, output]: [u64; 2],
    (k_dev, n): (usize, usize),
    (rows, valid, super_lim): (usize, usize, usize),
) {
    assert!((1..=rows).contains(&valid));
    let k_tiles = k_dev.div_ceil(64);
    let mut raw_in = vec![0; rows * k_tiles * 128];
    let mut raw_out = vec![0; rows * n.div_ceil(64) * 128];
    mem.read(input, &mut raw_in);
    let tiles: Vec<_> = if rows == 1 {
        (0..k_tiles).collect()
    } else {
        (0..2)
            .flat_map(|parity| {
                (0..k_tiles).step_by(super_lim).flat_map(move |start| {
                    (start + parity..(start + super_lim).min(k_tiles)).step_by(2)
                })
            })
            .collect()
    };
    let mut codes = vec![0; k_tiles * 64];
    let mut result = vec![0.0; n];
    for row in 0..rows {
        for (slot, &tile) in tiles.iter().enumerate() {
            let hi = slot * rows * 128 + row * 64;
            let lo = hi + rows * 64;
            if row >= valid {
                assert!(
                    raw_in[hi..hi + 64]
                        .iter()
                        .chain(&raw_in[lo..lo + 64])
                        .all(|&b| b == 0),
                    "nonzero padded input row {row} of M{rows}"
                );
            }
            for c in 0..64 {
                codes[tile * 64 + c] =
                    decode_a16_s8s8_lane(raw_in[hi + c] as i8, raw_in[lo + c] as i8);
            }
        }
        assert!(
            codes[k_dev..].iter().all(|&x| x == 0),
            "K padding row {row}"
        );
        if row < valid {
            sim.run_a16_into(&codes[..k_dev], &[], 1.0, &mut result);
        } else {
            result.fill(12_345.0);
        }
        for (c, &code) in result.iter().enumerate() {
            let (hi, lo) = encode_a16_s8s8_lane(code as i32);
            let at = c / 64 * rows * 128 + row * 64 + c % 64;
            raw_out[at] = hi as u8;
            raw_out[at + rows * 64] = lo as u8;
        }
    }
    mem.write(output, &raw_out);
}

fn add_prefill_program(entry: &mut SynthEntry, rows: &[usize]) {
    let archive = N40Archive::parse(&entry.data).unwrap();
    let bundle = &archive.bundles[0];
    let k = bundle.inputs[0].checked_logical_elements().unwrap();
    let n = bundle.outputs[0].checked_logical_elements().unwrap();
    let weights: Vec<_> = bundle
        .static_blobs
        .iter()
        .filter(|blob| blob.kind == BlobKind::Weights)
        .flat_map(|blob| archive.blob_bytes(blob).iter().copied())
        .collect();
    let params = bundle
        .static_blobs
        .iter()
        .find(|blob| blob.kind == BlobKind::Descriptor)
        .unwrap();
    entry.data = synthetic_global8_gemm_with_rows(
        k,
        n,
        &weights,
        archive.blob_bytes(params),
        bundle.outputs[0].scales[0],
        rows,
    );
}

pub(crate) fn add_layer_prefill_programs(entries: &mut [SynthEntry]) {
    for entry in entries {
        if entry.name.ends_with("_tmpl.n40") {
            add_prefill_program(entry, &[4, 8]);
        } else if entry.name.starts_with("layer_")
            && (entry.name.ends_with("_proj.n40") || entry.name.ends_with("_att_gate.n40"))
        {
            add_prefill_program(entry, &[64]);
        }
    }
}

pub(crate) const PREFILL_LENGTHS: [usize; 8] = [1, 3, 5, 63, 64, 65, 69, 130];

pub(crate) fn assert_prefill_bits_eq(expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len());
    for (i, (&a, &b)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}");
    }
}

pub(crate) fn limit_prefill_memory(mock: &MockDevice) {
    for bank in 0..u64::from(mock.fast_info().unwrap().unwrap().ddr_banks) {
        let free = 16 * 1024 * 1024;
        mock.alloc_ddr(
            NPU40_DRAM_BANK_SIZE - free,
            16,
            Some(NPU40_DRAM_BASE + bank * NPU40_DRAM_BANK_SIZE + free),
        )
        .unwrap();
    }
}
