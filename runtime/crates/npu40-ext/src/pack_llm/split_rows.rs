// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;

const PLANE_ROW: u32 = 64;
const TILE_BYTES: u32 = 2 * PLANE_ROW;
const ACT_SLOT_STRIDE: u32 = 0x0010_0000;
const ACT_SLOT_BYTES: u32 = 0x0002_0000;
const ACT_SLOTS: usize = 6;
const OUTPUT_SLOTS: [u32; 2] = [0, 0x0030_0000];

fn engine_word(op: u64, registers: [u64; 10], flags: u64) -> u64 {
    registers
        .into_iter()
        .enumerate()
        .fold((op << 58) | flags, |word, (i, reg)| {
            word | (reg << (53 - 5 * i))
        })
}

/// Two adjacent workers share output columns. One takes the first half of the rows,
/// rounded up, and the other takes the rest. Each group has two byte planes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    rows: u32,
    k_tiles: u32,
    groups: u32,
    weight_bits: usize,
}

impl Geometry {
    pub(super) fn candidate(
        variant: &npu40_n40::GemmVariantMeta,
        graph: &npu40_n40::ModelGraphMetadata,
        mode: CoreMode,
        in_row_bytes: usize,
        out_row_bytes: usize,
    ) -> Option<Self> {
        let rows = u32::try_from(variant.rows).ok()?;
        if mode != CoreMode::Global8
            || !matches!(rows, 2..=64 | 128)
            || graph.in_act_bits != 16
            || graph.out_act_bits != 16
            || variant.input_layout != GemmInputLayout::PlanarTileMajor
            || variant.output_layout != GemmOutputLayout::PlanarPerOcTile
            || !in_row_bytes.is_multiple_of(TILE_BYTES as usize)
            || !out_row_bytes.is_multiple_of(TILE_BYTES as usize)
            || (rows == 128 && in_row_bytes != 8192)
        {
            return None;
        }
        let k_tiles = u32::try_from(in_row_bytes / TILE_BYTES as usize).ok()?;
        let groups = u32::try_from(out_row_bytes / TILE_BYTES as usize).ok()?;
        (k_tiles >= 2
            && (8..=512).contains(&groups)
            && (graph.w6_planes.is_none() || k_tiles.is_multiple_of(4)))
        .then_some(Self {
            rows,
            k_tiles,
            groups,
            weight_bits: if graph.w6_planes.is_some() { 6 } else { 0 },
        })
    }

    pub(super) fn weight_layout(
        mut self,
        label: &str,
        mode: CoreMode,
        bytes: usize,
    ) -> Result<Self> {
        if mode != CoreMode::Global8 {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: split rows require Global8 shard and variant modes"
            )));
        }
        let tiles = self.k_tiles as usize / if self.weight_bits == 6 { 2 } else { 1 };
        let unit = tiles * self.groups as usize * 512;
        let bits = bytes
            .checked_div(unit)
            .filter(|_| bytes.is_multiple_of(unit));
        if if self.weight_bits == 6 {
            bits != Some(6)
        } else {
            !matches!(bits, Some(2 | 4 | 8))
        } {
            return Err(ExtRuntimeError::Validation(format!(
                "{label}: split rows: invalid @WEG weight width"
            )));
        }
        self.weight_bits = bits.unwrap();
        Ok(self)
    }

    /// Check the code reached by the two bootstraps, including both stream entries.
    pub(crate) fn check_program(
        self,
        label: &str,
        boots: &[(usize, impl AsRef<[u8]>)],
        streams: &[(u64, impl AsRef<[u8]>)],
        (input, output): (u64, u64),
        data: &[(u64, u64)],
    ) -> Result<()> {
        let fail = |reason| ExtRuntimeError::Validation(format!("{label}: split rows: {reason}"));
        if boots.len() != 2 || streams.len() != 10 {
            return Err(fail("need two bootstraps and ten streams".into()));
        }
        let area = |base: u64, len: u64, what| {
            ddr_area(base, len).ok_or_else(|| fail(format!("{what} is outside a single DDR bank")))
        };
        let bytes_per_tile = u64::from(self.rows * TILE_BYTES);
        let input = area(input, bytes_per_tile * u64::from(self.k_tiles), "input")?;
        let output = area(output, bytes_per_tile * u64::from(self.groups), "output")?;
        let overlaps = |(a, b), (c, d)| a < d && c < b;
        if overlaps(input, output)
            || data
                .iter()
                .any(|&area| overlaps(input, area) || overlaps(output, area))
        {
            return Err(fail("input or output aliases another region".into()));
        }
        let mut code_areas = Vec::with_capacity(streams.len());
        for (addr, code) in streams {
            let code_area = area(*addr, code.as_ref().len() as u64, "instruction stream")?;
            if overlaps(input, code_area)
                || overlaps(output, code_area)
                || data
                    .iter()
                    .chain(&code_areas)
                    .any(|&other| overlaps(other, code_area))
            {
                return Err(fail(format!("overlapping instruction stream at {addr:#x}")));
            }
            code_areas.push(code_area);
        }
        let mut used = BTreeSet::new();
        let mut path = Vec::new();
        for (cluster, seq) in [0, 5].into_iter().enumerate() {
            let (_, boot) = boots
                .iter()
                .find(|(s, _)| *s == seq)
                .ok_or_else(|| fail(format!("missing IMEM bootstrap for core {seq}")))?;
            let dmas = trace_control(boot.as_ref(), StreamRole::Boot, &mut path).map_err(fail)?;
            let (controller, len) = code_load(&dmas[0]).map_err(fail)?;
            let mut code_at = |addr| {
                let code = streams
                    .iter()
                    .find_map(|(a, code)| (*a == addr).then(|| code.as_ref()))
                    .ok_or_else(|| fail(format!("no instruction stream at {addr:#x}")))?;
                if !used.insert(addr) || code.len() as u64 > MAX_STREAM_BYTES {
                    return Err(fail(format!(
                        "reused or oversized instruction stream at {addr:#x}"
                    )));
                }
                Ok(code)
            };
            let code = code_at(controller)?;
            if len < code.len() as u64 || len > code.len().next_multiple_of(4096) as u64 {
                return Err(fail(format!(
                    "wrong bootstrap load size at {controller:#x}"
                )));
            }
            let locals = controller_loads(code, 8, &mut path).map_err(fail)?;
            let warm = controller_loads(code, 0, &mut path).map_err(fail)?;
            if warm != [None; 4] && warm != locals {
                return Err(fail(format!(
                    "warm controller {controller:#x} changes local loads"
                )));
            }
            for (core, local) in locals.into_iter().enumerate() {
                let (addr, len) = local.ok_or_else(|| {
                    fail(format!("controller {controller:#x} misses core {core}"))
                })?;
                let code = code_at(addr)?;
                if len != code.len() as u64 {
                    return Err(fail(format!("wrong local load size at {addr:#x}")));
                }
                for entry in [8, 0] {
                    let at_core =
                        |reason| fail(format!("local stream {addr:#x} entry {entry}: {reason}"));
                    let mut local = Local::new(self, cluster * 4 + core, input.0, output.0, data);
                    trace_program(
                        code,
                        StreamRole::Stream { entry },
                        true,
                        &[],
                        None,
                        Some(&mut local),
                    )
                    .map_err(at_core)?;
                    local.finish().map_err(at_core)?;
                }
            }
        }
        Ok(())
    }
}

fn ddr_area(base: u64, len: u64) -> Option<(u64, u64)> {
    let rel = base.checked_sub(NPU40_DRAM_BASE)?;
    (len != 0
        && rel / BANK_STRIDE < NPU40_MAX_DDR_BANKS as u64
        && len <= BANK_STRIDE - rel % BANK_STRIDE)
        .then(|| (base, base + len))
}

pub(super) fn data_ranges(
    bundle: &npu40_n40::SubgraphBundle,
    mode: CoreMode,
    mut place: impl FnMut(u64) -> Result<u64>,
) -> Result<Vec<(u64, u64)>> {
    let mut ranges = Vec::new();
    for b in &bundle.static_blobs {
        if matches!(b.kind, BlobKind::Weights | BlobKind::Descriptor) {
            for addr in b.addrs_for_mode(mode) {
                let start = place(addr)?;
                let end = start.checked_add(b.data_len as u64).ok_or_else(|| {
                    ExtRuntimeError::Validation("split rows: static DDR range overflows".into())
                })?;
                ranges.push((start, end));
            }
        }
    }
    Ok(ranges)
}

fn code_load(dma: &TracedDma) -> std::result::Result<(u64, u64), String> {
    if dma.num_lines != Some(1)
        && (dma.src_stride != dma.chunk_len || dma.dst_stride != dma.chunk_len)
    {
        return Err(format!("word {}: non-contiguous IMEM load", dma.word));
    }
    let (start, end) = traced_ddr_extent(
        dma.bank_src,
        dma.src,
        dma.src_stride,
        dma.chunk_len,
        dma.num_lines,
    )?
    .filter(|&(start, end)| start < end && end - start <= MAX_STREAM_BYTES)
    .ok_or_else(|| format!("word {}: invalid IMEM load extent", dma.word))?;
    Ok((start, end - start))
}

fn trace_control(
    code: &[u8],
    role: StreamRole,
    path: &mut Vec<usize>,
) -> std::result::Result<Vec<TracedDma>, String> {
    let (dmas, _) = prefill_slot::trace(code, role, path)?;
    if let Some(word) = path.iter().find(|&&i| {
        matches!(
            npu40_n40::decode_wire_word(code[8 * i..8 * i + 8].try_into().unwrap()).0 >> 24,
            0x10..=0x1b
        )
    }) {
        return Err(format!(
            "word {word}: unexpected engine instruction in control stream"
        ));
    }
    Ok(dmas)
}

fn controller_loads(
    code: &[u8],
    entry: usize,
    path: &mut Vec<usize>,
) -> std::result::Result<[Option<(u64, u64)>; 4], String> {
    let dmas = trace_control(code, StreamRole::Stream { entry }, path)?;
    let mut loads = [None; 4];
    let mut starts = [0; 4];
    for d in &dmas {
        if starts_local_core(d) {
            let core = LOCAL_START_REGISTERS
                .iter()
                .position(|&r| Some(r) == d.dst)
                .unwrap();
            if LOCAL_START_VALUES.get(starts[core]).copied() != d.chunk_len {
                return Err(format!("word {}: wrong local start sequence", d.word));
            }
            starts[core] += 1;
        } else if starts == [0; 4]
            && (d.unit, d.bank_dst) == (0, 1)
            && let Some(dst) = d.dst
            && dst & 0x00ff_ffff == IMEM_WINDOW.start
            && let Some(slot) = loads.get_mut((dst >> 24) as usize)
            && slot.is_none()
        {
            *slot = Some(code_load(d)?);
        } else {
            return Err(format!("word {}: unexpected controller DMA", d.word));
        }
    }
    if starts != [LOCAL_START_VALUES.len(); 4] {
        return Err("controller must start each local core once".into());
    }
    Ok(loads)
}

#[derive(Clone, Copy)]
struct Gather {
    first_tile: u32,
    tiles: u32,
}

pub(super) struct Local<'a> {
    geom: Geometry,
    rows: u32,
    first_row: u32,
    first_group: u32,
    group: u32,
    end_group: u32,
    input: u64,
    output: u64,
    data: &'a [(u64, u64)],
    gathers: [Option<Gather>; ACT_SLOTS],
    tiles_seen: Vec<bool>,
    tiles_done: u32,
    committed: Option<u32>,
}

impl<'a> Local<'a> {
    fn new(geom: Geometry, worker: usize, input: u64, output: u64, data: &'a [(u64, u64)]) -> Self {
        let half = geom.rows.div_ceil(2);
        let (first_row, rows) = if worker.is_multiple_of(2) {
            (0, half)
        } else {
            (half, geom.rows - half)
        };
        let start = |w: u32| w * (geom.groups / 8) + w.min(geom.groups % 8);
        let first_group = start((worker as u32) & !1);
        let end_group = start(((worker as u32) & !1) + 2);
        Self {
            geom,
            rows,
            first_row,
            first_group,
            group: first_group,
            end_group,
            input,
            output,
            data,
            gathers: [None; ACT_SLOTS],
            tiles_seen: vec![false; geom.k_tiles as usize],
            tiles_done: 0,
            committed: None,
        }
    }

    pub(super) fn mac(
        &mut self,
        pc: usize,
        hi: u32,
        lo: u32,
        regs: &[Option<u32>; 64],
    ) -> std::result::Result<(), String> {
        let word = (u64::from(hi) << 32) | u64::from(lo);
        let arg = |i: u32| regs[((word >> (53 - i * 5)) & 31) as usize];
        if word == engine_word(4, [0, 3, 1, 0, 0, 0, 0, 0, 2, 0], 0x20)
            && self.before_gemm()
            && regs[2] == Some(0x0100_0000)
            && regs[3] == Some(2)
            && [48, 49, 55]
                .into_iter()
                .all(|r| regs[r] == Some(0x0060_0040))
            && regs[51] == Some(1)
            && regs[58] == Some(0)
            && regs[59] == Some(0x0010_0000)
            && regs[60] == Some(128)
            && regs[61] == Some(64)
        {
            return Ok(());
        }
        if arg(1) != Some(self.rows) {
            return Err(format!(
                "word {pc}: MAC_EXEC M={:?}, expected {} rows for this worker",
                arg(1),
                self.rows
            ));
        }
        let fail = || format!("word {pc}: unsupported split-row MAC geometry");
        let (Some(progress), Some(weight), Some(count), Some(src)) =
            (arg(3), arg(6), arg(8), regs[58])
        else {
            return Err(fail());
        };
        let pass = (count >> 16) + 1;
        let final_pass = progress == self.geom.k_tiles - 1;
        let line = self.rows * PLANE_ROW;
        let step = self.group - self.first_group;
        if lo & 0xff != 0
            || arg(0) != Some(0x3000 + 8 * step)
            || arg(2) != Some(2 * pass - 1)
            || arg(4) != Some(step)
            || arg(5) != Some(self.geom.k_tiles * PLANE_ROW)
            || arg(7) != Some(0)
            || arg(9) != Some(0x0001_0080)
            || count & !0x00ff_0000 != 0
            || regs[59].is_none_or(|a| !OUTPUT_SLOTS.contains(&a))
            || regs[50] != Some(u32::from(final_pass))
            || regs[60] != Some(line)
            || regs[61] != Some(line)
            || regs[63] != Some((self.rows << 16) | self.rows)
            || (progress == 0) != (self.tiles_done == 0)
            || progress >= self.geom.k_tiles
            || self.group == self.end_group
            || self.committed.is_some()
        {
            return Err(fail());
        }
        let tile_bytes = self.rows * TILE_BYTES;
        let slot = (src / ACT_SLOT_STRIDE) as usize;
        let offset = src % ACT_SLOT_STRIDE;
        let gather = self
            .gathers
            .get(slot)
            .copied()
            .flatten()
            .filter(|g| offset.is_multiple_of(tile_bytes) && offset / tile_bytes + pass <= g.tiles)
            .ok_or_else(|| format!("word {pc}: MAC reads rows that were not gathered into SRAM"))?;
        let first = gather.first_tile + offset / tile_bytes;
        let weight_mode = weight & 0xffff;
        let valid_weight = if self.geom.weight_bits == 6 {
            // Each parity stores the W4 tiles first and the W2 tiles second.
            let quarter = self.geom.k_tiles / 4;
            let part = first / quarter;
            first + pass <= (part + 1) * quarter
                && weight_mode
                    == if part.is_multiple_of(2) {
                        0x4000
                    } else {
                        0x8000
                    }
        } else {
            weight_mode
                == match self.geom.weight_bits {
                    8 => 0,
                    4 => 0x4000,
                    2 => 0x8000,
                    _ => unreachable!(),
                }
        };
        if !valid_weight {
            return Err(format!(
                "word {pc}: MAC weight width does not match @WEG layout"
            ));
        }
        for seen in &mut self.tiles_seen[first as usize..(first + pass) as usize] {
            if std::mem::replace(seen, true) {
                return Err(format!(
                    "word {pc}: MAC reads an input tile twice for one output group"
                ));
            }
        }
        self.tiles_done += pass;
        if final_pass {
            let out = regs[59].filter(|a| OUTPUT_SLOTS.contains(a));
            if self.tiles_done != self.geom.k_tiles
                || out.is_none()
                || regs[49] != out
                || regs[53] != Some(tile_bytes)
            {
                return Err(format!("word {pc}: MAC commits an incomplete output group"));
            }
            if (out.unwrap() / ACT_SLOT_STRIDE) as usize == slot {
                return Err(format!("word {pc}: MAC output slot aliases its input slot"));
            }
            self.committed = out;
            self.gathers[(out.unwrap() / ACT_SLOT_STRIDE) as usize] = None;
        }
        Ok(())
    }

    fn before_gemm(&self) -> bool {
        self.group == self.first_group
            && self.tiles_done == 0
            && self.gathers.iter().all(Option::is_none)
    }

    pub(super) fn startup_op(&self, hi: u32, lo: u32, regs: &[Option<u32>; 64]) -> bool {
        let word = (u64::from(hi) << 32) | u64::from(lo);
        self.before_gemm()
            && ((word == engine_word(5, [0, 1, 1, 4, 5, 1, 1, 0, 0, 0], 0)
                && regs[4] == Some(0x0030_0000)
                && regs[5] == Some(0x0040_0000))
                || (word == engine_word(6, [0, 1, 1, 0, 7, 0, 1, 7, 1, 0], 0x10)
                    && regs[7] == Some(0x0020_0000)))
    }

    pub(super) fn dma(&mut self, d: &TracedDma) -> std::result::Result<(), String> {
        let fail = |msg| format!("word {}: {msg}", d.word);
        let (Some(src), Some(dst), Some(ss), Some(ds), Some(len), Some(lines)) = (
            d.src,
            d.dst,
            d.src_stride,
            d.dst_stride,
            d.chunk_len,
            d.num_lines,
        ) else {
            return Err(fail("unknown DMA operand"));
        };
        let ddr = |bank, base, stride| {
            traced_ddr_extent(bank, Some(base), Some(stride), Some(len), Some(lines))
                .map_err(|msg| format!("word {}: {msg}", d.word))?
                .ok_or_else(|| fail("expected a DDR operand"))
        };
        let line = self.rows * PLANE_ROW;
        let stride = self.geom.rows * PLANE_ROW;
        let row_offset = u64::from(self.first_row * PLANE_ROW);
        match (d.unit, d.bank_src, d.bank_dst) {
            (0, 8..=15, 0) => {
                let (start, end) = ddr(d.bank_src, src, ss)?;
                // Each tile has two DDR planes. The gather takes the same rows from both.
                let first = start
                    .checked_sub(self.input + row_offset)
                    .filter(|off| off.is_multiple_of(u64::from(2 * stride)));
                if len != line
                    || ss != stride
                    || ds != line
                    || lines == 0
                    || !lines.is_multiple_of(2)
                    || first.is_none()
                    || end > self.input + u64::from(2 * stride) * u64::from(self.geom.k_tiles)
                {
                    return Err(fail("DMA_LOAD outside assigned input rows"));
                }
                let slot = (dst / ACT_SLOT_STRIDE) as usize;
                if slot >= ACT_SLOTS
                    || !dst.is_multiple_of(ACT_SLOT_STRIDE)
                    || self.committed == Some(dst)
                    || u64::from(line) * u64::from(lines) > u64::from(ACT_SLOT_BYTES)
                {
                    return Err(fail("DMA_LOAD outside an activation SRAM slot"));
                }
                self.gathers[slot] = Some(Gather {
                    first_tile: (first.unwrap() / u64::from(2 * stride)) as u32,
                    tiles: lines / 2,
                });
            }
            (1, 8..=15, 0) => {
                let (start, end) = ddr(d.bank_src, src, ss)?;
                let sram_end = u64::from(dst) + end - start;
                if start == end
                    || ss != len
                    || ds != len
                    || !self.data.iter().any(|&(lo, hi)| lo <= start && end <= hi)
                    || ![(0x0090_0000, 0x0091_0000), (0x00b0_0000, 0x00b4_0000)]
                        .iter()
                        .any(|&(lo, hi)| lo <= dst && sram_end <= hi)
                {
                    return Err(fail("DMA_LOAD outside weights or parameters"));
                }
            }
            (5, 0, 8..=15) => {
                let (start, _) = ddr(d.bank_dst, dst, ds)?;
                // The next group becomes writable only once this group's two planes are stored.
                let want = self.output + u64::from(self.group) * u64::from(2 * stride) + row_offset;
                if self.group == self.end_group
                    || start != want
                    || len != line
                    || lines != 2
                    || ss != line
                    || ds != stride
                {
                    return Err(fail("DMA_STORE outside assigned output rows or groups"));
                }
                if self.committed != Some(src) {
                    return Err(fail("DMA_STORE has no matching MAC output"));
                }
                self.group += 1;
                self.committed = None;
                self.tiles_seen.fill(false);
                self.tiles_done = 0;
            }
            _ => return Err(fail("unexpected DMA in a split-row local stream")),
        }
        Ok(())
    }

    fn finish(&self) -> std::result::Result<(), String> {
        if self.group != self.end_group || self.tiles_done != 0 {
            return Err(format!(
                "incomplete output coverage: stored {} of {} groups for this worker",
                self.group - self.first_group,
                self.end_group - self.first_group,
            ));
        }
        Ok(())
    }
}
