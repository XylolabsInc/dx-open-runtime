// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use crate::sim::{self, Decode, InputKind, Layout, Output, Program};
use dx_uapi::{
    Capabilities, CapabilitiesV2, Chain, Command, DeviceInfo, Direction, DmaBuffer, FastGraph, Plan, Request, Response,
};
use dx_uapi::{FAST_MAX_PLANS, MAX_CHAIN, MAX_OPS, PAGE, SKIP_IN, SKIP_OUT};
use dxnn::{DType, Model, Tensor};
use std::collections::BTreeMap;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};

#[cfg(test)]
#[path = "sim_tests.rs"]
mod tests;

const MEMORY_BYTES: usize = 1 << 32;
const WINDOW_START: usize = PAGE as usize;
const UNIT: usize = 64;
const CHANNELS: u32 = 3;
const MAX_SPIN_US: u32 = 2000;

pub(crate) type BufferId = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Host {
    Buffer(BufferId, usize),
    Window(usize),
}

pub(crate) fn host_page_size() -> crate::Result<u64> {
    Ok(PAGE)
}

fn invalid(field: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, format!("invalid simulated {field}"))
}

fn range(at: usize, bytes: usize, limit: usize, field: &str) -> io::Result<Range<usize>> {
    let end = at.checked_add(bytes).filter(|&end| end <= limit).ok_or_else(|| invalid(field))?;
    Ok(at..end)
}

fn low_bits(n: usize) -> u64 {
    u64::MAX.checked_shr((UNIT - n) as u32).unwrap_or(0)
}

fn set_bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let bit = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(bit)
    })
}

#[derive(Debug)]
struct Dram {
    data: DmaBuffer,
    /// One bit per unit that a transfer or a graph has written. A card holds old data in the others.
    written: DmaBuffer,
    /// Unknown bytes of written units.
    unknown: BTreeMap<usize, u64>,
}

impl Dram {
    fn new() -> io::Result<Self> {
        let written = DmaBuffer::lazy(MEMORY_BYTES / UNIT / 8)?;
        Ok(Self { data: DmaBuffer::lazy(MEMORY_BYTES)?, written, unknown: BTreeMap::new() })
    }

    fn is_written(&self, unit: usize) -> bool {
        self.written.as_slice()[unit / 8] >> (unit % 8) & 1 != 0
    }

    fn write(&mut self, area: Range<usize>, bytes: &[u8]) {
        self.data.as_mut_slice()[area.clone()].copy_from_slice(bytes);
        let units = area.start / UNIT..area.end.div_ceil(UNIT);
        self.unknown
            .extract_if(units, |&unit, mask| {
                *mask &= !Self::covered(unit, &area);
                *mask == 0
            })
            .for_each(drop);
        if area.is_empty() {
            return;
        }
        for unit in [area.start / UNIT, (area.end - 1) / UNIT] {
            let rest = !Self::covered(unit, &area);
            if rest != 0 && !self.is_written(unit) {
                self.unknown.insert(unit, rest);
            }
        }
        for unit in area.start / UNIT..area.end.div_ceil(UNIT) {
            self.written.as_mut_slice()[unit / 8] |= 1 << (unit % 8);
        }
    }

    fn covered(unit: usize, area: &Range<usize>) -> u64 {
        let at = unit * UNIT;
        let lo = area.start.saturating_sub(at).min(UNIT);
        let hi = area.end.saturating_sub(at).min(UNIT);
        low_bits(hi) & !low_bits(lo)
    }

    fn unknown(&self, area: Range<usize>) -> impl Iterator<Item = (usize, u64)> + '_ {
        let units = area.start / UNIT..area.end.div_ceil(UNIT);
        let unwritten = units.clone().filter(|&unit| !self.is_written(unit)).map(|unit| (unit, u64::MAX));
        let partial = self.unknown.range(units).map(|(&unit, &mask)| (unit, mask));
        unwritten.chain(partial).filter_map(move |(unit, mask)| {
            let mask = mask & Self::covered(unit, &area);
            (mask != 0).then_some((unit - area.start / UNIT, mask))
        })
    }

    fn write_output(&mut self, area: Range<usize>, output: &Output) {
        self.write(area.clone(), &output.bytes);
        let bytes = self.data.as_mut_slice()[area.clone()].as_chunks_mut::<UNIT>().0;
        for (i, (bytes, &mask)) in bytes.iter_mut().zip(&output.unknown).enumerate() {
            match mask {
                0 => continue,
                u64::MAX => bytes.fill(0xff),
                _ => set_bits(mask).for_each(|bit| bytes[bit] = 0xff),
            }
            self.unknown.insert(area.start / UNIT + i, mask);
        }
    }
}

#[derive(Debug)]
struct Buffer {
    data: DmaBuffer,
    registered: Option<(usize, Direction)>,
}

#[derive(Debug, Default)]
struct HostMemory {
    window: Option<DmaBuffer>,
    buffers: Vec<Buffer>,
}

impl HostMemory {
    fn slices(&self, host: Host) -> Option<(&[u8], usize)> {
        match host {
            Host::Window(at) => Some((self.window.as_ref()?.as_slice(), at)),
            Host::Buffer(id, at) => Some((self.buffers.get(id)?.data.as_slice(), at)),
        }
    }

    fn read(&self, host: Host, bytes: usize) -> io::Result<&[u8]> {
        let (data, at) = self.slices(host).ok_or_else(|| invalid("host buffer"))?;
        Ok(&data[range(at, bytes, data.len(), "host range")?])
    }

    fn write(&mut self, host: Host, bytes: &[u8]) -> io::Result<()> {
        let (data, at) = match host {
            Host::Window(at) => (self.window.as_mut().map(DmaBuffer::as_mut_slice), at),
            Host::Buffer(id, at) => (self.buffers.get_mut(id).map(|b| b.data.as_mut_slice()), at),
        };
        let data = data.ok_or_else(|| invalid("host buffer"))?;
        let area = range(at, bytes.len(), data.len(), "host range")?;
        data[area].copy_from_slice(bytes);
        Ok(())
    }

    fn check_registered(&self, host: Host, bytes: usize, dir: Direction) -> io::Result<()> {
        if let Host::Buffer(id, at) = host {
            let (size, _) = self
                .buffers
                .get(id)
                .and_then(|b| b.registered)
                .filter(|&(_, d)| d == dir)
                .ok_or_else(|| invalid("registered buffer direction or ID"))?;
            range(at, bytes, size, "registered buffer range")?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct GraphMeta {
    path: PathBuf,
    input_kind: InputKind,
    fast: FastGraph,
    outputs: Vec<Tensor>,
}

fn graph_error(cmd_offset: usize, meta: Option<&GraphMeta>, reason: impl std::fmt::Display) -> io::Error {
    match meta {
        Some(meta) => io::Error::other(format!("simulated graph {}: {reason}", meta.path.display())),
        None => io::Error::other(format!("simulated graph at cmd_offset {cmd_offset:#x}: {reason}")),
    }
}

fn first_unknown(output: &Output, area: Range<usize>) -> Option<usize> {
    let first = area.start / UNIT;
    output.unknown[first..area.end.div_ceil(UNIT)].iter().enumerate().find_map(|(i, &mask)| {
        let unit = first + i;
        let unknown = mask & Dram::covered(unit, &area);
        (unknown != 0).then(|| unit * UNIT + unknown.trailing_zeros() as usize)
    })
}

impl GraphMeta {
    fn check_output(&self, output: &Output, limit: usize) -> io::Result<()> {
        for tensor in &self.outputs {
            let width = tensor.channels * tensor.element_bytes();
            for row in 0..tensor.batch * tensor.rows {
                let start = tensor.offset as usize + row * tensor.stride;
                if start >= limit {
                    break;
                }
                if let Some(byte) = first_unknown(output, start..(start + width).min(limit)) {
                    return Err(io::Error::other(format!(
                        "OUTPUT tensor {:?} is unknown at byte {byte:#x}",
                        tensor.name
                    )));
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct GraphCall {
    original: u32,
    commands: Range<usize>,
    weights: Range<usize>,
    output_offset: usize,
    output_bytes: usize,
}

#[derive(Clone, Debug)]
struct Execution {
    input: Range<usize>,
    output: Range<usize>,
    upload: Option<Host>,
    download: Option<(Host, Range<usize>)>,
    graphs: Vec<GraphCall>,
}

#[derive(Debug)]
struct CachedProgram {
    bytes: Vec<u8>,
    layout: Layout,
    program: Arc<dyn Program>,
    inf_us: u32,
}

impl CachedProgram {
    fn decode(decode: Decode, bytes: &[u8], layout: Layout) -> io::Result<Self> {
        let program = decode(bytes, layout)?;
        Ok(Self { bytes: bytes.to_vec(), layout, inf_us: program.estimated_us(), program })
    }
}

struct Job<'a> {
    graph: &'a GraphCall,
    meta: Option<&'a GraphMeta>,
    program: Arc<dyn Program>,
    weights: &'a [u8],
    input: &'a [u8],
    unknown: &'a [u64],
    output_extent: usize,
    inf_us: u32,
}

impl Job<'_> {
    fn run(&self) -> io::Result<(Output, u32)> {
        let error = |e: io::Error| graph_error(self.graph.commands.start, self.meta, e);
        let output = self.program.run(self.weights, self.input, self.unknown).map_err(error)?;
        if output.bytes.len() != self.output_extent || output.unknown.len() != self.output_extent / UNIT {
            return Err(error(invalid("engine OUTPUT size or unknown mask")));
        }
        // Arena lists without tensor metadata may leave padding unwritten.
        if let Some(meta) = self.meta {
            meta.check_output(&output, self.graph.output_bytes).map_err(error)?;
        }
        Ok((output, self.inf_us))
    }
}

#[derive(Debug)]
pub(crate) struct OsDevice {
    dram: Dram,
    host: HostMemory,
    graphs: BTreeMap<u32, GraphMeta>,
    plans: BTreeMap<u32, Arc<Execution>>,
    programs: BTreeMap<(usize, usize), CachedProgram>,
    decode: Decode,
    in_flight: Option<u32>,
    threads: usize,
}

impl OsDevice {
    pub fn open(_path: &Path) -> io::Result<Self> {
        let decode = sim::decoder()?;
        let threads = match std::env::var_os("DX_SIM_THREADS") {
            Some(n) => n
                .to_str()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n != 0)
                .ok_or_else(|| invalid("DX_SIM_THREADS (expected a positive integer)"))?,
            None => std::thread::available_parallelism().map_or(1, usize::from),
        };
        let dram = Dram::new()?;
        static BANNER: Once = Once::new();
        BANNER.call_once(|| {
            eprintln!("dx-rt: using host simulation. NPU times are estimates. Wall times are simulator times.")
        });
        Ok(Self {
            dram,
            host: HostMemory::default(),
            graphs: BTreeMap::new(),
            plans: BTreeMap::new(),
            programs: BTreeMap::new(),
            decode,
            in_flight: None,
            threads,
        })
    }

    pub fn remember_graph(&mut self, path: &Path, model: &Model, fast: FastGraph) {
        let tensor = &model.inputs[0];
        let input_kind = match tensor.dtype {
            DType::F32 => InputKind::F32,
            DType::I8 => InputKind::I8,
            DType::U8 => {
                InputKind::U8 { padded_rgb_width: (tensor.stride != tensor.channels).then(|| tensor.shape[2] as usize) }
            }
        };
        self.graphs.insert(
            fast.cmd_offset,
            GraphMeta { path: path.to_path_buf(), input_kind, fast, outputs: model.outputs.clone() },
        );
    }

    /// The packed list keeps the original graph's INPUT dtype and output tensors.
    pub fn remember_packed_graph(&mut self, cmd_offset: u32, original: u32) -> io::Result<()> {
        let meta = self.graphs.get(&original).ok_or_else(|| invalid("missing original packed graph metadata"))?;
        self.graphs.insert(cmd_offset, meta.clone());
        Ok(())
    }

    pub fn try_lock(&self) -> io::Result<()> {
        Ok(())
    }

    pub fn identify(&self) -> io::Result<DeviceInfo> {
        Ok(DeviceInfo { variant: 202, mem_size: MEMORY_BYTES as u64, num_dma_ch: CHANNELS, ..DeviceInfo::default() })
    }

    pub fn recovery(&self) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "RECOVERY requires a DX-M1 card"))
    }

    pub fn schedule(&self, sub_cmd: i32, _bound: u32) -> io::Result<()> {
        if !matches!(sub_cmd, dx_uapi::SCHEDULE_ADD | dx_uapi::SCHEDULE_REMOVE) {
            return Err(invalid("SCHEDULE subcommand"));
        }
        Ok(())
    }

    pub fn fast_caps(&self) -> io::Result<Capabilities> {
        Ok(Capabilities {
            version: dx_uapi::FAST_VERSION,
            max_ops: MAX_OPS as u32,
            max_plans: FAST_MAX_PLANS,
            max_mapping: dx_uapi::FAST_MAX_MAPPING,
            max_spin_us: MAX_SPIN_US,
            channels: CHANNELS,
        })
    }

    pub fn fast_caps_v2(&self) -> io::Result<CapabilitiesV2> {
        Ok(CapabilitiesV2 {
            version: dx_uapi::EXTENSION_VERSION,
            features: dx_uapi::FEATURE_ASYNC | dx_uapi::FEATURE_CHAIN,
            max_mapping: dx_uapi::FAST_V2_MAX_MAPPING,
            max_chain: MAX_CHAIN as u32,
            ..CapabilitiesV2::default()
        })
    }

    pub fn map_window(&mut self, bytes: usize) -> io::Result<()> {
        self.ensure_idle()?;
        if self.host.window.is_some()
            || !(WINDOW_START..=dx_uapi::FAST_V2_MAX_MAPPING as usize).contains(&bytes)
            || !bytes.is_multiple_of(WINDOW_START)
        {
            return Err(invalid("window size"));
        }
        self.host.window = Some(DmaBuffer::lazy(bytes)?);
        Ok(())
    }

    pub fn window_len(&self) -> usize {
        self.host.window.as_ref().map_or(0, DmaBuffer::len)
    }

    pub fn window(&self) -> &[u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.host.window.as_ref().map_or(&[], DmaBuffer::as_slice)
    }

    pub fn window_mut(&mut self) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.host.window.as_mut().map_or(&mut [], DmaBuffer::as_mut_slice)
    }

    pub fn alloc(&mut self, bytes: usize) -> io::Result<BufferId> {
        self.host.buffers.push(Buffer { data: DmaBuffer::new(bytes)?, registered: None });
        Ok(self.host.buffers.len() - 1)
    }

    pub fn register(&mut self, id: BufferId, bytes: usize, dir: Direction) -> io::Result<()> {
        self.ensure_idle()?;
        let buffer = self.host.buffers.get_mut(id).ok_or_else(|| invalid("host buffer"))?;
        if self.host.window.is_some() || bytes == 0 || bytes > buffer.data.len() || buffer.registered.is_some() {
            return Err(invalid("buffer registration"));
        }
        buffer.registered = Some((bytes, dir));
        Ok(())
    }

    pub fn release(&mut self, id: BufferId, _registered: Option<(usize, Direction)>) -> io::Result<()> {
        self.ensure_idle()?;
        if self.host.window.is_some() {
            return Err(io::Error::from_raw_os_error(libc::EBUSY));
        }
        self.host.buffers[id] = Buffer { data: DmaBuffer::empty(), registered: None };
        Ok(())
    }

    pub fn buffer(&self, id: BufferId) -> &[u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.host.buffers[id].data.as_slice()
    }

    pub fn buffer_mut(&mut self, id: BufferId) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.host.buffers[id].data.as_mut_slice()
    }

    pub fn write_mem_from(&mut self, src: &[u8], base: u64, offset: u32) -> io::Result<()> {
        self.ensure_idle()?;
        self.dram.write(Self::transfer_range(base, offset, src.len())?, src);
        Ok(())
    }

    pub fn write_mem(&mut self, host: Host, base: u64, offset: u32, bytes: u32) -> io::Result<()> {
        self.ensure_idle()?;
        let src = self.host.read(host, bytes as usize)?;
        self.dram.write(Self::transfer_range(base, offset, src.len())?, src);
        Ok(())
    }

    pub fn read_mem(&mut self, host: Host, base: u64, offset: u32, bytes: u32) -> io::Result<()> {
        self.ensure_idle()?;
        let area = Self::transfer_range(base, offset, bytes as usize)?;
        self.host.write(host, &self.dram.data.as_slice()[area])
    }

    fn transfer_range(base: u64, offset: u32, bytes: usize) -> io::Result<Range<usize>> {
        if base != 0 || bytes == 0 {
            return Err(invalid("device transfer base or size"));
        }
        range(offset as usize, bytes, MEMORY_BYTES, "device transfer range")
    }

    fn configure(&self, plan: &Plan, io: Option<(Host, Host)>, original: Option<u32>) -> io::Result<Execution> {
        let count = plan.count as usize;
        if !(1..=MAX_OPS).contains(&count)
            || (original.is_some() && count != 1)
            || plan.flags & !(SKIP_IN | SKIP_OUT) != 0
        {
            return Err(invalid("plan count or flags"));
        }
        let (at, bytes) = (plan.input_offset as usize, plan.input_bytes as usize);
        if at < WINDOW_START || bytes == 0 || !at.is_multiple_of(UNIT) || !bytes.is_multiple_of(UNIT) {
            return Err(invalid("plan INPUT offset or size"));
        }
        let input = range(at, bytes, MEMORY_BYTES, "plan INPUT range")?;
        let (src, dst) = io.unwrap_or((Host::Window(WINDOW_START), Host::Window(WINDOW_START + bytes)));
        let mut graphs = Vec::with_capacity(count);
        let mut out = input.end;
        for g in &plan.graph[..count] {
            let original = original.unwrap_or(g.cmd_offset);
            let meta = self.graphs.get(&original);
            let error = |field| graph_error(g.cmd_offset as usize, meta, field);
            for (field, valid) in [
                ("missing graph metadata", count > 1 || meta.is_some()),
                ("invalid command count or offset", g.commands > 0 && g.cmd_offset.is_multiple_of(UNIT as u32)),
                ("invalid WEIGHT size or offset", g.weight_bytes > 0 && g.weight_offset.is_multiple_of(UNIT as u32)),
                (
                    "invalid OUTPUT size or arena",
                    (1..=g.output_arena).contains(&g.output_bytes) && g.output_arena.is_multiple_of(UNIT as u32),
                ),
            ] {
                if !valid {
                    return Err(error(field));
                }
            }
            let checked = |at, len, field| {
                range(at, len, MEMORY_BYTES, field).map_err(|e| graph_error(g.cmd_offset as usize, meta, e))
            };
            let output = checked(out, g.output_arena as usize, "OUTPUT range")?;
            graphs.push(GraphCall {
                original,
                output_bytes: g.output_bytes as usize,
                output_offset: out,
                commands: checked(
                    g.cmd_offset as usize,
                    g.commands as usize * crate::COMMAND_BYTES as usize,
                    "command range",
                )?,
                weights: checked(g.weight_offset as usize, g.weight_bytes as usize, "WEIGHT range")?,
            });
            out = output.end;
        }
        for g in &graphs {
            for (field, span) in [("command", &g.commands), ("WEIGHT", &g.weights)] {
                if span.start < out && input.start < span.end {
                    return Err(graph_error(
                        g.commands.start,
                        self.graphs.get(&g.original),
                        format_args!("{field} range overlaps plan I/O"),
                    ));
                }
            }
        }
        let last = &graphs[count - 1];
        let upload = (plan.flags & SKIP_IN == 0).then_some(src);
        let download = (plan.flags & SKIP_OUT == 0).then_some((dst, input.end..last.output_offset + last.output_bytes));
        if let Some(host) = upload {
            self.host.read(host, bytes)?;
        }
        if let Some((host, area)) = &download {
            self.host.read(*host, area.len())?;
        }
        Ok(Execution { output: input.end..out, input, upload, download, graphs })
    }

    pub fn install_plan(&mut self, plan: &Plan, io: Option<(Host, Host)>) -> io::Result<()> {
        self.install(plan, io, None)
    }

    pub fn install_bound_plan(&mut self, plan: &Plan, io: Option<(Host, Host)>, original: u32) -> io::Result<()> {
        self.install(plan, io, Some(original))
    }

    fn install(&mut self, plan: &Plan, io: Option<(Host, Host)>, original: Option<u32>) -> io::Result<()> {
        self.ensure_idle()?;
        if plan.slot >= FAST_MAX_PLANS || plan.spin_us > MAX_SPIN_US || self.window_len() == 0 {
            return Err(invalid("plan slot, spin budget or window"));
        }
        let spec = self.configure(plan, io, original)?;
        if let Some(host) = spec.upload {
            self.host.check_registered(host, spec.input.len(), Direction::HostToCard)?;
        }
        if let Some((host, area)) = &spec.download {
            self.host.check_registered(*host, area.len(), Direction::CardToHost)?;
        }
        self.plans.insert(plan.slot, Arc::new(spec));
        Ok(())
    }

    fn execute(&mut self, spec: &Execution) -> io::Result<Vec<(Output, u32)>> {
        if let Some(host) = spec.upload {
            self.dram.write(spec.input.clone(), self.host.read(host, spec.input.len())?);
        }
        let mut unknown = Vec::new();
        for (unit, mask) in self.dram.unknown(spec.input.clone()) {
            if unknown.is_empty() {
                unknown.resize(spec.input.len().div_ceil(UNIT), 0);
            }
            unknown[unit] = mask;
        }
        let data = self.dram.data.as_slice();
        let jobs = spec
            .graphs
            .iter()
            .map(|g| {
                let meta = self.graphs.get(&g.original);
                if self.dram.unknown(g.commands.clone()).next().is_some() {
                    return Err(graph_error(g.commands.start, meta, "command stream contains unknown bytes"));
                }
                if self.dram.unknown(g.weights.clone()).next().is_some() {
                    return Err(graph_error(g.commands.start, meta, "WEIGHT contains unknown bytes"));
                }
                // Packed arena lists can read anywhere in the plan's INPUT and use scratch
                // behind the group's outputs. Unnamed arena lists use FP32 INPUT.
                let layout = Layout {
                    input_kind: meta.map_or(InputKind::F32, |m| m.input_kind),
                    input_bytes: spec.input.len(),
                    output_bytes: spec.output.end - g.output_offset,
                    weight_bytes: g.weights.len(),
                };
                let bytes = &data[g.commands.clone()];
                let key = (g.commands.start, g.commands.len());
                let cached = match self.programs.entry(key) {
                    std::collections::btree_map::Entry::Occupied(entry)
                        if entry.get().layout == layout && entry.get().bytes == bytes =>
                    {
                        entry.into_mut()
                    }
                    entry => entry
                        .insert_entry(
                            CachedProgram::decode(self.decode, bytes, layout)
                                .map_err(|e| graph_error(g.commands.start, meta, e))?,
                        )
                        .into_mut(),
                };
                Ok(Job {
                    graph: g,
                    meta,
                    program: Arc::clone(&cached.program),
                    inf_us: cached.inf_us,
                    output_extent: layout.output_bytes,
                    weights: &data[g.weights.clone()],
                    input: &data[spec.input.clone()],
                    unknown: &unknown,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        run_jobs(&jobs, self.threads)
    }

    fn dispatch(&mut self, spec: &Execution) -> io::Result<Vec<u32>> {
        let mut results = self.execute(spec)?.into_iter();
        let (mut output, us) = results.next().expect("nonempty execution plan");
        let mut times = Vec::with_capacity(spec.graphs.len());
        times.push(us);
        for (g, (result, us)) in spec.graphs.iter().skip(1).zip(results) {
            let at = g.output_offset - spec.output.start;
            if let Some(byte) = merge_output(&mut output, at, &result) {
                return Err(graph_error(
                    g.commands.start,
                    self.graphs.get(&g.original),
                    format_args!("OUTPUT overlaps another member at device offset {:#x}", spec.output.start + byte),
                ));
            }
            times.push(us);
        }
        self.dram.write_output(spec.output.clone(), &output);
        if let Some((host, area)) = &spec.download {
            self.host.write(*host, &self.dram.data.as_slice()[area.clone()])?;
        }
        Ok(times)
    }

    pub fn run_legacy(
        &mut self,
        cmd: Command,
        req: &Request,
        input: Host,
        output: Host,
    ) -> Result<Response, (Command, io::Error)> {
        (|| {
            self.ensure_idle()?;
            let flags = match cmd {
                Command::WriteInputDmaCh0 => 0,
                Command::NpuRunReq => SKIP_IN,
                _ => return Err(invalid("legacy submission command")),
            };
            if req.model_cmds2 != 0
                || req.input.base != 0
                || req.output.base != 0
                || u64::from(req.output.offset) != u64::from(req.input.offset) + u64::from(req.input.size)
            {
                return Err(invalid("legacy request graph count or buffer address"));
            }
            let meta = self.graphs.get(&req.cmd_offset).ok_or_else(|| invalid("legacy graph command address"))?;
            let mut plan = Plan {
                count: 1,
                flags,
                input_offset: req.input.offset,
                input_bytes: req.input.size,
                ..Plan::default()
            };
            plan.graph[0] = FastGraph {
                commands: req.model_cmds,
                weight_offset: req.weight_offset,
                output_bytes: req.output.size,
                ..meta.fast
            };
            let spec = self.configure(&plan, Some((input, output)), None)?;
            let inf_time = self.dispatch(&spec)?[0];
            Ok(Response { req_id: req.req_id, inf_time, proc_id: std::process::id(), ..Response::default() })
        })()
        .map_err(|e| (cmd, e))
    }

    fn plan(&self, slot: u32) -> io::Result<Arc<Execution>> {
        self.plans.get(&slot).cloned().ok_or_else(|| invalid("uninstalled plan slot"))
    }

    pub fn exec(&mut self, slot: u32, batch: bool) -> io::Result<()> {
        self.ensure_idle()?;
        let spec = self.plan(slot)?;
        if batch != (spec.graphs.len() > 1) {
            return Err(invalid("plan count for EXEC_SYNC or EXEC_BATCH"));
        }
        let times = self.dispatch(&spec)?;
        self.complete(&times);
        Ok(())
    }

    pub fn exec_chain(&mut self, chain: &Chain) -> io::Result<()> {
        self.ensure_idle()?;
        let count = chain.count as usize;
        if !(2..=MAX_CHAIN).contains(&count) {
            return Err(invalid("chain count"));
        }
        let specs = chain.slots[..count].iter().map(|&slot| self.plan(slot)).collect::<io::Result<Vec<_>>>()?;
        for (i, spec) in specs.iter().enumerate() {
            if spec.graphs.len() != 1
                || spec.upload.is_some() != (i == 0)
                || spec.download.is_some() != (i + 1 == count)
            {
                return Err(invalid("chain plan count or SKIP_IN/SKIP_OUT flags"));
            }
            if let Some(next) = specs.get(i + 1)
                && (next.input.start != spec.graphs[0].output_offset || next.input.len() != spec.graphs[0].output_bytes)
            {
                return Err(invalid("chain INPUT/OUTPUT boundary"));
            }
        }
        let mut times = Vec::with_capacity(count);
        for spec in &specs {
            times.extend(self.dispatch(spec)?);
        }
        self.complete(&times);
        Ok(())
    }

    fn complete(&mut self, times: &[u32]) {
        let records = self.window_mut().as_chunks_mut::<{ size_of::<Response>() }>().0;
        for (i, (&inf_time, record)) in times.iter().zip(records).enumerate() {
            record.fill(0);
            record[0..4].copy_from_slice(&(i as u32 + 1).to_ne_bytes());
            record[4..8].copy_from_slice(&inf_time.to_ne_bytes());
            record[20..24].copy_from_slice(&std::process::id().to_ne_bytes());
            record[28..32].copy_from_slice(&(i as u32 % CHANNELS).to_ne_bytes());
        }
    }

    pub fn in_flight(&self) -> Option<u32> {
        self.in_flight
    }

    fn ensure_idle(&self) -> io::Result<()> {
        if self.in_flight.is_some() {
            return Err(io::Error::new(io::ErrorKind::WouldBlock, "DMA plan in flight"));
        }
        Ok(())
    }

    pub fn exec_submit(&mut self, slot: u32) -> io::Result<()> {
        self.ensure_idle()?;
        let spec = self.plan(slot)?;
        let times = self.dispatch(&spec)?;
        self.complete(&times);
        self.in_flight = Some(slot);
        Ok(())
    }

    pub fn exec_wait(&mut self, slot: u32) -> io::Result<()> {
        if self.in_flight != Some(slot) {
            return Err(invalid("in-flight plan slot"));
        }
        self.in_flight = None;
        Ok(())
    }

    pub fn submit(&mut self, slot: u32) -> io::Result<SimSubmitted<'_>> {
        self.exec_submit(slot)?;
        Ok(SimSubmitted { device: self, slot })
    }
}

// Merge independent members. An unknown byte may be unwritten, so only known bytes
// can replace the accumulated output. Both lists may use scratch behind all outputs.
// Limits for lists without graph metadata, which no caller creates today: unknown bytes hide an
// overlap here, and an unknown output reaches the host as 0xff without an error.
fn merge_output(output: &mut Output, at: usize, next: &Output) -> Option<usize> {
    let bytes = output.bytes[at..].as_chunks_mut::<UNIT>().0.iter_mut().zip(next.bytes.as_chunks::<UNIT>().0);
    let masks = output.unknown[at / UNIT..].iter_mut().zip(&next.unknown);
    for (i, ((dst, src), (old, &new))) in bytes.zip(masks).enumerate() {
        let overlap = !(*old | new);
        if overlap != 0 {
            return Some(at + i * UNIT + overlap.trailing_zeros() as usize);
        }
        match new {
            u64::MAX => continue,
            0 => dst.copy_from_slice(src),
            _ => set_bits(!new).for_each(|bit| dst[bit] = src[bit]),
        }
        *old &= new;
    }
    None
}

fn run_jobs(jobs: &[Job<'_>], threads: usize) -> io::Result<Vec<(Output, u32)>> {
    let run = |jobs: &[Job<'_>]| jobs.iter().map(Job::run).collect::<io::Result<Vec<_>>>();
    if jobs.len() <= 1 || threads == 1 {
        return run(jobs);
    }
    std::thread::scope(|scope| {
        let workers = jobs
            .chunks(jobs.len().div_ceil(threads))
            .map(|chunk| std::thread::Builder::new().spawn_scoped(scope, move || run(chunk)))
            .collect::<io::Result<Vec<_>>>()?;
        let mut results = Vec::with_capacity(jobs.len());
        for worker in workers {
            results.extend(worker.join().map_err(|_| io::Error::other("simulation worker panicked"))??);
        }
        Ok(results)
    })
}

pub(crate) struct SimSubmitted<'a> {
    device: &'a mut OsDevice,
    slot: u32,
}

impl SimSubmitted<'_> {
    pub fn wait(self) -> io::Result<()> {
        self.device.exec_wait(self.slot)
    }
}

impl Drop for SimSubmitted<'_> {
    fn drop(&mut self) {
        if self.device.in_flight() == Some(self.slot) {
            let _ = self.device.exec_wait(self.slot);
        }
    }
}
