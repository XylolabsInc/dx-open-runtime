// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use dx_uapi::{
    Capabilities, CapabilitiesV2, Chain, Command, DeviceInfo, Direction, DmaBuffer, PAGE, Plan, Request, Response,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub(crate) const MEM_SIZE: u64 = 256 * PAGE;

pub(crate) fn host_page_size() -> crate::Result<u64> {
    Ok(PAGE)
}

type EvalFn = Box<dyn FnMut(u32, &[u8], &mut [u8]) + Send>;

thread_local! {
    static CARD: RefCell<Option<Arc<Mutex<MockCard>>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Open,
    Close,
    Message(Command, i32),
    FastCaps,
    Map,
    InstallPlan,
    Exec,
    ExecSubmit,
    ExecWait,
}

/// Lifecycle events observed during `MockDevice::drop`, mirroring `dx_uapi::Device` (`os.rs:196-213`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropEvent {
    /// Production `EXEC_WAIT` retry in `dx_uapi::Device::drop` while fd, window, and buffers are owned.
    RetryWait { slot: u32, window_owned: bool, buffers_owned: bool, file_open: bool, succeeded: bool },
    /// Coherent window unmapped (`Window::drop`) before fd close, while registered buffers stay owned.
    UnmapWindow { buffers_owned: bool, file_open: bool },
    /// Descriptor closed (`OwnedFd::drop`) while registered host DMA buffers are still owned.
    Close { buffers_owned: bool },
    /// Registered host DMA buffers freed (`Vec<DmaBuffer>::drop`) strictly after descriptor close.
    FreeBuffers { count: usize },
}

pub struct MockCard {
    pub memory: Vec<u8>,
    pub uploads: Vec<(u32, Vec<u8>)>,
    pub calls: Vec<Call>,
    pub drop_events: Vec<DropEvent>,
    pub executed_slots: Vec<u32>,
    /// First weight byte of every graph in each executed plan, read from card memory in plan order.
    pub executed_weights: Vec<Vec<u8>>,
    pub ext_probes_before_upload: usize,
    pub ext_probes_after_upload: usize,
    pub fast_caps_supported: bool,
    pub max_v1_mapping: u32,
    pub max_v2_mapping: u32,
    pub max_alloc_window: Option<usize>,
    pub fail_alloc_after: Option<usize>,
    pub fail_registration: Option<(usize, i32)>,
    /// `RLIMIT_MEMLOCK` in bytes: the driver refuses registrations beyond it with ENOMEM.
    pub memlock: Option<usize>,
    /// Bytes registered now, rounded up to pages.
    pub registered_bytes: usize,
    /// The driver refuses the next unregister with this errno.
    pub fail_unregister: Option<i32>,
    pub async_features: u32,
    pub exec_inf_us: Option<u32>,
    pub fail_next_wait: bool,
    pub fail_waits_remaining: usize,
    /// Batch member whose completion record reports a failure.
    pub bad_member: Option<usize>,
    pub skip_result: Option<usize>,
    /// Batch member whose completion record repeats the request ID of the member before it.
    pub repeat_id: Option<usize>,
    /// Window plans go through device memory: the input is copied in, every graph fills its output with FP32
    /// values made from its input and WEIGHT offset, and the outputs are copied back.
    pub device_memory: bool,
    /// With `device_memory`: the graphs of a plan run side by side and follow the command lists the plan names.
    /// Verifies XOR checksums, primary and slot-2 loads/stores, second-operand OUTPUT loads, strided segments,
    /// scratch write/read-back ownership, and cross-member byte overlap.
    pub follow_lists: bool,
    /// The next runs of this graph (by WEIGHT offset) write only this many output bytes.
    pub short_write: Option<(u32, usize)>,
    pub eval: Option<EvalFn>,
    open_files: usize,
    mapped: bool,
}

impl std::fmt::Debug for MockCard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MockCard")
            .field("mem_len", &self.memory.len())
            .field("uploads", &self.uploads.len())
            .field("calls", &self.calls)
            .field("drop_events", &self.drop_events)
            .field("ext_probes_before_upload", &self.ext_probes_before_upload)
            .field("ext_probes_after_upload", &self.ext_probes_after_upload)
            .field("fast_caps_supported", &self.fast_caps_supported)
            .field("max_v1_mapping", &self.max_v1_mapping)
            .field("max_v2_mapping", &self.max_v2_mapping)
            .field("async_features", &self.async_features)
            .field("exec_inf_us", &self.exec_inf_us)
            .field("open_files", &self.open_files)
            .field("mapped", &self.mapped)
            .finish()
    }
}

/// Scoped guard that uninstalls the thread-local [`MockCard`] on drop.
#[derive(Debug)]
pub struct MockGuard {
    _private: (),
}

impl Drop for MockGuard {
    fn drop(&mut self) {
        CARD.with(|current| {
            current.replace(None);
        });
    }
}

impl MockCard {
    fn new_arc(mem_size: u64, max_v2_mapping: u32) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            memory: vec![0; mem_size as usize],
            uploads: Vec::new(),
            calls: Vec::new(),
            drop_events: Vec::new(),
            executed_slots: Vec::new(),
            executed_weights: Vec::new(),
            ext_probes_before_upload: 0,
            ext_probes_after_upload: 0,
            fast_caps_supported: true,
            max_v1_mapping: dx_uapi::FAST_MAX_MAPPING,
            max_v2_mapping,
            max_alloc_window: None,
            fail_alloc_after: None,
            fail_registration: None,
            memlock: None,
            registered_bytes: 0,
            fail_unregister: None,
            async_features: 0,
            exec_inf_us: None,
            fail_next_wait: false,
            fail_waits_remaining: 0,
            bad_member: None,
            skip_result: None,
            repeat_id: None,
            device_memory: false,
            follow_lists: false,
            short_write: None,
            eval: None,
            open_files: 0,
            mapped: false,
        }))
    }

    pub fn fresh() -> Arc<Mutex<Self>> {
        Self::fresh_with_mem(MEM_SIZE, 0)
    }

    pub fn fresh_with_mem(mem_size: u64, max_v2_mapping: u32) -> Arc<Mutex<Self>> {
        let card = Self::new_arc(mem_size, max_v2_mapping);
        CARD.with(|current| current.replace(Some(Arc::clone(&card))));
        card
    }

    /// Install a fresh mock card on the current thread and clear it automatically when the guard drops.
    pub fn install(mem_size: u64, max_v2_mapping: u32) -> (Arc<Mutex<Self>>, MockGuard) {
        let card = Self::fresh_with_mem(mem_size, max_v2_mapping);
        (card, MockGuard { _private: () })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BufferId(usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Host {
    Buffer(BufferId, usize),
    Window(usize),
}

#[derive(Clone, Debug)]
struct InstalledSlot {
    flags: u32,
    input: Host,
    input_bytes: usize,
    output: Host,
    output_bytes: usize,
    input_offset: usize,
    graphs: Vec<dx_uapi::FastGraph>,
}

/// A file on the mock card. Card memory persists across file lifetimes.
#[derive(Debug)]
pub(crate) struct MockDevice {
    card: Arc<Mutex<MockCard>>,
    window: Vec<u8>,
    buffers: Vec<DmaBuffer>,
    installed: BTreeMap<u32, InstalledSlot>,
    in_flight: Option<u32>,
}

/// The device side of [`MockCard::follow_lists`]. Checks record XOR checksums, executes slot-1 and slot-2
/// primary loads (`134`/`219`), second-operand OUTPUT loads (`126`/`211`), and OUTPUT stores (`139`/`224`)
/// with strided segments (`count`, `stride`, `len`). Refuses cross-member byte overlap and OUTPUT/scratch
/// loads that read unwritten or another member's bytes.
fn follow_lists(card: &mut MockCard, s: &InstalledSlot) -> io::Result<()> {
    let word = |m: &[u8], at: usize| u32::from_le_bytes(m[at..at + 4].try_into().unwrap());
    let in_start = s.input_offset;
    let in_end = in_start + s.input_bytes;
    let out_start = in_end;
    let total_arena: usize = s.graphs.iter().map(|g| g.output_arena as usize).sum();
    let out_end = out_start
        .checked_add(total_arena)
        .filter(|&end| end <= card.memory.len())
        .ok_or_else(|| io::Error::other("mock plan OUTPUT exceeds card memory"))?;
    let mut written_by: Vec<Option<usize>> = vec![None; total_arena];
    let mut member_out = out_start;

    for (member_idx, g) in s.graphs.iter().enumerate() {
        let weight_at = g.weight_offset as usize;
        let w_bias = f32::from(u16::from_le_bytes([card.memory[weight_at], card.memory[weight_at + 1]]));
        let own = (g.output_bytes as usize).next_multiple_of(64);
        let mut x: Option<f32> = None;

        for c in 0..g.commands as usize {
            let rec_at = g.cmd_offset as usize + 960 * c;
            let mut w = [0u32; 240];
            for (i, dst) in w.iter_mut().enumerate() {
                *dst = word(&card.memory, rec_at + 4 * i);
            }
            let checksum = w[..237].iter().fold(0u32, |a, &b| a ^ b);
            if checksum != w[237] {
                return Err(io::Error::other(format!(
                    "member {member_idx} command {c}: bad checksum {:#010x} != {:#010x}",
                    w[237], checksum
                )));
            }

            let mut scratch_acc = 0.0f32;
            let mut loaded_scratch = false;

            // Primary loads (slots 1 and 2).
            for base in [134usize, 219] {
                if w[base] == 0 {
                    continue;
                }
                let h = w[base] >> 16;
                let len_u = (w[base] & 0xFFFF) as usize;
                let stride_u = w[base + 1] as usize;
                let addr_u = w[base + 2] as usize;
                match h >> 12 {
                    0x4 => {
                        let count = (h & 0x0FFF) as usize;
                        if count == 0 || len_u == 0 {
                            return Err(io::Error::other(format!(
                                "member {member_idx} command {c}: word {base} zero count/len"
                            )));
                        }
                        for k in 0..count {
                            let seg_off = in_start
                                .checked_add(64 * (addr_u + k * stride_u))
                                .ok_or_else(|| io::Error::other("INPUT load offset overflow"))?;
                            let seg_len = 64 * len_u;
                            if seg_off.checked_add(seg_len).is_none_or(|end| end > in_end) {
                                return Err(io::Error::other(format!(
                                    "member {member_idx} command {c}: word {base} INPUT load out of bounds"
                                )));
                            }
                            if k == 0 {
                                x = Some(f32::from_bits(word(&card.memory, seg_off)));
                            }
                        }
                    }
                    0xC => {
                        let count = (h & 0x0FFF) as usize;
                        if count == 0 || len_u == 0 {
                            return Err(io::Error::other(format!(
                                "member {member_idx} command {c}: word {base} zero count/len"
                            )));
                        }
                        for k in 0..count {
                            let seg_off = member_out
                                .checked_add(64 * (addr_u + k * stride_u))
                                .ok_or_else(|| io::Error::other("OUTPUT load offset overflow"))?;
                            let seg_len = 64 * len_u;
                            if seg_off < out_start || seg_off.checked_add(seg_len).is_none_or(|end| end > out_end) {
                                return Err(io::Error::other(format!(
                                    "member {member_idx} command {c}: word {base} OUTPUT load out of bounds"
                                )));
                            }
                            for b in seg_off..seg_off + seg_len {
                                if written_by[b - out_start] != Some(member_idx) {
                                    return Err(io::Error::other(format!(
                                        "member {member_idx} command {c}: word {base} OUTPUT load at {b:#x} read unwritten or foreign byte"
                                    )));
                                }
                            }
                            for u in 0..len_u {
                                scratch_acc += f32::from_bits(word(&card.memory, seg_off + 64 * u));
                            }
                            loaded_scratch = true;
                        }
                    }
                    0xD if h >> 8 == 0xD0 && h & 0xFF != 0 && len_u != 0 => {}
                    _ => {
                        return Err(io::Error::other(format!(
                            "member {member_idx} command {c}: unknown load word {base}={:#010x}",
                            w[base]
                        )));
                    }
                }
            }

            // Second-operand OUTPUT loads (slots 1 and 2).
            for base in [126usize, 211] {
                if w[base] == 0 {
                    continue;
                }
                let h = w[base] >> 16;
                let len_u = (w[base] & 0xFFFF) as usize;
                if !(0x0301..=0x03FF).contains(&h) || len_u == 0 {
                    return Err(io::Error::other(format!(
                        "member {member_idx} command {c}: unknown 2nd-op load word {base}={:#010x}",
                        w[base]
                    )));
                }
                let count = (h & 0xFF) as usize;
                let stride_u = w[base + 1] as usize;
                let addr_u = w[base + 2] as usize;
                for k in 0..count {
                    let seg_off = member_out
                        .checked_add(64 * (addr_u + k * stride_u))
                        .ok_or_else(|| io::Error::other("2nd-op load offset overflow"))?;
                    let seg_len = 64 * len_u;
                    if seg_off < out_start || seg_off.checked_add(seg_len).is_none_or(|end| end > out_end) {
                        return Err(io::Error::other(format!(
                            "member {member_idx} command {c}: word {base} 2nd-op load out of bounds"
                        )));
                    }
                    for b in seg_off..seg_off + seg_len {
                        if written_by[b - out_start] != Some(member_idx) {
                            return Err(io::Error::other(format!(
                                "member {member_idx} command {c}: word {base} 2nd-op load at {b:#x} read unwritten or foreign byte"
                            )));
                        }
                    }
                    for u in 0..len_u {
                        scratch_acc += f32::from_bits(word(&card.memory, seg_off + 64 * u));
                    }
                    loaded_scratch = true;
                }
            }

            // OUTPUT/scratch stores (slots 1 and 2).
            for base in [139usize, 224] {
                if w[base] == 0 {
                    continue;
                }
                let h = w[base] >> 16;
                let len_u = (w[base] & 0xFFFF) as usize;
                let count = (h & 0x0FFF) as usize;
                if h >> 12 != 0x4 || count == 0 || len_u == 0 {
                    return Err(io::Error::other(format!(
                        "member {member_idx} command {c}: unknown store word {base}={:#010x}",
                        w[base]
                    )));
                }
                let stride_u = w[base + 1] as usize;
                let addr_u = w[base + 2] as usize;
                let x_val = x.ok_or_else(|| io::Error::other("a list that stores without loading INPUT"))?;
                for k in 0..count {
                    let rel = 64 * (addr_u + k * stride_u);
                    let seg_off =
                        member_out.checked_add(rel).ok_or_else(|| io::Error::other("store offset overflow"))?;
                    let seg_len = 64 * len_u;
                    if seg_off < out_start || seg_off.checked_add(seg_len).is_none_or(|end| end > out_end) {
                        return Err(io::Error::other(format!(
                            "member {member_idx} command {c}: word {base} store out of bounds"
                        )));
                    }
                    let is_output = rel < own;
                    let write_len = if is_output {
                        card.short_write.filter(|sw| sw.0 == g.weight_offset).map_or(seg_len, |sw| sw.1.min(seg_len))
                    } else {
                        seg_len
                    };
                    for b in seg_off..seg_off + write_len {
                        if let Some(other) = written_by[b - out_start]
                            && other != member_idx
                        {
                            return Err(io::Error::other(format!(
                                "member {member_idx} command {c}: OUTPUT overlap at {b:#x} with member {other}"
                            )));
                        }
                        written_by[b - out_start] = Some(member_idx);
                    }
                    if is_output {
                        let base_val = x_val + w_bias + if loaded_scratch { scratch_acc } else { 0.0 };
                        for (i, v) in card.memory[seg_off..][..write_len].as_chunks_mut::<4>().0.iter_mut().enumerate()
                        {
                            *v = (base_val + (rel / 4 + i) as f32).to_le_bytes();
                        }
                    } else {
                        let tag = (c as f32) * 3.0 + (base as f32) * 0.01 + (k as f32) * 10.0;
                        for (i, v) in card.memory[seg_off..][..write_len].as_chunks_mut::<4>().0.iter_mut().enumerate()
                        {
                            *v = (x_val + w_bias + tag + (i as f32) * 0.25).to_le_bytes();
                        }
                    }
                }
            }
        }
        member_out += g.output_arena as usize;
    }
    Ok(())
}

fn busy() -> io::Error {
    io::Error::from_raw_os_error(libc::EBUSY)
}

impl MockDevice {
    pub fn open(_path: &Path) -> io::Result<Self> {
        let card = CARD.with(|current| Arc::clone(current.borrow().as_ref().expect("mock card")));
        {
            let mut c = card.lock().unwrap();
            c.calls.push(Call::Open);
            if c.mapped {
                return Err(busy());
            }
            c.open_files += 1;
        }
        Ok(Self { card, window: Vec::new(), buffers: Vec::new(), installed: BTreeMap::new(), in_flight: None })
    }

    pub fn try_lock(&self) -> io::Result<()> {
        Ok(())
    }

    fn message(&self, cmd: Command, sub_cmd: i32) -> io::Result<()> {
        self.card.lock().unwrap().calls.push(Call::Message(cmd, sub_cmd));
        if self.in_flight.is_some() {
            return Err(busy());
        }
        if self.window_len() != 0 && (cmd, sub_cmd) != (Command::Schedule, dx_uapi::SCHEDULE_REMOVE) {
            return Err(busy());
        }
        Ok(())
    }

    pub fn identify(&self) -> io::Result<DeviceInfo> {
        self.message(Command::Identify, 0)?;
        let mem_size = self.card.lock().unwrap().memory.len() as u64;
        Ok(DeviceInfo { variant: 202, mem_size, num_dma_ch: 3, ..DeviceInfo::default() })
    }

    pub fn recovery(&self) -> io::Result<()> {
        self.message(Command::Recovery, 0)
    }

    pub fn schedule(&self, sub_cmd: i32, _bound: u32) -> io::Result<()> {
        self.message(Command::Schedule, sub_cmd)
    }

    pub fn register(&self, _id: BufferId, bytes: usize, _dir: Direction) -> io::Result<()> {
        self.message(Command::RegisterBuffer, 0)?;
        let mut card = self.card.lock().unwrap();
        if let Some((number, errno)) = card.fail_registration
            && card.calls.iter().filter(|call| **call == Call::Message(Command::RegisterBuffer, 0)).count() == number
        {
            return Err(io::Error::from_raw_os_error(errno));
        }
        let total = card.registered_bytes + bytes.next_multiple_of(PAGE as usize);
        if card.memlock.is_some_and(|limit| total > limit) {
            return Err(io::Error::from_raw_os_error(libc::ENOMEM));
        }
        card.registered_bytes = total;
        Ok(())
    }

    pub fn release(&mut self, id: BufferId, registered: Option<(usize, Direction)>) -> io::Result<()> {
        if self.window_len() != 0 {
            return Err(busy());
        }
        if let Some((bytes, _)) = registered {
            self.message(Command::UnregisterBuffer, 0)?;
            let mut card = self.card.lock().unwrap();
            if let Some(errno) = card.fail_unregister.take() {
                return Err(io::Error::from_raw_os_error(errno));
            }
            card.registered_bytes -= bytes.next_multiple_of(PAGE as usize);
        }
        self.buffers[id.0] = DmaBuffer::empty();
        Ok(())
    }

    /// Host DMA buffers that still hold memory.
    pub fn live_buffers(&self) -> usize {
        self.buffers.iter().filter(|b| !b.is_empty()).count()
    }

    pub fn write_mem_from(&mut self, src: &[u8], _base: u64, offset: u32) -> io::Result<()> {
        self.message(Command::WriteMem, 0)?;
        self.store(offset, src);
        Ok(())
    }

    pub fn write_mem(&mut self, host: Host, _base: u64, offset: u32, size: u32) -> io::Result<()> {
        self.message(Command::WriteMem, 0)?;
        let (src, at) = match host {
            Host::Buffer(id, at) => (self.buffer(id), at),
            Host::Window(at) => (self.window(), at),
        };
        self.store(offset, &src[at..at + size as usize]);
        Ok(())
    }

    fn store(&self, offset: u32, src: &[u8]) {
        let mut card = self.card.lock().unwrap();
        let start = offset as usize;
        card.memory[start..start + src.len()].copy_from_slice(src);
        card.uploads.push((offset, src.to_vec()));
    }

    pub fn read_mem(&mut self, host: Host, _base: u64, offset: u32, size: u32) -> io::Result<()> {
        self.message(Command::ReadMem, 0)?;
        let dst = match host {
            Host::Buffer(id, at) => &mut self.buffers[id.0].as_mut_slice()[at..][..size as usize],
            Host::Window(at) => &mut self.window[at..][..size as usize],
        };
        let card = self.card.lock().unwrap();
        let start = offset as usize;
        dst.copy_from_slice(&card.memory[start..start + size as usize]);
        Ok(())
    }

    pub fn run_legacy(
        &mut self,
        cmd: Command,
        _request: &Request,
        _input: Host,
        _output: Host,
    ) -> Result<Response, (Command, io::Error)> {
        self.message(cmd, 0).map_err(|e| (cmd, e))?;
        Err((cmd, io::Error::from(io::ErrorKind::Unsupported)))
    }

    pub fn fast_caps(&self) -> io::Result<Capabilities> {
        let mut card = self.card.lock().unwrap();
        card.calls.push(Call::FastCaps);
        if !card.fast_caps_supported {
            return Err(io::Error::from_raw_os_error(libc::ENOTTY));
        }
        Ok(Capabilities {
            version: dx_uapi::FAST_VERSION,
            max_ops: dx_uapi::MAX_OPS as u32,
            max_plans: dx_uapi::FAST_MAX_PLANS,
            max_mapping: card.max_v1_mapping,
            max_spin_us: 2000,
            channels: 3,
        })
    }

    pub fn fast_caps_v2(&self) -> io::Result<CapabilitiesV2> {
        let mut card = self.card.lock().unwrap();
        if card.uploads.is_empty() {
            card.ext_probes_before_upload += 1;
        } else {
            card.ext_probes_after_upload += 1;
        }
        if card.max_v2_mapping == 0 && card.async_features == 0 {
            Ok(CapabilitiesV2::default())
        } else {
            Ok(CapabilitiesV2 {
                version: dx_uapi::EXTENSION_VERSION,
                max_mapping: card.max_v2_mapping,
                features: card.async_features,
                ..CapabilitiesV2::default()
            })
        }
    }

    pub fn map_window(&mut self, bytes: usize) -> io::Result<()> {
        let mut card = self.card.lock().unwrap();
        card.calls.push(Call::Map);
        if card.open_files != 1 || card.mapped {
            return Err(busy());
        }
        if card.max_alloc_window.is_some_and(|limit| bytes > limit) {
            return Err(io::Error::from_raw_os_error(libc::ENOMEM));
        }
        self.window.resize(bytes, 0);
        card.mapped = true;
        Ok(())
    }

    /// The driver's own checks of a plan's device ranges (`fast_validate`, patch 0002).
    fn plan_fits(&self, plan: &Plan) -> bool {
        let limit = self.card.lock().unwrap().memory.len() as u64;
        let graphs = &plan.graph[..plan.count as usize];
        let start = u64::from(plan.input_offset);
        let end = start + u64::from(plan.input_bytes) + graphs.iter().map(|g| u64::from(g.output_arena)).sum::<u64>();
        let aligned = |v: u32| v.is_multiple_of(64);
        plan.input_offset > 0
            && plan.input_bytes > 0
            && aligned(plan.input_offset | plan.input_bytes)
            && end <= limit
            && graphs.iter().all(|g| {
                let (list, weight) = (u64::from(g.cmd_offset), u64::from(g.weight_offset));
                let (list_end, weight_end) = (list + 960 * u64::from(g.commands), weight + u64::from(g.weight_bytes));
                g.commands > 0
                    && g.weight_bytes > 0
                    && g.output_bytes > 0
                    && g.output_bytes <= g.output_arena
                    && aligned(g.cmd_offset | g.weight_offset | g.output_arena)
                    && list_end.max(weight_end) <= limit
                    && !(list < end && list_end > start)
                    && !(weight < end && weight_end > start)
            })
    }

    fn host_fits(&self, host: Host, len: usize) -> bool {
        let (off, cap) = match host {
            Host::Window(off) => (off, self.window.len()),
            Host::Buffer(id, off) => (off, self.buffers.get(id.0).map_or(0, |b| b.as_slice().len())),
        };
        off.checked_add(len).is_some_and(|end| end <= cap)
    }

    pub fn install_plan(&mut self, plan: &Plan, io: Option<(Host, Host)>) -> io::Result<()> {
        if !self.plan_fits(plan) {
            return Err(io::Error::from_raw_os_error(libc::ERANGE));
        }
        let (input, output) = match io {
            Some((in_h, out_h)) => (in_h, out_h),
            None => (Host::Window(PAGE as usize), Host::Window(PAGE as usize + plan.input_bytes as usize)),
        };
        let count = plan.count as usize;
        let out_bytes = plan.graph[..count].split_last().map_or(0, |(last, leading)| {
            leading.iter().map(|g| g.output_arena as usize).sum::<usize>() + last.output_bytes as usize
        });
        if io.is_none() && PAGE as usize + plan.input_bytes as usize + out_bytes > self.window.len() {
            return Err(io::Error::from_raw_os_error(libc::ERANGE));
        }
        if plan.flags & dx_uapi::SKIP_IN == 0 && !self.host_fits(input, plan.input_bytes as usize) {
            return Err(io::Error::from_raw_os_error(libc::ERANGE));
        }
        if plan.flags & dx_uapi::SKIP_OUT == 0 && !self.host_fits(output, out_bytes) {
            return Err(io::Error::from_raw_os_error(libc::ERANGE));
        }
        self.card.lock().unwrap().calls.push(Call::InstallPlan);
        self.installed.insert(
            plan.slot,
            InstalledSlot {
                flags: plan.flags,
                input,
                input_bytes: plan.input_bytes as usize,
                output,
                output_bytes: out_bytes,
                input_offset: plan.input_offset as usize,
                graphs: plan.graph[..count].to_vec(),
            },
        );
        Ok(())
    }

    /// Input offset, input bytes and graphs of an installed plan.
    pub fn installed_plan(&self, slot: u32) -> (usize, usize, Vec<dx_uapi::FastGraph>) {
        let s = &self.installed[&slot];
        (s.input_offset, s.input_bytes, s.graphs.clone())
    }

    /// Host input/output handles and output readback bytes of an installed plan.
    pub fn installed_io(&self, slot: u32) -> (Host, Host, usize) {
        let s = &self.installed[&slot];
        (s.input, s.output, s.output_bytes)
    }

    fn read_host_slice(&self, host: Host, len: usize) -> Vec<u8> {
        match host {
            Host::Window(off) => self.window[off..off + len].to_vec(),
            Host::Buffer(id, off) => self.buffers[id.0].as_slice()[off..off + len].to_vec(),
        }
    }

    fn write_host_slice(&mut self, host: Host, src: &[u8]) {
        match host {
            Host::Window(off) => self.window[off..off + src.len()].copy_from_slice(src),
            Host::Buffer(id, off) => {
                self.buffers[id.0].as_mut_slice()[off..off + src.len()].copy_from_slice(src);
            }
        }
    }

    fn run_mock_eval(&mut self, slot: u32) {
        let mut eval = {
            let mut card = self.card.lock().unwrap();
            card.executed_slots.push(slot);
            if let Some(spec) = self.installed.get(&slot) {
                let weights = spec.graphs.iter().map(|g| card.memory[g.weight_offset as usize]).collect();
                card.executed_weights.push(weights);
            }
            card.eval.take()
        };
        if let (Some(spec), Some(f)) = (self.installed.get(&slot).cloned(), eval.as_mut()) {
            let inp = self.read_host_slice(spec.input, spec.input_bytes);
            let mut out = vec![0u8; spec.output_bytes];
            f(slot, &inp, &mut out);
            self.write_host_slice(spec.output, &out);
        }
        if let Some(f) = eval {
            self.card.lock().unwrap().eval = Some(f);
        }
    }

    fn run_through_memory(&mut self, slot: u32) -> io::Result<()> {
        let Some(s) = self.installed.get(&slot).cloned() else { return Ok(()) };
        if !self.card.lock().unwrap().device_memory {
            return Ok(());
        }
        let inp = (s.flags & dx_uapi::SKIP_IN == 0).then(|| self.read_host_slice(s.input, s.input_bytes));
        let back = {
            let mut card = self.card.lock().unwrap();
            let (at, out_start) = (s.input_offset, s.input_offset + s.input_bytes);
            if let Some(inp) = inp {
                card.memory[at..out_start].copy_from_slice(&inp);
            }
            if card.follow_lists {
                follow_lists(&mut card, &s)?;
                (s.flags & dx_uapi::SKIP_OUT == 0).then(|| card.memory[out_start..out_start + s.output_bytes].to_vec())
            } else {
                // The value depends on the graph and on the first input value, so every call writes something new.
                let x = f32::from_le_bytes(card.memory[at..at + 4].try_into().unwrap());
                let mut out = out_start;
                for g in &s.graphs {
                    let y: Vec<u8> = (0..g.output_bytes / 4)
                        .flat_map(|i| (x + g.weight_offset as f32 + i as f32).to_le_bytes())
                        .collect();
                    let n = card.short_write.filter(|w| w.0 == g.weight_offset).map_or(y.len(), |w| w.1);
                    card.memory[out..out + n].copy_from_slice(&y[..n]);
                    out += g.output_arena as usize;
                }
                // The copy back takes everything behind the input, as the driver's does.
                (s.flags & dx_uapi::SKIP_OUT == 0).then(|| card.memory[out_start..out_start + s.output_bytes].to_vec())
            }
        };
        if let Some(back) = back {
            self.write_host_slice(s.output, &back);
        }
        Ok(())
    }

    fn write_mock_response(&mut self, slot: u32, inf_us: u32) {
        let count = self.installed.get(&slot).map_or(1, |spec| spec.graphs.len());
        let (skip, repeat) = {
            let card = self.card.lock().unwrap();
            (card.skip_result, card.repeat_id)
        };
        let size = std::mem::size_of::<Response>();
        for (i, response) in self.window.chunks_exact_mut(size).take(count).enumerate() {
            if skip == Some(i) {
                continue;
            }
            response.fill(0);
            response[0..4].copy_from_slice(&(i as u32 + u32::from(repeat != Some(i))).to_ne_bytes());
            response[4..8].copy_from_slice(&inf_us.to_ne_bytes());
            response[20..24].copy_from_slice(&std::process::id().to_ne_bytes());
        }
    }

    pub fn exec(&mut self, slot: u32, batch: bool) -> io::Result<()> {
        if let Some(spec) = self.installed.get(&slot) {
            assert_eq!(batch, spec.graphs.len() > 1, "slot {slot} with {} graphs", spec.graphs.len());
        }
        let inf = {
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::Exec);
            card.exec_inf_us
        };
        if let Some(inf_us) = inf {
            if self.in_flight.is_some() {
                return Err(busy());
            }
            self.run_mock_eval(slot);
            self.run_through_memory(slot)?;
            self.write_mock_response(slot, inf_us);
            if let Some(i) = self.card.lock().unwrap().bad_member {
                let status = i * size_of::<Response>() + 12;
                self.window[status..status + 4].copy_from_slice(&(-5i32).to_ne_bytes());
            }
            Ok(())
        } else {
            Err(io::Error::from(io::ErrorKind::Unsupported))
        }
    }

    pub fn exec_submit(&mut self, slot: u32) -> io::Result<()> {
        let enabled = {
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::ExecSubmit);
            card.exec_inf_us.is_some()
        };
        if !enabled {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        }
        if self.in_flight.is_some() {
            return Err(busy());
        }
        self.in_flight = Some(slot);
        Ok(())
    }

    pub fn exec_wait(&mut self, slot: u32) -> io::Result<()> {
        let (inf, fail) = {
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::ExecWait);
            let fail = if card.fail_waits_remaining > 0 {
                card.fail_waits_remaining -= 1;
                true
            } else if card.fail_next_wait {
                card.fail_next_wait = false;
                true
            } else {
                false
            };
            (card.exec_inf_us, fail)
        };
        let Some(inf_us) = inf else {
            return Err(io::Error::from(io::ErrorKind::Unsupported));
        };
        if self.in_flight != Some(slot) {
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        if fail {
            return Err(io::Error::from_raw_os_error(libc::ETIMEDOUT));
        }
        self.run_mock_eval(slot);
        self.in_flight = None;
        self.write_mock_response(slot, inf_us);
        Ok(())
    }

    pub fn exec_chain(&mut self, _chain: &Chain) -> io::Result<()> {
        Err(io::Error::from(io::ErrorKind::Unsupported))
    }

    pub fn in_flight(&self) -> Option<u32> {
        self.in_flight
    }

    pub fn submit(&mut self, slot: u32) -> io::Result<MockSubmitted<'_>> {
        self.exec_submit(slot)?;
        Ok(MockSubmitted { dev: self, slot, done: false })
    }

    pub fn window_len(&self) -> usize {
        self.window.len()
    }

    pub fn window(&self) -> &[u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        &self.window
    }

    pub fn window_mut(&mut self) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        &mut self.window
    }

    pub fn alloc(&mut self, bytes: usize) -> io::Result<BufferId> {
        if self.card.lock().unwrap().fail_alloc_after == Some(self.buffers.len()) {
            return Err(io::Error::from_raw_os_error(libc::ENOMEM));
        }
        self.buffers.push(DmaBuffer::new(bytes)?);
        Ok(BufferId(self.buffers.len() - 1))
    }

    pub fn buffer(&self, id: BufferId) -> &[u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.buffers[id.0].as_slice()
    }

    pub fn buffer_mut(&mut self, id: BufferId) -> &mut [u8] {
        assert!(self.in_flight.is_none(), "DMA plan in flight");
        self.buffers[id.0].as_mut_slice()
    }
}

impl Drop for MockDevice {
    fn drop(&mut self) {
        // 1. Mirror dx_uapi::Device::drop (`os.rs:205`): retry EXEC_WAIT while fd, window, and
        //    registered host DMA buffers are all still owned.
        if let Some(slot) = self.in_flight {
            let window_owned = !self.window.is_empty();
            let buffers_owned = self.live_buffers() != 0;
            let succeeded = self.exec_wait(slot).is_ok();
            self.card.lock().unwrap().drop_events.push(DropEvent::RetryWait {
                slot,
                window_owned,
                buffers_owned,
                file_open: true,
                succeeded,
            });
        }
        // 2. Mirror field drop order in dx_uapi::Device (`os.rs:197-200`):
        //    window (munmap) -> file (close) -> buffers (free registered DMA buffers).
        if !self.window.is_empty() {
            let buffers_owned = self.live_buffers() != 0;
            {
                let mut card = self.card.lock().unwrap();
                card.drop_events.push(DropEvent::UnmapWindow { buffers_owned, file_open: true });
                card.mapped = false;
            }
            self.window.clear();
        }
        {
            let buffers_owned = self.live_buffers() != 0;
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::Close);
            card.drop_events.push(DropEvent::Close { buffers_owned });
            card.open_files -= 1;
            card.registered_bytes = 0;
        }
        if self.live_buffers() != 0 {
            let count = self.live_buffers();
            self.card.lock().unwrap().drop_events.push(DropEvent::FreeBuffers { count });
            self.buffers.clear();
        }
    }
}

pub(crate) struct MockSubmitted<'a> {
    dev: &'a mut MockDevice,
    slot: u32,
    done: bool,
}

impl MockSubmitted<'_> {
    pub fn wait(mut self) -> io::Result<()> {
        self.done = true;
        self.dev.exec_wait(self.slot)
    }
}

impl Drop for MockSubmitted<'_> {
    fn drop(&mut self) {
        if !self.done {
            let _ = self.dev.exec_wait(self.slot);
        }
    }
}
