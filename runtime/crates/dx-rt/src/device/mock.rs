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
    pub async_features: u32,
    pub exec_inf_us: Option<u32>,
    pub fail_next_wait: bool,
    pub fail_waits_remaining: usize,
    /// Batch member whose completion record reports a failure.
    pub bad_member: Option<usize>,
    /// Window plans go through device memory: the input is copied in, every graph fills its output with FP32
    /// values made from its input and WEIGHT offset, and the outputs are copied back.
    pub device_memory: bool,
    /// With `device_memory`: the graphs of a plan run side by side and follow the command lists the plan names. Each
    /// reads its first input value where its list loads INPUT, all outputs are written, then all scratch.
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
            async_features: 0,
            exec_inf_us: None,
            fail_next_wait: false,
            fail_waits_remaining: 0,
            bad_member: None,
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

/// The device side of [`MockCard::follow_lists`]. Reads the INPUT loads (words 134 to 136) and the stores (139 to 141) of
/// one segment. Output value `i` is the graph's first input value, plus the first two bytes of its weights, plus `i`.
fn follow_lists(card: &mut MockCard, s: &InstalledSlot) {
    let word = |m: &[u8], at: usize| u32::from_le_bytes(m[at..at + 4].try_into().unwrap());
    let mut out = s.input_offset + s.input_bytes;
    let mut scratch = Vec::new();
    for g in &s.graphs {
        let (mut x, mut stores) = (None, Vec::new());
        for c in 0..g.commands as usize {
            let w = |i: usize| word(&card.memory, g.cmd_offset as usize + 960 * c + 4 * i);
            let load = w(134) >> 16;
            if load != 0 && load & 0x8000 == 0 {
                x = Some(f32::from_bits(word(&card.memory, s.input_offset + 64 * w(136) as usize)));
            }
            if w(139) != 0 {
                stores.push((64 * w(141) as usize, 64 * (w(139) & 0xFFFF) as usize));
            }
        }
        let at = g.weight_offset as usize;
        let x =
            x.expect("a list that loads INPUT") + f32::from(u16::from_le_bytes([card.memory[at], card.memory[at + 1]]));
        for (to, len) in stores {
            if to >= g.output_bytes as usize {
                scratch.push((out + to, len));
                continue;
            }
            let len = card.short_write.filter(|w| w.0 == g.weight_offset).map_or(len, |w| w.1.min(len));
            for (i, v) in card.memory[out + to..][..len].as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *v = (x + (to / 4 + i) as f32).to_le_bytes();
            }
        }
        out += g.output_arena as usize;
    }
    for (n, (to, len)) in scratch.into_iter().enumerate() {
        for (i, v) in card.memory[to..][..len].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *v = (-1.0 - (1000 * n + i) as f32).to_le_bytes();
        }
    }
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

    pub fn register(&self, _id: BufferId, _bytes: usize, _dir: Direction) -> io::Result<()> {
        self.message(Command::RegisterBuffer, 0)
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

    pub fn install_plan(&mut self, plan: &Plan, io: Option<(Host, Host)>) -> io::Result<()> {
        if !self.plan_fits(plan) {
            return Err(io::Error::from_raw_os_error(libc::ERANGE));
        }
        self.card.lock().unwrap().calls.push(Call::InstallPlan);
        let (input, output) = match io {
            Some((in_h, out_h)) => (in_h, out_h),
            None => (
                Host::Window(plan.input_offset as usize),
                Host::Window(plan.input_offset as usize + plan.input_bytes as usize),
            ),
        };
        let count = plan.count as usize;
        let out_bytes = plan.graph[..count].split_last().map_or(0, |(last, leading)| {
            leading.iter().map(|g| g.output_arena as usize).sum::<usize>() + last.output_bytes as usize
        });
        self.installed.insert(
            plan.slot,
            InstalledSlot {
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

    fn run_through_memory(&mut self, slot: u32) {
        let page = dx_uapi::PAGE as usize;
        let mut card = self.card.lock().unwrap();
        let Some(s) = self.installed.get(&slot).cloned().filter(|_| card.device_memory) else { return };
        let (at, mut out) = (s.input_offset, s.input_offset + s.input_bytes);
        card.memory[at..out].copy_from_slice(&self.window[page..page + s.input_bytes]);
        if card.follow_lists {
            follow_lists(&mut card, &s);
            self.window[page + s.input_bytes..][..s.output_bytes]
                .copy_from_slice(&card.memory[out..][..s.output_bytes]);
            return;
        }
        // The value depends on the graph and on the first input value, so every call writes something new.
        let x = f32::from_le_bytes(card.memory[at..at + 4].try_into().unwrap());
        for g in &s.graphs {
            let y: Vec<u8> =
                (0..g.output_bytes / 4).flat_map(|i| (x + g.weight_offset as f32 + i as f32).to_le_bytes()).collect();
            let n = card.short_write.filter(|w| w.0 == g.weight_offset).map_or(y.len(), |w| w.1);
            card.memory[out..out + n].copy_from_slice(&y[..n]);
            // The copy back takes everything behind the input, as the driver's does.
            let back = page + out - at;
            self.window[back..back + y.len()].copy_from_slice(&card.memory[out..out + y.len()]);
            out += g.output_arena as usize;
        }
    }

    fn write_mock_response(&mut self, slot: u32, inf_us: u32) {
        let count = self.installed.get(&slot).map_or(1, |spec| spec.graphs.len());
        let size = std::mem::size_of::<Response>();
        for (i, response) in self.window.chunks_exact_mut(size).take(count).enumerate() {
            response.fill(0);
            response[0..4].copy_from_slice(&(i as u32 + 1).to_ne_bytes());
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
            self.run_through_memory(slot);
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
            let buffers_owned = !self.buffers.is_empty();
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
            let buffers_owned = !self.buffers.is_empty();
            {
                let mut card = self.card.lock().unwrap();
                card.drop_events.push(DropEvent::UnmapWindow { buffers_owned, file_open: true });
                card.mapped = false;
            }
            self.window.clear();
        }
        {
            let buffers_owned = !self.buffers.is_empty();
            let mut card = self.card.lock().unwrap();
            card.calls.push(Call::Close);
            card.drop_events.push(DropEvent::Close { buffers_owned });
            card.open_files -= 1;
        }
        if !self.buffers.is_empty() {
            let count = self.buffers.len();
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
